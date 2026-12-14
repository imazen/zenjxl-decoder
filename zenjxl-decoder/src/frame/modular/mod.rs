// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::{
    cmp::min,
    collections::{BTreeMap, BTreeSet},
    fmt::Debug,
    ops::Range,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};
use whereat::at;

use crate::transforms::transform_map::*;
use crate::{
    bit_reader::BitReader,
    error::{Error, Result},
    frame::{
        ColorCorrelationParams, HfMetadata,
        block_context_map::BlockContextMap,
        quantizer::{self, LfQuantFactors, QuantizerParams},
    },
    headers::{
        ImageMetadata, JxlHeader,
        bit_depth::BitDepth,
        frame_header::FrameHeader,
        modular::{GroupHeader, TransformId},
    },
    image::{Image, ImageRectMut, OwnedRawImage, Rect},
    util::{AtomicRefCell, CeilLog2, MemoryTracker, SmallVec, tracing_wrappers::*},
};

mod borrowed_buffers;
pub(crate) mod decode;
mod predict;
mod transforms;
mod tree;

use borrowed_buffers::with_buffers;
pub use decode::{ModularScratch, ModularStreamId};
use decode::{decode_modular_subbitstream, decode_modular_subbitstream_with_scratch};
pub use predict::Predictor;
#[cfg(feature = "threads")]
use transforms::TransformStep;
pub(crate) use transforms::apply::TransformLimits;
use transforms::{TransformStepChunk, make_grids};
pub use tree::GlobalTree;
pub use tree::Tree;

// Two rows on top, two pixels to the left, two pixels to the right.
const IMAGE_PADDING: (usize, usize) = (4, 2);
const IMAGE_OFFSET: (usize, usize) = (2, 2);

#[derive(Clone, PartialEq, Eq, Copy)]
struct ChannelInfo {
    // The index of the output channel in the render pipeline.
    output_channel_idx: Option<usize>,
    // width, height
    size: (usize, usize),
    shift: Option<(usize, usize)>, // None for meta-channels
    bit_depth: BitDepth,
}

impl Debug for ChannelInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}x{}", self.size.0, self.size.1)?;
        if let Some(shift) = self.shift {
            write!(f, "(shift {},{})", shift.0, shift.1)?;
        } else {
            write!(f, "(meta)")?;
        }
        write!(f, "{:?}", self.bit_depth)?;
        if let Some(oc) = self.output_channel_idx {
            write!(f, "(output channel {})", oc)?;
        }
        Ok(())
    }
}

impl ChannelInfo {
    fn is_meta(&self) -> bool {
        self.shift.is_none()
    }

    fn is_meta_or_small(&self, group_dim: usize) -> bool {
        self.is_meta() || (self.size.0 <= group_dim && self.size.1 <= group_dim)
    }

    fn is_shift_in_range(&self, min: usize, max: usize) -> bool {
        // This might be called with max < min, in which case we just return false.
        // This matches libjxl behaviour.
        self.shift.is_some_and(|(a, b)| {
            let shift = a.min(b);
            min <= shift && shift <= max
        })
    }

    fn is_equivalent(&self, other: &ChannelInfo) -> bool {
        self.size == other.size && self.shift == other.shift && self.bit_depth == other.bit_depth
    }
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
enum ModularGridKind {
    // Single big channel.
    None,
    // 2048x2048 image-pixels (if modular_group_shift == 1).
    Lf,
    // 256x256 image-pixels (if modular_group_shift == 1).
    Hf,
}

impl ModularGridKind {
    fn grid_dim(&self, frame_header: &FrameHeader, shift: (usize, usize)) -> (usize, usize) {
        let group_dim = match self {
            ModularGridKind::None => 0,
            ModularGridKind::Lf => frame_header.lf_group_dim(),
            ModularGridKind::Hf => frame_header.group_dim(),
        };
        (group_dim >> shift.0, group_dim >> shift.1)
    }
    fn grid_shape(&self, frame_header: &FrameHeader) -> (usize, usize) {
        match self {
            ModularGridKind::None => (1, 1),
            ModularGridKind::Lf => frame_header.size_lf_groups(),
            ModularGridKind::Hf => frame_header.size_groups(),
        }
    }
}

// All the information on a specific buffer needed by Modular decoding.
#[derive(Debug)]
pub(crate) struct ModularChannel {
    // Actual pixel buffer.
    pub data: Image<i32>,
    // Holds additional information such as the weighted predictor's error channel's last row for
    // the transform chunk that produced this buffer.
    auxiliary_data: Option<Image<i32>>,
    // Shift of the channel (None if this is a meta-channel).
    shift: Option<(usize, usize)>,
    bit_depth: BitDepth,
}

impl ModularChannel {
    pub fn new(size: (usize, usize), bit_depth: BitDepth) -> Result<Self> {
        Self::new_with_shift(size, Some((0, 0)), bit_depth)
    }

    fn new_with_shift(
        size: (usize, usize),
        shift: Option<(usize, usize)>,
        bit_depth: BitDepth,
    ) -> Result<Self> {
        Ok(ModularChannel {
            data: Image::new_with_padding(size, IMAGE_OFFSET, IMAGE_PADDING)?,
            auxiliary_data: None,
            shift,
            bit_depth,
        })
    }

    fn try_clone(&self) -> Result<Self> {
        Ok(ModularChannel {
            data: self.data.try_clone()?,
            auxiliary_data: self
                .auxiliary_data
                .as_ref()
                .map(Image::try_clone)
                .transpose()?,
            shift: self.shift,
            bit_depth: self.bit_depth,
        })
    }

    fn channel_info(&self) -> ChannelInfo {
        ChannelInfo {
            output_channel_idx: None,
            size: self.data.size(),
            shift: self.shift,
            bit_depth: self.bit_depth,
        }
    }
}

const BUFFER_STATUS_NOT_RENDERED: usize = 0;
const BUFFER_STATUS_PARTIAL_RENDER: usize = 1;
const BUFFER_STATUS_FINAL_RENDER: usize = 2;

// Note: this type uses interior mutability to get mutable references to multiple buffers at once.
// In principle, this is not needed, but the overhead should be minimal so using `unsafe` here is
// probably not worth it.
#[derive(Debug)]
struct ModularBuffer {
    data: AtomicRefCell<Option<ModularChannel>>,
    // Number of times this buffer will be used, *including* when it is used for output.
    remaining_uses: AtomicUsize,
    // Transform steps that "strongly" or "weakly" use the image data in this buffer.
    // A "strong" usage always triggers a re-render if the image data changes.
    // A "weak" usage only triggers a re-render if the buffer is final, or if the
    // current re-render was not only caused by weak re-renders.
    used_by_transforms_strong: Vec<usize>,
    used_by_transforms_weak: Vec<usize>,
    size: (usize, usize),
    status: AtomicUsize,
}

impl ModularBuffer {
    fn get_status(&self) -> usize {
        self.status.load(Ordering::Relaxed)
    }

    fn set_status(&self, val: usize) {
        self.status.store(val, Ordering::Relaxed);
    }

    // Iterator over (transform_id, is_strong_use)
    fn users(&self, include_weak: bool) -> impl Iterator<Item = (usize, bool)> {
        let strong = self.used_by_transforms_strong.iter().map(|x| (*x, true));
        let weak = if include_weak {
            &self.used_by_transforms_weak[..]
        } else {
            &[]
        }
        .iter()
        .map(|x| (*x, false));
        strong.chain(weak)
    }

    // Gives out a copy of the buffer + auxiliary buffer, marking the buffer as used.
    // If this was the last usage of the buffer, does not actually copy the buffer.
    fn get_buffer(&self, can_consume: bool) -> Result<ModularChannel> {
        if !can_consume {
            return ModularChannel::try_clone(self.data.borrow().as_ref().unwrap());
        }
        let mut ret = None;
        // `fetch_update` is deprecated in Rust 1.99 in favour of `try_update`,
        // which is newer than this crate's MSRV (1.89).
        #[allow(deprecated)]
        let _ = self.remaining_uses.fetch_update(
            Ordering::Release,
            Ordering::Acquire,
            |remaining_pre| {
                let remaining = remaining_pre.checked_sub(1).unwrap();
                if ret.is_none() {
                    if remaining == 0 {
                        ret = Some(Ok(self.data.borrow_mut().take().unwrap()))
                    } else {
                        ret = self.data.borrow().as_ref().map(ModularChannel::try_clone);
                    }
                } else if remaining == 0 {
                    *self.data.borrow_mut() = None;
                }
                Some(remaining)
            },
        );
        Ok(ret.transpose()?.unwrap())
    }

    fn mark_used(&self, can_consume: bool) {
        if !can_consume {
            return;
        }
        // `fetch_update` is deprecated in Rust 1.99 in favour of `try_update`,
        // which is newer than this crate's MSRV (1.89).
        #[allow(deprecated)]
        let _ = self.remaining_uses.fetch_update(
            Ordering::Release,
            Ordering::Acquire,
            |remaining_pre: usize| {
                let remaining = remaining_pre.checked_sub(1).unwrap();
                if remaining == 0 {
                    *self.data.borrow_mut() = None;
                }
                Some(remaining)
            },
        );
    }
}

/// Group buffers handed back by the render pipeline, reused by
/// `with_buffers` instead of allocating (upstream #812). Bounded so that it
/// never holds more than the groups in flight.
pub(crate) struct RecyclePool {
    images: Mutex<Vec<OwnedRawImage>>,
    capacity: AtomicUsize,
}

impl Default for RecyclePool {
    fn default() -> Self {
        Self {
            images: Mutex::new(Vec::new()),
            // The channels of one sequential chunk (two groups) plus
            // transform outputs; raised for parallel batches.
            capacity: AtomicUsize::new(16),
        }
    }
}

impl RecyclePool {
    pub(crate) fn take(&self, fits: impl Fn(&OwnedRawImage) -> bool) -> Option<OwnedRawImage> {
        let mut images = self.images.lock().unwrap_or_else(PoisonError::into_inner);
        let i = images.iter().position(fits)?;
        Some(images.swap_remove(i))
    }

    pub(crate) fn give(&self, recycled: Vec<OwnedRawImage>) {
        let capacity = self.capacity.load(Ordering::Relaxed);
        let mut images = self.images.lock().unwrap_or_else(PoisonError::into_inner);
        for image in recycled {
            if images.len() >= capacity {
                break;
            }
            images.push(image);
        }
    }
}

impl std::fmt::Debug for RecyclePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "RecyclePool({})",
            self.images
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len()
        )
    }
}

#[cfg(all(test, panic = "unwind"))]
#[test]
fn recycle_pool_keeps_images_after_predicate_unwinds() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let pool = RecyclePool::default();
    pool.give(vec![Image::<i32>::new((2, 2)).unwrap().into_raw()]);
    let result = catch_unwind(AssertUnwindSafe(|| {
        pool.take(|_| panic!("image predicate panics"));
    }));
    assert!(result.is_err());
    assert!(pool.take(|_| true).is_some());
    assert!(pool.take(|_| true).is_none());
}

/// Validated per-group execution plan for inline parallel Modular decode.
#[cfg(feature = "threads")]
pub(crate) struct InlineModularPlan {
    coded_buffers: Vec<usize>,
    per_group_transforms: Vec<TransformStep>,
    output_buffers: [usize; 3],
    num_buffers: usize,
}

/// Per-worker thread-local scratch and channel-buffer pool for
/// [`FullModularImage::decode_group_inline`]. Avoids global mutex contention,
/// interior buffer zero-fills, and large per-frame `munmap` storms.
#[cfg(feature = "threads")]
#[derive(Default)]
pub(crate) struct InlineModularWorker {
    scratch: ModularScratch,
    slots: Vec<Option<ModularChannel>>,
    pool: Vec<OwnedRawImage>,
}

#[cfg(feature = "threads")]
impl InlineModularWorker {
    const POOL_CAP: usize = 24;

    fn reset_slots(&mut self, num_buffers: usize) {
        for slot in &mut self.slots {
            if let Some(ch) = slot.take()
                && self.pool.len() < Self::POOL_CAP
            {
                self.pool.push(ch.data.into_raw());
            }
        }
        if self.slots.len() < num_buffers {
            self.slots.resize_with(num_buffers, || None);
        }
    }

    fn take_or_alloc(&mut self, size: (usize, usize)) -> Result<Image<i32>> {
        if let Some(idx) = self
            .pool
            .iter()
            .position(|raw| Image::<i32>::fits_padded(raw, size, IMAGE_OFFSET, IMAGE_PADDING))
        {
            let raw = self.pool.swap_remove(idx);
            return Ok(Image::from_raw(raw));
        }
        Image::new_with_padding(size, IMAGE_OFFSET, IMAGE_PADDING)
    }

    pub(crate) fn recycle_raw(&mut self, raw: OwnedRawImage) {
        if self.pool.len() < Self::POOL_CAP {
            self.pool.push(raw);
        }
    }

    pub(crate) fn recycle_channels(&mut self, channels: [ModularChannel; 3]) {
        for ch in channels {
            self.recycle_raw(ch.data.into_raw());
        }
    }
}

#[derive(Debug)]
struct ModularBufferInfo {
    info: ChannelInfo,
    // The index of coded channel in the bit-stream, or -1 for non-coded channels.
    coded_channel_id: isize,
    #[cfg_attr(not(feature = "tracing"), allow(dead_code))]
    description: String,
    grid_kind: ModularGridKind,
    grid_shape: (usize, usize),
    buffer_grid: Vec<ModularBuffer>,
    /// Shared recycle pool of the owning `FullModularImage`.
    pool: Option<Arc<RecyclePool>>,
}

impl ModularBufferInfo {
    fn get_grid_idx(
        &self,
        output_grid_kind: ModularGridKind,
        output_grid_pos: (usize, usize),
    ) -> usize {
        let grid_pos = match (output_grid_kind, self.grid_kind) {
            (_, ModularGridKind::None) => (0, 0),
            (ModularGridKind::Lf, ModularGridKind::Lf)
            | (ModularGridKind::Hf, ModularGridKind::Hf) => output_grid_pos,
            (ModularGridKind::Hf, ModularGridKind::Lf) => {
                (output_grid_pos.0 / 8, output_grid_pos.1 / 8)
            }
            _ => unreachable!("invalid combination of output grid kind and buffer grid kind"),
        };
        self.grid_shape.0 * grid_pos.1 + grid_pos.0
    }

    fn get_grid_rect(
        &self,
        frame_header: &FrameHeader,
        output_grid_kind: ModularGridKind,
        output_grid_pos: (usize, usize),
    ) -> Rect {
        let chan_size = self.info.size;
        if output_grid_kind == ModularGridKind::None {
            assert_eq!(self.grid_kind, output_grid_kind);
            return Rect {
                origin: (0, 0),
                size: chan_size,
            };
        }
        let shift = self.info.shift.unwrap();
        let grid_dim = output_grid_kind.grid_dim(frame_header, shift);
        let bx = output_grid_pos.0 * grid_dim.0;
        let by = output_grid_pos.1 * grid_dim.1;
        let size = (
            // A shifted channel can be smaller than the grid position it is
            // asked about; plain subtraction wrapped in release builds.
            chan_size.0.saturating_sub(bx).min(grid_dim.0),
            chan_size.1.saturating_sub(by).min(grid_dim.1),
        );
        // Return before computing the origin: for a zero-size grid the
        // `bx % lf_grid_dim` below would divide by zero. Upstream jxl-rs f809cce.
        if size.0 == 0 || size.1 == 0 {
            return Rect {
                origin: (0, 0),
                size: (0, 0),
            };
        }
        let origin = match (output_grid_kind, self.grid_kind) {
            (ModularGridKind::Lf, ModularGridKind::Lf)
            | (ModularGridKind::Hf, ModularGridKind::Hf) => (0, 0),
            (_, ModularGridKind::None) => (bx, by),
            (ModularGridKind::Hf, ModularGridKind::Lf) => {
                let lf_grid_dim = self.grid_kind.grid_dim(frame_header, shift);
                (bx % lf_grid_dim.0, by % lf_grid_dim.1)
            }
            _ => unreachable!("invalid combination of output grid kind and buffer grid kind"),
        };
        Rect { origin, size }
    }
}

/// A modular image is a sequence of channels to which one or more transforms might have been
/// applied. We represent a modular image as a list of buffers, some of which are coded in the
/// bitstream; other buffers are obtained as the output of one of the transformation steps.
/// Some buffers are marked as `output`: those are the buffers corresponding to the pre-transform
/// image channels.
/// The buffers are internally divided in grids, matching the sizes of the groups they are coded
/// in (with appropriate shifts), or the size of the data produced by applying the appropriate
/// transforms to each of the groups in the input of the transforms.
#[derive(Debug)]
pub struct FullModularImage {
    buffer_info: Vec<ModularBufferInfo>,
    transform_steps: Vec<TransformStepChunk>,
    // List of buffer indices of the channels of the modular image encoded in each kind of section.
    // In order, LfGlobal, LfGroup, HfGroup(pass 0), ..., HfGroup(last pass).
    section_buffer_indices: Vec<Vec<usize>>,
    modular_color_channels: usize,
    can_do_partial_render: bool,
    buffers_for_channels: Vec<usize>,
    // Buffers to _start rendering from_ on the next call to process_output.
    // This is initially set to LF global and LF buffers, and populated with HF buffers
    // just before we start decoding them.
    ready_buffers_dry_run: Mutex<BTreeSet<(usize, usize)>>,
    ready_buffers: BTreeSet<(usize, usize)>,
    // Whether each channel is used or not by the render pipeline.
    pipeline_used_channels: Vec<bool>,
    /// When true, flush_output clones buffers instead of consuming them.
    /// Used during incremental decode to preserve data for the final re-render.
    preserve_buffers: bool,
    /// Whether transform steps may use the rayon pool (per-channel palette
    /// application). Set from the decoder's `parallel` option.
    parallel: bool,
    log_group_dim: usize,
    num_groups: (usize, usize),
    /// Bounds applied to group-local transforms (from the conformance level).
    limits: TransformLimits,
    /// Pool shared by every entry of `buffer_info`; see [`RecyclePool`].
    recycle_pool: Option<Arc<RecyclePool>>,
    /// Reusable per-worker decode scratch pool (avoids per-group allocations
    /// of LZ77 windows, BitsetTree LUTs, and WP error buffers).
    scratch_pool: Mutex<Vec<ModularScratch>>,
}

impl FullModularImage {
    /// Transform bounds applied to group-local transforms.
    pub(crate) fn transform_limits(&self) -> TransformLimits {
        self.limits
    }

    pub fn can_do_partial_render(&self) -> bool {
        self.can_do_partial_render
    }

    /// When true, flush_output clones buffers instead of consuming them.
    #[cfg(feature = "threads")]
    pub fn set_parallel(&mut self, parallel: bool) {
        self.parallel = parallel;
    }

    pub fn set_preserve_buffers(&mut self, preserve: bool) {
        self.preserve_buffers = preserve;
    }

    pub fn set_pipeline_used_channels(&mut self, used: &[bool]) {
        if !self.pipeline_used_channels.is_empty() {
            return;
        }
        self.pipeline_used_channels = used.to_vec();
    }

    #[instrument(level = "debug", skip_all)]
    pub fn read(
        frame_header: &FrameHeader,
        image_metadata: &ImageMetadata,
        modular_color_channels: usize,
        global_tree: &Option<GlobalTree>,
        br: &mut BitReader,
        memory_tracker: &MemoryTracker,
        limits: transforms::apply::TransformLimits,
    ) -> Result<Self> {
        let mut channels = vec![];
        for c in 0..modular_color_channels {
            let shift = (frame_header.hshift(c), frame_header.vshift(c));
            let size = frame_header.size();
            channels.push(ChannelInfo {
                output_channel_idx: Some(c),
                size: (size.0.div_ceil(1 << shift.0), size.1.div_ceil(1 << shift.1)),
                shift: Some(shift),
                bit_depth: image_metadata.bit_depth,
            });
        }

        for (idx, ecups) in frame_header.ec_upsampling.iter().enumerate() {
            let shift_ec = ecups.ceil_log2();
            let shift_color = frame_header.upsampling.ceil_log2();
            let shift = shift_ec
                .checked_sub(shift_color)
                .expect("ec_upsampling >= upsampling should be checked in frame header")
                as usize;
            let size = frame_header.size_upsampled();
            let size = (
                size.0.div_ceil(*ecups as usize),
                size.1.div_ceil(*ecups as usize),
            );
            channels.push(ChannelInfo {
                output_channel_idx: Some(3 + idx),
                size,
                shift: Some((shift, shift)),
                bit_depth: image_metadata.bit_depth,
            });
        }

        #[cfg(feature = "tracing")]
        for (i, ch) in channels.iter().enumerate() {
            trace!("Modular channel {i}: {ch:?}");
        }

        if channels.is_empty() {
            return Ok(Self {
                buffer_info: vec![],
                transform_steps: vec![],
                section_buffer_indices: vec![vec![]; 2 + frame_header.passes.num_passes as usize],
                modular_color_channels,
                can_do_partial_render: true,
                buffers_for_channels: vec![],
                ready_buffers_dry_run: Mutex::new(BTreeSet::new()),
                ready_buffers: BTreeSet::new(),
                pipeline_used_channels: vec![],
                preserve_buffers: false,
                parallel: false,
                log_group_dim: frame_header.log_group_dim(),
                num_groups: frame_header.size_groups(),
                limits,
                recycle_pool: None,
                scratch_pool: Mutex::new(Vec::new()),
            });
        }

        trace!("reading modular header");
        let header = GroupHeader::read(br)?;

        // Disallow progressive rendering with multi-channel palette transforms
        // or delta-palette.
        let has_problematic_palette_transform = header.transforms.iter().any(|x| {
            x.id == TransformId::Palette
                && (x.num_channels > 1 || x.predictor_id != Predictor::Zero as u32)
        });

        let (mut buffer_info, transform_steps) =
            transforms::apply::meta_apply_transforms(&channels, &header, limits)?;

        // Assign each (channel, group) pair present in the bitstream to the section in which it
        // will be decoded.
        let mut section_buffer_indices: Vec<Vec<usize>> = vec![];

        let mut sorted_buffers: Vec<_> = buffer_info
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                if b.coded_channel_id >= 0 {
                    Some((b.coded_channel_id, i))
                } else {
                    None
                }
            })
            .collect();

        sorted_buffers.sort_by_key(|x| x.0);

        section_buffer_indices.push(
            sorted_buffers
                .iter()
                .take_while(|x| {
                    buffer_info[x.1]
                        .info
                        .is_meta_or_small(frame_header.group_dim())
                })
                .map(|x| x.1)
                .collect(),
        );

        section_buffer_indices.push(
            sorted_buffers
                .iter()
                .skip_while(|x| {
                    buffer_info[x.1]
                        .info
                        .is_meta_or_small(frame_header.group_dim())
                })
                .filter(|x| {
                    // Match released decoding: channels with zero group-tile
                    // dimensions carry no group samples. See the explicit
                    // compatibility control in jxlrs_testdata_ports.
                    let info = &buffer_info[x.1].info;
                    info.is_shift_in_range(3, usize::MAX) && {
                        let shift = info.shift.unwrap();
                        let dim = ModularGridKind::Lf.grid_dim(frame_header, shift);
                        dim.0 > 0 && dim.1 > 0
                    }
                })
                .map(|x| x.1)
                .collect(),
        );

        for pass in 0..frame_header.passes.num_passes as usize {
            let (min_shift, max_shift) = frame_header.passes.downsampling_bracket(pass);
            section_buffer_indices.push(
                sorted_buffers
                    .iter()
                    .skip_while(|x| {
                        buffer_info[x.1]
                            .info
                            .is_meta_or_small(frame_header.group_dim())
                    })
                    .filter(|x| {
                        let info = &buffer_info[x.1].info;
                        info.is_shift_in_range(min_shift, max_shift) && {
                            let shift = info.shift.unwrap();
                            let dim = ModularGridKind::Hf.grid_dim(frame_header, shift);
                            dim.0 > 0 && dim.1 > 0
                        }
                    })
                    .map(|x| x.1)
                    .collect(),
            );
        }

        // Ensure that the channel list in each group is sorted by actual channel ID.
        for list in section_buffer_indices.iter_mut() {
            list.sort_by_key(|x| buffer_info[*x].coded_channel_id);
        }

        trace!(?section_buffer_indices);
        #[cfg(feature = "tracing")]
        for (section, indices) in section_buffer_indices.iter().enumerate() {
            let section_name = match section {
                0 => "LF global".to_string(),
                1 => "LF groups".to_string(),
                _ => format!("HF groups, pass {}", section - 2),
            };
            trace!("Coded modular channels in {section_name}");
            for i in indices {
                let bi = &buffer_info[*i];
                trace!(
                    "Channel {i} {:?} coded id: {}",
                    bi.info, bi.coded_channel_id
                );
            }
        }

        let transform_steps = make_grids(
            frame_header,
            transform_steps,
            &section_buffer_indices,
            &mut buffer_info,
        )?;

        #[cfg(feature = "tracing")]
        for (i, bi) in buffer_info.iter().enumerate() {
            trace!(
                "Channel {i} {:?} coded_id: {} '{}' {:?} grid {:?}",
                bi.info, bi.coded_channel_id, bi.description, bi.grid_kind, bi.grid_shape
            );
            for (pos, buf) in bi.buffer_grid.iter().enumerate() {
                trace!(
                    "Channel {i} grid {pos} ({}, {})  size: {:?}, uses: {:?}, used_by: s {:?} w {:?}",
                    pos % bi.grid_shape.0,
                    pos / bi.grid_shape.0,
                    buf.size,
                    buf.remaining_uses,
                    buf.used_by_transforms_strong,
                    buf.used_by_transforms_weak,
                );
            }
        }

        #[cfg(feature = "tracing")]
        for (i, ts) in transform_steps.iter().enumerate() {
            trace!("Transform {i}: {ts:?}");
        }

        let mut buffers_for_channels = vec![];

        for (i, c) in buffer_info.iter().enumerate() {
            if let Some(c) = c.info.output_channel_idx {
                if buffers_for_channels.len() <= c {
                    buffers_for_channels.resize(c + 1, 0);
                }
                buffers_for_channels[c] = i;
            }
        }

        with_buffers(&buffer_info, &section_buffer_indices[0], 0, |bufs| {
            decode_modular_subbitstream(
                bufs,
                ModularStreamId::GlobalData.get_id(frame_header),
                Some(header),
                global_tree,
                br,
                memory_tracker,
                limits,
            )
        })?;

        let mut ready_buffers = BTreeSet::new();
        for b in section_buffer_indices[0].iter() {
            buffer_info[*b].buffer_grid[0].set_status(BUFFER_STATUS_FINAL_RENDER);
            ready_buffers.insert((*b, 0));
        }

        let recycle_pool = Arc::new(RecyclePool::default());
        for info in buffer_info.iter_mut() {
            info.pool = Some(recycle_pool.clone());
        }

        Ok(FullModularImage {
            buffer_info,
            transform_steps,
            section_buffer_indices,
            modular_color_channels,
            can_do_partial_render: !has_problematic_palette_transform,
            buffers_for_channels,
            ready_buffers_dry_run: Mutex::new(ready_buffers),
            ready_buffers: BTreeSet::new(),
            pipeline_used_channels: vec![],
            preserve_buffers: false,
            parallel: false,
            log_group_dim: frame_header.log_group_dim(),
            num_groups: frame_header.size_groups(),
            limits,
            recycle_pool: Some(recycle_pool),
            scratch_pool: Mutex::new(Vec::new()),
        })
    }

    /// Upper bound on buffers held by the recycle pool.
    #[cfg(feature = "threads")]
    pub fn set_recycle_capacity(&self, capacity: usize) {
        if let Some(pool) = &self.recycle_pool {
            pool.capacity.store(capacity, Ordering::Relaxed);
        }
    }

    /// Hands group buffers released by the render pipeline to the recycle
    /// pool, for reuse by later groups of this frame.
    pub fn recycle_buffers(&self, recycled: Vec<OwnedRawImage>) {
        if let Some(pool) = &self.recycle_pool {
            pool.give(recycled);
        }
    }

    pub fn mark_group_to_be_read(&self, section_id: usize, group: usize) {
        let section = &self.section_buffer_indices[section_id];
        // Check every index before changing either the statuses or the ready set.
        assert!(
            section
                .iter()
                .all(|&b| group < self.buffer_info[b].buffer_grid.len())
        );
        let mut dry_run = self
            .ready_buffers_dry_run
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for b in section {
            self.buffer_info[*b].buffer_grid[group].set_status(BUFFER_STATUS_FINAL_RENDER);
            dry_run.insert((*b, group));
        }
    }

    /// Transfer items from `ready_buffers_dry_run` to `ready_buffers` without
    /// running transforms.  Used by the parallel decode path which calls
    /// `mark_group_to_be_read` (populates dry_run set) followed by
    /// `process_output(false)` (asserts dry_run set is empty).
    #[cfg(feature = "threads")]
    pub fn drain_dry_run_to_ready(&mut self) {
        let dry = self
            .ready_buffers_dry_run
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        let dry = std::mem::take(dry);
        self.ready_buffers.extend(dry);
    }

    /// Clears pending ready-buffer sets after all HF groups have been decoded
    /// and rendered directly via [`Self::decode_group_inline`].
    #[cfg(feature = "threads")]
    pub fn clear_ready_buffers(&mut self) {
        self.ready_buffers_dry_run
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        self.ready_buffers.clear();
    }

    /// Checks whether every HF group of this Modular image can be decoded,
    /// transformed, and rendered independently in a single parallel pass
    /// without storing intermediate buffers in `buffer_info` or synchronizing
    /// between batches.
    ///
    /// Returns `Some(plan)` when:
    /// - There is a single pass, 3 RGB color channels (no extra channels used),
    ///   no LF modular groups, and `preserve_buffers` is false.
    /// - Every output channel is on the `Hf` grid with `(0, 0)` shift.
    /// - Every global transform is strictly per-group (`Rct` or
    ///   `Predictor::Zero` `Palette` reading an immutable `GlobalData` palette
    ///   buffer) with single-use intermediate HF buffers.
    #[cfg(feature = "threads")]
    pub(crate) fn inline_hf_plan(&self, num_passes: usize) -> Option<InlineModularPlan> {
        if num_passes != 1
            || self.buffer_info.is_empty()
            || self.preserve_buffers
            || self.section_buffer_indices.len() != 3
            || !self.section_buffer_indices[1].is_empty()
            || self.modular_color_channels != 3
            || self.pipeline_used_channels.len() < 3
            || !self.pipeline_used_channels[0]
            || !self.pipeline_used_channels[1]
            || !self.pipeline_used_channels[2]
            || self.pipeline_used_channels[3..].iter().any(|&u| u)
            || self.buffers_for_channels.len() < 3
        {
            return None;
        }

        let output_buffers = [
            self.buffers_for_channels[0],
            self.buffers_for_channels[1],
            self.buffers_for_channels[2],
        ];
        if output_buffers[0] == output_buffers[1]
            || output_buffers[0] == output_buffers[2]
            || output_buffers[1] == output_buffers[2]
        {
            return None;
        }
        for (c, &b) in output_buffers.iter().enumerate() {
            let bi = self.buffer_info.get(b)?;
            if bi.info.output_channel_idx != Some(c)
                || bi.grid_kind != ModularGridKind::Hf
                || bi.info.shift != Some((0, 0))
            {
                return None;
            }
        }

        for &b in &self.section_buffer_indices[0] {
            if self.buffer_info[b].info.output_channel_idx.is_some() {
                return None;
            }
        }

        let coded_buffers = &self.section_buffer_indices[2];
        for &b in coded_buffers {
            if self.buffer_info[b].grid_kind != ModularGridKind::Hf {
                return None;
            }
        }

        let num_groups = self.num_groups.0 * self.num_groups.1;
        let mut group0_steps: Vec<(usize, usize, TransformStep)> = Vec::new();
        for (idx, chunk) in self.transform_steps.iter().enumerate() {
            let out = chunk.buf_out();
            if out.is_empty() || self.buffer_info[out[0]].grid_kind != ModularGridKind::Hf {
                return None;
            }
            let out_grid =
                self.buffer_info[out[0]].get_grid_idx(ModularGridKind::Hf, chunk.grid_pos);
            match &chunk.step {
                TransformStep::Rct {
                    buf_in, buf_out, ..
                } => {
                    for &b in buf_in.iter().chain(buf_out.iter()) {
                        if self.buffer_info[b].grid_kind != ModularGridKind::Hf {
                            return None;
                        }
                    }
                    if !chunk
                        .deps
                        .iter()
                        .all(|&(b, g)| g == out_grid && buf_in.contains(&b))
                    {
                        return None;
                    }
                }
                TransformStep::Palette {
                    buf_in,
                    buf_pal,
                    buf_out,
                    predictor: Predictor::Zero,
                    ..
                } => {
                    let in_info = &self.buffer_info[*buf_in];
                    if in_info.grid_kind != ModularGridKind::Hf || in_info.info.size.0 == 0 {
                        return None;
                    }
                    if buf_out
                        .iter()
                        .any(|&b| self.buffer_info[b].grid_kind != ModularGridKind::Hf)
                    {
                        return None;
                    }
                    let pal_info = &self.buffer_info[*buf_pal];
                    if pal_info.grid_kind != ModularGridKind::None
                        || pal_info.buffer_grid[0].get_status() != BUFFER_STATUS_FINAL_RENDER
                        || pal_info.buffer_grid[0].data.borrow().is_none()
                    {
                        return None;
                    }
                    if !chunk
                        .deps
                        .iter()
                        .all(|&(b, g)| (b == *buf_in && g == out_grid) || (b == *buf_pal && g == 0))
                    {
                        return None;
                    }
                }
                _ => return None,
            }
            if chunk.grid_pos == (0, 0) {
                group0_steps.push((chunk.layer, idx, chunk.step.clone()));
            }
        }

        if self.transform_steps.len() != group0_steps.len() * num_groups {
            return None;
        }
        group0_steps.sort_by_key(|&(layer, idx, _)| (layer, idx));
        let per_group_transforms: Vec<TransformStep> =
            group0_steps.into_iter().map(|(_, _, s)| s).collect();

        // Simulate single-group buffer availability and verify single-use
        // semantics so `decode_group_inline` can move buffers in-place cleanly.
        let num_buffers = self.buffer_info.len();
        let mut available = vec![false; num_buffers];
        let mut written_by_step = vec![false; num_buffers];
        for &b in coded_buffers {
            if available[b] {
                return None;
            }
            available[b] = true;
        }
        for step in &per_group_transforms {
            match step {
                TransformStep::Rct {
                    buf_in, buf_out, ..
                } => {
                    if buf_in[0] == buf_in[1]
                        || buf_in[0] == buf_in[2]
                        || buf_in[1] == buf_in[2]
                        || buf_out[0] == buf_out[1]
                        || buf_out[0] == buf_out[2]
                        || buf_out[1] == buf_out[2]
                    {
                        return None;
                    }
                    for &b in buf_in {
                        if !available[b]
                            || self.buffer_info[b].buffer_grid[0]
                                .remaining_uses
                                .load(Ordering::Relaxed)
                                != 1
                        {
                            return None;
                        }
                        available[b] = false;
                    }
                    for &b in buf_out {
                        if available[b] {
                            return None;
                        }
                        available[b] = true;
                        written_by_step[b] = true;
                    }
                }
                TransformStep::Palette {
                    buf_in,
                    buf_pal,
                    buf_out,
                    ..
                } => {
                    if !available[*buf_in]
                        || written_by_step[*buf_pal]
                        || coded_buffers.contains(buf_pal)
                        || self.buffer_info[*buf_in].buffer_grid[0]
                            .remaining_uses
                            .load(Ordering::Relaxed)
                            != 1
                    {
                        return None;
                    }
                    available[*buf_in] = false;
                    for &b in buf_out {
                        if b == *buf_pal || available[b] {
                            return None;
                        }
                        available[b] = true;
                        written_by_step[b] = true;
                    }
                }
                _ => return None,
            }
        }
        if !output_buffers.iter().all(|&b| available[b]) {
            return None;
        }

        Some(InlineModularPlan {
            coded_buffers: coded_buffers.clone(),
            per_group_transforms,
            output_buffers,
            num_buffers,
        })
    }

    /// Decodes HF pass-0 channels for `group`, executes its group-local global
    /// transforms (`Rct` / `Zero`-predictor `Palette`), and returns the three
    /// output color channels using thread-local buffer reuse (zero mutexes,
    /// zero interior zero-fills, L2-resident between decode and save).
    #[cfg(feature = "threads")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_group_inline(
        &self,
        plan: &InlineModularPlan,
        group: usize,
        frame_header: &FrameHeader,
        global_tree: &Option<GlobalTree>,
        br: &mut BitReader,
        memory_tracker: &MemoryTracker,
        worker: &mut InlineModularWorker,
    ) -> Result<[ModularChannel; 3]> {
        worker.reset_slots(plan.num_buffers);

        for &buf_idx in &plan.coded_buffers {
            let info = &self.buffer_info[buf_idx];
            let size = info.buffer_grid[group].size;
            let data = worker.take_or_alloc(size)?;
            worker.slots[buf_idx] = Some(ModularChannel {
                data,
                auxiliary_data: None,
                shift: info.info.shift,
                bit_depth: info.info.bit_depth,
            });
        }

        {
            let mut active: Vec<&mut ModularChannel> = Vec::with_capacity(plan.coded_buffers.len());
            // Collect disjoint `&mut ModularChannel` in `coded_buffers` order.
            // `coded_buffers` has distinct indices (verified in `inline_hf_plan`).
            let mut slot_refs: Vec<Option<&mut ModularChannel>> =
                worker.slots.iter_mut().map(|s| s.as_mut()).collect();
            for &buf_idx in &plan.coded_buffers {
                let size = self.buffer_info[buf_idx].buffer_grid[group].size;
                if size.0 == 0 && size.1 == 0 {
                    continue;
                }
                active.push(slot_refs[buf_idx].take().unwrap());
            }
            decode_modular_subbitstream_with_scratch(
                active,
                ModularStreamId::ModularHF { group, pass: 0 }.get_id(frame_header),
                None,
                global_tree,
                br,
                memory_tracker,
                self.limits,
                &mut worker.scratch,
            )?;
        }

        for step in &plan.per_group_transforms {
            match step {
                TransformStep::Rct {
                    buf_in,
                    buf_out,
                    op,
                    perm,
                } => {
                    let mut c0 = worker.slots[buf_in[0]].take().unwrap();
                    let mut c1 = worker.slots[buf_in[1]].take().unwrap();
                    let mut c2 = worker.slots[buf_in[2]].take().unwrap();
                    transforms::rct::do_rct_step(&mut [&mut c0, &mut c1, &mut c2], *op, *perm);
                    worker.slots[buf_out[0]] = Some(c0);
                    worker.slots[buf_out[1]] = Some(c1);
                    worker.slots[buf_out[2]] = Some(c2);
                }
                TransformStep::Palette {
                    buf_in,
                    buf_pal,
                    buf_out,
                    num_colors,
                    num_deltas,
                    predictor,
                    ..
                } => {
                    let img_in = worker.slots[*buf_in].take().unwrap();
                    let pal_guard = self.buffer_info[*buf_pal].buffer_grid[0].data.borrow();
                    let img_pal = pal_guard.as_ref().unwrap();
                    let mut out_channels: Vec<ModularChannel> = Vec::with_capacity(buf_out.len());
                    for &bo in buf_out {
                        let info = &self.buffer_info[bo];
                        let size = info.buffer_grid[group].size;
                        let data = worker.take_or_alloc(size)?;
                        out_channels.push(ModularChannel {
                            data,
                            auxiliary_data: None,
                            shift: info.info.shift,
                            bit_depth: info.info.bit_depth,
                        });
                    }
                    let mut out_refs: Vec<&mut ModularChannel> = out_channels.iter_mut().collect();
                    transforms::palette::do_palette_step_one_group(
                        &img_in,
                        img_pal,
                        &mut out_refs,
                        0,
                        0,
                        1,
                        1,
                        *num_colors,
                        *num_deltas,
                        *predictor,
                        false,
                    )?;
                    drop(pal_guard);
                    worker.recycle_raw(img_in.data.into_raw());
                    for (&bo, ch) in buf_out.iter().zip(out_channels) {
                        worker.slots[bo] = Some(ch);
                    }
                }
                _ => unreachable!("validated in inline_hf_plan"),
            }
        }

        let out = [
            worker.slots[plan.output_buffers[0]].take().unwrap(),
            worker.slots[plan.output_buffers[1]].take().unwrap(),
            worker.slots[plan.output_buffers[2]].take().unwrap(),
        ];
        // Reclaim any remaining unused channels in `worker.slots`.
        worker.reset_slots(plan.num_buffers);
        Ok(out)
    }

    #[instrument(
        level = "debug",
        skip(self, frame_header, global_tree, br, memory_tracker),
        ret
    )]
    pub fn read_stream(
        &self,
        stream: ModularStreamId,
        frame_header: &FrameHeader,
        global_tree: &Option<GlobalTree>,
        br: &mut BitReader,
        memory_tracker: &MemoryTracker,
    ) -> Result<()> {
        let mut scratch = self
            .scratch_pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_default();
        let res = self.read_stream_with_scratch(
            stream,
            frame_header,
            global_tree,
            br,
            memory_tracker,
            &mut scratch,
        );
        self.scratch_pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(scratch);
        res
    }

    pub fn read_stream_with_scratch(
        &self,
        stream: ModularStreamId,
        frame_header: &FrameHeader,
        global_tree: &Option<GlobalTree>,
        br: &mut BitReader,
        memory_tracker: &MemoryTracker,
        scratch: &mut ModularScratch,
    ) -> Result<()> {
        if self.buffer_info.is_empty() {
            info!("No modular channels to decode");
            return Ok(());
        }
        let (section_id, grid) = match stream {
            ModularStreamId::ModularLF(group) => (1, group),
            ModularStreamId::ModularHF { pass, group } => (2 + pass, group),
            _ => {
                unreachable!(
                    "read_stream should only be used for streams that are part of the main Modular image"
                );
            }
        };

        with_buffers(
            &self.buffer_info,
            &self.section_buffer_indices[section_id],
            grid,
            |bufs| {
                decode_modular_subbitstream_with_scratch(
                    bufs,
                    stream.get_id(frame_header),
                    None,
                    global_tree,
                    br,
                    memory_tracker,
                    self.limits,
                    scratch,
                )
            },
        )?;

        // TODO(veluca): consider removing this from here and moving it to some appropriate place.
        if section_id == 1 {
            self.mark_group_to_be_read(section_id, grid);
        }

        Ok(())
    }

    fn maybe_output(
        &self,
        buf: usize,
        grid: usize,
        dry_run: bool,
        pass_to_pipeline: &mut dyn FnMut(usize, usize, bool, Option<Image<i32>>) -> Result<()>,
    ) -> Result<()> {
        if let Some(chan) = self.buffer_info[buf].info.output_channel_idx {
            // None-grid buffers hold the whole channel in a single buffer_grid
            // cell; index 0 regardless of the requested group, and crop to the
            // group's rect below. (port libjxl/jxl-rs#756)
            let grid_is_none = self.buffer_info[buf].grid_kind == ModularGridKind::None;
            let grid_idx = if grid_is_none { 0 } else { grid };
            let is_final = self.buffer_info[buf].buffer_grid[grid_idx].get_status()
                == BUFFER_STATUS_FINAL_RENDER;
            let all_final = !self.preserve_buffers
                && self.buffers_for_channels.iter().all(|x| {
                    self.buffer_info[*x].buffer_grid[grid_idx].get_status()
                        == BUFFER_STATUS_FINAL_RENDER
                });
            let channels: SmallVec<[usize; 3]> = if chan == 0 && self.modular_color_channels == 1 {
                (0..3).filter(|x| self.pipeline_used_channels[*x]).collect()
            } else {
                self.pipeline_used_channels[chan]
                    .then_some(chan)
                    .into_iter()
                    .collect()
            };
            if channels.is_empty() {
                return Ok(());
            }
            if dry_run {
                for c in channels.iter() {
                    pass_to_pipeline(*c, grid, is_final, None)?;
                }
            } else {
                debug!("Rendering channel {chan:?}, grid position {grid}");

                // Nothing to pass on when the buffer holds no data: either its
                // group has not been decoded yet -- `Frame::decode_and_render_hf_groups`
                // flushes (STEP 5) every group the dry run reported, and a
                // transform with neighbour dependencies reports the whole
                // neighbourhood of a newly decoded group, including groups whose
                // own sections have not arrived -- or its last use already consumed
                // it, in which case the pipeline has it. Used to unwrap `None`
                // here (tirr_photo.jxl streamed in 30000-byte chunks with flushes).
                if self.buffer_info[buf].buffer_grid[grid_idx]
                    .data
                    .borrow()
                    .is_none()
                {
                    return Ok(());
                }
                let modular_buf = self.buffer_info[buf].buffer_grid[grid_idx]
                    .get_buffer(all_final && !grid_is_none)?;
                let mut image = modular_buf.data;

                if grid_is_none {
                    let (shift_x, shift_y) = self.buffer_info[buf].info.shift.unwrap_or((0, 0));
                    let log_group_dim = self.log_group_dim;
                    let gx = grid % self.num_groups.0;
                    let gy = grid / self.num_groups.0;

                    let rect = Rect {
                        origin: (gx << log_group_dim, gy << log_group_dim),
                        size: (1 << log_group_dim, 1 << log_group_dim),
                    };
                    let rect = rect.downsample((shift_x as u8, shift_y as u8));
                    let full_size = self.buffer_info[buf].buffer_grid[grid_idx].size;
                    let rect = rect.clip(full_size);

                    if rect.origin != (0, 0) || rect.size != full_size {
                        let mut cropped = Image::new(rect.size)?;
                        let src_view = image.get_rect(rect);
                        for y in 0..rect.size.1 {
                            cropped.row_mut(y).copy_from_slice(src_view.row(y));
                        }
                        image = cropped;
                    }
                }

                for c in channels[1..].iter() {
                    pass_to_pipeline(*c, grid, is_final, Some(image.try_clone()?))?;
                }
                pass_to_pipeline(channels[0], grid, is_final, Some(image))?;
            }
        }
        Ok(())
    }

    // If `dry_run` is true, this call does not modify any state, and the calls to `pass_to_pipeline`
    // will have None as an image. Otherwise, the image will always be `Some(..)`.
    // It is *required* to do a dry run before doing an actual run after any event that might have
    // readied some buffers.
    /// Runs the transform steps of one layer. Steps of a layer write disjoint
    /// outputs; when their inputs are disjoint too, none can take (consume)
    /// a buffer another one reads, so they run on the rayon pool. Otherwise,
    /// or without `parallel`, they run in order.
    fn run_layer(&self, frame_header: &FrameHeader, runs: &[(usize, bool)]) -> Result<()> {
        #[cfg(feature = "threads")]
        if self.parallel
            && runs.len() > 1
            && rayon::current_num_threads() > 1
            && frame_header
                .size_upsampled()
                .0
                .saturating_mul(frame_header.size_upsampled().1)
                >= 65_536
        {
            let mut seen = BTreeSet::new();
            let disjoint = runs
                .iter()
                .flat_map(|(t, _)| self.transform_steps[*t].deps.iter())
                .all(|dep| seen.insert(*dep));
            if disjoint {
                use rayon::prelude::*;
                return runs.par_iter().try_for_each(|(t, is_final)| {
                    self.transform_steps[*t].do_run(
                        frame_header,
                        &self.buffer_info,
                        *is_final,
                        self.parallel,
                    )
                });
            }
        }
        for (t, is_final) in runs {
            self.transform_steps[*t].do_run(
                frame_header,
                &self.buffer_info,
                *is_final,
                self.parallel,
            )?;
        }
        Ok(())
    }

    pub fn process_output(
        &mut self,
        frame_header: &FrameHeader,
        dry_run: bool,
        pass_to_pipeline: &mut dyn FnMut(usize, usize, bool, Option<Image<i32>>) -> Result<()>,
    ) -> Result<()> {
        // TODO(veluca): consider using `used_channel_mask` to avoid running transforms that produce
        // channels that are not used.

        // layer -> (transform -> is_strong)
        let mut to_process_by_layer = BTreeMap::<usize, BTreeMap<usize, bool>>::new();
        let mut buffers_to_output = vec![];

        let ready_dry_run = self
            .ready_buffers_dry_run
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        let ready_buffers = if dry_run {
            std::mem::take(ready_dry_run)
        } else {
            assert!(ready_dry_run.is_empty());
            std::mem::take(&mut self.ready_buffers)
        };

        for (buf, grid) in ready_buffers {
            if self.buffer_info[buf].info.output_channel_idx.is_some() {
                buffers_to_output.push((buf, grid));
            }
            for (t, is_strong_dep) in self.buffer_info[buf].buffer_grid[grid].users(true) {
                let layer = self.transform_steps[t].layer;
                let layer = to_process_by_layer.entry(layer).or_default();
                let is_strong = layer.entry(t).or_default();
                *is_strong |= is_strong_dep;
            }
            if dry_run {
                self.ready_buffers.insert((buf, grid));
            }
        }

        // When doing a dry run, run the same logic as the real execution, but
        // without modifying the actual buffer status -- instead, we use local
        // overrides.
        // This allows us to know what buffers will be produced before producing any.
        let mut status_overrides = BTreeMap::new();

        let get_status =
            |status_overrides: &mut BTreeMap<(usize, usize), usize>, b: usize, g: usize| {
                if let Some(s) = status_overrides.get(&(b, g)) {
                    *s
                } else {
                    self.buffer_info[b].buffer_grid[g].get_status()
                }
            };

        let mut new_dirty_transforms = vec![];
        while let Some((_, transforms)) = to_process_by_layer.pop_first() {
            trace!("{transforms:?}");
            // Steps of one layer run after the layer's bookkeeping, in
            // parallel when allowed (see `run_layer`).
            let mut layer_runs: Vec<(usize, bool)> = vec![];
            for (t, is_strong) in transforms {
                let tfm = &self.transform_steps[t];
                trace!("{:?}", tfm);

                let dependency_status = tfm
                    .deps
                    .iter()
                    .map(|(b, g)| get_status(&mut status_overrides, *b, *g))
                    .min()
                    .unwrap_or(BUFFER_STATUS_FINAL_RENDER);

                if dependency_status == BUFFER_STATUS_NOT_RENDERED {
                    continue;
                }
                let is_final = dependency_status == BUFFER_STATUS_FINAL_RENDER;

                let mut previous_output_status = None;
                for (b, g) in tfm.outputs(&self.buffer_info) {
                    let status = get_status(&mut status_overrides, b, g);
                    if previous_output_status.is_none() {
                        previous_output_status = Some(status);
                    }
                    assert_eq!(Some(status), previous_output_status);
                    if dry_run {
                        status_overrides.insert((b, g), dependency_status);
                    } else {
                        self.buffer_info[b].buffer_grid[g].set_status(dependency_status);
                    }
                }
                let previous_output_status = previous_output_status.unwrap();

                if !dry_run {
                    layer_runs.push((t, is_final));
                }

                // If this was the first _or_ the last render, trigger a re-render across weak edges
                // even if the render was caused by a weak edge.
                // This is necessary to finish drawing those renders correctly.
                let is_strong = is_strong
                    || (previous_output_status == BUFFER_STATUS_NOT_RENDERED
                        || dependency_status == BUFFER_STATUS_FINAL_RENDER);
                for (buf, grid) in self.transform_steps[t].outputs(&self.buffer_info) {
                    if self.buffer_info[buf].info.output_channel_idx.is_some() {
                        buffers_to_output.push((buf, grid));
                    }
                    for (t, is_strong_dep) in
                        self.buffer_info[buf].buffer_grid[grid].users(is_strong)
                    {
                        new_dirty_transforms.push((t, is_strong_dep));
                    }
                }
            }

            self.run_layer(frame_header, &layer_runs)?;

            for (t, is_strong_dep) in new_dirty_transforms.drain(..) {
                let layer = self.transform_steps[t].layer;
                let layer = to_process_by_layer.entry(layer).or_default();
                let is_strong = layer.entry(t).or_default();
                *is_strong |= is_strong_dep;
            }
        }

        // Pass all the output buffers to the render pipeline.
        for (buf, grid) in buffers_to_output {
            // A None-grid output buffer holds the whole channel; emit it once
            // per group (cropped to each group's rect) so groups other than 0
            // receive their data. (port libjxl/jxl-rs#756)
            if self.buffer_info[buf].grid_kind == ModularGridKind::None {
                for g in 0..self.num_groups.0 * self.num_groups.1 {
                    self.maybe_output(buf, g, dry_run, pass_to_pipeline)?;
                }
            } else {
                self.maybe_output(buf, grid, dry_run, pass_to_pipeline)?;
            }
        }

        Ok(())
    }

    pub fn channel_range(&self) -> Range<usize> {
        if self.modular_color_channels != 0 {
            0..self.buffers_for_channels.len()
        } else {
            // VarDCT image.
            3..self.buffers_for_channels.len()
        }
    }

    pub fn flush_output(
        &mut self,
        group: usize,
        chan: usize,
        pass_to_pipeline: &mut dyn FnMut(usize, usize, bool, Image<i32>) -> Result<()>,
    ) -> Result<()> {
        if !self.can_do_partial_render() {
            return Ok(());
        }
        let buf_idx = self.buffers_for_channels[chan];
        // Skip channels that don't have a real buffer assignment.
        // buffers_for_channels is zero-filled on resize, so intermediate channels
        // (e.g. G/B when modular_color_channels==1) may alias buffer 0 incorrectly.
        if self.buffer_info[buf_idx].info.output_channel_idx != Some(chan) {
            return Ok(());
        }
        self.maybe_output(buf_idx, group, false, &mut |chan, grid, complete, img| {
            pass_to_pipeline(chan, grid, complete, img.unwrap())
        })
    }

    pub fn zero_fill_empty_channels(&mut self, num_passes: usize, num_groups: usize) -> Result<()> {
        if !self.can_do_partial_render() {
            return Ok(());
        }
        if self.buffer_info.is_empty() {
            return Ok(());
        }
        for pass in 0..num_passes {
            for grid in 0..num_groups {
                // TODO(veluca): consider filling these buffers with placeholders instead of real images.
                with_buffers(
                    &self.buffer_info,
                    &self.section_buffer_indices[pass + 2],
                    grid,
                    |_| Ok(()),
                )?;
                for b in self.section_buffer_indices[pass + 2].iter() {
                    if self.buffer_info[*b].buffer_grid[grid].get_status()
                        == BUFFER_STATUS_NOT_RENDERED
                    {
                        self.buffer_info[*b].buffer_grid[grid]
                            .set_status(BUFFER_STATUS_PARTIAL_RENDER);
                        self.ready_buffers.insert((*b, grid));
                    }
                }
            }
        }

        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dequant_lf(
    r: Rect,
    mut lf_rects: [ImageRectMut<'_, f32>; 3],
    mut quant_lf_rect: ImageRectMut<'_, u8>,
    input: [&Image<i32>; 3],
    color_correlation_params: &ColorCorrelationParams,
    quant_params: &QuantizerParams,
    lf_quant: &LfQuantFactors,
    mul: f32,
    frame_header: &FrameHeader,
    bctx: &BlockContextMap,
) -> Result<()> {
    let inv_quant_lf = (quantizer::GLOBAL_SCALE_DENOM as f32)
        / (quant_params.global_scale as f32 * quant_params.quant_lf as f32);
    let lf_factors = lf_quant.quant_factors.map(|factor| factor * inv_quant_lf);

    if frame_header.is444() {
        let [ref mut lf_rect_0, ref mut lf_rect_1, ref mut lf_rect_2] = lf_rects;

        let fac_x = lf_factors[0] * mul;
        let fac_y = lf_factors[1] * mul;
        let fac_b = lf_factors[2] * mul;
        let cfl_fac_x = color_correlation_params.y_to_x_lf();
        let cfl_fac_b = color_correlation_params.y_to_b_lf();
        for y in 0..r.size.1 {
            let quant_row_x = input[1].row(y);
            let quant_row_y = input[0].row(y);
            let quant_row_b = input[2].row(y);
            let dec_row_x = lf_rect_0.row(y);
            let dec_row_y = lf_rect_1.row(y);
            let dec_row_b = lf_rect_2.row(y);
            for x in 0..r.size.0 {
                let in_x = quant_row_x[x] as f32 * fac_x;
                let in_y = quant_row_y[x] as f32 * fac_y;
                let in_b = quant_row_b[x] as f32 * fac_b;
                dec_row_y[x] = in_y;
                dec_row_x[x] = in_y * cfl_fac_x + in_x;
                dec_row_b[x] = in_y * cfl_fac_b + in_b;
            }
        }
    } else {
        for (c, lf_rect) in lf_rects.iter_mut().enumerate() {
            let fac = lf_factors[c] * mul;
            let ch = input[if c < 2 { c ^ 1 } else { c }];
            let rect_size = lf_rect.size();
            for y in 0..rect_size.1 {
                let quant_row = ch.row(y);
                let row = lf_rect.row(y);
                for x in 0..rect_size.0 {
                    row[x] = quant_row[x] as f32 * fac;
                }
            }
        }
    }
    if bctx.num_lf_contexts <= 1 {
        for y in 0..r.size.1 {
            quant_lf_rect.row(y).fill(0);
        }
    } else {
        for y in 0..r.size.1 {
            let qlf_row_val = quant_lf_rect.row(y);
            let quant_row_x = input[1].row(y >> frame_header.vshift(0));
            let quant_row_y = input[0].row(y >> frame_header.vshift(1));
            let quant_row_b = input[2].row(y >> frame_header.vshift(2));
            for x in 0..r.size.0 {
                let bucket_x = bctx.lf_thresholds[0]
                    .iter()
                    .filter(|&t| quant_row_x[x >> frame_header.hshift(0)] > *t)
                    .count();
                let bucket_y = bctx.lf_thresholds[1]
                    .iter()
                    .filter(|&t| quant_row_y[x >> frame_header.hshift(1)] > *t)
                    .count();
                let bucket_b = bctx.lf_thresholds[2]
                    .iter()
                    .filter(|&t| quant_row_b[x >> frame_header.hshift(2)] > *t)
                    .count();
                let mut bucket = bucket_x;
                bucket *= bctx.lf_thresholds[2].len() + 1;
                bucket += bucket_b;
                bucket *= bctx.lf_thresholds[1].len() + 1;
                bucket += bucket_y;
                qlf_row_val[x] = bucket as u8;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn decode_vardct_lf(
    group: usize,
    frame_header: &FrameHeader,
    image_metadata: &ImageMetadata,
    global_tree: &Option<GlobalTree>,
    color_correlation_params: &ColorCorrelationParams,
    quant_params: &QuantizerParams,
    lf_quant: &LfQuantFactors,
    bctx: &BlockContextMap,
    lf_image: &mut [Image<f32>; 3],
    quant_lf: &mut Image<u8>,
    br: &mut BitReader,
    memory_tracker: &MemoryTracker,
    limits: TransformLimits,
) -> Result<()> {
    let extra_precision = br.read(2)?;
    debug!(?extra_precision);
    let mul = 1.0 / (1 << extra_precision) as f32;
    let stream_id = ModularStreamId::VarDCTLF(group).get_id(frame_header);
    debug!(?stream_id);
    let r = frame_header.lf_group_rect(group);
    debug!(?r);
    let shrink_rect = |size: (usize, usize), c| {
        (
            size.0 >> frame_header.hshift(c),
            size.1 >> frame_header.vshift(c),
        )
    };
    let mut buffers = [
        ModularChannel::new(shrink_rect(r.size, 1), image_metadata.bit_depth)?,
        ModularChannel::new(shrink_rect(r.size, 0), image_metadata.bit_depth)?,
        ModularChannel::new(shrink_rect(r.size, 2), image_metadata.bit_depth)?,
    ];
    decode_modular_subbitstream(
        buffers.iter_mut().collect(),
        stream_id,
        None,
        global_tree,
        br,
        memory_tracker,
        limits,
    )?;
    let lf_rects = if frame_header.is444() {
        let [lf0, lf1, lf2] = lf_image;
        [
            lf0.get_rect_mut(r),
            lf1.get_rect_mut(r),
            lf2.get_rect_mut(r),
        ]
    } else {
        let [lf0, lf1, lf2] = lf_image;
        [
            lf0.get_rect_mut(Rect {
                origin: (
                    r.origin.0 >> frame_header.hshift(0),
                    r.origin.1 >> frame_header.vshift(0),
                ),
                size: (
                    r.size.0 >> frame_header.hshift(0),
                    r.size.1 >> frame_header.vshift(0),
                ),
            }),
            lf1.get_rect_mut(Rect {
                origin: (
                    r.origin.0 >> frame_header.hshift(1),
                    r.origin.1 >> frame_header.vshift(1),
                ),
                size: (
                    r.size.0 >> frame_header.hshift(1),
                    r.size.1 >> frame_header.vshift(1),
                ),
            }),
            lf2.get_rect_mut(Rect {
                origin: (
                    r.origin.0 >> frame_header.hshift(2),
                    r.origin.1 >> frame_header.vshift(2),
                ),
                size: (
                    r.size.0 >> frame_header.hshift(2),
                    r.size.1 >> frame_header.vshift(2),
                ),
            }),
        ]
    };
    let quant_lf_rect = quant_lf.get_rect_mut(r);
    dequant_lf(
        r,
        lf_rects,
        quant_lf_rect,
        [&buffers[0].data, &buffers[1].data, &buffers[2].data],
        color_correlation_params,
        quant_params,
        lf_quant,
        mul,
        frame_header,
        bctx,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn decode_hf_metadata(
    group: usize,
    frame_header: &FrameHeader,
    image_metadata: &ImageMetadata,
    global_tree: &Option<GlobalTree>,
    hf_meta: &mut HfMetadata,
    br: &mut BitReader,
    memory_tracker: &MemoryTracker,
    limits: TransformLimits,
) -> Result<()> {
    let r = frame_header.lf_group_rect(group);
    let cr = Rect {
        origin: (r.origin.0 >> 3, r.origin.1 >> 3),
        size: (r.size.0.div_ceil(8), r.size.1.div_ceil(8)),
    };
    let ytox_rect = hf_meta.ytox_map.get_rect_mut(cr);
    let ytob_rect = hf_meta.ytob_map.get_rect_mut(cr);
    let transform_rect = hf_meta.transform_map.get_rect_mut(r);
    let raw_quant_rect = hf_meta.raw_quant_map.get_rect_mut(r);
    let epf_rect = hf_meta.epf_map.get_rect_mut(r);
    let used = decode_hf_metadata_into_rects(
        group,
        frame_header,
        image_metadata,
        global_tree,
        r,
        cr,
        ytox_rect,
        ytob_rect,
        transform_rect,
        raw_quant_rect,
        epf_rect,
        br,
        memory_tracker,
        limits,
    )?;
    hf_meta.used_hf_types |= used;
    Ok(())
}

/// Inner implementation that writes to pre-computed rects.
/// Returns the `used_hf_types` bitmask for the caller to merge.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_hf_metadata_into_rects(
    group: usize,
    frame_header: &FrameHeader,
    image_metadata: &ImageMetadata,
    global_tree: &Option<GlobalTree>,
    r: Rect,
    cr: Rect,
    mut ytox_map_rect: ImageRectMut<'_, i8>,
    mut ytob_map_rect: ImageRectMut<'_, i8>,
    mut transform_map_rect: ImageRectMut<'_, u8>,
    mut raw_quant_map_rect: ImageRectMut<'_, i32>,
    mut epf_map_rect: ImageRectMut<'_, u8>,
    br: &mut BitReader,
    memory_tracker: &MemoryTracker,
    limits: TransformLimits,
) -> Result<u32> {
    let stream_id = ModularStreamId::LFMeta(group).get_id(frame_header);
    debug!(?stream_id);
    debug!(?r);
    let upper_bound = r.size.0 * r.size.1;
    let count_num_bits = upper_bound.ceil_log2();
    let count: usize = br.read(count_num_bits)? as usize + 1;
    debug!(?count);
    let mut buffers = [
        ModularChannel::new_with_shift(cr.size, Some((3, 3)), image_metadata.bit_depth)?,
        ModularChannel::new_with_shift(cr.size, Some((3, 3)), image_metadata.bit_depth)?,
        ModularChannel::new((count, 2), image_metadata.bit_depth)?,
        ModularChannel::new(r.size, image_metadata.bit_depth)?,
    ];
    decode_modular_subbitstream(
        buffers.iter_mut().collect(),
        stream_id,
        None,
        global_tree,
        br,
        memory_tracker,
        limits,
    )?;
    let ytox_image = &buffers[0].data;
    let ytob_image = &buffers[1].data;
    let i8min: i32 = i8::MIN.into();
    let i8max: i32 = i8::MAX.into();
    for y in 0..cr.size.1 {
        let row_in_x = ytox_image.row(y);
        let row_in_b = ytob_image.row(y);
        let row_out_x = ytox_map_rect.row(y);
        let row_out_b = ytob_map_rect.row(y);
        for x in 0..cr.size.0 {
            row_out_x[x] = row_in_x[x].clamp(i8min, i8max) as i8;
            row_out_b[x] = row_in_b[x].clamp(i8min, i8max) as i8;
        }
    }
    let transform_image = &buffers[2].data;
    let epf_image = &buffers[3].data;
    let mut num: usize = 0;
    let mut used_hf_types: u32 = 0;
    for y in 0..r.size.1 {
        let epf_row_in = epf_image.row(y);
        let epf_row_out = epf_map_rect.row(y);
        for x in 0..r.size.0 {
            let epf_val = epf_row_in[x];
            if !(0..8).contains(&epf_val) {
                return Err(at!(Error::InvalidEpfValue(epf_val)));
            }
            epf_row_out[x] = epf_val as u8;
            if transform_map_rect.row(y)[x] != HfTransformType::INVALID_TRANSFORM {
                continue;
            }
            if num >= count {
                return Err(at!(Error::InvalidVarDCTTransformMap));
            }
            let raw_transform = transform_image.row(0)[num];
            let raw_quant = 1 + transform_image.row(1)[num].clamp(0, 255);
            // Not `ok_or`: that builds (and drops) the error for every block.
            let Some(transform_type) = HfTransformType::from_usize(raw_transform as usize) else {
                return Err(at!(Error::InvalidVarDCTTransform(raw_transform as usize)));
            };
            used_hf_types |= 1 << raw_transform;
            let cx = covered_blocks_x(transform_type) as usize;
            let cy = covered_blocks_y(transform_type) as usize;
            if cx == 1 && cy == 1 {
                // A single block: in bounds, and its only cell was checked
                // empty above, so the multi-block checks below always pass.
                transform_map_rect.row(y)[x] = raw_transform as u8 + 128;
                raw_quant_map_rect.row(y)[x] = raw_quant;
                num += 1;
                continue;
            }
            if (cx > 1 || cy > 1) && !frame_header.is444() {
                return Err(at!(Error::InvalidBlockSizeForChromaSubsampling));
            }
            let next_group = ((x / 32 + 1) * 32, (y / 32 + 1) * 32);
            if x + cx > min(r.size.0, next_group.0) || y + cy > min(r.size.1, next_group.1) {
                return Err(at!(Error::HFBlockOutOfBounds));
            }
            // A tall block placed on an earlier row can reach into this row
            // to the right of `x`; a wide block here must not overwrite it.
            // libjxl rejects overlapping blocks. Upstream jxl-rs 895d743.
            for iy in 0..cy {
                if transform_map_rect.row(y + iy)[x..x + cx]
                    .iter()
                    .any(|&t| t != HfTransformType::INVALID_TRANSFORM)
                {
                    return Err(at!(Error::InvalidVarDCTTransformMap));
                }
            }
            let transform_id = raw_transform as u8;
            for iy in 0..cy {
                for ix in 0..cx {
                    transform_map_rect.row(y + iy)[x + ix] = if iy == 0 && ix == 0 {
                        transform_id + 128 // Set highest bit to signal first block.
                    } else {
                        transform_id
                    };
                    raw_quant_map_rect.row(y + iy)[x + ix] = raw_quant;
                }
            }
            num += 1;
        }
    }
    Ok(used_hf_types)
}
