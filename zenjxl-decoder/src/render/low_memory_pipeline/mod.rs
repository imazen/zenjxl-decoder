// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![allow(clippy::needless_range_loop)]

#[cfg(not(feature = "std"))]
use alloc::{boxed::Box, vec, vec::Vec};
use core::any::Any;
#[cfg(feature = "threads")]
use std::sync::PoisonError;

use row_buffers::RowBuffer;

use crate::api::JxlOutputBuffer;
use crate::error::Result;
use crate::image::{DataTypeTag, Image, ImageDataType, OwnedRawImage, Rect};
use crate::render::MAX_BORDER;
use crate::render::buffer_splitter::{BufferSplitter, SaveStageBufferInfo};
use crate::render::internal::Stage;
use crate::render::low_memory_pipeline::group_scheduler::{FullReadiness, InputBuffer};
use crate::util::{ShiftRightCeil, tracing_wrappers::*};

use super::RenderPipeline;
use super::internal::{RenderPipelineShared, RunInOutStage, RunInPlaceStage};

pub(crate) mod group_scheduler;
mod helpers;
pub(crate) mod render_group;
pub(crate) mod row_buffers;
mod run_stage;
mod save;

/// Per-thread mutable state used during group rendering.
/// Extracting this from LowMemoryRenderPipeline enables parallel rendering
/// with multiple GroupRenderContexts sharing the same immutable pipeline data.
pub(crate) struct GroupRenderContext {
    pub(super) row_buffers: Vec<Vec<RowBuffer>>,
    pub(super) local_states: Vec<Option<Box<dyn Any + Send>>>,
}

/// Factory for creating `GroupRenderContext` from any thread.
/// Captures only `Sync` data (row buffer dimensions + stage definitions).
#[cfg(feature = "threads")]
pub(crate) struct ContextFactory<'a> {
    row_buffer_template: &'a [Vec<RowBuffer>],
    shared: &'a RenderPipelineShared<RowBuffer>,
}

/// A pool of `GroupRenderContext`s shared by the rayon leaves of one render
/// phase: a leaf takes one context (creating it only when the pool is empty)
/// and hands it back when it finishes, so at most one context per
/// concurrently running leaf is ever allocated instead of one per leaf.
/// rayon's `*_init` adapters run their init closure once per leaf, and with
/// work stealing a 100-group image can produce ~100 leaves, i.e. ~100
/// freshly allocated (and page-faulted) sets of row buffers per decode.
#[cfg(feature = "threads")]
pub(crate) struct ContextPool<'a> {
    factory: ContextFactory<'a>,
    pool: std::sync::Mutex<Vec<GroupRenderContext>>,
}

#[cfg(feature = "threads")]
impl<'a> ContextPool<'a> {
    pub(crate) fn new(factory: ContextFactory<'a>) -> Self {
        Self {
            factory,
            pool: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Takes a context from the pool, creating one if none is idle.
    pub(crate) fn take(&self) -> Result<PooledContext<'_>> {
        let idle = self
            .pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop();
        let ctx = match idle {
            Some(ctx) => ctx,
            None => self.factory.create(1)?,
        };
        Ok(PooledContext {
            ctx: Some(ctx),
            pool: &self.pool,
        })
    }
}

/// A context borrowed from a [`ContextPool`]; returned on drop.
#[cfg(feature = "threads")]
pub(crate) struct PooledContext<'p> {
    ctx: Option<GroupRenderContext>,
    pool: &'p std::sync::Mutex<Vec<GroupRenderContext>>,
}

#[cfg(feature = "threads")]
impl PooledContext<'_> {
    pub(crate) fn get_mut(&mut self) -> &mut GroupRenderContext {
        self.ctx.as_mut().expect("context present until drop")
    }
}

#[cfg(feature = "threads")]
impl Drop for PooledContext<'_> {
    fn drop(&mut self) {
        // Rendering may have unwound with partially updated stage state.
        if !std::thread::panicking()
            && let Some(ctx) = self.ctx.take()
        {
            self.pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(ctx);
        }
    }
}

#[cfg(feature = "threads")]
impl ContextFactory<'_> {
    pub(crate) fn create(&self, thread_index: usize) -> Result<GroupRenderContext> {
        let row_buffers = self
            .row_buffer_template
            .iter()
            .map(|stage_bufs| {
                stage_bufs
                    .iter()
                    .map(|buf| buf.new_like())
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;

        let local_states = self
            .shared
            .stages
            .iter()
            .map(|x| x.init_local_state(thread_index))
            .collect::<Result<Vec<_>>>()?;

        Ok(GroupRenderContext {
            row_buffers,
            local_states,
        })
    }
}

/// Zero-lock 3x3 neighbourhood snapshot of inline-decoded group inputs.
#[cfg(feature = "threads")]
#[derive(Clone, Copy)]
pub(crate) struct InlineNeighbours<'a> {
    pub(crate) groups: (usize, usize),
    pub(crate) center: (usize, usize),
    pub(crate) slots: [Option<&'a InputBuffer>; 9],
}

#[cfg(feature = "threads")]
impl<'a> InlineNeighbours<'a> {
    #[inline]
    fn get(&self, g: usize) -> Option<&'a InputBuffer> {
        let gx = g % self.groups.0;
        let gy = g / self.groups.0;
        let dx = gx as isize - self.center.0 as isize;
        let dy = gy as isize - self.center.1 as isize;
        if (-1..=1).contains(&dx) && (-1..=1).contains(&dy) {
            self.slots[((dy + 1) * 3 + (dx + 1)) as usize]
        } else {
            None
        }
    }
}

/// Immutable view of pipeline data needed during rendering.
/// Bundles all read-only references so render functions can operate
/// without borrowing the entire pipeline.
pub(crate) struct PipelineReadView<'a> {
    pub(super) shared: &'a RenderPipelineShared<RowBuffer>,
    pub(in crate::render::low_memory_pipeline) input_buffers: &'a [InputBuffer],
    pub(super) stage_input_buffer_index: &'a [Vec<(usize, usize)>],
    pub(super) downsampling_for_stage: &'a [(usize, usize)],
    pub(super) stage_output_border_pixels: &'a [(usize, usize)],
    pub(super) input_border_pixels: &'a [(usize, usize)],
    pub(super) border_size: (usize, usize),
    pub(super) opaque_alpha_buffers: &'a [Option<RowBuffer>],
    pub(super) sorted_buffer_indices: &'a [Vec<(usize, usize, usize)>],
    /// A group whose input is read from here instead of `input_buffers`
    /// (see [`Self::render_group_with_data`]).
    pub(super) own_group: Option<(usize, &'a InputBuffer)>,
    /// Neighbourhood inputs read instead of `input_buffers` (see
    /// [`Self::with_neighbours`]).
    #[cfg(feature = "threads")]
    pub(super) group_inputs: Option<InlineNeighbours<'a>>,
}

impl<'a> PipelineReadView<'a> {
    /// The input buffers of group `g`.
    #[inline]
    pub(super) fn input_buffer(&self, g: usize) -> &'a InputBuffer {
        if let Some((own, buf)) = self.own_group
            && own == g
        {
            return buf;
        }
        #[cfg(feature = "threads")]
        if let Some(neighbours) = self.group_inputs {
            return neighbours
                .get(g)
                .expect("a group is rendered only after its neighbours are decoded");
        }
        &self.input_buffers[g]
    }

    /// This view, reading a group's 3x3 neighbourhood inputs from `neighbours`
    /// instead of the pipeline.
    #[cfg(feature = "threads")]
    pub(crate) fn with_neighbours(&self, neighbours: InlineNeighbours<'a>) -> Self {
        Self {
            group_inputs: Some(neighbours),
            ..*self
        }
    }

    /// An input buffer holding `data` as the colour channels.
    #[cfg(feature = "threads")]
    pub(crate) fn input_buffer_with_data(&self, data: [OwnedRawImage; 3]) -> InputBuffer {
        let mut buf = InputBuffer::new(self.shared.num_channels());
        for (c, img) in data.into_iter().enumerate() {
            buf.data[c] = Some(img);
        }
        buf
    }

    /// Renders `item` of group `g` from `data` (its colour channels), which
    /// is not stored in the pipeline. Requires
    /// [`LowMemoryRenderPipeline::one_shot_work_items`], and neighbours'
    /// inputs through [`Self::with_group_inputs`] when the render reads them.
    #[cfg(feature = "threads")]
    pub(crate) fn render_group_with_data(
        &self,
        ctx: &mut GroupRenderContext,
        g: usize,
        data: &InputBuffer,
        item: &group_scheduler::RenderWorkItem,
        buffers: &mut [Option<JxlOutputBuffer>],
    ) -> Result<()> {
        let view = PipelineReadView {
            own_group: Some((g, data)),
            ..*self
        };
        render_group::render(ctx, &view, (item.gx, item.gy), item.image_area, buffers)
    }

    /// Direct fast path for single-stage Modular RGB8 save: reads directly
    /// from the caller's three decoded `Image<i32>` planes without allocating
    /// a `GroupRenderContext` or wrapping in `InputBuffer`. Returns `true` if
    /// the pipeline is a direct Modular RGB8 save and handled `item`.
    #[cfg(feature = "threads")]
    pub(crate) fn render_direct_modular_rgb8(
        &self,
        planes: [&crate::image::Image<i32>; 3],
        item: &group_scheduler::RenderWorkItem,
        buffers: &mut [Option<JxlOutputBuffer>],
    ) -> bool {
        if let [Stage::Save(save)] = self.shared.stages.as_slice()
            && save.direct_modular_rgb8
        {
            if let Some(output) = buffers[save.output_buffer_index].as_mut() {
                let group_dim = 1 << self.shared.log_group_size;
                let start_x = item.image_area.origin.0 - item.gx * group_dim;
                let end_x = start_x + item.image_area.size.0;
                let start_y = item.image_area.origin.1 - item.gy * group_dim;
                for y in 0..item.image_area.size.1 {
                    let rows = planes.map(|plane| &plane.row(start_y + y)[start_x..end_x]);
                    save::store_modular_rgb8(rows, output.row_mut(y));
                }
            }
            return true;
        }
        false
    }
}

pub struct LowMemoryRenderPipeline {
    shared: RenderPipelineShared<RowBuffer>,
    input_buffers: Vec<InputBuffer>,
    render_ctx: GroupRenderContext,
    save_buffer_info: Vec<Option<SaveStageBufferInfo>>,
    // The input buffer that each channel of each stage should use.
    // This is indexed both by stage index (0 corresponds to input data, 1 to stage[0], etc) and by
    // index *of those channels that are used*.
    stage_input_buffer_index: Vec<Vec<(usize, usize)>>,
    // Tracks whether we already rendered the padding around the core frame (if any).
    padding_was_rendered: bool,
    // The amount of pixels that each stage needs to *output* around the current group to
    // run future stages correctly.
    stage_output_border_pixels: Vec<(usize, usize)>,
    // The amount of pixels that we need to read (for every channel) in non-edge groups to run all
    // stages correctly.
    input_border_pixels: Vec<(usize, usize)>,
    // Size of the border, in image (i.e. non-downsampled) pixels.
    border_size: (usize, usize),
    // For every stage, the downsampling level of *any* channel that the stage uses at that point.
    // Note that this must be equal across all the used channels.
    downsampling_for_stage: Vec<(usize, usize)>,
    // Pre-filled opaque alpha buffers for stages that need fill_opaque_alpha.
    // Indexed by stage index; None if stage doesn't need alpha fill.
    opaque_alpha_buffers: Vec<Option<RowBuffer>>,
    // Sorted indices to call get_distinct_indices.
    sorted_buffer_indices: Vec<Vec<(usize, usize, usize)>>,
    // For each channel and the 3 kinds of buffers (center / topbottom / leftright), buffers that
    // could be reused to store group data for that channel.
    // Indexed by [3*channel] = center, [3*channel+1] = topbottom, [3*channel+2] = leftright.
    scratch_channel_buffers: Vec<Vec<OwnedRawImage>>,
    /// Group inputs released past `group_scratch_buffers_limit`, drained by
    /// `take_recycled_inputs`; at most `recycled_inputs_capacity` are kept.
    recycled_inputs: Vec<OwnedRawImage>,
    recycled_inputs_capacity: usize,
    // When true, render_with_new_group skips border recycling (only recycles center data).
    // Used during the final re-render pass to keep all groups' is_ready=true so that
    // sequential processing produces the same readiness masks as the parallel path.
    skip_border_recycling: bool,
    // When true, set_buffer_for_group stores data but skips rendering.
    // Used during the final re-render to fill all groups before the two-pass render.
    store_only: bool,
}

impl RenderPipeline for LowMemoryRenderPipeline {
    fn take_recycled_inputs(&mut self) -> Vec<OwnedRawImage> {
        core::mem::take(&mut self.recycled_inputs)
    }

    #[cfg(feature = "threads")]
    fn set_recycled_inputs_capacity(&mut self, capacity: usize) {
        self.recycled_inputs_capacity = capacity;
    }

    type Buffer = RowBuffer;

    fn new_from_shared(shared: RenderPipelineShared<Self::Buffer>) -> Result<Self> {
        let mut input_buffers = vec![];
        let nc = shared.num_channels();
        for _ in 0..shared.group_chan_complete.len() {
            input_buffers.push(InputBuffer::new(nc));
        }
        let mut previous_inout: Vec<_> = (0..nc).map(|x| (0usize, x)).collect();
        let mut stage_input_buffer_index = vec![];
        let mut next_border_and_cur_downsample = vec![vec![]];

        for ci in shared.channel_info[0].iter() {
            next_border_and_cur_downsample[0].push((0, ci.downsample));
        }

        // For each stage, compute in which stage its input was buffered (the previous InOut
        // stage). Also, compute for each InOut stage and channel the border with which the stage
        // output is used; this will used to allocate buffers of the correct size.
        for (i, stage) in shared.stages.iter().enumerate() {
            stage_input_buffer_index.push(previous_inout.clone());
            next_border_and_cur_downsample.push(vec![]);
            if let Stage::InOut(p) = stage {
                for (chan, (ps, pc)) in previous_inout.iter_mut().enumerate() {
                    if !p.uses_channel(chan) {
                        continue;
                    }
                    next_border_and_cur_downsample[*ps][*pc].0 = p.border().1;
                    *ps = i + 1;
                    *pc = next_border_and_cur_downsample[i + 1].len();
                    next_border_and_cur_downsample[i + 1]
                        .push((0, shared.channel_info[i + 1][chan].downsample));
                }
            }
        }

        // Compute information to be used to compute sub-rects for "save" stages to operate on
        // rects.
        let mut save_buffer_info = vec![];
        'stage: for (i, (s, ci)) in shared
            .stages
            .iter()
            .zip(shared.channel_info.iter())
            .enumerate()
        {
            let Stage::Save(s) = s else {
                continue;
            };
            for (c, ci) in ci.iter().enumerate() {
                if s.uses_channel(c) {
                    let info = SaveStageBufferInfo {
                        downsample: ci.downsample,
                        orientation: s.orientation,
                        byte_size: s.data_format.bytes_per_sample() * s.output_channels(),
                        after_extend: shared.extend_stage_index.is_some_and(|e| i > e),
                    };
                    while save_buffer_info.len() <= s.output_buffer_index {
                        save_buffer_info.push(None);
                    }
                    save_buffer_info[s.output_buffer_index] = Some(info);
                    continue 'stage;
                }
            }
        }

        // Compute the amount of border pixels needed per channel, per stage.
        let mut border_pixels = vec![(0usize, 0usize); nc];
        let mut border_pixels_per_stage = vec![];
        for s in shared.stages.iter().rev() {
            let mut stage_max = (0, 0);
            for (c, bp) in border_pixels.iter_mut().enumerate() {
                if !s.uses_channel(c) {
                    continue;
                }
                stage_max.0 = stage_max.0.max(bp.0);
                stage_max.1 = stage_max.1.max(bp.1);

                bp.0 = bp.0.shrc(s.shift().0) + s.border().0 as usize;
                bp.1 = bp.1.shrc(s.shift().1) + s.border().1 as usize;
            }
            border_pixels_per_stage.push(stage_max);
        }
        border_pixels_per_stage.reverse();

        assert!(
            border_pixels_per_stage
                .first()
                .is_none_or(|b| b.0 <= MAX_BORDER)
        );

        let downsampling_for_stage: Vec<_> = shared
            .stages
            .iter()
            .zip(shared.channel_info.iter())
            .map(|(s, ci)| {
                let dowsamplings: Vec<_> = (0..nc)
                    .filter_map(|c| {
                        if s.uses_channel(c) {
                            Some(ci[c].downsample)
                        } else {
                            None
                        }
                    })
                    .collect();
                for &d in dowsamplings.iter() {
                    assert_eq!(d, dowsamplings[0]);
                }
                (dowsamplings[0].0 as usize, dowsamplings[0].1 as usize)
            })
            .collect();

        // Create opaque alpha buffers for save stages that need fill_opaque_alpha
        let mut opaque_alpha_buffers = vec![];
        for (i, stage) in shared.stages.iter().enumerate() {
            if let Stage::Save(s) = stage {
                if s.fill_opaque_alpha {
                    let (dx, _dy) = downsampling_for_stage[i];
                    let row_len = shared.chunk_size >> dx;
                    let fill_pattern = s.data_format.opaque_alpha_bytes();
                    let buf =
                        RowBuffer::new_filled(s.data_format.data_type(), row_len, &fill_pattern)?;
                    opaque_alpha_buffers.push(Some(buf));
                } else {
                    opaque_alpha_buffers.push(None);
                }
            } else {
                opaque_alpha_buffers.push(None);
            }
        }

        let default_channels: Vec<usize> = (0..nc).collect();
        for (s, ibi) in stage_input_buffer_index.iter_mut().enumerate() {
            let mut filtered = vec![];
            // For SaveStage, use s.channels to get correct output ordering (e.g., BGRA).
            let channels = if let Stage::Save(save_stage) = &shared.stages[s] {
                save_stage.channels.as_slice()
            } else {
                default_channels.as_slice()
            };
            for &c in channels {
                if shared.stages[s].uses_channel(c) {
                    filtered.push(ibi[c]);
                }
            }
            *ibi = filtered;
        }

        let sorted_buffer_indices = (0..shared.stages.len())
            .map(|s| {
                let mut v: Vec<_> = stage_input_buffer_index[s]
                    .iter()
                    .enumerate()
                    .map(|(i, (outer, inner))| (*outer, *inner, i))
                    .collect();
                v.sort();
                v
            })
            .collect();

        let mut border_size = (0, 0);
        for c in 0..nc {
            border_size.0 = border_size
                .0
                .max(border_pixels[c].0 << shared.channel_info[0][c].downsample.0);
            border_size.1 = border_size
                .1
                .max(border_pixels[c].1 << shared.channel_info[0][c].downsample.1);
        }
        for s in 0..shared.stages.len() {
            border_size.0 = border_size
                .0
                .max(border_pixels_per_stage[s].0 << downsampling_for_stage[s].0);
            border_size.1 = border_size
                .1
                .max(border_pixels_per_stage[s].1 << downsampling_for_stage[s].1);
        }

        let mut initial_buffers = vec![];
        for chan in 0..nc {
            initial_buffers.push(RowBuffer::new(
                shared.channel_info[0][chan].ty.unwrap_or(DataTypeTag::U8),
                next_border_and_cur_downsample[0][chan].0 as usize,
                0,
                0,
                // `BufferFiller::fill` writes `xsize + 2 * input_border` pixels,
                // and a rect from `ready_image_area` can be `chunk_size + 2 *
                // border_size` wide, so sizing to `chunk_size` alone runs off
                // the end once the border outgrows `RowBuffer`'s padding (an
                // extra channel with 8x upsampling, border 16, does it).
                (shared.chunk_size + 2 * border_size.0)
                    >> shared.channel_info[0][chan].downsample.0,
            )?);
        }
        let mut row_buffers = vec![initial_buffers];

        // Allocate buffers. Placed after `border_size` is known: row widths
        // include the border on each side (see below).
        for (i, stage) in shared.stages.iter().enumerate() {
            let mut stage_buffers = vec![];
            for (next_y_border, (dsx, _)) in next_border_and_cur_downsample[i + 1].iter() {
                stage_buffers.push(RowBuffer::new(
                    stage.output_type().unwrap(),
                    *next_y_border as usize,
                    stage.shift().1 as usize,
                    stage.shift().0 as usize,
                    // One `process_row_chunk` call can see up to
                    // `chunk_size + 2 * border_size` columns (progressive
                    // decoding with unusual group orders reaches it).
                    (shared.chunk_size + 2 * border_size.0) >> *dsx,
                )?);
            }
            row_buffers.push(stage_buffers);
        }

        let local_states: Vec<_> = shared
            .stages
            .iter()
            .map(|x| x.init_local_state(0)) // Thread index 0 for single-threaded execution
            .collect::<Result<_>>()?;

        Ok(Self {
            input_buffers,
            stage_input_buffer_index,
            render_ctx: GroupRenderContext {
                row_buffers,
                local_states,
            },
            padding_was_rendered: false,
            save_buffer_info,
            stage_output_border_pixels: border_pixels_per_stage,
            border_size,
            input_border_pixels: border_pixels,
            shared,
            downsampling_for_stage,
            opaque_alpha_buffers,
            sorted_buffer_indices,
            scratch_channel_buffers: (0..nc * 3).map(|_| vec![]).collect(),
            recycled_inputs: vec![],
            // A few groups' channels; raised for parallel batches.
            recycled_inputs_capacity: 16,
            skip_border_recycling: false,
            store_only: false,
        })
    }

    #[instrument(skip_all, err)]
    fn get_buffer<T: ImageDataType>(&mut self, channel: usize) -> Result<Image<T>> {
        if let Some(b) = self.maybe_get_scratch_buffer(channel, 0) {
            return Ok(Image::from_raw(b));
        }
        let sz = self.shared.group_size_for_channel(channel, T::DATA_TYPE_ID);
        Image::<T>::new_uninit(sz)
    }

    fn set_buffer_for_group<T: ImageDataType>(
        &mut self,
        channel: usize,
        group_id: usize,
        complete: bool,
        buf: Image<T>,
        buffer_splitter: &mut BufferSplitter,
    ) -> Result<()> {
        if self.shared.channel_is_used[channel] {
            debug!(
                "filling data for group {}, channel {}, using type {:?}",
                group_id,
                channel,
                T::DATA_TYPE_ID,
            );
            let replaced = self.input_buffers[group_id].set_buffer(channel, buf.into_raw());
            self.shared.group_chan_complete[group_id][channel] = complete;
            if let Some(old) = replaced {
                // Replacing a pending buffer (e.g., noise re-sent on a
                // subsequent flush while another channel is still missing, or
                // cascading modular transforms) keeps ready_channels unchanged
                // and does not make the group newly ready.
                self.store_scratch_buffer(channel, 0, old);
                return Ok(());
            }

            if !self.store_only {
                self.render_with_new_group(group_id, buffer_splitter)?;
            }
        }
        Ok(())
    }

    fn check_buffer_sizes(&self, buffers: &mut [Option<JxlOutputBuffer>]) -> Result<()> {
        // Check that buffer sizes are correct.
        let mut size = self.shared.input_size;
        for (i, s) in self.shared.stages.iter().enumerate() {
            match s {
                Stage::Extend(e) => size = e.image_size,
                Stage::Save(s) => {
                    let (dx, dy) = self.downsampling_for_stage[i];
                    s.check_buffer_size(
                        (size.0 >> dx, size.1 >> dy),
                        buffers[s.output_buffer_index].as_ref(),
                    )?
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn render_outside_frame(&mut self, buffer_splitter: &mut BufferSplitter) -> Result<()> {
        if self.shared.extend_stage_index.is_none() || self.padding_was_rendered {
            return Ok(());
        }
        self.padding_was_rendered = true;
        // TODO(veluca): consider pre-computing those strips at pipeline construction and making
        // smaller strips.
        let e = self.shared.extend_stage_index.unwrap();
        let Stage::Extend(e) = &self.shared.stages[e] else {
            unreachable!("extend stage is not an extend stage");
        };
        let frame_end = (
            e.frame_origin.0 + self.shared.input_size.0 as isize,
            e.frame_origin.1 + self.shared.input_size.1 as isize,
        );
        // Split the full image area in 4 strips: left and right of the frame, and above and below.
        // We divide each part further in strips of width self.shared.chunk_size.
        let mut strips = vec![];
        // Above (including left and right)
        if e.frame_origin.1 > 0 {
            let xend = e.image_size.0;
            let yend = (e.frame_origin.1 as usize).min(e.image_size.1);
            for x in (0..xend).step_by(self.shared.chunk_size) {
                let xe = (x + self.shared.chunk_size).min(xend);
                strips.push((x..xe, 0..yend));
            }
        }
        // Below
        if frame_end.1 < e.image_size.1 as isize {
            let ystart = frame_end.1.max(0) as usize;
            let yend = e.image_size.1;
            let xend = e.image_size.0;
            for x in (0..xend).step_by(self.shared.chunk_size) {
                let xe = (x + self.shared.chunk_size).min(xend);
                strips.push((x..xe, ystart..yend));
            }
        }
        // Left
        if e.frame_origin.0 > 0 {
            let ystart = e.frame_origin.1.max(0) as usize;
            let yend = (frame_end.1 as usize).min(e.image_size.1);
            let xend = (e.frame_origin.0 as usize).min(e.image_size.0);
            for x in (0..xend).step_by(self.shared.chunk_size) {
                let xe = (x + self.shared.chunk_size).min(xend);
                strips.push((x..xe, ystart..yend));
            }
        }
        // Right
        if frame_end.0 < e.image_size.0 as isize {
            let xstart = frame_end.0.max(0) as usize;
            let xend = e.image_size.0;
            let ystart = e.frame_origin.1.max(0) as usize;
            let yend = (frame_end.1 as usize).min(e.image_size.1);
            for x in (xstart..xend).step_by(self.shared.chunk_size) {
                let xe = (x + self.shared.chunk_size).min(xend);
                strips.push((x..xe, ystart..yend));
            }
        }
        let full_image_size = e.image_size;
        for (xrange, yrange) in strips {
            let rect_to_render = Rect {
                origin: (xrange.start, yrange.start),
                size: (xrange.clone().count(), yrange.clone().count()),
            };
            if rect_to_render.size.0 == 0 || rect_to_render.size.1 == 0 {
                continue;
            }
            let mut local_buffers = buffer_splitter.get_local_buffers(
                &self.save_buffer_info,
                rect_to_render,
                true,
                full_image_size,
                full_image_size,
                (0, 0),
            );
            let view = PipelineReadView {
                shared: &self.shared,
                input_buffers: &self.input_buffers,
                stage_input_buffer_index: &self.stage_input_buffer_index,
                downsampling_for_stage: &self.downsampling_for_stage,
                stage_output_border_pixels: &self.stage_output_border_pixels,
                input_border_pixels: &self.input_border_pixels,
                border_size: self.border_size,
                opaque_alpha_buffers: &self.opaque_alpha_buffers,
                sorted_buffer_indices: &self.sorted_buffer_indices,
                own_group: None,
                #[cfg(feature = "threads")]
                group_inputs: None,
            };
            render_group::render_outside(
                &mut self.render_ctx,
                &view,
                xrange,
                yrange,
                &mut local_buffers,
            )?;
        }
        Ok(())
    }

    fn mark_group_to_rerender(&mut self, g: usize) {
        self.input_buffers[g].is_ready = false;
    }

    fn box_inout_stage<S: super::RenderPipelineInOutStage + Send + Sync>(
        stage: S,
    ) -> Box<dyn RunInOutStage<Self::Buffer> + Send + Sync> {
        Box::new(stage)
    }

    fn box_inplace_stage<S: super::RenderPipelineInPlaceStage + Send + Sync>(
        stage: S,
    ) -> Box<dyn RunInPlaceStage<Self::Buffer> + Send + Sync> {
        Box::new(stage)
    }

    fn used_channel_mask(&self) -> &[bool] {
        &self.shared.channel_is_used
    }

    fn needs_border_rendering(&self) -> bool {
        self.border_size != (0, 0)
    }

    fn prepare_final_rerender(&mut self) {
        let num_groups = self.input_buffers.len();
        for g in 0..num_groups {
            self.input_buffers[g].is_ready = false;
            self.input_buffers[g].num_completed_groups_3x3 = 0;
            self.input_buffers[g].ready_channels = 0;
            // Recycle all existing buffers so fresh data is stored.
            for c in 0..self.input_buffers[g].data.len() {
                if let Some(b) = core::mem::take(&mut self.input_buffers[g].data[c]) {
                    self.store_scratch_buffer(c, 0, b);
                }
                if let Some(b) = core::mem::take(&mut self.input_buffers[g].topbottom[c]) {
                    self.store_scratch_buffer(c, 1, b);
                }
                if let Some(b) = core::mem::take(&mut self.input_buffers[g].leftright[c]) {
                    self.store_scratch_buffer(c, 2, b);
                }
            }
        }
        // Store-only mode: set_buffer_for_group stores data without rendering.
        self.store_only = true;
        self.skip_border_recycling = true;
    }

    fn render_all_groups_full_readiness(
        &mut self,
        buffer_splitter: &mut BufferSplitter,
    ) -> Result<()> {
        let num_groups = self.shared.group_count.0 * self.shared.group_count.1;

        // Pass 1: Extract borders for ALL groups, setting is_ready=true.
        // This mirrors the parallel path's extract_borders phase — all groups
        // become ready before any readiness masks are computed.
        for g in 0..num_groups {
            let _ = self.prepare_group(g)?;
            // Work items are discarded — they reflect partial readiness since
            // later groups aren't ready yet. We recompute with full readiness
            // in Pass 2.
        }

        // Pass 2: All groups now have is_ready=true and borders extracted.
        // Compute work items with full readiness masks and render.
        let is_ready: Vec<bool> = self.input_buffers.iter().map(|b| b.is_ready).collect();
        for g in 0..num_groups {
            let items = group_scheduler::compute_work_items(
                g,
                &is_ready,
                &self.shared,
                self.border_size,
                FullReadiness::Some(true),
            )?;
            if items.is_empty() {
                continue;
            }

            let (origin, size) = if let Some(e) = self.shared.extend_stage_index {
                let Stage::Extend(e) = &self.shared.stages[e] else {
                    unreachable!("extend stage is not an extend stage");
                };
                (e.frame_origin, e.image_size)
            } else {
                ((0, 0), self.shared.input_size)
            };

            {
                let view = PipelineReadView {
                    shared: &self.shared,
                    input_buffers: &self.input_buffers,
                    stage_input_buffer_index: &self.stage_input_buffer_index,
                    downsampling_for_stage: &self.downsampling_for_stage,
                    stage_output_border_pixels: &self.stage_output_border_pixels,
                    input_border_pixels: &self.input_border_pixels,
                    border_size: self.border_size,
                    opaque_alpha_buffers: &self.opaque_alpha_buffers,
                    sorted_buffer_indices: &self.sorted_buffer_indices,
                    own_group: None,
                    #[cfg(feature = "threads")]
                    group_inputs: None,
                };
                let ctx = &mut self.render_ctx;
                let save_buffer_info = &self.save_buffer_info;

                for item in &items {
                    let mut local_buffers = buffer_splitter.get_local_buffers(
                        save_buffer_info,
                        item.image_area,
                        false,
                        view.shared.input_size,
                        size,
                        origin,
                    );
                    render_group::render(
                        ctx,
                        &view,
                        (item.gx, item.gy),
                        item.image_area,
                        &mut local_buffers,
                    )?;
                }
            }

            self.recycle_group_buffers(g, false);
        }

        Ok(())
    }

    fn finish_final_rerender(&mut self) {
        self.store_only = false;
        self.skip_border_recycling = false;
        self.recycle_all_borders();
    }
}

#[cfg(test)]
impl LowMemoryRenderPipeline {
    pub(super) fn stages(&self) -> &[Stage<RowBuffer>] {
        &self.shared.stages
    }
}

/// Methods for the parallel rendering path.
#[cfg(feature = "threads")]
impl LowMemoryRenderPipeline {
    /// Returns the pixel buffer size for a channel (used for parallel allocation).
    pub(crate) fn pixel_buffer_size(&self, channel: usize) -> (usize, usize) {
        self.shared
            .group_size_for_channel(channel, crate::image::DataTypeTag::F32)
    }

    /// Returns true if a buffer has already been stored for this channel/group.
    pub(crate) fn has_buffer(&self, channel: usize, group_id: usize) -> bool {
        self.input_buffers[group_id].has_buffer(channel)
    }

    /// Stores a buffer for a group/channel without triggering rendering.
    pub(crate) fn store_buffer_only<T: ImageDataType>(
        &mut self,
        channel: usize,
        group_id: usize,
        complete: bool,
        buf: Image<T>,
    ) {
        if let Some(old) = self.input_buffers[group_id].set_buffer(channel, buf.into_raw()) {
            self.store_scratch_buffer(channel, 0, old);
        }
        self.shared.group_chan_complete[group_id][channel] = complete;
    }

    /// Creates a PipelineReadView borrowing the immutable state.
    pub(crate) fn read_view(&self) -> PipelineReadView<'_> {
        PipelineReadView {
            shared: &self.shared,
            input_buffers: &self.input_buffers,
            stage_input_buffer_index: &self.stage_input_buffer_index,
            downsampling_for_stage: &self.downsampling_for_stage,
            stage_output_border_pixels: &self.stage_output_border_pixels,
            input_border_pixels: &self.input_border_pixels,
            border_size: self.border_size,
            opaque_alpha_buffers: &self.opaque_alpha_buffers,
            sorted_buffer_indices: &self.sorted_buffer_indices,
            own_group: None,
            #[cfg(feature = "threads")]
            group_inputs: None,
        }
    }

    /// The work items of every group of a one-shot decode, for rendering
    /// each group during the decode with
    /// [`PipelineReadView::render_group_with_data`]: only the three colour
    /// channels are used and no padding around the frame is rendered. The
    /// flag says whether a group's render reads its neighbours' pixels.
    #[cfg(feature = "threads")]
    #[allow(clippy::type_complexity)]
    pub(crate) fn one_shot_work_items(
        &self,
    ) -> Result<Option<(Vec<group_scheduler::RenderWorkItem>, bool)>> {
        if self.shared.num_used_channels() != 3
            || (0..3).any(|c| !self.shared.channel_is_used[c])
            || self.shared.extend_stage_index.is_some()
        {
            return Ok(None);
        }
        let mut items = Vec::with_capacity(self.input_buffers.len());
        for g in 0..self.input_buffers.len() {
            items.extend(group_scheduler::compute_work_items(
                g,
                &[],
                &self.shared,
                self.border_size,
                FullReadiness::Some(true),
            )?);
        }
        Ok(Some((items, self.border_size != (0, 0))))
    }

    /// Records group `g` as rendered by
    /// [`PipelineReadView::render_group_with_data`]:
    /// the state its stores and rendering would have left.
    #[cfg(feature = "threads")]
    pub(crate) fn mark_rendered_with_data(&mut self, g: usize, complete: bool) {
        for c in self.shared.group_chan_complete[g].iter_mut() {
            *c = complete;
        }
        self.input_buffers[g].is_ready = true;
    }

    /// Returns the frame origin and full image size from the extend stage,
    /// or defaults for non-extend pipelines.
    pub(crate) fn extend_origin_size(&self) -> ((isize, isize), (usize, usize)) {
        if let Some(e) = self.shared.extend_stage_index {
            let Stage::Extend(e) = &self.shared.stages[e] else {
                unreachable!("extend stage is not an extend stage");
            };
            (e.frame_origin, e.image_size)
        } else {
            ((0, 0), self.shared.input_size)
        }
    }

    /// Returns a factory that can create GroupRenderContexts from any thread.
    /// The returned factory is Send + Sync (captures only Sync data).
    pub(crate) fn context_factory(&self) -> ContextFactory<'_> {
        ContextFactory {
            row_buffer_template: &self.render_ctx.row_buffers,
            shared: &self.shared,
        }
    }

    /// Returns the save buffer info for computing output sub-views.
    pub(crate) fn save_buffer_info(&self) -> &[Option<SaveStageBufferInfo>] {
        &self.save_buffer_info
    }

    /// Returns the input (frame) size.
    pub(crate) fn input_size(&self) -> (usize, usize) {
        self.shared.input_size
    }

    /// Prepares all groups that have all channels ready, in parallel.
    ///
    /// Phase 1 (parallel): Extracts border data for each ready group.
    ///   Border extraction is per-group with no cross-group reads, so it
    ///   can safely run in parallel. Skips the scratch buffer pool (allocates
    ///   fresh if needed) for thread safety. Does NOT set is_ready.
    ///
    /// Phase 2 (serial): Sets is_ready and emits work items, in group index order.
    ///   The is_ready flag is set here so that the 3×3 readiness mask reflects
    ///   serial ordering, preserving the non-overlapping work-item guarantee.
    ///
    /// Returns the collected work items and a list of `(group_id, has_items)` pairs
    /// for the caller to build render-info.
    #[allow(clippy::type_complexity)]
    pub(crate) fn prepare_groups_parallel(
        &mut self,
        skip_border_copy: bool,
    ) -> Result<(Vec<group_scheduler::RenderWorkItem>, Vec<(usize, bool)>)> {
        use group_scheduler::extract_borders;

        let shared = &self.shared;
        let border_size = self.border_size;

        if skip_border_copy {
            // Fast path: no border data to copy. Just check ready_channels
            // and mark is_ready sequentially — each check is ~10ns, so rayon
            // dispatch overhead would dominate for hundreds of groups.
            let num_used = shared.num_used_channels();
            let mut extracted_groups = Vec::with_capacity(self.input_buffers.len());
            for (g, buf) in self.input_buffers.iter_mut().enumerate() {
                if buf.ready_channels == num_used {
                    buf.ready_channels = 0;
                    buf.is_ready = true;
                    extracted_groups.push(g);
                }
            }
            let bs = self.border_size;
            let mut items = Vec::with_capacity(extracted_groups.len());
            let mut group_has_items = Vec::with_capacity(extracted_groups.len());
            // Full readiness is common in one-shot mode.
            let full_readiness = self.input_buffers.iter().all(|b| b.is_ready);
            let whole_image = extracted_groups.len() == self.input_buffers.len();
            if full_readiness {
                for &g in &extracted_groups {
                    let empty_ready = []; // unused with full_readiness=true
                    let group_items = group_scheduler::compute_work_items(
                        g,
                        &empty_ready,
                        shared,
                        bs,
                        FullReadiness::Some(whole_image),
                    )?;
                    let has = !group_items.is_empty();
                    items.extend(group_items);
                    group_has_items.push((g, has));
                }
            } else {
                let is_ready: Vec<bool> = self.input_buffers.iter().map(|b| b.is_ready).collect();
                for &g in &extracted_groups {
                    let group_items = group_scheduler::compute_work_items(
                        g,
                        &is_ready,
                        shared,
                        bs,
                        FullReadiness::No,
                    )?;
                    let has = !group_items.is_empty();
                    items.extend(group_items);
                    group_has_items.push((g, has));
                }
            }
            return Ok((items, group_has_items));
        }

        // Slow path: actual border extraction requires per-group mutable access
        // to copy pixel data into topbottom/leftright buffers. Parallelize with rayon.
        use rayon::prelude::*;

        let extracted: Vec<bool> =
            if self.input_buffers.len() <= 1 || rayon::current_num_threads() <= 1 {
                self.input_buffers
                    .iter_mut()
                    .map(|buf| extract_borders(buf, shared, border_size, false))
                    .collect::<Result<Vec<_>>>()?
            } else {
                self.input_buffers
                    .par_iter_mut()
                    .map(|buf| extract_borders(buf, shared, border_size, false))
                    .collect::<Result<Vec<_>>>()?
            };

        for (g, did_extract) in extracted.iter().enumerate() {
            if *did_extract {
                self.input_buffers[g].is_ready = true;
            }
        }
        let is_ready: Vec<bool> = self.input_buffers.iter().map(|b| b.is_ready).collect();
        let full_readiness = is_ready.iter().all(|&r| r);
        let extracted_groups: Vec<usize> = extracted
            .iter()
            .enumerate()
            .filter_map(|(g, &did)| if did { Some(g) } else { None })
            .collect();
        let shared = &self.shared;
        let bs = self.border_size;
        let mut items = Vec::with_capacity(extracted_groups.len());
        let mut group_has_items = Vec::with_capacity(extracted_groups.len());
        let whole_image = extracted_groups.len() == self.input_buffers.len();
        if full_readiness {
            for &g in &extracted_groups {
                let group_items = group_scheduler::compute_work_items(
                    g,
                    &is_ready,
                    shared,
                    bs,
                    FullReadiness::Some(whole_image),
                )?;
                let has = !group_items.is_empty();
                items.extend(group_items);
                group_has_items.push((g, has));
            }
        } else {
            let compute_one =
                |&g: &usize| -> Result<(usize, Vec<group_scheduler::RenderWorkItem>)> {
                    let items = group_scheduler::compute_work_items(
                        g,
                        &is_ready,
                        shared,
                        bs,
                        FullReadiness::No,
                    )?;
                    Ok((g, items))
                };
            let results: Vec<(usize, Vec<group_scheduler::RenderWorkItem>)> =
                if extracted_groups.len() <= 1 || rayon::current_num_threads() <= 1 {
                    extracted_groups
                        .iter()
                        .map(compute_one)
                        .collect::<Result<Vec<_>>>()?
                } else {
                    extracted_groups
                        .par_iter()
                        .map(compute_one)
                        .collect::<Result<Vec<_>>>()?
                };
            for (g, group_items) in results {
                let has = !group_items.is_empty();
                items.extend(group_items);
                group_has_items.push((g, has));
            }
        }
        Ok((items, group_has_items))
    }

    /// Returns the total number of groups in the pipeline.
    pub(crate) fn num_groups(&self) -> usize {
        self.input_buffers.len()
    }

    /// Stores pending pixel data and prepares groups in a single pass.
    ///
    /// `pending_stores` is indexed by group_id. Each entry is `Some((pixels, complete))`
    /// for groups that have VarDCT pixel data to store from Phase 2, or `None` for groups
    /// that were stored in the sequential Phase 3a-store (LF upsample, noise, modular).
    ///
    /// When `skip_border_copy` is true, runs sequentially (pixel store is just pointer
    /// moves, no data copy). Otherwise parallelizes pixel store + border extraction.
    #[allow(clippy::type_complexity)]
    pub(crate) fn store_and_prepare_groups_parallel(
        &mut self,
        pending_stores: &mut [Option<([OwnedRawImage; 3], bool)>],
        skip_border_copy: bool,
    ) -> Result<(Vec<group_scheduler::RenderWorkItem>, Vec<(usize, bool)>)> {
        // Set group_chan_complete for pending stores.
        for (g, store) in pending_stores.iter().enumerate() {
            if let Some((_, complete)) = store {
                for c in 0..self.shared.group_chan_complete[g].len() {
                    self.shared.group_chan_complete[g][c] = *complete;
                }
            }
        }

        let shared = &self.shared;
        let border_size = self.border_size;

        if skip_border_copy {
            // Fast path: store pixels + check readiness sequentially.
            // Pixel store is just moving OwnedRawImage pointers (~100 bytes each).
            // Border check is comparing ready_channels to num_used_channels().
            let num_used = shared.num_used_channels();
            let mut extracted_groups = Vec::with_capacity(self.input_buffers.len());
            for (g, (buf, store)) in self
                .input_buffers
                .iter_mut()
                .zip(pending_stores.iter_mut())
                .enumerate()
            {
                if let Some((pixels, _complete)) = store.take() {
                    for (c, img) in pixels.into_iter().enumerate() {
                        buf.set_buffer(c, img);
                    }
                }
                if buf.ready_channels == num_used {
                    buf.ready_channels = 0;
                    buf.is_ready = true;
                    extracted_groups.push(g);
                }
            }
            let bs = self.border_size;
            let mut items = Vec::with_capacity(extracted_groups.len());
            let mut group_has_items = Vec::with_capacity(extracted_groups.len());
            let full_readiness = self.input_buffers.iter().all(|b| b.is_ready);
            let whole_image = extracted_groups.len() == self.input_buffers.len();
            if full_readiness {
                for &g in &extracted_groups {
                    let empty_ready = [];
                    let group_items = group_scheduler::compute_work_items(
                        g,
                        &empty_ready,
                        shared,
                        bs,
                        FullReadiness::Some(whole_image),
                    )?;
                    let has = !group_items.is_empty();
                    items.extend(group_items);
                    group_has_items.push((g, has));
                }
            } else {
                let is_ready: Vec<bool> = self.input_buffers.iter().map(|b| b.is_ready).collect();
                for &g in &extracted_groups {
                    let group_items = group_scheduler::compute_work_items(
                        g,
                        &is_ready,
                        shared,
                        bs,
                        FullReadiness::No,
                    )?;
                    let has = !group_items.is_empty();
                    items.extend(group_items);
                    group_has_items.push((g, has));
                }
            }
            return Ok((items, group_has_items));
        }

        // Slow path: actual border extraction needs parallel mutable access.
        use group_scheduler::extract_borders;
        use rayon::prelude::*;

        let extracted: Vec<bool> =
            if self.input_buffers.len() <= 1 || rayon::current_num_threads() <= 1 {
                self.input_buffers
                    .iter_mut()
                    .zip(pending_stores.iter_mut())
                    .map(|(buf, store)| {
                        if let Some((pixels, _complete)) = store.take() {
                            for (c, img) in pixels.into_iter().enumerate() {
                                buf.set_buffer(c, img);
                            }
                        }
                        extract_borders(buf, shared, border_size, false)
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                self.input_buffers
                    .par_iter_mut()
                    .zip(pending_stores.par_iter_mut())
                    .map(|(buf, store)| {
                        if let Some((pixels, _complete)) = store.take() {
                            for (c, img) in pixels.into_iter().enumerate() {
                                buf.set_buffer(c, img);
                            }
                        }
                        extract_borders(buf, shared, border_size, false)
                    })
                    .collect::<Result<Vec<_>>>()?
            };

        for (g, did_extract) in extracted.iter().enumerate() {
            if *did_extract {
                self.input_buffers[g].is_ready = true;
            }
        }
        let is_ready: Vec<bool> = self.input_buffers.iter().map(|b| b.is_ready).collect();
        let full_readiness = is_ready.iter().all(|&r| r);
        let extracted_groups: Vec<usize> = extracted
            .iter()
            .enumerate()
            .filter_map(|(g, &did)| if did { Some(g) } else { None })
            .collect();
        let shared = &self.shared;
        let bs = self.border_size;
        let mut items = Vec::with_capacity(extracted_groups.len());
        let mut group_has_items = Vec::with_capacity(extracted_groups.len());
        let whole_image = extracted_groups.len() == self.input_buffers.len();
        if full_readiness {
            for &g in &extracted_groups {
                let group_items = group_scheduler::compute_work_items(
                    g,
                    &is_ready,
                    shared,
                    bs,
                    FullReadiness::Some(whole_image),
                )?;
                let has = !group_items.is_empty();
                items.extend(group_items);
                group_has_items.push((g, has));
            }
        } else {
            let compute_one =
                |&g: &usize| -> Result<(usize, Vec<group_scheduler::RenderWorkItem>)> {
                    let items = group_scheduler::compute_work_items(
                        g,
                        &is_ready,
                        shared,
                        bs,
                        FullReadiness::No,
                    )?;
                    Ok((g, items))
                };
            let results: Vec<(usize, Vec<group_scheduler::RenderWorkItem>)> =
                if extracted_groups.len() <= 1 || rayon::current_num_threads() <= 1 {
                    extracted_groups
                        .iter()
                        .map(compute_one)
                        .collect::<Result<Vec<_>>>()?
                } else {
                    extracted_groups
                        .par_iter()
                        .map(compute_one)
                        .collect::<Result<Vec<_>>>()?
                };
            for (g, group_items) in results {
                let has = !group_items.is_empty();
                items.extend(group_items);
                group_has_items.push((g, has));
            }
        }
        Ok((items, group_has_items))
    }
}
