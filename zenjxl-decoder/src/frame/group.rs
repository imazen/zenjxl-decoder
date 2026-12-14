// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// The simd_function! macro generates dispatch wrappers that inherit all params.

use crate::entropy_coding::decode::unpack_signed;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use crate::util::FloatExt;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use whereat::at;

use crate::transforms::{transform::*, transform_map::*};

use crate::{
    BLOCK_DIM, BLOCK_SIZE, GROUP_DIM,
    api::JxlCodestreamLevel,
    bit_reader::BitReader,
    entropy_coding::decode::SymbolReader,
    error::{Error, Result},
    frame::{
        HfGlobalState, HfMetadata, LfGlobalState, block_context_map::*,
        coeff_order::coeff_order_for, color_correlation_map::COLOR_TILE_DIM_IN_BLOCKS,
        quant_weights::DequantMatrices,
    },
    headers::frame_header::FrameHeader,
    image::{Image, ImageRect, Rect},
    util::{CeilLog2, MemoryTracker, ShiftRightCeil, SmallVec, TryVecExt, tracing_wrappers::*},
};
use jxl_simd::{F32SimdVec, I32SimdVec, SimdDescriptor, SimdMask, simd_function};

const LF_BUFFER_SIZE: usize = 32 * 32;

#[inline]
fn accumulate_hf_coefficient(previous: i32, unshifted: i32, shift: u32, bits: u32) -> Result<i32> {
    let coefficient = (unshifted as i64) << shift;
    let sum = previous as i64 + coefficient;
    let half_range = 1i64 << (bits - 1);
    let range = -half_range..half_range;
    if !range.contains(&coefficient) || !range.contains(&sum) {
        return Err(hf_coefficient_limit_error(coefficient, sum, half_range));
    }
    Ok(sum as i32)
}

#[cold]
fn hf_coefficient_limit_error(coefficient: i64, sum: i64, half_range: i64) -> whereat::At<Error> {
    let value = if (-half_range..half_range).contains(&coefficient) {
        sum
    } else {
        coefficient
    };
    at!(Error::LimitExceeded {
        resource: "quantized HF coefficient magnitude",
        actual: value.unsigned_abs(),
        limit: (half_range - i64::from(value >= 0)) as u64,
    })
}

#[cfg(test)]
#[test]
fn hf_coefficient_pass_and_sum_limits() {
    for (level, max, min) in [
        (JxlCodestreamLevel::Level5, i16::MAX as i32, i16::MIN as i32),
        (JxlCodestreamLevel::Level10, i32::MAX, i32::MIN),
    ] {
        let bits = level.hf_coefficient_bits();
        assert_eq!(accumulate_hf_coefficient(1, max - 1, 0, bits).unwrap(), max);
        assert_eq!(accumulate_hf_coefficient(0, min / 2, 1, bits).unwrap(), min);
        assert!(accumulate_hf_coefficient(max, 1, 0, bits).is_err());
        assert!(accumulate_hf_coefficient(min, -1, 0, bits).is_err());
        // The shifted pass value exceeds its range even if its sum would fit.
        assert!(accumulate_hf_coefficient(-1, max / 2 + 1, 1, bits).is_err());
    }
    assert_eq!(accumulate_hf_coefficient(0, 16_384, 1, 32).unwrap(), 32_768);
}

/// Reusable buffers for VarDCT group decoding to avoid repeated allocations.
pub struct VarDctBuffers {
    pub scratch: Vec<f32>,
    pub transform_buffer: [Vec<f32>; 3],
    /// Coefficient storage for single-pass decoding (when hf_coefficients is None)
    pub coeffs_storage: Vec<i32>,
    /// Per-pass non-zero-count prediction maps, reused across groups. One
    /// `[Image<u32>; 3]` (X/Y/B planes) per pass. Each group resizes (only on a
    /// dimension change) and zeroes the entries it needs via
    /// [`VarDctBuffers::prepare_num_nzeros`], so this allocation is amortized
    /// across every group rather than rebuilt per pass per group (issue #40).
    num_nzeros: Vec<[Image<u32>; 3]>,
}

impl VarDctBuffers {
    /// Creates a new VarDctBuffers with fallible allocation.
    pub fn new() -> Result<Self> {
        Ok(Self {
            scratch: Vec::try_from_elem(0.0, LF_BUFFER_SIZE)
                .map_err(|_| Error::ImageOutOfMemory(LF_BUFFER_SIZE, 1))?,
            transform_buffer: [
                Vec::try_from_elem(0.0, MAX_COEFF_AREA)
                    .map_err(|_| Error::ImageOutOfMemory(MAX_COEFF_AREA, 1))?,
                Vec::try_from_elem(0.0, MAX_COEFF_AREA)
                    .map_err(|_| Error::ImageOutOfMemory(MAX_COEFF_AREA, 1))?,
                Vec::try_from_elem(0.0, MAX_COEFF_AREA)
                    .map_err(|_| Error::ImageOutOfMemory(MAX_COEFF_AREA, 1))?,
            ],
            coeffs_storage: Vec::try_from_elem(0, 3 * GROUP_DIM * GROUP_DIM)
                .map_err(|_| Error::ImageOutOfMemory(3 * GROUP_DIM * GROUP_DIM, 1))?,
            num_nzeros: Vec::new(),
        })
    }

    /// Prepares the reused per-pass `num_nzeros` maps for one group, sizing and
    /// zeroing the first `num_passes` entries.
    ///
    /// Each pass needs three planes sized `sizes[c]` (the block-group rect after
    /// per-channel sub-sampling). Entries are reused in place when their
    /// dimensions already match — only the cells are re-zeroed; a dimension
    /// change (edge groups, or a pool grown for a new frame) reallocates the
    /// affected plane. After this call the first `num_passes` entries are fully
    /// zeroed, matching the freshly-`new_tracked` images this replaced, which is
    /// required for correctness: `predict_num_nonzeros` reads not-yet-written
    /// neighbour cells that must read as zero.
    ///
    /// Returns `()` rather than the slice so the caller can split-borrow the
    /// `num_nzeros` field directly afterward (keeping it disjoint from the other
    /// reused buffers borrowed across the decode loop).
    fn prepare_num_nzeros(
        &mut self,
        num_passes: usize,
        sizes: [(usize, usize); 3],
        tracker: &MemoryTracker,
    ) -> Result<()> {
        // Grow the pool to cover this frame's pass count (only ever grows).
        while self.num_nzeros.len() < num_passes {
            self.num_nzeros.push([
                Image::new_tracked(sizes[0], tracker)?,
                Image::new_tracked(sizes[1], tracker)?,
                Image::new_tracked(sizes[2], tracker)?,
            ]);
        }
        for planes in self.num_nzeros[..num_passes].iter_mut() {
            for (plane, &size) in planes.iter_mut().zip(sizes.iter()) {
                if plane.size() == size {
                    plane.fill(0);
                } else {
                    *plane = Image::new_tracked(size, tracker)?;
                }
            }
        }
        Ok(())
    }
}

impl Default for VarDctBuffers {
    fn default() -> Self {
        // For Default trait, panic on OOM rather than return Result
        Self::new().expect("failed to allocate VarDctBuffers")
    }
}

#[inline]
fn predict_num_nonzeros(nzeros_map: &Image<u32>, bx: usize, by: usize) -> usize {
    if bx == 0 {
        if by == 0 {
            32
        } else {
            nzeros_map.row(by - 1)[0] as usize
        }
    } else if by == 0 {
        nzeros_map.row(by)[bx - 1] as usize
    } else {
        (nzeros_map.row(by - 1)[bx] + nzeros_map.row(by)[bx - 1]).div_ceil(2) as usize
    }
}

#[inline(always)]
fn adjust_quant_bias<D: SimdDescriptor>(
    d: D,
    c: usize,
    quant_i: D::I32Vec,
    biases: &[f32; 4],
) -> D::F32Vec {
    let quant = quant_i.as_f32();
    let adjusted = quant - D::F32Vec::splat(d, biases[3]) / quant;
    D::I32Vec::splat(d, 2)
        .gt(quant_i.abs())
        .if_then_else_f32(quant_i.as_f32() * D::F32Vec::splat(d, biases[c]), adjusted)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dequant_lane<D: SimdDescriptor>(
    d: D,
    scaled_dequant_x: f32,
    scaled_dequant_y: f32,
    scaled_dequant_b: f32,
    dequant_matrices: &[f32],
    size: usize,
    k: usize,
    x_cc_mul: f32,
    b_cc_mul: f32,
    biases: &[f32; 4],
    qblock: &[&[i32]; 3],
    block: &mut [Vec<f32>; 3],
) {
    let x_mul =
        D::F32Vec::load_from(d, dequant_matrices, k) * D::F32Vec::splat(d, scaled_dequant_x);
    let y_mul =
        D::F32Vec::load_from(d, dequant_matrices, size + k) * D::F32Vec::splat(d, scaled_dequant_y);
    let b_mul = D::F32Vec::load_from(d, dequant_matrices, 2 * size + k)
        * D::F32Vec::splat(d, scaled_dequant_b);

    let quantized_x = D::I32Vec::load_from(d, qblock[0], k);
    let quantized_y = D::I32Vec::load_from(d, qblock[1], k);
    let quantized_b = D::I32Vec::load_from(d, qblock[2], k);

    let dequant_x_cc = adjust_quant_bias(d, 0, quantized_x, biases) * x_mul;
    let dequant_y = adjust_quant_bias(d, 1, quantized_y, biases) * y_mul;
    let dequant_b_cc = adjust_quant_bias(d, 2, quantized_b, biases) * b_mul;

    let dequant_x = D::F32Vec::splat(d, x_cc_mul).mul_add(dequant_y, dequant_x_cc);
    let dequant_b = D::F32Vec::splat(d, b_cc_mul).mul_add(dequant_y, dequant_b_cc);
    dequant_x.store_at(&mut block[0], k);
    dequant_y.store_at(&mut block[1], k);
    dequant_b.store_at(&mut block[2], k);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dequant_block<D: SimdDescriptor>(
    d: D,
    hf_type: HfTransformType,
    inv_global_scale: f32,
    quant: u32,
    x_dm_multiplier: f32,
    b_dm_multiplier: f32,
    x_cc_mul: f32,
    b_cc_mul: f32,
    size: usize,
    dequant_matrices: &DequantMatrices,
    covered_blocks: usize,
    biases: &[f32; 4],
    qblock: &[&[i32]; 3],
    block: &mut [Vec<f32>; 3],
) {
    let scaled_dequant_y = inv_global_scale / (quant as f32);

    let scaled_dequant_x = scaled_dequant_y * x_dm_multiplier;
    let scaled_dequant_b = scaled_dequant_y * b_dm_multiplier;

    let matrices = dequant_matrices.matrix(hf_type, 0);

    assert!(BLOCK_SIZE.is_multiple_of(D::F32Vec::LEN));
    // Pre-loop assertions: prove buffer lengths so LLVM can eliminate bounds checks.
    let total = covered_blocks * BLOCK_SIZE;
    assert!(matrices.len() >= 2 * size + total);
    for c in 0..3 {
        assert!(qblock[c].len() >= total);
        assert!(block[c].len() >= total);
    }
    for k in (0..covered_blocks * BLOCK_SIZE).step_by(D::F32Vec::LEN) {
        dequant_lane(
            d,
            scaled_dequant_x,
            scaled_dequant_y,
            scaled_dequant_b,
            matrices,
            size,
            k,
            x_cc_mul,
            b_cc_mul,
            biases,
            qblock,
            block,
        );
    }
}

/// Copy rows from contiguous source to strided image rect.
/// Dispatches to const-generic width for common sizes, enabling
/// the compiler to inline the copy as SIMD stores instead of memcpy calls.
#[inline(always)]
fn scatter_rows_to_image(
    output_rect: &mut crate::image::ImageRectMut<'_, f32>,
    src: &[f32],
    width: usize,
    height: usize,
) {
    #[inline(always)]
    fn inner<const W: usize>(
        output_rect: &mut crate::image::ImageRectMut<'_, f32>,
        src: &[f32],
        height: usize,
    ) {
        let src: &[f32] = &src[..W * height];
        for i in 0..height {
            let row = output_rect.row(i);
            row[..W].copy_from_slice(&src[i * W..(i + 1) * W]);
        }
    }
    match width {
        8 => inner::<8>(output_rect, src, height),
        16 => inner::<16>(output_rect, src, height),
        32 => inner::<32>(output_rect, src, height),
        4 => inner::<4>(output_rect, src, height),
        _ => {
            for i in 0..height {
                let offset = i * width;
                output_rect
                    .row(i)
                    .copy_from_slice(&src[offset..offset + width]);
            }
        }
    }
}

#[inline(always)]
fn dc_value_safe_for_constant_fill(dc: f32, transform_type: HfTransformType) -> bool {
    // Route negative zero (which constant fill would preserve verbatim while
    // generic butterfly sums normalize to +0.0) and non-finite LF values
    // through the generic path. Positive zero (+0.0, common for neutral XYB
    // chroma DC) is provably bit-exact across all ten 1x1 transforms even with
    // negative quant biases because (+0.0) +/- (+/-0.0) == +0.0 in IEEE-754
    // round-to-nearest-even. AFV also multiplies DC by 4.0 before the 0.25
    // basis weight, overflowing when |dc| > f32::MAX / 4.0.
    if !dc.is_finite() || dc.to_bits() == (-0.0f32).to_bits() {
        return false;
    }
    let is_afv = matches!(
        transform_type,
        HfTransformType::AFV0
            | HfTransformType::AFV1
            | HfTransformType::AFV2
            | HfTransformType::AFV3
    );
    !is_afv || dc.abs() <= f32::MAX / 4.0
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dequant_and_transform_to_pixels<D: SimdDescriptor>(
    d: D,
    quant_biases: &[f32; 4],
    x_dm_multiplier: f32,
    b_dm_multiplier: f32,
    pixels: &mut [Image<f32>; 3],
    scratch: &mut [f32],
    inv_global_scale: f32,
    transform_buffer: &mut [Vec<f32>; 3],
    hshift: [usize; 3],
    vshift: [usize; 3],
    by: usize,
    sby: [usize; 3],
    bx: usize,
    sbx: [usize; 3],
    x_cc_mul: f32,
    b_cc_mul: f32,
    raw_quant: u32,
    lf_rects: &Option<[ImageRect<f32>; 3]>,
    transform_type: HfTransformType,
    block_rect: Rect,
    num_blocks: usize,
    num_coeffs: usize,
    qblock: &[&[i32]; 3],
    dequant_matrices: &DequantMatrices,
    dc_only: [bool; 3],
) -> Result<(), Error> {
    crate::profile!(dequant_transform);
    // Channels with no nonzero AC coefficients produce a constant 8x8 block
    // (the DC value, as in libjxl / upstream jxl-rs #1035): their dequant,
    // inverse transform, and scatter are all skipped when the LF DC value is
    // bit-exact under constant fill. When every active channel qualifies, the
    // shared dequant is skipped as well.
    let active = [
        (sbx[0] << hshift[0]) == bx && (sby[0] << vshift[0]) == by,
        (sbx[1] << hshift[1]) == bx && (sby[1] << vshift[1]) == by,
        (sbx[2] << hshift[2]) == bx && (sby[2] << vshift[2]) == by,
    ];
    let mut dc_fill = [None; 3];
    if dc_only.iter().any(|&v| v) {
        let lf_planes = lf_rects.as_ref().unwrap();
        for c in 0..3 {
            if active[c] && dc_only[c] {
                let dc = lf_planes[c].row(0)[0];
                if dc_value_safe_for_constant_fill(dc, transform_type) {
                    dc_fill[c] = Some(dc);
                }
            }
        }
    }
    if (0..3).any(|c| active[c] && dc_fill[c].is_none()) {
        dequant_block::<D>(
            d,
            transform_type,
            inv_global_scale,
            raw_quant,
            x_dm_multiplier,
            b_dm_multiplier,
            x_cc_mul,
            b_cc_mul,
            num_coeffs,
            dequant_matrices,
            num_blocks,
            quant_biases,
            qblock,
            transform_buffer,
        );
    }
    for c in [1, 0, 2] {
        if !active[c] {
            continue;
        }
        let downsampled_rect = Rect {
            origin: (
                block_rect.origin.0 >> hshift[c],
                block_rect.origin.1 >> vshift[c],
            ),
            size: block_rect.size,
        };
        if let Some(dc) = dc_fill[c] {
            // Constant output: the DC value in every pixel, matching the
            // inverse transform of an AC-empty block bit for bit. `lf_rects`
            // is offset so row(0)[0] is this block's DC.
            let mut output_rect = pixels[c].get_rect_mut(downsampled_rect);
            let (w, h) = downsampled_rect.size;
            for i in 0..h {
                output_rect.row(i)[..w].fill(dc);
            }
            continue;
        }
        let lf = &mut scratch[..];
        {
            let xs = covered_blocks_x(transform_type) as usize;
            let ys = covered_blocks_y(transform_type) as usize;
            let rect = lf_rects.as_ref().unwrap()[c];
            for (y, lf) in lf.chunks_exact_mut(xs).enumerate().take(ys) {
                lf.copy_from_slice(&rect.row(y)[0..xs]);
            }
        }
        transform_to_pixels_impl(d, transform_type, lf, &mut transform_buffer[c]);
        let mut output_rect = pixels[c].get_rect_mut(downsampled_rect);
        scatter_rows_to_image(
            &mut output_rect,
            &transform_buffer[c],
            downsampled_rect.size.0,
            downsampled_rect.size.1,
        );
    }
    Ok(())
}

simd_function!(
    dequant_and_transform_to_pixels_dispatch,
    d: D,
    #[allow(clippy::too_many_arguments)]
    pub fn dequant_and_transform_to_pixels_fwd(
        quant_biases: &[f32; 4],
        x_dm_multiplier: f32,
        b_dm_multiplier: f32,
        pixels: &mut [Image<f32>; 3],
        scratch: &mut [f32],
        inv_global_scale: f32,
        transform_buffer: &mut [Vec<f32>; 3],
        hshift: [usize; 3],
        vshift: [usize; 3],
        by: usize,
        sby: [usize; 3],
        bx: usize,
        sbx: [usize; 3],
        x_cc_mul: f32,
        b_cc_mul: f32,
        raw_quant: u32,
        lf_rects: &Option<[ImageRect<f32>; 3]>,
        transform_type: HfTransformType,
        block_rect: Rect,
        num_blocks: usize,
        num_coeffs: usize,
        qblock: &[&[i32]; 3],
        dequant_matrices: &DequantMatrices,
        dc_only: [bool; 3],
    ) -> Result<(), Error> {
        dequant_and_transform_to_pixels(
            d,
            quant_biases,
            x_dm_multiplier,
            b_dm_multiplier,
            pixels,
            scratch,
            inv_global_scale,
            transform_buffer,
            hshift,
            vshift,
            by,
            sby,
            bx,
            sbx,
            x_cc_mul,
            b_cc_mul,
            raw_quant,
            lf_rects,
            transform_type,
            block_rect,
            num_blocks,
            num_coeffs,
            qblock,
            dequant_matrices,
            dc_only,
        )
    }
);

struct PassInfo<'a, 'b, 'c> {
    histogram_index: usize,
    reader: Option<SymbolReader>,
    br: &'a mut BitReader<'b>,
    shift: u32,
    pass: usize,
    /// Borrowed (X/Y/B) non-zero-count maps, owned and reused by
    /// [`VarDctBuffers::num_nzeros`] and pre-sized + zeroed for this group.
    num_nzeros: &'c mut [Image<u32>; 3],
}

impl<'a, 'b, 'c> PassInfo<'a, 'b, 'c> {
    fn new(
        hf_global: &HfGlobalState,
        frame_header: &FrameHeader,
        pass: usize,
        br: &'a mut BitReader<'b>,
        num_nzeros: &'c mut [Image<u32>; 3],
    ) -> Result<Self> {
        let num_histo_bits = hf_global.num_histograms.ceil_log2();
        debug!(?pass);
        let histogram_index = br.read(num_histo_bits as usize)? as usize;
        debug!(?histogram_index);
        // `num_histo_bits` is `ceil_log2(num_histograms)`, so the bitstream can
        // legally encode values >= `num_histograms` when it is not a power of
        // two. Reject those here, otherwise downstream indexing into the
        // per-pass histogram context map can go out of bounds.
        if histogram_index >= hf_global.num_histograms as usize {
            return Err(at!(Error::InvalidHistogramIndex(
                histogram_index,
                hf_global.num_histograms as usize,
            )));
        }
        let reader = Some(SymbolReader::new(
            &hf_global.passes[pass].histograms,
            br,
            None,
        )?);
        let shift = if pass < frame_header.passes.shift.len() {
            frame_header.passes.shift[pass]
        } else {
            0
        };

        Ok(Self {
            histogram_index,
            reader,
            br,
            shift,
            pass,
            num_nzeros,
        })
    }
}

/// Where `decode_vardct_group` stores the quantized coefficients of DCT8
/// blocks for JPEG reconstruction: per channel, 64 values (JPEG natural
/// order, DC left at 0) per block, block `(bx, by)` (absolute, in blocks)
/// at `((by - origin_blocks.1) * stride_blocks + bx - origin_blocks.0) * 64`.
/// The sequential path passes the frame-wide arrays (origin 0, stride the
/// padded frame width in blocks); the parallel path a per-group buffer.
#[cfg(feature = "jpeg")]
pub(crate) struct JpegCoeffSink<'a> {
    pub coeffs: [&'a mut [i16]; 3],
    pub stride_blocks: usize,
    pub origin_blocks: (usize, usize),
}

#[cfg(feature = "jpeg")]
impl JpegCoeffSink<'_> {
    fn block_offset(&self, bx: usize, by: usize) -> Option<usize> {
        let x = bx.checked_sub(self.origin_blocks.0)?;
        let y = by.checked_sub(self.origin_blocks.1)?;
        if x >= self.stride_blocks {
            return None;
        }
        Some((y * self.stride_blocks + x) * BLOCK_SIZE)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn decode_vardct_group(
    group: usize,
    passes: &mut [(usize, BitReader)],
    frame_header: &FrameHeader,
    lf_global: &LfGlobalState,
    hf_global: &HfGlobalState,
    hf_meta: &HfMetadata,
    lf_image: &Option<[Image<f32>; 3]>,
    quant_lf: &Image<u8>,
    quant_biases: &[f32; 4],
    hf_coefficients: Option<[&mut [i32]; 3]>,
    pixels: &mut Option<[Image<f32>; 3]>,
    buffers: &mut VarDctBuffers,
    tracker: &MemoryTracker,
    codestream_level: JxlCodestreamLevel,
    #[cfg(feature = "jpeg")] mut jpeg_coeffs: Option<JpegCoeffSink<'_>>,
) -> Result<()> {
    crate::profile!(entropy_decode);
    let hf_bits = codestream_level.hf_coefficient_bits();
    let x_dm_multiplier = (1.0f32 / 1.25).powf(frame_header.x_qm_scale as f32 - 2.0);
    let b_dm_multiplier = (1.0f32 / 1.25).powf(frame_header.b_qm_scale as f32 - 2.0);

    let block_group_rect = frame_header.block_group_rect(group);
    debug!(?block_group_rect);
    // Per-channel (X/Y/B) dimensions of the non-zero-count maps for this group.
    let num_nzeros_sizes: [(usize, usize); 3] = core::array::from_fn(|c| {
        (
            block_group_rect.size.0 >> frame_header.hshift(c),
            block_group_rect.size.1 >> frame_header.vshift(c),
        )
    });
    // Size + zero the reused per-pass num_nzeros maps, then split-borrow the
    // field directly so it stays disjoint from scratch/coeffs/transform_buffer.
    buffers.prepare_num_nzeros(passes.len(), num_nzeros_sizes, tracker)?;
    let mut pass_info = passes
        .iter_mut()
        .zip(buffers.num_nzeros.iter_mut())
        .map(|((pass, br), num_nzeros)| {
            PassInfo::new(hf_global, frame_header, *pass, br, num_nzeros)
        })
        .collect::<Result<SmallVec<[_; 4]>>>()?;

    // Reset coefficients for reuse. Only needed when using local coeffs_storage
    // (hf_coefficients is None). When hf_coefficients is Some, coeffs_storage is unused.
    // For single-pass images, skip the bulk zero — we zero per-block instead,
    // which is more cache-friendly (the zeroed memory is immediately reused).
    let uses_local_coeffs = hf_coefficients.is_none();
    let single_pass = pass_info.len() == 1;
    if uses_local_coeffs && !single_pass {
        // Inlined `buffers.reset()`: a direct field access keeps this borrow
        // disjoint from `buffers.num_nzeros` (held by `pass_info`) and from the
        // scratch/transform_buffer borrows taken below.
        buffers.coeffs_storage.fill(0);
    }
    let scratch = &mut buffers.scratch;
    let color_correlation_params = lf_global.color_correlation_params.as_ref().unwrap();
    let cmap_rect = Rect {
        origin: (
            block_group_rect.origin.0 / COLOR_TILE_DIM_IN_BLOCKS,
            block_group_rect.origin.1 / COLOR_TILE_DIM_IN_BLOCKS,
        ),
        size: (
            block_group_rect.size.0.div_ceil(COLOR_TILE_DIM_IN_BLOCKS),
            block_group_rect.size.1.div_ceil(COLOR_TILE_DIM_IN_BLOCKS),
        ),
    };
    let quant_params = lf_global.quant_params.as_ref().unwrap();
    let inv_global_scale = quant_params.inv_global_scale();
    let ytox_map = hf_meta.ytox_map.get_rect(cmap_rect);
    let ytob_map = hf_meta.ytob_map.get_rect(cmap_rect);
    let transform_map = hf_meta.transform_map.get_rect(block_group_rect);
    let raw_quant_map = hf_meta.raw_quant_map.get_rect(block_group_rect);
    let quant_lf_rect = quant_lf.get_rect(block_group_rect);
    let block_context_map = lf_global.block_context_map.as_ref().unwrap();
    // TODO(veluca): improve coefficient storage (smaller allocations, use 16 bits if possible).
    let mut coeffs = match hf_coefficients {
        Some(rows) => rows,
        None => {
            // Use pooled buffer (zeroed by buffers.reset() for multi-pass, or per-block below)
            let (coeffs_x, coeffs_y_b) = buffers.coeffs_storage.split_at_mut(GROUP_DIM * GROUP_DIM);
            let (coeffs_y, coeffs_b) = coeffs_y_b.split_at_mut(GROUP_DIM * GROUP_DIM);
            [coeffs_x, coeffs_y, coeffs_b]
        }
    };
    let mut coeffs_offset = 0;
    let transform_buffer = &mut buffers.transform_buffer;

    let hshift = [
        frame_header.hshift(0),
        frame_header.hshift(1),
        frame_header.hshift(2),
    ];
    let vshift = [
        frame_header.vshift(0),
        frame_header.vshift(1),
        frame_header.vshift(2),
    ];
    let lf = match lf_image.as_ref() {
        None => None,
        Some(lf_planes) => {
            let r: [Rect; 3] = core::array::from_fn(|i| Rect {
                origin: (
                    block_group_rect.origin.0 >> hshift[i],
                    block_group_rect.origin.1 >> vshift[i],
                ),
                size: (
                    block_group_rect.size.0 >> hshift[i],
                    block_group_rect.size.1 >> vshift[i],
                ),
            });

            let [lf_x, lf_y, lf_b] = lf_planes.each_ref();
            Some([
                lf_x.get_rect(r[0]),
                lf_y.get_rect(r[1]),
                lf_b.get_rect(r[2]),
            ])
        }
    };
    for by in 0..block_group_rect.size.1 {
        let sby = [by >> vshift[0], by >> vshift[1], by >> vshift[2]];
        let ty = by / COLOR_TILE_DIM_IN_BLOCKS;

        let row_cmap_x = ytox_map.row(ty);
        let row_cmap_b = ytob_map.row(ty);

        for bx in 0..block_group_rect.size.0 {
            let sbx = [bx >> hshift[0], bx >> hshift[1], bx >> hshift[2]];
            let tx = bx / COLOR_TILE_DIM_IN_BLOCKS;
            let x_cc_mul = color_correlation_params.y_to_x(row_cmap_x[tx] as i32);
            let b_cc_mul = color_correlation_params.y_to_b(row_cmap_b[tx] as i32);
            let raw_quant = raw_quant_map.row(by)[bx] as u32;
            let quant_lf = quant_lf_rect.row(by)[bx] as usize;
            let raw_transform_id = transform_map.row(by)[bx];
            let transform_id = raw_transform_id & 127;
            let is_first_block = raw_transform_id >= 128;
            if !is_first_block {
                continue;
            }
            let lf_rects = match lf.as_ref() {
                None => None,
                Some(lf) => {
                    let [lf_x, lf_y, lf_b] = lf.each_ref();
                    Some([
                        lf_x.rect(Rect {
                            origin: (sbx[0], sby[0]),
                            size: (lf_x.size().0 - sbx[0], lf_x.size().1 - sby[0]),
                        }),
                        lf_y.rect(Rect {
                            origin: (sbx[1], sby[1]),
                            size: (lf_y.size().0 - sbx[1], lf_y.size().1 - sby[1]),
                        }),
                        lf_b.rect(Rect {
                            origin: (sbx[2], sby[2]),
                            size: (lf_b.size().0 - sbx[2], lf_b.size().1 - sby[2]),
                        }),
                    ])
                }
            };

            // Not `ok_or`: that builds (and drops) the error for every block.
            let Some(transform_type) = HfTransformType::from_usize(transform_id as usize) else {
                return Err(at!(Error::InvalidVarDCTTransform(transform_id as usize)));
            };
            let cx = covered_blocks_x(transform_type) as usize;
            let cy = covered_blocks_y(transform_type) as usize;
            let shape_id = block_shape_id(transform_type) as usize;
            let block_size = (cx * BLOCK_DIM, cy * BLOCK_DIM);
            let block_rect = Rect {
                origin: (bx * BLOCK_DIM, by * BLOCK_DIM),
                size: block_size,
            };
            let num_blocks = cx * cy;
            let num_coeffs = num_blocks * BLOCK_SIZE;
            let log_num_blocks = num_blocks.ilog2() as usize;
            // For single-pass images, zero per-block coefficient ranges instead of
            // the bulk fill(0). This is more cache-friendly: the zeroed memory stays
            // in L1/L2 and is immediately reused by the decode loop.
            if single_pass && uses_local_coeffs {
                for coeff in coeffs.iter_mut() {
                    coeff[coeffs_offset..coeffs_offset + num_coeffs].fill(0);
                }
            }
            for PassInfo {
                histogram_index,
                reader,
                br,
                shift,
                pass,
                num_nzeros,
            } in pass_info.iter_mut()
            {
                let reader = reader.as_mut().unwrap();
                let pass_info = &hf_global.passes[*pass];
                let context_offset = *histogram_index * block_context_map.num_ac_contexts();
                for c in [1, 0, 2] {
                    if (sbx[c] << hshift[c]) != bx || (sby[c] << vshift[c] != by) {
                        continue;
                    }
                    trace!(
                        "Decoding block ({},{}) channel {} with {}x{} block transform {} (shape id {})",
                        sbx[c], sby[c], c, cx, cy, transform_id, shape_id
                    );
                    let predicted_nzeros = predict_num_nonzeros(&num_nzeros[c], sbx[c], sby[c]);
                    let block_context =
                        block_context_map.block_context(quant_lf, raw_quant, shape_id, c);
                    let nonzero_context = block_context_map
                        .nonzero_context(predicted_nzeros, block_context)
                        + context_offset;
                    // Entropy state in registers for the block (no LZ77); the
                    // regular reader near the end of the data.
                    let histograms = &pass_info.histograms;
                    let mut cursor = reader.plain_cursor(br);
                    macro_rules! read_unsigned {
                        ($ctx:expr) => {{
                            let ctx = $ctx;
                            let fast = match cursor.as_mut() {
                                Some(c) => histograms
                                    .read_unsigned_plain(c, histograms.map_context_to_cluster(ctx)),
                                None => None,
                            };
                            match fast {
                                Some(v) => v,
                                None => {
                                    if let Some(c) = cursor.take() {
                                        reader.finish_plain_cursor(c, br);
                                    }
                                    let v = reader.read_unsigned_inline(histograms, br, ctx);
                                    cursor = reader.plain_cursor(br);
                                    v
                                }
                            }
                        }};
                    }
                    // Like `read_unsigned!`, also returning whether the
                    // value is nonzero, from the token where possible.
                    macro_rules! read_unsigned_nz {
                        ($ctx:expr) => {{
                            let ctx = $ctx;
                            let fast = match cursor.as_mut() {
                                Some(c) => histograms.read_unsigned_plain_nz(
                                    c,
                                    histograms.map_context_to_cluster(ctx),
                                ),
                                None => None,
                            };
                            match fast {
                                Some(v) => v,
                                None => {
                                    if let Some(c) = cursor.take() {
                                        reader.finish_plain_cursor(c, br);
                                    }
                                    let v = reader.read_unsigned_inline(histograms, br, ctx);
                                    cursor = reader.plain_cursor(br);
                                    (v, v != 0)
                                }
                            }
                        }};
                    }
                    let mut nonzeros = read_unsigned!(nonzero_context) as usize;
                    trace!(
                        "block ({},{},{c}) predicted_nzeros: {predicted_nzeros} \
                       nzero_ctx: {nonzero_context} (offset: {context_offset}) \
                       nzeros: {nonzeros}",
                        sbx[c], sby[c]
                    );
                    // The coded count can be u32::MAX. Widen before adding so
                    // this validation also rejects it without overflow on i686.
                    if nonzeros as u64 + num_blocks as u64 > num_coeffs as u64 {
                        return Err(at!(Error::InvalidNumNonZeros(nonzeros, num_blocks)));
                    }
                    for iy in 0..cy {
                        let nzrow = num_nzeros[c].row_mut(sby[c] + iy);
                        for ix in 0..cx {
                            nzrow[sbx[c] + ix] = nonzeros.shrc(log_num_blocks) as u32;
                        }
                    }
                    let histo_offset = block_context_map.zero_density_context_offset(block_context)
                        + context_offset;
                    let mut prev = if nonzeros > num_coeffs / 16 { 0 } else { 1 };
                    let permutation = coeff_order_for(&pass_info.coeff_orders, shape_id, c);
                    let current_coeffs = &mut coeffs[c][coeffs_offset..coeffs_offset + num_coeffs];
                    // The context's `nonzeros` part for the current count and
                    // for one less are both looked up before the symbol is
                    // read; the symbol then only selects one, keeping the
                    // table load off the symbol-to-symbol dependency chain.
                    let mut nonzeros_part = zero_density_nonzeros_part(nonzeros, log_num_blocks);
                    for (k, &coeff_index) in permutation[..num_coeffs]
                        .iter()
                        .enumerate()
                        .skip(num_blocks)
                    {
                        if nonzeros == 0 {
                            break;
                        }
                        debug_assert!((1..64).contains(&nonzeros.shrc(log_num_blocks)));
                        let ctx = histo_offset
                            + nonzeros_part
                            + zero_density_freq_part(k, log_num_blocks)
                            + prev;
                        let part_if_nonzero =
                            zero_density_nonzeros_part(nonzeros - 1, log_num_blocks);
                        // `prev` is whether the unshifted value is nonzero, as
                        // in libjxl's `DecodeACVarBlock`.
                        let (u_coeff, nonzero) = read_unsigned_nz!(ctx);
                        prev = nonzero as usize;
                        nonzeros -= prev;
                        if nonzero {
                            nonzeros_part = part_if_nonzero;
                        }
                        let coeff_index = coeff_index as usize;
                        current_coeffs[coeff_index] = accumulate_hf_coefficient(
                            current_coeffs[coeff_index],
                            unpack_signed(u_coeff),
                            *shift,
                            hf_bits,
                        )?;
                    }
                    if let Some(c) = cursor.take() {
                        reader.finish_plain_cursor(c, br);
                    }
                    if nonzeros != 0 {
                        return Err(at!(Error::EndOfBlockResidualNonZeros(nonzeros)));
                    }
                }
            }
            // Capture quantized AC coefficients for JPEG reconstruction
            #[cfg(feature = "jpeg")]
            if let Some(ref mut sink) = jpeg_coeffs {
                // Only DCT8 (8x8) blocks for JPEG
                if cx == 1 && cy == 1 {
                    let abs_bx = block_group_rect.origin.0 + bx;
                    let abs_by = block_group_rect.origin.1 + by;
                    let dst_offset = sink.block_offset(abs_bx, abs_by);
                    let jpeg_coeffs = &mut sink.coeffs;
                    for c in 0..3 {
                        let src = &coeffs[c][coeffs_offset..coeffs_offset + BLOCK_SIZE];
                        if let Some(dst_offset) = dst_offset
                            && dst_offset + BLOCK_SIZE <= jpeg_coeffs[c].len()
                        {
                            // Transpose: JPEG natural[y*8+x] = JXL[x*8+y]
                            for y in 0..BLOCK_DIM {
                                for x in 0..BLOCK_DIM {
                                    if x == 0 && y == 0 {
                                        continue; // DC handled separately
                                    }
                                    jpeg_coeffs[c][dst_offset + y * BLOCK_DIM + x] =
                                        src[x * BLOCK_DIM + y] as i16;
                                }
                            }
                        }
                    }
                }
            }

            if let Some(pixels) = pixels {
                let qblock = [
                    &coeffs[0][coeffs_offset..],
                    &coeffs[1][coeffs_offset..],
                    &coeffs[2][coeffs_offset..],
                ];
                // A channel is constant-fillable (`dc_only`, in the upstream
                // jxl-rs #1035 shape) when the single 8x8 block has no nonzero AC
                // coefficients. The `uses_local_coeffs` gate is load-bearing:
                // `pass_info` holds only the passes of *this* render, so a
                // progressive render of a multi-pass frame can have
                // `single_pass` set while coefficients from earlier passes
                // already sit in the persistent `hf_coefficients` buffer —
                // the per-pass `num_nzeros` map of the current pass does not
                // reflect them (upstream #1035 disables the bypass for those
                // renders the same way). With local (non-persistent)
                // coefficients the buffer is zeroed per block in this very
                // decode, so the single pass's counts are exact.
                let dc_only = if single_pass && uses_local_coeffs && num_blocks == 1 {
                    let nnz = &pass_info[0].num_nzeros;
                    let nz = [
                        nnz[0].row(sby[0])[sbx[0]],
                        nnz[1].row(sby[1])[sbx[1]],
                        nnz[2].row(sby[2])[sbx[2]],
                    ];
                    [
                        nz[0] == 0 && (nz[1] == 0 || x_cc_mul == 0.0),
                        nz[1] == 0,
                        nz[2] == 0 && (nz[1] == 0 || b_cc_mul == 0.0),
                    ]
                } else {
                    [false; 3]
                };
                let dequant_matrices = &hf_global.dequant_matrices;
                dequant_and_transform_to_pixels_dispatch(
                    quant_biases,
                    x_dm_multiplier,
                    b_dm_multiplier,
                    pixels,
                    scratch,
                    inv_global_scale,
                    transform_buffer,
                    hshift,
                    vshift,
                    by,
                    sby,
                    bx,
                    sbx,
                    x_cc_mul,
                    b_cc_mul,
                    raw_quant,
                    &lf_rects,
                    transform_type,
                    block_rect,
                    num_blocks,
                    num_coeffs,
                    &qblock,
                    dequant_matrices,
                    dc_only,
                )?;
            }
            coeffs_offset += num_coeffs;
        }
    }
    for PassInfo {
        pass, br, reader, ..
    } in pass_info.iter_mut()
    {
        core::mem::take(reader)
            .unwrap()
            .check_final_state(&hf_global.passes[*pass].histograms, br)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE_BLOCK_TRANSFORMS: [HfTransformType; 10] = [
        HfTransformType::DCT,
        HfTransformType::IDENTITY,
        HfTransformType::DCT2X2,
        HfTransformType::DCT4X4,
        HfTransformType::DCT8X4,
        HfTransformType::DCT4X8,
        HfTransformType::AFV0,
        HfTransformType::AFV1,
        HfTransformType::AFV2,
        HfTransformType::AFV3,
    ];

    #[allow(clippy::too_many_arguments)]
    fn assert_dc_only_matches_generic(
        label: &str,
        transform_type: HfTransformType,
        lf_dcs: [f32; 3],
        qblock: [&[i32; BLOCK_SIZE]; 3],
        dc_only: [bool; 3],
        quant_biases: [f32; 4],
        x_cc_mul: f32,
        b_cc_mul: f32,
        hshift: [usize; 3],
        vshift: [usize; 3],
        bx: usize,
        by: usize,
        dequant_matrices: &DequantMatrices,
    ) {
        let sbx = [bx >> hshift[0], bx >> hshift[1], bx >> hshift[2]];
        let sby = [by >> vshift[0], by >> vshift[1], by >> vshift[2]];
        let block_rect = Rect {
            origin: (bx * BLOCK_DIM, by * BLOCK_DIM),
            size: (BLOCK_DIM, BLOCK_DIM),
        };
        let lf_imgs = [
            Image::<f32>::new_with_value((4, 4), lf_dcs[0]).unwrap(),
            Image::<f32>::new_with_value((4, 4), lf_dcs[1]).unwrap(),
            Image::<f32>::new_with_value((4, 4), lf_dcs[2]).unwrap(),
        ];
        let lf_rects = Some([
            lf_imgs[0].get_rect(Rect {
                origin: (sbx[0], sby[0]),
                size: (1, 1),
            }),
            lf_imgs[1].get_rect(Rect {
                origin: (sbx[1], sby[1]),
                size: (1, 1),
            }),
            lf_imgs[2].get_rect(Rect {
                origin: (sbx[2], sby[2]),
                size: (1, 1),
            }),
        ]);
        let qrefs = [&qblock[0][..], &qblock[1][..], &qblock[2][..]];

        let run = |dc_only_arg: [bool; 3]| -> [Image<f32>; 3] {
            let mut pixels = [
                Image::<f32>::new_with_value((32, 32), -999.0).unwrap(),
                Image::<f32>::new_with_value((32, 32), -999.0).unwrap(),
                Image::<f32>::new_with_value((32, 32), -999.0).unwrap(),
            ];
            let mut scratch = vec![0.0f32; 64];
            let mut transform_buffer = [
                vec![123.0f32; BLOCK_SIZE],
                vec![456.0f32; BLOCK_SIZE],
                vec![789.0f32; BLOCK_SIZE],
            ];
            dequant_and_transform_to_pixels_dispatch(
                &quant_biases,
                1.0,
                1.0,
                &mut pixels,
                &mut scratch,
                1.0 / 256.0,
                &mut transform_buffer,
                hshift,
                vshift,
                by,
                sby,
                bx,
                sbx,
                x_cc_mul,
                b_cc_mul,
                4,
                &lf_rects,
                transform_type,
                block_rect,
                1,
                BLOCK_SIZE,
                &qrefs,
                dequant_matrices,
                dc_only_arg,
            )
            .unwrap();
            pixels
        };

        let fast = run(dc_only);
        let generic = run([false; 3]);
        for c in 0..3 {
            let (w, h) = fast[c].size();
            for y in 0..h {
                for x in 0..w {
                    let fb = fast[c].row(y)[x].to_bits();
                    let gb = generic[c].row(y)[x].to_bits();
                    assert_eq!(
                        fb,
                        gb,
                        "{label} ({transform_type:?}) ch={c} ({x},{y}): fast={} ({fb:#010x}) generic={} ({gb:#010x})",
                        fast[c].row(y)[x],
                        generic[c].row(y)[x],
                    );
                }
            }
        }
    }

    #[test]
    fn dc_only_bypass_matches_generic_bits_all_one_block_transforms() {
        let dequant_matrices = DequantMatrices::default_library();
        let zero_q = [0i32; BLOCK_SIZE];
        let mut nonzero_q = [0i32; BLOCK_SIZE];
        nonzero_q[1] = 3;
        nonzero_q[8] = -2;
        nonzero_q[17] = 5;

        // Sanity-check the numeric eligibility predicate directly.
        assert!(dc_value_safe_for_constant_fill(0.5, HfTransformType::DCT));
        assert!(dc_value_safe_for_constant_fill(
            f32::MAX,
            HfTransformType::DCT
        ));
        assert!(dc_value_safe_for_constant_fill(
            f32::MAX / 4.0,
            HfTransformType::AFV0
        ));
        assert!(!dc_value_safe_for_constant_fill(
            (f32::MAX / 4.0).next_up(),
            HfTransformType::AFV0
        ));
        assert!(!dc_value_safe_for_constant_fill(
            f32::MAX,
            HfTransformType::AFV3
        ));
        assert!(dc_value_safe_for_constant_fill(0.0, HfTransformType::DCT));
        assert!(dc_value_safe_for_constant_fill(0.0, HfTransformType::AFV0));
        assert!(!dc_value_safe_for_constant_fill(-0.0, HfTransformType::DCT));
        assert!(!dc_value_safe_for_constant_fill(
            -0.0,
            HfTransformType::AFV0
        ));
        assert!(!dc_value_safe_for_constant_fill(
            f32::NAN,
            HfTransformType::DCT
        ));
        assert!(!dc_value_safe_for_constant_fill(
            f32::INFINITY,
            HfTransformType::DCT
        ));

        let dc_cases: [(&str, [f32; 3]); 10] = [
            ("ordinary", [0.375, -0.625, 12.5]),
            ("subnormal", [f32::from_bits(1), -f32::from_bits(1), 1e-40]),
            ("pos_zero", [0.0, 0.0, 0.0]),
            ("neg_zero", [-0.0, -0.0, -0.0]),
            ("mixed_zero", [-0.0, 0.25, 0.0]),
            ("nan", [f32::NAN, 0.5, -0.5]),
            ("inf", [f32::INFINITY, f32::NEG_INFINITY, 1.0]),
            ("afv_max_safe", [f32::MAX / 4.0, -(f32::MAX / 4.0), 1.0]),
            (
                "afv_just_above",
                [
                    (f32::MAX / 4.0).next_up(),
                    -((f32::MAX / 4.0).next_up()),
                    1.0,
                ],
            ),
            ("f32_max", [f32::MAX, -f32::MAX, f32::MIN_POSITIVE]),
        ];
        let bias_cases: [(&str, [f32; 4]); 3] = [
            ("zero_bias", [0.0, 0.0, 0.0, 0.0]),
            ("pos_bias", [0.5, 0.5, 0.5, 0.145]),
            ("neg_bias", [-0.75, -0.5, -0.25, 0.1]),
        ];

        for transform_type in ONE_BLOCK_TRANSFORMS {
            assert_eq!(covered_blocks_x(transform_type), 1);
            assert_eq!(covered_blocks_y(transform_type), 1);

            for (dc_name, dcs) in dc_cases {
                for (bias_name, biases) in bias_cases {
                    assert_dc_only_matches_generic(
                        &format!("{dc_name}/{bias_name}"),
                        transform_type,
                        dcs,
                        [&zero_q, &zero_q, &zero_q],
                        [true, true, true],
                        biases,
                        0.35,
                        -0.25,
                        [0, 0, 0],
                        [0, 0, 0],
                        1,
                        1,
                        &dequant_matrices,
                    );
                }
            }

            // Explicit +0.0 with negative biases and both positive/negative CfL multipliers.
            for (cfl_name, x_cc, b_cc) in [
                ("pos_cfl", 0.35, 0.25),
                ("neg_cfl", -0.35, -0.25),
                ("zero_cfl", 0.0, 0.0),
            ] {
                assert_dc_only_matches_generic(
                    &format!("pos_zero_neg_bias_{cfl_name}"),
                    transform_type,
                    [0.0, 0.0, 0.0],
                    [&zero_q, &zero_q, &zero_q],
                    [true, true, true],
                    [-0.75, -0.5, -0.25, -0.1],
                    x_cc,
                    b_cc,
                    [0, 0, 0],
                    [0, 0, 0],
                    1,
                    1,
                    &dequant_matrices,
                );
            }

            // Mixed CfL cases (only a subset of channels constant-filled).
            assert_dc_only_matches_generic(
                "mixed_y_ac_x_cfl_zero",
                transform_type,
                [0.25, -0.5, 0.75],
                [&zero_q, &nonzero_q, &zero_q],
                [true, false, false],
                [0.5, 0.5, 0.5, 0.145],
                0.0,
                0.35,
                [0, 0, 0],
                [0, 0, 0],
                0,
                0,
                &dequant_matrices,
            );
            assert_dc_only_matches_generic(
                "mixed_y_ac_b_cfl_zero",
                transform_type,
                [0.25, -0.5, 0.75],
                [&zero_q, &nonzero_q, &zero_q],
                [false, false, true],
                [-0.5, -0.5, -0.5, 0.145],
                -0.35,
                0.0,
                [0, 0, 0],
                [0, 0, 0],
                0,
                0,
                &dequant_matrices,
            );
            assert_dc_only_matches_generic(
                "mixed_x_ac_yb_dc_only",
                transform_type,
                [0.25, -0.5, 0.75],
                [&nonzero_q, &zero_q, &zero_q],
                [false, true, true],
                [0.5, 0.5, 0.5, 0.145],
                0.35,
                -0.25,
                [0, 0, 0],
                [0, 0, 0],
                0,
                0,
                &dequant_matrices,
            );
            assert_dc_only_matches_generic(
                "mixed_b_ac_xy_dc_only",
                transform_type,
                [0.25, -0.5, 0.75],
                [&zero_q, &zero_q, &nonzero_q],
                [true, true, false],
                [0.5, 0.5, 0.5, 0.145],
                0.35,
                -0.25,
                [0, 0, 0],
                [0, 0, 0],
                0,
                0,
                &dequant_matrices,
            );
        }

        // Subsampling modes (4:2:0, 4:2:2, and luma-subsampled) across even and odd blocks.
        for (sub_name, hshift, vshift) in [
            ("420", [1, 0, 1], [1, 0, 1]),
            ("422", [1, 0, 1], [0, 0, 0]),
            ("y_sub", [0, 1, 0], [0, 0, 0]),
        ] {
            for (bx, by) in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 2)] {
                assert_dc_only_matches_generic(
                    &format!("sub_{sub_name}_{bx}_{by}_all_dc"),
                    HfTransformType::DCT,
                    [0.25, -0.5, 0.75],
                    [&zero_q, &zero_q, &zero_q],
                    [true, true, true],
                    [0.5, 0.5, 0.5, 0.145],
                    0.0,
                    0.0,
                    hshift,
                    vshift,
                    bx,
                    by,
                    &dequant_matrices,
                );
                assert_dc_only_matches_generic(
                    &format!("sub_{sub_name}_{bx}_{by}_mixed"),
                    HfTransformType::DCT,
                    [-0.0, 0.5, 0.75],
                    [&zero_q, &nonzero_q, &zero_q],
                    [true, false, true],
                    [-0.5, 0.5, -0.5, 0.145],
                    0.0,
                    0.0,
                    hshift,
                    vshift,
                    bx,
                    by,
                    &dequant_matrices,
                );
            }
        }
    }
}
