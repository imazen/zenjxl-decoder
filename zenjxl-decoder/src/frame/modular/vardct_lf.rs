// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use core::cmp::min;
use whereat::at;

use crate::{
    bit_reader::BitReader,
    error::{Error, Result},
    frame::{
        ColorCorrelationParams, HfMetadata,
        block_context_map::BlockContextMap,
        quantizer::{self, LfQuantFactors, QuantizerParams},
    },
    headers::{ImageMetadata, frame_header::FrameHeader},
    image::{Image, ImageRectMut, Rect},
    transforms::transform_map::*,
    util::{CeilLog2, MemoryTracker, tracing_wrappers::*},
};

use super::{
    GlobalTree, ModularChannel, ModularStreamId, TransformLimits,
    decode::decode_modular_subbitstream,
};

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
