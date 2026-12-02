// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::{
    frame::{
        modular::{ModularChannel, predict::clamped_gradient},
        quantizer::NUM_QUANT_TABLES,
    },
    headers::frame_header::FrameHeader,
    image::Image,
};
use num_traits::abs;

#[derive(Debug)]
pub enum ModularStreamId {
    GlobalData,
    VarDCTLF(usize),
    ModularLF(usize),
    LFMeta(usize),
    QuantTable(usize),
    ModularHF { pass: usize, group: usize },
}

impl ModularStreamId {
    pub fn get_id(&self, frame_header: &FrameHeader) -> usize {
        match self {
            Self::GlobalData => 0,
            Self::VarDCTLF(g) => 1 + g,
            Self::ModularLF(g) => 1 + frame_header.num_lf_groups() + g,
            Self::LFMeta(g) => 1 + frame_header.num_lf_groups() * 2 + g,
            Self::QuantTable(q) => 1 + frame_header.num_lf_groups() * 3 + q,
            Self::ModularHF { pass, group } => {
                1 + frame_header.num_lf_groups() * 3
                    + NUM_QUANT_TABLES
                    + frame_header.num_groups() * *pass
                    + *group
            }
        }
    }
}

pub(super) fn precompute_references(
    buffers: &mut [&mut ModularChannel],
    chan: usize,
    y: usize,
    references: &mut Image<i32>,
) {
    let num_extra_props = references.size().0;
    if num_extra_props == 0 {
        return;
    }
    let width = buffers[chan].data.size().0;
    let mut offset = 0;
    for i in 0..chan {
        if offset >= num_extra_props {
            break;
        }
        let j = chan - i - 1;
        if buffers[j].data.size() != buffers[chan].data.size()
            || buffers[j].shift != buffers[chan].shift
        {
            continue;
        }
        let ref_chan_row = buffers[j].data.row(y);
        if y == 0 {
            let mut vleft = 0i32;
            for (x, &v) in ref_chan_row[..width].iter().enumerate() {
                let ref_row = references.row_mut(x);
                ref_row[offset] = v.wrapping_abs();
                ref_row[offset + 1] = v;
                let diff = v as i64 - vleft as i64;
                ref_row[offset + 2] = abs(diff) as i32;
                ref_row[offset + 3] = diff as i32;
                vleft = v;
            }
        } else {
            let ref_chan_prev = buffers[j].data.row(y - 1);
            let mut vleft = 0i32;
            let mut vtopleft = 0i32;
            for x in 0..width {
                let ref_row = references.row_mut(x);
                let v = ref_chan_row[x];
                let vtop = ref_chan_prev[x];
                ref_row[offset] = v.wrapping_abs();
                ref_row[offset + 1] = v;
                let vpredicted = if x == 0 {
                    clamped_gradient(0, vtop as i64, 0)
                } else {
                    clamped_gradient(vleft as i64, vtop as i64, vtopleft as i64)
                };
                let diff = v as i64 - vpredicted;
                ref_row[offset + 2] = abs(diff) as i32;
                ref_row[offset + 3] = diff as i32;
                vleft = v;
                vtopleft = vtop;
            }
        }
        offset += 4;
    }
    // Zero any remaining unfilled reference property slots (rare: only when
    // fewer previous matching-size channels exist than `num_extra_props / 4`).
    if offset < num_extra_props {
        for x in 0..width {
            references.row_mut(x)[offset..num_extra_props].fill(0);
        }
    }
}

#[inline(always)]
pub(super) fn make_pixel(dec: i32, mul: u32, guess: i64) -> i32 {
    (guess + (mul as i64) * (dec as i64)) as i32
}
