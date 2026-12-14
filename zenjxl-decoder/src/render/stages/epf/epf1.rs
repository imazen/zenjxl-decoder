// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::{
    BLOCK_DIM, MIN_SIGMA,
    features::epf::SigmaSource,
    render::{
        Channels, ChannelsMut, RenderPipelineInOutStage,
        stages::epf::common::{get_sigma, prepare_sad_mul_storage, uniform_sigma},
    },
};

use jxl_simd::{F32SimdVec, SimdDescriptor, SimdMask, simd_function};

/// 3x3 plus-shaped kernel with 5 SADs per pixel (3x3 plus-shaped). So this makes this filter a 5x5 filter.
pub struct Epf1Stage {
    /// Multiplier for sigma in pass 1
    sigma_scale: f32,
    /// (inverse) multiplier for sigma on borders
    border_sad_mul: f32,
    channel_scale: [f32; 3],
    sigma: SigmaSource,
}

impl core::fmt::Display for Epf1Stage {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "EPF stage 1 with sigma scale: {}, border_sad_mul: {}",
            self.sigma_scale, self.border_sad_mul
        )
    }
}

impl Epf1Stage {
    pub fn new(
        sigma_scale: f32,
        border_sad_mul: f32,
        channel_scale: [f32; 3],
        sigma: SigmaSource,
    ) -> Self {
        Self {
            sigma,
            sigma_scale,
            channel_scale,
            border_sad_mul,
        }
    }
}

simd_function!(
epf1_process_row_chunk_dispatch,
d: D,
fn epf1_process_row_chunk(
    stage: &Epf1Stage,
    pos: (usize, usize),
    xsize: usize,
    input_rows: &Channels<f32>,
    output_rows: &mut ChannelsMut<f32>,
) {
    let (xpos, ypos) = pos;
    assert_eq!(input_rows.len(), 3);
    assert_eq!(output_rows.len(), 3);

    // Extract all row references upfront and assert lengths once.
    // This lets LLVM prove bounds checks are unnecessary in the hot loop.
    // EPF1 has BORDER=2, so 5 input rows per channel (indices 0-4).
    // Max column access: row[4 + x] where x goes up to xsize - VEC_LEN,
    // and load reads VEC_LEN elements. So min row len = 4 + xsize.
    let min_in_len = 4 + xsize;
    let min_out_len = xsize;

    let rows = input_rows.rows();
    let rpc = input_rows.rows_per_channel;
    assert!(rpc >= 5);
    assert!(rows.len() >= 3 * rpc);

    // Extract channel row slices (5 rows each) with length assertions.
    // Indexing with constants after the assertion lets LLVM eliminate
    // bounds checks on row selection in the hot loop.
    // The 15 input rows and 3 output rows as locals: read through the row
    // tables, LLVM reloaded every row pointer after each output store.
    // Trimmed to one common length, so a single bounds check per vector
    // covers all 15 rows.
    let common_len = (0..15).map(|i| rows[i / 5 * rpc + i % 5].len()).min().unwrap();
    assert!(common_len >= min_in_len);
    let channels: [[&[f32]; 5]; 3] =
        core::array::from_fn(|c| core::array::from_fn(|r| &rows[c * rpc + r][..common_len]));

    let out_rpc = output_rows.rows_per_channel;
    assert!(out_rpc >= 1);
    // The three output rows as locals trimmed to one length: read through
    // the row table, their pointers and lengths were reloaded and each
    // store checked separately.
    let (out_x, rest) = output_rows.rows_mut().split_at_mut(out_rpc);
    let (out_y, out_b) = rest.split_at_mut(out_rpc);
    let out_len = out_x[0].len().min(out_y[0].len()).min(out_b[0].len());
    assert!(out_len >= min_out_len);
    let out_rows: [&mut [f32]; 3] = [
        &mut out_x[0][..out_len],
        &mut out_y[0][..out_len],
        &mut out_b[0][..out_len],
    ];

    let row_sigma = stage.sigma.row(ypos / BLOCK_DIM);

    let sm = stage.sigma_scale * 1.65;
    let bsm = sm * stage.border_sad_mul;
    let sad_mul_storage = prepare_sad_mul_storage(xpos, ypos, sm, bsm);

    let scale_vec: [D::F32Vec; 3] = stage.channel_scale.map(|s| D::F32Vec::splat(d, s));

    // The last start position of a `window` and of an output vector: checked
    // once per vector below, it covers the bounds checks of all 15 input
    // rows' windows and the 3 output rows, each set of one length.
    let last_window = common_len
        .checked_sub(D::F32Vec::LEN + 4)
        .expect("rows shorter than one window")
        .min(out_len.checked_sub(D::F32Vec::LEN).expect("output shorter than one vector"));
    for x in (0..xsize).step_by(D::F32Vec::LEN) {
        assert!(x <= last_window);
        // Scalar skip test when the vector lies in one block, as in libjxl.
        let uniform = uniform_sigma::<D>(x + xpos, row_sigma);
        if uniform.is_some_and(|s| s < MIN_SIGMA) {
            for c in 0..3 {
                D::F32Vec::load_from(d, channels[c][2], 2 + x)
                    .store_at(out_rows[c], x);
            }
            continue;
        }
        let sigma = match uniform {
            Some(s) => D::F32Vec::splat(d, s),
            None => get_sigma(d, x + xpos, row_sigma),
        };
        let sad_mul = D::F32Vec::load_from(d, &sad_mul_storage, x % 8);

        let sigma_mask = D::F32Vec::splat(d, MIN_SIGMA).gt(sigma);
        if uniform.is_none() && sigma_mask.all() {
            for c in 0..3 {
                D::F32Vec::load_from(d, channels[c][2], 2 + x)
                    .store_at(out_rows[c], x);
            }
            continue;
        }

        // Channels are passed by constant index so each helper sees its
        // five rows as values, not through a table it would reload.
        let mut sads = [D::F32Vec::splat(d, 0.0); 4];
        channel_sads(d, &channels[0], x, scale_vec[0], &mut sads);
        channel_sads(d, &channels[1], x, scale_vec[1], &mut sads);
        channel_sads(d, &channels[2], x, scale_vec[2], &mut sads);

        // Compute output based on SADs
        let inv_sigma = sigma * sad_mul;
        let mut w = D::F32Vec::splat(d, 1.0);
        for sad in sads.iter_mut() {
            *sad = sad
                .mul_add(inv_sigma, D::F32Vec::splat(d, 1.0))
                .max(D::F32Vec::splat(d, 0.0));
            w += *sad;
        }
        let inv_w = D::F32Vec::splat(d, 1.0) / w;
        for c in 0..3 {
            let out = channel_out(d, &channels[c], x, &sads, inv_w, sigma_mask);
            out.store_at(out_rows[c], x);
        }
    }
});

/// The `LEN + 4` samples of `row` that one vector of output at `x` reads.
/// One bounds check here; loads at constant offsets into it need none.
#[inline(always)]
fn window<D: SimdDescriptor>(row: &[f32], x: usize) -> &[f32] {
    &row[x..x + D::F32Vec::LEN + 4]
}

/// Adds one channel's contribution to the four plus-shaped SADs.
#[inline(always)]
fn channel_sads<D: SimdDescriptor>(
    d: D,
    rows: &[&[f32]; 5],
    x: usize,
    scale: D::F32Vec,
    sads: &mut [D::F32Vec; 4],
) {
    let ch = [
        window::<D>(rows[0], x),
        window::<D>(rows[1], x),
        window::<D>(rows[2], x),
        window::<D>(rows[3], x),
        window::<D>(rows[4], x),
    ];
    let p20 = D::F32Vec::load_from(d, ch[0], 2);
    let p11 = D::F32Vec::load_from(d, ch[1], 1);
    let p21 = D::F32Vec::load_from(d, ch[1], 2);
    let p31 = D::F32Vec::load_from(d, ch[1], 3);
    let p02 = D::F32Vec::load_from(d, ch[2], 0);
    let p12 = D::F32Vec::load_from(d, ch[2], 1);
    let p22 = D::F32Vec::load_from(d, ch[2], 2);
    let p32 = D::F32Vec::load_from(d, ch[2], 3);
    let p42 = D::F32Vec::load_from(d, ch[2], 4);
    let p13 = D::F32Vec::load_from(d, ch[3], 1);
    let p23 = D::F32Vec::load_from(d, ch[3], 2);
    let p33 = D::F32Vec::load_from(d, ch[3], 3);
    let p24 = D::F32Vec::load_from(d, ch[4], 2);
    let d20_21 = (p20 - p21).abs();
    let d11_21 = (p11 - p21).abs();
    let d22_21 = (p22 - p21).abs();
    let d31_21 = (p31 - p21).abs();
    let d02_12 = (p02 - p12).abs();
    let d11_12 = (p11 - p12).abs();
    let d12_22 = (p22 - p12).abs();
    let d31_32 = (p31 - p32).abs();
    let d22_32 = (p22 - p32).abs();
    let d42_32 = (p42 - p32).abs();
    let d13_12 = (p13 - p12).abs();
    let d22_23 = (p22 - p23).abs();
    let d13_23 = (p13 - p23).abs();
    let d33_23 = (p33 - p23).abs();
    let d33_32 = (p33 - p32).abs();
    let d24_23 = (p24 - p23).abs();
    sads[0] = (d20_21 + d11_12 + d22_21 + d31_32 + d22_23).mul_add(scale, sads[0]);
    sads[1] = (d11_21 + d02_12 + d12_22 + d22_32 + d13_23).mul_add(scale, sads[1]);
    sads[2] = (d31_21 + d12_22 + d22_32 + d42_32 + d33_23).mul_add(scale, sads[2]);
    sads[3] = (d22_21 + d13_12 + d22_23 + d33_32 + d24_23).mul_add(scale, sads[3]);
}

/// One channel's filtered output vector at `x`.
#[inline(always)]
fn channel_out<D: SimdDescriptor>(
    d: D,
    rows: &[&[f32]; 5],
    x: usize,
    sads: &[D::F32Vec; 4],
    inv_w: D::F32Vec,
    sigma_mask: D::Mask,
) -> D::F32Vec {
    let r1 = window::<D>(rows[1], x);
    let r2 = window::<D>(rows[2], x);
    let r3 = window::<D>(rows[3], x);
    let p22 = D::F32Vec::load_from(d, r2, 2);
    let mut out = p22;
    out = D::F32Vec::load_from(d, r3, 2).mul_add(sads[3], out);
    out = D::F32Vec::load_from(d, r2, 3).mul_add(sads[2], out);
    out = D::F32Vec::load_from(d, r2, 1).mul_add(sads[1], out);
    out = D::F32Vec::load_from(d, r1, 2).mul_add(sads[0], out);
    out *= inv_w;
    sigma_mask.if_then_else_f32(p22, out)
}

impl RenderPipelineInOutStage for Epf1Stage {
    type InputT = f32;
    type OutputT = f32;
    const SHIFT: (u8, u8) = (0, 0);
    const BORDER: (u8, u8) = (2, 2);

    fn uses_channel(&self, c: usize) -> bool {
        c < 3
    }

    fn process_row_chunk(
        &self,
        (xpos, ypos): (usize, usize),
        xsize: usize,
        input_rows: &Channels<f32>,
        output_rows: &mut ChannelsMut<f32>,
        _state: Option<&mut (dyn core::any::Any + Send)>,
    ) {
        epf1_process_row_chunk_dispatch(self, (xpos, ypos), xsize, input_rows, output_rows);
    }
}
