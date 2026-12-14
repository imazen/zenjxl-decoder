// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::{
    error::{Error, Result},
    headers::modular::WeightedHeader,
    image::Image,
    util::TryVecExt,
};
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use num_derive::FromPrimitive;
use num_traits::FromPrimitive;
use whereat::at;

#[repr(u8)]
#[derive(Debug, FromPrimitive, Clone, Copy, PartialEq, Eq)]
pub enum Predictor {
    Zero = 0,
    West = 1,
    North = 2,
    AverageWestAndNorth = 3,
    Select = 4,
    Gradient = 5,
    Weighted = 6,
    NorthEast = 7,
    NorthWest = 8,
    WestWest = 9,
    AverageWestAndNorthWest = 10,
    AverageNorthAndNorthWest = 11,
    AverageNorthAndNorthEast = 12,
    AverageAll = 13,
}

impl Predictor {
    pub fn requires_full_row(&self) -> bool {
        matches!(
            self,
            Predictor::Weighted
                | Predictor::NorthEast
                | Predictor::AverageNorthAndNorthEast
                | Predictor::AverageAll
        )
    }
}

impl TryFrom<u32> for Predictor {
    type Error = Error;

    fn try_from(value: u32) -> Result<Self, Error> {
        Self::from_u32(value).ok_or(Error::InvalidPredictor(value))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PredictionData {
    pub left: i32,
    pub top: i32,
    pub toptop: i32,
    pub topleft: i32,
    pub topright: i32,
    pub leftleft: i32,
    pub toprightright: i32,
}

impl PredictionData {
    #[inline(always)]
    pub fn update_for_interior_row_fast(
        self,
        cur: i32,
        toprightright: i32,
        toptop: i32,
    ) -> PredictionData {
        Self {
            left: cur,
            top: self.topright,
            toptop,
            topleft: self.top,
            topright: self.toprightright,
            leftleft: self.left,
            toprightright,
        }
    }

    #[inline(always)]
    pub fn update_for_interior_row(
        self,
        row_top: &[i32],
        row_toptop: &[i32],
        x: usize,
        cur: i32,
        needs_top: bool,
        needs_toptop: bool,
    ) -> PredictionData {
        debug_assert!(x > 1);
        debug_assert!(x + 2 < row_top.len());
        let left = cur;
        let top = self.topright;
        let topleft = self.top;
        let topright = self.toprightright;
        let leftleft = self.left;
        let toptop = if needs_toptop { row_toptop[x] } else { 0 };
        let toprightright = if needs_top { row_top[x + 2] } else { 0 };
        Self {
            left,
            top,
            toptop,
            topleft,
            topright,
            leftleft,
            toprightright,
        }
    }

    #[inline(always)]
    pub fn get_rows(row: &[i32], row_top: &[i32], row_toptop: &[i32], x: usize, y: usize) -> Self {
        let left = if x > 0 {
            row[x - 1]
        } else if y > 0 {
            row_top[0]
        } else {
            0
        };
        let top = if y > 0 { row_top[x] } else { left };
        let topleft = if x > 0 && y > 0 { row_top[x - 1] } else { left };
        let topright = if x + 1 < row.len() && y > 0 {
            row_top[x + 1]
        } else {
            top
        };
        let leftleft = if x > 1 { row[x - 2] } else { left };
        let toptop = if y > 1 { row_toptop[x] } else { top };
        let toprightright = if x + 2 < row.len() && y > 0 {
            row_top[x + 2]
        } else {
            topright
        };
        Self {
            left,
            top,
            toptop,
            topleft,
            topright,
            leftleft,
            toprightright,
        }
    }

    #[allow(dead_code)] // Convenience wrapper used by some decode paths
    pub fn get(rect: &Image<i32>, x: usize, y: usize) -> Self {
        Self::get_rows(
            rect.row(y),
            rect.row(y.saturating_sub(1)),
            rect.row(y.saturating_sub(2)),
            x,
            y,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // Cross-group neighbor variant for tiled decode
    pub fn get_with_neighbors(
        rect: &Image<i32>,
        rect_left: Option<&Image<i32>>,
        rect_top: Option<&Image<i32>>,
        rect_top_left: Option<&Image<i32>>,
        rect_right: Option<&Image<i32>>,
        rect_top_right: Option<&Image<i32>>,
        x: usize,
        y: usize,
        xsize: usize,
        ysize: usize,
    ) -> Self {
        let row_y = rect.row(y);
        let left = if x > 0 {
            row_y[x - 1]
        } else if let Some(l) = rect_left {
            l.row(y)[xsize - 1]
        } else if y > 0 {
            rect.row(y - 1)[0]
        } else if let Some(t) = rect_top {
            t.row(ysize - 1)[0]
        } else {
            0
        };
        let leftleft = if x > 1 {
            row_y[x - 2]
        } else if let Some(l) = rect_left {
            l.row(y)[xsize + x - 2]
        } else {
            left
        };
        Self::from_hoisted_neighbors(
            left,
            leftleft,
            if y > 0 { Some(rect.row(y - 1)) } else { None },
            if y > 1 { Some(rect.row(y - 2)) } else { None },
            rect.size().0,
            rect_left,
            rect_top,
            rect_top_left,
            rect_right,
            rect_top_right,
            x,
            y,
            xsize,
            ysize,
        )
    }

    /// Like [`get_with_neighbors`], but takes pre-fetched values and row slices
    /// instead of an `&Image<i32>`. This avoids per-pixel `Image::row()`
    /// overhead when called in a tight loop.
    ///
    /// - `left`, `leftleft`: tracked as running variables by the caller
    /// - `row_prev`, `row_prev2`: pre-fetched (copied) once per y-iteration
    /// - Neighbor image refs: only accessed at grid boundaries (~1% of pixels)
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn from_hoisted_neighbors(
        left: i32,
        leftleft: i32,
        row_prev: Option<&[i32]>,
        row_prev2: Option<&[i32]>,
        rect_width: usize,
        rect_left: Option<&Image<i32>>,
        rect_top: Option<&Image<i32>>,
        rect_top_left: Option<&Image<i32>>,
        rect_right: Option<&Image<i32>>,
        rect_top_right: Option<&Image<i32>>,
        x: usize,
        y: usize,
        xsize: usize,
        ysize: usize,
    ) -> Self {
        let top = if let Some(rp) = row_prev {
            rp[x]
        } else if let Some(t) = rect_top {
            t.row(ysize - 1)[x]
        } else {
            left
        };
        let topleft = if x > 0 {
            if let Some(rp) = row_prev {
                rp[x - 1]
            } else if let Some(t) = rect_top {
                t.row(ysize - 1)[x - 1]
            } else {
                left
            }
        } else if y > 0 {
            if let Some(l) = rect_left {
                l.row(y - 1)[xsize - 1]
            } else {
                left
            }
        } else if let Some(tl) = rect_top_left {
            tl.row(ysize - 1)[xsize - 1]
        } else {
            left
        };
        let topright = if x + 1 < rect_width {
            if let Some(rp) = row_prev {
                rp[x + 1]
            } else if let Some(t) = rect_top {
                t.row(ysize - 1)[x + 1]
            } else {
                top
            }
        } else if y > 0 {
            if let Some(r) = rect_right {
                r.row(y - 1)[0]
            } else {
                top
            }
        } else if let Some(tr) = rect_top_right {
            tr.row(ysize - 1)[0]
        } else {
            top
        };
        let toptop = if let Some(rp2) = row_prev2 {
            rp2[x]
        } else if let Some(t) = rect_top {
            t.row(ysize + y - 2)[x]
        } else {
            top
        };
        let toprightright = if x + 2 < rect_width {
            if let Some(rp) = row_prev {
                rp[x + 2]
            } else if let Some(t) = rect_top {
                t.row(ysize - 1)[x + 2]
            } else {
                topright
            }
        } else if y > 0 {
            if let Some(r) = rect_right {
                r.row(y - 1)[x + 2 - rect_width]
            } else {
                topright
            }
        } else if let Some(tr) = rect_top_right {
            tr.row(ysize - 1)[x + 2 - rect_width]
        } else {
            topright
        };
        Self {
            left,
            top,
            toptop,
            topleft,
            topright,
            leftleft,
            toprightright,
        }
    }
}

#[inline(always)]
pub fn clamped_gradient(left: i64, top: i64, topleft: i64) -> i64 {
    // Same code/logic as libjxl.
    let min = left.min(top);
    let max = left.max(top);
    let grad = left + top - topleft;
    let grad_clamp_max = if topleft < min { max } else { grad };
    if topleft > max { min } else { grad_clamp_max }
}

impl Predictor {
    pub const NUM_PREDICTORS: u32 = Predictor::AverageAll as u32 + 1;

    #[inline(always)]
    pub fn predict_one(
        &self,
        PredictionData {
            left,
            top,
            toptop,
            topleft,
            topright,
            leftleft,
            toprightright,
        }: PredictionData,
        wp_pred: i64,
    ) -> i64 {
        match self {
            Predictor::Zero => 0,
            Predictor::West => left as i64,
            Predictor::North => top as i64,
            Predictor::Select => Self::select(left as i64, top as i64, topleft as i64),
            Predictor::Gradient => clamped_gradient(left as i64, top as i64, topleft as i64),
            Predictor::Weighted => wp_pred,
            Predictor::WestWest => leftleft as i64,
            Predictor::NorthEast => topright as i64,
            Predictor::NorthWest => topleft as i64,
            Predictor::AverageWestAndNorth => (top as i64 + left as i64) / 2,
            Predictor::AverageWestAndNorthWest => (left as i64 + topleft as i64) / 2,
            Predictor::AverageNorthAndNorthWest => (top as i64 + topleft as i64) / 2,
            Predictor::AverageNorthAndNorthEast => (top as i64 + topright as i64) / 2,
            Predictor::AverageAll => {
                (6 * top as i64 - 2 * toptop as i64
                    + 7 * left as i64
                    + leftleft as i64
                    + toprightright as i64
                    + 3 * topright as i64
                    + 8)
                    / 16
            }
        }
    }

    fn select(left: i64, top: i64, topleft: i64) -> i64 {
        let p = left + top - topleft;
        if (p - left).abs() < (p - top).abs() {
            left
        } else {
            top
        }
    }
}

/// Number of sub-predictors blended by the weighted predictor (also the
/// number of per-predictor error rows persisted across group rows).
pub(crate) const NUM_PREDICTORS: usize = 4;
const PRED_EXTRA_BITS: i64 = 3;
const PREDICTION_ROUND: i64 = ((1 << PRED_EXTRA_BITS) >> 1) - 1;
// Allows to approximate division by a number from 1 to 64.
//  for (int i = 0; i < 64; i++) divlookup[i] = (1 << 24) / (i + 1);
const DIVLOOKUP: [u32; 64] = [
    16777216, 8388608, 5592405, 4194304, 3355443, 2796202, 2396745, 2097152, 1864135, 1677721,
    1525201, 1398101, 1290555, 1198372, 1118481, 1048576, 986895, 932067, 883011, 838860, 798915,
    762600, 729444, 699050, 671088, 645277, 621378, 599186, 578524, 559240, 541200, 524288, 508400,
    493447, 479349, 466033, 453438, 441505, 430185, 419430, 409200, 399457, 390167, 381300, 372827,
    364722, 356962, 349525, 342392, 335544, 328965, 322638, 316551, 310689, 305040, 299593, 294337,
    289262, 284359, 279620, 275036, 270600, 266305, 262144,
];

// 1-based lookup table for dividing by `weight_sum` (which is in 1..=31):
// `WEIGHT_SUM_DIVLOOKUP[i] = (1 << 24) / i` for i in 1..32, with 0 at index 0.
const WEIGHT_SUM_DIVLOOKUP: [u32; 32] = [
    0, 16777216, 8388608, 5592405, 4194304, 3355443, 2796202, 2396745, 2097152, 1864135, 1677721,
    1525201, 1398101, 1290555, 1198372, 1118481, 1048576, 986895, 932067, 883011, 838860, 798915,
    762600, 729444, 699050, 671088, 645277, 621378, 599186, 578524, 559240, 541200,
];

#[inline(always)]
fn add_bits(x: i32) -> i64 {
    (x as i64) << PRED_EXTRA_BITS
}

#[inline(always)]
fn ilog2_shifted_err(err: u32) -> u32 {
    // Equivalent to `(floor_log2(err as u64 + 1) as i32 - 5).max(0) as u32`.
    // `(err as u64 + 1) >> 5` is at most 0x0800_0000, so it always fits in u32.
    ((((err as u64 + 1) >> 5) as u32) | 1).ilog2()
}

#[inline(always)]
fn ilog2_shifted_4(x: u32) -> u32 {
    ((x >> 4) | 1).ilog2()
}

#[derive(Debug, Default)]
pub struct WeightedPredictorScratch {
    pred_errors: Vec<[u32; NUM_PREDICTORS]>,
    errors: Vec<i32>,
}

#[derive(Debug)]
pub struct WeightedPredictorState {
    prediction: [i64; NUM_PREDICTORS],
    pred: i64,
    row_len: usize,
    /// Two contiguous rows of predictor error 4-tuples: row `r` is at
    /// `r * row_len .. (r + 1) * row_len` (`16` bytes per column, no padding).
    pred_errors: Vec<[u32; NUM_PREDICTORS]>,
    /// Two contiguous rows of signed prediction errors: row `r` is at
    /// `r * row_len .. (r + 1) * row_len`, with slot `x + 1` holding column `x`
    /// and slot `0` always 0 (representing `x = -1`).
    errors: Vec<i32>,
    w: [u8; 4],
    p1c: u8,
    p2c: u8,
    p3c: [u8; 5],
    is_default: bool,
}

impl WeightedPredictorState {
    pub fn new(wp_header: &WeightedHeader, xsize: usize) -> Result<WeightedPredictorState> {
        let row_len = xsize.checked_add(2).unwrap();
        let total = row_len.checked_mul(2).unwrap();
        let pred_errors =
            Vec::try_from_elem([0u32; NUM_PREDICTORS], total).map_err(|e| at!(Error::from(e)))?;
        let errors = Vec::try_from_elem(0i32, total).map_err(|e| at!(Error::from(e)))?;
        Ok(Self::from_parts(wp_header, row_len, pred_errors, errors))
    }

    pub fn take_from_scratch(
        wp_header: &WeightedHeader,
        xsize: usize,
        scratch: &mut WeightedPredictorScratch,
    ) -> Result<WeightedPredictorState> {
        let row_len = xsize.checked_add(2).unwrap();
        let total = row_len.checked_mul(2).unwrap();
        let mut pred_errors = core::mem::take(&mut scratch.pred_errors);
        pred_errors.clear();
        if pred_errors.capacity() < total {
            pred_errors
                .try_reserve(total - pred_errors.capacity())
                .map_err(|e| at!(Error::from(e)))?;
        }
        pred_errors.resize(total, [0u32; NUM_PREDICTORS]);

        let mut errors = core::mem::take(&mut scratch.errors);
        errors.clear();
        if errors.capacity() < total {
            errors
                .try_reserve(total - errors.capacity())
                .map_err(|e| at!(Error::from(e)))?;
        }
        errors.resize(total, 0i32);

        Ok(Self::from_parts(wp_header, row_len, pred_errors, errors))
    }

    pub fn return_to_scratch(self, scratch: &mut WeightedPredictorScratch) {
        scratch.pred_errors = self.pred_errors;
        scratch.errors = self.errors;
    }

    #[inline(always)]
    pub(crate) fn is_default(&self) -> bool {
        self.is_default
    }

    fn from_parts(
        wp_header: &WeightedHeader,
        row_len: usize,
        pred_errors: Vec<[u32; NUM_PREDICTORS]>,
        errors: Vec<i32>,
    ) -> WeightedPredictorState {
        let is_default = wp_header.p1c == 16
            && wp_header.p2c == 10
            && wp_header.p3ca == 7
            && wp_header.p3cb == 7
            && wp_header.p3cc == 7
            && wp_header.p3cd == 0
            && wp_header.p3ce == 0
            && wp_header.w0 == 13
            && wp_header.w1 == 12
            && wp_header.w2 == 12
            && wp_header.w3 == 12;
        WeightedPredictorState {
            prediction: [0; NUM_PREDICTORS],
            pred: 0,
            row_len,
            pred_errors,
            errors,
            w: [
                wp_header.w0 as u8,
                wp_header.w1 as u8,
                wp_header.w2 as u8,
                wp_header.w3 as u8,
            ],
            p1c: wp_header.p1c as u8,
            p2c: wp_header.p2c as u8,
            p3c: [
                wp_header.p3ca as u8,
                wp_header.p3cb as u8,
                wp_header.p3cc as u8,
                wp_header.p3cd as u8,
                wp_header.p3ce as u8,
            ],
            is_default,
        }
    }

    /// Persist the state needed to continue prediction on the next group
    /// row. The next group row starts at `y == 0` (even parity), which reads
    /// its "previous row" from slot 0 (`prev_row = 0`); group rows have an
    /// even number of rows, so the last row processed here was odd and wrote
    /// slot 0. `wp_image` is `(xsize + 2) x (1 + NUM_PREDICTORS)`:
    /// row 0 holds `error`, rows 1.. hold one predictor's errors each.
    pub fn save_state(&self, wp_image: &mut Image<i32>, xsize: usize) {
        let row_stride = xsize + 2;
        assert_eq!(wp_image.size(), (row_stride, 1 + NUM_PREDICTORS));
        let dst_err = wp_image.row_mut(0);
        dst_err.copy_from_slice(&self.errors[..row_stride]);
        for p in 0..NUM_PREDICTORS {
            let dst = wp_image.row_mut(1 + p);
            for (d, s) in dst.iter_mut().zip(&self.pred_errors[..row_stride]) {
                *d = s[p] as i32;
            }
        }
    }

    pub fn restore_state(&mut self, wp_image: &Image<i32>, xsize: usize) {
        let row_stride = xsize + 2;
        assert_eq!(wp_image.size(), (row_stride, 1 + NUM_PREDICTORS));
        let src_err = wp_image.row(0);
        self.errors[..row_stride].copy_from_slice(src_err);
        for p in 0..NUM_PREDICTORS {
            let src = wp_image.row(1 + p);
            for (d, &s) in self.pred_errors[..row_stride].iter_mut().zip(src) {
                d[p] = s as u32;
            }
        }
    }

    #[inline(always)]
    pub fn update_errors(&mut self, correct_val: i32, pos: (usize, usize), _xsize: usize) {
        let x = pos.0 & (isize::MAX as usize);
        assert!(x + 1 < self.row_len);

        let cur_off = ((pos.1 & 1) ^ 1) * self.row_len;
        let prev_off = (pos.1 & 1) * self.row_len;

        let val = add_bits(correct_val);
        self.errors[cur_off + x + 1] = (self.pred - val) as i32;

        let err0 =
            (((self.prediction[0] - val).abs() + PREDICTION_ROUND) >> PRED_EXTRA_BITS) as u32;
        let err1 =
            (((self.prediction[1] - val).abs() + PREDICTION_ROUND) >> PRED_EXTRA_BITS) as u32;
        let err2 =
            (((self.prediction[2] - val).abs() + PREDICTION_ROUND) >> PRED_EXTRA_BITS) as u32;
        let err3 =
            (((self.prediction[3] - val).abs() + PREDICTION_ROUND) >> PRED_EXTRA_BITS) as u32;

        self.pred_errors[cur_off + x] = [err0, err1, err2, err3];

        let prev_errors = &mut self.pred_errors[prev_off + x + 1];
        prev_errors[0] = prev_errors[0].wrapping_add(err0);
        prev_errors[1] = prev_errors[1].wrapping_add(err1);
        prev_errors[2] = prev_errors[2].wrapping_add(err2);
        prev_errors[3] = prev_errors[3].wrapping_add(err3);
    }

    /// Creates a row cursor that keeps `te_w`, `te_n`, `te_nw`, `carry_n`, and
    /// `carry_nw` in registers across sequential `x = 0..xsize` samples.
    /// `prev_pred` is read-only for the entire row, avoiding both store-to-load
    /// forwarding stalls and unnecessary stores to the previous row's errors.
    #[inline(always)]
    pub(crate) fn row_cursor(&mut self, y: usize, xsize: usize) -> WpRowCursor<'_> {
        debug_assert!(xsize + 1 < self.row_len);
        let row_len = self.row_len;
        let (pe0, pe1) = self.pred_errors.split_at_mut(row_len);
        let (e0, e1) = self.errors.split_at_mut(row_len);
        let (prev_pred, cur_pred, prev_err, cur_err) = if y & 1 == 0 {
            (
                &pe0[..xsize],
                &mut pe1[..xsize],
                &e0[..xsize + 2],
                &mut e1[..xsize + 2],
            )
        } else {
            (
                &pe1[..xsize],
                &mut pe0[..xsize],
                &e1[..xsize + 2],
                &mut e0[..xsize + 2],
            )
        };
        let init_n = prev_pred[0];
        let init_te = prev_err[1] as i64;
        WpRowCursor {
            prev_pred,
            cur_pred,
            prev_err,
            cur_err,
            xsize,
            w: self.w,
            p1c: self.p1c,
            p2c: self.p2c,
            p3c: self.p3c,
            te_w: 0,
            carry_te_nw: init_te,
            carry_te_n: init_te,
            carry_n: init_n,
            carry_nw: init_n,
            prediction: [0; NUM_PREDICTORS],
            pred: 0,
            last_errors_ne: init_n,
        }
    }

    /// Decodes row `y` of a channel whose tree is the weighted predictor
    /// alone: for each sample, `read(property)` returns the decoded
    /// residual for WP property `property`, which is added to the WP
    /// prediction.
    #[inline(always)]
    pub fn decode_row(
        &mut self,
        y: usize,
        row: &mut [i32],
        row_top: &[i32],
        row_toptop: &[i32],
        mut read: impl FnMut(i32) -> i32,
    ) {
        let xsize = row.len();
        let is_default = self.is_default;
        let mut cursor = self.row_cursor(y, xsize);
        if is_default {
            for x in 0..xsize {
                let data = PredictionData::get_rows(row, row_top, row_toptop, x, y);
                let (wp_pred, prop) = cursor.predict_and_property::<true>(x, &data);
                let val = read(prop).wrapping_add(wp_pred as i32);
                row[x] = val;
                cursor.update_errors(x, val);
            }
        } else {
            for x in 0..xsize {
                let data = PredictionData::get_rows(row, row_top, row_toptop, x, y);
                let (wp_pred, prop) = cursor.predict_and_property::<false>(x, &data);
                let val = read(prop).wrapping_add(wp_pred as i32);
                row[x] = val;
                cursor.update_errors(x, val);
            }
        }
    }

    #[inline(always)]
    pub fn predict_and_property(
        &mut self,
        pos: (usize, usize),
        xsize: usize,
        data: &PredictionData,
    ) -> (i64, i32) {
        let x = pos.0 & (isize::MAX as usize);
        assert!(x + 1 < self.row_len);

        let cur_off = ((pos.1 & 1) ^ 1) * self.row_len;
        let prev_off = (pos.1 & 1) * self.row_len;

        let pos_ne = (x + 1).min(xsize - 1);
        let pos_nw = x.saturating_sub(1);

        let err_n = self.pred_errors[prev_off + x];
        let err_ne = self.pred_errors[prev_off + pos_ne];
        let err_nw = self.pred_errors[prev_off + pos_nw];

        let te_w = self.errors[cur_off + x] as i64;
        let te_n = self.errors[prev_off + x + 1] as i64;
        let te_nw = self.errors[prev_off + pos_nw + 1] as i64;
        let te_ne = self.errors[prev_off + pos_ne + 1] as i64;

        let (prediction, pred, prop) = if self.is_default {
            compute_wp_core::<true>(
                &self.w, self.p1c, self.p2c, &self.p3c, err_n, err_ne, err_nw, te_w, te_n, te_nw,
                te_ne, data,
            )
        } else {
            compute_wp_core::<false>(
                &self.w, self.p1c, self.p2c, &self.p3c, err_n, err_ne, err_nw, te_w, te_n, te_nw,
                te_ne, data,
            )
        };
        self.prediction = prediction;
        self.pred = pred;
        ((pred + PREDICTION_ROUND) >> PRED_EXTRA_BITS, prop)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compute_wp_core<const DEFAULT_WP: bool>(
    w_cfg: &[u8; 4],
    p1c: u8,
    p2c: u8,
    p3c: &[u8; 5],
    err_n: [u32; NUM_PREDICTORS],
    err_ne: [u32; NUM_PREDICTORS],
    err_nw: [u32; NUM_PREDICTORS],
    te_w: i64,
    te_n: i64,
    te_nw: i64,
    te_ne: i64,
    data: &PredictionData,
) -> ([i64; NUM_PREDICTORS], i64, i32) {
    let err0 = err_n[0].wrapping_add(err_ne[0]).wrapping_add(err_nw[0]);
    let err1 = err_n[1].wrapping_add(err_ne[1]).wrapping_add(err_nw[1]);
    let err2 = err_n[2].wrapping_add(err_ne[2]).wrapping_add(err_nw[2]);
    let err3 = err_n[3].wrapping_add(err_ne[3]).wrapping_add(err_nw[3]);

    let shift0 = ilog2_shifted_err(err0);
    let shift1 = ilog2_shifted_err(err1);
    let shift2 = ilog2_shifted_err(err2);
    let shift3 = ilog2_shifted_err(err3);

    let div0 = DIVLOOKUP[((err0 >> shift0) & 63) as usize];
    let div1 = DIVLOOKUP[((err1 >> shift1) & 63) as usize];
    let div2 = DIVLOOKUP[((err2 >> shift2) & 63) as usize];
    let div3 = DIVLOOKUP[((err3 >> shift3) & 63) as usize];

    // Each `w_i <= 4 + 15 * 2^24 = 251_658_244`, so `w0 + w1 + w2 + w3 < 2^30`
    // always fits in `u32` without overflow.
    let (w0, w1, w2, w3) = if DEFAULT_WP {
        (
            4 + ((13 * div0) >> shift0),
            4 + ((12 * div1) >> shift1),
            4 + ((12 * div2) >> shift2),
            4 + ((12 * div3) >> shift3),
        )
    } else {
        (
            4 + ((w_cfg[0] as u32 * div0) >> shift0),
            4 + ((w_cfg[1] as u32 * div1) >> shift1),
            4 + ((w_cfg[2] as u32 * div2) >> shift2),
            4 + ((w_cfg[3] as u32 * div3) >> shift3),
        )
    };

    let sum_wn = te_n + te_w;

    let mut p = te_w;
    if te_n.abs() > p.abs() {
        p = te_n;
    }
    if te_nw.abs() > p.abs() {
        p = te_nw;
    }
    if te_ne.abs() > p.abs() {
        p = te_ne;
    }

    let n = add_bits(data.top);
    let w = add_bits(data.left);
    let ne = add_bits(data.topright);

    let p0 = w + ne - n;
    let (p1, p2, p3) = if DEFAULT_WP {
        (
            n - ((sum_wn + te_ne) >> 1),
            w - (((sum_wn + te_nw) * 10) >> 5),
            n - (((te_nw + te_n + te_ne) * 7) >> 5),
        )
    } else {
        let nw = add_bits(data.topleft);
        let nn = add_bits(data.toptop);
        (
            n - (((sum_wn + te_ne) * p1c as i64) >> 5),
            w - (((sum_wn + te_nw) * p2c as i64) >> 5),
            n - ((te_nw * (p3c[0] as i64)
                + (te_n * (p3c[1] as i64))
                + (te_ne * (p3c[2] as i64))
                + ((nn - n) * (p3c[3] as i64))
                + ((nw - w) * (p3c[4] as i64)))
                >> 5),
        )
    };

    let log_weight_m4 = ilog2_shifted_4(w0 + w1 + w2 + w3);

    let w0s = (w0 >> log_weight_m4) as i64;
    let w1s = (w1 >> log_weight_m4) as i64;
    let w2s = (w2 >> log_weight_m4) as i64;
    let w3s = (w3 >> log_weight_m4) as i64;

    let weight_sum = w0s + w1s + w2s + w3s;

    let sum = (weight_sum >> 1) - 1 + w0s * p0 + w1s * p1 + w2s * p2 + w3s * p3;

    let div_sum = WEIGHT_SUM_DIVLOOKUP[(weight_sum as usize) & 31] as i64;
    let mut pred = (sum * div_sum) >> 24;

    if ((te_n ^ te_w) | (te_n ^ te_nw)) <= 0 {
        let mx = w.max(ne.max(n));
        let mn = w.min(ne.min(n));
        pred = mn.max(mx.min(pred));
    }

    ([p0, p1, p2, p3], pred, p as i32)
}

/// Register-carried row cursor for sequential `x = 0..xsize` WP decoding.
pub(crate) struct WpRowCursor<'a> {
    prev_pred: &'a [[u32; NUM_PREDICTORS]],
    cur_pred: &'a mut [[u32; NUM_PREDICTORS]],
    prev_err: &'a [i32],
    cur_err: &'a mut [i32],
    xsize: usize,
    w: [u8; 4],
    p1c: u8,
    p2c: u8,
    p3c: [u8; 5],
    te_w: i64,
    carry_te_nw: i64,
    carry_te_n: i64,
    carry_n: [u32; NUM_PREDICTORS],
    carry_nw: [u32; NUM_PREDICTORS],
    prediction: [i64; NUM_PREDICTORS],
    pred: i64,
    last_errors_ne: [u32; NUM_PREDICTORS],
}

impl WpRowCursor<'_> {
    #[inline(always)]
    pub(crate) fn predict_and_property<const DEFAULT_WP: bool>(
        &mut self,
        x: usize,
        data: &PredictionData,
    ) -> (i64, i32) {
        let err_n = self.carry_n;
        let err_nw = self.carry_nw;
        let (err_ne, te_ne) = if x + 1 < self.xsize {
            (self.prev_pred[x + 1], self.prev_err[x + 2] as i64)
        } else {
            (err_n, self.carry_te_n)
        };

        let te_nw = self.carry_te_nw;
        let te_n = self.carry_te_n;
        self.carry_te_nw = te_n;
        self.carry_te_n = te_ne;

        let (prediction, pred, prop) = compute_wp_core::<DEFAULT_WP>(
            &self.w, self.p1c, self.p2c, &self.p3c, err_n, err_ne, err_nw, self.te_w, te_n, te_nw,
            te_ne, data,
        );
        self.prediction = prediction;
        self.pred = pred;
        self.last_errors_ne = err_ne;
        ((pred + PREDICTION_ROUND) >> PRED_EXTRA_BITS, prop)
    }

    /// Interior variant (`2 <= x < xsize - 2`): avoids edge checks on `x + 1`.
    #[inline(always)]
    pub(crate) fn predict_and_property_interior<const DEFAULT_WP: bool>(
        &mut self,
        x: usize,
        data: &PredictionData,
    ) -> (i64, i32) {
        debug_assert!(x >= 1 && x + 1 < self.xsize);
        let err_n = self.carry_n;
        let err_nw = self.carry_nw;
        let err_ne = self.prev_pred[x + 1];

        let te_nw = self.carry_te_nw;
        let te_n = self.carry_te_n;
        let te_ne = self.prev_err[x + 2] as i64;
        self.carry_te_nw = te_n;
        self.carry_te_n = te_ne;

        let (prediction, pred, prop) = compute_wp_core::<DEFAULT_WP>(
            &self.w, self.p1c, self.p2c, &self.p3c, err_n, err_ne, err_nw, self.te_w, te_n, te_nw,
            te_ne, data,
        );
        self.prediction = prediction;
        self.pred = pred;
        self.last_errors_ne = err_ne;
        ((pred + PREDICTION_ROUND) >> PRED_EXTRA_BITS, prop)
    }

    #[inline(always)]
    pub(crate) fn update_errors(&mut self, x: usize, correct_val: i32) {
        let val = add_bits(correct_val);
        let e = (self.pred - val) as i32;
        self.cur_err[x + 1] = e;
        self.te_w = e as i64;

        let err0 =
            (((self.prediction[0] - val).abs() + PREDICTION_ROUND) >> PRED_EXTRA_BITS) as u32;
        let err1 =
            (((self.prediction[1] - val).abs() + PREDICTION_ROUND) >> PRED_EXTRA_BITS) as u32;
        let err2 =
            (((self.prediction[2] - val).abs() + PREDICTION_ROUND) >> PRED_EXTRA_BITS) as u32;
        let err3 =
            (((self.prediction[3] - val).abs() + PREDICTION_ROUND) >> PRED_EXTRA_BITS) as u32;

        self.cur_pred[x] = [err0, err1, err2, err3];

        // Carry updated `prev_pred[x + 1]` in registers without writing back to
        // `prev_pred` (row `y + 1` overwrites `prev_pred` as its `cur_pred`).
        let base = self.last_errors_ne;
        self.carry_nw = self.carry_n;
        self.carry_n = [
            base[0].wrapping_add(err0),
            base[1].wrapping_add(err1),
            base[2].wrapping_add(err2),
            base[3].wrapping_add(err3),
        ];
    }
}

#[cfg(test)]
mod tests {
    use crate::headers::modular::{GroupHeader, WeightedHeader};

    use super::{PredictionData, WeightedPredictorState};

    struct SimpleRandom {
        out: i64,
    }

    impl SimpleRandom {
        fn new() -> SimpleRandom {
            SimpleRandom { out: 1 }
        }
        fn next(&mut self) -> i64 {
            self.out = self.out * 48271 % 0x7fffffff;
            self.out
        }
    }

    fn step(
        rng: &mut SimpleRandom,
        state: &mut WeightedPredictorState,
        xsize: usize,
        ysize: usize,
    ) -> (i64, i32) {
        let pos = (rng.next() as usize % xsize, rng.next() as usize % ysize);
        let res = state.predict_and_property(
            pos,
            xsize,
            &PredictionData {
                top: rng.next() as i32 % 256,
                left: rng.next() as i32 % 256,
                topright: rng.next() as i32 % 256,
                topleft: rng.next() as i32 % 256,
                toptop: rng.next() as i32 % 256,
                leftleft: 0,
                toprightright: 0,
            },
        );
        state.update_errors((rng.next() % 256) as i32, pos, xsize);
        res
    }

    #[test]
    fn predict_and_update_errors() {
        let mut rng = SimpleRandom::new();
        let header = GroupHeader {
            use_global_tree: false,
            wp_header: WeightedHeader {
                all_default: true,
                p1c: rng.next() as u32 % 32,
                p2c: rng.next() as u32 % 32,
                p3ca: rng.next() as u32 % 32,
                p3cb: rng.next() as u32 % 32,
                p3cc: rng.next() as u32 % 32,
                p3cd: rng.next() as u32 % 32,
                p3ce: rng.next() as u32 % 32,
                w0: rng.next() as u32 % 16,
                w1: rng.next() as u32 % 16,
                w2: rng.next() as u32 % 16,
                w3: rng.next() as u32 % 16,
            },
            transforms: Vec::new(),
        };
        let xsize = 8;
        let ysize = 8;
        let mut state = WeightedPredictorState::new(&header.wp_header, xsize).unwrap();
        // The golden number results are generated by using the libjxl predictor with the same input numbers.
        assert_eq!(step(&mut rng, &mut state, xsize, ysize), (135i64, 0i32));
        assert_eq!(step(&mut rng, &mut state, xsize, ysize), (110i64, -60i32));
        assert_eq!(step(&mut rng, &mut state, xsize, ysize), (165i64, 0i32));
        assert_eq!(step(&mut rng, &mut state, xsize, ysize), (153i64, -60i32));
    }
}
