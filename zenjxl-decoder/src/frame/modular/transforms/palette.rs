// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#[cfg(not(feature = "std"))]
use alloc::{boxed::Box, vec::Vec};
#[cfg(feature = "std")]
use std::sync::OnceLock;

use crate::{
    error::Result,
    frame::modular::{
        ModularChannel, Predictor,
        predict::{NUM_PREDICTORS, PredictionData, WeightedPredictorState},
    },
    headers::modular::WeightedHeader,
    image::Image,
};

const RGB_CHANNELS: usize = 3;

// 5x5x5 color cube for the larger cube.
const LARGE_CUBE: usize = 5;
const LARGE_CUBE_ENTRIES: usize = LARGE_CUBE * LARGE_CUBE * LARGE_CUBE;

// Smaller interleaved color cube to fill the holes of the larger cube.
const SMALL_CUBE: usize = 4;
const SMALL_CUBE_BITS: usize = 2;
// SMALL_CUBE ** 3
const LARGE_CUBE_OFFSET: usize = SMALL_CUBE * SMALL_CUBE * SMALL_CUBE;
const DELTA_PALETTE_ENTRIES: usize = 143;

fn scale<const DENOM: usize>(value: usize, bit_depth: usize) -> i32 {
    // return (value * ((1 << bit_depth) - 1)) / DENOM;
    // We only call this function with SMALL_CUBE or LARGE_CUBE - 1 as DENOM,
    // allowing us to avoid a division here.
    const {
        assert!(DENOM == 4, "denom must be 4");
    }
    ((value * ((1 << bit_depth) - 1)) >> 2) as i32
}

struct ImplicitPalette {
    deltas: [[i32; DELTA_PALETTE_ENTRIES]; RGB_CHANNELS],
    small_cube: [[i32; LARGE_CUBE_OFFSET]; RGB_CHANNELS],
    large_cube: [[i32; LARGE_CUBE_ENTRIES]; RGB_CHANNELS],
}

enum PaletteRef {
    #[cfg(feature = "std")]
    Static(&'static ImplicitPalette),
    #[cfg(not(feature = "std"))]
    Owned(Box<ImplicitPalette>),
}

impl core::ops::Deref for PaletteRef {
    type Target = ImplicitPalette;
    #[inline(always)]
    fn deref(&self) -> &ImplicitPalette {
        match self {
            #[cfg(feature = "std")]
            Self::Static(p) => p,
            #[cfg(not(feature = "std"))]
            Self::Owned(p) => p,
        }
    }
}

impl ImplicitPalette {
    fn for_bit_depth(bit_depth: usize) -> PaletteRef {
        #[cfg(feature = "std")]
        {
            static CACHE: [OnceLock<Box<ImplicitPalette>>; 25] = [const { OnceLock::new() }; 25];
            PaletteRef::Static(
                CACHE[bit_depth.min(24)].get_or_init(|| Self::build(bit_depth.min(24))),
            )
        }
        #[cfg(not(feature = "std"))]
        {
            PaletteRef::Owned(Self::build(bit_depth.min(24)))
        }
    }

    fn build(bit_depth: usize) -> Box<Self> {
        const DELTA_PALETTE: [[i32; 3]; 72] = [
            [0, 0, 0],
            [4, 4, 4],
            [11, 0, 0],
            [0, 0, -13],
            [0, -12, 0],
            [-10, -10, -10],
            [-18, -18, -18],
            [-27, -27, -27],
            [-18, -18, 0],
            [0, 0, -32],
            [-32, 0, 0],
            [-37, -37, -37],
            [0, -32, -32],
            [24, 24, 45],
            [50, 50, 50],
            [-45, -24, -24],
            [-24, -45, -45],
            [0, -24, -24],
            [-34, -34, 0],
            [-24, 0, -24],
            [-45, -45, -24],
            [64, 64, 64],
            [-32, 0, -32],
            [0, -32, 0],
            [-32, 0, 32],
            [-24, -45, -24],
            [45, 24, 45],
            [24, -24, -45],
            [-45, -24, 24],
            [80, 80, 80],
            [64, 0, 0],
            [0, 0, -64],
            [0, -64, -64],
            [-24, -24, 45],
            [96, 96, 96],
            [64, 64, 0],
            [45, -24, -24],
            [34, -34, 0],
            [112, 112, 112],
            [24, -45, -45],
            [45, 45, -24],
            [0, -32, 32],
            [24, -24, 45],
            [0, 96, 96],
            [45, -24, 24],
            [24, -45, -24],
            [-24, -45, 24],
            [0, -64, 0],
            [96, 0, 0],
            [128, 128, 128],
            [64, 0, 64],
            [144, 144, 144],
            [96, 96, 0],
            [-36, -36, 36],
            [45, -24, -45],
            [45, -45, -24],
            [0, 0, -96],
            [0, 128, 128],
            [0, 96, 0],
            [45, 24, -45],
            [-128, 0, 0],
            [24, -45, 24],
            [-45, 24, -45],
            [64, 0, -64],
            [64, -64, -64],
            [96, 0, 96],
            [45, -45, 24],
            [24, 45, -45],
            [64, 64, -64],
            [128, 128, 0],
            [0, 0, -128],
            [-24, 45, -45],
        ];
        const MULTIPLIER: [i32; 2] = [-1, 1];

        let mut deltas = [[0i32; DELTA_PALETTE_ENTRIES]; RGB_CHANNELS];
        for (c, deltas_c) in deltas.iter_mut().enumerate() {
            for (idx, slot) in deltas_c.iter_mut().enumerate() {
                let mut result = DELTA_PALETTE[(idx + 1) >> 1][c] * MULTIPLIER[idx & 1];
                if bit_depth > 8 {
                    result *= 1 << (bit_depth - 8);
                }
                *slot = result;
            }
        }

        let mut small_cube = [[0i32; LARGE_CUBE_OFFSET]; RGB_CHANNELS];
        for (c, cube_c) in small_cube.iter_mut().enumerate() {
            for (idx, slot) in cube_c.iter_mut().enumerate() {
                let shifted = idx >> (c * SMALL_CUBE_BITS);
                *slot = scale::<SMALL_CUBE>(shifted % SMALL_CUBE, bit_depth)
                    + (1 << (0.max(bit_depth as isize - 3)));
            }
        }

        let mut large_cube = [[0i32; LARGE_CUBE_ENTRIES]; RGB_CHANNELS];
        for (c, cube_c) in large_cube.iter_mut().enumerate() {
            for (idx, slot) in cube_c.iter_mut().enumerate() {
                let val = match c {
                    0 => idx,
                    1 => idx / LARGE_CUBE,
                    2 => idx / (LARGE_CUBE * LARGE_CUBE),
                    _ => unreachable!(),
                };
                *slot = scale::<{ LARGE_CUBE - 1 }>(val % LARGE_CUBE, bit_depth);
            }
        }

        Box::new(Self {
            deltas,
            small_cube,
            large_cube,
        })
    }

    #[cold]
    #[inline(never)]
    fn get_implicit(&self, index: isize, c: usize, palette_size: usize) -> i32 {
        if c >= RGB_CHANNELS {
            return 0;
        }
        if index < 0 {
            // Do not open the brackets, otherwise INT32_MIN negation could overflow.
            let idx = (-(index + 1) as usize) % DELTA_PALETTE_ENTRIES;
            self.deltas[c][idx]
        } else {
            let cube_idx = (index as usize) - palette_size;
            if cube_idx < LARGE_CUBE_OFFSET {
                self.small_cube[c][cube_idx]
            } else {
                self.large_cube[c][(cube_idx - LARGE_CUBE_OFFSET) % LARGE_CUBE_ENTRIES]
            }
        }
    }
}

#[inline(always)]
fn get_palette_from_row(
    pal_row: &[i32],
    implicit: &ImplicitPalette,
    index: isize,
    c: usize,
) -> i32 {
    let uindex = index as usize;
    if index >= 0 && uindex < pal_row.len() {
        pal_row[uindex]
    } else {
        implicit.get_implicit(index, c, pal_row.len())
    }
}

// The purpose of this function is solely to extend the interpretation of
// palette indices to implicit values. If index < nb_deltas, indicating that the
// result is a delta palette entry, it is the responsibility of the caller to
// treat it as such.
#[inline(always)]
fn get_palette_value(
    palette: &Image<i32>,
    index: isize,
    c: usize,
    palette_size: usize,
    bit_depth: usize,
) -> i32 {
    if index >= 0 && (index as usize) < palette_size {
        return palette.row(c)[index as usize];
    }
    ImplicitPalette::for_bit_depth(bit_depth).get_implicit(index, c, palette_size)
}

pub fn do_palette_step_general(
    buf_in: &ModularChannel,
    buf_pal: &ModularChannel,
    buf_out: &mut [&mut ModularChannel],
    num_colors: usize,
    num_deltas: usize,
    predictor: Predictor,
    wp_header: &WeightedHeader,
) -> Result<()> {
    let (w, h) = buf_in.data.size();
    let palette = &buf_pal.data;
    let bit_depth = buf_in.bit_depth.bits_per_sample().min(24) as usize;
    let implicit_ref = ImplicitPalette::for_bit_depth(bit_depth);
    let implicit: &ImplicitPalette = &implicit_ref;
    let palette_size = num_colors + num_deltas;

    if w == 0 {
        // Nothing to do.
        // Avoid touching "empty" channels with non-zero height.
    } else if predictor == Predictor::Zero {
        // Zero-predictor palettes clip negative indices at 0 and add 0 for
        // delta entries, so every entry is a pure lookup (upstream jxl-rs f536e2a).
        if let [out0, out1, out2] = buf_out {
            let pal0 = &palette.row(0)[..palette_size];
            let pal1 = &palette.row(1)[..palette_size];
            let pal2 = &palette.row(2)[..palette_size];
            for y in 0..h {
                let row_index = buf_in.data.row(y);
                let row0 = out0.data.row_mut(y);
                let row1 = out1.data.row_mut(y);
                let row2 = out2.data.row_mut(y);
                for (((&raw_idx, r0), r1), r2) in row_index[..w]
                    .iter()
                    .zip(&mut row0[..w])
                    .zip(&mut row1[..w])
                    .zip(&mut row2[..w])
                {
                    let idx = raw_idx.max(0) as usize;
                    if idx < palette_size {
                        *r0 = pal0[idx];
                        *r1 = pal1[idx];
                        *r2 = pal2[idx];
                    } else {
                        let ii = idx as isize;
                        *r0 = implicit.get_implicit(ii, 0, palette_size);
                        *r1 = implicit.get_implicit(ii, 1, palette_size);
                        *r2 = implicit.get_implicit(ii, 2, palette_size);
                    }
                }
            }
        } else {
            for (chan_index, out) in buf_out.iter_mut().enumerate() {
                let pal_row = &palette.row(chan_index)[..palette_size];
                for y in 0..h {
                    let row_index = buf_in.data.row(y);
                    let row_out = out.data.row_mut(y);
                    for (&raw_idx, dst) in row_index[..w].iter().zip(&mut row_out[..w]) {
                        *dst = get_palette_from_row(
                            pal_row,
                            implicit,
                            raw_idx.max(0) as isize,
                            chan_index,
                        );
                    }
                }
            }
        }
    } else if predictor == Predictor::Weighted {
        let w = buf_in.data.size().0;
        let mut row_prev_buf: Vec<i32> = Vec::new();
        let mut row_prev2_buf: Vec<i32> = Vec::new();
        for (chan_index, out) in buf_out.iter_mut().enumerate() {
            let pal_row = &palette.row(chan_index)[..palette_size];
            let mut wp_state = WeightedPredictorState::new(wp_header, w)?;
            for y in 0..h {
                let idx = buf_in.data.row(y);

                // Pre-fetch completed top rows (avoids per-pixel .row() calls)
                core::mem::swap(&mut row_prev2_buf, &mut row_prev_buf);
                if y > 0 {
                    row_prev_buf.clear();
                    row_prev_buf.extend_from_slice(out.data.row(y - 1));
                }
                let row_prev = if y > 0 {
                    Some(row_prev_buf.as_slice())
                } else {
                    None
                };
                let row_prev2 = if y > 1 {
                    Some(row_prev2_buf.as_slice())
                } else {
                    None
                };
                let out_row = out.data.row_mut(y);

                let mut last = if y > 0 { row_prev.unwrap()[0] } else { 0 };
                let mut last_last = last;

                for (x, (&index, dst)) in idx[..w].iter().zip(&mut out_row[..w]).enumerate() {
                    let palette_entry =
                        get_palette_from_row(pal_row, implicit, index as isize, chan_index);
                    let left = last;
                    let leftleft = if x > 1 { last_last } else { left };
                    // The weighted predictor must be evaluated for EVERY pixel,
                    // not only for delta indices: `update_errors` below consumes
                    // the per-predictor predictions made here, so skipping the
                    // prediction for a non-delta pixel would feed it stale
                    // values (libjxl palette.cc calls PredictNoTreeWP
                    // unconditionally; jxl-rs #791).
                    let prediction_data = PredictionData::from_hoisted_neighbors(
                        left, leftleft, row_prev, row_prev2, w, None, None, None, None, None, x, y,
                        w, h,
                    );
                    let (wp_pred, _) = wp_state.predict_and_property((x, y), w, &prediction_data);
                    let val = if index < num_deltas as i32 {
                        let pred = predictor.predict_one(prediction_data, wp_pred);
                        (pred + palette_entry as i64) as i32
                    } else {
                        palette_entry
                    };
                    *dst = val;
                    wp_state.update_errors(val, (x, y), w);
                    last_last = last;
                    last = val;
                }
            }
        }
    } else {
        let mut row_prev_buf: Vec<i32> = Vec::new();
        let mut row_prev2_buf: Vec<i32> = Vec::new();
        for (chan_index, out) in buf_out.iter_mut().enumerate() {
            let pal_row = &palette.row(chan_index)[..palette_size];
            for y in 0..h {
                let idx = buf_in.data.row(y);

                // Pre-fetch completed top rows (avoids per-pixel .row() calls)
                core::mem::swap(&mut row_prev2_buf, &mut row_prev_buf);
                if y > 0 {
                    row_prev_buf.clear();
                    row_prev_buf.extend_from_slice(out.data.row(y - 1));
                }
                let row_prev = if y > 0 {
                    Some(row_prev_buf.as_slice())
                } else {
                    None
                };
                let row_prev2 = if y > 1 {
                    Some(row_prev2_buf.as_slice())
                } else {
                    None
                };
                let out_row = out.data.row_mut(y);

                let mut last = if y > 0 { row_prev.unwrap()[0] } else { 0 };
                let mut last_last = last;

                for (x, (&index, dst)) in idx[..w].iter().zip(&mut out_row[..w]).enumerate() {
                    let palette_entry =
                        get_palette_from_row(pal_row, implicit, index as isize, chan_index);
                    let left = last;
                    let leftleft = if x > 1 { last_last } else { left };
                    let val = if index < num_deltas as i32 {
                        let prediction_data = PredictionData::from_hoisted_neighbors(
                            left, leftleft, row_prev, row_prev2, w, None, None, None, None, None,
                            x, y, w, h,
                        );
                        let pred = predictor.predict_one(prediction_data, /*wp_pred=*/ 0);
                        (pred + palette_entry as i64) as i32
                    } else {
                        palette_entry
                    };
                    *dst = val;
                    last_last = last;
                    last = val;
                }
            }
        }
    }
    Ok(())
}

/// Like `get_prediction_data` but takes pre-fetched/tracked values for the
/// main rect, avoiding per-pixel `Image::row()` overhead.
///
/// - `left`, `leftleft`: tracked as running variables by the caller
/// - `row_prev`, `row_prev2`: pre-fetched (copied) once per y-iteration
/// - Neighbor images: only accessed at grid boundaries
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn get_prediction_data_hoisted(
    left: i32,
    leftleft: i32,
    row_prev: Option<&[i32]>,
    row_prev2: Option<&[i32]>,
    rect_width: usize,
    buf: &[&mut ModularChannel],
    idx: usize,
    grid_x: usize,
    grid_y: usize,
    grid_xsize: usize,
    x: usize,
    y: usize,
    xsize: usize,
    ysize: usize,
) -> PredictionData {
    PredictionData::from_hoisted_neighbors(
        left,
        leftleft,
        row_prev,
        row_prev2,
        rect_width,
        if grid_x > 0 {
            Some(&buf[idx - 1].data)
        } else {
            None
        },
        if grid_y > 0 {
            Some(&buf[idx - grid_xsize].data)
        } else {
            None
        },
        if grid_x > 0 && grid_y > 0 {
            Some(&buf[idx - grid_xsize - 1].data)
        } else {
            None
        },
        if grid_x + 1 < grid_xsize {
            Some(&buf[idx + 1].data)
        } else {
            None
        },
        if grid_x + 1 < grid_xsize && grid_y > 0 {
            Some(&buf[idx - grid_xsize + 1].data)
        } else {
            None
        },
        x,
        y,
        xsize,
        ysize,
    )
}

/// Runs `f(c, slab)` over the per-channel slabs (`slab_len` output buffers
/// each) of `buf_out`, on the rayon pool when `parallel` is set.
///
/// The per-channel work of a palette step is independent: channel `c` only
/// writes its own output buffers and reads those, the shared index image and
/// the palette. Splitting `buf_out` into disjoint slabs lets the channels run
/// concurrently without any shared mutable state. Below
/// `PARALLEL_MIN_PIXELS` (per channel) the rayon dispatch is not worth it.
fn for_each_palette_channel<F>(
    buf_out: &mut [&mut ModularChannel],
    slab_len: usize,
    parallel: bool,
    pixels_per_channel: usize,
    f: F,
) -> Result<()>
where
    F: Fn(usize, &mut [&mut ModularChannel]) -> Result<()> + Sync,
{
    const PARALLEL_MIN_PIXELS: usize = 16 * 1024;
    #[cfg(feature = "threads")]
    if parallel
        && buf_out.len() > slab_len
        && pixels_per_channel >= PARALLEL_MIN_PIXELS
        && rayon::current_num_threads() > 1
    {
        use rayon::prelude::*;
        return buf_out
            .par_chunks_mut(slab_len)
            .enumerate()
            .try_for_each(|(c, slab)| f(c, slab));
    }
    #[cfg(not(feature = "threads"))]
    let _ = (parallel, pixels_per_channel, PARALLEL_MIN_PIXELS);
    for (c, slab) in buf_out.chunks_mut(slab_len).enumerate() {
        f(c, slab)?;
    }
    Ok(())
}

/// Applies the palette to one group of one channel.
///
/// `buf_out` is the channel's slab: `grid_ysize x grid_xsize` output buffers
/// around the group at `(grid_x, grid_y)` (the predictors read the left and
/// top neighbours; `border == 0` for `Zero`).
#[allow(clippy::too_many_arguments)]
fn palette_one_group_channel(
    c: usize,
    buf_in: &ModularChannel,
    palette: &Image<i32>,
    buf_out: &mut [&mut ModularChannel],
    grid_x: usize,
    grid_y: usize,
    grid_xsize: usize,
    num_colors: usize,
    num_deltas: usize,
    predictor: Predictor,
    bit_depth: usize,
) {
    let h = buf_in.data.size().1;
    let (xsize, ysize) = buf_out[0].data.size();
    let out_idx = grid_y * grid_xsize + grid_x;

    if num_deltas == 0 && predictor == Predictor::Zero {
        // Pure lookup: no neighbour state, no deltas. This is the shape every
        // lossless palette image from libjxl's encoder takes, so it matters
        // that the inner loop is a tight row-to-row map (the general loop
        // below re-resolves the output row per pixel).
        //
        // Indices clip at 0: a negative index selects explicit entry 0, not
        // a delta-palette value (upstream jxl-rs f536e2a).
        let palette_size = num_colors;
        let out = &mut buf_out[out_idx].data;
        if num_colors == 1 {
            // Single-colour palette (e.g. a constant alpha channel): every
            // in-range index maps to the same value.
            let only = get_palette_value(palette, 0, c, palette_size, bit_depth);
            for y in 0..h {
                let idx = buf_in.data.row(y);
                let out_row = out.row_mut(y);
                for (o, &index) in out_row.iter_mut().zip(idx) {
                    *o = if index == 0 {
                        only
                    } else {
                        get_palette_value(
                            palette,
                            index.max(0) as isize,
                            c,
                            palette_size,
                            bit_depth,
                        )
                    };
                }
            }
            return;
        }
        let pal_row = palette.row(c);
        for y in 0..h {
            let idx = buf_in.data.row(y);
            let out_row = out.row_mut(y);
            for (o, &index) in out_row.iter_mut().zip(idx) {
                *o = match pal_row.get(index as usize) {
                    Some(&v) if index >= 0 => v,
                    _ => get_palette_value(
                        palette,
                        index.max(0) as isize,
                        c,
                        palette_size,
                        bit_depth,
                    ),
                };
            }
        }
        return;
    }

    let rect_width = buf_out[out_idx].data.size().0;
    // Reusable buffers for pre-fetched completed rows (avoids per-pixel .row() calls)
    let mut row_prev_buf: Vec<i32> = Vec::new();
    let mut row_prev2_buf: Vec<i32> = Vec::new();

    for y in 0..h {
        let index_img = buf_in.data.row(y);

        // Copy completed top rows — these don't change during the x-loop.
        // row_prev2 = previous row_prev (rotate), row_prev = row just completed.
        core::mem::swap(&mut row_prev2_buf, &mut row_prev_buf);
        if y > 0 {
            row_prev_buf.clear();
            row_prev_buf.extend_from_slice(buf_out[out_idx].data.row(y - 1));
        }
        let row_prev = if y > 0 {
            Some(row_prev_buf.as_slice())
        } else {
            None
        };
        let row_prev2 = if y > 1 {
            Some(row_prev2_buf.as_slice())
        } else {
            None
        };

        // Track left/leftleft as running variables
        let initial_left = if y > 0 {
            row_prev.unwrap()[0]
        } else if grid_y > 0 {
            buf_out[out_idx - grid_xsize].data.row(ysize - 1)[0]
        } else {
            0
        };
        let mut last = initial_left;
        let mut last_last = initial_left;

        for (x, &index) in index_img.iter().enumerate() {
            // Zero-predictor palettes clip indices at 0 (upstream jxl-rs
            // f536e2a); other predictors keep delta-palette semantics for
            // negative indices.
            let index = if predictor == Predictor::Zero {
                index.max(0)
            } else {
                index
            };
            let palette_entry = get_palette_value(
                palette,
                index as isize,
                c,
                /*palette_size=*/ num_colors + num_deltas,
                /*bit_depth=*/ bit_depth,
            );
            // Compute left/leftleft for this pixel
            let left = if x > 0 {
                last
            } else if grid_x > 0 {
                buf_out[out_idx - 1].data.row(y)[xsize - 1]
            } else {
                initial_left
            };
            let leftleft = if x > 1 {
                last_last
            } else if let Some(l_img) = if grid_x > 0 {
                Some(&buf_out[out_idx - 1].data)
            } else {
                None
            } {
                l_img.row(y)[xsize + x - 2]
            } else {
                left
            };

            let val = if index < num_deltas as i32 {
                let pred = predictor.predict_one(
                    get_prediction_data_hoisted(
                        left, leftleft, row_prev, row_prev2, rect_width, buf_out, out_idx, grid_x,
                        grid_y, grid_xsize, x, y, xsize, ysize,
                    ),
                    /*wp_pred=*/ 0,
                );
                (pred + palette_entry as i64) as i32
            } else {
                palette_entry
            };
            buf_out[out_idx].data.row_mut(y)[x] = val;
            last_last = last;
            last = val;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn do_palette_step_one_group(
    buf_in: &ModularChannel,
    buf_pal: &ModularChannel,
    buf_out: &mut [&mut ModularChannel],
    grid_x: usize,
    grid_y: usize,
    grid_xsize: usize,
    grid_ysize: usize,
    num_colors: usize,
    num_deltas: usize,
    predictor: Predictor,
    parallel: bool,
) -> Result<()> {
    let palette = &buf_pal.data;
    let bit_depth = buf_in.bit_depth.bits_per_sample().min(24) as usize;
    let (w, h) = buf_in.data.size();
    for_each_palette_channel(
        buf_out,
        grid_xsize * grid_ysize,
        parallel,
        w * h,
        |c, slab| {
            palette_one_group_channel(
                c, buf_in, palette, slab, grid_x, grid_y, grid_xsize, num_colors, num_deltas,
                predictor, bit_depth,
            );
            Ok(())
        },
    )
}

/// Applies the palette to one row of groups of one channel, for the
/// predictors that need the whole row (`Weighted`, `NorthEast`, ...).
///
/// `buf_out` is the channel's slab: `(grid_y + 1) x grid_xsize` output
/// buffers, the last row of which is the one being produced.
#[allow(clippy::too_many_arguments)]
fn palette_group_row_channel(
    c: usize,
    buf_in: &[&ModularChannel],
    palette: &Image<i32>,
    buf_out: &mut [&mut ModularChannel],
    grid_y: usize,
    grid_xsize: usize,
    num_colors: usize,
    num_deltas: usize,
    predictor: Predictor,
    wp_header: &WeightedHeader,
    bit_depth: usize,
) -> Result<()> {
    let h = buf_in[0].data.size().1;
    let total_w = buf_out[0..grid_xsize]
        .iter()
        .map(|buf| buf.data.size().0)
        .sum();
    let (xsize, ysize) = buf_out[0].data.size();
    let out_row_idx = grid_y * grid_xsize;

    // Helper closure: compute initial "left" value for x=0 of a grid block
    let initial_left_for = |buf_out: &[&mut ModularChannel],
                            out_idx: usize,
                            grid_y: usize,
                            grid_xsize: usize,
                            row_prev: Option<&[i32]>,
                            ysize: usize|
     -> i32 {
        if let Some(rp) = row_prev {
            rp[0]
        } else if grid_y > 0 {
            buf_out[out_idx - grid_xsize].data.row(ysize - 1)[0]
        } else {
            0
        }
    };

    // Per-grid-x row buffers: each grid block needs its own prev/prev2 tracking
    // because blocks may have different widths and the swap pattern must rotate
    // per-block across y iterations, not across grid_x iterations.
    let mut row_prev_bufs: Vec<Vec<i32>> = (0..grid_xsize).map(|_| Vec::new()).collect();
    let mut row_prev2_bufs: Vec<Vec<i32>> = (0..grid_xsize).map(|_| Vec::new()).collect();

    if predictor == Predictor::Weighted {
        let mut wp_state = WeightedPredictorState::new(wp_header, total_w)?;
        if grid_y > 0 {
            let prev_row_idx = out_row_idx - grid_xsize;
            wp_state.restore_state(
                buf_out[prev_row_idx].auxiliary_data.as_ref().unwrap(),
                total_w,
            );
        }
        for y in 0..h {
            for (grid_x, index_buf) in buf_in.iter().enumerate().take(grid_xsize) {
                let index_img = index_buf.data.row(y);
                let out_idx = out_row_idx + grid_x;
                let rect_width = buf_out[out_idx].data.size().0;

                // Pre-fetch completed top rows for THIS grid block
                core::mem::swap(&mut row_prev2_bufs[grid_x], &mut row_prev_bufs[grid_x]);
                if y > 0 {
                    row_prev_bufs[grid_x].clear();
                    row_prev_bufs[grid_x].extend_from_slice(buf_out[out_idx].data.row(y - 1));
                }
                let row_prev = if y > 0 {
                    Some(row_prev_bufs[grid_x].as_slice())
                } else {
                    None
                };
                let row_prev2 = if y > 1 {
                    Some(row_prev2_bufs[grid_x].as_slice())
                } else {
                    None
                };

                let initial_left =
                    initial_left_for(buf_out, out_idx, grid_y, grid_xsize, row_prev, ysize);
                let mut last = initial_left;
                let mut last_last = initial_left;

                for (x, &index) in index_img.iter().enumerate() {
                    let palette_entry = get_palette_value(
                        palette,
                        index as isize,
                        c,
                        /*palette_size=*/ num_colors + num_deltas,
                        /*bit_depth=*/ bit_depth,
                    );
                    let left = if x > 0 {
                        last
                    } else if grid_x > 0 {
                        buf_out[out_idx - 1].data.row(y)[xsize - 1]
                    } else {
                        initial_left
                    };
                    let leftleft = if x > 1 {
                        last_last
                    } else if let Some(l_img) = if grid_x > 0 {
                        Some(&buf_out[out_idx - 1].data)
                    } else {
                        None
                    } {
                        l_img.row(y)[xsize + x - 2]
                    } else {
                        left
                    };

                    // Predict for every pixel (see do_palette_step_general).
                    let prediction_data = get_prediction_data_hoisted(
                        left, leftleft, row_prev, row_prev2, rect_width, buf_out, out_idx, grid_x,
                        grid_y, grid_xsize, x, y, xsize, ysize,
                    );
                    let (pred, _) = wp_state.predict_and_property(
                        (grid_x * xsize + x, y & 1),
                        total_w,
                        &prediction_data,
                    );
                    let val = if index < num_deltas as i32 {
                        (pred + palette_entry as i64) as i32
                    } else {
                        palette_entry
                    };
                    buf_out[out_idx].data.row_mut(y)[x] = val;
                    wp_state.update_errors(val, (grid_x * xsize + x, y & 1), total_w);
                    last_last = last;
                    last = val;
                }
            }
        }
        // Row 0: the previous-row error slot; rows 1..5: the per-predictor
        // error slot, see WeightedPredictorState::save_state.
        let mut wp_image = Image::<i32>::new((total_w + 2, 1 + NUM_PREDICTORS))?;
        wp_state.save_state(&mut wp_image, total_w);
        buf_out[out_row_idx].auxiliary_data = Some(wp_image);
    } else {
        for y in 0..h {
            for (grid_x, index_buf) in buf_in.iter().enumerate().take(grid_xsize) {
                let index_img = index_buf.data.row(y);
                let out_idx = out_row_idx + grid_x;
                let rect_width = buf_out[out_idx].data.size().0;

                // Pre-fetch completed top rows for THIS grid block
                core::mem::swap(&mut row_prev2_bufs[grid_x], &mut row_prev_bufs[grid_x]);
                if y > 0 {
                    row_prev_bufs[grid_x].clear();
                    row_prev_bufs[grid_x].extend_from_slice(buf_out[out_idx].data.row(y - 1));
                }
                let row_prev = if y > 0 {
                    Some(row_prev_bufs[grid_x].as_slice())
                } else {
                    None
                };
                let row_prev2 = if y > 1 {
                    Some(row_prev2_bufs[grid_x].as_slice())
                } else {
                    None
                };

                let initial_left =
                    initial_left_for(buf_out, out_idx, grid_y, grid_xsize, row_prev, ysize);
                let mut last = initial_left;
                let mut last_last = initial_left;

                for (x, &index) in index_img.iter().enumerate() {
                    let palette_entry = get_palette_value(
                        palette,
                        index as isize,
                        c,
                        /*palette_size=*/ num_colors + num_deltas,
                        /*bit_depth=*/ bit_depth,
                    );
                    let left = if x > 0 {
                        last
                    } else if grid_x > 0 {
                        buf_out[out_idx - 1].data.row(y)[xsize - 1]
                    } else {
                        initial_left
                    };
                    let leftleft = if x > 1 {
                        last_last
                    } else if let Some(l_img) = if grid_x > 0 {
                        Some(&buf_out[out_idx - 1].data)
                    } else {
                        None
                    } {
                        l_img.row(y)[xsize + x - 2]
                    } else {
                        left
                    };

                    let val = if index < num_deltas as i32 {
                        let pred = predictor.predict_one(
                            get_prediction_data_hoisted(
                                left, leftleft, row_prev, row_prev2, rect_width, buf_out, out_idx,
                                grid_x, grid_y, grid_xsize, x, y, xsize, ysize,
                            ),
                            /*wp_pred=*/ 0,
                        );
                        (pred + palette_entry as i64) as i32
                    } else {
                        palette_entry
                    };
                    buf_out[out_idx].data.row_mut(y)[x] = val;
                    last_last = last;
                    last = val;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn do_palette_step_group_row(
    buf_in: &[&ModularChannel],
    buf_pal: &ModularChannel,
    buf_out: &mut [&mut ModularChannel],
    grid_y: usize,
    grid_xsize: usize,
    num_colors: usize,
    num_deltas: usize,
    predictor: Predictor,
    wp_header: &WeightedHeader,
    parallel: bool,
) -> Result<()> {
    let palette = &buf_pal.data;
    let bit_depth = buf_in[0].bit_depth.bits_per_sample().min(24) as usize;
    let grid_ysize = grid_y + 1;
    let h = buf_in[0].data.size().1;
    let total_w: usize = buf_in
        .iter()
        .take(grid_xsize)
        .map(|buf| buf.data.size().0)
        .sum();
    for_each_palette_channel(
        buf_out,
        grid_xsize * grid_ysize,
        parallel,
        total_w * h,
        |c, slab| {
            palette_group_row_channel(
                c, buf_in, palette, slab, grid_y, grid_xsize, num_colors, num_deltas, predictor,
                wp_header, bit_depth,
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headers::{bit_depth::BitDepth, encodings::Empty};

    fn channel(data: &[&[i32]]) -> ModularChannel {
        let mut ch =
            ModularChannel::new((data[0].len(), data.len()), BitDepth::integer_samples(8)).unwrap();
        for (y, row) in data.iter().enumerate() {
            ch.data.row_mut(y).copy_from_slice(row);
        }
        ch
    }

    /// Upstream jxl-rs `f536e2a`: a Zero-predictor palette clips indices at
    /// 0 -- a negative index selects explicit entry 0, never the implicit
    /// delta-palette values. Both palette step entry points clip the same
    /// way (the global `do_palette_step_general` and the per-group
    /// `do_palette_step_one_group`).
    #[test]
    fn zero_predictor_palette_clips_negative_indices() {
        let buf_in = channel(&[&[-5, 0, 1, i32::MIN]]);
        let buf_pal = channel(&[&[100, 200, 30]]);

        let mut out_general = channel(&[&[0; 4]]);
        do_palette_step_general(
            &buf_in,
            &buf_pal,
            &mut [&mut out_general],
            /*num_colors=*/ 3,
            /*num_deltas=*/ 0,
            Predictor::Zero,
            &WeightedHeader::default(&Empty {}),
        )
        .unwrap();
        assert_eq!(out_general.data.row(0), &[100, 100, 200, 100]);

        let mut out_group = channel(&[&[0; 4]]);
        do_palette_step_one_group(
            &buf_in,
            &buf_pal,
            &mut [&mut out_group],
            /*grid_x=*/ 0,
            /*grid_y=*/ 0,
            /*grid_xsize=*/ 1,
            /*grid_ysize=*/ 1,
            /*num_colors=*/ 3,
            /*num_deltas=*/ 0,
            Predictor::Zero,
            /*parallel=*/ false,
        )
        .unwrap();
        assert_eq!(out_group.data.row(0), &[100, 100, 200, 100]);
    }
}
