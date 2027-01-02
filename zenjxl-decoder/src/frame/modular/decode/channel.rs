// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use super::ModularScratch;
use super::common::precompute_references;
use crate::{
    bit_reader::BitReader,
    entropy_coding::{
        ans::{AnsCodes, Bucket},
        decode::{
            Histograms, Lz77State, PlainCursor, PrefixLz77Parts, SymbolReader, unpack_signed,
        },
        fused_prefix::FusedPrefixLut,
        hybrid_uint::HybridUint,
    },
    error::Result,
    frame::modular::{
        GlobalTree, IMAGE_OFFSET, IMAGE_PADDING, ModularChannel, Tree,
        decode::{
            common::make_pixel,
            specialized_trees::{
                BitsetPlan, TreeSpecialCase, fallback_general_tree, specialize_tree,
            },
        },
        predict::{PredictionData, WeightedPredictorState, clamped_gradient},
        tree::{
            BitsetTreeView, NUM_NONREF_PROPERTIES, PROPERTIES_PER_PREVCHAN,
            compute_properties_with_wp_cursor, predict,
        },
    },
    headers::modular::GroupHeader,
    image::Image,
    util::{IsolatedBuf, tracing_wrappers::*},
};
use whereat::at;

const SMALL_CHANNEL_THRESHOLD: usize = 64;

// General case decoder, for small buffers for which it's not worth trying to detect tree special cases.
#[inline(never)]
fn decode_modular_channel_small(
    buffers: &mut [&mut ModularChannel],
    chan: usize,
    stream_id: usize,
    header: &GroupHeader,
    tree: &Tree,
    reader: &mut SymbolReader,
    br: &mut BitReader,
) -> Result<()> {
    let size = buffers[chan].data.size();
    let mut wp_state = WeightedPredictorState::new(&header.wp_header, size.0)?;
    let mut num_ref_props = tree
        .max_property_count()
        .saturating_sub(NUM_NONREF_PROPERTIES);
    // The precompute_references function stores 4 values per reference property (offset + 0,1,2,3)
    num_ref_props = num_ref_props.div_ceil(PROPERTIES_PER_PREVCHAN) * PROPERTIES_PER_PREVCHAN;
    let mut references = Image::<i32>::new((num_ref_props, size.0))?;
    let num_properties = NUM_NONREF_PROPERTIES + num_ref_props;

    const { assert!(IMAGE_OFFSET.1 == 2) };

    let mut property_buffer = IsolatedBuf::<i32>::new(num_properties);
    property_buffer[0] = chan as i32;
    property_buffer[1] = stream_id as i32;

    for y in 0..size.1 {
        precompute_references(buffers, chan, y, &mut references);
        // Reset non-static properties for each row (keep chan/stream_id in [0] and [1])
        property_buffer[2..].fill(0);
        let [row, row_top, row_toptop] =
            buffers[chan].data.distinct_full_rows_mut([y + 2, y + 1, y]);
        let row = &mut row[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + size.0];
        let row_top = &mut row_top[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + size.0];
        let row_toptop = &mut row_toptop[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + size.0];
        for x in 0..size.0 {
            let prediction_data = PredictionData::get_rows(row, row_top, row_toptop, x, y);
            let prediction_result = predict(
                &tree.nodes,
                prediction_data,
                size.0,
                Some(&mut wp_state),
                x,
                y,
                &references,
                &mut property_buffer,
                u32::MAX, // cold path: compute all properties
            );
            let dec = reader.read_signed(&tree.histograms, br, prediction_result.context as usize);
            let val = make_pixel(dec, prediction_result.multiplier, prediction_result.guess);
            row[x] = val;
            wp_state.update_errors(val, (x, y), size.0);
        }
    }

    Ok(())
}

/// Where a channel decoder's symbols come from: the regular reader, or a
/// register-resident [`PlainCursor`] for streams without LZ77.
pub(super) trait SymbolSource {
    /// `SymbolReader::read_signed_clustered_inline`.
    fn read_signed(&mut self, histograms: &Histograms, cluster: usize) -> i32;
    /// `SymbolReader::read_signed_clustered_config_420`; requires
    /// `histograms.can_use_config_420_fast_path()`.
    fn read_signed_420(&mut self, histograms: &Histograms, cluster: usize) -> i32;
}

struct ReaderSource<'r, 'b, 'a> {
    reader: &'r mut SymbolReader,
    br: &'b mut BitReader<'a>,
}

impl SymbolSource for ReaderSource<'_, '_, '_> {
    #[inline(always)]
    fn read_signed(&mut self, histograms: &Histograms, cluster: usize) -> i32 {
        self.reader
            .read_signed_clustered_inline(histograms, self.br, cluster)
    }

    #[inline(always)]
    fn read_signed_420(&mut self, histograms: &Histograms, cluster: usize) -> i32 {
        self.reader
            .read_signed_clustered_config_420(histograms, self.br, cluster)
    }
}

/// Reads through a [`PlainCursor`]; near the end of the data, one symbol at
/// a time goes through the regular reader.
struct CursorSource<'r, 'b, 'a> {
    cursor: PlainCursor<'a>,
    reader: &'r mut SymbolReader,
    br: &'b mut BitReader<'a>,
}

/// The cursor goes in and out by value: a `&mut` to it would keep it in
/// memory for the whole channel loop.
#[cold]
#[inline(never)]
fn read_signed_slow<'a>(
    cursor: PlainCursor<'a>,
    reader: &mut SymbolReader,
    br: &mut BitReader<'a>,
    histograms: &Histograms,
    cluster: usize,
    config_420: bool,
) -> (i32, PlainCursor<'a>) {
    reader.finish_plain_cursor(cursor, br);
    let v = if config_420 {
        reader.read_signed_clustered_config_420(histograms, br, cluster)
    } else {
        reader.read_signed_clustered_inline(histograms, br, cluster)
    };
    (v, reader.plain_cursor(br).unwrap())
}

impl CursorSource<'_, '_, '_> {
    #[inline(always)]
    fn slow(&mut self, histograms: &Histograms, cluster: usize, config_420: bool) -> i32 {
        let (v, cursor) = read_signed_slow(
            self.cursor,
            self.reader,
            self.br,
            histograms,
            cluster,
            config_420,
        );
        self.cursor = cursor;
        v
    }
}

impl SymbolSource for CursorSource<'_, '_, '_> {
    #[inline(always)]
    fn read_signed(&mut self, histograms: &Histograms, cluster: usize) -> i32 {
        match histograms.read_unsigned_plain(&mut self.cursor, cluster) {
            Some(v) => unpack_signed(v),
            None => self.slow(histograms, cluster, false),
        }
    }

    #[inline(always)]
    fn read_signed_420(&mut self, histograms: &Histograms, cluster: usize) -> i32 {
        match histograms.read_unsigned_plain_420(&mut self.cursor, cluster) {
            Some(v) => unpack_signed(v),
            None => self.slow(histograms, cluster, true),
        }
    }
}

struct FusedPrefixSource<'r, 'b, 'a> {
    source: CursorSource<'r, 'b, 'a>,
    lut: &'r FusedPrefixLut,
    cluster: usize,
}

impl FusedPrefixSource<'_, '_, '_> {
    #[inline(always)]
    fn read(&mut self, histograms: &Histograms) -> i32 {
        self.source
            .cursor
            .read_fused_signed(self.lut)
            .unwrap_or_else(|| self.source.read_signed(histograms, self.cluster))
    }
}

/// Single-Gradient reconstruction needs the previous row and the current
/// left value. Keep the entropy cursor in a by-value source for the channel.
#[inline(never)]
fn decode_fused_prefix<'r, 'b, 'a>(
    channel: &mut ModularChannel,
    source: FusedPrefixSource<'r, 'b, 'a>,
    histograms: &Histograms,
) -> CursorSource<'r, 'b, 'a> {
    let mut source = source;
    let (width, height) = channel.data.size();
    for y in 0..height {
        let [row, top] = channel.data.distinct_full_rows_mut([y + 2, y + 1]);
        let row = &mut row[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        if y == 0 {
            let mut left = 0i32;
            for pixel in row {
                left = left.wrapping_add(source.read(histograms));
                *pixel = left;
            }
            continue;
        }
        let top = &top[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        let mut left = top[0];
        let mut top_left = top[0];
        for (pixel, &above) in row.iter_mut().zip(top) {
            let guess = clamped_gradient(left.into(), above.into(), top_left.into());
            left = source.read(histograms).wrapping_add(guess as i32);
            *pixel = left;
            top_left = above;
        }
    }
    source.source
}

#[inline(always)]
fn next_signed_buckets<const UINT_KIND: u8>(
    buckets: &[Bucket],
    log_bucket_size: usize,
    bucket_mask: u32,
    uint: HybridUint,
    fb: &mut crate::bit_reader::FastBits<'_>,
    ans_state: &mut u32,
    nbits_acc: &mut u32,
) -> i32 {
    fb.refill_optimistic();
    let token = AnsCodes::read_fast_buckets(buckets, log_bucket_size, bucket_mask, fb, ans_state);
    let raw = match UINT_KIND {
        1 => HybridUint::read_config_420_fast(token, fb, nbits_acc),
        2 => HybridUint::read_config_n00_fast::<0>(token, fb, nbits_acc),
        _ => uint.read_fast(token, fb, nbits_acc),
    };
    unpack_signed(raw)
}

/// Dedicated tight row loop for a single-Gradient leaf decoded with ANS and no
/// LZ77 (the exact shape produced by `cjxl --faster_decoding=4`). Keeps the
/// ANS state, bit buffer, and cluster bucket slice in registers without
/// `PredictionData`, `Codes` dispatch, or per-pixel bounds checks.
#[archmage::attune(_v3, dispatch)]
fn decode_single_gradient_ans_inner<'a, const UINT_KIND: u8>(
    channel: &mut ModularChannel,
    buckets: &[Bucket],
    log_bucket_size: usize,
    bucket_mask: u32,
    uint: HybridUint,
    cursor: PlainCursor<'a>,
) -> PlainCursor<'a> {
    let mut fb = cursor.fb;
    let mut ans_state = cursor.ans;
    let mut nbits_acc = cursor.nbits_acc;
    let (width, height) = channel.data.size();

    for y in 0..height {
        let [row, top] = channel.data.distinct_full_rows_mut([y + 2, y + 1]);
        let row = &mut row[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        if y == 0 {
            let mut left = 0i32;
            for pixel in row {
                let res = next_signed_buckets::<UINT_KIND>(
                    buckets,
                    log_bucket_size,
                    bucket_mask,
                    uint,
                    &mut fb,
                    &mut ans_state,
                    &mut nbits_acc,
                );
                left = left.wrapping_add(res);
                *pixel = left;
            }
            continue;
        }
        let top = &top[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        let mut left = top[0];
        let mut top_left = top[0];
        for (pixel, &above) in row.iter_mut().zip(top) {
            let res = next_signed_buckets::<UINT_KIND>(
                buckets,
                log_bucket_size,
                bucket_mask,
                uint,
                &mut fb,
                &mut ans_state,
                &mut nbits_acc,
            );
            let guess = clamped_gradient(left as i64, above as i64, top_left as i64) as i32;
            left = guess.wrapping_add(res);
            *pixel = left;
            top_left = above;
        }
    }

    PlainCursor {
        fb,
        ans: ans_state,
        nbits_acc,
    }
}

fn try_decode_single_gradient_ans(
    channel: &mut ModularChannel,
    cluster: usize,
    single_value: Option<i32>,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
    histograms: &Histograms,
) -> bool {
    if let Some(sv) = single_value {
        let (width, height) = channel.data.size();
        if sv == 0 {
            for y in 0..height {
                channel.data.row_mut(y).fill(0);
            }
        } else {
            for y in 0..height {
                let [row, top] = channel.data.distinct_full_rows_mut([y + 2, y + 1]);
                let row = &mut row[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
                if y == 0 {
                    let mut left = 0i32;
                    for pixel in row {
                        left = left.wrapping_add(sv);
                        *pixel = left;
                    }
                    continue;
                }
                let top = &top[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
                let mut left = top[0];
                let mut top_left = top[0];
                for (pixel, &above) in row.iter_mut().zip(top) {
                    let guess = clamped_gradient(left as i64, above as i64, top_left as i64) as i32;
                    left = guess.wrapping_add(sv);
                    *pixel = left;
                    top_left = above;
                }
            }
        }
        return true;
    }

    #[cfg(test)]
    if tests::is_prefix_lz77_disabled() {
        return false;
    }
    let Some(ans) = histograms.ans_codes() else {
        return false;
    };
    let Some(cursor) = reader.plain_cursor(br) else {
        return false;
    };
    let buckets = ans.cluster_buckets(cluster);
    let uint = *histograms.uint_config(cluster);
    let uint_kind: u8 = if uint.is_config_420() {
        1
    } else if uint.is_config_n00(0) {
        2
    } else {
        0
    };

    if !(5..=8).contains(&ans.log_alpha_size()) {
        return false;
    }
    let log_bucket_size = ans.log_bucket_size();
    let bucket_mask = ans.bucket_mask();
    let cursor = match uint_kind {
        1 => decode_single_gradient_ans_inner::<1>(
            channel,
            buckets,
            log_bucket_size,
            bucket_mask,
            uint,
            cursor,
        ),
        2 => decode_single_gradient_ans_inner::<2>(
            channel,
            buckets,
            log_bucket_size,
            bucket_mask,
            uint,
            cursor,
        ),
        _ => decode_single_gradient_ans_inner::<0>(
            channel,
            buckets,
            log_bucket_size,
            bucket_mask,
            uint,
            cursor,
        ),
    };
    #[cfg(test)]
    tests::CURSOR_USES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    reader.finish_plain_cursor(cursor, br);
    true
}

/// Cold row-0 helper for `decode_single_gradient_ans_lz77_inner`: decoded once
/// per channel outside the 12-way `(LOG_ALPHA, UINT_KIND)` monomorphization.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_single_gradient_ans_lz77_row0(
    channel: &mut ModularChannel,
    ans: &AnsCodes,
    cluster: usize,
    dist_cluster: usize,
    uint: HybridUint,
    len_uint: HybridUint,
    dist_uint: HybridUint,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
) {
    let width = channel.data.size().0;
    let mut fb = br.take_fast();
    let (lz, mut ans_state, lz77_repeat, arithmetic_overflow, err_nbits_acc) =
        reader.as_lz77_parts().unwrap();
    let min_symbol = lz.min_symbol();
    let min_length = lz.min_length();
    let mut copy_pos = lz.copy_pos();
    let mut num_to_copy = lz.num_to_copy();
    let mut num_decoded = lz.num_decoded();
    let mut nbits_acc = 0u32;

    let row = &mut channel.data.row_mut(0)[..width];
    let mut left = 0i32;
    let mut x = 0usize;
    while x < width {
        if num_to_copy > 0 {
            let run = (num_to_copy as usize).min(width - x);
            let window = lz.window_mut();
            for p in &mut row[x..x + run] {
                let sym = window[(copy_pos & Lz77State::WINDOW_MASK) as usize];
                copy_pos += 1;
                window[(num_decoded & Lz77State::WINDOW_MASK) as usize] = sym;
                num_decoded += 1;
                left = left.wrapping_add(unpack_signed(sym));
                *p = left;
            }
            num_to_copy -= run as u32;
            x += run;
            continue;
        }
        fb.refill_optimistic();
        let token = ans.read_fast(&mut fb, &mut ans_state, cluster);
        if let Some(lz_token) = token.checked_sub(min_symbol) {
            if num_decoded == 0 {
                *lz77_repeat = true;
                row[x] = left;
                x += 1;
                continue;
            }
            let count = len_uint.read_fast(lz_token, &mut fb, &mut nbits_acc);
            let Some(count) = count.checked_add(min_length) else {
                *arithmetic_overflow = true;
                row[x] = left;
                x += 1;
                continue;
            };
            fb.refill_optimistic();
            let dist_tok = ans.read_fast(&mut fb, &mut ans_state, dist_cluster);
            let dist_sym = dist_uint.read_fast(dist_tok, &mut fb, &mut nbits_acc);
            lz.set_copy_progress(copy_pos, 0, num_decoded);
            lz.apply_copy(dist_sym, count);
            copy_pos = lz.copy_pos();
            num_to_copy = lz.num_to_copy();
            num_decoded = lz.num_decoded();
        } else {
            let sym = uint.read_fast(token, &mut fb, &mut nbits_acc);
            let window = lz.window_mut();
            window[(num_decoded & Lz77State::WINDOW_MASK) as usize] = sym;
            num_decoded += 1;
            left = left.wrapping_add(unpack_signed(sym));
            row[x] = left;
            x += 1;
        }
    }

    lz.set_copy_progress(copy_pos, num_to_copy, num_decoded);
    *err_nbits_acc |= nbits_acc;
    reader.set_ans_state(ans_state);
    br.put_fast(fb);
}

/// Dedicated tight row loop for a single-Gradient leaf decoded with ANS and
/// non-RLE LZ77 (common in `cjxl --faster_decoding=4` on maps/screenshots).
/// Caller decodes row 0 via `decode_single_gradient_ans_lz77_row0`.
#[archmage::attune(_v3, dispatch)]
#[allow(clippy::too_many_arguments)]
fn decode_single_gradient_ans_lz77_inner<const UINT_KIND: u8>(
    channel: &mut ModularChannel,
    buckets: &[Bucket],
    dist_buckets: &[Bucket],
    log_bucket_size: usize,
    bucket_mask: u32,
    uint: HybridUint,
    len_uint: HybridUint,
    dist_uint: HybridUint,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
) {
    let mut fb = br.take_fast();
    let (lz, mut ans_state, lz77_repeat, arithmetic_overflow, err_nbits_acc) =
        reader.as_lz77_parts().unwrap();
    let min_symbol = lz.min_symbol();
    let min_length = lz.min_length();
    let mut copy_pos = lz.copy_pos();
    let mut num_to_copy = lz.num_to_copy();
    let mut num_decoded = lz.num_decoded();
    let mut nbits_acc = 0u32;

    let (width, height) = channel.data.size();

    macro_rules! decode_lit {
        ($tok:expr) => {{
            match UINT_KIND {
                1 => HybridUint::read_config_420_fast($tok, &mut fb, &mut nbits_acc),
                2 => HybridUint::read_config_n00_fast::<0>($tok, &mut fb, &mut nbits_acc),
                _ => uint.read_fast($tok, &mut fb, &mut nbits_acc),
            }
        }};
    }

    for y in 1..height {
        let [row, top] = channel.data.distinct_full_rows_mut([y + 2, y + 1]);
        let row = &mut row[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];

        let top = &top[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        let mut left = top[0];
        let mut top_left = top[0];
        let mut x = 0usize;
        while x < width {
            if num_to_copy > 0 {
                let run = (num_to_copy as usize).min(width - x);
                let window = lz.window_mut();
                for (p, &above) in row[x..x + run].iter_mut().zip(&top[x..x + run]) {
                    let sym = window[(copy_pos & Lz77State::WINDOW_MASK) as usize];
                    copy_pos += 1;
                    window[(num_decoded & Lz77State::WINDOW_MASK) as usize] = sym;
                    num_decoded += 1;
                    let guess = clamped_gradient(left as i64, above as i64, top_left as i64) as i32;
                    left = guess.wrapping_add(unpack_signed(sym));
                    *p = left;
                    top_left = above;
                }
                num_to_copy -= run as u32;
                x += run;
                continue;
            }
            fb.refill_optimistic();
            let token = AnsCodes::read_fast_buckets(
                buckets,
                log_bucket_size,
                bucket_mask,
                &mut fb,
                &mut ans_state,
            );
            if let Some(lz_token) = token.checked_sub(min_symbol) {
                if num_decoded == 0 {
                    *lz77_repeat = true;
                    let above = top[x];
                    let guess = clamped_gradient(left as i64, above as i64, top_left as i64) as i32;
                    left = guess;
                    row[x] = left;
                    top_left = above;
                    x += 1;
                    continue;
                }
                let count = len_uint.read_fast(lz_token, &mut fb, &mut nbits_acc);
                let Some(count) = count.checked_add(min_length) else {
                    *arithmetic_overflow = true;
                    let above = top[x];
                    let guess = clamped_gradient(left as i64, above as i64, top_left as i64) as i32;
                    left = guess;
                    row[x] = left;
                    top_left = above;
                    x += 1;
                    continue;
                };
                fb.refill_optimistic();
                let dist_tok = AnsCodes::read_fast_buckets(
                    dist_buckets,
                    log_bucket_size,
                    bucket_mask,
                    &mut fb,
                    &mut ans_state,
                );
                let dist_sym = dist_uint.read_fast(dist_tok, &mut fb, &mut nbits_acc);
                lz.set_copy_progress(copy_pos, 0, num_decoded);
                lz.apply_copy(dist_sym, count);
                copy_pos = lz.copy_pos();
                num_to_copy = lz.num_to_copy();
                num_decoded = lz.num_decoded();
            } else {
                let sym = decode_lit!(token);
                let window = lz.window_mut();
                window[(num_decoded & Lz77State::WINDOW_MASK) as usize] = sym;
                num_decoded += 1;
                let above = top[x];
                let guess = clamped_gradient(left as i64, above as i64, top_left as i64) as i32;
                left = guess.wrapping_add(unpack_signed(sym));
                row[x] = left;
                top_left = above;
                x += 1;
            }
        }
    }

    lz.set_copy_progress(copy_pos, num_to_copy, num_decoded);
    *err_nbits_acc |= nbits_acc;
    reader.set_ans_state(ans_state);
    br.put_fast(fb);
}

/// Cold row-0 helper for `decode_single_gradient_prefix_lz77_inner`.
#[cold]
#[inline(never)]
fn decode_single_gradient_prefix_lz77_row0(
    channel: &mut ModularChannel,
    parts: &PrefixLz77Parts<'_>,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
) {
    let &PrefixLz77Parts {
        table,
        dist_table,
        uint,
        len_uint,
        dist_uint,
    } = parts;
    let width = channel.data.size().0;
    let mut fb = br.take_fast();
    let (lz, _ans_state, lz77_repeat, arithmetic_overflow, err_nbits_acc) =
        reader.as_lz77_parts().unwrap();
    let min_symbol = lz.min_symbol();
    let min_length = lz.min_length();
    let mut copy_pos = lz.copy_pos();
    let mut num_to_copy = lz.num_to_copy();
    let mut num_decoded = lz.num_decoded();
    let mut nbits_acc = 0u32;

    let row = &mut channel.data.row_mut(0)[..width];
    let mut left = 0i32;
    let mut x = 0usize;
    while x < width {
        if num_to_copy > 0 {
            let run = (num_to_copy as usize).min(width - x);
            let window = lz.window_mut();
            for p in &mut row[x..x + run] {
                let sym = window[(copy_pos & Lz77State::WINDOW_MASK) as usize];
                copy_pos += 1;
                window[(num_decoded & Lz77State::WINDOW_MASK) as usize] = sym;
                num_decoded += 1;
                left = left.wrapping_add(unpack_signed(sym));
                *p = left;
            }
            num_to_copy -= run as u32;
            x += run;
            continue;
        }
        fb.refill_optimistic();
        let token = table.read_fast(&mut fb);
        if let Some(lz_token) = token.checked_sub(min_symbol) {
            if num_decoded == 0 {
                *lz77_repeat = true;
                row[x] = left;
                x += 1;
                continue;
            }
            let count = len_uint.read_fast(lz_token, &mut fb, &mut nbits_acc);
            let Some(count) = count.checked_add(min_length) else {
                warn!(count, min_length, "LZ77 num_to_copy overflow");
                *arithmetic_overflow = true;
                row[x] = left;
                x += 1;
                continue;
            };
            fb.refill_optimistic();
            let dist_tok = dist_table.read_fast(&mut fb);
            let dist_sym = dist_uint.read_fast(dist_tok, &mut fb, &mut nbits_acc);
            lz.set_copy_progress(copy_pos, 0, num_decoded);
            lz.apply_copy(dist_sym, count);
            copy_pos = lz.copy_pos();
            num_to_copy = lz.num_to_copy();
            num_decoded = lz.num_decoded();
        } else {
            let sym = uint.read_fast(token, &mut fb, &mut nbits_acc);
            let window = lz.window_mut();
            window[(num_decoded & Lz77State::WINDOW_MASK) as usize] = sym;
            num_decoded += 1;
            left = left.wrapping_add(unpack_signed(sym));
            row[x] = left;
            x += 1;
        }
    }

    lz.set_copy_progress(copy_pos, num_to_copy, num_decoded);
    *err_nbits_acc |= nbits_acc;
    br.put_fast(fb);
}

/// Dedicated tight row loop for a single-Gradient leaf decoded with prefix
/// codes and non-RLE LZ77. This is the lossless shape written by jixel's
/// fast encoder: `Speed::Fast` uses Huffman codes, while
/// `DecodingSpeed::Fastest` suppresses meta-adaptive trees and leaves one
/// Gradient leaf per channel. The generic reader pays the LZ77 state machine,
/// `Codes` dispatch, and hybrid-uint indirection for every sample; this loop
/// keeps the bit cursor and copy state in registers like the ANS counterpart
/// above. Caller decodes row 0 via `decode_single_gradient_prefix_lz77_row0`.
#[archmage::attune(_v3, dispatch)]
fn decode_single_gradient_prefix_lz77_inner<const UINT_KIND: u8>(
    channel: &mut ModularChannel,
    parts: PrefixLz77Parts<'_>,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
) {
    let PrefixLz77Parts {
        table,
        dist_table,
        uint,
        len_uint,
        dist_uint,
    } = parts;
    let mut fb = br.take_fast();
    let (lz, _ans_state, lz77_repeat, arithmetic_overflow, err_nbits_acc) =
        reader.as_lz77_parts().unwrap();
    let min_symbol = lz.min_symbol();
    let min_length = lz.min_length();
    let mut copy_pos = lz.copy_pos();
    let mut num_to_copy = lz.num_to_copy();
    let mut num_decoded = lz.num_decoded();
    let mut nbits_acc = 0u32;

    let (width, height) = channel.data.size();

    macro_rules! decode_lit {
        ($tok:expr) => {{
            match UINT_KIND {
                1 => HybridUint::read_config_420_fast($tok, &mut fb, &mut nbits_acc),
                2 => HybridUint::read_config_n00_fast::<0>($tok, &mut fb, &mut nbits_acc),
                _ => uint.read_fast($tok, &mut fb, &mut nbits_acc),
            }
        }};
    }

    for y in 1..height {
        let [row, top] = channel.data.distinct_full_rows_mut([y + 2, y + 1]);
        let row = &mut row[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];

        let top = &top[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        let mut left = top[0];
        let mut top_left = top[0];
        let mut x = 0usize;
        while x < width {
            if num_to_copy > 0 {
                let run = (num_to_copy as usize).min(width - x);
                let window = lz.window_mut();
                for (p, &above) in row[x..x + run].iter_mut().zip(&top[x..x + run]) {
                    let sym = window[(copy_pos & Lz77State::WINDOW_MASK) as usize];
                    copy_pos += 1;
                    window[(num_decoded & Lz77State::WINDOW_MASK) as usize] = sym;
                    num_decoded += 1;
                    let guess = clamped_gradient(left as i64, above as i64, top_left as i64) as i32;
                    left = guess.wrapping_add(unpack_signed(sym));
                    *p = left;
                    top_left = above;
                }
                num_to_copy -= run as u32;
                x += run;
                continue;
            }
            fb.refill_optimistic();
            let token = table.read_fast(&mut fb);
            if let Some(lz_token) = token.checked_sub(min_symbol) {
                if num_decoded == 0 {
                    *lz77_repeat = true;
                    let above = top[x];
                    let guess = clamped_gradient(left as i64, above as i64, top_left as i64) as i32;
                    left = guess;
                    row[x] = left;
                    top_left = above;
                    x += 1;
                    continue;
                }
                let count = len_uint.read_fast(lz_token, &mut fb, &mut nbits_acc);
                let Some(count) = count.checked_add(min_length) else {
                    warn!(count, min_length, "LZ77 num_to_copy overflow");
                    *arithmetic_overflow = true;
                    let above = top[x];
                    let guess = clamped_gradient(left as i64, above as i64, top_left as i64) as i32;
                    left = guess;
                    row[x] = left;
                    top_left = above;
                    x += 1;
                    continue;
                };
                fb.refill_optimistic();
                let dist_tok = dist_table.read_fast(&mut fb);
                let dist_sym = dist_uint.read_fast(dist_tok, &mut fb, &mut nbits_acc);
                lz.set_copy_progress(copy_pos, 0, num_decoded);
                lz.apply_copy(dist_sym, count);
                copy_pos = lz.copy_pos();
                num_to_copy = lz.num_to_copy();
                num_decoded = lz.num_decoded();
            } else {
                let sym = decode_lit!(token);
                let window = lz.window_mut();
                window[(num_decoded & Lz77State::WINDOW_MASK) as usize] = sym;
                num_decoded += 1;
                let above = top[x];
                let guess = clamped_gradient(left as i64, above as i64, top_left as i64) as i32;
                left = guess.wrapping_add(unpack_signed(sym));
                row[x] = left;
                top_left = above;
                x += 1;
            }
        }
    }

    lz.set_copy_progress(copy_pos, num_to_copy, num_decoded);
    *err_nbits_acc |= nbits_acc;
    br.put_fast(fb);
}

fn try_decode_single_gradient_prefix_lz77(
    channel: &mut ModularChannel,
    cluster: usize,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
    histograms: &Histograms,
) -> bool {
    #[cfg(test)]
    if tests::is_prefix_lz77_disabled() {
        return false;
    }
    let Some(parts) = histograms.prefix_lz77_parts(cluster) else {
        return false;
    };
    if reader.as_lz77_parts().is_none() {
        return false;
    }
    // FastBits tracks an optimistic EOF deficit in an i32. Each output sample
    // can consume at most two 46-bit Huffman+hybrid-uint reads (a copy-length
    // token plus its distance token), so this conservative sample bound keeps
    // the saturated deficit exact even at the end of a maximally malformed
    // channel. Larger channels stay on the generic reader, whose counter is
    // wider on 64-bit targets.
    let (width, height) = channel.data.size();
    let Some(samples) = width.checked_mul(height) else {
        return false;
    };
    if samples > i32::MAX as usize / 92 {
        return false;
    }
    let uint_kind: u8 = if parts.uint.is_config_420() {
        1
    } else if parts.uint.is_config_n00(0) {
        2
    } else {
        0
    };
    if height > 0 {
        decode_single_gradient_prefix_lz77_row0(channel, &parts, reader, br);
    }
    if height > 1 {
        match uint_kind {
            1 => decode_single_gradient_prefix_lz77_inner::<1>(channel, parts, reader, br),
            2 => decode_single_gradient_prefix_lz77_inner::<2>(channel, parts, reader, br),
            _ => decode_single_gradient_prefix_lz77_inner::<0>(channel, parts, reader, br),
        }
    }
    #[cfg(test)]
    tests::record_prefix_lz77_use();
    true
}

fn try_decode_single_gradient_ans_lz77(
    channel: &mut ModularChannel,
    cluster: usize,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
    histograms: &Histograms,
) -> bool {
    #[cfg(test)]
    if tests::is_prefix_lz77_disabled() {
        return false;
    }
    let Some(ans) = histograms.ans_codes() else {
        return false;
    };
    let Some(&len_uint) = histograms.lz77_length_uint() else {
        return false;
    };
    if reader.as_lz77_parts().is_none() {
        return false;
    }
    let log_alpha = ans.log_alpha_size();
    if !(5..=8).contains(&log_alpha) {
        return false;
    }
    let dist_cluster = histograms.lz_dist_cluster();
    let buckets = ans.cluster_buckets(cluster);
    let dist_buckets = ans.cluster_buckets(dist_cluster);
    let uint = *histograms.uint_config(cluster);
    let dist_uint = *histograms.uint_config(dist_cluster);
    let uint_kind: u8 = if uint.is_config_420() {
        1
    } else if uint.is_config_n00(0) {
        2
    } else {
        0
    };

    let height = channel.data.size().1;
    if height > 0 {
        decode_single_gradient_ans_lz77_row0(
            channel,
            ans,
            cluster,
            dist_cluster,
            uint,
            len_uint,
            dist_uint,
            reader,
            br,
        );
    }
    if height <= 1 {
        return true;
    }

    let log_bucket_size = ans.log_bucket_size();
    let bucket_mask = ans.bucket_mask();
    match uint_kind {
        1 => decode_single_gradient_ans_lz77_inner::<1>(
            channel,
            buckets,
            dist_buckets,
            log_bucket_size,
            bucket_mask,
            uint,
            len_uint,
            dist_uint,
            reader,
            br,
        ),
        2 => decode_single_gradient_ans_lz77_inner::<2>(
            channel,
            buckets,
            dist_buckets,
            log_bucket_size,
            bucket_mask,
            uint,
            len_uint,
            dist_uint,
            reader,
            br,
        ),
        _ => decode_single_gradient_ans_lz77_inner::<0>(
            channel,
            buckets,
            dist_buckets,
            log_bucket_size,
            bucket_mask,
            uint,
            len_uint,
            dist_uint,
            reader,
            br,
        ),
    }
    true
}

/// Cold edge-pixel helper for `decode_bitset_ans`: keeps boundary handling
/// (`y == 0`, `x < 2`, `x >= width - 2`) out of the hot interior loop so the
/// interior loop fits in the CPU op-cache with minimal register spilling.
/// Passes `PlainCursor` by value so `FastBits` never escapes to the stack.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_bitset_ans_edge<'a, const HAS_WP: bool>(
    bitset: &BitsetTreeView<'_>,
    ans: &AnsCodes,
    uint_configs: &[HybridUint],
    config_420: bool,
    mut cursor: PlainCursor<'a>,
    pd: PredictionData,
    x: usize,
    y: usize,
    wp_cursor: Option<&mut crate::frame::modular::predict::WpRowCursor<'_>>,
    references: &Image<i32>,
    property_buffer: &mut [i32],
    used_mask: u32,
) -> (i32, PlainCursor<'a>) {
    let mut wp_cur = wp_cursor;
    let wp_pred = compute_properties_with_wp_cursor::<HAS_WP, false, false>(
        pd,
        wp_cur.as_deref_mut(),
        x,
        y,
        references,
        property_buffer,
        used_mask,
    );
    let pred_res = bitset.leaf_dynamic(property_buffer).prediction(pd, wp_pred);
    cursor.fb.refill_optimistic();
    let ctx = pred_res.context as usize;
    let tok = ans.read_fast(&mut cursor.fb, &mut cursor.ans, ctx);
    let raw = if config_420 {
        HybridUint::read_config_420_fast(tok, &mut cursor.fb, &mut cursor.nbits_acc)
    } else {
        uint_configs[ctx].read_fast(tok, &mut cursor.fb, &mut cursor.nbits_acc)
    };
    let val = make_pixel(unpack_signed(raw), pred_res.multiplier, pred_res.guess);
    if HAS_WP {
        wp_cur.unwrap().update_errors(x, val);
    }
    (val, cursor)
}

/// Hot channel loop for `BitsetTreeView` (<= 8 properties, <= 256 leaves) with
/// plain ANS entropy coding (both config-420 and general per-cluster HybridUint
/// configs) and register-resident `FastBits` + `WpRowCursor`.
/// Dispatched on x86-64 V3 (`avx2+bmi1+bmi2+lzcnt`) so `ilog2`/`trailing_zeros`
/// and variable shifts compile to single-cycle `lzcnt`/`tzcnt`/`shrx`.
#[archmage::attune(_v3, dispatch)]
#[allow(clippy::too_many_arguments)]
fn decode_bitset_ans<
    'a,
    const HAS_WP: bool,
    const SINGLE_BUCKET: bool,
    const DEFAULT_WP: bool,
    const CONFIG_420: bool,
>(
    buffers: &mut [&mut ModularChannel],
    chan: usize,
    bitset: &BitsetTreeView<'_>,
    ans: &AnsCodes,
    uint_configs: &[HybridUint],
    cursor: PlainCursor<'a>,
    wp_state: Option<&mut WeightedPredictorState>,
    references: &mut Image<i32>,
    property_buffer: &mut [i32],
    used_mask: u32,
) -> PlainCursor<'a> {
    let mut wp_state = wp_state;
    let mut fb = cursor.fb;
    let mut ans_state = cursor.ans;
    let mut nbits_acc = cursor.nbits_acc;
    let (width, height) = buffers[chan].data.size();
    let uses_refs = used_mask >> 16 != 0;

    for y in 0..height {
        if uses_refs {
            precompute_references(buffers, chan, y, references);
        }
        property_buffer[9] = 0;

        let [row, row_top, row_toptop] =
            buffers[chan].data.distinct_full_rows_mut([y + 2, y + 1, y]);
        let row = &mut row[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        let row_top = &row_top[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        let row_toptop: &[i32] = if y == 1 {
            row_top
        } else {
            &row_toptop[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width]
        };
        let mut wp_cursor = wp_state.as_deref_mut().map(|wp| wp.row_cursor(y, width));

        if y == 0 || width <= 4 {
            for x in 0..width {
                let pd = PredictionData::get_rows(row, row_top, row_toptop, x, y);
                let (val, next_cur) = decode_bitset_ans_edge::<HAS_WP>(
                    bitset,
                    ans,
                    uint_configs,
                    CONFIG_420,
                    PlainCursor {
                        fb,
                        ans: ans_state,
                        nbits_acc,
                    },
                    pd,
                    x,
                    y,
                    wp_cursor.as_mut(),
                    references,
                    property_buffer,
                    used_mask,
                );
                fb = next_cur.fb;
                ans_state = next_cur.ans;
                nbits_acc = next_cur.nbits_acc;
                row[x] = val;
            }
            continue;
        }

        let mut pd = PredictionData::default();
        let mut last = 0i32;
        for x in 0..2 {
            pd = PredictionData::get_rows(row, row_top, row_toptop, x, y);
            let (val, next_cur) = decode_bitset_ans_edge::<HAS_WP>(
                bitset,
                ans,
                uint_configs,
                CONFIG_420,
                PlainCursor {
                    fb,
                    ans: ans_state,
                    nbits_acc,
                },
                pd,
                x,
                y,
                wp_cursor.as_mut(),
                references,
                property_buffer,
                used_mask,
            );
            fb = next_cur.fb;
            ans_state = next_cur.ans;
            nbits_acc = next_cur.nbits_acc;
            row[x] = val;
            last = val;
        }

        let row_mid = &mut row[2..width - 2];
        let top_trr = &row_top[4..width];
        let toptop_mid = &row_toptop[2..width - 2];
        for (i, ((r, &trr), &tt)) in row_mid.iter_mut().zip(top_trr).zip(toptop_mid).enumerate() {
            let x = 2 + i;
            pd = pd.update_for_interior_row_fast(last, trr, tt);
            let wp_pred = compute_properties_with_wp_cursor::<HAS_WP, true, DEFAULT_WP>(
                pd,
                wp_cursor.as_mut(),
                x,
                y,
                references,
                property_buffer,
                used_mask,
            );
            let leaf = if SINGLE_BUCKET {
                bitset.leaf_single_bucket(property_buffer)
            } else {
                bitset.leaf_multi_bucket(property_buffer)
            };
            let pred_res = leaf.prediction(pd, wp_pred);
            fb.refill_optimistic();
            let ctx = pred_res.context as usize;
            let tok = ans.read_fast(&mut fb, &mut ans_state, ctx);
            let raw = if CONFIG_420 {
                HybridUint::read_config_420_fast(tok, &mut fb, &mut nbits_acc)
            } else {
                uint_configs[ctx].read_fast(tok, &mut fb, &mut nbits_acc)
            };
            let val = make_pixel(unpack_signed(raw), pred_res.multiplier, pred_res.guess);
            if HAS_WP {
                wp_cursor.as_mut().unwrap().update_errors(x, val);
            }
            *r = val;
            last = val;
        }

        for x in width - 2..width {
            let pd = PredictionData::get_rows(row, row_top, row_toptop, x, y);
            let (val, next_cur) = decode_bitset_ans_edge::<HAS_WP>(
                bitset,
                ans,
                uint_configs,
                CONFIG_420,
                PlainCursor {
                    fb,
                    ans: ans_state,
                    nbits_acc,
                },
                pd,
                x,
                y,
                wp_cursor.as_mut(),
                references,
                property_buffer,
                used_mask,
            );
            fb = next_cur.fb;
            ans_state = next_cur.ans;
            nbits_acc = next_cur.nbits_acc;
            row[x] = val;
        }
    }

    PlainCursor {
        fb,
        ans: ans_state,
        nbits_acc,
    }
}

/// Out-of-line symbol read for the non-ANS `BitsetTreeView` fallback so the
/// full Huffman/LZ77/RLE state machine is never duplicated per loop or branch.
#[inline(never)]
fn read_signed_generic_symbol(
    reader: &mut SymbolReader,
    histograms: &Histograms,
    br: &mut BitReader<'_>,
    single_value: Option<i32>,
    config_420: bool,
    cluster: usize,
) -> i32 {
    if let Some(sv) = single_value {
        sv
    } else if config_420 {
        reader.read_signed_clustered_config_420(histograms, br, cluster)
    } else {
        unpack_signed(reader.read_unsigned_clustered(histograms, br, cluster))
    }
}

/// Cold border-pixel helper for `decode_bitset_generic`.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_bitset_generic_edge<const HAS_WP: bool>(
    bitset: &BitsetTreeView<'_>,
    histograms: &Histograms,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
    single_value: Option<i32>,
    config_420: bool,
    pd: PredictionData,
    x: usize,
    y: usize,
    wp_cursor: Option<&mut crate::frame::modular::predict::WpRowCursor<'_>>,
    references: &Image<i32>,
    property_buffer: &mut [i32],
    used_mask: u32,
) -> i32 {
    let mut wp_cur = wp_cursor;
    let wp_pred = compute_properties_with_wp_cursor::<HAS_WP, false, false>(
        pd,
        wp_cur.as_deref_mut(),
        x,
        y,
        references,
        property_buffer,
        used_mask,
    );
    let pred_res = bitset.leaf_dynamic(property_buffer).prediction(pd, wp_pred);
    let dec = read_signed_generic_symbol(
        reader,
        histograms,
        br,
        single_value,
        config_420,
        pred_res.context as usize,
    );
    let val = make_pixel(dec, pred_res.multiplier, pred_res.guess);
    if HAS_WP {
        wp_cur.unwrap().update_errors(x, val);
    }
    val
}

/// Generic-reader channel loop for `BitsetTreeView` (Huffman, LZ77,
/// or single-symbol constant residuals). Kept compact with out-of-line
/// symbol/leaf/edge helpers so code size stays small while plain-ANS lossless
/// uses the specialized `decode_bitset_ans` path.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_bitset_generic<const HAS_WP: bool>(
    buffers: &mut [&mut ModularChannel],
    chan: usize,
    bitset: &BitsetTreeView<'_>,
    histograms: &Histograms,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
    single_value: Option<i32>,
    config_420: bool,
    wp_state: Option<&mut WeightedPredictorState>,
    references: &mut Image<i32>,
    property_buffer: &mut [i32],
    used_mask: u32,
) {
    let mut wp_state = wp_state;
    let (width, height) = buffers[chan].data.size();
    let uses_refs = used_mask >> 16 != 0;

    for y in 0..height {
        if uses_refs {
            precompute_references(buffers, chan, y, references);
        }
        property_buffer[9] = 0;

        let [row, row_top, row_toptop] =
            buffers[chan].data.distinct_full_rows_mut([y + 2, y + 1, y]);
        let row = &mut row[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        let row_top = &row_top[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        let row_toptop: &[i32] = if y == 1 {
            row_top
        } else {
            &row_toptop[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width]
        };
        let mut wp_cursor = wp_state.as_deref_mut().map(|wp| wp.row_cursor(y, width));

        if y == 0 || width <= 4 {
            for x in 0..width {
                let pd = PredictionData::get_rows(row, row_top, row_toptop, x, y);
                let val = decode_bitset_generic_edge::<HAS_WP>(
                    bitset,
                    histograms,
                    reader,
                    br,
                    single_value,
                    config_420,
                    pd,
                    x,
                    y,
                    wp_cursor.as_mut(),
                    references,
                    property_buffer,
                    used_mask,
                );
                row[x] = val;
            }
            continue;
        }

        let mut pd = PredictionData::default();
        let mut last = 0i32;
        for x in 0..2 {
            pd = PredictionData::get_rows(row, row_top, row_toptop, x, y);
            let val = decode_bitset_generic_edge::<HAS_WP>(
                bitset,
                histograms,
                reader,
                br,
                single_value,
                config_420,
                pd,
                x,
                y,
                wp_cursor.as_mut(),
                references,
                property_buffer,
                used_mask,
            );
            row[x] = val;
            last = val;
        }

        let row_mid = &mut row[2..width - 2];
        let top_trr = &row_top[4..width];
        let toptop_mid = &row_toptop[2..width - 2];
        for (i, ((r, &trr), &tt)) in row_mid.iter_mut().zip(top_trr).zip(toptop_mid).enumerate() {
            let x = 2 + i;
            pd = pd.update_for_interior_row_fast(last, trr, tt);
            let wp_pred = compute_properties_with_wp_cursor::<HAS_WP, true, false>(
                pd,
                wp_cursor.as_mut(),
                x,
                y,
                references,
                property_buffer,
                used_mask,
            );
            let pred_res = bitset.leaf_dynamic(property_buffer).prediction(pd, wp_pred);
            let dec = read_signed_generic_symbol(
                reader,
                histograms,
                br,
                single_value,
                config_420,
                pred_res.context as usize,
            );
            let val = make_pixel(dec, pred_res.multiplier, pred_res.guess);
            if HAS_WP {
                wp_cursor.as_mut().unwrap().update_errors(x, val);
            }
            *r = val;
            last = val;
        }

        for x in width - 2..width {
            let pd = PredictionData::get_rows(row, row_top, row_toptop, x, y);
            let val = decode_bitset_generic_edge::<HAS_WP>(
                bitset,
                histograms,
                reader,
                br,
                single_value,
                config_420,
                pd,
                x,
                y,
                wp_cursor.as_mut(),
                references,
                property_buffer,
                used_mask,
            );
            row[x] = val;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_bitset_channel(
    buffers: &mut [&mut ModularChannel],
    chan: usize,
    header: &GroupHeader,
    tree: &Tree,
    plan: BitsetPlan,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
    scratch: &mut ModularScratch,
) -> Result<()> {
    let width = buffers[chan].data.size().0;
    let bitset_scratch = scratch.bitset.get_or_insert_with(Default::default);
    let Some(bitset) = BitsetTreeView::build(&scratch.pruned_tree, bitset_scratch) else {
        // Impossible on validated trees, but preserve safe fallback.
        let pruned = core::mem::take(&mut scratch.pruned_tree);
        match fallback_general_tree(pruned, tree, header, &plan, width)? {
            TreeSpecialCase::NoWp(t) => {
                return decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms);
            }
            TreeSpecialCase::NoWp420(t) => {
                return decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms);
            }
            TreeSpecialCase::General(t) => {
                return decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms);
            }
            TreeSpecialCase::General420(t) => {
                return decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms);
            }
            _ => unreachable!(),
        }
    };

    let num_ref_props = plan.num_ref_props;
    let need_ref_alloc = scratch
        .references
        .as_ref()
        .is_none_or(|r| r.size() != (num_ref_props, width));
    if need_ref_alloc {
        scratch.references = Some(Image::<i32>::new((num_ref_props, width))?);
    }
    let references = scratch.references.as_mut().unwrap();

    let num_properties = NUM_NONREF_PROPERTIES + num_ref_props;
    if scratch.property_buffer.len() < num_properties {
        scratch.property_buffer.resize(num_properties, 0);
    }
    let property_buffer = &mut scratch.property_buffer[..num_properties];
    property_buffer[0] = plan.channel as i32;
    property_buffer[1] = plan.stream as i32;

    let mut wp_state = if plan.uses_wp {
        Some(WeightedPredictorState::take_from_scratch(
            &header.wp_header,
            width,
            &mut scratch.wp,
        )?)
    } else {
        None
    };

    #[cfg(test)]
    let allow_cursor = !tests::DISABLE_CURSOR.load(core::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    let allow_cursor = true;

    let buckets = bitset.num_leaf_buckets();
    let default_wp = wp_state.as_ref().is_some_and(|w| w.is_default());
    let single_value = plan.single_symbol.map(unpack_signed);
    if allow_cursor
        && single_value.is_none()
        && let Some(ans) = tree.histograms.ans_codes()
        && let Some(cursor) = reader.plain_cursor(br)
    {
        let uint_configs = tree.histograms.uint_configs();
        macro_rules! run_ans {
            ($wp:expr, $b:expr, $dwp:expr, $c420:expr, $ws:expr) => {
                decode_bitset_ans::<$wp, $b, $dwp, $c420>(
                    buffers,
                    chan,
                    &bitset,
                    ans,
                    uint_configs,
                    cursor,
                    $ws,
                    references,
                    property_buffer,
                    plan.used_mask,
                )
            };
        }
        let single_bucket = buckets == 1;
        let cursor = match (plan.config_420, plan.uses_wp, default_wp, single_bucket) {
            (true, true, true, true) => run_ans!(true, true, true, true, wp_state.as_mut()),
            (true, true, true, false) => run_ans!(true, false, true, true, wp_state.as_mut()),
            (true, false, _, true) => run_ans!(false, true, false, true, None),
            (true, false, _, false) => run_ans!(false, false, false, true, None),
            (false, true, true, true) => run_ans!(true, true, true, false, wp_state.as_mut()),
            (false, true, true, false) => run_ans!(true, false, true, false, wp_state.as_mut()),
            // Non-default custom WP parameters are rare; share the general
            // uint_configs path (bit-exact for config_420 as well).
            (_, true, false, true) => run_ans!(true, true, false, false, wp_state.as_mut()),
            (_, true, false, false) => run_ans!(true, false, false, false, wp_state.as_mut()),
            (false, false, _, true) => run_ans!(false, true, false, false, None),
            (false, false, _, false) => run_ans!(false, false, false, false, None),
        };
        reader.finish_plain_cursor(cursor, br);
    } else if plan.uses_wp {
        decode_bitset_generic::<true>(
            buffers,
            chan,
            &bitset,
            &tree.histograms,
            reader,
            br,
            single_value,
            plan.config_420,
            wp_state.as_mut(),
            references,
            property_buffer,
            plan.used_mask,
        );
    } else {
        decode_bitset_generic::<false>(
            buffers,
            chan,
            &bitset,
            &tree.histograms,
            reader,
            br,
            single_value,
            plan.config_420,
            None,
            references,
            property_buffer,
            plan.used_mask,
        );
    }

    if let Some(wp) = wp_state {
        wp.return_to_scratch(&mut scratch.wp);
    }
    Ok(())
}

/// Keep construction and the dedicated loop out of the ordinary channel handler.
#[inline(never)]
pub(super) fn try_decode_fused_prefix(
    channel: &mut ModularChannel,
    tree: &GlobalTree,
    channel_id: usize,
    stream_id: usize,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
) -> bool {
    #[cfg(test)]
    if tests::DISABLE_FUSED.load(core::sync::atomic::Ordering::Relaxed)
        || tests::DISABLE_CURSOR.load(core::sync::atomic::Ordering::Relaxed)
    {
        return false;
    }
    let (width, height) = channel.data.size();
    if width <= IMAGE_PADDING.0 || width * height < 4096 {
        return false;
    }
    let Some(cursor) = reader.plain_cursor(br) else {
        return super::rle_gradient::try_decode_fused(
            channel, tree, channel_id, stream_id, reader, br,
        );
    };
    let Some((cluster, lut)) = tree.prefix_lut(channel_id, stream_id) else {
        return false;
    };
    crate::profile!(modular_decode);
    #[cfg(test)]
    tests::FUSED_USES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    let fused = FusedPrefixSource {
        source: CursorSource { cursor, reader, br },
        lut,
        cluster,
    };
    let src = decode_fused_prefix(channel, fused, &tree.tree.histograms);
    src.reader.finish_plain_cursor(src.cursor, src.br);
    true
}

pub(super) trait ModularChannelDecoder {
    const NEEDS_TOP: bool;
    const NEEDS_TOPTOP: bool;
    /// Whether to read through a [`PlainCursor`] when the stream allows it.
    /// On only for single-leaf trees: measured 2026-10-02 (M4 Pro), it made
    /// the fast-decode preset 34% faster single-threaded, but learned-tree
    /// lossless e7 and libjxl's gradient DC tree 10% and 3% slower on 12
    /// threads, with no single-threaded change.
    const USE_CURSOR: bool = false;
    fn init_row(&mut self, buffers: &mut [&mut ModularChannel], chan: usize, y: usize);
    fn decode_one<S: SymbolSource>(
        &mut self,
        prediction_data: PredictionData,
        pos: (usize, usize),
        xsize: usize,
        src: &mut S,
        histograms: &Histograms,
    ) -> i32;
}

#[archmage::attune(_v3, dispatch)]
fn decode_modular_channel_impl<D: ModularChannelDecoder>(
    buffers: &mut [&mut ModularChannel],
    chan: usize,
    decoder: D,
    reader: &mut SymbolReader,
    br: &mut BitReader,
    histograms: &Histograms,
) -> Result<()> {
    #[cfg(test)]
    let use_cursor =
        D::USE_CURSOR && !tests::DISABLE_CURSOR.load(core::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    let use_cursor = D::USE_CURSOR;
    match reader.plain_cursor(br).filter(|_| use_cursor) {
        Some(cursor) => {
            #[cfg(test)]
            tests::CURSOR_USES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            let src = channel_loop(
                buffers,
                chan,
                decoder,
                CursorSource { cursor, reader, br },
                histograms,
            );
            src.reader.finish_plain_cursor(src.cursor, src.br);
        }
        None => {
            channel_loop(
                buffers,
                chan,
                decoder,
                ReaderSource { reader, br },
                histograms,
            );
        }
    }
    Ok(())
}

/// Outlined border-pixel helper for `channel_loop`: keeps boundary handling
/// (`y < 2`, `x < 2`, `x >= width - 2`) out of the hot interior loop so
/// `decoder.decode_one` is only inlined once for borders and once for the
/// interior row instead of 4×.
#[cold]
#[inline(never)]
fn decode_one_cold<D: ModularChannelDecoder, S: SymbolSource>(
    decoder: &mut D,
    prediction_data: PredictionData,
    pos: (usize, usize),
    xsize: usize,
    mut src: S,
    histograms: &Histograms,
) -> (i32, S) {
    let val = decoder.decode_one(prediction_data, pos, xsize, &mut src, histograms);
    (val, src)
}

/// Outlined hot interior-row loop (`x in 2..width-2`, `y >= 2`) for `channel_loop`.
///
/// Keeping the interior pixel loop in its own call-free function — and passing
/// both `D` and `S` by value once per row — lets LLVM scalar-replace all
/// loop-invariant fields (`reader`, `br`, `histograms`, `tree`, `property_buffer`,
/// `used_mask`) into registers with zero alias reloads and zero interference from
/// the sibling `decode_one_cold` border calls in the outer `for y` loop.
#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn decode_interior_row<D: ModularChannelDecoder, S: SymbolSource>(
    mut decoder: D,
    row: &mut [i32],
    row_top: &[i32],
    row_toptop: &[i32],
    y: usize,
    width: usize,
    mut prediction_data: PredictionData,
    mut last: i32,
    mut src: S,
    histograms: &Histograms,
) -> (D, S) {
    for x in 2..width - 2 {
        prediction_data = prediction_data.update_for_interior_row(
            row_top,
            row_toptop,
            x,
            last,
            D::NEEDS_TOP,
            D::NEEDS_TOPTOP,
        );
        let val = decoder.decode_one(prediction_data, (x, y), width, &mut src, histograms);
        row[x] = val;
        last = val;
    }
    (decoder, src)
}

/// Takes and returns the symbol source by value so a cursor in it can live
/// in registers.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // Iterator chain (.enumerate().skip().take()) measured 1% overhead
fn channel_loop<D: ModularChannelDecoder, S: SymbolSource>(
    buffers: &mut [&mut ModularChannel],
    chan: usize,
    mut decoder: D,
    src: S,
    histograms: &Histograms,
) -> S {
    let mut src = src;
    let size = buffers[chan].data.size();
    debug_assert!(size.0 >= 4);
    // Wide one-row channels come here too (`082c50ed`): rows above y = 0
    // are read only through the padding rows, and `get_rows` handles y < 2.
    debug_assert!(size.1 >= 1);

    const { assert!(IMAGE_OFFSET.1 == 2) };

    for y in 0..size.1 {
        decoder.init_row(buffers, chan, y);
        let [row, row_top, row_toptop] =
            buffers[chan].data.distinct_full_rows_mut([y + 2, y + 1, y]);
        let row = &mut row[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + size.0];
        let row_top = &mut row_top[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + size.0];
        let row_toptop = &mut row_toptop[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + size.0];
        let mut last = 0;
        let mut prediction_data = PredictionData::default();
        for x in 0..2 {
            prediction_data = PredictionData::get_rows(row, row_top, row_toptop, x, y);
            let (val, next_src) = decode_one_cold(
                &mut decoder,
                prediction_data,
                (x, y),
                size.0,
                src,
                histograms,
            );
            src = next_src;
            row[x] = val;
            last = val;
        }
        if y < 2 {
            for x in 2..size.0 - 2 {
                let prediction_data = PredictionData::get_rows(row, row_top, row_toptop, x, y);
                let (val, next_src) = decode_one_cold(
                    &mut decoder,
                    prediction_data,
                    (x, y),
                    size.0,
                    src,
                    histograms,
                );
                src = next_src;
                row[x] = val;
            }
        } else {
            let (next_dec, next_src) = decode_interior_row(
                decoder,
                row,
                row_top,
                row_toptop,
                y,
                size.0,
                prediction_data,
                last,
                src,
                histograms,
            );
            decoder = next_dec;
            src = next_src;
        }
        for x in size.0 - 2..size.0 {
            prediction_data = PredictionData::get_rows(row, row_top, row_toptop, x, y);
            let (val, next_src) = decode_one_cold(
                &mut decoder,
                prediction_data,
                (x, y),
                size.0,
                src,
                histograms,
            );
            src = next_src;
            row[x] = val;
        }
    }
    src
}

#[instrument(level = "debug", skip(buffers, reader, tree, scratch))]
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_modular_channel(
    buffers: &mut [&mut ModularChannel],
    chan: usize,
    stream_id: usize,
    header: &GroupHeader,
    tree: &Tree,
    reader: &mut SymbolReader,
    br: &mut BitReader,
    scratch: &mut ModularScratch,
) -> Result<()> {
    decode_modular_channel_inner(buffers, chan, stream_id, header, tree, reader, br, scratch)?;
    // Stop at the channel that overran the section instead of decoding the
    // remaining channels from padding. Upstream jxl-rs b0ae00b.
    br.check_for_error().map_err(|e| at!(e))
}

#[allow(clippy::too_many_arguments)]
fn decode_modular_channel_inner(
    buffers: &mut [&mut ModularChannel],
    chan: usize,
    stream_id: usize,
    header: &GroupHeader,
    tree: &Tree,
    reader: &mut SymbolReader,
    br: &mut BitReader,
    scratch: &mut ModularScratch,
) -> Result<()> {
    crate::profile!(modular_decode);
    debug!("reading channel");
    let size = buffers[chan].data.size();
    // Short channels are fine for the specialised paths, which read rows
    // above y = 0 only through the padding (and `get_rows` handles y < 2);
    // VarDCT's AC-metadata channel is two rows of one sample per block, so
    // routing every channel with height <= 2 here sent 20-60K samples per
    // frame through the property-computing generic loop.
    if size.0 <= IMAGE_PADDING.0 || size.0 * size.1 <= SMALL_CHANNEL_THRESHOLD {
        return decode_modular_channel_small(buffers, chan, stream_id, header, tree, reader, br);
    }

    assert_eq!(buffers[chan].data.padding().1, IMAGE_PADDING.1);
    assert!(buffers[chan].data.padding().0 >= IMAGE_PADDING.0);
    assert_eq!(buffers[chan].data.offset(), IMAGE_OFFSET);

    // We now know the channel is wider than IMAGE_PADDING.0 and not tiny.

    let special_tree = specialize_tree(tree, chan, stream_id, size.0, header, scratch)?;
    match special_tree {
        TreeSpecialCase::NoTree(t) => {
            if let Some(v) = t.single_value_for_fill() {
                // Constant channel: no bits to read (jxl-rs #787).
                let img = &mut buffers[chan].data;
                for y in 0..size.1 {
                    img.row_mut(y).fill(v);
                }
                return Ok(());
            }
            decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms)
        }
        TreeSpecialCase::Bitset(plan) => {
            decode_bitset_channel(buffers, chan, header, tree, plan, reader, br, scratch)
        }
        TreeSpecialCase::NoWp(t) => {
            decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms)
        }
        TreeSpecialCase::NoWp420(t) => {
            decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms)
        }
        TreeSpecialCase::WpOnlyConfig420(t) => {
            #[cfg(test)]
            if tests::DISABLE_WP_ROWS.load(core::sync::atomic::Ordering::Relaxed) {
                return decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms);
            }
            #[cfg(test)]
            tests::WP_ROWS_USES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            t.decode_channel(buffers[chan], reader, br, &tree.histograms, scratch);
            Ok(())
        }
        TreeSpecialCase::WpOnly(t) => {
            #[cfg(test)]
            if tests::DISABLE_WP_ROWS.load(core::sync::atomic::Ordering::Relaxed) {
                return decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms);
            }
            #[cfg(test)]
            tests::WP_ROWS_USES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            t.decode_channel(buffers[chan], reader, br, &tree.histograms, scratch);
            Ok(())
        }
        TreeSpecialCase::GradientLookupConfig420(t) => {
            decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms)
        }
        TreeSpecialCase::GradientLookup(t) => {
            decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms)
        }
        TreeSpecialCase::SingleGradientOnly(t) => {
            if super::rle_gradient::try_decode(
                buffers[chan],
                t.clustered_ctx(),
                reader,
                br,
                &tree.histograms,
            ) {
                return Ok(());
            }
            if try_decode_single_gradient_ans(
                buffers[chan],
                t.clustered_ctx(),
                t.single_value(),
                reader,
                br,
                &tree.histograms,
            ) {
                return Ok(());
            }
            if t.single_value().is_none()
                && try_decode_single_gradient_ans_lz77(
                    buffers[chan],
                    t.clustered_ctx(),
                    reader,
                    br,
                    &tree.histograms,
                )
            {
                return Ok(());
            }
            if t.single_value().is_none()
                && try_decode_single_gradient_prefix_lz77(
                    buffers[chan],
                    t.clustered_ctx(),
                    reader,
                    br,
                    &tree.histograms,
                )
            {
                return Ok(());
            }
            decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms)
        }
        TreeSpecialCase::General(t) => {
            decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms)
        }
        TreeSpecialCase::General420(t) => {
            decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms)
        }
    }
}

#[cfg(test)]
#[path = "channel_tests.rs"]
mod tests;
