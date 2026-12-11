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
fn next_signed_buckets<const LOG_ALPHA: usize, const N: usize, const UINT_KIND: u8>(
    buckets: &[Bucket; N],
    uint: HybridUint,
    fb: &mut crate::bit_reader::FastBits<'_>,
    ans_state: &mut u32,
    nbits_acc: &mut u32,
) -> i32 {
    fb.refill_optimistic();
    let token = AnsCodes::read_fast_buckets::<LOG_ALPHA, N>(buckets, fb, ans_state);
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
fn decode_single_gradient_ans_inner<
    'a,
    const LOG_ALPHA: usize,
    const N: usize,
    const UINT_KIND: u8,
>(
    channel: &mut ModularChannel,
    buckets: &[Bucket; N],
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
                let res = next_signed_buckets::<LOG_ALPHA, N, UINT_KIND>(
                    buckets,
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
            let res = next_signed_buckets::<LOG_ALPHA, N, UINT_KIND>(
                buckets,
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

    macro_rules! dispatch_uint {
        ($log_alpha:expr, $n:expr) => {{
            let arr: &[Bucket; $n] = buckets.try_into().unwrap();
            match uint_kind {
                1 => decode_single_gradient_ans_inner::<$log_alpha, $n, 1>(
                    channel, arr, uint, cursor,
                ),
                2 => decode_single_gradient_ans_inner::<$log_alpha, $n, 2>(
                    channel, arr, uint, cursor,
                ),
                _ => decode_single_gradient_ans_inner::<$log_alpha, $n, 0>(
                    channel, arr, uint, cursor,
                ),
            }
        }};
    }

    let cursor = match ans.log_alpha_size() {
        5 => dispatch_uint!(5, 32),
        6 => dispatch_uint!(6, 64),
        7 => dispatch_uint!(7, 128),
        8 => dispatch_uint!(8, 256),
        _ => return false,
    };
    #[cfg(test)]
    tests::CURSOR_USES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    reader.finish_plain_cursor(cursor, br);
    true
}

/// Dedicated tight row loop for a single-Gradient leaf decoded with ANS and
/// non-RLE LZ77 (common in `cjxl --faster_decoding=4` on maps/screenshots).
#[archmage::attune(_v3, dispatch)]
#[allow(clippy::too_many_arguments)]
fn decode_single_gradient_ans_lz77_inner<
    const LOG_ALPHA: usize,
    const N: usize,
    const UINT_KIND: u8,
>(
    channel: &mut ModularChannel,
    buckets: &[Bucket; N],
    dist_buckets: &[Bucket; N],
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

    for y in 0..height {
        let [row, top] = channel.data.distinct_full_rows_mut([y + 2, y + 1]);
        let row = &mut row[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        if y == 0 {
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
                let token =
                    AnsCodes::read_fast_buckets::<LOG_ALPHA, N>(buckets, &mut fb, &mut ans_state);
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
                    let dist_tok = AnsCodes::read_fast_buckets::<LOG_ALPHA, N>(
                        dist_buckets,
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
                    left = left.wrapping_add(unpack_signed(sym));
                    row[x] = left;
                    x += 1;
                }
            }
            continue;
        }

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
            let token =
                AnsCodes::read_fast_buckets::<LOG_ALPHA, N>(buckets, &mut fb, &mut ans_state);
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
                let dist_tok = AnsCodes::read_fast_buckets::<LOG_ALPHA, N>(
                    dist_buckets,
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

/// Dedicated tight row loop for a single-Gradient leaf decoded with prefix
/// codes and non-RLE LZ77. This is the lossless shape written by jixel's
/// fast encoder: `Speed::Fast` uses Huffman codes, while
/// `DecodingSpeed::Fastest` suppresses meta-adaptive trees and leaves one
/// Gradient leaf per channel. The generic reader pays the LZ77 state machine,
/// `Codes` dispatch, and hybrid-uint indirection for every sample; this loop
/// keeps the bit cursor and copy state in registers like the ANS counterpart
/// above.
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

    for y in 0..height {
        let [row, top] = channel.data.distinct_full_rows_mut([y + 2, y + 1]);
        let row = &mut row[IMAGE_OFFSET.0..IMAGE_OFFSET.0 + width];
        if y == 0 {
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
                    let sym = decode_lit!(token);
                    let window = lz.window_mut();
                    window[(num_decoded & Lz77State::WINDOW_MASK) as usize] = sym;
                    num_decoded += 1;
                    left = left.wrapping_add(unpack_signed(sym));
                    row[x] = left;
                    x += 1;
                }
            }
            continue;
        }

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
    match uint_kind {
        1 => decode_single_gradient_prefix_lz77_inner::<1>(channel, parts, reader, br),
        2 => decode_single_gradient_prefix_lz77_inner::<2>(channel, parts, reader, br),
        _ => decode_single_gradient_prefix_lz77_inner::<0>(channel, parts, reader, br),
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

    macro_rules! dispatch_lz {
        ($log_alpha:expr, $n:expr) => {{
            let b: &[Bucket; $n] = buckets.try_into().unwrap();
            let db: &[Bucket; $n] = dist_buckets.try_into().unwrap();
            match uint_kind {
                1 => decode_single_gradient_ans_lz77_inner::<$log_alpha, $n, 1>(
                    channel, b, db, uint, len_uint, dist_uint, reader, br,
                ),
                2 => decode_single_gradient_ans_lz77_inner::<$log_alpha, $n, 2>(
                    channel, b, db, uint, len_uint, dist_uint, reader, br,
                ),
                _ => decode_single_gradient_ans_lz77_inner::<$log_alpha, $n, 0>(
                    channel, b, db, uint, len_uint, dist_uint, reader, br,
                ),
            }
        }};
    }

    match ans.log_alpha_size() {
        5 => dispatch_lz!(5, 32),
        6 => dispatch_lz!(6, 64),
        7 => dispatch_lz!(7, 128),
        8 => dispatch_lz!(8, 256),
        _ => return false,
    }
    true
}

/// Cold edge-pixel helper for `decode_bitset_ans_420`: keeps boundary handling
/// (`y == 0`, `x < 2`, `x >= width - 2`) out of the hot interior loop so the
/// interior loop fits in the CPU op-cache with minimal register spilling.
/// Passes `PlainCursor` by value so `FastBits` never escapes to the stack.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_bitset_ans_420_edge<'a, const HAS_WP: bool, const LEAF_BUCKETS: usize>(
    bitset: &BitsetTreeView<'_>,
    ans: &AnsCodes,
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
    let pred_res = bitset
        .leaf::<LEAF_BUCKETS>(property_buffer)
        .prediction(pd, wp_pred);
    cursor.fb.refill_optimistic();
    let tok = ans.read_fast(&mut cursor.fb, &mut cursor.ans, pred_res.context as usize);
    let raw = HybridUint::read_config_420_fast(tok, &mut cursor.fb, &mut cursor.nbits_acc);
    let val = make_pixel(unpack_signed(raw), pred_res.multiplier, pred_res.guess);
    if HAS_WP {
        wp_cur.unwrap().update_errors(x, val);
    }
    (val, cursor)
}

/// Hot channel loop for `BitsetTreeView` (<= 8 properties, <= 256 leaves) with
/// config-420 ANS entropy coding and register-resident `FastBits` + `WpRowCursor`.
/// Dispatched on x86-64 V3 (`avx2+bmi1+bmi2+lzcnt`) so `ilog2`/`trailing_zeros`
/// and variable shifts compile to single-cycle `lzcnt`/`tzcnt`/`shrx`.
#[archmage::attune(_v3, dispatch)]
#[allow(clippy::too_many_arguments)]
fn decode_bitset_ans_420<
    'a,
    const HAS_WP: bool,
    const LEAF_BUCKETS: usize,
    const DEFAULT_WP: bool,
>(
    buffers: &mut [&mut ModularChannel],
    chan: usize,
    bitset: &BitsetTreeView<'_>,
    ans: &AnsCodes,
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
                let (val, next_cur) = decode_bitset_ans_420_edge::<HAS_WP, LEAF_BUCKETS>(
                    bitset,
                    ans,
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
            let (val, next_cur) = decode_bitset_ans_420_edge::<HAS_WP, LEAF_BUCKETS>(
                bitset,
                ans,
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
            let pred_res = bitset
                .leaf::<LEAF_BUCKETS>(property_buffer)
                .prediction(pd, wp_pred);
            fb.refill_optimistic();
            let tok = ans.read_fast(&mut fb, &mut ans_state, pred_res.context as usize);
            let raw = HybridUint::read_config_420_fast(tok, &mut fb, &mut nbits_acc);
            let val = make_pixel(unpack_signed(raw), pred_res.multiplier, pred_res.guess);
            if HAS_WP {
                wp_cursor.as_mut().unwrap().update_errors(x, val);
            }
            *r = val;
            last = val;
        }

        for x in width - 2..width {
            let pd = PredictionData::get_rows(row, row_top, row_toptop, x, y);
            let (val, next_cur) = decode_bitset_ans_420_edge::<HAS_WP, LEAF_BUCKETS>(
                bitset,
                ans,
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

/// Generic-reader channel loop for `BitsetTreeView` (Huffman, LZ77, non-420
/// HybridUint configs, or single-symbol constant residuals).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_bitset_generic<const HAS_WP: bool, const LEAF_BUCKETS: usize>(
    buffers: &mut [&mut ModularChannel],
    chan: usize,
    bitset: &BitsetTreeView<'_>,
    histograms: &Histograms,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
    single_value: Option<i32>,
    config_420: bool,
    mut wp_state: Option<&mut WeightedPredictorState>,
    references: &mut Image<i32>,
    property_buffer: &mut [i32],
    used_mask: u32,
) {
    let (width, height) = buffers[chan].data.size();
    let uses_refs = used_mask >> 16 != 0;

    macro_rules! decode_px {
        ($pd:expr, $x:expr, $y:expr, $wp_cur:expr, $interior:expr) => {{
            let wp_pred = compute_properties_with_wp_cursor::<HAS_WP, $interior, false>(
                $pd,
                $wp_cur.as_mut(),
                $x,
                $y,
                references,
                property_buffer,
                used_mask,
            );
            let pred_res = bitset
                .leaf::<LEAF_BUCKETS>(property_buffer)
                .prediction($pd, wp_pred);
            let dec = if let Some(sv) = single_value {
                sv
            } else if config_420 {
                reader.read_signed_clustered_config_420(histograms, br, pred_res.context as usize)
            } else {
                reader.read_signed_clustered_inline(histograms, br, pred_res.context as usize)
            };
            let val = make_pixel(dec, pred_res.multiplier, pred_res.guess);
            if HAS_WP {
                $wp_cur.as_mut().unwrap().update_errors($x, val);
            }
            val
        }};
    }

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
                let val = decode_px!(pd, x, y, wp_cursor, false);
                row[x] = val;
            }
            continue;
        }

        let mut pd = PredictionData::default();
        let mut last = 0i32;
        for x in 0..2 {
            pd = PredictionData::get_rows(row, row_top, row_toptop, x, y);
            let val = decode_px!(pd, x, y, wp_cursor, false);
            row[x] = val;
            last = val;
        }

        let row_mid = &mut row[2..width - 2];
        let top_trr = &row_top[4..width];
        let toptop_mid = &row_toptop[2..width - 2];
        for (i, ((r, &trr), &tt)) in row_mid.iter_mut().zip(top_trr).zip(toptop_mid).enumerate() {
            let x = 2 + i;
            pd = pd.update_for_interior_row_fast(last, trr, tt);
            let val = decode_px!(pd, x, y, wp_cursor, true);
            *r = val;
            last = val;
        }

        for x in width - 2..width {
            let pd = PredictionData::get_rows(row, row_top, row_toptop, x, y);
            let val = decode_px!(pd, x, y, wp_cursor, false);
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
        let pruned = std::mem::take(&mut scratch.pruned_tree);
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
    let allow_cursor = !tests::DISABLE_CURSOR.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    let allow_cursor = true;

    let buckets = bitset.num_leaf_buckets();
    let default_wp = wp_state.as_ref().is_some_and(|w| w.is_default());
    let single_value = plan.single_symbol.map(unpack_signed);
    if allow_cursor
        && plan.config_420
        && single_value.is_none()
        && let Some(ans) = tree.histograms.ans_codes()
        && let Some(cursor) = reader.plain_cursor(br)
    {
        let cursor = match (plan.uses_wp, default_wp, buckets) {
            (true, true, 1) => decode_bitset_ans_420::<true, 1, true>(
                buffers,
                chan,
                &bitset,
                ans,
                cursor,
                wp_state.as_mut(),
                references,
                property_buffer,
                plan.used_mask,
            ),
            (true, true, 2) => decode_bitset_ans_420::<true, 2, true>(
                buffers,
                chan,
                &bitset,
                ans,
                cursor,
                wp_state.as_mut(),
                references,
                property_buffer,
                plan.used_mask,
            ),
            (true, true, _) => decode_bitset_ans_420::<true, 4, true>(
                buffers,
                chan,
                &bitset,
                ans,
                cursor,
                wp_state.as_mut(),
                references,
                property_buffer,
                plan.used_mask,
            ),
            (true, false, 1) => decode_bitset_ans_420::<true, 1, false>(
                buffers,
                chan,
                &bitset,
                ans,
                cursor,
                wp_state.as_mut(),
                references,
                property_buffer,
                plan.used_mask,
            ),
            (true, false, 2) => decode_bitset_ans_420::<true, 2, false>(
                buffers,
                chan,
                &bitset,
                ans,
                cursor,
                wp_state.as_mut(),
                references,
                property_buffer,
                plan.used_mask,
            ),
            (true, false, _) => decode_bitset_ans_420::<true, 4, false>(
                buffers,
                chan,
                &bitset,
                ans,
                cursor,
                wp_state.as_mut(),
                references,
                property_buffer,
                plan.used_mask,
            ),
            (false, _, 1) => decode_bitset_ans_420::<false, 1, false>(
                buffers,
                chan,
                &bitset,
                ans,
                cursor,
                None,
                references,
                property_buffer,
                plan.used_mask,
            ),
            (false, _, 2) => decode_bitset_ans_420::<false, 2, false>(
                buffers,
                chan,
                &bitset,
                ans,
                cursor,
                None,
                references,
                property_buffer,
                plan.used_mask,
            ),
            (false, _, _) => decode_bitset_ans_420::<false, 4, false>(
                buffers,
                chan,
                &bitset,
                ans,
                cursor,
                None,
                references,
                property_buffer,
                plan.used_mask,
            ),
        };
        reader.finish_plain_cursor(cursor, br);
    } else {
        match (plan.uses_wp, buckets) {
            (true, 1) => decode_bitset_generic::<true, 1>(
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
            ),
            (true, 2) => decode_bitset_generic::<true, 2>(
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
            ),
            (true, _) => decode_bitset_generic::<true, 4>(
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
            ),
            (false, 1) => decode_bitset_generic::<false, 1>(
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
            ),
            (false, 2) => decode_bitset_generic::<false, 2>(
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
            ),
            (false, _) => decode_bitset_generic::<false, 4>(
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
            ),
        }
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
    if tests::DISABLE_FUSED.load(std::sync::atomic::Ordering::Relaxed)
        || tests::DISABLE_CURSOR.load(std::sync::atomic::Ordering::Relaxed)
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
    tests::FUSED_USES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
        D::USE_CURSOR && !tests::DISABLE_CURSOR.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    let use_cursor = D::USE_CURSOR;
    match reader.plain_cursor(br).filter(|_| use_cursor) {
        Some(cursor) => {
            #[cfg(test)]
            tests::CURSOR_USES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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

    // Let the compiler decide whether inlining in the borders is worth it.
    let do_decode_cold = |decoder: &mut D, prediction_data, pos, src: &mut S| {
        decoder.decode_one(prediction_data, pos, size.0, src, histograms)
    };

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
            let val = do_decode_cold(&mut decoder, prediction_data, (x, y), &mut src);
            row[x] = val;
            last = val;
        }
        if y < 2 {
            for x in 2..size.0 - 2 {
                let prediction_data = PredictionData::get_rows(row, row_top, row_toptop, x, y);
                let val = do_decode_cold(&mut decoder, prediction_data, (x, y), &mut src);
                row[x] = val;
            }
        } else {
            for x in 2..size.0 - 2 {
                prediction_data = prediction_data.update_for_interior_row(
                    row_top,
                    row_toptop,
                    x,
                    last,
                    D::NEEDS_TOP,
                    D::NEEDS_TOPTOP,
                );
                let val = decoder.decode_one(prediction_data, (x, y), size.0, &mut src, histograms);
                row[x] = val;
                last = val;
            }
        }
        for x in size.0 - 2..size.0 {
            prediction_data = PredictionData::get_rows(row, row_top, row_toptop, x, y);
            let val = do_decode_cold(&mut decoder, prediction_data, (x, y), &mut src);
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
            if tests::DISABLE_WP_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
                return decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms);
            }
            #[cfg(test)]
            tests::WP_ROWS_USES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            t.decode_channel(buffers[chan], reader, br, &tree.histograms, scratch);
            Ok(())
        }
        TreeSpecialCase::WpOnly(t) => {
            #[cfg(test)]
            if tests::DISABLE_WP_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
                return decode_modular_channel_impl(buffers, chan, t, reader, br, &tree.histograms);
            }
            #[cfg(test)]
            tests::WP_ROWS_USES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Mutex, PoisonError};

    static PREFIX_TEST_LOCK: Mutex<()> = Mutex::new(());
    /// Test-only switch that sends every channel through the regular reader.
    pub(super) static DISABLE_CURSOR: AtomicBool = AtomicBool::new(false);
    /// Channels decoded through a `CursorSource`.
    pub(super) static CURSOR_USES: AtomicUsize = AtomicUsize::new(0);
    pub(super) static DISABLE_FUSED: AtomicBool = AtomicBool::new(false);
    pub(super) static FUSED_USES: AtomicUsize = AtomicUsize::new(0);
    /// Test-only switch that sends weighted-predictor-only channels through
    /// the per-sample `decode_one` path instead of `decode_row`.
    pub(super) static DISABLE_WP_ROWS: AtomicBool = AtomicBool::new(false);
    /// Channels decoded through `WpOnlyLookupConfig420::decode_channel`.
    pub(super) static WP_ROWS_USES: AtomicUsize = AtomicUsize::new(0);

    thread_local! {
        static DISABLE_PREFIX_LZ77: Cell<bool> = const { Cell::new(false) };
        static PREFIX_LZ77_USES: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn is_prefix_lz77_disabled() -> bool {
        DISABLE_PREFIX_LZ77.with(Cell::get)
    }

    pub(super) fn record_prefix_lz77_use() {
        PREFIX_LZ77_USES.with(|uses| uses.set(uses.get() + 1));
    }

    struct DisablePrefixLz77Guard(bool);

    impl DisablePrefixLz77Guard {
        fn new(disabled: bool) -> Self {
            let prev = DISABLE_PREFIX_LZ77.with(|flag| flag.replace(disabled));
            Self(prev)
        }
    }

    impl Drop for DisablePrefixLz77Guard {
        fn drop(&mut self) {
            DISABLE_PREFIX_LZ77.with(|flag| flag.set(self.0));
        }
    }

    /// Decodes `data` with the switch off and on and compares the frames.
    fn fast_matches_generic(name: &str, data: &[u8], switch: &AtomicBool, uses: &AtomicUsize) {
        use crate::api::decoder::tests::decode;
        let before = uses.load(Ordering::Relaxed);
        let (_, fast) = decode(data, usize::MAX, false, false, None).unwrap();
        assert!(
            uses.load(Ordering::Relaxed) > before,
            "{name}: fast path not used"
        );
        switch.store(true, Ordering::Relaxed);
        let generic = decode(data, usize::MAX, false, false, None);
        switch.store(false, Ordering::Relaxed);
        let (_, generic) = generic.unwrap();
        assert_eq!(fast.len(), generic.len(), "{name}: frame count differs");
        assert_eq!(
            fast[0].len(),
            generic[0].len(),
            "{name}: plane count differs"
        );
        for (plane, (f, g)) in fast[0].iter().zip(&generic[0]).enumerate() {
            assert_eq!(f.size(), g.size(), "{name}: plane {plane} size differs");
            for y in 0..f.size().1 {
                assert_eq!(
                    f.row(y).len(),
                    g.row(y).len(),
                    "{name}: plane {plane} row {y} length differs"
                );
                for (x, (&fv, &gv)) in f.row(y).iter().zip(g.row(y)).enumerate() {
                    assert_eq!(
                        fv.to_bits(),
                        gv.to_bits(),
                        "{name}: plane {plane} row {y} sample {x} differs"
                    );
                }
            }
        }
    }

    fn hex_bytes(text: &str) -> Vec<u8> {
        let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(compact.len() % 2, 0);
        compact
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect()
    }

    #[derive(Default)]
    struct TestBitWriter {
        bytes: Vec<u8>,
        bit_pos: u8,
    }

    impl TestBitWriter {
        fn push_bits(&mut self, value: u64, count: usize) {
            for bit in 0..count {
                if self.bit_pos == 0 {
                    self.bytes.push(0);
                }
                if ((value >> bit) & 1) != 0 {
                    *self.bytes.last_mut().unwrap() |= 1u8 << self.bit_pos;
                }
                self.bit_pos = (self.bit_pos + 1) & 7;
            }
        }

        fn push_huff_byte(&mut self, value: u8) {
            self.push_bits(u64::from(value.reverse_bits()), 8);
        }

        fn finish(self) -> Vec<u8> {
            self.bytes
        }
    }

    /// Six literals, then a fourteen-sample distance-one copy beginning at
    /// row 0, x 6 of an 8x2 channel. Ten copied samples remain in the first
    /// channel and four continue into the second channel; twelve literals
    /// finish the second channel.
    fn row_and_channel_boundary_bitstream() -> Vec<u8> {
        let mut bits = TestBitWriter::default();
        for value in [2, 4, 6, 8, 10, 12] {
            bits.push_huff_byte(value);
        }
        bits.push_huff_byte(251); // LZ77 length token 11: 11 + min_length(3) = 14 samples.
        bits.push_huff_byte(0); // Distance symbol 0: copy the previous residual.
        for value in [20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42] {
            bits.push_huff_byte(value);
        }
        bits.finish()
    }

    struct SyntheticOutcome {
        planes: Vec<Vec<Vec<i32>>>,
        total_bits_read: usize,
        final_state: String,
    }

    fn decode_prefix_lz77_synthetic(
        histograms: &crate::entropy_coding::decode::Histograms,
        data: &[u8],
        width: usize,
        height: usize,
        channels: usize,
        use_fast: bool,
    ) -> SyntheticOutcome {
        use crate::bit_reader::BitReader;
        use crate::entropy_coding::decode::SymbolReader;
        use crate::frame::modular::ModularChannel;
        use crate::frame::modular::decode::specialized_trees::SingleGradientOnly;
        use crate::headers::bit_depth::BitDepth;

        let mut br = BitReader::new(data);
        let mut reader = SymbolReader::new(histograms, &mut br, None).unwrap();
        let bit_depth = BitDepth::integer_samples(8);
        let mut images = Vec::new();
        for _ in 0..channels {
            images.push(ModularChannel::new((width, height), bit_depth).unwrap());
        }

        for channel in &mut images {
            if use_fast {
                assert!(
                    super::try_decode_single_gradient_prefix_lz77(
                        channel,
                        0,
                        &mut reader,
                        &mut br,
                        histograms,
                    ),
                    "expected prefix LZ77 fast path to run"
                );
            } else {
                let mut buffers = [channel];
                super::decode_modular_channel_impl(
                    &mut buffers,
                    0,
                    SingleGradientOnly::for_test(0),
                    &mut reader,
                    &mut br,
                    histograms,
                )
                .unwrap();
            }
        }

        let final_state = match reader.check_final_state(histograms, &mut br) {
            Ok(()) => "ok".to_owned(),
            Err(err) => format!("{:?}", err.error()),
        };
        let planes = images
            .iter()
            .map(|image| {
                let (width, height) = image.data.size();
                (0..height)
                    .map(|y| image.data.row(y)[..width].to_vec())
                    .collect()
            })
            .collect();
        SyntheticOutcome {
            planes,
            total_bits_read: br.total_bits_read(),
            final_state,
        }
    }

    fn assert_synthetic_outcomes_equal(
        context: &str,
        fast: &SyntheticOutcome,
        generic: &SyntheticOutcome,
    ) {
        assert_eq!(fast.planes, generic.planes, "{context}: samples differ");
        assert_eq!(
            fast.total_bits_read, generic.total_bits_read,
            "{context}: bit positions differ"
        );
        assert_eq!(
            fast.final_state, generic.final_state,
            "{context}: final reader states differ"
        );
    }

    #[test]
    fn prefix_lz77_copy_state_crosses_row_and_channel_boundaries() {
        let histograms = crate::entropy_coding::decode::Histograms::lz77_byte_histogram();
        let data = row_and_channel_boundary_bitstream();
        let fast = decode_prefix_lz77_synthetic(&histograms, &data, 8, 2, 2, true);
        let generic = decode_prefix_lz77_synthetic(&histograms, &data, 8, 2, 2, false);
        assert_synthetic_outcomes_equal("row/channel boundary", &fast, &generic);
        assert_eq!(fast.final_state, "ok");
        assert_eq!(fast.total_bits_read, 20 * 8);
    }

    #[test]
    fn prefix_lz77_truncated_input_matches_reader_path() {
        let histograms = crate::entropy_coding::decode::Histograms::lz77_byte_histogram();
        let data = row_and_channel_boundary_bitstream();
        for len in 0..data.len() {
            let truncated = &data[..len];
            let fast = decode_prefix_lz77_synthetic(&histograms, truncated, 8, 2, 2, true);
            let generic = decode_prefix_lz77_synthetic(&histograms, truncated, 8, 2, 2, false);
            assert_synthetic_outcomes_equal(&format!("truncated to {len}"), &fast, &generic);
        }
    }

    fn assert_error_flag_case(
        name: &str,
        histograms: &crate::entropy_coding::decode::Histograms,
        data: &[u8],
        expected_error: &str,
    ) {
        let fast = decode_prefix_lz77_synthetic(histograms, data, 8, 1, 1, true);
        let generic = decode_prefix_lz77_synthetic(histograms, data, 8, 1, 1, false);
        assert_synthetic_outcomes_equal(name, &fast, &generic);
        assert!(
            fast.final_state.contains(expected_error),
            "{name}: expected {expected_error}, got {}",
            fast.final_state
        );
    }

    #[test]
    fn prefix_lz77_deferred_error_flags_match_reader_path() {
        use crate::entropy_coding::decode::Histograms;
        use crate::entropy_coding::hybrid_uint::HybridUint;

        let histograms = Histograms::lz77_byte_histogram();
        let mut bits = TestBitWriter::default();
        bits.push_huff_byte(240); // Copy command before the first decoded symbol.
        for _ in 0..7 {
            bits.push_huff_byte(2);
        }
        assert_error_flag_case(
            "unexpected LZ77 repeat",
            &histograms,
            &bits.finish(),
            "UnexpectedLz77Repeat",
        );

        let histograms = Histograms::lz77_byte_histogram_with_configs(
            240,
            3,
            HybridUint::new(0, 0, 0),
            HybridUint::new(8, 0, 0),
        );
        let mut bits = TestBitWriter::default();
        bits.push_huff_byte(100); // Literal hybrid uint requests 99 raw extra bits (99 & 31 = 3).
        bits.push_bits(0x7, 3);
        for _ in 0..7 {
            bits.push_huff_byte(0);
        }
        assert_error_flag_case(
            "integer too large",
            &histograms,
            &bits.finish(),
            "IntegerTooLarge(32)",
        );

        let histograms = Histograms::lz77_byte_histogram_with_configs(
            128,
            3,
            HybridUint::new(8, 0, 0),
            HybridUint::new(0, 0, 0),
        );
        let mut bits = TestBitWriter::default();
        bits.push_huff_byte(0);
        bits.push_huff_byte(160); // Length token 32 requests exactly 31 extra bits.
        bits.push_bits(0x7fff_ffff, 31); // count = u32::MAX; min_length addition overflows.
        for _ in 0..6 {
            bits.push_huff_byte(0);
        }
        assert_error_flag_case(
            "copy length overflow",
            &histograms,
            &bits.finish(),
            "ArithmeticOverflow",
        );
    }

    fn decode_sequential_f32(data: &[u8]) -> Vec<Vec<crate::image::Image<f32>>> {
        use crate::api::{
            JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer, JxlPixelFormat,
            ProcessingResult, states,
        };
        use crate::image::{Image, Rect};

        let mut options = JxlDecoderOptions::default().with_parallel(false);
        options.limits.max_memory_bytes = None;
        let mut input = data;
        let ProcessingResult::Complete {
            result: mut decoder,
        } = JxlDecoder::<states::Initialized>::new(options)
            .process(&mut input)
            .unwrap()
        else {
            panic!("unexpected NeedsMoreInput while reading image info");
        };
        let (width, height) = decoder.basic_info().size;
        let default_format = decoder.current_pixel_format();
        let format = JxlPixelFormat {
            color_type: default_format.color_type,
            color_data_format: Some(JxlDataFormat::f32()),
            extra_channel_format: default_format
                .extra_channel_format
                .iter()
                .map(|_| Some(JxlDataFormat::f32()))
                .collect(),
        };
        let num_channels = format.color_type.samples_per_pixel();
        let num_extra = format.extra_channel_format.len();
        decoder.set_pixel_format(format);

        let mut frames = Vec::new();
        loop {
            let ProcessingResult::Complete { result: decoder_fi } =
                decoder.process(&mut input).unwrap()
            else {
                panic!("unexpected NeedsMoreInput while reading frame info");
            };
            let mut planes =
                vec![Image::new_with_value((width * num_channels, height), f32::NAN).unwrap()];
            for _ in 0..num_extra {
                planes.push(Image::new_with_value((width, height), f32::NAN).unwrap());
            }
            let mut output_bufs: Vec<JxlOutputBuffer<'_>> = planes
                .iter_mut()
                .map(|img| {
                    let rect = Rect {
                        size: img.size(),
                        origin: (0, 0),
                    };
                    JxlOutputBuffer::from_image_rect_mut(img.get_rect_mut(rect).into_raw())
                })
                .collect();
            let ProcessingResult::Complete { result: next } =
                decoder_fi.process(&mut input, &mut output_bufs).unwrap()
            else {
                panic!("unexpected NeedsMoreInput while decoding frame");
            };
            for plane in &planes {
                for y in 0..plane.size().1 {
                    for (x, &v) in plane.row(y).iter().enumerate() {
                        assert!(!v.is_nan(), "NaN at ({x}, {y})");
                    }
                }
            }
            frames.push(planes);
            if !next.has_more_frames() {
                break;
            }
            decoder = next;
        }
        frames
    }

    /// jixel `Speed::Fast` + `DecodingSpeed::Fastest` lossless (128x64
    /// RGB8): prefix codes, non-RLE LZ77, and one Gradient leaf per channel.
    /// The dedicated row loop must match the generic LZ77 reader exactly.
    #[test]
    fn prefix_lz77_single_gradient_matches_reader_path() {
        let data = hex_bytes(include_str!(
            "../../../../tests/testdata/prefix_lz77_fastds0.jxl.hex"
        ));
        let (fast, fast_uses) = {
            let _guard = DisablePrefixLz77Guard::new(false);
            PREFIX_LZ77_USES.with(|uses| uses.set(0));
            let decoded = decode_sequential_f32(&data);
            (decoded, PREFIX_LZ77_USES.with(Cell::get))
        };
        assert!(
            fast_uses > 0,
            "prefix_lz77_fastds0: fast path was not exercised"
        );
        let (generic, generic_uses) = {
            let _guard = DisablePrefixLz77Guard::new(true);
            PREFIX_LZ77_USES.with(|uses| uses.set(0));
            let decoded = decode_sequential_f32(&data);
            (decoded, PREFIX_LZ77_USES.with(Cell::get))
        };
        assert_eq!(
            generic_uses, 0,
            "prefix_lz77_fastds0: fast path ran while disabled"
        );
        assert_eq!(
            fast.len(),
            generic.len(),
            "prefix_lz77_fastds0: frame count differs"
        );
        for (frame_idx, (fast_planes, generic_planes)) in fast.iter().zip(&generic).enumerate() {
            assert_eq!(
                fast_planes.len(),
                generic_planes.len(),
                "prefix_lz77_fastds0: frame {frame_idx} plane count differs"
            );
            for (plane, (f, g)) in fast_planes.iter().zip(generic_planes).enumerate() {
                assert_eq!(
                    f.size(),
                    g.size(),
                    "prefix_lz77_fastds0: frame {frame_idx} plane {plane} size differs"
                );
                for y in 0..f.size().1 {
                    assert_eq!(
                        f.row(y).len(),
                        g.row(y).len(),
                        "prefix_lz77_fastds0: frame {frame_idx} plane {plane} row {y} length differs"
                    );
                    for (x, (&fv, &gv)) in f.row(y).iter().zip(g.row(y)).enumerate() {
                        assert_eq!(
                            fv.to_bits(),
                            gv.to_bits(),
                            "prefix_lz77_fastds0: frame {frame_idx} plane {plane} row {y} sample {x} differs"
                        );
                    }
                }
            }
        }
    }

    /// libjxl v0.12 files whose VarDCT DC uses the weighted-predictor-only
    /// tree: JPEG transcodes with 4/2/0 configs (photo crops, q40: 768x512
    /// 4:2:0 and 512x384 4:4:4) and `cjxl -d 3 -e 7` with other configs
    /// (512x384). `decode_row` must match the per-sample path.
    #[test]
    fn wp_rows_match_per_sample_path() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/testdata/wp-rows");
        for name in ["jpeg420.jxl", "jpeg444.jxl", "d3e7.jxl"] {
            let data = std::fs::read(dir.join(name)).unwrap();
            fast_matches_generic(name, &data, &DISABLE_WP_ROWS, &WP_ROWS_USES);
        }
    }

    #[test]
    fn fused_prefix_matches_plain_cursor() {
        let _lock = PREFIX_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/testdata/plain-cursor");
        for name in ["gradient_rgb8.jxl", "gradient_gray16.jxl"] {
            let data = std::fs::read(dir.join(name)).unwrap();
            fast_matches_generic(name, &data, &DISABLE_FUSED, &FUSED_USES);
        }
    }

    /// jxl-encoder single-leaf lossless files (prefix codes, no LZ77):
    /// Gradient leaves (`--fast-decode`, 200x96 RGB8 and 272x96 16-bit
    /// gray, two groups across) and a Zero leaf (`-P 0`, 104x36). Each section's
    /// last samples go through the regular reader. Output must match the
    /// regular reader's exactly.
    #[test]
    fn plain_cursor_matches_reader_path() {
        use crate::api::decoder::tests::decode;
        let _lock = PREFIX_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/testdata/plain-cursor");
        for name in ["gradient_rgb8.jxl", "gradient_gray16.jxl", "zero_rgb8.jxl"] {
            let data = std::fs::read(dir.join(name)).unwrap();
            let before = CURSOR_USES.load(Ordering::Relaxed);
            DISABLE_FUSED.store(true, Ordering::Relaxed);
            let fast = decode(&data, usize::MAX, false, false, None);
            DISABLE_FUSED.store(false, Ordering::Relaxed);
            let (_, fast) = fast.unwrap();
            assert!(
                CURSOR_USES.load(Ordering::Relaxed) > before,
                "{name}: cursor not used"
            );
            DISABLE_CURSOR.store(true, Ordering::Relaxed);
            let generic = decode(&data, usize::MAX, false, false, None);
            DISABLE_CURSOR.store(false, Ordering::Relaxed);
            let (_, generic) = generic.unwrap();
            assert_eq!(fast.len(), generic.len());
            for (f, g) in fast[0].iter().zip(&generic[0]) {
                assert_eq!(f.size(), g.size());
                for y in 0..f.size().1 {
                    assert!(f.row(y) == g.row(y), "{name}: row {y} differs");
                }
            }
        }
    }
}
