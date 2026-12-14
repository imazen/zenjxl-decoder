// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};
use jxl_macros::UnconditionalCoder;
use whereat::at;

use crate::bit_reader::{BitReader, FastBits};
use crate::entropy_coding::ans::*;
use crate::entropy_coding::context_map::*;
use crate::entropy_coding::fused_prefix::{FusedPrefixLut, FusedRleLut, RlePrefixToken};
use crate::entropy_coding::huffman::*;
use crate::entropy_coding::hybrid_uint::*;
use crate::error::{Error, Result};
use crate::headers::encodings::*;
use crate::util::MemoryTracker;
use crate::util::tracing_wrappers::*;

pub fn decode_varint16(br: &mut BitReader) -> Result<u16> {
    if br.read(1)? != 0 {
        let nbits = br.read(4)? as usize;
        if nbits == 0 {
            Ok(1)
        } else {
            Ok((1 << nbits) + br.read(nbits)? as u16)
        }
    } else {
        Ok(0)
    }
}

#[inline(always)]
pub fn unpack_signed(unsigned: u32) -> i32 {
    ((unsigned >> 1) ^ ((!unsigned) & 1).wrapping_sub(1)) as i32
}

#[derive(UnconditionalCoder, Debug)]
struct Lz77Params {
    pub enabled: bool,
    #[condition(enabled)]
    #[coder(u2S(224, 512, 4096, Bits(15) + 8))]
    pub min_symbol: Option<u32>,
    #[condition(enabled)]
    #[coder(u2S(3, 4, Bits(2) + 5, Bits(8) + 9))]
    pub min_length: Option<u32>,
}

#[derive(Debug)]
enum Codes {
    Huffman(HuffmanCodes),
    Ans(AnsCodes),
}

impl Codes {
    fn single_symbol(&self, ctx: usize) -> Option<u32> {
        match self {
            Self::Huffman(hc) => hc.single_symbol(ctx),
            Self::Ans(ans) => ans.single_symbol(ctx),
        }
    }
}

#[derive(Debug)]
pub struct Histograms {
    lz77_params: Lz77Params,
    lz77_length_uint: Option<HybridUint>,
    context_map: Vec<u8>,
    /// Cluster index used for LZ77 distance reads.
    ///
    /// Captured at `Histograms::decode` time as the original last entry of
    /// `context_map` (per libjxl `code->lz77.nonserialized_distance_context`,
    /// dec_ans.cc:362). Stored separately because `resize()` may append
    /// padding entries to `context_map` (see frame/decode.rs:789), which would
    /// otherwise shift the "last" entry to a zero pad and corrupt LZ77
    /// distance ANS reads. Set to 0 when LZ77 is disabled.
    lz_dist_cluster: u8,
    // TODO(veluca): figure out why this is unused.
    #[allow(dead_code)]
    log_alpha_size: usize,
    uint_configs: Vec<HybridUint>,
    codes: Codes,
}

/// Prefix-code tables and hybrid-uint configs for LZ77 literal decoding:
/// literals through `table`/`uint`, copy lengths through `len_uint`, and copy
/// distances through `dist_table`/`dist_uint`. The caller is responsible for
/// checking that the symbol reader is in the non-RLE LZ77 state.
pub(crate) struct PrefixLz77Parts<'a> {
    pub(crate) table: &'a Table,
    pub(crate) dist_table: &'a Table,
    pub(crate) uint: HybridUint,
    pub(crate) len_uint: HybridUint,
    pub(crate) dist_uint: HybridUint,
}

#[derive(Debug)]
pub struct Lz77State {
    min_symbol: u32,
    min_length: u32,
    dist_multiplier: u32,
    window: Vec<u32>,
    num_to_copy: u32,
    copy_pos: u32,
    num_decoded: u32,
}

impl Lz77State {
    pub(crate) const LOG_WINDOW_SIZE: u32 = 20;
    pub(crate) const WINDOW_SIZE: usize = 1 << Self::LOG_WINDOW_SIZE;
    pub(crate) const WINDOW_MASK: u32 = (1 << Self::LOG_WINDOW_SIZE) - 1;

    #[rustfmt::skip]
    const SPECIAL_DISTANCES: [(i8, u8); 120] = [
        ( 0, 1), ( 1, 0), ( 1, 1), (-1, 1), ( 0, 2), ( 2, 0), ( 1, 2), (-1, 2), ( 2, 1), (-2, 1),
        ( 2, 2), (-2, 2), ( 0, 3), ( 3, 0), ( 1, 3), (-1, 3), ( 3, 1), (-3, 1), ( 2, 3), (-2, 3),
        ( 3, 2), (-3, 2), ( 0, 4), ( 4, 0), ( 1, 4), (-1, 4), ( 4, 1), (-4, 1), ( 3, 3), (-3, 3),
        ( 2, 4), (-2, 4), ( 4, 2), (-4, 2), ( 0, 5), ( 3, 4), (-3, 4), ( 4, 3), (-4, 3), ( 5, 0),
        ( 1, 5), (-1, 5), ( 5, 1), (-5, 1), ( 2, 5), (-2, 5), ( 5, 2), (-5, 2), ( 4, 4), (-4, 4),
        ( 3, 5), (-3, 5), ( 5, 3), (-5, 3), ( 0, 6), ( 6, 0), ( 1, 6), (-1, 6), ( 6, 1), (-6, 1),
        ( 2, 6), (-2, 6), ( 6, 2), (-6, 2), ( 4, 5), (-4, 5), ( 5, 4), (-5, 4), ( 3, 6), (-3, 6),
        ( 6, 3), (-6, 3), ( 0, 7), ( 7, 0), ( 1, 7), (-1, 7), ( 5, 5), (-5, 5), ( 7, 1), (-7, 1),
        ( 4, 6), (-4, 6), ( 6, 4), (-6, 4), ( 2, 7), (-2, 7), ( 7, 2), (-7, 2), ( 3, 7), (-3, 7),
        ( 7, 3), (-7, 3), ( 5, 6), (-5, 6), ( 6, 5), (-6, 5), ( 8, 0), ( 4, 7), (-4, 7), ( 7, 4),
        (-7, 4), ( 8, 1), ( 8, 2), ( 6, 6), (-6, 6), ( 8, 3), ( 5, 7), (-5, 7), ( 7, 5), (-7, 5),
        ( 8, 4), ( 6, 7), (-6, 7), ( 7, 6), (-7, 6), ( 8, 5), ( 7, 7), (-7, 7), ( 8, 6), ( 8, 7),
    ];

    #[inline(always)]
    pub(crate) fn apply_copy(&mut self, distance_sym: u32, num_to_copy: u32) {
        let distance_sub_1 = if self.dist_multiplier == 0 {
            distance_sym
        } else if let Some(distance) = distance_sym.checked_sub(120) {
            distance
        } else {
            let (offset, dist) = Lz77State::SPECIAL_DISTANCES[distance_sym as usize];
            // The multiply can overflow on its own for a large distance
            // multiplier; check it like the add. Upstream jxl-rs 838d865.
            let dist = self
                .dist_multiplier
                .checked_mul(dist as u32)
                .and_then(|d| d.checked_add_signed(offset as i32 - 1));
            dist.unwrap_or(0)
        };

        let distance = (((1 << 20) - 1).min(distance_sub_1) + 1).min(self.num_decoded);
        self.copy_pos = self.num_decoded - distance;
        self.num_to_copy = num_to_copy;
    }

    #[inline(always)]
    pub(crate) fn push_decoded_symbol(&mut self, token: u32) {
        let offset = (self.num_decoded & Self::WINDOW_MASK) as usize;
        self.window[offset] = token;
        self.num_decoded += 1;
    }

    #[inline(always)]
    pub(crate) fn pull_symbol(&mut self) -> Option<u32> {
        if let Some(next_num_to_copy) = self.num_to_copy.checked_sub(1) {
            let sym = self.window[(self.copy_pos & Self::WINDOW_MASK) as usize];
            self.copy_pos += 1;
            self.num_to_copy = next_num_to_copy;
            Some(sym)
        } else {
            None
        }
    }

    #[inline(always)]
    pub(crate) fn min_symbol(&self) -> u32 {
        self.min_symbol
    }

    #[inline(always)]
    pub(crate) fn min_length(&self) -> u32 {
        self.min_length
    }

    #[inline(always)]
    pub(crate) fn num_to_copy(&self) -> u32 {
        self.num_to_copy
    }

    #[inline(always)]
    pub(crate) fn num_decoded(&self) -> u32 {
        self.num_decoded
    }

    #[inline(always)]
    pub(crate) fn copy_pos(&self) -> u32 {
        self.copy_pos
    }

    #[inline(always)]
    pub(crate) fn set_copy_progress(&mut self, copy_pos: u32, num_to_copy: u32, num_decoded: u32) {
        self.copy_pos = copy_pos;
        self.num_to_copy = num_to_copy;
        self.num_decoded = num_decoded;
    }

    #[inline(always)]
    pub(crate) fn window_mut(&mut self) -> &mut [u32] {
        &mut self.window
    }
}

#[derive(Debug)]
struct RleState {
    min_symbol: u32,
    min_length: u32,
    last_sym: Option<u32>,
    repeat_count: u32,
}

impl RleState {
    #[inline]
    fn push_token(
        &mut self,
        token: u32,
        histograms: &Histograms,
        br: &mut BitReader,
        cluster: usize,
        nbits_acc: &mut u32,
    ) {
        if let Some(token) = token.checked_sub(self.min_symbol) {
            let lz_length_conf = histograms.lz77_length_uint.as_ref().unwrap();
            let count = lz_length_conf.read(token, br, nbits_acc);
            // If this calculation overflows, the bitstream is invalid (it would be rejected
            // on the LZ77 path), but we don't report an error.
            self.repeat_count = count.wrapping_add(self.min_length);
        } else {
            let sym = histograms.uint_config(cluster).read(token, br, nbits_acc);
            self.last_sym = Some(sym);
            self.repeat_count = 1;
        }
    }

    #[inline]
    fn pull_symbol(&mut self) -> Option<u32> {
        if self.repeat_count > 0 {
            self.repeat_count -= 1;
            self.last_sym
        } else {
            None
        }
    }
}

#[derive(Debug)]
enum SymbolReaderState {
    None,
    Lz77(Lz77State),
    Rle(RleState),
}

#[derive(Debug, Clone, Default)]
struct ErrorState {
    lz77_repeat: bool,
    arithmetic_overflow: bool,
    /// OR-accumulator for raw nbits from HybridUint reads. If any read produces
    /// nbits >= 32 (invalid bitstream), bit 5+ will be set. Check via `>= 32`.
    nbits_acc: u32,
}

impl ErrorState {
    fn new() -> Self {
        Self::default()
    }

    fn check_for_error(&self) -> Result<()> {
        if self.lz77_repeat {
            Err(at!(Error::UnexpectedLz77Repeat))
        } else if self.arithmetic_overflow {
            Err(at!(Error::ArithmeticOverflow))
        } else if self.nbits_acc >= 32 {
            Err(at!(Error::IntegerTooLarge(32)))
        } else {
            Ok(())
        }
    }
}

#[derive(Debug)]
pub struct SymbolReader {
    state: SymbolReaderState,
    ans_reader: AnsReader,
    errors: ErrorState,
}

impl SymbolReader {
    pub fn new(
        histograms: &Histograms,
        br: &mut BitReader,
        image_width: Option<usize>,
    ) -> Result<Self> {
        Self::new_with_scratch(histograms, br, image_width, None)
    }

    pub fn new_with_scratch(
        histograms: &Histograms,
        br: &mut BitReader,
        image_width: Option<usize>,
        lz77_scratch: Option<&mut Vec<u32>>,
    ) -> Result<Self> {
        let ans_reader = if matches!(histograms.codes, Codes::Ans(_)) {
            AnsReader::init(br)?
        } else {
            AnsReader::new_unused()
        };

        let Lz77Params {
            enabled: lz77_enabled,
            min_symbol,
            min_length,
        } = histograms.lz77_params;

        let state = if lz77_enabled {
            let min_symbol = min_symbol.unwrap();
            let min_length = min_length.unwrap();
            let dist_multiplier = image_width.unwrap_or(0) as u32;

            let lz_dist_cluster = histograms.lz_dist_cluster as usize;
            let lz_conf = histograms.uint_config(lz_dist_cluster);
            let is_rle = histograms.codes.single_symbol(lz_dist_cluster) == Some(1)
                && lz_conf.is_split_exponent_zero();

            if is_rle {
                SymbolReaderState::Rle(RleState {
                    min_symbol,
                    min_length,
                    last_sym: None,
                    repeat_count: 0,
                })
            } else {
                let mut window = match lz77_scratch {
                    Some(buf) => core::mem::take(buf),
                    None => Vec::new(),
                };
                if window.len() < Lz77State::WINDOW_SIZE {
                    let needed = Lz77State::WINDOW_SIZE - window.len();
                    window
                        .try_reserve_exact(needed)
                        .map_err(|e| at!(Error::from(e)))?;
                    window.resize(Lz77State::WINDOW_SIZE, 0);
                }
                SymbolReaderState::Lz77(Lz77State {
                    min_symbol,
                    min_length,
                    dist_multiplier,
                    window,
                    num_to_copy: 0,
                    copy_pos: 0,
                    num_decoded: 0,
                })
            }
        } else {
            SymbolReaderState::None
        };

        Ok(Self {
            state,
            ans_reader,
            errors: ErrorState::new(),
        })
    }

    /// Returns the reusable LZ77 window buffer (if allocated) back to `dst`
    /// so subsequent groups avoid 4 MiB allocation/deallocation churn.
    pub fn reclaim_lz77_scratch(&mut self, dst: &mut Vec<u32>) {
        if let SymbolReaderState::Lz77(lz) = &mut self.state {
            let win = core::mem::take(&mut lz.window);
            if win.capacity() > dst.capacity() {
                *dst = win;
            }
        }
    }

    /// Access parts needed by the specialized single-gradient LZ77 loops.
    #[inline(always)]
    pub(crate) fn as_lz77_parts(
        &mut self,
    ) -> Option<(&mut Lz77State, u32, &mut bool, &mut bool, &mut u32)> {
        let SymbolReaderState::Lz77(lz) = &mut self.state else {
            return None;
        };
        Some((
            lz,
            self.ans_reader.state(),
            &mut self.errors.lz77_repeat,
            &mut self.errors.arithmetic_overflow,
            &mut self.errors.nbits_acc,
        ))
    }

    #[inline(always)]
    pub(crate) fn set_ans_state(&mut self, state: u32) {
        self.ans_reader.set_state(state);
    }
}

/// Register-resident entropy state for hot loops over streams without
/// LZ77: the bit cursor, the ANS state and the extra-bits error accumulator,
/// held as plain values so the compiler can keep them in registers instead
/// of loading and storing the `SymbolReader`/`BitReader` fields per symbol.
/// Obtain with [`SymbolReader::plain_cursor`], read with
/// [`Histograms::read_unsigned_plain`], and return with
/// [`SymbolReader::finish_plain_cursor`] before any other use of the reader.
#[derive(Clone, Copy)]
pub struct PlainCursor<'a> {
    pub(crate) fb: FastBits<'a>,
    pub(crate) ans: u32,
    pub(crate) nbits_acc: u32,
}

impl PlainCursor<'_> {
    #[inline(always)]
    pub(crate) fn read_fused_signed(&mut self, lut: &FusedPrefixLut) -> Option<i32> {
        lut.read(&mut self.fb)
    }
}

impl SymbolReader {
    /// A [`PlainCursor`] for this reader, or `None` with LZ77/RLE state.
    #[inline(always)]
    pub fn plain_cursor<'a>(&self, br: &BitReader<'a>) -> Option<PlainCursor<'a>> {
        self.is_plain().then(|| PlainCursor {
            fb: br.take_fast(),
            ans: self.ans_reader.state(),
            nbits_acc: 0,
        })
    }

    /// Writes a [`PlainCursor`]'s state back to this reader and `br`.
    #[inline(always)]
    pub fn finish_plain_cursor<'a>(&mut self, cursor: PlainCursor<'a>, br: &mut BitReader<'a>) {
        br.put_fast(cursor.fb);
        self.ans_reader.set_state(cursor.ans);
        self.errors.nbits_acc |= cursor.nbits_acc;
    }
}

/// Register-resident entropy state for hot loops over prefix-coded streams
/// whose LZ77 only repeats the previous symbol (the RLE shape libjxl's
/// effort-1 lossless encoder writes). Same use as [`PlainCursor`]: obtain
/// with [`SymbolReader::rle_cursor`], read with [`RleCode::read_span`], and
/// return with [`SymbolReader::finish_rle_cursor`].
#[derive(Clone, Copy)]
pub struct RleCursor<'a> {
    fb: FastBits<'a>,
    nbits_acc: u32,
    min_symbol: u32,
    min_length: u32,
    last_sym: Option<u32>,
    repeat_count: u32,
    lz77_repeat: bool,
}

impl SymbolReader {
    /// An [`RleCursor`] for this reader, or `None` unless it is in RLE state
    /// with prefix codes.
    #[inline(always)]
    pub fn rle_cursor<'a>(
        &self,
        histograms: &Histograms,
        br: &BitReader<'a>,
    ) -> Option<RleCursor<'a>> {
        let SymbolReaderState::Rle(rle) = &self.state else {
            return None;
        };
        if !matches!(histograms.codes, Codes::Huffman(_)) {
            return None;
        }
        Some(RleCursor {
            fb: br.take_fast(),
            nbits_acc: 0,
            min_symbol: rle.min_symbol,
            min_length: rle.min_length,
            last_sym: rle.last_sym,
            repeat_count: rle.repeat_count,
            lz77_repeat: false,
        })
    }

    /// Writes an [`RleCursor`]'s state back to this reader and `br`.
    #[inline(always)]
    pub fn finish_rle_cursor<'a>(&mut self, cursor: RleCursor<'a>, br: &mut BitReader<'a>) {
        br.put_fast(cursor.fb);
        let SymbolReaderState::Rle(rle) = &mut self.state else {
            unreachable!("RleCursor taken from a reader in RLE state");
        };
        rle.last_sym = cursor.last_sym;
        rle.repeat_count = cursor.repeat_count;
        self.errors.nbits_acc |= cursor.nbits_acc;
        self.errors.lz77_repeat |= cursor.lz77_repeat;
    }
}

/// The prefix code and hybrid-uint configs of one cluster of an RLE stream,
/// resolved once per channel ([`Histograms::rle_code`]).
pub struct RleCode<'h> {
    table: &'h Table,
    uint: &'h HybridUint,
    len_uint: &'h HybridUint,
}

impl RleCode<'_> {
    pub(crate) fn build_fused(
        &self,
        cursor: &RleCursor<'_>,
        tracker: &crate::util::MemoryTracker,
    ) -> Option<FusedRleLut> {
        FusedRleLut::build(
            self.table,
            self.uint,
            self.len_uint,
            cursor.min_symbol,
            tracker,
        )
    }

    /// Reads one literal or up to `limit` copies of the prior symbol.
    /// A short bit window leaves the cursor untouched for the regular reader.
    #[inline(always)]
    pub(crate) fn read_span(
        &self,
        c: &mut RleCursor<'_>,
        limit: usize,
        fused: Option<&FusedRleLut>,
    ) -> Option<(u32, usize)> {
        debug_assert_ne!(limit, 0);
        if c.repeat_count == 0 || c.last_sym.is_none() {
            let resolved = fused.and_then(|lut| lut.read(&mut c.fb));
            let token = match resolved {
                Some(token) => token,
                None => {
                    // A prefix code (<= 15 bits) plus up to 31 hybrid-uint extra bits.
                    if !c.fb.ensure(47) {
                        return None;
                    }
                    let token = self.table.read_fast(&mut c.fb);
                    if let Some(token) = token.checked_sub(c.min_symbol) {
                        RlePrefixToken::Repeat(self.len_uint.read_fast(
                            token,
                            &mut c.fb,
                            &mut c.nbits_acc,
                        ))
                    } else {
                        RlePrefixToken::Literal(self.uint.read_fast(
                            token,
                            &mut c.fb,
                            &mut c.nbits_acc,
                        ))
                    }
                }
            };
            match token {
                RlePrefixToken::Repeat(count) => c.repeat_count = count.wrapping_add(c.min_length),
                RlePrefixToken::Literal(value) => {
                    c.last_sym = Some(value);
                    c.repeat_count = 0;
                    return Some((value, 1));
                }
            }
        }
        if c.repeat_count > 0 {
            if let Some(sym) = c.last_sym {
                let span = (c.repeat_count as usize).min(limit);
                c.repeat_count -= span as u32;
                return Some((sym, span));
            }
            // An invalid run has no symbol and still consumes one repeat.
            c.repeat_count -= 1;
        }
        c.lz77_repeat = true;
        Some((0, 1))
    }
}

impl SymbolReader {
    /// True when no LZ77/RLE state exists, so a symbol can be read straight
    /// from the code (e.g. through a [`PlainCursor`]).
    pub fn is_plain(&self) -> bool {
        matches!(self.state, SymbolReaderState::None)
    }

    #[inline(always)]
    pub fn read_unsigned_inline(
        &mut self,
        histograms: &Histograms,
        br: &mut BitReader,
        context: usize,
    ) -> u32 {
        let cluster = histograms.map_context_to_cluster(context);
        self.read_unsigned_clustered_inline(histograms, br, cluster)
    }

    #[inline(never)]
    pub fn read_unsigned(
        &mut self,
        histograms: &Histograms,
        br: &mut BitReader,
        context: usize,
    ) -> u32 {
        self.read_unsigned_inline(histograms, br, context)
    }

    #[inline(always)]
    pub fn read_signed_inline(
        &mut self,
        histograms: &Histograms,
        br: &mut BitReader,
        context: usize,
    ) -> i32 {
        let unsigned = self.read_unsigned_inline(histograms, br, context);
        unpack_signed(unsigned)
    }

    #[inline(never)]
    pub fn read_signed(
        &mut self,
        histograms: &Histograms,
        br: &mut BitReader,
        context: usize,
    ) -> i32 {
        self.read_signed_inline(histograms, br, context)
    }

    #[inline(always)]
    pub fn read_unsigned_clustered_inline(
        &mut self,
        histograms: &Histograms,
        br: &mut BitReader,
        cluster: usize,
    ) -> u32 {
        match &mut self.state {
            SymbolReaderState::None => {
                let token = match &histograms.codes {
                    Codes::Huffman(hc) => hc.read(br, cluster),
                    Codes::Ans(ans) => self.ans_reader.read(ans, br, cluster),
                };
                histograms
                    .uint_config(cluster)
                    .read(token, br, &mut self.errors.nbits_acc)
            }

            SymbolReaderState::Lz77(lz77_state) => {
                if let Some(sym) = lz77_state.pull_symbol() {
                    lz77_state.push_decoded_symbol(sym);
                    return sym;
                }
                let token = match &histograms.codes {
                    Codes::Huffman(hc) => hc.read(br, cluster),
                    Codes::Ans(ans) => self.ans_reader.read(ans, br, cluster),
                };
                let Some(lz77_token) = token.checked_sub(lz77_state.min_symbol) else {
                    let sym =
                        histograms
                            .uint_config(cluster)
                            .read(token, br, &mut self.errors.nbits_acc);
                    lz77_state.push_decoded_symbol(sym);
                    return sym;
                };
                if lz77_state.num_decoded == 0 {
                    self.errors.lz77_repeat = true;
                    return 0;
                }

                let num_to_copy = histograms.lz77_length_uint.as_ref().unwrap().read(
                    lz77_token,
                    br,
                    &mut self.errors.nbits_acc,
                );
                let Some(num_to_copy) = num_to_copy.checked_add(lz77_state.min_length) else {
                    warn!(
                        num_to_copy,
                        lz77_state.min_length, "LZ77 num_to_copy overflow"
                    );
                    self.errors.arithmetic_overflow = true;
                    return 0;
                };

                let lz_dist_cluster = histograms.lz_dist_cluster as usize;
                let distance_sym = match &histograms.codes {
                    Codes::Huffman(hc) => hc.read(br, lz_dist_cluster),
                    Codes::Ans(ans) => self.ans_reader.read(ans, br, lz_dist_cluster),
                };
                let distance_sym = histograms.uint_config(lz_dist_cluster).read(
                    distance_sym,
                    br,
                    &mut self.errors.nbits_acc,
                );
                lz77_state.apply_copy(distance_sym, num_to_copy);

                let sym = lz77_state.pull_symbol().unwrap();
                lz77_state.push_decoded_symbol(sym);
                sym
            }

            SymbolReaderState::Rle(rle_state) => {
                if let Some(sym) = rle_state.pull_symbol() {
                    return sym;
                }

                let token = match &histograms.codes {
                    Codes::Huffman(hc) => hc.read(br, cluster),
                    Codes::Ans(ans) => self.ans_reader.read(ans, br, cluster),
                };
                rle_state.push_token(token, histograms, br, cluster, &mut self.errors.nbits_acc);
                if let Some(sym) = rle_state.pull_symbol() {
                    sym
                } else {
                    self.errors.lz77_repeat = true;
                    0
                }
            }
        }
    }

    #[inline(never)]
    #[allow(dead_code)] // Non-inlined variant for call sites where code size matters
    pub fn read_unsigned_clustered(
        &mut self,
        histograms: &Histograms,
        br: &mut BitReader,
        cluster: usize,
    ) -> u32 {
        self.read_unsigned_clustered_inline(histograms, br, cluster)
    }

    #[inline(always)]
    pub fn read_signed_clustered_inline(
        &mut self,
        histograms: &Histograms,
        br: &mut BitReader,
        cluster: usize,
    ) -> i32 {
        let unsigned = self.read_unsigned_clustered_inline(histograms, br, cluster);
        unpack_signed(unsigned)
    }

    /// Specialized fast path for when all HybridUint configs are 420.
    ///
    /// # Preconditions
    /// - `histograms.can_use_config_420_fast_path()` must be true (no LZ77, all configs are 420)
    /// - This assumes `SymbolReaderState::None` (verified by debug_assert)
    #[inline(always)]
    pub fn read_unsigned_clustered_config_420(
        &mut self,
        histograms: &Histograms,
        br: &mut BitReader,
        cluster: usize,
    ) -> u32 {
        debug_assert!(matches!(self.state, SymbolReaderState::None));
        debug_assert!(histograms.can_use_config_420_fast_path());

        let token = match &histograms.codes {
            Codes::Huffman(hc) => hc.read(br, cluster),
            Codes::Ans(ans) => self.ans_reader.read(ans, br, cluster),
        };
        HybridUint::read_config_420(token, br, &mut self.errors.nbits_acc)
    }

    /// Specialized fast path for signed reads when all configs are 420.
    /// See [`read_unsigned_clustered_config_420`] for preconditions.
    #[inline(always)]
    pub fn read_signed_clustered_config_420(
        &mut self,
        histograms: &Histograms,
        br: &mut BitReader,
        cluster: usize,
    ) -> i32 {
        let unsigned = self.read_unsigned_clustered_config_420(histograms, br, cluster);
        unpack_signed(unsigned)
    }

    pub fn check_final_state(self, histograms: &Histograms, br: &mut BitReader) -> Result<()> {
        self.errors.check_for_error()?;
        br.check_for_error()?;
        match &histograms.codes {
            Codes::Huffman(_) => Ok(()),
            Codes::Ans(_) => self.ans_reader.check_final_state(),
        }
    }

    /// Surfaces any deferred reader error (`UnexpectedLz77Repeat`,
    /// `ArithmeticOverflow`, hybrid-uint `nbits` overflow) mid-stream.
    /// Upstream jxl-rs 7f539c8: the incremental ICC reader must see these
    /// before it consumes a corrupt symbol.
    pub fn check_for_error(&self) -> Result<()> {
        self.errors.check_for_error()
    }

    pub fn checkpoint<const N: usize>(&self) -> Checkpoint<N> {
        let state = match &self.state {
            SymbolReaderState::None => StateCheckpoint::None,
            SymbolReaderState::Lz77(lz77_state) => {
                let mut window = [0u32; N];
                let start = (lz77_state.num_decoded & Lz77State::WINDOW_MASK) as usize;
                let end = ((lz77_state.num_decoded + N as u32) & Lz77State::WINDOW_MASK) as usize;
                if start < end {
                    let window_first = &lz77_state.window[start..];
                    let actual_size = window_first.len().min(N);
                    window[..actual_size].copy_from_slice(&window_first[..actual_size]);
                } else {
                    let window_first = &lz77_state.window[start..];
                    let first_len = window_first
                        .len()
                        .min((1 << Lz77State::LOG_WINDOW_SIZE) - start);
                    window[..first_len].copy_from_slice(&window_first[..first_len]);
                    window[N - end..].copy_from_slice(&lz77_state.window[..end]);
                }
                StateCheckpoint::Lz77 {
                    num_to_copy: lz77_state.num_to_copy,
                    copy_pos: lz77_state.copy_pos,
                    num_decoded: lz77_state.num_decoded,
                    window,
                }
            }
            SymbolReaderState::Rle(rle_state) => StateCheckpoint::Rle {
                last_sym: rle_state.last_sym,
                repeat_count: rle_state.repeat_count,
            },
        };

        Checkpoint {
            state,
            ans_reader: self.ans_reader.checkpoint(),
            errors: self.errors.clone(),
        }
    }

    pub fn restore<const N: usize>(&mut self, checkpoint: Checkpoint<N>) {
        match checkpoint.state {
            StateCheckpoint::None => {
                if !matches!(self.state, SymbolReaderState::None) {
                    panic!("checkpoint type mismatch");
                }
            }
            StateCheckpoint::Lz77 {
                num_to_copy,
                copy_pos,
                num_decoded,
                window,
            } => {
                let SymbolReaderState::Lz77(lz77_state) = &mut self.state else {
                    panic!("checkpoint type mismatch");
                };

                let num_rewind = lz77_state.num_decoded - num_decoded;

                // A speculative read that advanced nothing (num_rewind == 0)
                // leaves no window state to roll back. The wrap-around copy below
                // assumes num_rewind > 0; with num_rewind == 0, start == end and
                // it tries to copy `end` entries from an empty rewind window,
                // panicking on malformed input (#43). num_rewind can never exceed
                // the saved window (the probe reads at most N symbols), but guard
                // it too so a corrupt checkpoint can't index out of bounds.
                if num_rewind > 0 && (num_rewind as usize) <= window.len() {
                    let rewind_window = &window[..num_rewind as usize];

                    let start = (num_decoded & Lz77State::WINDOW_MASK) as usize;
                    let end = ((num_decoded + num_rewind) & Lz77State::WINDOW_MASK) as usize;
                    if start < end {
                        lz77_state.window[start..end].copy_from_slice(rewind_window);
                    } else {
                        let window_first = &mut lz77_state.window[start..];
                        let first_len = window_first.len();
                        window_first.copy_from_slice(&rewind_window[..first_len]);
                        lz77_state.window[..end].copy_from_slice(&rewind_window[first_len..]);
                    }
                }

                lz77_state.num_to_copy = num_to_copy;
                lz77_state.copy_pos = copy_pos;
                lz77_state.num_decoded = num_decoded;
            }
            StateCheckpoint::Rle {
                last_sym,
                repeat_count,
            } => {
                let SymbolReaderState::Rle(rle_state) = &mut self.state else {
                    panic!("checkpoint type mismatch");
                };

                rle_state.last_sym = last_sym;
                rle_state.repeat_count = repeat_count;
            }
        }

        self.ans_reader = checkpoint.ans_reader;
        self.errors = checkpoint.errors;
    }
}

impl Histograms {
    pub fn decode(num_contexts: usize, br: &mut BitReader, allow_lz77: bool) -> Result<Histograms> {
        let lz77_params = Lz77Params::read_unconditional(&(), br, &Empty {})?;
        if !allow_lz77 && lz77_params.enabled {
            return Err(at!(Error::Lz77Disallowed));
        }
        let (num_contexts, lz77_length_uint) = if lz77_params.enabled {
            (
                num_contexts + 1,
                Some(HybridUint::decode(/*log_alpha_size=*/ 8, br)?),
            )
        } else {
            (num_contexts, None)
        };

        let context_map = if num_contexts > 1 {
            decode_context_map(num_contexts, br)?
        } else {
            vec![0]
        };
        assert_eq!(context_map.len(), num_contexts);

        // Capture the LZ77 distance cluster BEFORE any later resize() pads
        // context_map with zeros (see Histograms::resize). Mirrors libjxl's
        // ANSCode::lz77.nonserialized_distance_context (dec_ans.cc:362).
        let lz_dist_cluster = if lz77_params.enabled {
            *context_map.last().unwrap()
        } else {
            0
        };

        let use_prefix_code = br.read(1)? != 0;
        let log_alpha_size = if use_prefix_code {
            HUFFMAN_MAX_BITS
        } else {
            br.read(2)? as usize + 5
        };
        // Widen before adding: `context_map` is `Vec<u8>`, and a cluster index
        // of 255 is legal — `decode_context_map` only rejects values above
        // `u8::MAX`, and `verify_context_map` requires every value below the
        // maximum to be present, so a 256-cluster map is constructible. In u8
        // that `+ 1` overflowed: a panic under debug assertions, and a wrap to
        // zero in release, which left `uint_configs` empty and the codes
        // decoded for no histograms at all. Both sibling sites already widen
        // first (`Histograms::num_histograms`, `verify_context_map`).
        let num_histograms = *context_map.iter().max().unwrap() as usize + 1;
        let uint_configs = ((0..num_histograms).map(|_| HybridUint::decode(log_alpha_size, br)))
            .collect::<Result<_, Error>>()?;

        let codes = if use_prefix_code {
            Codes::Huffman(HuffmanCodes::decode(num_histograms, br)?)
        } else {
            Codes::Ans(AnsCodes::decode(num_histograms, log_alpha_size, br)?)
        };

        Ok(Histograms {
            lz77_params,
            lz77_length_uint,
            context_map,
            lz_dist_cluster,
            log_alpha_size,
            uint_configs,
            codes,
        })
    }

    #[inline(always)]
    pub fn map_context_to_cluster(&self, context: usize) -> usize {
        self.context_map[context] as usize
    }

    #[inline(always)]
    pub(crate) fn uint_config(&self, cluster: usize) -> &HybridUint {
        &self.uint_configs[cluster]
    }

    #[inline(always)]
    pub(crate) fn ans_codes(&self) -> Option<&AnsCodes> {
        match &self.codes {
            Codes::Ans(ans) => Some(ans),
            Codes::Huffman(_) => None,
        }
    }

    #[inline(always)]
    pub(crate) fn lz77_length_uint(&self) -> Option<&HybridUint> {
        self.lz77_length_uint.as_ref()
    }

    #[inline(always)]
    pub(crate) fn lz_dist_cluster(&self) -> usize {
        self.lz_dist_cluster as usize
    }

    /// The prefix tables and configs for LZ77 decoding of `cluster`, or
    /// `None` for ANS-coded streams and streams without LZ77. The caller is
    /// responsible for distinguishing non-RLE LZ77 from the RLE special case.
    pub(crate) fn prefix_lz77_parts(&self, cluster: usize) -> Option<PrefixLz77Parts<'_>> {
        let Codes::Huffman(codes) = &self.codes else {
            return None;
        };
        let len_uint = *self.lz77_length_uint.as_ref()?;
        let dist_cluster = self.lz_dist_cluster();
        Some(PrefixLz77Parts {
            table: codes.table(cluster),
            dist_table: codes.table(dist_cluster),
            uint: self.uint_configs[cluster],
            len_uint,
            dist_uint: self.uint_configs[dist_cluster],
        })
    }

    pub(crate) fn uses_prefix_codes(&self) -> bool {
        matches!(self.codes, Codes::Huffman(_))
    }

    pub(crate) fn can_fuse_prefix(&self) -> bool {
        self.uses_prefix_codes() && !self.uses_lz77()
    }

    pub(crate) fn build_fused_prefix(
        &self,
        cluster: usize,
        tracker: &MemoryTracker,
    ) -> Option<FusedPrefixLut> {
        let Codes::Huffman(codes) = &self.codes else {
            return None;
        };
        let config = self.uint_configs.get(cluster)?;
        if self.uses_lz77() || self.single_symbol_value(cluster).is_some() {
            return None;
        }
        FusedPrefixLut::build(codes.table(cluster), config, tracker)
    }

    /// Reads one unsigned symbol of `cluster` through a [`PlainCursor`]
    /// with the same result as `SymbolReader::read_unsigned_clustered_inline`
    /// on a reader without LZ77. Uses optimistic refill with zero-padding past
    /// EOF (exact match to `BitReader::peek` + `consume_optimistic`).
    #[inline(always)]
    pub fn read_unsigned_plain(&self, cursor: &mut PlainCursor<'_>, cluster: usize) -> Option<u32> {
        cursor.fb.refill_optimistic();
        let token = match &self.codes {
            Codes::Huffman(hc) => hc.read_fast(&mut cursor.fb, cluster),
            Codes::Ans(ans) => ans.read_fast(&mut cursor.fb, &mut cursor.ans, cluster),
        };
        Some(
            self.uint_config(cluster)
                .read_fast(token, &mut cursor.fb, &mut cursor.nbits_acc),
        )
    }

    /// [`Self::read_unsigned_plain`], also returning whether the value is
    /// nonzero. That is known from the token alone (a hybrid uint is 0 only
    /// for token 0), so a caller whose next context depends on it does not
    /// wait for the extra bits.
    #[inline(always)]
    pub fn read_unsigned_plain_nz(
        &self,
        cursor: &mut PlainCursor<'_>,
        cluster: usize,
    ) -> Option<(u32, bool)> {
        cursor.fb.refill_optimistic();
        let token = match &self.codes {
            Codes::Huffman(hc) => hc.read_fast(&mut cursor.fb, cluster),
            Codes::Ans(ans) => ans.read_fast(&mut cursor.fb, &mut cursor.ans, cluster),
        };
        let value =
            self.uint_config(cluster)
                .read_fast(token, &mut cursor.fb, &mut cursor.nbits_acc);
        Some((value, token != 0))
    }

    /// [`Self::read_unsigned_plain`] for streams whose hybrid-uint configs
    /// are all 4/2/0 ([`Self::can_use_config_420_fast_path`]).
    #[inline(always)]
    pub fn read_unsigned_plain_420(
        &self,
        cursor: &mut PlainCursor<'_>,
        cluster: usize,
    ) -> Option<u32> {
        cursor.fb.refill_optimistic();
        let token = match &self.codes {
            Codes::Huffman(hc) => hc.read_fast(&mut cursor.fb, cluster),
            Codes::Ans(ans) => ans.read_fast(&mut cursor.fb, &mut cursor.ans, cluster),
        };
        Some(HybridUint::read_config_420_fast(
            token,
            &mut cursor.fb,
            &mut cursor.nbits_acc,
        ))
    }

    /// The codes `cluster` reads with through an [`RleCursor`]; `None`
    /// unless the stream uses prefix codes and LZ77.
    pub fn rle_code(&self, cluster: usize) -> Option<RleCode<'_>> {
        let Codes::Huffman(hc) = &self.codes else {
            return None;
        };
        Some(RleCode {
            table: hc.table(cluster),
            uint: self.uint_config(cluster),
            len_uint: self.lz77_length_uint.as_ref()?,
        })
    }

    #[allow(dead_code)] // Used in debug!() tracing calls
    pub fn num_histograms(&self) -> usize {
        *self.context_map.iter().max().unwrap() as usize + 1
    }

    pub fn resize(&mut self, num_contexts: usize) {
        self.context_map.resize(num_contexts, 0);
    }

    /// The only *value* `cluster` can ever decode, if its histogram has a
    /// single symbol, that symbol needs no extra bits (it is below the
    /// cluster's hybrid-uint split token) and LZ77 is off -- i.e. reading it
    /// consumes no bits and leaves the entropy decoder state untouched, so a
    /// caller may skip the read entirely. (Upstream jxl-rs #787 / #817.)
    pub fn single_symbol_value(&self, cluster: usize) -> Option<u32> {
        if self.lz77_params.enabled {
            return None;
        }
        let sym = self.codes.single_symbol(cluster)?;
        (sym < self.uint_config(cluster).split_token()).then_some(sym)
    }

    /// Returns true if the config 420 fast path can be safely used.
    /// Config 420: split_exponent=4, msb_in_token=2, lsb_in_token=0 (common pattern)
    /// Requires: all configs are 420 AND LZ77 is disabled
    /// Whether the stream uses LZ77 (or RLE).
    pub fn uses_lz77(&self) -> bool {
        self.lz77_params.enabled
    }

    /// Returns the per-cluster HybridUint configs.
    #[inline]
    pub fn uint_configs(&self) -> &[HybridUint] {
        &self.uint_configs
    }

    pub fn can_use_config_420_fast_path(&self) -> bool {
        !self.lz77_params.enabled && self.uint_configs.iter().all(|cfg| cfg.is_config_420())
    }
}

#[cfg(test)]
impl Histograms {
    /// Builds a decoder that reads an octet at a time and emits its bit-reversed value.
    pub fn reverse_octet(num_contexts: usize) -> Self {
        let d = HuffmanCodes::byte_histogram();
        let codes = Codes::Huffman(d);
        let uint_configs = vec![HybridUint::new(8, 0, 0)];
        Self {
            lz77_params: Lz77Params {
                enabled: false,
                min_symbol: None,
                min_length: None,
            },
            lz77_length_uint: None,
            uint_configs,
            log_alpha_size: 15,
            context_map: vec![0u8; num_contexts],
            lz_dist_cluster: 0,
            codes,
        }
    }

    pub fn rle(num_contexts: usize, min_symbol: u32, min_length: u32) -> Self {
        let d = HuffmanCodes::byte_histogram_rle();
        let codes = Codes::Huffman(d);
        let uint_configs = vec![HybridUint::new(8, 0, 0), HybridUint::new(0, 0, 0)];
        let mut context_map = vec![0u8; num_contexts + 1];
        *context_map.last_mut().unwrap() = 1;
        let lz_dist_cluster = *context_map.last().unwrap();
        Self {
            lz77_params: Lz77Params {
                enabled: true,
                min_symbol: Some(min_symbol),
                min_length: Some(min_length),
            },
            lz77_length_uint: Some(HybridUint::new(8, 0, 0)),
            uint_configs,
            log_alpha_size: 15,
            context_map,
            lz_dist_cluster,
            codes,
        }
    }
}

#[derive(Debug)]
enum StateCheckpoint<const N: usize> {
    None,
    Lz77 {
        num_to_copy: u32,
        copy_pos: u32,
        num_decoded: u32,
        window: [u32; N],
    },
    Rle {
        last_sym: Option<u32>,
        repeat_count: u32,
    },
}

#[derive(Debug)]
pub struct Checkpoint<const N: usize> {
    state: StateCheckpoint<N>,
    ans_reader: AnsReader,
    errors: ErrorState,
}

#[cfg(test)]
impl Histograms {
    pub(crate) fn lz77_byte_histogram() -> Self {
        Self::lz77_byte_histogram_with_configs(
            240,
            3,
            HybridUint::new(8, 0, 0),
            HybridUint::new(8, 0, 0),
        )
    }

    pub(crate) fn lz77_byte_histogram_with_configs(
        min_symbol: u32,
        min_length: u32,
        uint: HybridUint,
        len_uint: HybridUint,
    ) -> Self {
        let mut histograms = Self::reverse_octet(41);
        histograms.lz77_params = Lz77Params {
            enabled: true,
            min_symbol: Some(min_symbol),
            min_length: Some(min_length),
        };
        histograms.lz77_length_uint = Some(len_uint);
        histograms.uint_configs[0] = uint;
        histograms
    }
}

#[cfg(test)]
mod test {
    use std::ops::ControlFlow;

    use test_log::test;

    use super::*;

    #[test]
    fn rle_arb() {
        let histograms = Histograms::rle(1, 240, 3);

        arbtest::arbtest(|u| {
            let width = u.int_in_range(1usize..=256)?;

            let mut bitstream = Vec::new();
            let mut expected_bytes = Vec::new();
            u.arbitrary_loop(None, None, |u| {
                let do_repeat = !expected_bytes.is_empty() && u.ratio(1, 4)?;
                let range = if do_repeat { 240u8..=255 } else { 0u8..=239 };
                let byte = u.int_in_range(range)?;
                bitstream.push(byte);

                if do_repeat {
                    let count = byte as usize - 237;
                    let sym = *expected_bytes.last().unwrap();
                    for _ in 0..count {
                        expected_bytes.push(sym);
                    }
                } else {
                    expected_bytes.push(byte);
                }

                Ok(if expected_bytes.len() >= 256 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                })
            })?;
            for b in &mut bitstream {
                *b = b.reverse_bits();
            }

            // Read RLE
            let mut br = BitReader::new(&bitstream);
            let mut reader = SymbolReader::new(&histograms, &mut br, Some(width)).unwrap();

            for expected in expected_bytes {
                let actual = reader.read_unsigned_clustered(&histograms, &mut br, 0);
                assert_eq!(actual, expected as u32);
            }

            let SymbolReaderState::Rle(rle_state) = &reader.state else {
                panic!()
            };
            assert_eq!(rle_state.repeat_count, 0);
            assert!(reader.check_final_state(&histograms, &mut br).is_ok());
            assert_eq!(br.total_bits_available(), 0);

            Ok(())
        });
    }
}
