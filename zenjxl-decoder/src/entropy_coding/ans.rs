// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.
//
// Originally written for jxl-oxide.

use crate::bit_reader::{BitReader, FastBits};
use crate::error::{Error, Result};
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use whereat::at;

const LOG_SUM_PROBS: usize = 12;
const SUM_PROBS: u16 = 1 << LOG_SUM_PROBS;

const RLE_MARKER_SYM: u16 = LOG_SUM_PROBS as u16 + 1;

#[derive(Debug)]
struct AnsHistogram;

// log_alphabet_size <= 8 and log_bucket_size <= 7, so u8 is sufficient for symbols and cutoffs.
#[derive(Debug, Copy, Clone, Default)]
#[repr(C)]
pub(crate) struct Bucket {
    alias_symbol: u8,
    alias_cutoff: u8,
    dist: u16,
    alias_offset: u16,
    alias_dist_xor: u16,
}

impl AnsHistogram {
    fn decode_dist_two_symbols(br: &mut BitReader, dist: &mut [u16]) -> Result<usize> {
        let table_size = dist.len();

        let v0 = Self::read_u8(br)? as usize;
        let v1 = Self::read_u8(br)? as usize;
        if v0 == v1 {
            return Err(at!(Error::InvalidAnsHistogram));
        }

        let alphabet_size = v0.max(v1) + 1;
        if alphabet_size > table_size {
            return Err(at!(Error::InvalidAnsHistogram));
        }

        let prob = br.read(LOG_SUM_PROBS)? as u16;
        dist[v0] = prob;
        dist[v1] = SUM_PROBS - prob;

        Ok(alphabet_size)
    }

    fn decode_dist_single_symbol(br: &mut BitReader, dist: &mut [u16]) -> Result<usize> {
        let table_size = dist.len();

        let val = Self::read_u8(br)? as usize;
        let alphabet_size = val + 1;
        if alphabet_size > table_size {
            return Err(at!(Error::InvalidAnsHistogram));
        }

        dist[val] = SUM_PROBS;

        Ok(alphabet_size)
    }

    fn decode_dist_evenly_distributed(br: &mut BitReader, dist: &mut [u16]) -> Result<usize> {
        let table_size = dist.len();

        let alphabet_size = Self::read_u8(br)? as usize + 1;
        if alphabet_size > table_size {
            return Err(at!(Error::InvalidAnsHistogram));
        }

        let base = SUM_PROBS as usize / alphabet_size;
        let remainder = SUM_PROBS as usize % alphabet_size;
        dist[0..remainder].fill(base as u16 + 1);
        dist[remainder..alphabet_size].fill(base as u16);

        Ok(alphabet_size)
    }

    fn decode_dist_complex(br: &mut BitReader, dist: &mut [u16]) -> Result<usize> {
        let table_size = dist.len();

        let mut len = 0usize;
        while len < 3 {
            if br.read(1)? != 0 {
                len += 1;
            } else {
                break;
            }
        }

        let shift = (br.read(len)? + (1 << len) - 1) as i16;
        if shift > 13 {
            return Err(at!(Error::InvalidAnsHistogram));
        }

        let alphabet_size = Self::read_u8(br)? as usize + 3;
        if alphabet_size > table_size {
            return Err(at!(Error::InvalidAnsHistogram));
        }

        // TODO(tirr-c): This could be an array of length `SUM_PROB / 4` (4 is from the minimum
        // value of `repeat_count`). Change if using array is faster.
        let mut repeat_ranges = Vec::new();
        let mut omit_data = None;
        let mut idx = 0;
        while idx < alphabet_size {
            dist[idx] = Self::read_prefix(br)?;
            if dist[idx] == RLE_MARKER_SYM {
                let repeat_count = Self::read_u8(br)? as usize + 4;
                if idx + repeat_count > alphabet_size {
                    return Err(at!(Error::InvalidAnsHistogram));
                }
                repeat_ranges.push(idx..(idx + repeat_count));
                idx += repeat_count;
                continue;
            }
            match &mut omit_data {
                Some((log, pos)) => {
                    if dist[idx] > *log {
                        *log = dist[idx];
                        *pos = idx;
                    }
                }
                data => {
                    *data = Some((dist[idx], idx));
                }
            }
            idx += 1;
        }
        let Some((_, omit_pos)) = omit_data else {
            return Err(at!(Error::InvalidAnsHistogram));
        };
        if dist.get(omit_pos + 1) == Some(&RLE_MARKER_SYM) {
            return Err(at!(Error::InvalidAnsHistogram));
        }

        let mut repeat_range_idx = 0usize;
        let mut acc = 0;
        let mut prev_dist = 0u16;
        for (idx, code) in dist.iter_mut().enumerate() {
            if repeat_range_idx < repeat_ranges.len()
                && repeat_ranges[repeat_range_idx].start <= idx
            {
                if repeat_ranges[repeat_range_idx].end == idx {
                    repeat_range_idx += 1;
                } else {
                    *code = prev_dist;
                    acc += *code;
                    // dist[omit_pos] > 0
                    if acc >= SUM_PROBS {
                        return Err(at!(Error::InvalidAnsHistogram));
                    }
                    continue;
                }
            }

            if *code == 0 {
                prev_dist = 0;
                continue;
            }
            if idx == omit_pos {
                prev_dist = 0;
                continue;
            }
            if *code > 1 {
                let zeros = (*code - 1) as i16;
                let bitcount = (shift - ((LOG_SUM_PROBS as i16 - zeros) >> 1)).clamp(0, zeros);
                *code = (1 << zeros) + ((br.read(bitcount as usize)? as u16) << (zeros - bitcount));
            }

            prev_dist = *code;
            acc += *code;
            // dist[omit_pos] > 0
            if acc >= SUM_PROBS {
                return Err(at!(Error::InvalidAnsHistogram));
            }
        }
        dist[omit_pos] = SUM_PROBS - acc;

        Ok(alphabet_size)
    }

    fn build_alias_map(
        alphabet_size: usize,
        log_bucket_size: usize,
        dist: &[u16],
        buckets_out: &mut [Bucket],
    ) -> Result<()> {
        #[derive(Debug, Copy, Clone, Default)]
        struct WorkingBucket {
            dist: u16,
            alias_symbol: u16,
            alias_offset: u16,
            alias_cutoff: u16,
        }

        let table_size = dist.len();
        debug_assert!(table_size <= 256 && buckets_out.len() == table_size);
        let bucket_size = 1u16 << log_bucket_size;
        let mut working = [WorkingBucket::default(); 256];
        let mut underfull = [0u8; 256];
        let mut overfull = [0u8; 256];
        let mut under_len = 0usize;
        let mut over_len = 0usize;

        for (i, (&d, slot)) in dist.iter().zip(working.iter_mut()).enumerate() {
            *slot = WorkingBucket {
                dist: d,
                alias_symbol: if i < alphabet_size { i as u16 } else { 0 },
                alias_offset: 0,
                alias_cutoff: d,
            };
            match d.cmp(&bucket_size) {
                core::cmp::Ordering::Less => {
                    underfull[under_len] = i as u8;
                    under_len += 1;
                }
                core::cmp::Ordering::Equal => {}
                core::cmp::Ordering::Greater => {
                    overfull[over_len] = i as u8;
                    over_len += 1;
                }
            }
        }
        while over_len > 0 && under_len > 0 {
            over_len -= 1;
            under_len -= 1;
            let o = overfull[over_len] as usize;
            let u = underfull[under_len] as usize;
            let by = bucket_size - working[u].alias_cutoff;
            working[o].alias_cutoff -= by;
            working[u].alias_symbol = o as u16;
            working[u].alias_offset = working[o].alias_cutoff;
            match working[o].alias_cutoff.cmp(&bucket_size) {
                core::cmp::Ordering::Less => {
                    underfull[under_len] = o as u8;
                    under_len += 1;
                }
                core::cmp::Ordering::Equal => {}
                core::cmp::Ordering::Greater => {
                    overfull[over_len] = o as u8;
                    over_len += 1;
                }
            }
        }

        // If `dist` sums to `SUM_PROBS`, overfull and underfull must both be empty here.
        // A crafted bitstream could violate this invariant, so return an error instead of panicking.
        if over_len != 0 || under_len != 0 {
            return Err(at!(Error::InvalidAnsHistogram));
        }

        for (idx, (bucket, out)) in working[..table_size]
            .iter()
            .zip(buckets_out.iter_mut())
            .enumerate()
        {
            *out = if bucket.alias_cutoff == bucket_size {
                Bucket {
                    dist: bucket.dist,
                    alias_symbol: idx as u8,
                    alias_offset: 0,
                    alias_cutoff: 0,
                    alias_dist_xor: 0,
                }
            } else {
                Bucket {
                    dist: bucket.dist,
                    alias_symbol: bucket.alias_symbol as u8,
                    alias_offset: bucket.alias_offset - bucket.alias_cutoff,
                    alias_cutoff: bucket.alias_cutoff as u8,
                    alias_dist_xor: bucket.dist ^ working[bucket.alias_symbol as usize].dist,
                }
            };
        }
        Ok(())
    }

    // log_alphabet_size: 5 + u(2)
    fn decode_into(
        br: &mut BitReader,
        log_alpha_size: usize,
        buckets_out: &mut [Bucket],
    ) -> Result<Option<u32>> {
        debug_assert!((5..=8).contains(&log_alpha_size));
        let table_size = (1u16 << log_alpha_size) as usize;
        // 4 <= log_bucket_size <= 7
        let log_bucket_size = LOG_SUM_PROBS.checked_sub(log_alpha_size).unwrap();
        let bucket_size = 1u16 << log_bucket_size;

        let mut dist_arr = [0u16; 256];
        let dist = &mut dist_arr[..table_size];
        let alphabet_size = if br.read(1)? != 0 {
            if br.read(1)? != 0 {
                Self::decode_dist_two_symbols(br, dist)?
            } else {
                Self::decode_dist_single_symbol(br, dist)?
            }
        } else if br.read(1)? != 0 {
            Self::decode_dist_evenly_distributed(br, dist)?
        } else {
            Self::decode_dist_complex(br, dist)?
        };
        let single_symbol = dist.iter().position(|&d| d == SUM_PROBS).map(|x| x as u32);
        if let Some(single_sym_idx) = single_symbol {
            for (i, (&d, out)) in dist.iter().zip(buckets_out.iter_mut()).enumerate() {
                *out = Bucket {
                    dist: d,
                    alias_symbol: single_sym_idx as u8,
                    alias_offset: bucket_size * i as u16,
                    alias_cutoff: 0,
                    alias_dist_xor: d ^ SUM_PROBS,
                };
            }
        } else {
            Self::build_alias_map(alphabet_size, log_bucket_size, dist, buckets_out)?;
        }

        Ok(single_symbol)
    }

    fn read_u8(bitstream: &mut BitReader) -> Result<u8> {
        Ok(if bitstream.read(1)? != 0 {
            let n = bitstream.read(3)?;
            ((1 << n) + bitstream.read(n as usize)?) as u8
        } else {
            0
        })
    }

    fn read_prefix(br: &mut BitReader) -> Result<u16> {
        // Prefix code lookup table.
        #[rustfmt::skip]
        const TABLE: [(u8, u8); 128] = [
            (10, 3), (12, 7), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
            (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
            (10, 3), ( 0, 5), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
            (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
            (10, 3), (11, 6), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
            (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
            (10, 3), ( 0, 5), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
            (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
            (10, 3), (13, 7), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
            (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
            (10, 3), ( 0, 5), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
            (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
            (10, 3), (11, 6), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
            (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
            (10, 3), ( 0, 5), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
            (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
        ];

        let index = br.peek(7);
        let (sym, bits) = TABLE[index as usize];
        br.consume(bits as usize)?;
        Ok(sym as u16)
    }
}

#[derive(Debug)]
pub struct AnsCodes {
    /// Per-histogram single-symbol marker (for fast-lossless constant detection).
    single_symbols: Vec<Option<u32>>,
    /// Every histogram's buckets in one array, histogram `c` at
    /// `c << log_alpha_size`, so a read does not first load the histogram's
    /// own bucket pointer (one dependent load less per symbol). All
    /// histograms of a set share `log_alpha_size` and so the bucket count.
    flat: Vec<Bucket>,
    log_alpha_size: usize,
    log_bucket_size: usize,
    bucket_mask: u32,
}

impl AnsCodes {
    #[inline(always)]
    pub(crate) fn log_alpha_size(&self) -> usize {
        self.log_alpha_size
    }

    #[inline(always)]
    pub(crate) fn cluster_buckets(&self, ctx: usize) -> &[Bucket] {
        let start = ctx << self.log_alpha_size;
        let len = 1usize << self.log_alpha_size;
        &self.flat[start..start + len]
    }

    /// Reads one symbol from a single cluster's bucket slice (`buckets.len() == 1 << log_alpha`,
    /// power of two in `32..=256`). Uses the precomputed `log_bucket_size` and `bucket_mask`
    /// directly so callers don't need 4× monomorphization across `log_alpha` 5..=8.
    #[inline(always)]
    pub(crate) fn read_fast_buckets(
        buckets: &[Bucket],
        log_bucket_size: usize,
        bucket_mask: u32,
        fb: &mut FastBits<'_>,
        state: &mut u32,
    ) -> u32 {
        debug_assert!(buckets.len().is_power_of_two());
        let idx = *state & 0xfff;
        let i = (idx >> log_bucket_size) as usize;
        let pos = idx & bucket_mask;

        let bucket = buckets[i & (buckets.len() - 1)];
        let use_alias = pos >= bucket.alias_cutoff as u32;
        let dist = if use_alias {
            (bucket.dist ^ bucket.alias_dist_xor) as u32
        } else {
            bucket.dist as u32
        };
        let symbol = if use_alias {
            bucket.alias_symbol as u32
        } else {
            i as u32
        };
        let offset = if use_alias {
            bucket.alias_offset as u32 + pos
        } else {
            pos
        };

        let next_state = (*state >> LOG_SUM_PROBS) * dist + offset;
        let need_refill = next_state < (1 << 16);
        let peek16 = fb.peek_buffered(16) as u32;
        *state = if need_refill {
            (next_state << 16) | peek16
        } else {
            next_state
        };
        fb.consume_optimistic(if need_refill { 16 } else { 0 });
        symbol
    }

    #[inline(always)]
    pub(crate) fn log_bucket_size(&self) -> usize {
        self.log_bucket_size
    }

    #[inline(always)]
    pub(crate) fn bucket_mask(&self) -> u32 {
        self.bucket_mask
    }

    /// One ANS step for histogram `ctx`: the bucket for `state`, then the
    /// same arithmetic as `AnsHistogram::read`. `peek16` is the next 16 bits;
    /// returns the symbol and how many of them were consumed (0 or 16).
    #[inline(always)]
    fn step(&self, state: &mut u32, ctx: usize, peek16: u32) -> (u32, usize) {
        let idx = *state & 0xfff;
        let i = idx >> self.log_bucket_size;
        let pos = idx & self.bucket_mask;

        let bucket = self.flat[(ctx << self.log_alpha_size) | i as usize];
        let use_alias = pos >= bucket.alias_cutoff as u32;
        let dist = if use_alias {
            (bucket.dist ^ bucket.alias_dist_xor) as u32
        } else {
            bucket.dist as u32
        };
        let symbol = if use_alias {
            bucket.alias_symbol as u32
        } else {
            i
        };
        let offset = if use_alias {
            bucket.alias_offset as u32 + pos
        } else {
            pos
        };

        let next_state = (*state >> LOG_SUM_PROBS) * dist + offset;
        let need_refill = next_state < (1 << 16);
        *state = if need_refill {
            (next_state << 16) | peek16
        } else {
            next_state
        };
        (symbol, if need_refill { 16 } else { 0 })
    }

    /// Reads one symbol of histogram `ctx` (`AnsHistogram::read`).
    #[inline(always)]
    pub(super) fn read(&self, br: &mut BitReader, state: &mut u32, ctx: usize) -> u32 {
        let (symbol, consumed) = self.step(state, ctx, br.peek(16) as u32);
        br.consume_optimistic(consumed);
        symbol
    }

    /// [`Self::read`] on a register-resident cursor; requires at least 16
    /// buffered bits (or `FastBits::refill_optimistic`).
    #[inline(always)]
    pub(crate) fn read_fast(&self, fb: &mut FastBits<'_>, state: &mut u32, ctx: usize) -> u32 {
        let (symbol, consumed) = self.step(state, ctx, fb.peek_buffered(16) as u32);
        fb.consume_optimistic(consumed);
        symbol
    }

    pub fn decode(num: usize, log_alpha_size: usize, br: &mut BitReader) -> Result<AnsCodes> {
        let log_bucket_size = LOG_SUM_PROBS
            .checked_sub(log_alpha_size)
            .ok_or(at!(Error::InvalidAnsHistogram))?;
        let table_size = 1usize << log_alpha_size;
        let mut flat = Vec::new();
        flat.try_reserve_exact(num << log_alpha_size)
            .map_err(|e| at!(Error::from(e)))?;
        flat.resize(num << log_alpha_size, Bucket::default());
        let mut single_symbols = Vec::new();
        single_symbols
            .try_reserve_exact(num)
            .map_err(|e| at!(Error::from(e)))?;
        for bkt in flat.chunks_exact_mut(table_size) {
            let ss = AnsHistogram::decode_into(br, log_alpha_size, bkt)?;
            single_symbols.push(ss);
        }
        Ok(Self {
            single_symbols,
            flat,
            log_alpha_size,
            log_bucket_size,
            bucket_mask: (1u32 << log_bucket_size) - 1,
        })
    }

    pub fn single_symbol(&self, ctx: usize) -> Option<u32> {
        self.single_symbols[ctx]
    }
}

#[derive(Debug)]
pub struct AnsReader(u32);

impl AnsReader {
    /// Expected final ANS state.
    const CHECKSUM: u32 = 0x130000;

    pub fn new_unused() -> Self {
        Self(Self::CHECKSUM)
    }

    pub fn init(br: &mut BitReader) -> Result<Self> {
        let initial_state = br.read(32)? as u32;
        Ok(Self(initial_state))
    }

    #[inline(always)]
    pub fn read(&mut self, codes: &AnsCodes, br: &mut BitReader, ctx: usize) -> u32 {
        codes.read(br, &mut self.0, ctx)
    }

    pub(super) fn state(&self) -> u32 {
        self.0
    }

    pub(super) fn set_state(&mut self, state: u32) {
        self.0 = state;
    }

    pub fn check_final_state(self) -> Result<()> {
        if self.0 == Self::CHECKSUM {
            Ok(())
        } else {
            Err(at!(Error::AnsChecksumMismatch))
        }
    }

    pub(super) fn checkpoint(&self) -> Self {
        Self(self.0)
    }
}

#[cfg(test)]
struct DecodedHistogram {
    buckets: Vec<Bucket>,
    single_symbol: Option<u32>,
}

#[cfg(test)]
impl AnsHistogram {
    fn decode(br: &mut BitReader, log_alpha_size: usize) -> Result<DecodedHistogram> {
        let mut buckets = vec![Bucket::default(); 1 << log_alpha_size];
        let single_symbol = Self::decode_into(br, log_alpha_size, &mut buckets)?;
        Ok(DecodedHistogram {
            buckets,
            single_symbol,
        })
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn validate_buckets(buckets: &[Bucket]) {
        let dist_sum: u16 = buckets.iter().map(|bucket| bucket.dist).sum();
        assert_eq!(dist_sum, SUM_PROBS);
    }

    #[test]
    fn single_symbol() {
        // Single symbol of 20
        let mut br = BitReader::new(&[0b00100101, 0b01]);
        let histogram = AnsHistogram::decode(&mut br, 5).unwrap();
        validate_buckets(&histogram.buckets);
        assert_eq!(histogram.buckets[20].dist, SUM_PROBS);
        assert_eq!(histogram.single_symbol, Some(20));

        // Single symbol of 32 (invalid)
        let mut br = BitReader::new(&[0b00101101, 0b000]);
        assert!(AnsHistogram::decode(&mut br, 5).is_err());
    }

    #[test]
    fn two_symbols() {
        // two symbols of 10 and 20, where the prob of symbol 10 is 256
        let mut br = BitReader::new(&[0b10011111, 0b10010010, 0b00000000, 0b00010]);
        let histogram = AnsHistogram::decode(&mut br, 5).unwrap();
        validate_buckets(&histogram.buckets);
        assert_eq!(histogram.buckets[10].dist, 256);
        assert_eq!(histogram.buckets[20].dist, SUM_PROBS - 256);
    }

    #[test]
    fn decode_arb() {
        arbtest::arbtest(|u| {
            let total_len = u.arbitrary_len::<u8>()?;
            let mut buf = vec![0u8; total_len];
            u.fill_buffer(&mut buf)?;
            let mut br = BitReader::new(&buf);

            loop {
                match AnsHistogram::decode(&mut br, 8) {
                    Ok(histogram) => validate_buckets(&histogram.buckets),
                    Err(e) if matches!(e.error(), Error::OutOfBounds(_)) => break,
                    Err(_) => {}
                }
            }

            Ok(())
        });
    }
}
