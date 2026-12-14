// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::bit_reader::BitReader;
use crate::error::{Error, Result};
use crate::util::TryVecExt;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use whereat::at;

use crate::entropy_coding::decode::*;

fn move_to_front(v: &mut [u8], index: u8) {
    let value = v[index as usize];
    for i in (1..=index as usize).rev() {
        v[i] = v[i - 1];
    }
    v[0] = value;
}

fn inverse_move_to_front(v: &mut [u8]) {
    let mut mtf: [u8; 256] = core::array::from_fn(|x| x as u8);
    for val in v.iter_mut() {
        let index = *val;
        *val = mtf[index as usize];
        if index != 0 {
            move_to_front(&mut mtf, index);
        }
    }
}

fn verify_context_map(ctx_map: &[u8]) -> Result<(), Error> {
    if ctx_map.is_empty() {
        return Ok(());
    }
    let mut max_val = 0u8;
    let mut seen = [0u64; 4];
    for &v in ctx_map {
        if v > max_val {
            max_val = v;
        }
        seen[(v >> 6) as usize] |= 1u64 << (v & 63);
    }
    let num_histograms = max_val as u32 + 1;
    let distinct_histograms =
        seen[0].count_ones() + seen[1].count_ones() + seen[2].count_ones() + seen[3].count_ones();
    if distinct_histograms != num_histograms {
        return Err(Error::InvalidContextMapHole(
            num_histograms,
            distinct_histograms,
        ));
    }
    Ok(())
}

pub fn decode_context_map(num_contexts: usize, br: &mut BitReader) -> Result<Vec<u8>> {
    let is_simple = br.read(1)? != 0;
    if is_simple {
        let bits_per_entry = br.read(2)? as usize;
        let ctx_map: Vec<u8> = if bits_per_entry != 0 {
            (0..num_contexts)
                .map(|_| Ok(br.read(bits_per_entry)? as u8))
                .collect::<Result<_>>()?
        } else {
            Vec::try_from_elem(0u8, num_contexts).map_err(|e| at!(Error::from(e)))?
        };
        // The simple form skipped the hole check the entropy-coded form runs,
        // so a map naming histograms 0 and 2 but not 1 was accepted here.
        // Upstream jxl-rs 838d865.
        if !ctx_map.is_empty() {
            verify_context_map(&ctx_map)?;
        }
        Ok(ctx_map)
    } else {
        let use_mtf = br.read(1)? != 0;
        let histograms = Histograms::decode(1, br, /*allow_lz77=*/ num_contexts > 2)?;
        let mut reader = SymbolReader::new(&histograms, br, None)?;

        let mut ctx_map: Vec<u8> = (0..num_contexts)
            .map(|_| {
                let mv = reader.read_unsigned(&histograms, br, 0usize);
                if mv > u8::MAX as u32 {
                    Err(Error::InvalidContextMap(mv))
                } else {
                    Ok(mv as u8)
                }
            })
            .collect::<Result<_, _>>()?;
        reader.check_final_state(&histograms, br)?;
        if use_mtf {
            inverse_move_to_front(&mut ctx_map[..]);
        }
        verify_context_map(&ctx_map[..])?;
        Ok(ctx_map)
    }
}

#[cfg(test)]
mod tests {
    use super::decode_context_map;
    use crate::bit_reader::BitReader;
    use crate::error::Error;

    /// The simple (fixed-width) form must reject a map with a hole, as the
    /// entropy-coded form does. Upstream jxl-rs 838d865.
    #[test]
    fn simple_context_map_rejects_holes() {
        // LSB-first: is_simple = 1, bits_per_entry = 2, entries 0 and 2 --
        // histogram 1 is never named.
        let bits = [1u8, 0, 1, 0, 0, 0, 1];
        let byte = bits
            .iter()
            .enumerate()
            .fold(0u8, |acc, (i, b)| acc | (b << i));
        let data = [byte, 0, 0, 0];
        let mut br = BitReader::new(&data);
        let res = decode_context_map(2, &mut br);
        assert!(
            matches!(res, Err(ref e) if matches!(e.error(), Error::InvalidContextMapHole(..))),
            "a context map with a hole must be rejected, got {res:?}"
        );
    }

    #[test]
    fn verify_context_map_bitset_cases() {
        use super::verify_context_map;

        assert!(verify_context_map(&[]).is_ok());
        assert!(verify_context_map(&[0]).is_ok());
        assert!(verify_context_map(&[2, 0, 1, 2, 1]).is_ok());

        let all_256: Vec<u8> = (0..=255).collect();
        assert!(verify_context_map(&all_256).is_ok());

        let missing_254: Vec<u8> = (0..=255).filter(|&v| v != 254).collect();
        assert!(matches!(
            verify_context_map(&missing_254),
            Err(Error::InvalidContextMapHole(256, 255))
        ));

        assert!(matches!(
            verify_context_map(&[0, 2]),
            Err(Error::InvalidContextMapHole(3, 2))
        ));
    }
}
