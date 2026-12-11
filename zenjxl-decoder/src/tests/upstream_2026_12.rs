// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Regression assertions from jxl-rs f370be42..7fae9ff879066c56637c8b82e0686a5886381907
//! (2026-11-15 .. 2026-12-05). Fixtures are byte-identical copies of upstream `jxl/tests/testdata/` and
//! `jxl/resources/test/` at that revision (see `tests/testdata/upstream-2026-12-10.tsv`).
//! The upstream cropped ReferenceOnly regression lives in `api/decoder.rs`.

use super::partial_decode::decode_partial;
use crate::api::decoder::tests::decode;

fn input(name: &str) -> Vec<u8> {
    std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/testdata")
            .join(name),
    )
    .unwrap()
}

/// Upstream 0de63fe6: noise is sent on every render of a group, but a flush
/// does not send Modular channels that have not been decoded yet. A group that
/// stays pending then receives its noise again on the next render. That must
/// neither panic nor double-count the channel. Upstream only requires "no
/// panic" here (the file is truncated); both renderers are exercised.
///
/// This fork already skipped duplicate sends instead of asserting, so the
/// test also passes before the port; it guards the replacement path.
#[test]
fn partial_render_resends_noise() {
    let data = input("partial_render_resend_noise.jxl");
    for parallel in [false, true] {
        for chunk in [1, 7, 64, usize::MAX] {
            let _ = decode_partial(&data, chunk, parallel, true, |_, _, _| {});
        }
    }
}

/// Upstream 0222e5bd: squeeze outputs whose group grid would have 1px tiles in
/// the squeezed direction must stay in a single buffer; reading their inputs
/// through that grid used to index past empty input tiles. Both fixtures are
/// lossless gradients encoded by libjxl with 128px groups. The two renderers
/// and streamed input must agree bit for bit.
///
/// Passes before and after the port: this fork never promotes global squeeze
/// outputs to the HF grid, so the 1px tiles do not arise here.
#[test]
fn squeeze_1px_grid_tiles() {
    for name in ["squeeze_1px_tiles_wide.jxl", "squeeze_1px_tiles_tall.jxl"] {
        let data = input(name);
        let (_, reference) = decode(&data, usize::MAX, false, false, None)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        for (chunk, simple) in [(usize::MAX, true), (1024, false), (1024, true)] {
            let (_, frames) = decode(&data, chunk, simple, false, None)
                .unwrap_or_else(|e| panic!("{name} chunk {chunk} simple {simple}: {e:?}"));
            assert_eq!(frames.len(), reference.len(), "{name}");
            for (a, b) in frames.iter().zip(&reference) {
                assert_eq!(a.len(), b.len(), "{name}");
                for (ia, ib) in a.iter().zip(b) {
                    assert_eq!(ia.size(), ib.size(), "{name}");
                    for y in 0..ia.size().1 {
                        let (ra, rb) = (ia.row(y), ib.row(y));
                        assert!(
                            ra.iter().zip(rb).all(|(x, y)| x.to_bits() == y.to_bits()),
                            "{name}: chunk {chunk} simple {simple} differs at row {y}"
                        );
                    }
                }
            }
        }
    }
}

/// Upstream ae0e74a3: when an ICC profile is signalled, the header colour
/// space only selects the channel count; libjxl accepts Unknown there and
/// takes the colour space from the ICC profile.
#[test]
fn icc_with_unknown_color_space() {
    use crate::bit_reader::BitReader;
    use crate::headers::color_encoding::{ColorEncoding, ColorSpace};
    use crate::headers::encodings::{Empty, UnconditionalCoder};
    // all_default = 0, want_icc = 1, color_space = Unknown (selector 2, then 4 bits = 1).
    let mut br = BitReader::new(&[0b0001_1010]);
    let encoding = ColorEncoding::read_unconditional(&(), &mut br, &Empty {}).unwrap();
    assert!(encoding.want_icc);
    assert_eq!(encoding.color_space, ColorSpace::Unknown);
    // Without an ICC profile Unknown remains a rejected structured description.
    // all_default = 0, want_icc = 0, color_space = Unknown, then default fields.
    let mut br = BitReader::new(&[0b0001_1000, 0, 0, 0]);
    assert!(ColorEncoding::read_unconditional(&(), &mut br, &Empty {}).is_err());
}

/// Upstream 36e789de: extra channel types Reserved0..Reserved7 (7..=14) are
/// rejected; Thermal (6), Unknown (15) and Optional (16) remain valid.
#[test]
fn reserved_extra_channel_types_rejected() {
    use crate::bit_reader::BitReader;
    use crate::error::Error;
    use crate::headers::encodings::{Empty, UnconditionalCoder};
    use crate::headers::extra_channels::ExtraChannelInfo;
    // all_default=0; type: U32 selector 2 = BitsOffset(4, 2) for 2..=17,
    // selector 3 = BitsOffset(6, 18); bit depth int 8; dim_shift 0; empty name.
    let header = |ty: u32| -> Vec<u8> {
        assert!((2..17).contains(&ty));
        let bits: u32 = (2 << 1) | ((ty - 2) << 3);
        let mut bytes = vec![0u8; 16]; // SpotColor reads four f16 values
        bytes[0] = bits as u8;
        bytes
    };
    for ty in 2..17 {
        let bytes = header(ty);
        let mut br = BitReader::new(&bytes);
        let result = ExtraChannelInfo::read_unconditional(&(), &mut br, &Empty {});
        if (7..=14).contains(&ty) {
            assert!(
                matches!(result, Err(Error::InvalidEnum(t, _)) if t == ty),
                "type {ty}: {result:?}"
            );
        } else {
            assert!(result.is_ok(), "type {ty}: {result:?}");
        }
    }
}

/// Upstream a86e738a: frame and extra channel names are UTF-8, not Latin-1.
#[test]
fn names_are_utf8() {
    use crate::bit_reader::BitReader;
    use crate::headers::encodings::{Empty, UnconditionalCoder};
    // Length U32(Val(0), Bits(4), BitsOffset(5, 16), BitsOffset(10, 48)):
    // selector 1 then 4 bits = 2, followed by the two bytes of "é".
    let name = "é".as_bytes();
    let bits: u64 = 1 | (2 << 2) | ((name[0] as u64) << 6) | ((name[1] as u64) << 14);
    let bytes = bits.to_le_bytes();
    let mut br = BitReader::new(&bytes);
    let decoded = String::read_unconditional(&(), &mut br, &Empty {}).unwrap();
    assert_eq!(decoded, "é");
}
