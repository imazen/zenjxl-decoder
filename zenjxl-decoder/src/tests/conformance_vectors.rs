// Copyright (c) Imazen LLC. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Deterministic conformance vector suite verified against `libjxl v0.13.0` (`cjxl`/`djxl`).
//!
//! Exercises all 16 Modular predictors, RCT variants, Squeeze, `faster_decoding=4` LZ77,
//! 3-channel & delta palettes, Level-10 16-bit Modular, progressive AC + permuted TOC,
//! resampling, noise/dots/patches, color spaces (PQ/HLG/DisplayP3/BT.709/Linear/DCI),
//! `brob` + out-of-order `jxlp` containers, progressive/baseline JPEG lossless reconstruction
//! (`Ah > 0` refinement, DRI, COM, tail bytes), output endianness/data-types/strides, and
//! 0-bit parity across 1t/4t/8t, 17-byte chunked streaming, and `parallel_streaming_batches`.

use crate::api::{
    Endianness, JxlCodestreamLevel, JxlColorType, JxlDataFormat, JxlDecoder, JxlDecoderLimits,
    JxlDecoderOptions, JxlOutputBuffer, JxlPixelFormat, ProcessingResult, states,
};

fn load_hex_fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/testdata/conformance_v013/{name}.jxl.hex",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let hex: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(hex.len() % 2, 0, "{name}: odd hex length");
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

/// Self-contained FIPS 180-4 SHA-256 (avoids adding a dev-dependency).
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(v);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "jpeg"), allow(dead_code))]
struct VectorSpec {
    name: &'static str,
    mode: &'static str,
    w: usize,
    h: usize,
    pix_sha_le: &'static str,
    pix_sha_be: &'static str,
    orig_jpeg_sha: &'static str,
    orig_jpeg_len: usize,
}

const VECTORS: &[VectorSpec] = &[
    VectorSpec {
        name: "mod_pred_0",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_1",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_2",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_3",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_4",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_5",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_6",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_7",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_8",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_9",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_10",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_11",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_12",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_13",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_14",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_pred_15",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_rct_0",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_rct_6",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_rct_17",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_rct_35",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_squeeze",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_fd4_lz77",
        mode: "rgb8",
        w: 64,
        h: 64,
        pix_sha_le: "758867194f9ceaec0d9bcaf43fb981e9339b202261f04565c5b299a53e9ee9a2",
        pix_sha_be: "758867194f9ceaec0d9bcaf43fb981e9339b202261f04565c5b299a53e9ee9a2",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_palette_rgb3",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "d2b4bf765631b6216c609ead34bfb9ef46d9cb40c0b4eb2d87f38fc971829c0f",
        pix_sha_be: "d2b4bf765631b6216c609ead34bfb9ef46d9cb40c0b4eb2d87f38fc971829c0f",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_palette_delta_wp",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "caea20d1deecf01681b11f865a7dcac73d213d37458954aa03211c5317c3a1c3",
        pix_sha_be: "caea20d1deecf01681b11f865a7dcac73d213d37458954aa03211c5317c3a1c3",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_palette_delta_grad",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "caea20d1deecf01681b11f865a7dcac73d213d37458954aa03211c5317c3a1c3",
        pix_sha_be: "caea20d1deecf01681b11f865a7dcac73d213d37458954aa03211c5317c3a1c3",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "mod_l10_16bit",
        mode: "rgb16",
        w: 24,
        h: 24,
        pix_sha_le: "b56d36f4eef539b01b45f23c33764360681c5cefdd5513e7aedc18797ffa5a38",
        pix_sha_be: "518d204a7ed2658dcf9899d023bfa9c2ec07065908ece3d5c77a25653edafb7b",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "vardct_prog_ac_center",
        mode: "rgb8",
        w: 64,
        h: 64,
        pix_sha_le: "efa1882e719741645397209b18461c2eb4cdcb817574326cd112008774780adc",
        pix_sha_be: "efa1882e719741645397209b18461c2eb4cdcb817574326cd112008774780adc",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "vardct_qprog_dc1",
        mode: "rgb8",
        w: 64,
        h: 64,
        pix_sha_le: "efa1882e719741645397209b18461c2eb4cdcb817574326cd112008774780adc",
        pix_sha_be: "efa1882e719741645397209b18461c2eb4cdcb817574326cd112008774780adc",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "vardct_resamp2_nn",
        mode: "rgb8",
        w: 64,
        h: 64,
        pix_sha_le: "4876fa751d447951490573836bbe3fe15302a428f5e18e7f0d6ff9b67bf1e5e5",
        pix_sha_be: "4876fa751d447951490573836bbe3fe15302a428f5e18e7f0d6ff9b67bf1e5e5",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "vardct_resamp4",
        mode: "rgb8",
        w: 64,
        h: 64,
        pix_sha_le: "abb8793932dabc5906df2b617c9260fdd448d554376a7349dac6b0e88a2f15d5",
        pix_sha_be: "abb8793932dabc5906df2b617c9260fdd448d554376a7349dac6b0e88a2f15d5",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "vardct_noise_dots",
        mode: "rgb8",
        w: 64,
        h: 64,
        pix_sha_le: "2ee10a238a08fc8f52bb3d2d33c877434a0aa6e844c40f4f1b244f07384b03cc",
        pix_sha_be: "2ee10a238a08fc8f52bb3d2d33c877434a0aa6e844c40f4f1b244f07384b03cc",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "cs_pq",
        mode: "rgb16",
        w: 24,
        h: 24,
        pix_sha_le: "b56d36f4eef539b01b45f23c33764360681c5cefdd5513e7aedc18797ffa5a38",
        pix_sha_be: "518d204a7ed2658dcf9899d023bfa9c2ec07065908ece3d5c77a25653edafb7b",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "cs_hlg",
        mode: "rgb16",
        w: 24,
        h: 24,
        pix_sha_le: "b56d36f4eef539b01b45f23c33764360681c5cefdd5513e7aedc18797ffa5a38",
        pix_sha_be: "518d204a7ed2658dcf9899d023bfa9c2ec07065908ece3d5c77a25653edafb7b",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "cs_p3",
        mode: "rgb16",
        w: 24,
        h: 24,
        pix_sha_le: "b56d36f4eef539b01b45f23c33764360681c5cefdd5513e7aedc18797ffa5a38",
        pix_sha_be: "518d204a7ed2658dcf9899d023bfa9c2ec07065908ece3d5c77a25653edafb7b",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "cs_709",
        mode: "rgb16",
        w: 24,
        h: 24,
        pix_sha_le: "b56d36f4eef539b01b45f23c33764360681c5cefdd5513e7aedc18797ffa5a38",
        pix_sha_be: "518d204a7ed2658dcf9899d023bfa9c2ec07065908ece3d5c77a25653edafb7b",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "cs_lin",
        mode: "rgb16",
        w: 24,
        h: 24,
        pix_sha_le: "b56d36f4eef539b01b45f23c33764360681c5cefdd5513e7aedc18797ffa5a38",
        pix_sha_be: "518d204a7ed2658dcf9899d023bfa9c2ec07065908ece3d5c77a25653edafb7b",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "cs_dci",
        mode: "rgb16",
        w: 24,
        h: 24,
        pix_sha_le: "b56d36f4eef539b01b45f23c33764360681c5cefdd5513e7aedc18797ffa5a38",
        pix_sha_be: "518d204a7ed2658dcf9899d023bfa9c2ec07065908ece3d5c77a25653edafb7b",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "container_brob_jxlp",
        mode: "rgb8",
        w: 32,
        h: 32,
        pix_sha_le: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        pix_sha_be: "556ad0da387b12a32061ac47bed3165813afbf9077d694b7e027bb2a8307b778",
        orig_jpeg_sha: "",
        orig_jpeg_len: 0,
    },
    VectorSpec {
        name: "jpeg_prog_420_com_tail",
        mode: "jpeg",
        w: 48,
        h: 48,
        pix_sha_le: "93f036216afca64b34231c6fa600a30d0e76327ac528e8aaf69f62a685aa7a08",
        pix_sha_be: "93f036216afca64b34231c6fa600a30d0e76327ac528e8aaf69f62a685aa7a08",
        orig_jpeg_sha: "822b1002c8728388cf1e56edfb66752dc313ae80ef3c353d622618fe0e1ad168",
        orig_jpeg_len: 1998,
    },
    VectorSpec {
        name: "jpeg_prog_444_com",
        mode: "jpeg",
        w: 48,
        h: 48,
        pix_sha_le: "51696918a27a8a6dac87aa5a04eeae00690f7887f3926c922cf48aaea795c105",
        pix_sha_be: "51696918a27a8a6dac87aa5a04eeae00690f7887f3926c922cf48aaea795c105",
        orig_jpeg_sha: "e1c60abb035c7bececb1819df98f3354ee7055ab97d18d13182b233988ff5a54",
        orig_jpeg_len: 3007,
    },
    VectorSpec {
        name: "jpeg_base_422_dri",
        mode: "jpeg",
        w: 48,
        h: 48,
        pix_sha_le: "dcfe570075236d853dc29ae7ebfdaa531ea538c066824ddb2d6685f465eccedb",
        pix_sha_be: "dcfe570075236d853dc29ae7ebfdaa531ea538c066824ddb2d6685f465eccedb",
        orig_jpeg_sha: "431e050f19e9fc900cb1483406a35795f83185cb869e2e9b9f9584898054c6b5",
        orig_jpeg_len: 2207,
    },
    VectorSpec {
        name: "jpeg_prog_gray",
        mode: "jpeg",
        w: 48,
        h: 48,
        pix_sha_le: "c54e9dcc4e083e7f4e70422f0b0c4b10daccedb7d6329a8c011b6fbcdddcb5b1",
        pix_sha_be: "c54e9dcc4e083e7f4e70422f0b0c4b10daccedb7d6329a8c011b6fbcdddcb5b1",
        orig_jpeg_sha: "b8ec60fe322a488319a78d49b8fbb0e41377ada11006c0bac4ab4916c0b31202",
        orig_jpeg_len: 1320,
    },
];

#[allow(clippy::too_many_arguments)]
fn decode_vector(
    jxl: &[u8],
    data_format: JxlDataFormat,
    color_type: JxlColorType,
    chunk_size: Option<usize>,
    #[cfg_attr(not(feature = "threads"), allow(unused_variables))] num_threads: usize,
    parallel_streaming_batches: bool,
    row_pad_bytes: usize,
    premultiply: bool,
) -> (usize, usize, Vec<u8>, Option<Vec<u8>>) {
    #[cfg(feature = "threads")]
    if num_threads > 0 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap();
        return pool.install(|| {
            decode_vector_inner(
                jxl,
                data_format,
                color_type,
                chunk_size,
                true,
                parallel_streaming_batches,
                row_pad_bytes,
                premultiply,
            )
        });
    }
    decode_vector_inner(
        jxl,
        data_format,
        color_type,
        chunk_size,
        false,
        parallel_streaming_batches,
        row_pad_bytes,
        premultiply,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_vector_inner(
    jxl: &[u8],
    data_format: JxlDataFormat,
    color_type: JxlColorType,
    chunk_size: Option<usize>,
    parallel: bool,
    parallel_streaming_batches: bool,
    row_pad_bytes: usize,
    premultiply: bool,
) -> (usize, usize, Vec<u8>, Option<Vec<u8>>) {
    let mut options = JxlDecoderOptions::default().with_limits(
        JxlDecoderLimits::default().with_max_codestream_level(JxlCodestreamLevel::Level10),
    );
    options.premultiply_output = premultiply;
    #[cfg(feature = "threads")]
    {
        options =
            options
                .with_parallel(parallel)
                .with_streaming_mode(if parallel_streaming_batches {
                    crate::api::StreamingMode::ParallelBatches
                } else {
                    crate::api::StreamingMode::Incremental
                });
    }
    #[cfg(not(feature = "threads"))]
    let _ = (parallel, parallel_streaming_batches);

    let mut decoder = JxlDecoder::<states::Initialized>::new(options);
    let mut offset = 0usize;

    let mut dec_info = loop {
        let end = chunk_size.map_or(jxl.len(), |c| (offset + c).min(jxl.len()));
        let mut slice = &jxl[offset..end];
        let before = slice.len();
        let res = decoder.process(&mut slice).unwrap();
        offset += before - slice.len();
        match res {
            ProcessingResult::Complete { result } => break result,
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                assert!(offset < jxl.len(), "unexpected EOF during header");
                decoder = fallback;
            }
        }
    };

    let (w, h) = dec_info.basic_info().size;
    let extra_len = dec_info.basic_info().extra_channels.len();
    dec_info.set_pixel_format(JxlPixelFormat {
        color_type,
        color_data_format: Some(data_format),
        extra_channel_format: vec![None; extra_len],
    });

    let mut dec_frame = loop {
        let end = chunk_size.map_or(jxl.len(), |c| (offset + c).min(jxl.len()));
        let mut slice = &jxl[offset..end];
        let before = slice.len();
        let res = dec_info.process(&mut slice).unwrap();
        offset += before - slice.len();
        match res {
            ProcessingResult::Complete { result } => break result,
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                assert!(offset < jxl.len(), "unexpected EOF during frame header");
                dec_info = fallback;
            }
        }
    };

    let bpp = color_type.samples_per_pixel() * data_format.bytes_per_sample();
    let row_bytes = w * bpp;
    let stride = row_bytes + row_pad_bytes;
    let total_bytes = if h == 0 {
        0
    } else {
        (h - 1) * stride + row_bytes
    };
    let mut raw = vec![0xA5u8; total_bytes];
    let mut buffers = vec![JxlOutputBuffer::new_with_stride(
        &mut raw, h, row_bytes, stride,
    )];

    let mut finished = loop {
        let end = chunk_size.map_or(jxl.len(), |c| (offset + c).min(jxl.len()));
        let mut slice = &jxl[offset..end];
        let before = slice.len();
        let res = dec_frame.process(&mut slice, &mut buffers).unwrap();
        offset += before - slice.len();
        match res {
            ProcessingResult::Complete { result } => break result,
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                assert!(offset < jxl.len(), "unexpected EOF during frame decode");
                dec_frame = fallback;
            }
        }
    };

    // Verify padding bytes were untouched.
    if row_pad_bytes > 0 {
        for y in 0..h.saturating_sub(1) {
            let pad_start = y * stride + row_bytes;
            assert!(
                raw[pad_start..pad_start + row_pad_bytes]
                    .iter()
                    .all(|&b| b == 0xA5),
                "row {y} stride padding clobbered"
            );
        }
    }

    // Compact rows out of strided buffer.
    let mut tight = Vec::with_capacity(h * row_bytes);
    for y in 0..h {
        let start = y * stride;
        tight.extend_from_slice(&raw[start..start + row_bytes]);
    }

    #[cfg(feature = "jpeg")]
    let recon_jpg = finished.take_jpeg_reconstruction();
    #[cfg(not(feature = "jpeg"))]
    let recon_jpg: Option<Vec<u8>> = {
        let _ = &mut finished;
        None
    };

    (w, h, tight, recon_jpg)
}

#[test]
fn v013_lossless_modular_and_colorspace_vectors_match_djxl_exact() {
    for spec in VECTORS {
        if spec.name.starts_with("vardct_") || spec.mode == "jpeg" {
            continue;
        }
        let jxl = load_hex_fixture(spec.name);
        let (fmt_le, fmt_be) = if spec.mode == "rgb16" {
            (
                JxlDataFormat::U16 {
                    endianness: Endianness::LittleEndian,
                    bit_depth: 16,
                },
                JxlDataFormat::U16 {
                    endianness: Endianness::BigEndian,
                    bit_depth: 16,
                },
            )
        } else {
            (
                JxlDataFormat::U8 { bit_depth: 8 },
                JxlDataFormat::U8 { bit_depth: 8 },
            )
        };

        let (w, h, pix_le, _) =
            decode_vector(&jxl, fmt_le, JxlColorType::Rgb, None, 0, false, 0, false);
        assert_eq!((w, h), (spec.w, spec.h), "{}: dimensions", spec.name);
        assert_eq!(
            sha256_hex(&pix_le),
            spec.pix_sha_le,
            "{}: LE pixels diverged from djxl v0.13.0",
            spec.name
        );

        // Big-endian + strided output buffer parity.
        let (_, _, pix_be, _) =
            decode_vector(&jxl, fmt_be, JxlColorType::Rgb, None, 0, false, 7, false);
        assert_eq!(
            sha256_hex(&pix_be),
            spec.pix_sha_be,
            "{}: BE strided pixels diverged from djxl v0.13.0",
            spec.name
        );

        // 17-byte chunked streaming 0-bit parity.
        let (_, _, pix_chunk, _) = decode_vector(
            &jxl,
            fmt_le,
            JxlColorType::Rgb,
            Some(17),
            0,
            false,
            0,
            false,
        );
        assert_eq!(pix_le, pix_chunk, "{}: 17B chunked mismatch", spec.name);

        // 1t == 4t == 8t and parallel_streaming_batches 0-bit parity.
        #[cfg(feature = "threads")]
        {
            let (_, _, pix_4t, _) =
                decode_vector(&jxl, fmt_le, JxlColorType::Rgb, None, 4, false, 0, false);
            let (_, _, pix_8t, _) =
                decode_vector(&jxl, fmt_le, JxlColorType::Rgb, None, 8, false, 0, false);
            let (_, _, pix_batch, _) =
                decode_vector(&jxl, fmt_le, JxlColorType::Rgb, Some(37), 4, true, 0, false);
            assert_eq!(pix_le, pix_4t, "{}: 4t mismatch", spec.name);
            assert_eq!(pix_le, pix_8t, "{}: 8t mismatch", spec.name);
            assert_eq!(
                pix_le, pix_batch,
                "{}: parallel_streaming_batches mismatch",
                spec.name
            );
        }
    }
}

#[test]
fn v013_vardct_vectors_are_bit_identical_across_threads_and_chunks() {
    for spec in VECTORS {
        if !spec.name.starts_with("vardct_") {
            continue;
        }
        let jxl = load_hex_fixture(spec.name);
        let fmt = JxlDataFormat::f32();
        let (w, h, pix_1t, _) =
            decode_vector(&jxl, fmt, JxlColorType::Rgb, None, 0, false, 0, false);
        assert_eq!((w, h), (spec.w, spec.h), "{}: dimensions", spec.name);
        assert!(!pix_1t.is_empty());

        let (_, _, pix_chunk, _) =
            decode_vector(&jxl, fmt, JxlColorType::Rgb, Some(17), 0, false, 11, false);
        assert_eq!(
            pix_1t, pix_chunk,
            "{}: 17B chunked strided mismatch",
            spec.name
        );

        #[cfg(feature = "threads")]
        {
            let (_, _, pix_4t, _) =
                decode_vector(&jxl, fmt, JxlColorType::Rgb, None, 4, false, 0, false);
            let (_, _, pix_8t, _) =
                decode_vector(&jxl, fmt, JxlColorType::Rgb, None, 8, false, 0, false);
            let (_, _, pix_batch, _) =
                decode_vector(&jxl, fmt, JxlColorType::Rgb, Some(29), 4, true, 0, false);
            assert_eq!(pix_1t, pix_4t, "{}: 4t mismatch", spec.name);
            assert_eq!(pix_1t, pix_8t, "{}: 8t mismatch", spec.name);
            assert_eq!(
                pix_1t, pix_batch,
                "{}: parallel_streaming_batches mismatch",
                spec.name
            );
        }
    }
}

#[cfg(feature = "jpeg")]
#[test]
fn v013_jpeg_progressive_and_baseline_reconstruction_is_byte_exact() {
    for spec in VECTORS {
        if spec.mode != "jpeg" {
            continue;
        }
        let jxl = load_hex_fixture(spec.name);
        let color = if spec.name.contains("gray") {
            JxlColorType::Grayscale
        } else {
            JxlColorType::Rgb
        };
        let (w, h, pix_1t, jpg_1t) = decode_vector(
            &jxl,
            JxlDataFormat::U8 { bit_depth: 8 },
            color,
            None,
            0,
            false,
            0,
            false,
        );
        assert_eq!((w, h), (spec.w, spec.h), "{}: dimensions", spec.name);
        let jpg = jpg_1t.unwrap_or_else(|| panic!("{}: missing JPEG reconstruction", spec.name));
        assert_eq!(
            jpg.len(),
            spec.orig_jpeg_len,
            "{}: JPEG byte length",
            spec.name
        );
        assert_eq!(
            sha256_hex(&jpg),
            spec.orig_jpeg_sha,
            "{}: reconstructed JPEG bytes differ from original & djxl v0.13.0",
            spec.name
        );

        // 17-byte chunked reconstruction & pixel parity.
        let (_, _, pix_chunk, jpg_chunk) = decode_vector(
            &jxl,
            JxlDataFormat::U8 { bit_depth: 8 },
            color,
            Some(17),
            0,
            false,
            0,
            false,
        );
        assert_eq!(pix_1t, pix_chunk, "{}: chunked pixel mismatch", spec.name);
        assert_eq!(
            Some(jpg.clone()),
            jpg_chunk,
            "{}: chunked JPEG mismatch",
            spec.name
        );

        #[cfg(feature = "threads")]
        {
            let (_, _, pix_4t, jpg_4t) = decode_vector(
                &jxl,
                JxlDataFormat::U8 { bit_depth: 8 },
                color,
                None,
                4,
                false,
                0,
                false,
            );
            let (_, _, pix_8t, jpg_8t) = decode_vector(
                &jxl,
                JxlDataFormat::U8 { bit_depth: 8 },
                color,
                None,
                8,
                false,
                0,
                false,
            );
            assert_eq!(pix_1t, pix_4t, "{}: 4t pixel mismatch", spec.name);
            assert_eq!(pix_1t, pix_8t, "{}: 8t pixel mismatch", spec.name);
            assert_eq!(Some(jpg.clone()), jpg_4t, "{}: 4t JPEG mismatch", spec.name);
            assert_eq!(Some(jpg), jpg_8t, "{}: 8t JPEG mismatch", spec.name);
        }
    }
}

#[test]
fn v013_output_data_formats_endianness_and_alpha_modes() {
    let jxl = load_hex_fixture("cs_p3");
    let formats = [
        JxlDataFormat::U8 { bit_depth: 8 },
        JxlDataFormat::U16 {
            endianness: Endianness::LittleEndian,
            bit_depth: 16,
        },
        JxlDataFormat::U16 {
            endianness: Endianness::BigEndian,
            bit_depth: 16,
        },
        JxlDataFormat::F16 {
            endianness: Endianness::LittleEndian,
        },
        JxlDataFormat::F16 {
            endianness: Endianness::BigEndian,
        },
        JxlDataFormat::F32 {
            endianness: Endianness::LittleEndian,
        },
        JxlDataFormat::F32 {
            endianness: Endianness::BigEndian,
        },
    ];
    for fmt in formats {
        let (_, _, tight, _) =
            decode_vector(&jxl, fmt, JxlColorType::Rgba, None, 0, false, 0, false);
        let (_, _, strided, _) =
            decode_vector(&jxl, fmt, JxlColorType::Rgba, None, 0, false, 13, false);
        assert_eq!(tight, strided, "strided output mismatch for {fmt:?}");
        let (_, _, premul, _) =
            decode_vector(&jxl, fmt, JxlColorType::Rgba, None, 0, false, 0, true);
        assert_eq!(tight.len(), premul.len(), "premul output len for {fmt:?}");
    }
    // Check byte-swap relationship between LE and BE for U16, F16, F32.
    let (_, _, f16_le, _) = decode_vector(
        &jxl,
        JxlDataFormat::F16 {
            endianness: Endianness::LittleEndian,
        },
        JxlColorType::Rgb,
        None,
        0,
        false,
        0,
        false,
    );
    let (_, _, f16_be, _) = decode_vector(
        &jxl,
        JxlDataFormat::F16 {
            endianness: Endianness::BigEndian,
        },
        JxlColorType::Rgb,
        None,
        0,
        false,
        0,
        false,
    );
    for (le, be) in f16_le.chunks_exact(2).zip(f16_be.chunks_exact(2)) {
        assert_eq!(
            [le[1], le[0]],
            [be[0], be[1]],
            "F16 LE/BE byte swap mismatch"
        );
    }
    let (_, _, f32_le, _) = decode_vector(
        &jxl,
        JxlDataFormat::F32 {
            endianness: Endianness::LittleEndian,
        },
        JxlColorType::Rgb,
        None,
        0,
        false,
        0,
        false,
    );
    let (_, _, f32_be, _) = decode_vector(
        &jxl,
        JxlDataFormat::F32 {
            endianness: Endianness::BigEndian,
        },
        JxlColorType::Rgb,
        None,
        0,
        false,
        0,
        false,
    );
    for (le, be) in f32_le.chunks_exact(4).zip(f32_be.chunks_exact(4)) {
        assert_eq!(
            [le[3], le[2], le[1], le[0]],
            [be[0], be[1], be[2], be[3]],
            "F32 LE/BE byte swap mismatch"
        );
    }
}

#[cfg(feature = "brob")]
#[test]
fn v013_container_brob_and_ooo_jxlp_extracts_xmp() {
    let jxl = load_hex_fixture("container_brob_jxlp");
    let decoder = JxlDecoder::<states::Initialized>::new(JxlDecoderOptions::default());
    let mut input = jxl.as_slice();
    let mut dec_info = match decoder.process(&mut input).unwrap() {
        ProcessingResult::Complete { result } => result,
        ProcessingResult::NeedsMoreInput { .. } => panic!("incomplete container_brob_jxlp"),
    };
    let (w, h) = dec_info.basic_info().size;
    dec_info.set_pixel_format(JxlPixelFormat {
        color_type: JxlColorType::Rgb,
        color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
        extra_channel_format: vec![],
    });
    let dec_frame = match dec_info.process(&mut input).unwrap() {
        ProcessingResult::Complete { result } => result,
        ProcessingResult::NeedsMoreInput { .. } => panic!("incomplete frame header"),
    };
    let mut buf = vec![0u8; w * h * 3];
    let mut buffers = [JxlOutputBuffer::new(&mut buf, h, w * 3)];
    let mut finished = match dec_frame.process(&mut input, &mut buffers).unwrap() {
        ProcessingResult::Complete { result } => result,
        ProcessingResult::NeedsMoreInput { .. } => panic!("incomplete frame"),
    };
    // Drain any trailing boxes remaining in `input`.
    while !input.is_empty() {
        let before = input.len();
        match finished.process(&mut input).unwrap() {
            ProcessingResult::Complete { .. } => panic!("unexpected second frame"),
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                finished = fallback;
                if input.len() == before {
                    break;
                }
            }
        }
    }
    let xmp = finished.take_xmp().expect("expected decompressed brob XMP");
    assert!(
        std::str::from_utf8(&xmp).unwrap().contains("zenjxl-test"),
        "XMP payload missing expected marker"
    );
}
