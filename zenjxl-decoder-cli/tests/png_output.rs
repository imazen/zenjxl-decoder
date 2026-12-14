// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! PNG/APNG output is read back by an independent decoder (the `png` crate)
//! and compared exactly with the decoder's own frames.
//!
//! APNG frames are composited here from the decoded frame rectangles and
//! their fcTL dispose/blend operations (APNG specification, "Frame
//! composition"). Stills must keep their colour type; animation frames may be
//! widened to RGB/RGBA by the writer, so values are compared per sample after
//! the same widening.
//!
//! Regression: the previous writer streamed APNG data through `png` 0.18.1's
//! `StreamWriter`, which put a sequence number into every IDAT chunk, so no
//! independent decoder could read an animated file.

use jxl::api::{JxlCodestreamLevel, JxlDecoderOptions};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use zenjxl_decoder_cli::cms::Lcms2Cms;
use zenjxl_decoder_cli::dec::{DecodeOutput, OutputDataType, decode_frames};
use zenjxl_decoder_cli::enc::png::to_png;

fn fixture(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("zenjxl-decoder/resources/test")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path
}

fn decode(name: &str, bits: usize) -> DecodeOutput {
    let data = std::fs::read(fixture(name)).unwrap();
    let options = JxlDecoderOptions::default()
        .with_limits(
            jxl::api::JxlDecoderLimits::default()
                .with_max_codestream_level(JxlCodestreamLevel::Level10),
        )
        .with_cms(Box::new(Lcms2Cms));
    let (output, _) = decode_frames(
        &mut data.as_slice(),
        options,
        Some(bits),
        None,
        &[OutputDataType::U8, OutputDataType::U16],
        true,
        false,
        None,
        false,
    )
    .unwrap();
    output
}

/// Interleaved samples of each decoded frame, as integers.
fn source_frames(output: &DecodeOutput) -> (usize, Vec<Vec<u32>>) {
    let (width, height) = output.size;
    let channels = output.frames[0].color_type.samples_per_pixel();
    let sixteen = output.data_type == OutputDataType::U16;
    let frames = output
        .frames
        .iter()
        .map(|frame| {
            let image = &frame.channels[0];
            let mut out = Vec::with_capacity(width * height * channels);
            for y in 0..height {
                let row = image.row(y);
                if sixteen {
                    for s in row[..width * channels * 2].chunks_exact(2) {
                        out.push(u32::from(u16::from_ne_bytes([s[0], s[1]])));
                    }
                } else {
                    out.extend(row[..width * channels].iter().map(|&v| u32::from(v)));
                }
            }
            out
        })
        .collect();
    (channels, frames)
}

struct ReadBack {
    color_type: png::ColorType,
    bit_depth: png::BitDepth,
    channels: usize,
    frames: Vec<Vec<u32>>,
}

fn samples(buf: &[u8], bit_depth: png::BitDepth) -> Vec<u32> {
    match bit_depth {
        png::BitDepth::Sixteen => buf
            .chunks_exact(2)
            .map(|s| u32::from(u16::from_be_bytes([s[0], s[1]])))
            .collect(),
        png::BitDepth::Eight => buf.iter().map(|&v| u32::from(v)).collect(),
        other => panic!("unexpected bit depth {other:?}"),
    }
}

/// Decode every frame with the `png` crate and composite APNG frames onto
/// the canvas.
fn read_back(encoded: &[u8]) -> ReadBack {
    let mut decoder = png::Decoder::new(Cursor::new(encoded));
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().unwrap();
    let info = reader.info();
    let (width, height) = (info.width as usize, info.height as usize);
    let (color_type, bit_depth) = (info.color_type, info.bit_depth);
    let channels = color_type.samples();
    let max = if bit_depth == png::BitDepth::Sixteen {
        65535.0
    } else {
        255.0
    };
    let num_frames = info.animation_control.map_or(1, |a| a.num_frames as usize);
    let default_is_frame = info.frame_control.is_some();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];

    let mut canvas = vec![0u32; width * height * channels];
    let mut frames = Vec::new();
    if !default_is_frame && info.animation_control.is_some() {
        // Hidden default image: not part of the animation.
        reader.next_frame(&mut buf).unwrap();
    }
    for _ in 0..num_frames {
        let out = reader.next_frame(&mut buf).unwrap();
        let data = samples(&buf[..out.buffer_size()], bit_depth);
        let Some(fc) = reader.info().frame_control else {
            frames.push(data);
            break;
        };
        let (fx, fy) = (fc.x_offset as usize, fc.y_offset as usize);
        let (fw, fh) = (fc.width as usize, fc.height as usize);
        let saved = canvas.clone();
        let has_alpha = matches!(
            color_type,
            png::ColorType::Rgba | png::ColorType::GrayscaleAlpha
        );
        for y in 0..fh {
            for x in 0..fw {
                let src = &data[(y * fw + x) * channels..][..channels];
                let at = ((fy + y) * width + fx + x) * channels;
                let dst = &mut canvas[at..at + channels];
                if fc.blend_op == png::BlendOp::Source || !has_alpha {
                    dst.copy_from_slice(src);
                    continue;
                }
                let sa = f64::from(src[channels - 1]) / max;
                let da = f64::from(dst[channels - 1]) / max;
                let oa = sa + da * (1.0 - sa);
                for c in 0..channels - 1 {
                    let v = if oa > 0.0 {
                        (f64::from(src[c]) * sa + f64::from(dst[c]) * da * (1.0 - sa)) / oa
                    } else {
                        0.0
                    };
                    dst[c] = v.round() as u32;
                }
                dst[channels - 1] = (oa * max).round() as u32;
            }
        }
        frames.push(canvas.clone());
        match fc.dispose_op {
            png::DisposeOp::None => {}
            png::DisposeOp::Background => {
                for y in 0..fh {
                    let at = ((fy + y) * width + fx) * channels;
                    canvas[at..at + fw * channels].fill(0);
                }
            }
            png::DisposeOp::Previous => canvas = saved,
        }
    }
    ReadBack {
        color_type,
        bit_depth,
        channels,
        frames,
    }
}

/// Widen interleaved gray/gray+alpha/RGB samples to the written layout.
fn widen(src: &[u32], from: usize, to: usize, max: u32) -> Vec<u32> {
    if from == to {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(src.len() / from * to);
    for px in src.chunks_exact(from) {
        let (color, alpha) = match from {
            1 => ([px[0]; 3], max),
            2 => ([px[0]; 3], px[1]),
            3 => ([px[0], px[1], px[2]], max),
            _ => unreachable!(),
        };
        match to {
            3 => out.extend_from_slice(&color),
            4 => out.extend_from_slice(&[color[0], color[1], color[2], alpha]),
            _ => panic!("unexpected widening {from} -> {to}"),
        }
    }
    out
}

fn check(name: &str, bits: usize) {
    let output = decode(name, bits);
    let mut encoded = Vec::new();
    to_png(&output, &mut encoded, None).unwrap();
    let back = read_back(&encoded);
    let (channels, source) = source_frames(&output);

    let expected_depth = if bits == 16 {
        png::BitDepth::Sixteen
    } else {
        png::BitDepth::Eight
    };
    assert_eq!(back.bit_depth, expected_depth, "{name}: bit depth");
    assert_eq!(back.frames.len(), source.len(), "{name}: frame count");
    if source.len() == 1 {
        assert_eq!(back.channels, channels, "{name}: still colour type");
    }
    let max = if bits == 16 { 65535 } else { 255 };
    for (i, (got, want)) in back.frames.iter().zip(&source).enumerate() {
        let want = widen(want, channels, back.channels, max);
        let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(
            differing,
            0,
            "{name} ({bits}-bit, {:?}): frame {i} differs in {differing} of {} samples",
            back.color_type,
            want.len()
        );
    }
}

#[test]
fn animated_png_reads_back_exactly() {
    for bits in [8, 16] {
        check("conformance_test_images/animation_newtons_cradle.jxl", bits);
        check("conformance_test_images/animation_icos4d_5.jxl", bits);
        check("conformance_test_images/animation_spline_5.jxl", bits);
    }
}

#[test]
fn still_png_keeps_colour_type_and_samples() {
    for bits in [8, 16] {
        check("conformance_test_images/bicycles.jxl", bits);
        check("conformance_test_images/alpha_triangles.jxl", bits);
        check("gray_alpha_lossless.jxl", bits);
        check("grayscale_patches_modular.jxl", bits);
    }
}

#[test]
fn colour_chunks_follow_the_output_profile() {
    let chunks = |name: &str| {
        let mut encoded = Vec::new();
        to_png(&decode(name, 8), &mut encoded, None).unwrap();
        let mut p = 8;
        let mut found = Vec::new();
        while p < encoded.len() {
            let len = u32::from_be_bytes(encoded[p..p + 4].try_into().unwrap()) as usize;
            let tag = String::from_utf8_lossy(&encoded[p + 4..p + 8]).into_owned();
            if tag == "cICP" {
                found.push(format!("cICP{:?}", &encoded[p + 8..p + 12]));
            } else if tag != "IDAT" && tag != "fdAT" && tag != "fcTL" {
                found.push(tag);
            }
            p += 12 + len;
        }
        found.dedup();
        found
    };
    // sRGB: cICP (BT.709 primaries, sRGB transfer, RGB, full range) only.
    assert_eq!(
        chunks("conformance_test_images/bicycles.jxl"),
        ["IHDR", "cICP[1, 13, 0, 1]", "IEND"]
    );
    // Gamma 0.45455 has no H.273 code point: ICC only.
    assert_eq!(
        chunks("conformance_test_images/lz77_flower.jxl"),
        ["IHDR", "iCCP", "IEND"]
    );
    // An embedded gray ICC profile is written as iCCP on a gray PNG.
    assert_eq!(
        chunks("small_grayscale_patches_modular_with_icc.jxl"),
        ["IHDR", "iCCP", "IEND"]
    );
}
