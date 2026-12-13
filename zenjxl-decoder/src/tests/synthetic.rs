// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Tests using synthetic JXL images generated with cjxl.
//!
//! These small images are designed to exercise specific code paths
//! that may have low coverage from other test suites.

use crate::api::{
    JxlColorType, JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer, JxlPixelFormat,
    ProcessingResult, states,
};

fn decode_synthetic_pixels(
    data: &[u8],
    chunk_size: Option<usize>,
    #[cfg_attr(not(feature = "threads"), allow(unused_variables))] num_threads: usize,
) -> Result<(usize, usize, Vec<u8>), String> {
    // Feature fixtures include streams requiring Level 10 Modular buffers.
    #[cfg_attr(not(feature = "threads"), allow(unused_mut))]
    let mut options = JxlDecoderOptions::default().with_limits(
        crate::api::JxlDecoderLimits::default()
            .with_max_codestream_level(crate::api::JxlCodestreamLevel::Level10),
    );
    #[cfg(feature = "threads")]
    {
        options = options.with_parallel(num_threads > 0);
    }

    let mut decoder = JxlDecoder::<states::Initialized>::new(options);
    let mut offset = 0usize;

    let mut dec_info = loop {
        let end = chunk_size.map_or(data.len(), |c| (offset + c).min(data.len()));
        let mut slice = &data[offset..end];
        let before = slice.len();
        let res = decoder.process(&mut slice).map_err(|e| format!("{e:?}"))?;
        offset += before - slice.len();
        match res {
            ProcessingResult::Complete { result } => break result,
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                if offset >= data.len() {
                    return Err("Unexpected end of input during header".to_string());
                }
                decoder = fallback;
            }
        }
    };

    let info = dec_info.basic_info().clone();
    let (w, h) = info.size;
    let color_type = if info.uses_original_profile && info.extra_channels.is_empty() {
        JxlColorType::Rgb
    } else {
        JxlColorType::Rgba
    };
    dec_info.set_pixel_format(JxlPixelFormat {
        color_type,
        color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
        extra_channel_format: vec![None; info.extra_channels.len()],
    });

    let mut dec_frame = loop {
        let end = chunk_size.map_or(data.len(), |c| (offset + c).min(data.len()));
        let mut slice = &data[offset..end];
        let before = slice.len();
        let res = dec_info.process(&mut slice).map_err(|e| format!("{e:?}"))?;
        offset += before - slice.len();
        match res {
            ProcessingResult::Complete { result } => break result,
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                if offset >= data.len() {
                    return Err("Unexpected end of input during frame header".to_string());
                }
                dec_info = fallback;
            }
        }
    };

    let row_bytes = w * color_type.samples_per_pixel();
    let mut pixels = vec![0u8; h * row_bytes];
    let mut buffers = [JxlOutputBuffer::new(&mut pixels, h, row_bytes)];

    loop {
        let end = chunk_size.map_or(data.len(), |c| (offset + c).min(data.len()));
        let mut slice = &data[offset..end];
        let before = slice.len();
        let res = dec_frame
            .process(&mut slice, &mut buffers)
            .map_err(|e| format!("{e:?}"))?;
        offset += before - slice.len();
        match res {
            ProcessingResult::Complete { .. } => return Ok((w, h, pixels)),
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                if offset >= data.len() {
                    return Err("Unexpected end of input during frame decode".to_string());
                }
                dec_frame = fallback;
            }
        }
    }
}

fn decode_synthetic(name: &str) -> Result<(usize, usize), String> {
    let path = format!(
        "{}/resources/test/synthetic/{}.jxl",
        env!("CARGO_MANIFEST_DIR"),
        name
    );
    let data = std::fs::read(&path).map_err(|e| format!("Failed to read {}: {}", path, e))?;

    let (w, h, pix_1t) = decode_synthetic_pixels(&data, None, 0)?;
    let (_, _, pix_chunk) = decode_synthetic_pixels(&data, Some(17), 0)?;
    if pix_1t != pix_chunk {
        return Err(format!("{name}: 17B chunked pixel mismatch"));
    }
    #[cfg(feature = "threads")]
    {
        let (_, _, pix_4t) = decode_synthetic_pixels(&data, None, 4)?;
        if pix_1t != pix_4t {
            return Err(format!("{name}: 4-thread pixel mismatch"));
        }
    }
    Ok((w, h))
}

macro_rules! synthetic_test {
    ($name:ident, $file:literal) => {
        #[test]
        fn $name() {
            match decode_synthetic($file) {
                Ok((w, h)) => {
                    eprintln!("PASS: {} decoded {}x{}", $file, w, h);
                }
                Err(e) => panic!("FAIL: {} - {}", $file, e),
            }
        }
    };
}

// === Color Encoding Tests ===
synthetic_test!(test_colorspace_srgb, "colorspace_srgb");
synthetic_test!(test_tf_srgb_q90, "tf_srgb_q90");

// === Bit Depth Tests ===
synthetic_test!(test_synth_8bit, "synth_8bit");
synthetic_test!(test_synth_16bit, "synth_16bit");
synthetic_test!(test_synth_8bit_gray, "synth_8bit_gray");
synthetic_test!(test_synth_16bit_gray, "synth_16bit_gray");

// === Palette Tests ===
synthetic_test!(test_palette_indexed, "palette_indexed");
synthetic_test!(test_palette_small, "palette_small");
synthetic_test!(test_palette_forced, "palette_forced");
synthetic_test!(test_palette_lossy, "palette_lossy");

// === Container Tests ===
synthetic_test!(test_container_bare, "container_bare");
synthetic_test!(test_container_forced_on, "container_forced_on");

// === Modular Predictor Tests ===
synthetic_test!(test_predictor_zero, "predictor_zero");
synthetic_test!(test_predictor_left, "predictor_left");
synthetic_test!(test_predictor_top, "predictor_top");
synthetic_test!(test_predictor_select, "predictor_select");
synthetic_test!(test_predictor_gradient, "predictor_gradient");
synthetic_test!(test_predictor_weighted, "predictor_weighted");

// === Alpha Channel Tests ===
synthetic_test!(test_alpha_rgba, "alpha_rgba");
synthetic_test!(test_alpha_gray, "alpha_gray");
synthetic_test!(test_alpha_16bit, "alpha_16bit");

// === Group Size Tests ===
synthetic_test!(test_group_128, "group_128");
synthetic_test!(test_group_256, "group_256");
synthetic_test!(test_group_512, "group_512");
synthetic_test!(test_group_1024, "group_1024");

// === VarDCT Tests ===
synthetic_test!(test_vardct_q50, "vardct_q50");
synthetic_test!(test_vardct_q90, "vardct_q90");
synthetic_test!(test_vardct_effort1, "vardct_effort1");
synthetic_test!(test_vardct_effort9, "vardct_effort9");

// === Squeeze Transform Tests ===
synthetic_test!(test_squeeze_default, "squeeze_default");
