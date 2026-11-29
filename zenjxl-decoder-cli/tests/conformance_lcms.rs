// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! libjxl/conformance checks with LCMS, including the ones the upstream
//! runner skips in its `--lax` mode.
//!
//! Decoding uses the CLI's lcms2 provider (as djxl does). When the decoded
//! colour profile differs from `reference.icc` and the case is not lossless,
//! the decoded colour is converted to the reference profile with lcms2 using
//! the settings of upstream `scripts/lcms2.py` (f64 samples, perceptual
//! intent, default flags), and samples are compared without clamping. Per
//! case this also checks:
//!
//! - header metadata against `test.json` (frame names and count, tone
//!   mapping, extra-channel types, bits per sample, colour exponent bits);
//! - `original.icc` byte for byte when the codestream embeds an ICC profile
//!   (a profile synthesized from an enumerated colour encoding has no
//!   normative byte layout in ISO/IEC 18181-1);
//! - `reconstructed.jpg` byte for byte when present.
//!
//! `main_level5.txt` entries decode at Level 5, except the two that clear
//! `modular_16bit_buffers` (ISO/IEC 18181-1 Annex M, Table M.1 permits that
//! only at Level 10; their Level 5 refusal is a library test). Entries only
//! in `main_level10.txt` decode at Level 10.
//!
//! Requires the conformance data: `just conformance-data <dir>` and then
//! `CONFORMANCE_PATH=<dir> just conformance-lcms`. The test is ignored by
//! default and fails, rather than skipping, when the data is missing.

use jxl::api::{
    JxlBitDepth, JxlCodestreamLevel, JxlColorProfile, JxlColorType, JxlDataFormat, JxlDecoder,
    JxlDecoderOptions, JxlOutputBuffer, JxlPixelFormat, ProcessingResult, states,
};
use lcms2::{Intent, PixelFormat, Profile, Transform};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use zenjxl_decoder_cli::cms::Lcms2Cms;

/// Cases whose `original.icc`, `reconstructed.jpg` and LCMS colour
/// conversion were exercised (reported, so a silently skipped check shows).
static ICC_CHECKED: AtomicUsize = AtomicUsize::new(0);
static JPEG_CHECKED: AtomicUsize = AtomicUsize::new(0);
static CONVERTED: AtomicUsize = AtomicUsize::new(0);

/// See the module documentation (Annex M, Table M.1).
const LEVEL5_LISTED_REQUIRING_LEVEL10: &[&str] = &["spot", "mul_no_extra_channels"];

fn testcases_dir() -> PathBuf {
    let root = std::env::var_os("CONFORMANCE_PATH").expect(
        "CONFORMANCE_PATH must name a libjxl/conformance checkout with its objects \
         downloaded (just conformance-data <dir>)",
    );
    let dir = PathBuf::from(root).join("testcases");
    assert!(dir.is_dir(), "{} is not a directory", dir.display());
    dir
}

fn corpus_list(dir: &Path, list: &str) -> Vec<String> {
    std::fs::read_to_string(dir.join(list))
        .unwrap_or_else(|e| panic!("{list}: {e}"))
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect()
}

fn cases() -> Vec<(PathBuf, JxlCodestreamLevel)> {
    let dir = testcases_dir();
    let mut out: Vec<(String, JxlCodestreamLevel)> = Vec::new();
    for name in corpus_list(&dir, "main_level5.txt") {
        let level = if LEVEL5_LISTED_REQUIRING_LEVEL10.contains(&name.as_str()) {
            JxlCodestreamLevel::Level10
        } else {
            JxlCodestreamLevel::Level5
        };
        out.push((name, level));
    }
    for name in corpus_list(&dir, "main_level10.txt") {
        if !out.iter().any(|(n, _)| *n == name) {
            out.push((name, JxlCodestreamLevel::Level10));
        }
    }
    out.into_iter()
        .map(|(name, level)| (dir.join(name), level))
        .collect()
}

fn read_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&data[..6], b"\x93NUMPY", "{}", path.display());
    let (len, start) = match data[6] {
        1 => (u16::from_le_bytes([data[8], data[9]]) as usize, 10),
        _ => (
            u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize,
            12,
        ),
    };
    let header = std::str::from_utf8(&data[start..start + len]).unwrap();
    assert!(header.contains("'<f4'"), "unsupported dtype: {header}");
    assert!(header.contains("'fortran_order': False"), "{header}");
    let shape_at = header.find("'shape': (").unwrap() + "'shape': (".len();
    let shape_end = shape_at + header[shape_at..].find(')').unwrap();
    let shape: Vec<usize> = header[shape_at..shape_end]
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let count: usize = shape.iter().product();
    let body = &data[start + len..];
    assert_eq!(body.len(), count * 4, "{}", path.display());
    let values = body
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    (shape, values)
}

struct Decoded {
    width: usize,
    height: usize,
    channels: usize,
    color_channels: usize,
    /// Interleaved [colour..., extra channels...] per pixel, per frame.
    frames: Vec<Vec<f32>>,
    frame_names: Vec<String>,
    output_icc: Vec<u8>,
    embedded_icc: Option<Vec<u8>>,
    metadata: serde_json::Value,
}

fn decode(path: &Path, level: JxlCodestreamLevel) -> Result<Decoded, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut input = data.as_slice();
    let mut options = JxlDecoderOptions::default();
    options.limits.max_codestream_level = level;
    options.render_spot_colors = false;
    options.cms = Some(Box::new(Lcms2Cms));
    let mut decoder = JxlDecoder::<states::Initialized>::new(options);
    let mut with_info = loop {
        match decoder
            .process(&mut input)
            .map_err(|e| format!("header: {e:?}"))?
        {
            ProcessingResult::Complete { result } => break result,
            ProcessingResult::NeedsMoreInput { fallback, .. } => decoder = fallback,
        }
    };

    let info = with_info.basic_info().clone();
    let (width, height) = info.size;
    let gray = matches!(
        with_info.current_pixel_format().color_type,
        JxlColorType::Grayscale | JxlColorType::GrayscaleAlpha
    );
    let color_type = if gray {
        JxlColorType::Grayscale
    } else {
        JxlColorType::Rgb
    };
    let color_channels = color_type.samples_per_pixel();
    let num_ec = info.extra_channels.len();
    // As djxl's numpy output: CMYK stays in its embedded profile (CMY in the
    // colour channels, K in the Black extra channel), matching reference.icc.
    if with_info.embedded_color_profile().is_cmyk() {
        let embedded = with_info.embedded_color_profile().clone();
        with_info
            .set_output_color_profile(embedded)
            .map_err(|e| format!("CMYK output profile: {e:?}"))?;
    }
    with_info.set_pixel_format(JxlPixelFormat {
        color_type,
        color_data_format: Some(JxlDataFormat::f32()),
        extra_channel_format: vec![Some(JxlDataFormat::f32()); num_ec],
    });

    let output_icc = with_info
        .output_color_profile()
        .try_as_icc()
        .ok_or("output profile has no ICC representation")?
        .into_owned();
    let embedded_icc = match with_info.embedded_color_profile() {
        JxlColorProfile::Icc(bytes) => Some(bytes.clone()),
        JxlColorProfile::Simple(_) => None,
    };

    let (bits, exp_bits) = match info.bit_depth {
        JxlBitDepth::Int { bits_per_sample } => (bits_per_sample, 0),
        JxlBitDepth::Float {
            bits_per_sample,
            exponent_bits_per_sample,
        } => (bits_per_sample, exponent_bits_per_sample),
    };
    let mut bits_per_sample = vec![bits];
    let mut exp_bits_per_sample = vec![exp_bits];
    for (i, ec) in info.extra_channels.iter().enumerate() {
        bits_per_sample.push(ec.bits_per_sample);
        let exp = match with_info.extra_channel_details(i).map(|d| d.bit_depth) {
            Some(JxlBitDepth::Float {
                exponent_bits_per_sample,
                ..
            }) => exponent_bits_per_sample,
            _ => 0,
        };
        exp_bits_per_sample.push(exp);
    }
    let tm = &info.tone_mapping;
    let mut metadata = serde_json::json!({
        "intensity_target": tm.intensity_target,
        "min_nits": tm.min_nits,
        "relative_to_max_display": u8::from(tm.relative_to_max_display),
        "linear_below": tm.linear_below,
        "extra_channel_type": info
            .extra_channels
            .iter()
            .map(|e| format!("{:?}", e.ec_type))
            .collect::<Vec<_>>(),
        "bits_per_sample": bits_per_sample,
        "exp_bits_per_sample": exp_bits_per_sample,
    });

    let mut frames = Vec::new();
    let mut frame_names = Vec::new();
    loop {
        let mut with_frame = loop {
            match with_info
                .process(&mut input)
                .map_err(|e| format!("frame header: {e:?}"))?
            {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => with_info = fallback,
            }
        };
        frame_names.push(with_frame.frame_header().name);

        let color_row = width * color_channels * 4;
        let mut color = vec![0u8; color_row * height];
        let mut extra: Vec<Vec<u8>> = (0..num_ec).map(|_| vec![0u8; width * 4 * height]).collect();
        {
            let mut buffers = Vec::with_capacity(1 + num_ec);
            buffers.push(JxlOutputBuffer::new(&mut color, height, color_row));
            for e in &mut extra {
                buffers.push(JxlOutputBuffer::new(e, height, width * 4));
            }
            with_info = loop {
                match with_frame
                    .process(&mut input, &mut buffers)
                    .map_err(|e| format!("frame: {e:?}"))?
                {
                    ProcessingResult::Complete { result } => break result,
                    ProcessingResult::NeedsMoreInput { fallback, .. } => with_frame = fallback,
                }
            };
        }
        let f32s = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let color = f32s(&color);
        let extra: Vec<Vec<f32>> = extra.iter().map(|e| f32s(e)).collect();
        let channels = color_channels + num_ec;
        let mut frame = Vec::with_capacity(width * height * channels);
        for p in 0..width * height {
            frame.extend_from_slice(&color[p * color_channels..][..color_channels]);
            frame.extend(extra.iter().map(|e| e[p]));
        }
        frames.push(frame);
        if !with_info.has_more_frames() {
            break;
        }
    }
    metadata["frames"] = serde_json::Value::Array(
        frame_names
            .iter()
            .map(|n| serde_json::json!({ "name": n }))
            .collect(),
    );

    Ok(Decoded {
        width,
        height,
        channels: color_channels + num_ec,
        color_channels,
        frames,
        frame_names,
        output_icc,
        embedded_icc,
        metadata,
    })
}

fn check_metadata(decoded: &Decoded, test: &serde_json::Value) -> Vec<String> {
    let mut errors = Vec::new();
    let want_names: Vec<&str> = test["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["name"].as_str().unwrap())
        .collect();
    if decoded.frame_names != want_names {
        errors.push(format!(
            "frame names {:?}, expected {want_names:?}",
            decoded.frame_names
        ));
    }
    for key in ["intensity_target", "min_nits", "linear_below"] {
        let got = decoded.metadata[key].as_f64().unwrap();
        let want = test[key].as_f64().unwrap();
        if (got - want).abs() > 1e-4 {
            errors.push(format!("{key} {got}, expected {want}"));
        }
    }
    for key in [
        "relative_to_max_display",
        "extra_channel_type",
        "bits_per_sample",
        "exp_bits_per_sample",
    ] {
        if decoded.metadata[key] != test[key] {
            errors.push(format!(
                "{key} {}, expected {}",
                decoded.metadata[key], test[key]
            ));
        }
    }
    errors
}

/// Convert the colour channels of every frame from `from` to `to`
/// (upstream `scripts/lcms2.py`: f64, perceptual, default flags).
fn convert_colour(decoded: &mut Decoded, from: &[u8], to: &[u8]) -> Result<(), String> {
    let from = Profile::new_icc(from).map_err(|e| format!("decoded ICC: {e}"))?;
    let to = Profile::new_icc(to).map_err(|e| format!("reference ICC: {e}"))?;
    let n = decoded.color_channels;
    let format = if n == 1 {
        PixelFormat::GRAY_DBL
    } else {
        PixelFormat::RGB_DBL
    };
    // Byte slices are accepted for any pixel format (lcms2 crate contract).
    let transform: Transform<u8, u8> =
        Transform::new(&from, format, &to, format, Intent::Perceptual)
            .map_err(|e| format!("lcms2 transform: {e}"))?;
    let channels = decoded.channels;
    for frame in &mut decoded.frames {
        let src: Vec<u8> = frame
            .chunks_exact(channels)
            .flat_map(|px| px[..n].iter().flat_map(|&v| f64::from(v).to_ne_bytes()))
            .collect();
        let mut dst = vec![0u8; src.len()];
        transform.transform_pixels(&src, &mut dst);
        for (px, out) in frame
            .chunks_exact_mut(channels)
            .zip(dst.chunks_exact(n * 8))
        {
            for (v, o) in px[..n].iter_mut().zip(out.chunks_exact(8)) {
                *v = f64::from_ne_bytes(o.try_into().unwrap()) as f32;
            }
        }
    }
    Ok(())
}

fn check_case(dir: &Path, level: JxlCodestreamLevel) -> Result<(), Vec<String>> {
    let fail = |e: String| vec![e];
    let test: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("test.json")).unwrap()).unwrap();
    let mut decoded = decode(&dir.join("input.jxl"), level).map_err(fail)?;
    let mut errors = check_metadata(&decoded, &test);

    if test.get("original_icc").is_some()
        && let Some(embedded) = &decoded.embedded_icc
    {
        ICC_CHECKED.fetch_add(1, Ordering::Relaxed);
        let want = std::fs::read(dir.join("original.icc")).unwrap();
        if *embedded != want {
            errors.push(format!(
                "original.icc differs ({} bytes, expected {})",
                embedded.len(),
                want.len()
            ));
        }
    }

    if test.get("reconstructed_jpeg").is_some() {
        let data = std::fs::read(dir.join("input.jxl")).unwrap();
        let mut options = JxlDecoderOptions::default();
        options.limits.max_codestream_level = level;
        let want = std::fs::read(dir.join("reconstructed.jpg")).unwrap();
        JPEG_CHECKED.fetch_add(1, Ordering::Relaxed);
        match jxl::reconstruct_jpeg_with(&data, options) {
            Ok(Some(jpeg)) if jpeg == want => {}
            Ok(Some(jpeg)) => errors.push(format!(
                "reconstructed.jpg differs ({} bytes, expected {})",
                jpeg.len(),
                want.len()
            )),
            Ok(None) => errors.push("no JPEG reconstruction data".into()),
            Err(e) => errors.push(format!("JPEG reconstruction: {e:?}")),
        }
    }

    let (shape, reference) = read_npy_f32(&dir.join("reference_image.npy"));
    let [ref_frames, ref_h, ref_w, ref_c] = shape[..] else {
        return Err(fail(format!("reference shape {shape:?}")));
    };
    if (ref_h, ref_w, ref_c) != (decoded.height, decoded.width, decoded.channels)
        || decoded.frames.len() < ref_frames
    {
        errors.push(format!(
            "shape ({}, {}, {}, {}), expected {shape:?}",
            decoded.frames.len(),
            decoded.height,
            decoded.width,
            decoded.channels
        ));
        return Err(errors);
    }

    let reference_icc = std::fs::read(dir.join("reference.icc")).unwrap();
    let frames = test["frames"].as_array().unwrap();
    let lossless = frames
        .iter()
        .all(|f| f["peak_error"].as_f64().unwrap() == 0.0);
    if decoded.output_icc != reference_icc && !lossless {
        let from = decoded.output_icc.clone();
        CONVERTED.fetch_add(1, Ordering::Relaxed);
        convert_colour(&mut decoded, &from, &reference_icc).map_err(fail)?;
    }

    let per_frame = ref_h * ref_w * ref_c;
    for (i, limits) in frames.iter().enumerate() {
        let rmse_limit = limits["rms_error"].as_f64().unwrap();
        let peak_limit = limits["peak_error"].as_f64().unwrap();
        let want = &reference[i * per_frame..][..per_frame];
        let got = &decoded.frames[i];
        let mut peak = 0f64;
        let mut sq = vec![0f64; ref_c];
        for (k, (&g, &w)) in got.iter().zip(want).enumerate() {
            let d = (f64::from(g) - f64::from(w)).abs();
            peak = peak.max(d);
            sq[k % ref_c] += d * d;
        }
        let rmse = sq
            .iter()
            .map(|s| (s / (ref_h * ref_w) as f64).sqrt())
            .fold(0f64, f64::max);
        if rmse > rmse_limit || peak > peak_limit {
            errors.push(format!(
                "frame {i}: rmse {rmse:e} (limit {rmse_limit:e}), peak {peak:e} (limit {peak_limit:e})"
            ));
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

#[test]
#[ignore = "needs CONFORMANCE_PATH (just conformance-data); run with just conformance-lcms"]
fn conformance_with_lcms() {
    let cases = cases();
    assert!(!cases.is_empty());
    let mut failures = Vec::new();
    for (dir, level) in &cases {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        match check_case(dir, *level) {
            Ok(()) => eprintln!("PASS {name} ({level:?})"),
            Err(errors) => {
                eprintln!("FAIL {name} ({level:?}): {}", errors.join("; "));
                failures.push(name);
            }
        }
    }
    eprintln!(
        "{} of {} conformance cases pass; original.icc byte-checked in {}, \
         reconstructed.jpg in {}, LCMS colour conversion in {}",
        cases.len() - failures.len(),
        cases.len(),
        ICC_CHECKED.load(Ordering::Relaxed),
        JPEG_CHECKED.load(Ordering::Relaxed),
        CONVERTED.load(Ordering::Relaxed),
    );
    assert!(failures.is_empty(), "failing cases: {failures:?}");
}
