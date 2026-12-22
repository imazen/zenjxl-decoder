// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![cfg(feature = "zencodec")]

use std::borrow::Cow;
use zencodec::{
    ResourceLimits,
    decode::{Decode, DecodeJob, DecoderConfig},
    errors::{ErrorCategory, ImageError, LimitKind, ResourceError},
};
use zenjxl_decoder::{api::JxlCodestreamLevel, codec::JxlDecoderConfig};
use zenpixels::PixelFormat;

const STILL: &[u8] = include_bytes!("testdata/jxlrs-858/mul_no_extra_channels.jxl");

#[test]
fn probe_prepare_and_decode_agree_at_bounded_level_ten() {
    let cfg = JxlDecoderConfig::new().with_max_still_codestream_level(JxlCodestreamLevel::Level10);
    let job = cfg.clone().job();
    let probe = job.probe(STILL).unwrap();
    let output_info = job.output_info(STILL).unwrap();
    let mut decoder = job.decoder(Cow::Borrowed(STILL), &[]).unwrap();
    assert_eq!(
        decoder.prepare_output().unwrap(),
        Some(output_info.native_format)
    );
    let output = decoder.decode().unwrap();
    assert_eq!(
        (probe.width, probe.height),
        (output.width(), output.height())
    );
    assert_eq!(
        probe.source_color.bit_depth,
        output.info().source_color.bit_depth
    );

    let expected = cfg
        .clone()
        .job()
        .decoder(Cow::Borrowed(STILL), &[PixelFormat::RGBAF32_LINEAR])
        .unwrap()
        .decode()
        .unwrap();
    let actual = cfg
        .job()
        .decoder(Cow::Owned(STILL.to_vec()), &[PixelFormat::RGBAF32_LINEAR])
        .unwrap()
        .decode()
        .unwrap();
    assert_eq!(
        actual.pixels().as_contiguous_bytes(),
        expected.pixels().as_contiguous_bytes()
    );
}

#[test]
fn limits_and_truncation_are_reported_before_output() {
    let config =
        JxlDecoderConfig::new().with_max_still_codestream_level(JxlCodestreamLevel::Level10);
    let error = config
        .clone()
        .job()
        .with_limits(ResourceLimits::none().with_max_input_bytes(STILL.len() as u64 - 1))
        .probe(STILL)
        .unwrap_err();
    assert_eq!(
        error.error().category(),
        ErrorCategory::Resource(ResourceError::Limits(LimitKind::InputSize))
    );
    let result = config
        .job()
        .decoder(Cow::Borrowed(&STILL[..2]), &[])
        .unwrap()
        .decode();
    assert_eq!(
        result.unwrap_err().error().category(),
        ErrorCategory::Image(ImageError::UnexpectedEof)
    );
}

#[test]
fn estimate_decode_resources_includes_reference_frame_bound() {
    use zencodec::estimate::{ComputeEnvironment, ImageCharacteristics};

    let config = JxlDecoderConfig::new();
    let compute = ComputeEnvironment::conservative();

    for (w, h, fmt) in [
        (256u32, 256u32, PixelFormat::RGB8_SRGB),
        (1024, 768, PixelFormat::RGBA8_SRGB),
        (512, 512, PixelFormat::RGBAF32_LINEAR),
    ] {
        let img = ImageCharacteristics::new(w, h, fmt);
        let est = config.estimate_decode_resources(&img, &compute);
        let pixels = u64::from(w) * u64::from(h);
        let peak_est = est.peak_memory_bytes_est().expect("est modeled");
        let peak_max = est.peak_memory_bytes_max().expect("max modeled");
        assert_eq!(peak_max, peak_est + pixels * 64);
    }

    let huge = ImageCharacteristics::new(u32::MAX, u32::MAX, PixelFormat::RGBAF32_LINEAR);
    let huge_est = config.estimate_decode_resources(&huge, &compute);
    assert_eq!(huge_est.peak_memory_bytes_est(), Some(u64::MAX));
    assert_eq!(huge_est.peak_memory_bytes_max(), Some(u64::MAX));
}
