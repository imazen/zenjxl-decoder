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
