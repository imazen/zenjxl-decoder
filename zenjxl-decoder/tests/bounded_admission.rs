// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use core::num::NonZeroU64;
use zenjxl_decoder::api::{
    Error, JxlCodestreamLevel, JxlDecoder, JxlDecoderLimits, JxlDecoderOptions, ProcessingResult,
    read_header_with_options,
};

const LEVEL10_STILL: &[u8] = include_bytes!("testdata/jxlrs-858/mul_no_extra_channels.jxl");
const ANIMATION: &[u8] = include_bytes!("testdata/send-state-animation.jxl");

#[test]
fn bounded_still_probe_agrees_with_one_byte_input() {
    let options = || {
        JxlDecoderOptions::default().with_limits(
            JxlDecoderLimits::default().with_still_codestream_level(JxlCodestreamLevel::Level10),
        )
    };
    let expected = read_header_with_options(LEVEL10_STILL, options()).unwrap();
    let mut initialized = JxlDecoder::new(options());
    for mut byte in LEVEL10_STILL.chunks(1) {
        match initialized.process(&mut byte).unwrap() {
            ProcessingResult::Complete { result } => {
                assert_eq!(result.basic_info().size, expected.info.size);
                assert_eq!(
                    result.basic_info().intrinsic_orientation,
                    expected.info.intrinsic_orientation
                );
                assert_eq!(result.basic_info().bit_depth, expected.info.bit_depth);
                assert_eq!(result.embedded_color_profile(), &expected.embedded_profile);
                return;
            }
            ProcessingResult::NeedsMoreInput { fallback, .. } => initialized = fallback,
        }
    }
    panic!("fixture did not supply a complete image header");
}

#[test]
fn animation_opt_in_keeps_still_level_and_tighter_frame_budget() {
    let limits = JxlDecoderLimits::default()
        .with_level10_animation(NonZeroU64::new(2).unwrap())
        .with_max_frame_headers(1);
    let options = || JxlDecoderOptions::default().with_limits(limits.clone());
    let error = read_header_with_options(LEVEL10_STILL, options()).unwrap_err();
    assert!(matches!(
        error.error(),
        Error::LimitExceeded {
            resource: "modular buffer bits",
            actual: 32,
            limit: 16,
        }
    ));

    let mut input = ANIMATION;
    let ProcessingResult::Complete { result: image } =
        JxlDecoder::new(options().with_scan_frames_only(true))
            .process(&mut input)
            .unwrap()
    else {
        panic!("missing image header");
    };
    let ProcessingResult::Complete { result: frame } = image.process(&mut input).unwrap() else {
        panic!("missing first frame header");
    };
    let ProcessingResult::Complete { result: image } = frame.skip_frame(&mut input).unwrap() else {
        panic!("missing first frame payload");
    };
    let error = image
        .process(&mut input)
        .err()
        .expect("second frame budget");
    assert!(matches!(
        error.error(),
        Error::LimitExceeded {
            resource: "frame_headers",
            actual: 2,
            limit: 1,
        }
    ));
}
