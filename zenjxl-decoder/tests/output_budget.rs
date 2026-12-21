// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use zenjxl_decoder::api::{
    Error, JxlDecodeEstimate, JxlDecoder, JxlDecoderLimits, JxlDecoderOptions, JxlOutputBuffer,
    JxlPixelFormat, ProcessingResult,
};

const DATA: &[u8] = include_bytes!("testdata/send-state-animation.jxl");

fn options(budget: u64) -> JxlDecoderOptions {
    JxlDecoderOptions::default()
        .with_parallel(false)
        .with_limits(JxlDecoderLimits::default().with_max_memory_bytes(budget))
}

#[test]
fn output_reservation_survives_rewind_and_releases_on_drop() {
    let mut input = DATA;
    let ProcessingResult::Complete { result: decoder } =
        JxlDecoder::new(options(4096)).process(&mut input).unwrap()
    else {
        panic!("missing image header");
    };
    let reservation = decoder.reserve_output_bytes(4096).unwrap();
    let mut input = DATA;
    let ProcessingResult::Complete { result: decoder } =
        decoder.rewind().process(&mut input).unwrap()
    else {
        panic!("missing replayed image header");
    };
    assert!(matches!(
        decoder.reserve_output_bytes(1).unwrap_err().error(),
        Error::LimitExceeded {
            resource: "memory_bytes",
            actual: 4097,
            limit: 4096,
        }
    ));
    drop(reservation);
    let _reservation = decoder.reserve_output_bytes(4096).unwrap();
}

#[test]
fn frame_work_and_owned_output_share_the_same_limit() {
    fn decode(budget: u64, reserve: bool) -> zenjxl_decoder::Result<Vec<u8>> {
        let mut input = DATA;
        let ProcessingResult::Complete { result: mut image } =
            JxlDecoder::new(options(budget)).process(&mut input)?
        else {
            panic!("missing image header");
        };
        let (width, height) = image.basic_info().size;
        image.set_pixel_format(JxlPixelFormat::rgb16(0));
        let stride = width * 6;
        let size = stride * height;
        let _reservation = reserve
            .then(|| image.reserve_output_bytes(size as u64))
            .transpose()?;
        let ProcessingResult::Complete { result: frame } = image.process(&mut input)? else {
            panic!("missing frame header");
        };
        let mut output = vec![0; size];
        let result = frame.process(
            &mut input,
            &mut [JxlOutputBuffer::new(&mut output, height, stride)],
        )?;
        assert!(matches!(result, ProcessingResult::Complete { .. }));
        Ok(output)
    }

    let (mut low, mut high) = (0, 4 << 20);
    let expected = decode(high, false).unwrap();
    while high > low + 1 {
        let midpoint = low + (high - low) / 2;
        match decode(midpoint, false) {
            Ok(actual) => {
                assert_eq!(actual, expected);
                high = midpoint;
            }
            Err(error) => {
                assert!(matches!(error.error(), Error::LimitExceeded { .. }));
                low = midpoint;
            }
        }
    }
    let exact = high + expected.len() as u64;
    assert!(matches!(
        decode(exact - 1, true).unwrap_err().error(),
        Error::LimitExceeded {
            resource: "memory_bytes",
            ..
        }
    ));
    assert_eq!(decode(exact, true).unwrap(), expected);
}

#[test]
fn estimate_describes_packed_output_and_single_core_model() {
    let estimate = JxlDecodeEstimate::for_image(4096, 3072, 4).unwrap();
    assert_eq!(estimate.output_bytes(), 50_331_648);
    assert_eq!(estimate.peak_memory_bytes(), 369_098_752);
    assert_eq!(estimate.single_core_ms(), 210);
    assert!(JxlDecodeEstimate::for_image(u32::MAX, u32::MAX, 16).is_none());
}
