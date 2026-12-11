// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Color Management System provider for the CLI, delegating to `zenjxl-decoder`'s
//! pure-Rust [`jxl::api::Lcms`] backend.

pub use jxl::api::Lcms as Lcms2Cms;
pub use jxl::api::Lcms;

#[cfg(test)]
mod tests {
    use super::*;
    use jxl::api::{
        JxlCms, JxlColorEncoding, JxlColorProfile, JxlPrimaries, JxlTransferFunction,
        JxlWhitePoint, RenderingIntent,
    };

    fn srgb_profile() -> JxlColorProfile {
        JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
            white_point: JxlWhitePoint::D65,
            primaries: JxlPrimaries::SRGB,
            transfer_function: JxlTransferFunction::SRGB,
            rendering_intent: RenderingIntent::Relative,
        })
    }

    fn linear_srgb_profile() -> JxlColorProfile {
        JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
            white_point: JxlWhitePoint::D65,
            primaries: JxlPrimaries::SRGB,
            transfer_function: JxlTransferFunction::Linear,
            rendering_intent: RenderingIntent::Relative,
        })
    }

    /// Upstream's unchanged nine-sample HDR control, through LCMS.
    #[test]
    fn hdr_pq_intensity_target_matches_upstream_control() {
        let profile = |transfer_function| {
            JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
                white_point: JxlWhitePoint::D65,
                primaries: JxlPrimaries::BT2100,
                transfer_function,
                rendering_intent: RenderingIntent::Relative,
            })
        };
        let (_, mut transforms) = Lcms2Cms
            .initialize_transforms(
                1,
                1024,
                profile(JxlTransferFunction::PQ),
                profile(JxlTransferFunction::Linear),
                1000.0,
            )
            .unwrap();
        let pq_1000 = 0.7518271f32;
        let input = [
            pq_1000,
            pq_1000,
            pq_1000,
            0.0,
            0.0,
            151.0 / 255.0,
            0.0,
            0.0,
            pq_1000,
        ];
        let mut output = [0.0f32; 9];
        transforms[0].do_transform(&input, &mut output).unwrap();
        let expected = [1.0, 1.0, 1.0, 0.0, 0.0, 0.9072, 0.0697, 0.0697, 1.0];
        for (index, (&actual, expected)) in output.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 0.01,
                "Output {index} = {actual}, expected {expected} within 0.01"
            );
        }
    }

    /// The embedded profile of the committed `cmyk_layers.jxl` conformance image.
    fn cmyk_layers_profile() -> JxlColorProfile {
        use jxl::api::{
            JxlCodestreamLevel, JxlDecoder, JxlDecoderLimits, JxlDecoderOptions, ProcessingResult,
            states,
        };
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../zenjxl-decoder/resources/test/conformance_test_images/cmyk_layers.jxl"
        );
        let data = std::fs::read(path).unwrap();
        let mut input = data.as_slice();
        let mut decoder =
            JxlDecoder::<states::Initialized>::new(JxlDecoderOptions::default().with_limits(
                JxlDecoderLimits::default().with_max_codestream_level(JxlCodestreamLevel::Level10),
            ));
        let decoder = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => decoder = fallback,
            }
        };
        decoder.embedded_color_profile().clone()
    }

    /// `JxlCmsTransformer` samples are reflectance on both sides: 1 is no ink. LCMS works in ink
    /// percentages, so no ink came back as 0, the maximum amount of ink.
    #[test]
    fn cmyk_destination_returns_reflectance() {
        let (channels, mut transforms) = Lcms2Cms
            .initialize_transforms(1, 4, srgb_profile(), cmyk_layers_profile(), 255.0)
            .unwrap();
        assert_eq!(channels, 4);
        let mut paper = [0.0f32; 4];
        transforms[0]
            .do_transform(&[1.0, 1.0, 1.0], &mut paper)
            .unwrap();
        for value in paper {
            assert!((value - 1.0).abs() < 0.01, "white as ink: {paper:?}");
        }

        let (_, mut transforms) = Lcms2Cms
            .initialize_transforms(1, 4, cmyk_layers_profile(), cmyk_layers_profile(), 255.0)
            .unwrap();
        let mut inout = [1.0f32; 4];
        transforms[0].do_transform_inplace(&mut inout).unwrap();
        for value in inout {
            assert!((value - 1.0).abs() < 0.01, "no ink in place: {inout:?}");
        }
    }

    #[test]
    fn cmyk_fixture_matches_djxl_bytes() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../zenjxl-decoder/resources/test/conformance_test_images/cmyk_layers.jxl");
        let input = std::fs::read(path).expect("CMYK regression fixture");
        let options = jxl::api::JxlDecoderOptions::default()
            .with_limits(
                jxl::api::JxlDecoderLimits::default()
                    .with_max_codestream_level(jxl::api::JxlCodestreamLevel::Level10),
            )
            .with_cms(Box::new(Lcms2Cms));
        let image = jxl::api::decode_with(&input, options).unwrap();
        assert_eq!((image.width, image.height, image.channels), (512, 512, 4));
        // Every byte of djxl v0.12's LCMS reference, not a sampled/tolerant gate.
        let hash = image.data.iter().fold(0xcbf29ce484222325u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
        });
        assert_eq!(hash, 0xd931c4898c628de9);
    }

    #[test]
    fn owned_context_transform_migrates_between_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Lcms2Cms>();
        assert_send_sync::<Box<dyn jxl::api::JxlCmsTransformer + Send + Sync>>();

        let (_, mut transforms) = Lcms2Cms
            .initialize_transforms(1, 16, srgb_profile(), linear_srgb_profile(), 255.0)
            .unwrap();
        let mut transform = transforms.pop().unwrap();
        let input = [0.0f32, 0.25, 0.5, 0.75, 1.0, 0.125];
        let mut expected = [0.0f32; 6];
        transform.do_transform(&input, &mut expected).unwrap();
        for _ in 0..4 {
            transform = std::thread::spawn(move || {
                let mut actual = [0.0f32; 6];
                transform.do_transform(&input, &mut actual).unwrap();
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
                transform
            })
            .join()
            .unwrap();
        }
        // Destruction also happens after migration, with the context retained.
        std::thread::spawn(move || drop(transform)).join().unwrap();
    }

    #[test]
    fn decoder_with_lcms_migrates_between_frame_states() {
        use jxl::api::{
            JxlCodestreamLevel, JxlDecoder, JxlDecoderLimits, JxlDecoderOptions, JxlOutputBuffer,
            JxlPixelFormat, ProcessingResult,
        };
        const INPUT: &[u8] = include_bytes!(
            "../../zenjxl-decoder/resources/test/conformance_test_images/cmyk_layers.jxl"
        );
        let (decoder, offset) = std::thread::spawn(|| {
            let mut input = INPUT;
            let options = JxlDecoderOptions::default()
                .with_limits(
                    JxlDecoderLimits::default()
                        .with_max_codestream_level(JxlCodestreamLevel::Level10),
                )
                .with_cms(Box::new(Lcms2Cms));
            let ProcessingResult::Complete { mut result } =
                JxlDecoder::new(options).process(&mut input).unwrap()
            else {
                panic!("image header incomplete")
            };
            let extras = result.basic_info().extra_channels.len();
            result.set_pixel_format(JxlPixelFormat::rgba8(extras));
            (result, INPUT.len() - input.len())
        })
        .join()
        .unwrap();
        let (frame, offset) = std::thread::spawn(move || {
            let mut input = &INPUT[offset..];
            let ProcessingResult::Complete { result } = decoder.process(&mut input).unwrap() else {
                panic!("frame header incomplete")
            };
            (result, INPUT.len() - input.len())
        })
        .join()
        .unwrap();
        let (decoder, pixels) = std::thread::spawn(move || {
            let mut input = &INPUT[offset..];
            let mut pixels = vec![0; 512 * 512 * 4];
            let buffer = JxlOutputBuffer::new(&mut pixels, 512, 512 * 4);
            let ProcessingResult::Complete { result } =
                frame.process(&mut input, &mut [buffer]).unwrap()
            else {
                panic!("pixels incomplete")
            };
            (result, pixels)
        })
        .join()
        .unwrap();
        let hash = pixels.iter().fold(0xcbf29ce484222325u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
        });
        assert_eq!(hash, 0xd931c4898c628de9);
        assert!(!decoder.has_more_frames());
        std::thread::spawn(move || drop(decoder)).join().unwrap();
    }

    #[test]
    fn test_create_transform() {
        let cms = Lcms2Cms;
        let result =
            cms.initialize_transforms(1, 1024, srgb_profile(), linear_srgb_profile(), 255.0);
        assert!(result.is_ok());
        let (output_channels, transforms) = result.unwrap();
        assert_eq!(output_channels, 3);
        assert_eq!(transforms.len(), 1);
    }

    #[test]
    fn test_transform_identity() {
        let cms = Lcms2Cms;
        let (_, mut transforms) = cms
            .initialize_transforms(1, 1024, srgb_profile(), srgb_profile(), 255.0)
            .unwrap();

        let input = [0.5f32, 0.5, 0.5]; // Gray
        let mut output = [0.0f32; 3];

        transforms[0].do_transform(&input, &mut output).unwrap();

        // Should be approximately the same (identity transform)
        for i in 0..3 {
            assert!(
                (input[i] - output[i]).abs() < 0.001,
                "Mismatch at {i}: {} vs {}",
                input[i],
                output[i]
            );
        }
    }

    #[test]
    fn test_transform_srgb_to_linear() {
        let cms = Lcms2Cms;
        let (_, mut transforms) = cms
            .initialize_transforms(1, 1024, srgb_profile(), linear_srgb_profile(), 255.0)
            .unwrap();

        // sRGB mid-gray (0.5) should map to approximately 0.214 in linear
        let input = [0.5f32, 0.5, 0.5];
        let mut output = [0.0f32; 3];

        transforms[0].do_transform(&input, &mut output).unwrap();

        // Linear value for sRGB 0.5 is approximately 0.214
        for (i, element) in output.iter().enumerate() {
            assert!(
                (element - 0.214).abs() < 0.01,
                "Output {i} = {}, expected ~0.214",
                element
            );
        }
    }
}
