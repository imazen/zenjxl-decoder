// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use super::*;
use jxl_simd::SimdDescriptor;

#[test]
fn intensity_profile_conversion_borrows_icc_and_preserves_default() {
    let icc = JxlColorProfile::Icc(vec![1, 2, 3]);
    let Some(Cow::Borrowed(borrowed)) = icc.try_as_icc_with_intensity_target(f32::NAN).unwrap()
    else {
        panic!("an existing ICC must stay borrowed");
    };
    let JxlColorProfile::Icc(original) = &icc else {
        unreachable!()
    };
    assert!(std::ptr::eq(borrowed, original));

    let pq = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::BT2100,
        transfer_function: JxlTransferFunction::PQ,
        rendering_intent: RenderingIntent::Relative,
    });
    let explicit_default = pq.try_as_icc_with_intensity_target(10000.0).unwrap();
    assert_eq!(pq.try_as_icc(), explicit_default);
    assert_eq!(Some(pq.as_icc()), explicit_default);
    assert_ne!(
        pq.try_as_icc_with_intensity_target(1000.0).unwrap(),
        explicit_default
    );
}

#[test]
fn intensity_profile_conversion_preserves_generation_errors() {
    let srgb = JxlColorProfile::Simple(JxlColorEncoding::srgb(false));
    for target in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            srgb.try_as_icc_with_intensity_target(target)
                .unwrap_err()
                .error(),
            Error::InvalidIntensityTarget(_)
        ));
    }
    let invalid = JxlColorProfile::Simple(JxlColorEncoding::XYB {
        rendering_intent: RenderingIntent::Relative,
    });
    assert!(matches!(
        invalid
            .try_as_icc_with_intensity_target(1000.0)
            .unwrap_err()
            .error(),
        Error::InvalidRenderingIntent
    ));
}

#[test]
fn review_color_s15_fixed_16_endpoints() {
    for (value, expected) in [
        (-32768.0_f32, i32::MIN),
        (f32::from_bits(32768.0_f32.to_bits() - 1), 2_147_483_520),
    ] {
        let mut bytes = Vec::new();
        append_s15_fixed_16(&mut bytes, value).unwrap();
        assert_eq!(bytes, expected.to_be_bytes());
    }
    for value in [
        32768.0,
        f32::from_bits((-32768.0_f32).to_bits() + 1),
        f32::NAN,
        f32::INFINITY,
    ] {
        assert!(append_s15_fixed_16(&mut Vec::new(), value).is_err());
    }
}

fn icc_tag<'a>(profile: &'a [u8], signature: &[u8; 4]) -> Option<&'a [u8]> {
    let count = u32::from_be_bytes(profile[128..132].try_into().unwrap()) as usize;
    for entry in profile[132..].chunks_exact(12).take(count) {
        if &entry[..4] == signature {
            let offset = u32::from_be_bytes(entry[4..8].try_into().unwrap()) as usize;
            let size = u32::from_be_bytes(entry[8..12].try_into().unwrap()) as usize;
            return Some(&profile[offset..offset + size]);
        }
    }
    None
}

#[test]
fn review_dci_profile_keeps_relative_trc_without_cicp17() {
    for (transfer_function, expected_cicp) in [
        (JxlTransferFunction::DCI, None),
        (JxlTransferFunction::SRGB, Some(13)),
        (JxlTransferFunction::PQ, Some(16)),
        (JxlTransferFunction::HLG, Some(18)),
    ] {
        let encoding = JxlColorEncoding::RgbColorSpace {
            white_point: if transfer_function == JxlTransferFunction::DCI {
                JxlWhitePoint::DCI
            } else {
                JxlWhitePoint::D65
            },
            primaries: JxlPrimaries::P3,
            transfer_function,
            rendering_intent: RenderingIntent::Relative,
        };
        let profile = encoding.maybe_create_profile().unwrap().unwrap();
        assert_eq!(icc_tag(&profile, b"cicp").map(|tag| tag[9]), expected_cicp);
        if expected_cicp.is_none() {
            let trc = icc_tag(&profile, b"rTRC").unwrap();
            assert_eq!(&trc[..4], b"para");
            let gamma = i32::from_be_bytes(trc[12..16].try_into().unwrap()) as f64 / 65536.0;
            assert!((gamma - 2.6).abs() <= 1.0 / 65536.0);
            assert_eq!(icc_tag(&profile, b"gTRC"), Some(trc));
            assert_eq!(icc_tag(&profile, b"bTRC"), Some(trc));
        }
    }
}

#[test]
fn test_md5() {
    // Test vectors
    let test_cases = vec![
        ("", "d41d8cd98f00b204e9800998ecf8427e"),
        (
            "The quick brown fox jumps over the lazy dog",
            "9e107d9d372bb6826bd81d3542a419d6",
        ),
        ("abc", "900150983cd24fb0d6963f7d28e17f72"),
        ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
        (
            "abcdefghijklmnopqrstuvwxyz",
            "c3fcd3d76192e4007dfb496cca67e13b",
        ),
        (
            "12345678901234567890123456789012345678901234567890123456789012345678901234567890",
            "57edf4a22be3c955ac49da2e2107b67a",
        ),
    ];

    for (input, expected) in test_cases {
        let hash = compute_md5(input.as_bytes());
        let hex: String = hash.iter().map(|e| format!("{:02x}", e)).collect();
        assert_eq!(hex, expected, "Failed for input: '{}'", input);
    }
}

#[test]
fn test_description() {
    assert_eq!(
        JxlColorEncoding::srgb(false).get_color_encoding_description(),
        "RGB_D65_SRG_Rel_SRG"
    );
    assert_eq!(
        JxlColorEncoding::srgb(true).get_color_encoding_description(),
        "Gra_D65_Rel_SRG"
    );
    assert_eq!(
        JxlColorEncoding::RgbColorSpace {
            white_point: JxlWhitePoint::D65,
            primaries: JxlPrimaries::BT2100,
            transfer_function: JxlTransferFunction::Gamma(1.7),
            rendering_intent: RenderingIntent::Relative
        }
        .get_color_encoding_description(),
        "RGB_D65_202_Rel_g1.7000000"
    );
    assert_eq!(
        JxlColorEncoding::RgbColorSpace {
            white_point: JxlWhitePoint::D65,
            primaries: JxlPrimaries::P3,
            transfer_function: JxlTransferFunction::SRGB,
            rendering_intent: RenderingIntent::Perceptual
        }
        .get_color_encoding_description(),
        "DisplayP3"
    );
}

#[test]
fn test_rec2408_tone_mapper() {
    // Test the Rec2408ToneMapper with BT.2100 luminances
    let luminances = [0.2627, 0.6780, 0.0593]; // BT.2100/BT.2020
    let tone_mapper = Rec2408ToneMapper::new((0.0, 10000.0), (0.0, 250.0), luminances);

    // Test with a bright HDR pixel (should be compressed)
    let mut rgb = [0.8, 0.8, 0.8]; // High values in PQ space = very bright
    tone_mapper.tone_map(&mut rgb);
    // Result should be within valid range
    assert!(rgb[0] >= 0.0 && rgb[0] <= 1.0, "R out of range: {}", rgb[0]);
    assert!(rgb[1] >= 0.0 && rgb[1] <= 1.0, "G out of range: {}", rgb[1]);
    assert!(rgb[2] >= 0.0 && rgb[2] <= 1.0, "B out of range: {}", rgb[2]);

    // Test with a dark pixel (should not be affected much)
    let mut rgb_dark = [0.1, 0.1, 0.1];
    tone_mapper.tone_map(&mut rgb_dark);
    assert!(
        rgb_dark[0] >= 0.0 && rgb_dark[0] <= 1.0,
        "R out of range: {}",
        rgb_dark[0]
    );
}

#[test]
fn test_hlg_ootf() {
    let luminances = [0.2627, 0.6780, 0.0593];

    let mut rgb = [0.5, 0.5, 0.5];
    apply_hlg_ootf(&mut rgb, 80.0, luminances);
    // Result should be in valid range
    assert!(rgb[0] >= 0.0, "R should be non-negative");
    assert!(rgb[1] >= 0.0, "G should be non-negative");
    assert!(rgb[2] >= 0.0, "B should be non-negative");
}

#[test]
fn test_gamut_map() {
    let luminances = [0.2627, 0.6780, 0.0593];

    // Test out-of-gamut pixel (negative value)
    let mut rgb = [-0.1, 0.5, 0.5];
    gamut_map(&mut rgb, &luminances, 0.3);
    // All values should be non-negative after gamut mapping
    assert!(rgb[0] >= 0.0, "R should be non-negative after gamut map");
    assert!(rgb[1] >= 0.0, "G should be non-negative after gamut map");
    assert!(rgb[2] >= 0.0, "B should be non-negative after gamut map");

    // Test in-gamut pixel (should not change much)
    let mut rgb_valid = [0.5, 0.3, 0.2];
    gamut_map(&mut rgb_valid, &luminances, 0.3);
    assert!(rgb_valid[0] >= 0.0 && rgb_valid[0] <= 1.0);
    assert!(rgb_valid[1] >= 0.0 && rgb_valid[1] <= 1.0);
    assert!(rgb_valid[2] >= 0.0 && rgb_valid[2] <= 1.0);
}

#[test]
fn test_tone_map_pixel_pq() {
    let result = tone_map_pixel(
        &JxlTransferFunction::PQ,
        &JxlPrimaries::BT2100,
        &JxlWhitePoint::D65,
        [0.5, 0.5, 0.5],
    );
    assert!(result.is_ok());
    let lab = result.unwrap();
    // Lab L* should be in reasonable range for mid-gray after tone mapping
    assert!(lab[0] > 0, "L* should be positive for non-black input");
    // a* and b* should be near neutral (128) for achromatic input
    assert!(
        (lab[1] as i32 - 128).abs() < 10,
        "a* should be near neutral"
    );
    assert!(
        (lab[2] as i32 - 128).abs() < 10,
        "b* should be near neutral"
    );
}

#[test]
fn test_tone_map_pixel_hlg() {
    let result = tone_map_pixel(
        &JxlTransferFunction::HLG,
        &JxlPrimaries::BT2100,
        &JxlWhitePoint::D65,
        [0.5, 0.5, 0.5],
    );
    assert!(result.is_ok());
    let lab = result.unwrap();
    // Lab L* should be in reasonable range
    assert!(lab[0] > 0, "L* should be positive for non-black input");
    // a* and b* should be near neutral (128) for achromatic input
    assert!(
        (lab[1] as i32 - 128).abs() < 10,
        "a* should be near neutral"
    );
    assert!(
        (lab[2] as i32 - 128).abs() < 10,
        "b* should be near neutral"
    );
}

#[test]
fn test_hdr_icc_profile_generation_pq() {
    // Test that PQ HDR color encoding generates an ICC profile with A2B0/B2A0 tags.
    // This tests the complete HDR tone mapping pipeline without needing an actual
    // HDR JXL file - the color encoding is constructed programmatically.
    let encoding = JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::BT2100,
        transfer_function: JxlTransferFunction::PQ,
        rendering_intent: RenderingIntent::Relative,
    };

    assert!(encoding.can_tone_map_for_icc());

    let result = encoding.maybe_create_profile();
    assert!(result.is_ok(), "Profile creation should succeed");
    let profile_opt = result.unwrap();
    assert!(profile_opt.is_some(), "Profile should be generated for PQ");

    let profile = profile_opt.unwrap();
    // Profile should be a valid ICC profile (starts with profile size, then signature)
    assert!(profile.len() > 128, "Profile should have header + tags");

    // Verify header has XYZ PCS (bytes 20-23 should be "XYZ ")
    assert_eq!(
        &profile[20..24],
        b"XYZ ",
        "PCS should be XYZ for HDR profiles"
    );

    // Check for 'mAB ' (A2B0 tag type) somewhere in the profile
    assert!(
        profile.windows(4).any(|w| w == b"mAB "),
        "Profile should contain mAB tag (A2B0)"
    );
    assert!(
        profile.windows(4).any(|w| w == b"mBA "),
        "Profile should contain mBA tag (B2A0)"
    );

    // Verify CICP tag is present (for standard primaries)
    assert!(
        profile.windows(4).any(|w| w == b"cicp"),
        "Profile should contain cicp tag"
    );
}

/// Upstream HDR CLUT controls, strengthened to this fork's exact dispatch
/// contract rather than accepting a one-code table difference.
fn test_hdr_icc_lut<D: SimdDescriptor>(d: D) {
    let [(rx, ry), (gx, gy), (bx, by)] = JxlPrimaries::BT2100.to_xy_coords();
    let (wx, wy) = JxlWhitePoint::D65.to_xy_coords();
    let to_xyz = primaries_to_xyz(rx, ry, gx, gy, bx, by, wx, wy).unwrap();
    let luminances = to_xyz[1].map(|v| v as f32);
    let scalar_d = jxl_simd::ScalarDescriptor::new().unwrap();
    for intensity_target in [1000.0, 10000.0] {
        let [pq, hlg] = [JxlTransferFunction::PQ, JxlTransferFunction::HLG].map(|tf| {
            let (mut clut, mut scalar) = (Vec::new(), Vec::new());
            create_hdr_clut_simd(d, intensity_target, &tf, luminances, &mut clut).unwrap();
            create_hdr_clut_simd(scalar_d, intensity_target, &tf, luminances, &mut scalar).unwrap();
            assert_eq!(clut.len(), 3 * HDR_LUT_DIM * HDR_LUT_DIM * HDR_LUT_DIM);
            assert_eq!(clut, scalar);
            clut
        });
        if intensity_target == 10000.0 {
            // Basic check for a few reference points.
            let white = HDR_LUT_DIM - 1;
            let gray = white / 8;
            for ([r, g, b], pq_rgb, hlg_rgb) in [
                ([0, 0, 0], [0, 0, 0], [0, 0, 0]),
                ([gray, gray, gray], [130, 130, 130], [32, 32, 32]),
                ([white, white, white], [255, 255, 255], [255, 255, 255]),
            ] {
                let i = 3 * ((r * HDR_LUT_DIM + g) * HDR_LUT_DIM + b);
                assert_eq!(pq[i..i + 3], pq_rgb);
                assert_eq!(hlg[i..i + 3], hlg_rgb);
            }
        }
    }
}

jxl_simd::test_all_instruction_sets!(test_hdr_icc_lut);

#[test]
fn test_hdr_icc_profile_generation_hlg() {
    // Test that HLG HDR color encoding generates an ICC profile with A2B0/B2A0 tags
    let encoding = JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::BT2100,
        transfer_function: JxlTransferFunction::HLG,
        rendering_intent: RenderingIntent::Relative,
    };

    assert!(encoding.can_tone_map_for_icc());

    let result = encoding.maybe_create_profile();
    assert!(result.is_ok(), "Profile creation should succeed");
    let profile_opt = result.unwrap();
    assert!(profile_opt.is_some(), "Profile should be generated for HLG");

    let profile = profile_opt.unwrap();
    assert!(profile.len() > 128, "Profile should have header + tags");
}

#[test]
fn test_pq_eotf_inv_eotf_roundtrip() {
    // Test that linear_to_pq and pq_to_linear are inverses
    let test_values: [f32; 5] = [0.0, 100.0, 1000.0, 5000.0, 10000.0];
    for &luminance in &test_values {
        let encoded = Rec2408ToneMapper::linear_to_pq(luminance);
        let decoded = Rec2408ToneMapper::pq_to_linear(encoded);
        let diff = (luminance - decoded).abs();
        assert!(
            diff < 1.0,
            "Roundtrip failed for {}: got {}, diff {}",
            luminance,
            decoded,
            diff
        );
    }
}

#[test]
fn test_can_tone_map_for_icc() {
    // PQ with D65 and standard primaries should be able to tone map
    let pq_bt2100 = JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::BT2100,
        transfer_function: JxlTransferFunction::PQ,
        rendering_intent: RenderingIntent::Relative,
    };
    assert!(pq_bt2100.can_tone_map_for_icc());

    // HLG with D65 and standard primaries should be able to tone map
    let hlg_bt2100 = JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::BT2100,
        transfer_function: JxlTransferFunction::HLG,
        rendering_intent: RenderingIntent::Relative,
    };
    assert!(hlg_bt2100.can_tone_map_for_icc());

    // sRGB should NOT be able to tone map (not HDR)
    let srgb = JxlColorEncoding::srgb(false);
    assert!(!srgb.can_tone_map_for_icc());

    // Custom primaries should NOT be able to tone map
    let custom_pq = JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::Chromaticities {
            rx: 0.7,
            ry: 0.3,
            gx: 0.2,
            gy: 0.8,
            bx: 0.15,
            by: 0.05,
        },
        transfer_function: JxlTransferFunction::PQ,
        rendering_intent: RenderingIntent::Relative,
    };
    assert!(!custom_pq.can_tone_map_for_icc());
}

/// Integration test: decode actual HDR PQ test file and verify ICC profile
#[test]
fn test_hdr_pq_file_icc_profile() {
    use crate::api::{JxlDecoder, JxlDecoderOptions, ProcessingResult};

    let data = std::fs::read(crate::util::test::fixture_path("hdr_pq_test.jxl"))
        .expect("Failed to read hdr_pq_test.jxl - run from jxl crate directory");

    let options = JxlDecoderOptions::default().with_limits(
        crate::api::JxlDecoderLimits::default()
            .with_max_codestream_level(crate::api::JxlCodestreamLevel::Level10),
    );
    let decoder = JxlDecoder::new(options);
    let mut input: &[u8] = &data;

    let decoder_info = match decoder.process(&mut input).unwrap() {
        ProcessingResult::Complete { result } => result,
        _ => panic!("Expected complete decoding"),
    };

    // Get the color profile
    let color_profile = decoder_info.output_color_profile();

    // For HDR PQ content, we should be able to generate an ICC profile
    let icc = color_profile.try_as_icc();
    assert!(
        icc.is_some(),
        "Should generate ICC profile for HDR PQ content"
    );

    let profile = icc.unwrap();
    // Verify it's an HDR profile with XYZ PCS
    assert_eq!(&profile[20..24], b"XYZ ", "PCS should be XYZ for HDR");
    // Verify A2B0 tag exists
    assert!(
        profile.windows(4).any(|w| w == b"A2B0"),
        "Should have A2B0 tag"
    );
    // Verify B2A0 tag exists
    assert!(
        profile.windows(4).any(|w| w == b"B2A0"),
        "Should have B2A0 tag"
    );
}

/// Integration test: decode actual HDR HLG test file and verify ICC profile
#[test]
fn test_hdr_hlg_file_icc_profile() {
    use crate::api::{JxlDecoder, JxlDecoderOptions, ProcessingResult};

    let data = std::fs::read(crate::util::test::fixture_path("hdr_hlg_test.jxl"))
        .expect("Failed to read hdr_hlg_test.jxl - run from jxl crate directory");

    let options = JxlDecoderOptions::default().with_limits(
        crate::api::JxlDecoderLimits::default()
            .with_max_codestream_level(crate::api::JxlCodestreamLevel::Level10),
    );
    let decoder = JxlDecoder::new(options);
    let mut input: &[u8] = &data;

    let decoder_info = match decoder.process(&mut input).unwrap() {
        ProcessingResult::Complete { result } => result,
        _ => panic!("Expected complete decoding"),
    };

    // Get the color profile
    let color_profile = decoder_info.output_color_profile();

    // For HDR HLG content, we should be able to generate an ICC profile
    let icc = color_profile.try_as_icc();
    assert!(
        icc.is_some(),
        "Should generate ICC profile for HDR HLG content"
    );

    let profile = icc.unwrap();
    // Verify it's an HDR profile with XYZ PCS
    assert_eq!(&profile[20..24], b"XYZ ", "PCS should be XYZ for HDR");
    // Verify A2B0 tag exists
    assert!(
        profile.windows(4).any(|w| w == b"A2B0"),
        "Should have A2B0 tag"
    );
}

#[test]
fn test_same_color_encoding_identical() {
    // Identical encodings → same
    let srgb1 = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::SRGB,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    let srgb2 = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::SRGB,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    assert!(srgb1.same_color_encoding(&srgb2));
}

#[test]
fn test_same_color_encoding_different_transfer() {
    // Same primaries and white point, different transfer function → NOT same
    let srgb_gamma = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::SRGB,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    let srgb_linear = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::SRGB,
        transfer_function: JxlTransferFunction::Linear,
        rendering_intent: RenderingIntent::Relative,
    });
    assert!(!srgb_gamma.same_color_encoding(&srgb_linear));
    assert!(!srgb_linear.same_color_encoding(&srgb_gamma));
}

#[test]
fn test_same_color_encoding_different_primaries() {
    // Different primaries → NOT same
    let srgb = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::SRGB,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    let p3 = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::P3,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    assert!(!srgb.same_color_encoding(&p3));
    assert!(!p3.same_color_encoding(&srgb));
}

#[test]
fn test_same_color_encoding_different_white_point() {
    // Different white point → NOT same
    let d65 = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::SRGB,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    let dci = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::DCI,
        primaries: JxlPrimaries::SRGB,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    assert!(!d65.same_color_encoding(&dci));
}

#[test]
fn test_same_color_encoding_grayscale() {
    // Grayscale with same white point, different transfer → NOT same
    let gray_srgb = JxlColorProfile::Simple(JxlColorEncoding::GrayscaleColorSpace {
        white_point: JxlWhitePoint::D65,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    let gray_linear = JxlColorProfile::Simple(JxlColorEncoding::GrayscaleColorSpace {
        white_point: JxlWhitePoint::D65,
        transfer_function: JxlTransferFunction::Linear,
        rendering_intent: RenderingIntent::Relative,
    });
    assert!(!gray_srgb.same_color_encoding(&gray_linear));
    // But identical grayscale encodings are same
    let gray_srgb2 = JxlColorProfile::Simple(JxlColorEncoding::GrayscaleColorSpace {
        white_point: JxlWhitePoint::D65,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    assert!(gray_srgb.same_color_encoding(&gray_srgb2));
}

#[test]
fn test_same_color_encoding_icc_profile() {
    let srgb = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::SRGB,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    let icc_a = JxlColorProfile::Icc(vec![0u8; 100]);
    let icc_b = JxlColorProfile::Icc(vec![0u8; 100]); // Same bytes as icc_a
    let icc_c = JxlColorProfile::Icc(vec![1u8; 100]); // Different bytes

    // Mixed types never match
    assert!(!srgb.same_color_encoding(&icc_a));
    assert!(!icc_a.same_color_encoding(&srgb));

    // Identical ICC bytes → same encoding (CMS is a no-op)
    assert!(icc_a.same_color_encoding(&icc_a));
    assert!(icc_a.same_color_encoding(&icc_b));

    // Different ICC bytes → different encoding
    assert!(!icc_a.same_color_encoding(&icc_c));

    // CMYK ICC profiles are never considered same (CMS always needed for K channel)
    let mut cmyk_data = vec![0u8; 100];
    cmyk_data[16..20].copy_from_slice(b"CMYK");
    let cmyk_a = JxlColorProfile::Icc(cmyk_data.clone());
    let cmyk_b = JxlColorProfile::Icc(cmyk_data);
    assert!(!cmyk_a.same_color_encoding(&cmyk_b));
}

#[test]
fn test_same_color_encoding_rgb_vs_grayscale() {
    // RGB vs Grayscale → NOT same
    let rgb = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::SRGB,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    let gray = JxlColorProfile::Simple(JxlColorEncoding::GrayscaleColorSpace {
        white_point: JxlWhitePoint::D65,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    assert!(!rgb.same_color_encoding(&gray));
    assert!(!gray.same_color_encoding(&rgb));
}

/// Verify XYB color profiles generate valid ICC profiles with A2B0/B2A0 tags.
#[test]
fn test_xyb_icc_profile_generation() {
    let xyb = JxlColorProfile::Simple(JxlColorEncoding::XYB {
        rendering_intent: RenderingIntent::Perceptual,
    });

    let icc = xyb.try_as_icc().expect("XYB should generate ICC profile");
    assert!(!icc.is_empty());
    assert!(icc.windows(4).any(|w| w == b"mAB "));
    assert!(icc.windows(4).any(|w| w == b"mBA "));
}
