// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Pure-Rust Little CMS (`lcms`) color management system implementation for JPEG XL.
//!
//! Provides [`Lcms`], a `#![forbid(unsafe_code)]` [`JxlCms`] backend built on
//! the [`lcms`](https://crates.io/crates/lcms) crate (a bit-exact port of
//! Little CMS 2.20). Transforms are linked once per [`JxlCms::initialize_transforms`]
//! call into a shared immutable [`lcms::api::Plan`] and paired with lightweight
//! per-worker scratch buffers so parallel rendering runs lock-free.

use std::sync::Arc;

use lcms::api::{
    ColorSpace, FloatCurveMode, Format, Intent, Plan, PlanOptions, Profile, Scratch, flags,
};
use whereat::at;

use crate::api::JxlColorProfile;
use crate::error::{Error, Result};

use super::color::{JxlCms, JxlCmsTransformer};

/// Pure-Rust ICC color management backend powered by [`lcms`](https://crates.io/crates/lcms).
///
/// Uses relative colorimetric rendering intent with black-point compensation
/// and high-resolution precalculation, matching `libjxl`'s `djxl` LCMS path.
#[derive(Default, Clone, Debug)]
pub struct Lcms;

impl Lcms {
    /// Creates a new [`Lcms`] color management provider.
    pub fn new() -> Self {
        Self
    }
}

/// Maps an ICC profile's color space to its channel count and packed `f32` LCMS format.
fn color_space_to_f32_format(cs: ColorSpace) -> Result<(usize, Format)> {
    match cs {
        ColorSpace::Gray => Ok((1, Format::GRAY_FLT)),
        ColorSpace::Rgb => Ok((3, Format::RGB_FLT)),
        ColorSpace::Cmyk => Ok((4, Format::CMYK_FLT)),
        ColorSpace::Lab => Ok((3, Format::LAB_FLT)),
        ColorSpace::Xyz => Ok((3, Format::XYZ_FLT)),
        other => Err(at!(Error::CmsError(format!(
            "unsupported ICC color space: {other}"
        )))),
    }
}

/// Per-worker transformer sharing an immutable [`Plan`] with a dedicated [`Scratch`].
struct LcmsTransformer {
    plan: Arc<Plan>,
    scratch: Scratch,
    input_channels: usize,
    output_channels: usize,
    cmyk_input: Vec<f32>,
}

impl JxlCms for Lcms {
    fn initialize_transforms(
        &self,
        n: usize,
        _max_pixels_per_transform: usize,
        input: JxlColorProfile,
        output: JxlColorProfile,
        intensity_target: f32,
    ) -> Result<(usize, Vec<Box<dyn JxlCmsTransformer + Send + Sync>>)> {
        let input_icc = input
            .try_as_icc_with_intensity_target(intensity_target)?
            .ok_or_else(|| {
                at!(Error::CmsError(
                    "Cannot create ICC for input profile".into()
                ))
            })?;
        let output_icc = output
            .try_as_icc_with_intensity_target(intensity_target)?
            .ok_or_else(|| {
                at!(Error::CmsError(
                    "Cannot create ICC for output profile".into()
                ))
            })?;

        let src_profile = Profile::open(input_icc.as_slice()).map_err(|e| {
            at!(Error::CmsError(format!(
                "lcms failed to parse input ICC: {e}"
            )))
        })?;
        let dst_profile = Profile::open(output_icc.as_slice()).map_err(|e| {
            at!(Error::CmsError(format!(
                "lcms failed to parse output ICC: {e}"
            )))
        })?;

        let (input_channels, input_format) = color_space_to_f32_format(src_profile.color_space())?;
        let (output_channels, output_format) =
            color_space_to_f32_format(dst_profile.color_space())?;

        // Link once and share the immutable Plan across all `n` workers.
        // `FloatCurveMode::SampledHdr` uses log-spaced SIMD tables (<= 4e-6
        // end-to-end relative error on [0, 1] SDR and HDR > 1.0, exact fallback
        // outside domain and on CMYK/CLUT transforms) instead of per-pixel pow().
        let plan_options = PlanOptions::new()
            .intent(Intent::RelativeColorimetric)
            .flags(flags::NO_CACHE | flags::BLACK_POINT_COMPENSATION | flags::HIGH_RES_PRECALC)
            .float_curve_mode(FloatCurveMode::SampledHdr);
        let plan = Arc::new(
            Plan::with_options(
                &src_profile,
                &dst_profile,
                input_format,
                output_format,
                &plan_options,
            )
            .map_err(|e| {
                at!(Error::CmsError(format!(
                    "lcms failed to create transform: {e}"
                )))
            })?,
        );

        let mut transforms: Vec<Box<dyn JxlCmsTransformer + Send + Sync>> = Vec::with_capacity(n);
        for _ in 0..n {
            transforms.push(Box::new(LcmsTransformer {
                scratch: plan.scratch(),
                plan: Arc::clone(&plan),
                input_channels,
                output_channels,
                cmyk_input: Vec::new(),
            }));
        }

        Ok((output_channels, transforms))
    }
}

impl JxlCmsTransformer for LcmsTransformer {
    fn do_transform(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        if !input.len().is_multiple_of(self.input_channels) {
            return Err(at!(Error::CmsError(format!(
                "Input buffer length {} is not a multiple of {} channels",
                input.len(),
                self.input_channels
            ))));
        }
        let num_pixels = input.len() / self.input_channels;
        let expected_output_len = num_pixels * self.output_channels;
        if output.len() < expected_output_len {
            return Err(at!(Error::CmsError(format!(
                "Output buffer too small: expected {expected_output_len}, got {}",
                output.len()
            ))));
        }

        // JxlCmsTransformer supplies reflectance (1 = no ink).
        // LCMS CMYK_FLT represents ink percentages (0..100).
        let input = if self.input_channels == 4 {
            self.cmyk_input.clear();
            self.cmyk_input.try_reserve(input.len()).map_err(|error| {
                at!(Error::CmsError(format!(
                    "Cannot allocate CMYK transform input: {error}"
                )))
            })?;
            self.cmyk_input
                .extend(input.iter().map(|value| 100.0 - 100.0 * value));
            self.cmyk_input.as_slice()
        } else {
            input
        };

        self.plan
            .apply_pixels(&mut self.scratch, input, &mut output[..expected_output_len]);

        // LCMS writes ink percentages too; JxlCmsTransformer returns reflectance.
        if self.output_channels == 4 {
            for value in &mut output[..expected_output_len] {
                *value = 1.0 - *value / 100.0;
            }
        }

        Ok(())
    }

    fn do_transform_inplace(&mut self, inout: &mut [f32]) -> Result<()> {
        if self.input_channels != self.output_channels {
            return Err(at!(Error::CmsError(
                "in-place transform requires same input/output channel count".to_string(),
            )));
        }
        if !inout.len().is_multiple_of(self.input_channels) {
            return Err(at!(Error::CmsError(format!(
                "In-place buffer length {} is not a multiple of {} channels",
                inout.len(),
                self.input_channels
            ))));
        }

        if self.input_channels == 4 {
            for value in inout.iter_mut() {
                *value = 100.0 - 100.0 * *value;
            }
        }

        self.plan
            .apply_in_place(&mut self.scratch, bytemuck::cast_slice_mut(inout));

        if self.output_channels == 4 {
            for value in inout.iter_mut() {
                *value = 1.0 - *value / 100.0;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{
        JxlColorEncoding, JxlPrimaries, JxlTransferFunction, JxlWhitePoint, RenderingIntent,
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

    /// The embedded CMYK profile of the committed `cmyk_layers.jxl` fixture.
    fn cmyk_layers_profile() -> JxlColorProfile {
        use crate::api::{
            JxlCodestreamLevel, JxlDecoder, JxlDecoderLimits, JxlDecoderOptions, ProcessingResult,
            states,
        };
        let data = crate::util::test::fixture_bytes("conformance_test_images/cmyk_layers.jxl");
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

    /// CMYK -> sRGB matches libjxl's lcms2 path (relative colorimetric with
    /// black-point compensation), as `djxl` produces it. Expected values come
    /// from lcms2 2.18 with `cmsFLAGS_BLACKPOINTCOMPENSATION | cmsFLAGS_HIGHRESPRECALC`.
    #[test]
    fn cmyk_to_srgb_matches_lcms2_relative_bpc() -> Result<()> {
        let (channels, mut transforms) = Lcms.initialize_transforms(
            1,
            1,
            cmyk_layers_profile(),
            JxlColorProfile::Simple(JxlColorEncoding::srgb(false)),
            255.0,
        )?;
        assert_eq!(channels, 3);
        let cases: [([f32; 4], [Option<f32>; 3]); 4] = [
            (
                [0.2863, 1.0, 0.6706, 1.0],
                [Some(0.11756), Some(0.73633), Some(0.72557)],
            ),
            (
                [0.2347, 0.9601, 0.5918, 0.9813],
                [Some(-0.0645), Some(0.6791), None],
            ),
            (
                [1.0, 1.0, 1.0, 0.0],
                [Some(0.13583), Some(0.12103), Some(0.12434)],
            ),
            ([1.0, 1.0, 1.0, 1.0], [Some(1.0), Some(1.0), Some(1.0)]),
        ];
        for (jxl, want) in cases {
            let mut got = [0.0f32; 3];
            transforms[0].do_transform(&jxl, &mut got)?;
            for (c, want) in want.iter().enumerate() {
                let Some(want) = *want else { continue };
                assert!(
                    (got[c] - want).abs() < 0.001,
                    "CMYK {jxl:?} channel {c}: got {}, lcms2 {want}",
                    got[c]
                );
            }
        }
        Ok(())
    }

    /// `JxlCmsTransformer` samples are reflectance on both sides (1 = no ink).
    #[test]
    fn cmyk_destination_returns_reflectance() -> Result<()> {
        let (channels, mut transforms) =
            Lcms.initialize_transforms(1, 4, srgb_profile(), cmyk_layers_profile(), 255.0)?;
        assert_eq!(channels, 4);
        let mut paper = [0.0f32; 4];
        transforms[0].do_transform(&[1.0, 1.0, 1.0], &mut paper)?;
        for value in paper {
            assert!((value - 1.0).abs() < 0.01, "white as ink: {paper:?}");
        }

        let (_, mut transforms) =
            Lcms.initialize_transforms(1, 4, cmyk_layers_profile(), cmyk_layers_profile(), 255.0)?;
        let mut inout = [1.0f32; 4];
        transforms[0].do_transform_inplace(&mut inout)?;
        for value in inout {
            assert!((value - 1.0).abs() < 0.01, "no ink in place: {inout:?}");
        }
        Ok(())
    }

    /// Full 512x512 CMYK conformance fixture matches every byte of `djxl`'s
    /// Little CMS reference output.
    #[test]
    fn cmyk_fixture_matches_djxl_bytes() {
        let input = crate::util::test::fixture_bytes("conformance_test_images/cmyk_layers.jxl");
        let options = crate::api::JxlDecoderOptions::default()
            .with_limits(
                crate::api::JxlDecoderLimits::default()
                    .with_max_codestream_level(crate::api::JxlCodestreamLevel::Level10),
            )
            .with_cms(Box::new(Lcms));
        let image = crate::api::decode_with(&input, options).unwrap();
        assert_eq!((image.width, image.height, image.channels), (512, 512, 4));
        let hash = image.data.iter().fold(0xcbf29ce484222325u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
        });
        assert_eq!(hash, 0xd931c4898c628de9);
    }

    #[test]
    fn transform_migrates_between_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Lcms>();
        assert_send_sync::<LcmsTransformer>();

        let (_, mut transforms) = Lcms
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
        std::thread::spawn(move || drop(transform)).join().unwrap();
    }

    #[test]
    fn test_srgb_identity_transform() -> Result<()> {
        let cms = Lcms::new();
        let srgb = srgb_profile();

        let (output_channels, mut transforms) =
            cms.initialize_transforms(1, 1024, srgb.clone(), srgb, 255.0)?;

        assert_eq!(output_channels, 3);
        assert_eq!(transforms.len(), 1);

        let input = [0.5f32, 0.3, 0.8];
        let mut output = [0.0f32; 3];

        transforms[0].do_transform(&input, &mut output)?;

        assert!((output[0] - 0.5).abs() < 0.01);
        assert!((output[1] - 0.3).abs() < 0.01);
        assert!((output[2] - 0.8).abs() < 0.01);

        Ok(())
    }

    #[test]
    fn test_srgb_to_display_p3() -> Result<()> {
        let cms = Lcms::new();
        let srgb = srgb_profile();
        let p3 = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
            white_point: JxlWhitePoint::D65,
            primaries: JxlPrimaries::P3,
            transfer_function: JxlTransferFunction::SRGB,
            rendering_intent: RenderingIntent::Relative,
        });

        let (output_channels, mut transforms) =
            cms.initialize_transforms(1, 1024, srgb, p3, 255.0)?;

        assert_eq!(output_channels, 3);
        assert_eq!(transforms.len(), 1);

        let srgb_red = [1.0f32, 0.0, 0.0];
        let mut p3_output = [0.0f32; 3];

        transforms[0].do_transform(&srgb_red, &mut p3_output)?;

        assert!(p3_output[0] > 0.8 && p3_output[0] < 1.0);
        assert!(p3_output[1] > 0.0);
        assert!(p3_output[2] > 0.0);

        Ok(())
    }
}

// Regression tests from jxl-rs f370be42, with only the crate path adapted.
#[cfg(test)]
mod upstream_tests {
    use crate::api::{
        JxlColorEncoding, JxlPrimaries, JxlTransferFunction, JxlWhitePoint, RenderingIntent,
    };

    use super::*;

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

    #[test]
    fn test_create_transform() {
        let cms = Lcms;
        let result =
            cms.initialize_transforms(1, 1024, srgb_profile(), linear_srgb_profile(), 255.0);
        assert!(result.is_ok());
        let (output_channels, transforms) = result.unwrap();
        assert_eq!(output_channels, 3);
        assert_eq!(transforms.len(), 1);
    }

    #[test]
    fn test_transform_identity() {
        let cms = Lcms;
        let (_, mut transforms) = cms
            .initialize_transforms(1, 1024, srgb_profile(), srgb_profile(), 255.0)
            .unwrap();

        let input = [0.5f32; 3];
        let mut output = [0.0f32; 3];

        transforms[0].do_transform(&input, &mut output).unwrap();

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
        let cms = Lcms;
        let (_, mut transforms) = cms
            .initialize_transforms(1, 1024, srgb_profile(), linear_srgb_profile(), 255.0)
            .unwrap();

        let input = [0.5f32; 3];
        let mut output = [0.0f32; 3];

        transforms[0].do_transform(&input, &mut output).unwrap();

        for (i, element) in output.into_iter().enumerate() {
            assert!(
                (element - 0.214).abs() < 0.01,
                "Output {i} = {element}, expected ~0.214",
            );
        }
    }

    #[test]
    fn test_transform_hdr_pq_tonemap() {
        let cms = Lcms;
        let pq_bt2100 = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
            white_point: JxlWhitePoint::D65,
            primaries: JxlPrimaries::BT2100,
            transfer_function: JxlTransferFunction::PQ,
            rendering_intent: RenderingIntent::Relative,
        });
        let linear_bt2100 = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
            white_point: JxlWhitePoint::D65,
            primaries: JxlPrimaries::BT2100,
            transfer_function: JxlTransferFunction::Linear,
            rendering_intent: RenderingIntent::Relative,
        });
        let (_, mut transforms) = cms
            .initialize_transforms(1, 1024, pq_bt2100, linear_bt2100, 1000.0)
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
        for (i, (&actual, expected)) in output.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 0.01,
                "Output {i} = {actual}, expected ~{expected}",
            );
        }
    }
}
