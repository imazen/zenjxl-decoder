// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::api::{
    JxlCms, JxlColorEncoding, JxlColorProfile, JxlColorType, JxlDataFormat, JxlPixelFormat,
};
use crate::error::{Error, Result};
use crate::features::epf::SigmaSource;
use crate::frame::{DecoderState, Frame, LfGlobalState};
use crate::headers::frame_header::{Encoding, FrameHeader, FrameType};
use crate::headers::{Orientation, color_encoding::ColorSpace, extra_channels::ExtraChannel};
use crate::render::{RenderPipeline, RenderPipelineBuilder, stages::*};
#[cfg(not(feature = "std"))]
use alloc::{boxed::Box, string::ToString, vec};
use whereat::at;

impl Frame {
    /// Add conversion stages for non-float output formats.
    /// This is needed before saving to U8/U16/F16 formats to convert from the pipeline's f32.
    fn add_conversion_stages<P: RenderPipeline>(
        mut pipeline: RenderPipelineBuilder<P>,
        channels: &[usize],
        data_format: JxlDataFormat,
        clamp_range_for_f16: Option<(f32, f32)>,
        dither: bool,
    ) -> RenderPipelineBuilder<P> {
        use crate::render::stages::{
            ConvertF32ToF16Stage, ConvertF32ToU8Stage, ConvertF32ToU16Stage,
        };

        match data_format {
            JxlDataFormat::U8 { bit_depth } => {
                for &channel in channels {
                    pipeline = pipeline
                        .add_inout_stage(ConvertF32ToU8Stage::new(channel, bit_depth, dither));
                }
            }
            JxlDataFormat::U16 { bit_depth, .. } => {
                for &channel in channels {
                    pipeline =
                        pipeline.add_inout_stage(ConvertF32ToU16Stage::new(channel, bit_depth));
                }
            }
            JxlDataFormat::F16 { .. } => {
                for &channel in channels {
                    pipeline = pipeline.add_inout_stage(
                        ConvertF32ToF16Stage::new_with_clamp_range(channel, clamp_range_for_f16),
                    );
                }
            }
            // F32 doesn't need conversion - the pipeline already uses f32
            JxlDataFormat::F32 { .. } => {}
        }
        pipeline
    }

    /// Check if CMS will consume a black channel that the user requested in the output.
    fn check_cms_consumed_black_channel(
        black_channel: Option<usize>,
        in_channels: usize,
        out_channels: usize,
        pixel_format: &JxlPixelFormat,
    ) -> Result<()> {
        if let Some(k_pipeline_idx) = black_channel
            && out_channels < in_channels
        {
            // K channel is consumed (4->3 conversion)
            let k_ec_idx = k_pipeline_idx - 3;
            if pixel_format
                .extra_channel_format
                .get(k_ec_idx)
                .is_some_and(|f| f.is_some())
            {
                return Err(at!(Error::CmsConsumedChannelRequested {
                    channel_index: k_ec_idx,
                    channel_type: "Black".to_string(),
                }));
            }
            // CMYK interleaved output needs the K plane too.
            if pixel_format.color_type == JxlColorType::Cmyk {
                return Err(at!(Error::CmsConsumedChannelRequested {
                    channel_index: k_ec_idx,
                    channel_type: "Black".to_string(),
                }));
            }
        }
        Ok(())
    }

    /// A custom CMS uses the same validated stage for CMYK and RGB. When no
    /// applicable CMS is configured, the legacy mathematical path remains.
    fn try_create_cms_cmyk_stage(
        decoder_state: &DecoderState,
        cms: Option<&dyn JxlCms>,
        black_channel_offset: usize,
        output_profile: &JxlColorProfile,
        max_pixels: usize,
    ) -> Result<Option<CmsStage>> {
        if decoder_state.file_header.image_metadata.xyb_encoded {
            return Ok(None);
        }
        let Some(cms) = cms else { return Ok(None) };
        let Some(input_profile) = &decoder_state.embedded_color_profile else {
            return Ok(None);
        };
        if !input_profile.is_cmyk() {
            return Ok(None);
        }
        if output_profile.channels() != 3 {
            return Err(at!(Error::CmsError(
                "CMYK display conversion requires an RGB destination".into()
            )));
        }
        #[cfg(feature = "threads")]
        let count = if decoder_state.parallel {
            rayon::current_num_threads() + 2
        } else {
            1
        };
        #[cfg(not(feature = "threads"))]
        let count = 1;
        Ok(Some(CmsStage::initialize(
            cms,
            count,
            max_pixels,
            (input_profile.clone(), output_profile.clone()),
            decoder_state
                .file_header
                .image_metadata
                .tone_mapping
                .intensity_target,
            Some(3 + black_channel_offset),
        )?))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_render_pipeline<T: RenderPipeline>(
        decoder_state: &DecoderState,
        frame_header: &FrameHeader,
        lf_global: &LfGlobalState,
        epf_sigma: &Option<SigmaSource>,
        pixel_format: &JxlPixelFormat,
        cms: Option<&dyn JxlCms>,
        input_profile: &JxlColorProfile,
        output_profile: &JxlColorProfile,
    ) -> Result<Box<T>> {
        let num_channels = frame_header.num_extra_channels as usize + 3;
        let num_temp_channels = if frame_header.has_noise() { 3 } else { 0 };
        let metadata = &decoder_state.file_header.image_metadata;
        // Orientation handed to the save stage. When `adjust_orientation` is set
        // (the default), the save stage bakes the stored orientation into the
        // output so the emitted image is upright. When it is cleared (Preserve
        // mode), we pass `Identity` so the save stage performs no spatial
        // transform: pixels are emitted in their stored (coded) orientation and
        // dimensions, and the intrinsic orientation is reported on the basic
        // info for a later baking stage to apply.
        let save_orientation = if decoder_state.adjust_orientation {
            metadata.orientation
        } else {
            Orientation::Identity
        };
        let scratch_limit = if frame_header.encoding == Encoding::Modular {
            // TODO(veluca, upstream #812): have modular mode participate in
            // buffer reuse instead.
            Some(0)
        } else {
            None
        };
        let mut pipeline = RenderPipelineBuilder::<T>::new(
            num_channels + num_temp_channels,
            frame_header.size_upsampled(),
            frame_header.upsampling.ilog2() as usize,
            frame_header.log_group_dim(),
        )
        .with_memory_tracker(decoder_state.memory_tracker.clone())
        .with_group_scratch_buffers_limit(scratch_limit);

        let num_api_buffers = core::iter::once(&pixel_format.color_data_format)
            .chain(pixel_format.extra_channel_format.iter())
            .filter(|x| x.is_some())
            .count();
        assert_eq!(
            pixel_format.extra_channel_format.len(),
            frame_header.num_extra_channels as usize
        );
        #[cfg(test)]
        let capture_raw_layers =
            decoder_state.capture_raw_layers && frame_header.frame_type == FrameType::RegularFrame;
        #[cfg(not(test))]
        let capture_raw_layers = false;
        if num_api_buffers == 0
            && frame_header.lf_level == 0
            && !frame_header.can_be_referenced
            && !capture_raw_layers
        {
            return pipeline.build();
        }

        if frame_header.encoding == Encoding::Modular {
            if decoder_state.file_header.image_metadata.xyb_encoded {
                pipeline = pipeline
                    .add_inout_stage(ConvertModularXYBToF32Stage::new(0, &lf_global.lf_quant))
            } else {
                for i in 0..3 {
                    pipeline = pipeline
                        .add_inout_stage(ConvertModularToF32Stage::new(i, metadata.bit_depth));
                }
            }
        }
        for i in 3..num_channels {
            // Use each extra channel's own bit depth, not the image's metadata bit depth
            let ec_bit_depth = metadata.extra_channel_info[i - 3].bit_depth();
            pipeline = pipeline.add_inout_stage(ConvertModularToF32Stage::new(i, ec_bit_depth));
        }

        for c in 0..3 {
            if frame_header.hshift(c) != 0 {
                pipeline = pipeline.add_inout_stage(HorizontalChromaUpsample::new(c));
            }
            if frame_header.vshift(c) != 0 {
                pipeline = pipeline.add_inout_stage(VerticalChromaUpsample::new(c));
            }
        }

        let filters = &frame_header.restoration_filter;
        if filters.gab {
            pipeline = pipeline
                .add_inout_stage(GaborishStage::new(
                    0,
                    filters.gab_x_weight1,
                    filters.gab_x_weight2,
                ))
                .add_inout_stage(GaborishStage::new(
                    1,
                    filters.gab_y_weight1,
                    filters.gab_y_weight2,
                ))
                .add_inout_stage(GaborishStage::new(
                    2,
                    filters.gab_b_weight1,
                    filters.gab_b_weight2,
                ));
        }

        let rf = &frame_header.restoration_filter;
        if rf.epf_iters >= 3 {
            pipeline = pipeline.add_inout_stage(Epf0Stage::new(
                rf.epf_pass0_sigma_scale,
                rf.epf_border_sad_mul,
                rf.epf_channel_scale,
                epf_sigma.clone().unwrap(),
            ))
        }
        if rf.epf_iters >= 1 {
            pipeline = pipeline.add_inout_stage(Epf1Stage::new(
                1.0,
                rf.epf_border_sad_mul,
                rf.epf_channel_scale,
                epf_sigma.clone().unwrap(),
            ))
        }
        if rf.epf_iters >= 2 {
            pipeline = pipeline.add_inout_stage(Epf2Stage::new(
                rf.epf_pass2_sigma_scale,
                rf.epf_border_sad_mul,
                rf.epf_channel_scale,
                epf_sigma.clone().unwrap(),
            ))
        }

        let late_ec_upsample = frame_header.upsampling > 1
            && frame_header
                .ec_upsampling
                .iter()
                .all(|x| *x == frame_header.upsampling);

        if !late_ec_upsample {
            let transform_data = &decoder_state.file_header.transform_data;
            for (ec, ec_up) in frame_header.ec_upsampling.iter().enumerate() {
                if *ec_up > 1 {
                    pipeline = match *ec_up {
                        2 => pipeline.add_inout_stage(Upsample2x::new(transform_data, 3 + ec)),
                        4 => pipeline.add_inout_stage(Upsample4x::new(transform_data, 3 + ec)),
                        8 => pipeline.add_inout_stage(Upsample8x::new(transform_data, 3 + ec)),
                        _ => unreachable!(),
                    };
                }
            }
        }

        if frame_header.has_patches() {
            pipeline = pipeline.add_inplace_stage(PatchesStage {
                patches: lf_global.patches.clone().unwrap(),
                extra_channels: metadata.extra_channel_info.clone(),
                decoder_state: decoder_state.reference_frames.clone(),
            })
        }

        if frame_header.has_splines() {
            pipeline = pipeline.add_inplace_stage(SplinesStage::new(
                lf_global.splines.clone().unwrap(),
                frame_header.size(),
                &lf_global.color_correlation_params.unwrap_or_default(),
                decoder_state.high_precision,
                decoder_state.limits.max_codestream_level,
            )?)
        }

        if frame_header.upsampling > 1 {
            let transform_data = &decoder_state.file_header.transform_data;
            let nb_channels = if late_ec_upsample {
                3 + frame_header.ec_upsampling.len()
            } else {
                3
            };
            for c in 0..nb_channels {
                pipeline = match frame_header.upsampling {
                    2 => pipeline.add_inout_stage(Upsample2x::new(transform_data, c)),
                    4 => pipeline.add_inout_stage(Upsample4x::new(transform_data, c)),
                    8 => pipeline.add_inout_stage(Upsample8x::new(transform_data, c)),
                    _ => unreachable!(),
                };
            }
        }

        if frame_header.has_noise() {
            pipeline = pipeline
                .add_inout_stage(ConvolveNoiseStage::new(num_channels))
                .add_inout_stage(ConvolveNoiseStage::new(num_channels + 1))
                .add_inout_stage(ConvolveNoiseStage::new(num_channels + 2))
                .add_inplace_stage(AddNoiseStage::new(
                    *lf_global.noise.as_ref().unwrap(),
                    lf_global.color_correlation_params.unwrap_or_default(),
                    num_channels,
                ));
        }

        // Calculate the actual number of API-provided buffers based on pixel_format.
        // This is the number of buffers the caller provides, NOT the theoretical max.
        // When extra_channel_format[i] is None, that channel doesn't get a buffer.
        let num_api_buffers = core::iter::once(&pixel_format.color_data_format)
            .chain(pixel_format.extra_channel_format.iter())
            .filter(|x| x.is_some())
            .count();
        assert_eq!(
            pixel_format.extra_channel_format.len(),
            frame_header.num_extra_channels as usize
        );

        assert!(frame_header.lf_level == 0 || !frame_header.can_be_referenced);

        if frame_header.lf_level != 0 {
            for i in 0..3 {
                pipeline = pipeline.add_save_stage(
                    &[i],
                    Orientation::Identity,
                    num_api_buffers + i,
                    JxlColorType::Grayscale,
                    JxlDataFormat::f32(),
                    false,
                );
            }
        }
        if frame_header.can_be_referenced && frame_header.save_before_ct {
            for i in 0..num_channels {
                pipeline = pipeline.add_save_stage(
                    &[i],
                    Orientation::Identity,
                    num_api_buffers + i,
                    JxlColorType::Grayscale,
                    JxlDataFormat::f32(),
                    false,
                );
            }
        }

        let output_color_info = OutputColorInfo::from_header(&decoder_state.file_header)?;

        // Determine output TF: use output profile's TF if available, else fall back to embedded profile's TF.
        // Note: output_color_info (luminances, opsin matrix) always comes from the embedded profile;
        // CMS handles any primaries conversion if the output profile differs.
        let output_tf = output_profile
            .transfer_function()
            .map(|tf| {
                TransferFunction::from_api_tf(
                    tf,
                    output_color_info.intensity_target,
                    output_color_info.luminances,
                )
            })
            .unwrap_or_else(|| output_color_info.tf.clone());

        // Clamp transfer-domain values while converting to f16 so we don't
        // emit wild out-of-range values to downstream consumers.
        //
        // PQ has a bounded signal domain [0,1].
        // HLG may carry modest overshoot/undershoot (e.g. from narrow-range
        // workflows), so preserve headroom with a looser clamp.
        let clamp_range_for_f16 = match &output_tf {
            TransferFunction::Pq { .. } => Some((0.0, 1.0)),
            TransferFunction::Hlg { .. } => Some((-0.074, 1.1)),
            _ => None,
        };

        // Find the Black (K) extra channel if present.
        // In JXL, CMYK is stored as 3 color channels (CMY) + K as extra channel.
        // Pipeline index of K = extra_channel_index + 3
        let black_channel: Option<usize> = decoder_state
            .file_header
            .image_metadata
            .extra_channel_info
            .iter()
            .enumerate()
            .find(|x| x.1.ec_type == ExtraChannel::Black)
            .map(|(k_idx, _)| k_idx + 3);

        let xyb_encoded = decoder_state.file_header.image_metadata.xyb_encoded;
        let has_black_channel = black_channel.is_some();

        // Pre-check: can we fuse XYB inverse + sRGB TF + u8 conversion into one stage?
        // All conditions checked here are available before CMS; the CMS check comes later.
        let has_spot_colors = decoder_state.render_spotcolors
            && decoder_state
                .file_header
                .image_metadata
                .extra_channel_info
                .iter()
                .any(|info| info.ec_type == ExtraChannel::SpotColor);
        // References saved after the color transform must contain output-space
        // floats before the save stage. Deferring CT/TF to the u8 writer would
        // save XYB or linear RGB instead and corrupt later blending/extension.
        let saves_color_reference = frame_header.can_be_referenced && !frame_header.save_before_ct;
        let mut fuse_xyb_u8: Option<(u8, TransferFunction)> = None;
        if xyb_encoded
            && !frame_header.do_ycbcr
            && !output_tf.is_linear()
            && matches!(
                &output_tf,
                TransferFunction::Srgb | TransferFunction::Gamma(_)
            )
            && let Some(JxlDataFormat::U8 { bit_depth }) = pixel_format.color_data_format
            && !has_black_channel
            && !frame_header.needs_blending()
            && !saves_color_reference
            && !has_spot_colors
            && !decoder_state.premultiply_output
        {
            // Defer XybStage — will be fused with TF + u8.
            fuse_xyb_u8 = Some((bit_depth, output_tf.clone()));
        }

        if frame_header.do_ycbcr {
            pipeline = pipeline.add_inplace_stage(YcbcrToRgbStage::new(0));
        } else if xyb_encoded && fuse_xyb_u8.is_none() {
            pipeline = pipeline.add_inplace_stage(XybStage::new(0, output_color_info.clone()));
        }

        // Insert tone mapping stage if desired_intensity_target differs from
        // the image's embedded intensity target. This matches libjxl's
        // ToneMappingStage (stage_tone_mapping.cc). The stage operates on
        // display-referred linear RGB, so it must come after XYB decode and
        // before FromLinearStage / CMS.
        let orig_intensity_target = output_color_info.intensity_target;
        if let Some(desired) = decoder_state.desired_intensity_target
            && (desired - orig_intensity_target).abs() > f32::EPSILON
            && xyb_encoded
        {
            match &output_color_info.tf {
                TransferFunction::Pq { .. } => {
                    pipeline = pipeline.add_inplace_stage(ToneMappingStage::pq(
                        0,
                        orig_intensity_target,
                        desired,
                        output_color_info.luminances,
                    ));
                }
                TransferFunction::Hlg { .. } => {
                    pipeline = pipeline.add_inplace_stage(ToneMappingStage::hlg(
                        0,
                        orig_intensity_target,
                        desired,
                        output_color_info.luminances,
                    ));
                }
                _ => {
                    // Tone mapping only applies to HDR transfer functions
                }
            }
        }

        // Insert CMS stage if profiles differ.
        // Following libjxl: use EITHER CMS OR FromLinearStage, never both.
        // - If output matches original encoding: only FromLinearStage is needed
        // - If output differs: CMS handles everything including TF conversion
        //
        // For XYB images, XybStage outputs LINEAR data in the embedded profile's primaries,
        // so the CMS input should be the LINEAR version of the embedded profile.
        // For ICC embedded profiles with XYB, XybStage outputs linear sRGB (see xyb.rs).
        let cms_input_profile = if xyb_encoded {
            // XYB outputs linear, so use linear version of input profile for CMS
            input_profile.with_linear_tf().or_else(|| {
                // For ICC profiles with XYB, XybStage outputs linear sRGB
                Some(JxlColorProfile::Simple(JxlColorEncoding::linear_srgb(
                    false,
                )))
            })
        } else {
            // Non-XYB: data is in the embedded profile's space including TF
            Some(input_profile.clone())
        };

        // Compare ORIGINAL input profile (not linearized cms_input_profile) with output.
        // This matches libjxl (53042ec5) dec_xyb.cc:184:
        //   color_encoding_is_original = orig_color_encoding.SameColorEncoding(c_desired);
        let color_encoding_is_original = input_profile.same_color_encoding(output_profile);

        // Also check if the CMS would be a no-op: for XYB images, the CMS input is the
        // linearized version of the embedded profile. If this matches the output profile,
        // the CMS transform would be identity but may introduce clamping artifacts
        // (e.g., moxcms clamps TRC LUT to [0,1], losing out-of-gamut values).
        let cms_would_be_identity = cms_input_profile
            .as_ref()
            .is_some_and(|cms_in| cms_in.same_color_encoding(output_profile));

        let mut cms_used = false;

        // Skip CMS if channel counts differ (grayscale↔RGB) - like libjxl's not_mixing_color_and_grey.
        // Exception: CMYK (4) → RGB (3) is allowed via CMS.
        let src_channels = cms_input_profile
            .as_ref()
            .map(|p| p.channels())
            .unwrap_or(3);
        let dst_channels = output_profile.channels();
        let channel_counts_compatible =
            src_channels == dst_channels || (src_channels == 4 && dst_channels == 3);

        // CMYK (a 4-channel CMS input that carries a Black extra channel) is
        // converted by a shared CMS stage scheduled — for layered images — after
        // blending in CMYK space. Running the general CmsStage here as well would
        // double-convert and destroy the color (the first pass consumes K and
        // outputs ~black, the second pass mangles that). (#37)
        let cmyk_via_dedicated_stage = src_channels == 4 && black_channel.is_some();
        if !color_encoding_is_original
            && !cms_would_be_identity
            && channel_counts_compatible
            && !cmyk_via_dedicated_stage
            && let Some(cms) = cms
            && let Some(cms_input) = cms_input_profile
        {
            // Use frame width as max_pixels since rows can be that wide
            let max_pixels = frame_header.size_upsampled().0;
            // Use CMS input profile's channel count, matching libjxl's c_src_.Channels()
            // For CMYK, channels() returns 4; for RGB, 3; for grayscale, 1.
            let in_channels = cms_input.channels();
            // Create enough transformers for parallel rendering threads.
            #[cfg(feature = "threads")]
            let num_transforms = if decoder_state.parallel {
                rayon::current_num_threads() + 2
            } else {
                1
            };
            #[cfg(not(feature = "threads"))]
            let num_transforms = 1;
            // XYB's CMS input is RGB even when its source profile was CMYK.
            let cms_black_channel = if in_channels == 4 {
                black_channel
            } else {
                None
            };
            Self::check_cms_consumed_black_channel(
                cms_black_channel,
                in_channels,
                output_profile.channels(),
                pixel_format,
            )?;
            pipeline = pipeline.add_inplace_stage(CmsStage::initialize(
                cms,
                num_transforms,
                max_pixels,
                (cms_input, output_profile.clone()),
                output_color_info.intensity_target,
                cms_black_channel,
            )?);
            cms_used = true;
        }

        // For non-XYB CMYK images, blending and reference frame recording
        // happen in CMYK space, so CMYK -> RGB conversion is deferred until
        // after blending/saving. For XYB-encoded images that carry a Black
        // extra channel, inverse XYB already decodes the three color channels
        // into sRGB (not CMY ink values), so blending/references stay in sRGB
        // and neither CMYK ICC conversion nor BlackChannelStage applies.
        let cmyk_needs_deferred_cms = has_black_channel
            && !xyb_encoded
            && (frame_header.needs_blending()
                || (frame_header.can_be_referenced && !frame_header.save_before_ct));

        // A caller asking for interleaved CMYK, or for the Black channel itself,
        // wants the image's native ink values — what libjxl returns when no colour
        // conversion is requested. Folding K into C/M/Y here would hand back
        // C·K, M·K, Y·K instead of C, M, Y.
        let raw_cmyk_requested = pixel_format.color_type == JxlColorType::Cmyk
            || black_channel.is_some_and(|k| {
                pixel_format
                    .extra_channel_format
                    .get(k - 3)
                    .is_some_and(|f| f.is_some())
            });

        // If CMS was used, the full XYB+TF+u8 fusion is not possible — fall back.
        // We deferred XybStage earlier, so we need to add it now plus the separate TF stage.
        if fuse_xyb_u8.is_some() && cms_used {
            fuse_xyb_u8 = None;
            pipeline = pipeline.add_inplace_stage(XybStage::new(0, output_color_info.clone()));
        }

        // XYB output is linear, so apply transfer function:
        // - Only if output is non-linear AND
        // - CMS was not used (CMS already handles the full conversion including TF)
        //
        // When full XYB+TF+U8 fusion is active, skip both FromLinearStage and XybStage —
        // XybToU8Stage handles all three in one SIMD pass.
        // When only sRGB+U8 fusion is active (non-XYB or CMS fallback), FromLinearSrgbToU8Stage
        // handles the TF+u8 conversion.
        let mut fuse_srgb_to_u8_bit_depth: Option<u8> = None;
        if fuse_xyb_u8.is_some() {
            // Full fusion path: XYB+TF+U8 all handled at conversion stage
        } else if xyb_encoded && !output_tf.is_linear() && !cms_used {
            if let TransferFunction::Srgb = &output_tf
                && let Some(JxlDataFormat::U8 { bit_depth }) = pixel_format.color_data_format
                && !has_black_channel
                && !frame_header.needs_blending()
                && !saves_color_reference
                && !has_spot_colors
                && !decoder_state.premultiply_output
            {
                fuse_srgb_to_u8_bit_depth = Some(bit_depth);
            }
            if fuse_srgb_to_u8_bit_depth.is_none() {
                pipeline = pipeline.add_inplace_stage(FromLinearStage::new(0, output_tf.clone()));
            }
        }

        // For non-XYB CMYK images that don't need deferred CMS, apply Black channel conversion here
        if has_black_channel && !xyb_encoded && !cmyk_needs_deferred_cms && !raw_cmyk_requested {
            for (i, info) in decoder_state
                .file_header
                .image_metadata
                .extra_channel_info
                .iter()
                .enumerate()
            {
                if info.ec_type == ExtraChannel::Black {
                    // Try to use CMS-based CMYK conversion if we have:
                    // 1. A CMS implementation available
                    // 2. An embedded CMYK ICC profile
                    if let Some(cms_stage) = Self::try_create_cms_cmyk_stage(
                        decoder_state,
                        cms,
                        i,
                        output_profile,
                        frame_header
                            .size_upsampled()
                            .0
                            .max(decoder_state.file_header.size.xsize() as usize),
                    )? {
                        pipeline = pipeline.add_inplace_stage(cms_stage);
                    } else {
                        // Fall back to simple K multiplication: R = C * K, G = M * K, B = Y * K
                        pipeline = pipeline.add_inplace_stage(BlackChannelStage::new(i));
                    }
                }
            }
        }

        // Probe the native local sample grid before blending and canvas extension.
        // Saves do not modify the planes used to build subsequent references.
        #[cfg(test)]
        if decoder_state.capture_raw_layers && frame_header.frame_type == FrameType::RegularFrame {
            let first_buffer = num_api_buffers
                + if frame_header.can_be_referenced {
                    num_channels
                } else {
                    0
                };
            for channel in 0..num_channels {
                pipeline = pipeline.add_save_stage(
                    &[channel],
                    Orientation::Identity,
                    first_buffer + channel,
                    JxlColorType::Grayscale,
                    JxlDataFormat::f32(),
                    false,
                );
            }
        }

        if !decoder_state.coalescing && frame_header.frame_type == FrameType::RegularFrame {
            pipeline = Self::add_local_f32_output(pipeline, decoder_state, pixel_format)?;
        }

        if frame_header.needs_blending() {
            pipeline = pipeline.add_inplace_stage(BlendingStage::new(
                frame_header,
                &decoder_state.file_header,
                decoder_state.reference_frames.clone(),
            )?);
        }
        let image_size = (
            decoder_state.file_header.size.xsize() as usize,
            decoder_state.file_header.size.ysize() as usize,
        );
        if frame_header.needs_extend(image_size) {
            pipeline = pipeline.add_extend_stage(ExtendToImageDimensionsStage::new(
                frame_header,
                &decoder_state.file_header,
                decoder_state.reference_frames.clone(),
            )?);
        }

        // For CMYK images that need deferred CMS, save reference in CMYK space (before CMS)
        // and apply CMS conversion after. This is critical: blending must happen in CMYK space.
        if cmyk_needs_deferred_cms {
            // Save reference in CMYK space (before CMS conversion)
            if frame_header.can_be_referenced && !frame_header.save_before_ct {
                for i in 0..num_channels {
                    pipeline = pipeline.add_save_stage(
                        &[i],
                        Orientation::Identity,
                        num_api_buffers + i,
                        JxlColorType::Grayscale,
                        JxlDataFormat::f32(),
                        false,
                    );
                }
            }

            // Apply CMS conversion (CMYK -> RGB) after blending/saving
            for (i, info) in decoder_state
                .file_header
                .image_metadata
                .extra_channel_info
                .iter()
                .enumerate()
            {
                if info.ec_type == ExtraChannel::Black && !raw_cmyk_requested {
                    if let Some(cms_stage) = Self::try_create_cms_cmyk_stage(
                        decoder_state,
                        cms,
                        i,
                        output_profile,
                        frame_header
                            .size_upsampled()
                            .0
                            .max(decoder_state.file_header.size.xsize() as usize),
                    )? {
                        pipeline = pipeline.add_inplace_stage(cms_stage);
                    } else {
                        pipeline = pipeline.add_inplace_stage(BlackChannelStage::new(i));
                    }
                }
            }
        }

        // For non-CMYK images (or CMYK that doesn't need deferred CMS), save reference after CT
        if frame_header.can_be_referenced
            && !frame_header.save_before_ct
            && !cmyk_needs_deferred_cms
        {
            for i in 0..num_channels {
                pipeline = pipeline.add_save_stage(
                    &[i],
                    Orientation::Identity,
                    num_api_buffers + i,
                    JxlColorType::Grayscale,
                    JxlDataFormat::f32(),
                    false,
                );
            }
        }

        if decoder_state.render_spotcolors {
            for (i, info) in decoder_state
                .file_header
                .image_metadata
                .extra_channel_info
                .iter()
                .enumerate()
            {
                if info.ec_type == ExtraChannel::SpotColor {
                    pipeline = pipeline
                        .add_inplace_stage(SpotColorStage::new(i, info.spot_color.unwrap()));
                }
            }
        }

        if frame_header.is_visible() && decoder_state.coalescing {
            let color_space = decoder_state
                .file_header
                .image_metadata
                .color_encoding
                .color_space;
            let num_color_channels = if color_space == ColorSpace::Gray {
                1
            } else {
                3
            };
            // Find the alpha channel info (index and metadata) if the color type requires alpha
            let alpha_channel_info = if pixel_format.color_type.has_alpha() {
                decoder_state
                    .file_header
                    .image_metadata
                    .extra_channel_info
                    .iter()
                    .enumerate()
                    .find(|x| x.1.ec_type == ExtraChannel::Alpha)
            } else {
                None
            };
            let alpha_in_color = alpha_channel_info.map(|x| x.0 + 3);
            // Check if the source alpha is already premultiplied (alpha_associated)
            let source_alpha_associated =
                alpha_channel_info.is_some_and(|(_, info)| info.alpha_associated());
            if pixel_format.color_type.is_grayscale() && num_color_channels == 3 {
                return Err(at!(Error::NotGrayscale));
            }
            // Determine if we need to fill opaque alpha:
            // - color_type requests alpha (has_alpha() is true)
            // - but no actual alpha channel exists in the image (alpha_in_color is None)
            let fill_opaque_alpha = pixel_format.color_type.has_alpha() && alpha_in_color.is_none();

            // Determine if we should premultiply:
            // - premultiply_output is requested
            // - there is an alpha channel in the output
            // - source is not already premultiplied (to avoid double-premultiplication)
            let should_premultiply = decoder_state.premultiply_output
                && alpha_in_color.is_some()
                && !source_alpha_associated;

            // A false premultiply_output preserves the source association;
            // neither this writer nor the CMS option requests unpremultiplication.

            // For CMYK output, interleave the Black extra channel as the
            // fourth channel. This requires a color image with a Black extra
            // channel.
            let black_in_color = if pixel_format.color_type == JxlColorType::Cmyk {
                let black_channel = decoder_state
                    .file_header
                    .image_metadata
                    .extra_channel_info
                    .iter()
                    .position(|info| info.ec_type == ExtraChannel::Black);
                match (num_color_channels, black_channel) {
                    (3, Some(index)) => Some(index + 3),
                    _ => return Err(at!(Error::NotCmyk)),
                }
            } else {
                None
            };
            let cmyk_channels;
            let color_source_channels: &[usize] = if let Some(black) = black_in_color {
                cmyk_channels = [0, 1, 2, black];
                &cmyk_channels
            } else {
                match (pixel_format.color_type.is_grayscale(), alpha_in_color) {
                    (true, None) => &[0],
                    (true, Some(c)) => &[0, c],
                    (false, None) => &[0, 1, 2],
                    (false, Some(c)) => &[0, 1, 2, c],
                }
            };
            // `output_buffer_index` walks the PACKED position in the caller's
            // api buffer list — color first (if requested), then each
            // *requested* (`Some`) extra channel in order. This must match
            // `num_api_buffers` above and the packed buffer Vec built at decode
            // time. The previous absolute extra-channel index (`1 + i`) desynced
            // from the packed buffers whenever an extra channel was unrequested
            // (`None`, e.g. alpha folded into color) or color itself was absent,
            // indexing past the end of `buffers` — the spot-colour decode panic.
            let mut output_buffer_index = 0usize;
            // Blue-noise dither for every u8 conversion stage below (see
            // render::stages::dither); a decoder-wide option so that every
            // u8-producing stage agrees.
            let dither = decoder_state.dither_u8;
            if let Some(df) = &pixel_format.color_data_format {
                // Add premultiply stage if needed (before conversion to output format)
                if should_premultiply && let Some(alpha_channel) = alpha_in_color {
                    // Premultiply the channels of the OUTPUT color type: a
                    // grayscale source expanded to RGB(A) output has three
                    // color channels in the pipeline by now, and all of them
                    // must be premultiplied or the expanded copies stay
                    // straight (upstream jxl-rs #903).
                    let num_output_color_channels = if pixel_format.color_type.is_grayscale() {
                        1
                    } else {
                        3
                    };
                    pipeline = pipeline.add_inplace_stage(PremultiplyAlphaStage::new(
                        0,
                        num_output_color_channels,
                        alpha_channel,
                    ));
                }
                // Add conversion stages for non-float output formats.
                // Full fusion: XYB+TF+U8 in one stage (XybToU8Stage)
                // Partial fusion: sRGB+U8 in one stage (FromLinearSrgbToU8Stage)
                // No fusion: separate stages
                if let Some((bit_depth, ref tf)) = fuse_xyb_u8 {
                    use crate::render::stages::ConvertF32ToU8Stage;
                    pipeline = pipeline.add_inout_stage(XybToU8Stage::new(
                        0,
                        output_color_info.clone(),
                        bit_depth,
                        tf.clone(),
                        dither,
                    ));
                    // Alpha channel still needs plain f32→u8 conversion (no TF/XYB)
                    for &channel in color_source_channels.iter().filter(|&&c| c >= 3) {
                        pipeline = pipeline
                            .add_inout_stage(ConvertF32ToU8Stage::new(channel, bit_depth, dither));
                    }
                } else if let Some(bit_depth) = fuse_srgb_to_u8_bit_depth {
                    use crate::render::stages::{ConvertF32ToU8Stage, FromLinearSrgbToU8Stage};
                    pipeline = pipeline
                        .add_inout_stage(FromLinearSrgbToU8Stage::new(0, bit_depth, dither));
                    // Alpha channel still needs plain f32→u8 conversion (no TF)
                    for &channel in color_source_channels.iter().filter(|&&c| c >= 3) {
                        pipeline = pipeline
                            .add_inout_stage(ConvertF32ToU8Stage::new(channel, bit_depth, dither));
                    }
                } else {
                    pipeline = Self::add_conversion_stages(
                        pipeline,
                        color_source_channels,
                        *df,
                        clamp_range_for_f16,
                        dither,
                    );
                }
                pipeline = pipeline.add_save_stage(
                    color_source_channels,
                    save_orientation,
                    output_buffer_index,
                    pixel_format.color_type,
                    *df,
                    fill_opaque_alpha,
                );
                output_buffer_index += 1;
            }
            for (i, format) in pixel_format.extra_channel_format
                [..frame_header.num_extra_channels as usize]
                .iter()
                .enumerate()
            {
                if let Some(df) = format {
                    // Add conversion stages for non-float output formats
                    pipeline = Self::add_conversion_stages(pipeline, &[3 + i], *df, None, dither);
                    pipeline = pipeline.add_save_stage(
                        &[3 + i],
                        save_orientation,
                        output_buffer_index,
                        JxlColorType::Grayscale,
                        *df,
                        false,
                    );
                    output_buffer_index += 1;
                }
            }
        }
        pipeline.build()
    }

    /// A non-mutating output branch before composition. The supported sample
    /// representation needs no conversion, so subsequent reference saves see
    /// exactly the same float planes. Guards run before section allocation.
    fn add_local_f32_output<T: RenderPipeline>(
        mut pipeline: RenderPipelineBuilder<T>,
        state: &DecoderState,
        format: &JxlPixelFormat,
    ) -> Result<RenderPipelineBuilder<T>> {
        let metadata = &state.file_header.image_metadata;
        if format.color_type.is_grayscale()
            && metadata.color_encoding.color_space != ColorSpace::Gray
        {
            return Err(at!(Error::NotGrayscale));
        }
        let alpha = format
            .color_type
            .has_alpha()
            .then(|| {
                metadata
                    .extra_channel_info
                    .iter()
                    .position(|e| e.ec_type == ExtraChannel::Alpha)
            })
            .flatten()
            .map(|i| i + 3);
        let mut channels = if format.color_type.is_grayscale() {
            vec![0]
        } else {
            vec![0, 1, 2]
        };
        if let Some(alpha) = alpha {
            channels.push(alpha);
        }
        if format.color_type == JxlColorType::Cmyk {
            let black = metadata
                .extra_channel_info
                .iter()
                .position(|e| e.ec_type == ExtraChannel::Black)
                .ok_or_else(|| at!(Error::NotCmyk))?;
            channels.push(black + 3);
        }
        let mut index = 0;
        if let Some(df) = format.color_data_format {
            pipeline = pipeline.add_save_stage(
                &channels,
                Orientation::Identity,
                index,
                format.color_type,
                df,
                format.color_type.has_alpha() && alpha.is_none(),
            );
            index += 1;
        }
        for (channel, df) in format.extra_channel_format.iter().enumerate() {
            if let Some(df) = df {
                pipeline = pipeline.add_save_stage(
                    &[channel + 3],
                    Orientation::Identity,
                    index,
                    JxlColorType::Grayscale,
                    *df,
                    false,
                );
                index += 1;
            }
        }
        Ok(pipeline)
    }
}
