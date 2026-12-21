// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use alloc::boxed::Box;

use whereat::at;
use zencodec::{
    ImageInfo,
    decode::DecodeDetails,
    gainmap::{DecodedGainMap, GainMapInfo, GainMapPresence, GainMapRender, GainMapSource},
};
use zenpixels::{
    AlphaMode, ChannelOrder, ColorSpace, ContentLightLevel, HdrMetadata, hdr::MasteringDisplay,
};

use crate::{
    api::{GainMapBundle, JxlOutputReservation},
    util::MemoryTracker,
};

use super::{
    CODEC, CodecError, CodecResult, Error, ImageError, ImageFormat, JxlCodestreamLevel,
    JxlDecodeJob, JxlDecoder, Orientation, OrientationHint, PixelBuf, PixelFormat, buffer_error,
    complete, native_error, output_bytes, render,
};

pub(super) fn parse_description(payload: &[u8]) -> Option<HdrMetadata> {
    let mut mastering = None;
    let mut light = payload;
    if matches!(payload.len(), 24 | 28) {
        let (fields, rest) = payload.split_first_chunk::<24>()?;
        let coords = fields[..16].as_chunks::<2>().0;
        let xy = |index| f32::from(u16::from_be_bytes(coords[index])) / 50_000.0;
        let nits = |start| {
            let bytes = fields[start..][..4].try_into().unwrap();
            (f64::from(u32::from_be_bytes(bytes)) / 10_000.0) as f32
        };
        mastering = Some(MasteringDisplay::new(
            [[xy(0), xy(1)], [xy(2), xy(3)], [xy(4), xy(5)]],
            [xy(6), xy(7)],
            nits(16),
            nits(20),
        ));
        light = rest;
    }
    let content = match light {
        [a, b, c, d] => Some(ContentLightLevel::new(
            u16::from_be_bytes([*a, *b]),
            u16::from_be_bytes([*c, *d]),
        )),
        [] if mastering.is_some() => None,
        _ => return None,
    };
    Some(HdrMetadata::new(content, mastering))
}

pub(super) fn metadata(bundle: &GainMapBundle) -> CodecResult<GainMapInfo> {
    describe_gain_map(&bundle.metadata, &bundle.gain_map_codestream)
}

pub(super) fn describe_gain_map(metadata: &[u8], codestream: &[u8]) -> CodecResult<GainMapInfo> {
    let params = zenmeta::gainmap::parse_iso21496_metadata(
        metadata,
        zenmeta::gainmap::Iso21496Format::JxlJhgm,
    )
    .map_err(malformed)?;
    if !codestream.starts_with(&crate::api::CODESTREAM_SIGNATURE) {
        return Err(native_error(at!(Error::InvalidSignature)));
    }
    let header =
        crate::api::read_header_with(codestream, crate::api::JxlDecoderLimits::restrictive())
            .map_err(native_error)?;
    let (width, height) = header.info.coded_size;
    Ok(GainMapInfo::new(
        params,
        width as u32,
        height as u32,
        header.embedded_profile.channels() as u8,
    )
    .with_bit_depth(header.info.bit_depth.bits_per_sample() as u8))
}

pub(super) fn description(info: &ImageInfo) -> HdrMetadata {
    HdrMetadata::new(
        info.source_color.content_light_level,
        info.source_color.mastering_display,
    )
}

struct GainPixels {
    pixels: PixelBuf,
    _memory: JxlOutputReservation,
}

fn gain_pixels(
    job: &JxlDecodeJob,
    data: &[u8],
    tracker: &MemoryTracker,
) -> CodecResult<GainPixels> {
    let mut input = data;
    let mut auxiliary = job.clone();
    auxiliary.config.still_level = JxlCodestreamLevel::Level5;
    auxiliary.orientation = OrientationHint::Preserve;
    auxiliary.gain_map_render = GainMapRender::BaseOnly;
    let options = auxiliary.options(false, false);
    let has_cms = options.has_cms();
    let mut decoder =
        complete(JxlDecoder::with_memory_tracker(options, tracker.clone()).process(&mut input))?;
    let header = auxiliary.configure_header(&mut decoder, &[], has_cms)?;
    if header.info.is_animation() || header.info.orientation != Orientation::Identity {
        return Err(malformed(Error::InvalidGainMap(
            "gain map must use stored still coordinates".into(),
        )));
    }
    let (width, height) = header.native_size;
    let bytes = output_bytes(width, height, &header.format)?;
    let memory = decoder.reserve_output_bytes(bytes).map_err(native_error)?;
    let frame = complete(decoder.process(&mut input))?;
    let mut pixels = PixelBuf::new(width, height, header.format).map_err(buffer_error)?;
    render(frame, &mut input, &mut pixels)?;
    let channels = match pixels.format().layout().order() {
        ChannelOrder::Gray => 1,
        ChannelOrder::Rgb => 3,
        _ => {
            return Err(malformed(Error::InvalidGainMap(
                "gain map must contain gray or RGB samples".into(),
            )));
        }
    };
    let pixels = pixels
        .relabel_color(ColorSpace::untagged(channels, AlphaMode::None))
        .map_err(buffer_error)?;
    Ok(GainPixels {
        pixels,
        _memory: memory,
    })
}

pub(super) fn finish_gain_map(
    job: &JxlDecodeJob,
    base: PixelBuf,
    mut info: ImageInfo,
    bundle: Option<GainMapBundle>,
    tracker: MemoryTracker,
    preferred: &[PixelFormat],
) -> CodecResult<(PixelBuf, DecodeDetails, Option<JxlOutputReservation>)> {
    let Some(bundle) = bundle else {
        return Ok((
            base,
            DecodeDetails::new(info.with_gain_map(GainMapPresence::Absent)),
            None,
        ));
    };
    let requested = !matches!(job.gain_map_render, GainMapRender::BaseOnly) || job.extract_gain_map;
    let metadata = match metadata(&bundle) {
        Ok(metadata) => metadata,
        Err(error) if requested => return Err(error),
        Err(_) => return Ok((base, DecodeDetails::new(info), None)),
    };
    info.gain_map = GainMapPresence::Available(Box::new(metadata.clone()));
    let mut details = DecodeDetails::new(info);
    let (base, reservation) = match job.gain_map_render {
        GainMapRender::BaseOnly => (base, None),
        #[cfg(feature = "reconstruct-hdr")]
        GainMapRender::ReconstructHdr { .. } => reconstruct(
            job,
            base,
            &mut details.info,
            &bundle,
            &metadata,
            &tracker,
            preferred,
        )?,
        _ => {
            let GainPixels { pixels, _memory } =
                gain_pixels(job, &bundle.gain_map_codestream, &tracker)?;
            let gain = DecodedGainMap::try_new(pixels, metadata.clone()).map_err(malformed)?;
            details.extensions.insert(gain);
            (base, None)
        }
    };
    if requested {
        details.extensions.insert(GainMapSource::new(
            bundle.gain_map_codestream,
            ImageFormat::Jxl,
            metadata,
        ));
    }
    #[cfg(not(feature = "reconstruct-hdr"))]
    let _ = preferred;
    Ok((base, details, reservation))
}

#[cfg(feature = "reconstruct-hdr")]
fn reconstruct(
    job: &JxlDecodeJob,
    base: PixelBuf,
    info: &mut ImageInfo,
    bundle: &GainMapBundle,
    metadata: &GainMapInfo,
    tracker: &MemoryTracker,
    preferred: &[PixelFormat],
) -> CodecResult<(PixelBuf, Option<JxlOutputReservation>)> {
    use zencodec::gainmap::{GainMapColorSpace, GainMapDirection};
    use zenpixels::{
        DiffuseWhite, GridRegistration, GroupRole, ImageView, PlaneGroupView, SampleLayout,
        SampleType, Transfer,
    };
    use zenpixels_convert::{
        ConvertPolicy,
        gainmap::{
            GainMapApplier, GainMapApplyConfig, GainMapOrientation, apply_gain_map_with,
            full_reconstruction_headroom_stops,
        },
        measure::{LightLevelMethod, measure_content_light_level_with_pulse},
    };

    let GainMapRender::ReconstructHdr { target_headroom } = job.gain_map_render else {
        unreachable!("reconstruction is selected by the gain map render mode");
    };
    if target_headroom.is_some_and(|target| !target.is_finite() || target <= 0.0) {
        return Err(at!(CodecError::new(
            CODEC,
            super::RequestError::Invalid(zencodec::errors::InvalidKind::Parameters).into()
        )));
    }
    let params = &metadata.params;
    if params.backward_direction() == Some(true)
        || params.direction() == Some(GainMapDirection::Reverse)
    {
        if target_headroom
            .is_some_and(|target| target < libm::exp2f(params.base_hdr_headroom().to_f32()))
        {
            return Err(super::unsupported(
                super::UnsupportedOperation::DecodePolicy,
            ));
        }
        return Ok((base, None));
    }
    let alpha = base.format().color().alpha();
    if params.application_space() != GainMapColorSpace::Base || alpha == AlphaMode::Premultiplied {
        return Err(super::unsupported(super::UnsupportedOperation::PixelFormat));
    }
    let gain = gain_pixels(job, &bundle.gain_map_codestream, tracker)?;
    if gain.pixels.format().layout().sample() != SampleType::U8 {
        return Err(super::unsupported(super::UnsupportedOperation::PixelFormat));
    }

    let base_view = base.as_view().with_orientation(Orientation::Identity);
    let map_view = gain
        .pixels
        .as_view()
        .with_orientation(Orientation::Identity);
    let registration = if base_view.size() == map_view.size() {
        GridRegistration::CoSited
    } else {
        GridRegistration::Proportional
    };
    let groups = [PlaneGroupView::new(
        GroupRole::gain_map(params.clone(), None),
        registration,
        map_view,
    )];
    let dual = ImageView::with_groups(base_view, &groups).map_err(malformed)?;
    let config = match target_headroom {
        Some(boost) => GainMapApplyConfig::from_display_boost_linear(boost.max(1.0)),
        None => GainMapApplyConfig::alternate_rendition(),
    }
    .with_orientation(GainMapOrientation::RequireIdentity)
    .with_policy(ConvertPolicy::working_linear());
    let white = DiffuseWhite::BT2408;
    let dst_layout = if preferred
        .iter()
        .any(|format| format.layout().sample() == SampleType::F16)
    {
        SampleLayout::RGBAF16
    } else {
        SampleLayout::RGBAF32
    };
    let destination_alpha = if alpha == AlphaMode::None {
        AlphaMode::Straight
    } else {
        alpha
    };
    let applier = GainMapApplier::for_view(&dual, &config).map_err(convert_error)?;
    let color = applier
        .destination_format()
        .color()
        .clone()
        .with_transfer(Transfer::Linear)
        .with_alpha(destination_alpha)
        .with_diffuse_white(white);
    let descriptor = PixelFormat::new(dst_layout, color).map_err(malformed)?;
    let bytes = output_bytes(base.width(), base.height(), &descriptor)?;
    let reservation = JxlOutputReservation::new(tracker.clone(), bytes).map_err(native_error)?;
    let hdr = apply_gain_map_with(
        &dual,
        &config.with_destination_format(descriptor),
        Some(&job.pulse),
    )
    .map_err(convert_error)?;
    let cll = measure_content_light_level_with_pulse(
        &hdr.as_view(),
        white,
        None,
        LightLevelMethod::MaxRgb,
        Some(&job.pulse),
    )
    .map_err(convert_error)?;
    let primaries = hdr
        .format()
        .color()
        .effective_custom_primaries()
        .ok_or_else(|| super::unsupported(super::UnsupportedOperation::PixelFormat))?;
    let (r, g, b) = primaries.chromaticity();
    let xy = |(x, y)| [x, y];
    let mastering = MasteringDisplay::new(
        [xy(r), xy(g), xy(b)],
        xy(primaries.white_point().xy()),
        white.nits() * libm::exp2f(full_reconstruction_headroom_stops(params)),
        0.0,
    );
    info.source_color.content_light_level = Some(cll);
    info.source_color.mastering_display = Some(mastering);
    info.source_color.diffuse_white = Some(white);
    let hdr = hdr.with_hdr(HdrMetadata::new(Some(cll), Some(mastering)));
    Ok((hdr, Some(reservation)))
}

#[cfg(feature = "reconstruct-hdr")]
fn convert_error(error: whereat::At<zenpixels_convert::ConvertError>) -> whereat::At<CodecError> {
    use zenpixels_convert::ConvertError;
    error.map_error(|error| {
        let category = match &error {
            ConvertError::Cancelled(reason) => (*reason).into(),
            ConvertError::AllocationFailed => super::ResourceError::OutOfMemory.into(),
            _ => super::RequestError::Unsupported(super::UnsupportedOperation::PixelFormat).into(),
        };
        CodecError::from_parts(CODEC, category, Box::new(error))
    })
}

fn malformed(error: impl core::error::Error + Send + Sync + 'static) -> whereat::At<CodecError> {
    at!(CodecError::from_parts(
        CODEC,
        ImageError::Malformed.into(),
        Box::new(error)
    ))
}
