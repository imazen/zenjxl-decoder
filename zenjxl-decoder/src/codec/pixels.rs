// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use alloc::{sync::Arc, vec};
use zenpixels::{
    AlphaMode, ChannelOrder, Cicp, ColorSpace, CustomPrimaries, Gamma, HlgMode, PixelFormat,
    Primaries, RenderingIntent, SampleLayout, SampleType, SignalRange, Transfer,
};

use crate::api::{
    Endianness, ExtraChannel, JxlBitDepth, JxlColorEncoding, JxlColorProfile, JxlColorType,
    JxlDataFormat, JxlDecoder, JxlPixelFormat, JxlPrimaries, JxlTransferFunction, JxlWhitePoint,
    states::WithImageInfo,
};

pub(super) fn select_format(
    decoder: &mut JxlDecoder<WithImageInfo>,
    preferred: &[PixelFormat],
    has_cms: bool,
) -> crate::Result<PixelFormat> {
    let info = decoder.basic_info();
    let profile = decoder.embedded_color_profile();
    let gray = profile.channels() == 1;
    let alpha = info
        .extra_channels
        .iter()
        .find(|channel| channel.ec_type == ExtraChannel::Alpha);
    let alpha_mode = match alpha {
        Some(channel) if channel.alpha_associated => AlphaMode::Premultiplied,
        Some(_) => AlphaMode::Straight,
        None => AlphaMode::Opaque,
    };
    let native_sample = match info.bit_depth {
        JxlBitDepth::Int {
            bits_per_sample: 1..=8,
        } => SampleType::U8,
        JxlBitDepth::Int {
            bits_per_sample: 9..=16,
        } => SampleType::U16,
        _ => SampleType::F32,
    };
    let native_order = match (gray, alpha.is_some()) {
        (true, false) => ChannelOrder::Gray,
        (true, true) => ChannelOrder::GrayAlpha,
        (false, false) => ChannelOrder::Rgb,
        (false, true) => ChannelOrder::Rgba,
    };
    let cmyk = has_cms && info.uses_original_profile && profile.is_cmyk();
    let selected = preferred.iter().map(PixelFormat::layout).find(|layout| {
        let supports_sample = match layout.sample() {
            SampleType::U8 => native_sample == SampleType::U8,
            SampleType::U16 => native_sample != SampleType::F32,
            SampleType::F32 => true,
            _ => false,
        };
        let supports_order = match layout.order() {
            ChannelOrder::Gray | ChannelOrder::GrayAlpha => gray,
            ChannelOrder::Rgb | ChannelOrder::Rgba | ChannelOrder::Bgra => true,
            ChannelOrder::CmykInverted => cmyk,
            _ => false,
        };
        layout.packing().is_full() && supports_sample && supports_order
    });
    let layout = selected.unwrap_or(SampleLayout::new(native_sample, native_order));
    let order = layout.order();
    let color_type = match order {
        ChannelOrder::Gray => JxlColorType::Grayscale,
        ChannelOrder::GrayAlpha => JxlColorType::GrayscaleAlpha,
        ChannelOrder::Rgb => JxlColorType::Rgb,
        ChannelOrder::Rgba => JxlColorType::Rgba,
        ChannelOrder::Bgra => JxlColorType::Bgra,
        ChannelOrder::CmykInverted => JxlColorType::Cmyk,
        _ => unreachable!("unsupported output order"),
    };
    let color_data_format = match layout.sample() {
        SampleType::U8 => JxlDataFormat::U8 { bit_depth: 8 },
        SampleType::U16 => JxlDataFormat::U16 {
            bit_depth: 16,
            endianness: Endianness::native(),
        },
        SampleType::F32 => JxlDataFormat::f32(),
        _ => unreachable!("unsupported output sample"),
    };
    let original_cmyk = (color_type == JxlColorType::Cmyk).then(|| profile.clone());
    decoder.set_pixel_format(JxlPixelFormat {
        color_type,
        color_data_format: Some(color_data_format),
        extra_channel_format: vec![None; info.extra_channels.len()],
    });
    if let Some(profile) = original_cmyk {
        decoder.set_output_color_profile(profile)?;
    }
    let alpha = if order.has_alpha_slot() {
        alpha_mode
    } else {
        AlphaMode::None
    };
    let profile = decoder.output_color_profile();
    let color = match profile {
        JxlColorProfile::Icc(icc) if order.is_cmyk_family() => {
            ColorSpace::cmyk(true, alpha, Some(Arc::from(icc.as_slice())))
        }
        JxlColorProfile::Icc(icc) => ColorSpace::from_icc(
            Arc::from(icc.as_slice()),
            alpha,
            RenderingIntent::RelativeColorimetric,
        )
        .unwrap_or_else(|_| ColorSpace::untagged(order.channels() as u8, alpha)),
        JxlColorProfile::Simple(encoding) => structured_color(encoding, order, alpha),
    };
    Ok(PixelFormat::new(layout, color).unwrap_or_else(|_| {
        PixelFormat::new_const(layout, ColorSpace::untagged(order.channels() as u8, alpha))
    }))
}

fn structured_color(
    encoding: &JxlColorEncoding,
    order: ChannelOrder,
    alpha: AlphaMode,
) -> ColorSpace {
    let (white, primaries, transfer) = match encoding {
        JxlColorEncoding::RgbColorSpace {
            white_point,
            primaries,
            transfer_function,
            ..
        } => (white_point, primaries, transfer(transfer_function)),
        JxlColorEncoding::GrayscaleColorSpace {
            white_point,
            transfer_function,
            ..
        } => (
            white_point,
            &JxlPrimaries::SRGB,
            transfer(transfer_function),
        ),
        JxlColorEncoding::XYB { .. } => return ColorSpace::untagged(order.channels() as u8, alpha),
    };
    if order.is_gray_family() {
        return ColorSpace::gray(transfer, SignalRange::Full, alpha, None);
    }
    let primaries = match (primaries, white) {
        (JxlPrimaries::SRGB, JxlWhitePoint::D65) => Primaries::Bt709,
        (JxlPrimaries::BT2100, JxlWhitePoint::D65) => Primaries::Bt2020,
        (JxlPrimaries::P3, JxlWhitePoint::D65) => Primaries::DisplayP3,
        (JxlPrimaries::P3, JxlWhitePoint::DCI) => Primaries::DciP3,
        (p, w) => {
            let [r, g, b] = p.to_xy_coords();
            if let Some(custom) = CustomPrimaries::new(r, g, b, w.to_xy_coords()) {
                return ColorSpace::rgb_custom(custom, transfer, SignalRange::Full, alpha, None);
            }
            Primaries::Unknown
        }
    };
    ColorSpace::rgb(primaries, transfer, SignalRange::Full, alpha, None)
}

fn transfer(function: &JxlTransferFunction) -> Transfer {
    match function {
        JxlTransferFunction::BT709 => Transfer::Bt709,
        JxlTransferFunction::Linear => Transfer::Linear,
        JxlTransferFunction::SRGB => Transfer::Srgb,
        JxlTransferFunction::PQ => Transfer::Pq,
        JxlTransferFunction::HLG => Transfer::Hlg(HlgMode::Scene),
        JxlTransferFunction::DCI => Transfer::Gamma(Gamma::DCI_2_6),
        JxlTransferFunction::Gamma(value) => {
            Gamma::from_encoding_gamma(*value).map_or(Transfer::Unknown, Transfer::Gamma)
        }
    }
}

pub(super) fn source_cicp(profile: &JxlColorProfile) -> Option<Cicp> {
    let JxlColorProfile::Simple(encoding) = profile else {
        return None;
    };
    let (primaries, transfer) = match encoding {
        JxlColorEncoding::RgbColorSpace {
            primaries,
            white_point,
            transfer_function,
            ..
        } => {
            let cp = match (primaries, white_point) {
                (JxlPrimaries::SRGB, JxlWhitePoint::D65) => 1,
                (JxlPrimaries::BT2100, JxlWhitePoint::D65) => 9,
                (JxlPrimaries::P3, JxlWhitePoint::DCI) => 11,
                (JxlPrimaries::P3, JxlWhitePoint::D65) => 12,
                _ => return None,
            };
            (cp, transfer_function)
        }
        JxlColorEncoding::GrayscaleColorSpace {
            transfer_function, ..
        } => (1, transfer_function),
        JxlColorEncoding::XYB { .. } => return None,
    };
    let tc = match transfer {
        JxlTransferFunction::BT709 => 1,
        JxlTransferFunction::Linear => 8,
        JxlTransferFunction::SRGB => 13,
        JxlTransferFunction::PQ => 16,
        JxlTransferFunction::HLG => 18,
        JxlTransferFunction::DCI | JxlTransferFunction::Gamma(_) => return None,
    };
    Some(Cicp::new(primaries, tc, 0, true))
}
