// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! PNG and APNG output through zenpng.
//!
//! Frames are passed to zenpng with an untagged pixel descriptor and their
//! colour description is attached explicitly as metadata: a cICP chunk when
//! the output encoding has H.273 code points, and an iCCP chunk with the
//! output ICC profile otherwise (or in addition, for simple encodings whose
//! code points older readers may not know). Samples are written at the
//! decoded depth (8 or 16 bits) and colour under zero alpha is kept. Stills
//! keep their colour type. zenpng writes APNG frames as RGB or RGBA (gray
//! frames are expanded to RGB, and 16-bit frames are always RGBA16 with
//! opaque alpha where the source has none); sample values are unchanged.

use jxl::api::{
    JxlColorEncoding, JxlColorProfile, JxlColorType, JxlPrimaries, JxlTransferFunction,
    JxlWhitePoint,
};

use crate::dec::{DecodeOutput, OutputDataType};
use color_eyre::eyre::{Result, eyre};
use jxl::api::OwnedRawImage;
use zencodec::Metadata;
use zencodec::animation::FrameDuration;
use zencodec::encode::{AnimationFrameEncoder, EncodeJob, Encoder, EncoderConfig};
use zenpixels::{AlphaMode, ColorSpace, PixelFormat, PixelView, SampleLayout};

use std::io::Write;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn calculate_apng_delay(duration_ms: f64) -> Result<(u16, u16)> {
    if duration_ms < 0.0 {
        return Err(eyre!("Negative frame duration: {}", duration_ms));
    }
    if duration_ms == 0.0 {
        return Ok((0, 1));
    }

    let mut num = duration_ms.round() as u64;
    let mut den = 1000u64;

    let common = gcd(num, den);
    num /= common;
    den /= common;

    if num > u16::MAX as u64 || den > u16::MAX as u64 {
        Err(eyre!(
            "APNG frame delay overflow after GCD: {}/{}",
            num,
            den
        ))
    } else {
        Ok((num as u16, den as u16))
    }
}

fn sample_layout(color_type: JxlColorType, sixteen: bool) -> Result<(SampleLayout, AlphaMode)> {
    let alpha = if color_type.has_alpha() {
        AlphaMode::Straight
    } else {
        AlphaMode::None
    };
    let layout = match (color_type.samples_per_pixel(), sixteen) {
        (1, false) => SampleLayout::GRAY8,
        (2, false) => SampleLayout::GRAYA8,
        (3, false) => SampleLayout::RGB8,
        (4, false) => SampleLayout::RGBA8,
        (1, true) => SampleLayout::GRAY16,
        (2, true) => SampleLayout::GRAYA16,
        (3, true) => SampleLayout::RGB16,
        (4, true) => SampleLayout::RGBA16,
        (n, _) => {
            return Err(eyre!("Invalid number of channels for PNG output {:?}", n));
        }
    };
    Ok((layout, alpha))
}

fn make_cicp(encoding: &JxlColorEncoding) -> Option<zencodec::Cicp> {
    let JxlColorEncoding::RgbColorSpace {
        white_point,
        primaries,
        transfer_function,
        ..
    } = encoding
    else {
        return None;
    };

    let color_primaries = match white_point {
        JxlWhitePoint::DCI if *primaries == JxlPrimaries::P3 => 11,
        JxlWhitePoint::DCI => return None,
        JxlWhitePoint::D65 => match primaries {
            JxlPrimaries::SRGB => 1,
            JxlPrimaries::BT2100 => 9,
            JxlPrimaries::P3 => 12,
            JxlPrimaries::Chromaticities { .. } => return None,
        },
        _ => return None,
    };
    let transfer_characteristics = match transfer_function {
        JxlTransferFunction::BT709 => 1,
        JxlTransferFunction::Linear => 8,
        JxlTransferFunction::SRGB => 13,
        JxlTransferFunction::PQ => 16,
        JxlTransferFunction::DCI => 17,
        JxlTransferFunction::HLG => 18,
        JxlTransferFunction::Gamma(_) => return None,
    };
    Some(zencodec::Cicp::new(
        color_primaries,
        transfer_characteristics,
        0,
        true,
    ))
}

fn is_srgb(encoding: &JxlColorEncoding) -> bool {
    matches!(
        encoding,
        JxlColorEncoding::RgbColorSpace {
            white_point: JxlWhitePoint::D65,
            primaries: JxlPrimaries::SRGB,
            transfer_function: JxlTransferFunction::SRGB,
            ..
        }
    )
}

/// The colour metadata written with the pixels.
///
/// sRGB is signalled by cICP alone. Other simple encodings carry cICP (when
/// representable) plus a generated ICC profile; embedded ICC profiles are
/// written unchanged.
fn colour_metadata(profile: &JxlColorProfile) -> Result<Metadata> {
    let mut meta = Metadata::none();
    match profile {
        JxlColorProfile::Simple(encoding) => {
            if let Some(cicp) = make_cicp(encoding) {
                meta = meta.with_cicp(cicp);
            }
            if !is_srgb(encoding) {
                let icc = encoding
                    .maybe_create_profile()?
                    .ok_or_else(|| eyre!("No ICC profile for {encoding:?}"))?;
                meta = meta.with_icc(icc);
            }
        }
        JxlColorProfile::Icc(icc_bytes) => {
            meta = meta.with_icc(icc_bytes.clone());
        }
    }
    Ok(meta)
}

/// Native-endian, tightly packed copy of one channel image.
fn packed_bytes(chan: &OwnedRawImage, row_bytes: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(row_bytes * height);
    for y in 0..height {
        out.extend_from_slice(&chan.row(y)[..row_bytes]);
    }
    out
}

fn view<'a>(
    bytes: &'a [u8],
    w: u32,
    h: u32,
    row_bytes: usize,
    format: &'a PixelFormat,
) -> Result<PixelView<'a>> {
    PixelView::new(bytes, w, h, row_bytes, format).map_err(|e| eyre!("PNG pixel view: {e}"))
}

fn encoder_config() -> zenpng::PngEncoderConfig {
    zenpng::PngEncoderConfig::new()
        .with_compression(zenpng::Compression::Fast)
        .with_downcast(zenpng::DowncastFlags::none())
        // Keep colour samples under zero alpha: the decoded image is written,
        // not a visually equivalent one.
        .with_preserve_transparent_rgb(true)
}

pub fn to_png<Writer: Write>(
    image_data: &DecodeOutput,
    buf: &mut Writer,
    partial_render: Option<usize>,
) -> Result<()> {
    if image_data.frames[0].channels.len() > 1 {
        eprintln!("Warning: Ignoring non-alpha extra channels.");
    }

    let (width, height) = image_data.size;
    let color_type = image_data.frames[0].color_type;
    let sixteen = match image_data.data_type {
        OutputDataType::U8 => false,
        OutputDataType::U16 => true,
        other => return Err(eyre!("PNG output does not support {other:?} samples")),
    };
    let (layout, alpha) = sample_layout(color_type, sixteen)?;
    let format = PixelFormat::new(
        layout,
        ColorSpace::Untagged {
            total_channels: color_type.samples_per_pixel() as u8,
            alpha,
        },
    )
    .map_err(|e| eyre!("PNG pixel format: {e}"))?;
    let row_bytes = width * layout.bytes_per_pixel();
    let meta = colour_metadata(&image_data.output_profile)?;
    let (w, h) = (
        u32::try_from(width).map_err(|_| eyre!("PNG width {width} too large"))?,
        u32::try_from(height).map_err(|_| eyre!("PNG height {height} too large"))?,
    );

    let frame_bytes = |frame: &crate::dec::ImageFrame| {
        let chan = if let Some(p) = partial_render {
            &frame.partial_renders[p][0]
        } else {
            &frame.channels[0]
        };
        packed_bytes(chan, row_bytes, height)
    };

    let job = encoder_config().job().with_unfiltered_metadata(meta);
    let encoded = if image_data.frames.len() > 1 {
        let loops = image_data
            .jxl_animation
            .as_ref()
            .map_or(0, |anim| anim.num_loops);
        let mut enc = job
            .with_canvas_size(w, h)
            .with_loop_count(Some(loops))
            .animation_frame_encoder()
            .map_err(|e| eyre!("APNG encoder: {e}"))?;
        for frame in &image_data.frames {
            let (num, den) = calculate_apng_delay(frame.duration)?;
            let duration = FrameDuration::new(u64::from(num), u32::from(den))
                .map_err(|e| eyre!("APNG frame delay {num}/{den}: {e:?}"))?;
            let bytes = frame_bytes(frame);
            enc.push_frame_exact(view(&bytes, w, h, row_bytes, &format)?, duration, None)
                .map_err(|e| eyre!("APNG frame: {e}"))?;
        }
        enc.finish(None).map_err(|e| eyre!("APNG encode: {e}"))?
    } else {
        let bytes = frame_bytes(&image_data.frames[0]);
        job.encoder()
            .map_err(|e| eyre!("PNG encoder: {e}"))?
            .encode(view(&bytes, w, h, row_bytes, &format)?)
            .map_err(|e| eyre!("PNG encode: {e}"))?
    };
    buf.write_all(encoded.data())?;
    Ok(())
}
