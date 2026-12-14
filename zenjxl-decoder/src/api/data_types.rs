// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::{headers::extra_channels::ExtraChannel, image::DataTypeTag};
#[cfg(not(feature = "std"))]
use alloc::{string::String, vec, vec::Vec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JxlColorType {
    Grayscale,
    GrayscaleAlpha,
    Rgb,
    Rgba,
    Bgr,
    Bgra,
    /// Four interleaved channels: C, M, Y and K, where K is taken from the
    /// image's Black extra channel. Only valid for color images with a Black
    /// extra channel.
    Cmyk,
}

impl JxlColorType {
    pub fn has_alpha(&self) -> bool {
        match self {
            Self::Grayscale => false,
            Self::GrayscaleAlpha => true,
            Self::Rgb | Self::Bgr => false,
            Self::Rgba | Self::Bgra => true,
            Self::Cmyk => false,
        }
    }
    pub fn samples_per_pixel(&self) -> usize {
        match self {
            Self::Grayscale => 1,
            Self::GrayscaleAlpha => 2,
            Self::Rgb | Self::Bgr => 3,
            Self::Rgba | Self::Bgra | Self::Cmyk => 4,
        }
    }
    pub fn is_grayscale(&self) -> bool {
        match self {
            Self::Grayscale => true,
            Self::GrayscaleAlpha => true,
            Self::Rgb | Self::Bgr => false,
            Self::Rgba | Self::Bgra => false,
            Self::Cmyk => false,
        }
    }
    /// The alpha-carrying variant of this color type, or `None` if it has no
    /// alpha-carrying counterpart (CMYK).
    pub fn add_alpha(&self) -> Option<Self> {
        match self {
            Self::Grayscale | Self::GrayscaleAlpha => Some(Self::GrayscaleAlpha),
            Self::Rgb | Self::Rgba => Some(Self::Rgba),
            Self::Bgr | Self::Bgra => Some(Self::Bgra),
            Self::Cmyk => None,
        }
    }
}

/// VarDCT quantizer fields recovered from a JPEG XL frame's `LfGlobal`
/// section (the lossy quantization state).
///
/// These are the raw bitstream values. Mapping them to an encoder "quality"
/// or Butteraugli distance is encoder-specific and approximate, so it lives in
/// higher-level crates rather than the decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VardctQuantizer {
    /// The frame's `global_scale` field. Larger = coarser quantization
    /// (lower quality). Always >= 1.
    pub global_scale: u32,
    /// The frame's `quant_lf` field — the low-frequency quantization
    /// multiplier. Always >= 1.
    pub quant_lf: u32,
}

impl VardctQuantizer {
    /// `2^16 / global_scale`: the inverse global scale. Larger = finer
    /// quantization (higher quality). This is the objective dequantization
    /// factor, independent of any encoder's quality mapping.
    pub fn inv_global_scale(&self) -> f32 {
        crate::frame::quantizer::GLOBAL_SCALE_DENOM as f32 / self.global_scale as f32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endianness {
    LittleEndian,
    BigEndian,
}

impl Endianness {
    pub fn native() -> Self {
        #[cfg(target_endian = "little")]
        {
            Endianness::LittleEndian
        }
        #[cfg(target_endian = "big")]
        {
            Endianness::BigEndian
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JxlDataFormat {
    U8 {
        bit_depth: u8,
    },
    U16 {
        endianness: Endianness,
        bit_depth: u8,
    },
    F16 {
        endianness: Endianness,
    },
    F32 {
        endianness: Endianness,
    },
}

impl JxlDataFormat {
    pub fn bytes_per_sample(&self) -> usize {
        match self {
            Self::U8 { .. } => 1,
            Self::U16 { .. } | Self::F16 { .. } => 2,
            Self::F32 { .. } => 4,
        }
    }

    pub fn f32() -> Self {
        Self::F32 {
            endianness: Endianness::native(),
        }
    }

    pub(crate) fn data_type(&self) -> DataTypeTag {
        match self {
            JxlDataFormat::U8 { .. } => DataTypeTag::U8,
            JxlDataFormat::U16 { .. } => DataTypeTag::U16,
            JxlDataFormat::F16 { .. } => DataTypeTag::F16,
            JxlDataFormat::F32 { .. } => DataTypeTag::F32,
        }
    }

    /// Returns the byte representation of opaque alpha (1.0) for this format.
    pub(crate) fn opaque_alpha_bytes(&self) -> Vec<u8> {
        match self {
            JxlDataFormat::U8 { bit_depth } => {
                let val = (1u16 << bit_depth) - 1;
                vec![val as u8]
            }
            JxlDataFormat::U16 {
                endianness,
                bit_depth,
            } => {
                let val = (1u32 << bit_depth) - 1;
                let val = val as u16;
                if *endianness == Endianness::LittleEndian {
                    val.to_le_bytes().to_vec()
                } else {
                    val.to_be_bytes().to_vec()
                }
            }
            JxlDataFormat::F16 { endianness } => {
                // 1.0 in f16 is 0x3C00
                let val: u16 = 0x3C00;
                if *endianness == Endianness::LittleEndian {
                    val.to_le_bytes().to_vec()
                } else {
                    val.to_be_bytes().to_vec()
                }
            }
            JxlDataFormat::F32 { endianness } => {
                let val: f32 = 1.0;
                if *endianness == Endianness::LittleEndian {
                    val.to_le_bytes().to_vec()
                } else {
                    val.to_be_bytes().to_vec()
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JxlPixelFormat {
    pub color_type: JxlColorType,
    // None -> ignore
    pub color_data_format: Option<JxlDataFormat>,
    pub extra_channel_format: Vec<Option<JxlDataFormat>>,
}

impl JxlPixelFormat {
    /// Creates an RGBA 8-bit pixel format.
    ///
    /// The `num_extra_channels` extra channels are declared but not requested
    /// (their formats are `None`); pass buffers only for color data.
    pub fn rgba8(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    /// Creates an RGBA 16-bit pixel format.
    pub fn rgba16(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::U16 {
                endianness: Endianness::native(),
                bit_depth: 16,
            }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    /// Creates an RGBA f16 pixel format.
    pub fn rgba_f16(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::F16 {
                endianness: Endianness::native(),
            }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    /// Creates an RGBA f32 pixel format.
    pub fn rgba_f32(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::F32 {
                endianness: Endianness::native(),
            }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    /// Creates an RGB 8-bit pixel format.
    pub fn rgb8(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    /// Creates an RGB 16-bit pixel format.
    pub fn rgb16(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(JxlDataFormat::U16 {
                endianness: Endianness::native(),
                bit_depth: 16,
            }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    /// Creates an RGB f16 pixel format.
    pub fn rgb_f16(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(JxlDataFormat::F16 {
                endianness: Endianness::native(),
            }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    /// Creates an RGB f32 pixel format.
    pub fn rgb_f32(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(JxlDataFormat::F32 {
                endianness: Endianness::native(),
            }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    /// Creates a CMYK 8-bit pixel format.
    pub fn cmyk8(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Cmyk,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }

    /// Creates a CMYK f32 pixel format (native-endian reflectance in `[0.0, 1.0]`).
    pub fn cmyk_f32(num_extra_channels: usize) -> Self {
        Self {
            color_type: JxlColorType::Cmyk,
            color_data_format: Some(JxlDataFormat::f32()),
            extra_channel_format: vec![None; num_extra_channels],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JxlBitDepth {
    Int {
        bits_per_sample: u32,
    },
    Float {
        bits_per_sample: u32,
        exponent_bits_per_sample: u32,
    },
}

impl JxlBitDepth {
    pub fn bits_per_sample(&self) -> u32 {
        match self {
            JxlBitDepth::Int { bits_per_sample: b } => *b,
            JxlBitDepth::Float {
                bits_per_sample: b, ..
            } => *b,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JxlExtraChannel {
    pub ec_type: ExtraChannel,
    pub alpha_associated: bool,
    /// Bits per sample for this extra channel.
    pub bits_per_sample: u32,
    /// Channel name (empty string if unnamed).
    pub name: String,
    /// Dimensional shift (0 = full resolution, 1 = half, etc.).
    pub dim_shift: u32,
}

/// Source sample precision and rendering parameters for one extra channel.
///
/// These describe the encoded channel, not the requested output sample format.
/// Obtain them with [`crate::api::JxlDecoder::extra_channel_details`] using the
/// same index as [`crate::api::JxlBasicInfo::extra_channels`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct JxlExtraChannelDetails {
    /// Original integer or floating-point precision, including exponent bits.
    pub bit_depth: JxlBitDepth,
    /// Spot-color RGBA parameters, present only for a spot-color channel.
    pub spot_color: Option<[f32; 4]>,
    /// CFA channel index, present only for a CFA channel.
    pub cfa_channel: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JxlAnimation {
    pub tps_numerator: u32,
    pub tps_denominator: u32,
    pub num_loops: u32,
    pub have_timecodes: bool,
}

#[derive(Clone, Debug)]
pub struct JxlFrameHeader {
    pub name: String,
    pub duration: Option<f64>,
    /// Frame size (width, height)
    pub size: (usize, usize),
}

/// Source operation for blending color or one extra channel with a reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum JxlLayerBlendMode {
    Replace,
    Add,
    Blend,
    AlphaWeightedAdd,
    Multiply,
}

/// Encoded blend facts, before any decoder composition.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct JxlLayerBlend {
    pub mode: JxlLayerBlendMode,
    /// A native reference slot (0..=3), not a frame index or portable image ID.
    pub source: u32,
    /// Index in the source extra-channel list, used by alpha-based modes.
    pub alpha_channel: u32,
    pub clamp: bool,
}

impl JxlLayerBlend {
    pub(crate) fn from_header(value: &crate::headers::frame_header::BlendingInfo) -> Self {
        use crate::headers::frame_header::BlendingMode as Mode;
        Self {
            mode: match value.mode {
                Mode::Replace => JxlLayerBlendMode::Replace,
                Mode::Add => JxlLayerBlendMode::Add,
                Mode::Blend => JxlLayerBlendMode::Blend,
                Mode::AlphaWeightedAdd => JxlLayerBlendMode::AlphaWeightedAdd,
                Mode::Mul => JxlLayerBlendMode::Multiply,
            },
            source: value.source,
            alpha_channel: value.alpha_channel,
            clamp: value.clamp,
        }
    }
}

/// Local geometry and composition instructions of the current source frame.
/// These are source facts even when the requested pixel output is composited.
/// Reading these facts does not change the requested pixel-output geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct JxlLayerInfo {
    /// Signed placement on the stored presentation canvas; may lie outside it.
    pub origin: (i32, i32),
    /// Full local dimensions, including off-canvas samples.
    pub size: (usize, usize),
    pub color_blend: JxlLayerBlend,
    /// In source extra-channel order, independently of requested output planes.
    pub extra_channel_blends: Vec<JxlLayerBlend>,
    /// Native slot saved by this frame, if later decoding can reference it.
    pub saved_reference: Option<u32>,
    /// A saved reference precedes color transformation, rather than holding the
    /// composed canvas. Such reference storage is internal to native decoding.
    pub saved_before_color_transform: bool,
    /// Source ticks; interpret using the optional basic-info animation clock.
    pub duration_ticks: u32,
    pub is_last: bool,
}

#[cfg(test)]
mod test {
    use super::{JxlColorType, JxlPixelFormat};

    /// The `rgba*` / `rgb*` constructors declare `num_extra_channels` extra
    /// channels but do not request them: every entry is `None` (upstream
    /// jxl-rs #767). Callers that want extra-channel planes fill the entries
    /// in explicitly.
    #[test]
    fn pixel_format_helpers_do_not_request_extra_channels() {
        for (fmt, color_type, samples) in [
            (JxlPixelFormat::rgba8(2), JxlColorType::Rgba, 4),
            (JxlPixelFormat::rgba16(2), JxlColorType::Rgba, 4),
            (JxlPixelFormat::rgba_f16(2), JxlColorType::Rgba, 4),
            (JxlPixelFormat::rgba_f32(2), JxlColorType::Rgba, 4),
            (JxlPixelFormat::rgb8(2), JxlColorType::Rgb, 3),
            (JxlPixelFormat::rgb16(2), JxlColorType::Rgb, 3),
            (JxlPixelFormat::rgb_f16(2), JxlColorType::Rgb, 3),
            (JxlPixelFormat::rgb_f32(2), JxlColorType::Rgb, 3),
        ] {
            assert_eq!(fmt.color_type, color_type);
            assert_eq!(fmt.color_type.samples_per_pixel(), samples);
            assert!(fmt.color_data_format.is_some());
            assert_eq!(fmt.extra_channel_format, vec![None, None]);
        }
    }

    #[test]
    fn add_alpha() {
        for (color_type, expected) in [
            (JxlColorType::Grayscale, Some(JxlColorType::GrayscaleAlpha)),
            (
                JxlColorType::GrayscaleAlpha,
                Some(JxlColorType::GrayscaleAlpha),
            ),
            (JxlColorType::Rgb, Some(JxlColorType::Rgba)),
            (JxlColorType::Rgba, Some(JxlColorType::Rgba)),
            (JxlColorType::Bgr, Some(JxlColorType::Bgra)),
            (JxlColorType::Bgra, Some(JxlColorType::Bgra)),
            (JxlColorType::Cmyk, None),
        ] {
            assert_eq!(color_type.add_alpha(), expected);
        }
    }

    #[test]
    fn cmyk8_shape() {
        let fmt = JxlPixelFormat::cmyk8(1);
        assert_eq!(fmt.color_type, JxlColorType::Cmyk);
        assert_eq!(fmt.color_type.samples_per_pixel(), 4);
        assert!(!fmt.color_type.has_alpha());
        assert!(!fmt.color_type.is_grayscale());
        assert_eq!(fmt.extra_channel_format, vec![None]);
    }

    #[test]
    fn cmyk_f32_shape() {
        let fmt = JxlPixelFormat::cmyk_f32(1);
        assert_eq!(fmt.color_type, JxlColorType::Cmyk);
        assert_eq!(fmt.color_data_format, Some(super::JxlDataFormat::f32()));
        assert_eq!(fmt.color_type.samples_per_pixel(), 4);
        assert!(!fmt.color_type.has_alpha());
        assert!(!fmt.color_type.is_grayscale());
        assert_eq!(fmt.extra_channel_format, vec![None]);
    }
}
