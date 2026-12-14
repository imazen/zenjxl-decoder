// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use super::*;
#[cfg(test)]
use crate::color::tf::linear_to_pq_precise;
use crate::color::tf::{
    hlg_to_scene, linear_to_pq_simd_vec, pq_to_linear_precise, pq_to_linear_simd_vec,
};
use crate::util::fast_powf_simd;
use jxl_simd::{F32SimdVec, SimdDescriptor, SimdMask, U8SimdVec, simd_function};

pub fn compute_md5(data: &[u8]) -> [u8; 16] {
    let mut sum = [0u8; 16];
    let mut data64 = data.to_vec();
    data64.push(128);

    // Add bytes such that ((size + 8) & 63) == 0
    let extra = (64 - ((data64.len() + 8) & 63)) & 63;
    data64.resize(data64.len() + extra, 0);

    // Append length in bits as 64-bit little-endian
    let bit_len = (data.len() as u64) << 3;
    for i in (0..64).step_by(8) {
        data64.push((bit_len >> i) as u8);
    }

    const SINEPARTS: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];

    const SHIFT: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];

    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;

    for i in (0..data64.len()).step_by(64) {
        let mut a = a0;
        let mut b = b0;
        let mut c = c0;
        let mut d = d0;

        for j in 0..64 {
            let (f, g) = if j < 16 {
                ((b & c) | ((!b) & d), j)
            } else if j < 32 {
                ((d & b) | ((!d) & c), (5 * j + 1) & 0xf)
            } else if j < 48 {
                (b ^ c ^ d, (3 * j + 5) & 0xf)
            } else {
                (c ^ (b | (!d)), (7 * j) & 0xf)
            };

            let dg0 = data64[i + g * 4] as u32;
            let dg1 = data64[i + g * 4 + 1] as u32;
            let dg2 = data64[i + g * 4 + 2] as u32;
            let dg3 = data64[i + g * 4 + 3] as u32;
            let u = dg0 | (dg1 << 8) | (dg2 << 16) | (dg3 << 24);

            let f = f.wrapping_add(a).wrapping_add(SINEPARTS[j]).wrapping_add(u);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f.rotate_left(SHIFT[j]));
        }

        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    sum[0] = a0 as u8;
    sum[1] = (a0 >> 8) as u8;
    sum[2] = (a0 >> 16) as u8;
    sum[3] = (a0 >> 24) as u8;
    sum[4] = b0 as u8;
    sum[5] = (b0 >> 8) as u8;
    sum[6] = (b0 >> 16) as u8;
    sum[7] = (b0 >> 24) as u8;
    sum[8] = c0 as u8;
    sum[9] = (c0 >> 8) as u8;
    sum[10] = (c0 >> 16) as u8;
    sum[11] = (c0 >> 24) as u8;
    sum[12] = d0 as u8;
    sum[13] = (d0 >> 8) as u8;
    sum[14] = (d0 >> 16) as u8;
    sum[15] = (d0 >> 24) as u8;
    sum
}

/// Writes a u32 value in big-endian format to the slice at the given position.
pub(super) fn write_u32_be(slice: &mut [u8], pos: usize, value: u32) -> Result<(), Error> {
    if pos.checked_add(4).is_none_or(|end| end > slice.len()) {
        return Err(Error::IccWriteOutOfBounds);
    }
    slice[pos..pos + 4].copy_from_slice(&value.to_be_bytes());
    Ok(())
}

/// Writes a u16 value in big-endian format to the slice at the given position.
pub(super) fn write_u16_be(slice: &mut [u8], pos: usize, value: u16) -> Result<(), Error> {
    if pos.checked_add(2).is_none_or(|end| end > slice.len()) {
        return Err(Error::IccWriteOutOfBounds);
    }
    slice[pos..pos + 2].copy_from_slice(&value.to_be_bytes());
    Ok(())
}

/// Writes a 4-character ASCII tag string to the slice at the given position.
pub(super) fn write_icc_tag(slice: &mut [u8], pos: usize, tag_str: &str) -> Result<(), Error> {
    if tag_str.len() != 4 || !tag_str.is_ascii() {
        return Err(Error::IccInvalidTagString(tag_str.to_string()));
    }
    if pos.checked_add(4).is_none_or(|end| end > slice.len()) {
        return Err(Error::IccWriteOutOfBounds);
    }
    slice[pos..pos + 4].copy_from_slice(tag_str.as_bytes());
    Ok(())
}

/// Creates an ICC 'mluc' tag with a single "enUS" record.
///
/// The input `text` must be ASCII, as it will be encoded as UTF-16BE by prepending
/// a null byte to each ASCII character.
pub(super) fn create_icc_mluc_tag(tags: &mut Vec<u8>, text: &str) -> Result<(), Error> {
    // libjxl comments that "The input text must be ASCII".
    // We enforce this.
    if !text.is_ascii() {
        return Err(Error::IccMlucTextNotAscii(text.to_string()));
    }
    // Tag signature 'mluc' (4 bytes)
    tags.extend_from_slice(b"mluc");
    // Reserved, must be 0 (4 bytes)
    tags.extend_from_slice(&0u32.to_be_bytes());
    // Number of records (u32, 4 bytes) - Hardcoded to 1.
    tags.extend_from_slice(&1u32.to_be_bytes());
    // Record size (u32, 4 bytes) - Each record descriptor is 12 bytes.
    // (Language Code [2] + Country Code [2] + String Length [4] + String Offset [4])
    tags.extend_from_slice(&12u32.to_be_bytes());
    // Language Code (2 bytes) - "en" for English
    tags.extend_from_slice(b"en");
    // Country Code (2 bytes) - "US" for United States
    tags.extend_from_slice(b"US");
    // Length of the string (u32, 4 bytes)
    // For ASCII text encoded as UTF-16BE, each char becomes 2 bytes.
    let string_actual_byte_length = text.len() * 2;
    tags.extend_from_slice(&(string_actual_byte_length as u32).to_be_bytes());
    // Offset of the string (u32, 4 bytes)
    // The string data for this record starts at offset 28.
    tags.extend_from_slice(&28u32.to_be_bytes());
    // The actual string data, encoded as UTF-16BE.
    // For ASCII char 'X', UTF-16BE is 0x00 0x58.
    for ascii_char_code in text.as_bytes() {
        tags.push(0u8);
        tags.push(*ascii_char_code);
    }

    Ok(())
}

pub(super) struct TagInfo {
    pub(super) signature: [u8; 4],
    // Offset of this tag's data relative to the START of the `tags_data` block
    pub(super) offset_in_tags_blob: u32,
    // Unpadded size of this tag's actual data content.
    pub(super) size_unpadded: u32,
}

pub(super) fn pad_to_4_byte_boundary(data: &mut Vec<u8>) {
    data.resize(data.len().next_multiple_of(4), 0u8);
}

/// Converts an f32 to s15Fixed16 format and appends it as big-endian bytes.
/// s15Fixed16 is a signed 32-bit number with 1 sign bit, 15 integer bits,
/// and 16 fractional bits.
pub(super) fn append_s15_fixed_16(tags_data: &mut Vec<u8>, value: f32) -> Result<(), Error> {
    validate_s15_fixed_16(value)?;

    // Multiply by 2^16 and round to nearest integer
    let scaled_value = (value * 65536.0).round();
    // Cast to i32 for correct two's complement representation
    let int_value = scaled_value as i32;
    tags_data.extend_from_slice(&int_value.to_be_bytes());
    Ok(())
}

pub(super) fn validate_s15_fixed_16(value: f32) -> Result<(), Error> {
    // Compare in f64: the positive s15Fixed16 endpoint rounds to 32768 in
    // f32, which itself is out of range. Both exact endpoints are inclusive.
    if !(-32768.0..=32767.0 + 65535.0 / 65536.0).contains(&(value as f64)) {
        return Err(Error::IccValueOutOfRangeS15Fixed16(value));
    }
    Ok(())
}

/// Creates the data for an ICC 'XYZ ' tag and appends it to `tags_data`.
/// The 'XYZ ' tag contains three s15Fixed16Number values.
pub(super) fn create_icc_xyz_tag(
    tags_data: &mut Vec<u8>,
    xyz_color: &[f32; 3],
) -> Result<TagInfo, Error> {
    // Tag signature 'XYZ ' (4 bytes, note the trailing space)
    let start_offset = tags_data.len() as u32;
    let signature = b"XYZ ";
    tags_data.extend_from_slice(signature);

    // Reserved, must be 0 (4 bytes)
    tags_data.extend_from_slice(&0u32.to_be_bytes());

    // XYZ data (3 * s15Fixed16Number = 3 * 4 bytes)
    for &val in xyz_color {
        append_s15_fixed_16(tags_data, val)?;
    }

    Ok(TagInfo {
        signature: *b"wtpt",
        offset_in_tags_blob: start_offset,
        size_unpadded: (tags_data.len() as u32) - start_offset,
    })
}

pub(super) fn create_icc_chad_tag(
    tags_data: &mut Vec<u8>,
    chad_matrix: &Matrix3x3<f32>,
) -> Result<TagInfo, Error> {
    // The tag type signature "sf32" (4 bytes).
    let signature = b"sf32";
    let start_offset = tags_data.len() as u32;
    tags_data.extend_from_slice(signature);

    // A reserved field (4 bytes), which must be set to 0.
    tags_data.extend_from_slice(&0u32.to_be_bytes());

    // The 9 matrix elements as s15Fixed16Number values.
    // m[0][0], m[0][1], m[0][2], m[1][0], ..., m[2][2]
    for row_array in chad_matrix.iter() {
        for &value in row_array.iter() {
            append_s15_fixed_16(tags_data, value)?;
        }
    }
    Ok(TagInfo {
        signature: *b"chad",
        offset_in_tags_blob: start_offset,
        size_unpadded: (tags_data.len() as u32) - start_offset,
    })
}

/// Converts CIE xy white point coordinates to CIE XYZ values (Y is normalized to 1.0).
pub(super) fn cie_xyz_from_white_cie_xy(wx: f32, wy: f32) -> Result<[f32; 3], Error> {
    validate_white_point(wx, wy)?;
    // Check for wy being too close to zero to prevent division by zero or extreme values.
    if wy.abs() < 1e-12 {
        return Err(Error::IccInvalidWhitePointY(wy));
    }
    let factor = 1.0 / wy;
    let x_val = wx * factor;
    let y_val = 1.0f32;
    let z_val = (1.0 - wx - wy) * factor;
    Ok([x_val, y_val, z_val])
}

/// Creates the data for an ICC `para` (parametricCurveType) tag.
/// It writes `12 + 4 * params.len()` bytes.
pub(super) fn create_icc_curv_para_tag(
    tags_data: &mut Vec<u8>,
    params: &[f32],
    curve_type: u16,
) -> Result<u32, Error> {
    let start_offset = tags_data.len();
    // Tag type 'para' (4 bytes)
    tags_data.extend_from_slice(b"para");
    // Reserved, must be 0 (4 bytes)
    tags_data.extend_from_slice(&0u32.to_be_bytes());
    // Function type (u16, 2 bytes)
    tags_data.extend_from_slice(&curve_type.to_be_bytes());
    // Reserved, must be 0 (u16, 2 bytes)
    tags_data.extend_from_slice(&0u16.to_be_bytes());
    // Parameters (s15Fixed16Number each)
    for &param in params {
        append_s15_fixed_16(tags_data, param)?;
    }
    Ok((tags_data.len() - start_offset) as u32)
}

fn display_from_encoded_pq(display_intensity_target: f32, mut e: f64) -> f64 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = (2523.0 / 4096.0) * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = (2413.0 / 4096.0) * 32.0;
    const C3: f64 = (2392.0 / 4096.0) * 32.0;
    // Handle the zero case directly.
    if e == 0.0 {
        return 0.0;
    }

    // Handle negative inputs by using their absolute
    // value for the calculation and reapplying the sign at the end.
    let original_sign = e.signum();
    e = e.abs();

    // Core PQ EOTF formula from ST 2084.
    let xp = e.powf(1.0 / M2);
    let num = (xp - C1).max(0.0);
    let den = C2 - C3 * xp;

    // In release builds, a zero denominator would lead to `inf` or `NaN`,
    // which is handled by the assertion below. For valid inputs (e in [0,1]),
    // the denominator is always positive.
    debug_assert!(den != 0.0, "PQ transfer function denominator is zero.");

    let d = (num / den).powf(1.0 / M1);

    // The result `d` should always be non-negative for non-negative inputs.
    debug_assert!(
        d >= 0.0,
        "PQ intermediate value `d` should not be negative."
    );

    // The libjxl implementation includes a scaling factor. Note that `d` represents
    // a value normalized to a 10,000 nit peak.
    let scaled_d = d * (10000.0 / display_intensity_target as f64);

    // Re-apply the original sign.
    scaled_d.copysign(original_sign)
}

/// TF_HLG_Base class for BT.2100 HLG.
///
/// This struct provides methods to convert between non-linear encoded HLG signals
/// and linear display-referred light, following the definitions in BT.2100-2.
///
/// - **"display"**: linear light, normalized to [0, 1].
/// - **"encoded"**: a non-linear HLG signal, nominally in [0, 1].
/// - **"scene"**: scene-referred linear light, normalized to [0, 1].
///
/// The functions are designed to be unbounded to handle inputs outside the
/// nominal [0, 1] range, which can occur during color space conversions. Negative
/// inputs are handled by mirroring the function (`f(-x) = -f(x)`).
#[allow(non_camel_case_types)]
struct TF_HLG;

impl TF_HLG {
    // Constants for the HLG formula, as defined in BT.2100.
    const A: f64 = 0.17883277;
    const RA: f64 = 1.0 / Self::A;
    const B: f64 = 1.0 - 4.0 * Self::A;
    const C: f64 = 0.5599107295;
    const INV_12: f64 = 1.0 / 12.0;

    /// Converts a non-linear encoded signal to a linear display value (EOTF).
    ///
    /// This corresponds to `DisplayFromEncoded(e) = OOTF(InvOETF(e))`.
    /// Since the OOTF is simplified to an identity function, this is equivalent
    /// to calling `inv_oetf(e)`.
    #[inline]
    fn display_from_encoded(e: f64) -> f64 {
        Self::inv_oetf(e)
    }

    /// The private HLG inverse OETF, converting a non-linear signal back to scene-referred light.
    fn inv_oetf(mut e: f64) -> f64 {
        if e == 0.0 {
            return 0.0;
        }
        let original_sign = e.signum();
        e = e.abs();

        let s = if e <= 0.5 {
            // The `* (1.0 / 3.0)` is slightly more efficient than `/ 3.0`.
            e * e * (1.0 / 3.0)
        } else {
            (((e - Self::C) * Self::RA).exp() + Self::B) * Self::INV_12
        };

        // The result should be non-negative for non-negative inputs.
        debug_assert!(s >= 0.0);

        s.copysign(original_sign)
    }
}

/// Creates a lookup table for an ICC `curv` tag from a transfer function.
///
/// This function generates a vector of 16-bit integers representing the response
/// of the HLG or PQ electro-optical transfer functions (EOTF).
///
/// ### Arguments
/// * `n` - The number of entries in the lookup table. Must not exceed 4096.
/// * `tf` - The transfer function to model, either `TransferFunction::HLG` or `TransferFunction::PQ`.
/// * `tone_map` - A boolean to enable tone mapping for PQ curves. Currently a stub.
///
/// ### Returns
/// A `Result` containing the `Vec<f32>` lookup table or an `Error`.
pub(super) fn create_table_curve(
    n: usize,
    tf: &JxlTransferFunction,
    _tone_map: bool,
) -> Result<Vec<f32>, Error> {
    // ICC Specification (v4.4, section 10.6) for `curveType` with `curv`
    // processing elements states the table can have at most 4096 entries.
    if n > 4096 {
        return Err(Error::IccTableSizeExceeded(n));
    }

    if !matches!(tf, JxlTransferFunction::PQ | JxlTransferFunction::HLG) {
        return Err(Error::IccUnsupportedTransferFunction);
    }

    // The peak luminance for PQ decoding, as specified in the original C++ code.
    const PQ_INTENSITY_TARGET: f64 = 10000.0;

    let mut table = Vec::with_capacity(n);
    for i in 0..n {
        // `x` represents the normalized input signal, from 0.0 to 1.0.
        let x = i as f64 / (n - 1) as f64;

        // Apply the specified EOTF to get the linear light value `y`.
        // The output `y` is normalized to the range [0.0, 1.0].
        let y = match tf {
            JxlTransferFunction::HLG => TF_HLG::display_from_encoded(x),
            JxlTransferFunction::PQ => {
                // For PQ, the output of the EOTF is absolute luminance, so we
                // normalize it back to [0, 1] relative to the peak luminance.
                display_from_encoded_pq(PQ_INTENSITY_TARGET as f32, x) / PQ_INTENSITY_TARGET
            }
            _ => unreachable!(), // Already checked above.
        };

        // Note: the tone_map parameter is unused in the default build. When
        // kEnable3DToneMapping is true (the default, matching libjxl), HDR
        // content takes the 3D LUT path via create_icc_lut_atob_tag_for_hdr()
        // instead of this 1D curve, so tone_map is always false here. The
        // parameter is retained for API compatibility with a hypothetical
        // non-3D-LUT build.

        // Clamp the final value to the valid range [0.0, 1.0]. This is
        // particularly important for HLG, which can exceed 1.0.
        let y_clamped = y.clamp(0.0, 1.0);

        // table.push((y_clamped * 65535.0).round() as u16);
        table.push(y_clamped as f32);
    }

    Ok(table)
}

// ============================================================================
// HDR Tone Mapping Implementation
// ============================================================================

/// BT.2408 HDR to SDR tone mapper.
/// Maps PQ content from source range (e.g., 0-10000 nits) to target range (e.g., 0-250 nits).
#[cfg(test)]
pub(super) struct Rec2408ToneMapper {
    source_range: (f32, f32), // (min, max) in nits
    target_range: (f32, f32),
    luminances: [f32; 3], // RGB luminance coefficients (Y values)

    // Precomputed values
    pq_mastering_min: f32,
    #[allow(dead_code)] // Stored for potential future use / debugging
    pq_mastering_max: f32,
    pq_mastering_range: f32,
    inv_pq_mastering_range: f32,
    min_lum: f32,
    max_lum: f32,
    ks: f32,
    inv_one_minus_ks: f32,
    normalizer: f32,
    inv_target_peak: f32,
}

#[cfg(test)]
impl Rec2408ToneMapper {
    pub(super) fn new(
        source_range: (f32, f32),
        target_range: (f32, f32),
        luminances: [f32; 3],
    ) -> Self {
        let pq_mastering_min = Self::linear_to_pq(source_range.0);
        let pq_mastering_max = Self::linear_to_pq(source_range.1);
        let pq_mastering_range = pq_mastering_max - pq_mastering_min;
        let inv_pq_mastering_range = 1.0 / pq_mastering_range;

        let min_lum =
            (Self::linear_to_pq(target_range.0) - pq_mastering_min) * inv_pq_mastering_range;
        let max_lum =
            (Self::linear_to_pq(target_range.1) - pq_mastering_min) * inv_pq_mastering_range;
        let ks = 1.5 * max_lum - 0.5;

        Self {
            source_range,
            target_range,
            luminances,
            pq_mastering_min,
            pq_mastering_max,
            pq_mastering_range,
            inv_pq_mastering_range,
            min_lum,
            max_lum,
            ks,
            inv_one_minus_ks: 1.0 / (1.0 - ks).max(1e-6),
            normalizer: source_range.1 / target_range.1,
            inv_target_peak: 1.0 / target_range.1,
        }
    }

    /// PQ inverse EOTF - converts luminance (nits) to PQ encoded value.
    /// Uses the existing `linear_to_pq_precise` from color::tf.
    pub(super) fn linear_to_pq(luminance: f32) -> f32 {
        let mut val = [luminance / 10000.0]; // Normalize to 0-1 for 10000 nits
        linear_to_pq_precise(10000.0, &mut val);
        val[0]
    }

    /// PQ EOTF - converts PQ encoded value to luminance (nits).
    /// Uses the existing `pq_to_linear_precise` from color::tf.
    pub(super) fn pq_to_linear(encoded: f32) -> f32 {
        let mut val = [encoded];
        pq_to_linear_precise(10000.0, &mut val);
        val[0] * 10000.0
    }

    fn t(&self, a: f32) -> f32 {
        (a - self.ks) * self.inv_one_minus_ks
    }

    fn p(&self, b: f32) -> f32 {
        let t_b = self.t(b);
        let t_b_2 = t_b * t_b;
        let t_b_3 = t_b_2 * t_b;
        (2.0 * t_b_3 - 3.0 * t_b_2 + 1.0) * self.ks
            + (t_b_3 - 2.0 * t_b_2 + t_b) * (1.0 - self.ks)
            + (-2.0 * t_b_3 + 3.0 * t_b_2) * self.max_lum
    }

    /// Apply tone mapping to RGB values (in-place)
    pub(super) fn tone_map(&self, rgb: &mut [f32; 3]) {
        let luminance = self.source_range.1
            * (self.luminances[0] * rgb[0]
                + self.luminances[1] * rgb[1]
                + self.luminances[2] * rgb[2]);

        let normalized_pq = ((Self::linear_to_pq(luminance) - self.pq_mastering_min)
            * self.inv_pq_mastering_range)
            .min(1.0);

        let e2 = if normalized_pq < self.ks {
            normalized_pq
        } else {
            self.p(normalized_pq)
        };

        let one_minus_e2 = 1.0 - e2;
        let one_minus_e2_2 = one_minus_e2 * one_minus_e2;
        let one_minus_e2_4 = one_minus_e2_2 * one_minus_e2_2;
        let e3 = self.min_lum * one_minus_e2_4 + e2;
        let e4 = e3 * self.pq_mastering_range + self.pq_mastering_min;
        let d4 = Self::pq_to_linear(e4);
        let new_luminance = d4.clamp(0.0, self.target_range.1);

        let min_luminance = 1e-6;
        let use_cap = luminance <= min_luminance;
        let ratio = new_luminance / luminance.max(min_luminance);
        let cap = new_luminance * self.inv_target_peak;
        let multiplier = ratio * self.normalizer;

        for c in rgb.iter_mut() {
            *c = if use_cap { cap } else { *c * multiplier };
        }
    }
}

/// Apply HLG OOTF for tone mapping HLG content to SDR.
/// This implements the HLG OOTF inline for a single pixel, based on the same math
/// as `color::tf::hlg_scene_to_display` but avoiding the bulk-processing API.
#[cfg(test)]
pub(super) fn apply_hlg_ootf(rgb: &mut [f32; 3], target_luminance: f32, luminances: [f32; 3]) {
    // HLG OOTF: scene-referred to display-referred conversion
    // system_gamma = 1.2 * 1.111^log2(intensity_display / 1000)
    let system_gamma = 1.2_f32 * 1.111_f32.powf((target_luminance / 1e3).log2());
    let exp = system_gamma - 1.0;

    if exp.abs() <= 0.01 {
        return;
    }

    // Compute luminance and apply OOTF
    let mixed = rgb[0] * luminances[0] + rgb[1] * luminances[1] + rgb[2] * luminances[2];
    let mult = crate::util::fast_powf(mixed, exp);
    rgb[0] *= mult;
    rgb[1] *= mult;
    rgb[2] *= mult;
}

/// Desaturate out-of-gamut pixels while preserving luminance.
#[cfg(test)]
pub(super) fn gamut_map(rgb: &mut [f32; 3], luminances: &[f32; 3], preserve_saturation: f32) {
    let luminance = luminances[0] * rgb[0] + luminances[1] * rgb[1] + luminances[2] * rgb[2];

    let mut gray_mix_saturation = 0.0_f32;
    let mut gray_mix_luminance = 0.0_f32;

    for &val in rgb.iter() {
        let val_minus_gray = val - luminance;
        let inv_val_minus_gray = if val_minus_gray == 0.0 {
            1.0
        } else {
            1.0 / val_minus_gray
        };
        let val_over_val_minus_gray = val * inv_val_minus_gray;

        if val_minus_gray < 0.0 {
            gray_mix_saturation = gray_mix_saturation.max(val_over_val_minus_gray);
        }

        gray_mix_luminance = gray_mix_luminance.max(if val_minus_gray <= 0.0 {
            gray_mix_saturation
        } else {
            val_over_val_minus_gray - inv_val_minus_gray
        });
    }

    let gray_mix = (preserve_saturation * (gray_mix_saturation - gray_mix_luminance)
        + gray_mix_luminance)
        .clamp(0.0, 1.0);

    for val in rgb.iter_mut() {
        *val = gray_mix * (luminance - *val) + *val;
    }

    let max_clr = rgb[0].max(rgb[1]).max(rgb[2]).max(1.0);
    let normalizer = 1.0 / max_clr;
    for v in rgb.iter_mut() {
        *v *= normalizer;
    }
}

/// Historical scalar Lab reference retained for numerical test controls.
#[cfg(test)]
pub(super) fn tone_map_pixel(
    transfer_function: &JxlTransferFunction,
    primaries: &JxlPrimaries,
    white_point: &JxlWhitePoint,
    input: [f32; 3],
) -> Result<[u8; 3], Error> {
    // Get primaries coordinates
    let primaries_coords = primaries.to_xy_coords();
    let (rx, ry) = primaries_coords[0];
    let (gx, gy) = primaries_coords[1];
    let (bx, by) = primaries_coords[2];
    let (wx, wy) = white_point.to_xy_coords();

    // Get the RGB to XYZ matrix (not adapted to D50 yet)
    let primaries_xyz = primaries_to_xyz(rx, ry, gx, gy, bx, by, wx, wy)?;

    // Extract luminances from Y row of the matrix
    let luminances = [
        primaries_xyz[1][0] as f32,
        primaries_xyz[1][1] as f32,
        primaries_xyz[1][2] as f32,
    ];

    // Apply EOTF to get linear values
    let mut linear = match transfer_function {
        JxlTransferFunction::PQ => {
            // PQ EOTF - convert from encoded to linear (normalized to 0-1 range for 10000 nits)
            [
                Rec2408ToneMapper::pq_to_linear(input[0]) / 10000.0,
                Rec2408ToneMapper::pq_to_linear(input[1]) / 10000.0,
                Rec2408ToneMapper::pq_to_linear(input[2]) / 10000.0,
            ]
        }
        JxlTransferFunction::HLG => {
            // Use existing hlg_to_scene from color::tf
            let mut vals = [input[0], input[1], input[2]];
            hlg_to_scene(&mut vals);
            vals
        }
        _ => return Err(Error::IccUnsupportedTransferFunction),
    };

    // Apply tone mapping
    match transfer_function {
        JxlTransferFunction::PQ => {
            let tone_mapper = Rec2408ToneMapper::new(
                (0.0, 10000.0), // PQ source range
                (0.0, 250.0),   // SDR target range
                luminances,
            );
            tone_mapper.tone_map(&mut linear);
        }
        JxlTransferFunction::HLG => {
            // Apply HLG OOTF (80 nit SDR target)
            apply_hlg_ootf(&mut linear, 80.0, luminances);
        }
        _ => {}
    }

    // Gamut map
    gamut_map(&mut linear, &luminances, 0.3);

    // Get chromatic adaptation matrix
    let chad = adapt_to_xyz_d50(wx, wy)?;

    // Combine matrices: to_xyzd50 = chad * primaries_xyz
    // Use mul_3x3_matrix from util which works with f64
    let to_xyzd50_f64 = mul_3x3_matrix(&chad, &primaries_xyz);

    // Convert to f32 for the final calculation
    let to_xyzd50: [[f32; 3]; 3] =
        std::array::from_fn(|r| std::array::from_fn(|c| to_xyzd50_f64[r][c] as f32));

    // Apply matrix to get XYZ D50
    let xyz = [
        linear[0] * to_xyzd50[0][0] + linear[1] * to_xyzd50[0][1] + linear[2] * to_xyzd50[0][2],
        linear[0] * to_xyzd50[1][0] + linear[1] * to_xyzd50[1][1] + linear[2] * to_xyzd50[1][2],
        linear[0] * to_xyzd50[2][0] + linear[1] * to_xyzd50[2][1] + linear[2] * to_xyzd50[2][2],
    ];

    // Convert XYZ to Lab
    // D50 reference white
    const XN: f32 = 0.964212;
    const YN: f32 = 1.0;
    const ZN: f32 = 0.825188;
    const DELTA: f32 = 6.0 / 29.0;

    let lab_f = |x: f32| -> f32 {
        if x <= DELTA * DELTA * DELTA {
            x * (1.0 / (3.0 * DELTA * DELTA)) + 4.0 / 29.0
        } else {
            x.cbrt()
        }
    };

    let f_x = lab_f(xyz[0] / XN);
    let f_y = lab_f(xyz[1] / YN);
    let f_z = lab_f(xyz[2] / ZN);

    // Convert to ICC PCS Lab encoding (8-bit)
    // L* = 116 * f(Y/Yn) - 16, encoded as L* / 100 * 255
    // a* = 500 * (f(X/Xn) - f(Y/Yn)), encoded as (a* + 128) for 8-bit
    // b* = 200 * (f(Y/Yn) - f(Z/Zn)), encoded as (b* + 128) for 8-bit
    Ok([
        (255.0 * (1.16 * f_y - 0.16).clamp(0.0, 1.0)).round() as u8,
        (128.0 + (500.0 * (f_x - f_y)).clamp(-128.0, 127.0)).round() as u8,
        (128.0 + (200.0 * (f_y - f_z)).clamp(-128.0, 127.0)).round() as u8,
    ])
}

/// Create mAB A2B0 tag for XYB color space.
pub(super) fn create_icc_lut_atob_tag_for_xyb(tags: &mut Vec<u8>) -> Result<(), Error> {
    use crate::api::xyb_constants::*;
    use byteorder::{BigEndian, WriteBytesExt};

    // Tag signature: 'mAB '
    tags.extend_from_slice(b"mAB ");
    // 4 reserved bytes set to 0
    tags.write_u32::<BigEndian>(0)
        .map_err(|_| Error::InvalidIccStream)?;
    // Number of input channels
    tags.push(3);
    // Number of output channels
    tags.push(3);
    // 2 reserved bytes for padding
    tags.write_u16::<BigEndian>(0)
        .map_err(|_| Error::InvalidIccStream)?;

    // Offsets (calculated based on structure size)
    // offset to first B curve: 32
    tags.write_u32::<BigEndian>(32)
        .map_err(|_| Error::InvalidIccStream)?;
    // offset to matrix: 244
    tags.write_u32::<BigEndian>(244)
        .map_err(|_| Error::InvalidIccStream)?;
    // offset to first M curve: 148
    tags.write_u32::<BigEndian>(148)
        .map_err(|_| Error::InvalidIccStream)?;
    // offset to CLUT: 80
    tags.write_u32::<BigEndian>(80)
        .map_err(|_| Error::InvalidIccStream)?;
    // offset to first A curve (reuse linear B curves): 32
    tags.write_u32::<BigEndian>(32)
        .map_err(|_| Error::InvalidIccStream)?;

    // offset = 32: B curves (3 identity/linear curves)
    // Each curve is 12 bytes: 'para' (4) + reserved (4) + function type (2) + reserved (2)
    // For type 0: Y = X^gamma, with gamma = 1.0 (identity)
    for _ in 0..3 {
        create_icc_curv_para_tag(tags, &[1.0], 0)?;
    }

    // offset = 80: CLUT
    // 16 bytes for grid points (only first 3 used, rest 0)
    for i in 0..16 {
        tags.push(if i < 3 { 2 } else { 0 });
    }
    // precision = 2 (16-bit)
    tags.push(2);
    // 3 bytes padding
    tags.push(0);
    tags.write_u16::<BigEndian>(0)
        .map_err(|_| Error::InvalidIccStream)?;

    // 2x2x2x3 entries of 2 bytes each = 48 bytes
    let cube = unscaled_a2b_cube_full();
    for row_x in &cube {
        for row_y in row_x {
            for out_f in row_y {
                for &val_f in out_f {
                    let val = (65535.0 * val_f).round().clamp(0.0, 65535.0) as u16;
                    tags.write_u16::<BigEndian>(val)
                        .map_err(|_| Error::InvalidIccStream)?;
                }
            }
        }
    }

    // offset = 148: M curves (3 parametric curves)
    // Type 3 parametric curve: Y = (aX + b)^gamma + c for X >= d, else Y = cX
    // Each curve: 12 + 5*4 = 32 bytes
    let scale = xyb_scale();
    for i in 0..3 {
        let b = -XYB_OFFSET[i] - NEG_OPSIN_ABSORBANCE_BIAS_RGB[i].cbrt();
        let params = [
            3.0,                      // gamma
            1.0 / scale[i],           // a
            b,                        // b
            0.0,                      // c (unused)
            (-b * scale[i]).max(0.0), // d (make skcms happy)
        ];
        create_icc_curv_para_tag(tags, &params, 3)?;
    }

    // offset = 244: Matrix (12 values as s15Fixed16)
    // 9 matrix values + 3 intercepts = 12 * 4 = 48 bytes
    for v in XYB_ICC_MATRIX {
        append_s15_fixed_16(tags, v as f32)?;
    }

    // Intercepts
    for i in 0..3 {
        let mut intercept: f64 = 0.0;
        for j in 0..3 {
            intercept += XYB_ICC_MATRIX[i * 3 + j] * (NEG_OPSIN_ABSORBANCE_BIAS_RGB[j] as f64);
        }
        append_s15_fixed_16(tags, intercept as f32)?;
    }

    Ok(())
}

// HDR profile builder ported from jxl-rs f370be42.
pub(super) const HDR_LUT_DIM: usize = 17;
/// Linear toe `d` of the type-3 parametric M-curve (`gamma = 2.0`) for PQ HDR profiles.
pub(super) const PQ_M_CURVE_TOE: f32 = 0.2;
/// Highlight compression factor `M = PQ_A_CURVE_M * y_max` for the PQ A-curve.
pub(super) const PQ_A_CURVE_M: f32 = 6.0;

#[inline]
fn eval_hdr_m_curve(u: f32, d: f32) -> f32 {
    let a = 1.0 / (1.0 + d);
    let b = d * a;
    let c = 4.0 * d * a * a;
    if u < d {
        c * u
    } else {
        let t = a * u + b;
        t * t
    }
}

#[inline]
fn inv_hdr_m_curve(y: f32, d: f32) -> f32 {
    let a = 1.0 / (1.0 + d);
    let c = 4.0 * d * a * a;
    let yd = c * d;
    if y <= yd {
        if c > 0.0 { y / c } else { 0.0 }
    } else {
        (1.0 + d) * y.sqrt() - d
    }
}

/// Create mAB A2B0 tag for HDR tone mapping.
pub(super) fn create_icc_lut_atob_tag_for_hdr(
    intensity_target: f32,
    transfer_function: &JxlTransferFunction,
    primaries: &JxlPrimaries,
    white_point: &JxlWhitePoint,
    tags: &mut Vec<u8>,
) -> Result<(), Error> {
    // Tag signature: 'mAB '
    tags.extend_from_slice(b"mAB ");
    // Reserved
    tags.extend_from_slice(&0u32.to_be_bytes());
    // Number of input channels, output channels, 2 bytes padding
    tags.extend_from_slice(&[3, 3, 0, 0]);
    // Offsets: B curves (32), Matrix (80), M curves (128), CLUT (1796), A curves (224)
    tags.extend_from_slice(&32u32.to_be_bytes());
    tags.extend_from_slice(&80u32.to_be_bytes());
    tags.extend_from_slice(&128u32.to_be_bytes());
    tags.extend_from_slice(&1796u32.to_be_bytes());
    tags.extend_from_slice(&224u32.to_be_bytes());

    // offset = 32: B curves (3 identity/linear curves, 3 * 16 = 48 bytes)
    for _ in 0..3 {
        create_icc_curv_para_tag(tags, &[1.0], 0)?;
    }

    // offset = 80: Matrix (9 matrix values + 3 intercepts = 48 bytes)
    let [(rx, ry), (gx, gy), (bx, by)] = primaries.to_xy_coords();
    let (wx, wy) = white_point.to_xy_coords();
    let primaries_xyz = primaries_to_xyz(rx, ry, gx, gy, bx, by, wx, wy)?;
    let luminances = [
        primaries_xyz[1][0] as f32,
        primaries_xyz[1][1] as f32,
        primaries_xyz[1][2] as f32,
    ];
    let chad = adapt_to_xyz_d50(wx, wy)?;
    let to_xyzd50 = mul_3x3_matrix(&chad, &primaries_xyz);
    // ICC PCS XYZ encodes 1.0 as 32768 / 65535 (u1.15 fixed point).
    const XYZ_PCS_SCALE: f64 = 32768.0 / 65535.0;
    for row in &to_xyzd50 {
        for &val in row {
            append_s15_fixed_16(tags, (val * XYZ_PCS_SCALE) as f32)?;
        }
    }
    for _ in 0..3 {
        append_s15_fixed_16(tags, 0.0)?;
    }

    // offset = 128: M curves (3 type-3 parametric curves with gamma = 2.0, 3 * 32 = 96 bytes)
    let m_toe_d = match transfer_function {
        JxlTransferFunction::PQ => PQ_M_CURVE_TOE,
        JxlTransferFunction::HLG => 0.0,
        _ => return Err(Error::IccUnsupportedTransferFunction),
    };
    let m_a = 1.0 / (1.0 + m_toe_d);
    let m_b = m_toe_d * m_a;
    let m_c = 4.0 * m_toe_d * m_a * m_a;
    let m_params = [2.0, m_a, m_b, m_c, m_toe_d];
    for _ in 0..3 {
        create_icc_curv_para_tag(tags, &m_params, 3)?;
    }

    // offset = 224: A curves (3 256-entry 16-bit 'curv' tables, 3 * 524 = 1572 bytes)
    let mut a_table: [f32; 256] = std::array::from_fn(|i| i as f32 / 255.0);
    match transfer_function {
        JxlTransferFunction::PQ => {
            pq_to_linear_precise(10000.0, &mut a_table);
            let y_max = if intensity_target > 255.0 {
                (intensity_target / 10000.0).min(1.0)
            } else {
                1.0
            };
            let m = PQ_A_CURVE_M * y_max;
            for v in &mut a_table {
                let c = v.clamp(0.0, y_max);
                let t = (c * (1.0 + m)) / (y_max + m * c);
                *v = inv_hdr_m_curve(t, m_toe_d);
            }
        }
        JxlTransferFunction::HLG => {
            hlg_to_scene(&mut a_table);
            let hlg_gamma = 1.111f32.powf((80.0f32 / 300.0).log2());
            for v in &mut a_table {
                let t = v.clamp(0.0, 1.0).powf(hlg_gamma);
                *v = inv_hdr_m_curve(t, m_toe_d);
            }
        }
        _ => return Err(Error::IccUnsupportedTransferFunction),
    }
    let mut a_curve_bytes = Vec::with_capacity(524);
    a_curve_bytes.extend_from_slice(b"curv");
    a_curve_bytes.extend_from_slice(&0u32.to_be_bytes());
    a_curve_bytes.extend_from_slice(&256u32.to_be_bytes());
    for &v in &a_table {
        let u16_val = (v * 65535.0).round().clamp(0.0, 65535.0) as u16;
        a_curve_bytes.extend_from_slice(&u16_val.to_be_bytes());
    }
    for _ in 0..3 {
        tags.extend_from_slice(&a_curve_bytes);
    }

    // offset = 1796: CLUT (16-byte grid dims + precision=1 + 3 bytes pad + 8-bit 9^3x3 data)
    for i in 0..16 {
        tags.push(if i < 3 { HDR_LUT_DIM as u8 } else { 0 });
    }
    tags.extend_from_slice(&[1, 0, 0, 0]);

    create_hdr_clut(intensity_target, transfer_function, luminances, tags)?;

    Ok(())
}

simd_function!(
    create_hdr_clut,
    d: D,
    /// Appends the 3D CLUT of the HDR tone-mapping A2B0 tag.
    pub(super) fn create_hdr_clut_simd(
        intensity_target: f32,
        transfer_function: &JxlTransferFunction,
        luminances: [f32; 3],
        tags: &mut Vec<u8>,
    ) -> Result<(), Error> {
        // Tone map as libjxl (BT.2408 from intensity_target to 250 nits for PQ, HLG OOTF from 300
        // to 80 nits)
        match transfer_function {
            JxlTransferFunction::PQ => {
                let y_max = if intensity_target > 255.0 {
                    (intensity_target / 10000.0).min(1.0)
                } else {
                    // failsafe: if a PQ image somehow has the default SDR intensity_target, act as if it were 10000
                    1.0
                };
                let m = PQ_A_CURVE_M * y_max;
                let eotf_lut: [f32; HDR_LUT_DIM] = std::array::from_fn(|i| {
                    let u = i as f32 / (HDR_LUT_DIM - 1) as f32;
                    let t = eval_hdr_m_curve(u, PQ_M_CURVE_TOE);
                    (y_max * t) / (1.0 + m * (1.0 - t))
                });
                let zero = D::F32Vec::zero(d);
                let one = D::F32Vec::splat(d, 1.0);
                let pq_of_intensity_target =
                    linear_to_pq_simd_vec(d, one, zero, D::F32Vec::splat(d, y_max));
                let inv_pq_of_intensity_target = one / pq_of_intensity_target;
                // PQ(250 nits)
                let max_lum = D::F32Vec::splat(d, 0.602_559_15) / pq_of_intensity_target;
                let ks = max_lum.mul_add(D::F32Vec::splat(d, 1.5), D::F32Vec::splat(d, -0.5));
                // BT.2408's spline is MAX_LUM - SPLINE_K (1 - q)^3, as KS = 1.5 MAX_LUM - 0.5.
                let spline_k = D::F32Vec::splat(d, 4.0)
                    / (D::F32Vec::splat(d, 27.0) * (one - max_lum) * (one - max_lum));
                let scale = D::F32Vec::splat(d, 10000.0 / 250.0);
                append_hdr_clut(d, &eotf_lut, luminances, PQ_M_CURVE_TOE, tags, {
                    #[inline(always)]
                    |y| {
                        // q only matters above KS, far above PQ(1e-4): no small-input polynomial.
                        let q =
                            (linear_to_pq_simd_vec(d, one, zero, y) * inv_pq_of_intensity_target).min(one);
                        let w = one - q;
                        let spline = (w * w * w).neg_mul_add(spline_k, max_lum);
                        // The spline rises from KS to MAX_LUM, so lin is within (0, 1).
                        let lin = pq_to_linear_simd_vec(d, scale, spline * pq_of_intensity_target);
                        // The curve is the identity below the knee.
                        ks.gt(q).if_then_else_f32(scale, lin / y)
                    }
                });
            }
            JxlTransferFunction::HLG => {
                let hlg_gamma = 1.111f32.powf((80.0f32 / 300.0).log2());
                let eotf_lut: [f32; HDR_LUT_DIM] = std::array::from_fn(|i| {
                    let u = i as f32 / (HDR_LUT_DIM - 1) as f32;
                    let t = eval_hdr_m_curve(u, 0.0);
                    t.powf(1.0 / hlg_gamma)
                });
                let hlg_exp = D::F32Vec::splat(d, hlg_gamma - 1.0);
                append_hdr_clut(d, &eotf_lut, luminances, 0.0, tags, {
                    #[inline(always)]
                    |y| fast_powf_simd(d, y, hlg_exp)
                });
            }
            _ => return Err(Error::IccUnsupportedTransferFunction),
        }
        Ok(())
    }
);

/// Appends the 3D CLUT of the HDR `mAB ` tag, encoded with the inverse of the M-curve.
/// Grid point (r, g, b) has linear RGB from `eotf_lut`, scaled by `tone_map` of its luminance.
#[inline(always)]
fn append_hdr_clut<D: SimdDescriptor>(
    d: D,
    eotf_lut: &[f32; HDR_LUT_DIM],
    luminances: [f32; 3],
    m_toe_d: f32,
    tags: &mut Vec<u8>,
    tone_map: impl Fn(D::F32Vec) -> D::F32Vec,
) {
    const POINTS: usize = HDR_LUT_DIM * HDR_LUT_DIM * HDR_LUT_DIM;
    // Steps run over BATCH vectors at a time, so the CPU overlaps their long dependency chains.
    const BATCH: usize = 4;
    // Rows a vector of up to 16 lanes can span: 2 at 17 grid points, 3 at 9.
    const ROWS: usize = 1 + 15usize.div_ceil(HDR_LUT_DIM);
    const { assert!(D::F32Vec::LEN <= 16) }
    const { assert!((BATCH * D::F32Vec::LEN).is_multiple_of(D::U8Vec::LEN)) }
    let len = D::F32Vec::LEN;
    let zero = D::F32Vec::zero(d);
    let one = D::F32Vec::splat(d, 1.0);
    let [lum_r, lum_g, lum_b] = luminances.map(|v| D::F32Vec::splat(d, v));
    let inv_a = D::F32Vec::splat(d, 1.0 + m_toe_d);
    let neg_d = D::F32Vec::splat(d, -m_toe_d);
    let c_slope = 4.0 * m_toe_d / ((1.0 + m_toe_d) * (1.0 + m_toe_d));
    let yd = D::F32Vec::splat(d, c_slope * m_toe_d);
    let inv_c = D::F32Vec::splat(d, if c_slope > 0.0 { 1.0 / c_slope } else { 0.0 });
    let scale_255 = D::F32Vec::splat(d, 255.0);
    // Repeated per row, so a vector of consecutive b can load from any start b.
    let grid: [f32; ROWS * HDR_LUT_DIM] = std::array::from_fn(|i| eotf_lut[i % HDR_LUT_DIM]);
    let row_offset: [f32; ROWS * HDR_LUT_DIM] = std::array::from_fn(|i| (i / HDR_LUT_DIM) as f32);
    let splat_rg =
        |rg: usize| [rg / HDR_LUT_DIM, rg % HDR_LUT_DIM].map(|i| D::F32Vec::splat(d, grid[i]));

    // Lanes are consecutive points in the CLUT (b fastest); the last batch is partly padding.
    let start = tags.len();
    tags.resize(start + 3 * POINTS.next_multiple_of(BATCH * len), 0);
    for (batch, out) in tags[start..].chunks_exact_mut(3 * BATCH * len).enumerate() {
        let rgb: [[D::F32Vec; 3]; BATCH] = std::array::from_fn(|v| {
            let point = (batch * BATCH + v) * len;
            let (rg, b) = (point / HDR_LUT_DIM, point % HDR_LUT_DIM);
            let [[r0, g0], [r1, g1]] = [rg, rg + 1].map(splat_rg);
            let offset = D::F32Vec::load(d, &row_offset[b..]);
            let next = offset.gt(zero);
            // Grids under 15 points only; fold, as an empty `for` changes the code at 17.
            let [r, g] = (2..ROWS).fold(
                [next.if_then_else_f32(r1, r0), next.if_then_else_f32(g1, g0)],
                |[r, g], k| {
                    let next = offset.gt(D::F32Vec::splat(d, (k - 1) as f32));
                    let [rk, gk] = splat_rg(rg + k);
                    [next.if_then_else_f32(rk, r), next.if_then_else_f32(gk, g)]
                },
            );
            [r, g, D::F32Vec::load(d, &grid[b..])]
        });

        let lum = rgb.map(|[r, g, b]| r.mul_add(lum_r, g.mul_add(lum_g, b * lum_b)));
        let mult = lum.map(&tone_map);

        // Gamut map (desaturate out-of-gamut > 1.0 channels with preserve_saturation = 0.3)
        let rgb: [_; BATCH] = std::array::from_fn(|v| {
            let rgb = rgb[v].map(|c| c * mult[v]);
            let lum = lum[v] * mult[v];
            let max_clr = rgb[0].max(rgb[1]).max(rgb[2]);
            let gray_mix = (D::F32Vec::splat(d, 0.7) * (max_clr - one) / (max_clr - lum))
                .max(zero)
                .min(one);
            let gray_mix = max_clr.gt(one).if_then_else_f32(gray_mix, zero);
            rgb.map(|c| gray_mix.mul_add(lum - c, c))
        });
        // 1 for points within the gamut.
        let rgb = rgb.map(|rgb| {
            let norm = one / rgb[0].max(rgb[1]).max(rgb[2]).max(one);
            rgb.map(|c| c * norm)
        });

        // Encode with the inverse M-curve (8-bit per channel), then interleave.
        let mut encoded = [[0u8; BATCH * 16]; 3];
        for (v, channels) in rgb.into_iter().enumerate() {
            for (c, buf) in channels.into_iter().zip(&mut encoded) {
                let c = c.max(zero);
                let v_pow = c.sqrt().mul_add(inv_a, neg_d);
                let v_lin = c * inv_c;
                let u = c.gt(yd).if_then_else_f32(v_pow, v_lin);
                (u * scale_255)
                    .max(zero)
                    .min(scale_255)
                    .round_store_u8(&mut buf[v * len..]);
            }
        }
        for (i, chunk) in out.chunks_exact_mut(3 * D::U8Vec::LEN).enumerate() {
            let [r, g, b] = encoded
                .each_ref()
                .map(|c| D::U8Vec::load(d, &c[i * D::U8Vec::LEN..]));
            D::U8Vec::store_interleaved_3(r, g, b, chunk);
        }
    }
    tags.truncate(start + 3 * POINTS);
}

/// Create mBA B2A0 tag (no-op, required by some software like Safari).
pub(super) fn create_icc_noop_btoa_tag(tags: &mut Vec<u8>) -> Result<(), Error> {
    // Tag signature: 'mBA '
    tags.extend_from_slice(b"mBA ");
    // Reserved
    tags.extend_from_slice(&0u32.to_be_bytes());
    // Number of input channels
    tags.push(3);
    // Number of output channels
    tags.push(3);
    // Padding
    tags.extend_from_slice(&0u16.to_be_bytes());
    // Offset to first B curve
    tags.extend_from_slice(&32u32.to_be_bytes());
    // Offset to matrix (0 = none)
    tags.extend_from_slice(&0u32.to_be_bytes());
    // Offset to first M curve (0 = none)
    tags.extend_from_slice(&0u32.to_be_bytes());
    // Offset to CLUT (0 = none)
    tags.extend_from_slice(&0u32.to_be_bytes());
    // Offset to first A curve (0 = none)
    tags.extend_from_slice(&0u32.to_be_bytes());

    // Three identity parametric curves (gamma = 1.0)
    // Each curve is a 'para' type with function type 0 (simple gamma)
    for _ in 0..3 {
        create_icc_curv_para_tag(tags, &[1.0], 0)?;
    }

    Ok(())
}
