// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::api::JxlCms;
#[cfg(not(feature = "std"))]
use alloc::boxed::Box;
use core::{fmt, num::NonZeroU64};

#[derive(Debug, Clone, Copy)]
enum BoundedLevel10 {
    Still,
    Animation(NonZeroU64),
}

/// Streaming delivery policy for incremental decoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StreamingMode {
    /// Default incremental delivery: supports intermediate `flush_pixels`
    /// previews and fails with
    /// [`Error::UnexpectedCodestreamBoxEnd`](crate::error::Error::UnexpectedCodestreamBoxEnd)
    /// when a container's last codestream box ends before the image completes.
    #[default]
    Incremental,
    /// Keep the decoder alive when a container's last codestream box ends
    /// early so pixels decoded so far can be rendered with `flush_pixels`.
    ///
    /// When the container's last codestream box (`jxlc`, or the `jxlp` marked
    /// last) has been read in full but the codestream inside it is incomplete,
    /// `process` returns `NeedsMoreInput` and
    /// [`JxlDecoder::codestream_ended`](crate::api::JxlDecoder::codestream_ended)
    /// returns `true`. Call `flush_pixels` on the returned decoder to render
    /// what was decoded, then stop feeding input.
    ///
    /// Truncated downloads are unaffected either way; bare codestreams and a
    /// `jxlc` box that runs to end of file never report an ended codestream.
    RecoverPartial,
    /// When `parallel` is enabled and intermediate `flush_pixels` previews are
    /// not requested, batch arriving HF group sections for parallel decode and
    /// render on eligible multi-group single-pass frames instead of locking to
    /// the sequential incremental renderer on the first partial chunk.
    ///
    /// Calling `flush_pixels` / `flush_pixels_with_pulse` while this mode is
    /// active (or after a frame has locked into batched parallel streaming,
    /// even if switched away mid-frame) returns
    /// [`Error::ParallelStreamingFlushUnsupported`](crate::error::Error::ParallelStreamingFlushUnsupported)
    /// without mutating decoder state or touching output buffers.
    ParallelBatches,
}

/// The JPEG XL conformance level (ISO/IEC 18181-2) whose bounds on
/// feature use the decoder enforces; see
/// [`JxlDecoderLimits::max_codestream_level`].
///
/// Level 10 permits larger images, higher precision, 32-bit Modular buffers
/// and heavier use of splines, patches and modular channels. Some 16-bit and
/// HDR inputs require Level 10 because of their Modular buffer declaration.
/// A file may declare
/// Level 10 in a `jxll` box, but that declaration is not trusted: the level
/// is the caller's choice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum JxlCodestreamLevel {
    /// Level 5 bounds:
    /// - dimensions at most 2^18, area at most 2^28, precision at most 16 bits;
    /// - 16-bit Modular buffers sufficient and reconstructed ICC at most 2^22 bytes;
    /// - no Black extra channel, MA trees at most 64 edges deep, signed 16-bit HF coefficients;
    /// - total spline area estimate at most `min(8 · pixels + 2^25, 2^30)`;
    /// - total patch area at most `max(8 · pixels, 2^20)`;
    /// - at most 256 modular channels after transforms;
    /// - at most four extra channels and eight transforms per modular list;
    /// - nonzero animation durations at least 1/120 second.
    #[default]
    Level5,
    /// Level 10 bounds:
    /// - dimensions at most 2^30, area at most 2^40, precision at most 32 bits;
    /// - reconstructed ICC at most 2^28 bytes;
    /// - MA trees at most 2048 edges deep, signed 32-bit HF coefficients;
    /// - total spline area estimate at most `min(1024 · pixels + 2^32, 2^42)`;
    /// - total patch area at most `max(1024 · pixels, 2^20)`;
    /// - at most 65,536 modular channels after transforms;
    /// - at most 256 extra channels and 512 transforms per modular list;
    /// - no Level 5 minimum animation duration.
    Level10,
}

impl JxlCodestreamLevel {
    pub(crate) fn max_dimension(self) -> u64 {
        match self {
            Self::Level5 => 1 << 18,
            Self::Level10 => 1 << 30,
        }
    }

    pub(crate) fn max_area(self) -> u64 {
        match self {
            Self::Level5 => 1 << 28,
            Self::Level10 => 1 << 40,
        }
    }

    pub(crate) fn max_icc_output_size(self) -> usize {
        match self {
            Self::Level5 => 1 << 22,
            Self::Level10 => 1 << 28,
        }
    }

    pub(crate) fn max_bits_per_sample(self) -> u32 {
        match self {
            Self::Level5 => 16,
            Self::Level10 => 32,
        }
    }

    pub(crate) fn max_ma_tree_depth(self) -> usize {
        match self {
            Self::Level5 => 64,
            Self::Level10 => 2048,
        }
    }

    pub(crate) fn hf_coefficient_bits(self) -> u32 {
        match self {
            Self::Level5 => 16,
            Self::Level10 => 32,
        }
    }

    /// Upper bound on the spline area estimate for an image of
    /// `image_area` pixels.
    pub(crate) fn spline_area_limit(self, image_area: u64) -> u64 {
        match self {
            Self::Level5 => 8u64
                .saturating_mul(image_area)
                .saturating_add(1 << 25)
                .min(1 << 30),
            Self::Level10 => 1024u64
                .saturating_mul(image_area)
                .saturating_add(1 << 32)
                .min(1 << 42),
        }
    }

    /// Upper bound on the summed area of all patch placements.
    pub(crate) fn patch_area_limit(self, num_pixels: usize) -> usize {
        let mult: usize = match self {
            Self::Level5 => 8,
            Self::Level10 => 1024,
        };
        mult.saturating_mul(num_pixels).max(1 << 20)
    }

    /// Upper bound on the number of modular channels, counted after
    /// transforms (squeeze and palette add channels).
    pub(crate) fn max_modular_channels(self) -> usize {
        match self {
            Self::Level5 => 256,
            Self::Level10 => 1 << 16,
        }
    }

    /// Maximum transforms in each global or group-local modular list.
    pub(crate) fn max_modular_transforms(self) -> usize {
        match self {
            Self::Level5 => 8,
            Self::Level10 => 512,
        }
    }

    /// Maximum extra channels accepted by this conformance level.
    pub(crate) fn max_extra_channels(self) -> usize {
        match self {
            Self::Level5 => 4,
            Self::Level10 => 256,
        }
    }
}

/// Security limits for the JXL decoder to prevent resource exhaustion attacks.
///
/// These limits protect against "JXL bombs" - maliciously crafted files designed
/// to exhaust memory or CPU. All limits are optional; `None` means use the default.
///
/// # Example
/// ```
/// use zenjxl_decoder::api::JxlDecoderLimits;
///
/// // Use restrictive preset for untrusted input
/// let limits = JxlDecoderLimits::restrictive();
///
/// // Or use defaults for normal operation
/// let defaults = JxlDecoderLimits::default();
///
/// // Or unlimited for trusted input (use with caution)
/// let unlimited = JxlDecoderLimits::unlimited();
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct JxlDecoderLimits {
    /// Maximum total pixels (width × height). Default: 1 << 28 (~256 megapixels).
    /// This is checked early during header parsing.
    /// [`JxlDecoderLimits::restrictive`] lowers this to a 120-megapixel house cap.
    pub(crate) max_pixels: Option<usize>,

    /// Maximum number of extra channels (alpha, depth, etc.). Default: 256.
    /// Each extra channel requires memory proportional to image size.
    pub(crate) max_extra_channels: Option<usize>,

    /// Maximum ICC profile size in bytes. Default: 2^28 (256 MB).
    pub(crate) max_icc_size: Option<usize>,

    /// Maximum modular tree size (number of nodes). Default: 2^22.
    /// Limits memory and CPU for tree-based entropy coding.
    pub(crate) max_tree_size: Option<usize>,

    /// Maximum number of patches. Default: derived from image size.
    /// Set to limit patch-based attacks.
    pub(crate) max_patches: Option<usize>,

    /// Maximum number of spline control points. Default: 2^20.
    pub(crate) max_spline_points: Option<u32>,

    /// Maximum number of reference frames stored. Default: 4.
    /// Each reference frame consumes memory equal to the image size.
    pub(crate) max_reference_frames: Option<usize>,

    /// Maximum total memory budget in bytes. Default: 4 GB on 64-bit targets,
    /// 2 GB on 32-bit targets. [`unlimited`](Self::unlimited) disables this cap.
    /// When set, the decoder tracks allocations and fails if budget exceeded.
    /// This provides defense-in-depth against memory exhaustion attacks.
    pub(crate) max_memory_bytes: Option<u64>,

    /// Maximum completed frame-header parses in one decode operation, including
    /// hidden frames and seek/rewind replays. Partial input retries do not count.
    /// Full reset starts a new operation. This bounds header discovery, not
    /// pixel work or callback time. None leaves this additional cap disabled.
    pub(crate) max_frame_headers: Option<u64>,

    /// Highest JPEG XL conformance level accepted: files that use splines,
    /// patches, extra channels, modular channels or transforms, or animation
    /// rates beyond this level's bounds are rejected. Count and rate bounds use
    /// [`Error::LimitExceeded`](crate::error::Error::LimitExceeded); spline area
    /// uses [`Error::SplinesAreaTooLarge`](crate::error::Error::SplinesAreaTooLarge).
    /// See [`JxlCodestreamLevel`] for the bounds. Default and
    /// [`restrictive`](Self::restrictive): Level 5. [`unlimited`](Self::unlimited):
    /// Level 10, the specification's maximum. Set Level 10 to decode files
    /// that need it.
    pub(crate) max_codestream_level: JxlCodestreamLevel,
    bounded_level10: Option<BoundedLevel10>,
}

impl Default for JxlDecoderLimits {
    fn default() -> Self {
        // On 32-bit targets, a 4 GB memory budget exceeds the usable address
        // space (~3 GB). Cap at 2 GB so the guard triggers before the global
        // allocator aborts on OOM.
        let max_memory = if cfg!(target_pointer_width = "32") {
            2u64 << 30 // 2 GB
        } else {
            4u64 << 30 // 4 GB
        };
        Self {
            max_pixels: Some(1 << 28),        // ~256 megapixels
            max_extra_channels: Some(256),    // 256 extra channels
            max_icc_size: Some(1 << 28),      // 256 MB
            max_tree_size: Some(1 << 22),     // 4M nodes
            max_patches: None,                // Use image-size-based default
            max_spline_points: Some(1 << 20), // 1M points
            max_reference_frames: Some(4),    // 4 reference frames
            max_memory_bytes: Some(max_memory),
            max_frame_headers: None,
            max_codestream_level: JxlCodestreamLevel::Level5,
            bounded_level10: None,
        }
    }
}

impl JxlDecoderLimits {
    /// Returns limits with no restrictions (all None).
    /// Use with caution - only for trusted input.
    pub fn unlimited() -> Self {
        Self {
            max_pixels: None,
            max_extra_channels: None,
            max_icc_size: None,
            max_tree_size: None,
            max_patches: None,
            max_spline_points: None,
            max_reference_frames: None,
            max_memory_bytes: None,
            max_frame_headers: None,
            max_codestream_level: JxlCodestreamLevel::Level10,
            bounded_level10: None,
        }
    }

    /// Returns restrictive limits suitable for untrusted web content.
    pub fn restrictive() -> Self {
        Self {
            max_pixels: Some(120_000_000), // 120 megapixels (admits common ~108 MP camera photos)
            max_extra_channels: Some(16),  // 16 extra channels
            // 16 MB: real press CMYK profiles run 1.8-3.5 MB (GRACoL, SWOP, ISO
            // Coated), which the old 1 MB cap rejected. Same value upstream jxl-rs
            // settled on (#813).
            max_icc_size: Some(16 << 20),
            max_tree_size: Some(1 << 20),     // 1M nodes
            max_patches: Some(1 << 16),       // 64K patches
            max_spline_points: Some(1 << 16), // 64K points
            max_reference_frames: Some(2),    // 2 reference frames
            max_memory_bytes: Some(1 << 30),  // 1 GB total memory
            max_frame_headers: None,
            max_codestream_level: JxlCodestreamLevel::Level5,
            bounded_level10: None,
        }
    }

    /// Set the maximum total pixel count (width × height).
    #[must_use]
    pub fn with_max_pixels(mut self, max: usize) -> Self {
        self.max_pixels = Some(max);
        self
    }

    /// Set the maximum number of extra channels (alpha, depth, etc.).
    #[must_use]
    pub fn with_max_extra_channels(mut self, max: usize) -> Self {
        self.max_extra_channels = Some(max);
        self
    }

    /// Set the maximum ICC profile size in bytes.
    #[must_use]
    pub fn with_max_icc_size(mut self, max: usize) -> Self {
        self.max_icc_size = Some(max);
        self
    }

    /// Set the maximum modular tree size (number of nodes).
    #[must_use]
    pub fn with_max_tree_size(mut self, max: usize) -> Self {
        self.max_tree_size = Some(max);
        self
    }

    /// Set the maximum number of patches.
    #[must_use]
    pub fn with_max_patches(mut self, max: usize) -> Self {
        self.max_patches = Some(max);
        self
    }

    /// Set the maximum number of spline control points.
    #[must_use]
    pub fn with_max_spline_points(mut self, max: u32) -> Self {
        self.max_spline_points = Some(max);
        self
    }

    /// Set the maximum number of reference frames.
    #[must_use]
    pub fn with_max_reference_frames(mut self, max: usize) -> Self {
        self.max_reference_frames = Some(max);
        self
    }

    /// Set the maximum total memory budget in bytes.
    #[must_use]
    pub fn with_max_memory_bytes(mut self, max: u64) -> Self {
        self.max_memory_bytes = Some(max);
        self
    }

    /// Bound completed frame-header parses, including hidden frames and replays.
    /// See [`Self::max_frame_headers`] for the operation boundary and exclusions.
    #[must_use]
    pub fn with_max_frame_headers(mut self, max: u64) -> Self {
        self.max_frame_headers = Some(max);
        self
    }

    /// Set the highest conformance level accepted (see
    /// [`max_codestream_level`](Self::max_codestream_level)).
    #[must_use]
    pub fn with_max_codestream_level(mut self, level: JxlCodestreamLevel) -> Self {
        self.set_max_codestream_level(level);
        self
    }

    /// Select the level for still images. Animations use Level 5.
    ///
    /// Level 10 stills retain Level 5 canvas and preview dimensions, pixel
    /// counts, extra-channel counts and ICC size. Tighter limits still apply.
    #[must_use]
    pub fn with_still_codestream_level(mut self, level: JxlCodestreamLevel) -> Self {
        self.max_codestream_level = level;
        self.bounded_level10 = Some(BoundedLevel10::Still);
        self
    }

    /// Allow Level 10 animations with a finite frame-header work budget.
    ///
    /// Canvas, preview, pixel, extra-channel and ICC bounds match
    /// [`Self::with_still_codestream_level`]. Stills use Level 5. The tighter
    /// of this work budget and [`Self::max_frame_headers`] applies to every
    /// stream opened with these limits, including seek and rewind replays.
    #[must_use]
    pub fn with_level10_animation(mut self, max_frame_headers: NonZeroU64) -> Self {
        self.max_codestream_level = JxlCodestreamLevel::Level10;
        self.bounded_level10 = Some(BoundedLevel10::Animation(max_frame_headers));
        self
    }

    /// Maximum total pixels (width × height), or `None` for unlimited.
    pub fn max_pixels(&self) -> Option<usize> {
        self.max_pixels
    }

    /// Set or clear the maximum total pixel count.
    pub fn set_max_pixels(&mut self, max: Option<usize>) -> &mut Self {
        self.max_pixels = max;
        self
    }

    /// Maximum number of extra channels, or `None` for unlimited.
    pub fn max_extra_channels(&self) -> Option<usize> {
        self.max_extra_channels
    }

    /// Set or clear the maximum number of extra channels.
    pub fn set_max_extra_channels(&mut self, max: Option<usize>) -> &mut Self {
        self.max_extra_channels = max;
        self
    }

    /// Maximum ICC profile size in bytes, or `None` for unlimited.
    pub fn max_icc_size(&self) -> Option<usize> {
        self.max_icc_size
    }

    /// Set or clear the maximum ICC profile size in bytes.
    pub fn set_max_icc_size(&mut self, max: Option<usize>) -> &mut Self {
        self.max_icc_size = max;
        self
    }

    /// Maximum modular tree size (node count), or `None` for unlimited.
    pub fn max_tree_size(&self) -> Option<usize> {
        self.max_tree_size
    }

    /// Set or clear the maximum modular tree size.
    pub fn set_max_tree_size(&mut self, max: Option<usize>) -> &mut Self {
        self.max_tree_size = max;
        self
    }

    /// Maximum number of patches, or `None` for the image-size-based default.
    pub fn max_patches(&self) -> Option<usize> {
        self.max_patches
    }

    /// Set or clear the maximum number of patches.
    pub fn set_max_patches(&mut self, max: Option<usize>) -> &mut Self {
        self.max_patches = max;
        self
    }

    /// Maximum number of spline control points, or `None` for unlimited.
    pub fn max_spline_points(&self) -> Option<u32> {
        self.max_spline_points
    }

    /// Set or clear the maximum number of spline control points.
    pub fn set_max_spline_points(&mut self, max: Option<u32>) -> &mut Self {
        self.max_spline_points = max;
        self
    }

    /// Maximum number of stored reference frames, or `None` for unlimited.
    pub fn max_reference_frames(&self) -> Option<usize> {
        self.max_reference_frames
    }

    /// Set or clear the maximum number of stored reference frames.
    pub fn set_max_reference_frames(&mut self, max: Option<usize>) -> &mut Self {
        self.max_reference_frames = max;
        self
    }

    /// Maximum total memory budget in bytes, or `None` for unlimited.
    pub fn max_memory_bytes(&self) -> Option<u64> {
        self.max_memory_bytes
    }

    /// Set or clear the maximum total memory budget in bytes.
    pub fn set_max_memory_bytes(&mut self, max: Option<u64>) -> &mut Self {
        self.max_memory_bytes = max;
        self
    }

    /// Maximum completed frame-header parses per decode operation, or `None`
    /// if disabled.
    pub fn max_frame_headers(&self) -> Option<u64> {
        self.max_frame_headers
    }

    /// Set or clear the maximum completed frame-header parses.
    pub fn set_max_frame_headers(&mut self, max: Option<u64>) -> &mut Self {
        self.max_frame_headers = max;
        self
    }

    /// Highest configured JPEG XL conformance level.
    ///
    /// A still- or animation-specific policy may resolve to Level 5.
    pub fn max_codestream_level(&self) -> JxlCodestreamLevel {
        self.max_codestream_level
    }

    /// Set the highest JPEG XL conformance level for all streams.
    pub fn set_max_codestream_level(&mut self, level: JxlCodestreamLevel) -> &mut Self {
        self.max_codestream_level = level;
        self.bounded_level10 = None;
        self
    }

    pub(crate) fn for_stream(&self, animated: bool) -> Self {
        let mut limits = self.clone();
        let Some(mode) = self.bounded_level10 else {
            return limits;
        };
        let level5 = JxlCodestreamLevel::Level5;
        let allow_level10 = match mode {
            BoundedLevel10::Still => !animated,
            BoundedLevel10::Animation(headers) => {
                let headers = headers.get();
                limits.max_frame_headers =
                    Some(self.max_frame_headers.unwrap_or(headers).min(headers));
                animated
            }
        };
        if !allow_level10 {
            limits.max_codestream_level = level5;
        }
        if limits.has_bounded_level10() {
            let pixels = level5.max_area() as usize;
            let channels = level5.max_extra_channels();
            let icc = level5.max_icc_output_size();
            limits.max_pixels = Some(self.max_pixels.unwrap_or(pixels).min(pixels));
            limits.max_extra_channels =
                Some(self.max_extra_channels.unwrap_or(channels).min(channels));
            limits.max_icc_size = Some(self.max_icc_size.unwrap_or(icc).min(icc));
        }
        limits
    }

    pub(crate) fn has_bounded_level10(&self) -> bool {
        self.bounded_level10.is_some() && self.max_codestream_level == JxlCodestreamLevel::Level10
    }
}

/// Decoder configuration.
///
/// Start from [`default`](Self::default) and chain the `with_*` builders (or
/// mutate limits via [`limits_mut`](Self::limits_mut)):
///
/// ```
/// use zenjxl_decoder::api::{JxlDecoderLimits, JxlDecoderOptions};
///
/// let options = JxlDecoderOptions::default()
///     .with_limits(JxlDecoderLimits::restrictive().with_max_pixels(120_000_000))
///     .with_reject_progressive(true);
///
/// assert!(options.reject_progressive());
/// assert_eq!(options.limits().max_pixels(), Some(120_000_000));
/// ```
#[non_exhaustive]
pub struct JxlDecoderOptions {
    pub(crate) adjust_orientation: bool,
    pub(crate) reject_progressive: bool,
    pub(crate) dither_u8: bool,
    pub(crate) render_spot_colors: bool,
    pub(crate) coalescing: bool,
    pub(crate) desired_intensity_target: Option<f32>,
    pub(crate) skip_preview: bool,
    pub(crate) cms: Option<Box<dyn JxlCms>>,
    pub(crate) high_precision: bool,
    pub(crate) premultiply_output: bool,
    pub(crate) limits: JxlDecoderLimits,
    pub(crate) pulse: how_far::SharedPulse,
    pub(crate) parallel: bool,
    pub(crate) scan_frames_only: bool,
    pub(crate) streaming_mode: StreamingMode,
}

impl fmt::Debug for JxlDecoderOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JxlDecoderOptions")
            .field("adjust_orientation", &self.adjust_orientation)
            .field("reject_progressive", &self.reject_progressive)
            .field("dither_u8", &self.dither_u8)
            .field("render_spot_colors", &self.render_spot_colors)
            .field("coalescing", &self.coalescing)
            .field("desired_intensity_target", &self.desired_intensity_target)
            .field("skip_preview", &self.skip_preview)
            .field("cms", &self.cms.as_ref().map(|_| "<JxlCms>"))
            .field("high_precision", &self.high_precision)
            .field("premultiply_output", &self.premultiply_output)
            .field("limits", &self.limits)
            .field("pulse", &self.pulse)
            .field("parallel", &self.parallel)
            .field("scan_frames_only", &self.scan_frames_only)
            .field("streaming_mode", &self.streaming_mode)
            .finish()
    }
}

impl Default for JxlDecoderOptions {
    fn default() -> Self {
        Self {
            adjust_orientation: true,
            reject_progressive: false,
            dither_u8: true,
            render_spot_colors: true,
            coalescing: true,
            skip_preview: true,
            desired_intensity_target: None,
            cms: None,
            high_precision: false,
            premultiply_output: false,
            limits: JxlDecoderLimits::default(),
            pulse: how_far::SharedPulse::default(),
            parallel: cfg!(feature = "threads"),
            scan_frames_only: false,
            streaming_mode: StreamingMode::default(),
        }
    }
}

impl JxlDecoderOptions {
    /// Whether EXIF orientation is baked into decoded pixels (default: `true`).
    pub fn adjust_orientation(&self) -> bool {
        self.adjust_orientation
    }

    /// Apply EXIF orientation to the decoded image.
    #[must_use]
    pub fn with_adjust_orientation(mut self, v: bool) -> Self {
        self.adjust_orientation = v;
        self
    }

    /// Whether progressive frames (multi-pass or `LFFrame`) are rejected during
    /// frame decode (default: `false`).
    ///
    /// Patch/blend dictionary frames (`ReferenceOnly`) and `SkipProgressive`
    /// frames do not trip this gate. Checked on the first non-preview frame.
    pub fn reject_progressive(&self) -> bool {
        self.reject_progressive
    }

    /// Reject progressive content during frame decode (untrusted-input policy).
    #[must_use]
    pub fn with_reject_progressive(mut self, v: bool) -> Self {
        self.reject_progressive = v;
        self
    }

    /// Whether blue-noise dithering is applied when quantising to 8-bit output
    /// (default: `true`).
    ///
    /// Matches libjxl's fixed 32x32 blue-noise dither pattern (`stage_write.cc`).
    /// Exact 8-bit values are unchanged; only `U8` output is affected.
    pub fn dither_u8(&self) -> bool {
        self.dither_u8
    }

    /// Enable or disable blue-noise dithering of 8-bit output (see
    /// [`Self::dither_u8`]; default on).
    #[must_use]
    pub fn with_dither_u8(mut self, v: bool) -> Self {
        self.dither_u8 = v;
        self
    }

    /// Whether spot colors are rendered onto the color channels (default: `true`).
    pub fn render_spot_colors(&self) -> bool {
        self.render_spot_colors
    }

    /// Render spot colors.
    #[must_use]
    pub fn with_render_spot_colors(mut self, v: bool) -> Self {
        self.render_spot_colors = v;
        self
    }

    /// Whether animation frames are coalesced onto the full canvas (default: `true`).
    ///
    /// Setting this to `false` selects regular local layers before composition
    /// (requires `adjust_orientation = false`, `skip_preview = true`, no CMS/tone
    /// mapping/premultiplication, and F32 pixel formats; inspect placement via
    /// [`crate::api::JxlDecoder::frame_layer_info`]).
    pub fn coalescing(&self) -> bool {
        self.coalescing
    }

    /// Coalesce animation frames onto the canvas (see [`Self::coalescing`]).
    #[must_use]
    pub fn with_coalescing(mut self, v: bool) -> Self {
        self.coalescing = v;
        self
    }

    /// Desired display intensity target in nits, if configured.
    pub fn desired_intensity_target(&self) -> Option<f32> {
        self.desired_intensity_target
    }

    /// Set the desired display intensity target (nits).
    #[must_use]
    pub fn with_desired_intensity_target(mut self, nits: f32) -> Self {
        self.desired_intensity_target = Some(nits);
        self
    }

    /// Set or clear the desired display intensity target (nits).
    pub fn set_desired_intensity_target(&mut self, nits: Option<f32>) -> &mut Self {
        self.desired_intensity_target = nits;
        self
    }

    /// Whether preview frames are skipped (default: `true`).
    pub fn skip_preview(&self) -> bool {
        self.skip_preview
    }

    /// Skip decoding the preview frame.
    #[must_use]
    pub fn with_skip_preview(mut self, v: bool) -> Self {
        self.skip_preview = v;
        self
    }

    /// Whether a color-management system is configured.
    pub fn has_cms(&self) -> bool {
        self.cms.is_some()
    }

    /// Set the color-management system used for ICC conversions.
    #[must_use]
    pub fn with_cms(mut self, cms: Box<dyn JxlCms>) -> Self {
        self.cms = Some(cms);
        self
    }

    /// Set or clear the color-management system used for ICC conversions.
    pub fn set_cms(&mut self, cms: Option<Box<dyn JxlCms>>) -> &mut Self {
        self.cms = cms;
        self
    }

    /// Whether high-precision spline rendering is enabled (default: `false`).
    ///
    /// Uses spline search-distance exponent 5 instead of 3 (matching libjxl
    /// `JXL_HIGH_PRECISION=1`).
    pub fn high_precision(&self) -> bool {
        self.high_precision
    }

    /// Use higher-precision decoding (slower; see [`Self::high_precision`]).
    #[must_use]
    pub fn with_high_precision(mut self, v: bool) -> Self {
        self.high_precision = v;
        self
    }

    /// Whether RGB samples are premultiplied by alpha on output (default: `false`).
    pub fn premultiply_output(&self) -> bool {
        self.premultiply_output
    }

    /// Emit premultiplied alpha in the output.
    #[must_use]
    pub fn with_premultiply_output(mut self, v: bool) -> Self {
        self.premultiply_output = v;
        self
    }

    /// Borrow the configured resource limits.
    pub fn limits(&self) -> &JxlDecoderLimits {
        &self.limits
    }

    /// Mutably borrow the configured resource limits.
    pub fn limits_mut(&mut self) -> &mut JxlDecoderLimits {
        &mut self.limits
    }

    /// Set the resource limits (see [`JxlDecoderLimits::restrictive`] for a
    /// safe untrusted-input preset).
    #[must_use]
    pub fn with_limits(mut self, limits: JxlDecoderLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Borrow the retained [`how_far::SharedPulse`] handle.
    pub fn pulse(&self) -> &how_far::SharedPulse {
        &self.pulse
    }

    /// Set the cooperative cancellation and progress handle (a
    /// [`how_far::Pulse`]).
    ///
    /// If a stop-only token was previously attached via [`Self::with_stop`],
    /// that stop policy is preserved and composed with `pulse` via
    /// [`how_far::WithStop`] (so `.with_stop(s).with_pulse(p)` and
    /// `.with_pulse(p).with_stop(s)` both enforce both stops and report
    /// progress). Calling `with_pulse` after another reporting pulse replaces
    /// it.
    #[must_use]
    pub fn with_pulse(mut self, pulse: impl how_far::Pulse + 'static) -> Self {
        use how_far::{Pulse as _, Report as _, Stop as _};
        let next = pulse
            .share()
            .unwrap_or_else(|_| how_far::SharedPulse::new(pulse));
        if self.pulse.may_stop() && !self.pulse.may_report() {
            // Preserve a previously attached stop-only token (`.with_stop(s).with_pulse(p)`).
            self.pulse = how_far::WithStop::new(&next, self.pulse)
                .share()
                .expect("SharedPulse + owned SharedPulse is always shareable");
        } else {
            self.pulse = next;
        }
        self
    }

    /// Attach a cooperative-cancellation token (any [`enough::Stop`] + `'static`,
    /// including `Arc<dyn Stop>`).
    ///
    /// If no pulse is configured yet, wraps `stop` in a [`how_far::StopOnly`]
    /// pulse. If a pulse or stop is already configured, combines both policies
    /// via [`how_far::WithStop`] so existing progress reporting and prior stop
    /// tokens are preserved. Passing an inert token (`!stop.may_stop()`, such
    /// as [`enough::Unstoppable`]) leaves the current pulse unchanged.
    #[must_use]
    pub fn with_stop(mut self, stop: impl enough::Stop + 'static) -> Self {
        use how_far::{Pulse as _, Report as _, Stop as _};
        if !stop.may_stop() {
            return self;
        }
        if self.pulse.may_stop() || self.pulse.may_report() {
            let combined = how_far::WithStop::new(&self.pulse, stop)
                .share()
                .expect("SharedPulse + owned Stop is always shareable");
            self.pulse = combined;
        } else {
            self.pulse = how_far::SharedPulse::new(how_far::StopOnly::new(stop));
        }
        self
    }

    /// Whether header-only frame scanning is enabled (default: `false`).
    ///
    /// When `true`, only frame headers and TOCs are parsed so callers can build
    /// seek tables via [`crate::api::JxlDecoder::scanned_frames`] without
    /// decoding sections or producing pixels.
    pub fn scan_frames_only(&self) -> bool {
        self.scan_frames_only
    }

    /// Only parse frame headers/TOCs, never section data (see
    /// [`Self::scan_frames_only`]).
    #[must_use]
    pub fn with_scan_frames_only(mut self, v: bool) -> Self {
        self.scan_frames_only = v;
        self
    }

    /// Whether multi-threaded decoding is enabled (default: `cfg!(feature = "threads")`).
    pub fn parallel(&self) -> bool {
        self.parallel
    }

    /// Enable multi-threaded decoding (requires the `threads` feature).
    #[must_use]
    pub fn with_parallel(mut self, v: bool) -> Self {
        self.parallel = v;
        self
    }

    /// Configured incremental streaming mode (default: [`StreamingMode::Incremental`]).
    pub fn streaming_mode(&self) -> StreamingMode {
        self.streaming_mode
    }

    /// Select the incremental streaming delivery policy (see [`StreamingMode`]).
    #[must_use]
    pub fn with_streaming_mode(mut self, mode: StreamingMode) -> Self {
        self.streaming_mode = mode;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_and_limits_getters_setters_and_debug() {
        let mut limits = JxlDecoderLimits::restrictive();
        limits
            .set_max_pixels(Some(1024))
            .set_max_extra_channels(None)
            .set_max_icc_size(Some(4096))
            .set_max_tree_size(Some(2048))
            .set_max_patches(Some(16))
            .set_max_spline_points(Some(64))
            .set_max_reference_frames(Some(3))
            .set_max_memory_bytes(Some(1 << 20))
            .set_max_frame_headers(Some(8))
            .set_max_codestream_level(JxlCodestreamLevel::Level10);

        assert_eq!(limits.max_pixels(), Some(1024));
        assert_eq!(limits.max_extra_channels(), None);
        assert_eq!(limits.max_icc_size(), Some(4096));
        assert_eq!(limits.max_tree_size(), Some(2048));
        assert_eq!(limits.max_patches(), Some(16));
        assert_eq!(limits.max_spline_points(), Some(64));
        assert_eq!(limits.max_reference_frames(), Some(3));
        assert_eq!(limits.max_memory_bytes(), Some(1 << 20));
        assert_eq!(limits.max_frame_headers(), Some(8));
        assert_eq!(limits.max_codestream_level(), JxlCodestreamLevel::Level10);

        let mut opts = JxlDecoderOptions::default()
            .with_adjust_orientation(false)
            .with_reject_progressive(true)
            .with_dither_u8(false)
            .with_render_spot_colors(false)
            .with_coalescing(false)
            .with_desired_intensity_target(250.0)
            .with_skip_preview(false)
            .with_high_precision(true)
            .with_premultiply_output(true)
            .with_limits(limits)
            .with_parallel(false)
            .with_scan_frames_only(true)
            .with_streaming_mode(StreamingMode::RecoverPartial);

        assert!(!opts.adjust_orientation());
        assert!(opts.reject_progressive());
        assert!(!opts.dither_u8());
        assert!(!opts.render_spot_colors());
        assert!(!opts.coalescing());
        assert_eq!(opts.desired_intensity_target(), Some(250.0));
        assert!(!opts.skip_preview());
        assert!(!opts.has_cms());
        assert!(opts.high_precision());
        assert!(opts.premultiply_output());
        assert!(!opts.parallel());
        assert!(opts.scan_frames_only());
        assert_eq!(opts.streaming_mode(), StreamingMode::RecoverPartial);

        opts.set_desired_intensity_target(None);
        opts.set_cms(None);
        opts.limits_mut().set_max_pixels(Some(2048));
        assert_eq!(opts.desired_intensity_target(), None);
        assert_eq!(opts.limits().max_pixels(), Some(2048));

        let dbg = alloc::format!("{opts:?}");
        assert!(dbg.contains("JxlDecoderOptions"));
        assert!(dbg.contains("RecoverPartial"));

        let data = crate::util::test::fixture_bytes("3x3_srgb_lossless.jxl");
        let img = crate::api::decode(&data).unwrap();
        let img_dbg = alloc::format!("{img:?}");
        assert!(img_dbg.contains("data_len"));
        let info = crate::api::read_header(&data).unwrap();
        let info_dbg = alloc::format!("{info:?}");
        assert!(info_dbg.contains("JxlImageInfo"));
        assert!(info_dbg.contains("ToneMapping"));
    }
}
