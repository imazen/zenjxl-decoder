// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::api::JxlCms;
#[cfg(not(feature = "std"))]
use alloc::boxed::Box;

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
    pub max_pixels: Option<usize>,

    /// Maximum number of extra channels (alpha, depth, etc.). Default: 256.
    /// Each extra channel requires memory proportional to image size.
    pub max_extra_channels: Option<usize>,

    /// Maximum ICC profile size in bytes. Default: 2^28 (256 MB).
    pub max_icc_size: Option<usize>,

    /// Maximum modular tree size (number of nodes). Default: 2^22.
    /// Limits memory and CPU for tree-based entropy coding.
    pub max_tree_size: Option<usize>,

    /// Maximum number of patches. Default: derived from image size.
    /// Set to limit patch-based attacks.
    pub max_patches: Option<usize>,

    /// Maximum number of spline control points. Default: 2^20.
    pub max_spline_points: Option<u32>,

    /// Maximum number of reference frames stored. Default: 4.
    /// Each reference frame consumes memory equal to the image size.
    pub max_reference_frames: Option<usize>,

    /// Maximum total memory budget in bytes. Default: 4 GB on 64-bit targets,
    /// 2 GB on 32-bit targets. [`unlimited`](Self::unlimited) disables this cap.
    /// When set, the decoder tracks allocations and fails if budget exceeded.
    /// This provides defense-in-depth against memory exhaustion attacks.
    pub max_memory_bytes: Option<u64>,

    /// Maximum completed frame-header parses in one decode operation, including
    /// hidden frames and seek/rewind replays. Partial input retries do not count.
    /// Full reset starts a new operation. This bounds header discovery, not
    /// pixel work or callback time. None leaves this additional cap disabled.
    pub max_frame_headers: Option<u64>,

    /// Highest JPEG XL conformance level accepted: files that use splines,
    /// patches, extra channels, modular channels or transforms, or animation
    /// rates beyond this level's bounds are rejected. Count and rate bounds use
    /// [`Error::LimitExceeded`](crate::error::Error::LimitExceeded); spline area
    /// uses [`Error::SplinesAreaTooLarge`](crate::error::Error::SplinesAreaTooLarge).
    /// See [`JxlCodestreamLevel`] for the bounds. Default and
    /// [`restrictive`](Self::restrictive): Level 5. [`unlimited`](Self::unlimited):
    /// Level 10, the specification's maximum. Set Level 10 to decode files
    /// that need it.
    pub max_codestream_level: JxlCodestreamLevel,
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
        self.max_codestream_level = level;
        self
    }
}

/// Decoder configuration.
///
/// This struct is `#[non_exhaustive]`, so downstream crates **cannot** build it
/// with a struct literal. Start from [`default`](Self::default) and chain the
/// `with_*` setters (or assign the public fields on a `mut` binding):
///
/// ```
/// use zenjxl_decoder::api::{JxlDecoderOptions, JxlDecoderLimits};
///
/// let options = JxlDecoderOptions::default()
///     .with_limits(JxlDecoderLimits::restrictive().with_max_pixels(120_000_000))
///     .with_reject_progressive(true);
///
/// assert!(options.reject_progressive);
/// assert_eq!(options.limits.max_pixels, Some(120_000_000));
/// ```
#[non_exhaustive]
pub struct JxlDecoderOptions {
    pub adjust_orientation: bool,
    /// Reject progressive content during frame decode.
    ///
    /// When `true`, decode fails as soon as a progressive frame header
    /// (multi-pass or LF frame) is seen — before decoding its passes — for
    /// untrusted-input policies that forbid progressive content. A frame counts
    /// as progressive when its header has `num_passes > 1` or its frame type is
    /// `LFFrame`; patch/blend dictionary frames (`ReferenceOnly`) and
    /// `SkipProgressive` frames do **not** trip the gate. The check is applied
    /// to the first non-preview frame.
    ///
    /// Default: `false` (progressive content is decoded normally).
    pub reject_progressive: bool,
    /// Apply blue-noise dithering when quantising to 8-bit output.
    ///
    /// libjxl dithers every `u8` output sample with a fixed 32x32 blue-noise
    /// pattern (`stage_write.cc`), which breaks the banding that plain
    /// rounding leaves in smooth gradients; jxl-rs does the same since 0.6.
    /// The pattern is indexed by absolute pixel position, so output is
    /// deterministic, identical for streamed and one-shot decodes, and
    /// matches `djxl` bit-for-bit wherever the float pipelines agree. Exact
    /// 8-bit values (lossless 8-bit content) are never changed; a lossy
    /// sample moves by at most one code relative to plain rounding. Only
    /// `U8` output is affected; `U16`/`F16`/`F32` are never dithered.
    ///
    /// Default: `true`. Set to `false` for plain round-to-nearest.
    pub dither_u8: bool,
    pub render_spot_colors: bool,
    /// Coalesce frames onto the full canvas. Default: `true`.
    ///
    /// Setting this to `false` selects regular local layers before composition.
    /// The qualified mode requires stored orientation (`adjust_orientation =
    /// false`), skipped previews, no CMS/tone mapping/premultiplication, and F32
    /// pixel formats. Spot channels must remain unrendered, and CMYK must retain
    /// its black channel. Configure the pixel format after image information is
    /// available. Header-only scanning does not require F32 buffers.
    ///
    /// [`crate::api::JxlDecoder::frame_layer_info`] returns signed placement and
    /// per-channel blend facts. The caller's buffers use the local frame size,
    /// including off-canvas samples. Composed references remain internal for
    /// subsequent decoding. Visible-frame seeks, progressive flushing and
    /// other representations refuse; no flattened substitute is returned.
    /// Further configurations remain tracked in issue 57.
    pub coalescing: bool,
    pub desired_intensity_target: Option<f32>,
    pub skip_preview: bool,
    pub cms: Option<Box<dyn JxlCms>>,
    /// Retain fainter spline tails at additional rendering cost. Default: false.
    ///
    /// The spline search-distance exponent is 3 when false and 5 when true.
    /// This does not select the output sample format. libjxl v0.12 source
    /// defaults to `JXL_HIGH_PRECISION=1`, so matching its spline policy requires
    /// setting this option to true.
    pub high_precision: bool,
    /// If true, multiply RGB by alpha before writing to output buffer.
    /// This produces premultiplied alpha output, which is useful for compositing.
    /// Default: false (preserve the source alpha association). Associated
    /// source samples remain premultiplied; this does not unpremultiply them.
    pub premultiply_output: bool,
    /// Security limits to prevent resource exhaustion attacks.
    /// Use `JxlDecoderLimits::restrictive()` for untrusted input.
    pub limits: JxlDecoderLimits,
    /// Cooperative cancellation and progress handle.
    ///
    /// Default: [`how_far::SharedPulse::default()`] (no cancellation or progress
    /// reporting overhead). Configure via [`Self::with_pulse`] or
    /// [`Self::with_stop`].
    pub(crate) pulse: how_far::SharedPulse,
    /// Enable parallel decoding and rendering using rayon.
    ///
    /// When `true` (the default when the `threads` feature is enabled),
    /// group decoding and rendering are parallelized across rayon's global
    /// thread pool. Control thread count via `RAYON_NUM_THREADS` or
    /// `rayon::ThreadPoolBuilder::build_global()`.
    ///
    /// When `false`, all decoding is single-threaded.
    pub parallel: bool,
    /// Only parse frame headers and tables of contents; never decode section
    /// data (not even for reference/patch-dictionary frames, which a normal
    /// `skip_frame` still has to decode).
    ///
    /// Use this to build the seek table for an animation quickly: drive the
    /// decoder through `process` / `skip_frame` and read
    /// [`JxlDecoder::scanned_frames`](crate::api::JxlDecoder::scanned_frames).
    /// No pixels are ever produced while this is set, even when output
    /// buffers are supplied.
    ///
    /// Default: `false`.
    pub scan_frames_only: bool,

    /// Keep the decoder when a container file's codestream ends early, so
    /// the pixels decoded so far can be recovered.
    ///
    /// When the container's last codestream box (`jxlc`, or the `jxlp`
    /// marked last) has been read in full but the codestream inside it is
    /// incomplete, no amount of further input can finish the image. By
    /// default `process` then fails with
    /// [`Error::UnexpectedCodestreamBoxEnd`](crate::error::Error::UnexpectedCodestreamBoxEnd),
    /// which consumes the decoder.
    ///
    /// With this set, `process` instead returns `NeedsMoreInput` as it does
    /// for a stream that is still arriving, and
    /// [`JxlDecoder::codestream_ended`](crate::api::JxlDecoder::codestream_ended)
    /// returns `true`. Call `flush_pixels` on the returned decoder to render
    /// what was decoded, then stop feeding input.
    ///
    /// Truncated *downloads* are unaffected either way: until the last
    /// codestream box is complete, the decoder cannot tell a damaged file
    /// from one still arriving, and keeps asking for input. Bare codestreams
    /// (no container) and a `jxlc` box that runs to end of file never
    /// report an ended codestream.
    ///
    /// Default: `false`.
    pub recover_partial_image: bool,

    /// When `parallel` is enabled and intermediate `flush_pixels` previews are
    /// not requested, batch arriving HF group sections for parallel decode and
    /// render instead of locking multi-group single-pass frames to the
    /// sequential incremental renderer on the first partial chunk.
    ///
    /// Incompatible with [`recover_partial_image`](Self::recover_partial_image)
    /// and with calling `flush_pixels` / `flush_pixels_with_pulse`: either
    /// returns [`Error::ParallelStreamingFlushUnsupported`](crate::error::Error::ParallelStreamingFlushUnsupported)
    /// without mutating decoder state or touching output buffers, and once a
    /// frame locks into batched parallel streaming that refusal holds for the
    /// remainder of the frame even if this flag is toggled off mid-frame.
    ///
    /// Default: `false` (preserves bit-exact intermediate preview schedules and
    /// partial-image recovery).
    pub parallel_streaming_batches: bool,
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
            recover_partial_image: false,
            parallel_streaming_batches: false,
        }
    }
}

impl JxlDecoderOptions {
    /// Apply EXIF orientation to the decoded image.
    #[must_use]
    pub fn with_adjust_orientation(mut self, v: bool) -> Self {
        self.adjust_orientation = v;
        self
    }

    /// Reject progressive content during frame decode (untrusted-input policy).
    #[must_use]
    pub fn with_reject_progressive(mut self, v: bool) -> Self {
        self.reject_progressive = v;
        self
    }

    /// Enable or disable blue-noise dithering of 8-bit output (see
    /// [`JxlDecoderOptions::dither_u8`]; default on).
    #[must_use]
    pub fn with_dither_u8(mut self, v: bool) -> Self {
        self.dither_u8 = v;
        self
    }

    /// Render spot colors.
    #[must_use]
    pub fn with_render_spot_colors(mut self, v: bool) -> Self {
        self.render_spot_colors = v;
        self
    }

    /// Coalesce animation frames onto the canvas.
    ///
    /// See [`JxlDecoderOptions::coalescing`] for the qualified F32 local-layer
    /// mode and explicit refusals for other configurations.
    #[must_use]
    pub fn with_coalescing(mut self, v: bool) -> Self {
        self.coalescing = v;
        self
    }

    /// Set the desired display intensity target (nits).
    #[must_use]
    pub fn with_desired_intensity_target(mut self, nits: f32) -> Self {
        self.desired_intensity_target = Some(nits);
        self
    }

    /// Skip decoding the preview frame.
    #[must_use]
    pub fn with_skip_preview(mut self, v: bool) -> Self {
        self.skip_preview = v;
        self
    }

    /// Set the color-management system used for ICC conversions.
    #[must_use]
    pub fn with_cms(mut self, cms: Box<dyn JxlCms>) -> Self {
        self.cms = Some(cms);
        self
    }

    /// Use higher-precision decoding (slower).
    #[must_use]
    pub fn with_high_precision(mut self, v: bool) -> Self {
        self.high_precision = v;
        self
    }

    /// Emit premultiplied alpha in the output.
    #[must_use]
    pub fn with_premultiply_output(mut self, v: bool) -> Self {
        self.premultiply_output = v;
        self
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
    /// Replaces any previously configured pulse or stop token. Chain
    /// [`Self::with_stop`] afterward or pass a [`how_far::WithStop`] to combine
    /// multiple policies.
    #[must_use]
    pub fn with_pulse(mut self, pulse: impl how_far::Pulse + 'static) -> Self {
        self.pulse = pulse
            .share()
            .unwrap_or_else(|_| how_far::SharedPulse::new(pulse));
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

    /// Only parse frame headers/TOCs, never section data (see
    /// [`scan_frames_only`](Self::scan_frames_only)).
    #[must_use]
    pub fn with_scan_frames_only(mut self, v: bool) -> Self {
        self.scan_frames_only = v;
        self
    }

    /// Keep the decoder when a container's codestream ends early (see
    /// [`recover_partial_image`](Self::recover_partial_image)).
    #[must_use]
    pub fn with_recover_partial_image(mut self, v: bool) -> Self {
        self.recover_partial_image = v;
        self
    }

    /// Enable multi-threaded decoding (requires the `threads` feature).
    #[must_use]
    pub fn with_parallel(mut self, v: bool) -> Self {
        self.parallel = v;
        self
    }

    /// Enable batched parallel HF decoding for streaming input when `parallel`
    /// is active and intermediate `flush_pixels` previews are not requested
    /// (see [`parallel_streaming_batches`](Self::parallel_streaming_batches)).
    #[must_use]
    pub fn with_parallel_streaming_batches(mut self, v: bool) -> Self {
        self.parallel_streaming_batches = v;
        self
    }
}
