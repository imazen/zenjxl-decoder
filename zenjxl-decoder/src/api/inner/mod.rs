// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#[cfg(test)]
use crate::api::FrameCallback;
use crate::{
    api::{JxlFrameHeader, VisibleFrameInfo, VisibleFrameSeekTarget},
    error::{Error, Result},
};
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use whereat::at;

use super::{JxlBasicInfo, JxlColorProfile, JxlDecoderOptions, JxlPixelFormat, VardctQuantizer};
use crate::container::frame_index::FrameIndexBox;
use crate::container::gain_map::GainMapBundle;
use box_parser::BoxParser;
use codestream_parser::CodestreamParser;

mod box_parser;
mod codestream_parser;
mod process;

#[cfg(feature = "inventory")]
pub(crate) use box_parser::BoxAudit;
pub(crate) use codestream_parser::SeekPoint;

/// Low-level, less-type-safe API.
pub struct JxlDecoderInner {
    options: JxlDecoderOptions,
    box_parser: BoxParser,
    codestream_parser: CodestreamParser,
    /// Terminal stop reason once cooperative cancellation or timeout trips
    /// during processing; cleared only by `reset()` or `rewind()`.
    stopped: Option<enough::StopReason>,
    /// Set when a jbrd box was present but its JPEG serialization failed
    /// (see `jpeg_reconstruction_error`).
    #[cfg(feature = "jpeg")]
    jpeg_reconstruction_error: Option<crate::error::Error>,
}

impl JxlDecoderInner {
    /// Creates a new decoder with the given options and, optionally, CMS.
    pub fn new(options: JxlDecoderOptions) -> Self {
        let tracker = crate::util::MemoryTracker::from_limit(options.limits.max_memory_bytes);
        Self::with_memory_tracker(options, tracker)
    }

    pub(crate) fn with_memory_tracker(
        options: JxlDecoderOptions,
        tracker: crate::util::MemoryTracker,
    ) -> Self {
        JxlDecoderInner {
            options,
            box_parser: BoxParser::new(),
            codestream_parser: CodestreamParser::new(tracker),
            stopped: None,
            #[cfg(feature = "jpeg")]
            jpeg_reconstruction_error: None,
        }
    }

    #[cfg(test)]
    pub fn set_frame_callback(&mut self, callback: Box<FrameCallback>) {
        self.codestream_parser.frame_callback = Some(callback);
    }

    #[cfg(test)]
    pub fn decoded_frames(&self) -> usize {
        self.codestream_parser.decoded_frames
    }

    /// Test-only accessor for the active [`crate::frame::DecoderState`].
    ///
    /// Used by regression tests that need to verify that per-run options
    /// (limits, memory_tracker, parallel, high_precision, premultiply_output,
    /// embedded_color_profile) survive the preview-frame recovery path in
    /// `codestream_parser::sections::handle_frame_finalized`.
    ///
    /// Returns the parser-owned decoder state if it has not yet been moved
    /// into a Frame, otherwise the in-progress frame's decoder state.
    #[cfg(test)]
    pub(crate) fn decoder_state_for_test(&self) -> Option<&crate::frame::DecoderState> {
        self.decoder_state()
    }

    /// The budget shared by the decoder and explicit output reservations.
    pub(crate) fn memory_tracker(&self) -> crate::util::MemoryTracker {
        self.codestream_parser.memory_tracker.clone()
    }

    /// The active [`crate::frame::DecoderState`]: the parser-owned state if it
    /// has not yet been moved into a Frame, otherwise the in-progress frame's.
    #[cfg(test)]
    fn decoder_state(&self) -> Option<&crate::frame::DecoderState> {
        if let Some(state) = self.codestream_parser.decoder_state.as_ref() {
            Some(state)
        } else {
            self.codestream_parser
                .frame
                .as_ref()
                .map(|f| &f.decoder_state)
        }
    }

    /// Obtains the image's basic information, if available.
    ///
    /// Keep this aligned with typed `WithImageInfo` transitions: image info is
    /// not observable until the embedded color profile has been parsed. This
    /// mirrors the fix from upstream jxl-rs 28ddaeb (PR #745) so that callers
    /// driving `set_pixel_format` off the partial info cannot race the profile
    /// parse and observe an early-format-selection state that differs from
    /// what the typed `WithImageInfo` transition would produce.
    pub fn basic_info(&self) -> Option<&JxlBasicInfo> {
        self.codestream_parser.embedded_color_profile.as_ref()?;
        self.codestream_parser.basic_info.as_ref()
    }

    /// Extra-channel source details, once image information is available.
    /// Returns `None` before image info or for an out-of-range channel index.
    pub fn extra_channel_details(
        &self,
        index: usize,
    ) -> Option<crate::api::JxlExtraChannelDetails> {
        self.basic_info()?;
        let info = self.codestream_parser.extra_channel_info(index)?;
        let depth = info.bit_depth();
        Some(crate::api::JxlExtraChannelDetails {
            bit_depth: if depth.floating_point_sample() {
                crate::api::JxlBitDepth::Float {
                    bits_per_sample: depth.bits_per_sample(),
                    exponent_bits_per_sample: depth.exponent_bits_per_sample(),
                }
            } else {
                crate::api::JxlBitDepth::Int {
                    bits_per_sample: depth.bits_per_sample(),
                }
            },
            spot_color: info.spot_color,
            cfa_channel: info.cfa_channel(),
        })
    }

    /// Retrieves the file's color profile, if available.
    pub fn embedded_color_profile(&self) -> Option<&JxlColorProfile> {
        self.codestream_parser.embedded_color_profile.as_ref()
    }

    /// Returns the first regular VarDCT frame's quantizer, if this is a lossy
    /// VarDCT image whose first frame's `LfGlobal` section has been decoded.
    ///
    /// `None` for Modular (lossless) images, or before the first regular frame
    /// has been parsed (e.g. right after image-info, which `read_header` stops
    /// at). Advance one frame (e.g. `skip_frame`) to populate it from a probe.
    pub fn vardct_quantizer(&self) -> Option<VardctQuantizer> {
        let (global_scale, quant_lf) = self.codestream_parser.first_vardct_quantizer?;
        Some(VardctQuantizer {
            global_scale,
            quant_lf,
        })
    }

    /// Query the active incremental streaming delivery policy.
    pub fn streaming_mode(&self) -> super::StreamingMode {
        self.options.streaming_mode
    }

    /// Select the incremental streaming delivery policy (see
    /// [`StreamingMode`](super::StreamingMode)).
    ///
    /// Once a frame has processed its first partial parallel batch under
    /// [`StreamingMode::ParallelBatches`](super::StreamingMode::ParallelBatches),
    /// switching modes mid-frame does not unlock `flush_pixels` or
    /// `RecoverPartial` for that frame
    /// ([`Error::ParallelStreamingFlushUnsupported`](crate::error::Error::ParallelStreamingFlushUnsupported)
    /// continues to be returned until the frame completes, while subsequent
    /// `process` calls finish with exact final pixels).
    pub fn set_streaming_mode(&mut self, mode: super::StreamingMode) {
        self.options.streaming_mode = mode;
    }

    /// Retrieves the current output color profile, if available.
    pub fn output_color_profile(&self) -> Option<&JxlColorProfile> {
        self.codestream_parser.output_color_profile.as_ref()
    }

    /// Specifies the preferred color profile to be used for outputting data.
    /// Same semantics as JxlDecoderSetOutputColorProfile.
    pub fn set_output_color_profile(&mut self, profile: JxlColorProfile) -> Result<()> {
        if let (JxlColorProfile::Icc(_), None) = (&profile, &self.options.cms) {
            return Err(at!(Error::ICCOutputNoCMS));
        }
        // The same restriction is checked while parsing a profile selected
        // before the header. Typed callers normally choose it after image info.
        if self.options.cms.is_none()
            && self
                .codestream_parser
                .basic_info
                .as_ref()
                .is_some_and(|info| info.uses_original_profile)
            && self
                .codestream_parser
                .embedded_color_profile
                .as_ref()
                .is_some_and(|embedded| *embedded != profile)
        {
            return Err(at!(Error::NonXybOutputNoCMS));
        }
        self.codestream_parser.output_color_profile = Some(profile);
        self.codestream_parser.output_color_profile_set_by_user = true;
        Ok(())
    }

    pub fn current_pixel_format(&self) -> Option<&JxlPixelFormat> {
        self.codestream_parser.pixel_format.as_ref()
    }

    pub fn set_pixel_format(&mut self, pixel_format: JxlPixelFormat) {
        // TODO(veluca): return an error if we are asking for both planar and
        // interleaved-in-color alpha.
        self.codestream_parser.pixel_format = Some(pixel_format);
        self.codestream_parser
            .update_default_output_color_profile(self.options.coalescing);
    }

    pub fn frame_header(&self) -> Option<JxlFrameHeader> {
        let frame_header = self.codestream_parser.frame.as_ref()?.header();
        // Composited output uses the canvas; raw output keeps its local extent.
        let size = if self.options.coalescing {
            self.codestream_parser.basic_info.as_ref()?.size
        } else {
            frame_header.size_upsampled()
        };
        Some(JxlFrameHeader {
            name: frame_header.name.clone(),
            duration: self
                .codestream_parser
                .animation
                .as_ref()
                .map(|anim| frame_header.duration(anim)),
            size,
        })
    }

    /// Returns `(total_group_passes, is_last_frame)` for the current frame,
    /// matching the unit count reported via [`Self::process_with_pulse`].
    ///
    /// Each decoded `(group, pass)` advances the caller's [`how_far::Pulse`] by
    /// `1`, so `total_group_passes = num_groups * num_passes`. Returns `None`
    /// when no frame header is currently active.
    pub fn current_frame_work_units(&self) -> Option<(u64, bool)> {
        let header = self.codestream_parser.frame.as_ref()?.header();
        let units = (header.num_groups() as u64).saturating_mul(header.passes.num_passes as u64);
        Some((units, header.is_last))
    }

    /// Source layer facts for the current regular/presentation frame.
    /// Internal LF and reference-only frames return `None`.
    pub fn frame_layer_info(&self) -> Result<Option<crate::api::JxlLayerInfo>> {
        let Some(frame) = self.codestream_parser.frame.as_ref() else {
            return Ok(None);
        };
        let header = frame.header();
        if matches!(
            header.frame_type,
            crate::headers::frame_header::FrameType::LFFrame
                | crate::headers::frame_header::FrameType::ReferenceOnly
        ) {
            return Ok(None);
        }
        let mut blends = Vec::new();
        blends
            .try_reserve_exact(header.ec_blending_info.len())
            .map_err(|error| at!(Error::from(error)))?;
        blends.extend(
            header
                .ec_blending_info
                .iter()
                .map(crate::api::JxlLayerBlend::from_header),
        );
        Ok(Some(crate::api::JxlLayerInfo {
            origin: (header.x0, header.y0),
            size: header.size_upsampled(),
            color_blend: crate::api::JxlLayerBlend::from_header(&header.blending_info),
            extra_channel_blends: blends,
            saved_reference: header.can_be_referenced.then_some(header.save_as_reference),
            saved_before_color_transform: header.can_be_referenced && header.save_before_ct,
            duration_ticks: header.duration,
            is_last: header.is_last,
        }))
    }

    /// Current frame's source timecode, when the stream declares timecodes.
    /// `None` before a frame header or when this frame has no timecode field.
    pub fn frame_timecode(&self) -> Option<u32> {
        self.codestream_parser
            .frame
            .as_ref()?
            .header()
            .timecode(self.codestream_parser.animation.as_ref())
    }

    /// Number of passes we have full data for.
    /// Returns the minimum number of passes completed across all groups.
    pub fn num_completed_passes(&self) -> Option<usize> {
        Some(self.codestream_parser.num_completed_passes())
    }

    /// Fully resets the decoder to its initial state.
    ///
    /// This clears all state including pixel_format. For animation loop playback,
    /// consider using [`rewind`](Self::rewind) instead which preserves pixel_format.
    ///
    /// After calling this, the caller should provide input from the beginning of the file.
    pub fn reset(&mut self) {
        self.box_parser = BoxParser::new();
        let tracker = crate::util::MemoryTracker::from_limit(self.options.limits.max_memory_bytes);
        self.codestream_parser = CodestreamParser::new(tracker);
        self.stopped = None;
    }

    /// Visible frames discovered so far (see
    /// [`JxlDecoder::scanned_frames`](crate::api::JxlDecoder::scanned_frames)).
    pub fn scanned_frames(&self) -> &[VisibleFrameInfo] {
        &self.codestream_parser.scanned_frames
    }

    /// Repositions the decoder at `target` (see
    /// [`JxlDecoder::start_new_frame`](crate::api::JxlDecoder::start_new_frame)).
    /// After this call, feed raw file bytes starting at
    /// `target.decode_start_file_offset`.
    ///
    /// Errors with [`Error::SeekBeforeImageInfo`] if the image header has
    /// not been parsed yet (or the decoder was `reset`/`rewind`-ed since).
    pub fn start_new_frame(&mut self, target: VisibleFrameSeekTarget) -> Result<()> {
        if let Some(reason) = self.stopped {
            return Err(at!(Error::from(reason)));
        }
        if !self.options.coalescing {
            return Err(at!(Error::UncoalescedOutputRequirement(
                "sequential layer decoding; visible-frame seeks select presentations"
            )));
        }
        self.codestream_parser
            .start_new_frame(&self.options, &target)?;
        self.box_parser.reset_for_codestream_seek(
            target.point.file_offset,
            target.point.remaining_in_box,
            target.point.box_type,
        );
        Ok(())
    }

    /// Rewinds for animation loop replay, keeping pixel_format setting.
    ///
    /// This resets the decoder but preserves the pixel_format configuration,
    /// so the caller doesn't need to re-set it after rewinding.
    ///
    /// After calling this, the caller should provide input from the beginning of the file.
    /// Headers will be re-parsed, then frames can be decoded again.
    ///
    /// Returns `true` if pixel_format was preserved, `false` if none was set.
    pub fn rewind(&mut self) -> bool {
        self.box_parser = BoxParser::new();
        self.stopped = None;
        self.codestream_parser.rewind().is_some()
    }

    // Used only after a complete visible frame, when the caller needs metadata
    // at the end of the remaining codestream and will not resume pixel rendering.
    #[cfg(feature = "zencodec")]
    pub(crate) fn scan_trailer(
        &mut self,
        input: &mut impl super::JxlBitstreamInput,
        pulse: &dyn how_far::Pulse,
    ) -> Result<Option<usize>> {
        self.options.scan_frames_only = true;
        loop {
            let draining = !self.has_more_frames();
            match self.process_with_pulse(input, None, pulse)? {
                super::ProcessingResult::Complete { .. } if draining => return Ok(None),
                super::ProcessingResult::Complete { .. } => {}
                super::ProcessingResult::NeedsMoreInput { size_hint, .. } => {
                    return Ok(Some(size_hint));
                }
            }
        }
    }

    #[cfg(feature = "inventory")]
    pub(crate) fn box_audit(&self) -> BoxAudit {
        self.box_parser.audit
    }

    pub fn has_more_frames(&self) -> bool {
        self.codestream_parser.has_more_frames
    }

    /// Returns the total length of the JPEG XL file, once decoding is
    /// finished. This is needed because the decoder might over-consume bytes
    /// from the provided input stream in some cases.
    pub fn file_length(&self) -> Option<u64> {
        self.codestream_parser.file_length
    }

    pub fn codestream_length(&self) -> Option<u64> {
        self.codestream_parser.codestream_length
    }

    /// Returns the reconstructed JPEG bytes if the file contained a JBRD box.
    ///
    /// The reconstruction `JpegData` is built when the frame decodes, but the
    /// EXIF/XMP APPn payloads (lifted into container boxes that follow the
    /// codestream) and the final byte serialization are produced here, once the
    /// whole container has been parsed.
    #[cfg(feature = "jpeg")]
    pub fn take_jpeg_reconstruction(&mut self) -> Option<Vec<u8>> {
        if let Some(error) = self.codestream_parser.jpeg_recon_error.take() {
            self.jpeg_reconstruction_error = Some(error);
            return None;
        }
        let mut jpeg = self.codestream_parser.jpeg_recon.take()?;
        // The original ICC profile (if any) was lifted into the codestream color
        // encoding; recover it to re-chunk the ICC_PROFILE APP2 markers.
        let icc = match self.codestream_parser.embedded_color_profile.as_ref() {
            Some(JxlColorProfile::Icc(bytes)) => Some(bytes.clone()),
            _ => None,
        };
        let filled = crate::jpeg::fill_metadata(
            &mut jpeg,
            self.box_parser.exif.clone(),
            self.box_parser.xmp.clone(),
            icc.as_deref(),
        );
        match filled.and_then(|()| crate::jpeg::write_jpeg(&jpeg)) {
            Ok(bytes) => Some(bytes),
            Err(e) => {
                // A jbrd box was present but its serialization failed —
                // distinguish this from "no reconstruction data" instead of
                // silently conflating the two (sweep issue #56). Callers can
                // inspect `jpeg_reconstruction_error()`.
                self.jpeg_reconstruction_error = Some(e);
                None
            }
        }
    }

    /// Like [`Self::take_jpeg_reconstruction`], but a jbrd box whose JPEG could not
    /// be written is an error instead of `None`, so a caller can tell "not a
    /// transcode" from "a transcode that cannot be rebuilt" (#59).
    #[cfg(feature = "jpeg")]
    pub(crate) fn take_jpeg_reconstruction_checked(
        &mut self,
    ) -> crate::error::Result<Option<Vec<u8>>> {
        match self.take_jpeg_reconstruction() {
            Some(bytes) => Ok(Some(bytes)),
            None => match self.jpeg_reconstruction_error.take() {
                Some(e) => Err(at!(e)),
                None => Ok(None),
            },
        }
    }

    /// Test hook: the parsed reconstruction data, before it is written.
    #[cfg(all(test, feature = "jpeg"))]
    pub(crate) fn jpeg_recon_mut(&mut self) -> Option<&mut crate::jpeg::data::JpegData> {
        self.codestream_parser.jpeg_recon.as_mut()
    }

    /// The error from the last failed JPEG-reconstruction serialization, if
    /// any. `take_jpeg_reconstruction` returning `None` with this set means
    /// the file DID carry reconstruction data but it was invalid — callers
    /// falling back to pixel decode may want to surface that.
    #[cfg(feature = "jpeg")]
    pub fn jpeg_reconstruction_error(&self) -> Option<&crate::error::Error> {
        self.jpeg_reconstruction_error.as_ref()
    }

    /// Returns the parsed frame index box, if the file contained one.
    pub fn frame_index(&self) -> Option<&FrameIndexBox> {
        self.box_parser.frame_index.as_ref()
    }

    /// Returns a reference to the parsed gain map bundle, if the file contained one.
    pub fn gain_map(&self) -> Option<&GainMapBundle> {
        self.box_parser.gain_map.as_ref()
    }

    /// Takes the parsed gain map bundle, if the file contained one.
    /// After calling this, `gain_map()` will return `None`.
    pub fn take_gain_map(&mut self) -> Option<GainMapBundle> {
        self.box_parser.gain_map.take()
    }

    /// Returns the raw EXIF data from the `Exif` container box, if present.
    ///
    /// The 4-byte TIFF header offset prefix has been stripped; this returns
    /// the raw EXIF/TIFF bytes starting with the byte-order marker (`II` or `MM`).
    /// Returns `None` for bare codestreams or files without an `Exif` box.
    pub fn exif(&self) -> Option<&[u8]> {
        self.box_parser.exif.as_deref()
    }

    /// Takes the EXIF data, leaving `None` in its place.
    pub fn take_exif(&mut self) -> Option<Vec<u8>> {
        self.box_parser.exif.take()
    }

    /// Returns the raw XMP data from the `xml ` container box, if present.
    ///
    /// Returns `None` for bare codestreams or files without an `xml ` box.
    pub fn xmp(&self) -> Option<&[u8]> {
        self.box_parser.xmp.as_deref()
    }

    /// Takes the XMP data, leaving `None` in its place.
    pub fn take_xmp(&mut self) -> Option<Vec<u8>> {
        self.box_parser.xmp.take()
    }

    /// Returns the raw payload of the first recognized `hCdR` HDR content-description
    /// container box (4, 24, or 28 bytes per ST 2086 / CTA-861), if present.
    ///
    /// Returns `None` for bare codestreams, files without a recognized `hCdR`
    /// box, or boxes whose payload length is not 4, 24, or 28 bytes.
    pub fn hcdr(&self) -> Option<&[u8]> {
        self.box_parser.hcdr.as_deref()
    }

    /// Takes the raw `hCdR` box payload, leaving `None` in its place.
    pub fn take_hcdr(&mut self) -> Option<Vec<u8>> {
        self.box_parser.hcdr.take()
    }

    /// Returns `true` if the parsed signature identified an ISOBMFF JPEG XL
    /// container rather than a bare codestream.
    pub fn is_container(&self) -> bool {
        self.box_parser.is_container
    }

    #[cfg(test)]
    pub(crate) fn set_use_simple_pipeline(&mut self, u: bool) {
        self.codestream_parser.set_use_simple_pipeline(u);
    }

    #[cfg(test)]
    pub(crate) fn capture_raw_layers(&mut self) {
        self.codestream_parser
            .decoder_state
            .as_mut()
            .unwrap()
            .capture_raw_layers = true;
    }
}

#[cfg(test)]
mod profile_admission_tests;
