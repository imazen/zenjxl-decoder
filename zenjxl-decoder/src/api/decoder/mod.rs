// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use super::{
    JxlBasicInfo, JxlBitstreamInput, JxlColorProfile, JxlDecoderInner, JxlDecoderOptions,
    JxlOutputBuffer, JxlPixelFormat, ProcessingResult, inner::SeekPoint,
};
#[cfg(test)]
use crate::frame::Frame;
use crate::{
    api::{JxlFrameHeader, VardctQuantizer},
    container::{frame_index::FrameIndexBox, gain_map::GainMapBundle},
    error::Result,
};
#[cfg(not(feature = "std"))]
use alloc::{boxed::Box, string::String, vec::Vec};
use core::marker::PhantomData;
use states::*;
#[cfg(test)]
use whereat::at;

pub mod states {
    pub trait JxlState {}
    pub struct Initialized;
    pub struct WithImageInfo;
    pub struct WithFrameInfo;
    impl JxlState for Initialized {}
    impl JxlState for WithImageInfo {}
    impl JxlState for WithFrameInfo {}
}

// Q: do we plan to add support for box decoding?
// If we do, one way is to take a callback &[u8; 4] -> Box<dyn Write>.

/// High level API using the typestate pattern to forbid invalid usage.
pub struct JxlDecoder<State: JxlState> {
    inner: Box<JxlDecoderInner>,
    _state: PhantomData<State>,
}

#[cfg(test)]
pub type FrameCallback = dyn FnMut(&Frame, usize) -> Result<()>;

/// One visible frame discovered while decoding or scanning an image
/// (upstream jxl-rs #678 design).
///
/// Collected by every decoder as frame headers are parsed — sequential
/// decoding, `skip_frame`, or a header-only scan with
/// [`JxlDecoderOptions::scan_frames_only`] — and read back through
/// [`JxlDecoder::scanned_frames`].
#[derive(Debug, Clone, PartialEq)]
pub struct VisibleFrameInfo {
    /// Zero-based index among visible frames.
    pub index: usize,
    /// Duration in milliseconds (0 for still images or a frame with zero
    /// ticks).
    pub duration_ms: f64,
    /// Duration in animation ticks, as coded in the frame header.
    pub duration_ticks: u32,
    /// Byte offset of this frame's header in the input file. `None` when the
    /// container's `jxlp` boxes were out of order (the decoder reorders them
    /// internally, so consumed bytes are not file positions).
    pub file_offset: Option<u64>,
    /// Whether this is the last frame of the codestream.
    pub is_last: bool,
    /// Whether this frame can be displayed after a seek without skipping any
    /// visible frame first (equivalent to `visible_frames_to_skip == 0` of
    /// its seek target). Decoding may still start earlier, at an invisible
    /// reference/LF frame it depends on.
    pub is_keyframe: bool,
    /// Where to restart decoding to display this frame, for
    /// [`JxlDecoder::start_new_frame`]. `None` if the file cannot be seeked
    /// (out-of-order `jxlp` boxes), or if the frame depends on a frame that
    /// was recorded before a `rewind` — rescan from the start in that case.
    pub seek_target: Option<VisibleFrameSeekTarget>,
    /// Frame name from the header (may be empty).
    pub name: String,
}

/// Where to restart decoding to display a visible frame; obtained from
/// [`VisibleFrameInfo::seek_target`] and consumed by
/// [`JxlDecoder::start_new_frame`].
///
/// The decode start restores all live blending sources, patch dictionaries
/// and LF frames so playback can continue after the target, including slots
/// that the target itself does not read. Everything in between is decoded
/// internally without output. The container box state at the decode start
/// travels inside the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibleFrameSeekTarget {
    /// File byte offset to feed input from after `start_new_frame`.
    pub decode_start_file_offset: u64,
    /// Visible frames between the decode start and the requested frame. The
    /// decoder passes over them by itself after `start_new_frame`; the count
    /// is exposed so callers can estimate the cost of the seek.
    pub visible_frames_to_skip: usize,
    pub(crate) point: SeekPoint,
    pub(crate) reference_slots: [Option<u64>; crate::frame::DecoderState::MAX_STORED_FRAMES],
    pub(crate) lf_slots: [Option<u64>; crate::frame::DecoderState::NUM_LF_FRAMES],
}

impl<S: JxlState> JxlDecoder<S> {
    /// `true` when the container's last codestream box has been read in full
    /// while the image is still incomplete: further input cannot help. Only
    /// observable with
    /// [`JxlDecoderOptions::recover_partial_image`](crate::api::JxlDecoderOptions::recover_partial_image);
    /// otherwise `process` fails with
    /// [`Error::UnexpectedCodestreamBoxEnd`](crate::error::Error::UnexpectedCodestreamBoxEnd).
    pub fn codestream_ended(&self) -> bool {
        self.inner.codestream_ended()
    }

    /// The tracker that charges this decode's `max_memory_bytes` budget; see
    /// `JxlDecoderInner::memory_tracker`.
    pub(crate) fn memory_tracker(&self) -> crate::util::MemoryTracker {
        self.inner.memory_tracker()
    }

    fn wrap_inner(inner: Box<JxlDecoderInner>) -> Self {
        Self {
            inner,
            _state: PhantomData,
        }
    }

    /// Sets a callback that processes all frames by calling `callback(frame, frame_index)`.
    #[cfg(test)]
    pub fn set_frame_callback(&mut self, callback: Box<FrameCallback>) {
        self.inner.set_frame_callback(callback);
    }

    #[cfg(test)]
    pub fn decoded_frames(&self) -> usize {
        self.inner.decoded_frames()
    }

    /// Returns the reconstructed JPEG bytes if the file contained a JBRD box.
    /// Call after decoding a frame. Returns `None` if no JBRD box was present
    /// or the `jpeg` feature is not enabled.
    #[cfg(feature = "jpeg")]
    pub fn take_jpeg_reconstruction(&mut self) -> Option<Vec<u8>> {
        self.inner.take_jpeg_reconstruction()
    }

    /// [`Self::take_jpeg_reconstruction`], with a failed rebuild as an error (#59).
    #[cfg(feature = "jpeg")]
    pub(crate) fn take_jpeg_reconstruction_checked(
        &mut self,
    ) -> crate::error::Result<Option<Vec<u8>>> {
        self.inner.take_jpeg_reconstruction_checked()
    }

    #[cfg(all(test, feature = "jpeg"))]
    pub(crate) fn jpeg_recon_mut(&mut self) -> Option<&mut crate::jpeg::data::JpegData> {
        self.inner.jpeg_recon_mut()
    }

    /// Returns the parsed frame index box, if the file contained one.
    ///
    /// The frame index box (`jxli`) is an optional part of the JXL container
    /// format that provides a seek table for animated files, listing keyframe
    /// byte offsets, timestamps, and frame counts.
    pub fn frame_index(&self) -> Option<&FrameIndexBox> {
        self.inner.frame_index()
    }

    /// Visible frames discovered so far, sorted by index.
    ///
    /// Every frame header the decoder parses — while decoding, skipping, or
    /// scanning with [`JxlDecoderOptions::scan_frames_only`] — adds an entry
    /// with its timing and a [`VisibleFrameSeekTarget`] for
    /// [`start_new_frame`](JxlDecoder::start_new_frame). The list is
    /// contiguous for a sequential pass and may have gaps after a seek that
    /// jumped over frames never parsed. To build a complete seek table, scan
    /// the whole file once (`process` + `skip_frame` until
    /// `has_more_frames()` is false) with `scan_frames_only` set.
    pub fn scanned_frames(&self) -> &[VisibleFrameInfo] {
        self.inner.scanned_frames()
    }

    /// Returns the first regular VarDCT frame's quantizer (`global_scale`,
    /// `quant_lf`), if this is a lossy VarDCT image and that frame's `LfGlobal`
    /// section has been decoded.
    ///
    /// VarDCT quality is governed by `global_scale`. Returns `None` for Modular
    /// (lossless) images, or before the first regular frame has been reached —
    /// e.g. immediately after image info. To recover it from a header probe,
    /// advance one frame via `skip_frame`.
    pub fn vardct_quantizer(&self) -> Option<VardctQuantizer> {
        self.inner.vardct_quantizer()
    }

    /// Returns a reference to the parsed gain map bundle, if the file contained
    /// a `jhgm` box (ISO 21496-1 HDR gain map).
    ///
    /// The gain map codestream is a bare JXL codestream that can be decoded
    /// with the same decoder. The ISO 21496-1 metadata blob is stored as raw
    /// bytes for the caller to parse.
    ///
    /// Note: the `jhgm` box may appear after the codestream in the container.
    /// To capture trailing boxes, call `process` once more after the last
    /// frame has been decoded — it drains the remaining container boxes.
    pub fn gain_map(&self) -> Option<&GainMapBundle> {
        self.inner.gain_map()
    }

    /// Takes the parsed gain map bundle, if the file contained a `jhgm` box.
    /// After calling this, `gain_map()` will return `None`.
    pub fn take_gain_map(&mut self) -> Option<GainMapBundle> {
        self.inner.take_gain_map()
    }

    /// Returns the raw EXIF data from the `Exif` container box, if present.
    ///
    /// The 4-byte TIFF header offset prefix is stripped; this returns the raw
    /// EXIF/TIFF bytes starting with the byte-order marker (`II` or `MM`).
    /// Returns `None` for bare codestreams or files without an `Exif` box.
    ///
    /// Note: the `Exif` box may appear after the codestream in the container.
    /// To capture trailing boxes, call `process` once more after the last
    /// frame has been decoded — it drains the remaining container boxes.
    pub fn exif(&self) -> Option<&[u8]> {
        self.inner.exif()
    }

    /// Takes the EXIF data, leaving `None` in its place.
    pub fn take_exif(&mut self) -> Option<Vec<u8>> {
        self.inner.take_exif()
    }

    /// Returns the raw XMP data from the `xml ` container box, if present.
    ///
    /// Returns `None` for bare codestreams or files without an `xml ` box.
    ///
    /// Note: the `xml ` box may appear after the codestream in the container.
    /// To capture trailing boxes, call `process` once more after the last
    /// frame has been decoded — it drains the remaining container boxes.
    pub fn xmp(&self) -> Option<&[u8]> {
        self.inner.xmp()
    }

    /// Takes the XMP data, leaving `None` in its place.
    pub fn take_xmp(&mut self) -> Option<Vec<u8>> {
        self.inner.take_xmp()
    }

    /// Returns the raw payload of the first recognized `hCdR` HDR content-description
    /// container box (4, 24, or 28 bytes per ST 2086 / CTA-861), if present.
    ///
    /// Note: the `hCdR` box may appear after the codestream in the container.
    /// To capture trailing boxes, call `process` once more after the last
    /// frame has been decoded — it drains the remaining container boxes.
    pub fn hcdr(&self) -> Option<&[u8]> {
        self.inner.hcdr()
    }

    /// Takes the raw `hCdR` box payload, leaving `None` in its place.
    pub fn take_hcdr(&mut self) -> Option<Vec<u8>> {
        self.inner.take_hcdr()
    }

    /// Returns `true` if the parsed signature identified an ISOBMFF JPEG XL
    /// container rather than a bare codestream.
    pub fn is_container(&self) -> bool {
        self.inner.is_container()
    }

    /// Rewinds a decoder to the start of the file, allowing past frames to be displayed again.
    pub fn rewind(mut self) -> JxlDecoder<Initialized> {
        self.inner.rewind();
        JxlDecoder::wrap_inner(self.inner)
    }

    fn map_inner_processing_result<SuccessState: JxlState>(
        self,
        inner_result: ProcessingResult<(), ()>,
    ) -> ProcessingResult<JxlDecoder<SuccessState>, Self> {
        match inner_result {
            ProcessingResult::Complete { .. } => ProcessingResult::Complete {
                result: JxlDecoder::wrap_inner(self.inner),
            },
            ProcessingResult::NeedsMoreInput { size_hint, .. } => {
                ProcessingResult::NeedsMoreInput {
                    size_hint,
                    fallback: self,
                }
            }
        }
    }
}

impl JxlDecoder<Initialized> {
    pub fn new(options: JxlDecoderOptions) -> Self {
        Self::wrap_inner(Box::new(JxlDecoderInner::new(options)))
    }

    pub fn process(
        mut self,
        input: &mut impl JxlBitstreamInput,
    ) -> Result<ProcessingResult<JxlDecoder<WithImageInfo>, Self>> {
        let inner_result = self.inner.process(input, None)?;
        Ok(self.map_inner_processing_result(inner_result))
    }

    /// Like [`Self::process`], while also polling a borrowed per-call
    /// [`enough::Stop`] token alongside [`JxlDecoderOptions::stop`].
    pub fn process_with_stop(
        mut self,
        input: &mut impl JxlBitstreamInput,
        stop: &dyn enough::Stop,
    ) -> Result<ProcessingResult<JxlDecoder<WithImageInfo>, Self>> {
        let inner_result = self.inner.process_with_stop(input, None, stop)?;
        Ok(self.map_inner_processing_result(inner_result))
    }

    /// Like [`Self::process_with_stop`], accepting a borrowed [`how_far::Pulse`].
    pub fn process_with_pulse(
        mut self,
        input: &mut impl JxlBitstreamInput,
        pulse: &dyn how_far::Pulse,
    ) -> Result<ProcessingResult<JxlDecoder<WithImageInfo>, Self>> {
        let inner_result = self.inner.process_with_pulse(input, None, pulse)?;
        Ok(self.map_inner_processing_result(inner_result))
    }
}

impl JxlDecoder<WithImageInfo> {
    /// Obtains the image's basic information.
    pub fn basic_info(&self) -> &JxlBasicInfo {
        self.inner.basic_info().unwrap()
    }

    /// Inspect source precision and spot/CFA parameters without decoding pixels.
    ///
    /// `index` addresses [`JxlBasicInfo::extra_channels`]; `None` means the index
    /// is out of range. The returned snapshot is independent of the decoder and
    /// of the selected output format. No additional channel buffer is allocated.
    pub fn extra_channel_details(&self, index: usize) -> Option<super::JxlExtraChannelDetails> {
        self.inner.extra_channel_details(index)
    }

    /// Retrieves the file's color profile.
    pub fn embedded_color_profile(&self) -> &JxlColorProfile {
        self.inner.embedded_color_profile().unwrap()
    }

    /// Retrieves the current output color profile.
    pub fn output_color_profile(&self) -> &JxlColorProfile {
        self.inner.output_color_profile().unwrap()
    }

    /// Specifies the preferred color profile to be used for outputting data.
    /// Same semantics as JxlDecoderSetOutputColorProfile.
    pub fn set_output_color_profile(&mut self, profile: JxlColorProfile) -> Result<()> {
        self.inner.set_output_color_profile(profile)
    }

    /// Retrieves the current pixel format for output buffers.
    pub fn current_pixel_format(&self) -> &JxlPixelFormat {
        self.inner.current_pixel_format().unwrap()
    }

    /// Specifies pixel format for output buffers.
    ///
    /// Setting this may also change output color profile in some cases, if the profile was not set
    /// manually before.
    ///
    /// The format may be changed between frames, including after `process` has
    /// already decoded reference frames internally: each frame's render pipeline
    /// is built for the format current when that frame's header is decoded, and
    /// the output matches a decode that used that format throughout
    /// (`pixel_format_can_change_between_frames` checks this byte for byte).
    ///
    /// Upstream jxl-rs (d7ecec1) instead makes this return `Result` and rejects
    /// changes after the first frame header, because its pipelines could panic
    /// in that case. This crate does not have that failure, so the signature
    /// stays infallible for now; adopting upstream's signature is listed under
    /// queued breaking changes in the changelog.
    pub fn set_pixel_format(&mut self, pixel_format: JxlPixelFormat) {
        self.inner.set_pixel_format(pixel_format);
    }

    /// Advances the decoder to the next frame header, or — once
    /// [`has_more_frames`](Self::has_more_frames) is `false` — drains any
    /// trailing container boxes (`Exif`, `xml `, `brob`, `jhgm`, `jxli`).
    ///
    /// When draining trailing boxes over a chunked [`JxlBitstreamInput`] that
    /// reports [`is_eof`](JxlBitstreamInput::is_eof)` == false` while more
    /// bytes can still arrive, `process` returns
    /// [`ProcessingResult::NeedsMoreInput`] carrying this `WithImageInfo`
    /// decoder so the caller can feed subsequent chunks until EOF (at which
    /// point `process` returns [`ProcessingResult::Complete`]). Bare
    /// codestreams and size-0 `jxlc` boxes complete immediately without waiting
    /// for EOF.
    pub fn process(
        mut self,
        input: &mut impl JxlBitstreamInput,
    ) -> Result<ProcessingResult<JxlDecoder<WithFrameInfo>, Self>> {
        let inner_result = self.inner.process(input, None)?;
        Ok(self.map_inner_processing_result(inner_result))
    }

    /// Like [`Self::process`], while also polling a borrowed per-call
    /// [`enough::Stop`] token alongside [`JxlDecoderOptions::stop`].
    pub fn process_with_stop(
        mut self,
        input: &mut impl JxlBitstreamInput,
        stop: &dyn enough::Stop,
    ) -> Result<ProcessingResult<JxlDecoder<WithFrameInfo>, Self>> {
        let inner_result = self.inner.process_with_stop(input, None, stop)?;
        Ok(self.map_inner_processing_result(inner_result))
    }

    /// Like [`Self::process_with_stop`], accepting a borrowed [`how_far::Pulse`].
    pub fn process_with_pulse(
        mut self,
        input: &mut impl JxlBitstreamInput,
        pulse: &dyn how_far::Pulse,
    ) -> Result<ProcessingResult<JxlDecoder<WithFrameInfo>, Self>> {
        let inner_result = self.inner.process_with_pulse(input, None, pulse)?;
        Ok(self.map_inner_processing_result(inner_result))
    }

    /// Draws all the pixels we have data for. This is useful for i.e. previewing LF frames.
    ///
    /// Returns `true` if any new pixels were written to `buffers` since the
    /// previous call to `flush_pixels`; `false` if nothing new was rendered.
    ///
    /// If this returns an `Err`, the decoder is left in an unspecified state and
    /// must be dropped (or rewound via [`Self::rewind`]) before further use.
    ///
    /// Note: see `process` for alignment requirements for the buffer data.
    pub fn flush_pixels(&mut self, buffers: &mut [JxlOutputBuffer<'_>]) -> Result<bool> {
        self.inner.flush_pixels(buffers)
    }

    /// Like [`Self::flush_pixels`], while also polling a borrowed per-call
    /// [`enough::Stop`] token alongside [`JxlDecoderOptions::stop`].
    pub fn flush_pixels_with_stop(
        &mut self,
        buffers: &mut [JxlOutputBuffer<'_>],
        stop: &dyn enough::Stop,
    ) -> Result<bool> {
        self.inner.flush_pixels_with_stop(buffers, stop)
    }

    pub fn has_more_frames(&self) -> bool {
        self.inner.has_more_frames()
    }

    /// Returns the total length of the JPEG XL file, once decoding is
    /// finished; `None` while decoding is still in progress. This is needed
    /// because the decoder might over-consume bytes from the provided input
    /// stream in some cases: once the image completes, bytes the caller fed
    /// past the reported length were not part of the file.
    pub fn file_length(&self) -> Option<u64> {
        self.inner.file_length()
    }

    /// Returns how many codestream bytes the image used, once decoding is
    /// finished; `None` while decoding is still in progress. In a container
    /// these are the bytes of the `jxlc` / `jxlp` payloads concatenated (the
    /// `jxlp` index words excluded), so the count is independent of box
    /// headers and of boxes the decoder entered after the last frame. For a
    /// bare codestream it equals the offset just past the codestream.
    ///
    /// After [`start_new_frame`](JxlDecoder::start_new_frame) the count
    /// restarts at the seek point: it is the codestream bytes from the seek
    /// target to the end, like `file_length()` counts from the bytes fed
    /// after the seek.
    pub fn codestream_length(&self) -> Option<u64> {
        self.inner.codestream_length()
    }

    /// Repositions the decoder to decode the visible frame described by
    /// `seek_target` (random access into an animation).
    ///
    /// Frame-level state is dropped and the decoder is rebuilt at the target's
    /// decode start — the earliest frame the target depends on through
    /// blending sources, patch dictionaries and LF frames — with the frame
    /// counters a sequential decode would have had there, so the result is
    /// pixel-identical to decoding from the start. Image-level state (basic
    /// info, color profiles, pixel format) is kept; reference frames are not,
    /// every slot the target reads is re-filled while decoding forward.
    ///
    /// After this call feed raw file bytes starting at
    /// `seek_target.decode_start_file_offset`: the next `process` passes
    /// over the `seek_target.visible_frames_to_skip` visible frames before
    /// the target internally and returns with the requested frame's header
    /// (upstream jxl-rs #702 semantics). Continuing sequentially after that
    /// reproduces a from-start decode as long as every later frame's
    /// `decode_start_file_offset` is at or after this seek's — otherwise seek
    /// again with that frame's own target.
    ///
    /// `file_length()` is `None` after a seek until the last frame is decoded
    /// again from the seek point.
    ///
    /// ```rust,ignore
    /// // 1. Build the seek table (header-only pass).
    /// let opts = JxlDecoderOptions::default().with_scan_frames_only(true);
    /// // ...process + skip_frame until !has_more_frames(), then:
    /// let frames = decoder.scanned_frames().to_vec();
    ///
    /// // 2. Seek to visible frame n with a normal decoder that has parsed image info.
    /// let target = frames[n].seek_target.expect("seekable");
    /// decoder.try_start_new_frame(target)?;
    /// let mut input = &file[target.decode_start_file_offset as usize..];
    /// // 3. process() -> WithFrameInfo for frame n; process(buffers) decodes it.
    /// ```
    ///
    /// # Panics
    /// Panics if the seek is unsupported, including uncoalesced output. Prefer
    /// [`Self::try_start_new_frame`] to receive the native error.
    pub fn start_new_frame(&mut self, seek_target: VisibleFrameSeekTarget) {
        self.try_start_new_frame(seek_target)
            .expect("visible-frame seek must be supported");
    }

    /// Fallible form of [`Self::start_new_frame`]. A raw-layer decoder refuses
    /// visible-presentation targets before changing state; sequential decoding
    /// can continue after that refusal. The existing infallible method remains
    /// for source compatibility.
    pub fn try_start_new_frame(&mut self, seek_target: VisibleFrameSeekTarget) -> Result<()> {
        self.inner.start_new_frame(seek_target)
    }

    #[cfg(test)]
    pub(crate) fn set_use_simple_pipeline(&mut self, u: bool) {
        self.inner.set_use_simple_pipeline(u);
    }
}

impl JxlDecoder<WithFrameInfo> {
    /// Skip the current frame without producing pixels.
    ///
    /// The frame's section data is read past (or, for frames later frames
    /// can reference — patch dictionaries, blending sources, LF frames —
    /// decoded internally without output). To jump straight to a frame, see
    /// [`scanned_frames`](JxlDecoder::scanned_frames) and
    /// [`start_new_frame`](JxlDecoder::start_new_frame).
    pub fn skip_frame(
        mut self,
        input: &mut impl JxlBitstreamInput,
    ) -> Result<ProcessingResult<JxlDecoder<WithImageInfo>, Self>> {
        let inner_result = self.inner.process(input, None)?;
        Ok(self.map_inner_processing_result(inner_result))
    }

    /// Like [`Self::skip_frame`], while also polling a borrowed per-call
    /// [`enough::Stop`] token alongside [`JxlDecoderOptions::stop`].
    pub fn skip_frame_with_stop(
        mut self,
        input: &mut impl JxlBitstreamInput,
        stop: &dyn enough::Stop,
    ) -> Result<ProcessingResult<JxlDecoder<WithImageInfo>, Self>> {
        let inner_result = self.inner.process_with_stop(input, None, stop)?;
        Ok(self.map_inner_processing_result(inner_result))
    }

    pub fn frame_header(&self) -> JxlFrameHeader {
        self.inner.frame_header().unwrap()
    }

    /// Returns `(total_group_passes, is_last_frame)` for this frame, matching
    /// the unit count reported via [`Self::process_with_pulse`].
    pub fn frame_work_units(&self) -> (u64, bool) {
        self.inner.current_frame_work_units().unwrap()
    }

    /// Local source extent and per-channel blend facts, independently of the
    /// requested output geometry. Reference slots are local to this decoder.
    /// The owned snapshot is fallible because it allocates its blend list.
    pub fn frame_layer_info(&self) -> Result<crate::api::JxlLayerInfo> {
        Ok(self
            .inner
            .frame_layer_info()?
            .expect("frame information is available"))
    }

    /// The selected frame's original timecode, separate from presentation time
    /// and duration. `Some(0)` is a present zero timecode; `None` means absent.
    /// The value is the encoded 32-bit timecode, without decimal reinterpretation.
    pub fn frame_timecode(&self) -> Option<u32> {
        self.inner.frame_timecode()
    }

    /// Number of passes we have full data for.
    pub fn num_completed_passes(&self) -> usize {
        self.inner.num_completed_passes().unwrap()
    }

    /// Draws all the pixels we have data for.
    ///
    /// Returns `true` if any new pixels were written to `buffers` since the
    /// previous call to `flush_pixels`; `false` if nothing new was rendered.
    ///
    /// If this returns an `Err`, the decoder is left in an unspecified state and
    /// must be dropped before further use.
    ///
    /// Note: see `process` for alignment requirements for the buffer data.
    pub fn flush_pixels(&mut self, buffers: &mut [JxlOutputBuffer<'_>]) -> Result<bool> {
        self.inner.flush_pixels(buffers)
    }

    /// Like [`Self::flush_pixels`], while also polling a borrowed per-call
    /// [`enough::Stop`] token alongside [`JxlDecoderOptions::stop`].
    pub fn flush_pixels_with_stop(
        &mut self,
        buffers: &mut [JxlOutputBuffer<'_>],
        stop: &dyn enough::Stop,
    ) -> Result<bool> {
        self.inner.flush_pixels_with_stop(buffers, stop)
    }

    /// Guarantees to populate exactly the appropriate part of the buffers.
    /// Wants one buffer for each non-ignored pixel type, i.e. color channels and each extra channel.
    ///
    /// Note: the data in `buffers` should have alignment requirements that are compatible with the
    /// requested pixel format. This means that, if we are asking for 2-byte or 4-byte output (i.e.
    /// u16/f16 and f32 respectively), each row in the provided buffers must be aligned to 2 or 4
    /// bytes respectively. If that is not the case, the library may panic.
    pub fn process<In: JxlBitstreamInput>(
        mut self,
        input: &mut In,
        buffers: &mut [JxlOutputBuffer<'_>],
    ) -> Result<ProcessingResult<JxlDecoder<WithImageInfo>, Self>> {
        let inner_result = self.inner.process(input, Some(buffers))?;
        Ok(self.map_inner_processing_result(inner_result))
    }

    /// Like [`Self::process`], while also polling a borrowed per-call
    /// [`enough::Stop`] token alongside [`JxlDecoderOptions::stop`].
    pub fn process_with_stop<In: JxlBitstreamInput>(
        mut self,
        input: &mut In,
        buffers: &mut [JxlOutputBuffer<'_>],
        stop: &dyn enough::Stop,
    ) -> Result<ProcessingResult<JxlDecoder<WithImageInfo>, Self>> {
        let inner_result = self.inner.process_with_stop(input, Some(buffers), stop)?;
        Ok(self.map_inner_processing_result(inner_result))
    }

    /// Like [`Self::process_with_stop`], while also reporting real completed
    /// `(group, pass)` decode work to `pulse` when `pulse.may_report()` is
    /// `true`.
    ///
    /// Each decoded HF `(group, pass)` advances `pulse` by `1`, matching
    /// [`Self::frame_work_units`]. The caller retains ownership of `pulse`.
    pub fn process_with_pulse<In: JxlBitstreamInput>(
        mut self,
        input: &mut In,
        buffers: &mut [JxlOutputBuffer<'_>],
        pulse: &dyn how_far::Pulse,
    ) -> Result<ProcessingResult<JxlDecoder<WithImageInfo>, Self>> {
        let inner_result = self.inner.process_with_pulse(input, Some(buffers), pulse)?;
        Ok(self.map_inner_processing_result(inner_result))
    }
}

#[cfg(test)]
pub(crate) mod tests;
