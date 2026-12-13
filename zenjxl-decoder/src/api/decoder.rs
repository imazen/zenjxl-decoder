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
use states::*;
use std::marker::PhantomData;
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
pub(crate) mod tests {
    use super::*;
    use crate::api::{JxlColorType, JxlDataFormat, JxlDecoderOptions};
    use crate::error::Error;
    use crate::image::{Image, Rect};
    use std::path::Path;

    #[test]
    fn decode_small_chunks() {
        arbtest::arbtest(|u| {
            decode(
                &std::fs::read(crate::util::test::fixture_path("green_queen_vardct_e3.jxl"))
                    .unwrap(),
                u.arbitrary::<u8>().unwrap() as usize + 1,
                false,
                false,
                None,
            )
            .unwrap();
            Ok(())
        });
    }

    /// Fully decode a (color-only) fixture and return the live decoder so the
    /// public `vardct_quantizer()` accessor can be exercised post-decode.
    fn quant_of(name: &str) -> Option<VardctQuantizer> {
        let data = crate::util::test::fixture_bytes(name);
        let mut input: &[u8] = &data;
        let mut options = JxlDecoderOptions::default();
        options.limits.max_memory_bytes = None;
        let decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut dwi = match decoder.process(&mut input).unwrap() {
            ProcessingResult::Complete { result } => result,
            ProcessingResult::NeedsMoreInput { .. } => panic!("need more input for header"),
        };
        let (w, h) = dwi.basic_info().size;
        let cpf = dwi.current_pixel_format().clone();
        assert!(
            cpf.extra_channel_format.iter().all(|e| e.is_none()),
            "fixture must be color-only for this test"
        );
        let fmt = JxlPixelFormat {
            color_type: cpf.color_type,
            color_data_format: Some(JxlDataFormat::f32()),
            extra_channel_format: cpf.extra_channel_format.iter().map(|_| None).collect(),
        };
        dwi.set_pixel_format(fmt.clone());
        let n = fmt.color_type.samples_per_pixel();
        loop {
            let mut img = Image::new_with_value((w * n, h), 0.0f32).unwrap();
            let mut bufs = vec![JxlOutputBuffer::from_image_rect_mut(
                img.get_rect_mut(Rect {
                    origin: (0, 0),
                    size: img.size(),
                })
                .into_raw(),
            )];
            // WithImageInfo -> WithFrameInfo parses the next frame's header/TOC
            // (no pixel buffers needed); the subsequent WithFrameInfo step
            // decodes the frame body and is where the quantizer gets stashed.
            let dfi = match dwi.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => result,
                ProcessingResult::NeedsMoreInput { .. } => panic!("need more input (frame info)"),
            };
            dwi = match dfi.process(&mut input, &mut bufs).unwrap() {
                ProcessingResult::Complete { result } => result,
                ProcessingResult::NeedsMoreInput { .. } => panic!("need more input (frame data)"),
            };
            if !dwi.has_more_frames() {
                break;
            }
        }
        dwi.vardct_quantizer()
    }

    #[test]
    fn vardct_quantizer_lossy_exposed() {
        let q =
            quant_of("green_queen_vardct_e3.jxl").expect("VarDCT image should expose a quantizer");
        assert!(q.global_scale >= 1, "global_scale must be >= 1");
        assert!(q.quant_lf >= 1, "quant_lf must be >= 1");
        assert!(q.inv_global_scale() > 0.0);
    }

    #[test]
    fn vardct_quantizer_none_for_lossless() {
        assert!(
            quant_of("3x3_srgb_lossless.jxl").is_none(),
            "lossless/modular image must have no VarDCT quantizer"
        );
    }

    #[allow(clippy::type_complexity)]
    pub fn decode(
        input: &[u8],
        chunk_size: usize,
        use_simple_pipeline: bool,
        do_flush: bool,
        callback: Option<Box<dyn FnMut(&Frame, usize) -> Result<()>>>,
    ) -> Result<(usize, Vec<Vec<Image<f32>>>)> {
        decode_with_layer_capture(
            input,
            chunk_size,
            use_simple_pipeline,
            do_flush,
            callback,
            false,
        )
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn decode_with_layer_capture(
        mut input: &[u8],
        chunk_size: usize,
        use_simple_pipeline: bool,
        do_flush: bool,
        callback: Option<Box<dyn FnMut(&Frame, usize) -> Result<()>>>,
        capture_raw_layers: bool,
    ) -> Result<(usize, Vec<Vec<Image<f32>>>)> {
        let mut options = JxlDecoderOptions::default();
        // Correctness tests should not be constrained by memory limits.
        // OOM/limit tests verify those separately.
        options.limits.max_memory_bytes = None;
        // Conformance-level limits are exercised by dedicated tests; the
        // fixture corpus includes Level 10 content (upstream jxl-rs dd95039
        // moved its test harness to Main10 for the same reason).
        options.limits.max_codestream_level = crate::api::options::JxlCodestreamLevel::Level10;
        let mut initialized_decoder = JxlDecoder::<states::Initialized>::new(options);

        if let Some(callback) = callback {
            initialized_decoder.set_frame_callback(callback);
        }

        let mut chunk_input = &input[0..0];
        // Consecutive calls that were offered all of the remaining input and
        // consumed none of it. A decoder that keeps doing this would make the
        // loop below spin forever, so fail the test instead of hanging it.
        let mut stalled_calls = 0usize;

        macro_rules! advance_decoder {
            ($decoder: ident $(, $extra_arg: expr)? $(; $flush_arg: expr)?) => {
                loop {
                    chunk_input =
                        &input[..(chunk_input.len().saturating_add(chunk_size)).min(input.len())];
                    let available_before = chunk_input.len();
                    let offered_everything = available_before == input.len();
                    let process_result = $decoder.process(&mut chunk_input $(, $extra_arg)?);
                    let consumed = available_before - chunk_input.len();
                    input = &input[consumed..];
                    match process_result.unwrap() {
                        ProcessingResult::Complete { result } => {
                            stalled_calls = 0;
                            break result;
                        }
                        ProcessingResult::NeedsMoreInput { fallback, .. } => {
                            if consumed == 0 && offered_everything && !input.is_empty() {
                                stalled_calls += 1;
                                assert!(
                                    stalled_calls < 64,
                                    "decoder stalled: asked for more input {stalled_calls} times \
                                     while holding {} unconsumed bytes",
                                    input.len()
                                );
                            } else {
                                stalled_calls = 0;
                            }
                            $(
                                let mut fallback = fallback;
                                if do_flush && !input.is_empty() {
                                    fallback.flush_pixels($flush_arg)?;
                                }
                            )?
                            if input.is_empty() {
                                panic!("Unexpected end of input");
                            }
                            $decoder = fallback;
                        }
                    }
                }
            };
        }

        // Process until we have image info
        let mut decoder_with_image_info = advance_decoder!(initialized_decoder);
        decoder_with_image_info.set_use_simple_pipeline(use_simple_pipeline);
        if capture_raw_layers {
            decoder_with_image_info.inner.capture_raw_layers();
        }

        // Get basic info
        let basic_info = decoder_with_image_info.basic_info().clone();
        assert!(basic_info.bit_depth.bits_per_sample() > 0);

        // Get image dimensions (after upsampling, which is the actual output size)
        let (buffer_width, buffer_height) = basic_info.size;
        assert!(buffer_width > 0);
        assert!(buffer_height > 0);

        // Explicitly request F32 pixel format (test helper returns Image<f32>)
        let default_format = decoder_with_image_info.current_pixel_format();
        let requested_format = JxlPixelFormat {
            color_type: default_format.color_type,
            color_data_format: Some(JxlDataFormat::f32()),
            extra_channel_format: default_format
                .extra_channel_format
                .iter()
                .map(|_| Some(JxlDataFormat::f32()))
                .collect(),
        };
        decoder_with_image_info.set_pixel_format(requested_format);

        // Get the configured pixel format
        let pixel_format = decoder_with_image_info.current_pixel_format().clone();

        let num_channels = pixel_format.color_type.samples_per_pixel();
        assert!(num_channels > 0);

        let mut frames = vec![];

        loop {
            // First channel is interleaved.
            let mut buffers = vec![Image::new_with_value(
                (buffer_width * num_channels, buffer_height),
                f32::NAN,
            )?];

            for ecf in pixel_format.extra_channel_format.iter() {
                if ecf.is_none() {
                    continue;
                }
                buffers.push(Image::new_with_value(
                    (buffer_width, buffer_height),
                    f32::NAN,
                )?);
            }

            let mut api_buffers: Vec<_> = buffers
                .iter_mut()
                .map(|b| {
                    JxlOutputBuffer::from_image_rect_mut(
                        b.get_rect_mut(Rect {
                            origin: (0, 0),
                            size: b.size(),
                        })
                        .into_raw(),
                    )
                })
                .collect();

            // Process until we have frame info
            let mut decoder_with_frame_info =
                advance_decoder!(decoder_with_image_info; &mut api_buffers);
            decoder_with_image_info =
                advance_decoder!(decoder_with_frame_info, &mut api_buffers; &mut api_buffers);

            // All pixels should have been overwritten, so they should no longer be NaNs.
            for buf in buffers.iter() {
                let (xs, ys) = buf.size();
                for y in 0..ys {
                    let row = buf.row(y);
                    for (x, v) in row.iter().enumerate() {
                        assert!(!v.is_nan(), "NaN at {x} {y} (image size {xs}x{ys})");
                    }
                }
            }

            frames.push(buffers);

            // Check if there are more frames
            if !decoder_with_image_info.has_more_frames() {
                let decoded_frames = decoder_with_image_info.decoded_frames();

                // Ensure we decoded at least one frame
                assert!(decoded_frames > 0, "No frames were decoded");

                return Ok((decoded_frames, frames));
            }
        }
    }

    fn decode_test_file(path: &Path) -> Result<()> {
        decode(
            &std::fs::read(path).map_err(|e| at!(Error::from(e)))?,
            usize::MAX,
            false,
            false,
            None,
        )?;
        Ok(())
    }

    /// Runs a check over every `.jxl` fixture, replacing the old
    /// `for_each_test_file!` proc macro (which enumerated `resources/test/` at
    /// compile time — impossible when the directory isn't packaged in the
    /// published crate, see #8). Fixtures are checked in parallel across scoped
    /// worker threads: the old macro emitted one `#[test]` per file, which cargo
    /// ran in parallel, so a single sequential loop would be much slower on the
    /// 4K fixtures. All failures are collected and reported together; asserts at
    /// least one fixture ran, so an unresolved corpus fails loudly rather than
    /// passing silently.
    fn run_fixture_sweep(label: &str, check: impl Fn(&Path) -> Result<()> + Sync) {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Libtest's --test-threads does not constrain this helper's workers.
        // On 32-bit, serialize sweeps as well as their individual fixtures so
        // simultaneous full-image decodes cannot exhaust the address space.
        #[cfg(target_pointer_width = "32")]
        static SWEEP_LOCK: Mutex<()> = Mutex::new(());
        #[cfg(target_pointer_width = "32")]
        let _sweep_guard = SWEEP_LOCK.lock().unwrap();

        let fixtures = crate::util::test::all_jxl_fixtures();
        let next = AtomicUsize::new(0);
        let ran = AtomicUsize::new(0);
        let failures = Mutex::new(Vec::new());

        // Cap workers per sweep at 8. The four sweep `#[test]`s run concurrently
        // under cargo, and every worker holds a full decoded image while these
        // correctness tests disable memory limits, so uncapped `cores` workers
        // exploded peak memory on a many-core host (4 sweeps x 27 workers = 108
        // concurrent decodes). An absolute cap (not `cores / N`, which would
        // collapse to a slow sequential sweep on a 2-4 core CI runner) keeps both
        // ends sane: full parallelism on small hosts, bounded fan-out on large
        // ones. Wall-clock is bounded by the slowest single fixture regardless.
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let worker_cap = if cfg!(target_pointer_width = "32") {
            1
        } else {
            8
        };
        let workers = cores.min(worker_cap).min(fixtures.len().max(1));

        let worker = || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(path) = fixtures.get(i) else { break };
                // Large images decode to 100+ MB; on 32-bit the address
                // space can't hold several in one process. Skip >1 MB
                // fixtures off 64-bit (matches the old macro's
                // `target_pointer_width = "64"` gate).
                #[cfg(not(target_pointer_width = "64"))]
                if std::fs::metadata(path)
                    .map(|m| m.len() > 1_000_000)
                    .unwrap_or(false)
                {
                    continue;
                }
                ran.fetch_add(1, Ordering::Relaxed);
                if let Err(e) = check(path) {
                    failures
                        .lock()
                        .unwrap()
                        .push(format!("{}: {e:?}", path.display()));
                }
            }
        };

        // wasm32-wasip1 has no threads (spawning traps): run the sweep inline.
        #[cfg(target_arch = "wasm32")]
        {
            let _ = workers;
            worker();
        }
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(worker);
            }
        });

        let failures = failures.into_inner().unwrap();
        let ran = ran.load(Ordering::Relaxed);
        assert!(ran > 0, "{label}: no .jxl fixtures found");
        assert!(
            failures.is_empty(),
            "{label}: {} of {ran} fixtures failed:\n{}",
            failures.len(),
            failures.join("\n"),
        );
    }

    #[test]
    fn decode_test_file_sweep() {
        run_fixture_sweep("decode_test_file", decode_test_file);
    }

    fn decode_test_file_chunks(path: &Path) -> Result<()> {
        decode(
            &std::fs::read(path).map_err(|e| at!(Error::from(e)))?,
            1,
            false,
            false,
            None,
        )?;
        Ok(())
    }

    #[test]
    fn decode_test_file_chunks_sweep() {
        run_fixture_sweep("decode_test_file_chunks", decode_test_file_chunks);
    }

    #[allow(dead_code)] // used by integration tests
    pub(crate) fn compare_frames(
        _path: &Path,
        fc: usize,
        f: &[Image<f32>],
        sf: &[Image<f32>],
    ) -> Result<()> {
        assert_eq!(
            f.len(),
            sf.len(),
            "Frame {fc} has different channels counts",
        );
        for (c, (b, sb)) in f.iter().zip(sf.iter()).enumerate() {
            assert_eq!(
                b.size(),
                sb.size(),
                "Channel {c} in frame {fc} has different sizes",
            );
            let sz = b.size();
            for y in 0..sz.1 {
                for x in 0..sz.0 {
                    assert_eq!(
                        b.row(y)[x],
                        sb.row(y)[x],
                        "Pixels differ at position ({x}, {y}), channel {c}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Hash all pixel rows for memory-efficient comparison.
    fn hash_frames(frames: &[Vec<Image<f32>>]) -> Vec<Vec<Vec<u64>>> {
        use std::hash::{Hash, Hasher};
        frames
            .iter()
            .map(|channels| {
                channels
                    .iter()
                    .map(|img| {
                        let (_, ys) = img.size();
                        (0..ys)
                            .map(|y| {
                                let mut h = std::hash::DefaultHasher::new();
                                for &v in img.row(y) {
                                    v.to_bits().hash(&mut h);
                                }
                                h.finish()
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    fn compare_pipelines(path: &Path) -> Result<()> {
        let file = std::fs::read(path).map_err(|e| at!(Error::from(e)))?;
        let reference_frames = decode(&file, usize::MAX, true, false, None)?.1;
        // Hash and drop reference pixels before second decode to halve peak
        // memory. Critical for 32-bit targets where two full 4K decoded
        // outputs + decoder state exceeds address space.
        let reference_hashes = hash_frames(&reference_frames);
        drop(reference_frames);
        let frames = decode(&file, usize::MAX, false, false, None)?.1;
        let frame_hashes = hash_frames(&frames);
        assert_eq!(
            reference_hashes,
            frame_hashes,
            "{}: pipeline outputs differ",
            path.display()
        );
        Ok(())
    }

    #[test]
    fn compare_pipelines_sweep() {
        run_fixture_sweep("compare_pipelines", compare_pipelines);
    }

    fn compare_incremental(path: &Path) -> Result<()> {
        let file = std::fs::read(path).unwrap();
        // One-shot decode — hash and drop before incremental decode.
        let (_, one_shot_frames) = decode(&file, usize::MAX, false, false, None)?;
        let reference_hashes = hash_frames(&one_shot_frames);
        drop(one_shot_frames);
        // Incremental decode with arbitrary flushes.
        let (_, frames) = decode(&file, 123, false, true, None)?;
        let frame_hashes = hash_frames(&frames);
        assert_eq!(
            reference_hashes,
            frame_hashes,
            "{}: incremental vs one-shot outputs differ",
            path.display()
        );

        Ok(())
    }

    #[test]
    fn compare_incremental_sweep() {
        run_fixture_sweep("compare_incremental", compare_incremental);
    }

    /// Like `compare_incremental`, with chunk sizes that deliver several
    /// groups per call: the parallel path then decodes in batches, and the
    /// sequential path sees calls that bring one or several new groups.
    /// 30000-byte chunks found two panics (a fragment narrower than its
    /// rectangle in the parallel render, and a flush of a not-yet-decoded
    /// neighbour group) that 123-byte chunks never reached.
    fn compare_incremental_large_chunks(path: &Path) -> Result<()> {
        let file = std::fs::read(path).unwrap();
        let (_, one_shot_frames) = decode(&file, usize::MAX, false, false, None)?;
        let reference_hashes = hash_frames(&one_shot_frames);
        drop(one_shot_frames);
        for chunk in [4096usize, 30_000] {
            if chunk >= file.len() {
                continue;
            }
            let (_, frames) = decode(&file, chunk, false, true, None)?;
            let frame_hashes = hash_frames(&frames);
            assert_eq!(
                reference_hashes,
                frame_hashes,
                "{}: incremental ({chunk}-byte chunks) vs one-shot outputs differ",
                path.display()
            );
        }
        Ok(())
    }

    #[test]
    fn compare_incremental_large_chunks_sweep() {
        run_fixture_sweep(
            "compare_incremental_large_chunks",
            compare_incremental_large_chunks,
        );
    }

    #[test]
    fn test_preview_size_none_for_regular_files() {
        let file = std::fs::read(crate::util::test::fixture_path("basic.jxl")).unwrap();
        let options = JxlDecoderOptions::default();
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file.as_slice();
        let decoder = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => decoder = fallback,
            }
        };
        assert!(decoder.basic_info().preview_size.is_none());
    }

    #[test]
    fn test_preview_size_some_for_preview_files() {
        let file = std::fs::read(crate::util::test::fixture_path("with_preview.jxl")).unwrap();
        let options = JxlDecoderOptions::default();
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file.as_slice();
        let decoder = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => decoder = fallback,
            }
        };
        assert_eq!(decoder.basic_info().preview_size, Some((16, 16)));
    }

    #[test]
    fn test_num_completed_passes() {
        use crate::image::{Image, Rect};
        let file = std::fs::read(crate::util::test::fixture_path("basic.jxl")).unwrap();
        let options = JxlDecoderOptions::default();
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file.as_slice();
        // Process until we have image info
        let mut decoder_with_info = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => decoder = fallback,
            }
        };
        let info = decoder_with_info.basic_info().clone();
        let mut decoder_with_frame = loop {
            match decoder_with_info.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    decoder_with_info = fallback;
                }
            }
        };
        // Before processing frame, passes should be 0
        assert_eq!(decoder_with_frame.num_completed_passes(), 0);
        // Process the frame
        let mut output = Image::<f32>::new((info.size.0 * 3, info.size.1)).unwrap();
        let rect = Rect {
            size: output.size(),
            origin: (0, 0),
        };
        let mut bufs = [JxlOutputBuffer::from_image_rect_mut(
            output.get_rect_mut(rect).into_raw(),
        )];
        loop {
            match decoder_with_frame.process(&mut input, &mut bufs).unwrap() {
                ProcessingResult::Complete { .. } => break,
                ProcessingResult::NeedsMoreInput { fallback, .. } => decoder_with_frame = fallback,
            }
        }
    }

    #[test]
    fn test_set_pixel_format() {
        use crate::api::{JxlColorType, JxlDataFormat, JxlPixelFormat};

        let file = std::fs::read(crate::util::test::fixture_path("basic.jxl")).unwrap();
        let options = JxlDecoderOptions::default();
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file.as_slice();
        let mut decoder = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => decoder = fallback,
            }
        };
        // Check default pixel format
        let default_format = decoder.current_pixel_format().clone();
        assert_eq!(default_format.color_type, JxlColorType::Rgb);

        // Set a new pixel format
        let new_format = JxlPixelFormat {
            color_type: JxlColorType::Grayscale,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: vec![],
        };
        decoder.set_pixel_format(new_format.clone());

        // Verify it was set
        assert_eq!(decoder.current_pixel_format(), &new_format);
    }

    #[test]
    fn test_set_output_color_profile() {
        use crate::api::JxlColorProfile;

        let file = std::fs::read(crate::util::test::fixture_path("basic.jxl")).unwrap();
        let options = JxlDecoderOptions::default();
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file.as_slice();
        let mut decoder = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => decoder = fallback,
            }
        };

        // Get the embedded profile and set it as output (should work)
        let embedded = decoder.embedded_color_profile().clone();
        let result = decoder.set_output_color_profile(embedded);
        assert!(result.is_ok());

        // Setting an ICC profile without CMS should fail
        let icc_profile = JxlColorProfile::Icc(vec![0u8; 100]);
        let result = decoder.set_output_color_profile(icc_profile);
        assert!(result.is_err());
    }

    #[test]
    fn test_default_output_tf_by_pixel_format() {
        use crate::api::{JxlColorEncoding, JxlTransferFunction};

        // Using test image with ICC profile to trigger default transfer function path
        let file = std::fs::read(crate::util::test::fixture_path("lossy_with_icc.jxl")).unwrap();
        let options = JxlDecoderOptions::default();
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file.as_slice();
        let mut decoder = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => decoder = fallback,
            }
        };

        // Output data format will default to F32, so output color profile will be linear sRGB
        assert_eq!(
            *decoder.output_color_profile().transfer_function().unwrap(),
            JxlTransferFunction::Linear,
        );

        // Integer data format will set output color profile to sRGB
        decoder.set_pixel_format(JxlPixelFormat::rgba8(0));
        assert_eq!(
            *decoder.output_color_profile().transfer_function().unwrap(),
            JxlTransferFunction::SRGB,
        );

        decoder.set_pixel_format(JxlPixelFormat::rgba_f16(0));
        assert_eq!(
            *decoder.output_color_profile().transfer_function().unwrap(),
            JxlTransferFunction::Linear,
        );

        decoder.set_pixel_format(JxlPixelFormat::rgba16(0));
        assert_eq!(
            *decoder.output_color_profile().transfer_function().unwrap(),
            JxlTransferFunction::SRGB,
        );

        // Once output color profile is set by user, it will remain as is regardless of what pixel
        // format is set
        let profile = JxlColorProfile::Simple(JxlColorEncoding::srgb(false));
        decoder.set_output_color_profile(profile.clone()).unwrap();
        decoder.set_pixel_format(JxlPixelFormat::rgba_f16(0));
        assert!(decoder.output_color_profile() == &profile);
    }

    #[test]
    fn test_fill_opaque_alpha_both_pipelines() {
        use crate::api::{JxlColorType, JxlDataFormat, JxlPixelFormat};
        use crate::image::{Image, Rect};

        // Use basic.jxl which has no alpha channel
        let file = std::fs::read(crate::util::test::fixture_path("basic.jxl")).unwrap();

        // Request RGBA format even though image has no alpha
        let rgba_format = JxlPixelFormat {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::f32()),
            extra_channel_format: vec![],
        };

        // Test both pipelines (simple and low-memory)
        for use_simple in [true, false] {
            let options = JxlDecoderOptions::default();
            let decoder = JxlDecoder::<states::Initialized>::new(options);
            let mut input = file.as_slice();

            // Advance to image info
            macro_rules! advance_decoder {
                ($decoder:expr) => {
                    loop {
                        match $decoder.process(&mut input).unwrap() {
                            ProcessingResult::Complete { result } => break result,
                            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                                if input.is_empty() {
                                    panic!("Unexpected end of input");
                                }
                                $decoder = fallback;
                            }
                        }
                    }
                };
                ($decoder:expr, $buffers:expr) => {
                    loop {
                        match $decoder.process(&mut input, $buffers).unwrap() {
                            ProcessingResult::Complete { result } => break result,
                            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                                if input.is_empty() {
                                    panic!("Unexpected end of input");
                                }
                                $decoder = fallback;
                            }
                        }
                    }
                };
            }

            let mut decoder = decoder;
            let mut decoder = advance_decoder!(decoder);
            decoder.set_use_simple_pipeline(use_simple);

            // Set RGBA format
            decoder.set_pixel_format(rgba_format.clone());

            let basic_info = decoder.basic_info().clone();
            let (width, height) = basic_info.size;

            // Advance to frame info
            let mut decoder = advance_decoder!(decoder);

            // Prepare buffer for RGBA (4 channels interleaved)
            let mut color_buffer = Image::<f32>::new((width * 4, height)).unwrap();
            let mut buffers: Vec<_> = vec![JxlOutputBuffer::from_image_rect_mut(
                color_buffer
                    .get_rect_mut(Rect {
                        origin: (0, 0),
                        size: (width * 4, height),
                    })
                    .into_raw(),
            )];

            // Decode frame
            let _decoder = advance_decoder!(decoder, &mut buffers);

            // Verify all alpha values are 1.0 (opaque)
            for y in 0..height {
                let row = color_buffer.row(y);
                for x in 0..width {
                    let alpha = row[x * 4 + 3];
                    assert_eq!(
                        alpha, 1.0,
                        "Alpha at ({},{}) should be 1.0, got {} (use_simple={})",
                        x, y, alpha, use_simple
                    );
                }
            }
        }
    }

    /// Test that premultiply_output=true produces premultiplied alpha output
    /// from a source with straight (non-premultiplied) alpha.
    #[test]
    fn test_premultiply_output_straight_alpha() {
        use crate::api::{JxlColorType, JxlDataFormat, JxlPixelFormat};

        // Use alpha_nonpremultiplied.jxl which has straight alpha (alpha_associated=false)
        let file = std::fs::read(crate::util::test::fixture_path(
            "conformance_test_images/alpha_nonpremultiplied.jxl",
        ))
        .unwrap();

        // Alpha is included in RGBA, so we set extra_channel_format to None
        // to indicate no separate buffer for the alpha extra channel
        let rgba_format = JxlPixelFormat {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::f32()),
            extra_channel_format: vec![None],
        };

        // Test both pipelines
        for use_simple in [true, false] {
            let (straight_buffer, width, height) =
                decode_with_format::<f32>(&file, &rgba_format, use_simple, false).unwrap();
            let straight_buffer = &straight_buffer[0];
            let (premul_buffer, _, _) =
                decode_with_format::<f32>(&file, &rgba_format, use_simple, true).unwrap();
            let premul_buffer = &premul_buffer[0];

            // Verify premultiplied values: premul_rgb should equal straight_rgb * alpha
            let mut found_semitransparent = false;
            for y in 0..height {
                let straight_row = straight_buffer.row(y);
                let premul_row = premul_buffer.row(y);
                for x in 0..width {
                    let sr = straight_row[x * 4];
                    let sg = straight_row[x * 4 + 1];
                    let sb = straight_row[x * 4 + 2];
                    let sa = straight_row[x * 4 + 3];

                    let pr = premul_row[x * 4];
                    let pg = premul_row[x * 4 + 1];
                    let pb = premul_row[x * 4 + 2];
                    let pa = premul_row[x * 4 + 3];

                    // Alpha should be unchanged
                    assert!(
                        (sa - pa).abs() < 1e-5,
                        "Alpha mismatch at ({},{}): straight={}, premul={} (use_simple={})",
                        x,
                        y,
                        sa,
                        pa,
                        use_simple
                    );

                    // Check premultiplication: premul = straight * alpha
                    let expected_r = sr * sa;
                    let expected_g = sg * sa;
                    let expected_b = sb * sa;

                    // Allow 1% tolerance for precision differences between pipelines
                    let tol = 0.01;
                    assert!(
                        (expected_r - pr).abs() < tol,
                        "R mismatch at ({},{}): expected={}, got={} (use_simple={})",
                        x,
                        y,
                        expected_r,
                        pr,
                        use_simple
                    );
                    assert!(
                        (expected_g - pg).abs() < tol,
                        "G mismatch at ({},{}): expected={}, got={} (use_simple={})",
                        x,
                        y,
                        expected_g,
                        pg,
                        use_simple
                    );
                    assert!(
                        (expected_b - pb).abs() < tol,
                        "B mismatch at ({},{}): expected={}, got={} (use_simple={})",
                        x,
                        y,
                        expected_b,
                        pb,
                        use_simple
                    );

                    if sa > 0.01 && sa < 0.99 {
                        found_semitransparent = true;
                    }
                }
            }

            // Ensure the test image actually has some semi-transparent pixels
            assert!(
                found_semitransparent,
                "Test image should have semi-transparent pixels (use_simple={})",
                use_simple
            );
        }
    }

    /// Test that premultiply_output=true doesn't double-premultiply
    /// when the source already has premultiplied alpha (alpha_associated=true).
    #[test]
    fn test_premultiply_output_already_premultiplied() {
        use crate::api::{JxlColorType, JxlDataFormat, JxlPixelFormat};

        // Use alpha_premultiplied.jxl which has alpha_associated=true
        let file = std::fs::read(crate::util::test::fixture_path(
            "conformance_test_images/alpha_premultiplied.jxl",
        ))
        .unwrap();

        // Alpha is included in RGBA, so we set extra_channel_format to None
        let rgba_format = JxlPixelFormat {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::f32()),
            extra_channel_format: vec![None],
        };

        // Test both pipelines
        for use_simple in [true, false] {
            let (without_flag_buffer, width, height) =
                decode_with_format::<f32>(&file, &rgba_format, use_simple, false).unwrap();
            let without_flag_buffer = &without_flag_buffer[0];
            let (with_flag_buffer, _, _) =
                decode_with_format::<f32>(&file, &rgba_format, use_simple, true).unwrap();
            let with_flag_buffer = &with_flag_buffer[0];

            // Both outputs should be identical since source is already premultiplied
            // and we shouldn't double-premultiply
            for y in 0..height {
                let without_row = without_flag_buffer.row(y);
                let with_row = with_flag_buffer.row(y);
                for x in 0..width {
                    for c in 0..4 {
                        let without_val = without_row[x * 4 + c];
                        let with_val = with_row[x * 4 + c];
                        assert!(
                            (without_val - with_val).abs() < 1e-5,
                            "Mismatch at ({},{}) channel {}: without_flag={}, with_flag={} (use_simple={})",
                            x,
                            y,
                            c,
                            without_val,
                            with_val,
                            use_simple
                        );
                    }
                }
            }
        }
    }

    /// Test that animations with reference frames work correctly.
    /// This exercises the buffer index calculation fix where reference frame
    /// save stages use indices beyond the API-provided buffer array.
    #[test]
    fn test_animation_with_reference_frames() {
        use crate::api::{JxlColorType, JxlDataFormat, JxlPixelFormat};
        use crate::image::{Image, Rect};

        // Use animation_spline.jxl which has multiple frames with references
        let file = std::fs::read(crate::util::test::fixture_path(
            "conformance_test_images/animation_spline.jxl",
        ))
        .unwrap();

        let options = JxlDecoderOptions::default();
        let decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file.as_slice();

        // Advance to image info
        let mut decoder = decoder;
        let mut decoder = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    decoder = fallback;
                }
            }
        };

        // Set RGB format with no extra channels
        let rgb_format = JxlPixelFormat {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(JxlDataFormat::f32()),
            extra_channel_format: vec![],
        };
        decoder.set_pixel_format(rgb_format);

        let basic_info = decoder.basic_info().clone();
        let (width, height) = basic_info.size;

        let mut frame_count = 0;

        // Decode all frames
        loop {
            // Advance to frame info
            let mut decoder_frame = loop {
                match decoder.process(&mut input).unwrap() {
                    ProcessingResult::Complete { result } => break result,
                    ProcessingResult::NeedsMoreInput { fallback, .. } => {
                        decoder = fallback;
                    }
                }
            };

            // Prepare buffer for RGB (3 channels interleaved)
            let mut color_buffer = Image::<f32>::new((width * 3, height)).unwrap();
            let mut buffers: Vec<_> = vec![JxlOutputBuffer::from_image_rect_mut(
                color_buffer
                    .get_rect_mut(Rect {
                        origin: (0, 0),
                        size: (width * 3, height),
                    })
                    .into_raw(),
            )];

            // Decode frame - this should not panic even though reference frame
            // save stages target buffer indices beyond buffers.len()
            decoder = loop {
                match decoder_frame.process(&mut input, &mut buffers).unwrap() {
                    ProcessingResult::Complete { result } => break result,
                    ProcessingResult::NeedsMoreInput { fallback, .. } => {
                        decoder_frame = fallback;
                    }
                }
            };

            frame_count += 1;

            // Check if there are more frames
            if !decoder.has_more_frames() {
                break;
            }
        }

        // Verify we decoded multiple frames
        assert!(
            frame_count > 1,
            "Expected multiple frames in animation, got {}",
            frame_count
        );
    }

    #[test]
    fn test_skip_frame_then_decode_next() {
        use crate::api::{JxlColorType, JxlDataFormat, JxlPixelFormat};
        use crate::image::{Image, Rect};

        // Use animation_spline.jxl which has multiple frames
        let file = std::fs::read(crate::util::test::fixture_path(
            "conformance_test_images/animation_spline.jxl",
        ))
        .unwrap();

        let options = JxlDecoderOptions::default();
        let decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file.as_slice();

        // Advance to image info
        let mut decoder = decoder;
        let mut decoder = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    decoder = fallback;
                }
            }
        };

        // Set RGB format
        let rgb_format = JxlPixelFormat {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(JxlDataFormat::f32()),
            extra_channel_format: vec![],
        };
        decoder.set_pixel_format(rgb_format);

        let basic_info = decoder.basic_info().clone();
        let (width, height) = basic_info.size;

        // Advance to frame info for first frame
        let mut decoder_frame = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    decoder = fallback;
                }
            }
        };

        // Skip the first frame (this is where the bug would leave stale frame state)
        let mut decoder = loop {
            match decoder_frame.skip_frame(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    decoder_frame = fallback;
                }
            }
        };

        assert!(
            decoder.has_more_frames(),
            "Animation should have more frames"
        );

        // Advance to frame info for second frame
        // Without the fix, this would panic at assert!(self.frame.is_none())
        let mut decoder_frame = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    decoder = fallback;
                }
            }
        };

        // Decode the second frame to verify everything works
        let mut color_buffer = Image::<f32>::new((width * 3, height)).unwrap();
        let mut buffers: Vec<_> = vec![JxlOutputBuffer::from_image_rect_mut(
            color_buffer
                .get_rect_mut(Rect {
                    origin: (0, 0),
                    size: (width * 3, height),
                })
                .into_raw(),
        )];

        let decoder = loop {
            match decoder_frame.process(&mut input, &mut buffers).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    decoder_frame = fallback;
                }
            }
        };

        // If we got here without panicking, the fix works
        // Optionally verify we can continue with more frames
        let _ = decoder.has_more_frames();
    }

    /// Test that u8 output matches f32 output within quantization tolerance.
    /// This test would catch bugs like the offset miscalculation in PR #586
    /// that caused black bars in u8 output.
    #[test]
    fn test_output_format_u8_matches_f32() {
        use crate::api::{JxlColorType, JxlDataFormat, JxlPixelFormat};

        // Use bicycles.jxl - a larger image that exercises offset calculations
        let file = std::fs::read(crate::util::test::fixture_path(
            "conformance_test_images/bicycles.jxl",
        ))
        .unwrap();

        // Test both RGB and BGRA to catch channel reordering bugs
        for (color_type, num_samples) in [(JxlColorType::Rgb, 3), (JxlColorType::Bgra, 4)] {
            let f32_format = JxlPixelFormat {
                color_type,
                color_data_format: Some(JxlDataFormat::f32()),
                extra_channel_format: vec![],
            };
            let u8_format = JxlPixelFormat {
                color_type,
                color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                extra_channel_format: vec![],
            };

            // Test both pipelines
            for use_simple in [true, false] {
                let (f32_buffer, width, height) =
                    decode_with_format::<f32>(&file, &f32_format, use_simple, false).unwrap();
                let f32_buffer = &f32_buffer[0];
                let (u8_buffer, _, _) =
                    decode_with_format::<u8>(&file, &u8_format, use_simple, false).unwrap();
                let u8_buffer = &u8_buffer[0];

                // Compare values: u8 / 255.0 should match f32
                // Tolerance: quantization error of ±0.5/255 plus the blue-noise
                // dither of up to ±0.49219/255 applied before rounding
                // (render::stages::dither), i.e. (0.5 + 0.49219) / 255 = 0.00389,
                // plus a little f32 rounding slack.
                let tolerance = 0.004;
                let mut max_error: f32 = 0.0;

                for y in 0..height {
                    let f32_row = f32_buffer.row(y);
                    let u8_row = u8_buffer.row(y);
                    for x in 0..(width * num_samples) {
                        let f32_val = f32_row[x].clamp(0.0, 1.0);
                        let u8_val = u8_row[x] as f32 / 255.0;
                        let error = (f32_val - u8_val).abs();
                        max_error = max_error.max(error);
                        assert!(
                            error < tolerance,
                            "{:?} u8 mismatch at ({},{}): f32={}, u8={} (scaled={}), error={} (use_simple={})",
                            color_type,
                            x,
                            y,
                            f32_val,
                            u8_row[x],
                            u8_val,
                            error,
                            use_simple
                        );
                    }
                }
            }
        }
    }

    /// Test that u16 output matches f32 output within quantization tolerance.
    #[test]
    fn test_output_format_u16_matches_f32() {
        use crate::api::{Endianness, JxlColorType, JxlDataFormat, JxlPixelFormat};

        let file = std::fs::read(crate::util::test::fixture_path(
            "conformance_test_images/bicycles.jxl",
        ))
        .unwrap();

        // Test both RGB and BGRA
        for (color_type, num_samples) in [(JxlColorType::Rgb, 3), (JxlColorType::Bgra, 4)] {
            let f32_format = JxlPixelFormat {
                color_type,
                color_data_format: Some(JxlDataFormat::f32()),
                extra_channel_format: vec![],
            };
            let u16_format = JxlPixelFormat {
                color_type,
                color_data_format: Some(JxlDataFormat::U16 {
                    endianness: Endianness::native(),
                    bit_depth: 16,
                }),
                extra_channel_format: vec![],
            };

            for use_simple in [true, false] {
                let (f32_buffer, width, height) =
                    decode_with_format::<f32>(&file, &f32_format, use_simple, false).unwrap();
                let f32_buffer = &f32_buffer[0];
                let (u16_buffer, _, _) =
                    decode_with_format::<u16>(&file, &u16_format, use_simple, false).unwrap();
                let u16_buffer = &u16_buffer[0];

                // Tolerance: quantization error of ±0.5/65535 plus small rounding
                let tolerance = 0.0001;

                for y in 0..height {
                    let f32_row = f32_buffer.row(y);
                    let u16_row = u16_buffer.row(y);
                    for x in 0..(width * num_samples) {
                        let f32_val = f32_row[x].clamp(0.0, 1.0);
                        let u16_val = u16_row[x] as f32 / 65535.0;
                        let error = (f32_val - u16_val).abs();
                        assert!(
                            error < tolerance,
                            "{:?} u16 mismatch at ({},{}): f32={}, u16={} (scaled={}), error={} (use_simple={})",
                            color_type,
                            x,
                            y,
                            f32_val,
                            u16_row[x],
                            u16_val,
                            error,
                            use_simple
                        );
                    }
                }
            }
        }
    }

    /// Test that f16 output matches f32 output within f16 precision tolerance.
    #[test]
    fn test_output_format_f16_matches_f32() {
        use crate::api::{Endianness, JxlColorType, JxlDataFormat, JxlPixelFormat};
        use crate::util::f16;

        let file = std::fs::read(crate::util::test::fixture_path(
            "conformance_test_images/bicycles.jxl",
        ))
        .unwrap();

        // Test both RGB and BGRA
        for (color_type, num_samples) in [(JxlColorType::Rgb, 3), (JxlColorType::Bgra, 4)] {
            let f32_format = JxlPixelFormat {
                color_type,
                color_data_format: Some(JxlDataFormat::f32()),
                extra_channel_format: vec![],
            };
            let f16_format = JxlPixelFormat {
                color_type,
                color_data_format: Some(JxlDataFormat::F16 {
                    endianness: Endianness::native(),
                }),
                extra_channel_format: vec![],
            };

            for use_simple in [true, false] {
                let (f32_buffer, width, height) =
                    decode_with_format::<f32>(&file, &f32_format, use_simple, false).unwrap();
                let f32_buffer = &f32_buffer[0];
                let (f16_buffer, _, _) =
                    decode_with_format::<f16>(&file, &f16_format, use_simple, false).unwrap();
                let f16_buffer = &f16_buffer[0];

                // f16 has about 3 decimal digits of precision
                // For values in [0,1], the relative error is about 0.001
                let tolerance = 0.002;

                for y in 0..height {
                    let f32_row = f32_buffer.row(y);
                    let f16_row = f16_buffer.row(y);
                    for x in 0..(width * num_samples) {
                        let f32_val = f32_row[x];
                        let f16_val = f16_row[x].to_f32();
                        let error = (f32_val - f16_val).abs();
                        assert!(
                            error < tolerance,
                            "{:?} f16 mismatch at ({},{}): f32={}, f16={}, error={} (use_simple={})",
                            color_type,
                            x,
                            y,
                            f32_val,
                            f16_val,
                            error,
                            use_simple
                        );
                    }
                }
            }
        }
    }

    /// Helper function to decode an image with a specific format.
    /// Decode `data` fully (feeding at most `chunk` bytes at a time) and
    /// return `file_length()` from the final decoder.
    fn decode_and_get_file_length(data: &[u8], chunk: usize) -> Option<u64> {
        let mut options = JxlDecoderOptions::default().with_limits(
            crate::api::JxlDecoderLimits::default()
                .with_max_codestream_level(crate::api::JxlCodestreamLevel::Level10),
        );
        options.limits.max_memory_bytes = None;
        let mut initialized = JxlDecoder::<states::Initialized>::new(options);

        let mut input: &[u8] = data;
        let mut chunk_input = &input[0..0];

        macro_rules! feed {
            ($decoder:ident $(, $extra:expr)?) => {
                loop {
                    chunk_input =
                        &input[..(chunk_input.len().saturating_add(chunk)).min(input.len())];
                    let before = chunk_input.len();
                    let process_result = $decoder.process(&mut chunk_input $(, $extra)?);
                    input = &input[(before - chunk_input.len())..];
                    match process_result.unwrap() {
                        ProcessingResult::Complete { result } => break result,
                        ProcessingResult::NeedsMoreInput { fallback, .. } => {
                            assert!(!input.is_empty(), "unexpected end of input");
                            $decoder = fallback;
                        }
                    }
                }
            };
        }

        let mut with_image_info = feed!(initialized);
        assert_eq!(with_image_info.file_length(), None);
        let num_extra_channels = with_image_info
            .current_pixel_format()
            .extra_channel_format
            .len();
        with_image_info.set_pixel_format(JxlPixelFormat::rgb8(num_extra_channels));
        let (width, height) = with_image_info.basic_info().size;
        let mut pixels = Image::<u8>::new((width * 3, height)).unwrap();

        let mut decoder = with_image_info;
        loop {
            let mut with_frame_info = feed!(decoder);
            let size = pixels.size();
            let mut bufs = [JxlOutputBuffer::from_image_rect_mut(
                pixels
                    .get_rect_mut(Rect {
                        origin: (0, 0),
                        size,
                    })
                    .into_raw(),
            )];
            let with_image_info = feed!(with_frame_info, &mut bufs);
            decoder = with_image_info;
            if !decoder.has_more_frames() {
                break;
            }
        }
        decoder.file_length()
    }

    /// `file_length` reports how many of the fed bytes were actually part of
    /// the JPEG XL file, once decoding finishes (upstream jxl-rs #820, which
    /// replaced `JxlBitstreamInput::unconsume` with this accessor). Trailing
    /// garbage past the file end must not be counted, whether the file is fed
    /// in one shot or in small chunks.
    #[test]
    fn file_length_reports_actual_file_end() {
        for fixture in ["green_queen_vardct_e3.jxl", "candle.jxl"] {
            let file = crate::util::test::fixture_bytes(fixture);
            for garbage in [0usize, 1000] {
                for chunk in [usize::MAX, 1024] {
                    let mut data = file.clone();
                    data.extend(std::iter::repeat_n(0xAB, garbage));
                    let flen = decode_and_get_file_length(&data, chunk);
                    assert_eq!(
                        flen,
                        Some(file.len() as u64),
                        "{fixture} garbage={garbage} chunk={chunk}"
                    );
                }
            }
        }
    }

    /// Skipping every frame (including the last) must still report the full
    /// file length: skipped section bytes are consumed, not buffered.
    #[test]
    fn file_length_after_skipping_last_frame() {
        for fixture in ["green_queen_vardct_e3.jxl", "candle.jxl"] {
            let data = crate::util::test::fixture_bytes(fixture);
            let mut options = JxlDecoderOptions::default().with_limits(
                crate::api::JxlDecoderLimits::default()
                    .with_max_codestream_level(crate::api::JxlCodestreamLevel::Level10),
            );
            options.limits.max_memory_bytes = None;
            let mut input: &[u8] = &data;
            let mut decoder = match JxlDecoder::<states::Initialized>::new(options)
                .process(&mut input)
                .unwrap()
            {
                ProcessingResult::Complete { result } => result,
                ProcessingResult::NeedsMoreInput { .. } => panic!("{fixture}: header"),
            };
            loop {
                let with_frame_info = match decoder.process(&mut input).unwrap() {
                    ProcessingResult::Complete { result } => result,
                    ProcessingResult::NeedsMoreInput { .. } => panic!("{fixture}: frame header"),
                };
                decoder = match with_frame_info.skip_frame(&mut input).unwrap() {
                    ProcessingResult::Complete { result } => result,
                    ProcessingResult::NeedsMoreInput { .. } => panic!("{fixture}: skip"),
                };
                if !decoder.has_more_frames() {
                    break;
                }
            }
            assert_eq!(decoder.file_length(), Some(data.len() as u64), "{fixture}");
        }
    }

    /// Decodes `data` in `chunk`-byte steps, choosing the pixel format before
    /// each frame with `pick(frame_index)` (0 = RGBA8, 1 = RGB f32); returns
    /// each frame's format index and bytes.
    fn decode_with_per_frame_formats(
        data: &[u8],
        chunk: usize,
        pick: impl Fn(usize) -> usize,
    ) -> Vec<(usize, Vec<u8>)> {
        let mut options = JxlDecoderOptions::default();
        options.limits.max_memory_bytes = None;
        decode_frames_with_options(data, chunk, pick, false, options)
    }

    pub(crate) fn decode_frames_with_options(
        data: &[u8],
        chunk: usize,
        pick: impl Fn(usize) -> usize,
        use_simple: bool,
        options: JxlDecoderOptions,
    ) -> Vec<(usize, Vec<u8>)> {
        let mut input: &[u8] = data;
        let mut fed = 0usize;
        macro_rules! step {
            ($dec:ident $(, $extra:expr)?) => {{
                fed = fed.saturating_add(chunk).min(input.len());
                let mut slice = &input[..fed];
                let before = slice.len();
                let r = $dec.process(&mut slice $(, $extra)?).unwrap();
                let used = before - slice.len();
                input = &input[used..];
                fed -= used;
                r
            }};
        }
        let mut d = JxlDecoder::<states::Initialized>::new(options);
        let mut info = loop {
            match step!(d) {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => d = fallback,
            }
        };
        info.set_use_simple_pipeline(use_simple);
        let nec = info.current_pixel_format().extra_channel_format.len();
        let (w, h) = info.basic_info().size;
        let formats = [JxlPixelFormat::rgba8(nec), JxlPixelFormat::rgb_f32(nec)];
        let mut out = vec![];
        loop {
            let f = pick(out.len());
            let mut fi = loop {
                info.set_pixel_format(formats[f].clone());
                match step!(info) {
                    ProcessingResult::Complete { result } => break result,
                    ProcessingResult::NeedsMoreInput { fallback, .. } => info = fallback,
                }
            };
            let bpp = [4, 12][f];
            let mut px = Image::<u8>::new((w * bpp, h)).unwrap();
            let size = px.size();
            {
                let mut bufs = [JxlOutputBuffer::from_image_rect_mut(
                    px.get_rect_mut(Rect {
                        origin: (0, 0),
                        size,
                    })
                    .into_raw(),
                )];
                info = loop {
                    match step!(fi, &mut bufs) {
                        ProcessingResult::Complete { result } => break result,
                        ProcessingResult::NeedsMoreInput { fallback, .. } => fi = fallback,
                    }
                };
            }
            let mut bytes = vec![];
            for y in 0..h {
                bytes.extend_from_slice(&px.row(y)[..w * bpp]);
            }
            out.push((f, bytes));
            if !info.has_more_frames() {
                break;
            }
        }
        out
    }

    fn native_control_bytes(hex: &str) -> Vec<u8> {
        hex.as_bytes()
            .chunks_exact(2)
            .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
            .collect()
    }

    #[test]
    fn native_remaining_coalesced_f32_is_bit_exact() {
        // libjxl v0.12.0 a7a9c78, scripts/remaining_native.cc.
        // Use raw float bits so a one-bit difference fails on every endian.
        let controls: &[(&str, &[&str])] = &[
            // spot-zero
            (
                "0000000c4a584c200d0a870a00000014667479706a786c20000000006a786c20000000096a786c6c0a000000446a786c63ff0a10303002008006000740070040020800100098004b12c58285241671bb0730107e3bf65f400480f3e5fa31f1760f2527e3a2e8802a9b7b83796a",
                &[
                    "000000003f800000000000003f80000000000000000000000000000000000000000000003f8000003f800000000000000000000000000000000000003f8000000000000000000000000000003f800000000000003f80000000000000000000000000000000000000000000003f8000003f800000000000000000000000000000000000003f8000000000000000000000",
                ],
            ),
            // spot-half
            (
                "0000000c4a584c200d0a870a00000014667479706a786c20000000006a786c20000000096a786c6c0a000000446a786c63ff0a10303002008006000740070047020800100098004b12c58285241671bb0730107e3bf65f400480f3e5fa31f1760f2527e3a2e8802a9b7b83796a",
                &[
                    "000000003f800000000000003f2000003e8000003ec000000000000000000000000000003f2000003f4000003ec000000000000000000000000000003f2000003e8000003ec00000000000003f800000000000003f2000003e8000003ec000000000000000000000000000003f2000003f4000003ec000000000000000000000000000003f2000003e8000003ec00000",
                ],
            ),
            // spot-one
            (
                "0000000c4a584c200d0a870a00000014667479706a786c20000000006a786c20000000096a786c6c0a000000446a786c63ff0a10303002008006000740078047020800100098004b12c58285241671bb0730107e3bf65f400480f3e5fa31f1760f2527e3a2e8802a9b7b83796a",
                &[
                    "000000003f800000000000003e8000003f0000003f4000000000000000000000000000003e8000003f0000003f4000000000000000000000000000003e8000003f0000003f400000000000003f800000000000003e8000003f0000003f4000000000000000000000000000003e8000003f0000003f4000000000000000000000000000003e8000003f0000003f400000",
                ],
            ),
            // time-increasing
            (
                "0000000c4a584c200d0a870a00000014667479706a786c20000000006a786c20000000096a786c6c0a000000376a786c7000000000ff0a103041206202080005000000000064004b12c58285245283f3144800cb815f20008047acc3eeee020a0000002f6a786c7080000001080009000000040064004b12c58285245670bb80041135005f2000808778da41c1c915",
                &[
                    "000000003f800000000000003f80000000000000000000000000000000000000000000003f8000003f800000000000000000000000000000000000003f8000000000000000000000000000003f800000000000003f80000000000000000000000000000000000000000000003f8000003f800000000000000000000000000000000000003f8000000000000000000000",
                    "3f800000000000003f80000000000000000000003f8000003f8000003f8000003f80000000000000000000003f8000003f800000000000003f800000000000003f8000003f8000003f800000000000003f80000000000000000000003f8000003f8000003f8000003f80000000000000000000003f8000003f800000000000003f800000000000003f8000003f800000",
                ],
            ),
            // cropped-add
            (
                "0000000c4a584c200d0a870a00000014667479706a786c20000000006a786c20000000096a786c6c0a000000376a786c7000000000ff0a103041206202080005000000000064004b12c58285245283f3144800cb815f20008047acc3eeee020a000000316a786c70800000010820010830804024000000100058004b12c582852456808d03140032005f200080434c7401",
                &[
                    "000000003f800000000000003f80000000000000000000000000000000000000000000003f8000003f800000000000000000000000000000000000003f8000000000000000000000000000003f800000000000003f80000000000000000000000000000000000000000000003f8000003f800000000000000000000000000000000000003f8000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003f8000003f8000003f8000003f8000000000000000000000000000000000000000000000000000003f800000000000003f800000000000003f8000003f800000000000000000000000000000000000000000000000000000",
                ],
            ),
        ];
        let options = || {
            JxlDecoderOptions::default().with_limits(
                crate::api::JxlDecoderLimits::default()
                    .with_max_codestream_level(crate::api::JxlCodestreamLevel::Level10),
            )
        };
        for (fixture, (input, expected)) in controls.iter().enumerate() {
            let input = native_control_bytes(input);
            for simple in [false, true] {
                for chunk in [1, 7, usize::MAX] {
                    let frames =
                        decode_frames_with_options(&input, chunk, |_| 1, simple, options());
                    assert_eq!(frames.len(), expected.len());
                    for (frame, ((_, actual), expected)) in frames.iter().zip(*expected).enumerate()
                    {
                        let expected = native_control_bytes(expected);
                        assert_eq!(actual.len(), expected.len());
                        for (index, (a, e)) in actual
                            .chunks_exact(4)
                            .zip(expected.chunks_exact(4))
                            .enumerate()
                        {
                            assert_eq!(
                                u32::from_ne_bytes(a.try_into().unwrap()),
                                u32::from_be_bytes(e.try_into().unwrap()),
                                "fixture={fixture} frame={frame} sample={index} simple={simple} chunk={chunk}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn downstream_fixture_u8_pipelines_and_chunks_are_bit_exact() {
        for (name, frame_count) in [
            ("ec_dim_shift_no_upsampling", 1),
            ("squeeze_2049x257_corner_patch", 1),
            ("ooo_jxlp_multiframe", 2),
        ] {
            let data = crate::util::test::fixture_bytes(&format!("{name}.jxl"));
            let decode_rgba = |simple, chunk| {
                let options = JxlDecoderOptions::default().with_limits(
                    crate::api::JxlDecoderLimits::default()
                        .with_max_codestream_level(crate::api::JxlCodestreamLevel::Level10),
                );
                decode_frames_with_options(&data, chunk, |_| 0, simple, options)
            };
            let expected = decode_rgba(true, usize::MAX);
            assert_eq!(expected.len(), frame_count, "{name}");
            if let Some(directory) = std::env::var_os("ZENJXL_CORRECTNESS_OUTPUT_DIR") {
                for (frame, (_, bytes)) in expected.iter().enumerate() {
                    std::fs::write(
                        Path::new(&directory).join(format!("{name}-{frame}.rgba8")),
                        bytes,
                    )
                    .unwrap();
                }
            }
            for simple in [false, true] {
                for chunk in [1, 7, usize::MAX] {
                    assert_eq!(
                        decode_rgba(simple, chunk),
                        expected,
                        "{name}, simple={simple}, chunk={chunk}"
                    );
                }
            }
        }
    }

    /// The pixel format may change between frames, including while
    /// `process()` has already parsed into reference frames: each frame's
    /// pipeline is built for the format current at its header. Upstream
    /// jxl-rs d7ecec1 forbids changes after the first frame header because
    /// its pipelines panicked; here every toggled frame matches a
    /// fixed-format decode byte for byte.
    #[test]
    fn pixel_format_can_change_between_frames() {
        for fixture in [
            "conformance_test_images/animation_icos4d.jxl",
            "conformance_test_images/animation_newtons_cradle.jxl",
            "conformance_test_images/animation_spline.jxl",
            "conformance_test_images/blendmodes.jxl",
        ] {
            let data = crate::util::test::fixture_bytes(fixture);
            for chunk in [64usize, 4096, usize::MAX / 2] {
                let refs = [
                    decode_with_per_frame_formats(&data, chunk, |_| 0),
                    decode_with_per_frame_formats(&data, chunk, |_| 1),
                ];
                let toggled = decode_with_per_frame_formats(&data, chunk, |i| i % 2);
                assert_eq!(toggled.len(), refs[0].len(), "{fixture} chunk={chunk}");
                for (i, (f, bytes)) in toggled.iter().enumerate() {
                    assert!(
                        *bytes == refs[*f][i].1,
                        "{fixture} chunk={chunk}: frame {i} differs from the fixed-format decode"
                    );
                }
            }
        }
    }

    /// Wraps a bare codestream in a minimal container: signature, `ftyp`, and
    /// one sized `jxlc` box holding `codestream`.
    fn wrap_in_jxlc(codestream: &[u8]) -> Vec<u8> {
        let mut out = vec![0, 0, 0, 12, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A];
        out.extend_from_slice(&[0, 0, 0, 20]);
        out.extend_from_slice(b"ftypjxl \0\0\0\0jxl ");
        out.extend_from_slice(&(codestream.len() as u32 + 8).to_be_bytes());
        out.extend_from_slice(b"jxlc");
        out.extend_from_slice(codestream);
        out
    }

    type FirstFrameResult = Result<
        ProcessingResult<JxlDecoder<states::WithImageInfo>, JxlDecoder<states::WithFrameInfo>>,
    >;

    /// Feeds all of `data` and drives the decoder to the first frame's pixel
    /// stage. Returns the result of that `process` call and the RGB8 buffer.
    fn process_first_frame(
        data: &[u8],
        options: JxlDecoderOptions,
    ) -> (FirstFrameResult, Image<u8>) {
        let mut input = data;
        let mut info = match JxlDecoder::<states::Initialized>::new(options)
            .process(&mut input)
            .unwrap()
        {
            ProcessingResult::Complete { result } => result,
            ProcessingResult::NeedsMoreInput { .. } => panic!("header should be complete"),
        };
        let nec = info.current_pixel_format().extra_channel_format.len();
        info.set_pixel_format(JxlPixelFormat::rgb8(nec));
        let (w, h) = info.basic_info().size;
        let mut pixels = Image::<u8>::new((w * 3, h)).unwrap();
        let frame = match info.process(&mut input).unwrap() {
            ProcessingResult::Complete { result } => result,
            ProcessingResult::NeedsMoreInput { .. } => panic!("frame header should be complete"),
        };
        let size = pixels.size();
        let mut bufs = [JxlOutputBuffer::from_image_rect_mut(
            pixels
                .get_rect_mut(Rect {
                    origin: (0, 0),
                    size,
                })
                .into_raw(),
        )];
        let result = frame.process(&mut input, &mut bufs);
        (result, pixels)
    }

    /// A container whose `jxlc` box is complete but whose codestream is cut
    /// short can never finish. By default that is an error rather than an
    /// endless `NeedsMoreInput` (upstream jxl-rs 97e233d); with
    /// `recover_partial_image` the decoder is kept, reports
    /// `codestream_ended()`, and `flush_pixels` renders what was decoded.
    #[test]
    fn truncated_codestream_in_complete_box() {
        let full = crate::util::test::fixture_bytes("green_queen_vardct_e3.jxl");
        let cut = &full[..full.len() * 6 / 10];
        let damaged = wrap_in_jxlc(cut);

        let (result, _) = process_first_frame(&damaged, JxlDecoderOptions::default());
        let err = result
            .err()
            .expect("damaged file must not ask for more input");
        assert!(
            matches!(err.error(), Error::UnexpectedCodestreamBoxEnd),
            "{err:?}"
        );

        let options = JxlDecoderOptions::default().with_recover_partial_image(true);
        let (result, mut pixels) = process_first_frame(&damaged, options);
        let mut decoder = match result.unwrap() {
            ProcessingResult::NeedsMoreInput { fallback, .. } => fallback,
            ProcessingResult::Complete { .. } => panic!("a truncated frame cannot complete"),
        };
        assert!(decoder.codestream_ended());
        let size = pixels.size();
        let mut bufs = [JxlOutputBuffer::from_image_rect_mut(
            pixels
                .get_rect_mut(Rect {
                    origin: (0, 0),
                    size,
                })
                .into_raw(),
        )];
        decoder.flush_pixels(&mut bufs).unwrap();
        let (w, h) = (size.0, size.1);
        let nonzero = (0..h).any(|y| pixels.row(y)[..w].iter().any(|&v| v != 0));
        assert!(nonzero, "flush_pixels recovered no pixels");
    }

    /// Streams that may still be arriving keep asking for input: a bare
    /// codestream, and a container whose `jxlc` box is itself cut short.
    #[test]
    fn truncated_download_still_needs_more_input() {
        let full = crate::util::test::fixture_bytes("green_queen_vardct_e3.jxl");
        let cut_bare = &full[..full.len() * 6 / 10];
        let wrapped = wrap_in_jxlc(&full);
        let cut_container = &wrapped[..wrapped.len() * 6 / 10];
        for (name, data) in [("bare", cut_bare), ("container", cut_container)] {
            let (result, _) = process_first_frame(data, JxlDecoderOptions::default());
            match result.unwrap() {
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    assert!(!fallback.codestream_ended(), "{name}")
                }
                ProcessingResult::Complete { .. } => panic!("{name}: cannot complete"),
            }
        }
    }

    /// `flush_pixels` returns `true` only when new pixels were rendered since
    /// the previous call (upstream jxl-rs #755): a second back-to-back flush
    /// with no new input must report `false`, and a chunked decode of a
    /// multi-group image must report `true` at least once mid-stream.
    #[test]
    fn flush_pixels_reports_new_rendering() {
        const CHUNK: usize = 4096;
        let file = crate::util::test::fixture_bytes("bicycles_web_q85.jxl");
        let mut options = JxlDecoderOptions::default();
        options.limits.max_memory_bytes = None;
        let mut initialized = JxlDecoder::<states::Initialized>::new(options);

        let mut input: &[u8] = &file;
        let mut chunk_input = &input[0..0];

        macro_rules! feed {
            ($decoder:ident $(, $extra:expr)? ; $on_needs_more:expr) => {
                loop {
                    chunk_input =
                        &input[..(chunk_input.len().saturating_add(CHUNK)).min(input.len())];
                    let before = chunk_input.len();
                    let process_result = $decoder.process(&mut chunk_input $(, $extra)?);
                    input = &input[(before - chunk_input.len())..];
                    match process_result.unwrap() {
                        ProcessingResult::Complete { result } => break Some(result),
                        ProcessingResult::NeedsMoreInput { fallback, .. } => {
                            let mut fallback = fallback;
                            #[allow(clippy::redundant_closure_call)]
                            ($on_needs_more)(&mut fallback);
                            if input.is_empty() {
                                break None;
                            }
                            $decoder = fallback;
                        }
                    }
                }
            };
        }

        let mut with_image_info = feed!(initialized; |_f: &mut _| {}).unwrap();

        let num_extra_channels = with_image_info
            .current_pixel_format()
            .extra_channel_format
            .len();
        with_image_info.set_pixel_format(JxlPixelFormat::rgb8(num_extra_channels));
        let (width, height) = with_image_info.basic_info().size;
        let num_samples = with_image_info
            .current_pixel_format()
            .color_type
            .samples_per_pixel();
        let mut pixels = Image::<u8>::new((width * num_samples, height)).unwrap();

        // Nothing has been decoded yet: a flush now must report false.
        {
            let size = pixels.size();
            let mut bufs = [JxlOutputBuffer::from_image_rect_mut(
                pixels
                    .get_rect_mut(Rect {
                        origin: (0, 0),
                        size,
                    })
                    .into_raw(),
            )];
            assert!(
                !with_image_info.flush_pixels(&mut bufs).unwrap(),
                "flush before any frame data must report false"
            );
        }

        let mut with_frame_info = feed!(with_image_info; |_f: &mut _| {}).unwrap();

        let mut saw_render_on_flush = false;
        let mut double_flushes = 0usize;
        {
            let size = pixels.size();
            let mut bufs = [JxlOutputBuffer::from_image_rect_mut(
                pixels
                    .get_rect_mut(Rect {
                        origin: (0, 0),
                        size,
                    })
                    .into_raw(),
            )];
            let complete = feed!(with_frame_info, &mut bufs; |f: &mut JxlDecoder<
                WithFrameInfo,
            >| {
                let first = f.flush_pixels(&mut bufs).unwrap();
                let second = f.flush_pixels(&mut bufs).unwrap();
                assert!(!second, "second flush with no new data must report false");
                saw_render_on_flush |= first;
                double_flushes += 1;
            });
            assert!(complete.is_some(), "unexpected end of input");
        }
        assert!(double_flushes > 4, "expected a chunked multi-chunk decode");
        assert!(
            saw_render_on_flush,
            "expected at least one flush to report newly rendered pixels"
        );
    }

    /// Premultiplied RGBA output from a grayscale image remains gray.
    /// (upstream jxl-rs #903)
    #[test]
    fn test_premultiply_output_grayscale_as_rgba() {
        let file = crate::util::test::fixture_bytes("gray_alpha_lossless.jxl");
        let (buffers, width, height) =
            decode_with_format::<f32>(&file, &JxlPixelFormat::rgba_f32(1), false, true).unwrap();
        let rgba = &buffers[0];

        for y in 0..height {
            let row = rgba.row(y);
            for x in 0..width {
                assert_eq!(row[x * 4], row[x * 4 + 1], "R!=G at ({x},{y})");
                assert_eq!(row[x * 4 + 1], row[x * 4 + 2], "G!=B at ({x},{y})");
            }
        }
    }

    /// CMYK interleaved output matches the RGB color channels for C, M and Y,
    /// and the Black extra channel plane for K. (upstream jxl-rs #891)
    #[test]
    fn test_cmyk_pixel_format() {
        let file = crate::util::test::fixture_bytes("conformance_test_images/cmyk_layers.jxl");

        // cmyk_layers.jxl has two extra channels: Black (index 0) and Alpha
        // (index 1).
        let cmyk_format = JxlPixelFormat::cmyk8(2);
        let reference_format = JxlPixelFormat {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: vec![Some(JxlDataFormat::U8 { bit_depth: 8 }), None],
        };

        for use_simple in [true, false] {
            let (cmyk_buffers, width, height) =
                decode_with_format::<u8>(&file, &cmyk_format, use_simple, false).unwrap();
            let (reference_buffers, _, _) =
                decode_with_format::<u8>(&file, &reference_format, use_simple, false).unwrap();
            let cmyk = &cmyk_buffers[0];
            let rgb = &reference_buffers[0];
            let black = &reference_buffers[1];

            for y in 0..height {
                let cmyk_row = cmyk.row(y);
                let rgb_row = rgb.row(y);
                let black_row = black.row(y);
                for x in 0..width {
                    for c in 0..3 {
                        assert_eq!(
                            cmyk_row[x * 4 + c],
                            rgb_row[x * 3 + c],
                            "CMY mismatch at ({x},{y}) channel {c} (use_simple={use_simple})"
                        );
                    }
                    assert_eq!(
                        cmyk_row[x * 4 + 3],
                        black_row[x],
                        "K mismatch at ({x},{y}) (use_simple={use_simple})"
                    );
                }
            }
        }
    }

    /// Raw CMYK output carries the native ink values, matching libjxl.
    ///
    /// Expected values are libjxl v0.12 `djxl cmyk_layers.jxl out.npy
    /// --norender_spotcolors` (C, M, Y, K, alpha). Before the fix the decoder
    /// folded K into C/M/Y even when asked for CMYK, returning C·K, M·K, Y·K:
    /// 0.0 instead of 1.0 at (135, 14), and wrong on 12,424 pixels in all.
    #[test]
    fn test_cmyk_raw_output_matches_libjxl() {
        let file = crate::util::test::fixture_bytes("conformance_test_images/cmyk_layers.jxl");
        let expected: [((usize, usize), [f32; 4]); 4] = [
            ((135, 14), [1.0, 1.0, 1.0, 0.0]),
            ((98, 311), [0.816_932, 0.681_107, 0.498_039, 0.850_396]),
            ((138, 311), [0.862_699, 0.760_830, 0.623_529, 0.887_797]),
            ((230, 311), [0.740_761, 0.681_107, 0.470_696, 0.850_396]),
        ];
        let f32_le = JxlDataFormat::F32 {
            endianness: crate::api::Endianness::LittleEndian,
        };
        // Interleaved CMYK, and color plus the Black extra channel.
        let interleaved = JxlPixelFormat {
            color_type: JxlColorType::Cmyk,
            color_data_format: Some(f32_le),
            extra_channel_format: vec![None, None],
        };
        let separate = JxlPixelFormat {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(f32_le),
            extra_channel_format: vec![Some(f32_le), None],
        };
        for use_simple in [true, false] {
            let (cmyk, _, _) =
                decode_with_format::<f32>(&file, &interleaved, use_simple, false).unwrap();
            let (split, _, _) =
                decode_with_format::<f32>(&file, &separate, use_simple, false).unwrap();
            for ((x, y), want) in expected {
                let row = cmyk[0].row(y);
                let color = split[0].row(y);
                let black = split[1].row(y);
                let got_interleaved = [row[x * 4], row[x * 4 + 1], row[x * 4 + 2], row[x * 4 + 3]];
                let got_separate = [color[x * 3], color[x * 3 + 1], color[x * 3 + 2], black[x]];
                for (got, layout) in [(got_interleaved, "interleaved"), (got_separate, "separate")]
                {
                    for c in 0..4 {
                        assert!(
                            (got[c] - want[c]).abs() < 1e-5,
                            "({x},{y}) {layout} channel {c}: got {}, libjxl {} (use_simple={use_simple})",
                            got[c],
                            want[c]
                        );
                    }
                }
            }
        }
    }

    /// Requesting CMYK output for a non-CMYK image fails. (upstream jxl-rs #891)
    #[test]
    fn test_cmyk_pixel_format_requires_cmyk_image() {
        let file = crate::util::test::fixture_bytes("basic.jxl");
        let err =
            decode_with_format::<u8>(&file, &JxlPixelFormat::cmyk8(0), false, false).unwrap_err();
        assert!(
            matches!(err.error(), Error::NotCmyk),
            "expected NotCmyk, got {err:?}"
        );
    }

    /// Helper to decode an image with a specific format, with buffers for the
    /// color channels (if requested) plus every requested extra channel plane.
    /// Returns the decoded buffers in process() buffer order.
    fn decode_with_format<T: crate::image::ImageDataType>(
        file: &[u8],
        pixel_format: &JxlPixelFormat,
        use_simple: bool,
        premultiply: bool,
    ) -> Result<(Vec<Image<T>>, usize, usize)> {
        let options = JxlDecoderOptions {
            premultiply_output: premultiply,
            ..JxlDecoderOptions::default().with_limits(
                crate::api::JxlDecoderLimits::default()
                    .with_max_codestream_level(crate::api::JxlCodestreamLevel::Level10),
            )
        };
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file;

        // Advance to image info
        let mut decoder = loop {
            match decoder.process(&mut input)? {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    if input.is_empty() {
                        panic!("Unexpected end of input");
                    }
                    decoder = fallback;
                }
            }
        };
        decoder.set_use_simple_pipeline(use_simple);
        decoder.set_pixel_format(pixel_format.clone());

        let (width, height) = decoder.basic_info().size;
        let num_samples = pixel_format.color_type.samples_per_pixel();

        // Advance to frame info
        let mut decoder = loop {
            match decoder.process(&mut input)? {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    if input.is_empty() {
                        panic!("Unexpected end of input");
                    }
                    decoder = fallback;
                }
            }
        };

        let mut images = Vec::new();
        if pixel_format.color_data_format.is_some() {
            images.push(Image::<T>::new((width * num_samples, height)).unwrap());
        }
        for ec_format in &pixel_format.extra_channel_format {
            if ec_format.is_some() {
                images.push(Image::<T>::new((width, height)).unwrap());
            }
        }
        let mut buffers: Vec<JxlOutputBuffer> = images
            .iter_mut()
            .map(|image| {
                let size = image.size();
                JxlOutputBuffer::from_image_rect_mut(
                    image
                        .get_rect_mut(Rect {
                            origin: (0, 0),
                            size,
                        })
                        .into_raw(),
                )
            })
            .collect();

        // Decode
        loop {
            match decoder.process(&mut input, &mut buffers)? {
                ProcessingResult::Complete { .. } => break,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    if input.is_empty() {
                        panic!("Unexpected end of input");
                    }
                    decoder = fallback;
                }
            }
        }
        drop(buffers);

        Ok((images, width, height))
    }

    /// Regression test for ClusterFuzz issue 5342436251336704
    /// Tests that malformed JXL files with overflow-inducing data don't panic
    // The test tolerates the helper's end-of-input panic through
    // `catch_unwind`, which needs unwinding; wasm32-wasip1 aborts on panic.
    #[cfg(panic = "unwind")]
    #[test]
    fn test_fuzzer_smallbuffer_overflow() {
        use std::panic;

        let data = include_bytes!("../../tests/testdata/fuzzer_smallbuffer_overflow.jxl");

        // The test passes if it doesn't panic with "attempt to add with overflow"
        // It's OK if it returns an error or panics with "Unexpected end of input"
        let result = panic::catch_unwind(|| {
            let _ = decode(data, 1024, false, false, None);
        });

        // If it panicked, make sure it wasn't an overflow panic
        if let Err(e) = result {
            let panic_msg = e
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| e.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            assert!(
                !panic_msg.contains("overflow"),
                "Unexpected overflow panic: {}",
                panic_msg
            );
        }
    }

    fn make_box(ty: &[u8; 4], content: &[u8]) -> Vec<u8> {
        let len = (8 + content.len()) as u32;
        let mut buf = Vec::new();
        buf.extend(len.to_be_bytes());
        buf.extend(ty);
        buf.extend(content);
        buf
    }

    fn add_container_header(container: &mut Vec<u8>) {
        // JXL signature box
        let sig = [
            0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a,
        ];
        // ftyp box
        let ftyp = make_box(b"ftyp", b"jxl \x00\x00\x00\x00jxl ");
        container.extend(&sig);
        container.extend(&ftyp);
    }

    /// Helper to wrap a bare codestream in a JXL container with a jxli frame index box.
    fn wrap_with_frame_index(
        codestream: &[u8],
        tnum: u32,
        tden: u32,
        entries: &[(u64, u64, u64)], // (OFF_delta, T, F)
    ) -> Vec<u8> {
        use crate::util::test::build_frame_index_content;

        let jxli_content = build_frame_index_content(tnum, tden, entries);
        let jxli = make_box(b"jxli", &jxli_content);
        let jxlc = make_box(b"jxlc", codestream);

        let mut container = Vec::new();
        add_container_header(&mut container);
        container.extend(&jxli);
        container.extend(&jxlc);
        container
    }

    /// Helper to wrap a bare codestream in a container split across `jxlp`
    /// boxes. `chunk_starts` are codestream offsets where a new box begins.
    fn wrap_with_jxlp_chunks(codestream: &[u8], chunk_starts: &[usize]) -> Vec<u8> {
        let mut starts = chunk_starts.to_vec();
        starts.sort_unstable();
        starts.dedup();
        if starts.first().copied() != Some(0) {
            starts.insert(0, 0);
        }
        if starts.last().copied() != Some(codestream.len()) {
            starts.push(codestream.len());
        }
        assert!(starts.len() >= 2);

        let mut container = Vec::new();
        add_container_header(&mut container);

        let num_chunks = starts.len() - 1;
        for i in 0..num_chunks {
            let begin = starts[i];
            let end = starts[i + 1];
            assert!(begin <= end && end <= codestream.len());
            let mut payload = Vec::with_capacity(4 + (end - begin));
            let mut index = i as u32;
            if i + 1 == num_chunks {
                index |= 0x8000_0000;
            }
            payload.extend(index.to_be_bytes());
            payload.extend(&codestream[begin..end]);
            container.extend(make_box(b"jxlp", &payload));
        }
        container
    }

    // ---------------------------------------------------------------------
    // Frame scanning + seeking (issue #11, port of upstream jxl-rs #678).
    // ---------------------------------------------------------------------

    /// Feeds `chunk_size` bytes of `input` at a time to a typestate method
    /// that returns a `ProcessingResult`, until it completes.
    macro_rules! advance_chunked {
        ($input:ident, $chunk_input:ident, $chunk_size:expr, $decoder:ident . $method:ident ($($arg:expr),*)) => {
            {
            let mut stalled = 0;
            loop {
                $chunk_input =
                    &$input[..($chunk_input.len().saturating_add($chunk_size)).min($input.len())];
                let available_before = $chunk_input.len();
                let result = $decoder.$method(&mut $chunk_input $(, $arg)*);
                $input = &$input[(available_before - $chunk_input.len())..];
                match result.unwrap() {
                    ProcessingResult::Complete { result } => break result,
                    ProcessingResult::NeedsMoreInput { fallback, .. } => {
                        assert!(!$input.is_empty(), "unexpected end of input");
                        if available_before == $chunk_input.len() && available_before == $input.len() {
                            stalled += 1;
                            assert!(stalled < 64, "decoder stalled with all input offered");
                        } else {
                            stalled = 0;
                        }
                        $decoder = fallback;
                    }
                }
            }
            }
        };
    }

    /// Drives a decoder built from `options` through the whole file with
    /// `process` + `skip_frame` (never decoding pixels), feeding `chunk_size`
    /// bytes at a time, and returns the frames it discovered.
    fn scan_frames_with_options(
        mut input: &[u8],
        chunk_size: usize,
        options: JxlDecoderOptions,
    ) -> Vec<VisibleFrameInfo> {
        let mut chunk_input = &input[0..0];
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut decoder = advance_chunked!(input, chunk_input, chunk_size, decoder.process());
        while decoder.has_more_frames() {
            let mut with_frame =
                advance_chunked!(input, chunk_input, chunk_size, decoder.process());
            decoder = advance_chunked!(input, chunk_input, chunk_size, with_frame.skip_frame());
        }
        decoder.scanned_frames().to_vec()
    }

    /// Header-only scan (`scan_frames_only`), the intended way to build a
    /// seek table.
    fn scan_frames_with_decoder(input: &[u8], chunk_size: usize) -> Vec<VisibleFrameInfo> {
        let mut options = JxlDecoderOptions::default().with_scan_frames_only(true);
        // Same convention as the `decode` helper: corpus files may use
        // Level 10 features; dedicated tests exercise the Level 5 limits.
        options.limits.max_codestream_level = crate::api::options::JxlCodestreamLevel::Level10;
        scan_frames_with_options(input, chunk_size, options)
    }

    /// A decoder that has parsed `data`'s image info and requests f32 output
    /// for the color channels and every extra channel (the same format the
    /// sequential `decode` helper uses, so planes compare bit-exactly).
    ///
    /// Also returns the input left after the image header, for callers that
    /// continue sequentially.
    fn decoder_with_image_info(data: &[u8]) -> (JxlDecoder<states::WithImageInfo>, &[u8]) {
        let mut options = JxlDecoderOptions::default();
        options.limits.max_memory_bytes = None;
        // Same convention as the `decode` helper: corpus files may use
        // Level 10 features; dedicated tests exercise the Level 5 limits.
        options.limits.max_codestream_level = crate::api::options::JxlCodestreamLevel::Level10;
        let decoder = JxlDecoder::<states::Initialized>::new(options);
        image_info_from_decoder(data, decoder)
    }

    fn image_info_from_decoder(
        data: &[u8],
        decoder: JxlDecoder<states::Initialized>,
    ) -> (JxlDecoder<states::WithImageInfo>, &[u8]) {
        let mut input = data;
        let ProcessingResult::Complete {
            result: mut decoder,
        } = decoder.process(&mut input).unwrap()
        else {
            panic!("expected Complete with full data");
        };
        let default_format = decoder.current_pixel_format().clone();
        decoder.set_pixel_format(JxlPixelFormat {
            color_type: default_format.color_type,
            color_data_format: Some(JxlDataFormat::f32()),
            extra_channel_format: default_format
                .extra_channel_format
                .iter()
                .map(|_| Some(JxlDataFormat::f32()))
                .collect(),
        });
        (decoder, input)
    }

    /// Allocates one f32 plane per requested buffer (color interleaved, then
    /// each extra channel), NaN-filled so unwritten pixels are detectable.
    fn output_planes(decoder: &JxlDecoder<states::WithImageInfo>) -> Vec<Image<f32>> {
        let (w, h) = decoder.basic_info().size;
        let fmt = decoder.current_pixel_format();
        let mut planes = vec![
            Image::new_with_value((w * fmt.color_type.samples_per_pixel(), h), f32::NAN).unwrap(),
        ];
        for ecf in fmt.extra_channel_format.iter() {
            if ecf.is_some() {
                planes.push(Image::new_with_value((w, h), f32::NAN).unwrap());
            }
        }
        planes
    }

    fn planes_as_buffers<'a>(planes: &'a mut [Image<f32>]) -> Vec<JxlOutputBuffer<'a>> {
        planes
            .iter_mut()
            .map(|p| {
                let size = p.size();
                JxlOutputBuffer::from_image_rect_mut(
                    p.get_rect_mut(Rect {
                        origin: (0, 0),
                        size,
                    })
                    .into_raw(),
                )
            })
            .collect()
    }

    /// Parses the next frame header and decodes that frame, feeding
    /// `chunk_size` bytes at a time. Returns the decoder and the planes.
    fn decode_next_frame(
        mut decoder: JxlDecoder<states::WithImageInfo>,
        input: &mut &[u8],
        chunk_size: usize,
    ) -> (JxlDecoder<states::WithImageInfo>, Vec<Image<f32>>) {
        // The output size and pixel format are image-level: read them before
        // the typestate transition.
        let mut planes = output_planes(&decoder);
        let mut data = *input;
        let mut chunk_input = &data[0..0];
        let mut with_frame = advance_chunked!(data, chunk_input, chunk_size, decoder.process());
        {
            let mut buffers = planes_as_buffers(&mut planes);
            decoder = advance_chunked!(
                data,
                chunk_input,
                chunk_size,
                with_frame.process(&mut buffers)
            );
        }
        *input = data;
        for plane in &planes {
            let (xs, ys) = plane.size();
            for y in 0..ys {
                assert!(
                    plane.row(y).iter().all(|v| !v.is_nan()),
                    "row {y} of a {xs}x{ys} plane was not fully written"
                );
            }
        }
        (decoder, planes)
    }

    /// Seeks `decoder` to `target`, skips the visible frames the target says
    /// to skip, decodes the target frame feeding `chunk_size` bytes at a
    /// time, and returns the decoder positioned after it plus the planes.
    fn decode_after_seek(
        data: &[u8],
        mut decoder: JxlDecoder<states::WithImageInfo>,
        target: VisibleFrameSeekTarget,
        chunk_size: usize,
    ) -> (JxlDecoder<states::WithImageInfo>, Vec<Image<f32>>, &[u8]) {
        decoder.start_new_frame(target);
        let mut input = &data[target.decode_start_file_offset as usize..];
        // No manual `skip_frame` loop: the decoder passes over
        // `visible_frames_to_skip` frames by itself.
        let (decoder, planes) = decode_next_frame(decoder, &mut input, chunk_size);
        (decoder, planes, input)
    }

    /// For every visible frame of `data`: seek to it with a fresh decoder and
    /// check the pixels match a from-start sequential decode bit for bit.
    fn assert_seek_to_every_frame_matches_sequential(
        data: &[u8],
        expect_bare_codestream: bool,
        chunk_size: usize,
    ) -> Vec<VisibleFrameInfo> {
        let scanned = scan_frames_with_decoder(data, usize::MAX);
        assert!(scanned.len() > 1, "need an animation with several frames");
        let (_, sequential) = decode(data, usize::MAX, false, false, None).unwrap();
        assert_eq!(sequential.len(), scanned.len());

        for frame in &scanned {
            let target = frame
                .seek_target
                .unwrap_or_else(|| panic!("frame {} must be seekable", frame.index));
            assert_eq!(
                target.point.remaining_in_box == u64::MAX,
                expect_bare_codestream,
                "frame {}: remaining_in_box {}",
                frame.index,
                target.point.remaining_in_box
            );
            eprintln!("seeking to visible frame {} via {target:?}", frame.index);
            let (decoder, _) = decoder_with_image_info(data);
            let (_, planes, _) = decode_after_seek(data, decoder, target, chunk_size);
            compare_frames(
                Path::new("start_new_frame_seek"),
                frame.index,
                &sequential[frame.index],
                &planes,
            )
            .unwrap();
        }
        scanned
    }

    fn animation_fixture(name: &str) -> Vec<u8> {
        crate::util::test::fixture_bytes(&format!("conformance_test_images/{name}"))
    }

    #[test]
    fn native_remaining_sprite_noise_matches_exactly() {
        let data = crate::util::test::fixture_bytes("animation_seek_sprite_sheets.jxl");
        // Whole sequential RGB F32 frames from libjxl v0.12.0 a7a9c78
        // (AVX2), captured by `just review-native-oracle`.
        let expected = [
            0x6b258968447c91f6,
            0x80bd54cef6b9276a,
            0xa2817b1e9f13028e,
            0x85bc867ed0fa8b66,
            0x8d1dcbf269bd3836,
            0x34b6d0f4d21ba9e6,
            0x0b5437d4c2818725,
            0x123441531ab91f25,
            0x22fff068c3609f25,
            0x2d8d8352af4c6725,
            0x8b3f965d55d8cf25,
            0x865295dd257bef25,
        ];
        for simple in [false, true] {
            for chunk in [1, 7, usize::MAX] {
                let frames = decode_frames_with_options(
                    &data,
                    chunk,
                    |_| 1,
                    simple,
                    JxlDecoderOptions::default(),
                );
                assert_eq!(frames.len(), expected.len());
                for (frame, ((_, pixels), expected_hash)) in frames.iter().zip(expected).enumerate()
                {
                    assert_eq!(pixels.len(), 64 * 64 * 3 * 4);
                    let hash = pixels
                        .chunks_exact(4)
                        .flat_map(|word| u32::from_ne_bytes(word.try_into().unwrap()).to_le_bytes())
                        .fold(0xcbf29ce484222325u64, |h, b| {
                            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
                        });
                    assert_eq!(
                        hash, expected_hash,
                        "frame {frame}, simple={simple}, chunk={chunk}"
                    );
                }
            }
        }
    }

    #[test]
    fn native_remaining_seek_target_and_continuation() {
        let data = crate::util::test::fixture_bytes("animation_seek_sprite_sheets.jxl");
        let scanned = scan_frames_with_decoder(&data, usize::MAX);
        let target = scanned[9].seek_target.unwrap();
        // RGB F32 LE bytes from libjxl v0.12's Rewind + SkipFrames(9).
        let expected = [0x2d8d8352af4c6725, 0x8b3f965d55d8cf25, 0x865295dd257bef25];
        let compare = |planes: &[Image<f32>], frame: usize| {
            assert_eq!(planes.len(), 1);
            assert_eq!(planes[0].size(), (64 * 3, 64));
            let hash = (0..64)
                .flat_map(|y| planes[0].row(y).iter())
                .flat_map(|value| value.to_bits().to_le_bytes())
                .fold(0xcbf29ce484222325u64, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
                });
            assert_eq!(hash, expected[frame - 9], "frame {frame}");
        };
        for reused in [false, true] {
            let (mut decoder, mut input) = decoder_with_image_info(&data);
            decoder.set_pixel_format(JxlPixelFormat::rgb_f32(0));
            if reused {
                while decoder.has_more_frames() {
                    decoder = decode_next_frame(decoder, &mut input, 7).0;
                }
            }
            let before = decoder.decoded_frames();
            let (mut decoder, planes, mut input) = decode_after_seek(&data, decoder, target, 7);
            compare(&planes, 9);
            let cost = decoder.decoded_frames() - before;
            assert!(
                cost <= 2,
                "sprite seek to 9, reused={reused}: {cost} frames decoded"
            );
            for frame in 10..=11 {
                let (next, planes) = decode_next_frame(decoder, &mut input, 7);
                compare(&planes, frame);
                decoder = next;
            }
            assert!(!decoder.has_more_frames());
        }
    }

    /// Adapt upstream's reused/fresh reverse seeks and forward continuations.
    /// Every compared sample remains exact; reference-cache costs are a
    /// separate upstream optimization absent from this decoder's seek API.
    #[test]
    fn upstream_seek_matches_sequential() {
        for name in [
            "animation_seek_noise_references.jxl",
            "animation_seek_sprite_sheets.jxl",
            "animation_seek_keyframe_then_patches.jxl",
            "animation_seek_empty.jxl",
            "animation_seek_interrupted.jxl",
            "conformance_test_images/animation_icos4d.jxl",
            "conformance_test_images/animation_newtons_cradle.jxl",
            "conformance_test_images/animation_spline.jxl",
            "cropped_traffic_light.jxl",
        ] {
            let data = crate::util::test::fixture_bytes(name);
            let frames = scan_frames_with_decoder(&data, usize::MAX);
            let (_, sequential) = decode(&data, usize::MAX, false, false, None).unwrap();
            assert_eq!(frames.len(), sequential.len(), "{name}");
            let (mut reused, mut input) = decoder_with_image_info(&data);
            while reused.has_more_frames() {
                reused = decode_next_frame(reused, &mut input, usize::MAX).0;
            }
            let backward = (0..frames.len()).rev().map(|target| (target, 3));
            let forward = (0..frames.len()).step_by(2).map(|target| (target, 1));
            for (target, count) in backward.chain(forward) {
                let seek_target = frames[target].seek_target.expect("seekable input");
                for fresh in [false, true] {
                    eprintln!("{name}: seek target {target}, fresh={fresh}");
                    let decoder = if fresh {
                        decoder_with_image_info(&data).0
                    } else {
                        reused
                    };
                    let (mut decoder, actual, mut input) =
                        decode_after_seek(&data, decoder, seek_target, usize::MAX);
                    compare_frames(Path::new(name), target, &sequential[target], &actual).unwrap();
                    for (index, expected) in sequential
                        .iter()
                        .enumerate()
                        .skip(target + 1)
                        .take(count - 1)
                    {
                        let (next, actual) = decode_next_frame(decoder, &mut input, usize::MAX);
                        compare_frames(Path::new(name), index, expected, &actual).unwrap();
                        decoder = next;
                    }
                    reused = decoder;
                }
            }
        }
    }

    #[test]
    fn upstream_seek_after_interrupted_seek() {
        let data = crate::util::test::fixture_bytes("animation_seek_interrupted.jxl");
        let frames = scan_frames_with_decoder(&data, usize::MAX);
        let (_, sequential) = decode(&data, usize::MAX, false, false, None).unwrap();
        let (mut decoder, _) = decoder_with_image_info(&data);
        let target = frames[1].seek_target.unwrap();
        decoder.start_new_frame(target);
        // This decoder's resolved dependency can start after visible frame
        // zero. Interrupt inside the target rather than using the range
        // chosen for upstream's reference-cache implementation.
        let start = target.decode_start_file_offset as usize;
        let end = (frames[1].file_offset.unwrap() as usize + 1).max(start + 1);
        let mut input = &data[start..end];
        let mut stopped_for_input = false;
        for _ in 0..256 {
            if matches!(
                decoder.inner.process(&mut input, None).unwrap(),
                ProcessingResult::NeedsMoreInput { .. }
            ) {
                stopped_for_input = true;
                break;
            }
        }
        assert!(
            stopped_for_input,
            "interrupted seek must exhaust its prefix"
        );
        let (_, actual, _) = decode_after_seek(&data, decoder, frames[0].seek_target.unwrap(), 1);
        compare_frames(Path::new("interrupted"), 0, &sequential[0], &actual).unwrap();
    }

    #[test]
    fn upstream_scan_frames_only_empty_followup_502853162() {
        let data: &[u8] = &[
            0xff, 0x0a, 0x31, 0xbd, 0xa2, 0xd0, 0x2a, 0x18, 0x07, 0x00, 0x01, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x0f, 0xa0, 0x26, 0x00, 0xff,
        ];
        let mut decoder =
            JxlDecoderInner::new(JxlDecoderOptions::default().with_scan_frames_only(true));
        let mut input = data;
        for _ in 0..256 {
            if matches!(
                decoder.process(&mut input, None).unwrap(),
                ProcessingResult::NeedsMoreInput { .. }
            ) {
                return;
            }
            if !decoder.has_more_frames() {
                return;
            }
        }
        panic!("bounded scan driver exhausted");
    }

    #[test]
    fn upstream_rgb16_unaligned_output() {
        let data =
            include_bytes!("../../tests/testdata/image-integration/image_integration_rgb16.jxl");
        for simple in [false, true] {
            let (mut decoder, mut input) = decoder_with_image_info(data);
            assert_eq!(decoder.basic_info().size, (2, 1));
            assert_eq!(decoder.basic_info().bit_depth.bits_per_sample(), 16);
            decoder.set_use_simple_pipeline(simple);
            decoder.set_pixel_format(JxlPixelFormat {
                color_type: crate::api::JxlColorType::Rgb,
                color_data_format: Some(JxlDataFormat::U16 {
                    endianness: crate::api::Endianness::native(),
                    bit_depth: 16,
                }),
                extra_channel_format: vec![],
            });
            let ProcessingResult::Complete { result: frame } = decoder.process(&mut input).unwrap()
            else {
                panic!("incomplete frame header");
            };
            // Starting from u16 storage guarantees the one-byte offset is
            // unaligned, independently of this target's stack placement.
            let mut aligned = [0xa5a5_u16; 7];
            let storage: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned);
            assert_eq!(storage[1..].as_ptr().addr() % 2, 1);
            let mut buffers = [JxlOutputBuffer::new(&mut storage[1..13], 1, 12)];
            assert!(matches!(
                frame.process(&mut input, &mut buffers).unwrap(),
                ProcessingResult::Complete { .. }
            ));
            let expected: Vec<u8> = [u16::MAX, 0, 0, 32768, u16::MAX, 0]
                .into_iter()
                .flat_map(u16::to_ne_bytes)
                .collect();
            assert_eq!(&storage[1..13], expected);
            assert_eq!(storage[0], 0xa5);
            assert_eq!(storage[13], 0xa5);
        }
    }

    #[test]
    fn upstream_decoder_reset_after_partial_input() {
        let names = [
            "basic.jxl",
            "with_preview.jxl",
            "3x3_srgb_lossless.jxl",
            "has_permutation_with_container.jxl",
            "lossy_with_icc.jxl",
        ];
        let files: Vec<_> = names
            .iter()
            .map(|name| crate::util::test::fixture_bytes(name))
            .collect();
        let mut inner = Box::new(JxlDecoderInner::new(JxlDecoderOptions::default()));
        for data in &files {
            let (_, expected) = decode(data, usize::MAX, false, false, None).unwrap();
            for prefix in [0, 1, data.len() / 2, data.len()] {
                inner.reset();
                let mut input = &data[..prefix];
                for _ in 0..256 {
                    if matches!(
                        inner.process(&mut input, None).unwrap(),
                        ProcessingResult::NeedsMoreInput { .. }
                    ) || !inner.has_more_frames()
                    {
                        break;
                    }
                }
                inner.reset();
                assert!(inner.basic_info().is_none());
                assert!(inner.scanned_frames().is_empty());
                let initialized = JxlDecoder::<states::Initialized>::wrap_inner(inner);
                let (mut decoder, mut input) = image_info_from_decoder(data, initialized);
                for (index, expected) in expected.iter().enumerate() {
                    let (next, actual) = decode_next_frame(decoder, &mut input, 7);
                    compare_frames(Path::new("reset"), index, expected, &actual).unwrap();
                    decoder = next;
                }
                assert!(!decoder.has_more_frames());
                inner = decoder.inner;
            }
        }
    }

    #[test]
    fn test_start_new_frame_bare_codestream_icos4d() {
        let data = animation_fixture("animation_icos4d_5.jxl");
        assert_seek_to_every_frame_matches_sequential(&data, true, usize::MAX);
    }

    #[test]
    fn test_start_new_frame_bare_codestream_spline() {
        let data = animation_fixture("animation_spline.jxl");
        assert_seek_to_every_frame_matches_sequential(&data, true, usize::MAX);
    }

    #[test]
    fn test_start_new_frame_bare_codestream_newtons_cradle() {
        let data = animation_fixture("animation_newtons_cradle.jxl");
        assert_seek_to_every_frame_matches_sequential(&data, true, usize::MAX);
    }

    /// The seek path must also work when the input arrives in small pieces
    /// (`NeedsMoreInput` round trips after `start_new_frame`).
    #[test]
    fn test_start_new_frame_chunked_input() {
        let data = animation_fixture("animation_spline.jxl");
        assert_seek_to_every_frame_matches_sequential(&data, true, 100);
    }

    #[test]
    fn test_start_new_frame_boxed_jxlc() {
        let codestream = animation_fixture("animation_icos4d_5.jxl");
        let entries = vec![(0u64, 100u64, 1u64), (500, 100, 1), (600, 100, 1)];
        let container = wrap_with_frame_index(&codestream, 1, 1000, &entries);
        assert_seek_to_every_frame_matches_sequential(&container, false, usize::MAX);
    }

    /// One `jxlp` box per visible frame: every frame starts exactly at a box
    /// boundary, so the previous frame ends its box and the seek point has
    /// to carry the new box's remaining length and index.
    #[test]
    fn test_start_new_frame_jxlp_per_visible_frame() {
        let codestream = animation_fixture("animation_icos4d_5.jxl");
        let scanned = scan_frames_with_decoder(&codestream, usize::MAX);
        let chunk_starts: Vec<usize> = scanned
            .iter()
            .map(|f| f.file_offset.expect("bare codestream offsets are known") as usize)
            .collect();
        assert_eq!(chunk_starts.len(), scanned.len());
        let container = wrap_with_jxlp_chunks(&codestream, &chunk_starts);
        assert_seek_to_every_frame_matches_sequential(&container, false, usize::MAX);
    }

    /// Fine `jxlp` chunks: box boundaries fall inside frame headers, TOCs and
    /// section data, and frames start at arbitrary positions inside a box
    /// (including right after a box boundary, where the previous frame's
    /// over-read tail sits in the non-section buffer).
    #[test]
    fn test_start_new_frame_jxlp_fine_chunks() {
        let codestream = animation_fixture("animation_spline.jxl");
        for step in [97usize, 512, 1000] {
            eprintln!("jxlp chunk step {step}");
            let chunk_starts: Vec<usize> = (0..codestream.len()).step_by(step).collect();
            let container = wrap_with_jxlp_chunks(&codestream, &chunk_starts);
            assert_seek_to_every_frame_matches_sequential(&container, false, usize::MAX);
            assert_seek_to_every_frame_matches_sequential(&container, false, 333);
        }
    }

    /// Seeking backwards after the whole animation has been decoded: the last
    /// frame consumed the live `DecoderState`, so the seek must rebuild one.
    #[test]
    fn test_start_new_frame_after_last_frame() {
        let data = animation_fixture("animation_icos4d_5.jxl");
        let (_, sequential) = decode(&data, usize::MAX, false, false, None).unwrap();
        let (mut decoder, mut input) = decoder_with_image_info(&data);
        while decoder.has_more_frames() {
            let (d, _) = decode_next_frame(decoder, &mut input, usize::MAX);
            decoder = d;
        }
        let scanned = decoder.scanned_frames().to_vec();
        assert_eq!(scanned.len(), sequential.len());
        assert!(!decoder.has_more_frames());

        for index in [1usize, 0, scanned.len() - 1] {
            let target = scanned[index].seek_target.unwrap();
            let (d, planes, _) = decode_after_seek(&data, decoder, target, usize::MAX);
            decoder = d;
            compare_frames(
                Path::new("seek_after_end"),
                index,
                &sequential[index],
                &planes,
            )
            .unwrap();
        }
    }

    /// After a seek, sequential playback continues correctly (as long as no
    /// later frame depends on something before the seek start, which the
    /// scan guarantees here).
    #[test]
    fn test_start_new_frame_then_play_forward() {
        let data = animation_fixture("animation_newtons_cradle.jxl");
        let (_, sequential) = decode(&data, usize::MAX, false, false, None).unwrap();
        let scanned = scan_frames_with_decoder(&data, usize::MAX);
        let start_index = 2;
        let target = scanned[start_index].seek_target.unwrap();
        for f in &scanned[start_index..] {
            assert!(
                f.seek_target.unwrap().decode_start_file_offset >= target.decode_start_file_offset,
                "fixture no longer suits this test: frame {} depends on data before frame {start_index}",
                f.index
            );
        }

        let (decoder, _) = decoder_with_image_info(&data);
        let (mut decoder, planes, mut input) =
            decode_after_seek(&data, decoder, target, usize::MAX);
        compare_frames(
            Path::new("play_forward"),
            start_index,
            &sequential[start_index],
            &planes,
        )
        .unwrap();
        let mut index = start_index + 1;
        while decoder.has_more_frames() {
            let (d, planes) = decode_next_frame(decoder, &mut input, usize::MAX);
            decoder = d;
            compare_frames(
                Path::new("play_forward"),
                index,
                &sequential[index],
                &planes,
            )
            .unwrap();
            index += 1;
        }
        assert_eq!(
            index,
            sequential.len(),
            "playback must reach the last frame"
        );
        // The frames seen since the seek were re-recorded consistently.
        assert_eq!(decoder.scanned_frames(), &scanned[..]);
        assert_eq!(decoder.file_length(), Some(data.len() as u64));
    }

    /// The noise RNG is seeded from `DecoderState`'s frame counters, so a seek
    /// must restore the counters a sequential decode would have had at the
    /// target, not start from zero.
    #[test]
    fn test_start_new_frame_restores_frame_counters() {
        let data = animation_fixture("animation_icos4d_5.jxl");
        let scanned = scan_frames_with_decoder(&data, usize::MAX);
        let target_index = 3;
        assert!(scanned.len() > target_index);

        // Sequential: parse headers up to (and including) the target frame.
        let (mut sequential, mut input) = decoder_with_image_info(&data);
        for _ in 0..target_index {
            let (d, _) = decode_next_frame(sequential, &mut input, usize::MAX);
            sequential = d;
        }
        let ProcessingResult::Complete { result: sequential } =
            sequential.process(&mut input).unwrap()
        else {
            panic!("need more input")
        };
        let seq_state = sequential.inner.decoder_state_for_test().unwrap();
        let expected = (
            seq_state.visible_frame_index,
            seq_state.nonvisible_frame_index,
        );
        assert_eq!(expected.0, target_index + 1);

        // Seek: parse the target frame's header the same way.
        let (mut seeked, _) = decoder_with_image_info(&data);
        let target = scanned[target_index].seek_target.unwrap();
        assert_eq!(target.visible_frames_to_skip, 0);
        seeked.start_new_frame(target);
        let mut input = &data[target.decode_start_file_offset as usize..];
        let ProcessingResult::Complete { result: seeked } = seeked.process(&mut input).unwrap()
        else {
            panic!("need more input")
        };
        let state = seeked.inner.decoder_state_for_test().unwrap();
        assert_eq!(
            (state.visible_frame_index, state.nonvisible_frame_index),
            expected,
            "frame counters after a seek must match the sequential decode"
        );
    }

    #[test]
    fn test_start_new_frame_before_image_info_errors() {
        let data = animation_fixture("animation_icos4d_5.jxl");
        let target = scan_frames_with_decoder(&data, usize::MAX)[1]
            .seek_target
            .unwrap();
        let mut inner = JxlDecoderInner::new(JxlDecoderOptions::default());
        let err = inner.start_new_frame(target).unwrap_err();
        assert!(matches!(err.error(), Error::SeekBeforeImageInfo), "{err:?}");
        assert_eq!(
            err.error().kind(),
            crate::error::ErrorClass::OutputConfiguration
        );
    }

    /// A normal pixel-producing decode records the same seek table as a
    /// header-only scan.
    #[test]
    fn test_scanned_frames_identical_for_decode_and_scan() {
        for name in [
            "animation_icos4d_5.jxl",
            "animation_spline.jxl",
            "animation_newtons_cradle.jxl",
        ] {
            let data = animation_fixture(name);
            let scanned = scan_frames_with_decoder(&data, usize::MAX);
            let (mut decoder, mut input) = decoder_with_image_info(&data);
            while decoder.has_more_frames() {
                let (d, _) = decode_next_frame(decoder, &mut input, usize::MAX);
                decoder = d;
            }
            assert_eq!(decoder.scanned_frames(), &scanned[..], "{name}");
            // And so does a plain `skip_frame` pass without `scan_frames_only`.
            let skipped = scan_frames_with_options(&data, usize::MAX, JxlDecoderOptions::default());
            assert_eq!(skipped, scanned, "{name}");
        }
    }

    #[test]
    fn test_scan_still_image() {
        let data = crate::util::test::fixture_bytes("green_queen_vardct_e3.jxl");
        let frames = scan_frames_with_decoder(&data, usize::MAX);
        assert_eq!(frames.len(), 1);
        let f = &frames[0];
        assert!(f.is_last);
        assert!(f.is_keyframe);
        assert_eq!(f.duration_ms, 0.0);
        assert_eq!(f.duration_ticks, 0);
        let target = f.seek_target.unwrap();
        assert_eq!(Some(target.decode_start_file_offset), f.file_offset);
        assert_eq!(target.visible_frames_to_skip, 0);
        assert_eq!(target.point.remaining_in_box, u64::MAX);
    }

    /// A header-only scan allocates no per-frame pixel buffers: it finds the
    /// codestream end of a multi-frame file under a memory limit far below
    /// one frame's size (zenjxl inventory walker).
    #[test]
    fn test_scan_needs_no_frame_memory() {
        let data = animation_fixture("animation_icos4d_5.jxl");
        let mut options = JxlDecoderOptions::default().with_scan_frames_only(true);
        options.limits.max_memory_bytes = Some(64 * 1024);
        let mut input: &[u8] = &data;
        let decoder = JxlDecoder::<states::Initialized>::new(options);
        let ProcessingResult::Complete {
            result: mut decoder,
        } = decoder.process(&mut input).unwrap()
        else {
            panic!("incomplete header");
        };
        while decoder.has_more_frames() {
            let ProcessingResult::Complete { result: with_frame } =
                decoder.process(&mut input).unwrap()
            else {
                panic!("incomplete frame header");
            };
            let ProcessingResult::Complete { result } = with_frame.skip_frame(&mut input).unwrap()
            else {
                panic!("incomplete frame");
            };
            decoder = result;
        }
        assert_eq!(decoder.file_length(), Some(data.len() as u64));
    }

    /// `codestream_length` counts codestream bytes only: it is independent of
    /// box headers, `jxlp` index words, junk inside a codestream box and boxes
    /// after the codestream (`file_length` is not, for `jxlp` containers).
    #[test]
    fn test_codestream_length_ignores_container_framing() {
        fn bx(out: &mut Vec<u8>, ty: &[u8; 4], p: &[u8]) {
            out.extend((8 + p.len() as u32).to_be_bytes());
            out.extend(ty);
            out.extend(p);
        }
        fn jxlp(out: &mut Vec<u8>, idx: u32, last: bool, p: &[u8]) {
            let mut q = (idx | if last { 0x8000_0000 } else { 0 })
                .to_be_bytes()
                .to_vec();
            q.extend(p);
            bx(out, b"jxlp", &q);
        }
        fn length(data: &[u8]) -> Option<u64> {
            let options = JxlDecoderOptions::default().with_scan_frames_only(true);
            let mut input: &[u8] = data;
            let decoder = JxlDecoder::<states::Initialized>::new(options);
            let ProcessingResult::Complete {
                result: mut decoder,
            } = decoder.process(&mut input).unwrap()
            else {
                panic!("incomplete header");
            };
            while decoder.has_more_frames() {
                let ProcessingResult::Complete { result: wf } =
                    decoder.process(&mut input).unwrap()
                else {
                    panic!("incomplete frame header");
                };
                let ProcessingResult::Complete { result } = wf.skip_frame(&mut input).unwrap()
                else {
                    panic!("incomplete frame");
                };
                decoder = result;
            }
            decoder.codestream_length()
        }
        let cs = animation_fixture("animation_icos4d_5.jxl");
        let n = cs.len() as u64;
        assert_eq!(length(&cs), Some(n), "bare");
        let head = |out: &mut Vec<u8>| {
            out.extend([0, 0, 0, 12, b'J', b'X', b'L', b' ', 13, 10, 0x87, 10]);
            bx(out, b"ftyp", b"jxl \0\0\0\0jxl ");
        };
        let mut f = vec![];
        head(&mut f);
        bx(&mut f, b"jxlc", &cs);
        bx(&mut f, b"Exif", b"\0\0\0\0x");
        assert_eq!(length(&f), Some(n), "jxlc + Exif");
        let mut padded = cs.clone();
        padded.extend(vec![7u8; 100]);
        let mut f = vec![];
        head(&mut f);
        bx(&mut f, b"jxlc", &padded);
        assert_eq!(length(&f), Some(n), "junk inside jxlc");
        for cut in [10, cs.len() / 2, cs.len() - 1] {
            let mut f = vec![];
            head(&mut f);
            jxlp(&mut f, 0, false, &cs[..cut]);
            jxlp(&mut f, 1, true, &cs[cut..]);
            assert_eq!(length(&f), Some(n), "jxlp split at {cut}");
        }
        let mut f = vec![];
        head(&mut f);
        jxlp(&mut f, 0, false, &padded);
        jxlp(&mut f, 1, true, b"MORE");
        assert_eq!(length(&f), Some(n), "junk inside jxlp");
    }

    /// After a seek, `codestream_length` counts from the seek point (it is
    /// documented as seek-relative).
    #[test]
    fn test_codestream_length_after_a_seek_is_seek_relative() {
        let data = animation_fixture("animation_icos4d_5.jxl");
        let scanned = scan_frames_with_decoder(&data, usize::MAX);
        let target = scanned.last().unwrap().seek_target.expect("seekable");
        let (decoder, _) = decoder_with_image_info(&data);
        let (decoder, _planes, _input) = decode_after_seek(&data, decoder, target, usize::MAX);
        assert_eq!(decoder.file_length(), Some(data.len() as u64));
        assert_eq!(
            decoder.codestream_length(),
            Some(data.len() as u64 - target.decode_start_file_offset)
        );
    }

    #[test]
    fn test_scan_bare_animation() {
        let data = animation_fixture("animation_icos4d_5.jxl");
        let frames = scan_frames_with_decoder(&data, usize::MAX);
        assert!(frames.len() > 1, "expected multiple frames");
        for (i, frame) in frames.iter().enumerate() {
            assert_eq!(frame.index, i);
            assert_eq!(frame.is_last, i + 1 == frames.len());
            assert!(frame.duration_ticks > 0 || frame.is_last);
            assert_eq!(frame.duration_ms > 0.0, frame.duration_ticks > 0);
        }
        assert!(frames[0].is_keyframe);
        assert_eq!(
            Some(frames[0].seek_target.unwrap().decode_start_file_offset),
            frames[0].file_offset
        );
        // Frame headers are laid out in file order, after the image header.
        assert!(frames[0].file_offset.unwrap() > 0);
        for w in frames.windows(2) {
            assert!(
                w[1].file_offset.unwrap() > w[0].file_offset.unwrap(),
                "frame {} offset {:?} should be > frame {} offset {:?}",
                w[1].index,
                w[1].file_offset,
                w[0].index,
                w[0].file_offset,
            );
        }
    }

    /// Scanning must produce the same table whether the file arrives in one
    /// piece or in small chunks (the frame-start capture is re-entered).
    #[test]
    fn test_scan_incremental() {
        for name in ["animation_icos4d_5.jxl", "animation_spline.jxl"] {
            let data = animation_fixture(name);
            let whole = scan_frames_with_decoder(&data, usize::MAX);
            for chunk in [1usize, 7, 128] {
                assert_eq!(
                    scan_frames_with_decoder(&data, chunk),
                    whole,
                    "{name}/{chunk}"
                );
            }
            assert!(whole.len() > 1);
            assert!(whole.last().unwrap().is_last);
        }
    }

    #[test]
    fn test_scan_decode_start_file_offset_consistency() {
        let data = animation_fixture("animation_newtons_cradle.jxl");
        let frames = scan_frames_with_decoder(&data, usize::MAX);
        for frame in &frames {
            let target = frame.seek_target.unwrap();
            assert!(
                target.decode_start_file_offset <= frame.file_offset.unwrap(),
                "frame {}: decode_start_file_offset {} > file_offset {:?}",
                frame.index,
                target.decode_start_file_offset,
                frame.file_offset,
            );
            assert_eq!(
                frame.is_keyframe,
                target.visible_frames_to_skip == 0,
                "frame {}: keyframe flag should match visible_frames_to_skip",
                frame.index,
            );
        }
    }

    /// The preview frame is not a visible frame of the animation: it is
    /// skipped (also in the header-only scan path) and the main frame that
    /// follows it is the one recorded.
    #[test]
    fn test_scan_with_preview() {
        let data = crate::util::test::fixture_bytes("with_preview.jxl");
        let frames = scan_frames_with_decoder(&data, usize::MAX);
        assert_eq!(frames.len(), 1, "{frames:?}");
        assert!(frames[0].is_last);
        assert!(frames[0].is_keyframe);
        // The scan agrees with a real decode of the same file.
        let (_, decoded) = decode(&data, usize::MAX, false, false, None).unwrap();
        assert_eq!(decoded.len(), 1);
        let target = frames[0].seek_target.unwrap();
        let (_, planes, _) =
            decode_after_seek(&data, decoder_with_image_info(&data).0, target, usize::MAX);
        compare_frames(Path::new("preview_seek"), 0, &decoded[0], &planes).unwrap();
    }

    /// A frame with patches depends on the (invisible) dictionary frame that
    /// precedes it: its seek starts there, with no visible frame to skip.
    #[test]
    fn test_scan_patches_decode_start_at_dictionary_frame() {
        let data = crate::util::test::fixture_bytes("grayscale_patches_var_dct.jxl");
        let frames = scan_frames_with_decoder(&data, usize::MAX);
        assert_eq!(frames.len(), 1);
        let f = &frames[0];
        let target = f.seek_target.unwrap();
        assert!(
            target.decode_start_file_offset < f.file_offset.unwrap(),
            "decode must start at the patch dictionary frame: {target:?} vs {:?}",
            f.file_offset
        );
        assert_eq!(target.visible_frames_to_skip, 0);
        assert!(f.is_keyframe);
        // Seeking there reproduces the sequential decode (patches applied).
        let (_, decoded) = decode(&data, usize::MAX, false, false, None).unwrap();
        let (_, planes, _) =
            decode_after_seek(&data, decoder_with_image_info(&data).0, target, usize::MAX);
        compare_frames(Path::new("patches_seek"), 0, &decoded[0], &planes).unwrap();
    }

    #[test]
    fn reordered_jxlp_frames_are_explicitly_nonseekable() {
        let data = crate::util::test::fixture_bytes("ooo_jxlp_multiframe.jxl");
        for chunk in [1, 7, usize::MAX] {
            let frames = scan_frames_with_decoder(&data, chunk);
            assert_eq!(frames.len(), 2);
            assert_eq!(
                frames
                    .iter()
                    .map(|f| f.seek_target.is_some())
                    .collect::<Vec<_>>(),
                [false, false]
            );
        }
    }

    /// Seeks to every visible frame of every fixture and checks the pixels
    /// against the from-start sequential decode, bit for bit. Also proves
    /// the corpus exercises the "pass over earlier visible frames" path
    /// (blending / reference-dependent animations), so `start_new_frame`'s
    /// internal skipping is covered, not just independent keyframes.
    #[test]
    fn seek_every_visible_frame_sweep() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let dependent_frames = AtomicUsize::new(0);
        let check = |path: &Path| -> Result<()> {
            let data = std::fs::read(path).map_err(|e| at!(Error::from(e)))?;
            let (_, sequential) = decode(&data, usize::MAX, false, false, None)?;
            let scanned = scan_frames_with_decoder(&data, usize::MAX);
            assert_eq!(
                scanned.len(),
                sequential.len(),
                "{}: scan and decode disagree on the visible frame count",
                path.display()
            );
            let reordered_fixture = path
                .file_name()
                .is_some_and(|name| name == "ooo_jxlp_multiframe.jxl");
            if reordered_fixture {
                assert_eq!(scanned.len(), 2);
                assert!(scanned.iter().all(|frame| frame.seek_target.is_none()));
            }
            for frame in &scanned {
                if reordered_fixture {
                    // Only this named fixture has an explicit nonseekable contract.
                    // Every ordinary fixture still requires a usable seek target.
                    assert!(frame.seek_target.is_none());
                    continue;
                }
                let target = frame.seek_target.unwrap_or_else(|| {
                    panic!("{}: frame {} not seekable", path.display(), frame.index)
                });
                if target.visible_frames_to_skip > 0 {
                    dependent_frames.fetch_add(1, Ordering::Relaxed);
                }
                let (decoder, _) = decoder_with_image_info(&data);
                let (_, planes, _) = decode_after_seek(&data, decoder, target, usize::MAX);
                compare_frames(path, frame.index, &sequential[frame.index], &planes)?;
            }
            Ok(())
        };
        run_fixture_sweep("seek_every_visible_frame", check);
        assert!(
            dependent_frames.load(Ordering::Relaxed) > 0,
            "no fixture has a visible frame that depends on an earlier visible frame; \
             the internal skip path after start_new_frame is untested"
        );
    }

    #[test]
    fn test_frame_index_parsed_from_container() {
        // Read a bare animation codestream and wrap it in a container with a jxli box.
        let codestream = std::fs::read(crate::util::test::fixture_path(
            "conformance_test_images/animation_icos4d_5.jxl",
        ))
        .unwrap();

        // Create synthetic frame index entries (delta offsets).
        // These are synthetic -- we don't know real frame offsets, but we can verify parsing.
        let entries = vec![
            (0u64, 100u64, 1u64), // Frame 0 at offset 0
            (500, 100, 1),        // Frame 1 at offset 500
            (600, 100, 1),        // Frame 2 at offset 1100
        ];

        let container = wrap_with_frame_index(&codestream, 1, 1000, &entries);

        // Decode with a large chunk size so the jxli box is fully consumed.
        let options = JxlDecoderOptions::default();
        let mut dec = JxlDecoder::<states::Initialized>::new(options);
        let mut input: &[u8] = &container;
        let dec = loop {
            match dec.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    if input.is_empty() {
                        panic!("Unexpected end of input");
                    }
                    dec = fallback;
                }
            }
        };

        // Check that frame index was parsed.
        let fi = dec.frame_index().expect("frame_index should be Some");
        assert_eq!(fi.num_frames(), 3);
        assert_eq!(fi.tnum, 1);
        assert_eq!(fi.tden.get(), 1000);
        // Verify absolute offsets (accumulated from deltas)
        assert_eq!(fi.entries[0].codestream_offset, 0);
        assert_eq!(fi.entries[1].codestream_offset, 500);
        assert_eq!(fi.entries[2].codestream_offset, 1100);
        assert_eq!(fi.entries[0].duration_ticks, 100);
        assert_eq!(fi.entries[2].frame_count, 1);
    }

    #[test]
    fn test_frame_index_none_for_bare_codestream() {
        // A bare codestream has no container, so no frame index.
        let data = std::fs::read(crate::util::test::fixture_path(
            "conformance_test_images/animation_icos4d_5.jxl",
        ))
        .unwrap();
        let options = JxlDecoderOptions::default();
        let mut dec = JxlDecoder::<states::Initialized>::new(options);
        let mut input: &[u8] = &data;
        let dec = loop {
            match dec.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    if input.is_empty() {
                        panic!("Unexpected end of input");
                    }
                    dec = fallback;
                }
            }
        };
        assert!(dec.frame_index().is_none());
    }

    /// Regression test for Chromium ClusterFuzz issue 474401148.
    #[test]
    fn test_fuzzer_xyb_icc_no_panic() {
        use crate::api::ProcessingResult;

        #[rustfmt::skip]
        let data: &[u8] = &[
            0xff, 0x0a, 0x01, 0x00, 0x00, 0x04, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x11, 0x25, 0x00,
        ];

        let opts = JxlDecoderOptions::default();
        let mut decoder = JxlDecoderInner::new(opts);
        let mut input = data;

        if let Ok(ProcessingResult::Complete { .. }) = decoder.process(&mut input, None)
            && let Some(profile) = decoder.output_color_profile()
        {
            let _ = profile.try_as_icc();
        }
    }

    #[test]
    fn test_pixel_limit_enforcement() {
        // Load a test image - green_queen is 256x256 = 65536 pixels
        let input =
            std::fs::read(crate::util::test::fixture_path("green_queen_vardct_e3.jxl")).unwrap();

        // Create options with a very restrictive pixel limit (smaller than the image)
        let mut options = JxlDecoderOptions::default();
        options.limits.max_pixels = Some(100); // Only 100 pixels allowed

        let decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input_slice = &input[..];

        // The decoder should fail when parsing the header with LimitExceeded error
        let result = decoder.process(&mut input_slice);
        match result {
            Err(err) => {
                assert!(
                    matches!(
                        err.error(),
                        Error::LimitExceeded {
                            resource: "pixels",
                            ..
                        }
                    ),
                    "Expected LimitExceeded for pixels, got {:?}",
                    err
                );
            }
            Ok(ProcessingResult::NeedsMoreInput { .. }) => {
                panic!("Expected error, got needs more input");
            }
            Ok(ProcessingResult::Complete { .. }) => {
                panic!("Expected error, got success");
            }
        }
    }

    #[test]
    fn test_restrictive_limits_preset() {
        // Verify the restrictive preset is reasonable
        let limits = crate::api::JxlDecoderLimits::restrictive();
        assert_eq!(limits.max_pixels, Some(120_000_000));
        assert_eq!(limits.max_extra_channels, Some(16));
        assert_eq!(limits.max_icc_size, Some(16 << 20));
        assert_eq!(limits.max_tree_size, Some(1 << 20));
        assert_eq!(limits.max_patches, Some(1 << 16));
        assert_eq!(limits.max_spline_points, Some(1 << 16));
        assert_eq!(limits.max_reference_frames, Some(2));
        assert_eq!(limits.max_memory_bytes, Some(1 << 30));
    }

    #[test]
    fn test_extra_channel_metadata() {
        let file = std::fs::read(crate::util::test::fixture_path("extra_channels.jxl")).unwrap();
        let options = JxlDecoderOptions::default();
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file.as_slice();
        let decoder = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => decoder = fallback,
            }
        };
        let info = decoder.basic_info();
        // extra_channels.jxl should have at least one extra channel
        assert!(
            !info.extra_channels.is_empty(),
            "expected at least one extra channel"
        );

        // Verify all new fields are populated
        for ec in &info.extra_channels {
            // bits_per_sample should be a reasonable value
            assert!(
                ec.bits_per_sample > 0 && ec.bits_per_sample <= 32,
                "unexpected bits_per_sample: {}",
                ec.bits_per_sample
            );
            // dim_shift should be <= 3
            assert!(ec.dim_shift <= 3, "unexpected dim_shift: {}", ec.dim_shift);
        }
    }

    #[test]
    fn test_extra_channel_alpha_with_new_fields() {
        use crate::headers::extra_channels::ExtraChannel;

        // 3x3a has alpha
        let file =
            std::fs::read(crate::util::test::fixture_path("3x3a_srgb_lossless.jxl")).unwrap();
        let options = JxlDecoderOptions::default();
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file.as_slice();
        let decoder = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => decoder = fallback,
            }
        };
        let info = decoder.basic_info();
        // Should have exactly one extra channel of type Alpha
        assert_eq!(info.extra_channels.len(), 1);
        let alpha = &info.extra_channels[0];
        assert_eq!(alpha.ec_type, ExtraChannel::Alpha);
        assert!(alpha.bits_per_sample > 0);
        // Default alpha channels typically have dim_shift 0 (full resolution)
        assert_eq!(alpha.dim_shift, 0);
    }

    #[test]
    fn test_preview_metadata_in_basic_info() {
        // with_preview.jxl has a preview; basic.jxl does not
        let file = std::fs::read(crate::util::test::fixture_path("with_preview.jxl")).unwrap();
        let options = JxlDecoderOptions::default();
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = file.as_slice();
        let decoder = loop {
            match decoder.process(&mut input).unwrap() {
                ProcessingResult::Complete { result } => break result,
                ProcessingResult::NeedsMoreInput { fallback, .. } => decoder = fallback,
            }
        };
        let info = decoder.basic_info();
        let (pw, ph) = info.preview_size.expect("expected preview_size");
        assert!(pw > 0 && ph > 0, "preview dimensions should be positive");
    }

    #[test]
    fn test_stop_cancellation() {
        use almost_enough::Stopper;
        use enough::Stop;

        let stop = Stopper::new();
        assert!(!stop.should_stop());
        stop.cancel();
        assert!(stop.should_stop());
        // Verify it integrates with our error type
        let result: crate::error::Result<()> =
            stop.check().map_err(|e| at!(crate::error::Error::from(e)));
        assert!(matches!(
            result,
            Err(e) if matches!(e.error(), crate::error::Error::Cancelled)
        ));
    }

    fn drive_header_budget(
        decoder: &mut JxlDecoderInner,
        mut input: &[u8],
        chunk: usize,
    ) -> Result<()> {
        let mut pending: usize = 0;
        let max_calls = input.len().saturating_mul(2).saturating_add(256);
        for _ in 0..max_calls {
            if !decoder.has_more_frames() {
                return Ok(());
            }
            pending = pending.saturating_add(chunk).min(input.len());
            let mut offered = &input[..pending];
            let result = decoder.process(&mut offered, None)?;
            let consumed = pending - offered.len();
            input = &input[consumed..];
            pending -= consumed;
            assert!(
                !matches!(result, ProcessingResult::NeedsMoreInput { .. })
                    || consumed > 0
                    || pending < input.len(),
                "header scan stalled on complete fixture input"
            );
        }
        panic!("header scan exceeded the bounded test driver calls");
    }

    fn header_budget(limit: u64) -> JxlDecoderInner {
        JxlDecoderInner::new(
            JxlDecoderOptions::default()
                .with_scan_frames_only(true)
                .with_limits(crate::api::JxlDecoderLimits::default().with_max_frame_headers(limit)),
        )
    }

    fn assert_header_budget(error: &crate::error::Error, limit: u64) {
        assert_eq!(error.kind(), crate::error::ErrorClass::LimitExceeded);
        assert!(
            matches!(error, Error::LimitExceeded {
            resource: "frame_headers", actual, limit: bound,
        } if *actual == limit + 1 && *bound == limit),
            "{error:?}"
        );
    }

    #[test]
    fn frame_header_budget_counts_hidden_frames_and_not_partial_retries() {
        for (name, count) in [
            ("multiple_layers_noise_spline.jxl", 5),
            ("with_preview.jxl", 2),
            ("grayscale_patches_var_dct.jxl", 2),
        ] {
            let data = crate::util::test::fixture_bytes(name);
            for chunk in [1, 16384, usize::MAX] {
                let mut accepted = header_budget(count);
                drive_header_budget(&mut accepted, &data, chunk).unwrap();
                assert_eq!(accepted.scanned_frames().len(), 1, "{name}");
                // Exhaustion is not an extra header parse or a budget error.
                drive_header_budget(&mut accepted, &[], chunk).unwrap();
                for limit in [0, count - 1] {
                    let mut refused = header_budget(limit);
                    let error = drive_header_budget(&mut refused, &data, chunk).unwrap_err();
                    assert_header_budget(error.error(), limit);
                    assert!(
                        refused.scanned_frames().is_empty(),
                        "last visible frame escaped"
                    );
                }
            }
        }
    }

    #[test]
    fn raw_frame_header_budget_counts_preview_and_retains_charge_after_rewind() {
        use crate::api::JxlDecoderLimits;

        for (name, count) in [
            ("multiple_layers_noise_spline.jxl", 5),
            ("with_preview.jxl", 2),
        ] {
            let data = crate::util::test::fixture_bytes(name);
            let open = |limit| {
                JxlDecoderInner::new(
                    JxlDecoderOptions::default()
                        .with_coalescing(false)
                        .with_adjust_orientation(false)
                        .with_scan_frames_only(true)
                        .with_limits(JxlDecoderLimits::default().with_max_frame_headers(limit)),
                )
            };
            for chunk in [1, 17, usize::MAX] {
                let mut decoder = open(count);
                drive_header_budget(&mut decoder, &data, chunk).unwrap();
                decoder.rewind();
                let replay = drive_header_budget(&mut decoder, &data, chunk).unwrap_err();
                assert_header_budget(replay.error(), count);
                decoder.reset();
                drive_header_budget(&mut decoder, &data, chunk).unwrap();

                let mut short = open(count - 1);
                let error = drive_header_budget(&mut short, &data, chunk).unwrap_err();
                assert_header_budget(error.error(), count - 1);
            }
        }
    }

    #[test]
    fn frame_header_budget_survives_rewind_and_seek_but_reset_starts_an_operation() {
        let data = crate::util::test::fixture_bytes("multiple_layers_noise_spline.jxl");
        let mut decoder = header_budget(5);
        drive_header_budget(&mut decoder, &data, 17).unwrap();
        let target = decoder.scanned_frames()[0].seek_target.unwrap();
        let offset = target.decode_start_file_offset as usize;
        decoder.start_new_frame(target).unwrap();
        let error = drive_header_budget(&mut decoder, &data[offset..], 17).unwrap_err();
        assert_header_budget(error.error(), 5);
        decoder.rewind();
        let error = drive_header_budget(&mut decoder, &data, 17).unwrap_err();
        assert_header_budget(error.error(), 5);
        decoder.reset();
        drive_header_budget(&mut decoder, &data, 17).unwrap();
        assert_eq!(decoder.scanned_frames().len(), 1);
    }

    #[test]
    fn frame_header_budget_counts_low_frequency_frames() {
        use crate::headers::frame_header::FrameType;
        use std::{cell::RefCell, rc::Rc};
        let data = crate::util::test::fixture_bytes("conformance_test_images/progressive.jxl");
        let counts = Rc::new(RefCell::new((0_u64, 0_u64)));
        let capture = counts.clone();
        let (_, visible) = decode(
            &data,
            17,
            false,
            false,
            Some(Box::new(move |frame, _| {
                let mut counts = capture.borrow_mut();
                counts.0 += 1;
                counts.1 += u64::from(frame.header().frame_type == FrameType::LFFrame);
                Ok(())
            })),
        )
        .unwrap();
        let (all, lf) = *counts.borrow();
        assert!(
            lf > 0 && all > visible.len() as u64,
            "fixture needs hidden LF work"
        );
        drive_header_budget(&mut header_budget(all), &data, 1).unwrap();
        let error = drive_header_budget(&mut header_budget(all - 1), &data, 1).unwrap_err();
        assert_header_budget(error.error(), all - 1);
    }

    #[test]
    fn frame_header_budget_applies_to_pixel_decoding_without_changing_samples() {
        let data = crate::util::test::fixture_bytes("multiple_layers_noise_spline.jxl");
        let options = |limit| {
            JxlDecoderOptions::default()
                .with_limits(crate::api::JxlDecoderLimits::default().with_max_frame_headers(limit))
        };
        let error = crate::decode_with(&data, options(4))
            .err()
            .expect("fifth header escaped");
        assert_header_budget(error.error(), 4);
        let limited = crate::decode_with(&data, options(5)).unwrap();
        let unlimited_headers = crate::decode(&data).unwrap();
        assert_eq!(
            (limited.width, limited.height, limited.channels),
            (
                unlimited_headers.width,
                unlimited_headers.height,
                unlimited_headers.channels
            )
        );
        assert_eq!(limited.data, unlimited_headers.data);
    }

    #[test]
    fn test_native_stop_reasons_before_pixel_output() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        struct Stop {
            reason: enough::StopReason,
            calls: Arc<AtomicUsize>,
        }
        impl enough::Stop for Stop {
            fn check(&self) -> std::result::Result<(), enough::StopReason> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Err(self.reason)
            }
        }
        let data = std::fs::read(crate::util::test::fixture_path("basic.jxl")).unwrap();
        for reason in [enough::StopReason::Cancelled, enough::StopReason::TimedOut] {
            let calls = Arc::new(AtomicUsize::new(0));
            let options = JxlDecoderOptions::default().with_stop(Arc::new(Stop {
                reason,
                calls: calls.clone(),
            }));
            let error = crate::decode_with(&data, options)
                .err()
                .expect("stopped native decode returned output");
            assert!(calls.load(Ordering::SeqCst) > 0);
            assert_eq!(error.error().stop_reason(), Some(reason));
            assert_eq!(error.error().kind(), crate::error::ErrorClass::Cancelled);
        }
    }

    #[test]
    fn coalescing_requirement_refuses_before_input_or_scan() {
        let data = std::fs::read(crate::util::test::fixture_path("basic.jxl")).unwrap();
        for scan_only in [false, true] {
            for bytes in [data.as_slice(), &[]] {
                let mut input = bytes;
                let decoder = JxlDecoder::new(
                    JxlDecoderOptions::default()
                        .with_coalescing(false)
                        .with_scan_frames_only(scan_only),
                );
                let error = decoder
                    .process(&mut input)
                    .err()
                    .expect("required uncoalesced output was silently ignored");
                assert_eq!(error.error().kind(), crate::error::ErrorClass::Unsupported);
                assert!(matches!(
                    error.error(),
                    crate::error::Error::UncoalescedOutputUnsupported
                ));
                assert_eq!(input.len(), bytes.len(), "refusal consumed caller input");
            }
        }
        let error = crate::decode_with(&data, JxlDecoderOptions::default().with_coalescing(false))
            .err()
            .expect("one-shot decode substituted a composited image");
        assert_eq!(error.error().kind(), crate::error::ErrorClass::Unsupported);
    }

    #[test]
    fn coalescing_explicit_default_preserves_pixels() {
        let data = std::fs::read(crate::util::test::fixture_path("basic.jxl")).unwrap();
        let normal = crate::decode(&data).unwrap();
        let explicit =
            crate::decode_with(&data, JxlDecoderOptions::default().with_coalescing(true)).unwrap();
        assert_eq!(
            (normal.width, normal.height, normal.channels),
            (explicit.width, explicit.height, explicit.channels)
        );
        assert_eq!(normal.data, explicit.data);
    }

    #[test]
    fn coalescing_source_layers_keep_local_extents() {
        use crate::headers::frame_header::FrameType;
        use std::{cell::RefCell, rc::Rc};

        // Independently read with libjxl 0.11.1, coalescing disabled and
        // orientation retained. Source headers describe local raster size and
        // signed placement, not a contained crop of the composited canvas.
        let expected = [
            (0, 0, 2048, 1152),
            (512, 164, 1024, 576),
            (512, 640, 1024, 576),
            (512, 164, 1024, 576),
            (1860, 950, 1024, 576),
        ];
        let data = std::fs::read(crate::util::test::fixture_path(
            "multiple_layers_noise_spline.jxl",
        ))
        .unwrap();
        for chunk in [16_384, usize::MAX] {
            let layers = Rc::new(RefCell::new(Vec::new()));
            let capture = layers.clone();
            let (_, visible) = decode(
                &data,
                chunk,
                false,
                false,
                Some(Box::new(move |frame, _| {
                    let header = frame.header();
                    if header.frame_type == FrameType::RegularFrame {
                        let (width, height) = header.size_upsampled();
                        capture
                            .borrow_mut()
                            .push((header.x0, header.y0, width, height));
                    }
                    Ok(())
                })),
            )
            .unwrap();
            assert_eq!(*layers.borrow(), expected);
            assert_eq!(visible.len(), 1, "raw headers are not raw output support");
        }
    }

    /// Regression for the preview-frame recovery option-propagation bug that
    /// was fixed upstream in libjxl/jxl-rs #743 (commit f1514f1).
    ///
    /// When the input file carries a preview frame, the codestream parser
    /// decodes the preview with `process_without_output=true`, then discovers
    /// the main frame is a separate frame and recreates the [`DecoderState`]
    /// in `codestream_parser::sections::handle_frame_finalized`. Before the
    /// port, that recreation path dropped several fields (`high_precision`,
    /// `premultiply_output`, `parallel`, `memory_tracker`,
    /// `embedded_color_profile`) back to their constructor defaults, silently
    /// reverting options set by the caller.
    ///
    /// The fix centralizes option propagation through
    /// `non_section::apply_decoder_options` so both the primary creation path
    /// and the preview-recovery path populate the same fields.
    ///
    /// The test fully decodes `with_preview.jxl` with non-default options, so
    /// the preview frame finalize path runs and the recreation branch is
    /// taken, then asserts every recreated field carries the configured
    /// option value rather than the `DecoderState::new` default.
    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn test_preview_recovery_preserves_decoder_options() {
        let data = std::fs::read(crate::util::test::fixture_path("with_preview.jxl"))
            .expect("with_preview.jxl test fixture should exist");

        // Flip every option the recovery path used to drop to a non-default
        // value (`render_spot_colors=false`, `high_precision=true`,
        // `premultiply_output=true`, `parallel=false`, restrictive
        // `max_memory_bytes`) so a successful decode with the buggy code
        // would visibly carry the wrong field values. `JxlDecoderOptions`
        // is `#[non_exhaustive]`, so a struct literal with
        // `..Default::default()` is not allowed.
        let mut options = JxlDecoderOptions::default();
        options.high_precision = true;
        options.premultiply_output = true;
        options.parallel = false;
        options.render_spot_colors = false;
        // Generous enough to actually decode the tiny test file but still
        // a finite limit so memory_tracker.has_limit() is true.
        options.limits.max_memory_bytes = Some(64 * 1024 * 1024);

        let mut decoder = JxlDecoderInner::new(options);
        let mut input = data.as_slice();

        // 1. Process up to image info.
        match decoder.process(&mut input, None) {
            Ok(ProcessingResult::Complete { .. }) => {}
            other => panic!("expected image-info Complete, got {other:?}"),
        }
        assert!(decoder.basic_info().is_some());

        // 2. Process up to the (main) frame header. With the default
        //    `skip_preview=true`, the preview frame is fully decoded with
        //    `process_without_output=true`, then the recreate branch in
        //    `sections::handle_frame_finalized` runs and the decoder advances
        //    to the main frame. The main-frame `Frame::from_header_and_toc`
        //    consumes the recreated `DecoderState`, so by the time `process`
        //    returns here the recreated state lives inside the active Frame.
        match decoder.process(&mut input, None) {
            Ok(ProcessingResult::Complete { .. }) => {}
            other => panic!("expected frame-info Complete, got {other:?}"),
        }
        assert!(decoder.frame_header().is_some());

        // Inspect the recreated state (now inside the main-frame Frame)
        // BEFORE the main frame finalizes and drops it.
        let state = decoder
            .decoder_state_for_test()
            .expect("decoder_state must exist inside the active main frame");

        // Before the fix, all of the following assertions would fail when
        // the preview-recovery branch was taken: the recreated state reset
        // every knob below to its DecoderState::new() default.
        assert!(
            state.high_precision,
            "high_precision should survive preview-frame recovery"
        );
        assert!(
            state.premultiply_output,
            "premultiply_output should survive preview-frame recovery"
        );
        assert!(
            !state.parallel,
            "parallel=false should survive preview-frame recovery (was silently flipped back to DecoderState::new default)"
        );
        assert!(
            !state.render_spotcolors,
            "render_spotcolors=false should survive preview-frame recovery"
        );
        assert!(
            state.memory_tracker.has_limit(),
            "memory_tracker should carry the configured limit after preview-frame recovery, not revert to unlimited"
        );
        assert_eq!(
            state.memory_tracker.limit(),
            Some(64 * 1024 * 1024),
            "memory_tracker limit should equal configured max_memory_bytes"
        );
        assert!(
            state.embedded_color_profile.is_some(),
            "embedded_color_profile must be propagated so CMYK ICC and similar code paths work after preview recovery"
        );
        assert_eq!(
            state.limits.max_memory_bytes,
            Some(64 * 1024 * 1024),
            "limits.max_memory_bytes on DecoderState must match the configured options"
        );
    }

    /// Chunk-drip stress test mirroring the Chrome-integration repro from
    /// libjxl/jxl-rs #743. We don't have the seek API (upstream #678) yet, but
    /// we can still exercise the same box-parser and codestream-parser state
    /// machines by feeding an animation file to `flush_pixels` in 1 KiB chunks
    /// and asserting the decoder never errors or panics on any chunk boundary.
    #[test]
    fn test_chunked_drip_decode_animation_newtons_cradle() {
        let data = std::fs::read(crate::util::test::fixture_path(
            "conformance_test_images/animation_newtons_cradle.jxl",
        ))
        .expect("animation_newtons_cradle.jxl test fixture should exist");

        let options = JxlDecoderOptions::default();
        let mut decoder = JxlDecoderInner::new(options);
        const CHUNK: usize = 1024;
        let mut fed = 0usize;

        while fed < data.len() {
            let end = (fed + CHUNK).min(data.len());
            let mut chunk = &data[fed..end];
            let before = chunk.len();
            match decoder.process(&mut chunk, None) {
                Ok(_) => {}
                Err(e) => panic!("decoder errored on chunk [{fed}..{end}]: {e:?}"),
            }
            let consumed = before - chunk.len();
            fed += consumed;
            if consumed == 0 {
                // No progress on this chunk — advance to feed more bytes.
                fed = end;
            }
        }
    }
    mod cropped_animation {
        use crate::api::{JxlDecoderOptions, decoder::tests::decode_frames_with_options};
        use crate::util::test::fixture_bytes;

        fn decode(simple: bool, chunk: usize, format: usize) -> Vec<Vec<u8>> {
            decode_frames_with_options(
                &fixture_bytes("crop2x_small.jxl"),
                chunk,
                |_| format,
                simple,
                JxlDecoderOptions::default(),
            )
            .into_iter()
            .map(|(_, bytes)| bytes)
            .collect()
        }

        #[test]
        fn cropped_animation_matches_libjxl_rounding_boundary() {
            // Independently decoded by djxl v0.12. The old inverse-matrix
            // association put this blue sample just below the rounding tie.
            for simple in [false, true] {
                let frames = decode(simple, usize::MAX, 0);
                assert_eq!(frames.len(), 2);
                for frame in frames {
                    assert_eq!(frame[(57 * 64 + 22) * 4 + 2], 8);
                }
            }
        }

        #[test]
        fn cropped_animation_preserves_reference_background() {
            for simple in [false, true] {
                for chunk in [1, 7, usize::MAX] {
                    let frames = decode(simple, chunk, 0);
                    assert_eq!(frames.len(), 2);
                    // The 2x cropped second frame does not cover the top-left corner.
                    // A saved reference must be in the same post-transform color space
                    // regardless of whether output conversion is fused.
                    assert_eq!(
                        &frames[0][..4],
                        &frames[1][..4],
                        "simple={simple} chunk={chunk}"
                    );
                }
            }
        }

        #[test]
        fn cropped_animation_u8_pipelines_and_chunks_are_bit_exact() {
            let expected = decode(true, usize::MAX, 0);
            if let Some(directory) = std::env::var_os("ZENJXL_CORRECTNESS_OUTPUT_DIR") {
                let directory = std::path::PathBuf::from(directory);
                for (frame, bytes) in expected.iter().enumerate() {
                    std::fs::write(directory.join(format!("crop2x_small-{frame}.rgba8")), bytes)
                        .unwrap();
                }
            }
            for simple in [false, true] {
                for chunk in [1, 7, usize::MAX] {
                    assert_eq!(
                        decode(simple, chunk, 0),
                        expected,
                        "simple={simple} chunk={chunk}"
                    );
                }
            }
        }
    }
    // ── boxes after the codestream ─────────────────────────────────────────

    fn tbx(out: &mut Vec<u8>, ty: &[u8; 4], p: &[u8]) {
        out.extend((8 + p.len() as u32).to_be_bytes());
        out.extend(ty);
        out.extend(p);
    }

    fn container_with(cs: &[u8], tail: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
        let mut f = vec![0, 0, 0, 12, b'J', b'X', b'L', b' ', 13, 10, 0x87, 10];
        tbx(&mut f, b"ftyp", b"jxl \0\0\0\0jxl ");
        tbx(&mut f, b"jxlc", cs);
        tail(&mut f);
        f
    }

    /// Scans `data` to the end and polls once more; returns the Exif found.
    fn exif_after_scan(data: &[u8]) -> Result<Option<Vec<u8>>> {
        let options = JxlDecoderOptions::default().with_scan_frames_only(true);
        let mut input: &[u8] = data;
        let decoder = JxlDecoder::<states::Initialized>::new(options);
        let ProcessingResult::Complete {
            result: mut decoder,
        } = decoder.process(&mut input)?
        else {
            panic!("incomplete header");
        };
        while decoder.has_more_frames() {
            let ProcessingResult::Complete { result: wf } = decoder.process(&mut input)? else {
                panic!("incomplete frame header");
            };
            let ProcessingResult::Complete { result } = wf.skip_frame(&mut input)? else {
                panic!("incomplete frame");
            };
            decoder = result;
        }
        match decoder.process(&mut input)? {
            ProcessingResult::Complete { result: mut d } => Ok(d.take_exif()),
            ProcessingResult::NeedsMoreInput {
                fallback: mut d, ..
            } => Ok(d.take_exif()),
        }
    }

    /// Preserve existing structural-container rejection while draining valid metadata.
    #[test]
    fn structural_boxes_after_codestream_remain_invalid() {
        let cs = crate::util::test::fixture_bytes("basic.jxl");
        let tails: [(&[u8; 4], &[u8]); 2] =
            [(b"ftyp", b"jxl \0\0\0\0jxl "), (b"jxlp", &[0x80, 0, 0, 0])];
        for (kind, payload) in tails {
            let data = container_with(&cs, |out| tbx(out, kind, payload));
            assert!(exif_after_scan(&data).is_err(), "{kind:?}");
        }
    }

    /// Junk after the codestream inside the codestream box does not hide the
    /// boxes after it, for any amount of junk.
    #[test]
    fn test_junk_after_the_codestream_does_not_hide_later_boxes() {
        let cs = crate::util::test::fixture_bytes("basic.jxl");
        for junk in [0usize, 1, 25, 300, 5000, 70_000] {
            let mut padded = cs.clone();
            padded.extend(vec![0x55u8; junk]);
            let bytes = container_with(&padded, |f| tbx(f, b"Exif", b"\0\0\0\0T"));
            assert_eq!(
                exif_after_scan(&bytes).unwrap(),
                Some(b"T".to_vec()),
                "junk {junk}"
            );
        }
        // The same across `jxlp` parts: junk in a part, then a part with only
        // junk, then Exif.
        let mut f = vec![0, 0, 0, 12, b'J', b'X', b'L', b' ', 13, 10, 0x87, 10];
        tbx(&mut f, b"ftyp", b"jxl \0\0\0\0jxl ");
        let mut p0 = 0u32.to_be_bytes().to_vec();
        p0.extend(&cs);
        p0.extend(vec![7u8; 4000]);
        tbx(&mut f, b"jxlp", &p0);
        let mut p1 = 0x8000_0001u32.to_be_bytes().to_vec();
        p1.extend(vec![9u8; 6000]);
        tbx(&mut f, b"jxlp", &p1);
        tbx(&mut f, b"Exif", b"\0\0\0\0U");
        assert_eq!(exif_after_scan(&f).unwrap(), Some(b"U".to_vec()));
    }
    #[test]
    fn source_layer_facts_preserve_composited_output_geometry() {
        let data = crate::util::test::fixture_bytes("multiple_layers_noise_spline.jxl");
        let mut input = data.as_slice();
        let ProcessingResult::Complete {
            result: mut decoder,
        } = JxlDecoder::new(JxlDecoderOptions::default())
            .process(&mut input)
            .unwrap()
        else {
            panic!("image header incomplete")
        };
        let canvas = decoder.basic_info().size;
        let extra_channels = decoder.basic_info().extra_channels.len();
        let mut last = None;
        while decoder.has_more_frames() {
            let ProcessingResult::Complete { result: frame } = decoder.process(&mut input).unwrap()
            else {
                panic!("frame header incomplete")
            };
            let info = frame.frame_layer_info().unwrap();
            assert_eq!(frame.frame_header().size, canvas);
            assert_eq!(info.extra_channel_blends.len(), extra_channels);
            last = Some(info);
            let ProcessingResult::Complete { result } = frame.skip_frame(&mut input).unwrap()
            else {
                panic!("frame incomplete")
            };
            decoder = result;
        }
        let last = last.expect("selected source frame");
        assert_eq!(last.origin, (1860, 950));
        assert_eq!(last.size, (1024, 576));
        assert!(last.is_last);
    }

    /// Upstream jxl-rs `06ed615e`: a cropped post-CT `ReferenceOnly` frame must
    /// install `ExtendToImageDimensionsStage` so saving to the full-canvas
    /// reference slot does not fail or panic during partial flushes.
    #[test]
    fn cropped_reference_only_post_ct_flush() {
        const DATA: &[u8] = &[
            255, 10, 79, 4, 93, 0, 32, 38, 28, 224, 0, 250, 82, 0, 0, 116, 0, 0, 0, 0, 12, 0, 0, 0,
            0, 3, 255, 3, 3, 3, 3, 3, 3, 3, 3, 3, 13, 10, 135, 10, 0, 3, 0, 3, 3, 3, 255, 255, 255,
            3, 3, 3, 3, 3, 3,
        ];
        for use_simple_pipeline in [false, true] {
            let mut input = DATA;
            let ProcessingResult::Complete { result: mut dec } =
                JxlDecoder::new(JxlDecoderOptions::default())
                    .process(&mut input)
                    .unwrap()
            else {
                panic!("image header incomplete");
            };
            dec.set_use_simple_pipeline(use_simple_pipeline);
            let mut raw = vec![0u8; 64 * 64 * 3 * 4];
            let mut bufs = [JxlOutputBuffer::new(&mut raw, 64, 64 * 3 * 4)];
            match dec.process(&mut input).unwrap() {
                ProcessingResult::NeedsMoreInput { mut fallback, .. } => {
                    assert!(!fallback.flush_pixels(&mut bufs).unwrap());
                    assert!(!fallback.flush_pixels(&mut bufs).unwrap());
                }
                ProcessingResult::Complete { result: frame } => {
                    match frame.process(&mut input, &mut bufs).unwrap() {
                        ProcessingResult::NeedsMoreInput { mut fallback, .. } => {
                            assert!(!fallback.flush_pixels(&mut bufs).unwrap());
                            assert!(!fallback.flush_pixels(&mut bufs).unwrap());
                        }
                        ProcessingResult::Complete { .. } => {}
                    }
                }
            }
        }
    }

    #[test]
    fn header_string_reads_utf8_names() {
        use crate::bit_reader::BitReader;
        use crate::headers::encodings::{Empty, UnconditionalCoder};

        // U32Coder::Select(0, Bits(4), BitsOffset{5,16}, BitsOffset{10,48}):
        // selector=1 (2 bits: 01), 4-bit length=5 (0101) => 6 bits = 0b0101_01 (0x15),
        // followed by UTF-8 bytes for "café" = [0x63, 0x61, 0x66, 0xc3, 0xa9].
        let payload = "café".as_bytes();
        assert_eq!(payload.len(), 5);
        let mut bits: u64 = 0b01 | ((payload.len() as u64) << 2);
        let mut bit_len = 6;
        let mut bytes = Vec::new();
        for &b in payload {
            bits |= (b as u64) << bit_len;
            bit_len += 8;
            while bit_len >= 8 {
                bytes.push((bits & 0xff) as u8);
                bits >>= 8;
                bit_len -= 8;
            }
        }
        if bit_len > 0 {
            bytes.push((bits & 0xff) as u8);
        }
        let mut br = BitReader::new(&bytes);
        let decoded = String::read_unconditional(&(), &mut br, &Empty {}).unwrap();
        assert_eq!(decoded, "café");
    }
}
