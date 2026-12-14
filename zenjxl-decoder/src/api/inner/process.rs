// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use alloc::{vec, vec::Vec};
use core::ops::{Deref, Range};
use whereat::at;

use crate::error::Result;

use crate::api::{JxlBitstreamInput, JxlDecoderInner, JxlOutputBuffer, ProcessingResult};

// General implementation strategy:
// - Anything that is not a section is read into a small buffer.
// - As soon as we know section sizes, data is read directly into sections.
// When the start of the populated range in `buf` goes past half of its length,
// the data in the buffer is moved back to the beginning.

pub(super) struct SmallBuffer {
    buf: Vec<u8>,
    range: Range<usize>,
}

impl SmallBuffer {
    pub(super) fn refill(
        &mut self,
        mut get_input: impl FnMut(&mut [&mut [u8]]) -> Result<usize>,
        max: Option<usize>,
    ) -> Result<usize> {
        let mut total = 0;
        loop {
            if self.range.start >= self.buf.len() / 2 {
                let start = self.range.start;
                // `copy_within` handles a live range longer than the gap in
                // front of it, which an out-of-order `jxlp` splice
                // (`inject_bytes_front` sizes the buffer to the data) creates;
                // splitting at `start` panicked there.
                self.buf.copy_within(self.range.clone(), 0);
                self.range.start -= start;
                self.range.end -= start;
            }
            if self.range.len() >= self.buf.len() / 2 {
                break;
            }
            let stop = if let Some(max) = max {
                self.range
                    .end
                    .saturating_add(max.saturating_sub(total))
                    .min(self.buf.len())
            } else {
                self.buf.len()
            };
            let num = get_input(&mut [&mut self.buf[self.range.end..stop]])?;
            total += num;
            self.range.end += num;
            if num == 0 {
                break;
            }
        }
        Ok(total)
    }

    pub(super) fn take(&mut self, mut buffers: &mut [&mut [u8]]) -> usize {
        let mut num = 0;
        while !self.range.is_empty() {
            let Some((buf, rest)) = buffers.split_first_mut() else {
                break;
            };
            buffers = rest;
            let len = self.range.len().min(buf.len());
            // Only copy 'len' bytes, not the entire range, to avoid panic when buf is smaller than range
            buf[..len].copy_from_slice(&self.buf[self.range.start..self.range.start + len]);
            self.range.start += len;
            num += len;
        }
        num
    }

    pub(super) fn consume(&mut self, amount: usize) -> usize {
        let amount = amount.min(self.range.len());
        self.range.start += amount;
        amount
    }

    pub(super) fn new(initial_size: usize) -> Self {
        Self {
            buf: vec![0; initial_size],
            range: 0..0,
        }
    }

    pub(super) fn range(&self) -> Range<usize> {
        self.range.clone()
    }

    /// Prepend bytes so they are returned next by [`Self::take`] (and come
    /// first in the `Deref` view). Used to splice a buffered out-of-order
    /// `jxlp` payload in front of the container input.
    ///
    /// The backing buffer never shrinks here. If it were replaced by just the
    /// spliced bytes, a payload shorter than the next box header would leave
    /// a buffer that [`Self::refill`] can never fill up to a whole header, and
    /// the box parser would ask for more input forever without consuming any.
    pub(super) fn inject_bytes_front(&mut self, data: Vec<u8>) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let capacity = self.buf.len();
        let tail = &self.buf[self.range.clone()];
        let live = data.len().checked_add(tail.len()).ok_or_else(|| {
            at!(crate::error::Error::LimitExceeded {
                resource: "memory_bytes",
                actual: u64::MAX,
                limit: usize::MAX as u64,
            })
        })?;
        let target_len = live.max(capacity);
        let mut combined = data;
        combined
            .try_reserve(target_len - combined.len())
            .map_err(|e| at!(crate::error::Error::OutOfMemory(e)))?;
        combined.extend_from_slice(tail);
        if live < capacity {
            combined.resize(capacity, 0);
        }
        self.buf = combined;
        self.range = 0..live;
        Ok(())
    }

    pub(super) fn enlarge(&mut self, max_bytes: Option<usize>) -> Result<()> {
        // Note: we need a *4 here because doubling the buffer size might still not allow refill() to make progress.
        let desired = self.buf.len().checked_mul(4).ok_or_else(|| {
            at!(crate::error::Error::LimitExceeded {
                resource: "memory_bytes",
                actual: u64::MAX,
                limit: max_bytes.unwrap_or(usize::MAX) as u64,
            })
        })?;
        let target = if let Some(limit) = max_bytes {
            let clamped = desired.min(limit);
            let min_useful = self.len().saturating_mul(2).max(self.buf.len());
            if clamped <= min_useful {
                return Err(at!(crate::error::Error::LimitExceeded {
                    resource: "memory_bytes",
                    actual: desired as u64,
                    limit: limit as u64,
                }));
            }
            clamped
        } else {
            desired
        };
        let add = target - self.buf.len();
        self.buf
            .try_reserve(add)
            .map_err(|e| at!(crate::error::Error::OutOfMemory(e)))?;
        self.buf.resize(target, 0);
        Ok(())
    }

    pub(super) fn can_read_more(&self) -> bool {
        self.buf.len() > self.len() * 2 && self.range.end < self.buf.len()
    }
}

impl Deref for SmallBuffer {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        &self.buf[self.range.clone()]
    }
}

struct CombinedStop<'a> {
    retained: &'a dyn enough::Stop,
    step: &'a dyn enough::Stop,
}

impl enough::Stop for CombinedStop<'_> {
    #[track_caller]
    #[inline]
    fn check(&self) -> core::result::Result<(), enough::StopReason> {
        self.retained.check()?;
        self.step.check()
    }

    #[track_caller]
    #[inline]
    fn should_stop(&self) -> bool {
        self.retained.should_stop() || self.step.should_stop()
    }

    #[inline]
    fn may_stop(&self) -> bool {
        self.retained.may_stop() || self.step.may_stop()
    }
}

impl JxlDecoderInner {
    /// Process more of the input file.
    /// This function will return when reaching the next decoding stage (i.e. finished decoding
    /// file/frame header, or finished decoding a frame).
    /// If called when decoding a frame with `None` for buffers, the frame will still be read,
    /// but pixel data will not be produced.
    #[inline(never)]
    pub fn process(
        &mut self,
        input: &mut dyn JxlBitstreamInput,
        buffers: Option<&mut [JxlOutputBuffer]>,
    ) -> Result<ProcessingResult<(), ()>> {
        self.process_inner(input, buffers, None)
    }

    /// Like [`Self::process`], while also polling a borrowed per-call
    /// [`how_far::Pulse`] alongside the decoder's retained
    /// [`JxlDecoderOptions::pulse`](crate::api::JxlDecoderOptions::pulse).
    ///
    /// Callers with a bare `&dyn enough::Stop` can wrap it without allocation
    /// via [`how_far::StopOnly::borrowed`]. Both cancellation tokens are
    /// checked during box parsing, header/ICC parsing, `scan_frames_only`
    /// frame skipping, trailing-box draining, and frame decode/render; exact
    /// [`enough::StopReason`] variants (`Cancelled`, `TimedOut`, etc.) are
    /// preserved through `whereat::At<Error>`.
    ///
    /// Each decoded HF `(group, pass)` of a visible frame advances the active
    /// reporting pulse by `1` after the group finishes decoding (never on raw
    /// byte arrival alone and never for skipped/hidden frames). The total for
    /// the active frame is [`Self::current_frame_work_units`]. When
    /// `pulse.may_report()` is `true`, progress is reported to `pulse`;
    /// otherwise progress falls back to the retained
    /// [`JxlDecoderOptions::pulse`](crate::api::JxlDecoderOptions::pulse) if
    /// its `may_report()` is `true`. When neither reports, progress reporting
    /// is bypassed. The caller retains ownership of `pulse`; this method never
    /// calls `split` or finishes `pulse`.
    ///
    /// Once a stop trips, this decoder enters a terminal stopped state: further
    /// `process*` / `flush_pixels*` / `start_new_frame` calls return the same
    /// stop reason until [`Self::reset`] or [`Self::rewind`] is called. Normal
    /// [`ProcessingResult::NeedsMoreInput`] suspensions remain resumable with a
    /// fresh per-call pulse on the next call.
    #[inline(never)]
    pub fn process_with_pulse(
        &mut self,
        input: &mut dyn JxlBitstreamInput,
        buffers: Option<&mut [JxlOutputBuffer]>,
        pulse: &dyn how_far::Pulse,
    ) -> Result<ProcessingResult<(), ()>> {
        self.process_inner(input, buffers, Some(pulse))
    }

    fn process_inner(
        &mut self,
        input: &mut dyn JxlBitstreamInput,
        buffers: Option<&mut [JxlOutputBuffer]>,
        step_pulse: Option<&dyn how_far::Pulse>,
    ) -> Result<ProcessingResult<(), ()>> {
        if let Some(reason) = self.stopped {
            return Err(whereat::at!(crate::error::Error::from(reason)));
        }
        if self.options.streaming_mode == crate::api::StreamingMode::RecoverPartial
            && self
                .codestream_parser
                .frame
                .as_ref()
                .is_some_and(|f| f.is_parallel_streaming_locked())
        {
            return Err(whereat::at!(
                crate::error::Error::ParallelStreamingFlushUnsupported
            ));
        }
        if !self.options.coalescing
            && (self.options.adjust_orientation
                || !self.options.skip_preview
                || self.options.premultiply_output
                || self.options.desired_intensity_target.is_some()
                || self.options.cms.is_some())
        {
            return Err(whereat::at!(
                crate::error::Error::UncoalescedOutputUnsupported
            ));
        }
        self.validate_raw_output()?;
        let result = {
            let options = &self.options;
            let retained: &dyn how_far::Pulse = options.pulse.as_pulse();
            let combined;
            let active_stop: &dyn enough::Stop = match step_pulse {
                Some(step) if retained.may_stop() && step.may_stop() => {
                    combined = CombinedStop { retained, step };
                    &combined
                }
                Some(step) if step.may_stop() => step,
                _ => retained,
            };
            let report: Option<&dyn how_far::Report> = match step_pulse {
                Some(step) if step.may_report() => Some(step as &dyn how_far::Report),
                _ if retained.may_report() => Some(retained as &dyn how_far::Report),
                _ => None,
            };
            self.codestream_parser.process(
                &mut self.box_parser,
                input,
                options,
                buffers,
                false,
                active_stop,
                report,
            )
        };
        if let Err(ref err) = result
            && let Some(reason) = err.error().stop_reason()
        {
            self.stopped = Some(reason);
        }
        // A complete last codestream box with frames still outstanding is a
        // damaged file, not a stream still arriving. Upstream jxl-rs 97e233d.
        let result = match result {
            Err(e)
                if matches!(e.error(), crate::error::Error::OutOfBounds(_))
                    && self.codestream_ended()
                    && self.options.streaming_mode != crate::api::StreamingMode::RecoverPartial =>
            {
                Err(whereat::at!(
                    crate::error::Error::UnexpectedCodestreamBoxEnd
                ))
            }
            other => other,
        };
        ProcessingResult::new(result)
    }

    // Validate on every processing entry, including low-level format changes
    // after a header. No caller buffer is touched by an unsupported request.
    fn validate_raw_output(&self) -> Result<()> {
        use crate::api::{JxlColorType, JxlDataFormat};
        use crate::error::Error;
        use crate::headers::extra_channels::ExtraChannel;
        if self.options.coalescing || self.options.scan_frames_only {
            return Ok(());
        }
        let Some(info) = self.basic_info() else {
            return Ok(());
        };
        let format = self.current_pixel_format().unwrap();
        let reject = |requirement| whereat::at!(Error::UncoalescedOutputRequirement(requirement));
        if format.extra_channel_format.len() != info.extra_channels.len() {
            return Err(reject("one format entry per source extra channel"));
        }
        if core::iter::once(&format.color_data_format)
            .chain(format.extra_channel_format.iter())
            .flatten()
            .any(|f| !matches!(f, JxlDataFormat::F32 { .. }))
        {
            return Err(reject("F32 output samples"));
        }
        if self.options.render_spot_colors
            && info
                .extra_channels
                .iter()
                .any(|e| e.ec_type == ExtraChannel::SpotColor)
        {
            return Err(reject("separate, unrendered spot channels"));
        }
        if format.color_data_format.is_some()
            && format.color_type != JxlColorType::Cmyk
            && info
                .extra_channels
                .iter()
                .enumerate()
                .any(|(index, extra)| {
                    extra.ec_type == ExtraChannel::Black
                        && format.extra_channel_format[index].is_none()
                })
        {
            return Err(reject("native CMYK components with the black channel"));
        }
        if self.codestream_parser.output_color_profile_set_by_user
            && self.output_color_profile() != self.embedded_color_profile()
        {
            return Err(reject("the source color profile"));
        }
        Ok(())
    }

    /// See [`JxlDecoder::codestream_ended`](crate::api::JxlDecoder::codestream_ended).
    pub(crate) fn codestream_ended(&self) -> bool {
        self.codestream_parser.has_more_frames && self.box_parser.codestream_ended()
    }

    /// Draws all the pixels we have data for. Returns `true` if any new pixels
    /// were written to `buffers` since the previous call to `flush_pixels`;
    /// returns `false` if no new rendering has happened, in which case the
    /// contents of `buffers` are unchanged from the caller's perspective.
    pub fn flush_pixels(&mut self, buffers: &mut [JxlOutputBuffer]) -> Result<bool> {
        self.flush_pixels_inner(buffers, None)
    }

    /// Like [`Self::flush_pixels`], while also polling a borrowed per-call
    /// [`how_far::Pulse`] alongside
    /// [`JxlDecoderOptions::pulse`](crate::api::JxlDecoderOptions::pulse).
    ///
    /// Callers with a bare `&dyn enough::Stop` can wrap it without allocation
    /// via [`how_far::StopOnly::borrowed`].
    pub fn flush_pixels_with_pulse(
        &mut self,
        buffers: &mut [JxlOutputBuffer],
        pulse: &dyn how_far::Pulse,
    ) -> Result<bool> {
        self.flush_pixels_inner(buffers, Some(pulse))
    }

    fn flush_pixels_inner(
        &mut self,
        buffers: &mut [JxlOutputBuffer],
        step_pulse: Option<&dyn how_far::Pulse>,
    ) -> Result<bool> {
        if let Some(reason) = self.stopped {
            return Err(whereat::at!(crate::error::Error::from(reason)));
        }
        let check_err = {
            let retained: &dyn enough::Stop = self.options.pulse.as_pulse();
            let combined;
            let active_stop: &dyn enough::Stop = match step_pulse {
                Some(step) if retained.may_stop() && step.may_stop() => {
                    combined = CombinedStop { retained, step };
                    &combined
                }
                Some(step) if step.may_stop() => step,
                _ => retained,
            };
            crate::error::check_stop(active_stop)
        };
        if let Err(err) = check_err {
            if let Some(reason) = err.error().stop_reason() {
                self.stopped = Some(reason);
            }
            return Err(err);
        }
        if self.options.streaming_mode == crate::api::StreamingMode::ParallelBatches
            || self
                .codestream_parser
                .frame
                .as_ref()
                .is_some_and(|f| f.is_parallel_streaming_locked())
        {
            return Err(whereat::at!(
                crate::error::Error::ParallelStreamingFlushUnsupported
            ));
        }
        if !self.options.coalescing {
            return Err(whereat::at!(
                crate::error::Error::UncoalescedOutputRequirement(
                    "completed layers; progressive raw-layer flush is not implemented"
                )
            ));
        }
        if self.codestream_parser.frame.is_none() {
            // No frame is being decoded yet (or the previous frame completed):
            // nothing can possibly be rendered. Returning early also keeps the
            // empty-input flush from running the header state machine, which
            // records header_needed_bytes/staging state for input that is not
            // there and derails the next real process() call.
            return Ok(false);
        }
        let mut input: &[u8] = &[];
        let result = {
            let options = &self.options;
            let retained: &dyn enough::Stop = options.pulse.as_pulse();
            let combined;
            let active_stop: &dyn enough::Stop = match step_pulse {
                Some(step) if retained.may_stop() && step.may_stop() => {
                    combined = CombinedStop { retained, step };
                    &combined
                }
                Some(step) if step.may_stop() => step,
                _ => retained,
            };
            self.codestream_parser.process(
                &mut self.box_parser,
                &mut input,
                options,
                Some(buffers),
                true,
                active_stop,
                None,
            )
        };
        match result {
            Ok(()) => Ok(self.codestream_parser.get_and_clear_pixels_dirty()),
            Err(e) if matches!(e.error(), crate::error::Error::OutOfBounds(_)) => {
                Ok(self.codestream_parser.get_and_clear_pixels_dirty())
            }
            Err(e) => {
                if let Some(reason) = e.error().stop_reason() {
                    self.stopped = Some(reason);
                }
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod small_buffer_tests {
    use super::SmallBuffer;

    /// A spliced buffer sized exactly to its data, consumed just past half,
    /// then refilled: the live range is longer than the gap in front of it.
    #[test]
    fn refill_after_splice_compacts_without_panicking() {
        let mut b = SmallBuffer::new(4);
        b.inject_bytes_front((0u8..27).collect()).unwrap();
        assert_eq!(b.consume(13), 13);
        let mut src: &[u8] = &[100, 101];
        b.refill(
            |bufs| crate::api::JxlBitstreamInput::read(&mut src, bufs),
            None,
        )
        .unwrap();
        assert_eq!(&b[..14], &(13u8..27).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn enlarge_enforces_memory_limit_and_clamps_within_budget() {
        let mut b = SmallBuffer::new(16);
        let mut src: &[u8] = &[0xAB; 8];
        b.refill(
            |bufs| crate::api::JxlBitstreamInput::read(&mut src, bufs),
            None,
        )
        .unwrap();
        assert_eq!(b.len(), 8);
        assert!(!b.can_read_more());

        // Cap too tight to allow refill progress -> typed LimitExceeded, buffer unchanged.
        let err = b.enlarge(Some(16)).unwrap_err();
        assert!(matches!(
            err.error(),
            crate::error::Error::LimitExceeded {
                resource: "memory_bytes",
                limit: 16,
                ..
            }
        ));
        assert_eq!(b.buf.len(), 16);

        // Cap smaller than 4x (64) but still large enough to allow progress (32 > 8*2).
        b.enlarge(Some(32)).unwrap();
        assert_eq!(b.buf.len(), 32);
        assert!(b.can_read_more());

        // Next enlarge hits the 32-byte cap and returns LimitExceeded.
        let err = b.enlarge(Some(32)).unwrap_err();
        assert!(matches!(
            err.error(),
            crate::error::Error::LimitExceeded {
                resource: "memory_bytes",
                limit: 32,
                ..
            }
        ));
    }

    /// Feeding container + out-of-order `jxlp` + multi-frame animation files
    /// one byte at a time across box/FileHeader/FrameHeader/TOC/section
    /// boundaries must match full-buffer decoding bit-for-bit.
    #[test]
    fn one_byte_incremental_feed_matches_full_buffer_exact() {
        use crate::api::decoder::tests::decode;
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/testdata");
        for name in [
            "exif_brob_trailing_finite.jxl",
            "empty_ooo_jxlp.jxl",
            "5_frames_numbered_jxli.jxl",
        ] {
            let data = std::fs::read(dir.join(name)).unwrap();
            let (_, full_frames) = decode(&data, usize::MAX, false, false, None).unwrap();
            let (_, byte_frames) = decode(&data, 1, false, false, None).unwrap();
            assert_eq!(
                full_frames.len(),
                byte_frames.len(),
                "{name}: frame count mismatch"
            );
            for (fi, (a_chans, b_chans)) in full_frames.iter().zip(&byte_frames).enumerate() {
                assert_eq!(a_chans.len(), b_chans.len(), "{name} frame {fi}: channels");
                for (ci, (a, b)) in a_chans.iter().zip(b_chans).enumerate() {
                    assert_eq!(a.size(), b.size(), "{name} f{fi} c{ci}: dims");
                    for y in 0..a.size().1 {
                        assert_eq!(a.row(y), b.row(y), "{name} f{fi} c{ci} y{y}: pixel diff");
                    }
                }
            }
        }
    }
}
