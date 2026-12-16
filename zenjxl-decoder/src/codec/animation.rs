// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use alloc::{borrow::Cow, boxed::Box, vec::Vec};

use whereat::{At, at};
use zencodec::{
    ImageSequence,
    animation::FrameDuration,
    decode::{
        AnimationFrame, AnimationFrameDecoder, DecodeRowSink, OwnedAnimationFrame, SinkError,
    },
    errors::{CodecIoKind, InvalidKind},
    time::{TimeBase, ticks_to_duration},
};

use crate::api::{JxlOutputReservation, Pulse, WithStop};

use super::{
    CODEC, CodecError, CodecResult, Error, ErrorCategory, ImageError, ImageInfo, JxlDecodeJob,
    JxlDecoder, JxlOutputBuffer, OutputHeader, OutputInfo, PixelBuf, PixelFormat, RequestError,
    WithImageInfo, buffer_error, complete, finish_pixels, limit_error, native_error, output_bytes,
};

/// Whole-canvas, composited JPEG XL animation frames.
///
/// Input and compositing references are retained. Each render call produces
/// one visible frame in presentation order, with its exact coded duration.
pub struct JxlAnimationFrameDecoder {
    job: JxlDecodeJob,
    data: Vec<u8>,
    decoder: Option<JxlDecoder<WithImageInfo>>,
    header: OutputHeader,
    offset: usize,
    frame_index: u32,
    clock: Option<TimeBase>,
    total_ticks: u64,
    current: Option<OwnedAnimationFrame>,
    _input_reservation: JxlOutputReservation,
}

impl JxlAnimationFrameDecoder {
    pub(super) fn new(
        job: JxlDecodeJob,
        data: Cow<'_, [u8]>,
        preferred: &[PixelFormat],
    ) -> CodecResult<Self> {
        if job.policy.allow_animation == Some(false) {
            return Err(at!(CodecError::new(
                CODEC,
                ErrorCategory::Policy(zencodec::errors::PolicyKind::Decode)
            )));
        }
        job.limits
            .check_input_size(data.len() as u64)
            .map_err(limit_error)?;
        let options = job.options(false, true);
        let has_cms = options.has_cms();
        let mut input = data.as_ref();
        let mut decoder = complete(JxlDecoder::new(options).process(&mut input))?;
        let offset = data.len() - input.len();
        let mut header = job.configure_header(&mut decoder, preferred, has_cms)?;
        job.read_raw_metadata(data.as_ref(), &mut header.info)?;
        let clock = decoder
            .basic_info()
            .animation
            .as_ref()
            .map(|animation| TimeBase::new(animation.tps_denominator, animation.tps_numerator))
            .transpose()
            .map_err(|error| {
                at!(CodecError::from_parts(
                    CODEC,
                    ImageError::Malformed.into(),
                    Box::new(error)
                ))
            })?;
        let input_reservation = decoder
            .reserve_output_bytes(data.len() as u64)
            .map_err(native_error)?;
        let data = match data {
            Cow::Owned(bytes) => bytes,
            Cow::Borrowed(bytes) => {
                let mut data = Vec::new();
                data.try_reserve_exact(bytes.len())
                    .map_err(|error| native_error(at!(Error::OutOfMemory(error))))?;
                data.extend_from_slice(bytes);
                data
            }
        };
        let start_frame = job.start_frame;
        let mut result = Self {
            job,
            data,
            decoder: Some(decoder),
            header,
            offset,
            clock,
            frame_index: 0,
            total_ticks: 0,
            current: None,
            _input_reservation: input_reservation,
        };
        for _ in 0..start_frame {
            if result.next_owned(None)?.is_none() {
                return Err(frame_index_error());
            }
        }
        if start_frame > 0
            && result
                .decoder
                .as_ref()
                .is_none_or(|decoder| !decoder.has_more_frames())
        {
            return Err(frame_index_error());
        }
        Ok(result)
    }

    fn next_owned(
        &mut self,
        pulse: Option<&dyn Pulse>,
    ) -> CodecResult<Option<OwnedAnimationFrame>> {
        self.current = None;
        let Some(decoder) = self.decoder.take() else {
            return Ok(None);
        };
        if !decoder.has_more_frames() {
            return Ok(None);
        }
        let count = self
            .frame_index
            .checked_add(1)
            .ok_or_else(|| native_error(at!(Error::ArithmeticOverflow)))?;
        self.job.limits.check_frames(count).map_err(limit_error)?;
        let (width, height) = self.header.native_size;
        let area = u64::from(width) * u64::from(height);
        self.job
            .limits
            .check_total_pixels(area.saturating_mul(u64::from(count)))
            .map_err(limit_error)?;
        let bytes = output_bytes(width, height, &self.header.format)?;
        let copies = if self.header.extra_orientation.is_identity() {
            1
        } else {
            2
        };
        let bytes = bytes
            .checked_mul(copies)
            .ok_or_else(|| native_error(at!(Error::ArithmeticOverflow)))?;
        let _reservation = decoder.reserve_output_bytes(bytes).map_err(native_error)?;
        let mut input = &self.data[self.offset..];
        let frame = if let Some(pulse) = pulse {
            complete(decoder.process_with_pulse(&mut input, pulse))?
        } else {
            complete(decoder.process(&mut input))?
        };
        let ticks = frame
            .scanned_frames()
            .last()
            .map_or(0, |info| info.duration_ticks);
        let (duration, total_ticks) = self.advance_clock(ticks)?;

        let mut pixels =
            PixelBuf::new(width, height, self.header.format.clone()).map_err(buffer_error)?;
        let stride = pixels.row_bytes();
        let buffer = pixels
            .try_cow_contiguous_transmute_mut::<u8>()
            .map_err(buffer_error)?;
        let output = JxlOutputBuffer::new(buffer, height as usize, stride);
        let decoder = if let Some(pulse) = pulse {
            complete(frame.process_with_pulse(&mut input, &mut [output], pulse))?
        } else {
            complete(frame.process(&mut input, &mut [output]))?
        };
        let combined;
        let output_pulse = if let Some(pulse) = pulse {
            combined = WithStop::borrowed(pulse, &self.job.pulse);
            &combined as &dyn Pulse
        } else {
            &self.job.pulse as &dyn Pulse
        };
        self.job.add_metadata(&decoder, &mut self.header.info);
        let pixels = finish_pixels(
            pixels,
            &self.header.info,
            self.header.extra_orientation,
            Some(super::hdr::description(&self.header.info)),
            Some(output_pulse),
        )?;
        self.decoder = Some(decoder);
        self.offset = self.data.len() - input.len();
        let frame_index = self.frame_index;
        self.frame_index = count;
        self.total_ticks = total_ticks;
        Ok(Some(OwnedAnimationFrame::with_duration(
            pixels,
            duration,
            frame_index,
        )))
    }

    fn advance_clock(&self, ticks: u32) -> CodecResult<(FrameDuration, u64)> {
        let Some(base) = self.clock else {
            return Ok((FrameDuration::from_millis(0), 0));
        };
        let total = self
            .total_ticks
            .checked_add(u64::from(ticks))
            .ok_or_else(|| native_error(at!(Error::ArithmeticOverflow)))?;
        let milliseconds = (u128::from(total) * u128::from(base.numerator()) * 1000)
            .div_ceil(u128::from(base.denominator()));
        self.job
            .limits
            .check_animation_ms(u64::try_from(milliseconds).unwrap_or(u64::MAX))
            .map_err(limit_error)?;
        ticks_to_duration(u64::from(ticks), base)
            .map_err(|error| {
                at!(CodecError::from_parts(
                    CODEC,
                    ImageError::Malformed.into(),
                    Box::new(error)
                ))
            })
            .map(|duration| (duration, total))
    }
}

impl AnimationFrameDecoder for JxlAnimationFrameDecoder {
    type Error = At<CodecError>;

    fn wrap_sink_error(error: SinkError) -> Self::Error {
        at!(CodecError::from_parts(
            CODEC,
            ErrorCategory::Io(CodecIoKind::opaque()),
            error
        ))
    }

    fn info(&self) -> &ImageInfo {
        &self.header.info
    }

    fn frame_count(&self) -> Option<u32> {
        self.header.info.frame_count()
    }

    fn loop_count(&self) -> Option<u32> {
        match self.header.info.sequence {
            ImageSequence::Animation { loop_count, .. } => loop_count,
            _ => None,
        }
    }

    fn render_next_frame(
        &mut self,
        pulse: Option<&dyn Pulse>,
    ) -> CodecResult<Option<AnimationFrame<'_>>> {
        self.current = self.next_owned(pulse)?;
        Ok(self
            .current
            .as_ref()
            .map(OwnedAnimationFrame::as_animation_frame))
    }

    fn render_next_frame_owned(
        &mut self,
        pulse: Option<&dyn Pulse>,
    ) -> CodecResult<Option<OwnedAnimationFrame>> {
        self.next_owned(pulse)
    }

    fn render_next_frame_to_sink(
        &mut self,
        pulse: Option<&dyn Pulse>,
        sink: &mut dyn DecodeRowSink,
    ) -> CodecResult<Option<OutputInfo>> {
        zencodec::helpers::copy_frame_to_sink(self, pulse, sink)
    }
}

fn frame_index_error() -> At<CodecError> {
    at!(CodecError::new(
        CODEC,
        RequestError::Invalid(InvalidKind::Parameters).into()
    ))
}
