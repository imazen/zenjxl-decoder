// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use alloc::vec::Vec;
use core::mem;
use enough::Stop;

use whereat::{At, at};
use zencodec::decode::{
    BatchMeta, DecodeDetails, DecodeRowSink, Event, IncrementalDecode, Input, InputRequest,
    MetadataUpdate, Progress, StepError,
};

use crate::api::{
    JxlBitstreamInput, JxlOutputReservation, NoPulse, Pulse, WithStop, states::Initialized,
};

use super::{
    CodecError, Error, ImageInfo, JxlDecodeJob, JxlDecoder, JxlOutputBuffer, OutputHeader,
    OutputInfo, PixelBuf, PixelFormat, ProcessingResult, WithFrameInfo, WithImageInfo,
    applied_orientation, buffer_error, finish_pixels, limit_error, native_error, output_bytes,
};

type StepResult = Result<Progress, StepError<At<CodecError>>>;

/// Incremental byte input with a bounded, owned output frame.
///
/// Final rows become available after the first composited frame is complete.
/// A final container frame also drains trailing metadata before delivering rows.
pub struct JxlIncrementalDecoder {
    job: JxlDecodeJob,
    state: State,
    preferred: Vec<PixelFormat>,
    header: Option<OutputHeader>,
    output_info: Option<OutputInfo>,
    next_offset: u64,
    length: Option<u64>,
    request: Option<InputRequest>,
    has_cms: bool,
    details_taken: bool,
}

struct FrameStorage {
    pixels: PixelBuf,
    _reservation: JxlOutputReservation,
}

enum State {
    Header(JxlDecoder<Initialized>),
    Frame(JxlDecoder<WithImageInfo>),
    Pixels(JxlDecoder<WithFrameInfo>, FrameStorage),
    Trailing(JxlDecoder<WithImageInfo>, FrameStorage),
    Finish,
    Done,
    Failed,
}

impl JxlDecodeJob {
    /// Start an incremental JPEG XL decode using the supplied output preferences.
    pub fn incremental_decoder(self, preferred: &[PixelFormat]) -> JxlIncrementalDecoder {
        let options = self.options(false);
        JxlIncrementalDecoder {
            has_cms: options.has_cms(),
            state: State::Header(JxlDecoder::new(options)),
            job: self,
            preferred: preferred.to_vec(),
            header: None,
            output_info: None,
            next_offset: 0,
            length: None,
            request: None,
            details_taken: false,
        }
    }
}

impl IncrementalDecode for JxlIncrementalDecoder {
    type Error = At<CodecError>;

    fn step(
        &mut self,
        input: Input<'_>,
        sink: &mut dyn DecodeRowSink,
        pulse: Option<&dyn Pulse>,
    ) -> StepResult {
        match self.state {
            State::Done => {
                return Ok(Progress::new(
                    0,
                    Event::Done(self.output_info.as_ref().unwrap().clone()),
                ));
            }
            State::Failed => return Err(StepError::Finished),
            _ => {}
        }
        self.request = None;
        let result = self.advance(input, sink, pulse.unwrap_or(&NoPulse));
        if result.is_err() {
            self.state = State::Failed;
        }
        result
    }

    fn requested(&self) -> &[InputRequest] {
        self.request.as_slice()
    }

    fn info(&self) -> Option<&ImageInfo> {
        self.header.as_ref().map(|header| &header.info)
    }

    fn take_details(&mut self) -> Option<DecodeDetails> {
        if !matches!(self.state, State::Done) || mem::replace(&mut self.details_taken, true) {
            return None;
        }
        self.info().cloned().map(DecodeDetails::new)
    }

    fn output_pixel_format(&self) -> Option<PixelFormat> {
        self.header.as_ref().map(|header| header.format.clone())
    }
}

impl JxlIncrementalDecoder {
    fn advance(
        &mut self,
        input: Input<'_>,
        sink: &mut dyn DecodeRowSink,
        pulse: &dyn Pulse,
    ) -> StepResult {
        let retained = self.job.pulse.clone();
        let output_pulse = WithStop::borrowed(pulse, &retained);
        output_pulse.check().map_err(StepError::Cancelled)?;
        self.length = input.total_len.or(self.length);
        self.job
            .limits
            .check_input_size(self.length.unwrap_or(input.end()))
            .map_err(limit_error)
            .map_err(StepError::Codec)?;
        let mut chunk = Chunk {
            bytes: if input.offset == self.next_offset {
                input.bytes
            } else {
                &[]
            },
            eof: self.length.is_some_and(|length| {
                self.next_offset >= length
                    || input.offset == self.next_offset && input.end() >= length
            }),
        };
        let offered = chunk.bytes.len();
        let event = loop {
            match mem::replace(&mut self.state, State::Failed) {
                State::Header(decoder) => match decoder
                    .process_with_pulse(&mut chunk, pulse)
                    .map_err(step_error)?
                {
                    ProcessingResult::Complete {
                        result: mut decoder,
                    } => {
                        let applied =
                            applied_orientation(self.job.orientation, decoder.basic_info());
                        let header = self
                            .job
                            .configure_header(&mut decoder, &self.preferred, self.has_cms)
                            .map_err(StepError::Codec)?;
                        self.output_info = Some(
                            OutputInfo::full_decode(
                                header.info.width,
                                header.info.height,
                                header.format.clone(),
                            )
                            .with_orientation_applied(applied),
                        );
                        self.header = Some(header);
                        self.state = State::Frame(decoder);
                        break Event::Metadata(MetadataUpdate::HeaderReady);
                    }
                    ProcessingResult::NeedsMoreInput {
                        fallback,
                        size_hint,
                    } => {
                        self.state = State::Header(fallback);
                        self.need(&chunk, offered, size_hint)?;
                        break Event::Need;
                    }
                },
                State::Frame(decoder) => {
                    let header = self.header.as_ref().unwrap();
                    let (width, height) = header.native_size;
                    let bytes =
                        output_bytes(width, height, &header.format).map_err(StepError::Codec)?;
                    let copies = if header.extra_orientation.is_identity() {
                        1
                    } else {
                        2
                    };
                    let bytes = bytes
                        .checked_mul(copies)
                        .ok_or_else(|| step_error(at!(Error::ArithmeticOverflow)))?;
                    let reservation = decoder.reserve_output_bytes(bytes).map_err(step_error)?;
                    match decoder
                        .process_with_pulse(&mut chunk, pulse)
                        .map_err(step_error)?
                    {
                        ProcessingResult::Complete { result } => {
                            let pixels = PixelBuf::new(width, height, header.format.clone())
                                .map_err(buffer_error)
                                .map_err(StepError::Codec)?;
                            self.state = State::Pixels(
                                result,
                                FrameStorage {
                                    pixels,
                                    _reservation: reservation,
                                },
                            );
                        }
                        ProcessingResult::NeedsMoreInput {
                            fallback,
                            size_hint,
                        } => {
                            self.state = State::Frame(fallback);
                            self.need(&chunk, offered, size_hint)?;
                            break Event::Need;
                        }
                    }
                }
                State::Pixels(frame, mut storage) => {
                    let stride = storage.pixels.row_bytes();
                    let height = storage.pixels.height() as usize;
                    let data = storage
                        .pixels
                        .try_cow_contiguous_transmute_mut::<u8>()
                        .map_err(buffer_error)
                        .map_err(StepError::Codec)?;
                    let output = JxlOutputBuffer::new(data, height, stride);
                    match frame
                        .process_with_pulse(&mut chunk, &mut [output], pulse)
                        .map_err(step_error)?
                    {
                        ProcessingResult::Complete { result }
                            if result.is_container() && !result.has_more_frames() =>
                        {
                            self.state = State::Trailing(result, storage);
                        }
                        ProcessingResult::Complete { result } => {
                            break self.deliver(result, storage, sink, &output_pulse)?;
                        }
                        ProcessingResult::NeedsMoreInput {
                            fallback,
                            size_hint,
                        } => {
                            self.state = State::Pixels(fallback, storage);
                            self.need(&chunk, offered, size_hint)?;
                            break Event::Need;
                        }
                    }
                }
                State::Trailing(decoder, storage) => match decoder
                    .process_with_pulse(&mut chunk, pulse)
                    .map_err(step_error)?
                {
                    ProcessingResult::Complete { result } => {
                        break self.deliver(result, storage, sink, &output_pulse)?;
                    }
                    ProcessingResult::NeedsMoreInput {
                        fallback,
                        size_hint,
                    } => {
                        self.state = State::Trailing(fallback, storage);
                        self.need(&chunk, offered, size_hint)?;
                        break Event::Need;
                    }
                },
                State::Finish => {
                    sink.finish().map_err(StepError::Sink)?;
                    self.state = State::Done;
                    break Event::Done(self.output_info.as_ref().unwrap().clone());
                }
                State::Done | State::Failed => {
                    unreachable!("terminal states are handled before processing")
                }
            }
        };
        let consumed = offered - chunk.bytes.len();
        self.next_offset += consumed as u64;
        Ok(Progress::new(consumed, event))
    }

    fn need(
        &mut self,
        chunk: &Chunk<'_>,
        offered: usize,
        hint: usize,
    ) -> Result<(), StepError<At<CodecError>>> {
        if chunk.eof {
            return Err(step_error(at!(Error::OutOfBounds(hint))));
        }
        let offset = self.next_offset + (offered - chunk.bytes.len()) as u64;
        let min_len = chunk.bytes.len().saturating_add(hint.max(1));
        self.request = Some(InputRequest::at_least(offset, min_len));
        Ok(())
    }

    fn deliver<S: crate::api::states::JxlState>(
        &mut self,
        decoder: JxlDecoder<S>,
        storage: FrameStorage,
        sink: &mut dyn DecodeRowSink,
        pulse: &dyn Pulse,
    ) -> Result<Event, StepError<At<CodecError>>> {
        let header = self.header.as_mut().unwrap();
        self.job.add_metadata(&decoder, &mut header.info);
        let pixels = finish_pixels(
            storage.pixels,
            &header.info,
            header.extra_orientation,
            decoder.hcdr().is_some(),
            Some(pulse),
        )
        .map_err(StepError::Codec)?;
        sink.begin(pixels.width(), pixels.height(), pixels.format().clone())
            .map_err(StepError::Sink)?;
        let meta = BatchMeta::final_rows(0);
        sink.push_rows(meta, pixels.as_view())
            .map_err(StepError::Sink)?;
        pulse.check().map_err(StepError::Cancelled)?;
        self.state = State::Finish;
        Ok(Event::Rows {
            meta,
            rows: pixels.height(),
        })
    }
}

fn step_error(error: At<Error>) -> StepError<At<CodecError>> {
    match error.error().stop_reason() {
        Some(reason) => StepError::Cancelled(reason),
        None => StepError::Codec(native_error(error)),
    }
}

struct Chunk<'a> {
    bytes: &'a [u8],
    eof: bool,
}

impl JxlBitstreamInput for Chunk<'_> {
    fn is_eof(&self) -> bool {
        self.eof
    }
    fn available_bytes(&mut self) -> crate::Result<usize> {
        self.bytes.available_bytes()
    }
    fn read(&mut self, buffers: &mut [&mut [u8]]) -> crate::Result<usize> {
        self.bytes.read(buffers)
    }
    fn skip(&mut self, bytes: usize) -> crate::Result<usize> {
        self.bytes.skip(bytes)
    }
}
