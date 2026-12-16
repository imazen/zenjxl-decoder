// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use core::{iter::FusedIterator, ops::Range};

use whereat::at;

use crate::{
    api::{
        JxlDecoder, JxlDecoderOptions, JxlSignatureType, ProcessingResult,
        check_signature_internal, states::WithImageInfo,
    },
    container::framing::BoxHeader,
    error::{Error, Result},
};

/// A borrowed top-level box in a JPEG XL container.
#[derive(Debug, Clone, Copy)]
pub struct JxlBox<'a> {
    kind: [u8; 4],
    offset: usize,
    header_len: usize,
    bytes: &'a [u8],
    to_end: bool,
}

impl<'a> JxlBox<'a> {
    /// Four-byte box type.
    pub fn kind(self) -> [u8; 4] {
        self.kind
    }

    /// File-relative range of the header and payload together.
    pub fn range(self) -> Range<usize> {
        self.offset..self.offset + self.bytes.len()
    }

    /// The encoded box including its header.
    pub fn bytes(self) -> &'a [u8] {
        self.bytes
    }

    /// The payload, including the sequence number for `jxlp` boxes.
    pub fn payload(self) -> &'a [u8] {
        &self.bytes[self.header_len..]
    }

    /// Whether the declared size runs to the end of the file.
    pub fn extends_to_end(self) -> bool {
        self.to_end
    }
}

/// An allocation-free top-level container inventory.
///
/// A container yields its signature box first. A bare codestream yields no
/// boxes. Iteration stops after the first malformed or truncated box.
/// Framing is checked here. Use the decoder to validate box ordering and
/// payload semantics.
#[derive(Debug, Clone)]
pub struct JxlBoxes<'a> {
    remaining: &'a [u8],
    offset: usize,
}

impl<'a> JxlBoxes<'a> {
    /// Identify the input and prepare to walk its top-level boxes.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        let remaining = match check_signature_internal(data)? {
            Some(JxlSignatureType::Container) => data,
            Some(JxlSignatureType::Codestream) => &[],
            None => return Err(at!(Error::InvalidSignature)),
        };
        Ok(Self {
            remaining,
            offset: 0,
        })
    }

    /// File offset at the next box boundary or at a malformed suffix.
    pub fn offset(&self) -> usize {
        self.offset
    }
}

impl<'a> Iterator for JxlBoxes<'a> {
    type Item = Result<JxlBox<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        let remaining = core::mem::take(&mut self.remaining);
        if remaining.is_empty() {
            return None;
        }
        Some((|| {
            let header = BoxHeader::parse(remaining)?;
            let len = match header.payload_len(0)? {
                Some(payload) => {
                    let available = remaining.len() - header.header_len;
                    if payload > available as u64 {
                        let deficit = payload - available as u64;
                        return Err(at!(Error::OutOfBounds(
                            usize::try_from(deficit).unwrap_or(usize::MAX)
                        )));
                    }
                    header.header_len + payload as usize
                }
                None => remaining.len(),
            };
            let (bytes, tail) = remaining.split_at(len);
            let offset = self.offset;
            self.remaining = tail;
            self.offset += len;
            Ok(JxlBox {
                kind: header.kind,
                offset,
                header_len: header.header_len,
                bytes,
                to_end: header.size.is_none(),
            })
        })())
    }
}

impl FusedIterator for JxlBoxes<'_> {}

/// Discover visible frames and the codestream length without reconstructing pixels.
///
/// Read the results with [`JxlDecoder::scanned_frames`] and
/// [`JxlDecoder::codestream_length`]. Header limits and cancellation apply,
/// including to invisible frames and previews. Use [`JxlBoxes`] to inspect
/// physical boxes after the codestream.
pub fn scan_frames(
    mut input: &[u8],
    options: JxlDecoderOptions,
) -> Result<JxlDecoder<WithImageInfo>> {
    scan_frames_from(&mut input, options)
}

pub(crate) fn scan_frames_from(
    input: &mut &[u8],
    options: JxlDecoderOptions,
) -> Result<JxlDecoder<WithImageInfo>> {
    let mut image = complete(JxlDecoder::new(options.with_scan_frames_only(true)).process(input)?)?;
    while image.has_more_frames() {
        let frame = complete(image.process(input)?)?;
        image = complete(frame.skip_frame(input)?)?;
    }
    Ok(image)
}

fn complete<T, U>(result: ProcessingResult<T, U>) -> Result<T> {
    match result {
        ProcessingResult::Complete { result } => Ok(result),
        ProcessingResult::NeedsMoreInput { size_hint, .. } => {
            Err(at!(Error::OutOfBounds(size_hint)))
        }
    }
}
