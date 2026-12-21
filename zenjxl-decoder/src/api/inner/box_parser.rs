// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use alloc::{collections::VecDeque, vec::Vec};
use whereat::at;

use crate::container::frame_index::FrameIndexBox;
use crate::container::framing::BoxHeader;
use crate::container::gain_map::GainMapBundle;
use crate::error::{Error, Result};

use crate::api::{
    JxlBitstreamInput, JxlSignatureType, check_signature_internal, inner::process::SmallBuffer,
};

enum ParseState {
    SignatureNeeded,
    BoxNeeded,
    CodestreamBox(u64),
    SkippableBox(u64),
    /// Reading the first 8 payload bytes of `ftyp` (major brand + minor
    /// version), then skipping `skip_rest` bytes of compatible brands.
    FtypHead {
        head: [u8; 8],
        got: u8,
        skip_rest: u64,
    },
    /// Buffering an out-of-order `jxlp` box (payload accumulates in
    /// `OooJxlp::pending`) until its logical index comes up.
    BufferingOooJxlp {
        remaining: u64,
        idx: u32,
        last: bool,
    },
    /// The last codestream box has been consumed, nothing is buffered and the
    /// container has no more bytes: there is no further codestream.
    Exhausted,
    #[cfg(feature = "jpeg")]
    JbrdBox(u64),
    /// Buffering a jxli box: (remaining bytes, accumulated content).
    BufferingFrameIndex(u64, Vec<u8>),
    /// Buffering a jhgm box: (remaining bytes, accumulated content).
    BufferingGainMap(u64, Vec<u8>),
    /// Buffering an Exif box: (remaining bytes, accumulated content).
    BufferingExif(u64, Vec<u8>),
    /// Buffering an xml (XMP) box: (remaining bytes, accumulated content).
    BufferingXmp(u64, Vec<u8>),
    /// Buffering a bounded `hCdR` HDR content-description box: (remaining bytes, content).
    BufferingHcdr(u64, Vec<u8>),
    /// Buffering a brob (brotli-compressed) box: (remaining bytes, accumulated
    /// content). The content is `[4-byte inner box type][brotli payload]`; once
    /// complete it is decompressed and routed to exif/xmp by the inner type.
    #[cfg(feature = "brob")]
    BufferingBrob(u64, Vec<u8>),
}

/// Which container box the codestream bytes currently being parsed come
/// from. Recorded per frame start so a seek can restore the `jxlp` index
/// bookkeeping at the target position. Each value identifies one box of
/// the file: `Jxlp` indices increase, and `None` (bare codestream), `Jxlc`
/// and `LastJxlp` occur at most once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CodestreamBoxType {
    None,
    Jxlc,
    Jxlp(u32),
    LastJxlp,
}

/// One codestream box the parser has entered: where its payload sits in the
/// concatenated codestream and in the file. The codestream parser maps a
/// frame's codestream position through these records to get a seekable file
/// position, independent of how far ahead the box parser has already read.
#[derive(Debug, Clone, Copy)]
struct CodestreamBoxRecord {
    /// Codestream position of the box's first payload byte.
    cs_start: u64,
    /// File offset of the box's first payload byte.
    file_start: u64,
    /// Payload length (`u64::MAX`: unbounded / bare codestream).
    len: u64,
    box_type: CodestreamBoxType,
}

/// Out-of-order `jxlp` support (ISO/IEC 18181-2 with `ftyp` minor version 1;
/// `cjxl --output_mode 2` writes such files; libjxl decodes them).
///
/// A `jxlp` box whose index is ahead of the next expected one is buffered by
/// index and spliced in front of the container input the moment the
/// preceding index has been consumed. Upstream jxl-rs #752 / #777.
#[derive(Default)]
struct OooJxlp {
    /// `ftyp` minor version: 0 = `jxlp` boxes must be in order, 1 = out-of-order allowed.
    file_format_version: u32,
    ftyp_seen: bool,
    /// Payload of the box currently in `ParseState::BufferingOooJxlp`.
    pending: Vec<u8>,
    /// Complete out-of-order payloads keyed by logical index (`is_last` flag kept).
    buffered: alloc::collections::BTreeMap<u32, (Vec<u8>, bool)>,
}

impl OooJxlp {
    /// libjxl's `kNumBuffersLimit`: a file cannot make us hold more than this
    /// many boxes ahead of the one we are decoding. `lib/jxl/decode.cc:558`,
    /// `static constexpr size_t kNumBuffersLimit = size_t{1 << 20};`, enforced
    /// at `decode.cc:1996` -- verified byte-for-byte at both the `v0.12.0` tag
    /// (the release that produced our test files) and in a 0.13.0 tree.
    /// The count scales with image size -- a 12000x9000 `cjxl -e 7
    /// --output_mode=2` file measured here holds 1727 `jxlp` boxes and needs
    /// 1724 of them buffered at once -- while every buffered box costs at
    /// least its 12-byte header of input and its payload is allocated
    /// fallibly, so the bytes, not this count, bound the memory.
    const MAX_BUFFERED_BOXES: usize = 1 << 20;
}

/// Counts the bytes pulled from the wrapped input, so the box parser can
/// account for every byte of the file it consumed (see `total_file_read`).
struct CountingInput<'a> {
    inner: &'a mut dyn JxlBitstreamInput,
    count: u64,
}

impl JxlBitstreamInput for CountingInput<'_> {
    fn is_eof(&self) -> bool {
        self.inner.is_eof()
    }

    fn available_bytes(&mut self) -> Result<usize> {
        self.inner.available_bytes()
    }

    fn read(&mut self, bufs: &mut [&mut [u8]]) -> Result<usize> {
        let num = self.inner.read(bufs)?;
        self.count += num as u64;
        Ok(num)
    }

    fn skip(&mut self, bytes: usize) -> Result<usize> {
        let num = self.inner.skip(bytes)?;
        self.count += num as u64;
        Ok(num)
    }
}

/// File positions from successful native parsing and the first rejected box.
#[cfg(feature = "inventory")]
#[derive(Clone, Copy, Default)]
pub(crate) struct BoxAudit {
    active: Option<u64>,
    pub(crate) rejected: Option<u64>,
    pub(crate) exif: Option<u64>,
    pub(crate) xmp: Option<u64>,
    pub(crate) hdr: Option<u64>,
    pub(crate) gain: Option<u64>,
}

pub(super) struct BoxParser {
    pub(super) box_buffer: SmallBuffer,
    /// Total bytes ever pulled from the caller's input (through
    /// `get_more_codestream` or counted explicitly by the codestream parser's
    /// direct section reads). Some of them may still sit unconsumed in
    /// [`Self::box_buffer`] or in buffered out-of-order `jxlp` payloads; see
    /// [`Self::buffered_leftover`].
    pub(super) total_file_read: u64,
    state: ParseState,
    box_type: CodestreamBoxType,
    /// Set once an out-of-order `jxlp` box has been buffered. From then on
    /// the bytes handed to the codestream parser are no longer in file order,
    /// so "bytes consumed so far" is not a file position and frame-start
    /// offsets recorded for seeking are meaningless.
    pub(super) reordered_jxlp: bool,
    /// Codestream bytes handed to the codestream parser so far (see
    /// [`Self::consume_codestream`]); the codestream position of the next
    /// byte the parser will receive.
    pub(super) codestream_consumed: u64,
    /// The most recent codestream boxes entered (oldest first), enough to
    /// map any position the codestream parser may still be working on.
    codestream_boxes: VecDeque<CodestreamBoxRecord>,
    #[cfg(feature = "jpeg")]
    jbrd_data: Option<Vec<u8>>,
    /// Parsed frame index box, if present in the file.
    pub(super) frame_index: Option<FrameIndexBox>,
    /// Parsed gain map bundle, if present in the file.
    pub(super) gain_map: Option<GainMapBundle>,
    gain_map_box_offset: Option<u64>,
    /// Raw EXIF data from the `Exif` container box (without the 4-byte TIFF offset prefix).
    pub(super) exif: Option<Vec<u8>>,
    /// Raw XMP data from the `xml ` container box.
    pub(super) xmp: Option<Vec<u8>>,
    /// Bounded raw payload from the first `hCdR` container box, if present.
    pub(super) hcdr: Option<Vec<u8>>,
    /// True once the 12-byte JPEG XL container signature has been parsed.
    pub(super) is_container: bool,
    ooo_jxlp: OooJxlp,
    /// Reused initialized scratch buffer (capped at 64 KiB, allocated lazily
    /// only when buffering container payloads) so short reads never repeatedly
    /// zero a slice proportional to already-buffered payload length.
    read_scratch: Vec<u8>,
    #[cfg(feature = "inventory")]
    pub(super) audit: BoxAudit,
}

impl BoxParser {
    pub(super) fn new() -> Self {
        BoxParser {
            box_buffer: SmallBuffer::new(128),
            total_file_read: 0,
            state: ParseState::SignatureNeeded,
            box_type: CodestreamBoxType::None,
            reordered_jxlp: false,
            codestream_consumed: 0,
            codestream_boxes: VecDeque::new(),
            #[cfg(feature = "jpeg")]
            jbrd_data: None,
            frame_index: None,
            gain_map: None,
            gain_map_box_offset: None,
            exif: None,
            xmp: None,
            hcdr: None,
            is_container: false,
            ooo_jxlp: OooJxlp::default(),
            read_scratch: Vec::new(),
            #[cfg(feature = "inventory")]
            audit: BoxAudit::default(),
        }
    }

    /// Whether the container's last codestream box (`jxlc`, or the `jxlp`
    /// marked last) has been handed out in full. A size-0 `jxlc` runs to end
    /// of file (`CodestreamBox(u64::MAX)`) and a bare codestream has no box,
    /// so neither ever reports an end.
    pub(super) fn codestream_ended(&self) -> bool {
        matches!(
            self.box_type,
            CodestreamBoxType::Jxlc | CodestreamBoxType::LastJxlp
        ) && !matches!(self.state, ParseState::CodestreamBox(n) if n > 0)
    }

    fn next_expected_jxlp_index(&self) -> Option<u32> {
        match self.box_type {
            CodestreamBoxType::None => Some(0),
            CodestreamBoxType::Jxlp(i) => Some(i + 1),
            CodestreamBoxType::LastJxlp | CodestreamBoxType::Jxlc => None,
        }
    }

    /// If the next expected `jxlp` index was received out of order, splice
    /// its payload in front of the container input as the next codestream
    /// box.
    ///
    /// A `jxlp` box may legally be empty (a 12-byte box that carries only an
    /// index); `cjxl --output_mode=2` emits such boxes as placeholders it
    /// never fills in. An empty box advances the expected index but yields no
    /// codestream bytes, so keep injecting until a non-empty payload lands in
    /// the box buffer or nothing more is buffered. Stopping on an empty box
    /// would leave the parser looking for the *next box in the file* while the
    /// following indices are still held here -- at end of file that is an
    /// unsatisfiable read, reported as a truncated file.
    fn try_inject_next_buffered_jxlp(&mut self) -> Result<()> {
        while let Some(next) = self.next_expected_jxlp_index() {
            let Some((payload, is_last)) = self.ooo_jxlp.buffered.remove(&next) else {
                return Ok(());
            };
            self.box_type = if is_last {
                CodestreamBoxType::LastJxlp
            } else {
                CodestreamBoxType::Jxlp(next)
            };
            if payload.is_empty() {
                self.state = ParseState::BoxNeeded;
                continue;
            }
            let len = payload.len() as u64;
            self.box_buffer.inject_bytes_front(payload)?;
            self.state = ParseState::CodestreamBox(len);
            return Ok(());
        }
        Ok(())
    }

    /// Take the accumulated JBRD box data, if any was found.
    #[cfg(feature = "jpeg")]
    pub(super) fn take_jbrd_data(&mut self) -> Option<Vec<u8>> {
        self.jbrd_data.take()
    }

    // Reads input until the next byte of codestream is available.
    // This function might over-read bytes. Thus, the contents of self.box_buffer should always be
    // read after this function call.
    // Returns the number of codestream bytes that will be available to be read after this call,
    // including any bytes in self.box_buffer.
    // Might return `u64::MAX`, indicating that the rest of the file is codestream.
    pub(super) fn get_more_codestream(
        &mut self,
        input: &mut dyn JxlBitstreamInput,
        stop: &dyn enough::Stop,
    ) -> Result<u64> {
        let mut counting = CountingInput {
            inner: input,
            count: 0,
        };
        let result = self.get_more_codestream_impl(&mut counting, stop);
        self.total_file_read += counting.count;
        self.record_entered_codestream_box();
        #[cfg(feature = "inventory")]
        if let Err(error) = &result
            && !matches!(error.error(), Error::OutOfBounds(_))
            && error.error().kind() == crate::error::ErrorClass::InvalidBitstream
            && self.audit.rejected.is_none()
        {
            self.audit.rejected = self.audit.active;
        }
        result
    }

    // Frame parsing may still have buffered codestream bytes after the last
    // container payload was read. Leave subsequent boxes for trailer draining.
    pub(super) fn get_frame_codestream(
        &mut self,
        input: &mut dyn JxlBitstreamInput,
        stop: &dyn enough::Stop,
    ) -> Result<u64> {
        if self.codestream_ended() {
            Ok(0)
        } else {
            self.get_more_codestream(input, stop)
        }
    }

    /// Parses the boxes after the codestream: skips whatever is left of the
    /// current codestream box (bytes the image no longer needs, such as junk
    /// after the last frame) and carries on with the next box, until the end
    /// of the input or a box that cannot be parsed. Captures `Exif`, `xml `,
    /// `jhgm` and `jxli` boxes on the way.
    ///
    /// When `input.is_eof()` is `false`, running out of bytes before the
    /// container finishes returns `Err(Error::OutOfBounds(_))` so incremental
    /// callers can supply more chunks and resume; at EOF (`input.is_eof()`),
    /// draining finishes cleanly with `Ok(())`.
    pub(super) fn drain_after_codestream(
        &mut self,
        input: &mut dyn JxlBitstreamInput,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        loop {
            crate::error::check_stop(stop)?;
            let avail = match self.get_more_codestream(input, stop) {
                Ok(n) => n,
                Err(e) if matches!(e.error(), Error::OutOfBounds(_)) => {
                    if input.is_eof() {
                        return Ok(());
                    }
                    return Err(e);
                }
                Err(e) => return Err(e),
            };
            if avail == 0 || avail == u64::MAX {
                return Ok(());
            }
            let want = avail.min(usize::MAX as u64) as usize;
            let skipped = if !self.box_buffer.is_empty() {
                self.box_buffer.consume(want)
            } else {
                let n = input.skip(want)?;
                self.total_file_read += n as u64;
                n
            };
            if skipped == 0 {
                if input.is_eof() {
                    return Ok(());
                }
                return Err(at!(Error::OutOfBounds(want)));
            }
            self.consume_codestream(skipped as u64)?;
        }
    }

    /// Records the codestream box the parser is in, if it is a new one (each
    /// [`CodestreamBoxType`] value occurs once per file). Called right after
    /// the box header has been consumed and before any payload byte is handed
    /// out, so the box buffer starts exactly at the payload.
    fn record_entered_codestream_box(&mut self) {
        let ParseState::CodestreamBox(len) = self.state else {
            return;
        };
        if self
            .codestream_boxes
            .back()
            .is_some_and(|b| b.box_type == self.box_type)
        {
            return;
        }
        const MAX_RECORDS: usize = 16;
        if self.codestream_boxes.len() >= MAX_RECORDS {
            self.codestream_boxes.pop_front();
        }
        self.codestream_boxes.push_back(CodestreamBoxRecord {
            cs_start: self.codestream_consumed,
            file_start: self
                .total_file_read
                .saturating_sub(self.box_buffer.len() as u64),
            len,
            box_type: self.box_type,
        });
    }

    /// Maps a codestream position to `(file_offset, remaining_in_box,
    /// box_type)`, or `None` if the box holding it has not been entered yet
    /// (the position is exactly at the end of the last known box) or is no
    /// longer remembered.
    pub(super) fn locate_codestream_pos(&self, pos: u64) -> Option<(u64, u64, CodestreamBoxType)> {
        self.codestream_boxes
            .iter()
            .rev()
            .find(|b| {
                b.cs_start <= pos && (b.len == u64::MAX || pos < b.cs_start.saturating_add(b.len))
            })
            .map(|b| {
                let into = pos - b.cs_start;
                let remaining = if b.len == u64::MAX {
                    u64::MAX
                } else {
                    b.len - into
                };
                (b.file_start + into, remaining, b.box_type)
            })
    }

    /// Bytes read from the input that are still buffered (not yet part of any
    /// parsed structure): the box buffer plus buffered out-of-order `jxlp`
    /// payloads.
    pub(super) fn buffered_leftover(&self) -> u64 {
        self.box_buffer.len() as u64
            + self.ooo_jxlp.pending.len() as u64
            + self
                .ooo_jxlp
                .buffered
                .values()
                .map(|(data, _)| data.len() as u64)
                .sum::<u64>()
    }

    fn get_more_codestream_impl(
        &mut self,
        input: &mut CountingInput<'_>,
        stop: &dyn enough::Stop,
    ) -> Result<u64> {
        let live_stop = stop.live();
        loop {
            if let Some(live) = live_stop {
                crate::error::check_stop(live)?;
            }
            match &mut self.state {
                ParseState::SignatureNeeded => {
                    self.box_buffer.refill(|b| input.read(b), None)?;
                    match check_signature_internal(&self.box_buffer)? {
                        None => return Err(at!(Error::InvalidSignature)),
                        Some(JxlSignatureType::Codestream) => {
                            self.state = ParseState::CodestreamBox(u64::MAX);
                            return Ok(u64::MAX);
                        }
                        Some(JxlSignatureType::Container) => {
                            self.is_container = true;
                            self.box_buffer
                                .consume(JxlSignatureType::Container.signature().len());
                            self.state = ParseState::BoxNeeded;
                        }
                    }
                }
                ParseState::Exhausted => {
                    return Ok(0);
                }
                ParseState::CodestreamBox(0) => {
                    // An empty codestream box (e.g. a `jxlp` with an index but no
                    // payload) contributes nothing; look for the next box.
                    self.state = ParseState::BoxNeeded;
                    self.try_inject_next_buffered_jxlp()?;
                }
                ParseState::FtypHead {
                    head,
                    got,
                    skip_rest,
                } => {
                    while *got < 8 {
                        if self.box_buffer.is_empty() {
                            self.box_buffer.refill(|b| input.read(b), None)?;
                        }
                        if self.box_buffer.is_empty() {
                            // Partial brand stays in place so a tiny next chunk can resume.
                            return Err(at!(Error::OutOfBounds(8 - *got as usize)));
                        }
                        head[*got as usize] = self.box_buffer[0];
                        self.box_buffer.consume(1);
                        *got += 1;
                    }
                    if &head[0..4] != b"jxl " {
                        return Err(at!(Error::InvalidBox));
                    }
                    let version = u32::from_be_bytes(head[4..8].try_into().unwrap());
                    if version > 1 {
                        return Err(at!(Error::InvalidBox));
                    }
                    let skip_rest = *skip_rest;
                    self.ooo_jxlp.file_format_version = version;
                    self.ooo_jxlp.ftyp_seen = true;
                    self.state = if skip_rest == 0 {
                        ParseState::BoxNeeded
                    } else {
                        ParseState::SkippableBox(skip_rest)
                    };
                }
                ParseState::BufferingOooJxlp {
                    remaining,
                    idx,
                    last,
                } => {
                    // A `jxlp` box may carry only an index and no payload, and
                    // `cjxl --output_mode=2` emits such placeholders. Such a box
                    // is complete the moment its header has been consumed: there
                    // is nothing left to read, and asking the input for zero
                    // bytes returns `Ok(0)`, which the read below (like every
                    // other reader here) has to treat as end of input. Reading
                    // at all in that case wedged the parser in this state,
                    // failing every later call with `OutOfBounds(0)`.
                    if read_sized_box_chunk(
                        &mut self.box_buffer,
                        &mut self.read_scratch,
                        input,
                        remaining,
                        &mut self.ooo_jxlp.pending,
                    )? {
                        let (idx, last) = (*idx, *last);
                        let payload = core::mem::take(&mut self.ooo_jxlp.pending);
                        self.ooo_jxlp.buffered.insert(idx, (payload, last));
                        self.state = ParseState::BoxNeeded;
                    }
                }
                ParseState::CodestreamBox(b) => {
                    return Ok(*b);
                }
                ParseState::SkippableBox(s) => {
                    if *s == 0 {
                        // Empty box (size == header size): nothing to skip.
                        self.state = ParseState::BoxNeeded;
                        continue;
                    }
                    let to_eof = *s == u64::MAX;
                    let num = (*s).min(usize::MAX as u64) as usize;
                    let skipped = if !self.box_buffer.is_empty() {
                        self.box_buffer.consume(num)
                    } else {
                        input.skip(num)?
                    };
                    if skipped == 0 {
                        if to_eof && input.is_eof() {
                            self.state = ParseState::Exhausted;
                            return Ok(0);
                        }
                        return Err(at!(Error::OutOfBounds(num)));
                    }
                    if !to_eof {
                        *s -= skipped as u64;
                        if *s == 0 {
                            self.state = ParseState::BoxNeeded;
                        }
                    }
                }
                #[cfg(feature = "jpeg")]
                ParseState::JbrdBox(remaining) => {
                    let jbrd = self.jbrd_data.get_or_insert_with(Vec::new);
                    if read_sized_box_chunk(
                        &mut self.box_buffer,
                        &mut self.read_scratch,
                        input,
                        remaining,
                        jbrd,
                    )? {
                        self.state = ParseState::BoxNeeded;
                    }
                }
                ParseState::BufferingFrameIndex(remaining, buf) => {
                    if read_sized_box_chunk(
                        &mut self.box_buffer,
                        &mut self.read_scratch,
                        input,
                        remaining,
                        buf,
                    )? {
                        // Parse the buffered frame index box.
                        self.frame_index = Some(FrameIndexBox::parse(buf)?);
                        self.state = ParseState::BoxNeeded;
                    }
                }
                ParseState::BufferingGainMap(remaining, buf) => {
                    if read_sized_box_chunk(
                        &mut self.box_buffer,
                        &mut self.read_scratch,
                        input,
                        remaining,
                        buf,
                    )? {
                        // Parse the buffered gain map bundle.
                        self.gain_map = Some(GainMapBundle::parse(buf)?);
                        #[cfg(feature = "inventory")]
                        {
                            self.audit.gain = self.audit.active;
                        }
                        self.state = ParseState::BoxNeeded;
                    }
                }
                ParseState::BufferingExif(remaining, buf) => {
                    match fill_metadata_box(
                        &mut self.box_buffer,
                        &mut self.read_scratch,
                        input,
                        remaining,
                        buf,
                        MAX_METADATA_BOX,
                    )? {
                        MetadataFill::More => {}
                        status => {
                            // Exif box payload starts with a 4-byte TIFF header offset
                            // (big-endian u32). Strip it in place to return raw EXIF/TIFF data.
                            let mut buf = core::mem::take(buf);
                            if strip_exif_offset(&mut buf) {
                                self.set_exif(buf);
                            }
                            self.state = status.next_state();
                        }
                    }
                }
                ParseState::BufferingXmp(remaining, buf) => {
                    match fill_metadata_box(
                        &mut self.box_buffer,
                        &mut self.read_scratch,
                        input,
                        remaining,
                        buf,
                        MAX_METADATA_BOX,
                    )? {
                        MetadataFill::More => {}
                        status => {
                            let payload = core::mem::take(buf);
                            self.set_xmp(payload);
                            self.state = status.next_state();
                        }
                    }
                }
                ParseState::BufferingHcdr(remaining, buf) => {
                    match fill_metadata_box(
                        &mut self.box_buffer,
                        &mut self.read_scratch,
                        input,
                        remaining,
                        buf,
                        MAX_HCDR_BOX + 1,
                    )? {
                        MetadataFill::More => {}
                        MetadataFill::Complete => {
                            let payload = core::mem::take(buf);
                            if self.hcdr.is_none() && is_valid_hcdr_len(payload.len()) {
                                self.hcdr = Some(payload);
                                #[cfg(feature = "inventory")]
                                {
                                    self.audit.hdr = self.audit.active;
                                }
                            }
                            self.state = ParseState::BoxNeeded;
                        }
                        MetadataFill::CapReached => {
                            // Oversized unsized `hCdR` box: drop the prefix and
                            // skip the remainder to EOF.
                            self.state = ParseState::SkippableBox(u64::MAX);
                        }
                    }
                }
                #[cfg(feature = "brob")]
                ParseState::BufferingBrob(remaining, buf) => {
                    match fill_metadata_box(
                        &mut self.box_buffer,
                        &mut self.read_scratch,
                        input,
                        remaining,
                        buf,
                        MAX_METADATA_BOX,
                    )? {
                        MetadataFill::More => {}
                        status => {
                            // brob payload = [4-byte inner box type][brotli stream].
                            if buf.len() >= 4
                                && let Some(mut out) = brotli_decompress_box(&buf[4..], stop)?
                            {
                                match &buf[0..4] {
                                    // Same handling as a raw Exif box: strip the
                                    // 4-byte TIFF-header offset in place.
                                    b"Exif" if strip_exif_offset(&mut out) => self.set_exif(out),
                                    b"xml " => self.set_xmp(out),
                                    _ => {}
                                }
                            }
                            self.state = status.next_state();
                        }
                    }
                }
                ParseState::BoxNeeded => {
                    let read = self.box_buffer.refill(|b| input.read(b), None)?;
                    if self.box_buffer.is_empty()
                        && read == 0
                        && self.ooo_jxlp.ftyp_seen
                        && self.ooo_jxlp.buffered.is_empty()
                        && matches!(
                            self.box_type,
                            CodestreamBoxType::Jxlc | CodestreamBoxType::LastJxlp
                        )
                        && input.is_eof()
                    {
                        self.state = ParseState::Exhausted;
                        return Ok(0);
                    }
                    #[cfg(feature = "inventory")]
                    {
                        self.audit.active =
                            Some(self.total_file_read + input.count - self.box_buffer.len() as u64);
                    }
                    let header = BoxHeader::parse(&self.box_buffer)?;
                    let min_len = header.header_len;
                    let ty = header.kind;
                    let extra_len = if &ty == b"jxlp" { 4 } else { 0 };
                    if self.box_buffer.len() < min_len + extra_len {
                        return Err(at!(Error::OutOfBounds(
                            min_len + extra_len - self.box_buffer.len(),
                        )));
                    }
                    // ISOBMFF: a box size of 0 means "extends to the end of the
                    // file" -- for any box type, as libjxl handles it (decode.cc);
                    // every consumer below treats u64::MAX as "until EOF". A box
                    // whose size equals its header size is a legal empty box
                    // (libjxl only rejects `box_size < header_size`); the fork used
                    // to reject both with InvalidBox. (jxl-rs #828)
                    let content_len = header.payload_len(extra_len)?.unwrap_or(u64::MAX);
                    // ISO/IEC 18181-2: `ftyp` is the second box, exactly once
                    // (libjxl: "the second box must be the ftyp box").
                    if self.ooo_jxlp.ftyp_seen == (&ty == b"ftyp") {
                        return Err(at!(Error::InvalidBox));
                    }
                    // An unbounded non-codestream box consumes the rest of the
                    // file, so no first codestream box can follow it. Trailing
                    // unbounded metadata after the codestream remains legal.
                    if content_len == u64::MAX
                        && matches!(self.box_type, CodestreamBoxType::None)
                        && &ty != b"jxlc"
                        && &ty != b"jxlp"
                    {
                        return Err(at!(Error::InvalidBox));
                    }
                    match &ty {
                        b"ftyp" => {
                            // payload: major brand 'jxl ' + minor version, then
                            // compatible brands (skipped).
                            if content_len == u64::MAX || content_len < 8 {
                                return Err(at!(Error::InvalidBox));
                            }
                            self.state = ParseState::FtypHead {
                                head: [0; 8],
                                got: 0,
                                skip_rest: content_len - 8,
                            };
                        }
                        b"jxlc" => {
                            if matches!(
                                self.box_type,
                                CodestreamBoxType::Jxlp(..) | CodestreamBoxType::LastJxlp
                            ) {
                                return Err(at!(Error::InvalidBox));
                            }
                            self.box_type = CodestreamBoxType::Jxlc;
                            self.state = ParseState::CodestreamBox(content_len);
                        }
                        b"jxlp" => {
                            let index = u32::from_be_bytes(
                                self.box_buffer[min_len..min_len + 4].try_into().unwrap(),
                            );
                            let wanted_idx = match self.box_type {
                                CodestreamBoxType::Jxlc | CodestreamBoxType::LastJxlp => {
                                    return Err(at!(Error::InvalidBox));
                                }
                                CodestreamBoxType::None => 0,
                                CodestreamBoxType::Jxlp(i) => i + 1,
                            };
                            let last = index & 0x80000000 != 0;
                            let idx = index & 0x7fffffff;
                            if idx < wanted_idx {
                                return Err(at!(Error::InvalidBox));
                            }
                            if idx > wanted_idx {
                                // Out of order: only with ftyp minor version 1, each
                                // index once, a bounded number of boxes, and never
                                // an unbounded (size 0) box.
                                if self.ooo_jxlp.file_format_version < 1
                                    || self.ooo_jxlp.buffered.contains_key(&idx)
                                    || self.ooo_jxlp.buffered.len() >= OooJxlp::MAX_BUFFERED_BOXES
                                    || content_len == u64::MAX
                                {
                                    return Err(at!(Error::InvalidBox));
                                }
                                self.ooo_jxlp.pending.clear();
                                self.reordered_jxlp = true;
                                self.state = ParseState::BufferingOooJxlp {
                                    remaining: content_len,
                                    idx,
                                    last,
                                };
                                self.box_buffer.consume(min_len + extra_len);
                                continue;
                            }
                            self.box_type = if last {
                                CodestreamBoxType::LastJxlp
                            } else {
                                CodestreamBoxType::Jxlp(idx)
                            };
                            self.state = ParseState::CodestreamBox(content_len);
                        }
                        #[cfg(feature = "jpeg")]
                        b"jbrd" => {
                            self.state = ParseState::JbrdBox(content_len);
                        }
                        b"jhgm" => {
                            let offset =
                                self.total_file_read + input.count - self.box_buffer.len() as u64;
                            if self
                                .gain_map_box_offset
                                .is_some_and(|previous| previous != offset)
                            {
                                return Err(at!(Error::InvalidBox));
                            }
                            // The same box may be replayed after a seek. Taking
                            // its payload does not permit a second box.
                            self.gain_map_box_offset = Some(offset);
                            if content_len == u64::MAX {
                                return Err(at!(Error::InvalidBox));
                            }
                            // Reasonable size limit for a gain map bundle (256 MB).
                            // Gain maps contain a full JXL codestream so they can be large.
                            if content_len > 256 * 1024 * 1024 {
                                self.state = ParseState::SkippableBox(content_len);
                            } else {
                                // Use fallible alloc — capacity reserves up to
                                // 256 MB and a global allocator that can't
                                // satisfy the request must surface as a graceful
                                // error, never an `abort()` on the parser thread.
                                self.state = ParseState::BufferingGainMap(content_len, Vec::new());
                            }
                        }
                        b"jxli" => {
                            if content_len == u64::MAX {
                                return Err(at!(Error::InvalidBox));
                            }
                            // Reasonable size limit for a frame index box (16 MB).
                            if content_len > 16 * 1024 * 1024 {
                                self.state = ParseState::SkippableBox(content_len);
                            } else {
                                self.state =
                                    ParseState::BufferingFrameIndex(content_len, Vec::new());
                            }
                        }
                        b"Exif" => {
                            // A size-0 box runs to end of file; buffer it that way
                            // instead of rejecting it (ISOBMFF, and libjxl accepts it).
                            if content_len == u64::MAX {
                                self.state = ParseState::BufferingExif(u64::MAX, Vec::new());
                                self.box_buffer.consume(min_len + extra_len);
                                continue;
                            }
                            // Reasonable size limit for EXIF data (16 MB).
                            if content_len > 16 * 1024 * 1024 {
                                self.state = ParseState::SkippableBox(content_len);
                            } else {
                                self.state = ParseState::BufferingExif(content_len, Vec::new());
                            }
                        }
                        b"xml " => {
                            // A size-0 box runs to end of file; buffer it that way
                            // instead of rejecting it (ISOBMFF, and libjxl accepts it).
                            if content_len == u64::MAX {
                                self.state = ParseState::BufferingXmp(u64::MAX, Vec::new());
                                self.box_buffer.consume(min_len + extra_len);
                                continue;
                            }
                            // Reasonable size limit for XMP data (16 MB).
                            if content_len > 16 * 1024 * 1024 {
                                self.state = ParseState::SkippableBox(content_len);
                            } else {
                                self.state = ParseState::BufferingXmp(content_len, Vec::new());
                            }
                        }
                        b"hCdR" => {
                            if self.hcdr.is_some() {
                                self.state = ParseState::SkippableBox(content_len);
                            } else if content_len == u64::MAX {
                                self.state = ParseState::BufferingHcdr(u64::MAX, Vec::new());
                                self.box_buffer.consume(min_len + extra_len);
                                continue;
                            } else if !usize::try_from(content_len).is_ok_and(is_valid_hcdr_len) {
                                self.state = ParseState::SkippableBox(content_len);
                            } else {
                                self.state = ParseState::BufferingHcdr(content_len, Vec::new());
                            }
                        }
                        // Brotli-compressed metadata box. The encoder wraps EXIF
                        // / XMP in `brob` when brotli shrinks them; decompress
                        // and route by inner box type. Needs brotli (`brob` feat).
                        #[cfg(feature = "brob")]
                        b"brob" => {
                            // A size-0 box runs to end of file; buffer it that way
                            // instead of skipping it.
                            if content_len == u64::MAX {
                                self.state = ParseState::BufferingBrob(u64::MAX, Vec::new());
                                self.box_buffer.consume(min_len + extra_len);
                                continue;
                            }
                            if content_len > 16 * 1024 * 1024 {
                                self.state = ParseState::SkippableBox(content_len);
                            } else {
                                self.state = ParseState::BufferingBrob(content_len, Vec::new());
                            }
                        }
                        _ => {
                            self.state = ParseState::SkippableBox(content_len);
                        }
                    }
                    self.box_buffer.consume(min_len + extra_len);
                }
            }
        }
    }

    fn set_exif(&mut self, data: Vec<u8>) {
        self.exif = Some(data);
        #[cfg(feature = "inventory")]
        {
            self.audit.exif = self.audit.active;
        }
    }

    fn set_xmp(&mut self, data: Vec<u8>) {
        self.xmp = Some(data);
        #[cfg(feature = "inventory")]
        {
            self.audit.xmp = self.audit.active;
        }
    }

    /// Repositions the parser at a previously recorded frame start so the
    /// caller can feed raw file bytes from `file_offset`.
    ///
    /// The parser is put in `CodestreamBox(remaining)` with the recorded
    /// `box_type` (so `jxlp` index checks continue from the right box),
    /// buffered bytes are dropped, and `total_file_read` is rewound to
    /// `file_offset` so it keeps counting file positions. The codestream
    /// position counter restarts at 0 in a fresh box record. Parsed metadata
    /// boxes (`jxli`, `jhgm`, `Exif`, `xml `, `jbrd`) are kept.
    pub(super) fn reset_for_codestream_seek(
        &mut self,
        file_offset: u64,
        remaining: u64,
        box_type: CodestreamBoxType,
    ) {
        self.box_buffer = SmallBuffer::new(128);
        self.total_file_read = file_offset;
        self.state = ParseState::CodestreamBox(remaining);
        self.box_type = box_type;
        self.ooo_jxlp.pending = Vec::new();
        self.ooo_jxlp.buffered.clear();
        self.codestream_consumed = 0;
        self.codestream_boxes.clear();
        self.codestream_boxes.push_back(CodestreamBoxRecord {
            cs_start: 0,
            file_start: file_offset,
            len: remaining,
            box_type,
        });
    }

    pub(super) fn consume_codestream(&mut self, amount: u64) -> Result<()> {
        self.codestream_consumed += amount;
        if let ParseState::CodestreamBox(cb) = &mut self.state {
            if *cb != u64::MAX {
                *cb = cb.checked_sub(amount).unwrap();
                if *cb == 0 {
                    self.state = ParseState::BoxNeeded;
                    self.try_inject_next_buffered_jxlp()?;
                }
            }
        } else if amount != 0 {
            unreachable!()
        }
        Ok(())
    }
}

/// Pull up to `max_bytes` from `box_buffer` (if non-empty) or `input` into
/// `buf` using a bounded, lazily-initialized `read_scratch` buffer and fallible
/// amortized `Vec::try_reserve` growth.
///
/// Using a reused initialized scratch slice (capped at 64 KiB) avoids both
/// allocating untrusted declared box lengths up front and repeatedly zeroing a
/// slice proportional to already-buffered payload length on short reads.
/// Returns the number of bytes appended (`0` only when `box_buffer` is empty
/// and `input.read` returns `0`).
fn read_box_bytes(
    box_buffer: &mut SmallBuffer,
    read_scratch: &mut Vec<u8>,
    input: &mut dyn JxlBitstreamInput,
    max_bytes: usize,
    buf: &mut Vec<u8>,
) -> Result<usize> {
    const INITIAL_SCRATCH: usize = 8 * 1024;
    const READ_SCRATCH_CAP: usize = 64 * 1024;

    if !box_buffer.is_empty() {
        let take = max_bytes.min(box_buffer.len());
        buf.try_reserve(take).map_err(|e| at!(Error::from(e)))?;
        buf.extend_from_slice(&box_buffer[..take]);
        box_buffer.consume(take);
        return Ok(take);
    }

    if read_scratch.is_empty() {
        let init = max_bytes.min(INITIAL_SCRATCH);
        read_scratch
            .try_reserve_exact(init)
            .map_err(|e| at!(Error::from(e)))?;
        read_scratch.resize(init, 0);
    }
    let step = max_bytes.min(read_scratch.len());
    // Reserve the bounded read window in `buf` before consuming from `input`
    // so an allocation failure can never occur after bytes have been read.
    buf.try_reserve(step).map_err(|e| at!(Error::from(e)))?;
    let read = input.read(&mut [&mut read_scratch[..step]])?;
    if read > 0 {
        buf.extend_from_slice(&read_scratch[..read]);
        // Best-effort growth of the reused scratch up to READ_SCRATCH_CAP after
        // an actual full read; never fail after consuming bytes.
        if read == read_scratch.len() && read < max_bytes && read_scratch.len() < READ_SCRATCH_CAP {
            let next = (read_scratch.len() * 2).clamp(INITIAL_SCRATCH, READ_SCRATCH_CAP);
            let grow = next - read_scratch.len();
            if read_scratch.try_reserve(grow).is_ok() {
                read_scratch.resize(next, 0);
            }
        }
    }
    Ok(read)
}

/// Pull one chunk of a sized box payload into `buf`, updating `*remaining` in
/// place with fallible growth. Returns `Ok(true)` once `*remaining == 0`.
fn read_sized_box_chunk(
    box_buffer: &mut SmallBuffer,
    read_scratch: &mut Vec<u8>,
    input: &mut dyn JxlBitstreamInput,
    remaining: &mut u64,
    buf: &mut Vec<u8>,
) -> Result<bool> {
    if *remaining == 0 {
        return Ok(true);
    }
    let num = (*remaining).min(usize::MAX as u64) as usize;
    let read = read_box_bytes(box_buffer, read_scratch, input, num, buf)?;
    if read == 0 {
        return Err(at!(Error::OutOfBounds(num)));
    }
    *remaining -= read as u64;
    Ok(*remaining == 0)
}

/// Strip the 4-byte big-endian TIFF header offset prefix from an `Exif` box
/// payload in place. Returns `false` if the payload is shorter than 4 bytes.
fn strip_exif_offset(buf: &mut Vec<u8>) -> bool {
    if buf.len() < 4 {
        return false;
    }
    let new_len = buf.len() - 4;
    buf.copy_within(4.., 0);
    buf.truncate(new_len);
    true
}

/// Same 16 MB ceiling used by raw and compressed metadata boxes (`Exif`, `xml `, `brob`).
const MAX_METADATA_BOX: usize = 16 * 1024 * 1024;
/// Bounded ceiling for `hCdR` HDR content-description boxes (ST 2086 / CTA-861
/// payloads are strictly 4, 24, or 28 bytes).
const MAX_HCDR_BOX: usize = 28;

/// Returns `true` if `len` matches a recognized ST 2086 / CTA-861 `hCdR`
/// payload length (`4` = CLL only, `24` = mastering only, `28` = both).
#[inline]
const fn is_valid_hcdr_len(len: usize) -> bool {
    matches!(len, 4 | 24 | 28)
}

enum MetadataFill {
    More,
    Complete,
    /// An unsized (`size == 0`) metadata box reached its cap. Keep the captured
    /// prefix (or drop it for fixed-size boxes) and skip the rest of the
    /// unsized box to EOF rather than parsing remaining payload bytes as box
    /// headers.
    CapReached,
}

impl MetadataFill {
    fn next_state(self) -> ParseState {
        match self {
            MetadataFill::More => unreachable!("next_state only called after completion"),
            MetadataFill::Complete => ParseState::BoxNeeded,
            MetadataFill::CapReached => ParseState::SkippableBox(u64::MAX),
        }
    }
}

/// Pull one chunk of a sized or unsized metadata box into `buf`, updating
/// `*remaining` in place.
///
/// `remaining == u64::MAX` means the box declared size 0, i.e. "extends to the
/// end of the file" (ISOBMFF; libjxl accepts this for any box type). Such a box
/// has no length to count down, so it is read in bounded chunks and ends only
/// on a zero-byte read at `input.is_eof()`.
fn fill_metadata_box(
    box_buffer: &mut SmallBuffer,
    read_scratch: &mut Vec<u8>,
    input: &mut dyn JxlBitstreamInput,
    remaining: &mut u64,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<MetadataFill> {
    const EOF_CHUNK: usize = 64 * 1024;

    let to_eof = *remaining == u64::MAX;
    if !to_eof && *remaining == 0 {
        return Ok(MetadataFill::Complete);
    }
    let num = if to_eof {
        EOF_CHUNK.min(max_bytes.saturating_sub(buf.len()))
    } else {
        (*remaining).min(usize::MAX as u64) as usize
    };
    if to_eof && num == 0 {
        return Ok(MetadataFill::CapReached);
    }

    let read = read_box_bytes(box_buffer, read_scratch, input, num, buf)?;
    if read == 0 {
        if to_eof && input.is_eof() {
            *remaining = 0;
            return Ok(MetadataFill::Complete);
        }
        return Err(at!(Error::OutOfBounds(num)));
    }
    if !to_eof {
        *remaining -= read as u64;
        if *remaining == 0 {
            return Ok(MetadataFill::Complete);
        }
    }
    Ok(MetadataFill::More)
}

/// Brotli-decompress a `brob` box payload (the bytes after the 4-byte inner box
/// type). Returns `Ok(None)` on malformed input or allocation failure, or
/// `Err(...)` if cooperative cancellation trips mid-decompression. Only built
/// with the `brob` feature (also implied by `jpeg`), which provides `brotli`;
/// without it `brob` boxes are skipped.
#[cfg(feature = "brob")]
fn brotli_decompress_box(compressed: &[u8], stop: &dyn enough::Stop) -> Result<Option<Vec<u8>>> {
    use std::io::Read;
    let mut dec = brotli::Decompressor::new(compressed, 4096);
    let mut scratch = [0u8; 8 * 1024];
    let mut out = Vec::new();
    loop {
        crate::error::check_stop(stop)?;
        match dec.read(&mut scratch) {
            Ok(0) => return Ok(Some(out)),
            Ok(n) => {
                if out.try_reserve(n).is_err() {
                    return Ok(None);
                }
                out.extend_from_slice(&scratch[..n]);
            }
            Err(_) => return Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::BoxParser;

    #[test]
    fn gain_map_replay_uses_box_position_after_payload_is_taken() {
        let payload = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/testdata/gain-map/structured.jhgm"
        ))
        .unwrap();
        let mut boxed = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        boxed.extend(b"jhgm");
        boxed.extend(payload);
        let mut parser = BoxParser::new();
        parser.state = super::ParseState::BoxNeeded;
        parser.ooo_jxlp.ftyp_seen = true;
        parser.box_type = super::CodestreamBoxType::Jxlc;
        parser.total_file_read = 42;
        assert_eq!(
            parser
                .get_more_codestream(&mut boxed.as_slice(), &enough::Unstoppable)
                .unwrap(),
            0
        );
        assert_eq!(parser.gain_map_box_offset, Some(42));
        assert!(parser.gain_map.take().is_some());
        // Seeking back can revisit the same box without inventing a duplicate.
        parser.reset_for_codestream_seek(42, 0, super::CodestreamBoxType::Jxlc);
        parser.consume_codestream(0).unwrap();
        assert_eq!(
            parser
                .get_more_codestream(&mut boxed.as_slice(), &enough::Unstoppable)
                .unwrap(),
            0
        );
        parser.reset_for_codestream_seek(43, 0, super::CodestreamBoxType::Jxlc);
        parser.consume_codestream(0).unwrap();
        assert!(matches!(
            parser
                .get_more_codestream(&mut boxed.as_slice(), &enough::Unstoppable)
                .unwrap_err()
                .error(),
            crate::error::Error::InvalidBox
        ));
    }

    /// Ported from upstream jxl-rs `zero_length_skippable_box_does_not_hang`.
    ///
    /// The fixture is a container with a zero-payload `junk` box followed by
    /// bytes that parse as a box declaring `0xffffffff`. There is no `jxlc` or
    /// `jxlp` in it at all, so nothing decodes — the point is that draining the
    /// parser terminates and consumes the input rather than wedging on the
    /// zero-length box.
    ///
    /// Upstream drives `CodestreamInput::read` until it returns 0; this fork
    /// has no such type, so the equivalent is to pump `get_more_codestream`
    /// until it stops yielding bytes.
    #[test]
    fn zero_length_skippable_box_does_not_hang() {
        let data = include_bytes!("../../../tests/testdata/zero_length_skippable_box.jxl");
        let mut parser = BoxParser::new();
        let mut input = data.as_slice();

        // Bounded so a wedged parser fails here instead of hanging the suite.
        // Each round must consume input or hand out codestream; 4096 rounds is
        // far more than the handful this 168-byte file needs.
        let mut rounds = 0;
        loop {
            rounds += 1;
            assert!(
                rounds < 4096,
                "parser made no progress for {rounds} rounds on a 168-byte file"
            );
            let before_input = input.len();
            let before_read = parser.total_file_read;
            let got = match parser.get_more_codestream(&mut input, &enough::Unstoppable) {
                Ok(n) => n,
                // Clean end of input, or an incomplete trailing box.
                Err(e) if matches!(e.error(), crate::error::Error::OutOfBounds(_)) => break,
                Err(e) => panic!("unexpected error: {e:?}"),
            };
            let consumed = parser.box_buffer.len();
            parser.box_buffer.consume(consumed);
            if got == 0 && input.len() == before_input && parser.total_file_read == before_read {
                break;
            }
        }

        assert!(
            input.is_empty(),
            "{} input bytes left unconsumed",
            input.len()
        );
    }

    /// A box's declared size is untrusted: a few hundred bytes claiming a
    /// 200 MB gain map must not allocate 200 MB. The buffer grows with the
    /// data actually delivered.
    #[test]
    fn truncated_large_metadata_box_does_not_allocate_declared_size() {
        let mut data = Vec::new();
        data.extend_from_slice(&[0, 0, 0, 12, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A]);
        data.extend_from_slice(&[0, 0, 0, 20]);
        data.extend_from_slice(b"ftypjxl \0\0\0\0jxl ");
        let declared: u32 = 200 << 20;
        data.extend_from_slice(&(declared + 8).to_be_bytes());
        data.extend_from_slice(b"jhgm");
        data.extend_from_slice(&[0x55; 100]);

        let mut parser = BoxParser::new();
        let mut input = data.as_slice();
        for _ in 0..16 {
            match parser.get_more_codestream(&mut input, &enough::Unstoppable) {
                Err(e) if matches!(e.error(), crate::error::Error::OutOfBounds(_)) => break,
                other => {
                    other.unwrap();
                }
            }
        }
        match &parser.state {
            super::ParseState::BufferingGainMap(remaining, buf) => {
                assert_eq!(*remaining, declared as u64 - 100);
                assert_eq!(buf.len(), 100);
                assert!(
                    buf.capacity() <= 1 << 20,
                    "capacity {} for 100 buffered bytes",
                    buf.capacity()
                );
            }
            _ => panic!("expected to be buffering the gain map box"),
        }
    }
    #[cfg(feature = "std")]
    #[test]
    fn trailing_box_io_errors_remain_errors() {
        struct FailingInput;
        impl crate::api::JxlBitstreamInput for FailingInput {
            fn available_bytes(&mut self) -> crate::error::Result<usize> {
                Ok(0)
            }
            fn read(&mut self, _: &mut [&mut [u8]]) -> crate::error::Result<usize> {
                Err(whereat::at!(crate::error::Error::from(
                    std::io::Error::other("injected trailing-box read error")
                )))
            }
            fn skip(&mut self, _: usize) -> crate::error::Result<usize> {
                Err(whereat::at!(crate::error::Error::from(
                    std::io::Error::other("injected trailing-box skip error")
                )))
            }
        }
        for kind in [
            super::CodestreamBoxType::None,
            super::CodestreamBoxType::Jxlc,
            super::CodestreamBoxType::LastJxlp,
        ] {
            let mut parser = BoxParser::new();
            parser.box_type = kind;
            parser.state = super::ParseState::BoxNeeded;
            parser.ooo_jxlp.ftyp_seen = true;
            let error = parser
                .get_more_codestream(&mut FailingInput, &enough::Unstoppable)
                .expect_err("I/O errors must not become successful EOF");
            assert!(
                matches!(error.error(), crate::error::Error::IOError(_)),
                "{error:?}"
            );
        }
    }

    #[test]
    fn chunked_metadata_buffering_reuses_buffer_without_per_chunk_clones() {
        let exif_body: Vec<u8> = (0..(128 * 1024)).map(|i| (i % 251) as u8).collect();
        let xmp_body: Vec<u8> = (0..(128 * 1024)).map(|i| ((i * 3) % 251) as u8).collect();
        let mut data = Vec::new();
        // Sized Exif box (4-byte TIFF offset + payload)
        data.extend_from_slice(&((8 + 4 + exif_body.len()) as u32).to_be_bytes());
        data.extend_from_slice(b"Exif");
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&exif_body);
        // Sized XMP box
        data.extend_from_slice(&((8 + xmp_body.len()) as u32).to_be_bytes());
        data.extend_from_slice(b"xml ");
        data.extend_from_slice(&xmp_body);

        let mut parser = BoxParser::new();
        parser.state = super::ParseState::BoxNeeded;
        parser.ooo_jxlp.ftyp_seen = true;
        parser.box_type = super::CodestreamBoxType::Jxlc;

        let mut last_exif_ptr: Option<*const u8> = None;
        let mut exif_ptr_changes = 0usize;
        let mut last_xmp_ptr: Option<*const u8> = None;
        let mut xmp_ptr_changes = 0usize;

        for chunk in data.chunks(256) {
            let mut slice = chunk;
            match parser.get_more_codestream(&mut slice, &enough::Unstoppable) {
                Ok(0) => break,
                Ok(other) => panic!("unexpected codestream bytes {other}"),
                Err(e) if matches!(e.error(), crate::error::Error::OutOfBounds(_)) => {}
                Err(e) => panic!("unexpected error: {e:?}"),
            }
            assert!(slice.is_empty(), "chunk was not fully consumed");
            match &parser.state {
                super::ParseState::BufferingExif(_, buf) if !buf.is_empty() => {
                    let ptr = buf.as_ptr();
                    if last_exif_ptr != Some(ptr) {
                        exif_ptr_changes += 1;
                        last_exif_ptr = Some(ptr);
                    }
                }
                super::ParseState::BufferingXmp(_, buf) if !buf.is_empty() => {
                    let ptr = buf.as_ptr();
                    if last_xmp_ptr != Some(ptr) {
                        xmp_ptr_changes += 1;
                        last_xmp_ptr = Some(ptr);
                    }
                }
                _ => {}
            }
        }

        // Amortized geometric growth from 256 B -> 128 KiB needs O(log N) allocations
        // across ~512 chunks; cloning on each iteration would change pointers hundreds of times.
        assert!(
            exif_ptr_changes <= 16,
            "Exif buffer reallocated/cloned {exif_ptr_changes} times across 512 chunks"
        );
        assert!(
            xmp_ptr_changes <= 16,
            "XMP buffer reallocated/cloned {xmp_ptr_changes} times across 512 chunks"
        );
        assert!(
            parser.read_scratch.len() <= 8 * 1024,
            "read scratch grew past initial 8 KiB cap on 256-byte reads: {}",
            parser.read_scratch.len()
        );
        assert_eq!(parser.exif.as_deref(), Some(exif_body.as_slice()));
        assert_eq!(parser.xmp.as_deref(), Some(xmp_body.as_slice()));
    }

    #[test]
    fn chunked_gain_map_preserves_payload_and_buffer_reuse() {
        let payload = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/testdata/gain-map/structured.jhgm"
        ))
        .unwrap();
        let mut boxed = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        boxed.extend_from_slice(b"jhgm");
        boxed.extend_from_slice(&payload);

        let mut contiguous = BoxParser::new();
        contiguous.state = super::ParseState::BoxNeeded;
        contiguous.ooo_jxlp.ftyp_seen = true;
        contiguous.box_type = super::CodestreamBoxType::Jxlc;
        assert_eq!(
            contiguous
                .get_more_codestream(&mut boxed.as_slice(), &enough::Unstoppable)
                .unwrap(),
            0
        );

        let mut chunked = BoxParser::new();
        chunked.state = super::ParseState::BoxNeeded;
        chunked.ooo_jxlp.ftyp_seen = true;
        chunked.box_type = super::CodestreamBoxType::Jxlc;
        let mut last_ptr: Option<*const u8> = None;
        let mut ptr_changes = 0usize;
        for chunk in boxed.chunks(37) {
            let mut slice = chunk;
            match chunked.get_more_codestream(&mut slice, &enough::Unstoppable) {
                Ok(0) => break,
                Ok(other) => panic!("unexpected codestream bytes {other}"),
                Err(e) if matches!(e.error(), crate::error::Error::OutOfBounds(_)) => {}
                Err(e) => panic!("unexpected error: {e:?}"),
            }
            if let super::ParseState::BufferingGainMap(_, buf) = &chunked.state
                && !buf.is_empty()
            {
                let ptr = buf.as_ptr();
                if last_ptr != Some(ptr) {
                    ptr_changes += 1;
                    last_ptr = Some(ptr);
                }
            }
        }
        assert!(ptr_changes <= 12, "unexpected buffer churn: {ptr_changes}");
        assert!(chunked.read_scratch.len() <= 8 * 1024);
        assert_eq!(chunked.gain_map, contiguous.gain_map);
    }

    #[cfg(feature = "jpeg")]
    #[test]
    fn chunked_jbrd_preserves_append_semantics() {
        let mut data = Vec::new();
        let part1 = b"first-jbrd-fragment";
        let part2 = b"-second-jbrd-fragment";
        for part in [part1.as_slice(), part2.as_slice()] {
            data.extend_from_slice(&((8 + part.len()) as u32).to_be_bytes());
            data.extend_from_slice(b"jbrd");
            data.extend_from_slice(part);
        }
        let mut parser = BoxParser::new();
        parser.state = super::ParseState::BoxNeeded;
        parser.ooo_jxlp.ftyp_seen = true;
        parser.box_type = super::CodestreamBoxType::Jxlc;
        for chunk in data.chunks(13) {
            let mut slice = chunk;
            match parser.get_more_codestream(&mut slice, &enough::Unstoppable) {
                Ok(0) => break,
                Ok(other) => panic!("unexpected codestream bytes {other}"),
                Err(e) if matches!(e.error(), crate::error::Error::OutOfBounds(_)) => {}
                Err(e) => panic!("unexpected error: {e:?}"),
            }
        }
        let mut expected = Vec::new();
        expected.extend_from_slice(part1);
        expected.extend_from_slice(part2);
        assert_eq!(parser.take_jbrd_data(), Some(expected));
    }

    #[test]
    fn capped_unsized_metadata_box_skips_remainder_without_invalid_box() {
        // When an unsized (`size == 0`) metadata box reaches MAX_METADATA_BOX,
        // remaining bytes belong to the same unsized box and must be skipped
        // to EOF rather than parsed as new box headers.
        let mut parser = BoxParser::new();
        parser.ooo_jxlp.ftyp_seen = true;
        parser.box_type = super::CodestreamBoxType::Jxlc;
        parser.state =
            super::ParseState::BufferingXmp(u64::MAX, vec![b'x'; super::MAX_METADATA_BOX]);
        // Trailing bytes that would fail as a box header (`box_len = 1 < 8` -> InvalidBox)
        // if the parser mistakenly returned to `BoxNeeded`.
        let remainder = [0u8, 0, 0, 1, b'f', b't', b'y', b'p', 0, 0, 0, 0];
        let mut slice = remainder.as_slice();
        assert_eq!(
            parser
                .get_more_codestream(&mut slice, &enough::Unstoppable)
                .unwrap(),
            0
        );
        assert!(slice.is_empty());
        assert_eq!(
            parser.xmp.as_ref().map(Vec::len),
            Some(super::MAX_METADATA_BOX)
        );
        assert!(matches!(parser.state, super::ParseState::Exhausted));
    }
}
