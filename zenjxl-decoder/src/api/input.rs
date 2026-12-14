// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#[cfg(feature = "std")]
use std::io::{BufReader, IoSliceMut, Read, Seek, SeekFrom};
#[cfg(feature = "std")]
use whereat::at;

#[cfg(feature = "std")]
use crate::error::Error;
use crate::error::Result;

pub trait JxlBitstreamInput {
    /// Returns whether a zero-byte [`read`](Self::read) or [`skip`](Self::skip)
    /// indicates end-of-file rather than a temporarily empty input chunk.
    ///
    /// The default returns `true`, matching complete in-memory slices (`&[u8]`)
    /// and blocking readers (`BufReader<R>`) where `Ok(0)` signals EOF.
    /// Short-read / incremental adapters should override this to return `false`
    /// while more bytes may still arrive and `true` once the final chunk has
    /// been supplied.
    ///
    /// The decoder only consults `is_eof` after a zero-byte read or skip, so
    /// returning `true` for the entire final chunk (matching `&[u8]`) and
    /// returning `true` only once the final chunk is empty are both valid.
    fn is_eof(&self) -> bool {
        true
    }

    /// Returns an estimate bound of the total number of bytes that can be read via `read`.
    /// Returning a too-low estimate here can impede parallelism. Returning a too-high
    /// estimate can increase memory usage.
    fn available_bytes(&mut self) -> Result<usize>;

    /// Fills in `bufs` with more bytes, returning the number of bytes written.
    /// Buffers are filled in order and to completion.
    fn read(&mut self, bufs: &mut [&mut [u8]]) -> Result<usize>;

    /// Skips up to `bytes` bytes of input. The provided implementation just uses `read`, but in
    /// some cases this can be implemented faster.
    /// Returns the number of bytes that were skipped. If this returns 0, it is assumed that no
    /// more input is available.
    fn skip(&mut self, bytes: usize) -> Result<usize> {
        let mut bytes = bytes;
        const BUF_SIZE: usize = 1024;
        let mut skip_buf = [0; BUF_SIZE];
        let mut skipped = 0;
        while bytes > 0 {
            let num = bytes.min(BUF_SIZE);
            // Count what `read` actually returned: a short read (normal for
            // sockets and pipes) used to be counted as a full `num`, so the
            // skip reported more than it consumed and the stream desynced.
            let n = self.read(&mut [&mut skip_buf[..num]])?;
            if n == 0 {
                break;
            }
            bytes -= n;
            skipped += n;
        }
        Ok(skipped)
    }
}

impl JxlBitstreamInput for &[u8] {
    fn available_bytes(&mut self) -> Result<usize> {
        Ok(self.len())
    }

    fn read(&mut self, bufs: &mut [&mut [u8]]) -> Result<usize> {
        let mut total = 0;
        for buf in bufs {
            if self.is_empty() {
                break;
            }
            let n = buf.len().min(self.len());
            buf[..n].copy_from_slice(&self[..n]);
            *self = &self[n..];
            total += n;
        }
        Ok(total)
    }

    fn skip(&mut self, bytes: usize) -> Result<usize> {
        let num = bytes.min(self.len());
        *self = &self[num..];
        Ok(num)
    }
}

#[cfg(feature = "std")]
impl<R: Read + Seek> JxlBitstreamInput for BufReader<R> {
    fn available_bytes(&mut self) -> Result<usize> {
        let pos = self.stream_position().map_err(|e| at!(Error::from(e)))?;
        let end = self
            .seek(SeekFrom::End(0))
            .map_err(|e| at!(Error::from(e)))?;
        self.seek(SeekFrom::Start(pos))
            .map_err(|e| at!(Error::from(e)))?;
        Ok(end.saturating_sub(pos) as usize)
    }

    fn read(&mut self, bufs: &mut [&mut [u8]]) -> Result<usize> {
        let mut io_bufs: alloc::vec::Vec<IoSliceMut<'_>> =
            bufs.iter_mut().map(|b| IoSliceMut::new(b)).collect();
        self.read_vectored(&mut io_bufs)
            .map_err(|e| at!(Error::from(e)))
    }

    fn skip(&mut self, bytes: usize) -> Result<usize> {
        let cur = self.stream_position().map_err(|e| at!(Error::from(e)))?;
        // `bytes as i64` turned very large skips negative -- `usize::MAX`
        // became a one-byte seek *backwards*.
        if let Ok(offset) = i64::try_from(bytes) {
            self.seek(SeekFrom::Current(offset))
                .map(|x| x.saturating_sub(cur) as usize)
                .map_err(|e| at!(Error::from(e)))
        } else {
            // Beyond i64::MAX: skipping that far means "to the end"; a clamped
            // Current(i64::MAX) seek fails with EINVAL on file descriptors.
            // Upstream jxl-rs c1e2e3d.
            self.seek(SeekFrom::End(0))
                .map(|x| x.saturating_sub(cur) as usize)
                .map_err(|e| at!(Error::from(e)))
        }
    }
}

#[cfg(test)]
mod skip_tests {
    use super::JxlBitstreamInput;
    use crate::error::Result;

    /// Returns at most 3 bytes per read, like a socket delivering small
    /// packets.
    struct Trickle<'a>(&'a [u8]);
    impl JxlBitstreamInput for Trickle<'_> {
        fn available_bytes(&mut self) -> Result<usize> {
            Ok(self.0.len())
        }
        fn read(&mut self, bufs: &mut [&mut [u8]]) -> Result<usize> {
            let n = bufs[0].len().min(3).min(self.0.len());
            bufs[0][..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    /// The default `skip` must report and consume exactly what the reader
    /// delivered. It used to count every short read as a full chunk. Upstream
    /// jxl-rs f809996.
    #[test]
    fn default_skip_counts_short_reads() {
        let data: Vec<u8> = (0..100).collect();
        let mut t = Trickle(&data);
        assert_eq!(t.skip(10).unwrap(), 10);
        let mut next = [0u8; 1];
        t.read(&mut [&mut next]).unwrap();
        assert_eq!(next[0], 10, "the byte after a 10-byte skip");

        let short = [1u8, 2, 3, 4, 5];
        assert_eq!(Trickle(&short).skip(1000).unwrap(), 5, "only 5 bytes exist");
    }

    /// `usize::MAX` must seek forwards (to EOF), not one byte backwards.
    #[cfg(feature = "std")]
    #[test]
    fn bufreader_skip_huge_does_not_seek_backwards() {
        use std::io::{BufReader, Cursor, Read, Seek};
        let mut r = BufReader::new(Cursor::new(vec![0u8; 64]));
        let mut b = [0u8; 16];
        r.read_exact(&mut b).unwrap();
        let before = r.stream_position().unwrap();
        let _ = r.skip(usize::MAX);
        assert!(
            r.stream_position().unwrap() >= before,
            "skip must never move backwards"
        );
    }
}
