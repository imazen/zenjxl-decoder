// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::error::{Error, Result};
use whereat::at;

pub(crate) struct BoxHeader {
    pub kind: [u8; 4],
    pub header_len: usize,
    pub size: Option<u64>,
}

impl BoxHeader {
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self> {
        let header_len = if bytes.starts_with(&[0, 0, 0, 1]) {
            16
        } else {
            8
        };
        if bytes.len() < header_len {
            return Err(at!(Error::OutOfBounds(header_len - bytes.len())));
        }
        let size = if header_len == 16 {
            u64::from_be_bytes(bytes[8..16].try_into().unwrap())
        } else {
            u32::from_be_bytes(bytes[..4].try_into().unwrap()) as u64
        };
        Ok(Self {
            kind: bytes[4..8].try_into().unwrap(),
            header_len,
            size: (size != 0).then_some(size),
        })
    }

    pub(crate) fn payload_len(&self, prefix_len: usize) -> Result<Option<u64>> {
        self.size
            .map(|size| {
                size.checked_sub((self.header_len + prefix_len) as u64)
                    .ok_or_else(|| at!(Error::InvalidBox))
            })
            .transpose()
    }
}
