// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::{
    error::Result,
    util::{MemoryGuard, MemoryTracker},
};

/// A charge for caller-owned output storage against one decoder's memory budget.
///
/// Keep this guard alive until the storage is released or handed to the caller.
/// Seeking and rewinding the same decoder retain the charge.
#[derive(Debug)]
#[must_use = "dropping the reservation releases its memory budget"]
pub struct JxlOutputReservation {
    _guard: MemoryGuard,
}

impl JxlOutputReservation {
    pub(crate) fn new(tracker: MemoryTracker, bytes: u64) -> Result<Self> {
        tracker.try_allocate(bytes)?;
        Ok(Self {
            _guard: MemoryGuard::new(tracker, bytes),
        })
    }
}

/// A geometry-based estimate for decoding one image to one packed output frame.
///
/// The model assumes one core and does not account for source-specific costs
/// such as ICC transforms, extra channels or animation references. Actual
/// resource admission uses the decoder's configured limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JxlDecodeEstimate {
    output_bytes: u64,
    peak_memory_bytes: u64,
    single_core_ms: u64,
}

impl JxlDecodeEstimate {
    /// Estimate cost from output dimensions and bytes per packed pixel.
    /// Returns `None` if the calculation overflows.
    #[must_use]
    pub fn for_image(width: u32, height: u32, bytes_per_pixel: u8) -> Option<Self> {
        let pixels = u64::from(width) * u64::from(height);
        let output_bytes = pixels.checked_mul(u64::from(bytes_per_pixel))?;
        let peak_memory_bytes = pixels
            .checked_mul(24)?
            .checked_add(output_bytes)?
            .checked_add(16 << 20)?;
        Some(Self {
            output_bytes,
            peak_memory_bytes,
            single_core_ms: pixels.div_ceil(60_000),
        })
    }

    /// Exact tightly packed output size, excluding row padding.
    pub fn output_bytes(self) -> u64 {
        self.output_bytes
    }

    /// Modeled peak memory including the packed output frame.
    pub fn peak_memory_bytes(self) -> u64 {
        self.peak_memory_bytes
    }

    /// Modeled single-core wall time, in milliseconds.
    pub fn single_core_ms(self) -> u64 {
        self.single_core_ms
    }
}
