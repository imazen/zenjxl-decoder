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
/// such as ICC transforms or extra channels. [`Self::peak_memory_bytes_max`]
/// includes an upper bound for up to four retained reference frames (`64 B/px`)
/// used by patches and blending. Actual resource admission uses the decoder's
/// configured limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JxlDecodeEstimate {
    output_bytes: u64,
    peak_memory_bytes: u64,
    peak_memory_bytes_max: u64,
    single_core_ms: u64,
}

impl JxlDecodeEstimate {
    // Patches and blending can retain up to four native reference frames,
    // each holding up to three f32 color planes and one f32 alpha plane.
    const REFERENCE_FRAMES_BYTES_PER_PX: u64 = 4 * 4 * 4;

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
        let frame_floor = pixels.saturating_mul(u64::from(bytes_per_pixel).max(4));
        let reference_frames = pixels.saturating_mul(Self::REFERENCE_FRAMES_BYTES_PER_PX);
        let peak_memory_bytes_max = peak_memory_bytes
            .max(frame_floor)
            .saturating_add(reference_frames);
        Some(Self {
            output_bytes,
            peak_memory_bytes,
            peak_memory_bytes_max,
            single_core_ms: pixels.div_ceil(60_000),
        })
    }

    /// Estimate cost from output dimensions and bytes per packed pixel,
    /// saturating memory estimates at `u64::MAX` on extreme dimensions instead
    /// of returning `None`.
    #[must_use]
    pub fn for_image_saturating(width: u32, height: u32, bytes_per_pixel: u8) -> Self {
        let pixels = u64::from(width).saturating_mul(u64::from(height));
        let output_bytes = pixels.saturating_mul(u64::from(bytes_per_pixel));
        let peak_memory_bytes = pixels
            .saturating_mul(24)
            .saturating_add(output_bytes)
            .saturating_add(16 << 20);
        let frame_floor = pixels.saturating_mul(u64::from(bytes_per_pixel).max(4));
        let reference_frames = pixels.saturating_mul(Self::REFERENCE_FRAMES_BYTES_PER_PX);
        let peak_memory_bytes_max = peak_memory_bytes
            .max(frame_floor)
            .saturating_add(reference_frames);
        Self {
            output_bytes,
            peak_memory_bytes,
            peak_memory_bytes_max,
            single_core_ms: pixels.div_ceil(60_000),
        }
    }

    /// Exact tightly packed output size, excluding row padding.
    pub fn output_bytes(self) -> u64 {
        self.output_bytes
    }

    /// Modeled typical peak memory including the packed output frame.
    pub fn peak_memory_bytes(self) -> u64 {
        self.peak_memory_bytes
    }

    /// Modeled upper-bound peak memory accounting for up to four retained
    /// native `f32` reference frames (`64 B/px`) for patches and blending.
    pub fn peak_memory_bytes_max(self) -> u64 {
        self.peak_memory_bytes_max
    }

    /// Modeled single-core wall time, in milliseconds.
    pub fn single_core_ms(self) -> u64 {
        self.single_core_ms
    }
}
