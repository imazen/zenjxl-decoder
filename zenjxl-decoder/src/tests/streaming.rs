// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Streaming decoder tests
//!
//! Tests for incremental/streaming decoding behavior.
//! These verify that the decoder handles chunked input correctly.
//! DO NOT WEAKEN TOLERANCES or modify tests to pass when implementation is wrong.

use crate::api::{JxlDecoder, JxlDecoderOptions, ProcessingResult, states};
use crate::error::Result;
use whereat::at;

fn test_resources_dir() -> std::path::PathBuf {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.join("resources/test")
}

/// Helper to decode a JXL file with all data at once
fn decode_oneshot(data: &[u8]) -> Result<JxlDecoder<states::WithImageInfo>> {
    let options = JxlDecoderOptions::default();
    let mut decoder = JxlDecoder::<states::Initialized>::new(options);
    let mut input = data;

    loop {
        match decoder.process(&mut input)? {
            ProcessingResult::Complete { result } => return Ok(result),
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                if input.is_empty() {
                    return Err(at!(crate::error::Error::OutOfBounds(0)));
                }
                decoder = fallback;
            }
        }
    }
}

/// Helper to decode with chunked input, returning basic info
fn decode_chunked(data: &[u8], chunk_size: usize) -> Result<JxlDecoder<states::WithImageInfo>> {
    // Includes HDR fixtures requiring Level 10 Modular buffers.
    let options = JxlDecoderOptions::default().with_limits(
        crate::api::JxlDecoderLimits::default()
            .with_max_codestream_level(crate::api::JxlCodestreamLevel::Level10),
    );
    let mut decoder = JxlDecoder::<states::Initialized>::new(options);
    let mut offset = 0;

    loop {
        let end = (offset + chunk_size).min(data.len());
        let mut chunk = &data[offset..end];
        let chunk_len_before = chunk.len();

        match decoder.process(&mut chunk)? {
            ProcessingResult::Complete { result } => return Ok(result),
            ProcessingResult::NeedsMoreInput { fallback, .. } => {
                let consumed = chunk_len_before - chunk.len();
                offset += consumed;

                if offset >= data.len() {
                    return Err(at!(crate::error::Error::OutOfBounds(0)));
                }
                decoder = fallback;
            }
        }
    }
}

/// Tests for progressive decoding
/// Ported from decode_test.cc ProgressionTest, ProgressiveEventTest
#[cfg(test)]
mod progressive_tests {
    use super::*;

    /// Test that progressive images can be decoded
    #[test]
    fn test_progressive_decode_passes() {
        // Use progressive.jxl from conformance images if available
        let path = test_resources_dir().join("conformance_test_images/progressive.jxl");
        if !path.exists() {
            // Fall back to a regular test file
            let path = test_resources_dir().join("basic.jxl");
            let data = std::fs::read(&path).expect("Failed to read test file");

            let decoder = decode_oneshot(&data).expect("Failed to decode");
            let info = decoder.basic_info();

            // basic.jxl should decode successfully
            assert!(info.size.0 > 0);
            assert!(info.size.1 > 0);
            return;
        }

        let data = std::fs::read(&path).expect("Failed to read test file");
        let decoder = decode_oneshot(&data).expect("Failed to decode");
        let info = decoder.basic_info();

        // Progressive images should have valid dimensions
        assert!(info.size.0 > 0, "Width should be positive");
        assert!(info.size.1 > 0, "Height should be positive");

        // Check that we can access basic info
        assert!(info.bit_depth.bits_per_sample() > 0);
    }

    /// Test progressive decode with multiple passes
    #[test]
    fn test_progressive_multiple_passes() {
        let path = test_resources_dir().join("conformance_test_images/progressive.jxl");
        if !path.exists() {
            eprintln!("Skipping test - progressive.jxl not found");
            return;
        }

        let data = std::fs::read(&path).expect("Failed to read test file");

        // Decode with small chunks to exercise progressive path
        let decoder = decode_chunked(&data, 256).expect("Failed to decode");
        let info = decoder.basic_info();

        assert!(info.size.0 > 0);
        assert!(info.size.1 > 0);
    }
}

/// Tests for animation streaming
/// Ported from decode_test.cc AnimationTestStreaming
#[cfg(test)]
mod animation_streaming_tests {
    use super::*;

    /// Test that we can decode animation frame by frame
    #[test]
    fn test_animation_frame_by_frame() {
        let path = test_resources_dir().join("conformance_test_images/animation_spline.jxl");
        if !path.exists() {
            eprintln!("Skipping test - animation_spline.jxl not found");
            return;
        }
        let data = std::fs::read(&path).expect("Failed to read test file");

        let decoder = decode_oneshot(&data).expect("Failed to decode");
        let info = decoder.basic_info();

        // Verify this is an animated image
        assert!(info.animation.is_some(), "Should be animated");

        let animation = info.animation.as_ref().unwrap();

        // Animation should have valid timing info
        assert!(
            animation.tps_numerator > 0,
            "TPS numerator should be positive"
        );
        assert!(
            animation.tps_denominator > 0,
            "TPS denominator should be positive"
        );

        // Check dimensions
        assert!(info.size.0 > 0);
        assert!(info.size.1 > 0);
    }

    /// Test that animation can be decoded with various chunk sizes
    #[test]
    fn test_animation_streaming_chunks() {
        let path =
            test_resources_dir().join("conformance_test_images/animation_newtons_cradle.jxl");
        if !path.exists() {
            eprintln!("Skipping test - animation_newtons_cradle.jxl not found");
            return;
        }
        let data = std::fs::read(&path).expect("Failed to read test file");

        // Test various chunk sizes
        let chunk_sizes = [64, 256, 1024, 4096];

        for &chunk_size in &chunk_sizes {
            let decoder = decode_chunked(&data, chunk_size).unwrap_or_else(|e| {
                panic!("Failed to decode with chunk size {}: {:?}", chunk_size, e)
            });

            let info = decoder.basic_info();
            assert!(
                info.animation.is_some(),
                "Should be animated with chunk size {}",
                chunk_size
            );
        }
    }

    /// Test animation with splines
    #[test]
    fn test_animation_with_splines() {
        let path = test_resources_dir().join("conformance_test_images/animation_spline.jxl");
        if !path.exists() {
            eprintln!("Skipping test - animation_spline.jxl not found");
            return;
        }
        let data = std::fs::read(&path).expect("Failed to read test file");

        let decoder = decode_oneshot(&data).expect("Failed to decode");
        let info = decoder.basic_info();

        // Verify dimensions match expected (320x320 for animation_spline.jxl)
        assert_eq!(info.size.0, 320, "Width should be 320");
        assert_eq!(info.size.1, 320, "Height should be 320");
        assert!(info.animation.is_some(), "Should be animated");
    }
}

/// Tests for flush behavior
/// Ported from decode_test.cc FlushTest, FlushTestImageOutCallback
#[cfg(test)]
mod flush_tests {
    use super::*;

    /// Test that partial decoding doesn't corrupt state
    #[test]
    fn test_flush_partial_image() {
        let path = test_resources_dir().join("basic.jxl");
        let data = std::fs::read(&path).expect("Failed to read test file");

        // Decode with very small chunks to simulate streaming
        let decoder = decode_chunked(&data, 16).expect("Failed to decode");
        let info = decoder.basic_info();

        // Should still get valid basic info
        assert!(info.size.0 > 0);
        assert!(info.size.1 > 0);
    }

    /// Test flush behavior with alpha channel
    #[test]
    fn test_flush_with_alpha() {
        let path = test_resources_dir().join("3x3a_srgb_lossless.jxl");
        let data = std::fs::read(&path).expect("Failed to read test file");

        // Decode with small chunks
        let decoder = decode_chunked(&data, 32).expect("Failed to decode");
        let info = decoder.basic_info();

        // Should have alpha channel
        assert!(
            !info.extra_channels.is_empty(),
            "Should have extra channels for alpha"
        );
    }

    /// Test that we can abort and restart decoding
    #[test]
    fn test_restart_after_partial() {
        let path = test_resources_dir().join("basic.jxl");
        let data = std::fs::read(&path).expect("Failed to read test file");

        // Start decoding with only part of the data
        let partial_data = &data[..data.len() / 2];
        let options = JxlDecoderOptions::default();
        let decoder = JxlDecoder::<states::Initialized>::new(options);
        let mut input = partial_data;

        // Try to process - should need more input
        let result = decoder.process(&mut input);
        match result {
            Ok(ProcessingResult::NeedsMoreInput { .. }) => {
                // Expected - we didn't provide enough data
            }
            Ok(ProcessingResult::Complete { .. }) => {
                // Also valid if file is very small
            }
            Err(_) => {
                // Also acceptable - partial data may be invalid
            }
        }

        // Now decode the full file fresh
        let decoder = decode_oneshot(&data).expect("Failed to decode full file");
        let info = decoder.basic_info();
        assert!(info.size.0 > 0);
    }
}

/// Tests for frame skipping
/// Ported from decode_test.cc SkipFrameTest, SkipFrameWithBlendingTest
#[cfg(test)]
mod frame_skip_tests {
    use super::*;

    /// Test that animation info is available before decoding frames
    #[test]
    fn test_animation_info_available() {
        let path = test_resources_dir().join("conformance_test_images/animation_spline.jxl");
        if !path.exists() {
            eprintln!("Skipping test - animation_spline.jxl not found");
            return;
        }
        let data = std::fs::read(&path).expect("Failed to read test file");

        let decoder = decode_oneshot(&data).expect("Failed to decode");
        let info = decoder.basic_info();

        // Animation info should be available from basic info
        assert!(
            info.animation.is_some(),
            "Animation info should be available"
        );

        let anim = info.animation.as_ref().unwrap();
        // Animation should have reasonable timing
        assert!(anim.tps_numerator > 0);
        assert!(anim.tps_denominator > 0);
    }

    // TODO: Frame skipping API not yet implemented in jxl-rs.
    // These tests would verify:
    // - JxlDecoderSkipFrames functionality
    // - Correct handling of frame dependencies when skipping
    // - Blending requirements when skipping to specific frames
    //
    // The libjxl tests (SkipFrameTest, SkipFrameWithBlendingTest) use
    // JxlDecoderSkipFrames which doesn't exist in jxl-rs yet.

    /// Test blending mode detection
    #[test]
    fn test_blendmodes_file() {
        let path = test_resources_dir().join("conformance_test_images/blendmodes.jxl");
        if !path.exists() {
            eprintln!("Skipping test - blendmodes.jxl not found");
            return;
        }
        let data = std::fs::read(&path).expect("Failed to read test file");

        let decoder = decode_oneshot(&data).expect("Failed to decode");
        let info = decoder.basic_info();

        // blendmodes.jxl should have animation or multiple frames
        assert!(info.size.0 > 0);
        assert!(info.size.1 > 0);
    }
}

/// Tests for input handling edge cases
/// Ported from decode_test.cc InputHandlingTestOneShot, InputHandlingTestStreaming
#[cfg(test)]
mod input_handling_tests {
    use super::*;

    /// Test one-shot decode with all data available
    #[test]
    fn test_one_shot_decode() {
        let path = test_resources_dir().join("basic.jxl");
        let data = std::fs::read(&path).expect("Failed to read test file");

        let decoder = decode_oneshot(&data).expect("Failed to decode");
        let info = decoder.basic_info();

        // Verify decode succeeded
        assert!(info.size.0 > 0, "Width should be positive");
        assert!(info.size.1 > 0, "Height should be positive");
    }

    /// Test byte-by-byte streaming (most extreme case)
    #[test]
    fn test_byte_by_byte_streaming() {
        let path = test_resources_dir().join("basic.jxl");
        let data = std::fs::read(&path).expect("Failed to read test file");

        // Decode one byte at a time
        let decoder = decode_chunked(&data, 1).expect("Failed to decode byte-by-byte");
        let oneshot = decode_oneshot(&data).expect("Failed to decode oneshot");

        // Both should produce the same basic info
        assert_eq!(
            decoder.basic_info().size,
            oneshot.basic_info().size,
            "Dimensions should match between byte-by-byte and oneshot"
        );
    }

    /// Test with various chunk sizes
    #[test]
    fn test_various_chunk_sizes() {
        let path = test_resources_dir().join("basic.jxl");
        let data = std::fs::read(&path).expect("Failed to read test file");

        // Get reference from oneshot decode
        let reference = decode_oneshot(&data).expect("Failed to decode reference");
        let ref_size = reference.basic_info().size;

        // Test various chunk sizes
        let chunk_sizes = [
            1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 64, 128, 256, 512, 1024,
        ];

        for &chunk_size in &chunk_sizes {
            let decoder = decode_chunked(&data, chunk_size)
                .unwrap_or_else(|e| panic!("Failed with chunk size {}: {:?}", chunk_size, e));

            assert_eq!(
                decoder.basic_info().size,
                ref_size,
                "Size mismatch with chunk size {}",
                chunk_size
            );
        }
    }

    /// Test that prime chunk sizes work correctly
    #[test]
    fn test_prime_chunk_sizes() {
        let path = test_resources_dir().join("3x3_srgb_lossless.jxl");
        let data = std::fs::read(&path).expect("Failed to read test file");

        // Prime numbers as chunk sizes to test edge cases
        let primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47];

        for &prime in &primes {
            let decoder = decode_chunked(&data, prime)
                .unwrap_or_else(|e| panic!("Failed with prime chunk size {}: {:?}", prime, e));

            let info = decoder.basic_info();
            assert_eq!(
                info.size.0, 3,
                "Width should be 3 with chunk size {}",
                prime
            );
            assert_eq!(
                info.size.1, 3,
                "Height should be 3 with chunk size {}",
                prime
            );
        }
    }

    /// Test large file with streaming
    #[test]
    fn test_large_file_streaming() {
        // Use cafe.jxl which is larger
        let path = test_resources_dir().join("conformance_test_images/cafe.jxl");
        if !path.exists() {
            eprintln!("Skipping test - cafe.jxl not found");
            return;
        }
        let data = std::fs::read(&path).expect("Failed to read test file");

        // Test with various chunk sizes
        for &chunk_size in &[1024, 4096, 16384] {
            let decoder = decode_chunked(&data, chunk_size)
                .unwrap_or_else(|e| panic!("Failed with chunk size {}: {:?}", chunk_size, e));

            let info = decoder.basic_info();
            // cafe.jxl is 1280x1600
            assert_eq!(info.size.0, 1280, "Width should be 1280");
            assert_eq!(info.size.1, 1600, "Height should be 1600");
        }
    }
}

/// Tests for container format handling
#[cfg(test)]
mod container_tests {
    use super::*;

    /// Test that container format files can be decoded
    #[test]
    fn test_container_format() {
        // Files with _with_container suffix are in container format
        let path = test_resources_dir().join("has_permutation_with_container.jxl");
        if !path.exists() {
            eprintln!("Skipping test - has_permutation_with_container.jxl not found");
            return;
        }
        let data = std::fs::read(&path).expect("Failed to read test file");

        let decoder = decode_oneshot(&data).expect("Failed to decode container format");
        let info = decoder.basic_info();

        assert!(info.size.0 > 0);
        assert!(info.size.1 > 0);
    }

    /// Test container with streaming
    #[test]
    fn test_container_streaming() {
        let path = test_resources_dir().join("has_permutation_with_container.jxl");
        if !path.exists() {
            eprintln!("Skipping test - has_permutation_with_container.jxl not found");
            return;
        }
        let data = std::fs::read(&path).expect("Failed to read test file");

        // Container format should work with streaming
        let decoder =
            decode_chunked(&data, 256).expect("Failed to decode container with streaming");
        let info = decoder.basic_info();

        assert!(info.size.0 > 0);
        assert!(info.size.1 > 0);
    }
}

/// Tests for HDR content
#[cfg(test)]
mod hdr_tests {
    use super::*;

    /// Test HDR PQ file decoding
    #[test]
    fn test_hdr_pq_streaming() {
        let path = test_resources_dir().join("hdr_pq_test.jxl");
        if !path.exists() {
            eprintln!("Skipping test - hdr_pq_test.jxl not found");
            return;
        }
        let data = std::fs::read(&path).expect("Failed to read test file");

        let decoder = decode_chunked(&data, 512).expect("Failed to decode HDR PQ");
        let info = decoder.basic_info();

        assert!(info.size.0 > 0);
        assert!(info.size.1 > 0);
    }

    /// Test HDR HLG file decoding
    #[test]
    fn test_hdr_hlg_streaming() {
        let path = test_resources_dir().join("hdr_hlg_test.jxl");
        if !path.exists() {
            eprintln!("Skipping test - hdr_hlg_test.jxl not found");
            return;
        }
        let data = std::fs::read(&path).expect("Failed to read test file");

        let decoder = decode_chunked(&data, 512).expect("Failed to decode HDR HLG");
        let info = decoder.basic_info();

        assert!(info.size.0 > 0);
        assert!(info.size.1 > 0);
    }
}

/// Tests for explicit EOF (`JxlBitstreamInput::is_eof`) short-read streaming,
/// trailing container metadata resumption, and contiguous/chunked/worker parity.
#[cfg(test)]
mod explicit_eof_streaming_tests {
    #[cfg(feature = "std")]
    use std::io::{BufReader, Cursor};

    use crate::api::{
        ExtraChannel, JxlBitstreamInput, JxlColorType, JxlDataFormat, JxlDecoder, JxlDecoderInner,
        JxlDecoderOptions, JxlOutputBuffer, JxlPixelFormat, ProcessingResult, decode_with, states,
    };
    use crate::container::gain_map::GainMapBundle;
    use crate::error::{Error, Result};

    struct ShortReadInput<'a> {
        unread: &'a [u8],
        at_eof: bool,
        eof_only_when_empty: bool,
    }

    impl JxlBitstreamInput for ShortReadInput<'_> {
        fn is_eof(&self) -> bool {
            if self.eof_only_when_empty {
                self.at_eof && self.unread.is_empty()
            } else {
                self.at_eof
            }
        }

        fn available_bytes(&mut self) -> Result<usize> {
            Ok(self.unread.len())
        }

        fn read(&mut self, bufs: &mut [&mut [u8]]) -> Result<usize> {
            JxlBitstreamInput::read(&mut self.unread, bufs)
        }

        fn skip(&mut self, bytes: usize) -> Result<usize> {
            JxlBitstreamInput::skip(&mut self.unread, bytes)
        }
    }

    struct ChunkFeeder<'a> {
        chunks: Vec<&'a [u8]>,
        idx: usize,
        unread: &'a [u8],
        eof_only_when_empty: bool,
        signal_eof: bool,
    }

    impl<'a> ChunkFeeder<'a> {
        fn from_cuts(data: &'a [u8], cuts: &[usize], eof_only_when_empty: bool) -> Self {
            let mut chunks = Vec::new();
            let mut prev = 0usize;
            for &cut in cuts {
                if cut > prev && cut <= data.len() {
                    chunks.push(&data[prev..cut]);
                    prev = cut;
                }
            }
            if prev < data.len() || chunks.is_empty() {
                chunks.push(&data[prev..]);
            }
            let unread = chunks[0];
            Self {
                chunks,
                idx: 0,
                unread,
                eof_only_when_empty,
                signal_eof: true,
            }
        }

        fn from_chunk_size(data: &'a [u8], chunk_size: usize, eof_only_when_empty: bool) -> Self {
            let cuts: Vec<usize> = (chunk_size..data.len()).step_by(chunk_size).collect();
            Self::from_cuts(data, &cuts, eof_only_when_empty)
        }

        fn run_stage<S, T>(
            &mut self,
            mut state: S,
            mut step: impl FnMut(S, &mut ShortReadInput<'_>) -> Result<ProcessingResult<T, S>>,
        ) -> Result<T> {
            loop {
                let at_eof = self.signal_eof && self.idx + 1 >= self.chunks.len();
                let mut input = ShortReadInput {
                    unread: self.unread,
                    at_eof,
                    eof_only_when_empty: self.eof_only_when_empty,
                };
                let res = step(state, &mut input)?;
                self.unread = input.unread;
                match res {
                    ProcessingResult::Complete { result } => return Ok(result),
                    ProcessingResult::NeedsMoreInput { fallback, .. } => {
                        state = fallback;
                        if self.unread.is_empty() {
                            if self.idx + 1 >= self.chunks.len() {
                                return Err(whereat::at!(Error::OutOfBounds(0)));
                            }
                            self.idx += 1;
                            self.unread = self.chunks[self.idx];
                        }
                    }
                }
            }
        }
    }

    struct StreamedOutput {
        width: usize,
        height: usize,
        pixels: Vec<u8>,
        exif: Option<Vec<u8>>,
        xmp: Option<Vec<u8>>,
        gain_map: Option<GainMapBundle>,
        #[cfg(feature = "jpeg")]
        jpeg: Option<Vec<u8>>,
    }

    fn testdata_bytes(name: &str) -> Vec<u8> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/testdata")
            .join(name);
        std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
    }

    fn push_box(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
    }

    fn push_unsized_box(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
    }

    fn u8_pixel_format(
        info: &crate::api::JxlBasicInfo,
        is_gray: bool,
    ) -> (JxlPixelFormat, usize, usize) {
        let color_type = if is_gray {
            JxlColorType::GrayscaleAlpha
        } else {
            JxlColorType::Rgba
        };
        let channels = color_type.samples_per_pixel();
        let main_alpha = info
            .extra_channels
            .iter()
            .position(|ec| ec.ec_type == ExtraChannel::Alpha);
        let black = info
            .extra_channels
            .iter()
            .position(|ec| ec.ec_type == ExtraChannel::Black);
        let u8_fmt = JxlDataFormat::U8 { bit_depth: 8 };
        let extra_channel_format: Vec<_> = info
            .extra_channels
            .iter()
            .enumerate()
            .map(|(i, _)| {
                if Some(i) == main_alpha || Some(i) == black {
                    None
                } else {
                    Some(u8_fmt)
                }
            })
            .collect();
        let extra_count = extra_channel_format.iter().filter(|f| f.is_some()).count();
        (
            JxlPixelFormat {
                color_type,
                color_data_format: Some(u8_fmt),
                extra_channel_format,
            },
            channels,
            extra_count,
        )
    }

    fn decode_typed_feeder(
        feeder: &mut ChunkFeeder<'_>,
        options: JxlDecoderOptions,
    ) -> Result<StreamedOutput> {
        let dec = JxlDecoder::<states::Initialized>::new(options);
        let mut dec = feeder.run_stage(dec, |d, i| d.process(i))?;
        let info = dec.basic_info().clone();
        let (width, height) = info.size;
        let is_gray = dec.current_pixel_format().color_type.is_grayscale();
        let (fmt, channels, extra_count) = u8_pixel_format(&info, is_gray);
        dec.set_pixel_format(fmt);

        let dec = feeder.run_stage(dec, |d, i| d.process(i))?;
        let row_bytes = width * channels;
        let mut pixels = vec![0u8; row_bytes * height];
        let mut extras: Vec<Vec<u8>> = (0..extra_count)
            .map(|_| vec![0u8; width * height])
            .collect();
        let dec = feeder.run_stage(dec, |d, i| {
            let mut bufs: Vec<JxlOutputBuffer<'_>> =
                std::iter::once(JxlOutputBuffer::new(&mut pixels, height, row_bytes))
                    .chain(
                        extras
                            .iter_mut()
                            .map(|e| JxlOutputBuffer::new(e, height, width)),
                    )
                    .collect();
            d.process(i, &mut bufs)
        })?;
        assert!(!dec.has_more_frames());
        let mut done = feeder.run_stage(dec, |d, i| d.process(i))?;

        Ok(StreamedOutput {
            width,
            height,
            pixels,
            exif: done.take_exif(),
            xmp: done.take_xmp(),
            gain_map: done.take_gain_map(),
            #[cfg(feature = "jpeg")]
            jpeg: done.take_jpeg_reconstruction(),
        })
    }

    fn decode_inner_chunked(
        data: &[u8],
        chunk_size: usize,
        options: JxlDecoderOptions,
    ) -> Result<StreamedOutput> {
        let mut feeder = ChunkFeeder::from_chunk_size(data, chunk_size, true);
        let mut core = JxlDecoderInner::new(options);
        feeder.run_stage((), |(), i| core.process(i, None))?;
        let info = core.basic_info().unwrap().clone();
        let (width, height) = info.size;
        let is_gray = core
            .current_pixel_format()
            .unwrap()
            .color_type
            .is_grayscale();
        let (fmt, channels, extra_count) = u8_pixel_format(&info, is_gray);
        core.set_pixel_format(fmt);
        feeder.run_stage((), |(), i| core.process(i, None))?;

        let row_bytes = width * channels;
        let mut pixels = vec![0u8; row_bytes * height];
        let mut extras: Vec<Vec<u8>> = (0..extra_count)
            .map(|_| vec![0u8; width * height])
            .collect();
        feeder.run_stage((), |(), i| {
            let mut bufs: Vec<JxlOutputBuffer<'_>> =
                std::iter::once(JxlOutputBuffer::new(&mut pixels, height, row_bytes))
                    .chain(
                        extras
                            .iter_mut()
                            .map(|e| JxlOutputBuffer::new(e, height, width)),
                    )
                    .collect();
            core.process(i, Some(&mut bufs))
        })?;
        feeder.run_stage((), |(), i| core.process(i, None))?;

        Ok(StreamedOutput {
            width,
            height,
            pixels,
            exif: core.take_exif(),
            xmp: core.take_xmp(),
            gain_map: core.take_gain_map(),
            #[cfg(feature = "jpeg")]
            jpeg: core.take_jpeg_reconstruction(),
        })
    }

    #[test]
    fn chunked_trailing_exif_finite_and_infinite_typed_and_inner() {
        for name in [
            "exif.jxl",
            "exif_trailing_finite.jxl",
            "exif_trailing_infinite.jxl",
        ] {
            let data = testdata_bytes(name);
            let expected = decode_with(&data, JxlDecoderOptions::default().with_parallel(false))
                .unwrap_or_else(|e| panic!("{name}: one-shot failed: {e:?}"));
            assert_eq!(expected.exif.as_ref().map(|e| e.len()), Some(166), "{name}");

            for &chunk_size in &[1usize, 7, 13, 64, 512] {
                for eof_only_when_empty in [false, true] {
                    let mut feeder =
                        ChunkFeeder::from_chunk_size(&data, chunk_size, eof_only_when_empty);
                    let got = decode_typed_feeder(
                        &mut feeder,
                        JxlDecoderOptions::default().with_parallel(false),
                    )
                    .unwrap_or_else(|e| {
                        panic!("{name} chunk={chunk_size} eof_empty={eof_only_when_empty}: {e:?}")
                    });
                    assert_eq!((got.width, got.height), (expected.width, expected.height));
                    assert_eq!(
                        got.pixels, expected.data,
                        "{name} chunk={chunk_size} pixels"
                    );
                    assert_eq!(got.exif, expected.exif, "{name} chunk={chunk_size} exif");
                }
            }

            for &chunk_size in &[1usize, 17, 128] {
                let got = decode_inner_chunked(
                    &data,
                    chunk_size,
                    JxlDecoderOptions::default().with_parallel(false),
                )
                .unwrap_or_else(|e| panic!("{name} inner chunk={chunk_size}: {e:?}"));
                assert_eq!(got.pixels, expected.data, "{name} inner pixels");
                assert_eq!(got.exif, expected.exif, "{name} inner exif");
            }
        }
    }

    #[cfg(feature = "brob")]
    #[test]
    fn chunked_trailing_brob_finite_and_infinite() {
        for name in [
            "exif_brob.jxl",
            "exif_brob_trailing_finite.jxl",
            "exif_brob_trailing_infinite.jxl",
        ] {
            let data = testdata_bytes(name);
            let expected = decode_with(&data, JxlDecoderOptions::default().with_parallel(false))
                .unwrap_or_else(|e| panic!("{name}: one-shot failed: {e:?}"));
            assert_eq!(expected.exif.as_ref().map(|e| e.len()), Some(166), "{name}");

            for &chunk_size in &[1usize, 13, 64] {
                let mut feeder = ChunkFeeder::from_chunk_size(&data, chunk_size, false);
                let got = decode_typed_feeder(
                    &mut feeder,
                    JxlDecoderOptions::default().with_parallel(false),
                )
                .unwrap_or_else(|e| panic!("{name} chunk={chunk_size}: {e:?}"));
                assert_eq!(got.pixels, expected.data, "{name} pixels");
                assert_eq!(got.exif, expected.exif, "{name} exif");
            }
        }
    }

    #[test]
    fn chunked_multi_box_trailer_jxlc_boundary_and_bufreader_parity() {
        let cs = crate::util::test::fixture_bytes("basic.jxl");
        let jhgm_payload = testdata_bytes("gain-map/structured.jhgm");
        let exif_payload = b"II*\0synthetic-exif-metadata-payload-0123456789";
        let xmp_payload = b"<x:xmpmeta>synthetic-xmp-metadata-payload</x:xmpmeta>";
        let mut exif_box_body = 0u32.to_be_bytes().to_vec();
        exif_box_body.extend_from_slice(exif_payload);

        // Case 1: padded jxlc + sized Exif + sized XMP + jhgm
        let mut c1 = vec![0, 0, 0, 12, b'J', b'X', b'L', b' ', 13, 10, 0x87, 10];
        push_box(&mut c1, b"ftyp", b"jxl \0\0\0\0jxl ");
        let mut padded_cs = cs.clone();
        padded_cs.extend_from_slice(&[0x55; 97]);
        push_box(&mut c1, b"jxlc", &padded_cs);
        let jxlc_end = c1.len();
        push_box(&mut c1, b"Exif", &exif_box_body);
        let exif_end = c1.len();
        push_box(&mut c1, b"xml ", xmp_payload);
        let xmp_end = c1.len();
        push_box(&mut c1, b"jhgm", &jhgm_payload);

        let expected1 =
            decode_with(&c1, JxlDecoderOptions::default().with_parallel(false)).unwrap();
        assert_eq!(expected1.exif.as_deref(), Some(exif_payload.as_slice()));
        assert_eq!(expected1.xmp.as_deref(), Some(xmp_payload.as_slice()));
        assert!(expected1.gain_map.is_some());

        for cuts in [
            vec![jxlc_end, exif_end, xmp_end],
            (1..c1.len()).collect(),
            (11..c1.len()).step_by(11).collect(),
            (37..c1.len()).step_by(37).collect(),
        ] {
            let mut feeder = ChunkFeeder::from_cuts(&c1, &cuts, true);
            let got = decode_typed_feeder(
                &mut feeder,
                JxlDecoderOptions::default().with_parallel(false),
            )
            .unwrap();
            assert_eq!(got.pixels, expected1.data);
            assert_eq!(got.exif, expected1.exif);
            assert_eq!(got.xmp, expected1.xmp);
            assert_eq!(got.gain_map, expected1.gain_map);
        }

        // Default BufReader<Cursor<_>> caller matches identically.
        #[cfg(feature = "std")]
        {
            let mut reader = BufReader::with_capacity(17, Cursor::new(c1.as_slice()));
            let ProcessingResult::Complete { result: mut d } =
                JxlDecoder::<states::Initialized>::new(
                    JxlDecoderOptions::default().with_parallel(false),
                )
                .process(&mut reader)
                .unwrap()
            else {
                panic!("BufReader header incomplete");
            };
            let info = d.basic_info().clone();
            let (fmt, ch, _) =
                u8_pixel_format(&info, d.current_pixel_format().color_type.is_grayscale());
            d.set_pixel_format(fmt);
            let ProcessingResult::Complete { result: wf } = d.process(&mut reader).unwrap() else {
                panic!();
            };
            let mut px = vec![0u8; info.size.0 * info.size.1 * ch];
            let mut buf = JxlOutputBuffer::new(&mut px, info.size.1, info.size.0 * ch);
            let ProcessingResult::Complete { result: after } = wf
                .process(&mut reader, std::slice::from_mut(&mut buf))
                .unwrap()
            else {
                panic!();
            };
            let ProcessingResult::Complete { result: mut done } =
                after.process(&mut reader).unwrap()
            else {
                panic!();
            };
            assert_eq!(px, expected1.data);
            assert_eq!(done.take_exif(), expected1.exif);
            assert_eq!(done.take_xmp(), expected1.xmp);
            assert_eq!(done.take_gain_map(), expected1.gain_map);
        }

        // Case 2: Split in-order & out-of-order jxlp + sized Exif + unsized XMP
        for reordered in [false, true] {
            let mut c2 = vec![0, 0, 0, 12, b'J', b'X', b'L', b' ', 13, 10, 0x87, 10];
            let mut ftyp = *b"jxl \0\0\0\0jxl ";
            ftyp[7] = u8::from(reordered);
            push_box(&mut c2, b"ftyp", &ftyp);
            let parts = [&cs[..13], &cs[13..39], &cs[39..]];
            let order = if reordered { [2, 0, 1] } else { [0, 1, 2] };
            for idx in order {
                let tag = idx as u32 | if idx == 2 { 1 << 31 } else { 0 };
                let mut payload = tag.to_be_bytes().to_vec();
                payload.extend_from_slice(parts[idx]);
                push_box(&mut c2, b"jxlp", &payload);
            }
            let last_jxlp_end = c2.len();
            push_box(&mut c2, b"Exif", &exif_box_body);
            push_unsized_box(&mut c2, b"xml ", xmp_payload);

            let mut feeder = ChunkFeeder::from_cuts(
                &c2,
                &[last_jxlp_end, last_jxlp_end + 10, last_jxlp_end + 30],
                false,
            );
            let got = decode_typed_feeder(
                &mut feeder,
                JxlDecoderOptions::default().with_parallel(false),
            )
            .unwrap();
            assert_eq!(got.pixels, expected1.data);
            assert_eq!(got.exif.as_deref(), Some(exif_payload.as_slice()));
            assert_eq!(got.xmp.as_deref(), Some(xmp_payload.as_slice()));
        }

        // Case 3: Sized Exif + unsized unknown skippable box
        let mut c3 = vec![0, 0, 0, 12, b'J', b'X', b'L', b' ', 13, 10, 0x87, 10];
        push_box(&mut c3, b"ftyp", b"jxl \0\0\0\0jxl ");
        push_box(&mut c3, b"jxlc", &cs);
        push_box(&mut c3, b"Exif", &exif_box_body);
        push_unsized_box(&mut c3, b"junk", &[0x42; 500]);
        let mut feeder3 = ChunkFeeder::from_chunk_size(&c3, 29, false);
        let got3 = decode_typed_feeder(
            &mut feeder3,
            JxlDecoderOptions::default().with_parallel(false),
        )
        .unwrap();
        assert_eq!(got3.pixels, expected1.data);
        assert_eq!(got3.exif.as_deref(), Some(exif_payload.as_slice()));
    }

    #[test]
    fn bare_codestream_and_size_zero_jxlc_complete_without_waiting_for_eof() {
        let cs = crate::util::test::fixture_bytes("basic.jxl");
        let mut bare_plus_tail = cs.clone();
        bare_plus_tail.extend_from_slice(&[0xEE; 128]);

        let mut unsized_jxlc = vec![0, 0, 0, 12, b'J', b'X', b'L', b' ', 13, 10, 0x87, 10];
        push_box(&mut unsized_jxlc, b"ftyp", b"jxl \0\0\0\0jxl ");
        push_unsized_box(&mut unsized_jxlc, b"jxlc", &cs);

        for bytes in [bare_plus_tail.as_slice(), unsized_jxlc.as_slice()] {
            let mut feeder = ChunkFeeder::from_chunk_size(bytes, 19, false);
            feeder.signal_eof = false;
            let got = decode_typed_feeder(
                &mut feeder,
                JxlDecoderOptions::default().with_parallel(false),
            )
            .expect("bare codestream and size-0 jxlc must complete without EOF");
            assert_eq!((got.width, got.height), (1, 1));
        }
    }

    #[test]
    fn trailing_box_truncation_and_malformed_errors_preserved() {
        // Truncated trailing Exif: NeedsMoreInput before EOF, then Complete with exif=None at EOF.
        let cs = crate::util::test::fixture_bytes("basic.jxl");
        let mut partial = vec![0, 0, 0, 12, b'J', b'X', b'L', b' ', 13, 10, 0x87, 10];
        push_box(&mut partial, b"ftyp", b"jxl \0\0\0\0jxl ");
        push_box(&mut partial, b"jxlc", &cs);
        let cs_end = partial.len();
        partial.extend_from_slice(&40u32.to_be_bytes());
        partial.extend_from_slice(b"Exif");
        partial.extend_from_slice(&0u32.to_be_bytes());
        partial.extend_from_slice(&[0xAB; 10]); // truncated: 22 bytes short

        let mut feeder = ChunkFeeder::from_cuts(&partial, &[cs_end], false);
        feeder.signal_eof = false;
        let err = decode_typed_feeder(
            &mut feeder,
            JxlDecoderOptions::default().with_parallel(false),
        )
        .err()
        .expect("partial trailing box must return NeedsMoreInput when !is_eof");
        assert!(matches!(err.error(), Error::OutOfBounds(_)), "{err:?}");

        // With EOF signaled at the truncated end, finishes cleanly matching one-shot.
        let expected =
            decode_with(&partial, JxlDecoderOptions::default().with_parallel(false)).unwrap();
        let mut eof_feeder = ChunkFeeder::from_chunk_size(&partial, 31, true);
        let got = decode_typed_feeder(
            &mut eof_feeder,
            JxlDecoderOptions::default().with_parallel(false),
        )
        .unwrap();
        assert_eq!(got.pixels, expected.data);
        assert!(got.exif.is_none());

        // Malformed trailing structural box (duplicate ftyp) still returns InvalidBox.
        let mut bad = vec![0, 0, 0, 12, b'J', b'X', b'L', b' ', 13, 10, 0x87, 10];
        push_box(&mut bad, b"ftyp", b"jxl \0\0\0\0jxl ");
        push_box(&mut bad, b"jxlc", &cs);
        push_box(&mut bad, b"ftyp", b"jxl \0\0\0\0jxl ");
        let mut bad_feeder = ChunkFeeder::from_chunk_size(&bad, 7, false);
        let err = decode_typed_feeder(
            &mut bad_feeder,
            JxlDecoderOptions::default().with_parallel(false),
        )
        .err()
        .expect("duplicate trailing ftyp must error");
        assert!(matches!(err.error(), Error::InvalidBox), "{err:?}");
    }

    #[cfg(feature = "jpeg")]
    #[test]
    fn chunked_jpeg_reconstruction_matches_oneshot() {
        for (name, data, chunks) in [
            (
                "3x3_jpeg_recompression.jxl",
                crate::util::test::fixture_bytes("3x3_jpeg_recompression.jxl"),
                &[13usize, 64][..],
            ),
            (
                "jpeg-multigroup/crop_520x264_420.jxl",
                testdata_bytes("jpeg-multigroup/crop_520x264_420.jxl"),
                &[256usize, 1024][..],
            ),
        ] {
            let expected_jpeg = crate::api::reconstruct_jpeg(&data)
                .unwrap()
                .unwrap_or_else(|| panic!("{name} carries jbrd"));

            for &chunk_size in chunks {
                let mut feeder = ChunkFeeder::from_chunk_size(&data, chunk_size, false);
                let got = decode_typed_feeder(
                    &mut feeder,
                    JxlDecoderOptions::default().with_parallel(false),
                )
                .unwrap();
                assert_eq!(
                    got.jpeg.as_deref(),
                    Some(expected_jpeg.as_slice()),
                    "{name} chunk={chunk_size}"
                );
            }
        }
    }

    #[test]
    fn ordinary_vardct_and_modular_chunked_and_worker_parity() {
        for fixture in [
            "green_queen_vardct_e3.jxl",
            "green_queen_modular_e3.jxl",
            "3x3_srgb_lossless.jxl",
        ] {
            let data = crate::util::test::fixture_bytes(fixture);
            let baseline = decode_with(&data, JxlDecoderOptions::default().with_parallel(false))
                .unwrap_or_else(|e| panic!("{fixture} 1w contiguous failed: {e:?}"));

            for &chunk_size in &[1024usize, 4096] {
                let mut feeder = ChunkFeeder::from_chunk_size(&data, chunk_size, false);
                let got = decode_typed_feeder(
                    &mut feeder,
                    JxlDecoderOptions::default().with_parallel(false),
                )
                .unwrap_or_else(|e| panic!("{fixture} chunk={chunk_size}: {e:?}"));
                assert_eq!((got.width, got.height), (baseline.width, baseline.height));
                assert_eq!(got.pixels, baseline.data, "{fixture} chunk={chunk_size}");
            }

            #[cfg(feature = "threads")]
            for workers in [1usize, 4, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap();
                pool.install(|| {
                    let contig = decode_with(
                        &data,
                        JxlDecoderOptions::default().with_parallel(workers > 1),
                    )
                    .unwrap();
                    assert_eq!(contig.data, baseline.data, "{fixture} {workers}w contig");

                    let mut feeder = ChunkFeeder::from_chunk_size(&data, 4096, true);
                    let chunked = decode_typed_feeder(
                        &mut feeder,
                        JxlDecoderOptions::default().with_parallel(workers > 1),
                    )
                    .unwrap();
                    assert_eq!(
                        chunked.pixels, baseline.data,
                        "{fixture} {workers}w chunked"
                    );
                });
            }
        }
    }
}

mod per_step_stop_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::api::{
        JxlColorType, JxlDataFormat, JxlDecoder, JxlDecoderInner, JxlDecoderOptions,
        JxlOutputBuffer, JxlPixelFormat, ProcessingResult, states,
    };
    use crate::error::Error;

    /// Borrowed (non-`Arc`, non-`'static`) cooperative stop token that counts
    /// polls and optionally trips on the `trip_on`th poll (1-based).
    struct BorrowedStop<'a> {
        polls: &'a AtomicUsize,
        trip_on: Option<usize>,
        reason: enough::StopReason,
    }

    impl enough::Stop for BorrowedStop<'_> {
        fn check(&self) -> std::result::Result<(), enough::StopReason> {
            let n = self.polls.fetch_add(1, Ordering::Relaxed) + 1;
            if self.trip_on.is_some_and(|k| n >= k) {
                Err(self.reason)
            } else {
                Ok(())
            }
        }
    }

    struct OwnedReasonStop(enough::StopReason);
    impl enough::Stop for OwnedReasonStop {
        fn check(&self) -> std::result::Result<(), enough::StopReason> {
            Err(self.0)
        }
    }

    fn container_with_trailing_exif(codestream: &[u8], exif_len: usize) -> Vec<u8> {
        let mut out = vec![0, 0, 0, 12, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A];
        let ftyp = b"jxl \0\0\0\0jxl ";
        out.extend_from_slice(&((8 + ftyp.len()) as u32).to_be_bytes());
        out.extend_from_slice(b"ftyp");
        out.extend_from_slice(ftyp);
        out.extend_from_slice(&((8 + codestream.len()) as u32).to_be_bytes());
        out.extend_from_slice(b"jxlc");
        out.extend_from_slice(codestream);
        let payload_len = 4 + exif_len;
        out.extend_from_slice(&((8 + payload_len) as u32).to_be_bytes());
        out.extend_from_slice(b"Exif");
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend(std::iter::repeat_n(0x42u8, exif_len));
        out
    }

    #[test]
    fn borrowed_stop_polled_during_header_icc_and_scan_frames_only() {
        // 1. Header + ICC parse polls borrowed per-step stop and preserves exact StopReason.
        let icc_data =
            crate::util::test::fixture_bytes("small_grayscale_patches_modular_with_icc.jxl");
        let polls = AtomicUsize::new(0);
        let counting = BorrowedStop {
            polls: &polls,
            trip_on: None,
            reason: enough::StopReason::Cancelled,
        };
        let mut slice = icc_data.as_slice();
        let dec = JxlDecoder::<states::Initialized>::new(JxlDecoderOptions::default());
        let res = dec
            .process_with_pulse(&mut slice, &how_far::StopOnly::borrowed(&counting))
            .unwrap();
        assert!(matches!(res, ProcessingResult::Complete { .. }));
        let total_header_polls = polls.load(Ordering::Relaxed);
        assert!(
            total_header_polls >= 3,
            "expected multiple polls across header/ICC parse, got {total_header_polls}"
        );

        // Trip mid-header (after poll 2, NOT pre-cancelled at poll 1) for both reasons.
        for reason in [enough::StopReason::Cancelled, enough::StopReason::TimedOut] {
            let p = AtomicUsize::new(0);
            let trip = BorrowedStop {
                polls: &p,
                trip_on: Some(2),
                reason,
            };
            let mut s = icc_data.as_slice();
            let dec = JxlDecoder::<states::Initialized>::new(JxlDecoderOptions::default());
            let err = dec
                .process_with_pulse(&mut s, &how_far::StopOnly::borrowed(&trip))
                .err()
                .expect("mid-header stop must fail");
            assert_eq!(err.error().stop_reason(), Some(reason));
            assert!(
                err.frame_count() >= 1,
                "whereat location must be recorded on stop error"
            );
        }

        // 2. scan_frames_only over a multi-frame animation polls per-step stop mid-scan.
        let anim = crate::util::test::fixture_bytes("animation_seek_sprite_sheets.jxl");
        let scan_polls = AtomicUsize::new(0);
        let scan_stop = BorrowedStop {
            polls: &scan_polls,
            trip_on: None,
            reason: enough::StopReason::TimedOut,
        };
        let mut s = anim.as_slice();
        let mut inner =
            JxlDecoderInner::new(JxlDecoderOptions::default().with_scan_frames_only(true));
        while inner.basic_info().is_none() || inner.has_more_frames() {
            match inner
                .process_with_pulse(&mut s, None, &how_far::StopOnly::borrowed(&scan_stop))
                .unwrap()
            {
                ProcessingResult::Complete { .. } => {}
                ProcessingResult::NeedsMoreInput { .. } => break,
            }
        }
        let total_scan_polls = scan_polls.load(Ordering::Relaxed);
        assert!(
            total_scan_polls >= 5,
            "expected polls across multi-frame scan_frames_only, got {total_scan_polls}"
        );

        for reason in [enough::StopReason::Cancelled, enough::StopReason::TimedOut] {
            let p = AtomicUsize::new(0);
            let mid_trip = BorrowedStop {
                polls: &p,
                trip_on: Some(total_scan_polls / 2),
                reason,
            };
            let mut s = anim.as_slice();
            let mut inner =
                JxlDecoderInner::new(JxlDecoderOptions::default().with_scan_frames_only(true));
            let mut caught = None;
            while inner.basic_info().is_none() || inner.has_more_frames() {
                match inner.process_with_pulse(
                    &mut s,
                    None,
                    &how_far::StopOnly::borrowed(&mid_trip),
                ) {
                    Ok(ProcessingResult::Complete { .. }) => {}
                    Ok(ProcessingResult::NeedsMoreInput { .. }) => break,
                    Err(e) => {
                        caught = Some(e);
                        break;
                    }
                }
            }
            let err = caught.expect("mid-scan stop must trip");
            assert_eq!(err.error().stop_reason(), Some(reason));
            // Terminal contract: calling process again with NoPulse returns the same StopReason.
            let repeat = inner
                .process_with_pulse(&mut s, None, &how_far::NoPulse)
                .expect_err("stopped JxlDecoderInner must stay terminal");
            assert_eq!(repeat.error().stop_reason(), Some(reason));
            // Explicit rewind clears terminal stop and allows clean re-scan.
            inner.rewind();
            let mut fresh = anim.as_slice();
            let res = inner.process(&mut fresh, None).unwrap();
            assert!(matches!(res, ProcessingResult::Complete { .. }));
        }
    }

    #[test]
    fn borrowed_stop_polled_inside_real_frame_decode_and_trailing_boxes() {
        for fixture in ["bike_web_q85.jxl", "green_queen_modular_e3.jxl"] {
            let data = crate::util::test::fixture_bytes(fixture);
            for parallel in [false, cfg!(feature = "threads")] {
                // First measure how many polls occur strictly inside frame pixel decode.
                let mut s = data.as_slice();
                let mut inner =
                    JxlDecoderInner::new(JxlDecoderOptions::default().with_parallel(parallel));
                assert!(matches!(
                    inner.process(&mut s, None).unwrap(),
                    ProcessingResult::Complete { .. }
                ));
                let info = inner.basic_info().unwrap().clone();
                let (w, h) = info.size;
                let extra = vec![None; info.extra_channels.len()];
                inner.set_pixel_format(JxlPixelFormat {
                    color_type: JxlColorType::Rgba,
                    color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                    extra_channel_format: extra,
                });
                assert!(matches!(
                    inner.process(&mut s, None).unwrap(),
                    ProcessingResult::Complete { .. }
                ));
                let mut pixels = vec![0u8; w * h * 4];
                let frame_polls = AtomicUsize::new(0);
                let counter = BorrowedStop {
                    polls: &frame_polls,
                    trip_on: None,
                    reason: enough::StopReason::Cancelled,
                };
                {
                    let mut bufs = [JxlOutputBuffer::new(&mut pixels, h, w * 4)];
                    assert!(matches!(
                        inner
                            .process_with_pulse(
                                &mut s,
                                Some(&mut bufs),
                                &how_far::StopOnly::borrowed(&counter)
                            )
                            .unwrap(),
                        ProcessingResult::Complete { .. }
                    ));
                }
                let count = frame_polls.load(Ordering::Relaxed);
                assert!(
                    count >= 4,
                    "{fixture} (parallel={parallel}): expected multiple in-frame polls, got {count}"
                );

                // Now trip strictly mid-frame (after half the polls) and verify exact reason.
                for reason in [enough::StopReason::Cancelled, enough::StopReason::TimedOut] {
                    let mut s = data.as_slice();
                    let mut inner =
                        JxlDecoderInner::new(JxlDecoderOptions::default().with_parallel(parallel));
                    inner.process(&mut s, None).unwrap();
                    let info = inner.basic_info().unwrap().clone();
                    inner.set_pixel_format(JxlPixelFormat {
                        color_type: JxlColorType::Rgba,
                        color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                        extra_channel_format: vec![None; info.extra_channels.len()],
                    });
                    inner.process(&mut s, None).unwrap();
                    let mut pixels = vec![0u8; w * h * 4];
                    let p = AtomicUsize::new(0);
                    let trip = BorrowedStop {
                        polls: &p,
                        trip_on: Some((count / 2).max(2)),
                        reason,
                    };
                    let err = {
                        let mut bufs = [JxlOutputBuffer::new(&mut pixels, h, w * 4)];
                        inner
                            .process_with_pulse(
                                &mut s,
                                Some(&mut bufs),
                                &how_far::StopOnly::borrowed(&trip),
                            )
                            .expect_err("mid-frame stop must cancel decode")
                    };
                    assert_eq!(err.error().stop_reason(), Some(reason), "{fixture}");
                    assert!(p.load(Ordering::Relaxed) >= 2);
                    // flush_pixels on stopped decoder must also remain terminal.
                    let mut bufs = [JxlOutputBuffer::new(&mut pixels, h, w * 4)];
                    let flush_err = inner
                        .flush_pixels_with_pulse(&mut bufs, &how_far::NoPulse)
                        .expect_err("flush after stop must remain terminal");
                    assert_eq!(flush_err.error().stop_reason(), Some(reason));
                }
            }
        }

        // Trailing metadata drain also polls per-step stop (large Exif takes multiple 8-64 KiB reads).
        let bare = crate::util::test::fixture_bytes("3x3_srgb_lossless.jxl");
        let with_exif = container_with_trailing_exif(&bare, 256 * 1024);
        let mut s = with_exif.as_slice();
        let mut inner = JxlDecoderInner::new(JxlDecoderOptions::default());
        inner.process(&mut s, None).unwrap();
        let info = inner.basic_info().unwrap().clone();
        let (w, h) = info.size;
        inner.set_pixel_format(JxlPixelFormat {
            color_type: JxlColorType::Rgb,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: vec![None; info.extra_channels.len()],
        });
        inner.process(&mut s, None).unwrap();
        let mut pixels = vec![0u8; w * h * 3];
        {
            let mut bufs = [JxlOutputBuffer::new(&mut pixels, h, w * 3)];
            inner.process(&mut s, Some(&mut bufs)).unwrap();
        }
        assert!(!inner.has_more_frames());
        let p = AtomicUsize::new(0);
        let trip = BorrowedStop {
            polls: &p,
            trip_on: Some(3),
            reason: enough::StopReason::TimedOut,
        };
        let err = inner
            .process_with_pulse(&mut s, None, &how_far::StopOnly::borrowed(&trip))
            .expect_err("trailing Exif drain must honor per-step stop");
        assert_eq!(
            err.error().stop_reason(),
            Some(enough::StopReason::TimedOut)
        );
        assert!(matches!(
            err.error(),
            Error::Stopped {
                reason: enough::StopReason::TimedOut
            }
        ));
    }

    #[test]
    fn retained_options_stop_survives_process_with_pulse_and_resumes_across_needs_more_input() {
        let data = crate::util::test::fixture_bytes("3x3_srgb_lossless.jxl");

        // 1. Retained options.pulse still trips even when process_with_pulse receives NoPulse.
        let opts =
            JxlDecoderOptions::default().with_stop(OwnedReasonStop(enough::StopReason::TimedOut));
        let mut inner = JxlDecoderInner::new(opts);
        let mut s = data.as_slice();
        let err = inner
            .process_with_pulse(&mut s, None, &how_far::NoPulse)
            .expect_err("retained options.pulse must not be overridden by NoPulse step");
        assert_eq!(
            err.error().stop_reason(),
            Some(enough::StopReason::TimedOut)
        );

        // 2. Resumption across NeedsMoreInput with distinct per-step stop tokens produces exact pixels.
        let baseline = crate::api::decode(&data).unwrap();
        let mut inner = JxlDecoderInner::new(JxlDecoderOptions::default());
        let p1 = AtomicUsize::new(0);
        let p2 = AtomicUsize::new(0);
        let stop1 = BorrowedStop {
            polls: &p1,
            trip_on: None,
            reason: enough::StopReason::Cancelled,
        };
        let stop2 = BorrowedStop {
            polls: &p2,
            trip_on: None,
            reason: enough::StopReason::TimedOut,
        };
        let split = 1;
        let mut first = &data[..split];
        // Partial header must return NeedsMoreInput without entering stopped state.
        assert!(matches!(
            inner
                .process_with_pulse(&mut first, None, &how_far::StopOnly::borrowed(&stop1))
                .unwrap(),
            ProcessingResult::NeedsMoreInput { .. }
        ));
        let mut rest = &data[split..];
        assert!(matches!(
            inner
                .process_with_pulse(&mut rest, None, &how_far::StopOnly::borrowed(&stop2))
                .unwrap(),
            ProcessingResult::Complete { .. }
        ));
        let info = inner.basic_info().unwrap().clone();
        let (w, h) = info.size;
        let channels = baseline.channels;
        inner.set_pixel_format(JxlPixelFormat {
            color_type: if channels == 4 {
                JxlColorType::Rgba
            } else {
                JxlColorType::Rgb
            },
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: vec![None; info.extra_channels.len()],
        });
        assert!(matches!(
            inner
                .process_with_pulse(&mut rest, None, &how_far::StopOnly::borrowed(&stop2))
                .unwrap(),
            ProcessingResult::Complete { .. }
        ));
        let mut out = vec![0u8; w * h * channels];
        {
            let mut bufs = [JxlOutputBuffer::new(&mut out, h, w * channels)];
            assert!(matches!(
                inner
                    .process_with_pulse(
                        &mut rest,
                        Some(&mut bufs),
                        &how_far::StopOnly::borrowed(&stop2)
                    )
                    .unwrap(),
                ProcessingResult::Complete { .. }
            ));
        }
        assert_eq!(out, baseline.data);
        assert!(p1.load(Ordering::Relaxed) > 0);
        assert!(p2.load(Ordering::Relaxed) > 0);
    }

    fn wrap_box(ty: &[u8; 4], payload: &[u8], unsized_eof: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let size = if unsized_eof {
            0u32
        } else {
            (payload.len() + 8) as u32
        };
        out.extend_from_slice(&size.to_be_bytes());
        out.extend_from_slice(ty);
        out.extend_from_slice(payload);
        out
    }

    fn container_prefix() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"\0\0\0\x0cJXL \r\n\x87\n");
        // ftyp box: major brand "jxl ", minor version 0, compatible brand "jxl "
        out.extend_from_slice(&wrap_box(b"ftyp", b"jxl \0\0\0\0jxl ", false));
        out
    }

    #[test]
    fn hcdr_box_accessor_handles_pre_trailing_unsized_chunked_and_oversized() {
        let bare = crate::util::test::fixture_bytes("3x3_srgb_lossless.jxl");
        let hcdr_payload: Vec<u8> = (1u8..=28).collect();

        // 1. Bare codestream reports is_container() == false and hcdr() == None.
        {
            let mut inner = JxlDecoderInner::new(JxlDecoderOptions::default());
            let mut s = bare.as_slice();
            assert!(matches!(
                inner.process(&mut s, None).unwrap(),
                ProcessingResult::Complete { .. }
            ));
            assert!(!inner.is_container());
            assert_eq!(inner.hcdr(), None);
        }

        // 2. Pre-codestream unrecognized hCdR (12 bytes) is skipped so a following
        //    recognized 28-byte hCdR is captured at header parse across 1-byte chunks.
        {
            let mut file = container_prefix();
            file.extend_from_slice(&wrap_box(b"hCdR", &[0xEE; 12], false));
            file.extend_from_slice(&wrap_box(b"hCdR", &hcdr_payload, false));
            file.extend_from_slice(&wrap_box(b"jxlc", &bare, false));

            let mut inner = JxlDecoderInner::new(JxlDecoderOptions::default());
            let mut pos = 0;
            loop {
                let end = (pos + 1).min(file.len());
                let mut chunk = ChunkWithEof {
                    bytes: &file[pos..end],
                    eof: end == file.len(),
                };
                match inner.process(&mut chunk, None).unwrap() {
                    ProcessingResult::Complete { .. } => break,
                    ProcessingResult::NeedsMoreInput { .. } => {
                        pos = end - chunk.bytes.len();
                    }
                }
            }
            assert!(inner.is_container());
            assert_eq!(inner.hcdr(), Some(hcdr_payload.as_slice()));
            assert_eq!(inner.take_hcdr(), Some(hcdr_payload.clone()));
            assert_eq!(inner.hcdr(), None);
        }

        // 3. Trailing finite & size-0 (EOF) hCdR captured when draining after frame,
        // including 4/24/28 recognized lengths and skipping unrecognized/oversized boxes.
        for (payload, unsized_eof, expect_some) in [
            (vec![0x01, 0x02, 0x03, 0x04], false, true),
            (vec![0x11; 24], true, true),
            (hcdr_payload.clone(), false, true),
            (hcdr_payload.clone(), true, true),
            (vec![0xEE; 12], false, false),
            (vec![0xEE; 12], true, false),
            (vec![0xCD; 29], false, false),
            (vec![0xCD; 29], true, false),
        ] {
            let mut file = container_prefix();
            file.extend_from_slice(&wrap_box(b"jxlc", &bare, false));
            file.extend_from_slice(&wrap_box(b"hCdR", &payload, unsized_eof));

            let mut inner = JxlDecoderInner::new(JxlDecoderOptions::default());
            let mut pos = 0;
            // Header
            loop {
                let end = (pos + 1).min(file.len());
                let mut chunk = ChunkWithEof {
                    bytes: &file[pos..end],
                    eof: end == file.len(),
                };
                let res = inner.process(&mut chunk, None).unwrap();
                pos = end - chunk.bytes.len();
                if matches!(res, ProcessingResult::Complete { .. }) {
                    break;
                }
            }
            assert!(inner.is_container());
            assert_eq!(inner.hcdr(), None);
            let info = inner.basic_info().unwrap().clone();
            let (w, h) = info.size;
            inner.set_pixel_format(JxlPixelFormat {
                color_type: JxlColorType::Rgb,
                color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                extra_channel_format: vec![None; info.extra_channels.len()],
            });
            // Frame header
            loop {
                let end = (pos + 1).min(file.len());
                let mut chunk = ChunkWithEof {
                    bytes: &file[pos..end],
                    eof: end == file.len(),
                };
                let res = inner.process(&mut chunk, None).unwrap();
                pos = end - chunk.bytes.len();
                if matches!(res, ProcessingResult::Complete { .. }) {
                    break;
                }
            }
            // Frame pixels
            let mut out = vec![0u8; w * h * 3];
            loop {
                let end = (pos + 1).min(file.len());
                let mut chunk = ChunkWithEof {
                    bytes: &file[pos..end],
                    eof: end == file.len(),
                };
                let mut bufs = [JxlOutputBuffer::new(&mut out, h, w * 3)];
                let res = inner.process(&mut chunk, Some(&mut bufs)).unwrap();
                pos = end - chunk.bytes.len();
                if matches!(res, ProcessingResult::Complete { .. }) {
                    break;
                }
            }
            // Trailer drain
            loop {
                let end = (pos + 1).min(file.len());
                let mut chunk = ChunkWithEof {
                    bytes: &file[pos..end],
                    eof: end == file.len(),
                };
                let res = inner.process(&mut chunk, None).unwrap();
                pos = end - chunk.bytes.len();
                if matches!(res, ProcessingResult::Complete { .. }) {
                    break;
                }
            }
            if expect_some {
                assert_eq!(
                    inner.hcdr(),
                    Some(payload.as_slice()),
                    "len={} unsized={unsized_eof}",
                    payload.len()
                );
            } else {
                assert_eq!(
                    inner.hcdr(),
                    None,
                    "oversized len={} unsized={unsized_eof} must be skipped",
                    payload.len()
                );
            }
        }
    }

    #[test]
    fn process_with_pulse_reports_exact_group_passes_without_byte_only_advances() {
        use std::sync::atomic::AtomicU64;

        struct CountingPulse {
            units: AtomicU64,
            polls: AtomicUsize,
            splits: AtomicUsize,
            may_report: bool,
            trip_on_poll: Option<usize>,
            reason: enough::StopReason,
        }

        impl enough::Stop for CountingPulse {
            fn check(&self) -> std::result::Result<(), enough::StopReason> {
                let n = self.polls.fetch_add(1, Ordering::Relaxed);
                if self.trip_on_poll == Some(n) {
                    return Err(self.reason);
                }
                Ok(())
            }
        }

        impl how_far::Report for CountingPulse {
            fn advance(&self, completed: u64) {
                self.units.fetch_add(completed, Ordering::Relaxed);
            }
            fn may_report(&self) -> bool {
                self.may_report
            }
        }

        impl how_far::Pulse for CountingPulse {
            fn split(
                &self,
                _execution: how_far::Execution,
                _parts: &[how_far::PhaseSpec<'_>],
            ) -> std::result::Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
                self.splits.fetch_add(1, Ordering::Relaxed);
                Err(how_far::PlanError::Unsupported)
            }
        }

        for fixture in [
            "bike_web_q85.jxl",
            "green_queen_modular_e3.jxl",
            "progressive_ac.jxl",
        ] {
            let data = crate::util::test::fixture_bytes(fixture);
            for parallel in [false, cfg!(feature = "threads")] {
                // One-shot typed JxlDecoder: exact work units == num_groups * num_passes.
                let pulse = CountingPulse {
                    units: AtomicU64::new(0),
                    polls: AtomicUsize::new(0),
                    splits: AtomicUsize::new(0),
                    may_report: true,
                    trip_on_poll: None,
                    reason: enough::StopReason::Cancelled,
                };
                let mut s = data.as_slice();
                let mut opts = JxlDecoderOptions::default().with_parallel(parallel);
                opts.limits.max_codestream_level = crate::api::JxlCodestreamLevel::Level10;
                let dec = crate::api::JxlDecoder::<crate::api::states::Initialized>::new(opts);
                let ProcessingResult::Complete { result: mut dec } =
                    dec.process_with_pulse(&mut s, &pulse).unwrap()
                else {
                    panic!("{fixture}: expected complete header");
                };
                assert_eq!(
                    pulse.units.load(Ordering::Relaxed),
                    0,
                    "{fixture}: header parse must not advance group-pass counter"
                );
                let info = dec.basic_info().clone();
                let (w, h) = info.size;
                dec.set_pixel_format(JxlPixelFormat {
                    color_type: JxlColorType::Rgba,
                    color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                    extra_channel_format: vec![None; info.extra_channels.len()],
                });
                let ProcessingResult::Complete { result: dec } =
                    dec.process_with_pulse(&mut s, &pulse).unwrap()
                else {
                    panic!("{fixture}: expected complete frame header");
                };
                let (expected_units, _is_last) = dec.frame_work_units();
                assert!(expected_units >= 1, "{fixture}: expected >= 1 work unit");
                let mut pixels = vec![0u8; w * h * 4];
                let mut bufs = [JxlOutputBuffer::new(&mut pixels, h, w * 4)];
                let ProcessingResult::Complete { .. } =
                    dec.process_with_pulse(&mut s, &mut bufs, &pulse).unwrap()
                else {
                    panic!("{fixture}: expected complete pixels");
                };
                assert_eq!(
                    pulse.units.load(Ordering::Relaxed),
                    expected_units,
                    "{fixture} (parallel={parallel}): reported units must equal exact frame_work_units"
                );
                assert_eq!(
                    pulse.splits.load(Ordering::Relaxed),
                    0,
                    "{fixture}: core must never split caller's Pulse"
                );

                // Non-reporting pulse (`may_report() == false`) must make 0 advance calls
                // while still polling cancellation.
                let silent = CountingPulse {
                    units: AtomicU64::new(0),
                    polls: AtomicUsize::new(0),
                    splits: AtomicUsize::new(0),
                    may_report: false,
                    trip_on_poll: None,
                    reason: enough::StopReason::Cancelled,
                };
                let mut s2 = data.as_slice();
                let mut opts2 = JxlDecoderOptions::default().with_parallel(parallel);
                opts2.limits.max_codestream_level = crate::api::JxlCodestreamLevel::Level10;
                let mut inner = JxlDecoderInner::new(opts2);
                inner.process_with_pulse(&mut s2, None, &silent).unwrap();
                inner.set_pixel_format(JxlPixelFormat {
                    color_type: JxlColorType::Rgba,
                    color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                    extra_channel_format: vec![None; info.extra_channels.len()],
                });
                inner.process_with_pulse(&mut s2, None, &silent).unwrap();
                let mut pixels2 = vec![0u8; w * h * 4];
                let mut bufs2 = [JxlOutputBuffer::new(&mut pixels2, h, w * 4)];
                inner
                    .process_with_pulse(&mut s2, Some(&mut bufs2), &silent)
                    .unwrap();
                assert_eq!(silent.units.load(Ordering::Relaxed), 0);
                assert!(silent.polls.load(Ordering::Relaxed) >= 4);
                assert_eq!(pixels, pixels2);
            }
        }

        // Chunked progressive decode: byte arrival alone before any group completes
        // reports 0 units; intermediate chunks advance monotonically; total == exact.
        let prog = crate::util::test::fixture_bytes("progressive_ac.jxl");
        let pulse = CountingPulse {
            units: AtomicU64::new(0),
            polls: AtomicUsize::new(0),
            splits: AtomicUsize::new(0),
            may_report: true,
            trip_on_poll: None,
            reason: enough::StopReason::Cancelled,
        };
        let mut inner = JxlDecoderInner::new(JxlDecoderOptions::default());
        let mut pos = 0usize;
        let mut stage = 0u8;
        let mut pixels = Vec::new();
        let mut dims = (0usize, 0usize);
        let mut expected_units = 0u64;
        let mut saw_zero_advance_byte_chunk = false;
        let mut saw_intermediate_advance = false;
        while pos < prog.len() {
            let end = (pos + 4096).min(prog.len());
            let mut chunk = ChunkWithEof {
                bytes: &prog[pos..end],
                eof: end == prog.len(),
            };
            let before = pulse.units.load(Ordering::Relaxed);
            let res = if stage < 2 {
                inner.process_with_pulse(&mut chunk, None, &pulse).unwrap()
            } else {
                let mut bufs = [JxlOutputBuffer::new(&mut pixels, dims.1, dims.0 * 4)];
                inner
                    .process_with_pulse(&mut chunk, Some(&mut bufs), &pulse)
                    .unwrap()
            };
            let after = pulse.units.load(Ordering::Relaxed);
            let consumed = (end - pos) - chunk.bytes.len();
            pos += consumed;
            if stage == 2 && consumed > 0 && after == before {
                saw_zero_advance_byte_chunk = true;
            }
            if stage == 2 && after > 0 && after < expected_units {
                saw_intermediate_advance = true;
            }
            if matches!(res, ProcessingResult::Complete { .. }) {
                if stage == 0 {
                    let info = inner.basic_info().unwrap().clone();
                    dims = info.size;
                    inner.set_pixel_format(JxlPixelFormat {
                        color_type: JxlColorType::Rgba,
                        color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                        extra_channel_format: vec![None; info.extra_channels.len()],
                    });
                    pixels = vec![0u8; dims.0 * dims.1 * 4];
                    stage = 1;
                } else if stage == 1 {
                    expected_units = inner.current_frame_work_units().unwrap().0;
                    assert!(
                        expected_units > 10,
                        "progressive_ac should have many group passes"
                    );
                    stage = 2;
                } else {
                    break;
                }
            }
        }
        assert_eq!(stage, 2);
        assert!(
            saw_zero_advance_byte_chunk,
            "expected at least one byte-arrival chunk that did not complete a group and reported 0 units"
        );
        assert!(
            saw_intermediate_advance,
            "expected real mid-frame group-pass progress before completion"
        );
        assert_eq!(pulse.units.load(Ordering::Relaxed), expected_units);

        // Verify TimedOut stop reason is preserved through process_with_pulse.
        let bike = crate::util::test::fixture_bytes("bike_web_q85.jxl");
        let trip = CountingPulse {
            units: AtomicU64::new(0),
            polls: AtomicUsize::new(0),
            splits: AtomicUsize::new(0),
            may_report: true,
            trip_on_poll: Some(5),
            reason: enough::StopReason::TimedOut,
        };
        let mut s = bike.as_slice();
        let mut inner = JxlDecoderInner::new(JxlDecoderOptions::default());
        let mut err = None;
        for _ in 0..4 {
            match inner.process_with_pulse(&mut s, None, &trip) {
                Ok(ProcessingResult::Complete { .. }) => {
                    if inner.basic_info().is_some() && inner.current_pixel_format().is_some() {
                        let info = inner.basic_info().unwrap().clone();
                        let (w, h) = info.size;
                        let mut buf = vec![0u8; w * h * 4];
                        let mut bufs = [JxlOutputBuffer::new(&mut buf, h, w * 4)];
                        if let Err(e) = inner.process_with_pulse(&mut s, Some(&mut bufs), &trip) {
                            err = Some(e);
                            break;
                        }
                    }
                }
                Ok(ProcessingResult::NeedsMoreInput { .. }) => break,
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        assert_eq!(
            err.expect("must stop").error().stop_reason(),
            Some(enough::StopReason::TimedOut)
        );
    }

    #[test]
    fn parallel_streaming_batches_refuses_flush_without_threads_feature() {
        use crate::api::{
            JxlColorType, JxlDataFormat, JxlDecoderInner, JxlDecoderOptions, JxlOutputBuffer,
            JxlPixelFormat, StreamingMode,
        };
        use crate::error::{Error, ErrorClass};

        let data = crate::util::test::fixture_bytes("3x3_srgb_lossless.jxl");

        // flush_pixels is refused whenever StreamingMode::ParallelBatches is active.
        let mut inner = JxlDecoderInner::new(
            JxlDecoderOptions::default().with_streaming_mode(StreamingMode::ParallelBatches),
        );
        let mut slice = data.as_slice();
        inner.process(&mut slice, None).unwrap();
        let (w, h) = inner.basic_info().unwrap().size;
        inner.set_pixel_format(JxlPixelFormat {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: vec![],
        });
        inner.process(&mut slice, None).unwrap();
        let mut sentinel = vec![0x5Au8; w * h * 4];
        {
            let mut bufs = [JxlOutputBuffer::new(&mut sentinel, h, w * 4)];
            let err = inner.flush_pixels(&mut bufs).unwrap_err();
            assert!(matches!(
                err.error(),
                Error::ParallelStreamingFlushUnsupported
            ));
            assert_eq!(err.error().kind(), ErrorClass::Unsupported);
        }
        assert!(sentinel.iter().all(|&b| b == 0x5A));
    }

    #[test]
    fn unified_options_pulse_and_with_stop_composition() {
        use std::sync::atomic::AtomicU64;

        struct SharedTracker {
            units: Arc<AtomicU64>,
            polls: Arc<AtomicUsize>,
            trip_on_poll: Option<usize>,
            reason: enough::StopReason,
        }
        impl enough::Stop for SharedTracker {
            fn check(&self) -> std::result::Result<(), enough::StopReason> {
                let n = self.polls.fetch_add(1, Ordering::Relaxed);
                if self.trip_on_poll == Some(n) {
                    return Err(self.reason);
                }
                Ok(())
            }
        }
        impl how_far::Report for SharedTracker {
            fn advance(&self, completed: u64) {
                self.units.fetch_add(completed, Ordering::Relaxed);
            }
            fn may_report(&self) -> bool {
                true
            }
        }
        impl how_far::Pulse for SharedTracker {
            fn split(
                &self,
                _execution: how_far::Execution,
                _parts: &[how_far::PhaseSpec<'_>],
            ) -> std::result::Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
                Err(how_far::PlanError::Unsupported)
            }
        }

        let data = crate::util::test::fixture_bytes("bike_web_q85.jxl");

        // 1. decode_with + options.with_pulse reports real completed (group, pass) work.
        let units = Arc::new(AtomicU64::new(0));
        let polls = Arc::new(AtomicUsize::new(0));
        let img = crate::api::decode_with(
            &data,
            JxlDecoderOptions::default().with_pulse(SharedTracker {
                units: units.clone(),
                polls: polls.clone(),
                trip_on_poll: None,
                reason: enough::StopReason::Cancelled,
            }),
        )
        .unwrap();
        assert!(img.width > 0 && img.height > 0);
        let expected_units = units.load(Ordering::Relaxed);
        assert!(
            expected_units >= 4,
            "expected >= 4 group-passes, got {expected_units}"
        );
        assert!(polls.load(Ordering::Relaxed) >= 4);

        // 1b. decode_with + options.with_pulse honors cancellation with exact StopReason.
        let err = crate::api::decode_with(
            &data,
            JxlDecoderOptions::default().with_pulse(SharedTracker {
                units: Arc::new(AtomicU64::new(0)),
                polls: Arc::new(AtomicUsize::new(0)),
                trip_on_poll: Some(2),
                reason: enough::StopReason::TimedOut,
            }),
        )
        .expect_err("pulse cancellation must abort decode_with");
        assert_eq!(
            err.error().stop_reason(),
            Some(enough::StopReason::TimedOut)
        );

        // 2. with_pulse(tracker).with_stop(stopper) preserves progress AND enforces both stops.
        let units2 = Arc::new(AtomicU64::new(0));
        let polls2 = Arc::new(AtomicUsize::new(0));
        let extra_polls = Arc::new(AtomicUsize::new(0));
        struct CountingOwnedStop {
            polls: Arc<AtomicUsize>,
            trip_on: Option<usize>,
            reason: enough::StopReason,
        }
        impl enough::Stop for CountingOwnedStop {
            fn check(&self) -> std::result::Result<(), enough::StopReason> {
                let n = self.polls.fetch_add(1, Ordering::Relaxed);
                if self.trip_on == Some(n) {
                    return Err(self.reason);
                }
                Ok(())
            }
        }
        let img2 = crate::api::decode_with(
            &data,
            JxlDecoderOptions::default()
                .with_pulse(SharedTracker {
                    units: units2.clone(),
                    polls: polls2.clone(),
                    trip_on_poll: None,
                    reason: enough::StopReason::Cancelled,
                })
                .with_stop(CountingOwnedStop {
                    polls: extra_polls.clone(),
                    trip_on: None,
                    reason: enough::StopReason::TimedOut,
                }),
        )
        .unwrap();
        assert_eq!(img.data, img2.data);
        assert_eq!(units2.load(Ordering::Relaxed), expected_units);
        assert!(polls2.load(Ordering::Relaxed) >= 4);
        assert!(extra_polls.load(Ordering::Relaxed) >= 4);

        // Tripping the chained with_stop reports its exact TimedOut reason.
        let err = crate::api::decode_with(
            &data,
            JxlDecoderOptions::default()
                .with_pulse(SharedTracker {
                    units: Arc::new(AtomicU64::new(0)),
                    polls: Arc::new(AtomicUsize::new(0)),
                    trip_on_poll: None,
                    reason: enough::StopReason::Cancelled,
                })
                .with_stop(CountingOwnedStop {
                    polls: Arc::new(AtomicUsize::new(0)),
                    trip_on: Some(2),
                    reason: enough::StopReason::TimedOut,
                }),
        )
        .expect_err("chained with_stop must trip");
        assert_eq!(
            err.error().stop_reason(),
            Some(enough::StopReason::TimedOut)
        );

        // 2b. Reverse order: with_stop(stopper).with_pulse(tracker) ALSO preserves both!
        let rev_units = Arc::new(AtomicU64::new(0));
        let rev_stop_polls = Arc::new(AtomicUsize::new(0));
        let rev_img = crate::api::decode_with(
            &data,
            JxlDecoderOptions::default()
                .with_stop(CountingOwnedStop {
                    polls: rev_stop_polls.clone(),
                    trip_on: None,
                    reason: enough::StopReason::TimedOut,
                })
                .with_pulse(SharedTracker {
                    units: rev_units.clone(),
                    polls: Arc::new(AtomicUsize::new(0)),
                    trip_on_poll: None,
                    reason: enough::StopReason::Cancelled,
                }),
        )
        .unwrap();
        assert_eq!(img.data, rev_img.data);
        assert_eq!(rev_units.load(Ordering::Relaxed), expected_units);
        assert!(rev_stop_polls.load(Ordering::Relaxed) >= 4);

        let rev_err = crate::api::decode_with(
            &data,
            JxlDecoderOptions::default()
                .with_stop(CountingOwnedStop {
                    polls: Arc::new(AtomicUsize::new(0)),
                    trip_on: Some(2),
                    reason: enough::StopReason::TimedOut,
                })
                .with_pulse(SharedTracker {
                    units: Arc::new(AtomicU64::new(0)),
                    polls: Arc::new(AtomicUsize::new(0)),
                    trip_on_poll: None,
                    reason: enough::StopReason::Cancelled,
                }),
        )
        .expect_err("with_stop followed by with_pulse must preserve earlier stop");
        assert_eq!(
            rev_err.error().stop_reason(),
            Some(enough::StopReason::TimedOut)
        );

        // 3. with_stop(stop1).with_stop(stop2) enforces both stops (and accepts Arc<dyn Stop>).
        let p_a = Arc::new(AtomicUsize::new(0));
        let p_b = Arc::new(AtomicUsize::new(0));
        let err = crate::api::decode_with(
            &data,
            JxlDecoderOptions::default()
                .with_stop(CountingOwnedStop {
                    polls: p_a.clone(),
                    trip_on: None,
                    reason: enough::StopReason::Cancelled,
                })
                .with_stop(Arc::new(CountingOwnedStop {
                    polls: p_b.clone(),
                    trip_on: Some(1),
                    reason: enough::StopReason::TimedOut,
                }) as Arc<dyn enough::Stop>),
        )
        .expect_err("second chained with_stop must trip");
        assert_eq!(
            err.error().stop_reason(),
            Some(enough::StopReason::TimedOut)
        );
        assert!(p_a.load(Ordering::Relaxed) >= 1);
        assert!(p_b.load(Ordering::Relaxed) >= 1);

        // 4. Borrowed non-shareable StopOnly::borrowed and WithStop::borrowed work across
        //    process_with_pulse, flush_pixels_with_pulse, and skip_frame_with_pulse; and
        //    options.with_pulse still receives progress when step pulse is StopOnly::borrowed.
        let retained_units = Arc::new(AtomicU64::new(0));
        let step_stop_polls = AtomicUsize::new(0);
        let step_stop = BorrowedStop {
            polls: &step_stop_polls,
            trip_on: None,
            reason: enough::StopReason::Cancelled,
        };
        let dec = JxlDecoder::<states::Initialized>::new(JxlDecoderOptions::default().with_pulse(
            SharedTracker {
                units: retained_units.clone(),
                polls: Arc::new(AtomicUsize::new(0)),
                trip_on_poll: None,
                reason: enough::StopReason::Cancelled,
            },
        ));
        let mut s = data.as_slice();
        let ProcessingResult::Complete { result: mut dec } = dec
            .process_with_pulse(&mut s, &how_far::StopOnly::borrowed(&step_stop))
            .unwrap()
        else {
            panic!("expected header");
        };
        let (w, h) = dec.basic_info().size;
        let extra = vec![None; dec.basic_info().extra_channels.len()];
        dec.set_pixel_format(JxlPixelFormat {
            color_type: JxlColorType::Rgba,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format: extra,
        });
        let ProcessingResult::Complete { result: mut dec } = dec
            .process_with_pulse(&mut s, &how_far::StopOnly::borrowed(&step_stop))
            .unwrap()
        else {
            panic!("expected frame header");
        };
        // Exercise flush_pixels_with_pulse with borrowed StopOnly (and tripping stop).
        let mut flush_buf = vec![0u8; w * h * 4];
        {
            let mut bufs = [JxlOutputBuffer::new(&mut flush_buf, h, w * 4)];
            let _ = dec
                .flush_pixels_with_pulse(&mut bufs, &how_far::StopOnly::borrowed(&step_stop))
                .unwrap();
        }
        let mut pixels = vec![0u8; w * h * 4];
        let mut bufs = [JxlOutputBuffer::new(&mut pixels, h, w * 4)];
        let ProcessingResult::Complete { .. } = dec
            .process_with_pulse(&mut s, &mut bufs, &how_far::StopOnly::borrowed(&step_stop))
            .unwrap()
        else {
            panic!("expected frame pixels");
        };
        assert_eq!(
            retained_units.load(Ordering::Relaxed),
            expected_units,
            "retained options.pulse must keep receiving progress when step pulse is StopOnly"
        );
        assert!(step_stop_polls.load(Ordering::Relaxed) >= 4);

        // Exercise skip_frame_with_pulse with WithStop::borrowed on animation fixture.
        let anim = crate::util::test::fixture_bytes("animation_seek_sprite_sheets.jxl");
        let skip_polls = AtomicUsize::new(0);
        let skip_stop = BorrowedStop {
            polls: &skip_polls,
            trip_on: Some(1),
            reason: enough::StopReason::TimedOut,
        };
        let mut s = anim.as_slice();
        let dec = JxlDecoder::<states::Initialized>::new(JxlDecoderOptions::default());
        let ProcessingResult::Complete { result: dec } = dec.process(&mut s).unwrap() else {
            panic!("expected anim header");
        };
        let ProcessingResult::Complete { result: dec } = dec.process(&mut s).unwrap() else {
            panic!("expected anim frame header");
        };
        let combined = how_far::WithStop::borrowed(&how_far::NoPulse, &skip_stop);
        let err = dec
            .skip_frame_with_pulse(&mut s, &combined)
            .err()
            .expect("skip_frame_with_pulse must honor borrowed WithStop");
        assert_eq!(
            err.error().stop_reason(),
            Some(enough::StopReason::TimedOut)
        );
    }

    struct ChunkWithEof<'a> {
        bytes: &'a [u8],
        eof: bool,
    }

    impl crate::api::JxlBitstreamInput for ChunkWithEof<'_> {
        fn is_eof(&self) -> bool {
            self.eof
        }
        fn available_bytes(&mut self) -> crate::error::Result<usize> {
            Ok(self.bytes.len())
        }
        fn read(&mut self, bufs: &mut [&mut [u8]]) -> crate::error::Result<usize> {
            let mut total = 0;
            for buf in bufs {
                let n = buf.len().min(self.bytes.len());
                buf[..n].copy_from_slice(&self.bytes[..n]);
                self.bytes = &self.bytes[n..];
                total += n;
            }
            Ok(total)
        }
    }
}
