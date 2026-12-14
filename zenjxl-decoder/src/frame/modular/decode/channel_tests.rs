// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

static PREFIX_TEST_LOCK: Mutex<()> = Mutex::new(());
/// Test-only switch that sends every channel through the regular reader.
pub(super) static DISABLE_CURSOR: AtomicBool = AtomicBool::new(false);
/// Channels decoded through a `CursorSource`.
pub(super) static CURSOR_USES: AtomicUsize = AtomicUsize::new(0);
pub(super) static DISABLE_FUSED: AtomicBool = AtomicBool::new(false);
pub(super) static FUSED_USES: AtomicUsize = AtomicUsize::new(0);
/// Test-only switch that sends weighted-predictor-only channels through
/// the per-sample `decode_one` path instead of `decode_row`.
pub(super) static DISABLE_WP_ROWS: AtomicBool = AtomicBool::new(false);
/// Channels decoded through `WpOnlyLookupConfig420::decode_channel`.
pub(super) static WP_ROWS_USES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static DISABLE_PREFIX_LZ77: Cell<bool> = const { Cell::new(false) };
    static PREFIX_LZ77_USES: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn is_prefix_lz77_disabled() -> bool {
    DISABLE_PREFIX_LZ77.with(Cell::get)
}

pub(super) fn record_prefix_lz77_use() {
    PREFIX_LZ77_USES.with(|uses| uses.set(uses.get() + 1));
}

struct DisablePrefixLz77Guard(bool);

impl DisablePrefixLz77Guard {
    fn new(disabled: bool) -> Self {
        let prev = DISABLE_PREFIX_LZ77.with(|flag| flag.replace(disabled));
        Self(prev)
    }
}

impl Drop for DisablePrefixLz77Guard {
    fn drop(&mut self) {
        DISABLE_PREFIX_LZ77.with(|flag| flag.set(self.0));
    }
}

/// Decodes `data` with the switch off and on and compares the frames.
fn fast_matches_generic(name: &str, data: &[u8], switch: &AtomicBool, uses: &AtomicUsize) {
    use crate::api::decoder::tests::decode;
    let before = uses.load(Ordering::Relaxed);
    let (_, fast) = decode(data, usize::MAX, false, false, None).unwrap();
    assert!(
        uses.load(Ordering::Relaxed) > before,
        "{name}: fast path not used"
    );
    switch.store(true, Ordering::Relaxed);
    let generic = decode(data, usize::MAX, false, false, None);
    switch.store(false, Ordering::Relaxed);
    let (_, generic) = generic.unwrap();
    assert_eq!(fast.len(), generic.len(), "{name}: frame count differs");
    assert_eq!(
        fast[0].len(),
        generic[0].len(),
        "{name}: plane count differs"
    );
    for (plane, (f, g)) in fast[0].iter().zip(&generic[0]).enumerate() {
        assert_eq!(f.size(), g.size(), "{name}: plane {plane} size differs");
        for y in 0..f.size().1 {
            assert_eq!(
                f.row(y).len(),
                g.row(y).len(),
                "{name}: plane {plane} row {y} length differs"
            );
            for (x, (&fv, &gv)) in f.row(y).iter().zip(g.row(y)).enumerate() {
                assert_eq!(
                    fv.to_bits(),
                    gv.to_bits(),
                    "{name}: plane {plane} row {y} sample {x} differs"
                );
            }
        }
    }
}

fn hex_bytes(text: &str) -> Vec<u8> {
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(compact.len() % 2, 0);
    compact
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

#[derive(Default)]
struct TestBitWriter {
    bytes: Vec<u8>,
    bit_pos: u8,
}

impl TestBitWriter {
    fn push_bits(&mut self, value: u64, count: usize) {
        for bit in 0..count {
            if self.bit_pos == 0 {
                self.bytes.push(0);
            }
            if ((value >> bit) & 1) != 0 {
                *self.bytes.last_mut().unwrap() |= 1u8 << self.bit_pos;
            }
            self.bit_pos = (self.bit_pos + 1) & 7;
        }
    }

    fn push_huff_byte(&mut self, value: u8) {
        self.push_bits(u64::from(value.reverse_bits()), 8);
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// Six literals, then a fourteen-sample distance-one copy beginning at
/// row 0, x 6 of an 8x2 channel. Ten copied samples remain in the first
/// channel and four continue into the second channel; twelve literals
/// finish the second channel.
fn row_and_channel_boundary_bitstream() -> Vec<u8> {
    let mut bits = TestBitWriter::default();
    for value in [2, 4, 6, 8, 10, 12] {
        bits.push_huff_byte(value);
    }
    bits.push_huff_byte(251); // LZ77 length token 11: 11 + min_length(3) = 14 samples.
    bits.push_huff_byte(0); // Distance symbol 0: copy the previous residual.
    for value in [20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42] {
        bits.push_huff_byte(value);
    }
    bits.finish()
}

struct SyntheticOutcome {
    planes: Vec<Vec<Vec<i32>>>,
    total_bits_read: usize,
    final_state: String,
}

fn decode_prefix_lz77_synthetic(
    histograms: &crate::entropy_coding::decode::Histograms,
    data: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    use_fast: bool,
) -> SyntheticOutcome {
    use crate::bit_reader::BitReader;
    use crate::entropy_coding::decode::SymbolReader;
    use crate::frame::modular::ModularChannel;
    use crate::frame::modular::decode::specialized_trees::SingleGradientOnly;
    use crate::headers::bit_depth::BitDepth;

    let mut br = BitReader::new(data);
    let mut reader = SymbolReader::new(histograms, &mut br, None).unwrap();
    let bit_depth = BitDepth::integer_samples(8);
    let mut images = Vec::new();
    for _ in 0..channels {
        images.push(ModularChannel::new((width, height), bit_depth).unwrap());
    }

    for channel in &mut images {
        if use_fast {
            assert!(
                super::try_decode_single_gradient_prefix_lz77(
                    channel,
                    0,
                    &mut reader,
                    &mut br,
                    histograms,
                ),
                "expected prefix LZ77 fast path to run"
            );
        } else {
            let mut buffers = [channel];
            super::decode_modular_channel_impl(
                &mut buffers,
                0,
                SingleGradientOnly::for_test(0),
                &mut reader,
                &mut br,
                histograms,
            )
            .unwrap();
        }
    }

    let final_state = match reader.check_final_state(histograms, &mut br) {
        Ok(()) => "ok".to_owned(),
        Err(err) => format!("{:?}", err.error()),
    };
    let planes = images
        .iter()
        .map(|image| {
            let (width, height) = image.data.size();
            (0..height)
                .map(|y| image.data.row(y)[..width].to_vec())
                .collect()
        })
        .collect();
    SyntheticOutcome {
        planes,
        total_bits_read: br.total_bits_read(),
        final_state,
    }
}

fn assert_synthetic_outcomes_equal(
    context: &str,
    fast: &SyntheticOutcome,
    generic: &SyntheticOutcome,
) {
    assert_eq!(fast.planes, generic.planes, "{context}: samples differ");
    assert_eq!(
        fast.total_bits_read, generic.total_bits_read,
        "{context}: bit positions differ"
    );
    assert_eq!(
        fast.final_state, generic.final_state,
        "{context}: final reader states differ"
    );
}

#[test]
fn prefix_lz77_copy_state_crosses_row_and_channel_boundaries() {
    let histograms = crate::entropy_coding::decode::Histograms::lz77_byte_histogram();
    let data = row_and_channel_boundary_bitstream();
    let fast = decode_prefix_lz77_synthetic(&histograms, &data, 8, 2, 2, true);
    let generic = decode_prefix_lz77_synthetic(&histograms, &data, 8, 2, 2, false);
    assert_synthetic_outcomes_equal("row/channel boundary", &fast, &generic);
    assert_eq!(fast.final_state, "ok");
    assert_eq!(fast.total_bits_read, 20 * 8);
}

#[test]
fn prefix_lz77_truncated_input_matches_reader_path() {
    let histograms = crate::entropy_coding::decode::Histograms::lz77_byte_histogram();
    let data = row_and_channel_boundary_bitstream();
    for len in 0..data.len() {
        let truncated = &data[..len];
        let fast = decode_prefix_lz77_synthetic(&histograms, truncated, 8, 2, 2, true);
        let generic = decode_prefix_lz77_synthetic(&histograms, truncated, 8, 2, 2, false);
        assert_synthetic_outcomes_equal(&format!("truncated to {len}"), &fast, &generic);
    }
}

fn assert_error_flag_case(
    name: &str,
    histograms: &crate::entropy_coding::decode::Histograms,
    data: &[u8],
    expected_error: &str,
) {
    let fast = decode_prefix_lz77_synthetic(histograms, data, 8, 1, 1, true);
    let generic = decode_prefix_lz77_synthetic(histograms, data, 8, 1, 1, false);
    assert_synthetic_outcomes_equal(name, &fast, &generic);
    assert!(
        fast.final_state.contains(expected_error),
        "{name}: expected {expected_error}, got {}",
        fast.final_state
    );
}

#[test]
fn prefix_lz77_deferred_error_flags_match_reader_path() {
    use crate::entropy_coding::decode::Histograms;
    use crate::entropy_coding::hybrid_uint::HybridUint;

    let histograms = Histograms::lz77_byte_histogram();
    let mut bits = TestBitWriter::default();
    bits.push_huff_byte(240); // Copy command before the first decoded symbol.
    for _ in 0..7 {
        bits.push_huff_byte(2);
    }
    assert_error_flag_case(
        "unexpected LZ77 repeat",
        &histograms,
        &bits.finish(),
        "UnexpectedLz77Repeat",
    );

    let histograms = Histograms::lz77_byte_histogram_with_configs(
        240,
        3,
        HybridUint::new(0, 0, 0),
        HybridUint::new(8, 0, 0),
    );
    let mut bits = TestBitWriter::default();
    bits.push_huff_byte(100); // Literal hybrid uint requests 99 raw extra bits (99 & 31 = 3).
    bits.push_bits(0x7, 3);
    for _ in 0..7 {
        bits.push_huff_byte(0);
    }
    assert_error_flag_case(
        "integer too large",
        &histograms,
        &bits.finish(),
        "IntegerTooLarge(32)",
    );

    let histograms = Histograms::lz77_byte_histogram_with_configs(
        128,
        3,
        HybridUint::new(8, 0, 0),
        HybridUint::new(0, 0, 0),
    );
    let mut bits = TestBitWriter::default();
    bits.push_huff_byte(0);
    bits.push_huff_byte(160); // Length token 32 requests exactly 31 extra bits.
    bits.push_bits(0x7fff_ffff, 31); // count = u32::MAX; min_length addition overflows.
    for _ in 0..6 {
        bits.push_huff_byte(0);
    }
    assert_error_flag_case(
        "copy length overflow",
        &histograms,
        &bits.finish(),
        "ArithmeticOverflow",
    );
}

fn decode_sequential_f32(data: &[u8]) -> Vec<Vec<crate::image::Image<f32>>> {
    use crate::api::{
        JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer, JxlPixelFormat,
        ProcessingResult, states,
    };
    use crate::image::{Image, Rect};

    let mut options = JxlDecoderOptions::default().with_parallel(false);
    options.limits.max_memory_bytes = None;
    let mut input = data;
    let ProcessingResult::Complete {
        result: mut decoder,
    } = JxlDecoder::<states::Initialized>::new(options)
        .process(&mut input)
        .unwrap()
    else {
        panic!("unexpected NeedsMoreInput while reading image info");
    };
    let (width, height) = decoder.basic_info().size;
    let default_format = decoder.current_pixel_format();
    let format = JxlPixelFormat {
        color_type: default_format.color_type,
        color_data_format: Some(JxlDataFormat::f32()),
        extra_channel_format: default_format
            .extra_channel_format
            .iter()
            .map(|_| Some(JxlDataFormat::f32()))
            .collect(),
    };
    let num_channels = format.color_type.samples_per_pixel();
    let num_extra = format.extra_channel_format.len();
    decoder.set_pixel_format(format);

    let mut frames = Vec::new();
    loop {
        let ProcessingResult::Complete { result: decoder_fi } =
            decoder.process(&mut input).unwrap()
        else {
            panic!("unexpected NeedsMoreInput while reading frame info");
        };
        let mut planes =
            vec![Image::new_with_value((width * num_channels, height), f32::NAN).unwrap()];
        for _ in 0..num_extra {
            planes.push(Image::new_with_value((width, height), f32::NAN).unwrap());
        }
        let mut output_bufs: Vec<JxlOutputBuffer<'_>> = planes
            .iter_mut()
            .map(|img| {
                let rect = Rect {
                    size: img.size(),
                    origin: (0, 0),
                };
                JxlOutputBuffer::from_image_rect_mut(img.get_rect_mut(rect).into_raw())
            })
            .collect();
        let ProcessingResult::Complete { result: next } =
            decoder_fi.process(&mut input, &mut output_bufs).unwrap()
        else {
            panic!("unexpected NeedsMoreInput while decoding frame");
        };
        for plane in &planes {
            for y in 0..plane.size().1 {
                for (x, &v) in plane.row(y).iter().enumerate() {
                    assert!(!v.is_nan(), "NaN at ({x}, {y})");
                }
            }
        }
        frames.push(planes);
        if !next.has_more_frames() {
            break;
        }
        decoder = next;
    }
    frames
}

/// jixel `Speed::Fast` + `DecodingSpeed::Fastest` lossless (128x64
/// RGB8): prefix codes, non-RLE LZ77, and one Gradient leaf per channel.
/// The dedicated row loop must match the generic LZ77 reader exactly.
#[test]
fn prefix_lz77_single_gradient_matches_reader_path() {
    let data = hex_bytes(include_str!(
        "../../../../tests/testdata/prefix_lz77_fastds0.jxl.hex"
    ));
    let (fast, fast_uses) = {
        let _guard = DisablePrefixLz77Guard::new(false);
        PREFIX_LZ77_USES.with(|uses| uses.set(0));
        let decoded = decode_sequential_f32(&data);
        (decoded, PREFIX_LZ77_USES.with(Cell::get))
    };
    assert!(
        fast_uses > 0,
        "prefix_lz77_fastds0: fast path was not exercised"
    );
    let (generic, generic_uses) = {
        let _guard = DisablePrefixLz77Guard::new(true);
        PREFIX_LZ77_USES.with(|uses| uses.set(0));
        let decoded = decode_sequential_f32(&data);
        (decoded, PREFIX_LZ77_USES.with(Cell::get))
    };
    assert_eq!(
        generic_uses, 0,
        "prefix_lz77_fastds0: fast path ran while disabled"
    );
    assert_eq!(
        fast.len(),
        generic.len(),
        "prefix_lz77_fastds0: frame count differs"
    );
    for (frame_idx, (fast_planes, generic_planes)) in fast.iter().zip(&generic).enumerate() {
        assert_eq!(
            fast_planes.len(),
            generic_planes.len(),
            "prefix_lz77_fastds0: frame {frame_idx} plane count differs"
        );
        for (plane, (f, g)) in fast_planes.iter().zip(generic_planes).enumerate() {
            assert_eq!(
                f.size(),
                g.size(),
                "prefix_lz77_fastds0: frame {frame_idx} plane {plane} size differs"
            );
            for y in 0..f.size().1 {
                assert_eq!(
                    f.row(y).len(),
                    g.row(y).len(),
                    "prefix_lz77_fastds0: frame {frame_idx} plane {plane} row {y} length differs"
                );
                for (x, (&fv, &gv)) in f.row(y).iter().zip(g.row(y)).enumerate() {
                    assert_eq!(
                        fv.to_bits(),
                        gv.to_bits(),
                        "prefix_lz77_fastds0: frame {frame_idx} plane {plane} row {y} sample {x} differs"
                    );
                }
            }
        }
    }
}

/// libjxl v0.12 files whose VarDCT DC uses the weighted-predictor-only
/// tree: JPEG transcodes with 4/2/0 configs (photo crops, q40: 768x512
/// 4:2:0 and 512x384 4:4:4) and `cjxl -d 3 -e 7` with other configs
/// (512x384). `decode_row` must match the per-sample path.
#[test]
fn wp_rows_match_per_sample_path() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/testdata/wp-rows");
    for name in ["jpeg420.jxl", "jpeg444.jxl", "d3e7.jxl"] {
        let data = std::fs::read(dir.join(name)).unwrap();
        fast_matches_generic(name, &data, &DISABLE_WP_ROWS, &WP_ROWS_USES);
    }
}

#[test]
fn fused_prefix_matches_plain_cursor() {
    let _lock = PREFIX_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/testdata/plain-cursor");
    for name in ["gradient_rgb8.jxl", "gradient_gray16.jxl"] {
        let data = std::fs::read(dir.join(name)).unwrap();
        fast_matches_generic(name, &data, &DISABLE_FUSED, &FUSED_USES);
    }
}

/// jxl-encoder single-leaf lossless files (prefix codes, no LZ77):
/// Gradient leaves (`--fast-decode`, 200x96 RGB8 and 272x96 16-bit
/// gray, two groups across) and a Zero leaf (`-P 0`, 104x36). Each section's
/// last samples go through the regular reader. Output must match the
/// regular reader's exactly.
#[test]
fn plain_cursor_matches_reader_path() {
    use crate::api::decoder::tests::decode;
    let _lock = PREFIX_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/testdata/plain-cursor");
    for name in ["gradient_rgb8.jxl", "gradient_gray16.jxl", "zero_rgb8.jxl"] {
        let data = std::fs::read(dir.join(name)).unwrap();
        let before = CURSOR_USES.load(Ordering::Relaxed);
        DISABLE_FUSED.store(true, Ordering::Relaxed);
        let fast = decode(&data, usize::MAX, false, false, None);
        DISABLE_FUSED.store(false, Ordering::Relaxed);
        let (_, fast) = fast.unwrap();
        assert!(
            CURSOR_USES.load(Ordering::Relaxed) > before,
            "{name}: cursor not used"
        );
        DISABLE_CURSOR.store(true, Ordering::Relaxed);
        let generic = decode(&data, usize::MAX, false, false, None);
        DISABLE_CURSOR.store(false, Ordering::Relaxed);
        let (_, generic) = generic.unwrap();
        assert_eq!(fast.len(), generic.len());
        for (f, g) in fast[0].iter().zip(&generic[0]) {
            assert_eq!(f.size(), g.size());
            for y in 0..f.size().1 {
                assert!(f.row(y) == g.row(y), "{name}: row {y} differs");
            }
        }
    }
}
