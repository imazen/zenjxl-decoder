// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Concurrency correctness tests.
//!
//! These tests decode images both single-threaded and multi-threaded,
//! then compare pixel output for exact equality. Any difference indicates
//! a data race or thread-safety bug in the parallel decode path.

#[cfg(all(test, feature = "threads"))]
mod tests {
    use crate::api::{
        JxlColorType, JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer,
        JxlPixelFormat, ProcessingResult, states,
    };
    use crate::image::{Image, Rect};

    /// Decode a JXL file to u8 pixels with the given parallel setting.
    fn decode_with_parallel(
        data: &[u8],
        parallel: bool,
    ) -> Result<(usize, usize, usize, Vec<u8>), String> {
        decode_with_parallel_chunked(data, parallel, usize::MAX)
    }

    /// Like [`decode_with_parallel`], but hands the decoder at most
    /// `chunk` bytes per `process` call, so a parallel decode goes through
    /// the incremental path (groups arrive in several batches; cross-batch
    /// borders and the final re-render are exercised).
    fn decode_with_parallel_chunked(
        data: &[u8],
        parallel: bool,
        chunk: usize,
    ) -> Result<(usize, usize, usize, Vec<u8>), String> {
        decode_with_parallel_chunked_mode(data, parallel, false, chunk)
    }

    fn decode_with_parallel_chunked_mode(
        data: &[u8],
        parallel: bool,
        parallel_streaming_batches: bool,
        chunk: usize,
    ) -> Result<(usize, usize, usize, Vec<u8>), String> {
        // `input` is the not-yet-consumed remainder; `window` is what the
        // decoder may see in the current call.
        let mut input = data;
        macro_rules! window {
            () => {
                &input[..chunk.min(input.len())]
            };
        }
        macro_rules! consumed {
            ($w:expr) => {{
                let left = $w.len();
                let before = chunk.min(input.len());
                input = &input[before - left..];
            }};
        }

        let mode = if parallel_streaming_batches {
            crate::api::StreamingMode::ParallelBatches
        } else {
            crate::api::StreamingMode::Incremental
        };
        #[cfg(feature = "cms")]
        let options = JxlDecoderOptions::default()
            .with_cms(Box::new(crate::api::Lcms::new()))
            .with_parallel(parallel)
            .with_streaming_mode(mode);
        #[cfg(not(feature = "cms"))]
        let options = JxlDecoderOptions::default()
            .with_parallel(parallel)
            .with_streaming_mode(mode);

        // Exercise pixel parity for both Level 5 and Level 10 fixtures.
        let mut options = options;
        options.limits.max_codestream_level = crate::api::JxlCodestreamLevel::Level10;
        let mut decoder = JxlDecoder::<states::Initialized>::new(options);

        // Advance to image info
        let mut decoder = loop {
            let mut w = window!();
            let r = decoder.process(&mut w);
            consumed!(w);
            match r {
                Ok(ProcessingResult::Complete { result }) => break result,
                Ok(ProcessingResult::NeedsMoreInput { fallback, .. }) => {
                    if input.is_empty() {
                        return Err("Unexpected end of input during header".into());
                    }
                    decoder = fallback;
                }
                Err(e) => return Err(format!("Header decode error: {:?}", e)),
            }
        };

        let basic_info = decoder.basic_info().clone();
        let (width, height) = basic_info.size;

        let default_format = decoder.current_pixel_format();
        let is_grayscale = matches!(
            default_format.color_type,
            JxlColorType::Grayscale | JxlColorType::GrayscaleAlpha
        );

        let has_alpha = basic_info.extra_channels.iter().any(|ec| {
            matches!(
                ec.ec_type,
                crate::headers::extra_channels::ExtraChannel::Alpha
            )
        });

        let (color_type, channels) = match (is_grayscale, has_alpha) {
            (true, true) => (JxlColorType::GrayscaleAlpha, 2),
            (true, false) => (JxlColorType::Grayscale, 1),
            (false, true) => (JxlColorType::Rgba, 4),
            (false, false) => (JxlColorType::Rgb, 3),
        };

        let num_extra_channels = basic_info.extra_channels.len();
        let extra_channel_format = vec![None; num_extra_channels];
        let pixel_format = JxlPixelFormat {
            color_type,
            color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
            extra_channel_format,
        };
        decoder.set_pixel_format(pixel_format);

        // Advance to frame info
        let mut decoder = loop {
            let mut w = window!();
            let r = decoder.process(&mut w);
            consumed!(w);
            match r {
                Ok(ProcessingResult::Complete { result }) => break result,
                Ok(ProcessingResult::NeedsMoreInput { fallback, .. }) => {
                    if input.is_empty() {
                        return Err("Unexpected end of input before frame".into());
                    }
                    decoder = fallback;
                }
                Err(e) => return Err(format!("Frame info decode error: {:?}", e)),
            }
        };

        // Create output buffer
        let mut output_image = Image::<u8>::new((width * channels, height))
            .map_err(|e| format!("Buffer error: {:?}", e))?;

        let mut buffers = vec![JxlOutputBuffer::from_image_rect_mut(
            output_image
                .get_rect_mut(Rect {
                    origin: (0, 0),
                    size: (width * channels, height),
                })
                .into_raw(),
        )];

        // Decode frame pixels
        loop {
            let mut w = window!();
            let r = decoder.process(&mut w, &mut buffers);
            consumed!(w);
            match r {
                Ok(ProcessingResult::Complete { .. }) => break,
                Ok(ProcessingResult::NeedsMoreInput { fallback, .. }) => {
                    if input.is_empty() {
                        return Err("Unexpected end of input during frame".into());
                    }
                    decoder = fallback;
                }
                Err(e) => return Err(format!("Frame decode error: {:?}", e)),
            }
        }

        let mut pixels = Vec::with_capacity(width * height * channels);
        for y in 0..height {
            pixels.extend_from_slice(output_image.row(y));
        }

        Ok((width, height, channels, pixels))
    }

    /// Compare serial and parallel decode outputs for a test image.
    /// Asserts pixel-exact equality.
    fn assert_serial_parallel_parity(name: &str, data: &[u8]) {
        let (w1, h1, c1, serial) =
            decode_with_parallel(data, false).unwrap_or_else(|e| panic!("{name} serial: {e}"));
        let (w2, h2, c2, parallel) =
            decode_with_parallel(data, true).unwrap_or_else(|e| panic!("{name} parallel: {e}"));

        assert_eq!((w1, h1, c1), (w2, h2, c2), "{name}: dimension mismatch");
        assert_eq!(
            serial.len(),
            parallel.len(),
            "{name}: buffer length mismatch"
        );

        if serial != parallel {
            // Find first differing pixel for diagnostics
            let mut first_diff = None;
            for (i, (s, p)) in serial.iter().zip(parallel.iter()).enumerate() {
                if s != p {
                    let pixel_idx = i / c1;
                    let channel = i % c1;
                    let x = pixel_idx % w1;
                    let y = pixel_idx / w1;
                    first_diff = Some((x, y, channel, *s, *p));
                    break;
                }
            }

            let diff_count = serial
                .iter()
                .zip(parallel.iter())
                .filter(|(s, p)| s != p)
                .count();

            let (x, y, ch, sv, pv) = first_diff.unwrap();
            panic!(
                "{name}: serial/parallel mismatch! {diff_count} differing values. \
                 First at ({x},{y}) ch={ch}: serial={sv}, parallel={pv}"
            );
        }
    }

    fn test_image(name: &str) -> Vec<u8> {
        let path = format!("{}/resources/test/{name}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read(&path).unwrap_or_else(|e| panic!("Failed to read {path}: {e}"))
    }

    // -- Single-group images (baseline: parallel path should be no-op) --

    #[test]
    fn serial_parallel_parity_basic() {
        assert_serial_parallel_parity("basic", &test_image("basic.jxl"));
    }

    #[test]
    fn serial_parallel_parity_3x3_lossless() {
        assert_serial_parallel_parity("3x3_lossless", &test_image("3x3_srgb_lossless.jxl"));
    }

    #[test]
    fn serial_parallel_parity_3x3_lossy() {
        assert_serial_parallel_parity("3x3_lossy", &test_image("3x3_srgb_lossy.jxl"));
    }

    // -- Multi-group images (these actually exercise the parallel path) --

    #[test]
    fn serial_parallel_parity_bike_q75() {
        assert_serial_parallel_parity("bike_q75", &test_image("bike_web_q75.jxl"));
    }

    #[test]
    fn serial_parallel_parity_bike_q85() {
        assert_serial_parallel_parity("bike_q85", &test_image("bike_web_q85.jxl"));
    }

    #[test]
    fn serial_parallel_parity_cafe() {
        assert_serial_parallel_parity("cafe", &test_image("cafe_web_q80.jxl"));
    }

    #[test]
    fn serial_parallel_parity_bicycles() {
        assert_serial_parallel_parity("bicycles", &test_image("bicycles_web_q85.jxl"));
    }

    // -- Images with noise/splines (complex rendering) --

    #[test]
    fn serial_parallel_parity_noise() {
        assert_serial_parallel_parity("noise", &test_image("8x8_noise.jxl"));
    }

    #[test]
    fn serial_parallel_parity_noise_spline() {
        assert_serial_parallel_parity(
            "noise_spline",
            &test_image("multiple_layers_noise_spline.jxl"),
        );
    }

    // -- Modular images --

    #[test]
    fn serial_parallel_parity_grayscale_modular() {
        assert_serial_parallel_parity(
            "grayscale_modular",
            &test_image("grayscale_patches_modular.jxl"),
        );
    }

    #[test]
    fn serial_parallel_parity_grayscale_var_dct() {
        assert_serial_parallel_parity(
            "grayscale_var_dct",
            &test_image("grayscale_patches_var_dct.jxl"),
        );
    }

    // -- Multi-frame / layered images --

    #[test]
    fn serial_parallel_parity_spline_first_frame() {
        assert_serial_parallel_parity(
            "spline_first_frame",
            &test_image("spline_on_first_frame.jxl"),
        );
    }

    // -- Large multi-group images (4K) --

    #[test]
    fn serial_parallel_parity_city_4k() {
        assert_serial_parallel_parity("city_4k", &test_image("city_4k_q75.jxl"));
    }

    #[test]
    fn serial_parallel_parity_forest_4k() {
        assert_serial_parallel_parity("forest_4k", &test_image("forest_4k_q90.jxl"));
    }

    // -- Images with extra channels --

    #[test]
    fn serial_parallel_parity_extra_channels() {
        assert_serial_parallel_parity("extra_channels", &test_image("extra_channels.jxl"));
    }

    #[test]
    fn serial_parallel_parity_3x3a_lossless() {
        assert_serial_parallel_parity("3x3a_lossless", &test_image("3x3a_srgb_lossless.jxl"));
    }

    // -- Progressive images --

    #[test]
    fn serial_parallel_parity_progressive() {
        assert_serial_parallel_parity("progressive", &test_image("progressive_ac.jxl"));
    }

    // -- Orientation images --

    #[test]
    fn serial_parallel_parity_orientation_rotate() {
        assert_serial_parallel_parity(
            "orientation_rotate",
            &test_image("orientation6_rotate_90_cw.jxl"),
        );
    }

    // -- With ICC profile --

    #[test]
    fn serial_parallel_parity_with_icc() {
        assert_serial_parallel_parity("with_icc", &test_image("with_icc.jxl"));
    }

    // -- Stress test: decode same image many times in parallel threads --

    #[test]
    fn parallel_determinism_repeated() {
        let data = test_image("bike_web_q85.jxl");

        // Decode once as reference (serial)
        let (w, h, c, reference) = decode_with_parallel(&data, false).unwrap();

        // Decode 8 times in parallel
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let data = data.clone();
                std::thread::spawn(move || decode_with_parallel(&data, true))
            })
            .collect();

        for (i, handle) in handles.into_iter().enumerate() {
            let (w2, h2, c2, pixels) = handle
                .join()
                .unwrap()
                .unwrap_or_else(|e| panic!("Thread {i}: {e}"));
            assert_eq!((w, h, c), (w2, h2, c2), "Thread {i}: dimension mismatch");
            assert_eq!(
                reference, pixels,
                "Thread {i}: pixel mismatch vs serial reference"
            );
        }
    }
    /// Fixtures with the features whose parallel rendering has cross-group
    /// state: EPF/gaborish borders, chroma subsampling with several LF
    /// groups, noise, patches, splines, upsampling, blending / extra
    /// channels, orientation, spot colours, and the modular transforms.
    /// The 4K fixtures are left to the default-pool parity tests above.
    fn thread_sweep_corpus() -> Vec<(&'static str, Vec<u8>)> {
        [
            "multiple_lf_420.jxl",
            "test_600x600_422_libjxl.jxl",
            "bike_web_q85.jxl",
            "cafe_web_q80.jxl",
            "green_queen_vardct_e3.jxl",
            "green_queen_modular_e3.jxl",
            "issue772_blendbug.jxl",
            "oddsize_ups.jxl",
            "squeeze_edge.jxl",
            "squeeze_alpha.jxl",
            "upsampled_alpha.jxl",
            "splines.jxl",
            "8x8_noise.jxl",
            "multiple_layers_noise_spline.jxl",
            "grayscale_patches_var_dct.jxl",
            "grayscale_patches_modular.jxl",
            "conformance_test_images/patches.jxl",
            "conformance_test_images/upsampling.jxl",
            "conformance_test_images/noise.jxl",
            "conformance_test_images/spot.jxl",
            "conformance_test_images/alpha_triangles.jxl",
            "conformance_test_images/cmyk_layers.jxl",
            "conformance_test_images/bench_oriented_brg.jxl",
            "conformance_test_images/grayscale_public_university.jxl",
            "conformance_test_images/lossless_pfm.jxl",
        ]
        .into_iter()
        .map(|name| (name, test_image(name)))
        .collect()
    }

    /// Parallel decode must not depend on the rayon pool size: each size
    /// changes how groups are split into leaves (and so which thread renders
    /// which group, how many render contexts exist, ...).
    #[test]
    fn serial_parallel_parity_across_thread_counts_corpus() {
        let pools: Vec<_> = [1usize, 2, 3, 5, 8]
            .into_iter()
            .map(|n| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .unwrap()
            })
            .collect();
        for (name, data) in &thread_sweep_corpus() {
            let (w, h, c, serial) =
                decode_with_parallel(data, false).unwrap_or_else(|e| panic!("{name} serial: {e}"));
            for pool in &pools {
                let (w2, h2, c2, parallel) = pool
                    .install(|| decode_with_parallel(data, true))
                    .unwrap_or_else(|e| panic!("{name} parallel: {e}"));
                assert_eq!((w, h, c), (w2, h2, c2), "{name}: dimension mismatch");
                let diff = serial.iter().zip(&parallel).filter(|(a, b)| a != b).count();
                assert_eq!(
                    diff,
                    0,
                    "{name}, {}-thread pool: {diff} of {} samples differ from the serial decode",
                    pool.current_num_threads(),
                    serial.len()
                );
            }
        }
    }

    /// Parallel decode with the input arriving in pieces takes the
    /// incremental path of `decode_groups_parallel`: groups are decoded in
    /// several batches, borders at batch boundaries are only partially
    /// ready, and a final full-readiness re-render corrects them. Every
    /// chunk size must give the one-shot serial pixels.
    #[test]
    fn chunked_parallel_decode_matches_serial() {
        for (name, data) in &thread_sweep_corpus() {
            let (w, h, c, serial) =
                decode_with_parallel(data, false).unwrap_or_else(|e| panic!("{name} serial: {e}"));
            for chunk in [777usize, 4096, 30_000] {
                if chunk >= data.len() {
                    continue;
                }
                let (w2, h2, c2, parallel) = decode_with_parallel_chunked(data, true, chunk)
                    .unwrap_or_else(|e| panic!("{name} parallel chunk {chunk}: {e}"));
                assert_eq!((w, h, c), (w2, h2, c2), "{name}: dimension mismatch");
                let diff = serial.iter().zip(&parallel).filter(|(a, b)| a != b).count();
                assert_eq!(
                    diff,
                    0,
                    "{name}, chunk {chunk}: {diff} of {} samples differ from the one-shot \
                     serial decode",
                    serial.len()
                );
            }
        }
    }

    /// Modular palette transforms are applied after all groups are decoded,
    /// one channel at a time across a whole group row (`AverageAll` /
    /// `Weighted` predictors) or group (the other predictors). The per-channel
    /// work is independent and runs on the rayon pool when `parallel` is set,
    /// so the result must not depend on the pool size.
    ///
    /// - `delta_palette.jxl`: implicit delta palette, `AverageAll` predictor
    ///   (full-row path), 555x751 = 3x3 groups;
    /// - the same bitstream with the predictor patched to `Weighted` (the
    ///   weighted-predictor full-row path with state carried across group
    ///   rows, see `modular_palette.rs`);
    /// - `issue648_palette0.jxl`, `sunset_logo.jxl`, `lz77_flower.jxl`:
    ///   regular (non-delta) palettes.
    #[test]
    fn serial_parallel_parity_palette_across_thread_counts() {
        let cases = [
            (
                "delta_palette",
                test_image("conformance_test_images/delta_palette.jxl"),
            ),
            (
                "delta_palette+weighted",
                crate::tests::modular_palette::delta_palette_with_weighted_predictor(),
            ),
            ("issue648_palette0", test_image("issue648_palette0.jxl")),
            (
                "sunset_logo",
                test_image("conformance_test_images/sunset_logo.jxl"),
            ),
            (
                "lz77_flower",
                test_image("conformance_test_images/lz77_flower.jxl"),
            ),
        ];
        for (name, data) in &cases {
            let (w, h, c, serial) = decode_with_parallel(data, false).unwrap();
            for threads in [1usize, 2, 3, 4, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let (w2, h2, c2, parallel) =
                    pool.install(|| decode_with_parallel(data, true)).unwrap();
                assert_eq!((w, h, c), (w2, h2, c2), "{name}: dimension mismatch");
                let diff = serial.iter().zip(&parallel).filter(|(a, b)| a != b).count();
                assert_eq!(
                    diff,
                    0,
                    "{name}, {threads}-thread pool: {diff} of {} samples differ from the \
                     serial decode",
                    serial.len()
                );
            }
        }
    }

    /// Parallel decode with a CMS stage must not depend on the thread count.
    ///
    /// `CmsStage` hands one transformer to every render context. Contexts
    /// were created once per rayon *leaf* (`try_for_each_init` /
    /// `map_init`), and transformers were popped from a pool sized
    /// `current_num_threads() + 2` and never returned; with more leaves than
    /// that, the extra contexts had no transformer and `process_row_chunk`
    /// silently passed pixels through untransformed. A 4096x2519 ACEScg-tagged
    /// photo decoded with 2 threads had 157 of 160 groups wrong.
    ///
    /// The fixture is 520x280 (3x2 groups) with an ICC-only (ACEScg) profile,
    /// so the pipeline contains a real ICC -> sRGB CMS stage. Each pool size
    /// gets its own rayon pool so the leaf count is reproducible.
    #[cfg(feature = "cms")]
    #[test]
    fn serial_parallel_parity_icc_cms_across_thread_counts() {
        let path = format!(
            "{}/tests/testdata/parallel-cms/icc_aces_520x280_d5.jxl",
            env!("CARGO_MANIFEST_DIR")
        );
        let data = std::fs::read(&path).unwrap();
        let (w, h, c, serial) = decode_with_parallel(&data, false).unwrap();
        assert_eq!((w, h), (520, 280));
        for threads in [1usize, 2, 3, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let (w2, h2, c2, parallel) =
                pool.install(|| decode_with_parallel(&data, true)).unwrap();
            assert_eq!((w, h, c), (w2, h2, c2));
            let diff = serial.iter().zip(&parallel).filter(|(a, b)| a != b).count();
            assert_eq!(
                diff,
                0,
                "{threads}-thread pool: {diff} of {} samples differ from the serial decode \
                 (CMS transform skipped on some tiles)",
                serial.len()
            );
        }
    }

    /// Opt-in `parallel_streaming_batches` batches single-pass multi-group HF
    /// sections across streaming chunks while preserving bit-exact parity with
    /// sequential one-shot decode (including bordered VarDCT, borderless inline
    /// Modular, and multi-pass progressive streams that remain unbatched).
    #[test]
    fn parallel_streaming_batches_matches_serial_corpus() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let mut cases = thread_sweep_corpus();
        cases.push(("bike_web_q85.jxl", test_image("bike_web_q85.jxl")));
        cases.push(("progressive_ac.jxl", test_image("progressive_ac.jxl")));

        for (name, data) in &cases {
            let (w, h, c, serial) =
                decode_with_parallel(data, false).unwrap_or_else(|e| panic!("{name} serial: {e}"));
            for chunk in [777usize, 4096, 16_384] {
                if chunk >= data.len() {
                    continue;
                }
                let (w2, h2, c2, batched) = pool
                    .install(|| decode_with_parallel_chunked_mode(data, true, true, chunk))
                    .unwrap_or_else(|e| panic!("{name} batched chunk {chunk}: {e}"));
                assert_eq!((w, h, c), (w2, h2, c2), "{name}: dimension mismatch");
                let diff = serial.iter().zip(&batched).filter(|(a, b)| a != b).count();
                assert_eq!(
                    diff,
                    0,
                    "{name}, chunk {chunk}: {diff} of {} samples differ from serial decode",
                    serial.len()
                );
            }
        }
    }

    /// Combined `parallel_streaming_batches` + `process_with_pulse`:
    /// - reports exact `num_groups * num_passes` work units across streaming
    ///   batches (and zero advance when held-back bytes haven't decoded a group),
    /// - produces bit-exact pixels against sequential decode,
    /// - preserves `StopReason::TimedOut` when tripped mid-batch.
    #[test]
    fn parallel_streaming_batches_reports_exact_pulse_units_and_timeout() {
        use crate::api::JxlDecoderInner;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

        struct CountingPulse {
            advanced: AtomicU64,
            trip_after: u64,
            tripped: AtomicBool,
        }

        impl enough::Stop for CountingPulse {
            fn check(&self) -> Result<(), enough::StopReason> {
                if self.tripped.load(Ordering::Acquire) {
                    Err(enough::StopReason::TimedOut)
                } else {
                    Ok(())
                }
            }

            fn may_stop(&self) -> bool {
                true
            }
        }

        impl how_far::Report for CountingPulse {
            fn advance(&self, delta: u64) {
                let prev = self.advanced.fetch_add(delta, Ordering::AcqRel);
                if self.trip_after > 0 && prev + delta >= self.trip_after {
                    self.tripped.store(true, Ordering::Release);
                }
            }

            fn may_report(&self) -> bool {
                true
            }
        }

        impl how_far::Pulse for CountingPulse {
            fn split(
                &self,
                _execution: how_far::Execution,
                _parts: &[how_far::PhaseSpec<'_>],
            ) -> std::result::Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
                Err(how_far::PlanError::Unsupported)
            }
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();

        let fixtures = [
            ("cafe_web_q80.jxl", test_image("cafe_web_q80.jxl")),
            (
                "green_queen_modular_e3.jxl",
                test_image("green_queen_modular_e3.jxl"),
            ),
        ];

        for (name, data) in &fixtures {
            let (w_ref, h_ref, c_ref, serial) =
                decode_with_parallel(data, false).unwrap_or_else(|e| panic!("{name} serial: {e}"));

            let (w, h, c, pixels, expected_units, reported_units) = pool.install(|| {
                #[cfg(feature = "cms")]
                let mut opts = JxlDecoderOptions::default()
                    .with_cms(Box::new(crate::api::Lcms::new()))
                    .with_parallel(true);
                #[cfg(not(feature = "cms"))]
                let mut opts = JxlDecoderOptions::default().with_parallel(true);
                opts.limits.max_codestream_level = crate::api::JxlCodestreamLevel::Level10;

                let mut inner = JxlDecoderInner::new(opts);
                // Exercise runtime setter as well as options builder.
                inner.set_streaming_mode(crate::api::StreamingMode::ParallelBatches);
                assert_eq!(
                    inner.streaming_mode(),
                    crate::api::StreamingMode::ParallelBatches
                );

                let pulse = CountingPulse {
                    advanced: AtomicU64::new(0),
                    trip_after: 0,
                    tripped: AtomicBool::new(false),
                };

                let chunk = 4096usize;
                let mut offset = 0usize;

                // Advance to image info.
                while inner.basic_info().is_none() {
                    let end = (offset + chunk).min(data.len());
                    let mut slice = &data[offset..end];
                    let before = slice.len();
                    let _ = inner.process_with_pulse(&mut slice, None, &pulse).unwrap();
                    offset += before - slice.len();
                    assert_eq!(
                        pulse.advanced.load(Ordering::Acquire),
                        0,
                        "{name}: header bytes must not report decoded group units"
                    );
                }

                let basic_info = inner.basic_info().unwrap().clone();
                let (w, h) = basic_info.size;
                let default_fmt = inner.current_pixel_format().unwrap();
                let is_gray = matches!(
                    default_fmt.color_type,
                    JxlColorType::Grayscale | JxlColorType::GrayscaleAlpha
                );
                let has_alpha = basic_info.extra_channels.iter().any(|ec| {
                    matches!(
                        ec.ec_type,
                        crate::headers::extra_channels::ExtraChannel::Alpha
                    )
                });
                let (color_type, c) = match (is_gray, has_alpha) {
                    (true, true) => (JxlColorType::GrayscaleAlpha, 2),
                    (true, false) => (JxlColorType::Grayscale, 1),
                    (false, true) => (JxlColorType::Rgba, 4),
                    (false, false) => (JxlColorType::Rgb, 3),
                };
                inner.set_pixel_format(JxlPixelFormat {
                    color_type,
                    color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                    extra_channel_format: vec![None; basic_info.extra_channels.len()],
                });

                // Advance to frame header.
                while inner.frame_header().is_none() {
                    let end = (offset + chunk).min(data.len());
                    let mut slice = &data[offset..end];
                    let before = slice.len();
                    let _ = inner.process_with_pulse(&mut slice, None, &pulse).unwrap();
                    offset += before - slice.len();
                }
                let (expected_units, _) = inner
                    .current_frame_work_units()
                    .expect("frame work units after frame header");
                assert!(
                    expected_units > 1,
                    "{name}: fixture should have multiple groups"
                );
                assert_eq!(
                    pulse.advanced.load(Ordering::Acquire),
                    0,
                    "{name}: frame header must not report decoded group units"
                );

                let mut out_img = Image::<u8>::new((w * c, h)).unwrap();
                let mut bufs = vec![JxlOutputBuffer::from_image_rect_mut(
                    out_img
                        .get_rect_mut(Rect {
                            origin: (0, 0),
                            size: (w * c, h),
                        })
                        .into_raw(),
                )];

                loop {
                    let end = (offset + chunk).min(data.len());
                    let mut slice = &data[offset..end];
                    let before = slice.len();
                    let res = inner
                        .process_with_pulse(&mut slice, Some(&mut bufs), &pulse)
                        .unwrap();
                    offset += before - slice.len();
                    match res {
                        ProcessingResult::Complete { .. } => break,
                        ProcessingResult::NeedsMoreInput { .. } => {
                            assert!(offset < data.len(), "{name}: unexpected EOF");
                        }
                    }
                }

                let mut pixels = Vec::with_capacity(w * h * c);
                for y in 0..h {
                    pixels.extend_from_slice(out_img.row(y));
                }
                (
                    w,
                    h,
                    c,
                    pixels,
                    expected_units,
                    pulse.advanced.load(Ordering::Acquire),
                )
            });

            assert_eq!((w, h, c), (w_ref, h_ref, c_ref));
            assert_eq!(pixels, serial, "{name}: pixel mismatch with serial decode");
            assert_eq!(
                reported_units, expected_units,
                "{name}: expected exact group-pass progress units"
            );
        }

        // Verify TimedOut cancellation mid-stream under StreamingMode::ParallelBatches.
        let bike = &fixtures[0].1;
        pool.install(|| {
            let mut inner = JxlDecoderInner::new(
                JxlDecoderOptions::default()
                    .with_parallel(true)
                    .with_streaming_mode(crate::api::StreamingMode::ParallelBatches),
            );
            let pulse = CountingPulse {
                advanced: AtomicU64::new(0),
                trip_after: 1,
                tripped: AtomicBool::new(false),
            };
            let chunk = 4096usize;
            let mut offset = 0usize;
            while inner.basic_info().is_none() {
                let end = (offset + chunk).min(bike.len());
                let mut slice = &bike[offset..end];
                let before = slice.len();
                let _ = inner.process_with_pulse(&mut slice, None, &pulse).unwrap();
                offset += before - slice.len();
            }
            let (w, h) = inner.basic_info().unwrap().size;
            inner.set_pixel_format(JxlPixelFormat::rgba8(
                inner.basic_info().unwrap().extra_channels.len(),
            ));
            while inner.frame_header().is_none() {
                let end = (offset + chunk).min(bike.len());
                let mut slice = &bike[offset..end];
                let before = slice.len();
                let _ = inner.process_with_pulse(&mut slice, None, &pulse).unwrap();
                offset += before - slice.len();
            }
            let mut out_img = Image::<u8>::new((w * 4, h)).unwrap();
            let mut bufs = vec![JxlOutputBuffer::from_image_rect_mut(
                out_img
                    .get_rect_mut(Rect {
                        origin: (0, 0),
                        size: (w * 4, h),
                    })
                    .into_raw(),
            )];
            let err = loop {
                let end = (offset + chunk).min(bike.len());
                let mut slice = &bike[offset..end];
                let before = slice.len();
                match inner.process_with_pulse(&mut slice, Some(&mut bufs), &pulse) {
                    Err(e) => break e,
                    Ok(ProcessingResult::NeedsMoreInput { .. }) => {
                        offset += before - slice.len();
                        assert!(offset < bike.len(), "should cancel before EOF");
                    }
                    Ok(ProcessingResult::Complete { .. }) => {
                        panic!("tripped pulse must stop batched parallel streaming decode");
                    }
                }
            };
            assert_eq!(
                err.error().stop_reason(),
                Some(enough::StopReason::TimedOut)
            );
        });
    }

    /// Direct native API contract for `parallel_streaming_batches`:
    /// - Combining `parallel_streaming_batches` with `recover_partial_image` is
    ///   refused upfront with `Error::ParallelStreamingFlushUnsupported`
    ///   (`ErrorClass::Unsupported`) without consuming input.
    /// - After the first partial parallel batch completes (proven by real
    ///   group-pass progress `0 < advanced < expected_units`), calling
    ///   `flush_pixels` or `flush_pixels_with_pulse` returns
    ///   `Error::ParallelStreamingFlushUnsupported` without touching the flush
    ///   buffer or mutating frame state, and continuing `process` to EOF yields
    ///   0-bit exact final pixels (both VarDCT and borderless Modular).
    /// - Toggling `set_parallel_streaming_batches(false)` after the first
    ///   partial parallel batch keeps the frame locked: `flush_pixels` still
    ///   returns `Error::ParallelStreamingFlushUnsupported`, and subsequent
    ///   `process` calls still finish with 0-bit exact final pixels without
    ///   corrupting `was_flushed_once` / border state.
    #[test]
    fn parallel_streaming_batches_flush_and_recover_contract() {
        use crate::api::JxlDecoderInner;
        use crate::error::{Error, ErrorClass};
        use std::sync::atomic::{AtomicU64, Ordering};

        struct ProgressTracker(AtomicU64);
        impl enough::Stop for ProgressTracker {
            fn check(&self) -> Result<(), enough::StopReason> {
                Ok(())
            }
        }
        impl how_far::Report for ProgressTracker {
            fn advance(&self, delta: u64) {
                self.0.fetch_add(delta, Ordering::AcqRel);
            }
            fn may_report(&self) -> bool {
                true
            }
        }
        impl how_far::Pulse for ProgressTracker {
            fn split(
                &self,
                _execution: how_far::Execution,
                _parts: &[how_far::PhaseSpec<'_>],
            ) -> std::result::Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
                Err(how_far::PlanError::Unsupported)
            }
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();

        let fixtures = [
            ("cafe_web_q80.jxl", test_image("cafe_web_q80.jxl")),
            (
                "green_queen_modular_e3.jxl",
                test_image("green_queen_modular_e3.jxl"),
            ),
        ];

        // 1 & 2. After the first partial parallel batch executes:
        //    - flush_pixels / flush_pixels_with_pulse return typed refusal
        //      without touching the flush buffer (both while ParallelBatches is
        //      active and after switching mid-frame to Incremental or RecoverPartial);
        //    - switching mid-frame to RecoverPartial refuses process() without
        //      consuming bytes, and switching back finishes with 0-bit exact pixels.
        for (name, data) in &fixtures {
            let (w_ref, h_ref, c_ref, serial) =
                decode_with_parallel(data, false).unwrap_or_else(|e| panic!("{name} serial: {e}"));

            for toggle_off_mid_frame in [false, true] {
                let (w, h, c, pixels) = pool.install(|| {
                    #[cfg(feature = "cms")]
                    let mut opts = JxlDecoderOptions::default()
                        .with_cms(Box::new(crate::api::Lcms::new()))
                        .with_parallel(true)
                        .with_streaming_mode(crate::api::StreamingMode::ParallelBatches);
                    #[cfg(not(feature = "cms"))]
                    let mut opts = JxlDecoderOptions::default()
                        .with_parallel(true)
                        .with_streaming_mode(crate::api::StreamingMode::ParallelBatches);
                    opts.limits.max_codestream_level = crate::api::JxlCodestreamLevel::Level10;

                    let mut inner = JxlDecoderInner::new(opts);
                    let tracker = ProgressTracker(AtomicU64::new(0));
                    let chunk = 4096usize;
                    let mut offset = 0usize;

                    while inner.basic_info().is_none() {
                        let end = (offset + chunk).min(data.len());
                        let mut slice = &data[offset..end];
                        let before = slice.len();
                        let _ = inner.process_with_pulse(&mut slice, None, &tracker).unwrap();
                        offset += before - slice.len();
                    }
                    let basic_info = inner.basic_info().unwrap().clone();
                    let (w, h) = basic_info.size;
                    let default_fmt = inner.current_pixel_format().unwrap();
                    let is_gray = matches!(
                        default_fmt.color_type,
                        JxlColorType::Grayscale | JxlColorType::GrayscaleAlpha
                    );
                    let has_alpha = basic_info.extra_channels.iter().any(|ec| {
                        matches!(
                            ec.ec_type,
                            crate::headers::extra_channels::ExtraChannel::Alpha
                        )
                    });
                    let (color_type, c) = match (is_gray, has_alpha) {
                        (true, true) => (JxlColorType::GrayscaleAlpha, 2),
                        (true, false) => (JxlColorType::Grayscale, 1),
                        (false, true) => (JxlColorType::Rgba, 4),
                        (false, false) => (JxlColorType::Rgb, 3),
                    };
                    inner.set_pixel_format(JxlPixelFormat {
                        color_type,
                        color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                        extra_channel_format: vec![None; basic_info.extra_channels.len()],
                    });

                    while inner.frame_header().is_none() {
                        let end = (offset + chunk).min(data.len());
                        let mut slice = &data[offset..end];
                        let before = slice.len();
                        let _ = inner.process_with_pulse(&mut slice, None, &tracker).unwrap();
                        offset += before - slice.len();
                    }
                    let (expected_units, _) = inner.current_frame_work_units().unwrap();
                    assert!(expected_units > 4, "{name}: needs >4 groups for partial batch");

                    let mut out_img = Image::<u8>::new((w * c, h)).unwrap();
                    let mut bufs = vec![JxlOutputBuffer::from_image_rect_mut(
                        out_img
                            .get_rect_mut(Rect {
                                origin: (0, 0),
                                size: (w * c, h),
                            })
                            .into_raw(),
                    )];

                    let mut tested_mid_frame_refusal = false;
                    loop {
                        let end = (offset + chunk).min(data.len());
                        let mut slice = &data[offset..end];
                        let before = slice.len();
                        let res = inner
                            .process_with_pulse(&mut slice, Some(&mut bufs), &tracker)
                            .unwrap();
                        offset += before - slice.len();
                        let done_units = tracker.0.load(Ordering::Acquire);
                        match res {
                            ProcessingResult::Complete { .. } => break,
                            ProcessingResult::NeedsMoreInput { .. } => {
                                assert!(offset < data.len(), "{name}: unexpected EOF");
                                if !tested_mid_frame_refusal
                                    && done_units > 0
                                    && done_units < expected_units
                                {
                                    if toggle_off_mid_frame {
                                        // Mid-frame switch to RecoverPartial must refuse process()
                                        // without consuming input bytes.
                                        inner.set_streaming_mode(
                                            crate::api::StreamingMode::RecoverPartial,
                                        );
                                        let mut probe = &data[offset..end];
                                        let before_probe = probe.len();
                                        let rec_err = inner
                                            .process(&mut probe, Some(&mut bufs))
                                            .expect_err(
                                                "RecoverPartial mid-frame after parallel batch must refuse",
                                            );
                                        assert!(matches!(
                                            rec_err.error(),
                                            Error::ParallelStreamingFlushUnsupported
                                        ));
                                        assert_eq!(probe.len(), before_probe);
                                        inner.set_streaming_mode(
                                            crate::api::StreamingMode::Incremental,
                                        );
                                    }
                                    let mut sentinel = vec![0xA5u8; w * h * c];
                                    let mut flush_bufs =
                                        [JxlOutputBuffer::new(&mut sentinel, h, w * c)];
                                    let err = inner
                                        .flush_pixels(&mut flush_bufs)
                                        .expect_err("mid-frame flush after parallel batch must fail");
                                    assert!(matches!(
                                        err.error(),
                                        Error::ParallelStreamingFlushUnsupported
                                    ));
                                    assert_eq!(err.error().kind(), ErrorClass::Unsupported);
                                    let err_stop = inner
                                        .flush_pixels_with_pulse(&mut flush_bufs, &how_far::NoPulse)
                                        .expect_err("flush_pixels_with_pulse must also refuse");
                                    assert!(matches!(
                                        err_stop.error(),
                                        Error::ParallelStreamingFlushUnsupported
                                    ));
                                    drop(flush_bufs);
                                    assert!(
                                        sentinel.iter().all(|&b| b == 0xA5),
                                        "{name}: refused flush_pixels must not touch caller buffer"
                                    );
                                    tested_mid_frame_refusal = true;
                                }
                            }
                        }
                    }

                    assert!(
                        tested_mid_frame_refusal,
                        "{name} (toggle={toggle_off_mid_frame}, {w}x{h}, expected={expected_units}, done={}, offset={offset}/{}): expected at least one partial parallel batch before completion",
                        tracker.0.load(Ordering::Acquire),
                        data.len()
                    );
                    assert_eq!(tracker.0.load(Ordering::Acquire), expected_units);

                    let mut pixels = Vec::with_capacity(w * h * c);
                    for y in 0..h {
                        pixels.extend_from_slice(out_img.row(y));
                    }
                    (w, h, c, pixels)
                });

                assert_eq!((w, h, c), (w_ref, h_ref, c_ref));
                assert_eq!(
                    pixels, serial,
                    "{name} (toggle={toggle_off_mid_frame}): final pixels after refused flush must match serial decode bit-for-bit"
                );
            }
        }
    }
}
