# <img src="https://raw.githubusercontent.com/imazen/zenjxl-decoder/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenjxl-decoder

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenjxl-decoder/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenjxl-decoder/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/zenjxl-decoder?style=flat-square)](https://crates.io/crates/zenjxl-decoder)
[![docs.rs](https://img.shields.io/docsrs/zenjxl-decoder/latest?style=flat-square)](https://docs.rs/zenjxl-decoder/latest/zenjxl_decoder/)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/zenjxl-decoder/blob/main/Cargo.toml)
[![fuzzing](https://img.shields.io/badge/fuzzing-continuous-0f766e?style=flat-square)](#license--support)
[![crates.io downloads](https://img.shields.io/crates/d/zenjxl-decoder?style=flat-square)](https://crates.io/crates/zenjxl-decoder)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zenjxl-decoder-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zenjxl-decoder-light.svg">
    <img alt="Imazen-Supported zenjxl-decoder spec plate" src="https://www.imazen.io/badges/zenjxl-decoder.svg">
  </picture>
</a>

A pure-Rust **JPEG XL decoder** (ISO/IEC 18181), built for decoding untrusted bytes in servers, async streams, WASM, or `#![no_std]` + `alloc` environments. `#![forbid(unsafe_code)]` unconditionally across all workspace crates, with multi-architecture SIMD (SSE4.2/AVX2/AVX-512/NEON/WASM128) dispatched at runtime through the safe [`archmage`](https://crates.io/crates/archmage) layer.

`zenjxl-decoder` is a fork of the upstream [`libjxl/jxl-rs`](https://github.com/libjxl/jxl-rs) decoder, which tracks the C++ [`libjxl`](https://github.com/libjxl/libjxl) reference implementation. Upstream remains the source of truth for codec conformance. This fork focuses on production safety and deployment ergonomics: unconditional `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`, sans-IO incremental streaming with parallel group batching, cooperative cancellation and progress via [`how-far`](https://docs.rs/how-far), enforced memory/complexity budgets, built-in pure-Rust `lcms` CMS, lossless JPEG reconstruction, and fixes contributed back upstream. Maintained by [Lilith River](https://github.com/lilith) at [Imazen](https://github.com/imazen).

The Rust lib name is `zenjxl_decoder`, so you `use zenjxl_decoder::...` in code. Found a conformant JXL file that decodes incorrectly (or not at all)? [Open an issue](https://github.com/imazen/zenjxl-decoder/issues/new).

## Quick start

```toml
[dependencies]
zenjxl-decoder = "0.4.1"
```

```rust
use zenjxl_decoder::decode;

let data = std::fs::read("image.jxl")?;
let image = decode(&data)?; // one-shot: bytes -> JxlImage

let width: usize = image.width;
let height: usize = image.height;
let pixels: &[u8] = &image.data; // interleaved, row-major, tightly packed
let channels: usize = image.channels; // 4 = RGBA, 2 = GrayAlpha

assert_eq!(image.data.len(), width * height * channels);
```

`decode` is the one-liner. It returns a [`JxlImage`](https://docs.rs/zenjxl-decoder/latest/zenjxl_decoder/api/struct.JxlImage.html) whose public fields hold everything you need: `width`, `height`, `channels`, the pixel `data: Vec<u8>`, `is_grayscale`, the input/output color profiles, plus `exif`, `xmp`, and an HDR `gain_map` when present.

Need only the dimensions? [`read_header(&data)`](https://docs.rs/zenjxl-decoder/latest/zenjxl_decoder/api/fn.read_header.html) parses the header (and ICC profile) without decoding pixels and returns a `JxlImageInfo`; the size is `header.info.size`.

**Output format.** `decode` / `decode_with` always emit **8-bit interleaved** pixels with an alpha channel: `RGBA8` (4 channels) for color images, or `GrayAlpha8` (2 channels) when `image.is_grayscale` is `true`. Images with no source alpha get an opaque `255` alpha. The default preserves the source alpha association: associated input remains premultiplied. Set `premultiply_output` to premultiply straight-alpha input. There is no explicit unpremultiply-output option. Pixels are in the output color profile (`image.output_profile`); for XYB / wide-gamut sources this is sRGB with the sRGB transfer function applied, so HDR / float values are range-mapped into u8, not returned as floats. Only the first frame is decoded; for animation use the streaming [`JxlDecoder`](https://docs.rs/zenjxl-decoder/latest/zenjxl_decoder/api/struct.JxlDecoder.html) API. 8-bit output is **blue-noise dithered** like libjxl's `djxl` (a fixed, position-indexed pattern below half a code, so lossless 8-bit content is untouched and streamed and one-shot decodes agree); `JxlDecoderOptions::with_dither_u8(false)` gives plain round-to-nearest.

## Decoding untrusted input

The default enforces Level 5. CMYK streams with a Black channel and streams
that declare 32-bit Modular buffers require Level 10. Select it explicitly with
`JxlDecoderLimits::default().with_max_codestream_level(JxlCodestreamLevel::Level10)`
(or CLI `--allow-level10`); caller memory and pixel limits still apply.

`decode()` already enforces the default limits (≈256 MP, 4 GB memory on 64-bit / 2 GB on 32-bit, plus capped channel / tree / spline / patch counts). Allocations derived from header fields are checked *before* they happen, so a malicious file is rejected with an `Err`, not OOM'd or panicked.

For a web frontend, tighten further with the `restrictive()` preset and pass a cancellation handle so a slow decode can be aborted. `JxlDecoderOptions` is `#[non_exhaustive]`, so build it from `default()` and chain the `with_*` setters (a struct literal won't compile from another crate):

```rust
use std::sync::Arc;
use zenjxl_decoder::{decode_with, api::{JxlDecoderOptions, JxlDecoderLimits}};
use almost_enough::Stopper; // separate crate: `cargo add almost-enough`

let stop = Arc::new(Stopper::new()); // flip from another thread / a timeout to cancel

let options = JxlDecoderOptions::default()
    .with_limits(JxlDecoderLimits::restrictive()) // 120 MP, 1 GB, tight counts
    .with_stop(stop.clone())                       // cooperative cancellation
    .with_reject_progressive(true);                // optionally refuse progressive content

// On another thread / timer:  stop.cancel();
let image = decode_with(&data, options)?;
```

### Resource limits

These caller-configurable caps also combine with the selected conformance
level: default Level 5 accepts at most four extra channels and eight transforms
per modular list, with nonzero animation durations of at least 1/120 second.
Level 10 accepts at most 256 extra channels and 512 transforms per list,
without the Level 5 duration floor.

| Limit | Default | Restrictive |
|-------|---------|-------------|
| `max_pixels` | 2^28 (~256M) | 120M |
| `max_extra_channels` | 256 | 16 |
| `max_icc_size` | 256 MB | 16 MB |
| `max_tree_size` | 4M nodes | 1M nodes |
| `max_patches` | (derived from image size) | 64K |
| `max_spline_points` | 1M | 64K |
| `max_reference_frames` | 4 | 2 |
| `max_memory_bytes` | 4 GB (2 GB on 32-bit) | 1 GB |

`JxlDecoderLimits` is also `#[non_exhaustive]`: start from `default()`, `restrictive()`, or `unlimited()` (caller resource caps disabled, Level 10 format bounds retained — **trusted input only**) and override individual fields with the `with_*` setters. Limit failures return errors, including `Error::LimitExceeded { resource, actual, limit }`. Examples of `resource` names include `pixels`, `memory_bytes`, `icc_size`, `icc_amplification`, `extra_channels`, `reference_frames`, `modular transforms`, `frame rate`.

### Cancellation & progress

Cancellation and progress share one [`how-far`](https://docs.rs/how-far) [`Pulse`](https://docs.rs/how-far/latest/how_far/trait.Pulse.html) handle on `JxlDecoderOptions`. By default it is inert (`SharedPulse::default()` — no cancellation or progress reporting overhead). Pass any `enough::Stop + 'static` (including `Arc<dyn Stop>`) via `JxlDecoderOptions::with_stop`, any `how_far::Pulse + 'static` via `with_pulse` (combining both in either order preserves progress and both stops), or borrow a per-call `&dyn Pulse` (or `&StopOnly::borrowed(&stop)` for bare `&dyn Stop`) on `process_with_pulse` / `flush_pixels_with_pulse` / `skip_frame_with_pulse`. The simplest way to cancel or time out is [`Stopper`](https://crates.io/crates/almost-enough) (`cargo add almost-enough`). Explicit cancellation surfaces `Error::Cancelled`, while deadlines (`StopReason::TimedOut`) and future `StopReason` variants surface `Error::Stopped { reason }`; both map to `ErrorClass::Cancelled` via `Error::kind()` and expose their reason via `Error::stop_reason()`. Checks run inside the parallel closures too, so cancellation is noticed mid-batch.

Prefer not to add a dependency? `Stop`, `StopReason`, `Pulse`, `SharedPulse`, `StopOnly`, `WithStop`, and `NoPulse` are re-exported from `zenjxl_decoder::api`, so you can implement `Stop` over an `AtomicBool` with no direct `enough` / `almost-enough` dependency:

```rust
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use zenjxl_decoder::api::{Stop, StopReason, JxlDecoderOptions};

struct CancelFlag(AtomicBool);

impl Stop for CancelFlag {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.load(Ordering::Relaxed) {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

let flag = Arc::new(CancelFlag(AtomicBool::new(false)));
// ... set `flag.0.store(true, Ordering::Relaxed)` from another thread to cancel.
let options = JxlDecoderOptions::default().with_stop(flag);
```

### Errors

`decode` / `decode_with` return `zenjxl_decoder::api::Result<JxlImage>` = `Result<JxlImage, At<Error>>`. The error is a [`whereat::At<Error>`](https://docs.rs/whereat) — a `file:line` source-location wrapper around the crate's [`Error`](https://docs.rs/zenjxl-decoder/latest/zenjxl_decoder/api/enum.Error.html). Call `.error()` on it to borrow the inner `Error`. `Error` is `#[non_exhaustive]` (~130 variants), so a server usually wants the coarse [`ErrorClass`](https://docs.rs/zenjxl-decoder/latest/zenjxl_decoder/api/enum.ErrorClass.html) from `Error::kind()` rather than matching every variant:

```rust
use zenjxl_decoder::{decode_with, api::{ErrorClass, JxlDecoderLimits, JxlDecoderOptions}};

let options = JxlDecoderOptions::default().with_limits(JxlDecoderLimits::restrictive());
match decode_with(&data, options) {
    Ok(image) => { /* image.width, image.height, image.data … */ }
    Err(e) => match e.error().kind() {           // `e` is At<Error>; `.error()` borrows the Error
        ErrorClass::LimitExceeded => {}           // oversized / hostile input -> HTTP 413
        ErrorClass::Cancelled => {}               // a Stop token cancelled or timed out -> 499/408
        ErrorClass::InvalidBitstream => {}        // malformed / truncated input -> 400
        ErrorClass::Unsupported => {}             // valid but unsupported feature -> 415
        _ => {}                                   // OutOfMemory / Io / OutputConfiguration / Internal
    },
}
```

Each `ErrorClass` variant documents its typical HTTP status. To distinguish individual causes, match on `e.error()` directly — every variant of `Error` is `#[non_exhaustive]`, so keep a wildcard arm.

### Parallel decoding

The `threads` feature (on by default in the bundled `zenjxl-decoder-cli`) parallelizes group decode and render across rayon's global pool; size it with `RAYON_NUM_THREADS`.

```toml
[dependencies]
zenjxl-decoder = { version = "0.4.1", features = ["threads"] }
```

To force single-threaded mode at runtime, use `JxlDecoderOptions::default().with_parallel(false)`.

## Sans-IO streaming (async & incremental)

[`JxlDecoder`](https://docs.rs/zenjxl-decoder/latest/zenjxl_decoder/api/struct.JxlDecoder.html) is a **sans-IO push-buffer state machine**: it never blocks on `std::io::Read`, accepts `&[u8]` chunks (or any `no_std`-native [`JxlBitstreamInput`](https://docs.rs/zenjxl-decoder/latest/zenjxl_decoder/api/trait.JxlBitstreamInput.html) with explicit `is_eof()`), returns `ProcessingResult::NeedsMoreInput` when a chunk runs dry, and is `Send` across `.await` points in `tokio` / `smol` / HTTP streams.

- **`StreamingMode::ParallelBatches`** batches ready multi-group frames across Rayon workers (`threads` feature) as bytes arrive, avoiding sequential fallback on HTTP/2 and HTTP/3 streams when intermediate previews are not needed.
- **`StreamingMode::Incremental`** (default) supports progressive LF/AC preview flushes via `flush_pixels` / `flush_pixels_with_pulse`.
- **`StreamingMode::RecoverPartial`** retains partial output on truncated streams.
- **Per-call cancellation & progress:** pass a borrowed `&dyn Pulse` (or `&StopOnly::borrowed(&stop)`) to `process_with_pulse` / `flush_pixels_with_pulse` / `skip_frame_with_pulse` so an async task can abort mid-frame on client disconnect or timeout.

```rust
use zenjxl_decoder::api::{
    JxlDecoder, JxlDecoderOptions, ProcessingResult, StreamingMode, states,
};

let opts = JxlDecoderOptions::default()
    .with_streaming_mode(StreamingMode::ParallelBatches);
let mut dec = JxlDecoder::<states::Initialized>::new(opts);

// Feed chunks from any async HTTP body, socket, or ring buffer:
// while let Some(chunk) = stream.next().await { ... }
let mut slice: &[u8] = &chunk;
let with_info = match dec.process_with_pulse(&mut slice, &pulse)? {
    ProcessingResult::Complete { result } => result,
    ProcessingResult::NeedsMoreInput { fallback, .. } => {
        dec = fallback; // await the next chunk and continue
        return Ok(());
    }
};
```

## Other entry points

- [`decode_with(bytes, options)`](https://docs.rs/zenjxl-decoder/latest/zenjxl_decoder/api/fn.decode_with.html) — full control over limits, cancellation, parallel mode, CMS, and premultiplied alpha.
- [`read_header(bytes)`](https://docs.rs/zenjxl-decoder/latest/zenjxl_decoder/api/fn.read_header.html) / `read_header_with(bytes, limits)` / `read_header_with_options(bytes, options)` — metadata only, no pixel decode.
- `JxlDecodeEstimate` & `JxlDecoder::reserve_output_bytes` (`JxlOutputReservation`) — geometry-based typical/upper-bound peak memory and wall-time estimates (accounting for up to 4 native `f32` reference frames), plus charging caller-owned output storage to the decoder's memory budget.
- `JxlBoxes` / `JxlBox` / `scan_frames` — native container box and frame inventory without decoding pixels; enable `metadata-rewrite` for lossless container Exif/XMP/gain-map rewrite planning, or `inventory` for physical byte attribution via `zencodec`.
- `codec` module (`zencodec` feature) — native `zencodec` `JxlDecoderConfig` / `JxlDecodeJob` supporting one-shot decode, direct strided sinks, sans-IO incremental packet/row streaming, composited animation on its exact clock, and HDR gain-map reconstruction (`reconstruct-hdr`).
- `reconstruct_jpeg(bytes)` / `reconstruct_jpeg_with(..)` — losslessly reconstruct the original JPEG from a JXL that was transcoded from one (requires the `jpeg` feature). Returns `Ok(None)` when the file carries no reconstruction data.
- The streaming [`JxlDecoder`](https://docs.rs/zenjxl-decoder/latest/zenjxl_decoder/api/struct.JxlDecoder.html) typestate API decodes frame-by-frame for animation, and seeks: `scanned_frames()` lists every visible frame with a `seek_target`, `start_new_frame(target)?` jumps to it (feed the file from `target.decode_start_file_offset`), and `JxlDecoderOptions::with_scan_frames_only(true)` builds the seek table from frame headers alone. Low-level untyped state (`JxlDecoderInner`) and aligned image buffers live under `zenjxl_decoder::api::low_level`.

## Features

| Feature | Default | Description |
|---------|---------|-------------|
| `std` | ✅ | Standard library integration (`BufReader` input, `std::io::Error`, `Mutex`); disable with `default-features = false` for `#![no_std]` + `alloc` |
| `all-simd` | ✅ | All SIMD backends, dispatched at runtime via [`archmage`](https://crates.io/crates/archmage) |
| `sse42` / `avx` / `avx512` / `neon` / `wasm128` | — | Individual SIMD targets (`no_std`-compatible) |
| `threads` | — | Rayon-based parallel group decode and render (implies `std`) |
| `cms` | — | [`lcms`](https://crates.io/crates/lcms) pure-Rust ICC-profile color transforms (`api::Lcms`, bit-exact port of Little CMS 2.20); custom CMS backends and raw CMYK do not require this feature (implies `std`) |
| `brob` | — | Brotli decompression of `brob`-wrapped `Exif` / `xml ` metadata boxes (implies `std`) |
| `jpeg` | — | Lossless JPEG reconstruction from JXL containers (implies `brob`) |
| `zencodec` | — | Native [`zencodec`](https://crates.io/crates/zencodec) still, incremental packet/row, animation, and HDR decode jobs |
| `reconstruct-hdr` | — | Reconstruct HDR output from SDR-base `jhgm` gain maps in `zencodec` jobs (implies `zencodec`) |
| `inventory` | — | Physical container and codestream byte attribution in `zencodec` (implies `zencodec`) |
| `metadata-rewrite` | — | Lossless container Exif/XMP/gain-map rewrite planner via `zenmeta` |

## Comparison with upstream `jxl-rs` (`jxl 0.8.0`)

`zenjxl-decoder 0.4.0` builds on [`libjxl/jxl-rs`](https://github.com/libjxl/jxl-rs) (latest published crates.io release: **`jxl 0.8.0`**, Oct 2026, used in Chrome/Chromium and Firefox). Both are high-performance, spec-conforming Rust decoders under BSD-3-Clause; choose based on what your deployment needs.

### Feature & architecture comparison

| Area | `zenjxl-decoder 0.4.0` | `jxl 0.8.0` (`jxl-rs`) |
|---|---|---|
| **Safety (`unsafe`)** | `#![forbid(unsafe_code)]` unconditionally across all 3 crates; SIMD via safe [`archmage`](https://crates.io/crates/archmage); `&mut [u8]` output buffers only | `#![deny(unsafe_code)]` with `#[allow(unsafe_code)]` modules (raw-pointer buffers/SIMD, `pub unsafe fn JxlOutputBuffer::new_from_ptr`) |
| **`no_std + alloc`** | Yes (`default-features = false`; CI-verified on `thumbv7em`, `aarch64-none`, `wasm32`) | Requires `std` |
| **Sans-IO / async streaming** | Sans-IO push state machine (`Send`); `no_std`-native `JxlBitstreamInput` with explicit `is_eof()`, `StreamingMode::{Incremental, RecoverPartial, ParallelBatches}` | Sans-IO `Event`-based state machine (`Send`); `std::io::IoSliceMut` input, `close_input()`, `reset()` for cross-image internal buffer reuse |
| **Cancellation & progress** | Unified [`how-far`](https://docs.rs/how-far) `Pulse` & `enough::Stop` (persistent or per-call borrowed), polled inside decode & parallel loops, `Cancelled` vs `TimedOut` + `(group, pass)` progress | None |
| **Resource limits & OOM** | Default Level 5 (Level 10 opt-in), fallible allocs, plus `JxlDecoderLimits` (`max_pixels`, atomic `max_memory_bytes`, `max_icc_size`, `max_tree_size`, `max_patches`, `max_spline_points`, `max_reference_frames`, `max_frame_headers`), `restrictive()`, `reject_progressive` | Default Level 5 (`ProfileLevel::Main5` / `Main10`), fallible `try_reserve`, single `sample_limit: Option<usize>` |
| **Multithreading** | Built-in opt-in `threads` feature (Rayon, runtime `with_parallel(false)`) | Pluggable `JxlParallelRunner` trait (bring any executor; zero threadpool dep in `jxl`) |
| **Color management (CMS)** | Built-in opt-in `cms` feature using `#![forbid(unsafe_code)]` [`lcms`](https://crates.io/crates/lcms) 0.1.2 (Little CMS 2.20 port, parallel inside render pipeline, byte-exact `djxl` CMYK→sRGB) + pluggable `JxlCms` | Separate `jxl_cms` (`moxcms`) crate applied post-decode by caller |
| **JPEG recon (`jbrd`) & `brob`** | Full lossless JPEG reconstruction (`reconstruct_jpeg`, `jpeg` feature, 6/6 conformance byte-exact, skips pixel pipeline) + `brob` decompression + `Exif`/`XMP`/gain map/`hCdR` | Raw aux box extraction (`brotli` feature) + companion `jxl-gainmap` crate; no JPEG reconstruction |
| **API & ecosystem** | One-shot `decode()`/`read_header()` + typestate `JxlDecoder<State>` + `api::low_level`; `whereat::At<Error>` + `ErrorClass`; enforced `coalescing(false)` layers; `with_dither_u8`; native `zencodec` jobs, `inventory`, and `metadata-rewrite` (also re-exported by [`zenjxl`](https://github.com/imazen/zenjxl)) | Event-driven `JxlDecoder` + `reset()` reuse, `AlphaMode::Unpremultiplied`, `high_precision` mode, companion `jxl-image-rs-integration` crate |

### Decode speed (`zenjxl-decoder 0.4.0` vs `jxl 0.8.0`)

Measured with [`zenbench`](https://crates.io/crates/zenbench) paired 6-block runs + A/A controls on **Apple M6 (ARM64 NEON, macOS, `rustc 1.99.1`)**, release builds (`lto = "thin"`, no `target-cpu=native`), allocating a fresh output buffer per decode, with 0-bit SHA-256 parity verified across all lossless fixtures and fair multi-worker `rayon` parallelization of `jxl_cms 0.8.0` (`moxcms`) on 4-thread ICC workloads (all A/A controls within `±0.53%`).

| Workload | Threads | `zenjxl-decoder 0.4.0` | `jxl 0.8.0` | Relative speed |
|---|---:|---:|---:|---:|
| Fast lossless Modular (`3462×2150` RGB8) | 1t / 4t | **62.3 / 18.3 ms** | 96.0 / 27.1 ms | **1.54× / 1.48× faster** |
| Normal lossless Modular (`3462×2150` RGB8) | 1t / 4t | **535.2 / 161.1 ms** | 691.7 / 201.4 ms | **1.29× / 1.25× faster** |
| Display P3 ICC photo (RGB8, parallel CMS) | 1t / 4t | **40.8 / 15.4 ms** | 56.3 / 21.5 ms | **1.38× / 1.39× faster** |
| Progressive AC VarDCT (RGB8) | 1t / 4t | **44.2 / 17.0 ms** | 58.2 / 22.8 ms | **1.32× / 1.34× faster** |
| 4K VarDCT w/ embedded ICC (`4096×2519`) | 1t / 4t | **181.7 / 58.8 ms** | 195.1 / 63.7 ms | **1.07× / 1.09× faster** |
| Palette Modular (`1623×1080` RGB8) | 1t / 4t | 93.2 / **67.5 ms** | **85.9** / 70.8 ms | 0.92× / **1.05×** |
| 12 MP sRGB VarDCT photo (`3000×4000`) | 1t / 4t | 177.3 / 56.3 ms | **167.7 / 51.5 ms** | 0.95× / 0.91× (`jxl` faster) |
| Animated 48-frame (`128×128` RGBA8) | 1t / 4t | 27.8 / 27.3 ms | **25.7 / 24.8 ms** | 0.93× / 0.91× (`jxl` faster) |
| Level-10 CMYK ICC (RGBA8, parallel CMS) | 1t / 4t | 32.6 / 28.7 ms | **19.9 / 14.4 ms** | 0.61× / 0.50× (`moxcms` CLUT faster) |

Notes:
- On **4D CMYK ICC**, `jxl_cms` (`moxcms`) evaluates 4D CLUTs faster; `zenjxl-decoder`'s built-in pure-Rust `lcms` matches `libjxl`'s `djxl` CMYK→sRGB bytes identically.
- On **Neoverse-N1 (Linux ARM64)** with strict cgroup confirm (`0` rejected windows, equivalent A/A), normal lossless Modular 4t similarly shows `zenjxl-decoder 0.4.0` at `383.8 ms` vs `jxl 0.8.0` at `425.1 ms` (**1.11× faster**, 95% CI `[+10.4%, +11.4%]`).
- Upstream `jxl-rs` `main` (post-`0.8.0`, unreleased) has landed additional fast-lossless optimizations, crop-region decoding, and downsampled decode since `0.8.0`.
- All changes here remain BSD-3-Clause under the Google CLA and are intended for upstream contribution.

## Conformance

Against the [libjxl/conformance](https://github.com/libjxl/conformance) suite, both corpus lists (24 Level 5 and 16 additional Level 10 cases): **40/40 passing** (2026-11-29, `b1d0f990` of the suite). The strict harness also checks header metadata against each `test.json`, the 15 embedded `original.icc` profiles byte for byte and the 6 `reconstructed.jpg` files byte for byte.

```bash
just conformance-data ~/conformance             # 1.2 GB
CONFORMANCE_PATH=~/conformance just conformance-lcms    # CLI lcms provider
CONFORMANCE_PATH=~/conformance just conformance-cms    # library, pure-Rust lcms
```

`spot` and `mul_no_extra_channels` are listed under Level 5 upstream but clear `modular_16bit_buffers`, which ISO/IEC 18181-1 Annex M, Table M.1 permits only at Level 10; they are refused at the default Level 5 and checked at Level 10.

Against [codec-corpus](https://github.com/imazen/codec-corpus) (184 JXL files with djxl reference output): **184/184 passing** (as of December 2025).

## Sister project

[jxl-encoder](https://github.com/imazen/jxl-encoder) — a multithreaded JPEG XL encoder in Rust, also by Imazen.

## Production Supply Chain

Default builds (`#![forbid(unsafe_code)]`) depend only on pure-Rust crates:

- **Imazen / Zen foundations:** [`archmage`](https://crates.io/crates/archmage), [`magetypes`](https://crates.io/crates/magetypes), [`enough`](https://crates.io/crates/enough), [`how-far`](https://crates.io/crates/how-far), [`whereat`](https://crates.io/crates/whereat), plus workspace crates `zenjxl-decoder-simd` and `zenjxl-decoder-macros`.
- **Core utilities:** `atomic_refcell`, `bytemuck`, `libm`, `num-derive`, `num-traits`, `smallvec`, `thiserror`.
- **Optional (feature-gated, off by default):** [`lcms`](https://crates.io/crates/lcms) (`cms`, pure-Rust Imazen port of Little CMS 2.20), `brotli` (`brob` / `jpeg`), `rayon` (`threads`), `tracing` (`tracing`), plus Imazen `zencodec` / `zenmeta` / `zenpixels` / `zenpixels-convert` (`zencodec`, `reconstruct-hdr`, `inventory`, `metadata-rewrite`).

## License & Support
**Imazen-Supported:** Tier 2 — Active Development · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

BSD-3-Clause, matching upstream `jxl-rs`. See [LICENSE](https://github.com/imazen/zenjxl-decoder/blob/main/LICENSE).

This is a fork of [libjxl/jxl-rs](https://github.com/libjxl/jxl-rs) (BSD-3-Clause). We'd rather contribute back than maintain a parallel codebase, and are happy to release these improvements under the original BSD-3-Clause license if upstream takes over maintaining them. Open an issue or reach out.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · **zenjxl-decoder** · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
