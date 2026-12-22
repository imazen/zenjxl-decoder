# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenjxl-decoder/latest?style=flat-square)](https://github.com/imazen/zenjxl-decoder/releases)

All notable changes to this project will be documented in this file.

This project is a fork of [libjxl/jxl-rs](https://github.com/libjxl/jxl-rs). The changelog covers changes made in this fork.

## [Unreleased]

### QUEUED BREAKING CHANGES
<!-- Breaking changes that will ship together in the next 0.x minor release.
     Add items here as you discover them. Do NOT ship these piecemeal. -->
- Consider upstream jxl-rs `d7ecec1`'s `set_pixel_format(..) -> Result`,
  which rejects format changes after the first frame header. Not needed for
  safety here: format changes between frames decode correctly
  (`pixel_format_can_change_between_frames`), so this would only be for
  upstream API parity, and it would remove per-frame format switching.

## [0.4.1] - 2026-12-22

Additive release moving native bounded admission, container inventory, metadata
rewrite planning, resource estimates, and `zencodec` decode jobs directly into
`zenjxl-decoder` (with zero breaking changes from `0.4.0`).

### Added
- **Native `zencodec` decode jobs (`zencodec` feature):** `codec::JxlDecoderConfig`
  and `codec::JxlDecodeJob` for one-shot decode, direct strided integer sinks,
  sans-IO incremental packet/row streaming, composited animation on its exact
  rational clock, and HDR metadata preservation (#119).
- **HDR gain-map reconstruction (`reconstruct-hdr` feature):** Reconstructs HDR
  linear output from SDR-base `jhgm` gain-map bundles inside `zencodec` jobs
  (#119).
- **Native resource estimates & output budget reservations:**
  `api::JxlDecodeEstimate` (`for_image`, `for_image_saturating`,
  `output_bytes`, `peak_memory_bytes`, `peak_memory_bytes_max` including up to
  four native `f32` reference frames at `64 B/px`, `single_core_ms`) and
  `JxlDecoder::reserve_output_bytes` returning `api::JxlOutputReservation` so
  caller-owned output storage is charged against the decoder's memory budget
  (#119).
- **Bounded admission helpers:** `JxlDecoderLimits::with_still_codestream_level`,
  `JxlDecoderLimits::with_level10_animation`, and `read_header_with_options`
  preserving Level 5 / Level 10 limit axes (#119).
- **Container inventory & lossless metadata rewrite (`inventory`,
  `metadata-rewrite` features):** `api::JxlBoxes`, `api::JxlBox`,
  `api::scan_frames`, physical container/codestream byte attribution, trailing
  Exif/XMP preservation, and lossless container metadata rewrite planning
  (#119).

### Fixed
- Pass pinned references to every CI coverage shard (#119).

## [0.4.0] - 2026-12-14

### Migrating from 0.3.10

MSRV (1.89 for the library crates, 1.93 for the CLI) is unchanged.

**True `no_std + alloc` support.** `zenjxl-decoder` and `zenjxl-decoder-simd`
now build with `#![no_std]` + `alloc` when `default-features = false` (verified
on `thumbv7em-none-eabihf`, `aarch64-unknown-none`, and
`wasm32-unknown-unknown`). Default features are now `["std", "all-simd"]`.
`threads`, `cms`, `brob`, `jpeg`, `profiling`, `Error::IOError`, and
`impl JxlBitstreamInput for BufReader<R>` are gated on `std`.

**Unconditionally `#![forbid(unsafe_code)]`.** The `allow-unsafe` feature and
`JxlOutputBuffer::new_from_ptr` have been removed. Pass `&mut [u8]` to
`JxlOutputBuffer::new` / `new_with_stride`.

**Errors carry a source location.** The `Result` alias is now
`Result<T, At<Error>>` ([`whereat`](https://docs.rs/whereat)) instead of
`Result<T, Error>`, for every fallible API including `decode`/`decode_with`
and `JxlCms`/`JxlCmsTransformer` implementations.

```rust
// 0.3.10
match zenjxl_decoder::decode(&bytes) {
    Err(Error::OutOfBounds(_)) => { /* truncated */ }
    ...
}
// 0.4.0
match zenjxl_decoder::decode(&bytes) {
    Err(e) if matches!(e.error(), Error::OutOfBounds(_)) => { /* truncated */ }
    ...
}
```

Borrow the cause with `e.error()` or take it with `e.decompose().0`. A custom
`JxlCms` returns its `Error` through `?` or `.into()` (`From<E> for At<E>`).
`Error::kind()` returns the new coarse `ErrorClass` (`InvalidBitstream`,
`LimitExceeded`, `OutOfMemory`, `Cancelled`, `Unsupported`, …). Match on it
when you only need the category.

**Single unified `how-far` `Pulse` route.** Cancellation and progress reporting
share one interface through [`how-far`](https://docs.rs/how-far) (`Pulse`,
`SharedPulse`, `NoPulse`, `StopOnly`, `WithStop` re-exported from `api`).

**Signature and type changes**

| 0.3.10 | 0.4.0 |
|---|---|
| `allow-unsafe` feature & `JxlOutputBuffer::new_from_ptr` | removed (`#![forbid(unsafe_code)]` unconditionally); pass `&mut [u8]` to `new` / `new_with_stride` |
| `JxlBitstreamInput::read(&mut [IoSliceMut<'_>]) -> std::io::Result<usize>` | `read(&mut [&mut [u8]]) -> crate::api::Result<usize>` (`no_std`-native; `available_bytes` and `skip` also return `api::Result<usize>`) |
| `JxlDecoderOptions::stop: Arc<dyn Stop>` & `with_stop(Arc<dyn Stop>)` | `pulse()` getter, `with_pulse(impl Pulse + 'static)`, and `with_stop(impl Stop + 'static)` (accepts bare tokens or `Arc<dyn Stop>`; `.with_stop(s).with_pulse(p)` and `.with_pulse(p).with_stop(s)` compose cleanly) |
| Public fields on `JxlDecoderOptions` and `JxlDecoderLimits` | crate-private fields with fluent `with_*` builders, `&self` getters, `limits_mut()`, `set_desired_intensity_target`, `set_cms`, and `JxlDecoderLimits::set_max_*` |
| `JxlDecoderOptions::recover_partial_image` | `StreamingMode::{Incremental, RecoverPartial, ParallelBatches}` via `with_streaming_mode` / `streaming_mode()` (and `set_streaming_mode` on `JxlDecoderInner`) |
| `JxlDecoder<WithImageInfo>::start_new_frame(..) -> ()` | fallible `start_new_frame(..) -> Result<()>` |
| `flush_pixels(..) -> Result<()>` (both decoder states, `JxlDecoderInner`) | `-> Result<bool>`: `true` when new pixels were written since the previous call (plus `process_with_pulse`, `flush_pixels_with_pulse`, `skip_frame_with_pulse`) |
| `api::{JxlDecoderInner, OwnedRawImage, Image, ImageDataType, DataTypeTag, ImageRect, ImageRectMut, RawImageRect, RawImageRectMut, print_profile_report}` | moved to `api::low_level::*` |
| `OwnedRawImage::new_uninit`, `Image::new_uninit` | removed (identical to `new`) |
| `profile!` macro export & `api::compute_md5` | crate-private (`pub(crate)`) |
| `JxlColorType` had 6 variants | adds `Cmyk`; exhaustive `match`es need an arm |
| `JxlColorType::add_alpha() -> Self` | `-> Option<Self>` (`None` for `Cmyk`) |
| `trait JxlCms` | `trait JxlCms: Send` (no `Sync` bound) |
| `OwnedRawImage::prefault_parallel()` | `prefault_parallel(parallel: bool)` |
| `api::MoxCms`, features `cms` (moxcms) and `moxcms` | `api::Lcms` behind `cms` (pure-Rust [`lcms`](https://crates.io/crates/lcms) 0.1.2); the `moxcms` feature is gone |
| `JxlDecoderOptions::progressive_mode`, `JxlProgressiveMode` | removed (nothing read them); use `reject_progressive` to refuse progressive files |
| `JxlBitstreamInput::unconsume` | removed (the decoder never called it); use `file_length()` to find where a file ends |
| `JxlColorEncoding::from_internal`, `Image::new_tracked`, `Image::new_with_padding_tracked`, `Image::distinct_full_rows_mut` | removed from the public API (their signatures used crate-private types) |
| `zenjxl-decoder-simd`: `{Sse42,Avx,Avx512}Descriptor::token()`, `*Descriptor::from_token()` | `token()` crate-private; `from_token()` `#[doc(hidden)]` (macro-internal) |

**Behavior changes that still compile**

- **Level 5 limits by default.** `JxlDecoderLimits::default()` and
  `restrictive()` now enforce JPEG XL Level 5 (Annex M) bounds: image and
  frame size, extra channels, MA trees, transforms, spline/patch area and
  more. Level 10 files fail with an `ErrorClass::LimitExceeded` error. Opt in
  with `JxlDecoderLimits::default().with_max_codestream_level(JxlCodestreamLevel::Level10)`;
  `unlimited()` selects Level 10. CMYK (Black extra channel) requires Level 10.
- **Timeouts are `Error::Stopped { reason }`.** 0.3.10 mapped every stop
  reason to `Error::Cancelled`. Explicit cancellation still returns
  `Cancelled`; a deadline now returns `Stopped`. Use
  `e.error().kind() == ErrorClass::Cancelled` or `stop_reason()` to catch both.
- **Damaged containers end instead of stalling.** A complete last codestream
  box whose codestream is short returns `Error::UnexpectedCodestreamBoxEnd`
  instead of asking for more input forever. To render what was decoded, select
  `StreamingMode::RecoverPartial` and call `flush_pixels` when
  `codestream_ended()`.
- **`coalescing(false)` is enforced.** 0.3.10 accepted and ignored it. It now
  yields local F32 layers (`frame_layer_info()`) or returns
  `UncoalescedOutputUnsupported` / `UncoalescedOutputRequirement` for
  combinations it cannot honour. These include orientation adjustment, previews,
  premultiplication, an intensity target, a CMS, and seeking.
- **`reconstruct_jpeg` reports unwritable reconstruction data** as
  `Error::InvalidJbrd` instead of `Ok(None)`.
- **`JxlPixelFormat::rgba8/rgba16/rgba_f16/rgba_f32(n)`** mark their `n` extra
  channels as not requested (`None`). Pass only the color buffer, or set
  `extra_channel_format` explicitly.
- **Pixel output changes:** raw CMYK output is no longer multiplied by K (it
  matches libjxl v0.12). Several conformance fixes listed below change pixels
  toward libjxl: noise rounding, inverse-XYB arithmetic, spline spacing and
  cropped/referenced frames. Output through a CMS now comes from `lcms` rather
  than moxcms, so CMS-converted samples can differ slightly from 0.3.10.
  CMYK→sRGB matches djxl v0.12 byte for byte.
- **Names** (frame and extra-channel) decode as UTF-8 (lossy) instead of Latin-1.
- `restrictive()` now admits 120 MP images (was 100 MP) and 16 MiB ICC
  profiles (was 1 MiB).
- `JxlDecoder<State>` and `JxlDecoderOptions` are now `Send`.

Packaging: the published `zenjxl-decoder` crate no longer contains `tests/`
or `benches/`. Test fixtures download on demand through `codec-corpus`.

### Highlights since 0.3.10

- **True `no_std + alloc`, `#![forbid(unsafe_code)]`, and unified `how-far` `Pulse`:** `#![no_std]` + `alloc` support across `zenjxl-decoder` and `zenjxl-decoder-simd`, unconditional safe Rust with `allow-unsafe` removed, crate-root ergonomics (`Error`, `ErrorClass`, `JxlDecoderLimits`, `JxlDecoderOptions`, `JxlImage`, `JxlImageInfo`, `Result`, `decode_with`, `read_header_with`, `Debug` impls), and real completed `(group, pass)` `how-far` progress + borrowed in-flight cancellation.
- **Native streaming & parallel batching:** explicit EOF trailer handling, bounded fallible `SmallBuffer` growth, `StreamingMode::ParallelBatches` for multithreaded incremental streams without preview flushes, and bounded `hCdR` HDR box access.
- **Debloat & `wasm32` footprint:** dropped 6 normal dependencies (`aligned-vec`, `byteorder`, `equator`, `equator-macro`, `array-init`, direct `paste`), removed dead/test-only production code (-819 lines, gating `BufferStorage::Fragmented` on `threads`), and trimmed modular bitset fallback monomorphization and cold row-0 duplication — shrinking the linked `opt-level = "z"` LTO `wasm32` binary by **564 KiB (-24.6% raw, -11.3% gzip)**.
- **Modular architecture & conformance:** decomposed monolithic decoder/color/render modules (`< 2,000` lines per production file), added comprehensive self-contained JXL feature conformance vectors, and kept 40/40 `libjxl/conformance` passing.
- **Upstream `libjxl/jxl-rs` conformance & safety sync (through `7fae9ff8`):** fixed O(k²) dictionary scanning in `perform_blending` no-blending fast path (`1a5b5d31`), rejected `ExtraChannel::Reserved0..=Reserved7` in `ExtraChannelInfo::check` (`36e789de`), decoded header `String` names as UTF-8 (`a86e738a`), accepted `ColorSpace::Unknown` when `want_icc == true` (`ae0e74a3`), installed `ExtendToImageDimensionsStage` for cropped post-CT `ReferenceOnly` frames (`06ed615e`), replaced and recycled pending pipeline buffers on duplicate channel sends (`0de63fe6`), and documented the post-error drop/rewind contract on `flush_pixels` (`7fae9ff8`).
- **Uncoalesced layer output & API additions:** added raw/local F32 uncoalesced layer output (`coalescing: false`, `JxlLayerInfo` / `JxlLayerBlend` / `JxlLayerBlendMode`), `JxlPixelFormat::cmyk_f32`, `JxlColorProfile::try_as_icc_with_intensity_target`, `Error::Stopped` + `Error::stop_reason()`, `JxlDecoderLimits::max_frame_headers`, and source extra-channel / frame-timecode metadata APIs.
- **Lossless prefix + LZ77 decode acceleration:** added a dedicated single-Gradient row loop for prefix-coded non-RLE LZ77 modular streams, improving `jixel` fast-decode throughput by 1.80× single-threaded (RGB8) / 1.78× (RGB16) on AMD Zen 4 and 1.31× (RGB8, 29-image corpus) / 1.69× (RGB16, 6-image corpus) on Apple M6 ARM64 with bit-exact parity.
- **VarDCT lossy DC-only bypass:** skipped dequantization, IDCT, and scatter for single-pass AC-empty 8×8 VarDCT blocks (with exact bit-level guards for `-0.0`, non-finite, and AFV range limits, plus multi-pass coefficient-persistence protection), improving 29-image q80 lossy decode throughput by 1.2–1.6% aggregate on AMD Zen 4 (up to 4.4% on flat/UI content) and 0.7% aggregate on Apple M6 ARM64 (up to 1.45% on large interiors) with bit-exact parity.
- **Pure-Rust `lcms` color management:** migrated both `zenjxl-decoder` (`cms` feature, `api::Lcms`, sharing one immutable `lcms::api::Plan` across workers) and `zenjxl-decoder-cli` (replacing C `lcms2`) to Imazen's `#![forbid(unsafe_code)]` [`lcms`](https://crates.io/crates/lcms) `0.1.2` (bit-exact port of Little CMS 2.20), matching `djxl`'s CMYK reference bytes identically with zero C dependencies.
- **Release packaging & dependency alignment:** aligned `zenjxl-decoder`, `zenjxl-decoder-simd`, and `zenjxl-decoder-macros` at `0.4.0`; removed `[patch.crates-io]` git pins; switched `zenjxl-decoder-cli` to published `zenpng 0.2.0` (`zenpixels 0.6` / `zencodec 0.2`); updated `archmage`/`magetypes` `0.9.33`, `brotli` `9.1.5`, `vergen-gitcl` `10.1.0`; trimmed `zenjxl-decoder` `.crate` package to `/src/**` and `/LICENSE*`.

### Details

The sections below were recorded batch by batch during development and keep
their original commit references. Entries that mention MoxCMS or LCMS2 describe
the CMS providers of that time; both are replaced by `lcms` in this release.

### Changed

- Tests: the conformance harnesses cover both libjxl/conformance lists, each
  at its level (`spot` and `mul_no_extra_channels` at Level 10 per ISO/IEC
  18181-1 Annex M, Table M.1, with a regular test of their Level 5 refusal).
  New `zenjxl-decoder-cli/tests/conformance_lcms.rs` decodes with the CLI's
  CMS provider (pure-Rust `lcms` since this release) and
  checks `test.json` metadata, embedded `original.icc` and `reconstructed.jpg`
  byte for byte (40/40 cases). CI runs conformance on pushes to `main` in
  `conformance.yml`, including the Level 10 list and the strict harness.

- Upgrade `archmage` and `magetypes` to `0.9.33` (including `fuzz/Cargo.lock`).
- Bump compatible stable dependencies (`enough` 0.4.5, `almost-enough` 0.4.5,
  `thiserror` 2.0.21, `smallvec` 1.16.6, `brotli` 9.1.3, `zenbench` 0.1.11,
  `zenutils-apidoc` 0.1.1, and CLI/macro dependencies) and refresh `Cargo.lock`
  and `fuzz/Cargo.lock`.
- Pass `CROSS_CONTAINER_OPTS="--security-opt seccomp=unconfined"` in the
  `test-i686` CI job.

### Added

- Add `JxlColorProfile::try_as_icc_with_intensity_target` for fallible
  intensity-aware profile generation by external CMS providers, retaining
  borrowed ICC bytes and existing no-argument defaults.

- Operational API: preserve timeout/future stop reasons with `Error::Stopped` and `stop_reason()`, while keeping the coarse cancellation class. Add an opt-in frame-header count cap covering hidden frames and replay; existing defaults remain unchanged.

- Source-metadata API: extra-channel precision/spot/CFA details, frame timecodes, fallible source layer facts, and fallible frame selection. Existing Eq structs, fields and pixel-output behavior remain unchanged.

### Fixed

- Inverse Modular squeeze now widens intermediate arithmetic when samples exceed
  the safe i32 vector range, preserving the specified result when the residual
  plus tendency crosses the signed 32-bit boundary.

- CLI: write PNG and APNG output through `zenpng` 0.2.0 (CLI MSRV 1.93).
  The former `png` 0.18.1 `StreamWriter` path put a sequence number into
  every IDAT chunk of animated output, which independent decoders reject.
  Samples keep their decoded depth and colour under zero alpha; sRGB output
  is now signalled by cICP instead of sRGB/gAMA/cHRM. APNG frames are written
  as RGB/RGBA (16-bit frames as RGBA16), and animated gray output with an ICC
  profile is refused. `tests/png_output.rs` reads every frame back with the
  `png` crate.

- Return a decode error when an inverse Modular RCT receives incompatible
  input grids, before scheduling its tiles.
- Reproduce the pinned libjxl AVX2 noise rounding and retain exact RGB F32
  regressions for the complete sprite-sheet animation.
- Accept the inclusive 32,768-symbol prefix alphabet limit, including compact
  simple tables, while retaining the complex-table allocation guard.
- Shorten seek replay when a self-contained reference-only frame replaces a
  dictionary, preserving the decoded target and subsequent frames.
- Check shifted VarDCT HF coefficients and their progressive sums against the
  selected level before converting to storage width.
- Require Level 10 for CMYK streams with a Black extra channel.
- Enforce the selected level's MA-tree depth and exact node limits. Compute the global tree cap from coded frame dimensions.

- Reject unsupported non-XYB output profile changes without CMS after image
  info, matching existing header admission and retaining state on refusal.

- Apply HLG OOTF outside the pinned v0.12 closed unity deadband, retaining
  native component and complete original-profile pixel controls.

- Select JPEG reconstruction coefficient plane order from the frame color
  transform, retaining RGB/custom component identifiers independently.

- Preserve baseline JPEG trailing zero runs after the final nonzero AC value,
  omit EOB at an exact block finish, and reconstruct non-interleaved scans
  using their visible component grid while retaining padded coefficient strides
  (`60989ad3`).

- Reconstruct native empty DHT segments without replacing active Huffman tables,
  distinguish real zero-symbol table definitions, and retain optional JBRD
  failures for checked reconstruction while allowing ordinary pixel decoding.

- Honor the supplied intensity target in the CLI LCMS provider; retain
  upstream's nine-sample HDR control and exact CMYK golden in both feature modes.

- Track cumulative Level 5 zero-duration frame area separately from decoder
  work budgets, restoring stream state on seek and clearing it on rewind.
- Validate ICC grayscale/CMYK channel correspondence and required Black-channel
  ICC presence. Reject duplicate gain-map boxes while permitting seek replay.
- Reject missing external JPEG reconstruction metadata instead of writing
  empty APP marker payloads.

- Reject squeeze steps whose incoming channel shifts exceed 30, retaining
  released decoding's empty group-tile and partial-render behavior.

- Parse structured XYB descriptors with their implicit gamma and required
  perceptual intent, using the existing public XYB representation.

- Allow extra-channel blending from qualifying before-color-transform
  references, retaining private origins and checking reference plane geometry.
  Keep rejection when color blending reads a before-transform source.

- Preserve sequential progressive previews with parallel decoding enabled by
  keeping a stable incremental rendering strategy for partial frames. Retain
  upstream partial-prefix and exact progressive-flush comparisons.

- Enforce selected-level image/frame dimensions, area, sample precision,
  modular-buffer precision and reconstructed ICC size independently of caller
  resource caps. Accept globally valid Level 10 header sizes above the former
  fixed area ceiling.

- Check rectangle-to-byte multiplication in release mode and saturate rectangle
  ends for clipping, retaining upstream's overflow boundary controls.

- Check patch-coordinate deltas and rectangle ends without signed narrowing,
  including i32::MIN and positive-overflow rejection controls from upstream.

- Retry a short Huffman-table prefix when its buffered-input allocation cap
  needs another byte, while preserving the allocation and hard alphabet limits.

- Reject zero or oversized frame dimensions before setup, retaining upstream's
  dimension regression and exact global-limit boundary controls.

- Report bit-reader skip and optimistic-read refill deficits in bytes, matching
  ordinary reads; retain upstream's exact unit regression.

- Honor the MoxCMS intensity target for generated HDR profiles and use upstream's
  mAB/XYZ tone-mapping LUT with shaped input curves. Retain the original CMS
  numeric regressions and require exact LUT bytes across available SIMD tiers.

- Validate grayscale white-point bounds and the encoded custom-primary
  determinant; accept the full representable s15Fixed16 range. Keep relative
  DCI ICC curves without an incompatible CICP17 tag.

- Restore all live reference and LF slots during seek replay so later playback
  can use dictionaries that the sought frame itself does not read. Retain the
  upstream seek animations and exact reverse/forward/continuation regressions.

- Validate gain-map alternate ColorEncoding and compressed ICC fields, rejecting
  missing, malformed, inconsistent or trailing profile data while preserving the
  public raw-byte representation.

- Reject an unbounded non-codestream box before the first codestream box;
  preserve valid trailing unbounded metadata and empty ordered/reordered parts.

- Widen the VarDCT nonzero-count bound before adding, rejecting oversized coded
  counts without a 32-bit overflow; retain upstream's exact error regression.

- Iterate bounded slices in spline, render and JPEG-table code for Rust 1.100
  strict lint, preserving operation order and existing pixel/reconstruction checks.

- Keep inverse-squeeze intermediates global while both inputs are global,
  avoiding empty group views for valid deeply squeezed grayscale channels.
  Exact source regressions cover both orientations and dither modes.

- Allocate initialized image storage through bytemuck's fallible zeroed allocator,
  including with `allow-unsafe`; preserve output prefaulting, alignment and memory accounting (#18, `51813ea4`).

- The CLI's LCMS backend returns reflectance for a CMYK destination, and converts both sides of an in-place CMYK transform. Its output and in-place paths used LCMS's ink percentages, so no ink read as the maximum amount of ink.

- Preserve the reference operation order when locating equally spaced spline samples; retain an independent C++ float-bit golden for curved, singleton and repeated-point input. No precision option or existing tolerance changes.

- Retain the LCMS thread context alongside each transform, dropping the transform first. A real transform migrates across threads with identical float bits; the existing whole-image CMYK golden remains exact.

- Charge the HF group/pass section table to the shared memory budget after the TOC is available, and omit it during header-only scans. Drain unused finite codestream-box bytes so valid trailing metadata is collected, while retaining structural-container and I/O errors (`d7edfdaf`).

- Return custom CMS callback errors through both renderers with their original context, validate initializer counts/channels, and pass the requested CMYK destination profile. Preserve reflectance inputs and the existing LCMS exact-image regression. No public signatures change (`2f21fd27`, private renderer prerequisite `336164c3`).

- Preserve the existing large-IDCT accuracy bound after fused fallback arithmetic by retaining f64 intermediates through 64–256-point factorizations. Scalar and vector paths produce identical f32 bits for all nine large shapes under four deterministic inputs. The paired 64×64 AVX2 kernel measures 9.4 µs versus 3.8 µs for the f32 baseline; whole-decoder impact is unmeasured. Measurements and the rejected scalar prototype are retained under `benchmarks/` (`40f361a9`).

- Use single-rounding fused multiply-add semantics in scalar, SSE4.2 and WASM SIMD fallbacks. The dispatch comparison now requires identical bytes for float and dithered rendering as well as integer output.

- Honor caller-supplied CMYK color-management systems without enabling the optional MoxCMS feature. CMS backends receive the documented reflectance values. The CLI's LCMS backend converts ink to percentages and enables black-point compensation; a strict whole-image regression matches the djxl v0.12 CMYK reference.

- Wrap negative canvas dither coordinates through vector chunk and channel-phase additions, retaining debug overflow checks. The existing palette serial/parallel regression and new separate/fused-output tests cover rows crossing canvas zero.

- Include exact sRGB thresholds in the linear branch in both directions, and share forward sRGB arithmetic between separate and fused output paths.

- Retain tiny-tile flush, squeeze-corner and reordered multiframe regressions; explicitly assert nonseekable reordered frames while preserving ordinary fixture seek guarantees (`7c7b128e`).

- Enforce the Level 5 minimum nonzero animation duration of 1/120 second with exact rational arithmetic and the existing limit error; preserve zero-duration compositing frames and Level 10 support (`d0a08a4b`).

- Give the inspector fixture sweep an explicit Level 10 policy, retaining a separate default-Level-5 rejection test (`8b69f5dc`).

- Bound global and local modular transform lists to eight at Level 5 and 512 at Level 10, with boundary regressions for both entry points (`2f2c7a8b`).

- Enforce the conformance-level extra-channel caps (4 at Level 5, 256 at Level 10), independently of the caller-configured cap. Correctness corpus helpers explicitly select Level 10 while dedicated tests preserve default Level 5 coverage (`f74fd9e0`).

- Apply extra-channel dimension shifts even when color is not upsampled, and reject effective extra-channel upsampling above 8x (`c905851b`).

- Match inverse-XYB matrix accumulation and intensity scaling to libjxl v0.12, sharing the arithmetic between fused and separate output paths. The cropped animation now matches its independent reference byte for byte (`1bf91327`).

- Reject deferred ICC entropy errors before appending corrupt symbols; retain exact malformed-input rejection at every input chunk size (`37a43a3f`).

- Dequantize spline colors with base HF correlation rather than LF adjustments; add a nonzero-LF correlation regression (`c4a0a465`).

- Smooth subsampled LF planes on their packed channel grids, with independent channel gap decisions (`7a0fb332`).

- Clamp negative indices on Zero-predictor palette lookup paths to entry zero, preserving delta-predictor behavior (`33d28adb`).

- Keep the native-only corpus downloader out of WASI example compilation and run the macOS CI matrix on ARM64 (`a520c5cc`).

- Preserve post-transform reference colors with fused u8 output and use canvas coordinates and height after extending cropped frames. The cropped animation now has identical u8 pixels across both pipelines and input chunkings (`c8fe9581`).

### Dependency compatibility

- Admit archmage/magetypes 0.9.31-beta.1 alongside compatible stable versions. Formatting, strict library lint and library tests pass (`711b9801`).

### Added
- **An ICC stream can no longer claim a profile far larger than it could decode to.** The profile buffer is allocated at its declared size before decoding, so a 224-byte file could make `process` allocate 190 MB (found by fuzzing the zenjxl inventory scan with a 64 MB malloc limit). The preamble now rejects a declared size above 1024x the length of the decoded ICC command/data stream (+128 for the header), the ratio the decode-time amplification check already enforces. Test `preamble_rejects_absurd_declared_output_size`.
- **`JxlDecoder::codestream_length()`**: after the last frame, how many codestream bytes the image used, counted over the `jxlc`/`jxlp` payloads (index words excluded). After `start_new_frame` it counts from the seek point, as `file_length()` does. Unlike `file_length()` it does not move with box headers the parser entered after the last frame (for `jxlp` containers `file_length()` can include the next box's header) or with junk after the codestream inside a codestream box. Test `test_codestream_length_ignores_container_framing`.
- **`scan_frames_only` allocates no per-frame pixel buffers.** The header-only scan frames every frame (header + TOC) without building image-sized state: reference-frame, LF and metadata planes are zero-sized placeholders. A multi-frame file scans under a memory limit far below one frame (`test_scan_needs_no_frame_memory`); before, a 7168x7168 header cost 196 MiB. `file_length()` after a scan is unchanged. Also exports `api::FrameIndexBox` and `FrameIndexEntry` (the types `frame_index()` already returns), both `#[non_exhaustive]` so fields can be added later. Used by zenjxl's structural inventory.
- **Level 5 feature bounds, on by default.** New `JxlDecoderLimits::max_codestream_level` (`JxlCodestreamLevel::Level5` or `Level10`, builder `with_max_codestream_level`) bounds total spline area, total patch area and the number of modular channels after transforms; violations fail with `Error::LimitExceeded` (`SplinesAreaTooLarge` for splines, as before). Default and `restrictive()`: Level 5. `unlimited()`: Level 10. Files that need Level 10 now need `with_max_codestream_level(JxlCodestreamLevel::Level10)`; before, splines were held to Level 10 bounds and patches and channel counts were unbounded. Palette meta-channels are also capped, summed over a transform list, at `max_pixels` samples (group-local palettes at 2^26). Correctness corpus helpers select Level 10 for fixtures that exceed the default Level 5 bounds. Ported from upstream jxl-rs `7dad7ef`, `9e7caa4` and `accec18`, which use three `force_level5_*` booleans instead of one level. Tests `channel_count_bounded_by_level`, `squeeze_growth_bounded_by_level`, `palette_samples_bounded`, `level_area_bounds`, and a Level 5 rejection in the spline draw-cache test. The CLI gains `--allow-level10`, and its `--allow-partial-files` now also sets `recover_partial_image`.
- **Damaged container files no longer ask for input forever.** When the last codestream box (`jxlc`, or the `jxlp` marked last) is complete but the codestream inside is short, `process` returns the new `Error::UnexpectedCodestreamBoxEnd` instead of `NeedsMoreInput`, which no amount of input could satisfy (upstream jxl-rs `97e233d`). Partial-image recovery stays possible but explicit: with `JxlDecoderOptions::recover_partial_image` (`with_recover_partial_image`) the decoder keeps returning `NeedsMoreInput`, `JxlDecoder::codestream_ended()` reports `true`, and `flush_pixels` renders what was decoded. Truncated downloads, bare codestreams and size-0 `jxlc` boxes are unaffected. Tests `truncated_codestream_in_complete_box` and `truncated_download_still_needs_more_input`; `ooo_jxlp_with_trailing_bytes_does_not_hang` now expects the new error, as upstream does.
- Upstream jxl-rs fixtures `red_420.jxl`, `red_422.jxl` and `red_440.jxl` (chroma-subsampled VarDCT) join the auto-swept `resources/test/` set; all six sweeps pass. Not shipped in the crate package.

### Changed

- Accept the archmage and magetypes 0.9.31 stable release.
- Dependencies: `brotli` 9, `num-derive` 0.5, `syn` 3 (macros); floors raised to the tested versions (acb8b83).
- **Multi-threaded lossless decoding no longer slows down from false sharing.** Each modular channel decoder's MA-tree property buffer, a few dozen bytes written for every sample, could share a cache line with another thread's data; it now has 128 bytes of unused space on each side (`IsolatedBuf`). M4 Pro, CLIC effort-7 lossless: 8 threads 52.7 -> 60.8 MP/s, 12 threads 57.6 -> 69.0 (`c7af1e50`). Groups are also decoded largest section first from a shared queue (+3.5% on effort 7 at 8 threads, `5f49d4df`). Output unchanged.
- **Shorter AC coefficient dependency chain.** Whether a coefficient is nonzero now comes from its token, and the zero-density context part for the next coefficient is looked up before the symbol is read. M4 Pro, 1 thread: q90 4:4:4 JPEG transcode 91 -> 106 MP/s (djxl v0.12: ~98), cjxl d1 e7 72.8 -> 76.4 (`24f4612c`). Output unchanged.
- **Faster render stages for filtered VarDCT images.** The EPF stages check their row windows once per vector and keep their output rows in locals (`df307575`, `65eccce4`); bordered stages pad only the newest input row at image edges (`f6cdd277`); per-call stage row lists are fixed arrays instead of SmallVecs (`a17d797d`). M4 Pro, 1 thread, cjxl d3 e7: 81.6 -> 86.8 MP/s (djxl v0.12 ~85); d1 e7 77.2 -> 79.0. Output unchanged.
- **VarDCT groups render in the decode tasks.** In a one-shot parallel decode, each group renders straight into its part of the output instead of in a separate pass after all groups. Groups whose render reads no neighbouring pixels (JPEG 4:4:4 transcodes, `--faster_decoding=4`) render right after decoding and their buffers are reused for the next group (`6722c024`); others (EPF, gaborish, chroma upsampling) render as soon as their 3x3 neighbourhood is decoded, with groups decoded in raster order (`afd1ed2a`). M4 Pro, 12 threads: faster_decoding=4 521 -> 564 MP/s, JPEG 4:4:4 399 -> 422, JPEG 4:2:0 629 -> 656, cjxl d1 e7 365 -> 373, d3 386 -> 399; peak RSS on 2.8 MP faster_decoding=4 and 4:4:4 files ~31 MiB lower. EPF2 also tests its skip condition on a scalar when a vector lies in one block (`1f306e14`). Output unchanged.
- **Faster single-leaf modular channels and EPF.** Channels whose tree is one Gradient or Zero leaf in streams without LZ77 read through a register-resident cursor (jxl-encoder fast-decode preset: 66 -> 89 MP/s single-threaded, 487 -> 603 on 12 threads, M4 Pro); EPF stage 1 no longer bounds-checks every load (cjxl d1 e7: 62.2 -> 65.9 MP/s single-threaded, `49a513a0`). Output unchanged.
- **Faster decoding of libjxl effort-1 lossless files** (upstream #797's fast-lossless path). Channels with one Gradient leaf in prefix-coded streams whose LZ77 only repeats the previous symbol now read through a register-resident cursor: 49.2 -> 74.8 MP/s single-threaded on four 2.8-3.1 MP photos (M4 Pro; upstream jxl-rs 60, djxl 57), output identical.
- **Faster lossy (VarDCT) decoding.** The AC coefficient loop keeps its entropy state in registers (`2535d44a`); ANS buckets are read from one flat array instead of through each histogram's own allocation (`615528f0`); VarDCT's two-row AC-metadata channel no longer takes the slow small-channel path (`76f1bf44`); gradient-only modular trees with any hybrid-uint configs get a lookup-table path (`043ca94a`, the DC tree of jxl-encoder `--faster-decoding`). Ryzen 7900X, Linux, cjxl `-d 1 --faster_decoding=4`, 4 CLIC photos: 1 thread 122 -> 134, 12 threads 416 -> 485 MP/s; cjxl `-d 1 -e 7`: 76 -> 80 and 286 -> 304 MP/s. Output unchanged.
- **Modular group buffers are recycled instead of allocated once per group** (upstream #812 TODO). Each group's channel buffers were freshly allocated, zero-filled and kept until the frame was rendered. Sequential modular frames without noise or border-dependent stages now render each two-group chunk right after decoding and reuse its buffers; large parallel frames (more than 16 groups per thread) decode in batches of 8 groups per thread and reuse between batches. Reused buffers are zero-filled, so output is unchanged. Ryzen 7900X, Linux, 11.2 MP lossless image: 1 thread 58.3 -> 80.9 MP/s, peak RSS 228 -> 94 MiB; 4 threads peak RSS 230 -> 128 MiB (`ee3e693e`).
- **Independent modular transform steps run in parallel.** The steps of one transform layer (for example each group's inverse RCT) ran one after another in the parallel path's sequential store phase; when no two steps share an input buffer they now run on the rayon pool. Ryzen 7900X, 48-group lossless frames, 12 threads: 377 -> 504 MP/s together with the recycling change (`7de8e1c3`).
- **`WeightedPredictorState`'s per-position error storage is `Vec<[u32; NUM_PREDICTORS]>` instead of a flat `Vec<u32>`.** `get_errors_at_pos`/`get_errors_at_pos_mut` indexed a slice and converted it with `first_chunk()`/`first_chunk_mut().unwrap()` on every call in the weighted-predictor hot loop; they now index the array `Vec` directly, with no slicing or `unwrap()`. Same values, same position-major layout, no behavior change (`1d9e607`). `decode_bench`'s `modular/*` group showed no measurable difference on the two largest fixtures and a noisy 10-45% improvement on the smaller/faster ones (single run per side, not zenbench's interleaved A/B, so treat as directional rather than a precise figure).

### Fixed
- **`reconstruct_jpeg` reports reconstruction data that cannot be written as an error** (#59). It returned `Ok(None)`, the documented answer for a JXL that carries no reconstruction data, also when a jbrd box was present but `write_jpeg` failed, so a caller could not tell "not a transcode" from "a transcode that cannot be rebuilt". It now returns `Error::InvalidJbrd`. The trigger in #59 was jxl-encoder writing jbrd counts truncated past their U32 field (progressive JPEGs with more than 65,555 EOB-run reset points in one scan); jxl-encoder now refuses those, as libjxl does. Test `failed_jpeg_rebuild_is_an_error_not_none`.
- **No panic when a refill follows an out-of-order `jxlp` splice.** `SmallBuffer::refill` compacted the live range with a split copy that panicked when the range was longer than the gap in front of it, which a splice (buffer sized exactly to the spliced data) creates; a 93-byte fuzz input panicked `decode_with` and the header scan. It now uses `copy_within`; output is unchanged wherever it did not panic. Tests `refill_after_splice_compacts_without_panicking`, `ooo_jxlp_splice_compaction_does_not_panic`.
- **No endless `NeedsMoreInput` after a short out-of-order `jxlp` splice.** Splicing a held-back `jxlp` payload replaced the box parser's buffer with just that payload, so when the payload was shorter than the next box header (12 bytes for `jxlp`, 20 with a 64-bit size) the buffer could never hold that header: streaming callers were asked for more input forever while nothing was consumed, and `decode` failed with `OutOfBounds`. Valid out-of-order files hit it. The buffer now keeps its previous capacity across a splice. Test `short_spliced_ooo_jxlp_followed_by_more_boxes` (1/4/11/19-byte splices followed by a `jxlp`, an `Exif` box or a 64-bit-size `jxlp`, one-shot and chunked, pixels bit-exact against the in-order file); the chunked test decoder now fails instead of hanging when the decoder stops consuming input.
- **Raw CMYK output was multiplied by K.** Asking for CMYK (`JxlColorType::Cmyk`, or color plus the Black extra channel) still ran the K-folding fallback, so C/M/Y came back as C·K, M·K, Y·K: on `cmyk_layers.jxl` 12,424 pixels differed from libjxl's raw output by up to the full range. C, M, Y, K and alpha now match libjxl v0.12 within 6e-8. Test `test_cmyk_raw_output_matches_libjxl` (`c3db4a20`).
- **CMYK to sRGB with the `cms` feature (moxcms) now follows libjxl's lcms2 path.** moxcms 0.9.1 encoded sRGB imprecisely after a CMYK lookup (a saturated cyan came out R 8 instead of 30) and mirrored negative out-of-gamut values instead of clipping them; the wrapper now takes linear light from moxcms and applies the sRGB curve itself. It also uses relative colorimetric intent with black-point compensation, as libjxl's lcms2 build does. `cmyk_layers.jxl` against djxl (lcms2): max error 22 on 712 values to 4 on 508. The remainder is moxcms's 4-D CLUT interpolation in near-white tints. Test `cmyk_to_srgb_matches_lcms2_relative_bpc`; moxcms 0.9.0 to 0.9.1 (`faeec6c3`).
- **`reconstruct_jpeg` lost AC coefficients on multi-group images with default options.** The parallel HF-group path (used when the `threads` feature is on and `parallel` is set, the default) did not capture JPEG coefficients, so a 4-photo q90 set reconstructed to 56-126 KB instead of the original 290-702 KB files. Each group now captures into its own buffer, copied into the frame's arrays after the batch; reconstruction is byte-exact with and without `parallel`.
- Clippy 1.99 lints: redundant field names from `#[nonserialized(x: x)]` attributes, and `AtomicUsize::fetch_update` (deprecated in 1.99, kept for the 1.89 MSRV) (`ef66b868`).
- The pull-request workflow's coverage job now sets `ZENJXL_ALLOW_MISSING_CORPUS` like the other workflows; the copyright check accepts Imazen LLC notices on files written for this fork (`71f80e91`, `f819f3c3`).
- The 64x128 through 256x256 inverse DCTs keep their two row buffers on the heap instead of the stack (up to 32 KB per call with AVX-512). Ported from upstream jxl-rs `cc4d214`; same arithmetic, so output is unchanged.
- **zenjxl-decoder-simd: `F32SimdVec::as_i32` rounded on x86.** SSE4.2/AVX2/AVX-512 used `cvtps` (round to nearest), while scalar, NEON and WASM truncate like `f32 as i32`; -23277.535 gave -23278 on SSE4.2 and -23277 elsewhere. All x86 backends now truncate (`cvttps`). The decoder's only caller passes already-floored values, so decoded pixels do not change. The AVX-512 bf16 table load now zero-extends instead of leaving the upper half undefined (unread by its permute). Ported from upstream jxl-rs `75483fc` and `32d61f4`; test `test_as_i32_scalar_equivalent` passes on all four x86 backends (Zen 5) and fails on the old SSE4.2 instruction.
- **Overlapping VarDCT blocks were accepted.** A tall block placed on an earlier row reaches into later rows; a wide block placed there afterwards overwrote its transform-map cells instead of being rejected as libjxl does. Placement now checks the block's footprint first (`InvalidVarDCTTransformMap`). Lehmer-code decoding also rejects permutations longer than 2^30, where `next_power_of_two` on `u32` overflows. Ported from upstream jxl-rs `895d743` and `0ed1c44`; neither has a dedicated test (the first needs a crafted modular HF-metadata stream, the second a 2^30-entry slice).
- **Truncated metadata boxes allocated their declared size.** `jhgm`, `jxli`, `Exif`, `xml ` and `brob` buffers were reserved and zero-filled to the box's declared length on the first read (up to 256 MB for `jhgm`, 16 MB for the others), so a 136-byte file claiming a 200 MB gain map committed 200 MB. Buffers now grow geometrically with the data actually delivered. Test `truncated_large_metadata_box_does_not_allocate_declared_size` (old code: 209,715,200 bytes of capacity for 100 buffered bytes). Found while checking upstream jxl-rs `11587ae`/`f7725bc`, whose short-read truncation and seek-offset fixes this fork already had.
- The per-frame `max_pixels` check now bounds the frame's upsampled size, which is what gets rendered (up to 64x the coded area with 8x upsampling), not its coded size. Ported from upstream jxl-rs `c07c7d5`.
- Preview headers wider or taller than 4096 pixels are rejected (the header coder admits heights up to 5440, and the aspect ratio can double the width); the incremental TOC reader reserves at most 4096 entries up front and grows as entries arrive, instead of reserving the frame header's untrusted count before any TOC bytes are read. Ported from upstream jxl-rs `d13a505`; this fork's image-size check (at most 2^30 pixels) already covered its main-image half. Test `preview_dimensions_capped_at_4096`.
- The 2x/4x/8x upsampling kernels no longer pre-broadcast their weights into a `[[F32Vec; 25]; N * N]` stack array (about 100 KB for 8x with AVX-512, a risk on small thread or WASM stacks); weights are broadcast at use, with the same FMA order and bit-identical output. The kernel table is built directly on the heap. Ported from upstream jxl-rs `3e46b76`; speed not measured.
- **Patch row counting was quadratic, and the spline control-point total could wrap.** The per-row patch count looped over every row of every patch (O(patches × rows)); it now uses a difference array. The running spline control-point total used unchecked `u32` addition, so a spline claiming ~`u32::MAX` points wrapped it under the limit in release builds. Ported from upstream jxl-rs `9e7caa4`, without its default Level 5 patch-area limit, which adds a public option and is pending review.
- **`file_length()` was wrong after skipping the last frame.** The frame-skip path left the skipped section bytes counted as buffered, so `record_file_length` subtracted them again: skipping every frame of `green_queen_vardct_e3.jxl` reported 31 bytes instead of 88,995. The skip path also sums TOC section lengths in `u64`, which could overflow `usize` on 32-bit targets (upstream jxl-rs `d71c785`). Test `file_length_after_skipping_last_frame`; this part is specific to this fork.
- **Restoration-filter and render-pipeline validation from upstream jxl-rs `d71c785` and `ba34f3f`.** Gaborish weights with `1 + 4·(w1 + w2) ≈ 0` and non-positive or non-finite modular EPF sigmas are rejected at the frame header; both were divisors that turned every filtered pixel into inf/NaN. The render-pipeline check that all channels written by one Save stage share a downsampling never recorded its first value, so it could not fire; it now works and ignores channels the stage does not write. The patch row-count table is reserved fallibly, and the simple pipeline sizes its input rows by the input type. Tests `restoration_filter_rejects_degenerate_weights` and `save_stage_rejects_mixed_downsampling`.
- **Negative base colour correlations were not range-checked.** `ColorCorrelationParams::read` rejected only `base_correlation_x/b > 4`, so any negative value passed; it now checks the magnitude, as libjxl does. Modular channel decoding also stops at the channel that overran its section instead of decoding the rest from padding (the section's final-state check already rejected such streams). Ported from upstream jxl-rs `b0ae00b`; test `base_correlation_limit_applies_to_magnitude`. The commit's debug assertions and `lf_preview` unwrap cleanup are not ported: the fork's preview code already checks the format first.
- **Colour encodings that cannot produce an ICC profile are rejected at the header.** A custom white point or custom primaries whose chromatic adaptation or RGB-to-XYZ matrix is degenerate or outside ICC s15Fixed16 now fail `ColorEncoding::check`; before, `check` accepted them. The ICC tag list also no longer truncates 64-bit tag offsets and sizes to `u32` (an offset of 2^32 + 128 wrapped to 128 and passed the bounds check) or overflows computing the first tag offset from a huge tag count. Ported from upstream jxl-rs `0f41860` and `96b0be3`, using the latter's resolved white point: `0f41860` alone would validate custom primaries against an unset white. Tests `test_degenerate_primaries_cannot_create_icc`, `tag_start_above_u32_is_rejected` and `tag_count_overflow_is_rejected`.
- The incremental ICC reader now validates the stream preamble (commands size within the stream, output size bounded and not dwarfed by the stream) as soon as its first 20 bytes are decoded, instead of only after the whole stream (up to 16 MB). This fork's existing output/input amplification cap already bounded the degenerate-histogram case; this rejects impossible preambles earlier and with upstream's errors. Ported from upstream jxl-rs `a72cbc0`.
- ICC profile synthesis serialized the profile twice (a duplicated block, same result, wasted work); dead HLG `encoded_from_display`/`oetf` removed; `BufReader::skip` beyond `i64::MAX` now seeks to the end instead of issuing a clamped relative seek that fails with EINVAL on file descriptors. Ported from upstream jxl-rs `c1e2e3d`; its box-parser underflow fix was already covered here by saturating file-length accounting.
- **Incremental decoding could stall at the frame header on valid files.** The TOC reader padded its `OutOfBounds` count by 2 bytes per remaining TOC entry, so the refill loop waited for bytes the TOC did not need; `truncated_squeeze_missing_avg.jxl` asked for 167 more bytes and never reached the frame body, where upstream proceeds. It now reports the exact shortfall (upstream jxl-rs `00c67ce`), together with upstream `9763730`, which defers decoding a permuted TOC's permutation until a lower bound for the whole TOC is buffered. That second change is required: a first landing without it (`bc4892dd`, reverted in `1e915a2c`) broke 1-byte-chunk decoding of the conformance progressive images with `AlphabetTooLargeHuff`. The incremental TOC reader also no longer records an entry or permutation before checking for a read overrun. `flush_truncated_squeeze_missing_avg` now requires a flush and fails with the old estimate. This corrects an earlier note in `docs/UPSTREAM_SYNC.md` that had attributed the stall to this fork's flush design.
- **Squeezing an empty channel could divide by zero.** `check_squeeze_params` now rejects a squeeze over a zero-width or zero-height channel (`TooManySqueezes`), and `get_grid_rect` returns the empty rect before computing `bx % lf_grid_dim`, which divided by zero for a zero-size grid. Ported from upstream jxl-rs `f809cce` (its `avg_rect` hunk has no counterpart in this fork's restructured squeeze application). Regression test `squeeze_of_empty_channel_is_rejected`.
- **Entropy-header validation gaps.** The simple Huffman table's duplicate-symbol check used `symbols[..i]` instead of `[..=i]`, so adjacent duplicates like `[0, 0]` were accepted; the fixed-width context-map form skipped the hole check the entropy-coded form runs (`[0, 2]` was accepted); and the LZ77 special-distance multiply could overflow unchecked. Ported from upstream jxl-rs `838d865`; tests `test_simple_table_duplicate_symbols` and `simple_context_map_rejects_holes` fail on the old code.
- **Skipping input could desynchronise the stream on short reads.** The default `JxlBitstreamInput::skip` ignored how many bytes `read` returned and counted every chunk as fully skipped; with a reader delivering 3 bytes per call, a reported 10-byte skip consumed 3. `BufReader::skip` cast the count with `as i64`, so `usize::MAX` became a one-byte seek backwards. Ported from upstream jxl-rs `f809996`; tests `default_skip_counts_short_reads` and `bufreader_skip_huge_does_not_seek_backwards` fail on the old code.
- `fast_pow2f` and the xorshift seed use wrapping arithmetic (debug builds panicked on overflow; release results are unchanged), and `ceil_log2`/`mirror` assert their non-zero preconditions in debug builds. Ported from upstream jxl-rs `29bf689`.
- **Hostile spline coefficients could bypass the spline area limit, or panic.** `QuantizedSpline::dequantize` used `i32::abs` (overflows on `i32::MIN`) and unsaturated `u64` products; measured on the old code, extreme coefficients wrapped the area estimate to 8.6e9 — below the 2.2e12 limit, so the oversized spline was accepted — and debug builds panicked with "attempt to negate with overflow". Now `unsigned_abs` and saturating arithmetic. `ShiftRightCeil::shrc` also overflowed near `MAX` (`u32::MAX.shrc(1)` wrapped to 0). Ported from upstream jxl-rs `ee7c7c5`; regression tests `dequantize_saturates_area_estimate_on_extreme_coefficients` and extended `test_shrc`.
- **Partial and parallel renders could treat a neighbour's pixels as ready.** `ready_image_area` computed each strip's boundaries independently, so in a group narrower than two borders the leading strip reached past the group into the next one — which may not be decoded yet — and overlapped the trailing strip. The boundaries now come from one monotonic `boundary_points` helper. Ported from upstream jxl-rs `964211a`; regression test `ready_image_area_strips_do_not_overlap_in_narrow_group` (fails on the old math: strips overlapped on columns 22..26).
- **Progressive modular frames could decode shift-0 channels twice.** `Passes::downsampling_bracket` gave two passes overlapping shift ranges when a `downsample` entry of 1 ended an earlier pass, so a later pass re-read channels already finished and misparsed the stream. The brackets now partition `[0, 3)` without overlap, empty passes get `(1, 0)`. Ported from upstream jxl-rs `8d71a02`; regression tests `downsampling_bracket_does_not_reuse_shift_zero` and `downsampling_bracket_partitions_common_layouts` (the old code fails both).
- **Partial renders of LF-only groups could use wrong or stale samples.** `upsample_lf_group` (which fills groups whose HF data has not arrived) computed the LF height with the *horizontal* shift, wrong for 4:2:2 / 4:4:0 chroma, and when both edges of a row fell in the same LF group its right-edge padding indexed past the copied samples. Ported from upstream jxl-rs `760c9d6`; the dead `QuantEncoding::raw_from_qtable` goes with it. Upstream's follow-up `45abc97` remaps coordinates for its padded per-group LF layout and does not apply to this fork's packed layout.
- **Modular channels with a large shift could get a wrong or wrapped group rectangle.** `ModularBufferInfo::get_grid_rect` computed `chan_size - bx` with plain subtraction, which wraps in release builds when a shifted channel is smaller than the grid position asked about, and channels whose LF/HF grid collapses to zero width or height were still assigned group data. Ported from upstream jxl-rs `21804e1`.

### Fixed
- **Incremental decoding could panic with a slice index out of range** (`render/low_memory_pipeline/render_group.rs:278`, "range end index 1244 out of range for slice of length 1216"). The low-memory pipeline sized its input and per-stage row buffers to `chunk_size`, but one `process_row_chunk` call can see `chunk_size + 2 * border_size` columns and `BufferFiller::fill` writes `xsize + 2 * input_border`. `RowBuffer`'s padding hid this until the border outgrew it — an extra channel with 8x upsampling (border 16) does. Both buffers now include the border. Ported from upstream jxl-rs `5dfeb9e` (#960) + `744d818`; found by syncing their fixture `ec_upsampling8_multi_group.jxl`, which panicked the `compare_incremental` sweep. Also synced `narrow_edge_group.jxl` (`450fef0`) and `upsampling2_permuted_toc.jxl` (`96c5dc0`), which pass.

### Fixed
- JPEG reconstruction retains standalone RST0–RST7 markers, including terminal restarts after the final MCU (`ef1750b0`).


### Changed
- **`invalid_animated_ooo_jxlp.jxl` moved into the swept corpus.** Upstream jxl-rs rejects this container with `InvalidBox` (its out-of-order `jxlp` boxes arrive 0, 2, 1, 3, so a frame starts in a box that does not have all logically-earlier boxes physically before it). `djxl 0.12.0` decodes it, and this fork's decode is **byte-identical** to djxl's — so upstream is stricter than the reference implementation and porting that rejection would refuse a file libjxl reads. The fixture now lives in `resources/test/` where the six automatic sweeps exercise it. Likewise `patches_ec_upsampling_dim_shift.jxl`: upstream expects `PatchesUnsupportedMixedUpsampling`, but `djxl` calls the 49-byte file truncated, which is exactly what this fork reports, so the ported test asserts clean rejection rather than upstream's validation-order artifact.

### Fixed
- **Metadata boxes declared with size 0 ("extends to end of file") were rejected or dropped.** ISOBMFF lets any box declare size 0, meaning it runs to EOF, and libjxl accepts that — the box-size comment in `box_parser.rs` even said "every consumer below treats `u64::MAX` as until EOF", but none of them did: `Exif`, `xml ` and `jxli` returned `InvalidBox`, and `brob` was silently skipped, so a trailing `Exif` box written that way was lost. The four buffering paths now share one `fill_metadata_box` helper that reads an unsized box in bounded 64 KB chunks, treats a zero-length read as the normal terminator rather than truncation, and keeps the same 16 MB ceiling so a file cannot make the decoder buffer without bound. Regression tests `exif_box_payload_sizes` and (behind the `jpeg` feature, which supplies brotli) `exif_brob_box_payload_sizes` — all six upstream EXIF fixtures now yield the same 166-byte payload, whether the box precedes the codestream, follows it with a finite size, or follows it with size 0.

### Fixed
- **A 61-byte file could panic the decoder.** `group_size_for_channel` in `render/internal.rs` did `ty.unwrap()` on a channel's pipeline type. Channels no stage consumes have no type at all, and callers legitimately ask for their scratch buffers — VarDCT always decodes three colour channels while a grayscale pipeline only ever reads the first — so a grayscale non-XYB VarDCT frame crashed with `Option::unwrap()` on `None`. The data written to such a buffer is discarded, so any type is acceptable; the check now only fires when a type is actually present and disagrees. Ported from upstream jxl-rs. Regression test `fuzzer_vardct_grayscale_unused_channel` on `tests/testdata/vardct_grayscale_unused_channel.jxl`. Predates the 2026-09-08 out-of-order fixes.

### Fixed
- **A 153-byte file could hang the decoder forever.** `tests/testdata/ooo_jxlp_with_trailing_bytes.jxl` — an out-of-order `jxlp` stream whose header needs more codestream than its boxes carry, followed by trailing container bytes — spun until killed, in header parsing (`--info` hung too). The non-section refill loop retried on `input.available_bytes() > 0` alone, with no progress requirement: the trailing bytes parse as a box claiming ~3 GB that the box parser never turns into codestream, so `available_bytes()` stayed positive forever and the loop never exited. The retry now requires that the round actually moved — it added codestream, drew bytes from the caller's input, or grew the buffer — and otherwise returns `OutOfBounds`, which is what upstream returns. Bytes that only become reachable after the caller's input runs dry (over-read container bytes, out-of-order `jxlp` payloads not yet spliced in) surface as `c > 0` on the round that injects them, so the same test covers them; the separate `buffered_leftover()` retry added in `522d173` is subsumed and gone. Predates the 2026-09-08 out-of-order fixes — verified against a build at `402c4ce`. Regression test `ooo_jxlp_with_trailing_bytes_does_not_hang` (upstream jxl-rs has the same fixture and test name); the module now runs in 0.02 s instead of timing out at 20 s. All ten out-of-order repro files still decode, pixel-identical to `djxl 0.12.0`.

### Added
- **Synced all 18 missing upstream jxl-rs regression fixtures** and ported their tests (`src/tests/jxlrs_testdata_ports.rs`). `issue865_large_toc.jxl` and `ooo_jxlp_empty_dc_group_boxes.jxl` went into `resources/test/`, where `all_jxl_fixtures()` sweeps them automatically — both pass all six sweeps. The other 16 went into `tests/testdata/`, which is not swept, so each got a ported test asserting upstream's expectation.

  **3 of the 9 ported tests pass; 6 fail, and are left failing on purpose** — see `docs/UPSTREAM_SYNC.md` "testdata sync (2026-09-09)" for the table. The two that matter most are robustness bugs on untrusted input: `ooo_jxlp_with_trailing_bytes.jxl` (153 B) **hangs** the decoder indefinitely, in header parsing — upstream fixed exactly this and keeps the fixture to prevent it — and `vardct_grayscale_unused_channel.jxl` (61 B) **panics** with `Option::unwrap()` on `None` at `render/internal.rs:160`. Neither is caused by the 2026-09-08 out-of-order fixes; both predate them.

### Added

- **`container_boxes` fuzz target** — structure-aware fuzzing of the container
  layer. Raw-byte fuzzing essentially never produces a well-formed out-of-order
  container, so the fuzzer input is a *recipe* (how many `jxlp` boxes, where to
  cut the codestream, which boxes are empty, what order they appear in the file)
  wrapped around a fixed valid codestream. The oracle is differential: splitting
  and reordering a codestream across `jxlp` boxes must not change a single
  output pixel, and a legal layout that fails to decode is a finding. 142754
  runs in 91 s, no crashes. The five out-of-order `jxlp` defects fixed in
  `08174de..ba36404` were all found by hand; this is the target that would have
  found them.

### Documentation

- `docs/measurements/cancellation-latency-decomposition-2026-09-08.md` —
  **corrects** an earlier claim in this series. Worst-case cancellation latency
  on 108 MP VarDCT is *not* caused by sparse `check_cancelled()`: with every
  check site instrumented (including the `stop.check()` calls inside the rayon
  closures, which do not go through `check_cancelled`) the longest span with no
  check is ~3 ms. The tail is rayon draining in-flight group tasks after the
  short-circuit — max latency rises from 12.0 ms at 1 thread to 21.3 ms at 12
  while the decode gets 7x faster. Median 1.1-1.5 ms, p95 5-9 ms. No code
  change; the earlier proposal to add per-group checks was withdrawn.
- `docs/measurements/streaming-container-guidance-for-jxl-encoder-2026-09-08.md`
  — decoder-side constraints on the encoder's streaming-output container shape
  (jxl-encoder streaming refactor #11, chunk 8). Out-of-order `jxlp` is readable
  by libjxl alone today (`jxl-oxide 0.12.6` rejects every such file); empty
  `jxlp` boxes are correct and mandatory if out-of-order is used at all; and a
  permuted TOC must keep `HfGlobal` ahead of the AC groups or decoders lose
  mid-frame cancellation and progressive rendering. Staged here because that
  repo was out of scope; it belongs in `jxl-encoder/docs/JXL_ENCODER_LEARNINGS.md`.
- `docs/UPSTREAM_SYNC.md` records libjxl/jxl-rs#956 against the #752 row, and
  which of the five out-of-order `jxlp` defects are fork-only.

### Changed

- **Third-party lockfile refreshed within the existing requirements** (`2671e44`).
  `Cargo.lock` only — no manifest requirement moved. 69 packages advanced,
  notably `lcms2` 6.1.1 → 6.2.0 and `lcms2-sys` 4.0.6 → 4.0.7 (the ICC path),
  `brotli` 8.0.3 → 8.0.4 and `brotli-decompressor` 5.0.1 → 5.0.3 (JXL
  metadata/ICC decompression), `libc` 0.2.186 → 0.2.189, `cc` 1.2.64 → 1.4.4,
  `zerocopy` 0.8.52 → 0.8.56, `thiserror` 2.0.18 → 2.0.20 and `exr` 1.74.0 →
  1.74.2. `getrandom` 0.4.2 → 0.4.3 drops its `wit-bindgen` / `wasm-*` backend
  subtree; `flate2` 1.1.10 pulls in `zlib-rs` 0.6.7. `archmage` /
  `archmage-macros` (0.9.26) and `zenbench` (0.1.8) were deliberately **held**
  so this does not move the zen-family graph.

  Verified on aarch64-apple-darwin: `--all-features` 1095 passed / 2 failed and
  `--no-default-features` 973 passed / 2 failed, both clippy legs clean under
  `-D warnings`, `cargo fmt --all --check` clean. The 2 failures are identical
  in both configurations and are the pre-existing gaps
  `PARITY_INVESTIGATION.md` line 338 already names — `test_debug_cmyk_layers`
  and `test_debug_multiple_layers_noise_spline`. This change touches no source.

  **Running the corpus-backed tests locally needs `CODEC_CORPUS_PATH`.** Without
  it, 103 `feature_tests` fail the deliberate `ZENJXL_ALLOW_MISSING_CORPUS`
  assertion (working as designed — a loud failure, not a silent skip). The
  resolver in `zenjxl-decoder/src/tests/parity.rs` only probes
  `../../codec-eval/codec-corpus/jxl` and `../../../codec-eval/…`, neither of
  which exists in this workspace layout; the corpus actually lives at
  `~/work/zen/codec-corpus/jxl` (87 MB), so
  `CODEC_CORPUS_PATH=~/work/zen/codec-corpus` is what makes those 103 tests run.

### Fixed

- **Large `cjxl --output_mode=2` files were rejected as "Invalid ISOBMMF
  container".** `MAX_BUFFERED_BOXES` was 1024; the number of `jxlp` boxes held
  ahead of the one being decoded scales with image size, and a 12000x9000
  `-e 7 --output_mode=2` file needs 1724 of them at once. libjxl's limit is
  `kNumBuffersLimit = 1 << 20` (read from a libjxl 0.13.0 tree,
  `lib/jxl/decode.cc:558`, enforced at `decode.cc:1996`); upstream jxl-rs has
  no cap at all, so this one was a fork-only regression. The payload bytes are
  still allocated fallibly, which is what actually bounds the memory.
  Regression test `ooo_jxlp_buffers_more_than_a_thousand_boxes`.

- **An empty out-of-order `jxlp` box was treated as end of input.** `cjxl
  --output_mode=2` emits 12-byte `jxlp` boxes that carry an index and no
  payload. Two bugs followed: (1) `BufferingOooJxlp` with nothing left to read
  still asked the input for bytes, and a zero-length read returns `Ok(0)` --
  which every reader here treats as end of input -- so the box was never
  stored and every later call failed with `OutOfBounds(0)` (in the chunked
  path this showed up as a hang, not an error); (2)
  `try_inject_next_buffered_jxlp` spliced in one buffered payload and
  returned, so an empty one left the parser looking for the next box *in the
  file* while later indices were still buffered -- at end of file an
  unsatisfiable read. A box with no payload is complete as soon as its header
  is consumed, and injection now continues until a non-empty payload lands.
  Same root cause as upstream libjxl/jxl-rs#956, in this fork's diverged
  shape. Regression test
  `ooo_jxlp_empty_box_does_not_stop_the_injection_chain`.

- **The decoder gave up while it still held the rest of the codestream.** Both
  header-refill paths used `input.available_bytes()` as their only "can I get
  more data" test. With `cjxl -e 7 --output_mode=2` the boxes that complete the
  image header are written at the *end* of the file, so the caller's input is
  drained long before the header is and the remaining bytes sit in the box
  parser's out-of-order `jxlp` buffer; the decoder reported a truncated file
  while holding them. Both paths now also consult
  `BoxParser::buffered_leftover()`, and only retry after a round that made
  progress so a file that can never be completed still terminates. Regression
  tests `ooo_jxlp_header_completed_after_input_eof` and
  `truncated_ooo_jxlp_file_still_fails`.

- **Codestream sections spanning a `jxlp` box boundary failed to decode.** A
  round of section reading stops at the end of the current codestream box; if
  it could not finish a single section it reported `NeedsMoreInput` and the
  caller saw "Source file truncated", even though the bytes that finish the
  section were in the very next box. Any container whose `jxlp` boxes are
  smaller than a section was undecodable, **in index order too** -- `djxl
  0.12.0` and upstream jxl-rs decode those. The read loop now continues to the
  next box while the round made progress. Regression test
  `small_in_order_jxlp_boxes_decode` builds the container in-test at 4/16/64
  bytes per box, so no fixture is committed.

- **The same file decoded differently depending on the CPU, in three separate
  places.** Six hand-written SIMD tiers dispatch at runtime, and nothing
  checked that they agreed. The fuzzers could not have found any of this:
  `fuzz/` builds with `default-features = false`, so it only ever exercises the
  scalar tier.
  - `round_store_u8`/`round_store_u16` documented out-of-range input as
    "unspecified", and the tiers duly disagreed. A **negative sample stored 255
    on avx512 and 0 on every other tier** — a black/white inversion selected by
    the CPU — because `_mm512_cvtusepi32_epi8` (`vpmovusdb`) reads its i32 lanes
    as unsigned. The reachable caller is the Gamma/DCI branch of
    `XybToU8Stage`, which clamps the *absolute* value before the transfer
    function and restores the sign with `copysign`; measured on
    `3x3_srgb_lossy.jxl`, samples from **-44.6 to +262.3** reach that store, and
    reproducing the avx512 conversion on neon flips 7 of its 36 output bytes.
    A second divergence was found while writing the test: **large positive
    samples stored 0 on sse42/avx and 255 on neon**, because `cvtps_epi32` maps
    out-of-range floats (`+inf` included) to `INT_MIN` while `vcvtq_s32_f32`
    saturates to `INT_MAX`. Both are fixed by clamping in float space *before*
    the integer conversion, at the trait layer so every caller is covered
    (728e969).
  - **Exact halves rounded away from zero on the scalar tier and to even on all
    five SIMD tiers.** Ties-to-even is what the hardware rounding mode gives, so
    the scalar outlier moved. This is the tier that runs on **i686**, on wasm
    without simd128, and in the fuzzers, so the crate's "matches djxl
    bit-for-bit" claim did not hold there (728e969).
  - **A lossless file decoded differently per CPU.** `hsqueeze`/`vsqueeze` split
    at `h & !(lanes - 1)`, sending leading rows through the vector body and the
    remainder through a scalar tail — two independent implementations, the body
    in wrapping i32 and the tail in i64 narrowed with `as i32`. They agree until
    something overflows i32 and then diverge, because `diff / 2` does not
    commute with wrapping; for `(0, i32::MAX, i32::MIN, i32::MAX)` they returned
    `(1700091220, -1700091221)` vs `(1073741823, -1073741824)`. Since the split
    point is the lane count, the output moved with the CPU. The duplicate is
    deleted: the tail now calls the same `unsqueeze_impl` at `LEN == 1`. Streams
    that do not overflow — everything a valid encoder emits — decode to exactly
    the same bytes as before (e04d033).
- **A 256-cluster context map panicked (debug) or silently decoded nothing
  (release).** `Histograms::decode` computed `num_histograms` as
  `*context_map.iter().max().unwrap() + 1` in **u8**, while both sibling sites
  (`Histograms::num_histograms`, `verify_context_map`) widen first. Cluster
  index 255 is legal — `decode_context_map` rejects only values above
  `u8::MAX`, and `verify_context_map` requires every value below the maximum to
  be present, so a 256-cluster map is constructible — and `255u8 + 1` overflows:
  a panic under debug assertions, and a wrap to zero in release, leaving
  `uint_configs` empty and the codes decoded for no histograms at all. Now
  widened to `usize` before the add.
- **Two entropy sub-streams were never validated with `check_final_state`**: the
  patches dictionary and the permuted TOC. That check verifies the reader's
  deferred errors, the bit reader's, and the ANS final-state checksum, and every
  other sub-stream in the decoder already ran it (splines, the modular tree,
  coefficient orders, ICC, the context map), as does libjxl. Corruption in
  either is now caught at the sub-stream that carries it, with
  `AnsChecksumMismatch`, instead of incidentally further downstream. **This is
  hardening, not a silent-corruption fix**: a randomized search of 200,000
  one-to-three-byte corruptions per fixture across `has_permutation`,
  `has_permutation_with_container` and both `grayscale_patches` fixtures, plus
  an exhaustive single-bit sweep of `has_permutation.jxl`, produced 160 inputs
  that these checks reject and **zero** that were accepted without them — the
  downstream section-length and bit-padding checks caught every one, just later
  and with a less specific error.
- **The `PR` workflow had failed every run**, on a check nobody was reading.
  `ci/pull_request_checks.sh`'s `test_copyright` (inherited from upstream libjxl
  tooling) requires both the "Copyright (c) the JPEG XL Project Authors." and
  "Use of this source code is governed by a BSD-style" lines within the first
  ten lines of every tracked text file outside `third_party/`, and twelve files
  lacked them: `.cargo/wasm-runner.sh`, `apidoc/tests/public_api_doc.rs`, the
  four `scripts/upstream-audit/` scripts, `zenjxl-decoder/benches/kernel_tiers.rs`,
  `zenjxl-decoder/examples/heaptrack_decode.rs`, three `zenjxl-decoder/tests/`
  files, and `zenjxl-decoder-cli/tests/spot_low_memory_regression.rs`. Headers
  added verbatim from the adjacent files that already carry them, with `#`
  markers for shell and Python and the block placed under the shebang where
  there is one. `ci/pull_request_checks.sh` is standalone and now passes both
  its checks locally. **The workflow itself remains unverified**: it triggers
  only on `pull_request`, and this repo is worked directly on `main`, which is
  precisely why it stayed red unnoticed — a workflow that can only fire on pull
  requests, in a repo that never opens them, is either a reason to start using
  PRs somewhere or a permanent red mark that means nothing.
- **The fuzz regression harness could still pass without replaying a seed.**
  b952a93 already made the `Fuzz regression` CI step a real gate (it exits 1 on
  a missing or empty `fuzz/regression/` instead of the old
  `cargo test … 2>/dev/null || echo …`, which reported green for the #54 seeds
  on the same push whose fuzz targets crashed on them). One vacuity path
  remained on the harness side: `zenutils_fuzz::RegressionSuite` documents a
  missing or empty seed directory as a clean no-op, and the workflow's
  `ls fuzz/regression/ | wc -l` counts `README.md` and dotfiles that the suite
  skips — so a corpus stripped to its README passed both checks and replayed
  nothing. The risk is sharper here than in sibling codecs because the corpus
  lives one level above the crate, outside `CARGO_MANIFEST_DIR`. The harness now
  asserts at least `MIN_SEEDS` (21) *replayable* files, counted with the suite's
  own filters. Mutation-verified: removing the corpus and injecting a panic into
  the `decode` target each fail the test with exit code 101.
- **Both `test-wasm` legs went red the moment that assertion landed**, because
  the harness located the corpus with `CARGO_MANIFEST_DIR.join("..")` — a path
  carrying a literal `..` component, which WASI's sandboxed resolution refuses
  to traverse even though `.cargo/wasm-runner.sh` preopens both the crate
  directory and the repo root. `read_dir` therefore failed under wasmtime, the
  replayable count came back 0, and the new assertion fired. It had been hiding
  behind the old no-op-on-missing-directory behaviour: the wasm legs were
  replaying nothing and reporting green. The harness now uses `.parent()`,
  which names the same directory with no `..` to resolve, so the corpus is
  reachable on wasm too. Verified under wasmtime locally on both legs
  (`--no-default-features` and `--features wasm128`): all 21 seeds replay.

### Added

- **A cross-tier differential decode gate** (`tests/cross_tier_determinism.rs`).
  `archmage::testing::for_each_token_permutation` disables SIMD tokens
  process-wide, so `summon()` falls through and the *whole decoder* — not one
  kernel — runs on the lower tier; the test decodes a fixture grid under every
  permutation the host supports and compares the results. Fixtures whose decode
  carries no float quantization onto the output path must be **byte-identical**
  when decoded with dithering off; float-pipeline
  fixtures are held to an envelope of at most 1 per byte and 0.1% of the image,
  because `mul_add` is fused on avx/avx512/neon and unfused on sse42/wasm128
  (which have no FMA instruction), so those tiers round once versus twice. That
  envelope is two orders of magnitude tighter than any of the defects above,
  all of which move a byte between 0 and 255. Per-sample rules the envelope
  cannot see are pinned exactly instead by `round_store_u8_contract` in
  zenjxl-decoder-simd, which runs on every tier via
  `test_all_instruction_sets!`. Measured on aarch64 across 25 permutations:
  worst per-byte difference 1, worst differing fraction 0.0122%. Coverage is
  bounded by the host — an aarch64 machine cannot execute the x86 tiers — so
  the test prints the permutations it actually ran, making an absent tier
  visible in the log rather than silently green (2997306).

  Two follow-up corrections, both prompted by CI on platforms this host cannot
  run (15c44a9). Exact-set membership is now **measured with `jxlinspect`, not
  inferred from filenames**: the first version classified
  `squeeze_empty_residual.jxl` as lossless because of its name, and
  windows-11-arm failed with "1 of 16384 bytes differ (max 1)" while the same
  fixture was byte-equal on aarch64 macOS — it is in fact `64x64, lossy`, as is
  `squeeze_alpha.jxl`. Both moved to the envelope, where a 1-ULP
  fused-vs-unfused difference that only crosses a rounding boundary on some
  codegen belongs. The criterion is now stated rather than assumed — 8-bit
  output (`k / 255.0 * 255.0` round-trips exactly in f32, which is untrue at 10
  or 16 bits), an sRGB transfer function, and no spline or noise synthesis —
  which also moves `hdr_pq_test`, `hdr_hlg_test`, `pq_gradient`, `splines` and
  `spline_on_first_frame` out despite their headers reading
  "(possibly) lossless". `squeeze_edge.jxl` stays, and is the fixture that
  matters for the squeeze inverse: 513x513 is not a multiple of any lane count,
  so the decode crosses from the vector body into the scalar tail. Second, the
  tier comparison now forces `parallel = false`, since it defaults to `true`
  with the `threads` feature and rayon scheduling varies with core count —
  otherwise a scheduling difference could be reported as a tier difference; a
  companion `decode_is_deterministic_when_parallel` covers the parallel path by
  holding the tier fixed and varying nothing.

- **The root fuzz package now builds with `all-simd`**, so fuzzing exercises the
  SIMD tiers instead of only the scalar one. It pinned `default-features =
  false`, which is the structural reason two of the three CPU-dependent decode
  defects above were unreachable by fuzzing: the avx512 negative-sample
  inversion and the squeeze inverse's vector body were not compiled into the
  fuzz binaries at all. Tier selection is at runtime, so a fuzzing host now
  reaches whatever it supports — on the x86 CI runners the avx/avx512 path. The
  nested `zenjxl-decoder/fuzz/` package already used default features and needed
  no change. All 21 committed regression seeds replay clean with SIMD enabled.

- **A `Fuzz targets compile` gate covering all six fuzz targets, on push and on
  pull requests.** Three of them were reached by no workflow at all:
  `decode_parallel` was missing from the `Fuzz` campaign matrix, and the whole
  nested `zenjxl-decoder/fuzz/` package (`decode`, `decode_header`) is invisible
  to every root-level cargo command because it declares its own `[workspace]`
  table — `.clusterfuzzlite/build.sh` globs the *root* `fuzz/fuzz_targets/`, so
  it does not cover it either. They could rot indefinitely with every workflow
  green. The gate runs `cargo check --all-targets` per workspace on stable,
  which catches the same class of rot as `cargo fuzz build` (type and
  resolution errors) without nightly or per-target sanitizer codegen. All six
  still compiled when it was added. `decode_parallel` is now also in the
  campaign matrix, and the campaign itself is skipped on pull requests
  (`if: github.event_name != 'pull_request'`) so the new PR trigger buys the
  cheap gate without an hour of sanitizer builds per PR.

- **Animation frame seeking** (issue #11; port of upstream jxl-rs #678 +
  #702, adapted to this fork's parser). `JxlDecoder::scanned_frames()`
  returns a `VisibleFrameInfo` per visible frame parsed so far (index,
  duration, file offset, `is_keyframe`, name) with a
  `VisibleFrameSeekTarget`; `JxlDecoder<WithImageInfo>::start_new_frame`
  repositions the decoder so that feeding raw file bytes from
  `target.decode_start_file_offset` yields that frame, passing over the
  intermediate visible frames internally. Seeks are bit-exact with a
  from-start decode: the decode start is resolved through blending-source,
  patch-dictionary and LF-frame dependencies; the container box state
  (`jxlc`/`jxlp`, frames straddling box boundaries included) is restored;
  and the frame counters that seed the noise RNG are restored. New
  `JxlDecoderOptions::scan_frames_only` / `with_scan_frames_only` parse only
  frame headers and TOCs to build the seek table without decoding reference
  frames. Containers with out-of-order `jxlp` boxes report
  `seek_target: None`. The inner API's `start_new_frame` returns the new
  `Error::SeekBeforeImageInfo` (`ErrorClass::OutputConfiguration`) when
  called before the image header. Covered by a corpus-wide sweep that seeks
  to every visible frame of every fixture.

### Fixed

- **Scalar `i32` `abs` panicked on `i32::MIN`** (#54). A corrupt stream can
  leave `i32::MIN` in a quantized coefficient; `adjust_quant_bias` takes its
  `abs`, and the scalar SIMD tier used `i32::abs`, which panics under overflow
  checks (the fuzz build) where every vector tier wraps. Now `wrapping_abs`,
  matching the vector tiers.
- **Output buffers are charged against `max_memory_bytes`** (#55). The
  convenience decoders (`decode`, `decode_with`, `reconstruct_jpeg*`) allocate
  cache-line-padded output rows, so a stream that passes `max_pixels` could
  still request far more than its pixel count suggests — the farm's seed is a
  1×235875981 image (under the 256 MP default) whose padded RGB output is
  64 B/row = 15.1 GB, and on an overcommitting kernel the allocation
  "succeeded" and the prefault OOM-killed the process. The padded footprint
  is now reserved from the decoder's memory tracker (shared with its internal
  buffers) before the allocation; the seed fails with
  `LimitExceeded { resource: "memory_bytes" }`.
- **`ready_image_area` underflowed on an empty strip.** The low-memory
  pipeline's readiness rectangle was built with `bool::then_some`, whose
  argument is evaluated before the condition, so a strip with `x1 <= x0`
  (a 3-px last group column inside a 7-px border) computed `x1 - x0` anyway:
  a panic under overflow checks (debug builds, the fuzz build) and a
  wrapped-then-discarded value in release. Now `then` (lazy), and the
  remaining border subtractions saturate. Found by the `permuted_toc_tiny_
  last_column_*` tests, which only ever ran in release on CI.
- **JPEG-reconstruction writer could silently emit corrupt streams** (issue
  #56, 2026-08-26 ultracode sweep, adversarially verified): `write_huffman`
  wrote ZERO bits for any symbol missing from its DHT (the zenjpeg #194/#196
  mechanism); the progressive scan writer substituted the DC table for a
  missing AC table and silently skipped pending EOB-run flushes; and
  `from_counts_values` tolerated DHT counts/values mismatches, leaving
  symbols codeless. Now: a sticky missing-symbol flag on the bit writer is
  checked at every scan flush (loud `InvalidJbrd` instead of corrupt bytes),
  progressive scans require the table class they declare, EOB-run flushes
  error on a missing table, and counts/values consistency is validated at
  table build. All 8 byte-exact reconstruction fixtures still pass.
- `take_jpeg_reconstruction` no longer swallows serialization errors with
  `.ok()` — a failed reconstruction is recorded and exposed via the new
  `jpeg_reconstruction_error()` accessor, distinguishable from "no jbrd box".
- Corpus-backed feature tests no longer skip silently when codec-corpus is
  absent: they fail loudly unless `ZENJXL_ALLOW_MISSING_CORPUS=1` is set
  explicitly (CI sets it, visibly, in ci.yml).

The next release is **0.4.0**: the entries under "Changed (BREAKING)" and
"Removed (BREAKING)" ship together as one breaking batch.

### Changed (BREAKING)
- `JxlDecoder::flush_pixels` (both states) returns `Result<bool>`: `true`
  when new pixels were written to the buffers since the previous call,
  `false` for a no-op flush, so callers can skip redundant post-processing
  (upstream jxl-rs d782c19, #755). A flush before any frame data now also
  returns `false` without running the parser -- previously it silently
  derailed header staging so the next `process()` call consumed the rest of
  the file before returning frame info. (8fea664)
- The `JxlPixelFormat::rgba8/rgba16/rgba_f16/rgba_f32` constructors declare
  their `num_extra_channels` extra channels as not-requested (`None`)
  instead of requesting every extra channel plane at the color format
  (upstream c5528f6, #767). Callers that passed `num_extra_channels > 0`
  and supplied per-channel buffers now pass only the color buffer, or fill
  the `extra_channel_format` entries explicitly. (b1beede)
- `JxlColorType::add_alpha` returns `Option<JxlColorType>` (`None` for the
  new `Cmyk` variant, which has no alpha-carrying counterpart) (upstream
  29a3e5e, #891). (8fc49cc)
- `OwnedRawImage::prefault_parallel` (a `threads`-only helper) takes the
  decoder's `parallel` flag and no-ops when the decode is sequential or the
  buffer is small, instead of always pre-faulting. (838c313)
- The public `Error` is now wrapped as [`whereat::At<Error>`](https://docs.rs/whereat)
  via the `Result` alias, so decode errors carry a `file:line` source location for
  server-side stack traces. Match on the cause with `e.error()` (borrow) or
  `e.decompose().0` (owned); `into_inner()` is deprecated. The low-level
  bitstream/entropy hot path keeps a bare `Error` (no `At<>` in inner loops);
  only the frame/render/api layer carries the wrapper. (#28)

### Removed (BREAKING)
- The no-op `JxlDecoderOptions::progressive_mode` field,
  `with_progressive_mode()` and the `JxlProgressiveMode` enum: nothing read
  the option anywhere in the decode path, so setting it silently did
  nothing (upstream 0977812, #880). The functional `reject_progressive`
  option is unchanged. (28ec44d)
- `JxlBitstreamInput::unconsume` (default method and the `BufReader` impl):
  the decoder never called it. Callers that used it to find where the file
  ended use the new `file_length()` instead (upstream 1cc9ab7, #820).
  (1c3606c)

### Added
- CMYK interleaved output: `JxlColorType::Cmyk` + `JxlPixelFormat::cmyk8()`
  decode C, M, Y from the color channels and K from the image's Black extra
  channel; requesting it on a non-CMYK image fails with the new
  `Error::NotCmyk` (upstream 29a3e5e, #891). (8fc49cc)
- `JxlDecoder::file_length()`: total length of the JPEG XL file once
  decoding finishes, so callers that over-fed the decoder can tell which
  trailing bytes were not part of the file (upstream 1cc9ab7, #820).
  (1c3606c)
- `JxlPixelFormat::rgb8/rgb16/rgb_f16/rgb_f32` constructors (upstream
  c5528f6, #767). (b1beede)
- `JxlOutputBuffer::new_with_stride`: hand the decoder a sub-rectangle of a
  larger buffer, rows `byte_stride` apart; safe implementation (no
  `MaybeUninit`, unlike upstream e883140). (c2a2da5)

### Fixed
- Premultiplied RGBA output from a grayscale image stays gray: the
  premultiply stage covered only the single source color channel, leaving
  the expanded G/B copies straight (upstream 775837f, #903). (8d71131)
- Blending now rejects reference frames saved before color transforms
  (new `Error::BlendingPreColorTransform`) and asserts full-image-size
  references, preventing out-of-bounds row access (upstream 2b4a36a,
  #902). (c0ee4b8)
- `flush_pixels` with color output ignored no longer hits a latent unwrap
  panic in the LF-preview path (`color_data_format` was unwrapped before
  the `None` check guarding it). (8fea664)
- `tests/testdata/jxlrs-865/issue865_large_toc.jxl` (5249x5377, 462-group
  TOC) with a streamed-equals-one-shot regression test (jxl-rs #865's
  incremental-parser stall; 64-bit only — the decode is 28 MP). (55444c7)
- Regression fixtures and tests ported from jxl-rs: `issue728_minimal.jxl`,
  `strategic_solid_blue.jxl` (#728/#734 squeeze boundaries), `issue772_blendbug.jxl`
  (#772 clipped blending), the #875 `multiple_lf_420` LF-group colour check and
  the e12b99b `squeeze_empty_residual` chunk-1..16 flush check; a
  `decode_parallel` fuzz target (threads on, chunked input, 3-thread pool).
  (cf1b780) A 600x600 4:2:2 JPEG-transcoded fixture (3x3 groups) with a
  byte-exact reconstruction test. (3b78c3e)
- CI: the `threads` feature is tested without `allow-unsafe`, and the crate's
  tests run on `wasm32-wasip1` under wasmtime with and without `simd128`
  (`.cargo/config.toml` carries the runner and target features). (bb63599,
  6051605, and the wasm job commit)
- **Blue-noise dithering of 8-bit output, on by default** (port of libjxl
  `stage_write.cc` / jxl-rs #841). Every `U8` conversion stage (plain, fused
  XYB→sRGB/gamma, fused linear→sRGB) adds the 32×32 pattern, indexed by
  absolute position and channel, before rounding. `djxl`'s RGB8 output is now
  reproduced byte-for-byte on `with_preview.jxl` (was 25 % of samples ±1);
  lossless 8-bit content is unchanged; `U16`/`F16`/`F32` output is never
  dithered. New `JxlDecoderOptions::dither_u8` / `with_dither_u8(false)`
  restores plain rounding. The u8-vs-f32 consistency tests' tolerance moves
  from 0.003 to 0.004 = (0.5 + 0.49219) / 255, the derived bound.
- **Out-of-order `jxlp` boxes** (ISO/IEC 18181-2 with `ftyp` minor version 1,
  as written by `cjxl --output_mode 2`; port of jxl-rs #752/#777). A `jxlp`
  box ahead of the next expected index is buffered (bounded: 1024 boxes,
  growth in 64 KB steps with fallible allocation, no upfront allocation of
  the declared size) and spliced in when its turn comes. Version-0 files
  with out-of-order boxes, duplicate indices and size-0 out-of-order boxes
  are rejected as before. `ftyp` is now required to be the second box,
  exactly once, as in libjxl.
- `Error::kind() -> ErrorClass` and the `ErrorClass` enum (re-exported from
  `zenjxl_decoder::api`): a coarse, best-effort classification of decode errors —
  `InvalidBitstream` / `LimitExceeded` / `OutOfMemory` / `Cancelled` / `Io` /
  `OutputConfiguration` / `Unsupported` / `Internal`, each documented with its
  typical HTTP status — so a server can bucket a failure without matching all
  ~130 `Error` variants. Also documented the `Error::LimitExceeded.resource`
  string values (`pixels`, `memory_bytes`, `icc_size`, `icc_amplification`,
  `extra_channels`, `reference_frames`). Additive — `ErrorClass` is
  `#[non_exhaustive]`. (#29, 4c99045)
- Re-exported `enough::StopReason` from `zenjxl_decoder::api` (alongside the
  existing `Stop` / `Unstoppable`) so a hand-rolled cancellation `impl Stop` needs
  no direct `enough` / `almost-enough` dependency; the README now shows that
  dep-free `AtomicBool` pattern. (#29, 4c99045)
- `examples/heaptrack_decode.rs`: a reusable heaptrack/valgrind harness that
  decodes a JXL file from bytes via `zenjxl_decoder::decode(..)` in a loop, for
  profiling heap-allocation behaviour. Defaults to the committed
  `resources/test/bike_web_q85.jxl` (2048×2560, 5.24 MP VarDCT photo) decoded 8×;
  a path + iteration count can be passed. Driven by `just heaptrack-decode`.
  Profiled result: heap **size** and leaks are healthy — peak 44.7 MiB (~2.1× the
  20 MiB RGBA8 output, O(image)), and leaked allocations are pinned at 31 across
  2/8/16 iterations (one-time statics, no per-decode growth). Allocation **count**
  is elevated at ~29,300/decode, dominated by ~17,400/decode of small transient
  zeroed scratch in the per-group `frame::group::dequant_and_transform_to_pixels`
  path, including the per-pass `PassInfo::num_nzeros: [Image<u32>; 3]` already
  flagged with an in-code `// TODO(veluca): reuse this allocation.` Tracked as a
  resource follow-up.
- `JxlDecoderOptions::reject_progressive` (default `false`): when `true`, decode
  fails with the new `Error::ProgressiveRejected` as soon as a progressive frame
  header is seen — before decoding its passes — for untrusted-input policies that
  forbid progressive content. A frame counts as progressive when its header has
  `num_passes > 1` or its frame type is `LFFrame`; `ReferenceOnly` (patch/blend
  dictionary) and `SkipProgressive` frames do not trip the gate, and the check
  applies to the first non-preview frame. Both additions are additive
  (`JxlDecoderOptions` and `Error` are `#[non_exhaustive]`); the probe
  (`JxlBasicInfo`) is unchanged — progressive is enforced during decode, not
  surfaced on the probe. (d749745)

### Changed
- Modular decode no longer caches one rendered tile per channel per group
  for the whole frame (78 MB on a 2333x2333 lossless decode): the
  low-memory pipeline's group-sized scratch cache is capped at zero for
  modular frames, as upstream's #812 does. (d338ee4)
- **Multi-threaded decode is faster on modular palette images and on
  VarDCT images with many groups.** The inverse palette transform runs one
  channel per rayon thread (`delta_palette` 43.6 → 67 MP/s at 12 threads,
  `issue648_palette0` 21 → 24 MP/s); the one-shot parallel render gives every
  group a disjoint tile of the output and writes it directly instead of
  rendering overlapping rectangles into temporaries and copying the whole
  image back on one thread (`multiple_lf_420` 540 → 670 MP/s, `portrait_4k_q90`
  347 → 378 MP/s at 12 threads); the first group on each thread no longer
  allocates its scratch buffers while holding the buffer-pool mutex; render
  contexts are pooled across rayon leaves instead of created per leaf. The
  per-row input-copy plan of the low-memory pipeline is computed once per
  rendered rectangle (jxl-rs f94cc26). Output is pixel-identical. (7c2d6a8,
  d588318, 95266e9)
- Single-threaded VarDCT decode is 4–12 % faster from the single-symbol
  entropy fast path (jxl-rs #787/#817), a config-420 reader specialisation and
  allocation-free, vectorised, in-place blending (jxl-rs #709/#818/#821);
  against upstream jxl-rs 0.6 every fixture of the audit set is within 8 % at
  12 threads and all but `multiple_lf_420` (1.09×) at 1 thread. (9b66aa9)
- The parallel-vs-sequential decode path is chosen per frame (more than one
  group) instead of per `process` call, so a streamed decode no longer
  switches paths mid-frame. (cf1b780)
- VarDCT decode no longer makes per-block / per-pass scratch heap allocations on
  the `frame::group::dequant_and_transform_to_pixels` hot path. The AFV transform
  arms allocated three transient `Vec<f32>`s per AFV block (a 64-element input
  snapshot plus two `4x4`/`4x8` scratch buffers); these are now fixed-size stack
  arrays, matching the sibling IDENTITY/DCT2X2/DCT4X4 arms. The per-pass
  `PassInfo::num_nzeros: [Image<u32>; 3]` non-zero-count maps (which carried an
  in-code `// TODO(veluca): reuse this allocation.`) are now reused across groups
  via a pool on `VarDctBuffers`, resized only on a dimension change and re-zeroed
  per group. Measured on `resources/test/bike_web_q85.jxl` (5.24 MP) via
  `examples/heaptrack_decode`: total allocations dropped from ~29,300/decode to
  ~3,200/decode (234,333 → 25,805 over 8 iterations, −89%), with the
  `dequant_and_transform_to_pixels` allocation site eliminated entirely. Peak heap
  (44.7 MiB) and leaked allocations (31, all one-time statics) are unchanged.
  Pure internal allocation-lifetime change, gated on a bit-identical-output
  regression test (`tests/decode_bit_identical.rs`) — no public API or output
  change. (closes #40)
- `get_distinct_slices` (the per-row multi-slice helper on the modular /
  VarDCT-LF decode hot path) no longer heap-allocates a transient `Vec` on every
  call. Because the slice count `S` is a const generic, the scratch now lives on
  the stack (`[Option<&mut [u8]>; S]`, filled by original index so no sort-back is
  needed). It was called once per scanline per modular channel, so this removes
  ~16k short-lived allocations from a 64 MP decode (the count scaled linearly with
  image area). Pure internal change — no public API or output change. (#35)

### Fixed
- **Two panics when streaming input in pieces with `parallel = true`** (the
  default): (1) in the parallel render's fragment path, an incremental batch
  whose group rectangles overlapped in x but not in y cut a fragment narrower
  than its rectangle (`JxlOutputBuffer::rect` assertion; `cafe_web_q80.jxl`
  in 30000-byte chunks); band splitting now requires disjoint columns too.
  (2) with a flush after every chunk, the flush re-sent the extra channels of
  every group the modular dry run reported, including not-yet-decoded
  neighbours of a newly decoded group, and unwrapped their missing data
  (`tirr_photo.jxl` in 30000-byte chunks); buffers without data are skipped.
  Every fixture now also decodes pixel-identically to one-shot in 4096- and
  30000-byte chunks with flushes, and in parallel with 777/4096/30000-byte
  chunks and with 1/2/3/5/8-thread pools. (cf1b780)
- Decoding a malformed Squeeze transform whose output tile has both dimensions 0
  no longer panics (`called Option::unwrap() on a None value` at
  `frame/modular/transforms/squeeze.rs:663`). `with_buffers` legitimately skips a
  both-dimensions-0 output tile (a degenerate channel that still participates in
  numbering but carries no pixels), so `do_vsqueeze_step` / `do_hsqueeze_step` can
  receive an empty `buffers` slice; both now no-op in that case (via `let Some(out)
  = buffers.first_mut() else { return }`) instead of `.first_mut().unwrap()`,
  matching the existing zero-size early-returns immediately below. There is no
  output to write, so decode output for valid inputs is unchanged. Fuzz-found via
  target `decode` (#46); repro gated in `fuzz/regression/`.
- Decoding a malformed modular stream whose reference-channel pixel reaches
  `i32::MIN` no longer panics (`attempt to negate with overflow` inside
  `num-traits`). `precompute_references` (the MA-tree decision-property
  precomputation in `frame/modular/decode/common.rs`) now takes `wrapping_abs()`
  of the reference value instead of the panicking `num_traits::abs`, matching the
  sibling neighbour properties in `frame/modular/tree.rs` and the C++ reference's
  `std::abs(int32_t)` wrap. This is a decision property, not a pixel output, so
  output for valid inputs is unchanged. Fuzz-found via targets `decode` (#45) and
  `decode_with_limits` (#44); both repros gated in `fuzz/regression/`. (c239d544)
- The published crate's test suite now builds. `resources/test/` (~31 MB, 155
  fixtures) is not packaged (it exceeds the crates.io size budget), so the tests
  no longer reference it at compile time: the 17 `include_bytes!` fixtures and the
  `for_each_test_file!` proc macro (which read the directory during macro
  expansion and panicked when it was absent — `cargo test` on the published crate
  failed to compile at all) are replaced by runtime resolution. Fixtures resolve
  to the local checkout when present (the normal dev/CI case, no network),
  otherwise download on demand via the `codec-corpus` crate; resolution panics
  loudly on failure, so there is no silent skip. Helpers live in
  `crate::util::test` (`fixture_dir`/`fixture_path`/`fixture_bytes`/
  `all_jxl_fixtures`); the four `for_each_test_file!` sweeps became runtime sweeps
  that report every failing fixture together. The integration test
  (`decode_bit_identical.rs`) and decode benchmark resolve fixtures the same way.
  (#8)
- docs: the `JxlDecoderLimits::max_pixels` field doc stated the default was
  `2^30 (~1 billion)`, but the actual default is `1 << 28` (~256 megapixels).
  Corrected the doc comment to match the code and noted that `restrictive()`
  lowers it to a 120-megapixel house cap. Doc-only; no behavior change. Found in
  a production-readiness audit.
- docs(readme): the Basic decode example now shows a real decode-to-pixels flow
  (`width`/`height`/`data`/`channels` off `JxlImage`) instead of stopping short,
  and documents the output format (8-bit interleaved RGBA8/GrayAlpha8, straight
  alpha by default). Corrected the limits table (default `max_pixels` is 2^28
  ~256M not 2^30; `restrictive()` `max_pixels` is 120M not 100M; default
  `max_memory_bytes` is 4 GB / 2 GB-on-32-bit, not `None`) and the cancellation
  section (the `stop` field is `Arc<dyn enough::Stop>` defaulting to the
  `enough::Unstoppable` no-op; `almost_enough::Stopper` at `0.4` is how you
  actually cancel). Found by an insulated external-developer usability test.

### Docs
- Overhauled the repo-root `README.md` to the zen crate conventions (badge row
  gains lib.rs and drops the `branch=` pin; adds `## Quick start`; documents
  `Error::kind`/`ErrorClass` for server-side bucketing), fixed the
  `JxlDecoderOptions` examples to the `#[non_exhaustive]` builder form (the old
  `JxlDecoderOptions { .. }` struct-literal examples could not compile in a
  downstream crate), corrected the stale `JxlImageInfo::animation` reference to
  `JxlBasicInfo::animation`, and split the crates.io README into a generated,
  CI-badge-only `README.crates.md` (`readme = "../README.crates.md"`).

## [0.3.10] - 2026-06-11

### Added
- `JxlDecoderOptions::adjust_orientation` is now load-bearing in the render
  pipeline. When `true` (the default, "Correct") the stored EXIF/container
  orientation is baked into the output as before; when `false` ("Preserve") the
  bake is skipped — pixels are emitted in their stored (coded) orientation and
  dimensions. `JxlBasicInfo` gains `coded_size` (stored dims, never transposed)
  and `intrinsic_orientation` (the stored orientation tag, regardless of mode);
  `JxlBasicInfo::size` and `JxlBasicInfo::orientation` now describe the *emitted*
  pixels (display dims + `Identity` in Correct mode; coded dims + the stored
  orientation in Preserve mode). All four are additive (`JxlBasicInfo` is
  `#[non_exhaustive]`). (63a0163)
- Versioned public-API surface snapshots at `docs/public-api/<crate>.txt` (zenjxl-decoder, zenjxl-decoder-macros, zenjxl-decoder-simd), regenerated by `zenjxl-decoder/tests/public_api_doc.rs` on every `cargo test` (`ZEN_API_DOC=check` verifies in CI, `=off` skips); justfile `api-doc` / `api-doc-check` recipes.

### Fixed
- `decode()` / `decode_with()` now capture `jhgm` (gain map), `Exif`, and
  `xml ` boxes that follow the codestream — the layout jxl-encoder's
  `append_gain_map_bundle` writes — instead of returning `None` for them
  (closes #20). After the last frame, the decoder drains the remaining
  container boxes; the low-level API gets the same drain via one extra
  `process()` call. Boxes trailing a multi-frame (animation) codestream are
  still only reachable through the low-level API.
- Spot-colour / extra-channel images (e.g. the `spot.jxl` conformance image) no
  longer panic in the low-memory render pipeline. The user-output save-stage
  output-buffer index was the absolute extra-channel index (`1 + i`), but the
  caller's output-buffer list is *packed* — one slot per *requested* channel,
  with `None` extra channels (e.g. alpha folded into interleaved colour output)
  skipped. A `None` gap before a requested extra channel made the absolute index
  overshoot the packed buffer Vec, panicking ("index out of bounds") in
  `check_buffer_sizes`. The index is now a packed running counter matching
  `num_api_buffers` (and upstream jxl-rs's `save_idx`). Regression test:
  `zenjxl-decoder-cli/tests/spot_low_memory_regression.rs`. (fork-introduced
  regression; upstream jxl-rs is unaffected)

## [0.3.9] - 2026-06-09

### Added
- `JxlDecoder::vardct_quantizer()` and the `VardctQuantizer` type
  (`global_scale`, `quant_lf`, `inv_global_scale()`): recover the first regular
  VarDCT frame's quantizer from a decoded JXL, so callers can estimate the lossy
  encode quality without re-parsing the bitstream. Captured when the first
  regular frame's `LfGlobal` is decoded; `None` for Modular (lossless) images
  and LF/preview helper frames (7abce76).
- `reconstruct_jpeg` / `reconstruct_jpeg_with` (`jpeg` feature): one-shot
  pure-Rust reconstruction of the original JPEG bytes from a JXL with a JBRD
  box — the in-crate equivalent of `djxl --reconstruct_jpeg` (f9ce869d).

### Fixed
- **JPEG (JBRD) reconstruction byte-exactness**, found via a cross-crate
  round-trip conformance gate:
  - Progressive (SOF2) JPEGs now reconstruct byte-for-byte (spectral selection,
    successive approximation, EOB-run coding, reset_points/extra_zero_runs);
    previously a baseline stream was written for progressive scans (9409e96f).
  - Grayscale reconstructed an all-zero (truncated) image — the lone luma
    component was read from JXL channel 0 instead of the Y channel (1) (f9ce869d).
  - SOF1 (extended-sequential) and SOF2 SOF markers were silently dropped from
    the marker stream; now emitted (f9ce869d).
  - Restart (DRI) markers were never emitted (driven by the progressive-only
    reset_points list); now interval-driven in the baseline writer (f9ce869d).
  - Progressive Huffman tables are now tracked through marker order (a
    progressive JPEG redefines table slots per scan) (9409e96f).
  - EXIF / XMP / ICC metadata round-trips byte-exact (6427818f, closes #19):
    `brob` (brotli-compressed) `Exif`/`xml ` boxes are decompressed and
    re-stitched into their APPn markers, and the chunked ICC profile is
    recovered from the codestream color encoding and re-split into
    `ICC_PROFILE` APP2 markers. Reconstruction defers metadata stitching to
    `take_jpeg_reconstruction` (container boxes follow the codestream).
  - Trailing metadata boxes are now drained for **large** codestreams too. The
    `Exif`/`xml `/`brob` boxes follow the frame's codestream; for small files
    they were incidentally read during frame decode, but a codestream larger
    than the read-ahead window left them unparsed, so EXIF/XMP (incl. the EXIF
    `Orientation` / "rotflip" tag) and chunked ICC were silently dropped from
    the reconstruction. `codestream_parser` now drives the box parser through
    the trailing boxes when a JBRD reconstruction is pending (gated on
    `jpeg_recon`, so non-JPEG decodes are unaffected).

### Changed
- `zenjxl-decoder/tests/fuzz_regression.rs` now uses the shared
  `zen-fuzz-regress` test-helper crate (DEDUP-J2). Per-target payloads
  preserved verbatim; only the walk-dir + read-bytes + dispatch
  scaffolding moved out. Same `../fuzz/regression/` seed path, same
  three targets (`decode`, `decode_with_limits`, `probe`).

### Added

- `zenjxl-decoder/tests/fuzz_regression.rs` regression-harness template
  ported from zenwebp (DEDUP-J). Walks the top-level `fuzz/regression/`
  directory and runs every seed through `decode`, `decode_with` (with
  the restrictive limits the fuzz target uses), and `read_header` on
  the stable toolchain — no nightly required. Drop minimized crash
  files into `fuzz/regression/` to gate future regressions of fixed
  bugs.

## [0.3.8] - 2026-04-17

### Added

- **`basic_info()` embedded-profile guard** -- Ported from jxl-rs #745; hides `basic_info()` until the embedded ICC/color-profile box is parsed, preventing callers from observing partial image-info state. Adds integration tests using `cmyk_layers.jxl` and `basic.jxl` (10bac90, d2f2755).
- **Shared `apply_decoder_options()` helper** -- Routes both the primary `DecoderState` creation and the preview-recovery recreation through one helper so the two sites cannot drift (c6ec77c).
- **Chunked drip-decode animation stress test** -- Feeds `animation_newtons_cradle.jxl` through `JxlDecoderInner::process` in 1 KiB chunks and asserts no error or panic at any boundary, mirroring the Chrome integration repro from jxl-rs #743 (c6ec77c).
- **EC-upsampling-after-dim_shift regression tests** -- Ports the test harness from jxl-rs #741 (negative, positive, and real-file cases) so future refactors cannot silently regress the existing `check()` validation (7497d5b, 0bba6ea).

### Changed

- **Decoder options preserved across preview-frame recovery** -- When a JXL file contains a preview frame, `sections::handle_frame_finalized` previously recreated `DecoderState` for the main frame while copying only four of nine fields. `high_precision`, `premultiply_output`, `parallel`, `memory_tracker`, and `embedded_color_profile` silently reverted to defaults. Ported as the independent subset of upstream jxl-rs #743 that does not depend on the animation seek API in #678 (c6ec77c, 7181827).
- **Blanket `#![allow(dead_code, unused_imports)]` removed from `lib.rs`** -- Dead code is now surfaced and handled individually instead of suppressed crate-wide; removed 9 unused imports and added targeted `#[cfg(test)]` / `#[allow(dead_code)]` with comments where items are intentionally kept (9eef381, b83639d, PR #13).
- **Clippy passes under `-D warnings` for both `--all-features` and `--no-default-features`** -- Added `#[cfg(feature = ...)]` gates and targeted `#[allow(dead_code)]` on thread-only and jpeg-only items; removed unused imports; suppressed `field_reassign_with_default` where the `#[non_exhaustive]` struct-literal rewrite is not available to external callers (cf66668, b1b8e39, a385d59, 0020ef2).

### Fixed

- **Memory budget bypass on preview-bearing files** -- A caller asking for a restrictive `max_memory_bytes` saw the budget enforced on the preview frame but silently dropped to unlimited for the main frame; `parallel=false` was flipped back on; CMYK ICC detection misfired (c6ec77c).
- **ClusterFuzzLite build paths** -- `build.sh` referenced the upstream `jxl-rs/jxl/` subdirectory layout; corrected to the fork's root workspace and `zenjxl-decoder/resources/test/` location (ad3c929).
- **Benchmark test image paths** -- Updated from the upstream `jxl/resources/test/` prefix to `zenjxl-decoder/resources/test/` (bd7c3e4).
- **Missing copyright headers** -- Added headers to fuzz targets, the nightly fuzz workflow, and the fuzz script, caught by the `source_checks` CI job (affe469).

### Dependencies

- Bumped `rand` 0.10.0 -> 0.10.1 (ee04a49).

### Docs

- README now lists `wasm128` under the all-SIMD row and per-ISA row (already wired in `Cargo.toml` and the `-simd` crate) (13dac16).
- Added crate-level rustdoc to `zenjxl-decoder/src/lib.rs` describing the fork, entry points, SIMD dispatch, safety posture, and feature flags, with credit to upstream libjxl/jxl-rs and libjxl under BSD-3-Clause (13dac16).
- Backfilled `[0.3.6]` and `[0.3.7]` CHANGELOG sections from git log (13dac16).

## [0.3.7] - 2026-04-10

### Fixed

- **i686 address space exhaustion in test suite** -- Test suite ran out of 32-bit virtual address space under parallel execution (6835be4).
- **32-bit memory limit** -- Raised the default 32-bit memory limit to 2 GB so correctness tests fit on i686 (ffe73f0).
- **Large-image tests gated on 64-bit** -- Tests that require >2 GB address space are now excluded from 32-bit targets (a46b40f).
- **slow_probe_regression timing** -- Raised threshold from 5 ms to 10 ms to stabilise CI against loaded runners (d4b6183).
- **Memory limit disabled in correctness tests** -- Correctness tests no longer trip the default cap on large conformance images (028ee0d).

## [0.3.6] - 2026-04-10

### Added

- **cargo-fuzz infrastructure** -- Three fuzz targets and a JXL format dictionary for continuous fuzzing (cf0ff79).
- **Nightly fuzz workflow** -- 60-second fuzz run on every push, 5-minute run nightly (7e5a529).
- **BitReader panic regression seeds** -- Captured regression seeds for the `BitReader::new_padded` panic fixed in 0.3.5 (afa6cb8).
- **Minimized OOM regression seed** -- 781-byte seed reproducing the crafted-header OOM fixed in 0.3.1 (358dc2d).

### Changed

- **Default `max_memory_bytes` lowered to 4 GB** -- Prevents OOM from crafted inputs in default configuration; raise explicitly via `JxlDecoderLimits` for large images (3109926).
- **Clippy runs once on Ubuntu** -- Removed redundant per-platform clippy jobs from CI; other platforms still run tests (eebe8ae).

### Fixed

- **MemoryGuard::forget() leak** -- `MemoryGuard::forget()` leaked 32 bytes per tracked image allocation; the guard now releases its accounting slot on drop as well as on explicit forget (6706081).
- **OOM-test clippy lint** -- Resolved `field_reassign_with_default` on the non-exhaustive options struct in the OOM regression test (fe779b9).

## [0.3.5] - 2026-04-01

### Fixed

- **Huffman alphabet ratio overflow** -- Increased `ALPHABET_BITS_RATIO` from 32 to 256 to prevent false rejections of valid streams.
- **Shift overflow in property mask** -- Prevent shift overflow in `compute_used_property_mask` for large property indices.
- **Section padding for non-section buffers** -- Add `SECTION_PADDING` to non-section buffer allocation to prevent out-of-bounds reads during BitReader refill.
- **ANS alias map validation** -- Replace `assert!` in `build_alias_map` with proper error returns for malformed streams.
- **Flat tree child_id bounds checking** -- Validate child_id references in flat trees to prevent out-of-bounds access.
- **HybridUint nbits overflow** -- Track `nbits>=32` overflow in `ErrorState` for deferred reporting instead of silent corruption.
- **Memory tracker threading** -- Thread `MemoryTracker` to local modular tree decoding for accurate accounting.

### Performance

- **HybridUint OR-accumulator** -- Use OR-accumulator for overflow detection, reducing branches in the hot path.

### Dependencies

- Updated moxcms to 0.8.1 (from crates.io, with `extended_range` + `options` features).
- Updated wasm-bindgen 0.2.117, js-sys/web-sys 0.3.94.
- Updated archmage 0.9.16, zenbench 0.1.3, libc 0.2.184.

### CI

- Added full CI matrix with i686 cross-compilation, macOS Intel, windows-11-arm.
- Reduced i686 test parallelism to 2 threads for address space constraints.

## [0.3.4] - 2026-03-30

### Fixed

- **ICC amplification DoS** -- A crafted 19-byte JXL codestream could claim a huge ICC profile, causing the entropy decode loop to iterate hundreds of millions of times. Added a per-symbol progress check that detects degenerate streams producing output without consuming input (>1024:1 amplification ratio). Works correctly in both one-shot and incremental decode modes.

### Dependencies

- Updated all 55 dependencies to latest compatible versions, including `time` 0.3.46→0.3.47 (fixes GHSA-r6v5-fh4h-64xc stack exhaustion DoS), `archmage` 0.9.5→0.9.15, `zerocopy` 0.8.27→0.8.48.

## [0.3.3] - 2026-03-30

Ports 6 upstream bugfixes from libjxl/jxl-rs (March 2026) and 5 performance optimizations from PR #705. Yanks broken 0.3.2 release.

### Fixed (upstream ports)

- **vsqueeze grid boundary** (PR #731) -- Grid-based processing used wrong row when `has_tail=false` but `in_next_avg` exists, corrupting squeeze output.
- **hsqueeze grid boundary** (PR #735) -- Single-pixel-width shortcut looped over residual height instead of output height.
- **Stage pruning with shift** (PR #725, fuzzer-found) -- Pruning render pipeline stages with non-zero shift corrupted downstream channel dimensions.
- **EC upsampling validation** (PR #741) -- `check()` tested raw `ec_upsampling` instead of the effective value after `dim_shift`, allowing invalid configurations.
- **Mixed-upsampling patches** (PR #742) -- Patches with EC upsampling differing from color upsampling were silently accepted instead of rejected.
- **LF preview alpha overflow + BGR order** (PR #740) -- `1u8 << 8` overflowed to 0 (should be 255); BGR/BGRA output formats got RGB channel order.

### Performance

- **BitReader section padding** -- Append 8 zero bytes to section buffers so `refill()` always takes the fast 8-byte path, eliminating `refill_slow()` calls.
- **Property used-mask** -- Skip unused property computation per pixel. Trees typically split on 2-4 of 16 properties; the rest are now skipped.
- **HybridUint fast path** -- When `msb_in_token == 0`, simplify entropy decoding to `(1 << nbits) | bits`.
- **Inline annotation audit** -- 14 hot-path functions upgraded to `#[inline(always)]` across BitReader, ANS, Huffman, LZ77, and modular predict.
- **Blending SmallVec** -- Replace per-row `Vec` heap allocations with stack-based `SmallVec<[_; 8]>`.

Combined effect: **+4% to +16%** across VarDCT and modular images (single-threaded).

### Yanked

- **0.3.2** -- Broken release: `BitReader::new_padded` was changed to return `Result`, causing 478 of 1277 tests to fail (`SectionTooShort` on valid files).

## [0.3.1] - 2026-03-30

### Fixed

- **OOM from crafted JXL codestream headers** -- A 26-byte JXL header could request a 4.2GB allocation. Three fixes:
  - `Size::check()` now rejects `width * height > 2^30` during header parsing, before any pixel buffer allocation.
  - `alloc_zeroed_fallible` uses `try_reserve` instead of `vec![0u8; n]`, returning an error instead of aborting on allocation failure.
  - Default `max_pixels` lowered from 2^30 to 2^28 (256 megapixels).

## [0.3.0] - 2026-03-06

Initial public release of the zenjxl-decoder fork.

### Added

- **Resource limits** — `JxlDecoderLimits` API caps pixels, memory, ICC size, tree size, and more. `LimitExceeded` errors include the resource name, actual value, and limit.
- **Memory tracking** — `max_memory_bytes` budget with atomic, lock-free tracking across threads.
- **Fallible allocation** — All significant allocations return `TryReserveError` instead of panicking.
- **Cooperative cancellation** — `enough::Stop` trait integration lets any thread cancel or timeout decoding.
- **Parallel decoding** — Rayon-based parallel group decode and render via the `threads` feature.
- **CMS-based CMYK→RGB** — ICC profile-based CMYK conversion via optional `moxcms` backend (`cms` feature).
- **JPEG reconstruction** — Lossless JPEG reconstruction from JXL containers (`jpeg` feature).
- **`allow-unsafe` feature** — Opt-in `unsafe` fast paths in the main crate; safe fallbacks used by default.
- **`#![forbid(unsafe_code)]`** by default in the main `jxl` crate (without `allow-unsafe`).

### Fixed

- sRGB transfer function applied by default for XYB-encoded images (was outputting linear).
- RCT overflow panic via wrapping arithmetic on edge-case pixel values.
- Extra channel format slot allocation for all extra channels, not just the first.
- Progressive AC validation: `last_pass` must be strictly increasing.
- Extra channel bit depth: use the channel's own `bit_depth` for modular-to-f32 conversion.
- Noise seeding: separate RNG seeds per subregion for upsampled frames.
- CMYK blending order: blend in CMYK space, then CMS-convert to RGB.
