// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! A JPEG XL decoder in safe Rust.
//!
//! `zenjxl-decoder` is a pure-Rust decoder for the JPEG XL bitstream format
//! (ISO/IEC 18181). It is a fork of the upstream
//! [`libjxl/jxl-rs`](https://github.com/libjxl/jxl-rs) reference decoder,
//! which in turn tracks the C++ [`libjxl`](https://github.com/libjxl/libjxl)
//! implementation. Upstream remains the source of truth for codec behaviour;
//! this fork adds resource limits, cooperative cancellation, parallel decode,
//! and a handful of bug fixes and hardening changes on top.
//!
//! # Crate layout
//!
//! One-shot decoding and its companion option/error types are re-exported at
//! the crate root:
//!
//! ```no_run
//! use zenjxl_decoder::decode;
//!
//! let bytes = std::fs::read("image.jxl").unwrap();
//! let image = decode(&bytes).unwrap();
//! ```
//!
//! Pass [`JxlDecoderOptions`] to [`decode_with`] to configure resource limits,
//! cooperative cancellation/progress ([`api::Pulse`]), or colour conversion.
//! Streaming and animation decoding live in [`api::JxlDecoder`]; the untyped
//! state machine and aligned raw image buffers live in [`api::low_level`].
//!
//! # `no_std` support
//!
//! Disable default features (`default-features = false`) for `#![no_std]` +
//! `alloc` builds (for example `thumbv7em-none-eabihf`, `aarch64-unknown-none`,
//! or `wasm32-unknown-unknown`). Optional features (`threads`, `cms`, `brob`,
//! `jpeg`, `profiling`) imply `std`.
//!
//! # SIMD
//!
//! Multi-architecture SIMD (SSE4.2, AVX2, AVX-512, NEON, WASM128) lives in
//! the companion [`zenjxl-decoder-simd`](https://crates.io/crates/zenjxl-decoder-simd)
//! crate and is enabled via the `all-simd` feature (or per-ISA features such
//! as `avx`, `neon`, `wasm128`). Dispatch is runtime, via
//! [`archmage`](https://crates.io/crates/archmage).
//!
//! # Safety
//!
//! The main `zenjxl-decoder` crate forbids unsafe code in every feature configuration.
//!
//! # Features
//!
//! - `std` (default) -- standard library integration (`BufReader` input, `std::io::Error`, `Mutex`).
//! - `all-simd` (default) / `sse42` / `avx` / `avx512` / `neon` / `wasm128` -- SIMD backends.
//! - `threads` -- rayon-based parallel group decode and render (implies `std`).
//! - `cms` -- [`lcms`](https://crates.io/crates/lcms) pure-Rust ICC profile transforms
//!   (required for CMYK input; implies `std`).
//! - `brob` -- brotli decompression of `brob`-wrapped `Exif` / `xml ` metadata boxes (implies `std`).
//! - `jpeg` -- lossless JPEG reconstruction from JXL containers (implies `brob`).
//!
//! # License
//!
//! BSD-3-Clause, matching upstream [`libjxl/jxl-rs`](https://github.com/libjxl/jxl-rs).

#![forbid(unsafe_code)]
#![cfg_attr(not(any(feature = "std", test)), no_std)]

extern crate alloc;
// `libm` and `atomic_refcell` back the `no_std` paths; Cargo features are
// additive so they remain direct dependencies when `std` is enabled.
#[cfg(feature = "std")]
use atomic_refcell as _;
#[cfg(feature = "std")]
use libm as _;

// Enables `at!()` source-location tracking (`whereat`) and clickable GitHub
// links in error traces. The `path` matches this crate's location within the
// repository so the generated blob URLs resolve correctly.
whereat::define_at_crate_info!(path = "zenjxl-decoder/");

pub mod api;
#[cfg(feature = "zencodec")]
pub mod codec;
#[cfg(feature = "metadata-rewrite")]
pub mod metadata;
pub use api::{
    Error, ErrorClass, JxlDecoderLimits, JxlDecoderOptions, JxlImage, JxlImageInfo, Result, decode,
    decode_with, read_header, read_header_with, read_header_with_options,
};
#[cfg(feature = "jpeg")]
pub use api::{reconstruct_jpeg, reconstruct_jpeg_with};
pub(crate) mod bit_reader;
pub(crate) mod color;
pub(crate) mod container;
pub(crate) mod entropy_coding;
pub(crate) mod error;
pub(crate) mod features;
pub(crate) mod frame;
pub(crate) mod headers;
pub(crate) mod icc;
pub(crate) mod image;
pub(crate) mod render;
pub(crate) mod transforms;

/// Dev-only handle for `benches/kernel_tiers.rs`. Gated on `__bench_kernels`,
/// which is never enabled in a published build, so this is not public API.
#[cfg(feature = "__bench_kernels")]
#[doc(hidden)]
pub mod __bench_kernels {
    pub use crate::transforms::*;
}
pub(crate) mod util;
pub(crate) use util::profiling::profile;

#[cfg(feature = "jpeg")]
pub(crate) mod jpeg;

#[cfg(test)]
mod tests;

// TODO: Move these to a more appropriate location.
const GROUP_DIM: usize = 256;
const BLOCK_DIM: usize = 8;
const BLOCK_SIZE: usize = BLOCK_DIM * BLOCK_DIM;
#[allow(clippy::excessive_precision)]
const MIN_SIGMA: f32 = -3.90524291751269967465540850526868;
