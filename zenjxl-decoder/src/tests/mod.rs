// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Test suite ported from libjxl C++ tests.
//!
//! These tests verify parity with the reference implementation.
//! Tests that fail indicate implementation bugs - DO NOT WEAKEN TOLERANCES.

pub mod basic_info_profile_guard;
pub mod codec_corpus;
#[cfg(feature = "threads")]
pub mod concurrency;
pub mod conformance;
pub mod conformance_vectors;
pub mod container_boxes;
pub mod convenience;
pub mod coverage_boost;
pub mod decode_api;
pub mod dither;
pub mod entropy;
pub mod feature_corpus;
pub mod feature_tests;
pub mod hdr;
#[cfg(feature = "jpeg")]
pub mod jpeg_reconstruction;
pub mod jxlrs_regressions;
pub mod jxlrs_testdata_ports;
pub mod modular_palette;
pub mod oom_regression;
pub mod orientation_preserve;
pub mod parity;
mod raw_layers;
pub mod regression_known_bugs;
pub mod reject_progressive;
pub mod render_edges;
pub mod streaming;
pub mod synthetic;
pub mod upstream_2026_11;
pub mod upstream_2026_12;

mod before_ct_blending;
mod cms_contract;
mod partial_decode;
