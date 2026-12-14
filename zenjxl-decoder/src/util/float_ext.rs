// Copyright (c) Imazen LLC. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Minimal `no_std` float math extension trait backed by `libm`.
//!
//! Under `feature = "std"`, inherent `f32`/`f64` methods are used directly
//! without importing this trait. Under `not(feature = "std")`, modules import
//! `crate::util::FloatExt` to resolve the same method syntax via `libm`.

#![cfg(not(feature = "std"))]
#![allow(dead_code)]

pub(crate) trait FloatExt: Copy {
    fn powf(self, n: Self) -> Self;
    fn powi(self, n: i32) -> Self;
    fn cbrt(self) -> Self;
    fn round(self) -> Self;
    fn round_ties_even(self) -> Self;
    fn ceil(self) -> Self;
    fn trunc(self) -> Self;
    fn ln(self) -> Self;
    fn log2(self) -> Self;
    fn log10(self) -> Self;
    fn exp(self) -> Self;
    fn exp2(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn hypot(self, other: Self) -> Self;
}

impl FloatExt for f32 {
    #[inline(always)]
    fn powf(self, n: Self) -> Self {
        libm::powf(self, n)
    }
    #[inline(always)]
    fn powi(self, n: i32) -> Self {
        powi_f32(self, n)
    }
    #[inline(always)]
    fn cbrt(self) -> Self {
        libm::cbrtf(self)
    }
    #[inline(always)]
    fn round(self) -> Self {
        libm::roundf(self)
    }
    #[inline(always)]
    fn round_ties_even(self) -> Self {
        libm::rintf(self)
    }
    #[inline(always)]
    fn ceil(self) -> Self {
        libm::ceilf(self)
    }
    #[inline(always)]
    fn trunc(self) -> Self {
        libm::truncf(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        libm::logf(self)
    }
    #[inline(always)]
    fn log2(self) -> Self {
        libm::log2f(self)
    }
    #[inline(always)]
    fn log10(self) -> Self {
        libm::log10f(self)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        libm::expf(self)
    }
    #[inline(always)]
    fn exp2(self) -> Self {
        libm::exp2f(self)
    }
    #[inline(always)]
    fn sin(self) -> Self {
        libm::sinf(self)
    }
    #[inline(always)]
    fn cos(self) -> Self {
        libm::cosf(self)
    }
    #[inline(always)]
    fn hypot(self, other: Self) -> Self {
        libm::hypotf(self, other)
    }
}

impl FloatExt for f64 {
    #[inline(always)]
    fn powf(self, n: Self) -> Self {
        libm::pow(self, n)
    }
    #[inline(always)]
    fn powi(self, n: i32) -> Self {
        powi_f64(self, n)
    }
    #[inline(always)]
    fn cbrt(self) -> Self {
        libm::cbrt(self)
    }
    #[inline(always)]
    fn round(self) -> Self {
        libm::round(self)
    }
    #[inline(always)]
    fn round_ties_even(self) -> Self {
        libm::rint(self)
    }
    #[inline(always)]
    fn ceil(self) -> Self {
        libm::ceil(self)
    }
    #[inline(always)]
    fn trunc(self) -> Self {
        libm::trunc(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        libm::log(self)
    }
    #[inline(always)]
    fn log2(self) -> Self {
        libm::log2(self)
    }
    #[inline(always)]
    fn log10(self) -> Self {
        libm::log10(self)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        libm::exp(self)
    }
    #[inline(always)]
    fn exp2(self) -> Self {
        libm::exp2(self)
    }
    #[inline(always)]
    fn sin(self) -> Self {
        libm::sin(self)
    }
    #[inline(always)]
    fn cos(self) -> Self {
        libm::cos(self)
    }
    #[inline(always)]
    fn hypot(self, other: Self) -> Self {
        libm::hypot(self, other)
    }
}

#[allow(dead_code)]
pub(crate) trait F64MathExt: Copy {
    fn mul_add(self, a: Self, b: Self) -> Self;
    fn sqrt(self) -> Self;
    fn floor(self) -> Self;
}

impl F64MathExt for f64 {
    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        libm::fma(self, a, b)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        libm::sqrt(self)
    }
    #[inline(always)]
    fn floor(self) -> Self {
        libm::floor(self)
    }
}

#[inline]
fn powi_f32(mut x: f32, n: i32) -> f32 {
    let mut exp = n.unsigned_abs();
    let mut acc = 1.0f32;
    while exp > 0 {
        if exp & 1 != 0 {
            acc *= x;
        }
        exp >>= 1;
        if exp > 0 {
            x *= x;
        }
    }
    if n < 0 { 1.0 / acc } else { acc }
}

#[inline]
fn powi_f64(mut x: f64, n: i32) -> f64 {
    let mut exp = n.unsigned_abs();
    let mut acc = 1.0f64;
    while exp > 0 {
        if exp & 1 != 0 {
            acc *= x;
        }
        exp >>= 1;
        if exp > 0 {
            x *= x;
        }
    }
    if n < 0 { 1.0 / acc } else { acc }
}
