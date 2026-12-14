// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Fallible allocation utilities for safe, OOM-resistant decoding.

use alloc::collections::TryReserveError;
#[cfg(not(feature = "std"))]
use alloc::{string::String, vec::Vec};

// TODO(firsching): as soon as "Vec::try_with_capacity" is available from the
// standard library use this instead of the functions here.
pub trait NewWithCapacity {
    type Output;
    type Error;
    fn new_with_capacity(capacity: usize) -> Result<Self::Output, Self::Error>;
}

impl<T> NewWithCapacity for Vec<T> {
    type Output = Vec<T>;
    type Error = TryReserveError;

    fn new_with_capacity(capacity: usize) -> Result<Self::Output, Self::Error> {
        let mut vec = Vec::new();
        vec.try_reserve(capacity)?;
        Ok(vec)
    }
}

impl NewWithCapacity for String {
    type Output = String;
    type Error = TryReserveError;
    fn new_with_capacity(capacity: usize) -> Result<Self::Output, Self::Error> {
        let mut s = String::new();
        s.try_reserve(capacity)?;
        Ok(s)
    }
}

/// Extension trait for fallible vector operations.
pub trait TryVecExt<T> {
    /// Try to create a vector filled with copies of `value`.
    fn try_from_elem(value: T, count: usize) -> Result<Vec<T>, TryReserveError>
    where
        T: Clone;
}

impl<T> TryVecExt<T> for Vec<T> {
    fn try_from_elem(value: T, count: usize) -> Result<Vec<T>, TryReserveError>
    where
        T: Clone,
    {
        let mut vec = Vec::new();
        vec.try_reserve(count)?;
        vec.resize(count, value);
        Ok(vec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_try_from_elem() {
        let vec = Vec::<u8>::try_from_elem(42, 100).unwrap();
        assert_eq!(vec.len(), 100);
        assert!(vec.iter().all(|&x| x == 42));
    }
}
