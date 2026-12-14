// Copyright (c) Imazen LLC. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Interior-mutability lock usable in both `std` and `no_std + alloc`.
//!
//! Under `feature = "std"`, this wraps `std::sync::Mutex` and recovers cleanly
//! from poisoned locks (never panicking on poison). Under `not(feature = "std")`,
//! multi-threading (`threads`) cannot be enabled, so this wraps
//! `atomic_refcell::AtomicRefCell` (`Send + Sync`, `#![forbid(unsafe_code)]`).

#[cfg(feature = "std")]
mod imp {
    use std::sync::{Mutex, MutexGuard, PoisonError};

    #[derive(Debug, Default)]
    pub(crate) struct Lock<T>(Mutex<T>);

    impl<T> Lock<T> {
        #[inline]
        pub(crate) const fn new(value: T) -> Self {
            Self(Mutex::new(value))
        }

        #[inline]
        pub(crate) fn lock(&self) -> MutexGuard<'_, T> {
            self.0.lock().unwrap_or_else(PoisonError::into_inner)
        }

        #[inline]
        pub(crate) fn get_mut(&mut self) -> &mut T {
            self.0.get_mut().unwrap_or_else(PoisonError::into_inner)
        }

        #[inline]
        #[allow(dead_code)]
        pub(crate) fn into_inner(self) -> T {
            self.0.into_inner().unwrap_or_else(PoisonError::into_inner)
        }
    }
}

#[cfg(not(feature = "std"))]
mod imp {
    use atomic_refcell::{AtomicRefCell, AtomicRefMut};

    #[derive(Debug, Default)]
    pub(crate) struct Lock<T>(AtomicRefCell<T>);

    impl<T> Lock<T> {
        #[inline]
        pub(crate) const fn new(value: T) -> Self {
            Self(AtomicRefCell::new(value))
        }

        #[inline]
        pub(crate) fn lock(&self) -> AtomicRefMut<'_, T> {
            self.0.borrow_mut()
        }

        #[inline]
        pub(crate) fn get_mut(&mut self) -> &mut T {
            self.0.get_mut()
        }

        #[inline]
        #[allow(dead_code)]
        pub(crate) fn into_inner(self) -> T {
            self.0.into_inner()
        }
    }
}

pub(crate) use imp::Lock;
