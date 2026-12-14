// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use alloc::collections::VecDeque;
#[cfg(not(feature = "std"))]
use alloc::{boxed::Box, vec::Vec};

use crate::{
    frame::modular::{
        predict::WeightedPredictorScratch,
        tree::{BitsetTreeScratch, TreeNode},
    },
    image::Image,
};

mod bitstream;
mod channel;
mod common;
mod rle_gradient;
mod specialized_trees;

pub use bitstream::{decode_modular_subbitstream, decode_modular_subbitstream_with_scratch};
pub use common::ModularStreamId;

/// Per-worker reusable scratch buffers for Modular subbitstream decoding.
/// Eliminates per-group allocations of the 4 MiB LZ77 window, BitsetTree LUTs,
/// WeightedPredictor error rows, reference property buffers, and BFS prune
/// queues.
#[derive(Default)]
pub struct ModularScratch {
    pub(crate) lz77_window: Vec<u32>,
    pub(crate) bitset: Option<Box<BitsetTreeScratch>>,
    pub(crate) wp: WeightedPredictorScratch,
    pub(crate) pruned_tree: Vec<TreeNode>,
    pub(crate) bfs_queue: VecDeque<u32>,
    pub(crate) references: Option<Image<i32>>,
    pub(crate) property_buffer: Vec<i32>,
}

impl core::fmt::Debug for ModularScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ModularScratch")
            .field("lz77_cap", &self.lz77_window.capacity())
            .field("has_bitset", &self.bitset.is_some())
            .finish()
    }
}
