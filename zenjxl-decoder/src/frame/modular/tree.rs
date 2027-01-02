// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#[cfg(not(feature = "std"))]
use alloc::{boxed::Box, vec, vec::Vec};
use core::fmt::Debug;
use whereat::at;

use super::{
    Predictor,
    predict::{WeightedPredictorState, WpRowCursor},
};
#[cfg(not(feature = "std"))]
use core::cell::OnceCell as OnceLock;
#[cfg(feature = "std")]
use std::sync::OnceLock;

use crate::{
    bit_reader::BitReader,
    entropy_coding::decode::SymbolReader,
    entropy_coding::decode::{Histograms, RleCursor},
    entropy_coding::fused_prefix::{FusedPrefixLut, FusedRleLut},
    error::{Error, Result},
    frame::modular::predict::PredictionData,
    image::Image,
    util::{MemoryGuard, MemoryTracker, NewWithCapacity, tracing_wrappers::*},
};

#[derive(Debug, Clone, Copy)]
pub enum TreeNode {
    Split {
        property: u8,
        val: i32,
        left: u32,
        right: u32,
    },
    Leaf {
        predictor: Predictor,
        offset: i32,
        multiplier: u32,
        id: u32,
    },
}

/// Flattened tree node for optimized traversal (matches C++ FlatDecisionNode).
/// Stores parent + info about both children to evaluate 3 nodes per iteration.
// TODO(hjanuschka): investigate performance of using a Rust enum here, and whether
// separating internal nodes and leaves into two arrays could save a branch.
#[derive(Debug, Clone, Copy)]
pub(super) struct FlatTreeNode {
    property0: i32,                    // Property to test, -1 if leaf
    splitval0_or_predictor: i32,       // Split value, or predictor if leaf
    splitvals_or_multiplier: [i32; 2], // Child splitvals, or multiplier if leaf
    child_id: u32,                     // Index to first grandchild, or context if leaf
    properties_or_offset: [i16; 2],    // Child properties, or offset if leaf
    /// Pre-validated predictor enum for leaf nodes (avoids per-pixel try_from + unwrap).
    /// Only valid when property0 < 0 (leaf node).
    predictor: Predictor,
}

impl FlatTreeNode {
    #[inline]
    fn leaf(predictor: Predictor, offset: i32, multiplier: u32, context: u32) -> Self {
        Self {
            property0: -1,
            splitval0_or_predictor: predictor as i32,
            splitvals_or_multiplier: [multiplier as i32, 0],
            child_id: context,
            properties_or_offset: [offset as i16, 0],
            predictor,
        }
    }

    #[inline(always)]
    fn prediction(&self, data: PredictionData, weighted: i64) -> PredictionResult {
        PredictionResult {
            guess: self.predictor.predict_one(data, weighted) + self.properties_or_offset[0] as i64,
            multiplier: self.splitvals_or_multiplier[0] as u32,
            context: self.child_id,
        }
    }
}

pub(super) enum PrunedTree {
    Flat(Vec<FlatTreeNode>),
    Mask(BitsetTree),
}

pub(super) const MIN_MASK_PROPERTY: i32 = -1024;
pub(super) const MAX_MASK_PROPERTY: i32 = 1023;
pub(super) const MASK_LOOKUP_SIZE: usize = (MAX_MASK_PROPERTY - MIN_MASK_PROPERTY + 1) as usize;
pub(super) const MAX_MASK_PROPERTIES: usize = 8;
const MAX_MASK_LEAVES: usize = 256;

/// Compact leaf payload (16 bytes) for `BitsetTree`.
#[derive(Debug, Clone, Copy)]
pub(super) struct TreeLeaf {
    pub(super) predictor: Predictor,
    pub(super) multiplier: u32,
    pub(super) context: u32,
    pub(super) offset: i32,
}

impl Default for TreeLeaf {
    fn default() -> Self {
        Self {
            predictor: Predictor::Zero,
            multiplier: 1,
            context: 0,
            offset: 0,
        }
    }
}

impl TreeLeaf {
    #[inline(always)]
    pub(super) fn prediction(&self, data: PredictionData, weighted: i64) -> PredictionResult {
        PredictionResult {
            guess: self.predictor.predict_one(data, weighted) + self.offset as i64,
            multiplier: self.multiplier,
            context: self.context,
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct BitsetStackEntry {
    ranges: [(u16, u16); MAX_MASK_PROPERTIES],
    node: u32,
}

#[inline(always)]
fn p_to_idx(p: i32) -> usize {
    (p.clamp(MIN_MASK_PROPERTY, MAX_MASK_PROPERTY) - MIN_MASK_PROPERTY) as usize
}

/// Reusable scratch storage for building and querying `BitsetTreeView` (up to
/// 8 properties and 256 leaves) without per-channel heap allocations.
pub struct BitsetTreeScratch {
    property_luts: Box<[[u8; MASK_LOOKUP_SIZE]; MAX_MASK_PROPERTIES]>,
    /// Tightly packed 1-bucket mask table for trees with <= 64 leaves (2 KiB).
    leaf_masks_1: Box<[u64; 256]>,
    /// Tightly packed 2-bucket mask table for trees with 65..=128 leaves (4 KiB).
    leaf_masks_2: Box<[[u64; 2]; 256]>,
    /// Tightly packed 4-bucket mask table for trees with 129..=256 leaves (8 KiB).
    leaf_masks_4: Box<[[u64; 4]; 256]>,
    leaves: Box<[TreeLeaf; MAX_MASK_LEAVES + 1]>,
    stack: Box<[BitsetStackEntry; MAX_MASK_LEAVES + 1]>,
}

impl Default for BitsetTreeScratch {
    fn default() -> Self {
        // Heap-allocate directly via Vec to avoid large stack frames.
        Self {
            property_luts: vec![[0u8; MASK_LOOKUP_SIZE]; MAX_MASK_PROPERTIES]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            leaf_masks_1: vec![0u64; 256].into_boxed_slice().try_into().unwrap(),
            leaf_masks_2: vec![[0u64; 2]; 256].into_boxed_slice().try_into().unwrap(),
            leaf_masks_4: vec![[0u64; 4]; 256].into_boxed_slice().try_into().unwrap(),
            leaves: vec![TreeLeaf::default(); MAX_MASK_LEAVES + 1]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            stack: vec![BitsetStackEntry::default(); MAX_MASK_LEAVES + 1]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
        }
    }
}

/// Borrowed view into a populated [`BitsetTreeScratch`].
pub(super) struct BitsetTreeView<'a> {
    property_luts: &'a [[u8; MASK_LOOKUP_SIZE]; MAX_MASK_PROPERTIES],
    leaf_masks_1: &'a [u64; 256],
    leaf_masks_2: &'a [[u64; 2]; 256],
    leaf_masks_4: &'a [[u64; 4]; 256],
    leaves: &'a [TreeLeaf; MAX_MASK_LEAVES + 1],
    properties: [u8; MAX_MASK_PROPERTIES],
    num_properties: usize,
    num_leaf_buckets: usize,
}

impl<'a> BitsetTreeView<'a> {
    /// Attempts to compile `pruned_tree` (already pruned of static properties
    /// 0 and 1, with leaf `id` remapped to clusters) into `scratch`.
    /// Succeeds for trees with 1..=8 distinct properties, 2..=256 leaves,
    /// <= 256 total property intervals, and all split values within
    /// `MIN_MASK_PROPERTY..MAX_MASK_PROPERTY`.
    pub(super) fn build(
        pruned_tree: &[TreeNode],
        scratch: &'a mut BitsetTreeScratch,
    ) -> Option<Self> {
        let num_leaves = pruned_tree.len().div_ceil(2);
        if pruned_tree.len() < 3 || num_leaves > MAX_MASK_LEAVES {
            return None;
        }
        let mut properties = [0u8; MAX_MASK_PROPERTIES];
        let mut prop_to_idx = [0u8; 256];
        let mut seen = [false; 256];
        let mut num_properties = 0usize;

        for node in pruned_tree {
            if let TreeNode::Split { property, val, .. } = *node {
                if !(MIN_MASK_PROPERTY..MAX_MASK_PROPERTY).contains(&val) {
                    return None;
                }
                let p = property as usize;
                if !seen[p] {
                    if num_properties == MAX_MASK_PROPERTIES {
                        return None;
                    }
                    seen[p] = true;
                    prop_to_idx[p] = num_properties as u8;
                    properties[num_properties] = property;
                    num_properties += 1;
                }
            }
        }
        if num_properties == 0 {
            return None;
        }

        let num_leaf_buckets = num_leaves.div_ceil(64);
        let BitsetTreeScratch {
            property_luts,
            leaf_masks_1,
            leaf_masks_2,
            leaf_masks_4,
            leaves,
            stack,
        } = scratch;

        if num_properties > 1 {
            for prop_lut in &mut property_luts[..num_properties] {
                prop_lut.fill(0);
            }
            for node in pruned_tree {
                if let TreeNode::Split { property, val, .. } = *node {
                    let p_idx = prop_to_idx[property as usize] as usize;
                    let split_pos = (val + 1 - MIN_MASK_PROPERTY) as usize;
                    property_luts[p_idx][split_pos] = 1;
                }
            }
            // Tightly assign global mask indices `0..total_intervals` (< 256)
            // across all properties so every mask table fits in L1d cache and
            // `u8` LUT entries index the 256-entry table with zero bounds checks.
            let mut next_mask_idx = 0usize;
            for prop_lut in &mut property_luts[..num_properties] {
                if next_mask_idx >= 256 {
                    return None;
                }
                let mut cur_mask_idx = next_mask_idx;
                match num_leaf_buckets {
                    1 => leaf_masks_1[cur_mask_idx] = 0,
                    2 => leaf_masks_2[cur_mask_idx] = [0; 2],
                    _ => leaf_masks_4[cur_mask_idx] = [0; 4],
                }
                for slot in prop_lut.iter_mut() {
                    if *slot != 0 {
                        cur_mask_idx += 1;
                        if cur_mask_idx >= 256 {
                            return None;
                        }
                        match num_leaf_buckets {
                            1 => leaf_masks_1[cur_mask_idx] = 0,
                            2 => leaf_masks_2[cur_mask_idx] = [0; 2],
                            _ => leaf_masks_4[cur_mask_idx] = [0; 4],
                        }
                    }
                    *slot = cur_mask_idx as u8;
                }
                next_mask_idx = cur_mask_idx + 1;
            }
        }

        stack[0] = BitsetStackEntry {
            ranges: [(0, MASK_LOOKUP_SIZE as u16); MAX_MASK_PROPERTIES],
            node: 0,
        };
        let mut stack_len = 1usize;
        let mut leaf_count = 0usize;

        while stack_len > 0 {
            stack_len -= 1;
            let BitsetStackEntry { ranges, node } = stack[stack_len];
            match pruned_tree[node as usize] {
                TreeNode::Split {
                    property,
                    val,
                    left,
                    right,
                } => {
                    let p_idx = prop_to_idx[property as usize] as usize;
                    let first_left = (val + 1 - MIN_MASK_PROPERTY) as u16;
                    let (start, end) = ranges[p_idx];
                    if !(start < first_left && first_left < end) {
                        return None;
                    }
                    let mut left_ranges = ranges;
                    left_ranges[p_idx] = (first_left, end);
                    stack[stack_len] = BitsetStackEntry {
                        ranges: left_ranges,
                        node: left,
                    };
                    stack_len += 1;
                    let mut right_ranges = ranges;
                    right_ranges[p_idx] = (start, first_left);
                    stack[stack_len] = BitsetStackEntry {
                        ranges: right_ranges,
                        node: right,
                    };
                    stack_len += 1;
                }
                TreeNode::Leaf {
                    predictor,
                    offset,
                    multiplier,
                    id,
                } => {
                    let leaf_idx = leaf_count;
                    leaf_count += 1;
                    leaves[leaf_idx] = TreeLeaf {
                        predictor,
                        multiplier,
                        context: id,
                        offset,
                    };
                    if num_properties == 1 {
                        let (start, end) = ranges[0];
                        property_luts[0][start as usize..end as usize].fill(leaf_idx as u8);
                    } else if num_leaf_buckets == 1 {
                        let bit = 1u64 << leaf_idx;
                        for p in 0..num_properties {
                            let (start, end) = ranges[p];
                            let s = property_luts[p][start as usize] as usize;
                            let e = property_luts[p][end as usize - 1] as usize;
                            for m in &mut leaf_masks_1[s..=e] {
                                *m |= bit;
                            }
                        }
                    } else if num_leaf_buckets == 2 {
                        let bucket = leaf_idx / 64;
                        let bit = 1u64 << (leaf_idx % 64);
                        for p in 0..num_properties {
                            let (start, end) = ranges[p];
                            let s = property_luts[p][start as usize] as usize;
                            let e = property_luts[p][end as usize - 1] as usize;
                            for m in &mut leaf_masks_2[s..=e] {
                                m[bucket] |= bit;
                            }
                        }
                    } else {
                        let bucket = leaf_idx / 64;
                        let bit = 1u64 << (leaf_idx % 64);
                        for p in 0..num_properties {
                            let (start, end) = ranges[p];
                            let s = property_luts[p][start as usize] as usize;
                            let e = property_luts[p][end as usize - 1] as usize;
                            for m in &mut leaf_masks_4[s..=e] {
                                m[bucket] |= bit;
                            }
                        }
                    }
                }
            }
        }

        Some(Self {
            property_luts,
            leaf_masks_1,
            leaf_masks_2,
            leaf_masks_4,
            leaves,
            properties,
            num_properties,
            num_leaf_buckets,
        })
    }

    #[inline(always)]
    pub(super) fn num_leaf_buckets(&self) -> usize {
        self.num_leaf_buckets
    }

    /// Unrolled `P`-property single-bucket lookup: gathers all `P` property
    /// values and LUT intervals before ANDing masks so out-of-order CPUs (notably
    /// ARM64) overlap all `P` table loads without a loop-carried dependency.
    #[inline(always)]
    fn leaf_single_bucket_n<const P: usize>(&self, properties: &[i32]) -> &TreeLeaf {
        let mut ps = [0i32; P];
        for i in 0..P {
            ps[i] = properties[self.properties[i] as usize];
        }
        let mut ivs = [0usize; P];
        for i in 0..P {
            ivs[i] = self.property_luts[i][p_to_idx(ps[i])] as usize;
        }
        let mut m0 = !0u64;
        for &iv in &ivs {
            m0 &= self.leaf_masks_1[iv];
        }
        &self.leaves[m0.trailing_zeros() as usize]
    }

    /// Inline single-bucket (`<= 64` leaves) leaf lookup for the hot interior loop
    /// of `decode_bitset_ans`. Unrolls the common `1..=4` property counts for full
    /// load parallelism while falling back to a compact loop for `5..=8` properties.
    #[inline(always)]
    pub(super) fn leaf_single_bucket(&self, properties: &[i32]) -> &TreeLeaf {
        match self.num_properties {
            1 => {
                let p = properties[self.properties[0] as usize];
                let leaf = self.property_luts[0][p_to_idx(p)];
                &self.leaves[leaf as usize]
            }
            2 => self.leaf_single_bucket_n::<2>(properties),
            3 => self.leaf_single_bucket_n::<3>(properties),
            4 => self.leaf_single_bucket_n::<4>(properties),
            _ => {
                let mut m0 = !0u64;
                for i in 0..self.num_properties {
                    let p = properties[self.properties[i] as usize];
                    let iv = self.property_luts[i][p_to_idx(p)] as usize;
                    m0 &= self.leaf_masks_1[iv];
                }
                &self.leaves[m0.trailing_zeros() as usize]
            }
        }
    }

    /// Unrolled `P`-property 2-bucket (`65..=128` leaves) lookup for the hot
    /// interior loop of `decode_bitset_ans`.
    #[inline(always)]
    fn leaf_two_bucket_n<const P: usize>(&self, properties: &[i32]) -> &TreeLeaf {
        let mut ps = [0i32; P];
        for i in 0..P {
            ps[i] = properties[self.properties[i] as usize];
        }
        let mut ivs = [0usize; P];
        for i in 0..P {
            ivs[i] = self.property_luts[i][p_to_idx(ps[i])] as usize;
        }
        let mut m0 = !0u64;
        let mut m1 = !0u64;
        for &iv in &ivs {
            let mask = self.leaf_masks_2[iv];
            m0 &= mask[0];
            m1 &= mask[1];
        }
        let leaf = if m0 != 0 {
            m0.trailing_zeros()
        } else {
            64 + m1.trailing_zeros()
        };
        &self.leaves[leaf as usize]
    }

    /// Inline multi-bucket (`65..=256` leaves) leaf lookup for the hot interior
    /// loop of `decode_bitset_ans`. Avoids a per-pixel out-of-line call to
    /// `leaf_dynamic` (which stays `#[inline(never)]` for cold borders and the
    /// non-ANS fallback) and unrolls `2..=4` properties for 2-bucket trees.
    #[inline(always)]
    pub(super) fn leaf_multi_bucket(&self, properties: &[i32]) -> &TreeLeaf {
        if self.num_leaf_buckets == 2 {
            match self.num_properties {
                2 => self.leaf_two_bucket_n::<2>(properties),
                3 => self.leaf_two_bucket_n::<3>(properties),
                4 => self.leaf_two_bucket_n::<4>(properties),
                _ => {
                    let mut m0 = !0u64;
                    let mut m1 = !0u64;
                    for i in 0..self.num_properties {
                        let p = properties[self.properties[i] as usize];
                        let iv = self.property_luts[i][p_to_idx(p)] as usize;
                        let mask = self.leaf_masks_2[iv];
                        m0 &= mask[0];
                        m1 &= mask[1];
                    }
                    let leaf = if m0 != 0 {
                        m0.trailing_zeros()
                    } else {
                        64 + m1.trailing_zeros()
                    };
                    &self.leaves[leaf as usize]
                }
            }
        } else {
            let mut m = [!0u64; 4];
            for i in 0..self.num_properties {
                let p = properties[self.properties[i] as usize];
                let iv = self.property_luts[i][p_to_idx(p)] as usize;
                let mask = self.leaf_masks_4[iv];
                m[0] &= mask[0];
                m[1] &= mask[1];
                m[2] &= mask[2];
                m[3] &= mask[3];
            }
            let leaf = if m[0] != 0 {
                m[0].trailing_zeros()
            } else if m[1] != 0 {
                64 + m[1].trailing_zeros()
            } else if m[2] != 0 {
                128 + m[2].trailing_zeros()
            } else {
                192 + m[3].trailing_zeros()
            };
            &self.leaves[leaf as usize]
        }
    }

    /// Compact, non-unrolled leaf lookup for cold border pixels and the
    /// non-ANS fallback loop (`decode_bitset_generic`).
    #[inline(never)]
    pub(super) fn leaf_dynamic(&self, properties: &[i32]) -> &TreeLeaf {
        if self.num_properties == 1 {
            let p = properties[self.properties[0] as usize];
            let leaf = self.property_luts[0][p_to_idx(p)];
            return &self.leaves[leaf as usize];
        }
        match self.num_leaf_buckets {
            1 => {
                let mut m0 = !0u64;
                for i in 0..self.num_properties {
                    let p = properties[self.properties[i] as usize];
                    let iv = self.property_luts[i][p_to_idx(p)] as usize;
                    m0 &= self.leaf_masks_1[iv];
                }
                &self.leaves[m0.trailing_zeros() as usize]
            }
            2 => {
                let mut m0 = !0u64;
                let mut m1 = !0u64;
                for i in 0..self.num_properties {
                    let p = properties[self.properties[i] as usize];
                    let iv = self.property_luts[i][p_to_idx(p)] as usize;
                    let mask = self.leaf_masks_2[iv];
                    m0 &= mask[0];
                    m1 &= mask[1];
                }
                let leaf = if m0 != 0 {
                    m0.trailing_zeros()
                } else {
                    64 + m1.trailing_zeros()
                };
                &self.leaves[leaf as usize]
            }
            _ => {
                let mut m = [!0u64; 4];
                for i in 0..self.num_properties {
                    let p = properties[self.properties[i] as usize];
                    let iv = self.property_luts[i][p_to_idx(p)] as usize;
                    let mask = self.leaf_masks_4[iv];
                    m[0] &= mask[0];
                    m[1] &= mask[1];
                    m[2] &= mask[2];
                    m[3] &= mask[3];
                }
                let leaf = if m[0] != 0 {
                    m[0].trailing_zeros()
                } else if m[1] != 0 {
                    64 + m[1].trailing_zeros()
                } else if m[2] != 0 {
                    128 + m[2].trailing_zeros()
                } else {
                    192 + m[3].trailing_zeros()
                };
                &self.leaves[leaf as usize]
            }
        }
    }
}

struct PropertyMask {
    property: usize,
    lookup: [u8; MASK_LOOKUP_SIZE],
    intervals: Vec<u64>,
}

pub(super) struct BitsetTree {
    masks: Vec<PropertyMask>,
    leaves: Vec<FlatTreeNode>,
    _memory: MemoryGuard,
}

impl BitsetTree {
    // One mask bit per leaf. Values outside the lookup range select the same
    // interval as the clamped value because all splits are inside that range.
    fn build(nodes: &[TreeNode], tracker: &MemoryTracker) -> Option<Self> {
        if nodes.len() < 5 || nodes.len() > 127 {
            return None;
        }
        let mut properties = [0u8; MAX_MASK_PROPERTIES];
        let mut num_properties = 0;
        for node in nodes {
            match *node {
                TreeNode::Leaf { offset, .. } => {
                    if i16::try_from(offset).is_err() {
                        return None;
                    }
                }
                TreeNode::Split { property, val, .. } => {
                    if !(MIN_MASK_PROPERTY..MAX_MASK_PROPERTY).contains(&val) {
                        return None;
                    }
                    if !properties[..num_properties].contains(&property) {
                        if num_properties == MAX_MASK_PROPERTIES {
                            return None;
                        }
                        properties[num_properties] = property;
                        num_properties += 1;
                    }
                }
            }
        }
        if num_properties < 2 {
            return None;
        }

        type Ranges = [(usize, usize); MAX_MASK_PROPERTIES];
        let num_splits = nodes.len() / 2;
        let num_leaves = nodes.len().div_ceil(2);
        // Each distinct threshold contributes an interval, plus one initial
        // interval per property. The temporary cuts and DFS stack drop here.
        let table_bytes = (num_properties * size_of::<PropertyMask>()
            + (num_splits + num_properties) * size_of::<u64>()
            + num_leaves * size_of::<FlatTreeNode>()) as u64;
        tracker.try_allocate(table_bytes).ok()?;
        let memory = MemoryGuard::new(tracker.clone(), table_bytes);
        let scratch_bytes = (num_properties * num_splits * size_of::<i32>()
            + nodes.len() * size_of::<(u32, Ranges)>()) as u64;
        tracker.try_allocate(scratch_bytes).ok()?;
        let _scratch_memory = MemoryGuard::new(tracker.clone(), scratch_bytes);

        let mut masks = Vec::new();
        masks.try_reserve_exact(num_properties).ok()?;
        let mut splits: [Vec<i32>; MAX_MASK_PROPERTIES] = core::array::from_fn(|_| Vec::new());
        let mut ranges = [(0, 0); MAX_MASK_PROPERTIES];
        for (slot, &property) in properties[..num_properties].iter().enumerate() {
            let cuts = &mut splits[slot];
            cuts.try_reserve_exact(num_splits).ok()?;
            cuts.extend(nodes.iter().filter_map(|node| match *node {
                TreeNode::Split {
                    property: p, val, ..
                } if p == property => Some(val),
                _ => None,
            }));
            cuts.sort_unstable();
            cuts.dedup();
            let mut lookup = [0; MASK_LOOKUP_SIZE];
            let mut interval = 0;
            for (index, entry) in lookup.iter_mut().enumerate() {
                if cuts
                    .get(interval)
                    .is_some_and(|&cut| cut < MIN_MASK_PROPERTY + index as i32)
                {
                    interval += 1;
                }
                *entry = interval as u8;
            }
            let mut intervals = Vec::new();
            intervals.try_reserve_exact(cuts.len() + 1).ok()?;
            intervals.resize(cuts.len() + 1, 0);
            ranges[slot].1 = intervals.len();
            masks.push(PropertyMask {
                property: property as usize,
                lookup,
                intervals,
            });
        }

        let mut leaves = Vec::new();
        leaves.try_reserve_exact(num_leaves).ok()?;
        let mut stack = Vec::new();
        stack.try_reserve_exact(nodes.len()).ok()?;
        stack.push((0, ranges));
        while let Some((index, mut ranges)) = stack.pop() {
            match nodes[index as usize] {
                TreeNode::Split {
                    property,
                    val,
                    left,
                    right,
                } => {
                    let slot = properties[..num_properties]
                        .iter()
                        .position(|&p| p == property)
                        .unwrap();
                    let boundary = splits[slot].binary_search(&val).unwrap() + 1;
                    let (start, end) = ranges[slot];
                    if !(start < boundary && boundary < end) {
                        return None;
                    }
                    ranges[slot] = (boundary, end);
                    stack.push((left, ranges));
                    ranges[slot] = (start, boundary);
                    stack.push((right, ranges));
                }
                TreeNode::Leaf {
                    predictor,
                    multiplier,
                    offset,
                    id,
                } => {
                    let bit = 1u64 << leaves.len();
                    for (mask, &(start, end)) in masks.iter_mut().zip(&ranges) {
                        for interval in &mut mask.intervals[start..end] {
                            *interval |= bit;
                        }
                    }
                    leaves.push(FlatTreeNode::leaf(predictor, offset, multiplier, id));
                }
            }
        }
        Some(Self {
            masks,
            leaves,
            _memory: memory,
        })
    }

    #[inline(always)]
    fn leaf(&self, properties: &[i32]) -> &FlatTreeNode {
        let mut candidates = u64::MAX;
        for mask in &self.masks {
            let value = properties[mask.property].clamp(MIN_MASK_PROPERTY, MAX_MASK_PROPERTY);
            let index = (value - MIN_MASK_PROPERTY) as usize;
            candidates &= mask.intervals[mask.lookup[index] as usize];
        }
        debug_assert_eq!(candidates.count_ones(), 1);
        &self.leaves[candidates.trailing_zeros() as usize]
    }
}

/// Frame-owned MA tree. Group-local trees use `Tree` without a lookup cache.
pub struct GlobalTree {
    pub(super) tree: Tree,
    prefix_luts: Option<PrefixLuts>,
}

enum PrefixLuts {
    Plain([OnceLock<Option<FusedPrefixLut>>; 4]),
    Rle([OnceLock<Option<FusedRleLut>>; 4]),
}

impl GlobalTree {
    pub(crate) fn new(tree: Tree) -> Self {
        let prefix_luts = (tree.histograms.uses_prefix_codes()
            && tree.nodes.iter().all(|node| {
                matches!(
                    node,
                    TreeNode::Split {
                        property: 0 | 1,
                        ..
                    } | TreeNode::Leaf {
                        predictor: Predictor::Gradient,
                        offset: 0,
                        multiplier: 1,
                        ..
                    }
                )
            }))
        .then(|| {
            if tree.histograms.can_fuse_prefix() {
                PrefixLuts::Plain([const { OnceLock::new() }; 4])
            } else {
                PrefixLuts::Rle([const { OnceLock::new() }; 4])
            }
        });
        Self { tree, prefix_luts }
    }

    #[cfg(feature = "threads")]
    pub(in crate::frame) fn uses_prefix_codes(&self) -> bool {
        self.tree.histograms.uses_prefix_codes()
    }

    pub(super) fn has_prefix_cache(&self) -> bool {
        self.prefix_luts.is_some()
    }

    /// Static splits depend only on the channel and stream, so resolve the
    /// histogram before entering the channel loop.
    pub(super) fn prefix_lut(
        &self,
        channel: usize,
        stream: usize,
    ) -> Option<(usize, &FusedPrefixLut)> {
        let PrefixLuts::Plain(caches) = self.prefix_luts.as_ref()? else {
            return None;
        };
        let cluster = self.prefix_cluster(channel, stream);
        let lut = caches
            .get(cluster)?
            .get_or_init(|| {
                self.tree
                    .histograms
                    .build_fused_prefix(cluster, &self.tree.memory_tracker)
            })
            .as_ref()?;
        Some((cluster, lut))
    }

    pub(super) fn rle_lut(
        &self,
        channel: usize,
        stream: usize,
        cursor: &RleCursor<'_>,
    ) -> Option<(usize, &FusedRleLut)> {
        let PrefixLuts::Rle(caches) = self.prefix_luts.as_ref()? else {
            return None;
        };
        let cluster = self.prefix_cluster(channel, stream);
        let lut = caches
            .get(cluster)?
            .get_or_init(|| {
                self.tree
                    .histograms
                    .rle_code(cluster)?
                    .build_fused(cursor, &self.tree.memory_tracker)
            })
            .as_ref()?;
        Some((cluster, lut))
    }

    fn prefix_cluster(&self, channel: usize, stream: usize) -> usize {
        let mut pos = 0;
        loop {
            match self.tree.nodes[pos] {
                TreeNode::Leaf { id, .. } => {
                    return self.tree.histograms.map_context_to_cluster(id as usize);
                }
                TreeNode::Split {
                    property,
                    val,
                    left,
                    right,
                } => {
                    let value = if property == 0 { channel } else { stream };
                    pos = if value as i32 > val { left } else { right } as usize;
                }
            }
        }
    }
}

pub struct Tree {
    pub nodes: Vec<TreeNode>,
    pub histograms: Histograms,
    memory_tracker: MemoryTracker,
}

fn validate_tree(tree: &[TreeNode], num_properties: usize, height_limit: usize) -> Result<()> {
    if tree.is_empty() {
        return Ok(());
    }

    // This mirrors libjxl's ValidateTree(), but avoids allocating
    // `num_properties * tree.len()` entries.
    //
    // We do an explicit DFS and keep the property ranges only for the current root->node path.
    // When descending into a child we update exactly one property's range (the one we split on)
    // and store the previous range in the child frame; when returning from that child we restore
    // it. This makes memory O(num_properties + height) instead of O(num_properties * tree_size).

    #[derive(Clone, Copy, Debug)]
    enum Stage {
        Enter,
        AfterLeft,
        AfterRight,
    }

    struct Frame {
        node: usize,
        depth: usize,
        stage: Stage,
        restore: Option<(usize, (i32, i32))>,
    }

    let mut property_ranges: Vec<(i32, i32)> = vec![(i32::MIN, i32::MAX); num_properties];
    let mut stack = vec![Frame {
        node: 0,
        depth: 0,
        stage: Stage::Enter,
        restore: None,
    }];

    while let Some(mut frame) = stack.pop() {
        if frame.depth > height_limit {
            return Err(at!(Error::TreeTooTall(frame.depth, height_limit)));
        }

        match (frame.stage, tree[frame.node]) {
            (Stage::Enter, TreeNode::Leaf { .. }) => {
                if let Some((p, old)) = frame.restore {
                    property_ranges[p] = old;
                }
            }
            (
                Stage::Enter,
                TreeNode::Split {
                    property,
                    val,
                    left,
                    right: _,
                },
            ) => {
                let p = property as usize;
                let (l, u) = property_ranges[p];
                if l > val || u <= val {
                    return Err(at!(Error::TreeSplitOnEmptyRange(property, val, l, u)));
                }

                frame.stage = Stage::AfterLeft;
                let depth = frame.depth;
                stack.push(frame);

                // Descend into left child: range becomes (val+1, u).
                let old = property_ranges[p];
                property_ranges[p] = (val + 1, u);
                stack.push(Frame {
                    node: left as usize,
                    depth: depth + 1,
                    stage: Stage::Enter,
                    restore: Some((p, old)),
                });
            }
            (
                Stage::AfterLeft,
                TreeNode::Split {
                    property,
                    val,
                    left: _,
                    right,
                },
            ) => {
                let p = property as usize;
                let (l, u) = property_ranges[p];
                if l > val || u <= val {
                    return Err(at!(Error::TreeSplitOnEmptyRange(property, val, l, u)));
                }

                frame.stage = Stage::AfterRight;
                let depth = frame.depth;
                stack.push(frame);

                // Descend into right child: range becomes (l, val).
                let old = property_ranges[p];
                property_ranges[p] = (l, val);
                stack.push(Frame {
                    node: right as usize,
                    depth: depth + 1,
                    stage: Stage::Enter,
                    restore: Some((p, old)),
                });
            }
            (Stage::AfterRight, TreeNode::Split { .. }) => {
                if let Some((p, old)) = frame.restore {
                    property_ranges[p] = old;
                }
            }
            _ => unreachable!("invalid tree validation state"),
        }
    }

    Ok(())
}

impl Debug for Tree {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Tree[{:?}]", self.nodes)
    }
}

#[derive(Debug)]
pub struct PredictionResult {
    pub guess: i64,
    pub multiplier: u32,
    pub context: u32,
}

pub const NUM_NONREF_PROPERTIES: usize = 16;
pub const PROPERTIES_PER_PREVCHAN: usize = 4;

const SPLIT_VAL_CONTEXT: usize = 0;
const PROPERTY_CONTEXT: usize = 1;
const PREDICTOR_CONTEXT: usize = 2;
const OFFSET_CONTEXT: usize = 3;
const MULTIPLIER_LOG_CONTEXT: usize = 4;
const MULTIPLIER_BITS_CONTEXT: usize = 5;
const NUM_TREE_CONTEXTS: usize = 6;

// Note: `property_buffer` is passed as input because this implementation relies on having the
// previous values available for computing the local gradient property.
// Also, the first two properties (the static properties) should be already set by the caller.
// All other properties should be 0 on the first call in a row.

/// Computes properties for tree traversal. Shared between flat and non-flat prediction.
/// Returns the weighted predictor prediction value.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compute_properties(
    prediction_data: PredictionData,
    xsize: usize,
    wp_state: Option<&mut WeightedPredictorState>,
    x: usize,
    y: usize,
    references: &Image<i32>,
    property_buffer: &mut [i32],
    used_mask: u32,
) -> i64 {
    let PredictionData {
        left,
        top,
        toptop,
        topleft,
        topright,
        leftleft,
        toprightright: _,
    } = prediction_data;

    // Assert length so the compiler can eliminate bounds checks for constant indices 0..16.
    assert!(property_buffer.len() >= NUM_NONREF_PROPERTIES);

    // Position (properties 2-3)
    if used_mask & 0b1100 != 0 {
        property_buffer[2] = y as i32;
        property_buffer[3] = x as i32;
    }

    // Neighbours (properties 4-7)
    if used_mask & 0b1111_0000 != 0 {
        property_buffer[4] = top.wrapping_abs();
        property_buffer[5] = left.wrapping_abs();
        property_buffer[6] = top;
        property_buffer[7] = left;
    }

    // Local gradient (properties 8-9, always computed together)
    if used_mask & 0b11_0000_0000 != 0 {
        property_buffer[8] = left.wrapping_sub(property_buffer[9]);
        property_buffer[9] = left.wrapping_add(top).wrapping_sub(topleft);
    }

    // FFV1 context properties (10-14)
    if used_mask & 0b0111_1100_0000_0000 != 0 {
        property_buffer[10] = left.wrapping_sub(topleft);
        property_buffer[11] = topleft.wrapping_sub(top);
        property_buffer[12] = top.wrapping_sub(topright);
        property_buffer[13] = top.wrapping_sub(toptop);
        property_buffer[14] = left.wrapping_sub(leftleft);
    }

    // Weighted predictor property (15).
    // We always need wp_pred for the return value when wp_state is present,
    // but only write property_buffer[15] when the tree uses it.
    let (wp_pred, wp_prop) = wp_state
        .map(|wp_state| wp_state.predict_and_property((x, y), xsize, &prediction_data))
        .unwrap_or((0, 0));
    if used_mask & (1 << 15) != 0 {
        property_buffer[15] = wp_prop;
    }

    // Reference properties (16+).
    if used_mask >> 16 != 0 {
        copy_ref_properties(references, x, property_buffer);
    }

    wp_pred
}

#[inline(always)]
fn copy_ref_properties(references: &Image<i32>, x: usize, property_buffer: &mut [i32]) {
    let num_refs = references.size().0;
    if num_refs == 0 {
        return;
    }
    let src = references.row(x);
    let dst = &mut property_buffer[NUM_NONREF_PROPERTIES..];
    match num_refs {
        4 => dst[..4].copy_from_slice(&src[..4]),
        8 => dst[..8].copy_from_slice(&src[..8]),
        12 => dst[..12].copy_from_slice(&src[..12]),
        _ => dst[..num_refs].copy_from_slice(&src[..num_refs]),
    }
}

/// Fast property computation paired with a register-carried [`WpRowCursor`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_properties_with_wp_cursor<
    const HAS_WP: bool,
    const INTERIOR: bool,
    const DEFAULT_WP: bool,
>(
    prediction_data: PredictionData,
    mut wp_cursor: Option<&mut WpRowCursor<'_>>,
    x: usize,
    y: usize,
    references: &Image<i32>,
    property_buffer: &mut [i32],
    used_mask: u32,
) -> i64 {
    let PredictionData {
        left,
        top,
        toptop,
        topleft,
        topright,
        leftleft,
        toprightright: _,
    } = prediction_data;

    assert!(property_buffer.len() >= NUM_NONREF_PROPERTIES);

    if used_mask & 0b1100 != 0 {
        property_buffer[2] = y as i32;
        property_buffer[3] = x as i32;
    }

    if used_mask & 0b1111_0000 != 0 {
        property_buffer[4] = top.wrapping_abs();
        property_buffer[5] = left.wrapping_abs();
        property_buffer[6] = top;
        property_buffer[7] = left;
    }

    if used_mask & 0b11_0000_0000 != 0 {
        property_buffer[8] = left.wrapping_sub(property_buffer[9]);
        property_buffer[9] = left.wrapping_add(top).wrapping_sub(topleft);
    }

    if used_mask & 0b0111_1100_0000_0000 != 0 {
        property_buffer[10] = left.wrapping_sub(topleft);
        property_buffer[11] = topleft.wrapping_sub(top);
        property_buffer[12] = top.wrapping_sub(topright);
        property_buffer[13] = top.wrapping_sub(toptop);
        property_buffer[14] = left.wrapping_sub(leftleft);
    }

    let wp_pred = if HAS_WP {
        let wp = wp_cursor.as_mut().unwrap();
        let (wp_pred, wp_prop) = if INTERIOR {
            wp.predict_and_property_interior::<DEFAULT_WP>(x, &prediction_data)
        } else {
            wp.predict_and_property::<DEFAULT_WP>(x, &prediction_data)
        };
        if used_mask & (1 << 15) != 0 {
            property_buffer[15] = wp_prop;
        }
        wp_pred
    } else {
        0
    };

    if used_mask >> 16 != 0 {
        copy_ref_properties(references, x, property_buffer);
    }

    wp_pred
}

/// Prediction using standard tree traversal.
/// Used for small channels where building a flat tree isn't worth it.
#[inline]
#[instrument(level = "trace", ret)]
#[allow(clippy::too_many_arguments)]
pub(super) fn predict(
    tree: &[TreeNode],
    prediction_data: PredictionData,
    xsize: usize,
    wp_state: Option<&mut WeightedPredictorState>,
    x: usize,
    y: usize,
    references: &Image<i32>,
    property_buffer: &mut [i32],
    used_mask: u32,
) -> PredictionResult {
    let wp_pred = compute_properties(
        prediction_data,
        xsize,
        wp_state,
        x,
        y,
        references,
        property_buffer,
        used_mask,
    );

    trace!(?property_buffer, "new properties");

    let mut tree_node = 0;
    while let TreeNode::Split {
        property,
        val,
        left,
        right,
    } = tree[tree_node]
    {
        if property_buffer[property as usize] > val {
            trace!(
                "left at node {tree_node} [{} > {val}]",
                property_buffer[property as usize]
            );
            tree_node = left as usize;
        } else {
            trace!(
                "right at node {tree_node} [{} <= {val}]",
                property_buffer[property as usize]
            );
            tree_node = right as usize;
        }
    }

    trace!(leaf = ?tree[tree_node]);

    let TreeNode::Leaf {
        predictor,
        offset,
        multiplier,
        id,
    } = tree[tree_node]
    else {
        unreachable!();
    };

    let pred = predictor.predict_one(prediction_data, wp_pred);

    PredictionResult {
        guess: pred + offset as i64,
        multiplier,
        context: id,
    }
}

/// Optimized prediction using flat tree (matches C++ context_predict.h:351-371).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn predict_pruned(
    tree: &PrunedTree,
    prediction_data: PredictionData,
    xsize: usize,
    wp_state: Option<&mut WeightedPredictorState>,
    x: usize,
    y: usize,
    references: &Image<i32>,
    property_buffer: &mut [i32],
    used_mask: u32,
) -> PredictionResult {
    let wp_pred = compute_properties(
        prediction_data,
        xsize,
        wp_state,
        x,
        y,
        references,
        property_buffer,
        used_mask,
    );

    let flat_tree = match tree {
        PrunedTree::Mask(tree) => {
            return tree
                .leaf(property_buffer)
                .prediction(prediction_data, wp_pred);
        }
        PrunedTree::Flat(flat) => flat,
    };

    // Flat tree traversal — all child_id + offset values are validated
    // in build_flat_tree, so indexing here cannot go out of bounds.
    let mut pos = 0;
    loop {
        let node = &flat_tree[pos];

        if node.property0 < 0 {
            // Leaf node — predictor was pre-validated at tree build time
            return node.prediction(prediction_data, wp_pred);
        }

        // Split node: C++ logic from context_predict.h:361-365
        let p0 = property_buffer[node.property0 as usize] <= node.splitval0_or_predictor;
        let off0 = if property_buffer[node.properties_or_offset[0] as usize]
            <= node.splitvals_or_multiplier[0]
        {
            1
        } else {
            0
        };
        let off1 = if property_buffer[node.properties_or_offset[1] as usize]
            <= node.splitvals_or_multiplier[1]
        {
            3
        } else {
            2
        };

        pos = (node.child_id + if p0 { off1 } else { off0 }) as usize;
    }
}

impl Tree {
    pub(super) fn pruned_tree(&self, nodes: &[TreeNode], width: usize) -> Result<PrunedTree> {
        if width >= 64
            && let Some(tree) = BitsetTree::build(nodes, &self.memory_tracker)
        {
            return Ok(PrunedTree::Mask(tree));
        }
        Ok(PrunedTree::Flat(Self::build_flat_tree(nodes)?))
    }

    #[instrument(level = "debug", skip(br, memory_tracker), err)]
    pub fn read(
        br: &mut BitReader,
        size_limit: usize,
        height_limit: usize,
        memory_tracker: &MemoryTracker,
    ) -> Result<Tree> {
        assert!(size_limit <= u32::MAX as usize);
        trace!(pos = br.total_bits_read());
        let tree_histograms = Histograms::decode(NUM_TREE_CONTEXTS, br, true)?;
        let mut tree_reader = SymbolReader::new(&tree_histograms, br, None)?;
        // TODO(veluca): consider early-exiting for trees known to be infinite.
        let mut tree: Vec<TreeNode> = vec![];
        let mut to_decode = 1;
        let mut leaf_id = 0;
        let mut max_property = 0;
        while to_decode > 0 {
            if tree.len() >= size_limit {
                return Err(at!(Error::TreeTooLarge(tree.len() + 1, size_limit)));
            }
            if tree.len() >= tree.capacity() {
                tree.try_reserve(tree.len() * 2 + 1)
                    .map_err(|e| at!(Error::from(e)))?;
            }
            to_decode -= 1;
            let property = tree_reader.read_unsigned(&tree_histograms, br, PROPERTY_CONTEXT);
            trace!(property);
            if let Some(property) = property.checked_sub(1) {
                // inner node.
                if property > 255 {
                    return Err(at!(Error::InvalidProperty(property)));
                }
                max_property = max_property.max(property);
                let splitval = tree_reader.read_signed(&tree_histograms, br, SPLIT_VAL_CONTEXT);
                let left_child = (tree.len() + to_decode + 1) as u32;
                let node = TreeNode::Split {
                    property: property as u8,
                    val: splitval,
                    left: left_child,
                    right: left_child + 1,
                };
                trace!("split node {:?}", node);
                to_decode += 2;
                tree.push(node);
            } else {
                let predictor = Predictor::try_from(tree_reader.read_unsigned(
                    &tree_histograms,
                    br,
                    PREDICTOR_CONTEXT,
                ))?;
                let offset = tree_reader.read_signed(&tree_histograms, br, OFFSET_CONTEXT);
                let mul_log =
                    tree_reader.read_unsigned(&tree_histograms, br, MULTIPLIER_LOG_CONTEXT);
                if mul_log >= 31 {
                    return Err(at!(Error::TreeMultiplierTooLarge(mul_log, 31)));
                }
                let mul_bits =
                    tree_reader.read_unsigned(&tree_histograms, br, MULTIPLIER_BITS_CONTEXT);
                let multiplier = (mul_bits as u64 + 1) << mul_log;
                if multiplier > (u32::MAX as u64) {
                    return Err(at!(Error::TreeMultiplierBitsTooLarge(mul_bits, mul_log)));
                }
                let node = TreeNode::Leaf {
                    predictor,
                    offset,
                    id: leaf_id,
                    multiplier: multiplier as u32,
                };
                leaf_id += 1;
                trace!("leaf node {:?}", node);
                tree.push(node);
            }
        }
        tree_reader.check_final_state(&tree_histograms, br)?;

        let num_properties = max_property as usize + 1;
        validate_tree(&tree, num_properties, height_limit)?;

        // Check memory budget for flat tree allocation
        memory_tracker.check_alloc((tree.len() * core::mem::size_of::<FlatTreeNode>()) as u64)?;

        let histograms = Histograms::decode(tree.len().div_ceil(2), br, true)?;

        Ok(Tree {
            nodes: tree,
            histograms,
            memory_tracker: memory_tracker.clone(),
        })
    }

    /// Compute a bitmask of which properties the tree actually splits on.
    /// Only those properties need to be computed per pixel in `compute_properties`.
    pub(super) fn compute_used_property_mask(nodes: &[TreeNode]) -> u32 {
        let mut mask = 0u32;
        for node in nodes {
            if let TreeNode::Split { property, .. } = node {
                // Properties >= 32 can't be tracked in a u32 mask; set all high
                // bits so they are always computed in compute_properties.
                mask |= 1u32.checked_shl(*property as u32).unwrap_or(u32::MAX);
            }
        }
        // Properties 8 and 9 are coupled: property 8 reads the previous value
        // of property 9, and property 9 is written alongside 8. If either is
        // used by the tree, both must be computed.
        if mask & ((1 << 8) | (1 << 9)) != 0 {
            mask |= (1 << 8) | (1 << 9);
        }
        mask
    }

    /// Build flat tree using BFS traversal (matches C++ encoding.cc:81-144).
    /// Each flat node stores parent + both children info to reduce branches.
    pub(super) fn build_flat_tree(nodes: &[TreeNode]) -> Result<Vec<FlatTreeNode>> {
        use alloc::collections::VecDeque;

        if nodes.is_empty() {
            return Ok(vec![]);
        }

        let mut flat_nodes =
            Vec::new_with_capacity(nodes.len()).map_err(|e| at!(Error::from(e)))?;
        let mut queue: VecDeque<usize> = VecDeque::new();
        queue.push_back(0); // Start with root

        while let Some(cur_idx) = queue.pop_front() {
            match &nodes[cur_idx] {
                TreeNode::Leaf {
                    predictor,
                    offset,
                    multiplier,
                    id,
                } => {
                    flat_nodes.push(FlatTreeNode::leaf(*predictor, *offset, *multiplier, *id));
                }
                TreeNode::Split {
                    property,
                    val,
                    left,
                    right,
                } => {
                    // childID points to first of 4 grandchildren in output
                    let child_id = (flat_nodes.len() + queue.len() + 1) as u32;

                    let mut flat = FlatTreeNode {
                        property0: *property as i32,
                        splitval0_or_predictor: *val,
                        splitvals_or_multiplier: [0, 0],
                        child_id,
                        properties_or_offset: [0, 0],
                        predictor: Predictor::Zero, // unused for split nodes
                    };

                    // Process left (i=0) and right (i=1) children
                    for (i, &child_idx) in [*left as usize, *right as usize].iter().enumerate() {
                        match &nodes[child_idx] {
                            TreeNode::Leaf { .. } => {
                                // Child is leaf: set property=0 and enqueue leaf twice
                                flat.properties_or_offset[i] = 0;
                                flat.splitvals_or_multiplier[i] = 0;
                                queue.push_back(child_idx);
                                queue.push_back(child_idx);
                            }
                            TreeNode::Split {
                                property: cp,
                                val: cv,
                                left: cl,
                                right: cr,
                            } => {
                                // Child is split: store property/splitval and enqueue grandchildren
                                flat.properties_or_offset[i] = *cp as i16;
                                flat.splitvals_or_multiplier[i] = *cv;
                                queue.push_back(*cl as usize);
                                queue.push_back(*cr as usize);
                            }
                        }
                    }

                    flat_nodes.push(flat);
                }
            }
        }

        // Validate that all child_id references are within bounds.
        // Split nodes can index up to child_id + 3 (the maximum offset from off1).
        let len = flat_nodes.len();
        for node in &flat_nodes {
            if node.property0 >= 0 {
                // Split node: child_id + 3 must be a valid index
                let max_child = node.child_id as usize + 3;
                if max_child >= len {
                    return Err(at!(Error::TreeTooLarge(max_child + 1, len)));
                }
            }
        }

        Ok(flat_nodes)
    }

    pub fn max_property_count(&self) -> usize {
        self.nodes
            .iter()
            .map(|x| match x {
                TreeNode::Leaf { .. } => 0,
                TreeNode::Split { property, .. } => *property,
            })
            .max()
            .unwrap_or_default() as usize
            + 1
    }
}

#[cfg(test)]
mod level_tests {
    use super::*;
    use crate::api::JxlCodestreamLevel;

    fn encoded_comb(depth: usize) -> Vec<u8> {
        // Three prefix tables: implicit zero for leaf fields, property 0/1,
        // and a fixed split-value token followed by twelve bits.
        let mut bits = vec![
            (0, 1),
            (1, 1),
            (2, 2), // no LZ77, simple context map
            (2, 2),
            (1, 2),
            (0, 2),
            (0, 2),
            (0, 2),
            (0, 2),
            (1, 1),
            (1, 4),
            (0, 1),
            (0, 1), // prefix, HybridUint 100
            (1, 4),
            (0, 1),
            (0, 1),
            (1, 4),
            (0, 1),
            (0, 1),
            (0, 1),
            (1, 1),
            (0, 4),
            (1, 1),
            (3, 4),
            (5, 3), // alphabets 1, 2, 14
            (1, 2),
            (1, 2),
            (0, 1),
            (1, 1), // two property symbols
            (1, 2),
            (0, 2),
            (13, 4), // one split-value token
        ];
        for i in 0..depth {
            bits.extend([(1, 1), (2 * i as u64, 12)]);
            if i != 0 {
                bits.push((0, 1)); // right sibling at this depth
            }
        }
        bits.extend([(0, 1), (0, 1)]); // children of the deepest split
        bits.extend([(0, 1), (1, 1), (0, 2), (1, 1), (0, 4), (0, 1)]);
        crate::util::test::pack_bits(&bits)
    }

    #[test]
    fn ma_tree_encoded_node_and_depth_limits() {
        let bytes = encoded_comb(65);
        let tracker = MemoryTracker::unlimited();
        let read = |nodes, depth| Tree::read(&mut BitReader::new(&bytes), nodes, depth, &tracker);
        assert_eq!(read(131, 2048).unwrap().nodes.len(), 131);
        assert!(matches!(
            read(130, 2048).err().unwrap().error(),
            Error::TreeTooLarge(131, 130)
        ));
        assert!(matches!(
            read(131, 64).err().unwrap().error(),
            Error::TreeTooTall(65, 64)
        ));
    }

    fn comb(depth: usize) -> Vec<TreeNode> {
        let leaf = TreeNode::Leaf {
            predictor: Predictor::Zero,
            offset: 0,
            multiplier: 1,
            id: 0,
        };
        let mut nodes = vec![leaf; 2 * depth + 1];
        for i in 0..depth {
            nodes[2 * i] = TreeNode::Split {
                property: 0,
                val: i as i32,
                left: (2 * i + 2) as u32,
                right: (2 * i + 1) as u32,
            };
        }
        nodes
    }

    #[test]
    fn ma_tree_depth_selected_level_boundaries() {
        for level in [JxlCodestreamLevel::Level5, JxlCodestreamLevel::Level10] {
            let bound = level.max_ma_tree_depth();
            validate_tree(&comb(bound), 1, bound).unwrap();
            let error = validate_tree(&comb(bound + 1), 1, bound).unwrap_err();
            assert!(matches!(error.error(), Error::TreeTooTall(actual, limit)
                if *actual == bound + 1 && *limit == bound));
        }
        validate_tree(
            &comb(65),
            1,
            JxlCodestreamLevel::Level10.max_ma_tree_depth(),
        )
        .unwrap();
    }
}

#[cfg(test)]
mod bitset_tests {
    use super::*;

    #[test]
    fn property_masks_match_branch_boundaries_and_repeated_splits() {
        let leaf = |id| TreeNode::Leaf {
            predictor: Predictor::Gradient,
            offset: id as i32 - 3,
            multiplier: id + 1,
            id,
        };
        let nodes = [
            TreeNode::Split {
                property: 9,
                val: 17,
                left: 1,
                right: 2,
            },
            TreeNode::Split {
                property: 2,
                val: -11,
                left: 3,
                right: 4,
            },
            TreeNode::Split {
                property: 9,
                val: -40,
                left: 5,
                right: 6,
            },
            leaf(0),
            leaf(1),
            leaf(2),
            leaf(3),
        ];
        let too_small = MemoryTracker::with_limit(4096);
        assert!(BitsetTree::build(&nodes, &too_small).is_none());
        assert_eq!(too_small.allocated(), 0);
        let tracker = MemoryTracker::with_limit(32_768);
        let tree = BitsetTree::build(&nodes, &tracker).unwrap();
        assert!(tracker.allocated() > 0);
        let no_scratch = MemoryTracker::with_limit(tracker.allocated());
        assert!(BitsetTree::build(&nodes, &no_scratch).is_none());
        assert_eq!(no_scratch.allocated(), 0);
        let boundaries = [
            i32::MIN,
            -1024,
            -41,
            -40,
            -39,
            -12,
            -11,
            -10,
            16,
            17,
            18,
            1023,
            i32::MAX,
        ];
        let mut properties = [0; 10];
        for y in boundaries {
            for g in boundaries {
                properties[2] = y;
                properties[9] = g;
                let mut index = 0;
                while let TreeNode::Split {
                    property,
                    val,
                    left,
                    right,
                } = nodes[index]
                {
                    index = if properties[property as usize] > val {
                        left
                    } else {
                        right
                    } as usize;
                }
                let TreeNode::Leaf {
                    id,
                    multiplier,
                    offset,
                    ..
                } = nodes[index]
                else {
                    unreachable!()
                };
                let result = tree.leaf(&properties);
                assert_eq!(result.child_id, id);
                assert_eq!(result.splitvals_or_multiplier[0] as u32, multiplier);
                assert_eq!(result.properties_or_offset[0] as i32, offset);
            }
        }
        drop(tree);
        assert_eq!(tracker.allocated(), 0);
    }

    #[test]
    fn bitset_view_matches_tree_across_bucket_counts() {
        // Build complete binary trees with 16, 128, and 256 leaves (depths 4, 7, 8)
        // splitting across 4 distinct properties with wide split values.
        let mut scratch = BitsetTreeScratch::default();
        for (depth, expected_buckets) in [(4usize, 1usize), (7, 2), (8, 4)] {
            let num_leaves = 1usize << depth;
            let mut nodes = Vec::with_capacity(2 * num_leaves);
            struct Entry {
                node_idx: usize,
                depth: usize,
                lo: [i32; 4],
                hi: [i32; 4],
            }
            let props = [2u8, 6, 9, 15];
            let mut next_leaf_id = 0u32;
            nodes.push(TreeNode::Leaf {
                predictor: Predictor::Zero,
                offset: 0,
                multiplier: 1,
                id: 0,
            });
            let mut queue = std::collections::VecDeque::new();
            queue.push_back(Entry {
                node_idx: 0,
                depth: 0,
                lo: [-1024; 4],
                hi: [1023; 4],
            });
            while let Some(e) = queue.pop_front() {
                if e.depth == depth {
                    nodes[e.node_idx] = TreeNode::Leaf {
                        predictor: Predictor::Gradient,
                        offset: (next_leaf_id as i32) - 50,
                        multiplier: (next_leaf_id % 7) + 1,
                        id: next_leaf_id,
                    };
                    next_leaf_id += 1;
                    continue;
                }
                let p = e.depth % 4;
                let mid = (e.lo[p] + e.hi[p]) / 2;
                let left_idx = nodes.len();
                let right_idx = left_idx + 1;
                nodes.push(TreeNode::Leaf {
                    predictor: Predictor::Zero,
                    offset: 0,
                    multiplier: 1,
                    id: 0,
                });
                nodes.push(TreeNode::Leaf {
                    predictor: Predictor::Zero,
                    offset: 0,
                    multiplier: 1,
                    id: 0,
                });
                nodes[e.node_idx] = TreeNode::Split {
                    property: props[p],
                    val: mid,
                    left: left_idx as u32,
                    right: right_idx as u32,
                };
                let mut left_lo = e.lo;
                left_lo[p] = mid + 1;
                queue.push_back(Entry {
                    node_idx: left_idx,
                    depth: e.depth + 1,
                    lo: left_lo,
                    hi: e.hi,
                });
                let mut right_hi = e.hi;
                right_hi[p] = mid;
                queue.push_back(Entry {
                    node_idx: right_idx,
                    depth: e.depth + 1,
                    lo: e.lo,
                    hi: right_hi,
                });
            }

            let view = BitsetTreeView::build(&nodes, &mut scratch)
                .expect("valid <=256-leaf tree should build BitsetTreeView");
            assert_eq!(view.num_leaf_buckets(), expected_buckets);

            let samples = [-2000, -1024, -512, -1, 0, 1, 511, 1023, 2000];
            let mut pb = [0i32; 16];
            for &a in &samples {
                for &b in &samples {
                    for &c in &samples {
                        pb[2] = a;
                        pb[6] = b;
                        pb[9] = c;
                        pb[15] = a.wrapping_sub(b);
                        let mut idx = 0usize;
                        while let TreeNode::Split {
                            property,
                            val,
                            left,
                            right,
                        } = nodes[idx]
                        {
                            idx = if pb[property as usize] > val {
                                left
                            } else {
                                right
                            } as usize;
                        }
                        let TreeNode::Leaf {
                            id,
                            multiplier,
                            offset,
                            ..
                        } = nodes[idx]
                        else {
                            unreachable!()
                        };
                        let leaf = view.leaf_dynamic(&pb);
                        assert_eq!(leaf.context, id);
                        assert_eq!(leaf.multiplier, multiplier);
                        assert_eq!(leaf.offset, offset);
                        if expected_buckets == 1 {
                            let single = view.leaf_single_bucket(&pb);
                            assert_eq!(single.context, id);
                            assert_eq!(single.multiplier, multiplier);
                            assert_eq!(single.offset, offset);
                        }
                    }
                }
            }
        }
    }
}
