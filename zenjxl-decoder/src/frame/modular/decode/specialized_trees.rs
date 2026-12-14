// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};
use core::ops::Range;
use whereat::at;

use crate::{
    bit_reader::BitReader,
    entropy_coding::decode::{Histograms, SymbolReader, unpack_signed},
    error::Result,
    frame::modular::{
        ModularChannel, Predictor, Tree,
        decode::{
            ModularScratch,
            channel::{ModularChannelDecoder, SymbolSource},
            common::{make_pixel, precompute_references},
        },
        predict::{PredictionData, WeightedPredictorState, clamped_gradient},
        tree::{
            NUM_NONREF_PROPERTIES, PROPERTIES_PER_PREVCHAN, PrunedTree, TreeNode, predict_pruned,
        },
    },
    headers::modular::GroupHeader,
    image::Image,
    util::IsolatedBuf,
};

/// `C420`: every cluster uses hybrid-uint config 420 and LZ77 is off, so the
/// specialised `read_*_config_420` reader can be used (no reader-state
/// dispatch, no per-cluster config lookup per pixel).
pub struct NoWpTree<const C420: bool> {
    search_tree: PrunedTree,
    references: Image<i32>,
    property_buffer: IsolatedBuf<i32>,
    used_mask: u32,
    /// The decoded residual every leaf of this tree produces, when every
    /// reachable cluster is a single-symbol distribution (see
    /// `Histograms::single_symbol_value`): the entropy read is skipped.
    single_value: Option<i32>,
}

impl<const C420: bool> NoWpTree<C420> {
    fn new(
        nodes: Vec<TreeNode>,
        tree: &Tree,
        channel: usize,
        stream: usize,
        xsize: usize,
        single_symbol: Option<u32>,
    ) -> Result<Self> {
        let num_ref_props = tree
            .max_property_count()
            .saturating_sub(NUM_NONREF_PROPERTIES)
            .next_multiple_of(PROPERTIES_PER_PREVCHAN);
        let references = Image::<i32>::new((num_ref_props, xsize))?;
        let num_properties = NUM_NONREF_PROPERTIES + num_ref_props;
        let mut property_buffer = IsolatedBuf::<i32>::new(num_properties);

        property_buffer[0] = channel as i32;
        property_buffer[1] = stream as i32;

        let used_mask = Tree::compute_used_property_mask(&nodes);
        let search_tree = tree.pruned_tree(&nodes, xsize)?;

        Ok(Self {
            search_tree,
            references,
            property_buffer,
            used_mask,
            single_value: single_symbol.map(unpack_signed),
        })
    }
}

impl<const C420: bool> ModularChannelDecoder for NoWpTree<C420> {
    const NEEDS_TOP: bool = true;
    const NEEDS_TOPTOP: bool = true;

    fn init_row(&mut self, buffers: &mut [&mut ModularChannel], chan: usize, y: usize) {
        precompute_references(buffers, chan, y, &mut self.references);
        // Only index 9 carries state across pixels (used by property 8 = left - prev_gradient).
        // All other properties [2..] are overwritten before being read in compute_properties.
        self.property_buffer[9] = 0;
    }

    #[inline(always)]
    fn decode_one<S: SymbolSource>(
        &mut self,
        prediction_data: PredictionData,
        pos: (usize, usize),
        xsize: usize,
        src: &mut S,
        histograms: &Histograms,
    ) -> i32 {
        let prediction_result = predict_pruned(
            &self.search_tree,
            prediction_data,
            xsize,
            None,
            pos.0,
            pos.1,
            &self.references,
            &mut self.property_buffer,
            self.used_mask,
        );
        let dec = if let Some(sv) = self.single_value {
            sv
        } else if C420 {
            src.read_signed_420(histograms, prediction_result.context as usize)
        } else {
            src.read_signed(histograms, prediction_result.context as usize)
        };
        make_pixel(dec, prediction_result.multiplier, prediction_result.guess)
    }
}

pub struct GeneralTree<const C420: bool> {
    no_wp_tree: NoWpTree<C420>,
    wp_state: WeightedPredictorState,
}

impl<const C420: bool> GeneralTree<C420> {
    fn new(
        nodes: Vec<TreeNode>,
        tree: &Tree,
        header: &GroupHeader,
        channel: usize,
        stream: usize,
        xsize: usize,
        single_symbol: Option<u32>,
    ) -> Result<Self> {
        let wp_state = WeightedPredictorState::new(&header.wp_header, xsize)?;
        Ok(Self {
            no_wp_tree: NoWpTree::new(nodes, tree, channel, stream, xsize, single_symbol)?,
            wp_state,
        })
    }
}

impl<const C420: bool> ModularChannelDecoder for GeneralTree<C420> {
    const NEEDS_TOP: bool = true;
    const NEEDS_TOPTOP: bool = true;
    const USE_CURSOR: bool = C420;

    fn init_row(&mut self, buffers: &mut [&mut ModularChannel], chan: usize, y: usize) {
        self.no_wp_tree.init_row(buffers, chan, y);
    }

    #[inline(always)]
    fn decode_one<S: SymbolSource>(
        &mut self,
        prediction_data: PredictionData,
        pos: (usize, usize),
        xsize: usize,
        src: &mut S,
        histograms: &Histograms,
    ) -> i32 {
        let prediction_result = predict_pruned(
            &self.no_wp_tree.search_tree,
            prediction_data,
            xsize,
            Some(&mut self.wp_state),
            pos.0,
            pos.1,
            &self.no_wp_tree.references,
            &mut self.no_wp_tree.property_buffer,
            self.no_wp_tree.used_mask,
        );
        let dec = if let Some(sv) = self.no_wp_tree.single_value {
            sv
        } else if C420 {
            src.read_signed_420(histograms, prediction_result.context as usize)
        } else {
            src.read_signed(histograms, prediction_result.context as usize)
        };
        let val = make_pixel(dec, prediction_result.multiplier, prediction_result.guess);
        self.wp_state.update_errors(val, pos, xsize);
        val
    }
}

const LUT_MAX_SPLITVAL: i32 = 1023;
const LUT_MIN_SPLITVAL: i32 = -1024;
const LUT_TABLE_SIZE: usize = (LUT_MAX_SPLITVAL - LUT_MIN_SPLITVAL + 1) as usize;
const _: () = assert!(LUT_TABLE_SIZE.is_power_of_two());

fn make_lut(tree: &[TreeNode]) -> Option<[u8; LUT_TABLE_SIZE]> {
    struct RangeAndNode {
        range: Range<i32>,
        node: u32,
    }
    let mut stack = vec![RangeAndNode {
        range: LUT_MIN_SPLITVAL..LUT_MAX_SPLITVAL + 1,
        node: 0,
    }];

    let mut ans = [0u8; LUT_TABLE_SIZE];
    while let Some(RangeAndNode { range, node }) = stack.pop() {
        let v = tree[node as usize];
        match v {
            TreeNode::Split {
                val, left, right, ..
            } => {
                let first_left = val + 1;
                if first_left >= range.end || first_left <= range.start {
                    return None;
                }
                stack.push(RangeAndNode {
                    range: first_left..range.end,
                    node: left,
                });
                stack.push(RangeAndNode {
                    range: range.start..first_left,
                    node: right,
                });
            }
            TreeNode::Leaf {
                offset,
                multiplier,
                id,
                ..
            } => {
                if offset != 0 || multiplier != 1 {
                    return None;
                }
                let start = range.start - LUT_MIN_SPLITVAL;
                let end = range.end - LUT_MIN_SPLITVAL;
                ans[start as usize..end as usize].fill(id as u8);
            }
        }
    }

    Some(ans)
}

/// Trees whose every node uses the weighted predictor (WP property splits,
/// Weighted leaves): a lookup table from the WP property to the cluster.
/// With `C420` every hybrid-uint config is 4/2/0 and there is no LZ77, so
/// the specialised config-420 reader is used; otherwise the regular one.
pub struct WpOnlyLookup<const C420: bool> {
    lut: [u8; LUT_TABLE_SIZE],
    wp_state: WeightedPredictorState,
}

/// See [`WpOnlyLookup`].
pub type WpOnlyLookupConfig420 = WpOnlyLookup<true>;

impl<const C420: bool> WpOnlyLookup<C420> {
    fn new(
        tree: &[TreeNode],
        histograms: &Histograms,
        header: &GroupHeader,
        xsize: usize,
        scratch: &mut ModularScratch,
    ) -> Option<Self> {
        if C420 && !histograms.can_use_config_420_fast_path() {
            return None;
        }
        // The general variant reads through a `PlainCursor`, which LZ77
        // streams cannot use; those keep the general tree path.
        if !C420 && histograms.uses_lz77() {
            return None;
        }
        let lut = make_lut(tree)?;
        let wp_state =
            WeightedPredictorState::take_from_scratch(&header.wp_header, xsize, &mut scratch.wp)
                .ok()?;
        Some(Self { lut, wp_state })
    }

    /// Decodes the whole channel row by row through
    /// [`WeightedPredictorState::decode_row`]; same output as the
    /// per-sample `decode_one` path.
    pub(super) fn decode_channel(
        mut self,
        channel: &mut ModularChannel,
        reader: &mut SymbolReader,
        br: &mut BitReader,
        histograms: &Histograms,
        scratch: &mut ModularScratch,
    ) {
        const { assert!(crate::frame::modular::IMAGE_OFFSET.1 == 2) };
        let off = crate::frame::modular::IMAGE_OFFSET.0;
        let (w, h) = channel.data.size();
        let lut = &self.lut;
        // Entropy state in registers (`PlainCursor`, streams without LZ77);
        // near the end of the data one symbol at a time goes through the
        // regular reader.
        let mut cursor = reader.plain_cursor(br);
        for y in 0..h {
            let [row, row_top, row_toptop] = channel.data.distinct_full_rows_mut([y + 2, y + 1, y]);
            self.wp_state.decode_row(
                y,
                &mut row[off..off + w],
                &row_top[off..off + w],
                &row_toptop[off..off + w],
                |property| {
                    let ctx = lut[(property as i64 - LUT_MIN_SPLITVAL as i64)
                        .clamp(0, LUT_TABLE_SIZE as i64 - 1)
                        as usize] as usize;
                    if let Some(c) = cursor.as_mut() {
                        let fast = if C420 {
                            histograms.read_unsigned_plain_420(c, ctx)
                        } else {
                            histograms.read_unsigned_plain(c, ctx)
                        };
                        if let Some(v) = fast {
                            return unpack_signed(v);
                        }
                    }
                    let (v, c) = read_slow::<C420>(cursor.take(), reader, br, histograms, ctx);
                    cursor = c;
                    v
                },
            );
        }
        if let Some(c) = cursor {
            reader.finish_plain_cursor(c, br);
        }
        self.wp_state.return_to_scratch(&mut scratch.wp);
    }
}

/// One read through the regular reader, handing a [`PlainCursor`] back and
/// forth by value.
#[cold]
#[inline(never)]
fn read_slow<'a, const C420: bool>(
    cursor: Option<crate::entropy_coding::decode::PlainCursor<'a>>,
    reader: &mut SymbolReader,
    br: &mut BitReader<'a>,
    histograms: &Histograms,
    cluster: usize,
) -> (i32, Option<crate::entropy_coding::decode::PlainCursor<'a>>) {
    if let Some(c) = cursor {
        reader.finish_plain_cursor(c, br);
    }
    let v = if C420 {
        reader.read_signed_clustered_config_420(histograms, br, cluster)
    } else {
        reader.read_signed_clustered_inline(histograms, br, cluster)
    };
    (v, reader.plain_cursor(br))
}

impl<const C420: bool> ModularChannelDecoder for WpOnlyLookup<C420> {
    const NEEDS_TOP: bool = true;
    const NEEDS_TOPTOP: bool = true;

    fn init_row(&mut self, _buffers: &mut [&mut ModularChannel], _chan: usize, _y: usize) {
        // nothing to do
    }

    #[inline(always)]
    fn decode_one<S: SymbolSource>(
        &mut self,
        prediction_data: PredictionData,
        pos: (usize, usize),
        xsize: usize,
        src: &mut S,
        histograms: &Histograms,
    ) -> i32 {
        let (wp_pred, property) = self
            .wp_state
            .predict_and_property(pos, xsize, &prediction_data);
        let ctx = self.lut[(property as i64 - LUT_MIN_SPLITVAL as i64)
            .clamp(0, LUT_TABLE_SIZE as i64 - 1) as usize] as usize;
        let dec = if C420 {
            src.read_signed_420(histograms, ctx)
        } else {
            src.read_signed(histograms, ctx)
        };
        let val = dec.wrapping_add(wp_pred as i32);
        self.wp_state.update_errors(val, pos, xsize);
        val
    }
}

/// Property 9 is the "gradient property": left + top - topleft
const GRADIENT_PROPERTY: u8 = 9;

/// Gradient lookup for trees that split only on property 9 (the gradient
/// property) with Gradient leaves: libjxl's `kGradientFixedDC` DC tree and
/// lossless effort 2. With `C420`, every hybrid-uint config is 4/2/0 and
/// there is no LZ77, so the specialized config-420 reader is used; otherwise
/// the regular clustered reader (any uint configs, LZ77 allowed).
pub struct GradientLookup<const C420: bool> {
    lut: [u8; LUT_TABLE_SIZE],
}

/// See [`GradientLookup`].
pub type GradientLookupConfig420 = GradientLookup<true>;

fn make_gradient_lut<const C420: bool>(
    tree: &[TreeNode],
    histograms: &Histograms,
) -> Option<GradientLookup<C420>> {
    if C420 && !histograms.can_use_config_420_fast_path() {
        return None;
    }
    // Verify all splits are on property 9 and all leaves have Gradient predictor
    for node in tree {
        match node {
            TreeNode::Split { property, .. } => {
                if *property != GRADIENT_PROPERTY {
                    return None;
                }
            }
            TreeNode::Leaf { predictor, .. } => {
                if *predictor != Predictor::Gradient {
                    return None;
                }
            }
        }
    }

    let lut = make_lut(tree)?;
    Some(GradientLookup { lut })
}

impl<const C420: bool> ModularChannelDecoder for GradientLookup<C420> {
    const NEEDS_TOP: bool = true;
    const NEEDS_TOPTOP: bool = false;

    fn init_row(&mut self, _: &mut [&mut ModularChannel], _: usize, _: usize) {}

    #[inline(always)]
    fn decode_one<S: SymbolSource>(
        &mut self,
        prediction_data: PredictionData,
        _: (usize, usize),
        _: usize,
        src: &mut S,
        histograms: &Histograms,
    ) -> i32 {
        let prop9 = prediction_data
            .left
            .wrapping_add(prediction_data.top)
            .wrapping_sub(prediction_data.topleft);

        let index =
            (prop9 as i64 - LUT_MIN_SPLITVAL as i64).clamp(0, LUT_TABLE_SIZE as i64 - 1) as usize;
        let cluster = self.lut[index];

        let pred = clamped_gradient(
            prediction_data.left as i64,
            prediction_data.top as i64,
            prediction_data.topleft as i64,
        );

        let dec = if C420 {
            src.read_signed_420(histograms, cluster as usize)
        } else {
            src.read_signed(histograms, cluster as usize)
        };
        dec.wrapping_add(pred as i32)
    }
}

pub struct SingleGradientOnly {
    clustered_ctx: usize,
    single_value: Option<i32>,
}

impl SingleGradientOnly {
    #[cfg(test)]
    pub(crate) fn for_test(clustered_ctx: usize) -> Self {
        Self {
            clustered_ctx,
            single_value: None,
        }
    }

    pub(super) fn clustered_ctx(&self) -> usize {
        self.clustered_ctx
    }

    pub(super) fn single_value(&self) -> Option<i32> {
        self.single_value
    }
}

impl ModularChannelDecoder for SingleGradientOnly {
    const NEEDS_TOP: bool = true;
    const NEEDS_TOPTOP: bool = false;
    const USE_CURSOR: bool = true;

    fn init_row(&mut self, _: &mut [&mut ModularChannel], _: usize, _: usize) {}

    #[inline(always)]
    fn decode_one<S: SymbolSource>(
        &mut self,
        prediction_data: PredictionData,
        _: (usize, usize),
        _: usize,
        src: &mut S,
        histograms: &Histograms,
    ) -> i32 {
        // Direct gradient path: Predictor::Gradient.predict_one reduces to
        // clamped_gradient for this tree, and make_pixel(dec, 1, pred) equals
        // dec.wrapping_add(pred as i32). Inlining drops the enum dispatch and
        // the multiply in this hot single-predictor decode loop; output is
        // bit-identical.
        let pred = clamped_gradient(
            prediction_data.left as i64,
            prediction_data.top as i64,
            prediction_data.topleft as i64,
        );
        let dec = if let Some(sv) = self.single_value {
            sv
        } else {
            src.read_signed(histograms, self.clustered_ctx)
        };
        dec.wrapping_add(pred as i32)
    }
}

pub struct NoTree {
    clustered_ctx: usize,
    /// Single-symbol cluster: the whole channel is this constant (see
    /// `single_value_for_fill`).
    single_value: Option<i32>,
}

impl NoTree {
    /// When the tree is a single zero-predictor leaf on a single-symbol
    /// cluster, every pixel of the channel is this value and no bits are
    /// read at all; the caller fills the channel instead of decoding it.
    pub fn single_value_for_fill(&self) -> Option<i32> {
        self.single_value
    }
}

impl ModularChannelDecoder for NoTree {
    const NEEDS_TOP: bool = false;
    const NEEDS_TOPTOP: bool = false;
    const USE_CURSOR: bool = true;

    fn init_row(&mut self, _: &mut [&mut ModularChannel], _: usize, _: usize) {}

    #[inline(always)]
    fn decode_one<S: SymbolSource>(
        &mut self,
        _: PredictionData,
        _: (usize, usize),
        _: usize,
        src: &mut S,
        histograms: &Histograms,
    ) -> i32 {
        let dec = if let Some(sv) = self.single_value {
            sv
        } else {
            src.read_signed(histograms, self.clustered_ctx)
        };
        make_pixel(dec, 1, 0)
    }
}

/// Metadata for running a tree compiled into `scratch.bitset`
/// (`<= MAX_MASK_PROPERTIES` properties, `<= 256` leaves). The pruned nodes
/// remain in `scratch.pruned_tree`.
pub(super) struct BitsetPlan {
    pub(super) uses_wp: bool,
    pub(super) config_420: bool,
    pub(super) single_symbol: Option<u32>,
    pub(super) used_mask: u32,
    pub(super) num_ref_props: usize,
    pub(super) channel: usize,
    pub(super) stream: usize,
}

pub enum TreeSpecialCase {
    NoTree(NoTree),
    Bitset(BitsetPlan),
    NoWp(NoWpTree<false>),
    NoWp420(NoWpTree<true>),
    WpOnlyConfig420(WpOnlyLookupConfig420),
    WpOnly(WpOnlyLookup<false>),
    GradientLookupConfig420(GradientLookupConfig420),
    GradientLookup(GradientLookup<false>),
    SingleGradientOnly(SingleGradientOnly),
    General(GeneralTree<false>),
    General420(GeneralTree<true>),
}

pub fn specialize_tree(
    tree: &Tree,
    channel: usize,
    stream: usize,
    xsize: usize,
    header: &GroupHeader,
    scratch: &mut ModularScratch,
) -> Result<TreeSpecialCase> {
    scratch.pruned_tree.clear();
    scratch.bfs_queue.clear();
    if scratch.pruned_tree.capacity() < tree.nodes.len() {
        scratch
            .pruned_tree
            .try_reserve(tree.nodes.len() - scratch.pruned_tree.len())
            .map_err(|e| at!(crate::error::Error::from(e)))?;
    }
    if scratch.bfs_queue.capacity() < tree.nodes.len() {
        scratch
            .bfs_queue
            .try_reserve(tree.nodes.len() - scratch.bfs_queue.len())
            .map_err(|e| at!(crate::error::Error::from(e)))?;
    }
    scratch.bfs_queue.push_front(0);

    let mut uses_wp = false;
    let mut uses_non_wp = false;
    // If, after pruning, every leaf decodes the same single symbol that reads
    // no bits, the entropy read can be skipped for the whole channel (jxl-rs
    // #787; the LZ77 / extra-bits exclusions of #817 live in
    // `Histograms::single_symbol_value`).
    let mut is_single_symbol = true;
    let mut single_symbol: Option<u32> = None;

    // Obtain a pruned tree without nodes that are not relevant in the current channel and stream.
    // Proceed in BFS order, so that we know that the children of a node will be adjacent.
    // Also re-maps context IDs to cluster IDs.
    while let Some(v) = scratch.bfs_queue.pop_front() {
        let mut node = tree.nodes[v as usize];
        match node {
            TreeNode::Split {
                property,
                val,
                left,
                right,
            } if property < 2 => {
                // If the node splits on static properties, re-enqueue its correct child immediately.
                let vv = if property == 0 { channel } else { stream };
                scratch
                    .bfs_queue
                    .push_front(if vv as i32 > val { left } else { right });
                continue;
            }
            TreeNode::Split {
                property,
                val,
                left,
                right,
            } => {
                // WeightedPredictor property.
                uses_wp |= property == 15;
                uses_non_wp |= property != 15;
                let base = (scratch.bfs_queue.len() + scratch.pruned_tree.len() + 1) as u32;
                scratch.pruned_tree.push(TreeNode::Split {
                    property,
                    val,
                    left: base,
                    right: base + 1,
                });
                scratch.bfs_queue.push_back(left);
                scratch.bfs_queue.push_back(right);
            }
            TreeNode::Leaf { predictor, .. } => {
                uses_wp |= predictor == Predictor::Weighted;
                uses_non_wp |= predictor != Predictor::Weighted;
                let TreeNode::Leaf { id, .. } = &mut node else {
                    unreachable!()
                };
                *id = tree.histograms.map_context_to_cluster(*id as usize) as u32;
                // Single-symbol tracking: every reachable leaf must sit on a
                // single-symbol cluster, all with the same symbol.
                if is_single_symbol {
                    match tree.histograms.single_symbol_value(*id as usize) {
                        Some(sym) if single_symbol.is_none_or(|s| s == sym) => {
                            single_symbol = Some(sym);
                        }
                        _ => is_single_symbol = false,
                    }
                }
                scratch.pruned_tree.push(node);
            }
        }
    }
    if !is_single_symbol {
        single_symbol = None;
    }
    // Whether the specialised config-420 entropy reader may be used for the
    // remaining tree shapes (its preconditions: no LZ77, all configs 420).
    let config_420 = tree.histograms.can_use_config_420_fast_path();

    if let [
        TreeNode::Leaf {
            predictor: Predictor::Zero,
            multiplier: 1,
            offset: 0,
            id,
        },
    ] = &*scratch.pruned_tree
    {
        return Ok(TreeSpecialCase::NoTree(NoTree {
            clustered_ctx: *id as usize,
            single_value: single_symbol.map(unpack_signed),
        }));
    }

    if let [
        TreeNode::Leaf {
            predictor: Predictor::Gradient,
            multiplier: 1,
            offset: 0,
            id,
        },
    ] = &*scratch.pruned_tree
    {
        return Ok(TreeSpecialCase::SingleGradientOnly(SingleGradientOnly {
            clustered_ctx: *id as usize,
            single_value: single_symbol.map(unpack_signed),
        }));
    }

    if !uses_non_wp {
        // Try the specialized 420 config version (fast path for effort 3 encoded images)
        let pruned_copy = scratch.pruned_tree.clone();
        if let Some(wp) =
            WpOnlyLookupConfig420::new(&pruned_copy, &tree.histograms, header, xsize, scratch)
        {
            return Ok(TreeSpecialCase::WpOnlyConfig420(wp));
        }
        if let Some(wp) =
            WpOnlyLookup::<false>::new(&pruned_copy, &tree.histograms, header, xsize, scratch)
        {
            return Ok(TreeSpecialCase::WpOnly(wp));
        }
    }

    // Non-WP trees (includes effort 2 encoding and some groups in effort > 3)
    if !uses_wp {
        // Try config 420 specialized gradient LUT version (fast path for effort 2 encoded images)
        if let Some(gl) = make_gradient_lut::<true>(&scratch.pruned_tree, &tree.histograms) {
            return Ok(TreeSpecialCase::GradientLookupConfig420(gl));
        }
        // Same tree shape with other uint configs (e.g. per-cluster
        // optimised configs from jxl-encoder `--faster-decoding`).
        #[cfg(test)]
        let enabled = !tests::DISABLE_GRADIENT_LOOKUP.load(core::sync::atomic::Ordering::Relaxed);
        #[cfg(not(test))]
        let enabled = true;
        if enabled
            && let Some(gl) = make_gradient_lut::<false>(&scratch.pruned_tree, &tree.histograms)
        {
            #[cfg(test)]
            tests::GRADIENT_LOOKUP_USES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            return Ok(TreeSpecialCase::GradientLookup(gl));
        }
    }

    // Try fast BitsetTree (<= MAX_MASK_PROPERTIES distinct properties, <= 256
    // leaves, all split values in [-1024, 1023)) using reusable scratch storage.
    let num_leaves = scratch.pruned_tree.len().div_ceil(2);
    if scratch.pruned_tree.len() >= 3 && num_leaves <= 256 {
        const MAX_P: usize = crate::frame::modular::tree::MAX_MASK_PROPERTIES;
        let mut distinct = [0u8; MAX_P];
        let mut num_distinct = 0usize;
        let mut ok = true;
        for node in &scratch.pruned_tree {
            if let TreeNode::Split { property, val, .. } = *node {
                if !(crate::frame::modular::tree::MIN_MASK_PROPERTY
                    ..crate::frame::modular::tree::MAX_MASK_PROPERTY)
                    .contains(&val)
                {
                    ok = false;
                    break;
                }
                if !distinct[..num_distinct].contains(&property) {
                    if num_distinct == MAX_P {
                        ok = false;
                        break;
                    }
                    distinct[num_distinct] = property;
                    num_distinct += 1;
                }
            }
        }
        if ok && num_distinct >= 1 {
            let used_mask = Tree::compute_used_property_mask(&scratch.pruned_tree);
            let num_ref_props = tree
                .max_property_count()
                .saturating_sub(NUM_NONREF_PROPERTIES)
                .next_multiple_of(PROPERTIES_PER_PREVCHAN);
            return Ok(TreeSpecialCase::Bitset(BitsetPlan {
                uses_wp,
                config_420,
                single_symbol,
                used_mask,
                num_ref_props,
                channel,
                stream,
            }));
        }
    }

    let pruned_tree = core::mem::take(&mut scratch.pruned_tree);
    if !uses_wp {
        return Ok(if config_420 {
            TreeSpecialCase::NoWp420(NoWpTree::new(
                pruned_tree,
                tree,
                channel,
                stream,
                xsize,
                single_symbol,
            )?)
        } else {
            TreeSpecialCase::NoWp(NoWpTree::new(
                pruned_tree,
                tree,
                channel,
                stream,
                xsize,
                single_symbol,
            )?)
        });
    }

    Ok(if config_420 {
        TreeSpecialCase::General420(GeneralTree::new(
            pruned_tree,
            tree,
            header,
            channel,
            stream,
            xsize,
            single_symbol,
        )?)
    } else {
        TreeSpecialCase::General(GeneralTree::new(
            pruned_tree,
            tree,
            header,
            channel,
            stream,
            xsize,
            single_symbol,
        )?)
    })
}

pub(super) fn fallback_general_tree(
    pruned_tree: Vec<TreeNode>,
    tree: &Tree,
    header: &GroupHeader,
    plan: &BitsetPlan,
    xsize: usize,
) -> Result<TreeSpecialCase> {
    let single_symbol = plan.single_symbol;
    if !plan.uses_wp {
        Ok(if plan.config_420 {
            TreeSpecialCase::NoWp420(NoWpTree::new(
                pruned_tree,
                tree,
                plan.channel,
                plan.stream,
                xsize,
                single_symbol,
            )?)
        } else {
            TreeSpecialCase::NoWp(NoWpTree::new(
                pruned_tree,
                tree,
                plan.channel,
                plan.stream,
                xsize,
                single_symbol,
            )?)
        })
    } else {
        Ok(if plan.config_420 {
            TreeSpecialCase::General420(GeneralTree::new(
                pruned_tree,
                tree,
                header,
                plan.channel,
                plan.stream,
                xsize,
                single_symbol,
            )?)
        } else {
            TreeSpecialCase::General(GeneralTree::new(
                pruned_tree,
                tree,
                header,
                plan.channel,
                plan.stream,
                xsize,
                single_symbol,
            )?)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// Test-only switch that sends gradient-only trees with non-4/2/0 uint
    /// configs through the generic tree path instead of `GradientLookup`.
    pub(super) static DISABLE_GRADIENT_LOOKUP: AtomicBool = AtomicBool::new(false);
    /// Channels decoded through `GradientLookup<false>`.
    pub(super) static GRADIENT_LOOKUP_USES: AtomicUsize = AtomicUsize::new(0);

    /// jxl-encoder `--faster-decoding 4` VarDCT (320x256 CLIC crop) codes
    /// its DC with libjxl's fixed gradient tree and per-cluster uint
    /// configs. `GradientLookup<false>` must decode it exactly as the generic
    /// tree path does.
    #[test]
    fn gradient_lookup_matches_generic_tree_path() {
        let data =
            include_bytes!("../../../../tests/testdata/lossy-fast/gradient_fixed_dc_fd4.jxl");
        let options = || crate::api::JxlDecoderOptions {
            parallel: false,
            ..Default::default()
        };
        let before = GRADIENT_LOOKUP_USES.load(Ordering::Relaxed);
        let fast = crate::api::decode_with(data, options()).expect("decode");
        assert!(
            GRADIENT_LOOKUP_USES.load(Ordering::Relaxed) > before,
            "fixture did not take GradientLookup<false>"
        );
        DISABLE_GRADIENT_LOOKUP.store(true, Ordering::Relaxed);
        let generic = crate::api::decode_with(data, options());
        DISABLE_GRADIENT_LOOKUP.store(false, Ordering::Relaxed);
        let generic = generic.expect("decode");
        assert_eq!((fast.width, fast.height), (320, 256));
        assert!(fast.data == generic.data, "GradientLookup output differs");
    }
}
