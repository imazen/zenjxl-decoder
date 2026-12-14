// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::sync::PoisonError;

use crate::api::JxlOutputBuffer;
use crate::bit_reader::BitReader;
use crate::error::{Error, Result};
use crate::frame::decode::upsample_lf_group;
use crate::frame::{Frame, RenderUnit};
use crate::headers::frame_header::Encoding;
use crate::image::Rect;
#[cfg(test)]
use crate::render::LowMemoryRenderPipeline;
use crate::render::RenderPipeline;
use crate::render::buffer_splitter::BufferSplitter;

#[cfg(test)]
use super::inline::inline_render_tests;
use super::inline::{FailOnUnwind, InlineRender, inline_render_disabled};
use super::pipeline;

impl Frame {
    /// Parallel decode + render path for both VarDCT and Modular frames.
    ///
    /// Processes ALL groups through a four-phase pipeline (no batching),
    /// reducing rayon barriers from ~5×(num_groups/num_threads) to 5 total
    /// and enabling better work-stealing across all groups.
    ///
    /// The four phases:
    /// 1. Sequential: compute render decisions and allocate pixel buffers
    /// 2. Parallel: entropy decode + dequant + IDCT (VarDCT) / read_stream (Modular)
    /// 3. Store, render, recycle:
    ///    - 3a. Sequential: store decoded buffers + extract borders + compute renderable work items
    ///    - 3b. Parallel: render all work items through the pipeline (EPF, color, save)
    ///    - 3c. Sequential: recycle buffers + update flush state
    ///
    /// Requirements:
    /// - More than 1 group
    ///
    /// Returns `true` if any work items were rendered to present output
    /// buffers during this call.
    pub(super) fn decode_groups_parallel(
        &mut self,
        groups: Vec<(usize, Vec<(usize, BitReader)>)>,
        buffer_splitter: &mut BufferSplitter,
        do_flush: bool,
        parallel_streaming: bool,
        stop: &dyn enough::Stop,
        report: Option<&dyn how_far::Report>,
    ) -> Result<bool> {
        #[cfg(feature = "jpeg")]
        use crate::frame::group::JpegCoeffSink;
        use crate::frame::group::{VarDctBuffers, decode_vardct_group};
        use crate::frame::modular::ModularStreamId;
        use crate::image::{Image, OwnedRawImage};
        use crate::render::buffer_splitter;
        use crate::render::low_memory_pipeline::render_group;

        use crate::util::Xorshift128Plus;
        use rayon::prelude::*;

        // Helper macros to get &mut / & LowMemoryRenderPipeline from the pipeline field.
        // In non-test builds the field is Box<LMP>; in test builds it's Box<dyn Any>.
        macro_rules! lmp_mut {
            () => {{
                #[cfg(not(test))]
                {
                    self.render_pipeline.as_mut().unwrap()
                }
                #[cfg(test)]
                {
                    self.render_pipeline
                        .as_mut()
                        .unwrap()
                        .downcast_mut::<LowMemoryRenderPipeline>()
                        .unwrap()
                }
            }};
        }
        macro_rules! lmp_ref {
            () => {{
                #[cfg(not(test))]
                {
                    self.render_pipeline.as_ref().unwrap()
                }
                #[cfg(test)]
                {
                    self.render_pipeline
                        .as_ref()
                        .unwrap()
                        .downcast_ref::<LowMemoryRenderPipeline>()
                        .unwrap()
                }
            }};
        }

        let phase_timing = std::env::var("JXL_PHASE_TIMING").is_ok();
        if std::env::var_os("JXL_BORDER").is_some() {
            eprintln!(
                "BORDER needs={} noise={}",
                lmp_ref!().needs_border_rendering(),
                self.header.has_noise()
            );
        }

        // The parallel path writes to output through `get_full_buffers`, which
        // bypasses the BufferSplitter's changed-region tracking; report writes
        // explicitly instead (pixels_dirty / flush_pixels return value).
        let has_output = buffer_splitter
            .get_full_buffers()
            .iter()
            .any(|b| b.is_some());
        let mut any_rendered = false;

        let last_pass_in_file = self.header.passes.num_passes as usize - 1;
        let is_vardct = self.header.encoding == Encoding::VarDCT;

        struct GroupWork<'a> {
            group: usize,
            passes: Vec<(usize, BitReader<'a>)>,
            complete: bool,
            do_render: bool,
            pixels: Option<[Image<f32>; 3]>,
            /// Owned per-group HF coefficient buffers (multi-pass only).
            hf_coeffs: Option<[Vec<i32>; 3]>,
            /// This group's JPEG-reconstruction coefficients, copied into
            /// the frame's arrays after the parallel phase.
            #[cfg(feature = "jpeg")]
            jpeg_coeffs: Option<[Vec<i16>; 3]>,
            /// Rendered to the output by its decode task (see
            /// `self_contained_work_items`); nothing to store or render after.
            rendered: bool,
        }

        struct GroupRenderInfo {
            group: usize,
            do_render: bool,
            has_items: bool,
        }

        // Take ownership of per-group HF coefficient buffers before Phase 1.
        // Each group owns its own Vec<i32> — no shared mutable state.
        let mut hf_coefficients = self.hf_coefficients.take();

        // Phase 1: Sequential — compute render decisions (NO pixel allocation).
        // Pixel buffers are allocated on-demand in Phase 2 (parallel) to avoid
        // the sequential allocation bottleneck that caused the 0.59x regression.
        let phase1_start = crate::util::clock::Instant::now();
        #[cfg(feature = "jpeg")]
        let jpeg_enabled = self.jpeg_coeffs.is_some();
        let mut work: Vec<GroupWork> = Vec::with_capacity(groups.len());
        let mut num_needs_pixels = 0usize;
        for (group, passes) in groups {
            let was_complete =
                self.last_rendered_pass[group].is_some_and(|p| p >= last_pass_in_file);
            if let Some((p, _)) = passes.last() {
                self.last_rendered_pass[group] = Some(*p);
            }
            let pass_to_render = self.last_rendered_pass[group];
            let complete = pass_to_render.is_some_and(|p| p >= last_pass_in_file);
            if complete && !was_complete {
                self.incomplete_groups = self.incomplete_groups.checked_sub(1).unwrap();
            }
            let do_render = if complete {
                true
            } else if do_flush {
                self.allow_rendering_before_last_pass()
            } else {
                false
            };

            if is_vardct && do_render && has_output {
                num_needs_pixels += 1;
            }

            // Take this group's owned coefficient buffers (multi-pass only).
            let hf_coeffs = hf_coefficients.as_mut().map(|[a, b, c]| {
                [
                    std::mem::take(&mut a[group]),
                    std::mem::take(&mut b[group]),
                    std::mem::take(&mut c[group]),
                ]
            });

            work.push(GroupWork {
                group,
                passes,
                complete,
                do_render,
                pixels: None, // Deferred to Phase 2
                hf_coeffs,
                #[cfg(feature = "jpeg")]
                jpeg_coeffs: None,
                rendered: false,
            });
        }

        let num_groups = work.len();
        let phase1_dur = phase1_start.elapsed();

        // Pre-seed a shared pixel buffer pool from the scratch pool.
        // Allocate min(num_threads, groups_needing_pixels) triples — recycled
        // buffers from previous calls are free (no page faults). Remaining
        // groups allocate fresh in Phase 2, but in PARALLEL across threads
        // instead of sequentially here.
        let num_threads = rayon::current_num_threads();
        let pool_size = num_threads.min(num_needs_pixels);
        let mut pixel_pool_vec: Vec<[Image<f32>; 3]> = Vec::with_capacity(pool_size);
        for _ in 0..pool_size {
            pixel_pool_vec.push([
                pipeline!(self, p, p.get_buffer(0))?,
                pipeline!(self, p, p.get_buffer(1))?,
                pipeline!(self, p, p.get_buffer(2))?,
            ]);
        }
        let pixel_pool = std::sync::Mutex::new(pixel_pool_vec);
        // Buffer sizes for fresh allocation in Phase 2.
        let pixel_sizes: [(usize, usize); 3] = if is_vardct && num_needs_pixels > pool_size {
            [
                lmp_ref!().pixel_buffer_size(0),
                lmp_ref!().pixel_buffer_size(1),
                lmp_ref!().pixel_buffer_size(2),
            ]
        } else {
            [(0, 0); 3] // unused — all groups served from pool
        };

        // Adaptive batching: for large group counts, process in mini-batches
        // running the full Phase 2→3a→3b→3c pipeline per batch. This allows
        // pixel buffer recycling between batches but each batch incurs a
        // barrier cycle. Each barrier costs ~1ms+ from thread synchronization,
        // so we avoid batching unless group count is very high (8K+ images).
        // At 4T/384 groups, 6 batches caused 40% overhead vs unbatched.
        // In large Modular frames without noise or border-dependent stages,
        // group buffers return to the recycle pool between batches. The pool
        // bounds group buffer allocations by batch size (upstream #812).
        // Batches cost ~2.5% of
        // frame time on a 48-group frame at 4 threads (M4 Pro, load
        // imbalance at the batch boundary), so smaller frames stay unbatched.
        // One-shot Modular inline parallel path: when every HF group can be
        // decoded, transformed (per-group RCT / Zero-predictor Palette), and
        // rendered independently into its disjoint output fragment, run a
        // single unbatched largest-section-first parallel loop with per-worker
        // scratch and channel-buffer reuse. This avoids multi-batch barriers,
        // DRAM-cold P3b passes, global pool mutexes, and per-group zero-fills.
        if !is_vardct
            && (num_groups == self.header.num_groups() || parallel_streaming)
            && !self.was_flushed_once
            && has_output
            && !self.header.has_noise()
            && self.header.passes.num_passes == 1
            && !lmp_ref!().needs_border_rendering()
            && work
                .iter()
                .all(|gw| gw.do_render && gw.complete && gw.passes.len() == 1)
            && !inline_render_disabled()
            && let Some(plan) = self
                .lf_global
                .as_ref()
                .unwrap()
                .modular_global
                .inline_hf_plan(self.header.passes.num_passes as usize)
        {
            let phase2_start = crate::util::clock::Instant::now();
            let ran_inline = {
                let lmp = lmp_ref!();
                if let Some((items, false)) = lmp.one_shot_work_items()? {
                    let (layouts, fragments) =
                        split_output_for_items(lmp, buffer_splitter.get_full_buffers(), &items);
                    if let Some((fragments, col_offsets)) = fragments {
                        let inline = InlineRender::new(
                            items,
                            layouts,
                            fragments,
                            col_offsets,
                            self.header.size_groups(),
                            crate::render::low_memory_pipeline::ContextPool::new(
                                lmp.context_factory(),
                            ),
                            false,
                        );
                        let view = lmp.read_view();
                        let lf_global = self.lf_global.as_ref().unwrap();
                        let header = &self.header;
                        let tracker = &self.decoder_state.memory_tracker;

                        let mut order: Vec<&mut GroupWork> = work.iter_mut().collect();
                        order.sort_by_cached_key(|gw| {
                            std::cmp::Reverse(
                                gw.passes
                                    .iter()
                                    .map(|(_, br)| br.total_bits_available())
                                    .sum::<usize>(),
                            )
                        });
                        let workers = num_threads.min(order.len());
                        let queue = std::sync::Mutex::new(order.into_iter());
                        let run_worker = |_| -> Result<()> {
                            let mut mod_worker =
                                crate::frame::modular::InlineModularWorker::default();
                            loop {
                                crate::error::check_stop(stop)?;
                                let next =
                                    queue.lock().unwrap_or_else(PoisonError::into_inner).next();
                                let Some(gw) = next else {
                                    return Ok(());
                                };
                                let res = (|| -> Result<()> {
                                    let channels = lf_global.modular_global.decode_group_inline(
                                        &plan,
                                        gw.group,
                                        header,
                                        &lf_global.tree,
                                        &mut gw.passes[0].1,
                                        tracker,
                                        &mut mod_worker,
                                    )?;
                                    inline.render_modular(
                                        &view,
                                        gw.group,
                                        channels,
                                        &mut mod_worker,
                                    )?;
                                    gw.rendered = true;
                                    if let Some(r) = report {
                                        r.advance(gw.passes.len() as u64);
                                    }
                                    #[cfg(test)]
                                    inline_render_tests::USES
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    Ok(())
                                })();
                                if let Err(e) = res {
                                    queue
                                        .lock()
                                        .unwrap_or_else(PoisonError::into_inner)
                                        .by_ref()
                                        .for_each(drop);
                                    return Err(e);
                                }
                            }
                        };
                        if workers <= 1 || rayon::current_num_threads() <= 1 {
                            run_worker(0)?;
                        } else {
                            (0..workers).into_par_iter().try_for_each(run_worker)?;
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            };
            if ran_inline {
                let phase2_dur = phase2_start.elapsed();
                for gw in &work {
                    lmp_mut!().mark_rendered_with_data(gw.group, gw.complete);
                    self.groups_to_flush.remove(&gw.group);
                    for c in 0..3 {
                        self.changed_since_last_flush
                            .insert((gw.group, RenderUnit::Modular(c)));
                    }
                }
                if self.incomplete_groups == 0 {
                    self.lf_global
                        .as_mut()
                        .unwrap()
                        .modular_global
                        .clear_ready_buffers();
                }
                if phase_timing {
                    let total = phase1_dur + phase2_dur;
                    eprintln!(
                        "[JXL_PHASE_TIMING] {num_groups} groups (inline-modular) | \
                         P1: {:.2}ms | P2+render: {:.2}ms | sum: {:.2}ms",
                        phase1_dur.as_secs_f64() * 1000.0,
                        phase2_dur.as_secs_f64() * 1000.0,
                        total.as_secs_f64() * 1000.0,
                    );
                }
                return Ok(has_output);
            }
        }

        let can_recycle_modular =
            !is_vardct && !self.header.has_noise() && !lmp_ref!().needs_border_rendering();
        let recycle_boundary = num_threads * 16;
        // Smaller batches bound the working set of 256-pixel groups with
        // prefix-coded global trees; local ANS trees benefit from larger batches.
        let use_smaller_batches = can_recycle_modular
            && num_groups >= recycle_boundary
            && self.header.group_dim() == 256
            && self
                .lf_global
                .as_ref()
                .unwrap()
                .tree
                .as_ref()
                .is_some_and(crate::frame::modular::GlobalTree::uses_prefix_codes);
        let recycle_modular =
            can_recycle_modular && (num_groups > recycle_boundary || use_smaller_batches);
        let decode_batch_size = if recycle_modular {
            let groups_per_worker = if use_smaller_batches { 4 } else { 8 };
            (num_threads * groups_per_worker).max(1)
        } else if num_needs_pixels > num_threads * 256 {
            num_threads * 64
        } else {
            num_groups // fully unbatched
        };
        if recycle_modular {
            // Room for every channel buffer of one batch.
            let capacity = decode_batch_size * 8;
            lmp_mut!().set_recycled_inputs_capacity(capacity);
            let lf_global = self.lf_global.as_ref().unwrap();
            lf_global.modular_global.set_recycle_capacity(capacity);
        }
        let is_batched = decode_batch_size < num_groups;

        // VarDCT scratch buffer pool — persists across all batches.
        let mut vb_pool: Vec<VarDctBuffers> = Vec::new();
        if let Some(buf) = self.vardct_buffers.take() {
            vb_pool.push(buf);
        }
        let buffer_pool = std::sync::Mutex::new(vb_pool);

        let mut setup_dur = std::time::Duration::ZERO;
        let mut phase2_dur = std::time::Duration::ZERO;
        let mut collect_dur = std::time::Duration::ZERO;
        let mut phase3a_store_dur = std::time::Duration::ZERO;
        let mut phase3a_prepare_dur = std::time::Duration::ZERO;
        let mut phase3b_dur = std::time::Duration::ZERO;
        let mut phase3c_dur = std::time::Duration::ZERO;

        for batch_start in (0..num_groups).step_by(decode_batch_size) {
            let batch_end = (batch_start + decode_batch_size).min(num_groups);

            // Re-seed pixel pool from scratch between batches.
            let setup_start = crate::util::clock::Instant::now();
            if batch_start > 0 {
                let batch_needs = work[batch_start..batch_end]
                    .iter()
                    .filter(|gw| is_vardct && gw.do_render && has_output)
                    .count();
                let reseed = num_threads.min(batch_needs);
                let mut pool = pixel_pool.lock().unwrap_or_else(PoisonError::into_inner);
                for _ in 0..reseed {
                    match (|| -> Result<[Image<f32>; 3]> {
                        Ok([
                            pipeline!(self, p, p.get_buffer(0))?,
                            pipeline!(self, p, p.get_buffer(1))?,
                            pipeline!(self, p, p.get_buffer(2))?,
                        ])
                    })() {
                        Ok(triple) => pool.push(triple),
                        Err(_) => break,
                    }
                }
            }

            setup_dur += setup_start.elapsed();

            // Phase 2: Parallel decode this batch.
            let phase2_start = crate::util::clock::Instant::now();
            {
                let lf_global = self.lf_global.as_ref().unwrap();
                let header = &self.header;
                let hf_global = self.hf_global.as_ref();
                let hf_meta = self.hf_meta.as_ref();
                let lf_image = &self.lf_image;
                let quant_lf = &self.quant_lf;
                let quant_biases = &self
                    .decoder_state
                    .file_header
                    .transform_data
                    .opsin_inverse_matrix
                    .quant_biases;
                let tracker = &self.decoder_state.memory_tracker;
                let codestream_level = self.decoder_state.limits.max_codestream_level;

                // Frames whose groups render from their own pixels alone are
                // rendered by each group's decode task, while the pixels are
                // still in cache, into that group's disjoint output fragment:
                // no store, border extraction or separate render pass, and
                // the pixel buffers go straight back to the pool.
                let lmp = lmp_ref!();
                let one_shot_items = if is_vardct
                    && !is_batched
                    && num_groups == self.header.num_groups()
                    && !self.was_flushed_once
                    && has_output
                    && !self.header.has_noise()
                    && self.header.passes.num_passes == 1
                    && work
                        .iter()
                        .all(|gw| gw.do_render && gw.complete && !gw.passes.is_empty())
                    && !inline_render_disabled()
                {
                    lmp.one_shot_work_items()?
                } else {
                    None
                };
                let inline = match one_shot_items {
                    Some((items, needs_neighbours)) => {
                        let (layouts, fragments) =
                            split_output_for_items(lmp, buffer_splitter.get_full_buffers(), &items);
                        fragments.map(|(fragments, col_offsets)| {
                            InlineRender::new(
                                items,
                                layouts,
                                fragments,
                                col_offsets,
                                self.header.size_groups(),
                                crate::render::low_memory_pipeline::ContextPool::new(
                                    lmp.context_factory(),
                                ),
                                needs_neighbours,
                            )
                        })
                    }
                    None => None,
                };
                let view = lmp.read_view();

                let decode_group = |gw: &mut GroupWork| -> Result<()> {
                    crate::error::check_stop(stop)?;
                    // Allocate pixel buffers on-demand from the shared pool.
                    // This runs in PARALLEL instead of the old sequential Phase 1
                    // allocation, distributing page fault cost across threads.
                    if is_vardct && gw.do_render && has_output {
                        // Pop under the lock, allocate outside it: a `match`
                        // on `pool.lock().pop()` would keep the guard alive
                        // for the whole match, serialising the (large,
                        // page-faulting) allocations of every thread.
                        let pooled = pixel_pool
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .pop();
                        gw.pixels = Some(match pooled {
                            Some(bufs) => bufs,
                            None => [
                                Image::<f32>::new_uninit(pixel_sizes[0])?,
                                Image::<f32>::new_uninit(pixel_sizes[1])?,
                                Image::<f32>::new_uninit(pixel_sizes[2])?,
                            ],
                        });
                    }
                    #[cfg(feature = "jpeg")]
                    if jpeg_enabled && is_vardct && !gw.passes.is_empty() {
                        let r = header.block_group_rect(gw.group);
                        let n = r.size.0 * r.size.1 * crate::BLOCK_SIZE;
                        gw.jpeg_coeffs = Some([vec![0; n], vec![0; n], vec![0; n]]);
                    }
                    if is_vardct && !gw.passes.is_empty() {
                        let hf_global = hf_global.unwrap();
                        let hf_meta = hf_meta.unwrap();
                        let pooled = buffer_pool
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .pop();
                        let mut buffers = match pooled {
                            Some(b) => b,
                            None => VarDctBuffers::new()?,
                        };

                        if !(gw.pixels.is_none() && gw.do_render && has_output) {
                            // Each parallel task uses a distinct gw.group —
                            // each group owns its own Vec<i32>, no shared state.
                            let hf_coeffs = gw.hf_coeffs.as_mut().map(|[a, b, c]| {
                                [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice()]
                            });
                            decode_vardct_group(
                                gw.group,
                                &mut gw.passes,
                                header,
                                lf_global,
                                hf_global,
                                hf_meta,
                                lf_image,
                                quant_lf,
                                quant_biases,
                                hf_coeffs,
                                &mut gw.pixels,
                                &mut buffers,
                                tracker,
                                codestream_level,
                                #[cfg(feature = "jpeg")]
                                gw.jpeg_coeffs.as_mut().map(|[a, b, c]| {
                                    let rect = header.block_group_rect(gw.group);
                                    JpegCoeffSink {
                                        coeffs: [
                                            a.as_mut_slice(),
                                            b.as_mut_slice(),
                                            c.as_mut_slice(),
                                        ],
                                        stride_blocks: rect.size.0,
                                        origin_blocks: rect.origin,
                                    }
                                }),
                            )?;
                        }
                        buffer_pool
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .push(buffers);
                    }

                    for (pass, br) in gw.passes.iter_mut() {
                        lf_global.modular_global.read_stream(
                            ModularStreamId::ModularHF {
                                group: gw.group,
                                pass: *pass,
                            },
                            header,
                            &lf_global.tree,
                            br,
                            tracker,
                        )?;
                    }
                    if let Some(inline) = inline.as_ref()
                        && let Some(pixels) = gw.pixels.take()
                    {
                        let mut input = view.input_buffer_with_data(pixels.map(|p| p.into_raw()));
                        if inline.needs_neighbours {
                            inline.publish(gw.group, input);
                        } else {
                            inline.render(&view, gw.group, &input)?;
                            if let [Some(a), Some(b), Some(c)] = input.take_colour_data() {
                                pixel_pool
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner)
                                    .push([
                                        Image::from_raw(a),
                                        Image::from_raw(b),
                                        Image::from_raw(c),
                                    ]);
                            }
                        }
                        gw.rendered = true;
                        #[cfg(test)]
                        inline_render_tests::USES
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    if let Some(r) = report
                        && !gw.passes.is_empty()
                    {
                        r.advance(gw.passes.len() as u64);
                    }
                    Ok(())
                };
                // Largest sections first, from a shared queue: a group's
                // decode time follows its section size, and taking the
                // largest remaining one keeps a big group from starting last
                // while the other threads idle. Rayon's split of a slice into
                // ranges would hand the largest groups to one thread.
                let mut order: Vec<&mut GroupWork> =
                    work[batch_start..batch_end].iter_mut().collect();
                // Groups that render once their neighbours are decoded go in
                // raster order instead, so that renders become ready while
                // their neighbourhood is still in cache rather than at the end.
                if !inline.as_ref().is_some_and(|i| i.needs_neighbours) {
                    order.sort_by_cached_key(|gw| {
                        std::cmp::Reverse(
                            gw.passes
                                .iter()
                                .map(|(_, br)| br.total_bits_available())
                                .sum::<usize>(),
                        )
                    });
                }
                let workers = num_threads.min(order.len());
                let queue = std::sync::Mutex::new(order.into_iter());
                // Groups whose render reads their neighbours are rendered as
                // soon as the neighbours are decoded, ahead of further decodes.
                let deferred = inline.as_ref().filter(|i| i.needs_neighbours);
                let run_worker = |_| -> Result<()> {
                    // A panicking worker must not leave the others waiting
                    // for renders it would have unlocked.
                    let _guard = deferred.map(|d| FailOnUnwind(&d.failed));
                    loop {
                        if let Some(d) = deferred {
                            if d.failed.load(std::sync::atomic::Ordering::Relaxed) {
                                return Ok(());
                            }
                            if let Some(g) = d.pop_ready() {
                                if let Err(e) = d.render_decoded(&view, g, &pixel_pool) {
                                    d.failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                    queue
                                        .lock()
                                        .unwrap_or_else(PoisonError::into_inner)
                                        .by_ref()
                                        .for_each(drop);
                                    return Err(e);
                                }
                                continue;
                            }
                        }
                        let next = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
                        let Some(gw) = next else {
                            match deferred {
                                // Renders still to be unlocked by groups other
                                // workers are decoding.
                                Some(d) if !d.all_rendered() => {
                                    std::thread::yield_now();
                                    continue;
                                }
                                _ => return Ok(()),
                            }
                        };
                        if let Err(e) = decode_group(gw) {
                            // Leave nothing for the other workers.
                            queue
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .by_ref()
                                .for_each(drop);
                            if let Some(d) = deferred {
                                d.failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                            return Err(e);
                        }
                    }
                };
                if workers <= 1 || rayon::current_num_threads() <= 1 {
                    run_worker(0)?;
                } else {
                    (0..workers).into_par_iter().try_for_each(run_worker)?;
                }
            }
            phase2_dur += phase2_start.elapsed();
            for gw in &work[batch_start..batch_end] {
                if gw.rendered {
                    lmp_mut!().mark_rendered_with_data(gw.group, gw.complete);
                    any_rendered |= has_output;
                }
            }

            // Copy each group's JPEG coefficients into the frame's arrays.
            #[cfg(feature = "jpeg")]
            if let Some(frame_coeffs) = self.jpeg_coeffs.as_mut() {
                let stride = self.header.size_blocks().0;
                for gw in &mut work[batch_start..batch_end] {
                    let Some(local) = gw.jpeg_coeffs.take() else {
                        continue;
                    };
                    let rect = self.header.block_group_rect(gw.group);
                    let row_len = rect.size.0 * crate::BLOCK_SIZE;
                    for (dst_c, src_c) in frame_coeffs.iter_mut().zip(&local) {
                        for (r, src) in src_c.chunks_exact(row_len).enumerate() {
                            let dst =
                                ((rect.origin.1 + r) * stride + rect.origin.0) * crate::BLOCK_SIZE;
                            let n = row_len.min(dst_c.len().saturating_sub(dst));
                            if n > 0 {
                                dst_c[dst..dst + n].copy_from_slice(&src[..n]);
                            }
                        }
                    }
                }
            }

            // Collect VarDCT pixels for parallel storage.
            let collect_start = crate::util::clock::Instant::now();
            let mut pending_stores: Vec<Option<([OwnedRawImage; 3], bool)>> = if is_vardct {
                let num_groups = lmp_ref!().num_groups();
                let mut stores: Vec<Option<([OwnedRawImage; 3], bool)>> =
                    (0..num_groups).map(|_| None).collect();
                for gw in &mut work[batch_start..batch_end] {
                    if let Some(pixels) = gw.pixels.take() {
                        stores[gw.group] = Some((pixels.map(|p| p.into_raw()), gw.complete));
                    }
                }
                stores
            } else {
                Vec::new()
            };

            collect_dur += collect_start.elapsed();

            // Phase 3a-store: Sequential — store decoded buffers and run process_output.
            let phase3a_start = crate::util::clock::Instant::now();
            let mut groups_stored: Vec<(usize, bool, bool)> =
                Vec::with_capacity(batch_end - batch_start);
            let mut modular_channels_output: Vec<(usize, usize)> = Vec::new();
            for gw in &mut work[batch_start..batch_end] {
                crate::error::check_stop(stop)?;

                if is_vardct {
                    if gw.pixels.is_none() && gw.do_render && has_output && gw.passes.is_empty() {
                        let mut pixels = [
                            pipeline!(self, p, p.get_buffer(0))?,
                            pipeline!(self, p, p.get_buffer(1))?,
                            pipeline!(self, p, p.get_buffer(2))?,
                        ];
                        upsample_lf_group(
                            gw.group,
                            &mut pixels,
                            self.lf_image.as_ref().unwrap(),
                            &self.header,
                            &self.decoder_state.file_header.transform_data,
                        )?;
                        for (c, img) in pixels.into_iter().enumerate() {
                            lmp_mut!().store_buffer_only(c, gw.group, gw.complete, img);
                        }
                    } else if let Some(pixels) = gw.pixels.take() {
                        for (c, img) in pixels.into_iter().enumerate() {
                            lmp_mut!().store_buffer_only(c, gw.group, gw.complete, img);
                        }
                    }
                }

                // Generate noise buffers for this group if needed.
                if self.header.has_noise() && gw.do_render && has_output {
                    let num_channels = self.header.num_extra_channels as usize + 3;
                    let group_dim = self.header.group_dim() as u32;
                    let xsize_groups = self.header.size_groups().0;
                    let gx = (gw.group % xsize_groups) as u32;
                    let gy = (gw.group / xsize_groups) as u32;
                    let upsampling = self.header.upsampling;
                    let upsampled_size = self.header.size_upsampled();

                    let buf_x1 = ((gx + 1) * upsampling * group_dim) as usize;
                    let buf_y1 = ((gy + 1) * upsampling * group_dim) as usize;
                    let buf_xsize =
                        buf_x1.min(upsampled_size.0) - (gx * upsampling * group_dim) as usize;
                    let buf_ysize =
                        buf_y1.min(upsampled_size.1) - (gy * upsampling * group_dim) as usize;

                    let bits_to_float = |bits: u32| f32::from_bits((bits >> 9) | 0x3F800000);

                    let mut bufs = [
                        pipeline!(self, p, p.get_buffer(num_channels)?),
                        pipeline!(self, p, p.get_buffer(num_channels + 1)?),
                        pipeline!(self, p, p.get_buffer(num_channels + 2)?),
                    ];

                    const FLOATS_PER_BATCH: usize = Xorshift128Plus::N * std::mem::size_of::<u64>()
                        / std::mem::size_of::<f32>();
                    let mut batch = [0u64; Xorshift128Plus::N];

                    for iy in 0..upsampling {
                        for ix in 0..upsampling {
                            let x0 = (gx * upsampling + ix) * group_dim;
                            let y0 = (gy * upsampling + iy) * group_dim;
                            let mut rng = Xorshift128Plus::new_with_seeds(
                                self.decoder_state.visible_frame_index as u32,
                                self.decoder_state.nonvisible_frame_index as u32,
                                x0,
                                y0,
                            );
                            let sub_x0 = (ix * group_dim) as usize;
                            let sub_y0 = (iy * group_dim) as usize;
                            let sub_x1 = ((ix + 1) * group_dim) as usize;
                            let sub_y1 = ((iy + 1) * group_dim) as usize;
                            let sub_xsize = sub_x1.min(buf_xsize).saturating_sub(sub_x0);
                            let sub_ysize = sub_y1.min(buf_ysize).saturating_sub(sub_y0);
                            if sub_xsize == 0 || sub_ysize == 0 {
                                continue;
                            }
                            for buf in &mut bufs {
                                for y in 0..sub_ysize {
                                    let row = buf.row_mut(sub_y0 + y);
                                    for batch_index in 0..sub_xsize.div_ceil(FLOATS_PER_BATCH) {
                                        rng.fill(&mut batch);
                                        let batch_size = (sub_xsize
                                            - batch_index * FLOATS_PER_BATCH)
                                            .min(FLOATS_PER_BATCH);
                                        for i in 0..batch_size {
                                            let x = sub_x0 + FLOATS_PER_BATCH * batch_index + i;
                                            let k = i / 2;
                                            let high_bytes = i % 2 != 0;
                                            let bits = if high_bytes {
                                                ((batch[k] & 0xFFFFFFFF00000000) >> 32) as u32
                                            } else {
                                                (batch[k] & 0xFFFFFFFF) as u32
                                            };
                                            row[x] = bits_to_float(bits);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let [buf0, buf1, buf2] = bufs;
                    lmp_mut!().store_buffer_only(num_channels, gw.group, gw.complete, buf0);
                    lmp_mut!().store_buffer_only(num_channels + 1, gw.group, gw.complete, buf1);
                    lmp_mut!().store_buffer_only(num_channels + 2, gw.group, gw.complete, buf2);
                }

                // Mark modular groups for reading (but don't process yet).
                {
                    let lf_global = self.lf_global.as_mut().unwrap();
                    for (pass, _) in gw.passes.iter() {
                        lf_global
                            .modular_global
                            .mark_group_to_be_read(2 + *pass, gw.group);
                    }
                }

                groups_stored.push((gw.group, gw.do_render, true));
            }

            // Process modular transforms globally after marking ALL groups.
            // This matches the sequential path's STEP 2 + STEP 4 pattern:
            // cascading transforms (squeeze, palette) have neighbor
            // dependencies that require all groups to be marked before
            // process_output can resolve them correctly.
            {
                let lf_global = self.lf_global.as_mut().unwrap();
                lf_global.modular_global.drain_dry_run_to_ready();
                lf_global.modular_global.process_output(
                    &self.header,
                    false,
                    &mut |chan, group, _complete, image: Option<Image<i32>>| {
                        if !lmp_mut!().has_buffer(chan, group) {
                            lmp_mut!().store_buffer_only(chan, group, true, image.unwrap());
                        }
                        modular_channels_output.push((group, chan));
                        // Track cross-group output from cascading transforms.
                        if !groups_stored.iter().any(|(g, _, _)| *g == group) {
                            groups_stored.push((group, true, false));
                        }
                        Ok(())
                    },
                )?;
            }

            phase3a_store_dur += phase3a_start.elapsed();
            let phase3a_prep_start = crate::util::clock::Instant::now();

            // Phase 3a-prepare: Parallel — extract borders and emit work items.
            // When batching, groups from previous batches have is_ready=true,
            // so the readiness mask correctly reflects partial-batch boundaries.
            // Border regions at batch edges are covered by neighboring batches'
            // emit_work_items (the pipeline was designed for incremental arrival).
            //
            // For VarDCT images, store_and_prepare_groups_parallel combines
            // pending pixel storage with border extraction in a single parallel
            // pass, eliminating the sequential pixel store bottleneck.
            // In one-shot unbatched mode, all groups' center data stays alive
            // through Phase 3b, so rendering can read border pixels directly
            // from neighbors' center buffers. Skip the topbottom/leftright copy.
            // In batched or incremental mode, center data is recycled between
            // batches/calls, so borders must be extracted into separate buffers.
            let is_one_shot = num_groups == self.header.num_groups();
            // Only skip border copy in true one-shot decode (not incremental).
            // In incremental decode, was_flushed_once is true from a prior call,
            // and the final re-render needs border buffers to correct cross-batch
            // boundary pixels.
            let skip_border_copy = !is_batched
                && is_one_shot
                && !self.was_flushed_once
                && !self.had_parallel_partial_batch;
            let (all_items, group_has_items) = if is_vardct && !pending_stores.is_empty() {
                lmp_mut!()
                    .store_and_prepare_groups_parallel(&mut pending_stores, skip_border_copy)?
            } else {
                lmp_mut!().prepare_groups_parallel(skip_border_copy)?
            };
            let mut has_items_vec = vec![false; lmp_ref!().num_groups()];
            for &(g, has) in &group_has_items {
                if has {
                    has_items_vec[g] = true;
                }
            }

            // Build render_infos from store tracking + prepare results.
            let mut render_infos: Vec<GroupRenderInfo> = Vec::with_capacity(groups_stored.len());
            for &(group, do_render, is_main) in &groups_stored {
                let has_items = has_items_vec[group];
                if is_main || has_items {
                    render_infos.push(GroupRenderInfo {
                        group,
                        do_render,
                        has_items,
                    });
                }
            }

            phase3a_prepare_dur += phase3a_prep_start.elapsed();

            // Phase 3b: Fragment-based parallel render.
            //
            // Split output buffers into per-tile disjoint fragments (row bands ×
            // column ranges), then process ALL tiles in parallel with direct
            // writes. No copy-back needed since each tile writes exclusively to
            // its own fragment.
            //
            // Falls back to two-phase (owned buffers + copy-back) when band
            // splitting isn't possible (single gy band with overlapping rows).
            let phase3b_start = crate::util::clock::Instant::now();
            if !all_items.is_empty() {
                any_rendered |= has_output;
                let p = lmp_ref!();
                let view = p.read_view();
                let ctx_pool =
                    crate::render::low_memory_pipeline::ContextPool::new(p.context_factory());
                let num_buffer_slots = buffer_splitter.get_full_buffers().len();

                let (all_layouts, fragments) =
                    split_output_for_items(p, buffer_splitter.get_full_buffers(), &all_items);
                if let Some((mut item_fragments, item_col_offsets)) = fragments {
                    let render_frag =
                        |ctx_opt: &mut Option<
                            crate::render::low_memory_pipeline::PooledContext<'_>,
                        >,
                         (item_idx, slot_bufs): (usize, &mut Vec<Option<JxlOutputBuffer<'_>>>)|
                         -> Result<()> {
                            crate::error::check_stop(stop)?;
                            let ctx = ctx_opt
                                .as_mut()
                                .ok_or(Error::ImageOutOfMemory(0, 0))?
                                .get_mut();
                            let item = &all_items[item_idx];
                            // Create rect sub-views from fragments.
                            // Fragments cover the full band; rect() narrows
                            // to the tile's exact row range and resets to 0-based.
                            let mut local_bufs: crate::util::SmallVec<
                                [Option<JxlOutputBuffer<'_>>; 8],
                            > = slot_bufs
                                .iter_mut()
                                .enumerate()
                                .map(|(slot_idx, frag_opt)| {
                                    let frag = frag_opt.as_mut()?;
                                    let cr = all_layouts[item_idx]
                                        .iter()
                                        .find(|&&(s, _, _, _)| s == slot_idx)
                                        .map(|&(_, _, _, cr)| cr)?;
                                    // Adjust column origin: fragment starts at
                                    // col_offset, tile starts at cr.origin.0.
                                    let col_offset = item_col_offsets[item_idx][slot_idx];
                                    Some(frag.rect(Rect {
                                        origin: (cr.origin.0 - col_offset, cr.origin.1),
                                        size: cr.size,
                                    }))
                                })
                                .collect();
                            render_group::render(
                                ctx,
                                &view,
                                (item.gx, item.gy),
                                item.image_area,
                                &mut local_bufs,
                            )?;
                            Ok(())
                        };
                    if item_fragments.len() <= 1 || rayon::current_num_threads() <= 1 {
                        let mut ctx_opt = ctx_pool.take().ok();
                        for entry in item_fragments.iter_mut().enumerate() {
                            render_frag(&mut ctx_opt, entry)?;
                        }
                    } else {
                        // Process all tiles in parallel with direct fragment writes.
                        item_fragments
                            .par_iter_mut()
                            .enumerate()
                            .try_for_each_init(|| ctx_pool.take().ok(), render_frag)?;
                    }

                    drop(item_fragments);
                } else {
                    // Fallback: two-phase render (owned buffers + copy-back).
                    // Used when band splitting isn't possible (single gy band
                    // or overlapping row ranges).
                    let render_owned =
                        |ctx_opt: &mut Option<
                            crate::render::low_memory_pipeline::PooledContext<'_>,
                        >,
                         (idx, item): (
                            usize,
                            &crate::render::low_memory_pipeline::group_scheduler::RenderWorkItem,
                        )|
                         -> Result<Vec<buffer_splitter::OwnedLocalBuffer>> {
                            crate::error::check_stop(stop)?;
                            let ctx = ctx_opt
                                .as_mut()
                                .ok_or(Error::ImageOutOfMemory(0, 0))?
                                .get_mut();
                            let layouts = &all_layouts[idx];
                            let mut owned: Vec<buffer_splitter::OwnedLocalBuffer> = layouts
                                .iter()
                                .map(|&(slot, bpr, nr, cr)| buffer_splitter::OwnedLocalBuffer {
                                    data: vec![0u8; bpr * nr],
                                    bytes_per_row: bpr,
                                    num_rows: nr,
                                    channel_rect: cr,
                                    buffer_index: slot,
                                })
                                .collect();
                            let mut local_bufs: Vec<Option<JxlOutputBuffer<'_>>> =
                                (0..num_buffer_slots).map(|_| None).collect();
                            for olb in owned.iter_mut() {
                                local_bufs[olb.buffer_index] = Some(JxlOutputBuffer::new(
                                    &mut olb.data,
                                    olb.num_rows,
                                    olb.bytes_per_row,
                                ));
                            }
                            render_group::render(
                                ctx,
                                &view,
                                (item.gx, item.gy),
                                item.image_area,
                                &mut local_bufs,
                            )?;
                            drop(local_bufs);
                            Ok(owned)
                        };
                    let render_outputs: Vec<Vec<buffer_splitter::OwnedLocalBuffer>> =
                        if all_items.len() <= 1 || rayon::current_num_threads() <= 1 {
                            let mut ctx_opt = ctx_pool.take().ok();
                            all_items
                                .iter()
                                .enumerate()
                                .map(|entry| render_owned(&mut ctx_opt, entry))
                                .collect::<Result<Vec<_>>>()?
                        } else {
                            all_items
                                .par_iter()
                                .enumerate()
                                .map_init(|| ctx_pool.take().ok(), render_owned)
                                .collect::<Result<Vec<_>>>()?
                        };

                    // Sequential copy-back (no band split available).
                    let output = buffer_splitter.get_full_buffers();
                    for owned in &render_outputs {
                        buffer_splitter::copy_back_local_buffers(owned, output);
                    }
                }
            }
            phase3b_dur += phase3b_start.elapsed();

            // Phase 3c: Sequential — recycle buffers and update flush state.
            // When batching, skip border recycling: cross-batch process_output
            // can store data to groups from previous batches, re-readying them
            // for rendering. Their neighbors' border buffers must stay alive.
            // Center data IS recycled to refill the pixel pool for next batch.
            let defer_border_recycling =
                is_batched || self.incomplete_groups > 0 || self.had_parallel_partial_batch;
            let phase3c_start = crate::util::clock::Instant::now();
            for ri in &render_infos {
                if ri.has_items {
                    lmp_mut!().recycle_group_buffers(ri.group, !defer_border_recycling);
                }
                if ri.do_render {
                    self.groups_to_flush.remove(&ri.group);
                    // Track what was rendered so STEP 5 doesn't redundantly re-render.
                    if is_vardct {
                        self.changed_since_last_flush
                            .insert((ri.group, RenderUnit::VarDCT));
                    }
                } else {
                    self.groups_to_flush.insert(ri.group);
                }
            }
            for &(group, chan) in &modular_channels_output {
                self.changed_since_last_flush
                    .insert((group, RenderUnit::Modular(chan)));
            }
            if recycle_modular {
                let recycled = lmp_mut!().take_recycled_inputs();
                self.lf_global
                    .as_ref()
                    .unwrap()
                    .modular_global
                    .recycle_buffers(recycled);
            }
            phase3c_dur += phase3c_start.elapsed();
        } // end batch loop

        // After all batches complete, run the deferred border recycling pass.
        // In multi-call parallel streaming, keep border buffers alive until the
        // final group of the frame has rendered (`incomplete_groups == 0`).
        let defer_border_recycling =
            is_batched || self.incomplete_groups > 0 || self.had_parallel_partial_batch;
        if defer_border_recycling && self.incomplete_groups == 0 {
            lmp_mut!().recycle_all_borders();
        }

        // Save one VarDCT buffer for reuse in next call.
        self.vardct_buffers = buffer_pool.into_inner().unwrap().pop();

        // Restore HF coefficient buffers after all batches complete.
        if let Some(ref mut channels) = hf_coefficients {
            for gw in &mut work {
                if let Some(coeffs) = gw.hf_coeffs.take() {
                    let [a, b, c] = coeffs;
                    channels[0][gw.group] = a;
                    channels[1][gw.group] = b;
                    channels[2][gw.group] = c;
                }
            }
        }
        self.hf_coefficients = hf_coefficients;

        if phase_timing {
            let batches = num_groups.div_ceil(decode_batch_size);
            let total = phase1_dur
                + setup_dur
                + phase2_dur
                + collect_dur
                + phase3a_store_dur
                + phase3a_prepare_dur
                + phase3b_dur
                + phase3c_dur;
            eprintln!(
                "[JXL_PHASE_TIMING] {num_groups} groups ({batches} batches of {decode_batch_size}) | \
                 P1: {:.2}ms | setup: {:.2}ms | P2: {:.2}ms | collect: {:.2}ms | \
                 P3a-store: {:.2}ms | P3a-prep: {:.2}ms | \
                 P3b: {:.2}ms | P3c: {:.2}ms | sum: {:.2}ms",
                phase1_dur.as_secs_f64() * 1000.0,
                setup_dur.as_secs_f64() * 1000.0,
                phase2_dur.as_secs_f64() * 1000.0,
                collect_dur.as_secs_f64() * 1000.0,
                phase3a_store_dur.as_secs_f64() * 1000.0,
                phase3a_prepare_dur.as_secs_f64() * 1000.0,
                phase3b_dur.as_secs_f64() * 1000.0,
                phase3c_dur.as_secs_f64() * 1000.0,
                total.as_secs_f64() * 1000.0,
            );
        }

        Ok(any_rendered)
    }
}

/// Per-item output layouts and, when the items' output rectangles are
/// disjoint, one output fragment per item and buffer slot (with the
/// fragment's column offset), so items can be rendered in parallel straight
/// into the output.
#[allow(clippy::type_complexity)]
fn split_output_for_items<'o>(
    p: &crate::render::LowMemoryRenderPipeline,
    output: &'o mut [Option<JxlOutputBuffer<'_>>],
    all_items: &[crate::render::low_memory_pipeline::group_scheduler::RenderWorkItem],
) -> (
    Vec<Vec<(usize, usize, usize, Rect)>>,
    Option<(Vec<Vec<Option<JxlOutputBuffer<'o>>>>, Vec<Vec<usize>>)>,
) {
    use crate::render::buffer_splitter;
    let (frame_origin, full_image_size) = p.extend_origin_size();
    let sbi = p.save_buffer_info();
    let input_size = p.input_size();
    let num_buffer_slots = output.len();
    // Pre-compute channel_rects for all items.
    let all_layouts: Vec<Vec<(usize, usize, usize, Rect)>> = all_items
        .iter()
        .map(|item| {
            buffer_splitter::compute_local_buffer_layouts(
                sbi,
                num_buffer_slots,
                item.image_area,
                input_size,
                full_image_size,
                frame_origin,
            )
        })
        .collect();

    // Group items by gy (sorted ascending).
    let mut gy_map: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, item) in all_items.iter().enumerate() {
        gy_map.entry(item.gy).or_default().push(i);
    }
    let gy_items: Vec<Vec<usize>> = gy_map.into_values().collect();
    let num_bands = gy_items.len();

    // Sort items within each band by gx for consistent column ordering.
    let gy_items: Vec<Vec<usize>> = gy_items
        .into_iter()
        .map(|mut indices| {
            indices.sort_by_key(|&idx| all_items[idx].gx);
            indices
        })
        .collect();

    // Compute per-slot, per-band row ranges from channel_rects.
    let mut slot_band_ranges: Vec<Vec<(usize, usize)>> =
        vec![vec![(usize::MAX, 0); num_bands]; num_buffer_slots];
    for (band_idx, item_indices) in gy_items.iter().enumerate() {
        for &item_idx in item_indices {
            for &(slot, _, _, channel_rect) in &all_layouts[item_idx] {
                let start_row = channel_rect.origin.1;
                let end_row = start_row + channel_rect.size.1;
                let range = &mut slot_band_ranges[slot][band_idx];
                range.0 = range.0.min(start_row);
                range.1 = range.1.max(end_row);
            }
        }
    }

    // Verify non-overlapping bands for each active slot.
    let bands_disjoint = slot_band_ranges.iter().all(|ranges| {
        ranges.windows(2).all(|w| {
            let (_, end_a) = w[0];
            let (start_b, _) = w[1];
            // Empty bands (usize::MAX, 0) never overlap.
            end_a == 0 || start_b == usize::MAX || end_a <= start_b
        })
    });
    // ... and non-overlapping columns within each band: the tile
    // grid below cuts every band at the column starts of its
    // items, so an item must end before the next one starts or
    // its fragment is too narrow for its rectangle. Readiness-mask
    // rectangles of an incremental batch can overlap in x
    // (neighbouring groups that both became all-ready render the
    // strip between them) while their bands do not overlap in y,
    // which used to trip the `rect()` bounds assert in the
    // fragment path; such batches take the copy-back fallback.
    let columns_disjoint = gy_items.iter().all(|item_indices| {
        (0..num_buffer_slots).all(|slot| {
            let mut prev_end = 0usize;
            item_indices.iter().all(|&item_idx| {
                match all_layouts[item_idx]
                    .iter()
                    .find(|&&(s, _, _, _)| s == slot)
                {
                    Some(&(_, _, _, cr)) => {
                        let ok = cr.origin.0 >= prev_end;
                        prev_end = cr.origin.0 + cr.size.0;
                        ok
                    }
                    None => true,
                }
            })
        })
    });
    let can_band_split = num_bands > 1 && bands_disjoint && columns_disjoint;

    // Fragment path: split each slot's buffer into a tile grid,
    // then process all tiles in parallel with direct writes.
    if !can_band_split {
        return (all_layouts, None);
    }
    // Compute per-slot row split points.
    let slot_split_rows: Vec<Vec<usize>> = (0..num_buffer_slots)
        .map(|slot| {
            let ranges = &slot_band_ranges[slot];
            (0..num_bands - 1)
                .map(|band_idx| {
                    let end_row = ranges[band_idx].1;
                    if end_row == 0 { 0 } else { end_row }
                })
                .collect()
        })
        .collect();

    // Compute per-slot, per-band column split points.
    // Within each band, items are sorted by gx. For each slot,
    // use the column start of each item (except the first) as
    // the split point.
    let slot_split_cols_per_band: Vec<Vec<Vec<usize>>> = (0..num_buffer_slots)
        .map(|slot| {
            gy_items
                .iter()
                .map(|item_indices| {
                    // Collect column starts for items in this band+slot.
                    let col_starts: Vec<usize> = item_indices
                        .iter()
                        .filter_map(|&item_idx| {
                            all_layouts[item_idx]
                                .iter()
                                .find(|&&(s, _, _, _)| s == slot)
                                .map(|&(_, _, _, cr)| cr.origin.0)
                        })
                        .collect();
                    // Split points = starts of 2nd, 3rd, ... items.
                    col_starts.into_iter().skip(1).collect()
                })
                .collect()
        })
        .collect();

    // Split each slot's buffer into a tile grid.
    let mut slot_grids: Vec<Option<Vec<Vec<Option<JxlOutputBuffer<'_>>>>>> = output
        .iter_mut()
        .enumerate()
        .map(|(slot_idx, buf_opt)| {
            buf_opt.as_mut().map(|buf| {
                let split_cols_refs: Vec<&[usize]> = slot_split_cols_per_band[slot_idx]
                    .iter()
                    .map(|v| v.as_slice())
                    .collect();
                buf.split_into_tile_grid(&slot_split_rows[slot_idx], &split_cols_refs)
                    .into_iter()
                    .map(|band| band.into_iter().map(Some).collect())
                    .collect()
            })
        })
        .collect();

    // Build per-item fragment sets by taking from the grid.
    // Each item gets one fragment per slot, plus the fragment's
    // absolute column offset so rect() can adjust correctly.
    let mut item_fragments: Vec<Vec<Option<JxlOutputBuffer<'_>>>> = (0..all_items.len())
        .map(|_| (0..num_buffer_slots).map(|_| None).collect())
        .collect();
    let mut item_col_offsets: Vec<Vec<usize>> = vec![vec![0; num_buffer_slots]; all_items.len()];

    for (band_idx, item_indices) in gy_items.iter().enumerate() {
        // Track fragment index per slot (items without a rect for
        // a given slot don't consume a fragment in that slot).
        let mut slot_frag_idx: Vec<usize> = vec![0; num_buffer_slots];
        for &item_idx in item_indices {
            for slot_idx in 0..num_buffer_slots {
                let has_rect = all_layouts[item_idx]
                    .iter()
                    .any(|&(s, _, _, _)| s == slot_idx);
                if !has_rect {
                    continue;
                }
                let frag_idx = slot_frag_idx[slot_idx];
                slot_frag_idx[slot_idx] += 1;
                if let Some(grid) = slot_grids[slot_idx].as_mut()
                    && let Some(frag) = grid[band_idx].get_mut(frag_idx).and_then(|o| o.take())
                {
                    item_fragments[item_idx][slot_idx] = Some(frag);
                    // Fragment col offset: 0 for first fragment,
                    // split_cols[frag_idx-1] for subsequent ones.
                    let col_offset = if frag_idx == 0 {
                        0
                    } else {
                        slot_split_cols_per_band[slot_idx][band_idx]
                            .get(frag_idx - 1)
                            .copied()
                            .unwrap_or(0)
                    };
                    item_col_offsets[item_idx][slot_idx] = col_offset;
                }
            }
        }
    }
    drop(slot_grids);
    (all_layouts, Some((item_fragments, item_col_offsets)))
}
