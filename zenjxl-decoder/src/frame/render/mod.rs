// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::api::JxlCms;
use crate::api::JxlColorProfile;
use crate::api::JxlOutputBuffer;
use crate::api::JxlPixelFormat;
use crate::bit_reader::BitReader;
use crate::error::Result;
use crate::features::epf::SigmaSource;
use crate::frame::{Frame, RenderUnit};
use crate::headers::frame_header::{Encoding, FrameType};
use crate::image::{Image, Rect};
#[cfg(test)]
use crate::render::SimpleRenderPipeline;
use crate::render::buffer_splitter::BufferSplitter;
use crate::render::{LowMemoryRenderPipeline, RenderPipeline};
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

mod build;
#[cfg(feature = "threads")]
mod inline;
#[cfg(feature = "threads")]
mod parallel;

#[cfg(test)]
macro_rules! pipeline {
    ($frame: expr, $pipeline: ident, $op: expr) => {
        if $frame.use_simple_pipeline {
            let $pipeline = $frame
                .render_pipeline
                .as_mut()
                .unwrap()
                .downcast_mut::<crate::render::SimpleRenderPipeline>()
                .unwrap();
            $op
        } else {
            use crate::render::LowMemoryRenderPipeline;
            let $pipeline = $frame
                .render_pipeline
                .as_mut()
                .unwrap()
                .downcast_mut::<LowMemoryRenderPipeline>()
                .unwrap();
            $op
        }
    };
}

#[cfg(not(test))]
macro_rules! pipeline {
    ($frame: expr, $pipeline: ident, $op: expr) => {{
        let $pipeline = $frame.render_pipeline.as_mut().unwrap();
        $op
    }};
}

pub(crate) use pipeline;

impl Frame {
    /// Returns `true` if any pixels were written to the output buffers during
    /// this call, `false` if the call was a no-op for the buffers (e.g. no new
    /// HF groups, no flush work, or the render pipeline was not yet ready).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_and_render_hf_groups(
        &mut self,
        api_buffers: &mut Option<&mut [JxlOutputBuffer<'_>]>,
        pixel_format: &JxlPixelFormat,
        groups: Vec<(usize, Vec<(usize, BitReader)>)>,
        do_flush: bool,
        parallel_streaming: bool,
        output_profile: &JxlColorProfile,
        stop: &dyn enough::Stop,
        report: Option<&dyn how_far::Report>,
    ) -> Result<bool> {
        crate::error::check_stop(stop)?;
        if self.render_pipeline.is_none() {
            assert_eq!(groups.iter().map(|x| x.1.len()).sum::<usize>(), 0);
            // We don't yet have any output ready (as the pipeline would be initialized otherwise),
            // so exit without doing anything.
            return Ok(false);
        }

        let mut buffers: Vec<Option<JxlOutputBuffer>> = Vec::new();

        macro_rules! buffers_from_api {
            ($get_next: expr) => {
                if pixel_format.color_data_format.is_some() {
                    buffers.push($get_next);
                }

                for fmt in &pixel_format.extra_channel_format {
                    if fmt.is_some() {
                        buffers.push($get_next);
                    }
                }
            };
        }

        if let Some(api_buffers) = api_buffers {
            let mut api_buffers_iter = api_buffers.iter_mut();
            buffers_from_api!(Some(JxlOutputBuffer::reborrow(
                api_buffers_iter.next().unwrap(),
            )));
        } else {
            buffers_from_api!(None);
        }

        // Temporarily remove the reference/lf frames to be saved; we will move them back once
        // rendering is done.
        let mut reference_frame_data = core::mem::take(&mut self.reference_frame_data);
        let mut lf_frame_data = core::mem::take(&mut self.lf_frame_data);
        #[cfg(test)]
        let mut raw_layer_data = core::mem::take(&mut self.raw_layer_data);

        if let Some(ref_images) = &mut reference_frame_data {
            buffers.extend(ref_images.iter_mut().map(|img| {
                let rect = Rect {
                    size: img.size(),
                    origin: (0, 0),
                };
                Some(JxlOutputBuffer::from_image_rect_mut(
                    img.get_rect_mut(rect).into_raw(),
                ))
            }));
        };

        if let Some(lf_images) = &mut lf_frame_data {
            buffers.extend(lf_images.iter_mut().map(|img| {
                let rect = Rect {
                    size: img.size(),
                    origin: (0, 0),
                };
                Some(JxlOutputBuffer::from_image_rect_mut(
                    img.get_rect_mut(rect).into_raw(),
                ))
            }));
        };

        #[cfg(test)]
        if let Some(planes) = &mut raw_layer_data {
            buffers.extend(planes.iter_mut().map(|plane| {
                let rect = Rect {
                    size: plane.size(),
                    origin: (0, 0),
                };
                Some(JxlOutputBuffer::from_image_rect_mut(
                    plane.get_rect_mut(rect).into_raw(),
                ))
            }));
        }

        #[cfg(feature = "std")]
        let frame_timing = std::env::var("JXL_PHASE_TIMING").is_ok();
        #[cfg(not(feature = "std"))]
        let frame_timing = false;
        let frame_start = crate::util::clock::Instant::now();

        pipeline!(self, p, p.check_buffer_sizes(&mut buffers[..])?);

        let mut buffer_splitter = BufferSplitter::new(&mut buffers[..]);

        pipeline!(self, p, p.render_outside_frame(&mut buffer_splitter)?);

        let frame_setup_dur = frame_start.elapsed();

        let modular_global = &mut self.lf_global.as_mut().unwrap().modular_global;

        modular_global.set_pipeline_used_channels(pipeline!(self, p, p.used_channel_mask()));
        #[cfg(feature = "threads")]
        modular_global.set_parallel(self.decoder_state.parallel);

        // The parallel renderer emits complete batches and cannot reproduce
        // partially filled sequential previews. Select it only when all HF
        // groups/passes are present before the first decode. Keep that choice
        // for the frame: switching after storing groups violates pipeline
        // ownership and recycling invariants. Modular transforms can still
        // run in parallel with the incremental renderer.
        #[cfg(all(feature = "threads", not(test)))]
        let use_parallel = self.decoder_state.parallel && self.header.num_groups() > 1;
        #[cfg(all(feature = "threads", test))]
        let use_parallel = self.decoder_state.parallel
            && self.header.num_groups() > 1
            && !self.use_simple_pipeline;
        #[cfg(not(feature = "threads"))]
        let use_parallel = false;
        if self.parallel_full_frame.is_none() && (do_flush || !groups.is_empty()) {
            let all_passes_in_batch = groups.iter().all(|(_, passes)| {
                passes
                    .last()
                    .is_some_and(|(pass, _)| *pass + 1 == self.header.passes.num_passes as usize)
            });
            let complete = groups.len() == self.header.num_groups() && all_passes_in_batch;
            let streaming_batch =
                parallel_streaming && self.header.passes.num_passes == 1 && all_passes_in_batch;
            let chosen = use_parallel && (complete || streaming_batch) && !do_flush;
            self.parallel_full_frame = Some(chosen);
            if chosen && !complete && streaming_batch {
                self.parallel_streaming_locked = true;
            }
        }
        let use_parallel = self.parallel_full_frame.unwrap_or(false);

        // STEP 1: if we are requesting a flush, and did not flush before, mark modular channels
        // as having been decoded as 0.
        // Skip for parallel path — no intermediate flush rendering, so zero-fill is unnecessary.
        // The final render (incomplete_groups==0) gets correct data from actual decoding.
        if !self.was_flushed_once && do_flush && !use_parallel {
            self.was_flushed_once = true;
            self.groups_to_flush.extend(0..self.header.num_groups());
            modular_global.zero_fill_empty_channels(
                self.header.passes.num_passes as usize,
                self.header.num_groups(),
            )?;
        }

        // Preserve modular buffers when a final re-render may be needed.
        // Sequential always re-renders; parallel re-renders only for incremental
        // (cross-batch boundaries have partial readiness). One-shot parallel
        // gets full readiness from the first pass, but we can't predict
        // one-shot vs incremental here, so preserve speculatively.
        if self.header.num_groups() > 1 && pipeline!(self, p, p.needs_border_rendering()) {
            modular_global.set_preserve_buffers(true);
        }

        // STEP 2: ensure that groups that will be re-rendered are marked as such.
        // VarDCT data to be rendered.
        for (g, _) in groups.iter() {
            self.groups_to_flush.insert(*g);
            pipeline!(self, p, p.mark_group_to_rerender(*g));
        }
        // Modular data to be re-rendered.
        // In parallel mode, modular marking is deferred to per-group processing
        // inside decode_groups_parallel: mark_group_to_be_read sets buffer
        // statuses to FINAL_RENDER, which would break per-group dependency
        // checks if done for all groups up-front.
        // Sequential modular frames without border-dependent stages or noise
        // pass each chunk of groups to the pipeline right after decoding it
        // (STEP 3) instead of all groups at STEP 4. Rendered group buffers
        // then return to the modular recycle pool, so a frame allocates a
        // chunk's worth of group buffers rather than one per group (upstream
        // #812). Rendering order changes, not output: without border stages
        // a group renders identically whenever its channels are complete.
        let eager_modular = !use_parallel
            && !do_flush
            && !self.was_flushed_once
            && self.header.encoding == Encoding::Modular
            && !self.header.has_noise()
            && !pipeline!(self, p, p.needs_border_rendering());
        if !use_parallel && !eager_modular {
            let modular_global = &mut self.lf_global.as_mut().unwrap().modular_global;
            for (group, passes) in groups.iter() {
                for (pass, _) in passes.iter() {
                    modular_global.mark_group_to_be_read(2 + *pass, *group);
                }
            }
            let mut pass_to_pipeline = |_, group, _, _| {
                self.groups_to_flush.insert(group);
                pipeline!(self, p, p.mark_group_to_rerender(group));
                Ok(())
            };
            modular_global.process_output(&self.header, true, &mut pass_to_pipeline)?;
        }

        // STEP 3: decode the groups, eagerly rendering VarDCT channels and noise.

        #[cfg_attr(not(feature = "threads"), allow(unused_mut))]
        let mut parallel_rendered = false;
        let hf_start = crate::util::clock::Instant::now();
        if use_parallel {
            // A flush-only call brings no new groups; there is nothing to
            // batch (and `decode_groups_parallel` would step by zero).
            #[cfg(feature = "threads")]
            if !groups.is_empty() {
                let in_parallel_streaming = parallel_streaming || self.parallel_streaming_locked;
                parallel_rendered = self.decode_groups_parallel(
                    groups,
                    &mut buffer_splitter,
                    do_flush,
                    in_parallel_streaming,
                    stop,
                    report,
                )?;
                // Track incremental parallel decode so cross-batch border
                // buffers remain alive until the frame completes, without
                // treating clean streaming batches as a sequential flush.
                if self.incomplete_groups > 0 {
                    if in_parallel_streaming {
                        self.had_parallel_partial_batch = true;
                    } else {
                        self.was_flushed_once = true;
                    }
                }
            }
        } else if eager_modular {
            const EAGER_CHUNK: usize = 2;
            let mut groups = groups.into_iter().peekable();
            while groups.peek().is_some() {
                let mut chunk: Vec<_> = groups.by_ref().take(EAGER_CHUNK).collect();
                // STEP 2's modular marking, for this chunk only.
                {
                    let modular_global = &mut self.lf_global.as_mut().unwrap().modular_global;
                    for (group, passes) in chunk.iter() {
                        for (pass, _) in passes.iter() {
                            modular_global.mark_group_to_be_read(2 + *pass, *group);
                        }
                    }
                    let mut pass_to_pipeline = |_, group, _, _| {
                        self.groups_to_flush.insert(group);
                        pipeline!(self, p, p.mark_group_to_rerender(group));
                        Ok(())
                    };
                    modular_global.process_output(&self.header, true, &mut pass_to_pipeline)?;
                }
                for (group, passes) in chunk.iter_mut() {
                    // Check for cancellation between groups
                    crate::error::check_stop(stop)?;
                    if self.decode_hf_group(
                        *group,
                        passes,
                        &mut buffer_splitter,
                        do_flush,
                        stop,
                        report,
                    )? {
                        self.changed_since_last_flush
                            .insert((*group, RenderUnit::VarDCT));
                    }
                }
                // STEP 4's output pass, for what this chunk made ready.
                {
                    let modular_global = &mut self.lf_global.as_mut().unwrap().modular_global;
                    let mut pass_to_pipeline =
                        |chan, group, complete, image: Option<Image<i32>>| {
                            self.changed_since_last_flush
                                .insert((group, RenderUnit::Modular(chan)));
                            pipeline!(
                                self,
                                p,
                                p.set_buffer_for_group(
                                    chan,
                                    group,
                                    complete,
                                    image.unwrap(),
                                    &mut buffer_splitter
                                )?
                            );
                            Ok(())
                        };
                    modular_global.process_output(&self.header, false, &mut pass_to_pipeline)?;
                }
                let recycled = pipeline!(self, p, p.take_recycled_inputs());
                self.lf_global
                    .as_ref()
                    .unwrap()
                    .modular_global
                    .recycle_buffers(recycled);
            }
        } else {
            for (group, mut passes) in groups {
                // Check for cancellation between groups
                crate::error::check_stop(stop)?;
                if self.decode_hf_group(
                    group,
                    &mut passes,
                    &mut buffer_splitter,
                    do_flush,
                    stop,
                    report,
                )? {
                    self.changed_since_last_flush
                        .insert((group, RenderUnit::VarDCT));
                }
            }
        }
        let hf_dur = hf_start.elapsed();

        // STEP 4: process all modular transforms that can now be processed,
        // flushing buffers that will not be used again, if either we are forcing a render now
        // or we are done with the file.
        let flush_start = crate::util::clock::Instant::now();
        // Skip intermediate flush for parallel path — the parallel decode already renders
        // each batch correctly. Intermediate STEP 4+5 re-rendering causes partial-readiness
        // bugs with border-dependent stages (EPF, Gaborish). Only process when all groups
        // are complete (one-shot final render) or in sequential mode.
        if self.incomplete_groups == 0 || (do_flush && !use_parallel) {
            // Final re-render with full readiness masks. Needed when groups were
            // rendered with partial readiness:
            // - Sequential: always (groups processed one at a time)
            // - Parallel incremental: yes (cross-batch boundaries have partial readiness)
            // - Parallel one-shot: NO (all groups in one batch, full readiness from
            //   prepare_groups_parallel marking all groups ready before emission)
            // was_flushed_once distinguishes: set in STEP 1 (sequential) or after
            // decode_groups_parallel with incomplete groups (parallel incremental).
            let is_final_rerender = self.incomplete_groups == 0
                && self.was_flushed_once
                && self.header.num_groups() > 1
                && pipeline!(self, p, p.needs_border_rendering())
                && (self.header.encoding != Encoding::VarDCT || self.hf_coefficients.is_some());
            if is_final_rerender {
                self.groups_to_flush.extend(0..self.header.num_groups());
                self.changed_since_last_flush.clear();
                pipeline!(self, p, p.prepare_final_rerender());
            }

            let modular_global = &mut self.lf_global.as_mut().unwrap().modular_global;
            let mut pass_to_pipeline = |chan, group, complete, image: Option<Image<i32>>| {
                self.changed_since_last_flush
                    .insert((group, RenderUnit::Modular(chan)));
                pipeline!(
                    self,
                    p,
                    p.set_buffer_for_group(
                        chan,
                        group,
                        complete,
                        image.unwrap(),
                        &mut buffer_splitter
                    )?
                );
                Ok(())
            };
            modular_global.process_output(&self.header, false, &mut pass_to_pipeline)?;

            // STEP 5: re-render VarDCT/noise data in rendered groups for which it was
            // not rendered, or re-send to pipeline modular channels that were not
            // updated in those groups.
            let step5_groups: alloc::collections::BTreeSet<usize> =
                core::mem::take(&mut self.groups_to_flush);

            for g in step5_groups {
                crate::error::check_stop(stop)?;
                if self
                    .changed_since_last_flush
                    .take(&(g, RenderUnit::VarDCT))
                    .is_none()
                {
                    self.decode_hf_group(g, &mut [], &mut buffer_splitter, true, stop, None)?;
                }
                let modular_global = &mut self.lf_global.as_mut().unwrap().modular_global;
                let mut pass_to_pipeline = |chan, group, complete, image| {
                    pipeline!(
                        self,
                        p,
                        p.set_buffer_for_group(chan, group, complete, image, &mut buffer_splitter)?
                    );
                    Ok(())
                };
                for c in modular_global.channel_range() {
                    if self
                        .changed_since_last_flush
                        .take(&(g, RenderUnit::Modular(c)))
                        .is_none()
                    {
                        modular_global.flush_output(g, c, &mut pass_to_pipeline)?;
                    }
                }
            }

            if is_final_rerender {
                pipeline!(
                    self,
                    p,
                    p.render_all_groups_full_readiness(&mut buffer_splitter)?
                );
                pipeline!(self, p, p.finish_final_rerender());
            }
        }
        let flush_dur = flush_start.elapsed();

        let regions = buffer_splitter.into_changed_regions();
        let rendered = (!regions.is_empty() || parallel_rendered)
            && self.header.frame_type == FrameType::RegularFrame;

        self.reference_frame_data = reference_frame_data;
        self.lf_frame_data = lf_frame_data;
        #[cfg(test)]
        {
            self.raw_layer_data = raw_layer_data;
        }

        #[cfg(feature = "std")]
        if frame_timing {
            let total = frame_start.elapsed();
            let teardown = total.saturating_sub(frame_setup_dur + hf_dur + flush_dur);
            eprintln!(
                "[JXL_FRAME_TIMING] setup: {:.2}ms | \
                 hf_groups: {:.2}ms | flush: {:.2}ms | teardown: {:.2}ms | \
                 total: {:.2}ms",
                frame_setup_dur.as_secs_f64() * 1000.0,
                hf_dur.as_secs_f64() * 1000.0,
                flush_dur.as_secs_f64() * 1000.0,
                teardown.as_secs_f64() * 1000.0,
                total.as_secs_f64() * 1000.0,
            );
        }
        #[cfg(not(feature = "std"))]
        let _ = (
            frame_timing,
            frame_start,
            frame_setup_dur,
            hf_dur,
            flush_dur,
        );

        if self.header.frame_type == FrameType::LFFrame && self.header.lf_level == 1 {
            if do_flush && let Some(buffers) = api_buffers {
                return self.maybe_preview_lf_frame(
                    pixel_format,
                    buffers,
                    Some(&regions[..]),
                    output_profile,
                );
            } else if self.incomplete_groups == 0 {
                // If we are not requesting another flush at the end of the LF frame, we
                // probably have a partial render. Ensure we re-render the LF frame when
                // decoding the actual frame.
                self.decoder_state.lf_frame_was_rendered = false;
            }
        }

        Ok(rendered)
    }

    pub fn prepare_render_pipeline(
        &mut self,
        pixel_format: &JxlPixelFormat,
        cms: Option<&dyn JxlCms>,
        input_profile: &JxlColorProfile,
        output_profile: &JxlColorProfile,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        crate::error::check_stop(stop)?;
        let lf_global = self.lf_global.as_ref().unwrap();
        let epf_sigma = if self.header.restoration_filter.epf_iters > 0 {
            Some(SigmaSource::new(&self.header, lf_global, &self.hf_meta)?)
        } else {
            None
        };

        #[cfg(test)]
        let render_pipeline = if self.use_simple_pipeline {
            Self::build_render_pipeline::<SimpleRenderPipeline>(
                &self.decoder_state,
                &self.header,
                lf_global,
                &epf_sigma,
                pixel_format,
                cms,
                input_profile,
                output_profile,
            )? as Box<dyn core::any::Any>
        } else {
            Self::build_render_pipeline::<LowMemoryRenderPipeline>(
                &self.decoder_state,
                &self.header,
                lf_global,
                &epf_sigma,
                pixel_format,
                cms,
                input_profile,
                output_profile,
            )? as Box<dyn core::any::Any>
        };
        #[cfg(not(test))]
        let render_pipeline = Self::build_render_pipeline::<LowMemoryRenderPipeline>(
            &self.decoder_state,
            &self.header,
            lf_global,
            &epf_sigma,
            pixel_format,
            cms,
            input_profile,
            output_profile,
        )?;
        self.render_pipeline = Some(render_pipeline);
        self.was_flushed_once = false;
        #[cfg(feature = "threads")]
        {
            self.had_parallel_partial_batch = false;
        }
        self.parallel_streaming_locked = false;
        Ok(())
    }

    /// Returns `true` once this frame locked into batched parallel streaming
    /// on a partial HF batch.
    pub(crate) fn is_parallel_streaming_locked(&self) -> bool {
        self.parallel_streaming_locked
    }

    /// Run `prepare_render_pipeline` and `finalize_lf` together, overlapping
    /// the pipeline build with adaptive LF smoothing via `std::thread::scope`.
    ///
    /// Both operations access disjoint fields of `Frame`:
    /// - Pipeline: reads header/lf_global/hf_meta/decoder_state, writes render_pipeline
    /// - finalize_lf: reads header/lf_global, writes lf_image
    ///
    /// The pipeline build captures `cms: &dyn JxlCms` which is not `Sync`,
    /// so it must stay on the main thread. `finalize_lf` (which doesn't need
    /// `cms`) runs on a scoped OS thread.
    #[cfg(feature = "threads")]
    #[allow(dead_code)] // Parallel pipeline+LF preparation for threaded decode
    pub fn prepare_pipeline_and_finalize_lf(
        &mut self,
        pixel_format: &JxlPixelFormat,
        cms: Option<&dyn JxlCms>,
        input_profile: &JxlColorProfile,
        output_profile: &JxlColorProfile,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        self.prepare_render_pipeline(pixel_format, cms, input_profile, output_profile, stop)?;
        self.finalize_lf(stop)
    }
}
