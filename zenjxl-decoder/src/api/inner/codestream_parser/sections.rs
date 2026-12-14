// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use crate::{
    api::{JxlDecoderOptions, JxlOutputBuffer},
    bit_reader::BitReader,
    error::Result,
    frame::{Frame, Section},
    headers::frame_header::FrameType,
};
#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use super::CodestreamParser;

/// Capture the first regular VarDCT frame's quantizer into `slot` (idempotent —
/// only the first regular frame is kept). Called right after `decode_lf_global`,
/// once `frame.lf_global` is populated. Skips LF/progressive helper frames and
/// previews, and Modular (lossless) frames (whose `vardct_quantizer` is `None`).
fn capture_first_vardct_quantizer(slot: &mut Option<(u32, u32)>, frame: &Frame) {
    if slot.is_none()
        && frame.header().frame_type == FrameType::RegularFrame
        && let Some(q) = frame.vardct_quantizer()
    {
        *slot = Some(q);
    }
}

pub(super) struct SectionState {
    lf_global_done: bool,
    remaining_lf: usize,
    hf_global_done: bool,
    completed_passes: Vec<u8>,
}

impl SectionState {
    pub(super) fn new(num_lf_groups: usize, num_groups: usize) -> Self {
        Self {
            lf_global_done: false,
            remaining_lf: num_lf_groups,
            hf_global_done: false,
            completed_passes: vec![0; num_groups],
        }
    }

    /// Returns the number of passes that are fully completed across all groups.
    /// A pass is fully completed when all groups have decoded that pass.
    pub(super) fn num_completed_passes(&self) -> usize {
        self.completed_passes.iter().copied().min().unwrap_or(0) as usize
    }
}

impl CodestreamParser {
    pub(super) fn process_sections(
        &mut self,
        decode_options: &JxlDecoderOptions,
        output_buffers: &mut Option<&mut [JxlOutputBuffer<'_>]>,
        do_flush: bool,
        stop: &dyn enough::Stop,
        report: Option<&dyn how_far::Report>,
    ) -> Result<Option<usize>> {
        crate::error::check_stop(stop)?;
        let frame = self.frame.as_mut().unwrap();

        let output_profile = self
            .output_color_profile
            .as_ref()
            .expect("output_color_profile should be set before pipeline preparation");

        if do_flush && let Some(buf) = output_buffers {
            self.pixels_dirty |= frame.maybe_preview_lf_frame(
                self.pixel_format.as_ref().unwrap(),
                buf,
                None,
                output_profile,
            )?;
        }

        let frame_header = frame.header();

        // Dequeue ready sections.
        while self
            .sections
            .front()
            .is_some_and(|s| s.len <= self.ready_section_data)
        {
            let s = self.sections.pop_front().unwrap();
            self.ready_section_data -= s.len;

            match s.section {
                Section::LfGlobal => {
                    self.lf_global_section = Some(s);
                }
                Section::HfGlobal => {
                    self.hf_global_section = Some(s);
                }
                Section::Lf { .. } => {
                    self.lf_sections.push(s);
                }
                Section::Hf { group, pass } => {
                    self.hf_sections[group][pass] = Some(s);
                    self.candidate_hf_sections.insert(group);
                }
            }
        }

        let mut processed_section = false;
        let pixel_format = self.pixel_format.as_ref().unwrap();
        'process: {
            if frame_header.num_groups() == 1 && frame_header.passes.num_passes == 1 {
                // Single-group special case.
                let Some(sec) = self.lf_global_section.take() else {
                    break 'process;
                };
                assert!(self.sections.is_empty());
                let mut br = BitReader::new_padded(&sec.data, sec.len)?;
                frame.decode_lf_global(&mut br, stop)?;
                capture_first_vardct_quantizer(&mut self.first_vardct_quantizer, frame);
                frame.decode_lf_group(0, &mut br, stop)?;
                frame.decode_hf_global(&mut br, stop)?;
                frame.prepare_render_pipeline(
                    self.pixel_format.as_ref().unwrap(),
                    decode_options.cms.as_deref(),
                    self.embedded_color_profile
                        .as_ref()
                        .expect("embedded_color_profile should be set before pipeline preparation"),
                    output_profile,
                    stop,
                )?;
                frame.finalize_lf(stop)?;
                let visible_report = if self.process_without_output {
                    None
                } else {
                    report
                };
                self.pixels_dirty |= frame.decode_and_render_hf_groups(
                    output_buffers,
                    pixel_format,
                    vec![(0, vec![(0, br)])],
                    do_flush,
                    false,
                    output_profile,
                    stop,
                    visible_report,
                )?;
                processed_section = true;
            } else {
                #[cfg(feature = "std")]
                let section_timing = std::env::var("JXL_PHASE_TIMING").is_ok();
                #[cfg(not(feature = "std"))]
                let section_timing = false;
                let t0 = crate::util::clock::Instant::now();

                if let Some(lf_global) = self.lf_global_section.take() {
                    frame.decode_lf_global(
                        &mut BitReader::new_padded(&lf_global.data, lf_global.len)?,
                        stop,
                    )?;
                    capture_first_vardct_quantizer(&mut self.first_vardct_quantizer, frame);
                    self.section_state.lf_global_done = true;
                    processed_section = true;
                }

                if !self.section_state.lf_global_done {
                    break 'process;
                }

                let lf_global_dur = t0.elapsed();

                #[cfg(feature = "threads")]
                let use_parallel_lf = frame.decoder_state.parallel
                    && self.lf_sections.len() > 1
                    && rayon::current_num_threads() > 1;
                #[cfg(not(feature = "threads"))]
                let use_parallel_lf = false;

                // When VarDCT parallel and HF global section is ready, overlap LF group
                // decode with HF global parsing. decode_hf_global only depends on lf_global
                // (the LF Global section), not on LF group data — so both can run concurrently.
                // Skip tiny single-group frames where rayon wake/park cost exceeds decode time.
                #[cfg(feature = "threads")]
                let use_overlap = frame.decoder_state.parallel
                    && !self.lf_sections.is_empty()
                    && frame.header().encoding != crate::headers::frame_header::Encoding::Modular
                    && self.hf_global_section.is_some()
                    && rayon::current_num_threads() > 1
                    && (self.lf_sections.len() > 1
                        || frame.header().num_groups() > 1
                        || frame
                            .header()
                            .size_upsampled()
                            .0
                            .saturating_mul(frame.header().size_upsampled().1)
                            >= 262_144);

                #[cfg(not(feature = "threads"))]
                let use_overlap = false;

                if use_overlap {
                    #[cfg(feature = "threads")]
                    {
                        let lf_sections: Vec<_> = core::mem::take(&mut self.lf_sections);
                        let count = lf_sections.len();
                        let sections: Vec<(usize, Vec<u8>, usize)> = lf_sections
                            .into_iter()
                            .map(|s| {
                                let Section::Lf { group } = s.section else {
                                    unreachable!()
                                };
                                (group, s.data, s.len)
                            })
                            .collect();
                        let hf_sec = self.hf_global_section.take().unwrap();
                        frame.decode_lf_and_hf_global_parallel(
                            sections,
                            hf_sec.data,
                            hf_sec.len,
                            stop,
                        )?;
                        self.section_state.remaining_lf -= count;
                        self.section_state.hf_global_done = true;
                        processed_section = true;
                    }
                } else if use_parallel_lf {
                    #[cfg(feature = "threads")]
                    {
                        let lf_sections: Vec<_> = core::mem::take(&mut self.lf_sections);
                        let count = lf_sections.len();
                        let sections: Vec<(usize, Vec<u8>, usize)> = lf_sections
                            .into_iter()
                            .map(|s| {
                                let Section::Lf { group } = s.section else {
                                    unreachable!()
                                };
                                (group, s.data, s.len)
                            })
                            .collect();
                        if frame.header().encoding
                            == crate::headers::frame_header::Encoding::Modular
                        {
                            frame.decode_lf_groups_modular_parallel(sections, stop)?;
                        } else {
                            frame.decode_lf_groups_vardct_parallel(sections, stop)?;
                        }
                        self.section_state.remaining_lf -= count;
                        processed_section = true;
                    }
                } else {
                    for lf_section in self.lf_sections.drain(..) {
                        let Section::Lf { group } = lf_section.section else {
                            unreachable!()
                        };
                        frame.decode_lf_group(
                            group,
                            &mut BitReader::new_padded(&lf_section.data, lf_section.len)?,
                            stop,
                        )?;
                        processed_section = true;
                        self.section_state.remaining_lf -= 1;
                    }
                }

                if self.section_state.remaining_lf != 0 {
                    break 'process;
                }

                let lf_groups_dur = t0.elapsed().saturating_sub(lf_global_dur);

                let mut decode_hf_dur = core::time::Duration::ZERO;
                let mut pipeline_dur = core::time::Duration::ZERO;
                let mut finalize_lf_dur = core::time::Duration::ZERO;
                // If HF global was already decoded in the overlap path, skip decoding.
                // Otherwise decode it now (sequential path or no overlap).
                let hf_newly_done = if self.section_state.hf_global_done {
                    // Already decoded via overlap path
                    true
                } else if let Some(hf_global) = self.hf_global_section.take() {
                    let t = crate::util::clock::Instant::now();
                    frame.decode_hf_global(
                        &mut BitReader::new_padded(&hf_global.data, hf_global.len)?,
                        stop,
                    )?;
                    decode_hf_dur = t.elapsed();
                    self.section_state.hf_global_done = true;
                    processed_section = true;
                    true
                } else {
                    false
                };
                if hf_newly_done && frame.render_pipeline_not_ready() {
                    let t = crate::util::clock::Instant::now();

                    #[cfg(feature = "threads")]
                    {
                        frame.prepare_render_pipeline(
                            self.pixel_format.as_ref().unwrap(),
                            decode_options.cms.as_deref(),
                            self.embedded_color_profile.as_ref().expect(
                                "embedded_color_profile should be set before pipeline preparation",
                            ),
                            self.output_color_profile.as_ref().expect(
                                "output_color_profile should be set before pipeline preparation",
                            ),
                            stop,
                        )?;
                        pipeline_dur = t.elapsed();

                        let t = crate::util::clock::Instant::now();
                        frame.finalize_lf(stop)?;
                        finalize_lf_dur = t.elapsed();
                    }

                    #[cfg(not(feature = "threads"))]
                    {
                        frame.prepare_render_pipeline(
                            self.pixel_format.as_ref().unwrap(),
                            decode_options.cms.as_deref(),
                            self.embedded_color_profile.as_ref().expect(
                                "embedded_color_profile should be set before pipeline preparation",
                            ),
                            self.output_color_profile.as_ref().expect(
                                "output_color_profile should be set before pipeline preparation",
                            ),
                            stop,
                        )?;
                        pipeline_dur = t.elapsed();

                        let t = crate::util::clock::Instant::now();
                        frame.finalize_lf(stop)?;
                        finalize_lf_dur = t.elapsed();
                    }
                }
                if !self.section_state.hf_global_done {
                    break 'process;
                }

                #[cfg(feature = "threads")]
                let parallel_streaming = decode_options.parallel
                    && decode_options.streaming_mode == crate::api::StreamingMode::ParallelBatches
                    && !do_flush
                    && frame.header().num_groups() > 1
                    && frame.header().passes.num_passes == 1;
                #[cfg(not(feature = "threads"))]
                let parallel_streaming = false;

                #[cfg(feature = "threads")]
                if parallel_streaming && !self.sections.is_empty() {
                    let batch_target = (rayon::current_num_threads() * 2).max(2);
                    if self.candidate_hf_sections.len() < batch_target {
                        break 'process;
                    }
                }

                let prep_start = crate::util::clock::Instant::now();
                let mut group_readers = vec![];
                let mut processed_groups = vec![];

                let mut check_group = |g: usize| -> Result<()> {
                    let mut sections = vec![];
                    for (pass, grp) in self.hf_sections[g]
                        .iter()
                        .enumerate()
                        .skip(self.section_state.completed_passes[g] as usize)
                    {
                        let Some(s) = &grp else {
                            break;
                        };
                        self.section_state.completed_passes[g] += 1;
                        sections.push((pass, BitReader::new_padded(&s.data, s.len)?));
                    }
                    if !sections.is_empty() {
                        group_readers.push((g, sections));
                        processed_groups.push(g);
                    }
                    Ok(())
                };

                if self.candidate_hf_sections.len() * 4 < self.hf_sections.len() {
                    for g in core::mem::take(&mut self.candidate_hf_sections) {
                        check_group(g)?;
                    }
                    // Processing sections in order is more efficient because it lets us flush
                    // the pipeline faster.
                    group_readers.sort_by_key(|x| x.0);
                } else {
                    for g in 0..self.hf_sections.len() {
                        if self.candidate_hf_sections.contains(&g) {
                            check_group(g)?;
                        }
                    }
                    self.candidate_hf_sections.clear();
                }
                let prep_dur = prep_start.elapsed();

                #[cfg(feature = "std")]
                if section_timing {
                    eprintln!(
                        "[JXL_SECTION_TIMING] lf_global: {:.2}ms | lf_groups: {:.2}ms | \
                         decode_hf: {:.2}ms | pipeline: {:.2}ms | finalize_lf: {:.2}ms | \
                         hf_prep: {:.2}ms | total: {:.2}ms",
                        lf_global_dur.as_secs_f64() * 1000.0,
                        lf_groups_dur.as_secs_f64() * 1000.0,
                        decode_hf_dur.as_secs_f64() * 1000.0,
                        pipeline_dur.as_secs_f64() * 1000.0,
                        finalize_lf_dur.as_secs_f64() * 1000.0,
                        prep_dur.as_secs_f64() * 1000.0,
                        t0.elapsed().as_secs_f64() * 1000.0,
                    );
                }
                #[cfg(not(feature = "std"))]
                let _ = (
                    section_timing,
                    lf_global_dur,
                    lf_groups_dur,
                    decode_hf_dur,
                    pipeline_dur,
                    finalize_lf_dur,
                    prep_dur,
                    t0,
                );

                let visible_report = if self.process_without_output {
                    None
                } else {
                    report
                };
                self.pixels_dirty |= frame.decode_and_render_hf_groups(
                    output_buffers,
                    pixel_format,
                    group_readers,
                    do_flush,
                    parallel_streaming,
                    output_profile,
                    stop,
                    visible_report,
                )?;

                for g in processed_groups.into_iter() {
                    for i in 0..self.section_state.completed_passes[g] {
                        self.hf_sections[g][i as usize] = None;
                    }
                    processed_section = true;
                }
            }
        }

        if !processed_section {
            let data_for_next_section =
                self.sections.front().unwrap().len - self.ready_section_data;
            return Ok(Some(data_for_next_section));
        }

        // Frame is not yet complete.
        if !self.sections.is_empty() {
            return Ok(None);
        }

        #[cfg(test)]
        {
            self.frame_callback.as_mut().map_or(Ok(()), |cb| {
                cb(self.frame.as_ref().unwrap(), self.decoded_frames)
            })?;
            self.decoded_frames += 1;
        }

        // Check if this might be a preview frame (skipped frame with preview enabled)
        let has_preview = self
            .basic_info
            .as_ref()
            .is_some_and(|info| info.preview_size.is_some());
        let might_be_preview = self.process_without_output && has_preview;

        // Build JPEG reconstruction data if we have JBRD (while the frame's
        // coefficients are still alive — finalize() consumes them next). The
        // EXIF/XMP APPn payloads and the final bytes are produced lazily in
        // take_jpeg_reconstruction, once the trailing container boxes have
        // parsed. Reconstruction failure is non-fatal; normal decode continues.
        #[cfg(feature = "jpeg")]
        if let Some(jbrd_data) = &self.jbrd_data
            && let Some(frame) = &self.frame
        {
            match frame.jpeg_reconstruct(jbrd_data) {
                Ok(jpeg_data) => self.jpeg_recon = Some(jpeg_data),
                Err(error) => self.jpeg_recon_error = Some(error.decompose().0),
            }
        }

        let decoder_state = self.frame.take().unwrap().finalize()?;
        // Preview frame has is_last=true but the main frame follows: the
        // helper recreates the decoder state from the saved file header,
        // routing every option through `apply_decoder_options`
        // (libjxl/jxl-rs #743, f1514f1) so high_precision, premultiply,
        // parallel, memory_tracker and embedded_color_profile survive.
        self.install_decoder_state_after_frame(decoder_state, might_be_preview, decode_options);
        Ok(None)
    }
}
