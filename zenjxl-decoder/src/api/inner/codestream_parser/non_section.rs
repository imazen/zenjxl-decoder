// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#[cfg(not(feature = "std"))]
use alloc::borrow::ToOwned;
use alloc::{vec, vec::Vec};
use whereat::at;

use super::SECTION_PADDING;

use crate::{
    api::{
        Endianness, JxlBasicInfo, JxlBitDepth, JxlColorEncoding, JxlColorProfile, JxlColorType,
        JxlDataFormat, JxlDecoderOptions, JxlExtraChannel, JxlPixelFormat,
        inner::codestream_parser::SectionState,
    },
    bit_reader::BitReader,
    error::{Error, Result},
    frame::{DecoderState, Frame, Section},
    headers::{
        FileHeader, JxlHeader, Orientation, color_encoding::ColorSpace,
        encodings::UnconditionalCoder, extra_channels::ExtraChannel, frame_header::FrameHeader,
        toc::IncrementalTocReader,
    },
    icc::IncrementalIccReader,
    util::{MemoryGuard, MemoryTracker},
};

use super::{CodestreamParser, SectionBuffer};
use crate::api::ToneMapping;

/// Populate a freshly constructed [`DecoderState`] with per-run settings pulled
/// from [`JxlDecoderOptions`] and the previously parsed embedded color profile.
///
/// Ported from libjxl/jxl-rs #743 (f1514f1): upstream centralized this plumbing
/// in `DecoderState::new(file_header, &options)` to guarantee both the primary
/// creation path and the preview-frame recovery path populate identical fields.
/// In our tree we keep the old two-argument constructor (because our
/// `DecoderState` has several imazen-only fields) and centralize the plumbing
/// via this helper instead. Both call sites in `non_section.rs` and
/// `sections.rs` MUST go through this function so that options set on the
/// initial state are preserved after a preview-frame-triggered recreate.
pub(super) fn apply_decoder_options(
    state: &mut DecoderState,
    decode_options: &JxlDecoderOptions,
    embedded_color_profile: &Option<JxlColorProfile>,
    memory_tracker: &MemoryTracker,
) {
    state.render_spotcolors = decode_options.render_spot_colors;
    state.coalescing = decode_options.coalescing;
    state.high_precision = decode_options.high_precision;
    state.premultiply_output = decode_options.premultiply_output;
    state.dither_u8 = decode_options.dither_u8;
    state.adjust_orientation = decode_options.adjust_orientation;
    state.desired_intensity_target = decode_options.desired_intensity_target;
    state.embedded_color_profile = embedded_color_profile.clone();
    state.limits = decode_options
        .limits
        .for_stream(state.file_header.image_metadata.animation.is_some());
    state.memory_tracker = memory_tracker.clone();
    state.parallel = decode_options.parallel;
    state.scan_only = decode_options.scan_frames_only;
}

/// Whether `frame_header` describes progressive content for the purposes of the
/// [`JxlDecoderOptions::reject_progressive`](crate::api::JxlDecoderOptions::reject_progressive)
/// gate.
///
/// A frame is progressive when it is multi-pass (`num_passes > 1`) or it is an
/// `LFFrame` (a low-frequency pre-pass referenced by a later frame). Patch/blend
/// dictionary frames (`ReferenceOnly`) and `SkipProgressive` frames are
/// explicitly **excluded** — real fixtures legitimately begin with a
/// `ReferenceOnly` frame, and `SkipProgressive` frames are themselves the
/// non-progressive variant — so neither trips the gate.
fn frame_is_progressive(frame_header: &FrameHeader) -> bool {
    use crate::headers::frame_header::FrameType;
    match frame_header.frame_type {
        FrameType::ReferenceOnly | FrameType::SkipProgressive => false,
        FrameType::LFFrame => true,
        FrameType::RegularFrame => frame_header.passes.num_passes > 1,
    }
}

fn check_frame_duration(
    level: crate::api::JxlCodestreamLevel,
    animation: Option<&crate::headers::Animation>,
    duration: u32,
) -> Result<()> {
    if level == crate::api::JxlCodestreamLevel::Level5
        && duration != 0
        && let Some(animation) = animation
        && (duration as u128) * (animation.tps_denominator as u128) * 120
            < animation.tps_numerator as u128
    {
        // Both factors are u32, so their product fits in u64. The header
        // coders guarantee a positive denominator. Round up for the error
        // report; the comparison above retains the exact rational boundary.
        let denominator = (duration as u64) * (animation.tps_denominator as u64);
        return Err(at!(Error::LimitExceeded {
            resource: "frame rate",
            actual: (animation.tps_numerator as u64).div_ceil(denominator),
            limit: 120,
        }));
    }
    Ok(())
}

fn next_zero_duration_pixels(
    previous: u64,
    area: u64,
    duration: u32,
    level: crate::api::JxlCodestreamLevel,
) -> Result<u64> {
    // Level 10 has no cumulative cap; avoid creating an accidental u64 cap.
    if duration != 0 || level == crate::api::JxlCodestreamLevel::Level10 {
        return Ok(0);
    }
    let next = previous.saturating_add(area);
    if next > 1 << 28 {
        return Err(at!(Error::LimitExceeded {
            resource: "zero-duration frame pixels",
            actual: next,
            limit: 1 << 28,
        }));
    }
    Ok(next)
}

fn check_size_limit(
    limits: &crate::api::JxlDecoderLimits,
    (xs, ys): (usize, usize),
    num_ec: usize,
) -> Result<()> {
    check_level_size(limits.max_codestream_level, (xs, ys))?;
    // Check max_pixels from new limits API
    let total_pixels = xs.saturating_mul(ys);
    if let Some(limit) = limits.max_pixels
        && total_pixels > limit
    {
        return Err(at!(Error::LimitExceeded {
            resource: "pixels",
            actual: total_pixels as u64,
            limit: limit as u64,
        }));
    }
    // Check extra channels limit
    if let Some(limit) = limits.max_extra_channels
        && num_ec > limit
    {
        return Err(at!(Error::LimitExceeded {
            resource: "extra_channels",
            actual: num_ec as u64,
            limit: limit as u64,
        }));
    }
    let level_limit = limits.max_codestream_level.max_extra_channels();
    if num_ec > level_limit {
        return Err(at!(Error::LimitExceeded {
            resource: "extra_channels",
            actual: num_ec as u64,
            limit: level_limit as u64,
        }));
    }
    Ok(())
}

fn check_dimensions([width, height]: [usize; 2], max: u64) -> Result<()> {
    for dimension in [width, height] {
        if dimension as u64 > max {
            return Err(at!(Error::ImageDimensionTooLarge(dimension as u64)));
        }
    }
    Ok(())
}

fn check_level_size(level: crate::api::JxlCodestreamLevel, (xs, ys): (usize, usize)) -> Result<()> {
    check_dimensions([xs, ys], level.max_dimension())?;
    if (xs as u64) * (ys as u64) > level.max_area() {
        return Err(at!(Error::ImageSizeTooLarge(xs, ys)));
    }
    Ok(())
}

fn check_sample_precision(
    limits: &crate::api::JxlDecoderLimits,
    metadata: &crate::headers::ImageMetadata,
) -> Result<()> {
    let level = limits.max_codestream_level;
    for depth in core::iter::once(metadata.bit_depth)
        .chain(metadata.extra_channel_info.iter().map(|ec| ec.bit_depth()))
    {
        if depth.bits_per_sample() > level.max_bits_per_sample() {
            return Err(at!(Error::LimitExceeded {
                resource: "bits_per_sample",
                actual: depth.bits_per_sample() as u64,
                limit: level.max_bits_per_sample() as u64,
            }));
        }
    }
    if level == crate::api::JxlCodestreamLevel::Level5 {
        if !metadata.modular_16bit_sufficient {
            return Err(at!(Error::LimitExceeded {
                resource: "modular buffer bits",
                actual: 32,
                limit: 16,
            }));
        }
        let black_channels = metadata
            .extra_channel_info
            .iter()
            .filter(|ec| ec.ec_type == ExtraChannel::Black)
            .count();
        if black_channels != 0 {
            return Err(at!(Error::LimitExceeded {
                resource: "Black extra channels",
                actual: black_channels as u64,
                limit: 0,
            }));
        }
    }
    Ok(())
}

fn check_profile_channels(
    metadata: &crate::headers::ImageMetadata,
    profile: &JxlColorProfile,
) -> Result<()> {
    if metadata.color_encoding.want_icc {
        let gray = metadata.color_encoding.color_space == ColorSpace::Gray;
        let black = metadata
            .extra_channel_info
            .iter()
            .any(|ec| ec.ec_type == ExtraChannel::Black);
        if gray != (profile.channels() == 1) || black != profile.is_cmyk() {
            return Err(at!(Error::InvalidColorEncoding));
        }
    }
    Ok(())
}

impl CodestreamParser {
    #[cold]
    pub(super) fn process_non_section(
        &mut self,
        decode_options: &JxlDecoderOptions,
        stop: &dyn enough::Stop,
    ) -> Result<()> {
        crate::error::check_stop(stop)?;
        if self.decoder_state.is_none() && self.file_header.is_none() {
            // We don't have a file header yet. Try parsing that.
            let mut br = BitReader::new(&self.non_section_buf);
            br.skip_bits(self.non_section_bit_offset as usize)?;
            let file_header = FileHeader::read(&mut br)?;
            let data = &file_header.image_metadata;
            let limits = decode_options.limits.for_stream(data.animation.is_some());
            check_sample_precision(&limits, data)?;
            let xsize = file_header.size.xsize() as usize;
            let ysize = file_header.size.ysize() as usize;
            let preview_size = data
                .preview
                .as_ref()
                .map(|p| (p.xsize() as usize, p.ysize() as usize));
            for (width, height) in core::iter::once((xsize, ysize)).chain(preview_size) {
                if limits.has_bounded_level10() {
                    let limit = crate::api::JxlCodestreamLevel::Level5.max_dimension();
                    for (resource, actual) in [("width", width as u64), ("height", height as u64)] {
                        if actual > limit {
                            return Err(at!(Error::LimitExceeded {
                                resource,
                                actual,
                                limit
                            }));
                        }
                    }
                }
                check_size_limit(&limits, (width, height), data.extra_channel_info.len())?;
            }
            self.animation = data.animation.clone();
            // The stored (coded) dimensions, before orientation is applied.
            let coded_size = (xsize, ysize);
            // The display dimensions, after the stored orientation is applied.
            let display_size = if data.orientation.is_transposing() {
                (ysize, xsize)
            } else {
                (xsize, ysize)
            };
            // When `adjust_orientation` is set (the default), the save stage
            // bakes the stored orientation into the output: emitted pixels are
            // upright (display dims, residual orientation Identity). When it is
            // cleared (Preserve mode), pixels are emitted in their stored
            // orientation (coded dims, residual orientation = stored), and the
            // caller bakes it later. `intrinsic_orientation` always reports the
            // stored value so re-encoders can re-tag correctly. The render
            // pipeline's save-stage gating in `build_render_pipeline` mirrors
            // this exactly via `DecoderState::adjust_orientation`.
            let (output_size, residual_orientation) = if decode_options.adjust_orientation {
                (display_size, Orientation::Identity)
            } else {
                (coded_size, data.orientation)
            };
            self.basic_info = Some(JxlBasicInfo {
                size: output_size,
                coded_size,
                bit_depth: if data.bit_depth.floating_point_sample() {
                    JxlBitDepth::Float {
                        bits_per_sample: data.bit_depth.bits_per_sample(),
                        exponent_bits_per_sample: data.bit_depth.exponent_bits_per_sample(),
                    }
                } else {
                    JxlBitDepth::Int {
                        bits_per_sample: data.bit_depth.bits_per_sample(),
                    }
                },
                orientation: residual_orientation,
                intrinsic_orientation: data.orientation,
                extra_channels: data
                    .extra_channel_info
                    .iter()
                    .map(|info| JxlExtraChannel {
                        ec_type: info.ec_type,
                        alpha_associated: info.alpha_associated(),
                        bits_per_sample: info.bit_depth().bits_per_sample(),
                        name: info.name().to_owned(),
                        dim_shift: info.dim_shift(),
                    })
                    .collect(),
                animation: data
                    .animation
                    .as_ref()
                    .map(|anim| crate::api::JxlAnimation {
                        tps_numerator: anim.tps_numerator,
                        tps_denominator: anim.tps_denominator,
                        num_loops: anim.num_loops,
                        have_timecodes: anim.have_timecodes,
                    }),
                uses_original_profile: !data.xyb_encoded,
                tone_mapping: ToneMapping {
                    intensity_target: data.tone_mapping.intensity_target,
                    min_nits: data.tone_mapping.min_nits,
                    relative_to_max_display: data.tone_mapping.relative_to_max_display,
                    linear_below: data.tone_mapping.linear_below,
                },
                preview_size,
                intrinsic_size: data
                    .intrinsic_size
                    .as_ref()
                    .map(|s| (s.xsize() as usize, s.ysize() as usize)),
            });
            self.file_header = Some(file_header);
            let bits = br.total_bits_read();
            self.non_section_buf.consume(bits / 8);
            self.non_section_bit_offset = (bits % 8) as u8;
        }

        if self.decoder_state.is_none() && self.embedded_color_profile.is_none() {
            let file_header = self.file_header.as_ref().unwrap();

            // Parse (or extract from file header) the ICC profile.
            let mut br = BitReader::new(&self.non_section_buf);
            br.skip_bits(self.non_section_bit_offset as usize)?;
            let embedded_color_profile = if file_header.image_metadata.color_encoding.want_icc {
                if self.icc_parser.is_none() {
                    let limits = decode_options
                        .limits
                        .for_stream(file_header.image_metadata.animation.is_some());
                    let output_limit = limits.max_codestream_level.max_icc_output_size();
                    self.icc_parser = Some(IncrementalIccReader::new_with_output_limit(
                        &mut br,
                        limits.max_icc_size,
                        output_limit.min(limits.max_icc_size.unwrap_or(output_limit)),
                    )?);
                }
                let icc_parser = self.icc_parser.as_mut().unwrap();
                let mut bits = br.total_bits_read();
                let live_stop = stop.live();
                for i in 0..icc_parser.remaining() {
                    if i & 0xFFF == 0
                        && let Some(live) = live_stop
                    {
                        crate::error::check_stop(live)?;
                    }
                    match icc_parser.read_one(&mut br) {
                        Ok(()) => bits = br.total_bits_read(),
                        Err(e) if matches!(e.error(), Error::OutOfBounds(_)) => {
                            let &Error::OutOfBounds(c) = e.error() else {
                                unreachable!()
                            };
                            self.non_section_buf.consume(bits / 8);
                            self.non_section_bit_offset = (bits % 8) as u8;
                            // LZ77 can produce many remaining ICC bytes from a
                            // few coded bits. Only request the actual deficit;
                            // a one-bit-per-byte estimate can exceed the entire
                            // valid codestream and prevent the final retry.
                            return Err(at!(Error::OutOfBounds(c)));
                        }
                        Err(e) => return Err(e),
                    }
                }
                let icc_result = self.icc_parser.take().unwrap().finalize(&mut br);
                self.non_section_buf.consume(bits / 8);
                self.non_section_bit_offset = (bits % 8) as u8;
                JxlColorProfile::Icc(icc_result?)
            } else {
                JxlColorProfile::Simple(JxlColorEncoding::from_internal(
                    &file_header.image_metadata.color_encoding,
                )?)
            };
            check_profile_channels(&file_header.image_metadata, &embedded_color_profile)?;
            self.embedded_color_profile = Some(embedded_color_profile.clone());

            let xyb_encoded = file_header.image_metadata.xyb_encoded;
            let is_gray = file_header.image_metadata.color_encoding.color_space == ColorSpace::Gray;
            self.xyb_encoded = xyb_encoded;
            self.is_gray = is_gray;

            // Only set default pixel_format if not already configured (e.g. via rewind)
            if self.pixel_format.is_none() {
                self.pixel_format = Some(JxlPixelFormat {
                    color_type: if is_gray {
                        JxlColorType::Grayscale
                    } else {
                        JxlColorType::Rgb
                    },
                    color_data_format: Some(JxlDataFormat::F32 {
                        endianness: Endianness::native(),
                    }),
                    extra_channel_format: vec![
                        Some(JxlDataFormat::F32 {
                            endianness: Endianness::native()
                        });
                        file_header.image_metadata.extra_channel_info.len()
                    ],
                });
            }

            if let Some(user_profile) = &self.output_color_profile {
                // Validate user's output color profile choice (libjxl compatibility)
                // For non-XYB without CMS: only same encoding as embedded is allowed
                if !xyb_encoded
                    && decode_options.cms.is_none()
                    && *user_profile != embedded_color_profile
                {
                    return Err(at!(Error::NonXybOutputNoCMS));
                }
            } else {
                self.update_default_output_color_profile(decode_options.coalescing);
            }

            let mut br = BitReader::new(&self.non_section_buf);
            br.skip_bits(self.non_section_bit_offset as usize)?;
            br.jump_to_byte_boundary()?;
            self.non_section_buf.consume(br.total_bits_read() / 8);

            // We now have image information.
            let file_header = self.file_header.take().unwrap();
            self.image_file_header = Some(file_header.clone());
            let mut decoder_state = DecoderState::new(file_header);
            apply_decoder_options(
                &mut decoder_state,
                decode_options,
                &self.embedded_color_profile,
                &self.memory_tracker,
            );
            self.decoder_state = Some(decoder_state);
            // Reset bit offset to 0 since we've consumed everything up to a byte boundary
            self.non_section_bit_offset = 0;
            return Ok(());
        }

        let decoder_state = self.decoder_state.as_mut().unwrap();

        if self.frame_header.is_none() {
            crate::error::check_stop(stop)?;
            let limits = &decoder_state.limits;
            let next_header = self
                .parsed_frame_headers
                .checked_add(1)
                .ok_or_else(|| at!(Error::ArithmeticOverflow))?;
            if let Some(limit) = limits.max_frame_headers
                && next_header > limit
            {
                return Err(at!(Error::LimitExceeded {
                    resource: "frame_headers",
                    actual: next_header,
                    limit,
                }));
            }
            // We don't have a frame header yet. Try parsing that.
            let mut br = BitReader::new(&self.non_section_buf);
            br.skip_bits(self.non_section_bit_offset as usize)?;

            // For preview frames, use the preview dimensions instead of main image dimensions
            let nonserialized = if !self.preview_done {
                decoder_state
                    .file_header
                    .preview_frame_header_nonserialized()
                    .unwrap_or_else(|| decoder_state.file_header.frame_header_nonserialized())
            } else {
                decoder_state.file_header.frame_header_nonserialized()
            };

            let mut frame_header = FrameHeader::read_unconditional(&(), &mut br, &nonserialized)?;
            // Do not recharge an incomplete-input retry. A successfully parsed
            // header remains charged even if later validation or allocation fails.
            self.parsed_frame_headers = next_header;
            frame_header.postprocess(&nonserialized);
            // Raw output exposes regular layers; helper and reference
            // frames remain internal.
            if !decode_options.coalescing
                && frame_header.frame_type
                    == crate::headers::frame_header::FrameType::SkipProgressive
            {
                return Err(at!(Error::UncoalescedOutputRequirement(
                    "regular frame layers"
                )));
            }
            // The frame is rendered at its upsampled size (up to 8x per axis),
            // so that is what the pixel limit must bound. Upstream jxl-rs c07c7d5.
            check_level_size(
                limits.max_codestream_level,
                (frame_header.width as usize, frame_header.height as usize),
            )?;
            check_size_limit(
                limits,
                frame_header.size_upsampled(),
                frame_header.num_extra_channels as usize,
            )?;
            check_frame_duration(
                limits.max_codestream_level,
                self.animation.as_ref(),
                frame_header.duration,
            )?;
            let is_preview_frame = !self.preview_done
                && self
                    .basic_info
                    .as_ref()
                    .is_some_and(|info| info.preview_size.is_some());
            if !is_preview_frame {
                self.zero_duration_pixels = next_zero_duration_pixels(
                    self.zero_duration_pixels,
                    frame_header.width as u64 * frame_header.height as u64,
                    frame_header.duration,
                    limits.max_codestream_level,
                )?;
            }

            // Reject progressive content before decoding any of its passes, when
            // the caller's policy forbids it. The preview frame (parsed while
            // `!self.preview_done` and the codestream declares a preview) is
            // skipped so a previewable image is not rejected for its preview;
            // the first *real* (non-preview) frame is then checked. Because
            // `frame_is_progressive` excludes `ReferenceOnly` dictionary frames,
            // a codestream that opens with a patch/blend dictionary frame is not
            // rejected for that frame — the gate catches the main frame that
            // follows it.
            if decode_options.reject_progressive
                && !is_preview_frame
                && frame_is_progressive(&frame_header)
            {
                return Err(at!(Error::ProgressiveRejected));
            }

            // Initialize storage buffers for available sections.
            self.lf_global_section = None;
            self.lf_sections.clear();
            self.hf_global_section = None;
            // The per-group section table is allocated once the TOC has been
            // read (see below): `num_groups()` comes from the untrusted header.
            self.hf_sections = Vec::new();
            self.hf_sections_memory = None;
            self.candidate_hf_sections.clear();

            self.frame_header = Some(frame_header);
            let bits = br.total_bits_read();
            self.non_section_buf.consume(bits / 8);
            self.non_section_bit_offset = (bits % 8) as u8;
        }

        let toc = {
            let mut br = BitReader::new(&self.non_section_buf);
            br.skip_bits(self.non_section_bit_offset as usize)?;
            if self.toc_parser.is_none() {
                let num_toc_entries = self.frame_header.as_ref().unwrap().num_toc_entries();
                self.toc_parser = Some(IncrementalTocReader::new(num_toc_entries as u32, &mut br)?);
            }

            let toc_parser = self.toc_parser.as_mut().unwrap();
            let mut bits = br.total_bits_read();
            while !toc_parser.is_complete() {
                match toc_parser.read_step(&mut br) {
                    Ok(()) => bits = br.total_bits_read(),
                    Err(e) if matches!(e.error(), Error::OutOfBounds(_)) => {
                        let &Error::OutOfBounds(c) = e.error() else {
                            unreachable!()
                        };
                        self.non_section_buf.consume(bits / 8);
                        self.non_section_bit_offset = (bits % 8) as u8;
                        // Report exactly what this step is missing. Padding it
                        // by 2 bytes per remaining TOC entry made the refill loop
                        // wait for bytes the TOC does not need, stalling valid
                        // files at the frame header. Upstream jxl-rs 00c67ce.
                        return Err(at!(Error::OutOfBounds(c)));
                    }
                    Err(e) => return Err(e),
                }
            }
            br.jump_to_byte_boundary()?;

            bits = br.total_bits_read();
            self.non_section_buf.consume(bits / 8);
            self.non_section_bit_offset = (bits % 8) as u8;
            self.toc_parser.take().unwrap().finalize()
        };

        // Save file_header before creating frame (for preview frame recovery)
        self.saved_file_header = self.decoder_state.as_ref().map(|ds| ds.file_header.clone());

        let frame = Frame::from_header_and_toc(
            self.frame_header.take().unwrap(),
            toc,
            self.decoder_state.take().unwrap(),
        )?;

        // Use fallible allocation: `num_groups()` is derived from the
        // (untrusted) frame header dimensions and can be astronomically
        // large for malformed inputs. Avoid aborting the process on OOM and
        // return a recoverable error instead. (port libjxl/jxl-rs#774,
        // fixes #770.) A header-only scan never stores sections, so it skips
        // the table.
        if !decode_options.scan_frames_only {
            let (table, guard) = allocate_hf_sections(
                frame.header().num_groups(),
                frame.header().passes.num_passes as usize,
                &frame.decoder_state.memory_tracker,
            )?;
            self.hf_sections = table;
            self.hf_sections_memory = Some(guard);
        }

        let mut sections: Vec<_> = frame
            .toc()
            .entries
            .iter()
            .map(|x| SectionBuffer {
                len: *x as usize,
                data: vec![],
                section: Section::LfGlobal, // will be fixed later
            })
            .collect();

        let order = if frame.toc().permuted {
            frame.toc().permutation.0.clone()
        } else {
            (0..sections.len() as u32).collect()
        };

        if sections.len() > 1 {
            let base_sections = [Section::LfGlobal, Section::HfGlobal];
            let lf_sections = (0..frame.header().num_lf_groups()).map(|x| Section::Lf { group: x });
            let hf_sections = (0..frame.header().passes.num_passes).flat_map(|p| {
                (0..frame.header().num_groups()).map(move |g| Section::Hf {
                    group: g,
                    pass: p as usize,
                })
            });

            for section in base_sections
                .into_iter()
                .chain(lf_sections)
                .chain(hf_sections)
            {
                sections[order[frame.get_section_idx(section)] as usize].section = section;
            }
        }

        self.sections = sections.into_iter().collect();
        self.ready_section_data = 0;

        // Move data from the pre-section buffer into the sections. Only as
        // much of each section as the pre-section buffer can fill is
        // allocated: the TOC-declared length is untrusted (jxl-rs #856). A
        // section that is completed here gets its final padded size, so
        // BitReader::refill() always takes the fast 8-byte read path.
        for buf in self.sections.iter_mut() {
            let buffered = self.non_section_buf.len();
            if buffered == 0 {
                break;
            }
            let readable = buf.len.min(buffered);
            let target = if readable == buf.len {
                buf.len + SECTION_PADDING
            } else {
                readable
            };
            let mut data = Vec::new();
            data.try_reserve_exact(target)
                .map_err(|e| at!(Error::from(e)))?;
            data.resize(target, 0);
            buf.data = data;
            self.ready_section_data += self.non_section_buf.take(&mut [&mut buf.data[..readable]]);
        }

        self.section_state =
            SectionState::new(frame.header().num_lf_groups(), frame.header().num_groups());

        self.frame = Some(frame);

        Ok(())
    }
}

#[cfg(test)]
mod conformance_limit_tests {
    use super::*;
    use crate::api::{JxlCodestreamLevel, JxlDecoderLimits};

    #[test]
    fn wire_black_channel_requires_level10() {
        let data = crate::util::test::fixture_bytes("conformance_test_images/cmyk_layers.jxl");
        let limits = JxlDecoderLimits::unlimited();
        let header = crate::api::read_header_with(&data, limits.clone()).unwrap();
        assert!(header.embedded_profile.is_cmyk());
        let error = crate::api::read_header_with(
            &data,
            limits.with_max_codestream_level(JxlCodestreamLevel::Level5),
        )
        .expect_err("Black requires Level 10");
        assert!(
            matches!(
                error.error(),
                Error::LimitExceeded {
                    resource: "Black extra channels",
                    actual: 1,
                    limit: 0,
                }
            ),
            "{error:?}"
        );
    }

    /// ISO/IEC 18181-1 Annex M, Table M.1: `modular_16bit_buffers` is `true`
    /// at Level 5 and `true or false` at Level 10, and a codestream without a
    /// level signal is assumed to conform to Level 5.
    ///
    /// libjxl/conformance lists both streams in `main_level5.txt`, but both
    /// clear the flag. `spot` carries a `jxll` box signalling Level 10;
    /// `mul_no_extra_channels` is a bare codestream (assumed Level 5). Both
    /// must be refused at Level 5 and accepted at Level 10.
    #[test]
    fn upstream_level5_listed_streams_without_16bit_buffers_require_level10() {
        let spot = crate::util::test::fixture_bytes("conformance_test_images/spot.jxl");
        let mul = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/testdata/jxlrs-858/mul_no_extra_channels.jxl"),
        )
        .unwrap();
        // spot: ISOBMFF container whose `jxll` box (after JXL and ftyp) says 10.
        assert_eq!(&spot[4..8], b"JXL ");
        assert_eq!(&spot[36..40], b"jxll");
        assert_eq!(spot[40], 10);
        // mul_no_extra_channels: bare codestream, no level signal.
        assert_eq!(&mul[..2], &[0xff, 0x0a]);

        for (name, data) in [("spot", &spot), ("mul_no_extra_channels", &mul)] {
            let level10 = JxlDecoderLimits::unlimited();
            crate::api::read_header_with(data, level10.clone())
                .unwrap_or_else(|e| panic!("{name}: Level 10 header: {e:?}"));
            let error = crate::api::read_header_with(
                data,
                level10.with_max_codestream_level(JxlCodestreamLevel::Level5),
            )
            .err()
            .unwrap_or_else(|| panic!("{name}: Level 5 must refuse modular_16bit_buffers=false"));
            assert!(
                matches!(
                    error.error(),
                    Error::LimitExceeded {
                        resource: "modular buffer bits",
                        actual: 32,
                        limit: 16,
                    }
                ),
                "{name}: {error:?}"
            );
        }
    }

    #[test]
    fn black_channel_requires_cmyk_icc_and_gray_flag_matches_profile() {
        use crate::headers::color_encoding::ColorSpace;
        let data = crate::util::test::fixture_bytes("conformance_test_images/cmyk_layers.jxl");
        let header = crate::api::read_header_with(&data, JxlDecoderLimits::unlimited()).unwrap();
        let codestream = crate::container::ContainerParser::collect_codestream(&data).unwrap();
        let file = FileHeader::read(&mut BitReader::new(&codestream)).unwrap();
        let mut metadata = file.image_metadata;
        check_profile_channels(&metadata, &header.embedded_profile).unwrap();
        let rgb = JxlColorProfile::Icc(
            JxlColorEncoding::srgb(false)
                .maybe_create_profile()
                .unwrap()
                .unwrap(),
        );
        assert!(check_profile_channels(&metadata, &rgb).is_err());
        metadata.extra_channel_info.clear();
        assert!(check_profile_channels(&metadata, &header.embedded_profile).is_err());
        check_profile_channels(&metadata, &rgb).unwrap();
        let gray = JxlColorProfile::Icc(
            JxlColorEncoding::srgb(true)
                .maybe_create_profile()
                .unwrap()
                .unwrap(),
        );
        assert!(check_profile_channels(&metadata, &gray).is_err());
        metadata.color_encoding.color_space = ColorSpace::Gray;
        check_profile_channels(&metadata, &gray).unwrap();
        assert!(check_profile_channels(&metadata, &rgb).is_err());
    }

    #[test]
    fn wire_black_without_icc_is_rejected_at_header() {
        let bytes = crate::util::test::pack_bits(&[
            (0x0aff, 16),
            (0, 1),
            (0, 2),
            (0, 9),
            (1, 3), // 1x1
            (0, 1),
            (0, 1), // explicit metadata, no extra fields
            (0, 1),
            (0, 2),
            (1, 1), // u8, 16-bit modular buffers
            (1, 2), // one extra channel
            (0, 1),
            (2, 2),
            (2, 4), // explicit EC, Enum(Black)=4
            (0, 1),
            (0, 2),
            (0, 2),
            (0, 2), // u8, dim_shift=0, empty name
            (0, 1),
            (1, 1),
            (0, 2),
            (1, 1), // non-XYB, sRGB/no ICC, extensions, transform
        ]);
        let error = crate::api::read_header_with(&bytes, JxlDecoderLimits::unlimited())
            .expect_err("Black without ICC must fail");
        assert!(
            matches!(error.error(), Error::InvalidColorEncoding),
            "{error:?}"
        );
    }

    #[test]
    fn cumulative_zero_duration_pixels_and_rewind() {
        let level = JxlCodestreamLevel::Level5;
        let mut total = 0;
        for _ in 0..256 {
            total = next_zero_duration_pixels(total, 1024 * 1024, 0, level).unwrap();
        }
        assert_eq!(total, 1 << 28);
        assert!(matches!(
            next_zero_duration_pixels(total, 1, 0, level)
                .unwrap_err()
                .error(),
            Error::LimitExceeded {
                resource: "zero-duration frame pixels",
                actual: 268_435_457,
                limit: 268_435_456
            }
        ));
        assert_eq!(next_zero_duration_pixels(total, 1, 1, level).unwrap(), 0);
        assert_eq!(
            next_zero_duration_pixels(u64::MAX, 1, 0, JxlCodestreamLevel::Level10).unwrap(),
            0
        );
        let mut parser = CodestreamParser::new(MemoryTracker::unlimited());
        parser.zero_duration_pixels = total;
        parser.parsed_frame_headers = 257;
        let (header, _, _) =
            crate::util::test::read_headers_and_toc(&crate::util::test::fixture_bytes("basic.jxl"))
                .unwrap();
        parser.image_file_header = Some(header);
        let target = crate::api::VisibleFrameSeekTarget {
            decode_start_file_offset: 0,
            visible_frames_to_skip: 0,
            point: super::super::SeekPoint {
                file_offset: 0,
                remaining_in_box: u64::MAX,
                box_type: crate::api::inner::box_parser::CodestreamBoxType::None,
                visible_count_before: 0,
                visible_counter: 0,
                nonvisible_counter: 0,
                zero_duration_pixels_before: 9,
                seekable: true,
            },
            reference_slots: [None; 4],
            lf_slots: [None; 4],
        };
        parser
            .start_new_frame(&JxlDecoderOptions::default(), &target)
            .unwrap();
        assert_eq!(parser.zero_duration_pixels, 9);
        assert_eq!(parser.parsed_frame_headers, 257);
        parser.rewind();
        assert_eq!(parser.zero_duration_pixels, 0);
        assert_eq!(parser.parsed_frame_headers, 257); // work budget is independent
    }

    #[test]
    fn large_level10_wire_header_needs_no_pixel_allocation() {
        let (width, height) = (1u64 << 20, 2048u64); // area 2^31, above the old fixed 2^30 cap
        let header_bits = |width, height| {
            crate::util::test::pack_bits(&[
                (0x0aff, 16),
                (0, 1), // signature, small=false
                (3, 2),
                (height - 1, 30),
                (0, 3), // height, explicit aspect ratio
                (3, 2),
                (width - 1, 30), // width
                (1, 1),
                (1, 1), // default metadata and transform data
            ])
        };
        let bytes = header_bits(width, height);
        let header = crate::api::read_header_with(&bytes, JxlDecoderLimits::unlimited()).unwrap();
        assert_eq!(header.info.size, (width as usize, height as usize));
        let bounded =
            JxlDecoderLimits::unlimited().with_still_codestream_level(JxlCodestreamLevel::Level10);
        for (bytes, axis) in [(&bytes, "width"), (&header_bits(height, width), "height")] {
            let error = crate::api::read_header_with(bytes, bounded.clone()).unwrap_err();
            assert!(matches!(
                error.error(),
                Error::LimitExceeded { resource, actual, limit }
                    if *resource == axis && *actual == width && *limit == 1 << 18
            ));
        }
        let error = crate::api::read_header_with(
            &bytes,
            JxlDecoderLimits::unlimited().with_max_codestream_level(JxlCodestreamLevel::Level5),
        )
        .expect_err("header must be rejected");
        assert!(matches!(
            error.error(),
            Error::ImageDimensionTooLarge(1_048_576)
        ));
        assert!(matches!(
                crate::api::read_header_with(
                    &bytes,
                    JxlDecoderLimits::unlimited().with_max_pixels(10),
                )
                .expect_err("header must be rejected")
                .error(),
                Error::LimitExceeded {
                    resource: "pixels",
                    ..
                }
            ));
    }

    #[test]
    fn level_precision_checks_include_extra_channels() {
        use crate::headers::bit_depth::BitDepth;
        let (header, _, _) =
            crate::util::test::read_headers_and_toc(&crate::util::test::fixture_bytes("basic.jxl"))
                .unwrap();
        let mut metadata = header.image_metadata;
        let level5 =
            JxlDecoderLimits::unlimited().with_max_codestream_level(JxlCodestreamLevel::Level5);
        let level10 = JxlDecoderLimits::unlimited();
        for bits in [16, 17, 24, 31] {
            metadata.bit_depth = BitDepth::integer_samples(bits);
            assert_eq!(
                check_sample_precision(&level5, &metadata).is_ok(),
                bits <= 16
            );
            assert!(check_sample_precision(&level10, &metadata).is_ok());
        }
        metadata.bit_depth = BitDepth::integer_samples(8);
        metadata.modular_16bit_sufficient = false;
        assert!(check_sample_precision(&level5, &metadata).is_err());
        assert!(check_sample_precision(&level10, &metadata).is_ok());
        metadata.modular_16bit_sufficient = true;
        metadata
            .extra_channel_info
            .push(crate::headers::extra_channels::ExtraChannelInfo::new(
                false,
                crate::headers::extra_channels::ExtraChannel::Alpha,
                BitDepth::f32(),
                0,
                String::new(),
                false,
                None,
                None,
            ));
        assert!(check_sample_precision(&level5, &metadata).is_err());
        assert!(check_sample_precision(&level10, &metadata).is_ok());
    }

    #[test]
    fn image_and_frame_level_dimension_boundaries() {
        for (level, dimension, area) in [
            (JxlCodestreamLevel::Level5, 1usize << 18, 1u64 << 28),
            (JxlCodestreamLevel::Level10, 1usize << 30, 1u64 << 40),
        ] {
            let limits = JxlDecoderLimits::unlimited().with_max_codestream_level(level);
            assert!(check_size_limit(&limits, (dimension, 1), 0).is_ok());
            assert!(check_size_limit(&limits, (dimension + 1, 1), 0).is_err());
            let height = (area / dimension as u64) as usize;
            assert!(check_size_limit(&limits, (dimension, height), 0).is_ok());
            assert!(check_size_limit(&limits, (dimension, height + 1), 0).is_err());
            assert!(check_size_limit(&limits, (height + 1, dimension), 0).is_err());
        }
        let limits = JxlDecoderLimits::unlimited().with_max_pixels(10);
        assert!(matches!(
            check_size_limit(&limits, (11, 1), 0).unwrap_err().error(),
            Error::LimitExceeded {
                resource: "pixels",
                actual: 11,
                limit: 10
            }
        ));
    }

    #[test]
    fn frame_duration_level_boundaries() {
        use crate::headers::Animation;
        for (numerator, denominator, duration, allowed) in [
            (120, 1, 1, true),
            (121, 1, 1, false),
            (120_000, 1000, 1, true),
            (120_001, 1000, 1, false),
            (240, 1, 2, true),
            (241, 1, 2, false),
            (u32::MAX, 1, 0, true),
            (u32::MAX, u32::MAX, u32::MAX, true),
        ] {
            let animation = Animation {
                tps_numerator: numerator,
                tps_denominator: denominator,
                num_loops: 0,
                have_timecodes: false,
            };
            let result =
                check_frame_duration(JxlCodestreamLevel::Level5, Some(&animation), duration);
            assert_eq!(
                result.is_ok(),
                allowed,
                "{numerator}/{denominator}, duration {duration}"
            );
            if !allowed {
                assert!(matches!(
                    result.unwrap_err().error(),
                    Error::LimitExceeded {
                        resource: "frame rate",
                        actual: 121,
                        limit: 120,
                    }
                ));
            }
            assert!(
                check_frame_duration(JxlCodestreamLevel::Level10, Some(&animation), duration)
                    .is_ok()
            );
        }
        assert!(check_frame_duration(JxlCodestreamLevel::Level5, None, 1).is_ok());
    }

    #[test]
    fn frame_duration_encoded_animation() {
        let original =
            crate::util::test::fixture_bytes("conformance_test_images/animation_spline_5.jxl");
        let mut reader = BitReader::new(&original);
        let header = FileHeader::read(&mut reader).unwrap();
        let header_bits = reader.total_bits_read();
        let animation = header.image_metadata.animation.as_ref().unwrap();
        assert_eq!(
            (animation.tps_numerator, animation.tps_denominator),
            (100, 1)
        );
        let expected_header =
            format!("{header:?}").replacen("tps_numerator: 100,", "tps_numerator: 1000,", 1);
        // The two constant clock codings differ by one selector bit and have
        // identical lengths. Locate that bit using the existing header reader,
        // requiring every other decoded field and the bit count to be equal.
        let mut candidates = Vec::new();
        for bit in 0..header_bits {
            let mut candidate = original.clone();
            candidate[bit / 8] ^= 1 << (bit % 8);
            let mut reader = BitReader::new(&candidate);
            if let Ok(header) = FileHeader::read(&mut reader)
                && reader.total_bits_read() == header_bits
                && format!("{header:?}") == expected_header
            {
                candidates.push(candidate);
            }
        }
        assert_eq!(candidates.len(), 1, "clock selector must be unambiguous");
        let fast = &candidates[0];
        let (_, frame, _) = crate::util::test::read_headers_and_toc(fast).unwrap();
        assert_eq!(frame.duration, 2); // 2/1000 seconds: 500 fps.
        let original_image = crate::api::decode(&original).unwrap();
        let error = crate::api::decode(fast).expect_err("Level 5 must reject 500 fps");
        assert!(matches!(
            error.error(),
            Error::LimitExceeded {
                resource: "frame rate",
                actual: 500,
                limit: 120,
            }
        ));
        let still_limits =
            JxlDecoderLimits::default().with_still_codestream_level(JxlCodestreamLevel::Level10);
        let error =
            crate::api::decode_with(fast, JxlDecoderOptions::default().with_limits(still_limits))
                .unwrap_err();
        assert!(matches!(
            error.error(),
            Error::LimitExceeded {
                resource: "frame rate",
                actual: 500,
                limit: 120,
            }
        ));
        let animation_limits = JxlDecoderLimits::default()
            .with_level10_animation(core::num::NonZeroU64::new(1).unwrap());
        let options = JxlDecoderOptions::default().with_limits(animation_limits);
        let fast_image = crate::api::decode_with(fast, options).unwrap();
        assert_eq!(fast_image.data, original_image.data);
    }

    #[test]
    fn extra_channel_level_boundaries() {
        for (level, maximum) in [
            (JxlCodestreamLevel::Level5, 4),
            (JxlCodestreamLevel::Level10, 256),
        ] {
            let limits = JxlDecoderLimits::unlimited().with_max_codestream_level(level);
            assert!(check_size_limit(&limits, (1, 1), maximum).is_ok());
            let error = check_size_limit(&limits, (1, 1), maximum + 1).unwrap_err();
            assert!(matches!(error.error(), Error::LimitExceeded {
                resource: "extra_channels", actual, limit,
            } if *actual == (maximum + 1) as u64 && *limit == maximum as u64));
        }
    }

    #[test]
    fn caller_extra_channel_bound_still_applies() {
        let limits = JxlDecoderLimits::unlimited().with_max_extra_channels(1);
        assert!(check_size_limit(&limits, (1, 1), 1).is_ok());
        assert!(matches!(
            check_size_limit(&limits, (1, 1), 2).unwrap_err().error(),
            Error::LimitExceeded {
                resource: "extra_channels",
                actual: 2,
                limit: 1
            }
        ));
    }
}

// Reserve the complete table before allocating any rows. The guard follows the
// table across incremental input, and releases the charge on frame reset/seek.
fn allocate_hf_sections(
    groups: usize,
    passes: usize,
    tracker: &MemoryTracker,
) -> Result<(Vec<Vec<Option<SectionBuffer>>>, MemoryGuard)> {
    let bytes = groups
        .checked_mul(core::mem::size_of::<Vec<Option<SectionBuffer>>>())
        .and_then(|outer| {
            groups
                .checked_mul(passes)
                .and_then(|n| n.checked_mul(core::mem::size_of::<Option<SectionBuffer>>()))
                .and_then(|inner| outer.checked_add(inner))
        })
        .ok_or_else(|| at!(Error::SizeOverflow))?;
    tracker.try_allocate(bytes as u64)?;
    let guard = MemoryGuard::new(tracker.clone(), bytes as u64);
    let mut table = Vec::new();
    table
        .try_reserve_exact(groups)
        .map_err(|e| at!(Error::from(e)))?;
    for _ in 0..groups {
        let mut row = Vec::new();
        row.try_reserve_exact(passes)
            .map_err(|e| at!(Error::from(e)))?;
        row.resize_with(passes, || None);
        table.push(row);
    }
    Ok((table, guard))
}

#[cfg(test)]
mod hf_table_budget_tests {
    use super::*;

    #[test]
    fn table_reservation_competes_with_other_frame_memory_and_releases() {
        let tracker = MemoryTracker::with_limit(4096);
        tracker.try_allocate(4000).unwrap();
        assert!(allocate_hf_sections(10, 4, &tracker).is_err());
        assert_eq!(tracker.allocated(), 4000);
        tracker.release(4000);
        let (table, guard) = allocate_hf_sections(10, 4, &tracker).unwrap();
        assert_eq!(table.len(), 10);
        assert!(
            table
                .iter()
                .all(|row| row.len() == 4 && row.iter().all(Option::is_none))
        );
        assert!(tracker.allocated() > 0);
        assert!(tracker.try_allocate(4096).is_err());
        drop(table);
        drop(guard);
        assert_eq!(tracker.allocated(), 0);
    }

    #[test]
    fn oversized_table_is_rejected_before_allocation() {
        let tracker = MemoryTracker::with_limit(8 << 20);
        assert!(allocate_hf_sections(1 << 20, 4, &tracker).is_err());
        assert_eq!(tracker.allocated(), 0);
        assert!(allocate_hf_sections(usize::MAX, 4, &tracker).is_err());
        assert_eq!(tracker.allocated(), 0);
    }
}
