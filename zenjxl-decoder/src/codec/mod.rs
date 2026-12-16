// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Native `zencodec` request and execution adapters.

mod animation;
mod hdr;
mod incremental;
#[cfg(feature = "inventory")]
mod inventory;
mod pixels;

pub use animation::JxlAnimationFrameDecoder;
pub use incremental::JxlIncrementalDecoder;

use alloc::{borrow::Cow, boxed::Box, sync::Arc, vec::Vec};
use core::num::NonZeroU64;
use enough::Stop;
use whereat::{At, at};
use zencodec::{
    CodecError, ErrorCategory, ImageFormat, ImageInfo, OrientationHint, ResourceLimits,
    SharedPulse, UnsupportedOperation,
    decode::{
        Decode, DecodeCapabilities, DecodeJob, DecodeOutput, DecodePolicy, DecoderConfig,
        OutputInfo, Unsupported,
    },
    errors::{ImageError, InternalKind, RequestError, ResourceError, UnsupportedImageKind},
    estimate::{ComputeEnvironment, ImageCharacteristics, ResourceEstimate, ThreadingInformation},
    gainmap::{GainMapPresence, GainMapRender},
    resources::{LimitExceeded, LimitKind},
};
use zenpixels::{BufferError, Orientation, PixelBuf, PixelFormat, SampleType};

use crate::api::{
    Error, ErrorClass, ExtraChannel, JxlBasicInfo, JxlCms, JxlCmsTransformer, JxlCodestreamLevel,
    JxlColorProfile, JxlDecodeEstimate, JxlDecoder, JxlDecoderLimits, JxlDecoderOptions,
    JxlOutputBuffer, ProcessingResult,
    states::{JxlState, WithFrameInfo, WithImageInfo},
};

type CodecResult<T> = core::result::Result<T, At<CodecError>>;
const CODEC: Option<&str> = Some("zenjxl-decoder");

#[derive(Clone)]
struct SharedCms(Arc<dyn JxlCms + Sync>);

impl JxlCms for SharedCms {
    fn initialize_transforms(
        &self,
        count: usize,
        capacity: usize,
        input: JxlColorProfile,
        output: JxlColorProfile,
        intensity_target: f32,
    ) -> crate::Result<(usize, Vec<Box<dyn JxlCmsTransformer + Send + Sync>>)> {
        self.0
            .initialize_transforms(count, capacity, input, output, intensity_target)
    }
}

#[derive(Clone, Default)]
enum Cms {
    #[default]
    Default,
    Disabled,
    Custom(SharedCms),
}

/// Reusable JPEG XL decode configuration.
#[derive(Clone, Default)]
pub struct JxlDecoderConfig {
    still_level: JxlCodestreamLevel,
    animation_headers: Option<NonZeroU64>,
    cms: Cms,
}

impl JxlDecoderConfig {
    /// Create a Level 5 decode configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Select the bounded conformance level for stills.
    #[must_use]
    pub fn with_max_still_codestream_level(mut self, level: JxlCodestreamLevel) -> Self {
        self.still_level = level;
        self
    }

    /// Allow Level 10 in the animation decoder with a finite frame-header budget.
    #[must_use]
    pub fn with_level10_animation(mut self, max_frame_headers: NonZeroU64) -> Self {
        self.animation_headers = Some(max_frame_headers);
        self
    }

    /// Install a color-management provider for jobs from this configuration.
    #[must_use]
    pub fn with_cms(mut self, cms: impl JxlCms + Sync + 'static) -> Self {
        self.cms = Cms::Custom(SharedCms(Arc::new(cms)));
        self
    }

    /// Disable the bundled CMS in jobs from this configuration.
    #[must_use]
    pub fn without_cms(mut self) -> Self {
        self.cms = Cms::Disabled;
        self
    }
}

impl DecoderConfig for JxlDecoderConfig {
    type Error = At<CodecError>;
    type Job<'a> = JxlDecodeJob;

    fn formats() -> &'static [ImageFormat] {
        &[ImageFormat::Jxl]
    }

    fn supported_pixel_formats() -> &'static [PixelFormat] {
        static FORMATS: [PixelFormat; 9] = [
            PixelFormat::GRAY8_SRGB,
            PixelFormat::GRAYA8_SRGB,
            PixelFormat::RGB8_SRGB,
            PixelFormat::RGBA8_SRGB,
            PixelFormat::BGRA8_SRGB,
            PixelFormat::GRAY16_SRGB,
            PixelFormat::RGB16_SRGB,
            PixelFormat::RGBA16_SRGB,
            PixelFormat::RGBF32_LINEAR,
        ];
        &FORMATS
    }

    fn capabilities() -> &'static DecodeCapabilities {
        static CAPS: DecodeCapabilities = DecodeCapabilities::new()
            .with_icc(true)
            .with_exif(true)
            .with_xmp(true)
            .with_stop(true)
            .with_incremental(true)
            .with_animation(true)
            .with_gain_map(true)
            .with_reconstructs_hdr(cfg!(feature = "reconstruct-hdr"))
            .with_inventory(cfg!(feature = "inventory"))
            .with_enforces_max_pixels(true)
            .with_enforces_max_memory(true);
        &CAPS
    }

    fn estimate_decode_resources(
        &self,
        image: &ImageCharacteristics,
        compute: &ComputeEnvironment,
    ) -> ResourceEstimate {
        let bpp = image.pixel_format().layout().bytes_per_pixel() as u8;
        JxlDecodeEstimate::for_image(image.width(), image.height(), bpp)
            .map(|e| {
                ResourceEstimate::new(e.peak_memory_bytes(), e.single_core_ms())
                    .with_threading(ThreadingInformation::SERIAL)
            })
            .unwrap_or_else(|| ResourceEstimate::conservative(image))
            .at_cores(compute.cores())
    }

    fn job<'a>(self) -> Self::Job<'a> {
        JxlDecodeJob {
            config: self,
            limits: ResourceLimits::none(),
            pulse: SharedPulse::default(),
            policy: DecodePolicy::none(),
            orientation: OrientationHint::Preserve,
            start_frame: 0,
            gain_map_render: GainMapRender::BaseOnly,
            extract_gain_map: false,
        }
    }
}

/// Decode options that apply to a single JPEG XL job.
#[derive(Clone)]
pub struct JxlDecodeJob {
    config: JxlDecoderConfig,
    limits: ResourceLimits,
    pulse: SharedPulse,
    policy: DecodePolicy,
    orientation: OrientationHint,
    start_frame: u32,
    gain_map_render: GainMapRender,
    extract_gain_map: bool,
}

impl JxlDecodeJob {
    fn reconstructs_hdr(&self) -> bool {
        cfg!(feature = "reconstruct-hdr")
            && matches!(self.gain_map_render, GainMapRender::ReconstructHdr { .. })
    }

    fn options(&self, probe: bool, animation: bool) -> JxlDecoderOptions {
        let defaults = JxlDecoderLimits::default();
        let mut limits = if animation {
            if let Some(headers) = self.config.animation_headers {
                defaults.with_level10_animation(headers)
            } else {
                defaults
            }
        } else {
            defaults.with_still_codestream_level(self.config.still_level)
        };
        if probe {
            limits
                .set_max_icc_size(Some(16 << 20))
                .set_max_memory_bytes(Some(64 << 20));
        }
        if let Some(pixels) = self.limits.max_pixels {
            limits.set_max_pixels(Some(
                limits
                    .max_pixels()
                    .unwrap_or(usize::MAX)
                    .min(usize::try_from(pixels).unwrap_or(usize::MAX)),
            ));
        }
        if let Some(memory) = self.limits.max_memory_bytes {
            limits.set_max_memory_bytes(Some(
                limits.max_memory_bytes().unwrap_or(memory).min(memory),
            ));
        }
        let native_orientation = (!self.reconstructs_hdr() || animation)
            && matches!(
                self.orientation,
                OrientationHint::Correct | OrientationHint::CorrectAndTransform(_)
            );
        let mut options = JxlDecoderOptions::default()
            .with_adjust_orientation(native_orientation)
            .with_reject_progressive(self.policy.allow_progressive == Some(false))
            .with_parallel(self.limits.threading.is_parallel())
            .with_pulse(self.pulse.clone())
            .with_limits(limits);
        options.set_cms(match &self.config.cms {
            Cms::Custom(cms) => Some(Box::new(cms.clone())),
            #[cfg(feature = "cms")]
            Cms::Default => Some(Box::new(crate::api::Lcms)),
            _ => None,
        });
        options
    }

    fn prepare(
        &self,
        data: &[u8],
        preferred: &[PixelFormat],
        probe: bool,
    ) -> CodecResult<Prepared> {
        self.limits
            .check_input_size(data.len() as u64)
            .map_err(limit_error)?;
        let options = self.options(probe, false);
        let has_cms = options.has_cms();
        let mut input = data;
        let mut decoder = complete(JxlDecoder::new(options).process(&mut input))?;
        let header = self.configure_header(&mut decoder, preferred, has_cms)?;
        Ok(Prepared {
            decoder,
            offset: data.len() - input.len(),
            header,
        })
    }

    fn configure_header(
        &self,
        decoder: &mut JxlDecoder<WithImageInfo>,
        preferred: &[PixelFormat],
        has_cms: bool,
    ) -> CodecResult<OutputHeader> {
        let format = pixels::select_format(decoder, preferred, has_cms).map_err(native_error)?;
        let mut info = self.image_info(decoder);
        let native_size = (info.width, info.height);
        let stored = decoder.basic_info().orientation == decoder.basic_info().intrinsic_orientation;
        let extra_orientation = if stored && self.reconstructs_hdr() {
            applied_orientation(self.orientation, decoder.basic_info())
        } else {
            match self.orientation {
                OrientationHint::ExactTransform(o) | OrientationHint::CorrectAndTransform(o) => o,
                _ => Orientation::Identity,
            }
        };
        if self.orientation.bakes() {
            (info.width, info.height) =
                extra_orientation.output_dimensions(info.width, info.height);
            info.orientation = Orientation::Identity;
        }
        self.limits
            .check_dimensions(info.width, info.height)
            .map_err(limit_error)?;
        if let Some((w, h)) = decoder.basic_info().preview_size {
            self.limits
                .check_dimensions(w as u32, h as u32)
                .map_err(limit_error)?;
        }
        Ok(OutputHeader {
            info,
            format,
            native_size,
            extra_orientation,
        })
    }

    fn image_info(&self, decoder: &JxlDecoder<WithImageInfo>) -> ImageInfo {
        let native = decoder.basic_info();
        let profile = decoder.embedded_color_profile();
        let (width, height) = native.size;
        let mut info = ImageInfo::new(width as u32, height as u32, ImageFormat::Jxl)
            .with_orientation(orientation(native.orientation))
            .with_alpha(
                native
                    .extra_channels
                    .iter()
                    .any(|channel| channel.ec_type == ExtraChannel::Alpha),
            )
            .with_bit_depth(native.bit_depth.bits_per_sample() as u8)
            .with_channel_count(profile.channels() as u8);
        info.source_color.cicp = pixels::source_cicp(profile);
        if self.policy.resolve_icc(true)
            && let Some(icc) = profile.try_as_icc()
        {
            info = info.with_icc_profile(Arc::<[u8]>::from(icc.as_slice()));
        }
        if let Some(animation) = &native.animation {
            info = info.with_sequence(zencodec::ImageSequence::Animation {
                frame_count: None,
                loop_count: Some(animation.num_loops),
                random_access: false,
            });
        }
        self.add_metadata(decoder, &mut info);
        info
    }

    fn add_metadata<S: JxlState>(&self, decoder: &JxlDecoder<S>, info: &mut ImageInfo) {
        if self.policy.resolve_exif(true)
            && let Some(exif) = decoder.exif()
        {
            info.embedded_metadata.exif = Some(Arc::from(exif));
        }
        if self.policy.resolve_xmp(true)
            && let Some(xmp) = decoder.xmp()
        {
            info.embedded_metadata.xmp = Some(Arc::from(xmp));
        }
        if let Some(description) = decoder.hcdr().and_then(hdr::parse_description) {
            info.source_color.content_light_level = description.content_light_level;
            info.source_color.mastering_display = description.mastering;
        }
    }

    fn read_raw_metadata(&self, data: &[u8], info: &mut ImageInfo) -> CodecResult<()> {
        let mut stream = false;
        let mut description_seen = false;
        let mut compressed_tail = false;
        let initial_metadata = info.embedded_metadata.clone();
        for item in crate::api::JxlBoxes::new(data).map_err(native_error)? {
            self.pulse
                .check()
                .map_err(|reason| at!(CodecError::new(CODEC, reason.into())))?;
            let Ok(item) = item else {
                break;
            };
            let body = item.payload();
            match &item.kind() {
                b"jxlc" | b"jxlp" => stream = true,
                b"Exif" if stream && body.len() <= 16 << 20 && self.policy.resolve_exif(true) => {
                    if let Some(tiff) = body.get(4..) {
                        info.embedded_metadata.exif = Some(Arc::from(tiff));
                    }
                }
                b"xml " if stream && body.len() <= 16 << 20 && self.policy.resolve_xmp(true) => {
                    info.embedded_metadata.xmp = Some(Arc::from(body));
                }
                b"hCdR" if !description_seen => {
                    if let Some(description) = hdr::parse_description(body) {
                        info.source_color.content_light_level = description.content_light_level;
                        info.source_color.mastering_display = description.mastering;
                        description_seen = true;
                    }
                }
                b"brob" if cfg!(feature = "brob") && stream && body.len() <= 16 << 20 => {
                    compressed_tail |= matches!(body.get(..4), Some(b"Exif" | b"xml "));
                }
                b"jhgm" => {
                    if let Ok(parts) = crate::container::gain_map::GainMapParts::parse(body)
                        && let Ok(gain) = hdr::describe_gain_map(parts.metadata, parts.codestream)
                    {
                        info.gain_map = GainMapPresence::Available(Box::new(gain));
                    }
                }
                _ => {}
            }
        }
        if compressed_tail {
            info.embedded_metadata = initial_metadata;
            if let Some(bundle) = self.scan_trailer(data, info)?
                && let Ok(gain) = hdr::metadata(&bundle)
            {
                info.gain_map = GainMapPresence::Available(Box::new(gain));
            }
        }
        Ok(())
    }

    fn scan_trailer(
        &self,
        mut input: &[u8],
        info: &mut ImageInfo,
    ) -> CodecResult<Option<crate::api::GainMapBundle>> {
        let decoder = match crate::api::scan_frames_from(&mut input, self.options(false, false)) {
            Ok(decoder) => decoder,
            Err(error) if optional_trailer_error(error.error()) => return Ok(None),
            Err(error) => return Err(native_error(error)),
        };
        self.drain_trailer(decoder, &mut input, info)
    }

    fn drain_trailer(
        &self,
        mut decoder: JxlDecoder<WithImageInfo>,
        input: &mut &[u8],
        info: &mut ImageInfo,
    ) -> CodecResult<Option<crate::api::GainMapBundle>> {
        self.add_metadata(&decoder, info);
        let previous = decoder.take_gain_map();
        let updated = match decoder.process(input) {
            Ok(ProcessingResult::Complete {
                result: mut finished,
            }) => {
                self.add_metadata(&finished, info);
                finished.take_gain_map()
            }
            Ok(ProcessingResult::NeedsMoreInput { mut fallback, .. }) => {
                self.add_metadata(&fallback, info);
                fallback.take_gain_map()
            }
            Err(error) if optional_trailer_error(error.error()) => None,
            Err(error) => return Err(native_error(error)),
        };
        Ok(updated.or(previous))
    }
}

fn optional_trailer_error(error: &Error) -> bool {
    matches!(
        error.kind(),
        ErrorClass::InvalidBitstream | ErrorClass::Unsupported
    )
}

impl<'a> DecodeJob<'a> for JxlDecodeJob {
    type Error = At<CodecError>;
    type Dec = JxlDecode<'a>;
    type StreamDec = Unsupported<Self::Error>;
    type AnimationFrameDec = JxlAnimationFrameDecoder;

    fn wrap_sink_error(error: zencodec::decode::SinkError) -> Self::Error {
        at!(CodecError::from_parts(
            CODEC,
            ErrorCategory::Io(zencodec::errors::CodecIoKind::opaque()),
            error,
        ))
    }

    fn with_pulse(mut self, pulse: SharedPulse) -> Self {
        self.pulse = pulse;
        self
    }
    fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }
    fn with_orientation(mut self, orientation: OrientationHint) -> Self {
        self.orientation = orientation;
        self
    }

    fn with_start_frame_index(mut self, index: u32) -> Self {
        self.start_frame = index;
        self
    }

    fn with_extract_gain_map(mut self, extract: bool) -> Self {
        self.extract_gain_map = extract;
        self.gain_map_render = if extract {
            GainMapRender::Components
        } else {
            GainMapRender::BaseOnly
        };
        self
    }

    fn with_gain_map_render(mut self, render: GainMapRender) -> Self {
        self.gain_map_render = render;
        self
    }

    fn try_set_policy(&mut self, policy: DecodePolicy) -> Result<(), UnsupportedOperation> {
        let mut admitted = DecodePolicy::none();
        admitted.allow_icc = policy.allow_icc;
        admitted.allow_exif = policy.allow_exif;
        admitted.allow_xmp = policy.allow_xmp;
        admitted.allow_progressive = policy.allow_progressive;
        admitted.allow_animation = policy.allow_animation;
        admitted.allow_truncated = policy.allow_truncated.filter(|allow| !allow);
        if admitted != policy {
            return Err(UnsupportedOperation::DecodePolicy);
        }
        self.policy = policy;
        Ok(())
    }

    fn probe(&self, data: &[u8]) -> CodecResult<ImageInfo> {
        let mut prepared = self.prepare(data, &[], true)?;
        self.read_raw_metadata(data, &mut prepared.header.info)?;
        Ok(prepared.header.info)
    }

    fn probe_full(&self, data: &[u8]) -> CodecResult<ImageInfo> {
        let mut info = self.probe(data)?;
        let mut input = data;
        let decoder = crate::api::scan_frames_from(&mut input, self.options(false, false))
            .map_err(native_error)?;
        let frames = decoder.scanned_frames();
        let count = u32::try_from(frames.len())
            .map_err(|_| native_error(at!(Error::ArithmeticOverflow)))?;
        if let zencodec::ImageSequence::Animation {
            frame_count,
            random_access,
            ..
        } = &mut info.sequence
        {
            *frame_count = Some(count);
            *random_access = frames
                .iter()
                .all(|frame| frame.is_keyframe && frame.seek_target.is_some());
        }
        self.limits.check_image_info(&info).map_err(limit_error)?;
        self.drain_trailer(decoder, &mut input, &mut info)?;
        Ok(info)
    }

    #[cfg(feature = "inventory")]
    fn inventory(&self, data: &[u8]) -> CodecResult<zencodec::inventory::Inventory> {
        inventory::inventory(self, data)
    }

    fn output_info(&self, data: &[u8]) -> CodecResult<OutputInfo> {
        let p = self.prepare(data, &[], true)?;
        let applied = applied_orientation(self.orientation, p.decoder.basic_info());
        Ok(
            OutputInfo::full_decode(p.header.info.width, p.header.info.height, p.header.format)
                .with_orientation_applied(applied),
        )
    }

    fn decoder(self, data: Cow<'a, [u8]>, preferred: &[PixelFormat]) -> CodecResult<Self::Dec> {
        self.limits
            .check_input_size(data.len() as u64)
            .map_err(limit_error)?;
        Ok(JxlDecode {
            job: self,
            data,
            preferred: preferred.to_vec(),
            prepared: None,
        })
    }

    fn streaming_decoder(
        self,
        _: Cow<'a, [u8]>,
        _: &[PixelFormat],
    ) -> CodecResult<Self::StreamDec> {
        Err(unsupported(UnsupportedOperation::RowLevelDecode))
    }

    fn dyn_incremental_decoder(
        self,
        preferred: &[PixelFormat],
    ) -> Result<Box<zencodec::decode::DynIncrementalDecoder>, zencodec::decode::BoxedError> {
        Ok(zencodec::decode::erase_incremental(
            self.incremental_decoder(preferred),
        ))
    }

    fn animation_frame_decoder(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> CodecResult<Self::AnimationFrameDec> {
        JxlAnimationFrameDecoder::new(self, data, preferred)
    }
}

struct Prepared {
    decoder: JxlDecoder<WithImageInfo>,
    offset: usize,
    header: OutputHeader,
}

struct OutputHeader {
    info: ImageInfo,
    format: PixelFormat,
    native_size: (u32, u32),
    extra_orientation: Orientation,
}

/// An input-bound one-shot JPEG XL decoder.
pub struct JxlDecode<'a> {
    job: JxlDecodeJob,
    data: Cow<'a, [u8]>,
    preferred: Vec<PixelFormat>,
    prepared: Option<Prepared>,
}

impl Decode for JxlDecode<'_> {
    type Error = At<CodecError>;

    fn prepare_output(&mut self) -> CodecResult<Option<PixelFormat>> {
        if self.job.reconstructs_hdr() {
            return Ok(None);
        }
        let prepared = match &self.prepared {
            Some(prepared) => prepared,
            None => self
                .prepared
                .insert(self.job.prepare(&self.data, &self.preferred, false)?),
        };
        Ok(Some(prepared.header.format.clone()))
    }

    fn decode(mut self) -> CodecResult<DecodeOutput> {
        let p = match self.prepared.take() {
            Some(prepared) => prepared,
            None => self.job.prepare(&self.data, &self.preferred, false)?,
        };
        let Prepared {
            decoder,
            offset,
            header:
                OutputHeader {
                    mut info,
                    format,
                    native_size: (width, height),
                    extra_orientation,
                },
        } = p;
        let bytes = output_bytes(width, height, &format)?;
        let tracker = decoder.memory_tracker();
        let reservation = decoder.reserve_output_bytes(bytes).map_err(native_error)?;
        let extra_reservation = (!extra_orientation.is_identity())
            .then(|| decoder.reserve_output_bytes(bytes).map_err(native_error))
            .transpose()?;
        let mut input = &self.data[offset..];
        let frame = complete(decoder.process(&mut input))?;
        let mut pixels = PixelBuf::new(width, height, format).map_err(buffer_error)?;
        let mut decoder = render(frame, &mut input, &mut pixels)?;
        let bundle = if decoder.is_container() && !decoder.has_more_frames() {
            self.job.drain_trailer(decoder, &mut input, &mut info)?
        } else {
            self.job.add_metadata(&decoder, &mut info);
            let leading = decoder.take_gain_map();
            if decoder.is_container() {
                self.job.scan_trailer(&self.data, &mut info)?.or(leading)
            } else {
                leading
            }
        };
        let (pixels, details, hdr_reservation) = hdr::finish_gain_map(
            &self.job,
            pixels,
            info,
            bundle,
            tracker.clone(),
            &self.preferred,
        )?;
        let hdr_bytes = hdr_reservation
            .as_ref()
            .filter(|_| !extra_orientation.is_identity())
            .map(|_| output_bytes(pixels.width(), pixels.height(), pixels.format()))
            .transpose()?;
        let hdr_orientation = hdr_bytes
            .map(|bytes| crate::api::JxlOutputReservation::new(tracker, bytes))
            .transpose()
            .map_err(native_error)?;
        let pixels = finish_pixels(
            pixels,
            &details.info,
            extra_orientation,
            Some(hdr::description(&details.info)),
            Some(&self.job.pulse),
        )?;
        drop((
            reservation,
            extra_reservation,
            hdr_reservation,
            hdr_orientation,
        ));
        Ok(DecodeOutput::from_parts(pixels, details))
    }
}

fn finish_pixels(
    mut pixels: PixelBuf,
    info: &ImageInfo,
    extra_orientation: Orientation,
    description: Option<zenpixels::HdrMetadata>,
    pulse: Option<&dyn crate::api::Pulse>,
) -> CodecResult<PixelBuf> {
    if pixels.format().layout().sample() == SampleType::F32
        && !description
            .as_ref()
            .is_some_and(|hdr| hdr.mastering.is_some() || hdr.content_light_level.is_some())
        && info.source_color.cicp.is_some_and(|c| {
            c.color_primaries == 1 && matches!(c.transfer_characteristics, 1 | 8 | 13)
        })
    {
        for sample in pixels
            .try_cow_contiguous_transmute_mut::<f32>()
            .map_err(buffer_error)?
        {
            *sample = sample.clamp(0.0, 1.0);
        }
    }
    if !extra_orientation.is_identity() {
        pixels = zenpixels_convert::orient::apply_orientation_with_pulse(
            &pixels.as_view(),
            extra_orientation,
            pulse,
        )
        .map_err(|e| {
            e.map_error(|error| {
                let category = match error {
                    zenpixels_convert::ConvertError::AllocationFailed => {
                        ResourceError::OutOfMemory.into()
                    }
                    zenpixels_convert::ConvertError::Cancelled(reason) => reason.into(),
                    _ => ErrorCategory::Internal(InternalKind::Dependency),
                };
                CodecError::from_parts(CODEC, category, Box::new(error))
            })
        })?;
    }
    pixels.set_orientation(info.orientation);
    if let Some(description) = description {
        pixels.set_hdr(description);
    }
    Ok(pixels)
}

fn output_bytes(width: u32, height: u32, format: &PixelFormat) -> CodecResult<u64> {
    (u64::from(width) * u64::from(height))
        .checked_mul(format.layout().bytes_per_pixel() as u64)
        .ok_or_else(|| native_error(at!(Error::ArithmeticOverflow)))
}

fn render(
    frame: JxlDecoder<WithFrameInfo>,
    input: &mut &[u8],
    pixels: &mut PixelBuf,
) -> CodecResult<JxlDecoder<WithImageInfo>> {
    let height = pixels.height() as usize;
    let stride = pixels.row_bytes();
    let bytes = pixels
        .try_cow_contiguous_transmute_mut::<u8>()
        .map_err(buffer_error)?;
    complete(frame.process(input, &mut [JxlOutputBuffer::new(bytes, height, stride)]))
}

fn orientation(native: crate::api::Orientation) -> Orientation {
    Orientation::from_exif(native as u8).unwrap_or_default()
}

fn applied_orientation(hint: OrientationHint, header: &JxlBasicInfo) -> Orientation {
    let intrinsic = orientation(header.intrinsic_orientation);
    match hint {
        OrientationHint::Correct => intrinsic,
        OrientationHint::ExactTransform(o) => o,
        OrientationHint::CorrectAndTransform(o) => intrinsic.then(o),
        _ => Orientation::Identity,
    }
}

fn complete<T, U>(result: crate::Result<ProcessingResult<T, U>>) -> CodecResult<T> {
    match result.map_err(native_error)? {
        ProcessingResult::Complete { result } => Ok(result),
        ProcessingResult::NeedsMoreInput { size_hint, .. } => {
            Err(native_error(at!(Error::OutOfBounds(size_hint))))
        }
    }
}

fn buffer_error(error: At<BufferError>) -> At<CodecError> {
    error.map_error(|error| {
        let category = if matches!(error, BufferError::AllocationFailed) {
            ResourceError::OutOfMemory.into()
        } else {
            ErrorCategory::Internal(InternalKind::Dependency)
        };
        CodecError::from_parts(CODEC, category, Box::new(error))
    })
}

fn native_error(error: At<Error>) -> At<CodecError> {
    error.map_error(|error| {
        let category = match &error {
            Error::OutOfBounds(_) | Error::UnexpectedCodestreamBoxEnd => {
                ImageError::UnexpectedEof.into()
            }
            Error::ProgressiveRejected => {
                ErrorCategory::Policy(zencodec::errors::PolicyKind::Decode)
            }
            Error::LimitExceeded { resource, .. } => ResourceError::Limits(match *resource {
                "memory_bytes" => LimitKind::Memory,
                "frame_headers" => LimitKind::Frames,
                "pixels" => LimitKind::Pixels,
                _ => {
                    return CodecError::from_parts(
                        CODEC,
                        ImageError::Unsupported(UnsupportedImageKind::Feature).into(),
                        Box::new(error),
                    );
                }
            })
            .into(),
            _ => match error.kind() {
                ErrorClass::InvalidBitstream => ImageError::Malformed.into(),
                ErrorClass::LimitExceeded => ResourceError::Limits(LimitKind::Pixels).into(),
                ErrorClass::OutOfMemory => ResourceError::OutOfMemory.into(),
                ErrorClass::Cancelled => error
                    .stop_reason()
                    .unwrap_or(enough::StopReason::Cancelled)
                    .into(),
                ErrorClass::Unsupported => {
                    ImageError::Unsupported(UnsupportedImageKind::Feature).into()
                }
                ErrorClass::OutputConfiguration => RequestError::CmsRequired.into(),
                _ => ErrorCategory::Internal(InternalKind::Dependency),
            },
        };
        CodecError::from_parts(CODEC, category, Box::new(error))
    })
}

fn limit_error(error: LimitExceeded) -> At<CodecError> {
    let category = ResourceError::Limits(error.kind()).into();
    at!(CodecError::from_parts(CODEC, category, Box::new(error)))
}

fn unsupported(operation: UnsupportedOperation) -> At<CodecError> {
    at!(CodecError::new(
        CODEC,
        RequestError::Unsupported(operation).into()
    ))
}
