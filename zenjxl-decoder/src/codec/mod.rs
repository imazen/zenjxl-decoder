// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Native `zencodec` request and execution adapters.

mod animation;
mod incremental;
mod pixels;

pub use animation::JxlAnimationFrameDecoder;
pub use incremental::JxlIncrementalDecoder;

use alloc::{borrow::Cow, boxed::Box, sync::Arc, vec::Vec};
use core::num::NonZeroU64;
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
        }
    }
}

/// Decode options that apply to a single JPEG XL job.
pub struct JxlDecodeJob {
    config: JxlDecoderConfig,
    limits: ResourceLimits,
    pulse: SharedPulse,
    policy: DecodePolicy,
    orientation: OrientationHint,
    start_frame: u32,
}

impl JxlDecodeJob {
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
        let native_orientation = matches!(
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
        let extra_orientation = match self.orientation {
            OrientationHint::ExactTransform(o) | OrientationHint::CorrectAndTransform(o) => o,
            _ => Orientation::Identity,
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
    }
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
        Ok(self.prepare(data, &[], true)?.header.info)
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
        let reservation = decoder.reserve_output_bytes(bytes).map_err(native_error)?;
        let extra_reservation = (!extra_orientation.is_identity())
            .then(|| decoder.reserve_output_bytes(bytes).map_err(native_error))
            .transpose()?;
        let mut input = &self.data[offset..];
        let frame = complete(decoder.process(&mut input))?;
        let mut pixels = PixelBuf::new(width, height, format).map_err(buffer_error)?;
        let decoder = render(frame, &mut input, &mut pixels)?;
        let mut hdr_present = decoder.hcdr().is_some();
        if !decoder.has_more_frames() && decoder.is_container() {
            match decoder.process(&mut input).map_err(native_error)? {
                ProcessingResult::Complete { result } => {
                    self.job.add_metadata(&result, &mut info);
                    hdr_present = result.hcdr().is_some();
                }
                ProcessingResult::NeedsMoreInput { fallback, .. } => {
                    self.job.add_metadata(&fallback, &mut info);
                    hdr_present = fallback.hcdr().is_some();
                }
            }
        } else {
            self.job.add_metadata(&decoder, &mut info);
        }
        let pixels = finish_pixels(
            pixels,
            &info,
            extra_orientation,
            hdr_present,
            Some(&self.job.pulse),
        )?;
        drop((reservation, extra_reservation));
        Ok(DecodeOutput::new(pixels, info))
    }
}

fn finish_pixels(
    mut pixels: PixelBuf,
    info: &ImageInfo,
    extra_orientation: Orientation,
    hdr_present: bool,
    pulse: Option<&dyn crate::api::Pulse>,
) -> CodecResult<PixelBuf> {
    if pixels.format().layout().sample() == SampleType::F32
        && !hdr_present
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
