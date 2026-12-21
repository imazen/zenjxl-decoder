// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Lossless container metadata rewriting.

use alloc::{borrow::Cow, vec::Vec};

use zencodec::{
    IccRetention,
    metadata_rewrite::{Action, Compression, Error, Plan, RewriteRequest},
    resources::LimitKind,
};
use zenmeta::rewrite::{Context, PlanBuilder};

use crate::{
    api::{CODESTREAM_SIGNATURE, JxlBox, JxlBoxes},
    container::gain_map::GainMapParts,
};

/// Plan a bounded JPEG XL metadata rewrite.
///
/// The plan borrows the original image and auxiliary codestreams and preserves
/// their color signaling. The operation neither reads nor rewrites pixels.
/// JPEG reconstruction removal requires explicit opt-in.
pub fn rewrite<'a>(request: &RewriteRequest<'a>) -> Result<Plan<'a>, Error> {
    let context = Context::new(request)?;
    let input = context.input();
    let boxes = JxlBoxes::new(input).map_err(|_| Error::Malformed("JXL signature"))?;
    if matches!(request.policy().fields().icc, IccRetention::Drop) {
        return Err(Error::Unsupported(
            "JXL codestream color cannot be stripped without rewriting it",
        ));
    }
    if request.normalize_icc() {
        return Err(Error::Unsupported(
            "JXL codestream ICC normalization needs a codestream rewrite",
        ));
    }
    let mut plan = PlanBuilder::new();
    if input.starts_with(&CODESTREAM_SIGNATURE) {
        plan.record(
            &context,
            0..input.len(),
            "JXL codestream (color/HDR opaque)",
            Action::OpaqueImageData,
            Some(Cow::Borrowed(input)),
        )?;
    } else {
        let mut state = RewriteState::default();
        for item in boxes {
            context.check()?;
            let item = item.map_err(|_| Error::Malformed("JPEG XL box framing"))?;
            state.record(&context, &mut plan, item)?;
        }
        if !state.file_type
            || !matches!(
                state.image,
                ImageBoxes::Whole | ImageBoxes::Parts { ended: true, .. }
            )
        {
            return Err(Error::Malformed("incomplete JXL container"));
        }
    }
    plan.finish()
}

#[derive(Default)]
enum ImageBoxes {
    #[default]
    Absent,
    Whole,
    Parts {
        next_index: u32,
        ended: bool,
    },
}

#[derive(Default)]
struct RewriteState {
    image: ImageBoxes,
    file_type: bool,
    level: bool,
    exif: bool,
    xmp: bool,
    gain_map: bool,
}

impl RewriteState {
    fn record<'a>(
        &mut self,
        context: &Context<'a>,
        plan: &mut PlanBuilder<'a>,
        item: JxlBox<'a>,
    ) -> Result<(), Error> {
        let kind = item.kind();
        let data = item.payload();
        if item.range().start == 0 {
            return plan.keep(context, item.range(), "JXL signature");
        }
        if !self.file_type && &kind != b"ftyp" {
            return Err(Error::Malformed("JXL ftyp must follow signature"));
        }
        let (label, action) = match &kind {
            b"JXL " => return Err(Error::Malformed("duplicate JXL signature")),
            b"ftyp" => {
                mark_once(&mut self.file_type, "JXL file type")?;
                let brands = data.get(8..).ok_or(Error::Malformed("JXL file type"))?;
                let (brands, tail) = brands.as_chunks::<4>();
                if !data.starts_with(b"jxl ") || !tail.is_empty() || !brands.contains(b"jxl ") {
                    return Err(Error::Malformed("JXL file type"));
                }
                return plan.keep(context, item.range(), "JXL file type");
            }
            b"jxll" => {
                mark_once(&mut self.level, "JXL level")?;
                if !matches!(self.image, ImageBoxes::Absent) || !matches!(data, [5 | 10]) {
                    return Err(Error::Malformed("JXL level"));
                }
                return plan.keep(context, item.range(), "JXL level");
            }
            b"jxlc" => {
                if !matches!(self.image, ImageBoxes::Absent) || data.is_empty() {
                    return Err(Error::Malformed("duplicate/empty JXL codestream"));
                }
                self.image = ImageBoxes::Whole;
                ("JXL codestream (color/HDR opaque)", Action::OpaqueImageData)
            }
            b"jxlp" => {
                self.record_partial(data)?;
                (
                    "JXL partial codestream (color/HDR opaque)",
                    Action::OpaqueImageData,
                )
            }
            b"jhgm" => {
                mark_once(&mut self.gain_map, "duplicate JXL gain map")?;
                let bundle = GainMapParts::parse(data)
                    .map_err(|_| Error::Malformed("JPEG XL gain-map bundle"))?;
                context.check_metadata_budget(bundle.metadata.len())?;
                context.check_metadata_budget(bundle.alt_icc_compressed.map_or(0, <[u8]>::len))?;
                let params = zenmeta::gainmap::parse_iso21496_fmt(
                    bundle.metadata,
                    zenmeta::gainmap::Iso21496Format::JxlJhgm,
                )
                .map_err(|_| Error::Malformed("JPEG XL gain-map parameters"))?;
                params
                    .validate()
                    .map_err(|_| Error::Malformed("JPEG XL gain-map values"))?;
                params
                    .to_metadata()
                    .map_err(|_| Error::Malformed("JPEG XL gain-map values"))?;
                if !bundle.codestream.starts_with(&CODESTREAM_SIGNATURE) {
                    return Err(Error::Malformed(
                        "JPEG XL gain map must be a bare codestream",
                    ));
                }
                (
                    "JXL gain map (alternate ICC opaque)",
                    Action::OpaqueImageData,
                )
            }
            b"hCdR" if matches!(data.len(), 4 | 24 | 28) => {
                return plan.keep(context, item.range(), "JXL HDR content description");
            }
            _ => return self.record_packet(context, plan, item),
        };
        plan.record(
            context,
            item.range(),
            label,
            action,
            Some(Cow::Borrowed(item.bytes())),
        )
    }

    fn record_partial(&mut self, data: &[u8]) -> Result<(), Error> {
        let expected = match self.image {
            ImageBoxes::Absent => 0,
            ImageBoxes::Parts {
                next_index,
                ended: false,
            } => next_index,
            _ => return Err(Error::Malformed("unexpected JPEG XL codestream part")),
        };
        let Some((index, tail)) = data.split_first_chunk::<4>() else {
            return Err(Error::Malformed("JPEG XL codestream part index"));
        };
        let index = u32::from_be_bytes(*index);
        if tail.is_empty() || index & 0x7fff_ffff != expected {
            return Err(Error::Malformed("JXL partial codestream order"));
        }
        self.image = ImageBoxes::Parts {
            next_index: expected + 1,
            ended: index & 0x8000_0000 != 0,
        };
        Ok(())
    }

    fn record_packet<'a>(
        &mut self,
        context: &Context<'a>,
        plan: &mut PlanBuilder<'a>,
        item: JxlBox<'a>,
    ) -> Result<(), Error> {
        let kind = item.kind();
        let compressed = &kind == b"brob";
        let (kind, data) = if compressed {
            let (inner, data) = item
                .payload()
                .split_first_chunk::<4>()
                .ok_or(Error::Malformed("JXL brob header"))?;
            (*inner, data)
        } else {
            (kind, item.payload())
        };
        let (label, output) = match &kind {
            b"Exif" => {
                mark_once(&mut self.exif, "duplicate JXL EXIF")?;
                let expanded;
                let data = if compressed {
                    expanded = context.decompress(Compression::Brotli, data)?;
                    expanded.as_slice()
                } else {
                    data
                };
                (
                    if compressed {
                        "compressed EXIF"
                    } else {
                        "EXIF"
                    },
                    Some(rewrite_exif(context, data)?),
                )
            }
            b"xml " => {
                mark_once(&mut self.xmp, "duplicate JXL XMP")?;
                let packet = if !compressed {
                    context.xmp(data)?
                } else if context.edit_xmp() {
                    context.xmp(&context.decompress(Compression::Brotli, data)?)?
                } else {
                    None
                };
                (
                    if compressed { "compressed XMP" } else { "XMP" },
                    packet.map(|bytes| new_box(kind, &[], &bytes)).transpose()?,
                )
            }
            b"jbrd" => {
                if !context.remove_reconstruction() {
                    return Err(Error::Unsupported(
                        "scrubbing requires explicit removal of JPEG reconstruction data",
                    ));
                }
                return plan.record(
                    context,
                    item.range(),
                    "JPEG reconstruction data",
                    Action::RemoveJpegReconstruction,
                    None,
                );
            }
            b"jhgm" => return Err(Error::Unsupported("compressed JXL gain-map bundle")),
            b"brob" | b"JXL " | b"ftyp" | b"jxll" | b"jxlc" | b"jxlp" => {
                return Err(Error::Malformed("invalid compressed JXL box kind"));
            }
            _ if compressed => ("compressed private JXL box", None),
            _ => ("private/unknown JXL box", None),
        };
        match output {
            Some(bytes) => plan.record(
                context,
                item.range(),
                label,
                Action::Rewrite,
                Some(Cow::Owned(bytes)),
            ),
            None => plan.remove(context, item.range(), label),
        }
    }
}

fn mark_once(seen: &mut bool, detail: &'static str) -> Result<(), Error> {
    if core::mem::replace(seen, true) {
        return Err(Error::Malformed(detail));
    }
    Ok(())
}

fn rewrite_exif(context: &Context<'_>, bytes: &[u8]) -> Result<Vec<u8>, Error> {
    context.check_metadata_budget(bytes.len())?;
    let (offset, rest) = bytes
        .split_first_chunk::<4>()
        .ok_or(Error::Malformed("JXL EXIF TIFF offset"))?;
    let tiff = rest
        .get(u32::from_be_bytes(*offset) as usize..)
        .ok_or(Error::Malformed("JXL EXIF TIFF offset"))?;
    let exif = context.exif(tiff)?;
    new_box(
        *b"Exif",
        &[0; 4],
        exif.strip_prefix(b"Exif\0\0").unwrap_or(&exif),
    )
}

fn new_box(kind: [u8; 4], prefix: &[u8], payload: &[u8]) -> Result<Vec<u8>, Error> {
    let size = payload
        .len()
        .checked_add(8 + prefix.len())
        .and_then(|size| u32::try_from(size).ok())
        .ok_or(Error::Limit(LimitKind::MetadataSize))?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(size as usize)
        .map_err(|_| Error::Allocation)?;
    output.extend_from_slice(&size.to_be_bytes());
    output.extend_from_slice(&kind);
    output.extend_from_slice(prefix);
    output.extend_from_slice(payload);
    Ok(output)
}
