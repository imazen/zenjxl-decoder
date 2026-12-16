// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use alloc::vec::Vec;
use core::ops::Range;
use enough::Stop;

use whereat::at;
use zencodec::inventory::{
    Disposition, Inventory, InventoryError, MetadataKind, Part, PartKind, PartTag,
};

use crate::api::{CODESTREAM_SIGNATURE, JxlBox, JxlBoxes, scan_frames};

use super::{
    CODEC, CodecError, CodecResult, Error, ImageFormat, InternalKind, JxlDecodeJob, LimitKind,
    ResourceError, limit_error, native_error,
};

pub(super) fn inventory(job: &JxlDecodeJob, data: &[u8]) -> CodecResult<Inventory> {
    job.limits
        .check_input_size(data.len() as u64)
        .map_err(limit_error)?;
    poll(job)?;
    let limit = job.limits.max_memory_bytes.map_or(1 << 20, |bytes| {
        ((bytes / (2 * size_of::<Part>() as u64)).min(1 << 20)) as u32
    });
    let mut inventory = Inventory::new(ImageFormat::Jxl, data.len() as u64).with_max_parts(limit);
    let scan = match scan_frames(data, job.options(true, false)) {
        Ok(decoder) => decoder.codestream_length(),
        Err(error) => match error.error() {
            Error::Cancelled
            | Error::Stopped { .. }
            | Error::OutOfMemory(_)
            | Error::ImageOutOfMemory(..)
            | Error::LimitExceeded {
                resource: "memory_bytes" | "frame_headers",
                ..
            } => return Err(native_error(error)),
            _ => None,
        },
    };
    if data.starts_with(&CODESTREAM_SIGNATURE) {
        let total = data.len() as u64;
        let used = scan.unwrap_or(total).clamp(2, total);
        push(
            &mut inventory,
            PartKind::Header,
            PartTag::None,
            0..2,
            Disposition::Structure,
        )?;
        push(
            &mut inventory,
            PartKind::ScanData,
            PartTag::None,
            2..used,
            if scan.is_some() {
                Disposition::ImageData
            } else {
                Disposition::Malformed
            },
        )?;
        push(
            &mut inventory,
            PartKind::Trailer,
            PartTag::None,
            used..total,
            Disposition::Trailing,
        )?;
    } else if let Ok(boxes) = JxlBoxes::new(data) {
        scan_boxes(job, &mut inventory, boxes, scan, limit, data.len() as u64)?;
    } else {
        push(
            &mut inventory,
            PartKind::Trailer,
            PartTag::None,
            0..data.len() as u64,
            Disposition::Malformed,
        )?;
    }
    poll(job)?;
    Ok(inventory)
}

fn scan_boxes(
    job: &JxlDecodeJob,
    inventory: &mut Inventory,
    boxes: JxlBoxes<'_>,
    stream_size: Option<u64>,
    limit: u32,
    file_size: u64,
) -> CodecResult<()> {
    let mut segments = Vec::new();
    let mut winners = [None; 2];
    let mut valid_end = 0;
    for item in boxes.clone() {
        poll(job)?;
        let Ok(item) = item else {
            break;
        };
        valid_end = item.range().end as u64;
        let payload = item.payload();
        let index = match &item.kind() {
            b"jxlc" => Some((0, payload.len())),
            b"jxlp" => payload
                .split_first_chunk::<4>()
                .map(|(index, data)| (u32::from_be_bytes(*index) & 0x7fff_ffff, data.len())),
            _ => None,
        };
        if let Some((index, bytes)) = index {
            if segments.len() >= limit as usize {
                return Err(inventory_error(InventoryError::TooManyParts { max: limit }));
            }
            segments
                .try_reserve(1)
                .map_err(|_| inventory_error(InventoryError::Allocation))?;
            segments.push((index, item.range().start, bytes as u64));
        }
        if let Some(kind) = packet(item) {
            winners[kind] = Some(item.range().start);
        }
    }
    segments.sort_unstable_by_key(|&(index, position, _)| (index, position));
    let mut remaining = stream_size.unwrap_or(0);
    for (_, _, len) in &mut segments {
        let used = remaining.min(*len);
        remaining -= used;
        *len = used;
    }
    segments.sort_unstable_by_key(|&(_, position, _)| position);

    for item in boxes {
        poll(job)?;
        let Ok(item) = item else {
            break;
        };
        let range = item.range();
        let kind = item.kind();
        if let Ok(pos) = segments.binary_search_by_key(&range.start, |&(_, position, _)| position) {
            let (_, _, used) = segments[pos];
            let prefix = if &kind == b"jxlp" { 4 } else { 0 };
            let payload = range.end - item.payload().len() + prefix;
            if stream_size.is_none() {
                push(
                    inventory,
                    PartKind::Box,
                    PartTag::FourCc(kind),
                    range.start as u64..range.end as u64,
                    Disposition::Malformed,
                )?;
            } else {
                let body = payload as u64..range.end as u64;
                let end = body.start + used;
                let parent = Part::new(
                    PartKind::Box,
                    PartTag::FourCc(kind),
                    range.start as u64..range.end as u64,
                    Disposition::Structure,
                );
                if body.is_empty() {
                    inventory.push(None, parent).map_err(inventory_error)?;
                } else {
                    let id = inventory
                        .push(None, parent.with_body(body.clone()))
                        .map_err(inventory_error)?;
                    for (child, disposition) in [
                        (body.start..end, Disposition::ImageData),
                        (end..body.end, Disposition::Unreferenced),
                    ] {
                        if !child.is_empty() {
                            inventory
                                .push(
                                    Some(id),
                                    Part::new(
                                        PartKind::ScanData,
                                        PartTag::None,
                                        child,
                                        disposition,
                                    ),
                                )
                                .map_err(inventory_error)?;
                        }
                    }
                }
            }
        } else {
            let disposition = match &kind {
                b"JXL " | b"ftyp" | b"jxll" | b"jxli" => Disposition::Structure,
                b"jxlp" => Disposition::Malformed,
                b"hCdR" if super::hdr::parse_description(item.payload()).is_some() => {
                    Disposition::Metadata(MetadataKind::HdrStatic)
                }
                b"jhgm" if super::GainMapRender::BaseOnly != job.gain_map_render => {
                    Disposition::Metadata(MetadataKind::GainMap)
                }
                b"jhgm" | b"jbrd" => Disposition::Skipped,
                b"free" | b"skip" => Disposition::Padding,
                b"Exif" | b"xml " | b"brob" => match packet(item) {
                    Some(0) if winners[0] == Some(range.start) && job.policy.resolve_exif(true) => {
                        Disposition::Metadata(MetadataKind::Exif)
                    }
                    Some(1) if winners[1] == Some(range.start) && job.policy.resolve_xmp(true) => {
                        Disposition::Metadata(MetadataKind::Xmp)
                    }
                    Some(_) => Disposition::Dropped,
                    None => Disposition::Skipped,
                },
                _ => Disposition::Unknown,
            };
            push(
                inventory,
                PartKind::Box,
                PartTag::FourCc(kind),
                range.start as u64..range.end as u64,
                disposition,
            )?;
        }
    }
    let disposition = if stream_size.is_some() {
        Disposition::Trailing
    } else {
        Disposition::Malformed
    };
    push(
        inventory,
        PartKind::Trailer,
        PartTag::None,
        valid_end..file_size,
        disposition,
    )
}

fn packet(item: JxlBox<'_>) -> Option<usize> {
    let payload = item.payload();
    if payload.len() > 16 << 20 {
        return None;
    }
    match &item.kind() {
        b"Exif" if payload.len() >= 4 => Some(0),
        b"xml " => Some(1),
        b"brob" if cfg!(feature = "brob") => match payload.get(..4) {
            Some(b"Exif") => Some(0),
            Some(b"xml ") => Some(1),
            _ => None,
        },
        _ => None,
    }
}

fn poll(job: &JxlDecodeJob) -> CodecResult<()> {
    job.pulse
        .check()
        .map_err(|reason| at!(CodecError::new(CODEC, reason.into())))
}

fn push(
    inventory: &mut Inventory,
    kind: PartKind,
    tag: PartTag,
    range: Range<u64>,
    disposition: Disposition,
) -> CodecResult<()> {
    if !range.is_empty() {
        inventory
            .push(None, Part::new(kind, tag, range, disposition))
            .map_err(inventory_error)?;
    }
    Ok(())
}

fn inventory_error(error: InventoryError) -> whereat::At<CodecError> {
    let category = match error {
        InventoryError::Allocation => ResourceError::OutOfMemory.into(),
        InventoryError::TooManyParts { .. } => {
            ResourceError::Limits(LimitKind::InventoryParts).into()
        }
        _ => zencodec::ErrorCategory::Internal(InternalKind::Bug),
    };
    at!(CodecError::from_parts(
        CODEC,
        category,
        alloc::boxed::Box::new(error)
    ))
}
