// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![cfg(feature = "inventory")]

use zencodec::{
    decode::{DecodeJob, DecoderConfig},
    inventory::Disposition,
};
use zenjxl_decoder::codec::JxlDecoderConfig;

const ANIMATION: &[u8] = include_bytes!("testdata/jxlrs-752/animated_ooo_jxlp.jxl");

#[test]
fn inventory_attributes_reordered_parts_and_trailing_bytes() {
    let job = JxlDecoderConfig::new().job();
    let mut data = ANIMATION.to_vec();
    data.extend_from_slice(b"end");
    let inventory = job.inventory(&data).unwrap();
    inventory.validate().unwrap();
    assert!(
        inventory
            .parts()
            .iter()
            .any(|part| part.disposition() == Disposition::ImageData)
    );
    let trailer = inventory.parts().last().unwrap();
    assert_eq!(trailer.range(), ANIMATION.len() as u64..data.len() as u64);
    assert_eq!(trailer.disposition(), Disposition::Trailing);
}

#[test]
fn malformed_suffix_remains_attributed() {
    let data = b"\0\0\0\x0cJXL \r\n\x87\n\0\0\0\x03junk";
    let inventory = JxlDecoderConfig::new().job().inventory(data).unwrap();
    inventory.validate().unwrap();
    let suffix = inventory.parts().last().unwrap();
    assert_eq!(suffix.range(), 12..data.len() as u64);
    assert_eq!(suffix.disposition(), Disposition::Malformed);
}

#[test]
fn native_trailer_acceptance_decides_metadata_and_following_box_dispositions() {
    use zencodec::inventory::MetadataKind;

    let mut data = include_bytes!("testdata/send-state-animation.jxl").to_vec();
    let first = push_box(&mut data, *b"xml ", b"old xmp");
    let winner = push_box(&mut data, *b"xml ", b"new xmp");
    let rejected = push_box(&mut data, *b"ftyp", b"jxl \0\0\0\0jxl ");
    let skipped = push_box(&mut data, *b"xml ", b"ignored xmp");
    let inventory = JxlDecoderConfig::new().job().inventory(&data).unwrap();
    inventory.validate().unwrap();
    for (offset, expected) in [
        (first, Disposition::Dropped),
        (winner, Disposition::Metadata(MetadataKind::Xmp)),
        (rejected, Disposition::Malformed),
        (skipped, Disposition::Skipped),
    ] {
        let part = inventory
            .parts()
            .iter()
            .find(|part| part.range().start == offset)
            .unwrap();
        assert_eq!(part.disposition(), expected, "box at {offset}");
    }
}

#[test]
fn rejected_prefix_suppresses_metadata_claims_even_if_the_box_was_read() {
    let input = include_bytes!("testdata/send-state-animation.jxl");
    let mut data = input[..32].to_vec();
    let earlier = push_box(&mut data, *b"xml ", b"old xmp");
    let rejected = push_box(&mut data, *b"ftyp", b"jxl \0\0\0\0jxl ");
    data.extend_from_slice(&input[32..]);
    let inventory = JxlDecoderConfig::new().job().inventory(&data).unwrap();
    inventory.validate().unwrap();
    assert!(inventory.parts().iter().all(|part| !matches!(
        part.disposition(),
        Disposition::ImageData | Disposition::Metadata(_)
    )));
    for (offset, expected) in [
        (earlier, Disposition::Skipped),
        (rejected, Disposition::Malformed),
    ] {
        let part = inventory
            .parts()
            .iter()
            .find(|part| part.range().start == offset)
            .unwrap();
        assert_eq!(part.disposition(), expected, "box at {offset}");
    }
}

fn push_box(data: &mut Vec<u8>, tag: [u8; 4], value: &[u8]) -> u64 {
    let start = data.len() as u64;
    data.extend_from_slice(&(8 + value.len() as u32).to_be_bytes());
    data.extend_from_slice(&tag);
    data.extend_from_slice(value);
    start
}
