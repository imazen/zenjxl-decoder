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
