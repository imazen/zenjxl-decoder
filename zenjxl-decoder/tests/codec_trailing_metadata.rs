// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![cfg(all(feature = "zencodec", feature = "brob"))]

use std::io::Write;

use zencodec::decode::DecoderConfig;
use zenjxl_decoder::{api::JxlCodestreamLevel, codec::JxlDecoderConfig};

const STILL: &[u8] = include_bytes!("testdata/jxlrs-858/mul_no_extra_channels.jxl");
const TIFF: &[u8] = b"II\x2a\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00";

fn push_box(output: &mut Vec<u8>, kind: &[u8; 4], bytes: &[u8]) {
    output.extend_from_slice(&(8 + bytes.len() as u32).to_be_bytes());
    output.extend_from_slice(kind);
    output.extend_from_slice(bytes);
}

#[test]
fn bounded_level_ten_probe_and_decode_see_the_same_trailing_compressed_exif() {
    let mut data = b"\0\0\0\x0cJXL \r\n\x87\n".to_vec();
    push_box(&mut data, b"ftyp", b"jxl \0\0\0\0jxl ");
    push_box(&mut data, b"jxll", &[10]);
    push_box(&mut data, b"jxlc", STILL);
    let mut compressed = b"Exif".to_vec();
    {
        let mut writer = brotli::CompressorWriter::new(&mut compressed, 4096, 5, 22);
        writer.write_all(&[0; 4]).unwrap();
        writer.write_all(TIFF).unwrap();
    }
    push_box(&mut data, b"brob", &compressed);

    assert!(JxlDecoderConfig::new().probe(&data).is_err());
    let config =
        JxlDecoderConfig::new().with_max_still_codestream_level(JxlCodestreamLevel::Level10);
    assert_eq!(
        config
            .clone()
            .probe(&data)
            .unwrap()
            .embedded_metadata
            .exif
            .as_deref(),
        Some(TIFF)
    );
    assert_eq!(
        config
            .decode(&data)
            .unwrap()
            .info()
            .embedded_metadata
            .exif
            .as_deref(),
        Some(TIFF)
    );
}
