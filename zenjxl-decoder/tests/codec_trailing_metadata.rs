// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![cfg(all(feature = "zencodec", feature = "brob"))]

use std::io::Write;

use zencodec::decode::{
    BatchMeta, DecodeJob, DecodeRowSink, DecoderConfig, Event, IncrementalDecode, Input, RowStrip,
    SinkError,
};
use zenjxl_decoder::{api::JxlCodestreamLevel, codec::JxlDecoderConfig};
use zenpixels::{PixelFormat, PixelView, PixelViewMut};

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

#[derive(Default)]
struct Rows(Vec<u8>);

impl DecodeRowSink for Rows {
    fn provide_next_buffer(
        &mut self,
        _: RowStrip,
        _: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        panic!("native decoder pushes the owned output");
    }

    fn push_rows(&mut self, meta: BatchMeta, rows: PixelView<'_>) -> Result<(), SinkError> {
        assert!(meta.is_final);
        for index in 0..rows.height() {
            self.0.extend_from_slice(rows.row(index));
        }
        Ok(())
    }
}

#[test]
fn first_animation_frame_and_chunked_decode_keep_metadata_beyond_later_frames() {
    let mut data = include_bytes!("testdata/send-state-animation.jxl").to_vec();
    let mut exif = [0; 4].to_vec();
    exif.extend_from_slice(TIFF);
    push_box(&mut data, b"Exif", &exif);
    let config = JxlDecoderConfig::new();
    let full = config.clone().job().probe_full(&data).unwrap();
    assert_eq!(full.frame_count(), Some(3));
    assert_eq!(full.embedded_metadata.exif.as_deref(), Some(TIFF));
    push_box(&mut data, b"ftyp", b"jxl \0\0\0\0jxl ");
    push_box(&mut data, b"xml ", b"after rejected box");
    let expected = config.clone().decode(&data).unwrap();
    assert_eq!(
        expected.info().embedded_metadata.exif.as_deref(),
        Some(TIFF)
    );
    assert!(expected.info().embedded_metadata.xmp.is_none());

    let mut decoder = config.job().incremental_decoder(&[]);
    let mut rows = Rows::default();
    let (mut offset, mut end) = (0, 7);
    loop {
        let progress = decoder
            .step(
                Input::new(offset as u64, &data[offset..end]).with_total_len(data.len() as u64),
                &mut rows,
                None,
            )
            .unwrap();
        offset += progress.consumed;
        match progress.event {
            Event::Need => {
                assert!(end < data.len() || progress.consumed > 0);
                end = (end + 7).min(data.len());
            }
            Event::Done(_) => break,
            _ => {}
        }
    }
    let info = &decoder.take_details().unwrap().info;
    assert_eq!(info.embedded_metadata.exif.as_deref(), Some(TIFF));
    assert!(info.embedded_metadata.xmp.is_none());
    assert_eq!(
        Some(rows.0.as_slice()),
        expected.pixels().as_contiguous_bytes()
    );
}
