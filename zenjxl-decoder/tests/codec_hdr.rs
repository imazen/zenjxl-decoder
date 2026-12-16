// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![cfg(feature = "zencodec")]

use std::borrow::Cow;
use zencodec::{
    decode::{Decode, DecodeJob, DecoderConfig},
    gainmap::{DecodedGainMap, GainMapRender, GainMapSource},
};
use zenjxl_decoder::{
    api::{GainMapBundle, JxlCodestreamLevel},
    codec::JxlDecoderConfig,
};

const STILL: &[u8] = include_bytes!("testdata/jxlrs-858/mul_no_extra_channels.jxl");
const MAP: &[u8] = include_bytes!("testdata/send-state-animation.jxl");

fn push_box(output: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    output.extend_from_slice(&(8 + data.len() as u32).to_be_bytes());
    output.extend_from_slice(kind);
    output.extend_from_slice(data);
}

fn container() -> Vec<u8> {
    let mut data = b"\0\0\0\x0cJXL \r\n\x87\n".to_vec();
    push_box(&mut data, b"ftyp", b"jxl \0\0\0\0jxl ");
    push_box(&mut data, b"jxll", &[10]);
    push_box(&mut data, b"jxlc", STILL);
    push_box(&mut data, b"hCdR", &[0x03, 0xe8, 0x01, 0x90]);
    data
}

#[test]
fn trailing_hdr_description_reaches_probe_and_pixels() {
    let config =
        JxlDecoderConfig::new().with_max_still_codestream_level(JxlCodestreamLevel::Level10);
    let input = container();
    let probe = config.clone().probe(&input).unwrap();
    let output = config.decode(&input).unwrap();
    let cll = probe.source_color.content_light_level.unwrap();
    assert_eq!(cll.max_content_light_level, 1000);
    assert_eq!(cll.max_frame_average_light_level, 400);
    assert_eq!(output.info().source_color.content_light_level, Some(cll));
    assert_eq!(output.pixels().hdr().content_light_level, Some(cll));
}

#[test]
fn malformed_gain_map_parameters_cannot_substitute_a_rendered_rendition() {
    let config =
        JxlDecoderConfig::new().with_max_still_codestream_level(JxlCodestreamLevel::Level10);
    let mut input = container();
    let bundle = GainMapBundle {
        metadata: vec![0],
        color_encoding: None,
        alt_icc_compressed: None,
        gain_map_codestream: MAP.to_vec(),
    };
    push_box(&mut input, b"jhgm", &bundle.serialize());
    let base = config.clone().decode(&input).unwrap();
    assert!(base.extras::<DecodedGainMap>().is_none());
    assert!(base.extras::<GainMapSource>().is_none());
    let decoder = config
        .job()
        .with_gain_map_render(GainMapRender::Components)
        .decoder(Cow::Borrowed(&input), &[])
        .unwrap();
    assert!(decoder.decode().is_err());
}

#[cfg(feature = "reconstruct-hdr")]
#[test]
fn actual_sdr_base_and_gain_codestream_reconstruct_linear_hdr() {
    use zenmeta::gainmap::{Iso21496Format, serialize_iso21496_metadata};
    use zenpixels::{GainMapMetadata, SampleType, Transfer};

    let samples = include_bytes!("testdata/plain-cursor/zero_rgb8.jxl");
    let mut input = b"\0\0\0\x0cJXL \r\n\x87\n".to_vec();
    push_box(&mut input, b"ftyp", b"jxl \0\0\0\0jxl ");
    push_box(&mut input, b"jxlc", samples);
    let params = GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();
    let bundle = GainMapBundle {
        metadata: serialize_iso21496_metadata(&params, Iso21496Format::JxlJhgm).unwrap(),
        color_encoding: None,
        alt_icc_compressed: None,
        gain_map_codestream: samples.to_vec(),
    };
    push_box(&mut input, b"jhgm", &bundle.serialize());
    let config = JxlDecoderConfig::new();
    let components = config
        .clone()
        .job()
        .with_gain_map_render(GainMapRender::Components)
        .decoder(Cow::Borrowed(&input), &[])
        .unwrap()
        .decode()
        .unwrap();
    let gain = components.extras::<DecodedGainMap>().unwrap();
    assert_eq!((gain.width(), gain.height(), gain.channels()), (104, 36, 3));
    let hdr = config
        .job()
        .with_gain_map_render(GainMapRender::ReconstructHdr {
            target_headroom: None,
        })
        .decoder(Cow::Borrowed(&input), &[])
        .unwrap()
        .decode()
        .unwrap();
    assert_eq!((hdr.width(), hdr.height()), (104, 36));
    assert_eq!(hdr.pixels().format().layout().sample(), SampleType::F32);
    assert_eq!(
        hdr.pixels().format().color().transfer(),
        Some(Transfer::Linear)
    );
    assert_eq!(hdr.pixels().hdr().mastering.unwrap().max_luminance, 812.0);
}
