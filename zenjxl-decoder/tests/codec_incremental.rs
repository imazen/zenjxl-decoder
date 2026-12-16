// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![cfg(feature = "zencodec")]

use zencodec::decode::{
    BatchMeta, DecodeRowSink, DecoderConfig, Event, IncrementalDecode, Input, RowStrip, SinkError,
};
use zenjxl_decoder::{api::JxlCodestreamLevel, codec::JxlDecoderConfig};
use zenpixels::{PixelFormat, PixelView, PixelViewMut};

const STILL: &[u8] = include_bytes!("testdata/jxlrs-858/mul_no_extra_channels.jxl");

#[derive(Default)]
struct Rows {
    bytes: Vec<u8>,
    finishes: usize,
}

impl DecodeRowSink for Rows {
    fn provide_next_buffer(
        &mut self,
        _strip: RowStrip,
        _format: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        panic!("decoder should push its owned rows");
    }

    fn push_rows(&mut self, meta: BatchMeta, rows: PixelView<'_>) -> Result<(), SinkError> {
        assert!(meta.is_final);
        assert_eq!(meta.y, 0);
        for row in 0..rows.height() {
            self.bytes.extend_from_slice(rows.row(row));
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        self.finishes += 1;
        Ok(())
    }
}

#[test]
fn incremental_input_recovers_exact_one_shot_samples() {
    let config =
        JxlDecoderConfig::new().with_max_still_codestream_level(JxlCodestreamLevel::Level10);
    let expected = config.clone().decode(STILL).unwrap();
    for chunk in [1, 7, STILL.len()] {
        let mut decoder = config.clone().job().incremental_decoder(&[]);
        let mut rows = Rows::default();
        let (mut consumed, mut end) = (0, chunk);
        loop {
            let progress = decoder
                .step(
                    Input::new(consumed as u64, &STILL[consumed..end])
                        .with_total_len(STILL.len() as u64),
                    &mut rows,
                    None,
                )
                .unwrap();
            consumed += progress.consumed;
            match progress.event {
                Event::Need => {
                    assert!(end < STILL.len() || progress.consumed > 0);
                    end = (end + chunk).min(STILL.len());
                }
                Event::Done(info) => {
                    assert_eq!(
                        (info.width, info.height),
                        (expected.width(), expected.height())
                    );
                    break;
                }
                _ => {}
            }
        }
        assert_eq!(rows.finishes, 1);
        assert_eq!(
            Some(rows.bytes.as_slice()),
            expected.pixels().as_contiguous_bytes()
        );
        assert!(decoder.take_details().is_some());
        assert!(decoder.take_details().is_none());
    }
}
