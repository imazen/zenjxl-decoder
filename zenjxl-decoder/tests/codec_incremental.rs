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
    begins: usize,
    previews: Vec<u16>,
    allow_previews: bool,
}

impl DecodeRowSink for Rows {
    fn begin(&mut self, _: u32, _: u32, _: PixelFormat) -> Result<(), SinkError> {
        self.begins += 1;
        Ok(())
    }

    fn accepts_provisional(&self) -> bool {
        self.allow_previews
    }

    fn provide_next_buffer(
        &mut self,
        _strip: RowStrip,
        _format: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        panic!("decoder should push its owned rows");
    }

    fn push_rows(&mut self, meta: BatchMeta, rows: PixelView<'_>) -> Result<(), SinkError> {
        assert_eq!(meta.y, 0);
        if !meta.is_final {
            assert!(self.allow_previews);
            self.previews.push(meta.pass);
            return Ok(());
        }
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

#[test]
fn packet_driver_observes_provisional_rows_and_exact_final_output() {
    let data = include_bytes!("../resources/test/progressive_ac.jxl");
    let mut decoder = JxlDecoderConfig::new().job().incremental_decoder(&[]);
    let mut rows = Rows {
        allow_previews: true,
        ..Rows::default()
    };
    let mut offset = 0;
    let mut end = 8000;
    let mut preview_before_eof = false;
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
                let request = &decoder.requested()[0];
                assert_eq!(
                    *request,
                    zencodec::decode::InputRequest::at_least(offset as u64, end - offset + 1)
                );
                end = (end + 8000).min(data.len());
            }
            Event::Rows { meta, .. } if !meta.is_final => preview_before_eof |= end < data.len(),
            Event::Done(_) => break,
            _ => {}
        }
    }
    assert!(preview_before_eof);
    assert!(rows.previews.windows(2).all(|pair| pair[0] + 1 == pair[1]));
    assert_eq!((rows.begins, rows.finishes), (1, 1));
    let expected = JxlDecoderConfig::new().decode(data).unwrap();
    assert_eq!(
        Some(rows.bytes.as_slice()),
        expected.pixels().as_contiguous_bytes()
    );
}

struct PaddedLoan {
    bytes: Vec<u8>,
    padding: usize,
    row_bytes: usize,
    begins: usize,
    loans: usize,
    finishes: usize,
}

impl DecodeRowSink for PaddedLoan {
    fn prefers_direct_write(&self) -> bool {
        true
    }

    fn begin(&mut self, width: u32, height: u32, format: PixelFormat) -> Result<(), SinkError> {
        self.begins += 1;
        self.row_bytes = width as usize * format.layout().bytes_per_pixel();
        self.bytes
            .resize(height as usize * (self.row_bytes + self.padding), 0xa5);
        Ok(())
    }

    fn provide_next_buffer(
        &mut self,
        strip: RowStrip,
        format: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        self.loans += 1;
        assert_eq!(strip.y, 0);
        PixelViewMut::new(
            &mut self.bytes,
            strip.width,
            strip.height,
            self.row_bytes + self.padding,
            format.clone(),
        )
        .map_err(|error| error.to_string().into())
    }

    fn push_rows(&mut self, _: BatchMeta, _: PixelView<'_>) -> Result<(), SinkError> {
        panic!("the declared direct loan should be used");
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        self.finishes += 1;
        Ok(())
    }
}

#[test]
fn direct_sink_uses_one_padded_loan_and_preserves_padding() {
    let rgb8 = include_bytes!("testdata/plain-cursor/zero_rgb8.jxl");
    let gray16 = include_bytes!("testdata/plain-cursor/gradient_gray16.jxl");
    for (data, padding) in [(&rgb8[..], 17), (&gray16[..], 16), (&gray16[..], 17)] {
        let config =
            JxlDecoderConfig::new().with_max_still_codestream_level(JxlCodestreamLevel::Level10);
        let expected = config.clone().decode(data).unwrap();
        let mut decoder = config.job().incremental_decoder(&[]);
        let mut sink = PaddedLoan {
            bytes: Vec::new(),
            padding,
            row_bytes: 0,
            begins: 0,
            loans: 0,
            finishes: 0,
        };
        let mut offset = 0;
        loop {
            let result = decoder.step(
                Input::new(offset as u64, &data[offset..]).with_total_len(data.len() as u64),
                &mut sink,
                None,
            );
            if let Err(zencodec::decode::StepError::Sink(error)) = &result {
                assert!(
                    data == gray16 && padding == 17,
                    "unexpected sink refusal: {error}"
                );
                assert!(error.to_string().contains("sample alignment"));
                assert_eq!((sink.begins, sink.loans, sink.finishes), (1, 1, 0));
                assert!(sink.bytes.iter().all(|&value| value == 0xa5));
                break;
            }
            let progress = result.unwrap();
            offset += progress.consumed;
            if progress.event.is_done() {
                break;
            }
            assert!(!matches!(progress.event, Event::Need));
        }
        if data == gray16 && padding == 17 {
            assert_eq!(sink.finishes, 0);
            continue;
        }
        assert_eq!((sink.begins, sink.loans, sink.finishes), (1, 1, 1));
        let packed = expected.pixels().as_contiguous_bytes().unwrap();
        for (actual, expected) in sink
            .bytes
            .chunks_exact(sink.row_bytes + padding)
            .zip(packed.chunks_exact(sink.row_bytes))
        {
            assert_eq!(&actual[..sink.row_bytes], expected);
            assert!(actual[sink.row_bytes..].iter().all(|&value| value == 0xa5));
        }
    }
}
