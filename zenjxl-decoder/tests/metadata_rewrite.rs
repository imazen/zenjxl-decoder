// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![cfg(feature = "metadata-rewrite")]

use zencodec::metadata_rewrite::{Action, Error, RewriteRequest};
use zenjxl_decoder::{api::JxlBoxes, metadata::rewrite};

const STILL: &[u8] = include_bytes!("testdata/jxlrs-858/mul_no_extra_channels.jxl");

fn push_box(output: &mut Vec<u8>, kind: &[u8; 4], bytes: &[u8]) {
    output.extend_from_slice(&(8 + bytes.len() as u32).to_be_bytes());
    output.extend_from_slice(kind);
    output.extend_from_slice(bytes);
}

fn container() -> Vec<u8> {
    let mut output = b"\0\0\0\x0cJXL \r\n\x87\n".to_vec();
    push_box(&mut output, b"ftyp", b"jxl \0\0\0\0jxl ");
    push_box(&mut output, b"jxll", &[10]);
    push_box(&mut output, b"jxlc", STILL);
    output
}

#[test]
fn rewrite_preserves_image_bytes_and_removes_plain_and_compressed_xmp() {
    let original = container();
    for (kind, bytes) in [(b"xml ", b"private".as_slice()), (b"brob", b"xml private")] {
        let mut input = original.clone();
        push_box(&mut input, kind, bytes);
        let rewritten = rewrite(&RewriteRequest::new(&input))
            .unwrap()
            .to_vec()
            .unwrap();
        assert_eq!(rewritten, original);
        let image = JxlBoxes::new(&rewritten).unwrap().last().unwrap().unwrap();
        assert_eq!(image.kind(), *b"jxlc");
        assert_eq!(image.payload(), STILL);
    }
}

#[test]
fn refuses_corrupt_framing_and_requires_explicit_reconstruction_removal() {
    let mut input = container();
    push_box(&mut input, b"brob", b"jbrdopaque");
    assert!(matches!(
        rewrite(&RewriteRequest::new(&input)),
        Err(Error::Unsupported(_))
    ));
    let req = RewriteRequest::new(&input).with_jpeg_reconstruction_removal(true);
    let plan = rewrite(&req).unwrap();
    assert!(
        plan.report()
            .iter()
            .any(|part| part.action() == Action::RemoveJpegReconstruction)
    );
    assert_eq!(plan.to_vec().unwrap(), container());
    let truncated = &input[..input.len() - 1];
    assert!(matches!(
        rewrite(&RewriteRequest::new(truncated)),
        Err(Error::Malformed(_))
    ));
}
