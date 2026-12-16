// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use zenjxl_decoder::api::{Error, JxlBoxes, JxlDecoderOptions, scan_frames};

const CONTAINER: &[u8] = b"\0\0\0\x0cJXL \r\n\x87\n";
const REORDERED: &[u8] = include_bytes!("testdata/jxlrs-752/animated_ooo_jxlp.jxl");

#[test]
fn box_inventory_preserves_physical_order_and_all_bytes() {
    let boxes: Vec<_> = JxlBoxes::new(REORDERED)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(boxes[0].kind(), *b"JXL ");
    assert_eq!(boxes[1].kind(), *b"ftyp");
    let mut previous = 0;
    let mut part_indices = Vec::new();
    for item in boxes {
        let range = item.range();
        assert_eq!(range.start, previous);
        assert_eq!(item.bytes(), &REORDERED[range.clone()]);
        previous = range.end;
        if item.kind() == *b"jxlp" {
            part_indices.push(u32::from_be_bytes(item.payload()[..4].try_into().unwrap()));
        }
    }
    assert_eq!(previous, REORDERED.len());
    assert!(!part_indices.is_sorted());

    let scan = scan_frames(REORDERED, JxlDecoderOptions::default()).unwrap();
    assert!(scan.basic_info().animation.is_some());
    assert!(scan.scanned_frames().len() > 1);
    assert!(scan.codestream_length().is_some());
}

#[test]
fn extended_and_to_end_boxes_share_native_framing() {
    let data = [
        CONTAINER,
        b"\0\0\0\x01test\0\0\0\0\0\0\0\x12ab",
        b"\0\0\0\0xml xyz",
    ]
    .concat();
    let mut boxes = JxlBoxes::new(&data).unwrap();
    assert_eq!(boxes.next().unwrap().unwrap().range(), 0..12);
    let extended = boxes.next().unwrap().unwrap();
    assert_eq!(extended.kind(), *b"test");
    assert_eq!(extended.range(), 12..30);
    assert_eq!(extended.payload(), b"ab");
    let to_end = boxes.next().unwrap().unwrap();
    assert!(to_end.extends_to_end());
    assert_eq!(to_end.payload(), b"xyz");
    assert_eq!(boxes.offset(), data.len());
    assert!(boxes.next().is_none());
    assert!(JxlBoxes::new(b"\xff\x0a").unwrap().next().is_none());
}

#[test]
fn invalid_and_truncated_boxes_stop_at_the_exact_offset() {
    for (tail, truncated) in [
        (b"\0\0\0\x03test".as_slice(), false),
        (b"\0\0\0\x0ctestXY".as_slice(), true),
        (b"\0\0\0\x01test".as_slice(), true),
    ] {
        let data = [CONTAINER, tail].concat();
        let mut boxes = JxlBoxes::new(&data).unwrap();
        boxes.next().unwrap().unwrap();
        let error = boxes.next().unwrap().unwrap_err();
        if truncated {
            assert!(matches!(error.error(), Error::OutOfBounds(2 | 8)));
        } else {
            assert!(matches!(error.error(), Error::InvalidBox));
        }
        assert_eq!(boxes.offset(), 12);
        assert!(boxes.next().is_none());
    }
}
