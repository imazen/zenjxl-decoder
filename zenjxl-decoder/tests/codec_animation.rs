// Copyright (c) Imazen LLC.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![cfg(feature = "zencodec")]

use std::borrow::Cow;
use zencodec::{
    ErrorCategory, ResourceLimits,
    decode::{AnimationFrameDecoder, DecodeJob, DecoderConfig},
    time::{TimeBase, ticks_to_duration},
};
use zenjxl_decoder::codec::JxlDecoderConfig;

const DATA: &[u8] = include_bytes!("testdata/send-state-animation.jxl");

#[test]
fn composition_and_coded_durations_are_preserved_across_start_index() {
    let config = JxlDecoderConfig::new();
    let still = config.clone().decode(DATA).unwrap();
    let mut animation = config
        .clone()
        .job()
        .animation_frame_decoder(Cow::Borrowed(DATA), &[])
        .unwrap();
    assert_eq!(animation.loop_count(), Some(2));
    let clock = TimeBase::new(1, 30_000).unwrap();
    let first = animation.render_next_frame_owned(None).unwrap().unwrap();
    assert_eq!(first.duration(), ticks_to_duration(1001, clock).unwrap());
    assert_eq!(
        first.pixels().as_contiguous_bytes(),
        still.pixels().as_contiguous_bytes()
    );
    let second = animation.render_next_frame_owned(None).unwrap().unwrap();
    assert_eq!(second.duration(), ticks_to_duration(2002, clock).unwrap());
    let last = animation.render_next_frame_owned(None).unwrap().unwrap();
    assert_eq!(last.duration(), ticks_to_duration(1001, clock).unwrap());
    assert!(animation.render_next_frame_owned(None).unwrap().is_none());

    let mut from_second = config
        .job()
        .with_start_frame_index(1)
        .animation_frame_decoder(Cow::Borrowed(DATA), &[])
        .unwrap();
    let replay = from_second.render_next_frame_owned(None).unwrap().unwrap();
    assert_eq!(replay.frame_index(), 1);
    assert_eq!(replay.duration(), second.duration());
    assert_eq!(
        replay.pixels().as_contiguous_bytes(),
        second.pixels().as_contiguous_bytes()
    );
}

#[test]
fn animation_limits_include_replayed_frames_and_exact_cumulative_duration() {
    for limits in [
        ResourceLimits::none().with_max_frames(1),
        ResourceLimits::none().with_max_total_pixels(17 * 13),
        ResourceLimits::none().with_max_animation_ms(100),
    ] {
        let mut animation = JxlDecoderConfig::new()
            .job()
            .with_limits(limits)
            .with_start_frame_index(1)
            .animation_frame_decoder(Cow::Borrowed(DATA), &[])
            .unwrap();
        match animation.render_next_frame_owned(None) {
            Ok(_) => panic!("the replay and second frame exceed the configured limit"),
            Err(error) => assert!(matches!(
                error.error().category(),
                ErrorCategory::Resource(_)
            )),
        }
    }
}
