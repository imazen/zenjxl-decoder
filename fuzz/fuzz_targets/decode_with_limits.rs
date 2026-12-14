// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#![no_main]

use libfuzzer_sys::fuzz_target;
use zenjxl_decoder::api::{JxlDecoderLimits, JxlDecoderOptions};

fuzz_target!(|data: &[u8]| {
    // Full decode with restrictive limits — prevents OOM from masking real bugs.
    // Exercises the same paths as decode but with resource caps.
    let limits = JxlDecoderLimits::restrictive()
        .with_max_pixels(4_000_000)
        .with_max_memory_bytes(64 * 1024 * 1024);

    let options = JxlDecoderOptions::default()
        .with_limits(limits)
        .with_parallel(false);

    let _ = zenjxl_decoder::decode_with(data, options);
});
