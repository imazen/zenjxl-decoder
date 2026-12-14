// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#[test]
fn test_apply_patch_delta_bounds() {
    use super::*;
    assert_eq!(
        PatchesDictionary::apply_patch_delta("x", 10, -4, 16).unwrap(),
        6
    );
    assert_eq!(
        PatchesDictionary::apply_patch_delta("x", 10, 5, 16).unwrap(),
        15
    );
    assert!(
        matches!(PatchesDictionary::apply_patch_delta("x", 0, i32::MIN, 8), Err(ref e) if matches!(e.error(), Error::PatchesInvalidDelta(_, 0, i32::MIN)))
    );
    assert!(
        matches!(PatchesDictionary::apply_patch_delta("x", usize::MAX, 1, 8), Err(ref e) if matches!(e.error(), Error::PatchesOutOfBounds(_, usize::MAX, 1, 8)))
    );
}

#[test]
fn test_patch_area_limit() {
    use crate::api::JxlCodestreamLevel::{Level5, Level10};
    assert_eq!(Level5.patch_area_limit(0), 1 << 20);
    assert_eq!(Level5.patch_area_limit(100), 1 << 20);
    assert_eq!(Level5.patch_area_limit(1 << 20), 8 * (1 << 20));
    assert_eq!(Level10.patch_area_limit(0), 1 << 20);
    assert_eq!(Level10.patch_area_limit(100), 1 << 20);
    assert_eq!(Level10.patch_area_limit(1 << 20), 1024 * (1 << 20));
}

mod read_patches_tests {
    use super::super::*;
    use crate::util::MemoryTracker;
    use test_log::test;

    #[test]
    fn read_single_patch_dict() -> Result<()> {
        let mut br = BitReader::new(&[0x12, 0x4a, 0x8c, 0x63, 0x13, 0x01, 0xa6, 0x53, 0x01]);
        let got_dict = PatchesDictionary::read(
            &mut br,
            1024,
            1024,
            0,
            &[Some(ReferenceFrame::blank(1024, 1024, 1, true).unwrap())],
            None,
            JxlCodestreamLevel::Level5,
            &MemoryTracker::default(),
        )?;
        let want_dict = PatchesDictionary {
            positions: vec![PatchPosition {
                x: 10,
                y: 20,
                ref_pos_idx: 0,
            }],
            ref_positions: vec![PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 1,
                ysize: 1,
            }],
            blendings: vec![PatchBlending {
                mode: PatchBlendMode::Add,
                alpha_channel: 0,
                clamp: false,
            }],
            blendings_stride: 1,
            num_patches: vec![
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
            ],
            patch_tree: vec![PatchTreeNode {
                left_child: -1,
                right_child: -1,
                y_center: 20,
                start: 0,
                num: 1,
            }],
            sorted_patches_y0: vec![(20, 0)],
            sorted_patches_y1: vec![(21, 0)],
        };
        assert_eq!(got_dict, want_dict);
        Ok(())
    }

    #[test]
    fn read_multi_patch_dict() -> Result<()> {
        let mut br = BitReader::new(&[
            0x12, 0xc6, 0x26, 0x3f, 0x08, 0x4e, 0xb6, 0x0d, 0xf2, 0xde, 0xb6, 0x6d,
        ]);
        let got_dict = PatchesDictionary::read(
            &mut br,
            1024,
            1024,
            2,
            &[Some(ReferenceFrame::blank(1024, 1024, 1, true).unwrap())],
            None,
            JxlCodestreamLevel::Level5,
            &MemoryTracker::default(),
        )?;
        let want_dict = PatchesDictionary {
            positions: vec![
                PatchPosition {
                    x: 0,
                    y: 0,
                    ref_pos_idx: 0,
                },
                PatchPosition {
                    x: 5,
                    y: 5,
                    ref_pos_idx: 1,
                },
            ],
            ref_positions: vec![
                PatchReferencePosition {
                    reference: 0,
                    x0: 0,
                    y0: 0,
                    xsize: 2,
                    ysize: 1,
                },
                PatchReferencePosition {
                    reference: 0,
                    x0: 0,
                    y0: 0,
                    xsize: 1,
                    ysize: 2,
                },
            ],
            blendings: vec![
                PatchBlending {
                    mode: PatchBlendMode::BlendAbove,
                    alpha_channel: 1,
                    clamp: false,
                },
                PatchBlending {
                    mode: PatchBlendMode::Mul,
                    alpha_channel: 0,
                    clamp: true,
                },
                PatchBlending {
                    mode: PatchBlendMode::Mul,
                    alpha_channel: 0,
                    clamp: true,
                },
                PatchBlending {
                    mode: PatchBlendMode::Mul,
                    alpha_channel: 0,
                    clamp: true,
                },
                PatchBlending {
                    mode: PatchBlendMode::Mul,
                    alpha_channel: 0,
                    clamp: true,
                },
                PatchBlending {
                    mode: PatchBlendMode::Mul,
                    alpha_channel: 0,
                    clamp: true,
                },
            ],
            blendings_stride: 3,
            num_patches: vec![1, 0, 0, 0, 0, 1, 1],
            patch_tree: vec![
                PatchTreeNode {
                    left_child: 1,
                    right_child: -1,
                    y_center: 5,
                    start: 0,
                    num: 1,
                },
                PatchTreeNode {
                    left_child: -1,
                    right_child: -1,
                    y_center: 0,
                    start: 1,
                    num: 1,
                },
            ],
            sorted_patches_y0: vec![(5, 1), (0, 0)],
            sorted_patches_y1: vec![(7, 1), (1, 0)],
        };
        assert_eq!(got_dict, want_dict);
        Ok(())
    }

    #[test]
    fn read_large_patch_dict() -> Result<()> {
        let mut br = BitReader::new(&[
            0x12, 0x4e, 0x50, 0x76, 0xeb, 0x41, 0x0d, 0x7e, 0xe5, 0x8e, 0xd2, 0x5d, 0x01,
        ]);
        let got_dict = PatchesDictionary::read(
            &mut br,
            1024,
            1024,
            1,
            &[Some(ReferenceFrame::blank(1024, 1024, 1, true).unwrap())],
            None,
            JxlCodestreamLevel::Level5,
            &MemoryTracker::default(),
        )?;
        let want_dict = PatchesDictionary {
            positions: vec![PatchPosition {
                x: 2,
                y: 3,
                ref_pos_idx: 0,
            }],
            ref_positions: vec![PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 300,
                ysize: 200,
            }],
            blendings: vec![
                PatchBlending {
                    mode: PatchBlendMode::AlphaWeightedAddBelow,
                    alpha_channel: 0,
                    clamp: false,
                },
                PatchBlending {
                    mode: PatchBlendMode::Mul,
                    alpha_channel: 0,
                    clamp: false,
                },
            ],
            blendings_stride: 2,
            num_patches: vec![
                0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1,
            ],
            patch_tree: vec![PatchTreeNode {
                left_child: -1,
                right_child: -1,
                y_center: 3,
                start: 0,
                num: 1,
            }],
            sorted_patches_y0: vec![(3, 0)],
            sorted_patches_y1: vec![(203, 0)],
        };
        assert_eq!(got_dict, want_dict);
        Ok(())
    }

    #[test]
    fn read_clamped_patch_dict() -> Result<()> {
        let mut br = BitReader::new(&[0x12, 0xc6, 0x26, 0x1f, 0x70, 0xce, 0x06]);
        let got_dict = PatchesDictionary::read(
            &mut br,
            1024,
            1024,
            0,
            &[Some(ReferenceFrame::blank(1024, 1024, 1, true).unwrap())],
            None,
            JxlCodestreamLevel::Level5,
            &MemoryTracker::default(),
        )?;
        let want_dict = PatchesDictionary {
            positions: vec![PatchPosition {
                x: 4,
                y: 4,
                ref_pos_idx: 0,
            }],
            ref_positions: vec![PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 1,
                ysize: 1,
            }],
            blendings: vec![PatchBlending {
                mode: PatchBlendMode::Mul,
                alpha_channel: 0,
                clamp: true,
            }],
            blendings_stride: 1,
            num_patches: vec![0, 0, 0, 0, 1],
            patch_tree: vec![PatchTreeNode {
                left_child: -1,
                right_child: -1,
                y_center: 4,
                start: 0,
                num: 1,
            }],
            sorted_patches_y0: vec![(4, 0)],
            sorted_patches_y1: vec![(5, 0)],
        };
        assert_eq!(got_dict, want_dict);
        Ok(())
    }

    #[test]
    fn read_dup_patch_dict() -> Result<()> {
        let mut br = BitReader::new(&[0x12, 0x0a, 0x8d, 0x88, 0x03, 0x31, 0xd7, 0x35]);
        let got_dict = PatchesDictionary::read(
            &mut br,
            1024,
            1024,
            0,
            &[Some(ReferenceFrame::blank(1024, 1024, 1, true).unwrap())],
            None,
            JxlCodestreamLevel::Level5,
            &MemoryTracker::default(),
        )?;
        let want_dict = PatchesDictionary {
            positions: vec![
                PatchPosition {
                    x: 0,
                    y: 0,
                    ref_pos_idx: 0,
                },
                PatchPosition {
                    x: 5,
                    y: 5,
                    ref_pos_idx: 0,
                },
            ],
            ref_positions: vec![PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 1,
                ysize: 1,
            }],
            blendings: vec![
                PatchBlending {
                    mode: PatchBlendMode::Add,
                    alpha_channel: 0,
                    clamp: false,
                },
                PatchBlending {
                    mode: PatchBlendMode::Add,
                    alpha_channel: 0,
                    clamp: false,
                },
            ],
            blendings_stride: 1,
            num_patches: vec![1, 0, 0, 0, 0, 1],
            patch_tree: vec![
                PatchTreeNode {
                    left_child: 1,
                    right_child: -1,
                    y_center: 5,
                    start: 0,
                    num: 1,
                },
                PatchTreeNode {
                    left_child: -1,
                    right_child: -1,
                    y_center: 0,
                    start: 1,
                    num: 1,
                },
            ],
            sorted_patches_y0: vec![(5, 1), (0, 0)],
            sorted_patches_y1: vec![(6, 1), (1, 0)],
        };
        assert_eq!(got_dict, want_dict);
        Ok(())
    }
}

mod set_patches_for_row_tests {
    use super::super::*;
    use test_log::test;

    // Helper to create a PatchesDictionary for tests
    fn create_dictionary(
        positions: Vec<PatchPosition>,
        ref_positions: Vec<PatchReferencePosition>,
    ) -> PatchesDictionary {
        // Using default/empty blendings for these tests as they don't affect get_patches_for_row
        let mut dict = PatchesDictionary {
            positions,
            ref_positions,
            ..Default::default()
        };
        dict.compute_patch_tree().unwrap();
        dict
    }

    #[test]
    fn test_no_patches() {
        let dict = create_dictionary(vec![], vec![]);
        let mut patches_for_row_result = vec![];
        dict.set_patches_for_row(0, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
        dict.set_patches_for_row(10, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
    }

    #[test]
    fn test_single_patch_hit() {
        let ref_positions = vec![PatchReferencePosition {
            reference: 0,
            x0: 0,
            y0: 0,
            xsize: 10,
            ysize: 5,
        }];
        let positions = vec![PatchPosition {
            x: 0,
            y: 10,
            ref_pos_idx: 0,
        }];
        let dict = create_dictionary(positions, ref_positions);
        let mut patches_for_row_result = vec![];

        // Patch covers rows 10, 11, 12, 13, 14
        dict.set_patches_for_row(10, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0]); // First row of patch
        dict.set_patches_for_row(12, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0]); // Middle row of patch
        dict.set_patches_for_row(14, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0]); // Last row of patch
    }

    #[test]
    fn test_single_patch_miss() {
        let ref_positions = vec![PatchReferencePosition {
            reference: 0,
            x0: 0,
            y0: 0,
            xsize: 10,
            ysize: 5,
        }]; // Covers y=10 to y=14
        let positions = vec![PatchPosition {
            x: 0,
            y: 10,
            ref_pos_idx: 0,
        }];
        let dict = create_dictionary(positions, ref_positions);
        let mut patches_for_row_result = vec![];

        dict.set_patches_for_row(9, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>); // Row before patch
        dict.set_patches_for_row(15, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>); // Row after patch
    }

    #[test]
    fn test_single_patch_height_one() {
        let ref_positions = vec![PatchReferencePosition {
            reference: 0,
            x0: 0,
            y0: 0,
            xsize: 10,
            ysize: 1,
        }]; // Covers y=5 only
        let positions = vec![PatchPosition {
            x: 0,
            y: 5,
            ref_pos_idx: 0,
        }];
        let dict = create_dictionary(positions, ref_positions);
        let mut patches_for_row_result = vec![];

        dict.set_patches_for_row(4, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
        dict.set_patches_for_row(5, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0]);
        dict.set_patches_for_row(6, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
    }

    #[test]
    fn test_multiple_patches_non_overlapping() {
        let ref_positions = vec![
            PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 10,
                ysize: 3,
            }, // Patch 0: rows 5,6,7
            PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 10,
                ysize: 2,
            }, // Patch 1: rows 10,11
        ];
        let positions = vec![
            PatchPosition {
                x: 0,
                y: 5,
                ref_pos_idx: 0,
            },
            PatchPosition {
                x: 0,
                y: 10,
                ref_pos_idx: 1,
            },
        ];
        let dict = create_dictionary(positions, ref_positions);
        let mut patches_for_row_result = vec![];

        dict.set_patches_for_row(4, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
        dict.set_patches_for_row(5, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0]);
        dict.set_patches_for_row(7, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0]);
        dict.set_patches_for_row(8, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>); // Between patches
        dict.set_patches_for_row(9, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>); // Between patches
        dict.set_patches_for_row(10, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![1]);
        dict.set_patches_for_row(11, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![1]);
        dict.set_patches_for_row(12, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
    }

    #[test]
    fn test_multiple_patches_overlapping() {
        let ref_positions = vec![
            PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 10,
                ysize: 5,
            }, // Patch 0: rows 10-14
            PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 10,
                ysize: 4,
            }, // Patch 1: rows 12-15
        ];
        let positions = vec![
            PatchPosition {
                x: 0,
                y: 10,
                ref_pos_idx: 0,
            }, // idx 0
            PatchPosition {
                x: 0,
                y: 12,
                ref_pos_idx: 1,
            }, // idx 1
        ];
        let dict = create_dictionary(positions, ref_positions);
        let mut patches_for_row_result = vec![];

        dict.set_patches_for_row(10, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0]); // Only patch 0
        dict.set_patches_for_row(11, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0]); // Only patch 0
        dict.set_patches_for_row(12, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0, 1]); // Both patches (sorted indices)
        dict.set_patches_for_row(13, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0, 1]); // Both patches
        dict.set_patches_for_row(14, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0, 1]); // Patch 0 ends, Patch 1 continues
        dict.set_patches_for_row(15, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![1]); // Only patch 1
        dict.set_patches_for_row(16, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
    }

    #[test]
    fn test_multiple_patches_adjacent() {
        let ref_positions = vec![
            PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 10,
                ysize: 2,
            }, // Patch 0: rows 5,6
            PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 10,
                ysize: 3,
            }, // Patch 1: rows 7,8,9
        ];
        let positions = vec![
            PatchPosition {
                x: 0,
                y: 5,
                ref_pos_idx: 0,
            },
            PatchPosition {
                x: 0,
                y: 7,
                ref_pos_idx: 1,
            },
        ];
        let dict = create_dictionary(positions, ref_positions);
        let mut patches_for_row_result = vec![];

        dict.set_patches_for_row(4, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
        dict.set_patches_for_row(5, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0]);
        dict.set_patches_for_row(6, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0]);
        dict.set_patches_for_row(7, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![1]); // Patch 0 ends, Patch 1 starts
        dict.set_patches_for_row(8, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![1]);
        dict.set_patches_for_row(9, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![1]);
        dict.set_patches_for_row(10, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
    }

    #[test]
    fn test_multiple_patches_same_start_different_heights() {
        let ref_positions = vec![
            PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 10,
                ysize: 2,
            }, // Patch 0: rows 3,4
            PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 10,
                ysize: 4,
            }, // Patch 1: rows 3,4,5,6
        ];
        let positions = vec![
            PatchPosition {
                x: 0,
                y: 3,
                ref_pos_idx: 0,
            }, // idx 0
            PatchPosition {
                x: 0,
                y: 3,
                ref_pos_idx: 1,
            }, // idx 1
        ];
        let dict = create_dictionary(positions, ref_positions);
        let mut patches_for_row_result = vec![];

        dict.set_patches_for_row(2, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
        dict.set_patches_for_row(3, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0, 1]); // Both cover
        dict.set_patches_for_row(4, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0, 1]); // Both cover
        dict.set_patches_for_row(5, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![1]); // Only patch 1 (longer)
        dict.set_patches_for_row(6, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![1]); // Only patch 1
        dict.set_patches_for_row(7, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
    }

    #[test]
    fn test_patches_out_of_order_definition() {
        // Define patches in a non-sorted order of their y positions
        // get_patches_for_row should still return sorted indices if multiple apply.
        let ref_positions = vec![
            PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 5,
                ysize: 3,
            }, // Patch 0 (idx 0): rows 10,11,12
            PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 5,
                ysize: 3,
            }, // Patch 1 (idx 1): rows 5,6,7
            PatchReferencePosition {
                reference: 0,
                x0: 0,
                y0: 0,
                xsize: 5,
                ysize: 3,
            }, // Patch 2 (idx 2): rows 10,11,12 (overlaps with 0)
        ];
        let positions = vec![
            PatchPosition {
                x: 0,
                y: 10,
                ref_pos_idx: 0,
            }, // Patch 0
            PatchPosition {
                x: 0,
                y: 5,
                ref_pos_idx: 1,
            }, // Patch 1
            PatchPosition {
                x: 0,
                y: 10,
                ref_pos_idx: 2,
            }, // Patch 2
        ];
        let dict = create_dictionary(positions, ref_positions);
        let mut patches_for_row_result = vec![];

        dict.set_patches_for_row(4, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
        dict.set_patches_for_row(5, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![1]);
        dict.set_patches_for_row(6, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![1]);
        dict.set_patches_for_row(7, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![1]);
        dict.set_patches_for_row(8, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
        dict.set_patches_for_row(9, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
        dict.set_patches_for_row(10, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0, 2]); // Patches 0 and 2, indices sorted
        dict.set_patches_for_row(11, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0, 2]);
        dict.set_patches_for_row(12, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![0, 2]);
        dict.set_patches_for_row(13, &mut patches_for_row_result);
        assert_eq!(patches_for_row_result, vec![] as Vec<usize>);
    }
}

mod add_one_row_tests {
    use super::super::*;
    use crate::{
        headers::{bit_depth::BitDepth, extra_channels::ExtraChannel},
        image::Image,
        util::test::assert_all_almost_abs_eq,
    };

    const MAX_ABS_DELTA: f32 = 1e-6; // Adjusted for typical f32 comparisons

    fn create_reference_frame(
        width: usize,
        height: usize,
        channel_values: &[f32],
    ) -> Result<Option<ReferenceFrame>> {
        let mut frame_channels = Vec::new();
        for v in channel_values.iter() {
            let img = Image::new_with_value((width, height), *v)?;
            frame_channels.push(img);
        }
        Ok(Some(ReferenceFrame {
            frame: frame_channels,
            saved_before_color_transform: true,
            origin: (0, 0),
        }))
    }

    fn create_reference_frame_single_row<const N: usize>(
        rows: &[[f32; N]],
    ) -> Result<Option<ReferenceFrame>> {
        let mut frame_channels = Vec::new();
        for v in rows.iter() {
            let mut img = Image::new((N, 1))?;
            img.row_mut(0).copy_from_slice(v);
            frame_channels.push(img);
        }
        Ok(Some(ReferenceFrame {
            frame: frame_channels,
            saved_before_color_transform: true,
            origin: (0, 0),
        }))
    }

    #[test]
    fn test_add_one_row_simple_replace() -> Result<()> {
        let xsize = 10;

        let ref_frames = vec![create_reference_frame(xsize, 1, &[1.0; 3])?];
        let extra_channel_info: Vec<ExtraChannelInfo> = Vec::new();

        let ref_positions = vec![PatchReferencePosition {
            reference: 0, // Points to main_ref_frame
            x0: 2,
            y0: 0,
            xsize: 3,
            ysize: 1,
        }];
        let positions = vec![PatchPosition {
            x: 2,
            y: 0,
            ref_pos_idx: 0,
        }];
        let blendings = vec![PatchBlending {
            mode: PatchBlendMode::Replace,
            alpha_channel: 0,
            clamp: false, // Clamping set to false
        }];
        let mut patches_dict = PatchesDictionary {
            positions,
            ref_positions,
            blendings,
            blendings_stride: 1 + extra_channel_info.len(),
            patch_tree: Vec::new(),
            num_patches: Vec::new(),
            sorted_patches_y0: Vec::new(),
            sorted_patches_y1: Vec::new(),
        };
        patches_dict.compute_patch_tree()?;

        let mut r_data: Vec<f32> = vec![0.0; xsize];
        let mut g_data: Vec<f32> = vec![0.0; xsize];
        let mut b_data: Vec<f32> = vec![0.0; xsize];
        let mut row_slices: Vec<&mut [f32]> = vec![&mut r_data, &mut g_data, &mut b_data];

        let expected_r = vec![0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        patches_dict.add_one_row(
            &mut row_slices,
            (0, 0),
            xsize,
            &extra_channel_info,
            &ref_frames, // Pass the Vec<ReferenceFrame>
            &mut vec![],
            &mut vec![],
        );

        assert_all_almost_abs_eq(&r_data, &expected_r, MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&g_data, &expected_r, MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&b_data, &expected_r, MAX_ABS_DELTA);
        Ok(())
    }

    #[test]
    fn test_add_one_row_simple_add() -> Result<()> {
        let xsize = 10;
        let y_coord = 0;

        let ref_frames = vec![create_reference_frame(xsize, 1, &[0.2; 3])?];
        let extra_channel_info: Vec<ExtraChannelInfo> = Vec::new();

        let ref_positions = vec![PatchReferencePosition {
            reference: 0,
            x0: 2,
            y0: 0,
            xsize: 3,
            ysize: 1,
        }];
        let positions = vec![PatchPosition {
            x: 2,
            y: 0,
            ref_pos_idx: 0,
        }];
        let blendings = vec![PatchBlending {
            mode: PatchBlendMode::Add,
            alpha_channel: 0,
            clamp: false, // Clamping set to false
        }];
        let mut patches_dict = PatchesDictionary {
            positions,
            ref_positions,
            blendings,
            blendings_stride: 1 + extra_channel_info.len(),
            patch_tree: Vec::new(),
            num_patches: Vec::new(),
            sorted_patches_y0: Vec::new(),
            sorted_patches_y1: Vec::new(),
        };
        patches_dict.compute_patch_tree()?;

        let mut r_data: Vec<f32> = vec![0.5; xsize];
        let mut g_data: Vec<f32> = vec![0.5; xsize];
        let mut b_data: Vec<f32> = vec![0.5; xsize];
        let mut row_slices: Vec<&mut [f32]> = vec![&mut r_data, &mut g_data, &mut b_data];

        let mut expected_r: Vec<f32> = vec![0.5; xsize];
        for r in expected_r.iter_mut().take(5).skip(2) {
            *r = 0.5 + 0.2
        }

        patches_dict.add_one_row(
            &mut row_slices,
            (0, y_coord),
            xsize,
            &extra_channel_info,
            &ref_frames,
            &mut vec![],
            &mut vec![],
        );

        assert_all_almost_abs_eq(&r_data, &expected_r, MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&g_data, &expected_r, MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&b_data, &expected_r, MAX_ABS_DELTA);
        Ok(())
    }

    #[test]
    fn test_add_one_row_overlapping_replace() -> Result<()> {
        let xsize = 10;
        let y_coord = 0;

        let main_ref_frame1 = create_reference_frame(xsize, 1, &[1.0; 3])?;
        let main_ref_frame2 = create_reference_frame(xsize, 1, &[2.0; 3])?;

        let ref_frames = vec![main_ref_frame1, main_ref_frame2];
        let extra_channel_info: Vec<ExtraChannelInfo> = Vec::new();

        let ref_positions = vec![
            PatchReferencePosition {
                reference: 0, // Points to main_ref_frame1
                x0: 0,
                y0: 0,
                xsize: 4,
                ysize: 1,
            },
            PatchReferencePosition {
                reference: 1, // Points to main_ref_frame2
                x0: 0,
                y0: 0,
                xsize: 3,
                ysize: 1,
            },
        ];
        let positions = vec![
            PatchPosition {
                x: 2,
                y: 0,
                ref_pos_idx: 0,
            }, // P1: canvas [2..6] with 1.0
            PatchPosition {
                x: 4,
                y: 0,
                ref_pos_idx: 1,
            }, // P2: canvas [4..7] with 2.0
        ];
        let blendings = vec![
            PatchBlending {
                mode: PatchBlendMode::Replace,
                alpha_channel: 0,
                clamp: false, // Clamping set to false
            }, // For P1
            PatchBlending {
                mode: PatchBlendMode::Replace,
                alpha_channel: 0,
                clamp: false, // Clamping set to false
            }, // For P2
        ];
        let mut patches_dict = PatchesDictionary {
            positions,
            ref_positions,
            blendings,
            blendings_stride: 1 + extra_channel_info.len(),
            patch_tree: Vec::new(),
            num_patches: Vec::new(),
            sorted_patches_y0: Vec::new(),
            sorted_patches_y1: Vec::new(),
        };
        patches_dict.compute_patch_tree()?;

        let mut r_data: Vec<f32> = vec![0.0; xsize];
        let mut g_data: Vec<f32> = vec![0.0; xsize];
        let mut b_data: Vec<f32> = vec![0.0; xsize];
        let mut row_slices: Vec<&mut [f32]> = vec![&mut r_data, &mut g_data, &mut b_data];

        let expected_r: Vec<f32> = vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0];

        patches_dict.add_one_row(
            &mut row_slices,
            (0, y_coord),
            xsize,
            &extra_channel_info,
            &ref_frames,
            &mut vec![],
            &mut vec![],
        );

        assert_all_almost_abs_eq(&r_data, &expected_r, MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&g_data, &expected_r, MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&b_data, &expected_r, MAX_ABS_DELTA);
        Ok(())
    }

    #[test]
    fn test_add_one_row_blend_above_ec_alpha_non_associated() -> Result<()> {
        let xsize = 1;
        let y_coord = 0;

        let initial_color_val = 0.1;
        let initial_ec0_alpha = 0.4;
        let ref_color_val = 0.8;
        let ref_ec0_alpha_val = 0.5;

        let ec_info = vec![ExtraChannelInfo::new(
            true,
            ExtraChannel::Alpha,
            BitDepth::f32(),
            0,
            "AlphaEC".to_string(),
            false, // alpha_associated = false
            None,
            None,
        )];

        let main_ref_frame = create_reference_frame(
            xsize,
            1,
            &[
                ref_color_val,
                ref_color_val,
                ref_color_val,
                ref_ec0_alpha_val,
            ],
        )?;

        let ref_frames = vec![main_ref_frame];

        let ref_positions = vec![PatchReferencePosition {
            reference: 0,
            x0: 0,
            y0: 0,
            xsize: 1,
            ysize: 1,
        }];
        let positions = vec![PatchPosition {
            x: 0,
            y: 0,
            ref_pos_idx: 0,
        }];
        let blendings = vec![
            PatchBlending {
                mode: PatchBlendMode::BlendAbove,
                alpha_channel: 0, // Alpha for color is EC0
                clamp: false,     // Clamping set to false
            }, // Color
            PatchBlending {
                mode: PatchBlendMode::BlendAbove,
                alpha_channel: 0, // Alpha for EC0 is EC0 itself
                clamp: false,     // Clamping set to false
            }, // EC0
        ];
        let mut patches_dict = PatchesDictionary {
            positions,
            ref_positions,
            blendings,
            blendings_stride: 1 + ec_info.len(), // Color + 1 EC
            patch_tree: Vec::new(),
            num_patches: Vec::new(),
            sorted_patches_y0: Vec::new(),
            sorted_patches_y1: Vec::new(),
        };
        patches_dict.compute_patch_tree()?;

        let mut r_data = vec![initial_color_val; xsize];
        let mut g_data = vec![initial_color_val; xsize];
        let mut b_data = vec![initial_color_val; xsize];
        let mut ec0_data = vec![initial_ec0_alpha; xsize];
        let mut row_slices: Vec<&mut [f32]> =
            vec![&mut r_data, &mut g_data, &mut b_data, &mut ec0_data];

        // Calculations based on C++ logic for non-associated alpha:
        // OutputAlpha = OldAlpha + PatchAlpha * (1 - OldAlpha)
        // OutputColor = (OldColor * OldAlpha * (1 - PatchAlpha) + PatchColor * PatchAlpha) / OutputAlpha
        // (If OutputAlpha is very small, OutputColor is 0)
        let canvas_alpha_val = initial_ec0_alpha; // old_alpha
        let patch_alpha_val = ref_ec0_alpha_val; // ref_alpha

        let expected_ec0 = canvas_alpha_val + patch_alpha_val * (1.0 - canvas_alpha_val);

        let canvas_color_val = initial_color_val; // old_color
        let patch_color_val = ref_color_val; // ref_color (straight)

        let expected_color = if expected_ec0.abs() < 1e-5 {
            // Threshold similar to kSmallAlpha
            0.0
        } else {
            (canvas_color_val * canvas_alpha_val * (1.0 - patch_alpha_val)
                + patch_color_val * patch_alpha_val)
                / expected_ec0
        };

        patches_dict.add_one_row(
            &mut row_slices,
            (0, y_coord),
            xsize,
            &ec_info,
            &ref_frames,
            &mut vec![],
            &mut vec![],
        );

        assert_all_almost_abs_eq(&r_data, &vec![expected_color], MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&g_data, &vec![expected_color], MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&b_data, &vec![expected_color], MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&ec0_data, &vec![expected_ec0], MAX_ABS_DELTA);
        Ok(())
    }

    #[test]
    fn test_add_one_row_blend_above_ec_alpha_associated() -> Result<()> {
        let xsize = 1;
        let y_coord = 0;

        let initial_color_val = 0.1; // Canvas color, assumed associated
        let initial_ec0_alpha = 0.4; // Canvas alpha
        let ref_color_val = 0.8; // Patch color, straight (non-associated)
        let ref_ec0_alpha_val = 0.5; // Patch alpha

        let ec_info = vec![ExtraChannelInfo::new(
            true,
            ExtraChannel::Alpha,
            BitDepth::f32(),
            0,
            "AlphaEC".to_string(),
            true, // alpha_associated = true
            None,
            None,
        )];

        let main_ref_frame = create_reference_frame(
            xsize,
            1,
            &[
                ref_color_val,
                ref_color_val,
                ref_color_val,
                ref_ec0_alpha_val,
            ],
        )?;

        let ref_frames = vec![main_ref_frame];

        let ref_positions = vec![PatchReferencePosition {
            reference: 0,
            x0: 0,
            y0: 0,
            xsize: 1,
            ysize: 1,
        }];
        let positions = vec![PatchPosition {
            x: 0,
            y: 0,
            ref_pos_idx: 0,
        }];
        let blendings = vec![
            PatchBlending {
                mode: PatchBlendMode::BlendAbove,
                alpha_channel: 0,
                clamp: false, // Clamping set to false
            }, // Color
            PatchBlending {
                mode: PatchBlendMode::BlendAbove,
                alpha_channel: 0,
                clamp: false, // Clamping set to false
            }, // EC0
        ];
        let mut patches_dict = PatchesDictionary {
            positions,
            ref_positions,
            blendings,
            blendings_stride: 1 + ec_info.len(),
            patch_tree: Vec::new(),
            num_patches: Vec::new(),
            sorted_patches_y0: Vec::new(),
            sorted_patches_y1: Vec::new(),
        };
        patches_dict.compute_patch_tree()?;

        let mut r_data = vec![initial_color_val; xsize];
        let mut g_data = vec![initial_color_val; xsize];
        let mut b_data = vec![initial_color_val; xsize];
        let mut ec0_data = vec![initial_ec0_alpha; xsize];
        let mut row_slices: Vec<&mut [f32]> =
            vec![&mut r_data, &mut g_data, &mut b_data, &mut ec0_data];

        let expected_ec0 = ref_ec0_alpha_val + initial_ec0_alpha * (1.0 - ref_ec0_alpha_val);

        let expected_color = ref_color_val + initial_color_val * (1.0 - ref_ec0_alpha_val);

        patches_dict.add_one_row(
            &mut row_slices,
            (0, y_coord),
            xsize,
            &ec_info,
            &ref_frames,
            &mut vec![],
            &mut vec![],
        );

        assert_all_almost_abs_eq(&ec0_data, &vec![expected_ec0], MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&r_data, &vec![expected_color], MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&g_data, &vec![expected_color], MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&b_data, &vec![expected_color], MAX_ABS_DELTA);
        Ok(())
    }

    #[test]
    fn test_add_one_row_mul_blend() -> Result<()> {
        let xsize = 2;
        let y_coord = 0;

        let initial_vals = [0.5, 2.0];
        let ref_vals = [0.8, 0.7];

        let main_ref_frame = create_reference_frame_single_row(&[ref_vals; 3])?;
        let dummy_ref_frame1 = create_reference_frame_single_row(&[[0.0; 2]; 3])?;
        let dummy_ref_frame2 = create_reference_frame_single_row(&[[0.0; 2]; 3])?;

        let ref_frames = vec![main_ref_frame, dummy_ref_frame1, dummy_ref_frame2];
        let extra_channel_info: Vec<ExtraChannelInfo> = Vec::new();

        let ref_positions = vec![PatchReferencePosition {
            reference: 0,
            x0: 0,
            y0: 0,
            xsize,
            ysize: 1,
        }];
        let positions = vec![PatchPosition {
            x: 0,
            y: 0,
            ref_pos_idx: 0,
        }];

        // Test Mul (always without clamp as per new instruction)
        let blendings = vec![PatchBlending {
            mode: PatchBlendMode::Mul,
            alpha_channel: 0,
            clamp: false, // Clamping set to false
        }];
        let mut dict = PatchesDictionary {
            positions: positions.clone(),
            ref_positions: ref_positions.clone(),
            blendings,
            blendings_stride: 1, // Only color channels
            patch_tree: Vec::new(),
            num_patches: Vec::new(),
            sorted_patches_y0: Vec::new(),
            sorted_patches_y1: Vec::new(),
        };
        dict.compute_patch_tree()?;

        let mut r_data = initial_vals;
        let mut g_data = initial_vals;
        let mut b_data = initial_vals;
        let mut slices: Vec<&mut [f32]> = vec![&mut r_data, &mut g_data, &mut b_data];
        dict.add_one_row(
            &mut slices,
            (0, y_coord),
            xsize,
            &extra_channel_info,
            &ref_frames,
            &mut vec![],
            &mut vec![],
        );

        let expected_vals = [0.5 * 0.8, 2.0 * 0.7]; // [0.4, 1.4]
        assert_all_almost_abs_eq(&r_data, &expected_vals, MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&g_data, &expected_vals, MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&b_data, &expected_vals, MAX_ABS_DELTA);

        Ok(())
    }

    #[test]
    fn test_add_one_row_none_blend() -> Result<()> {
        let xsize = 5;
        let y_coord = 0;

        let main_ref_frame = create_reference_frame(xsize, 1, &[100.0; 3])?;
        let dummy_ref_frame1 = create_reference_frame(xsize, 1, &[0.0; 3])?;
        let dummy_ref_frame2 = create_reference_frame(xsize, 1, &[0.0; 3])?;

        let ref_frames = vec![main_ref_frame, dummy_ref_frame1, dummy_ref_frame2];
        let extra_channel_info: Vec<ExtraChannelInfo> = Vec::new();

        let ref_positions = vec![PatchReferencePosition {
            reference: 0,
            x0: 0,
            y0: 0,
            xsize: 3,
            ysize: 1,
        }];
        let positions = vec![PatchPosition {
            x: 1,
            y: 0,
            ref_pos_idx: 0,
        }];
        let blendings = vec![PatchBlending {
            mode: PatchBlendMode::None,
            alpha_channel: 0,
            clamp: false, // Clamping set to false
        }];

        let mut patches_dict = PatchesDictionary {
            positions,
            ref_positions,
            blendings,
            blendings_stride: 1, // Only color channels
            patch_tree: Vec::new(),
            num_patches: Vec::new(),
            sorted_patches_y0: Vec::new(),
            sorted_patches_y1: Vec::new(),
        };
        patches_dict.compute_patch_tree()?;

        let initial_data: Vec<f32> = (0..xsize).map(|i| i as f32 * 0.1 + 0.05).collect();
        let mut r_data = initial_data.clone();
        let mut g_data = initial_data.clone();
        let mut b_data = initial_data.clone();
        let mut row_slices: Vec<&mut [f32]> = vec![&mut r_data, &mut g_data, &mut b_data];

        patches_dict.add_one_row(
            &mut row_slices,
            (0, y_coord),
            xsize,
            &extra_channel_info,
            &ref_frames,
            &mut vec![],
            &mut vec![],
        );

        assert_all_almost_abs_eq(&r_data, &initial_data, MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&g_data, &initial_data, MAX_ABS_DELTA);
        assert_all_almost_abs_eq(&b_data, &initial_data, MAX_ABS_DELTA);
        Ok(())
    }
}
