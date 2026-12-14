// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::sync::PoisonError;

use crate::api::JxlOutputBuffer;
use crate::error::Result;
use crate::image::{Image, Rect};

/// Test switch for the in-task render of `decode_groups_parallel`.
pub(super) fn inline_render_disabled() -> bool {
    #[cfg(test)]
    return inline_render_tests::DISABLE.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    false
}

/// Sets the flag if dropped while unwinding.
pub(super) struct FailOnUnwind<'a>(pub(super) &'a std::sync::atomic::AtomicBool);

impl Drop for FailOnUnwind<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Renders the groups of a one-shot parallel VarDCT decode in the decode
/// tasks (see `LowMemoryRenderPipeline::one_shot_work_items`), each into its
/// own fragment of the output. Without `needs_neighbours` a group renders
/// right after its decode; otherwise its decoded input is published, and it
/// renders once every group of its 3x3 neighbourhood is decoded.
pub(super) struct InlineRender<'o, 'p> {
    items: Vec<crate::render::low_memory_pipeline::group_scheduler::RenderWorkItem>,
    layouts: Vec<Vec<(usize, usize, usize, Rect)>>,
    fragments: Vec<std::sync::Mutex<Option<Vec<Option<JxlOutputBuffer<'o>>>>>>,
    col_offsets: Vec<Vec<usize>>,
    /// Item indices of each group.
    group_items: Vec<Vec<usize>>,
    ctx_pool: crate::render::low_memory_pipeline::ContextPool<'p>,
    groups: (usize, usize),
    pub(super) needs_neighbours: bool,
    /// Decoded inputs, published by `publish` and released back to the pixel
    /// pool as soon as every group in their 3x3 neighbourhood has rendered.
    inputs: Vec<
        std::sync::Mutex<
            Option<
                std::sync::Arc<crate::render::low_memory_pipeline::group_scheduler::InputBuffer>,
            >,
        >,
    >,
    /// Per group: groups of its 3x3 neighbourhood not yet decoded.
    waiting: Vec<std::sync::atomic::AtomicUsize>,
    /// Per group: groups of its 3x3 neighbourhood that still need to read its input.
    remaining_readers: Vec<std::sync::atomic::AtomicUsize>,
    /// Groups whose neighbourhood is decoded, not yet rendered.
    ready: std::sync::Mutex<Vec<usize>>,
    rendered: std::sync::atomic::AtomicUsize,
    /// Set when a worker fails, so the others stop waiting.
    pub(super) failed: std::sync::atomic::AtomicBool,
}

impl<'o, 'p> InlineRender<'o, 'p> {
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn new(
        items: Vec<crate::render::low_memory_pipeline::group_scheduler::RenderWorkItem>,
        layouts: Vec<Vec<(usize, usize, usize, Rect)>>,
        fragments: Vec<Vec<Option<JxlOutputBuffer<'o>>>>,
        col_offsets: Vec<Vec<usize>>,
        groups: (usize, usize),
        ctx_pool: crate::render::low_memory_pipeline::ContextPool<'p>,
        needs_neighbours: bool,
    ) -> Self {
        let num_groups = groups.0 * groups.1;
        let mut group_items = vec![Vec::new(); num_groups];
        for (i, item) in items.iter().enumerate() {
            group_items[item.gy * groups.0 + item.gx].push(i);
        }
        let mut this = Self {
            items,
            layouts,
            fragments: fragments
                .into_iter()
                .map(|f| std::sync::Mutex::new(Some(f)))
                .collect(),
            col_offsets,
            group_items,
            ctx_pool,
            groups,
            needs_neighbours,
            inputs: (0..num_groups)
                .map(|_| std::sync::Mutex::new(None))
                .collect(),
            waiting: Vec::new(),
            remaining_readers: Vec::new(),
            ready: std::sync::Mutex::new(Vec::new()),
            rendered: std::sync::atomic::AtomicUsize::new(0),
            failed: std::sync::atomic::AtomicBool::new(false),
        };
        this.waiting = (0..num_groups)
            .map(|g| std::sync::atomic::AtomicUsize::new(this.neighbourhood(g).count()))
            .collect();
        this.remaining_readers = (0..num_groups)
            .map(|g| std::sync::atomic::AtomicUsize::new(this.neighbourhood(g).count()))
            .collect();
        this
    }

    /// Group `g` and its (up to 8) neighbours.
    fn neighbourhood(&self, g: usize) -> impl Iterator<Item = usize> + use<> {
        let (xs, ys) = self.groups;
        let (gx, gy) = (g % xs, g / xs);
        let x0 = gx.saturating_sub(1);
        let x1 = (gx + 1).min(xs - 1);
        let y0 = gy.saturating_sub(1);
        let y1 = (gy + 1).min(ys - 1);
        (y0..=y1).flat_map(move |y| (x0..=x1).map(move |x| y * xs + x))
    }

    /// Renders every item of group `g` from `input`, its decoded colour
    /// channels, reading neighbours through `view`.
    pub(super) fn render(
        &self,
        view: &crate::render::low_memory_pipeline::PipelineReadView<'_>,
        g: usize,
        input: &crate::render::low_memory_pipeline::group_scheduler::InputBuffer,
    ) -> Result<()> {
        let mut ctx = self.ctx_pool.take()?;
        for &i in &self.group_items[g] {
            let slot_bufs = self.fragments[i]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            let Some(mut slot_bufs) = slot_bufs else {
                continue;
            };
            let mut local_bufs: crate::util::SmallVec<[Option<JxlOutputBuffer<'_>>; 8]> = slot_bufs
                .iter_mut()
                .enumerate()
                .map(|(slot_idx, frag_opt)| {
                    let frag = frag_opt.as_mut()?;
                    let cr = self.layouts[i]
                        .iter()
                        .find(|&&(s, _, _, _)| s == slot_idx)
                        .map(|&(_, _, _, cr)| cr)?;
                    let col_offset = self.col_offsets[i][slot_idx];
                    Some(frag.rect(Rect {
                        origin: (cr.origin.0 - col_offset, cr.origin.1),
                        size: cr.size,
                    }))
                })
                .collect();
            view.render_group_with_data(ctx.get_mut(), g, input, &self.items[i], &mut local_bufs)?;
        }
        Ok(())
    }

    /// Renders every item of Modular group `g` directly from its 3 decoded
    /// `ModularChannel` planes and recycles the planes back into `worker`.
    /// Uses the zero-context `render_direct_modular_rgb8` fast path when
    /// applicable, falling back to full pipeline rendering otherwise.
    pub(super) fn render_modular(
        &self,
        view: &crate::render::low_memory_pipeline::PipelineReadView<'_>,
        g: usize,
        channels: [crate::frame::modular::ModularChannel; 3],
        worker: &mut crate::frame::modular::InlineModularWorker,
    ) -> Result<()> {
        let items = &self.group_items[g];
        if items.is_empty() {
            worker.recycle_channels(channels);
            return Ok(());
        }
        let mut fallback_input: Option<
            crate::render::low_memory_pipeline::group_scheduler::InputBuffer,
        > = None;
        let mut channels_opt = Some(channels);
        let mut ctx_opt = None;

        for &i in items {
            let slot_bufs = self.fragments[i]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            let Some(mut slot_bufs) = slot_bufs else {
                continue;
            };
            let mut local_bufs: crate::util::SmallVec<[Option<JxlOutputBuffer<'_>>; 8]> = slot_bufs
                .iter_mut()
                .enumerate()
                .map(|(slot_idx, frag_opt)| {
                    let frag = frag_opt.as_mut()?;
                    let cr = self.layouts[i]
                        .iter()
                        .find(|&&(s, _, _, _)| s == slot_idx)
                        .map(|&(_, _, _, cr)| cr)?;
                    let col_offset = self.col_offsets[i][slot_idx];
                    Some(frag.rect(Rect {
                        origin: (cr.origin.0 - col_offset, cr.origin.1),
                        size: cr.size,
                    }))
                })
                .collect();
            if let Some(ch) = channels_opt.as_ref()
                && view.render_direct_modular_rgb8(
                    [&ch[0].data, &ch[1].data, &ch[2].data],
                    &self.items[i],
                    &mut local_bufs,
                )
            {
                continue;
            }
            let input = fallback_input.get_or_insert_with(|| {
                let ch = channels_opt.take().unwrap();
                view.input_buffer_with_data(ch.map(|c| c.data.into_raw()))
            });
            if ctx_opt.is_none() {
                ctx_opt = Some(self.ctx_pool.take()?);
            }
            view.render_group_with_data(
                ctx_opt.as_mut().unwrap().get_mut(),
                g,
                input,
                &self.items[i],
                &mut local_bufs,
            )?;
        }

        if let Some(ch) = channels_opt {
            worker.recycle_channels(ch);
        } else if let Some(mut input) = fallback_input {
            for raw in input.take_colour_data().into_iter().flatten() {
                worker.recycle_raw(raw);
            }
        }
        Ok(())
    }

    /// Publishes the decoded input of group `g` and queues the groups whose
    /// neighbourhood is now complete.
    pub(super) fn publish(
        &self,
        g: usize,
        input: crate::render::low_memory_pipeline::group_scheduler::InputBuffer,
    ) {
        let prev = self.inputs[g]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(std::sync::Arc::new(input));
        if prev.is_some() {
            unreachable!("group {g} decoded twice");
        }
        for n in self.neighbourhood(g) {
            // AcqRel: the worker that takes `n` sees every input published
            // before its count reached zero.
            if self.waiting[n].fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                self.ready
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(n);
            }
        }
    }

    pub(super) fn pop_ready(&self) -> Option<usize> {
        self.ready
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
    }

    /// Renders a group taken from `pop_ready`, releasing and recycling any
    /// neighbour inputs whose final consumer just finished rendering.
    pub(super) fn render_decoded(
        &self,
        view: &crate::render::low_memory_pipeline::PipelineReadView<'_>,
        g: usize,
        pixel_pool: &std::sync::Mutex<Vec<[Image<f32>; 3]>>,
    ) -> Result<()> {
        let (xs, ys) = self.groups;
        let (gx, gy) = (g % xs, g / xs);
        let mut snapshot: [Option<
            std::sync::Arc<crate::render::low_memory_pipeline::group_scheduler::InputBuffer>,
        >; 9] = std::array::from_fn(|_| None);
        for dy in -1isize..=1 {
            let ny = gy as isize + dy;
            if ny < 0 || ny >= ys as isize {
                continue;
            }
            for dx in -1isize..=1 {
                let nx = gx as isize + dx;
                if nx < 0 || nx >= xs as isize {
                    continue;
                }
                let n = ny as usize * xs + nx as usize;
                let slot = ((dy + 1) * 3 + (dx + 1)) as usize;
                snapshot[slot] = self.inputs[n]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone();
            }
        }

        let render_res = {
            let slots: [Option<&crate::render::low_memory_pipeline::group_scheduler::InputBuffer>;
                9] = std::array::from_fn(|i| snapshot[i].as_deref());
            let center = slots[4].expect("queued groups are decoded");
            let neighbours = crate::render::low_memory_pipeline::InlineNeighbours {
                groups: self.groups,
                center: (gx, gy),
                slots,
            };
            self.render(&view.with_neighbours(neighbours), g, center)
        };
        drop(snapshot);
        render_res?;

        for n in self.neighbourhood(g) {
            if self.remaining_readers[n].fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                let arc = self.inputs[n]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                if let Some(arc) = arc
                    && let Ok(mut input) = std::sync::Arc::try_unwrap(arc)
                    && let [Some(a), Some(b), Some(c)] = input.take_colour_data()
                {
                    pixel_pool
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push([Image::from_raw(a), Image::from_raw(b), Image::from_raw(c)]);
                }
            }
        }

        self.rendered
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    pub(super) fn all_rendered(&self) -> bool {
        self.rendered.load(std::sync::atomic::Ordering::Acquire) == self.inputs.len()
    }
}

#[cfg(test)]
pub(super) mod inline_render_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// Sends the groups through the separate store-and-render pass instead.
    pub(super) static DISABLE: AtomicBool = AtomicBool::new(false);
    /// Groups rendered by their decode task.
    pub(in super::super) static USES: AtomicUsize = AtomicUsize::new(0);

    /// libjxl v0.12 multi-group files, each rendered by the decode tasks;
    /// the output must match the separate render pass exactly. 272x264 (2x2
    /// groups): a q75 4:4:4 JPEG transcode and a d1 `--faster_decoding=4`
    /// file, whose renders read no neighbouring pixels, and a d1 e7 file
    /// (EPF and gaborish) whose renders do; 520x264 (3x2 groups): a q90
    /// 4:2:0 JPEG transcode (chroma upsampling reads neighbours).
    #[test]
    fn groups_render_in_decode_tasks() {
        use crate::api::decoder::tests::decode;
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/testdata");
        for name in [
            "inline-render/crop_272x264_444.jxl",
            "inline-render/crop_272x264_fd4.jxl",
            "inline-render/crop_272x264_d1e7.jxl",
            "jpeg-multigroup/crop_520x264_420.jxl",
        ] {
            let data = std::fs::read(dir.join(name)).unwrap();
            let before = USES.load(Ordering::Relaxed);
            let (_, inline) = decode(&data, usize::MAX, false, false, None).unwrap();
            assert!(
                USES.load(Ordering::Relaxed) > before,
                "{name}: groups not rendered by their decode task"
            );
            DISABLE.store(true, Ordering::Relaxed);
            let separate = decode(&data, usize::MAX, false, false, None);
            DISABLE.store(false, Ordering::Relaxed);
            let (_, separate) = separate.unwrap();
            assert_eq!(inline.len(), separate.len());
            for (a, b) in inline[0].iter().zip(&separate[0]) {
                assert_eq!(a.size(), b.size());
                for y in 0..a.size().1 {
                    assert!(a.row(y) == b.row(y), "{name}: row {y} differs");
                }
            }
        }
    }
}
