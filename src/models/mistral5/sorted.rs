use super::Mistral5;
use super::experts::Experts;
use super::rows::CODES;
use crate::device::{Device, Digits, Frame, Plane, Res, grid, ptr};
use crate::kernels::experts::{EXPERT_VALUES, EXPERTS, INNER, LATENT, PACKED_GROUP};
use crate::kernels::fast::gpu::multiply_ptx_name;
use crate::kernels::fast::{ROWS, TURNED};
use crate::kernels::rounded::gpu::stream_ptx_name;
use crate::kernels::rounded::{AHEAD, HALVES, LINE};
use crate::kernels::{BEND, BLOCK, LEAN, STORE, TILE_ROWS, WARP_TOKENS, whole};
use crate::profile::Work;
use cuda_core::DeviceBuffer;
use std::ptr::{null, null_mut};

const PAIRED: u32 = 2;
const _: () = assert!(whole::HELD == PAIRED * WARP_TOKENS);

pub struct Sorted {
    pub counts: DeviceBuffer<u32>,
    pub tokens: DeviceBuffer<u32>,
    pub places: DeviceBuffer<u32>,
    pub items: DeviceBuffer<u32>,
}

impl Sorted {
    pub fn new(device: &Device, pairs: usize) -> Res<Self> {
        Ok(Self {
            counts: device.zeroed(2 * EXPERTS)?,
            tokens: device.zeroed(pairs)?,
            places: device.zeroed(pairs)?,
            items: device.zeroed(3 * (EXPERTS + pairs / WARP_TOKENS as usize))?,
        })
    }
}

impl Mistral5 {
    fn sort_pairs(&self, tokens: usize, group: usize) -> Res<usize> {
        let (s, g, room) = (self.device.now(), &self.gpu.pairs, &self.experts);
        let used = self.config.used_experts;
        let pairs = tokens * used;
        let most = EXPERTS + pairs / group;
        let (sorted, ids) = (&room.sorted, ptr(&room.ids));
        let (counts, places) = (ptr(&sorted.counts), ptr(&sorted.places));
        let blocks = || grid(pairs.div_ceil(BLOCK as usize), BLOCK);
        self.device.timed("sort", 16 * pairs, || unsafe {
            g.count_pairs(s, blocks(), ids, pairs as u32, counts, places)?;
            let cut = grid(1, EXPERTS as u32);
            g.cut_items(
                s,
                cut,
                counts,
                group as u32,
                ptr(&sorted.items),
                most as u32,
            )?;
            let (starts, tokens) = (counts.add(EXPERTS), ptr(&sorted.tokens));
            Ok(g.place_pairs(
                s,
                blocks(),
                ids,
                pairs as u32,
                used as u32,
                starts,
                places,
                tokens,
            )?)
        })?;
        Ok(most)
    }

    pub fn whole_latent(&self, tokens: usize) -> Res<()> {
        let latent = &self.experts.latent;
        let digits = latent.fill(LATENT, 1, CODES);
        let (values, codes) = (ptr(&latent.values) as *const u16, digits.codes as *mut u32);
        self.device
            .timed("round_rows", 3 * tokens * LATENT, || unsafe {
                Ok(self.gpu.whole.round_rows(
                    self.device.now(),
                    grid(tokens, BLOCK),
                    values,
                    LATENT as u32,
                    codes,
                    digits.tops,
                )?)
            })
    }

    pub fn many_experts(&self, tokens: usize, e: &Experts) -> Res<()> {
        let (s, g, room) = (self.device.now(), &self.device.fast, &self.experts);
        let (module, most) = (g.as_cuda_module(), self.device.most_shared);
        let used = self.config.used_experts;
        let columns = match self.digits_for(tokens) {
            1 => PAIRED as usize,
            _ => 1,
        };
        let count = self.sort_pairs(tokens, columns * WARP_TOKENS as usize)?;
        let Digits {
            codes: x,
            tops,
            count: digits,
            ..
        } = room.latent.digits();
        let (up, narrow) = (ptr(&e.up.codes) as *const u8, ptr(&e.up.narrow));
        let (down, down_scales) = (ptr(&e.down.codes), ptr(&e.down.scales));
        let (items, tokens_of) = (ptr(&room.sorted.items), ptr(&room.sorted.tokens));
        let (bent, pieces) = (ptr(&room.bent), ptr(&room.pieces));
        let (inner, latent) = (INNER as u32, LATENT as u32);
        let work = Work {
            bytes: EXPERTS * EXPERT_VALUES / 64 * PACKED_GROUP,
            products: digits * tokens * used * EXPERT_VALUES / 4,
        };
        macro_rules! both_ways {
            ($digits:literal) => {{
                let frame = Frame::digits(true, $digits, 1, 2);
                self.device.measured("experts_up", work, || unsafe {
                    let name = multiply_ptx_name::<ROWS, $digits, 1, 2, { BEND }>();
                    self.device.widen(module, name, most)?;
                    Ok(g.multiply::<ROWS, $digits, 1, 2, { BEND }>(
                        s,
                        frame.items(INNER, count)?,
                        up,
                        narrow as *const u8,
                        x,
                        tops,
                        tokens_of,
                        null_mut(),
                        bent,
                        inner,
                        latent,
                        latent,
                        latent,
                        0,
                        items,
                    )?)
                })?;
                self.device.measured("experts_down", work, || unsafe {
                    let name = multiply_ptx_name::<TURNED, $digits, 1, 2, { STORE }>();
                    self.device.widen(module, name, most)?;
                    Ok(g.multiply::<TURNED, $digits, 1, 2, { STORE }>(
                        s,
                        frame.items(LATENT, count)?,
                        down,
                        down_scales,
                        bent,
                        null(),
                        null(),
                        pieces,
                        null_mut(),
                        latent,
                        inner,
                        inner,
                        inner,
                        0,
                        items,
                    )?)
                })
            }};
        }
        let rounded = &self.device.rounded;
        let inside = Digits::behind(bent, tokens * used * INNER, 1, 0);
        if digits == 1 {
            self.device.measured("experts_up", work, || unsafe {
                let g = &self.gpu.whole;
                self.device.widen(g.as_cuda_module(), "experts_up", most)?;
                let weights = Plane::whole(up, LATENT / 2, EXPERTS * INNER);
                Ok(g.experts_up(
                    s,
                    Frame::experts_up().launch((count as u32, 1, 1)),
                    weights.described(LINE / 2, TILE_ROWS)?,
                    narrow,
                    x,
                    tops,
                    tokens_of,
                    inside.codes,
                    inside.tops as *mut u8,
                    items,
                )?)
            })?;
            let module = rounded.as_cuda_module();
            return self.device.measured("experts_down", work, || unsafe {
                let name = stream_ptx_name::<HALVES, 4, PAIRED, 1, LEAN>();
                self.device.widen(module, name, most)?;
                let (tall, ahead, lines) = (PAIRED * WARP_TOKENS, 4 * AHEAD, EXPERTS * INNER);
                let weights = Plane::whole(down, LATENT / 2, lines);
                let weight_scales = Plane::whole(down_scales, LATENT, lines / 32);
                let input = Plane::whole(inside.codes, INNER, tokens * used);
                let input_scales =
                    Plane::whole(inside.tops as *const u8, INNER / 32, tokens * used);
                Ok(rounded.stream::<HALVES, 4, PAIRED, 1, LEAN>(
                    s,
                    Frame::streamed(true, 4, PAIRED, 1).items(LATENT, count)?,
                    weights.described(LINE / 2, LINE)?,
                    weight_scales.described(TILE_ROWS, ahead)?,
                    input.described(LINE, tall)?,
                    input_scales.described(ahead, tall)?,
                    0,
                    pieces,
                    null_mut(),
                    null_mut(),
                    0,
                    latent,
                    inner / LINE,
                    inner / LINE,
                    0,
                    items,
                )?)
            });
        }
        match digits {
            4 => both_ways!(4),
            _ => both_ways!(3),
        }
    }
}
