use super::Mistral5;
use super::crowd::MOST_ROWS;
use super::rows::{Change, OPENED, Parts, Rows, Space, WHOLE};
use super::sorted::Sorted;
use crate::columns::{Columns, PartsProduct, Product};
use crate::device::{Device, DigitBatch, Digits, Res, Weights, grid, ptr, turns};
use crate::kernels::expert_up::{HELD_PAIRS, HELD_ROWS, HELD_THREADS, held_bytes};
use crate::kernels::experts::{EXPERTS, INNER, ITEM, LATENT, MOST_PAIRS, NONE};
use crate::kernels::packed::SMS;
use crate::kernels::{ADD, BEND, LEAN, STORE};
use cuda_core::{DeviceBuffer, LaunchConfig};
use std::ptr::null_mut;

const LIFTERS_OF_ONE: usize = 512;
pub const LIFTERS: usize = 768;
pub const SCATTERED: usize = 32;
pub const MOST_USED: usize = MOST_PAIRS / MOST_ROWS;
const _: () = assert!(HELD_ROWS * MOST_USED < HELD_PAIRS && SCATTERED <= MOST_ROWS);

pub struct UpCodes {
    pub codes: DeviceBuffer<u64>,
    pub narrow: DeviceBuffer<u64>,
}

pub struct Experts {
    pub router: Weights,
    pub bias: DeviceBuffer<f32>,
    pub enter: Weights,
    pub latent_norm: DeviceBuffer<f32>,
    pub leave: Weights,
    pub up: UpCodes,
    pub down: Columns,
}

pub struct Feed {
    pub up: Weights,
    pub down: Vec<(Weights, Option<Columns>)>,
    pub experts: Option<Experts>,
}

pub struct ExpertBuffers {
    pub latent: Rows,
    pub ids: DeviceBuffer<u32>,
    inner: DeviceBuffer<f32>,
    pub pieces: DeviceBuffer<f32>,
    router: DeviceBuffer<f32>,
    shares: DeviceBuffer<f32>,
    items: DeviceBuffer<u32>,
    in_order: DeviceBuffer<u32>,
    groups: DeviceBuffer<u32>,
    grouped: DeviceBuffer<u32>,
    distinct: DeviceBuffer<u32>,
    pub sorted: Sorted,
    pub bent: DeviceBuffer<u8>,
    update: DeviceBuffer<f32>,
}

impl ExpertBuffers {
    pub fn new(device: &Device, space: Space, used: usize, hidden: usize) -> Res<Self> {
        let tokens = space.tokens;
        let pairs = tokens * used;
        let in_order: Vec<u32> = (0..MOST_PAIRS as u32).collect();
        Ok(Self {
            latent: Rows::new(device, space, LATENT)?.needs(WHOLE),
            ids: device.zeroed(pairs)?,
            inner: device.zeroed(MOST_PAIRS * INNER)?,
            pieces: device.zeroed(space.floats() * used * LATENT)?,
            router: device.zeroed(tokens * EXPERTS)?,
            shares: device.zeroed(pairs)?,
            items: device.zeroed(MOST_PAIRS * ITEM)?,
            in_order: DeviceBuffer::from_host(&device.stream, &in_order)?,
            groups: device.zeroed(3 * EXPERTS)?,
            grouped: device.zeroed(MOST_PAIRS)?,
            distinct: device.zeroed(1)?,
            sorted: Sorted::new(device, pairs)?,
            bent: device.zeroed(space.codes() * used * INNER)?,
            update: device.zeroed(tokens * hidden)?,
        })
    }
}

impl Mistral5 {
    pub fn start_experts(&self, tokens: usize, feed: &Feed) -> Res<()> {
        match &feed.experts {
            Some(experts) => self.device.beside(|| self.run_experts(tokens, experts)),
            None => Ok(()),
        }
    }

    fn run_experts(&self, tokens: usize, e: &Experts) -> Res<()> {
        let (s, g, used) = (
            self.device.now(),
            &self.gpu.experts,
            self.config.used_experts,
        );
        let (room, routed) = (&self.experts, &self.routed);
        let (ids, shares) = (ptr(&room.ids), ptr(&room.shares));
        let latent = ptr(&room.latent.values);
        let are_many = self.is_batch(tokens) && tokens > SCATTERED;
        let is_rounded = are_many && self.digits_for(tokens) == 1;
        let entered = self.ahead(tokens, || {
            if !is_rounded {
                return self.linear(tokens, "latent_in", &e.enter, routed, latent, STORE);
            }
            let input = routed.digits();
            self.batch(tokens, "latent_in", &e.enter, input, latent, LEAN)
        })?;
        self.linear(
            tokens,
            "router",
            &e.router,
            routed,
            ptr(&room.router),
            STORE,
        )?;
        self.device
            .timed("route", 8 * tokens * EXPERTS, || unsafe {
                let (logits, bias, scale) =
                    (ptr(&room.router), ptr(&e.bias), self.config.expert_scale);
                let count = used as u32;
                if self.is_few(tokens) {
                    let (blocks, items) = (grid(1, 32 * tokens as u32), ptr(&room.items));
                    return Ok(self
                        .gpu
                        .choose
                        .choose_few(s, blocks, logits, bias, ids, shares, items, count, scale)?);
                }
                let blocks = grid(tokens, 32);
                Ok(g.route(s, blocks, logits, bias, ids, shares, count, scale)?)
            })?;
        self.catch(entered)?;
        if is_rounded {
            self.whole_latent(tokens)?;
        } else if are_many {
            self.spread(tokens, LATENT, &room.latent, 0)?;
        }
        let places = if are_many {
            self.many_experts(tokens, e)?;
            ptr(&room.sorted.places)
        } else {
            if self.is_few(tokens) {
                self.few_experts(tokens, e)?;
            } else {
                self.paired_experts(tokens, e)?;
            }
            ptr(&room.in_order)
        };
        let values = ptr(&room.pieces);
        let parts = Parts {
            values,
            is_lean: is_rounded,
            places,
            apart: LATENT,
            count: used,
        };
        self.mix(tokens, parts, &room.shares, &e.latent_norm, &room.latent)?;
        let update = ptr(&room.update);
        let finish = self.finish(STORE);
        self.linear(tokens, "latent_out", &e.leave, &room.latent, update, finish)
    }

    fn distinct(&self, most: usize) -> Res<usize> {
        if self.device.profile.is_none() {
            return Ok(most);
        }
        let items = self.experts.items.to_host_vec(self.device.now())?;
        let used = items.chunks_exact(ITEM).take(most);
        Ok(used.filter(|item| item[0] != NONE).count())
    }

    fn few_experts(&self, tokens: usize, e: &Experts) -> Res<()> {
        let (s, g, room) = (self.device.now(), &self.gpu.experts, &self.experts);
        let (items, inner, latent) = (ptr(&room.items), ptr(&room.inner), ptr(&room.latent.values));
        let (codes, scales) = (ptr(&e.up.codes) as *const u32, ptr(&e.up.narrow));
        let count = tokens * self.config.used_experts;
        let bytes = self.distinct(count)? * INNER * (LATENT / 2 + size_of::<u64>());
        self.device.timed("expert_up", bytes, || unsafe {
            let threads = match tokens {
                1 => LIFTERS_OF_ONE,
                _ => self.lifters.get(),
            };
            let blocks = grid(SMS, threads as u32);
            let (ids, tokens, used) = (
                ptr(&room.ids),
                tokens as u32,
                self.config.used_experts as u32,
            );
            Ok(self
                .gpu
                .expert_up
                .expert_up(s, blocks, codes, scales, ids, latent, inner, tokens, used)?)
        })?;
        let active = self.count_active("experts", &room.inner, (count, INNER), false)?;
        let product = PartsProduct {
            name: "expert_down",
            tokens,
            items,
            count,
            input: inner,
            output: ptr(&room.pieces),
            active,
        };
        e.down
            .multiply_parts(&self.device, &self.gpu.columns, product)
    }

    fn paired_experts(&self, tokens: usize, e: &Experts) -> Res<()> {
        let (room, used) = (&self.experts, self.config.used_experts);
        for (first, rows) in turns(tokens, HELD_ROWS) {
            self.lift_pairs(first, rows, e)?;
        }
        let count = tokens * used;
        let active = self.count_active("experts", &room.inner, (count, INNER), false)?;
        let product = PartsProduct {
            name: "pairs_down",
            tokens,
            items: ptr(&room.items),
            count,
            input: ptr(&room.inner),
            output: ptr(&room.pieces),
            active,
        };
        e.down
            .multiply_parts(&self.device, &self.gpu.columns, product)
    }

    fn lift_pairs(&self, first: usize, tokens: usize, e: &Experts) -> Res<()> {
        let (s, room, used) = (self.device.now(), &self.experts, self.config.used_experts);
        let (pair, count) = (first * used, tokens * used);
        let (ids, inner, latent, items) = unsafe {
            (
                ptr(&room.ids).add(pair),
                ptr(&room.inner).add(pair * INNER),
                ptr(&room.latent.values).add(first * LATENT),
                ptr(&room.items).add(pair * ITEM),
            )
        };
        let (groups, pairs, total) = (ptr(&room.groups), ptr(&room.grouped), ptr(&room.distinct));
        self.device.timed("assign", 4 * count, || unsafe {
            let (blocks, count, pair) = (grid(1, EXPERTS as u32), count as u32, pair as u32);
            let g = &self.gpu.experts;
            Ok(g.assign(s, blocks, ids, count, groups, pairs, total, items, pair)?)
        })?;
        let distinct = match self.device.profile {
            Some(_) => room.distinct.to_host_vec(s)?[0] as usize,
            None => 0,
        };
        let (codes, scales) = (ptr(&e.up.codes) as *const u32, ptr(&e.up.narrow));
        let (g, held) = (&self.gpu.expert_up, held_bytes(tokens, count) as u32);
        let bytes = distinct * INNER * (LATENT / 2 + size_of::<u64>());
        self.device.widen(
            g.as_cuda_module(),
            "expert_up_held",
            self.device.most_shared,
        )?;
        self.device.timed("pairs_up", bytes, || unsafe {
            let blocks = LaunchConfig {
                shared_mem_bytes: held,
                ..grid(SMS, HELD_THREADS)
            };
            Ok(g.expert_up_held(
                s,
                blocks,
                codes,
                scales,
                groups,
                pairs,
                total,
                latent,
                inner,
                tokens as u32,
                used as u32,
            )?)
        })
    }

    pub fn feed(&self, tokens: usize, feed: &Feed) -> Res<Change<'_>> {
        let shared = feed.experts.is_some();
        let is_joined = shared && !self.is_few(tokens);
        let update = if is_joined {
            &self.experts.update
        } else {
            &self.update
        };
        let output = ptr(update);
        let finish = |part: usize| self.finish(if part > 0 || is_joined { ADD } else { STORE });
        if self.is_batch(tokens) {
            let (name, weights, stride) = ("up", &feed.up, feed.up.cols);
            let (input, bent) = (self.x.digits(), ptr(&self.opened));
            let values = tokens * feed.up.rows;
            let rest = if input.count == 1 && self.twice(OPENED) > 0 {
                values
            } else {
                0
            };
            let inside = Digits::behind(bent, values, input.count, rest);
            let (nowhere, bend) = (null_mut(), BEND);
            let up = DigitBatch {
                name,
                weights,
                input,
                stride,
                output: nowhere,
                bent: inside,
                finish: bend,
            };
            self.device.gemm_digits(tokens, up)?;
            self.wait_for_experts(shared)?;
            for (part, (weights, _)) in feed.down.iter().enumerate() {
                let input = inside.from_column(part * INNER);
                let (name, stride, finish) = ("down", feed.up.rows, finish(part));
                let down = DigitBatch {
                    name,
                    weights,
                    input,
                    stride,
                    output,
                    bent: Digits::NONE,
                    finish,
                };
                self.device.gemm_digits(tokens, down)?;
            }
            return Ok(Change::of(update));
        }
        let (wide, name) = (ptr(&self.wide), if shared { "shared" } else { "dense" });
        self.linear(tokens, "up", &feed.up, &self.x, wide, BEND)?;
        let active = self.count_active(name, &self.wide, (tokens, feed.up.rows), true)?;
        self.wait_for_experts(is_joined)?;
        for (part, (weights, columns)) in feed.down.iter().enumerate() {
            let input = unsafe { wide.add(part * INNER) } as *const f32;
            let (name, stride, finish) = ("down", feed.up.rows, finish(part));
            match columns {
                Some(columns) if !self.crowd.is_running() => {
                    let active = active / feed.down.len();
                    let product = Product {
                        name,
                        tokens,
                        input,
                        stride,
                        output,
                        finish,
                        active,
                    };
                    columns.multiply(&self.device, &self.gpu.columns, product)?;
                }
                _ => self.few(tokens, name, weights, (input, stride), output, finish)?,
            }
        }
        let is_beside = shared && !is_joined;
        self.wait_for_experts(is_beside)?;
        Ok(Change {
            values: update,
            beside: is_beside.then_some(&self.experts.update),
        })
    }

    fn wait_for_experts(&self, are_running: bool) -> Res<()> {
        if are_running {
            self.device.meet()
        } else {
            Ok(())
        }
    }
}
