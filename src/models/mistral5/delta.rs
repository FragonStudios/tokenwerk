use super::copies::Copies;
use super::crowd::home;
use super::rows::{CODES, JOINED};
use super::{Mistral5, RATES};
use crate::device::{Device, Digits, Res, Weights, fits, grid, plane, ptr};
use crate::kernels::delta::{BATCH_BYTES, HISTORY, KEY, RING, SCAN_BYTES, VALUE};
use crate::kernels::{BLOCK, LEAN, STORE, delta};
use cuda_core::{DeviceBuffer, LaunchConfig};

pub struct Delta {
    pub input: Weights,
    pub rates: Weights,
    pub convolution: DeviceBuffer<f32>,
    pub speed: DeviceBuffer<f32>,
    pub bias: DeviceBuffer<f32>,
    pub norm: DeviceBuffer<f32>,
    pub output: Weights,
    pub history: DeviceBuffer<f32>,
    pub state: DeviceBuffer<f32>,
    pub log: DeviceBuffer<f32>,
    pub copies: Option<Copies>,
}

impl Delta {
    pub fn channels(&self) -> usize {
        self.convolution.len() / (1 + HISTORY as usize)
    }

    pub fn history_of(&self, agent: usize) -> *mut f32 {
        unsafe { ptr(&self.history).add(agent * self.channels() * RING as usize) }
    }

    pub fn state(&self, place: usize) -> *mut f32 {
        unsafe { ptr(&self.state).add(place * self.norm.len() * KEY) }
    }

    pub fn copy_state(&self, device: &Device, from: usize, to: usize) -> Res<()> {
        device.copy(self.state(from), self.state(to), self.norm.len() * KEY)
    }

    pub fn clear(&self, device: &Device, agent: usize) -> Res<()> {
        device.clear(self.history_of(agent), self.channels() * RING as usize)?;
        device.clear(self.state(home(agent)), self.norm.len() * KEY)
    }
}

impl Mistral5 {
    pub fn delta(&self, tokens: usize, pos: usize, d: &Delta) -> Res<()> {
        let (wide, rates) = (ptr(&self.wide), ptr(&self.rates));
        let finish = if self.is_lean(tokens) { LEAN } else { STORE };
        let ready = self.ahead(tokens, || {
            self.linear(tokens, "delta_rates", &d.rates, &self.x, rates, STORE)
        })?;
        self.linear(tokens, "delta_in", &d.input, &self.x, wide, finish)?;
        self.catch(ready)?;
        if self.is_batch(tokens) {
            self.delta_many(tokens, pos, d)?;
        } else if let Some(groups) = self.crowd.groups() {
            self.convolve(tokens, d)?;
            self.delta_crowd(groups, d)?;
        } else {
            self.delta_few(tokens, pos, d)?;
        }
        let update = ptr(&self.update);
        let finish = self.finish(STORE);
        self.linear(tokens, "delta_out", &d.output, &self.joined, update, finish)
    }

    fn convolve(&self, tokens: usize, d: &Delta) -> Res<()> {
        let (s, g, channels) = (self.device.now(), &self.gpu.delta, d.channels());
        let (wide, mixed, table) = (ptr(&self.wide), ptr(&self.mixed), self.crowd.table());
        let (history, convolution) = (d.history_of(0), ptr(&d.convolution));
        let (stride, width) = (d.input.rows as u32, channels as u32);
        let blocks = plane(channels / BLOCK as usize, tokens, BLOCK);
        self.device
            .timed("convolve", 16 * tokens * channels, || unsafe {
                Ok(g.convolve(
                    s,
                    blocks,
                    wide,
                    stride,
                    history,
                    convolution,
                    mixed,
                    width,
                    table,
                )?)
            })
    }

    pub fn delta_crowd(&self, (groups, count): (*const u32, usize), d: &Delta) -> Res<()> {
        let (s, g, heads) = (self.device.now(), &self.gpu.delta, self.config.delta_heads);
        let (speed, bias, norm) = (ptr(&d.speed), ptr(&d.bias), ptr(&d.norm));
        let gates = unsafe { ptr(&self.wide).add(d.channels()) };
        let (mixed, rates, out) = (ptr(&self.mixed), ptr(&self.rates), ptr(&self.joined.values));
        let (apart, eps, width) = (RATES as u32, self.config.eps, heads as u32);
        let (state, log) = (d.state(home(0)), ptr(&d.log));
        self.device.timed("delta", 8 * d.state.len(), || unsafe {
            Ok(g.delta_crowd(
                s,
                plane(heads, count, BLOCK),
                mixed,
                gates,
                rates,
                apart,
                speed,
                bias,
                norm,
                state,
                log,
                groups,
                out,
                width,
                1,
                eps,
            )?)
        })
    }

    fn delta_few(&self, tokens: usize, pos: usize, d: &Delta) -> Res<()> {
        let (s, heads, eps) = (self.device.now(), self.config.delta_heads, self.config.eps);
        let agent = self.crowd.agent.get();
        let (history, state) = (d.history_of(agent), d.state(0));
        let (speed, bias, norm) = (ptr(&d.speed), ptr(&d.bias), ptr(&d.norm));
        let (wide, convolution) = (ptr(&self.wide), ptr(&d.convolution));
        let (rates, out) = (ptr(&self.rates), ptr(&self.joined.values));
        let (stride, channels) = (d.input.rows as u32, d.channels() as u32);
        fits(tokens, home(0), "states of a round")?;
        let all = (home(agent) + 1) * d.norm.len() * KEY;
        fits(all, d.state.len(), "states of all agents")?;
        let (before, slot) = (pos as u32, self.slot.get() as u32);
        self.device.timed("delta", 8 * d.state.len(), || unsafe {
            Ok(self.gpu.delta_few.delta_few(
                s,
                grid(heads, BLOCK),
                wide,
                stride,
                history,
                convolution,
                before,
                channels,
                rates,
                RATES as u32,
                speed,
                bias,
                norm,
                state,
                slot,
                out,
                heads as u32,
                tokens as u32,
                eps,
            )?)
        })
    }

    fn delta_many(&self, tokens: usize, pos: usize, d: &Delta) -> Res<()> {
        let is_lean = self.is_lean(tokens);
        let mut from = 0;
        if let Some(wanted) = self.wanted.get() {
            from = wanted.place - pos;
            self.scan((0, from), pos, is_lean, d)?;
            self.remember(from, pos, is_lean, d)?;
            d.keep(&self.device, wanted)?;
        }
        if from < tokens {
            self.scan((from, tokens - from), pos, is_lean, d)?;
        }
        let (s, g, heads) = (self.device.now(), &self.gpu.delta, self.config.delta_heads);
        let Digits {
            codes,
            tops,
            count,
            rest,
            ..
        } = self.joined.fill(
            heads * VALUE,
            self.digits_for(tokens),
            CODES | self.twice(JOINED),
        );
        self.device
            .timed("settle", 4 * tokens * heads * VALUE, || unsafe {
                let (raw, norm, eps) = (ptr(&self.update), ptr(&d.norm), self.config.eps);
                Ok(g.settle(
                    s,
                    grid(tokens, BLOCK),
                    raw,
                    norm,
                    heads as u32,
                    codes,
                    tops,
                    count as u32,
                    rest as u32,
                    eps,
                )?)
            })?;
        self.remember(tokens, pos, is_lean, d)
    }

    fn scan(
        &self,
        (from, tokens): (usize, usize),
        pos: usize,
        is_lean: bool,
        d: &Delta,
    ) -> Res<()> {
        let (s, g, heads) = (self.device.now(), &self.gpu.delta, self.config.delta_heads);
        let stride = d.input.rows;
        let floats = if is_lean { stride / 2 } else { stride };
        let (wide, rates, raw) = unsafe {
            (
                ptr(&self.wide).add(from * floats),
                ptr(&self.rates).add(from * RATES),
                ptr(&self.update).add(from * heads * VALUE),
            )
        };
        let agent = self.crowd.agent.get();
        let (history, state) = (d.history_of(agent), d.state(home(agent)));
        let (convolution, speed, bias) = (ptr(&d.convolution), ptr(&d.speed), ptr(&d.bias));
        let (stride, before) = (stride as u32, (pos + from) as u32);
        let (slot, count, apart) = (0, tokens as u32, RATES as u32);
        let (name, bytes) = if is_lean {
            ("scan_tiles", SCAN_BYTES)
        } else {
            ("delta_many", BATCH_BYTES)
        };
        self.device.widen(g.as_cuda_module(), name, bytes as u32)?;
        self.device
            .timed("delta", 4 * tokens * d.input.rows, || unsafe {
                let blocks = LaunchConfig {
                    shared_mem_bytes: bytes as u32,
                    ..grid(2 * heads, BLOCK)
                };
                if is_lean {
                    return Ok(g.scan_tiles(
                        s,
                        blocks,
                        wide,
                        stride,
                        history,
                        convolution,
                        rates,
                        apart,
                        speed,
                        bias,
                        state,
                        slot,
                        raw,
                        heads as u32,
                        count,
                        before,
                    )?);
                }
                Ok(g.delta_many(
                    s,
                    blocks,
                    wide,
                    stride,
                    history,
                    convolution,
                    rates,
                    apart,
                    speed,
                    bias,
                    state,
                    slot,
                    raw,
                    heads as u32,
                    count,
                    before,
                )?)
            })
    }

    fn remember(&self, tokens: usize, pos: usize, is_lean: bool, d: &Delta) -> Res<()> {
        let (s, g, window) = (self.device.now(), &self.gpu.delta, self.crowd.window());
        let (wide, history) = (ptr(&self.wide), d.history_of(self.crowd.agent.get()));
        let blocks = plane(d.channels() / BLOCK as usize, window, BLOCK);
        let (stride, width) = (d.input.rows as u32, d.channels() as u32);
        let (first, before) = ((tokens - window) as u32, pos as u32);
        self.device
            .timed("settle", 4 * window * d.channels(), || unsafe {
                Ok(g.remember(
                    s,
                    blocks,
                    wide,
                    is_lean as u32,
                    stride,
                    history,
                    first,
                    before,
                    width,
                )?)
            })
    }
}
