use super::{Mistral5, Port, STREAMS};
use crate::device::{Device, DigitBatch, Digits, Few, Res, Single, Weights, grid, ptr};
use crate::kernels::streams::{BRAIN, FULL};
use crate::kernels::{ADD, BLOCK, LEAN, LEAN_ADD, PLAIN, STORE};
use crate::setting::Reading;
use cuda_core::DeviceBuffer;
use std::cell::Cell;
use std::ptr::{null, null_mut};

const SHORT: usize = 64;
const EXACT_CHUNK: usize = 4096;
pub const LONG_CHUNK: usize = 16384;
pub const CODES: usize = 1;
pub const WHOLE: usize = 2;
pub const TWICE: usize = 4;
pub const JOINED: usize = 1;
pub const CENTERED: usize = 2;
pub const FEED: usize = 4;
pub const OPENED: usize = 8;
pub const DELTA: usize = 16;
pub const SPARSE: usize = 32;
pub const GATHERED: usize = 64;
pub const FINE: usize = JOINED | CENTERED | FEED | OPENED | SPARSE | GATHERED;

#[derive(Clone, Copy)]
pub struct Space {
    pub tokens: usize,
    pub exact: usize,
}

impl Space {
    pub fn of(context: usize) -> Self {
        Self {
            tokens: context.min(LONG_CHUNK),
            exact: context.min(EXACT_CHUNK),
        }
    }

    pub fn floats(self) -> usize {
        self.exact.max(self.tokens.div_ceil(2))
    }

    pub fn codes(self) -> usize {
        let rounded = 2 * (self.tokens + self.tokens.div_ceil(32));
        rounded.max(self.digits())
    }

    fn digits(self) -> usize {
        (self.exact * 3).max(self.exact.min(SHORT) * 4)
    }
}

fn whole_rows(values: usize, width: usize) -> usize {
    values - values % width
}

pub struct Rows {
    pub values: DeviceBuffer<f32>,
    digits: DeviceBuffer<u8>,
    tops: DeviceBuffer<f32>,
    capacity: usize,
    rest: Cell<usize>,
    count: Cell<usize>,
    needs: usize,
    filled: Cell<usize>,
}

impl Rows {
    pub fn needs(self, needs: usize) -> Self {
        Self { needs, ..self }
    }

    pub fn new(device: &Device, space: Space, width: usize) -> Res<Self> {
        let tokens = space.tokens;
        Ok(Self {
            values: device.zeroed(tokens * width)?,
            digits: device.zeroed((4 * tokens).max(space.digits()) * width)?,
            tops: device.zeroed(tokens * (width / 64).max(1))?,
            capacity: tokens * width,
            rest: Cell::new(0),
            count: Cell::new(0),
            needs: CODES,
            filled: Cell::new(CODES),
        })
    }

    pub fn digits(&self) -> Digits {
        let (codes, tops, count) = (ptr(&self.digits), ptr(&self.tops), self.count.get());
        let (has, none) = (
            |what| count > 1 || self.filled.get() & what != 0,
            null_mut(),
        );
        let before = if has(TWICE) { 2 } else { 1 };
        let whole = unsafe { codes.add(before * self.capacity) } as *mut u16;
        Digits {
            codes: if has(CODES) { codes } else { none },
            tops: if has(CODES) { tops } else { null_mut() },
            whole: if count == 1 && has(WHOLE) {
                whole
            } else {
                null_mut()
            },
            count,
            rest: if count == 1 && has(TWICE) {
                self.rest.get()
            } else {
                0
            },
        }
    }

    pub fn fill(&self, width: usize, count: usize, needs: usize) -> Digits {
        self.rest.set(whole_rows(self.capacity, width));
        self.count.set(count);
        self.filled.set(needs);
        self.digits()
    }
}

pub struct Target<'a> {
    pub shares: &'a DeviceBuffer<f32>,
    pub norm: &'a DeviceBuffer<f32>,
    pub out: &'a Rows,
    pub keep: bool,
    pub needs: usize,
}

pub struct Parts {
    pub values: *const f32,
    pub is_lean: bool,
    pub places: *const u32,
    pub apart: usize,
    pub count: usize,
}

impl Parts {
    pub fn single(values: *const f32) -> Self {
        Self {
            values,
            is_lean: false,
            places: null(),
            apart: 0,
            count: 1,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Change<'a> {
    pub values: &'a DeviceBuffer<f32>,
    pub beside: Option<&'a DeviceBuffer<f32>>,
}

impl<'a> Change<'a> {
    pub fn of(values: &'a DeviceBuffer<f32>) -> Self {
        Self {
            values,
            beside: None,
        }
    }

    fn places(&self) -> (*const f32, *const f32) {
        let beside = self.beside.map_or(null(), |b| ptr(b) as *const f32);
        (ptr(self.values), beside)
    }
}

pub type Waiting<'a> = Option<(&'a Port, Change<'a>)>;

impl Mistral5 {
    pub fn is_batch(&self, tokens: usize) -> bool {
        !self.is_few(tokens) && !self.crowd.is_running()
    }

    pub fn is_few(&self, tokens: usize) -> bool {
        tokens <= self.crowd.window()
    }

    pub fn is_lean(&self, tokens: usize) -> bool {
        self.is_batch(tokens) && self.digits_for(tokens) == 1
    }

    pub fn finish(&self, usual: u32) -> u32 {
        match usual {
            STORE if self.lean_updates.get() => LEAN,
            ADD if self.lean_updates.get() => LEAN_ADD,
            _ => usual,
        }
    }

    pub fn digits_for(&self, tokens: usize) -> usize {
        match self.digits.get() {
            _ if tokens <= SHORT && !self.goes_on.get() => 4,
            digits => digits,
        }
    }

    pub fn set_reading(&self, reading: Reading) {
        let (digits, twice, megabytes) = match reading {
            Reading::Usual => (1, FINE, None),
            Reading::Exact => (3, FINE, None),
            Reading::Rounded { twice, megabytes } => (1, twice, megabytes),
        };
        self.digits.set(digits);
        self.fine.set(twice);
        let usual = self.device.megabytes.get();
        self.device.sweep.set(megabytes.unwrap_or(usual));
    }

    pub fn linear(
        &self,
        tokens: usize,
        name: &'static str,
        weights: &Weights,
        input: &Rows,
        output: *mut f32,
        finish: u32,
    ) -> Res<()> {
        if self.is_batch(tokens) {
            return self.batch(tokens, name, weights, input.digits(), output, finish);
        }
        let input = (ptr(&input.values) as *const f32, weights.cols);
        self.few(tokens, name, weights, input, output, finish)
    }

    pub fn batch(
        &self,
        tokens: usize,
        name: &'static str,
        weights: &Weights,
        input: Digits,
        output: *mut f32,
        finish: u32,
    ) -> Res<()> {
        let (stride, bent) = (weights.cols, Digits::NONE);
        let batch = DigitBatch {
            name,
            weights,
            input,
            stride,
            output,
            bent,
            finish,
        };
        self.device.gemm_digits(tokens, batch)
    }

    pub fn few(
        &self,
        tokens: usize,
        name: &'static str,
        weights: &Weights,
        (input, stride): (*const f32, usize),
        output: *mut f32,
        finish: u32,
    ) -> Res<()> {
        let few = Few {
            name,
            weights,
            input,
            stride,
            output,
            finish,
        };
        if self.crowd.is_running() {
            return self.device.gemm_sheet(tokens, few);
        }
        if tokens > 1 {
            return self.device.gemv_few(tokens, few);
        }
        let (norm, mode) = (None, PLAIN);
        self.device.gemv(Single {
            name,
            weights,
            input,
            norm,
            mode,
            output,
            finish,
        })
    }

    fn fill(&self, rows: &Rows, width: usize, needs: usize, tokens: usize) -> Digits {
        if self.is_batch(tokens) {
            return rows.fill(width, self.digits_for(tokens), needs);
        }
        Digits::NONE
    }

    pub fn twice(&self, which: usize) -> usize {
        if self.fine.get() & which != 0 {
            TWICE
        } else {
            0
        }
    }

    pub fn spread(&self, tokens: usize, width: usize, rows: &Rows, which: usize) -> Res<()> {
        if !self.is_batch(tokens) {
            return Ok(());
        }
        let digits = rows.fill(width, self.digits_for(tokens), CODES | self.twice(which));
        self.device.split(tokens, ptr(&rows.values), width, digits)
    }

    pub fn flow(
        &self,
        tokens: usize,
        waiting: Waiting,
        first: Target,
        second: Option<Target>,
    ) -> Res<()> {
        let none = null_mut();
        let place = |t: &Target| {
            let digits = self.fill(t.out, self.config.hidden, t.needs, tokens);
            let kept = t.keep || !self.is_batch(tokens);
            let values = if kept { ptr(&t.out.values) } else { none };
            (ptr(t.shares), ptr(t.norm), values, digits)
        };
        let still = ((null(), null()), none, none);
        let ((update, beside), keep, take) = waiting.map_or(still, |(port, change)| {
            (change.places(), ptr(&port.keep), ptr(&port.take))
        });
        let (shares, norm, out, digits) = place(&first);
        let nowhere = (none, none, none, Digits::NONE);
        let (shares_2, norm_2, out_2, digits_2) = second.as_ref().map_or(nowhere, place);
        let (s, n) = (self.device.now(), self.config.hidden);
        let (blocks, streams, eps) = (grid(tokens, BLOCK), ptr(&self.streams), self.config.eps);
        let (apart, count, width) = ((tokens * n) as u32, digits.count as u32, n as u32);
        let bytes = 4 * tokens * n * if update.is_null() { 3 } else { 7 };
        let is_start = keep == ptr(&self.start.keep);
        macro_rules! flow {
            ($form:expr) => {
                self.gpu.streams.flow::<{ $form }>(
                    s,
                    blocks,
                    streams,
                    apart,
                    update,
                    beside,
                    keep,
                    take,
                    shares,
                    norm,
                    out,
                    digits.codes,
                    digits.tops,
                    digits.whole,
                    digits.rest as u32,
                    shares_2,
                    norm_2,
                    out_2,
                    digits_2.codes,
                    digits_2.tops,
                    digits_2.whole,
                    digits_2.rest as u32,
                    count,
                    is_start as u32,
                    width,
                    eps,
                )
            };
        }
        self.device.timed("flow", bytes, || unsafe {
            Ok(if self.lean_updates.get() {
                flow!(BRAIN)
            } else {
                flow!(FULL)
            }?)
        })
    }

    pub fn mix(
        &self,
        tokens: usize,
        from: Parts,
        shares: &DeviceBuffer<f32>,
        norm: &DeviceBuffer<f32>,
        out: &Rows,
    ) -> Res<()> {
        let (s, g, n) = (self.device.now(), &self.gpu.streams, norm.len());
        let Digits {
            codes,
            tops,
            whole,
            count,
            ..
        } = self.fill(out, n, out.needs, tokens);
        let (shares, norm, out) = (ptr(shares), ptr(norm), ptr(&out.values));
        let (blocks, eps) = (grid(tokens, BLOCK), self.config.eps);
        let (apart, parts, width) = (from.apart as u32, from.count as u32, n as u32);
        self.device
            .timed("mix", 4 * tokens * from.count * n, || unsafe {
                Ok(g.mix(
                    s,
                    blocks,
                    from.values,
                    from.is_lean as u32,
                    apart,
                    from.places,
                    shares,
                    norm,
                    out,
                    codes,
                    tops,
                    whole,
                    count as u32,
                    parts,
                    width,
                    eps,
                )?)
            })
    }

    pub fn blend<'a>(&self, tokens: usize, change: Change<'a>, port: &'a Port) -> Res<Waiting<'a>> {
        let mut trace = self.trace.borrow_mut();
        let Some(trace) = trace.as_mut() else {
            return Ok(Some((port, change)));
        };
        let streams = ptr(&self.streams);
        self.add_to(tokens, change, streams, STREAMS, (&port.keep, &port.take))?;
        let all = self.streams.to_host_vec(self.device.now())?;
        trace.extend(&all[..STREAMS * tokens * self.config.hidden]);
        Ok(None)
    }

    pub fn add_to(
        &self,
        tokens: usize,
        change: Change,
        to: *mut f32,
        streams: usize,
        (keep, take): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
    ) -> Res<()> {
        let (s, g, n) = (
            self.device.now(),
            &self.gpu.streams,
            tokens * self.config.hidden,
        );
        let ((update, beside), keep, take) = (change.places(), ptr(keep), ptr(take));
        let blocks = grid(n / BLOCK as usize, BLOCK);
        self.device.timed("blend", 8 * streams * n, || unsafe {
            Ok(g.blend(
                s,
                blocks,
                to,
                update,
                beside,
                keep,
                take,
                streams as u32,
                n as u32,
            )?)
        })
    }

    pub fn count_active(
        &self,
        name: &'static str,
        from: &DeviceBuffer<f32>,
        (rows, width): (usize, usize),
        is_joined: bool,
    ) -> Res<usize> {
        let Some(profile) = &self.device.profile else {
            return Ok(0);
        };
        let values = from.to_host_vec(self.device.now())?;
        let values = &values[..rows * width];
        let active = values.iter().filter(|&&v| v != 0.0).count();
        profile.count_active(name, active, rows * width);
        if !is_joined {
            return Ok(active);
        }
        let is_used = |col: &usize| values.iter().skip(*col).step_by(width).any(|&v| v != 0.0);
        Ok((0..width).filter(is_used).count())
    }
}

#[cfg(test)]
mod tests {
    use super::whole_rows;
    use crate::device::evenly;

    #[test]
    fn second_digits_start_at_a_row() {
        let shared = 16384 * 4096;
        assert!(evenly(shared, 1536, "a row of the delta layers").is_err());
        for width in [768, 1536, 3072, 4096] {
            let rest = whole_rows(shared, width);
            let rows = evenly(rest, width, "a row").unwrap();
            assert!(rows >= 16384, "{rows} rows of {width}");
        }
    }
}
