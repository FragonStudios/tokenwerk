use super::packed::{BURST, LINE, PEEK, QUAD};
use cuda_device::warp;

const KEEP: u32 = 0x8070_0000;
const PLACE: u32 = 0xff_ffff;

#[derive(Clone, Copy)]
pub struct Parts {
    pub fixed: *const u32,
    pub words: *const u32,
    pub starts: *const u32,
    pub shifts: *const u64,
    pub common: u32,
}

#[derive(Clone, Copy)]
pub struct Place {
    pub stream: u32,
    pub streams: u32,
    pub before: u32,
    pub width: u32,
    pub steps: usize,
}

pub struct Reader<const WIDE: bool> {
    parts: Parts,
    at: Place,
    tail: u32,
    pairs: u32,
    word: [u32; 8],
    pub size: u64,
    size_ahead: u64,
    both: [u32; 2],
    ahead: [u32; 4],
    pair: u32,
    taken: u32,
    place: u32,
    turn: u32,
    pub top: u32,
}

impl<const WIDE: bool> Reader<WIDE> {
    const STEPS: usize = if WIDE { BURST / 2 } else { BURST };

    #[inline(always)]
    pub unsafe fn open(parts: Parts, at: Place) -> Self {
        let mut own = Self {
            parts,
            at,
            tail: 0,
            pairs: 0,
            word: [0; 8],
            size: 0,
            size_ahead: 0,
            both: [0; 2],
            ahead: [0; 4],
            pair: 3,
            taken: 0,
            place: 0,
            turn: 0,
            top: 0,
        };
        unsafe {
            let near = own.fixed(0);
            own.word = [near[0], near[1], near[2], near[3], 0, 0, 0, 0];
            own.size_ahead = own.sizes(0);
            let start = parts.starts.add(at.stream as usize).read();
            let end = parts.starts.add(at.stream as usize + 1).read() & PLACE;
            own.top = start >> 24;
            own.tail = start & PLACE;
            own.pairs = parts.common + end - own.tail;
            own.both = own.fetch(0);
            let (one, two) = (own.fetch(1), own.fetch(2));
            own.ahead = [one[0], one[1], two[0], two[1]];
        }
        own
    }

    #[inline(always)]
    fn burst(&self, step: usize) -> usize {
        let Place {
            stream,
            before,
            width,
            steps,
            ..
        } = self.at;
        let (bursts, burst) = ((steps / Self::STEPS) as u32, (step / Self::STEPS) as u32);
        (before * bursts + burst * width + stream - before) as usize
    }

    #[inline(always)]
    unsafe fn fixed(&self, step: usize) -> [u32; 4] {
        if step >= self.at.steps {
            return [0; 4];
        }
        let at = self.burst(step) * BURST * LINE + warp::lane_id() as usize;
        unsafe {
            let p = self.parts.fixed.add(at);
            [
                p.read(),
                p.add(LINE).read(),
                p.add(2 * LINE).read(),
                p.add(3 * LINE).read(),
            ]
        }
    }

    #[inline(always)]
    unsafe fn sizes(&self, step: usize) -> u64 {
        if WIDE || step >= self.at.steps {
            return 0;
        }
        unsafe { self.parts.shifts.add(self.burst(step)).read() }
    }

    #[inline(always)]
    unsafe fn fetch(&self, pair: u32) -> [u32; 2] {
        if pair >= self.pairs {
            return [0; 2];
        }
        let (at, common) = (self.at, self.parts.common);
        let place = if pair < common {
            at.before * common + pair * at.width + at.stream - at.before
        } else {
            at.streams * common + self.tail + pair - common
        };
        let place = place as usize * 2 * LINE + warp::lane_id() as usize;
        unsafe {
            let p = self.parts.words.add(place);
            [p.read(), p.add(LINE).read()]
        }
    }

    #[inline(always)]
    unsafe fn refill(&mut self) {
        let lane = warp::lane_id();
        let is_hungry = self.place >= 32;
        let mask = warp::ballot(is_hungry);
        let offer = if lane >= self.taken {
            self.ahead[0]
        } else {
            self.ahead[1]
        };
        let before = mask & ((1u32 << lane) - 1);
        let new = warp::shuffle(offer, (self.taken + before.count_ones()) & 31);
        if is_hungry {
            self.both = [self.both[1], new];
        }
        self.place &= 31;
        self.taken += mask.count_ones();
        if self.taken >= 32 {
            self.taken -= 32;
            self.ahead = [self.ahead[1], self.ahead[2], self.ahead[3], 0];
            self.turn ^= 1;
            if self.turn == 0 {
                let new = unsafe { self.fetch(self.pair) };
                self.ahead[2] = new[0];
                self.ahead[3] = new[1];
                self.pair += 1;
            }
        }
    }

    #[inline(always)]
    pub unsafe fn burst_ahead(&mut self, step: usize) {
        if step % Self::STEPS != 0 {
            return;
        }
        unsafe {
            let far = self.fixed(step + Self::STEPS);
            self.word[4] = far[0];
            self.word[5] = far[1];
            self.word[6] = far[2];
            self.word[7] = far[3];
            self.size = self.size_ahead;
            self.size_ahead = self.sizes(step + Self::STEPS);
        }
    }

    #[inline(always)]
    pub unsafe fn quad(&mut self, first: usize, table: *const u8) -> [f32; QUAD] {
        unsafe { self.refill() };
        let both = self.both[0] as u64 | (self.both[1] as u64) << 32;
        let mut found = [0.0f32; QUAD];
        super::four!(k {
            let i = (first + k) as u32;
            let peek = (both >> self.place) as u32 as usize % PEEK;
            let entry = unsafe { table.add(peek).read() } as u32;
            let rest = self.word[0].rotate_right((4 * i + 12) % 32);
            let mut bits = (rest & KEEP) | (entry << 20 & !KEEP);
            if WIDE {
                let low = self.word[1].rotate_right((4 * i + 16) % 32);
                bits = bits & 0xfff0_0000 | low & 0x000f_0000;
            }
            found[k] = f32::from_bits(bits);
            self.place += entry & 7;
        });
        found
    }

    #[inline(always)]
    pub fn turn_page(&mut self) {
        let w = self.word;
        self.word = if WIDE {
            [w[2], w[3], w[4], w[5], w[6], w[7], 0, 0]
        } else {
            [w[1], w[2], w[3], w[4], w[5], w[6], w[7], 0]
        };
    }
}
