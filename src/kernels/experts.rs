use super::{BLOCK, sigmoid, warp_best};
use cuda_device::atomic::{AtomicOrdering, BlockAtomicU32};
use cuda_device::{SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const EXPERTS: usize = 512;
pub const LATENT: usize = 768;
pub const INNER: usize = 4096;
pub const HALF_VALUES: usize = LATENT * INNER;
pub const EXPERT_VALUES: usize = 2 * HALF_VALUES;
pub const PACKED_GROUP: usize = 17;
pub const WINDOW: usize = 4;
pub const ITEM: usize = 1 + WINDOW;
pub const NONE: u32 = u32::MAX;
pub const MOST_PAIRS: usize = 1024;
const PAIR_TURNS: usize = MOST_PAIRS / EXPERTS;

pub const fn packed_place(value: usize) -> (usize, u32) {
    let (group, i) = (value / 32, value % 32);
    (group * PACKED_GROUP + 1 + i % 16, i as u32 / 16 * 4)
}

#[inline(always)]
pub fn four_scales(narrow: u64, run: u32) -> u32 {
    let below = (narrow >> (8 * run)) as u32;
    let apart = below & 3 | (below & 12) << 6 | (below & 48) << 12 | (below & 192) << 18;
    (narrow >> 56) as u32 * 0x0101_0101 - apart
}

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    pub unsafe fn unpack_up(packed: *const u8, codes: *mut u64) {
        let group = thread::blockIdx_x() as usize * BLOCK as usize + thread::threadIdx_x() as usize;
        unsafe {
            let before = group / (HALF_VALUES / 32) * (HALF_VALUES / 32);
            let p = packed.add((group + before) * PACKED_GROUP);
            let mut low = 0u64;
            let mut high = 0u64;
            #[unroll]
            for i in 0..16usize {
                let pair = p.add(1 + i).read() as u64;
                low |= (pair & 15) << (4 * i);
                high |= (pair >> 4) << (4 * i);
            }
            codes.add(group * 2).write(low);
            codes.add(group * 2 + 1).write(high);
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(32)]
    pub unsafe fn route(
        logits: *const f32,
        bias: *const f32,
        ids: *mut u32,
        shares: *mut f32,
        count: u32,
        scale: f32,
    ) {
        static mut OPEN: SharedArray<f32, EXPERTS> = SharedArray::UNINIT;
        let lane = warp::lane_id();
        let token = thread::blockIdx_x() as usize;
        unsafe {
            let logits = logits.add(token * EXPERTS);
            let ids = ids.add(token * count as usize);
            let shares = shares.add(token * count as usize);
            let open = SharedArray::as_raw_mut_ptr(&raw mut OPEN);
            let mut i = lane as usize;
            while i < EXPERTS {
                open.add(i)
                    .write(sigmoid(logits.add(i).read()) + bias.add(i).read());
                i += 32;
            }
            let mut total = 0.0f32;
            let mut place = 0;
            while place < count {
                let mut best = f32::MIN;
                let mut id = u32::MAX;
                let mut i = lane;
                while i < EXPERTS as u32 {
                    let v = open.add(i as usize).read();
                    if v > best {
                        best = v;
                        id = i;
                    }
                    i += 32;
                }
                let (_, id) = warp_best(best, id);
                if id % 32 == lane {
                    open.add(id as usize).write(f32::MIN);
                }
                let share = sigmoid(logits.add(id as usize).read());
                total += share;
                if lane == 0 {
                    ids.add(place as usize).write(id);
                    shares.add(place as usize).write(share);
                }
                place += 1;
            }
            if lane == 0 {
                let mut place = 0;
                while place < count {
                    let p = shares.add(place as usize);
                    p.write(p.read() / total * scale);
                    place += 1;
                }
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(512)]
    pub unsafe fn assign(
        ids: *const u32,
        count: u32,
        items: *mut u32,
        pairs: *mut u32,
        total: *mut u32,
        groups: *mut u32,
        before_all: u32,
    ) {
        static mut COUNTS: SharedArray<u32, EXPERTS> = SharedArray::UNINIT;
        static mut STARTS: SharedArray<u32, EXPERTS> = SharedArray::UNINIT;
        static mut TOTALS: SharedArray<u32, 16> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let (lane, warp) = (tid % 32, tid / 32);
        let count = count as usize;
        unsafe {
            let counts = SharedArray::as_raw_mut_ptr(&raw mut COUNTS);
            let starts = SharedArray::as_raw_mut_ptr(&raw mut STARTS);
            let totals = SharedArray::as_raw_mut_ptr(&raw mut TOTALS);
            counts.add(tid).write(0);
            thread::sync_threads();
            let (mut id, mut rank) = ([0usize; PAIR_TURNS], [0u32; PAIR_TURNS]);
            #[unroll]
            for k in 0..PAIR_TURNS {
                let pair = tid + k * EXPERTS;
                if pair < count {
                    id[k] = ids.add(pair).read() as usize;
                    let held = BlockAtomicU32::from_ptr(counts.add(id[k]));
                    rank[k] = held.fetch_add(1, AtomicOrdering::Relaxed);
                }
            }
            thread::sync_threads();
            const ITEMS: u32 = 11;
            const GROUPS: u32 = 21;
            let own_groups = |v: u32| v.div_ceil(WINDOW as u32);
            let packed = |v: u32| v | ((v > 0) as u32) << ITEMS | own_groups(v) << GROUPS;
            let count_of = |v: u32| v % (1 << ITEMS);
            let item_of = |v: u32| (v >> ITEMS) as usize % (1 << (GROUPS - ITEMS));
            let own = counts.add(tid).read();
            let (mut before, mut all) = (0u32, 0u32);
            #[unroll]
            for k in 0..32usize {
                let v = packed(counts.add(warp * 32 + k).read());
                before += if k < lane { v } else { 0 };
                all += v;
            }
            if lane == 0 {
                totals.add(warp).write(all);
            }
            thread::sync_threads();
            let mut all = 0u32;
            #[unroll]
            for k in 0..16usize {
                let v = totals.add(k).read();
                before += if k < warp { v } else { 0 };
                all += v;
            }
            starts.add(tid).write(before);
            if own > 0 {
                let item = items.add(item_of(before) * 3);
                item.write(tid as u32);
                item.add(1).write(count_of(before));
                item.add(2).write(own);
            }
            if tid == 0 {
                total.write(item_of(all) as u32);
            }
            let group = groups.add((before >> GROUPS) as usize * ITEM);
            let mut place = 0;
            while place < own_groups(own) as usize * WINDOW {
                let group = group.add(place / WINDOW * ITEM);
                if place % WINDOW == 0 {
                    group.write(tid as u32);
                }
                if place >= own as usize {
                    group.add(1 + place % WINDOW).write(NONE);
                }
                place += 1;
            }
            let mut unused = (all >> GROUPS) as usize + tid;
            while unused < count {
                groups.add(unused * ITEM).write(NONE);
                unused += EXPERTS;
            }
            thread::sync_threads();
            #[unroll]
            for k in 0..PAIR_TURNS {
                let pair = tid + k * EXPERTS;
                if pair < count {
                    let (start, rank) = (starts.add(id[k]).read(), rank[k] as usize);
                    pairs
                        .add(count_of(start) as usize + rank)
                        .write(pair as u32);
                    let group = (start >> GROUPS) as usize + rank / WINDOW;
                    groups
                        .add(group * ITEM + 1 + rank % WINDOW)
                        .write(before_all + pair as u32);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed::narrow_scales;

    #[test]
    fn packed_values_are_found_where_the_file_has_them() {
        let mut group = [0u8; 2 * PACKED_GROUP];
        for i in 0..16 {
            group[PACKED_GROUP + 1 + i] = i as u8 | (15 - i as u8) << 4;
        }
        let read = |value: usize| {
            let (place, shift) = packed_place(value);
            group[place] >> shift & 15
        };
        for i in 0..16 {
            assert_eq!(read(32 + i) as usize, i);
            assert_eq!(read(48 + i) as usize, 15 - i);
        }
    }

    #[test]
    fn four_scales_of_a_row_come_back_from_its_narrow_word() {
        let mut packed = vec![100u8; EXPERT_VALUES / 32 * PACKED_GROUP];
        let scale = |line: usize, group: usize| 100 + ((line * 7 + group * 5) >> 2) as u8 % 4;
        let groups = LATENT / 32;
        for line in 0..INNER {
            for group in 0..groups {
                packed[(line * groups + group) * PACKED_GROUP] = scale(line, group);
            }
        }
        let narrow = narrow_scales(&packed).unwrap();
        for (line, &word) in narrow.iter().enumerate() {
            for group in 0..groups {
                let four = four_scales(word, group as u32 / 4).to_le_bytes();
                assert_eq!(four[group % 4], scale(line, group));
            }
        }
    }
}
