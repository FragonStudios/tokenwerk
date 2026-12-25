use super::search::{BIN_BITS, TALLIES, in_order};
use super::{Four, row_of};
use cuda_device::atomic::{AtomicOrdering, BlockAtomicU32};
use cuda_device::{SharedArray, device, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

pub const WORKERS: u32 = 1024;
pub const MOST_ONCE: usize = QUARTERS * 32 * WORKERS as usize;
const QUARTERS: usize = 4;
const LISTED: usize = 6144;
const BINS: usize = WORKERS as usize;
const LOW_BITS: u32 = BIN_BITS / 2;
const _: () = assert!(1 << LOW_BITS == BINS);

#[cuda_module]
pub mod gpu {
    use super::*;

    #[device]
    #[inline(always)]
    unsafe fn ranked_before(own: u32, totals: *mut u32) -> u32 {
        let tid = thread::threadIdx_x();
        let (warp, lane) = (tid / 32, tid % 32);
        let (mut before, mut total) = (0u32, own);
        #[unroll]
        for step in 0..5u32 {
            let other = warp::shuffle_xor(total, 1 << step);
            before += if lane >> step & 1 != 0 { other } else { 0 };
            total += other;
        }
        unsafe {
            if lane == 0 {
                totals.add(warp as usize).write(total);
            }
            thread::sync_threads();
            let other = totals.add(lane as usize).read();
            before += warp::redux_sync_add(u32::MAX, if lane < warp { other } else { 0 });
        }
        thread::sync_threads();
        before
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(1024)]
    pub unsafe fn choose_once(
        scores: *const f32,
        apart: u32,
        tallies: *mut u32,
        seen: u32,
        limit: u32,
        chosen: *mut u32,
        table: *const u32,
    ) {
        static mut SUMS: SharedArray<u32, 32> = SharedArray::UNINIT;
        static mut CUT: SharedArray<u32, 4> = SharedArray::UNINIT;
        static mut COUNTS: SharedArray<u32, BINS> = SharedArray::UNINIT;
        static mut LIST: SharedArray<u32, LISTED> = SharedArray::UNINIT;
        const PER: usize = TALLIES / BINS;
        const BELOW: u32 = (1 << BIN_BITS) - 1;
        let tid = thread::threadIdx_x() as usize;
        let token = thread::blockIdx_x() as usize;
        let count = unsafe { row_of(table, token as u32, seen - 1).1 } + 1;
        unsafe {
            let sums = SharedArray::as_raw_mut_ptr(&raw mut SUMS);
            let cut = SharedArray::as_raw_mut_ptr(&raw mut CUT);
            let bins = SharedArray::as_raw_mut_ptr(&raw mut COUNTS);
            let list = SharedArray::as_raw_mut_ptr(&raw mut LIST);
            let first = tallies.add(token * TALLIES + TALLIES - 1 - tid * PER);
            let mut own = [0u32; PER];
            let mut sum = 0u32;
            #[unroll]
            for k in 0..PER {
                own[k] = first.sub(k).read();
                first.sub(k).write(0);
                sum += own[k];
            }
            if count <= limit {
                return;
            }
            let mut above = ranked_before(sum, sums);
            #[unroll]
            for k in 0..PER {
                if above < limit && limit <= above + own[k] {
                    cut.write((TALLIES - 1 - tid * PER - k) as u32);
                    cut.add(1).write(limit - above);
                }
                above += own[k];
            }
            thread::sync_threads();
            let (bin, mut need) = (cut.read(), cut.add(1).read());

            let scores = scores.add(token * apart as usize);
            let share = count.div_ceil(WORKERS).next_multiple_of(4);
            let start = tid as u32 * share;
            let end = (start + share).min(count);
            let mut taken = [0u32; QUARTERS];
            let mut edge = [0u32; QUARTERS];
            #[unroll]
            for q in 0..QUARTERS {
                let mut read = [Four([0.0; 4]); 8];
                let from = start + q as u32 * 32;
                if from < end {
                    #[unroll]
                    for j in 0..8usize {
                        let at = from + j as u32 * 4;
                        if at < end {
                            read[j] = (scores.add(at as usize) as *const Four).read();
                        }
                    }
                    #[unroll]
                    for k in 0..32usize {
                        if from + (k as u32) < end {
                            let own = in_order(read[k / 4].0[k % 4]) >> BIN_BITS;
                            taken[q] |= ((own > bin) as u32) << k;
                            edge[q] |= ((own == bin) as u32) << k;
                        }
                    }
                }
            }
            let edges = edge[0].count_ones() + edge[1].count_ones();
            let edges = edges + edge[2].count_ones() + edge[3].count_ones();
            let first = ranked_before(edges, sums) as usize;
            let low = |at: usize| BELOW - (in_order(scores.add(at).read()) & BELOW);
            let mut slot = first;
            #[unroll]
            for q in 0..QUARTERS {
                let mut rest = edge[q];
                while rest != 0 {
                    let at = start as usize + q * 32 + rest.trailing_zeros() as usize;
                    if slot < LISTED {
                        list.add(slot).write(low(at));
                    }
                    slot += 1;
                    rest &= rest - 1;
                }
            }
            let key = |slot: usize, at: usize| {
                if slot < LISTED {
                    list.add(slot).read()
                } else {
                    low(at)
                }
            };

            let mut border = 0u32;
            #[unroll]
            for pass in 0..2u32 {
                bins.add(tid).write(0);
                thread::sync_threads();
                let mut slot = first;
                #[unroll]
                for q in 0..QUARTERS {
                    let mut rest = edge[q];
                    while rest != 0 {
                        let at = start as usize + q * 32 + rest.trailing_zeros() as usize;
                        let key = key(slot, at);
                        let (is_inside, bin) = if pass == 0 {
                            (true, key >> LOW_BITS)
                        } else {
                            (key >> LOW_BITS == border, key & ((1 << LOW_BITS) - 1))
                        };
                        if is_inside {
                            let bin = BlockAtomicU32::from_ptr(bins.add(bin as usize));
                            bin.fetch_add(1, AtomicOrdering::Relaxed);
                        }
                        slot += 1;
                        rest &= rest - 1;
                    }
                }
                thread::sync_threads();
                let own = bins.add(tid).read();
                let above = ranked_before(own, sums);
                if above < need && need <= above + own {
                    cut.write(tid as u32);
                    cut.add(1).write(need - above);
                }
                thread::sync_threads();
                border = border << LOW_BITS | cut.read();
                need = cut.add(1).read();
                thread::sync_threads();
            }

            let (mut better, mut equal) = ([0u32; QUARTERS], [0u32; QUARTERS]);
            let (mut slot, mut ties) = (first, 0u32);
            #[unroll]
            for q in 0..QUARTERS {
                let mut rest = edge[q];
                while rest != 0 {
                    let bit = rest & rest.wrapping_neg();
                    let at = start as usize + q * 32 + rest.trailing_zeros() as usize;
                    let key = key(slot, at);
                    better[q] |= if key < border { bit } else { 0 };
                    equal[q] |= if key == border { bit } else { 0 };
                    ties += (key == border) as u32;
                    slot += 1;
                    rest ^= bit;
                }
            }
            let mut rank = ranked_before(ties, sums);
            let mut picked = 0u32;
            #[unroll]
            for q in 0..QUARTERS {
                let mut rest = equal[q];
                while rest != 0 && rank < need {
                    let bit = rest & rest.wrapping_neg();
                    better[q] |= bit;
                    rank += 1;
                    rest ^= bit;
                }
                taken[q] |= better[q];
                picked += taken[q].count_ones();
            }
            let mut slot = ranked_before(picked, sums) as usize;
            let chosen = chosen.add(token * limit as usize);
            #[unroll]
            for q in 0..QUARTERS {
                let mut rest = taken[q];
                while rest != 0 {
                    chosen
                        .add(slot)
                        .write(start + q as u32 * 32 + rest.trailing_zeros());
                    slot += 1;
                    rest &= rest - 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_keep_their_order_as_whole_numbers() {
        let mut scores = vec![
            f32::MIN,
            -1.5,
            -1.0e-40,
            -0.0,
            0.0,
            1.0e-40,
            0.3,
            1.5,
            f32::MAX,
        ];
        scores.extend((0..2000).map(|i| (i as f32 * 0.37).sin() * 1.0e3));
        scores.sort_by(f32::total_cmp);
        let keys: Vec<u32> = scores.iter().map(|&v| in_order(v)).collect();
        assert!(keys.is_sorted());
        assert!((keys[keys.len() - 1] >> BIN_BITS) < TALLIES as u32);
    }

    #[test]
    fn the_most_positions_fit_into_the_marks_of_a_thread() {
        let share = (MOST_ONCE as u32).div_ceil(WORKERS).next_multiple_of(4);
        assert!(share as usize <= QUARTERS * 32);
    }
}
