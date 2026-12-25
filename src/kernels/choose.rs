use super::experts::{EXPERTS, ITEM, NONE, WINDOW};
use super::{BLOCK, ROUND, repeat, sigmoid, warp_best};
use cuda_device::{SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

const LINE: usize = 32;
const LINES: usize = EXPERTS / LINE;
const MOST: usize = ROUND * LINE;
const _: () = assert!(MOST <= BLOCK as usize);

#[cuda_module]
pub mod gpu {
    use super::*;

    #[inline(always)]
    unsafe fn read_all(p: *const f32) -> [f32; LINES] {
        let mut all = [0.0f32; LINES];
        repeat!(k {
            all[k] = unsafe { p.add(k * LINE).read() };
        } 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
        all
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn choose_few(
        logits: *const f32,
        bias: *const f32,
        ids: *mut u32,
        shares: *mut f32,
        items: *mut u32,
        used: u32,
        scale: f32,
    ) {
        static mut IDS: SharedArray<u32, MOST> = SharedArray::UNINIT;
        static mut FIRST: SharedArray<u32, MOST> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let (lane, token) = (tid % LINE, tid / LINE);
        let used = used as usize;
        let total = thread::blockDim_x() as usize / LINE * used;
        unsafe {
            let all_ids = SharedArray::as_raw_mut_ptr(&raw mut IDS);
            let first = SharedArray::as_raw_mut_ptr(&raw mut FIRST);
            let mut part = read_all(logits.add(token * EXPERTS + lane));
            let mut open = read_all(bias.add(lane));
            repeat!(k {
                part[k] = sigmoid(part[k]);
                open[k] += part[k];
            } 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
            let (mut total_share, mut own_share, mut own_id) = (0.0f32, 0.0f32, NONE);
            let mut place = 0;
            while place < used {
                let (mut best, mut line) = (f32::MIN, LINES);
                repeat!(k {
                    if open[k] > best {
                        best = open[k];
                        line = k;
                    }
                } 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
                let (_, id) = warp_best(best, (line * LINE + lane) as u32);
                let is_mine = id % LINE as u32 == lane as u32;
                let mut share = 0.0;
                repeat!(k {
                    if is_mine && id as usize / LINE == k {
                        open[k] = f32::MIN;
                        share = part[k];
                    }
                } 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
                let share = warp::shuffle_f32(share, id % LINE as u32);
                total_share += share;
                if place == lane {
                    own_share = share;
                    own_id = id;
                }
                place += 1;
            }
            if lane < used {
                let at = token * used + lane;
                ids.add(at).write(own_id);
                shares.add(at).write(own_share / total_share * scale);
                all_ids.add(at).write(own_id);
            }
            thread::sync_threads();
            if tid >= total {
                first.add(tid).write(0);
            } else {
                let id = all_ids.add(tid).read();
                let (mut before, mut j) = (0, 0);
                while j < tid {
                    before += (all_ids.add(j).read() == id) as usize;
                    j += 1;
                }
                first.add(tid).write((before % WINDOW == 0) as u32);
            }
            thread::sync_threads();
            let (mut rank, mut count) = (0, 0);
            let mut j = 0;
            while j < total {
                let one = first.add(j).read() as usize;
                rank += if j < tid { one } else { 0 };
                count += one;
                j += 1;
            }
            if tid >= count && tid < total {
                items.add(tid * ITEM).write(NONE);
            }
            if first.add(tid).read() != 0 {
                let id = all_ids.add(tid).read();
                let item = items.add(rank * ITEM);
                item.write(id);
                let (mut found, mut j) = (0, tid);
                while j < total && found < WINDOW {
                    if all_ids.add(j).read() == id {
                        found += 1;
                        item.add(found).write(j as u32);
                    }
                    j += 1;
                }
                while found < WINDOW {
                    found += 1;
                    item.add(found).write(NONE);
                }
            }
        }
    }
}
