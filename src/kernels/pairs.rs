use super::BLOCK;
use super::experts::EXPERTS;
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{SharedArray, kernel, launch_bounds, thread};
use cuda_host::cuda_module;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn count_pairs(ids: *const u32, pairs: u32, counts: *mut u32, ranks: *mut u32) {
        let pair = thread::blockIdx_x() * BLOCK + thread::threadIdx_x();
        if pair < pairs {
            unsafe {
                let id = ids.add(pair as usize).read() as usize;
                let count = DeviceAtomicU32::from_ptr(counts.add(id));
                let rank = count.fetch_add(1, AtomicOrdering::Relaxed);
                ranks.add(pair as usize).write(rank);
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(512)]
    pub unsafe fn cut_items(counts: *mut u32, group: u32, items: *mut u32, most: u32) {
        static mut SUMS: SharedArray<u32, { 2 * EXPERTS }> = SharedArray::UNINIT;
        static mut TOTALS: SharedArray<u32, 32> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let (warp, lane) = (tid / 32, tid % 32);
        unsafe {
            let sums = SharedArray::as_raw_mut_ptr(&raw mut SUMS);
            let totals = SharedArray::as_raw_mut_ptr(&raw mut TOTALS);
            let count = counts.add(tid).read();
            let groups = count.div_ceil(group);
            sums.add(tid).write(count);
            sums.add(EXPERTS + tid).write(groups);
            thread::sync_threads();
            let mut before = [0u32; 2];
            let mut all = [0u32; 2];
            #[unroll]
            for which in 0..2usize {
                #[unroll]
                for k in 0..32usize {
                    let one = sums.add(which * EXPERTS + warp * 32 + k).read();
                    before[which] += if k < lane { one } else { 0 };
                    all[which] += one;
                }
                if lane == 0 {
                    totals.add(which * 16 + warp).write(all[which]);
                }
            }
            thread::sync_threads();
            let mut used = 0u32;
            #[unroll]
            for k in 0..16usize {
                let [pairs, items] = [totals.add(k).read(), totals.add(16 + k).read()];
                before[0] += if k < warp { pairs } else { 0 };
                before[1] += if k < warp { items } else { 0 };
                used += items;
            }
            let [start, first] = before;
            counts.add(tid).write(0);
            counts.add(EXPERTS + tid).write(start);
            let mut k = 0;
            while k < groups {
                let item = items.add((first + k) as usize * 3);
                item.write(tid as u32);
                item.add(1).write(start + k * group);
                item.add(2).write(start + count.min((k + 1) * group));
                k += 1;
            }
            let mut i = used + tid as u32;
            while i < most {
                let item = items.add(i as usize * 3);
                item.add(1).write(0);
                item.add(2).write(0);
                i += EXPERTS as u32;
            }
        }
    }

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn place_pairs(
        ids: *const u32,
        pairs: u32,
        used: u32,
        starts: *const u32,
        places: *mut u32,
        tokens: *mut u32,
    ) {
        let pair = thread::blockIdx_x() * BLOCK + thread::threadIdx_x();
        if pair < pairs {
            unsafe {
                let id = ids.add(pair as usize).read() as usize;
                let place = places.add(pair as usize);
                let to = starts.add(id).read() + place.read();
                place.write(to);
                tokens.add(to as usize).write(pair / used);
            }
        }
    }
}
