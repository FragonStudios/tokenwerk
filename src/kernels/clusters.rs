use super::BLOCK;
use cuda_device::{kernel, launch_bounds, thread};
use cuda_host::cuda_module;

#[cuda_module]
pub mod gpu {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_bounds(256)]
    pub unsafe fn nearest(
        products: *const f32,
        rows: u32,
        count: u32,
        first: u32,
        tops: *mut f32,
        ids: *mut u32,
    ) {
        let row = (thread::blockIdx_x() * BLOCK + thread::threadIdx_x()) as usize;
        unsafe {
            let (mut top, mut id) = if first == 0 {
                (f32::MIN, 0)
            } else {
                (tops.add(row).read(), ids.add(row).read())
            };
            let mut n = 0;
            while n < count {
                let v = products.add(n as usize * rows as usize + row).read();
                if v > top {
                    top = v;
                    id = first + n;
                }
                n += 1;
            }
            tops.add(row).write(top);
            ids.add(row).write(id);
        }
    }
}
