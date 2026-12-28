mod products;
mod rotate;
mod weights;

pub use self::products::{Batch, DigitBatch, Digits, Few, Frame, Plane, Single};
pub use self::weights::{Copies, Weights};

use crate::kernels::{
    BLOCK, NORM, PICK, PLAIN, ROUND, STORE, dense, fast, packed, rounded, sheets, tiles,
};
use crate::profile::{Profile, Work};
use crate::sums;
use cuda_core::memory::{memcpy_dtod_async, memcpy_htod_async, memset_d8_async};
use cuda_core::{CudaContext, CudaModule, DeviceBuffer, Event, LaunchConfig, Stream, sys};
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

pub const MOST_ROWS: usize = ROUND;
const MEGABYTES: usize = 8;

macro_rules! for_format {
    ($storage:expr, $format:ident => $launch:expr) => {
        for_format!(@select $storage, $format => $launch, Bf16 F16 Int8 MxFp8;
            _ => return Err("unsupported storage for thin projection".into()))
    };
    (dense $storage:expr, $format:ident => $launch:expr) => {
        for_format!(@select $storage, $format => $launch, Bf16 F16 Int8 MxFp8 MxFp4 Ternary;)
    };
    (@select $storage:expr, $format:ident => $launch:expr, $($kind:ident)+; $($other:tt)*) => {
        match $storage {
            $(crate::matrix::Storage::$kind => {
                type $format = crate::format::$kind;
                $launch
            },)+
            $($other)*
        }
    };
}
pub(crate) use for_format;

pub fn gpu_and_driver() -> Res<(String, String)> {
    let mut version = 0;
    let gpu = cuda_core::Device::new(0)?.name()?;
    match unsafe { sys::cuDriverGetVersion(&mut version) } {
        0 => (),
        code => return Err(format!("cuDriverGetVersion: {code}").into()),
    }
    let own = std::fs::read_to_string("/proc/driver/nvidia/version").unwrap_or_default();
    let is_version =
        |word: &&str| word.contains('.') && word.starts_with(|c: char| c.is_ascii_digit());
    let own = own.split_whitespace().find(is_version).unwrap_or("unknown");
    let (major, minor) = (version / 1000, version % 1000 / 10);
    Ok((gpu, format!("{own}, CUDA {major}.{minor}")))
}

pub fn ptr<T>(b: &DeviceBuffer<T>) -> *mut T {
    b.cu_deviceptr() as *mut T
}

pub struct Memory {
    pub free: usize,
    pub all: usize,
    pub is_shared: bool,
}

pub fn memory_of(context: &CudaContext) -> Res<Memory> {
    context.bind_to_thread()?;
    let (mut free, mut total) = (0, 0);
    match unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) } {
        0 => {}
        code => return Err(format!("cuMemGetInfo: {code}").into()),
    }
    let host = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    Ok(Memory::of(&host, free, total))
}

impl Memory {
    fn of(host: &str, free: usize, total: usize) -> Self {
        let line = |name: &str| {
            let line = host.lines().find_map(|line| line.strip_prefix(name))?;
            let kilobytes = line.split_whitespace().next()?;
            Some(kilobytes.parse::<usize>().ok()? * 1024)
        };
        let is_near = |all: &usize| (all / 10 * 9..=all / 10 * 11).contains(&total);
        let shared = line("MemTotal:").filter(is_near);
        let shared = shared.and_then(|_| line("MemAvailable:"));
        Self {
            free: shared.map_or(free, |available| available.max(free)),
            all: total,
            is_shared: shared.is_some(),
        }
    }
}

pub fn evenly(size: usize, part: usize, what: &str) -> Res<usize> {
    if part == 0 || !size.is_multiple_of(part) {
        return Err(format!("{what}: {size} is not a multiple of {part}").into());
    }
    Ok(size / part)
}

pub fn turns(rows: usize, most: usize) -> impl Iterator<Item = (usize, usize)> {
    let first = (0..rows).step_by(most);
    first.map(move |first| (first, most.min(rows - first)))
}

pub fn fits(needed: usize, room: usize, what: &str) -> Res<()> {
    if needed > room {
        return Err(format!("{what}: {needed} are too many, there is room for {room}").into());
    }
    Ok(())
}

pub fn grid(blocks: usize, threads: u32) -> LaunchConfig {
    plane(blocks, 1, threads)
}

pub fn plane(columns: usize, rows: usize, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (columns as u32, rows as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[derive(Clone, Copy)]
enum Lane {
    Main,
    Aside,
    Ahead,
}

struct Back<'a>(&'a Cell<Lane>, Lane);

impl Drop for Back<'_> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

pub struct Device {
    pub context: Arc<CudaContext>,
    pub stream: Arc<Stream>,
    aside: Arc<Stream>,
    ahead: Arc<Stream>,
    lane: Cell<Lane>,
    is_shared: Cell<bool>,
    pub dense: dense::gpu::LoadedModule,
    rotations: std::cell::OnceCell<rotate::Workspace>,
    pub packed: packed::gpu::LoadedModule,
    pub tiles: tiles::gpu::LoadedModule,
    pub fast: fast::gpu::LoadedModule,
    pub rounded: rounded::gpu::LoadedModule,
    sheets: sheets::gpu::LoadedModule,
    pub most_shared: u32,
    pub profile: Option<Profile>,
    pub weight_bytes: Cell<usize>,
    pub megabytes: Cell<usize>,
    pub sweep: Cell<usize>,
    pub prefers_shared: Cell<bool>,
    pub has_ahead: Cell<bool>,
    pub eps: f32,
    pub logits: DeviceBuffer<f32>,
    best: DeviceBuffer<u32>,
    widened: RefCell<HashSet<(usize, &'static str)>>,
}

impl Device {
    pub fn open(eps: f32, vocab: usize) -> Res<Self> {
        let context = CudaContext::new(0)?;
        let stream = context.default_stream();
        let first = context.stream_priority_range()?.greatest();
        let aside = context.new_stream_with_priority(first)?;
        let ahead = context.new_stream()?;
        Ok(Self {
            dense: dense::gpu::load(&context)?,
            rotations: Default::default(),
            packed: packed::gpu::load(&context)?,
            tiles: tiles::gpu::load(&context)?,
            fast: fast::gpu::load(&context)?,
            rounded: rounded::gpu::load(&context)?,
            sheets: sheets::gpu::load(&context)?,
            most_shared: context.max_opt_in_shared_memory_per_block()?,
            logits: DeviceBuffer::zeroed(&stream, MOST_ROWS * vocab)?,
            best: DeviceBuffer::zeroed(&stream, 2 * vocab.div_ceil(PICK as usize))?,
            profile: None,
            widened: RefCell::default(),
            weight_bytes: Cell::new(0),
            megabytes: Cell::new(MEGABYTES),
            sweep: Cell::new(MEGABYTES),
            prefers_shared: Cell::new(true),
            has_ahead: Cell::new(true),
            eps,
            context,
            stream,
            aside,
            ahead,
            lane: Cell::new(Lane::Main),
            is_shared: Cell::new(false),
        })
    }

    pub fn now(&self) -> &Arc<Stream> {
        match self.lane.get() {
            Lane::Main => &self.stream,
            Lane::Aside => &self.aside,
            Lane::Ahead => &self.ahead,
        }
    }

    pub fn beside(&self, work: impl FnOnce() -> Res<()>) -> Res<()> {
        self.aside.join(&self.stream)?;
        self.on(Lane::Aside, work)
    }

    pub fn ahead(&self, work: impl FnOnce() -> Res<()>) -> Res<Event> {
        self.ahead.join(&self.stream)?;
        self.on(Lane::Ahead, work)?;
        Ok(self.ahead.record_event(None)?)
    }

    pub fn settle(&self) -> Res<()> {
        self.stream.join(&self.aside)?;
        Ok(self.stream.join(&self.ahead)?)
    }

    fn on(&self, lane: Lane, work: impl FnOnce() -> Res<()>) -> Res<()> {
        let _back = Back(&self.lane, self.lane.replace(lane));
        work()
    }

    pub fn prefer_shared(&self, wanted: bool) -> Res<()> {
        let wanted = wanted && self.prefers_shared.get();
        if self.is_shared.replace(wanted) == wanted {
            return Ok(());
        }
        let wish = if wanted {
            sys::CUfunc_cache_enum_CU_FUNC_CACHE_PREFER_SHARED
        } else {
            sys::CUfunc_cache_enum_CU_FUNC_CACHE_PREFER_NONE
        };
        match unsafe { sys::cuCtxSetCacheConfig(wish) } {
            0 => Ok(()),
            code => Err(format!("cuCtxSetCacheConfig: {code}").into()),
        }
    }

    pub fn meet(&self) -> Res<()> {
        Ok(self.stream.join(&self.aside)?)
    }

    fn synchronize(&self) -> Res<()> {
        self.now().synchronize()?;
        Ok(self.stream.synchronize()?)
    }

    pub fn zeroed<T: cuda_core::DeviceCopy>(&self, len: usize) -> Res<DeviceBuffer<T>> {
        Ok(DeviceBuffer::zeroed(&self.stream, len)?)
    }

    pub fn vector(&self, values: &[f32]) -> Res<DeviceBuffer<f32>> {
        Ok(DeviceBuffer::from_host(&self.stream, values)?)
    }

    pub fn put_ids(&self, to: &mut DeviceBuffer<u32>, ids: &[u32]) -> Res<()> {
        fits(ids.len(), to.len(), "token ids")?;
        let stream = self.now();
        self.context.bind_to_thread()?;
        let copy = unsafe {
            memcpy_htod_async(
                to.cu_deviceptr(),
                ids.as_ptr(),
                size_of_val(ids),
                stream.cu_stream(),
            )
        };
        let done = stream.synchronize();
        copy?;
        Ok(done?)
    }

    pub fn copy(&self, from: *const f32, to: *mut f32, count: usize) -> Res<()> {
        let (s, bytes) = (self.now(), size_of::<f32>() * count);
        self.context.bind_to_thread()?;
        Ok(unsafe { memcpy_dtod_async(to as u64, from as u64, bytes, s.cu_stream())? })
    }

    pub fn clear(&self, from: *mut f32, count: usize) -> Res<()> {
        let (s, bytes) = (self.now(), size_of::<f32>() * count);
        self.context.bind_to_thread()?;
        Ok(unsafe { memset_d8_async(from as u64, 0, bytes, s.cu_stream())? })
    }

    pub fn count_weights(&self, bytes: usize) {
        self.weight_bytes.set(self.weight_bytes.get() + bytes);
    }

    pub fn widen(&self, module: &Arc<CudaModule>, kernel: &'static str, bytes: u32) -> Res<()> {
        let place = Arc::as_ptr(module) as usize;
        if self.widened.borrow_mut().insert((place, kernel)) {
            module
                .load_function(kernel)?
                .set_max_dynamic_shared_memory_bytes(bytes)
                .map_err(|e| format!("shared memory of {kernel}: {e}"))?;
        }
        Ok(())
    }

    pub fn timed(
        &self,
        name: &'static str,
        bytes: usize,
        launch: impl FnOnce() -> Res<()>,
    ) -> Res<()> {
        self.measured(name, Work { bytes, products: 0 }, launch)
    }

    pub fn measured(
        &self,
        name: &'static str,
        work: Work,
        launch: impl FnOnce() -> Res<()>,
    ) -> Res<()> {
        let named = |result: Res<()>| result.map_err(|e| format!("{name}: {e}").into());
        let Some(profile) = &self.profile else {
            return named(launch());
        };
        self.synchronize()?;
        let start = Instant::now();
        named(launch())?;
        named(self.synchronize())?;
        profile.add(name, start.elapsed().as_secs_f64(), work);
        Ok(())
    }

    pub fn embed(&self, table: &Weights, ids: *const u32, count: usize, out: *mut f32) -> Res<()> {
        let blocks = grid(count * table.cols / BLOCK as usize, BLOCK);
        let (codes, scales) = (
            ptr(&table.plain.codes) as *const u64,
            ptr(&table.plain.scales) as *const u8,
        );
        let (s, width) = (self.now(), table.cols as u32);
        unsafe {
            for_format!(dense table.storage, F => {
                self.dense.embed::<F>(s, blocks, codes, scales, ids, out, width)?
            });
        }
        self.unrotate_embeddings(table, out, count)?;
        Ok(())
    }

    pub fn greedy(
        &self,
        output: &Weights,
        state: *const f32,
        norm: Option<&DeviceBuffer<f32>>,
    ) -> Res<u32> {
        self.gemv(Single {
            name: "logits",
            weights: output,
            input: state,
            norm,
            mode: if norm.is_some() { NORM } else { PLAIN },
            output: ptr(&self.logits),
            finish: STORE,
        })?;
        self.best()
    }

    pub fn sum_of_scores(&self) -> Res<u64> {
        let logits = self.logits.to_host_vec(&self.stream)?;
        let own = &logits[..logits.len() / MOST_ROWS];
        let add = |sum, v: &f32| sums::add(sum, &v.to_le_bytes());
        Ok(own.iter().fold(sums::START, add))
    }

    fn best(&self) -> Res<u32> {
        let vocab = self.logits.len() / MOST_ROWS;
        let blocks = grid(self.best.len() / 2, 32);
        let (logits, best) = (ptr(&self.logits), ptr(&self.best));
        unsafe {
            self.dense
                .pick(&self.stream, blocks, logits, vocab as u32, best)?
        };
        let mut top = (f32::MIN, u32::MAX);
        for pair in self.best.to_host_vec(&self.stream)?.chunks_exact(2) {
            let value = f32::from_bits(pair[0]);
            if value > top.0 {
                top = (value, pair[1]);
            }
        }
        if top.1 == u32::MAX || !top.0.is_finite() {
            return Err("no finite logit".into());
        }
        Ok(top.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::search::SEARCHED;

    #[test]
    #[ignore = "requires CUDA"]
    fn only_the_requested_ids_are_uploaded() -> Res<()> {
        let device = Device::open(1e-5, 1)?;
        let mut ids = device.zeroed::<u32>(16384)?;
        for count in [1, 2, 4, 8, 16384] {
            let words: Vec<u32> = (1..=count).collect();
            device.put_ids(&mut ids, &words)?;
            let placed = ids.to_host_vec(device.now())?;
            assert_eq!(placed[..words.len()], words);
            assert!(placed[words.len()..].iter().all(|&id| id == 0));
        }
        assert!(device.put_ids(&mut ids, &vec![0; 16385]).is_err());
        Ok(())
    }

    #[test]
    fn memory_shared_with_the_host_counts_what_the_host_can_give() {
        let host = "MemTotal:       1000 kB\nMemFree:  10 kB\nMemAvailable:    600 kB\n";
        let read = |host, total: usize| {
            let memory = Memory::of(host, 9 << 10, total << 10);
            (memory.free >> 10, memory.is_shared)
        };
        assert_eq!(read(host, 990), (600, true));
        assert_eq!(read(host, 100), (9, false));
        assert_eq!(read(host, 2000), (9, false));
        assert_eq!(read("", 990), (9, false));
    }

    #[test]
    fn a_fault_beside_the_main_lane_leads_back_to_it() {
        let lane = Cell::new(Lane::Main);
        let fault = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _back = Back(&lane, lane.replace(Lane::Aside));
            panic!("a fault beside");
        }));
        assert!(fault.is_err() && matches!(lane.get(), Lane::Main));
    }

    #[test]
    fn turns_bring_every_row_once_and_never_too_many() {
        let all = |rows, most| turns(rows, most).collect::<Vec<_>>();
        assert_eq!(all(ROUND, SEARCHED), [(0, 4), (4, 4)]);
        assert_eq!(all(5, 4), [(0, 4), (4, 1)]);
        assert_eq!(all(4, 8), [(0, 4)]);
        assert!(all(0, 4).is_empty());
    }
}
