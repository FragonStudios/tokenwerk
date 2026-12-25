use super::rows::{CENTERED, GATHERED, JOINED, Rows, Space};
use super::{FINDER_APART, Mistral5};
use crate::device::{Device, Res, Weights, fits, grid, plane, ptr, turns};
use crate::kernels::choose_once::{MOST_ONCE, WORKERS};
use crate::kernels::gather;
use crate::kernels::search::{self, KEYS, SEARCHED, TALLIES, TILE_BYTES};
use crate::kernels::sparse::{FINDER, FINDERS, ROW, SHARES_BYTES, TOGETHER, WIDTH};
use crate::kernels::{BLOCK, STORE};
use crate::profile::Work;
use crate::recall::{Asked, Cache};
use cuda_core::{DeviceBuffer, LaunchConfig};
use std::ptr::{null, null_mut};

const SAMPLES: usize = 2048;
const ROOM: usize = 8192;
const LISTS: usize = 2 * ROOM + SAMPLES;

pub struct Sparse {
    pub qkv: Weights,
    pub output: Weights,
    pub find_query: Weights,
    pub find_key: Weights,
    pub query_norm: [DeviceBuffer<f32>; 2],
    pub key_norm: [DeviceBuffer<f32>; 2],
    pub cache: DeviceBuffer<u8>,
    pub cache_scales: DeviceBuffer<f32>,
    pub index: DeviceBuffer<u8>,
    pub index_scales: DeviceBuffer<f32>,
}

pub struct SearchBuffers {
    centered: Rows,
    finder: DeviceBuffer<f32>,
    found: DeviceBuffer<f32>,
    query: DeviceBuffer<u8>,
    query_scales: DeviceBuffer<f32>,
    scores: DeviceBuffer<f32>,
    tallies: DeviceBuffer<u32>,
    chosen: DeviceBuffer<u32>,
    bars: DeviceBuffer<f32>,
    counts: DeviceBuffer<u32>,
}

impl SearchBuffers {
    pub fn new(
        device: &Device,
        space: Space,
        hidden: usize,
        reach: Option<(usize, usize, usize)>,
    ) -> Res<Self> {
        let tokens = space.tokens;
        let (few, places, chosen) = reach.unwrap_or((1, 4, 0));
        Ok(Self {
            centered: Rows::new(device, space, hidden)?,
            finder: device.zeroed(tokens * FINDER_APART)?,
            found: device.zeroed(tokens * FINDERS * FINDER)?,
            query: device.zeroed(tokens * FINDERS * FINDER)?,
            query_scales: device.zeroed(tokens * FINDERS)?,
            scores: device.zeroed(few * places)?,
            tallies: device.zeroed(few * TALLIES)?,
            chosen: device.zeroed((tokens * chosen).max(1))?,
            bars: device.zeroed(tokens)?,
            counts: device.zeroed(tokens)?,
        })
    }

    pub fn forget(&mut self, device: &Device) -> Res<()> {
        self.tallies.zero_async(&device.stream)?;
        Ok(())
    }
}

impl Sparse {
    pub fn clear(&self, device: &Device, slot: usize, context: usize) -> Res<()> {
        const SCALES: usize = ROW / FINDER;
        let of_slot = |scales: *mut f32, count: usize| unsafe { scales.add(slot * count) };
        device.clear(of_slot(ptr(&self.index_scales), context), context)?;
        let count = SCALES * context;
        device.clear(of_slot(ptr(&self.cache_scales), count), count)
    }
}

struct Quantised {
    codes: *mut u8,
    scales: *mut f32,
    table: *const u32,
}

#[derive(Clone, Copy)]
struct Scan {
    queries: *const u8,
    query_scales: *const f32,
    shares: *const f32,
    keys: *const u8,
    key_scales: *const f32,
    chosen: *mut u32,
    seen: usize,
}

impl Scan {
    fn from_row(self, row: usize, limit: usize) -> Self {
        unsafe {
            Self {
                queries: self.queries.add(row * FINDERS * FINDER),
                query_scales: self.query_scales.add(row * FINDERS),
                shares: self.shares.add(row * FINDER_APART),
                chosen: self.chosen.add(row * limit),
                seen: self.seen + row,
                ..self
            }
        }
    }
}

impl Mistral5 {
    pub fn sparse(&self, tokens: usize, pos: usize, a: &Sparse) -> Res<()> {
        let (heads, limit, room) = (self.config.heads, self.config.chosen, &self.search);
        let (wide, finder, found) = (ptr(&self.wide), ptr(&room.finder), ptr(&room.found));
        let seen = self.crowd.longest().unwrap_or(pos + tokens);
        let table = self.crowd.table();
        let home = self.crowd.agent.get() * self.context;
        let own = if table.is_null() { home + pos } else { 0 };
        let first = if table.is_null() {
            limit.saturating_sub(pos)
        } else {
            0
        };
        let (is_far, is_few) = (seen > limit, self.is_few(tokens));
        let mut kept = self.ahead(tokens, || {
            self.linear(tokens, "find_key", &a.find_key, &self.x, finder, STORE)?;
            self.center(tokens, (finder, FINDER_APART), &a.key_norm, found)?;
            let index = unsafe {
                Quantised {
                    codes: ptr(&a.index).add(own * FINDER),
                    scales: ptr(&a.index_scales).add(own),
                    table,
                }
            };
            self.quantise(tokens, 1, (found, FINDER), index)?;
            if is_far && is_few {
                self.ask(tokens - first, first, a)?;
            }
            Ok(())
        })?;
        if is_far && !is_few {
            self.ask(tokens - first, first, a)?;
            self.choose(tokens, pos, first, a)?;
        }
        self.linear(tokens, "qkv", &a.qkv, &self.x, wide, STORE)?;
        let stride = a.qkv.rows;
        const SCALES: usize = ROW / FINDER;
        let (row, target, cache) = unsafe {
            let (codes, scales) = (ptr(&a.cache), ptr(&a.cache_scales));
            let target = Quantised {
                codes: codes.add(own * ROW),
                scales: scales.add(own * SCALES),
                table,
            };
            let cache = Cache {
                codes: codes.add(home * ROW),
                scales: scales.add(home * SCALES),
            };
            (wide.add(heads * WIDTH), target, cache)
        };
        self.quantise(tokens, SCALES, (row, stride), target)?;
        if is_far && is_few {
            self.catch(kept.take())?;
            self.choose(tokens, pos, first, a)?;
        }
        self.attend(tokens, seen, (first, pos), (wide, stride), cache)?;
        self.spread(tokens, heads * WIDTH, &self.joined, JOINED)?;
        let update = ptr(&self.update);
        let finish = self.finish(STORE);
        self.linear(
            tokens,
            "sparse_out",
            &a.output,
            &self.joined,
            update,
            finish,
        )?;
        self.catch(kept)
    }

    fn attend(
        &self,
        tokens: usize,
        seen: usize,
        (first, pos): (usize, usize),
        (wide, stride): (*const f32, usize),
        cache: Cache,
    ) -> Res<()> {
        let (s, g) = (self.device.now(), &self.gpu.sparse);
        let (heads, limit) = (self.config.heads, self.config.chosen);
        let (chosen, out) = (ptr(&self.search.chosen), ptr(&self.joined.values));
        if !self.is_batch(tokens) {
            let asked = Asked {
                rows: tokens,
                before: pos,
                seen,
                queries: wide,
                stride,
                cache,
                chosen,
                first_chosen: first,
                table: self.crowd.table(),
                span: self.context,
            };
            return self.recall.attend(&self.device, asked, out);
        }
        let (stride, first, before) = (stride as u32, first as u32, pos as u32);
        let (count, most) = (heads as u32, limit as u32);
        let bytes = tokens * seen.min(limit) * ROW;
        if self.digits_for(tokens) == 1 && heads == gather::HEADS {
            let g = &self.gpu.gather;
            macro_rules! tiles {
                ($digits:literal) => {{
                    let bytes_held = gather::bytes(2) as u32;
                    let name = gather::gpu::attend_tiles_ptx_name::<2, $digits>();
                    self.device.widen(g.as_cuda_module(), name, bytes_held)?;
                    let blocks = LaunchConfig {
                        shared_mem_bytes: bytes_held,
                        ..grid(tokens, gather::THREADS as u32)
                    };
                    self.device.timed("attend", bytes, || unsafe {
                        Ok(g.attend_tiles::<2, $digits>(
                            s,
                            blocks,
                            wide,
                            stride,
                            cache.codes,
                            cache.scales,
                            chosen,
                            first,
                            out,
                            before,
                            most,
                        )?)
                    })
                }};
            }
            return match self.twice(GATHERED) {
                0 => tiles!(1),
                _ => tiles!(2),
            };
        }
        let shared = SHARES_BYTES as u32;
        self.device
            .widen(g.as_cuda_module(), "attend_together", shared)?;
        let blocks = LaunchConfig {
            shared_mem_bytes: shared,
            ..plane(heads / TOGETHER, tokens, BLOCK)
        };
        self.device.timed("attend", bytes, || unsafe {
            Ok(g.attend_together(
                s,
                blocks,
                wide,
                stride,
                cache.codes,
                cache.scales,
                chosen,
                first,
                out,
                count,
                before,
                most,
            )?)
        })
    }

    fn ask(&self, count: usize, first: usize, a: &Sparse) -> Res<()> {
        let (hidden, room) = (self.config.hidden, &self.search);
        let (centered, found) = (&room.centered, ptr(&room.found));
        let x = unsafe { ptr(&self.x.values).add(first * hidden) };
        self.center(count, (x, hidden), &a.query_norm, ptr(&centered.values))?;
        self.spread(count, hidden, centered, CENTERED)?;
        self.linear(count, "find_query", &a.find_query, centered, found, STORE)?;
        let query = Quantised {
            codes: ptr(&room.query),
            scales: ptr(&room.query_scales),
            table: null(),
        };
        self.quantise(count, FINDERS, (found, FINDERS * FINDER), query)
    }

    fn choose(&self, tokens: usize, before: usize, first: usize, a: &Sparse) -> Res<()> {
        let (room, count) = (&self.search, tokens - first);
        let home = self.crowd.agent.get() * self.context;
        let scan = unsafe {
            Scan {
                queries: ptr(&room.query),
                query_scales: ptr(&room.query_scales),
                shares: ptr(&room.finder).add(first * FINDER_APART + FINDER),
                keys: ptr(&a.index).add(home * FINDER),
                key_scales: ptr(&a.index_scales).add(home),
                chosen: ptr(&room.chosen),
                seen: before + first + 1,
            }
        };
        if !self.is_batch(tokens) {
            return self.choose_few(count, scan);
        }
        let at_once = self.wide.len() / LISTS;
        for (row, few) in turns(count, at_once) {
            self.choose_many(few, scan.from_row(row, self.config.chosen))?;
        }
        Ok(())
    }

    fn choose_few(&self, tokens: usize, scan: Scan) -> Res<()> {
        let (s, g, limit) = (self.device.now(), &self.gpu.search, self.config.chosen);
        let (table, span) = (self.crowd.table(), self.context as u32);
        let (groups, group_count) = self.crowd.looks().unwrap_or((null(), 1));
        let last = self.crowd.longest().unwrap_or(scan.seen + tokens - 1);
        let (scores, apart) = (ptr(&self.search.scores), last.next_multiple_of(4));
        fits(tokens * apart, self.search.scores.len(), "scores")?;
        fits(tokens * limit, self.search.chosen.len(), "positions")?;
        fits(tokens * TALLIES, self.search.tallies.len(), "tallies")?;
        let is_once = last <= MOST_ONCE;
        let tallies = |row: usize| match is_once {
            true => unsafe { ptr(&self.search.tallies).add(row * TALLIES) },
            false => null_mut(),
        };
        let at_once = if groups.is_null() { SEARCHED } else { tokens };
        let bytes = group_count * tokens.div_ceil(at_once) * last * FINDER;
        self.device.timed("search", bytes, || {
            for (row, few) in turns(tokens, at_once) {
                let part = scan.from_row(row, limit);
                let blocks = plane(last.div_ceil(KEYS), group_count, BLOCK);
                unsafe {
                    g.search(
                        s,
                        blocks,
                        part.queries,
                        part.query_scales,
                        part.shares,
                        FINDER_APART as u32,
                        part.keys,
                        part.key_scales,
                        scores.add(row * apart),
                        part.seen as u32,
                        few as u32,
                        apart as u32,
                        groups,
                        table,
                        span,
                        tallies(row),
                    )?
                };
            }
            Ok(())
        })?;
        self.device.timed("choose", 4 * tokens * last, || unsafe {
            let (apart, limit, seen) = (apart as u32, limit as u32, scan.seen as u32);
            if is_once {
                let (g, blocks) = (&self.gpu.choose_once, grid(tokens, WORKERS));
                return Ok(g.choose_once(
                    s,
                    blocks,
                    scores,
                    apart,
                    tallies(0),
                    seen,
                    limit,
                    scan.chosen,
                    table,
                )?);
            }
            let blocks = grid(tokens, BLOCK);
            Ok(g.choose(s, blocks, scores, apart, seen, limit, scan.chosen, table)?)
        })
    }

    fn choose_many(&self, tokens: usize, scan: Scan) -> Res<()> {
        let (s, g, limit) = (self.device.now(), &self.gpu.search, self.config.chosen);
        let (room, apart) = (&self.search, LISTS);
        let (found, bars) = (ptr(&self.wide), ptr(&room.bars));
        let samples = unsafe { found.add(2 * ROOM) };
        let counts = ptr(&room.counts);
        let (seen, count, apart) = (scan.seen as u32, tokens as u32, apart as u32);
        macro_rules! sift {
            ($name:literal, $wide:literal, $sample:literal, $reach:expr, $to:expr) => {{
                let name = search::gpu::sift_ptx_name::<$wide, $sample>();
                let bytes = $reach * FINDER;
                let products = tokens * FINDERS * bytes / 2;
                self.device
                    .widen(g.as_cuda_module(), name, TILE_BYTES as u32)?;
                let blocks = LaunchConfig {
                    shared_mem_bytes: TILE_BYTES as u32,
                    ..grid(tokens.div_ceil(8 * $wide), 32 * $wide)
                };
                self.device
                    .measured($name, Work { bytes, products }, || unsafe {
                        Ok(g.sift::<$wide, $sample>(
                            s,
                            blocks,
                            scan.queries,
                            scan.query_scales,
                            scan.shares,
                            FINDER_APART as u32,
                            scan.keys,
                            scan.key_scales,
                            seen,
                            count,
                            SAMPLES as u32,
                            bars,
                            $to,
                            apart,
                            ROOM as u32,
                            counts,
                        )?)
                    })?
            }};
        }
        macro_rules! sized {
            ($name:literal, $sample:literal, $reach:expr, $to:expr) => {
                sift!($name, 8, $sample, $reach, $to)
            };
        }
        let last = scan.seen + tokens - 1;
        sized!("sample", 1, SAMPLES, samples);
        self.device
            .timed("raise", 4 * tokens * SAMPLES, || unsafe {
                let (blocks, limit) = (grid(tokens, BLOCK), limit as u32);
                Ok(g.raise(s, blocks, samples, apart, SAMPLES as u32, seen, limit, bars)?)
            })?;
        sized!("sift", 0, last, found);
        self.device
            .timed("keep_best", 8 * tokens * ROOM / 2, || unsafe {
                let (blocks, limit) = (grid(tokens, BLOCK), limit as u32);
                Ok(g.keep_best(
                    s,
                    blocks,
                    found,
                    apart,
                    counts,
                    ROOM as u32,
                    limit,
                    scan.chosen,
                )?)
            })?;
        let counts = room.counts.to_host_vec(s)?;
        for (row, &count) in counts[..tokens].iter().enumerate() {
            if !(limit..=ROOM).contains(&(count as usize)) {
                self.choose_few(1, scan.from_row(row, limit))?;
            }
        }
        Ok(())
    }

    fn center(
        &self,
        rows: usize,
        (x, stride): (*const f32, usize),
        norm: &[DeviceBuffer<f32>; 2],
        out: *mut f32,
    ) -> Res<()> {
        let (s, g, eps) = (self.device.now(), &self.gpu.sparse, self.config.finder_eps);
        let (weight, bias, n) = (ptr(&norm[0]), ptr(&norm[1]), norm[0].len());
        let (blocks, stride, width) = (grid(rows, BLOCK), stride as u32, n as u32);
        self.device.timed("center", 4 * rows * n, || unsafe {
            Ok(g.center(s, blocks, x, weight, bias, out, stride, width, eps)?)
        })
    }

    fn quantise(
        &self,
        tokens: usize,
        per_token: usize,
        (x, stride): (*const f32, usize),
        to: Quantised,
    ) -> Res<()> {
        let (s, g) = (self.device.now(), &self.gpu.sparse);
        let Quantised {
            codes,
            scales,
            table,
        } = to;
        let span = self.context as u32;
        let (blocks, stride) = (grid(tokens * per_token, 32), stride as u32);
        let bytes = 4 * tokens * per_token * FINDER;
        self.device.timed("quantise", bytes, || unsafe {
            Ok(g.quantise(
                s,
                blocks,
                x,
                stride,
                per_token as u32,
                codes,
                scales,
                table,
                span,
            )?)
        })
    }
}
