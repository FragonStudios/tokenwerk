use crate::device::{Device, DigitBatch, Digits, Res, Single, Weights, grid, ptr};
use crate::format::{Format, MxFp8, SCALE_GROUP};
use crate::kernels::clusters::gpu;
use crate::kernels::{BLOCK, PLAIN, STORE};
use crate::matrix::{Matrix, Storage};
use crate::threads::in_parallel;
use cuda_core::DeviceBuffer;
use std::cell::RefCell;
use std::ptr::null_mut;

const CLUSTERS: usize = 4096;
const AT_ONCE: usize = 512;
const DIGITS: usize = 3;
const TURNS: usize = 6;
const READ: usize = 8192;
const LEADING: usize = 512;

pub struct Clusters {
    centers: Weights,
    scores: DeviceBuffer<f32>,
    members: Vec<Vec<u32>>,
    lines: RefCell<DeviceBuffer<u32>>,
    exact: DeviceBuffer<f32>,
}

struct Words {
    codes: Vec<u8>,
    scales: Vec<u8>,
    cols: usize,
    values: [f32; 256],
}

impl Words {
    fn new(codes: Vec<u8>, scales: Vec<u8>, cols: usize) -> Self {
        let values = std::array::from_fn(|code| MxFp8::value(code as u64, 0));
        Self {
            codes,
            scales,
            cols,
            values,
        }
    }

    fn add(&self, row: usize, to: &mut [f32]) {
        let codes = &self.codes[row * self.cols..][..self.cols];
        let scales = &self.scales[row * self.cols / SCALE_GROUP..];
        let groups = codes.chunks_exact(SCALE_GROUP).zip(scales);
        for ((group, &scale), to) in groups.zip(to.chunks_exact_mut(SCALE_GROUP)) {
            let scale = f32::from_bits((scale as u32) << 23);
            for (to, &code) in to.iter_mut().zip(group) {
                *to += self.values[code as usize] * scale;
            }
        }
    }

    fn directions(&self, members: &[Vec<u32>]) -> Vec<f32> {
        self.sums(members, |rows, sum| {
            let mut word = vec![0.0; self.cols];
            for &row in rows {
                word.fill(0.0);
                self.add(row as usize, &mut word);
                let size = length(&word);
                sum.iter_mut().zip(&word).for_each(|(a, b)| *a += b / size);
            }
            length(sum)
        })
    }

    fn means(&self, members: &[Vec<u32>]) -> Vec<f32> {
        self.sums(members, |rows, sum| {
            rows.iter().for_each(|&row| self.add(row as usize, sum));
            rows.len().max(1) as f32
        })
    }

    fn sums(
        &self,
        members: &[Vec<u32>],
        sum: impl Fn(&[u32], &mut [f32]) -> f32 + Sync,
    ) -> Vec<f32> {
        in_parallel(members.len(), |range| {
            let mut centers = vec![0.0; range.len() * self.cols];
            for (rows, center) in members[range]
                .iter()
                .zip(centers.chunks_exact_mut(self.cols))
            {
                let size = sum(rows, center);
                center.iter_mut().for_each(|v| *v /= size);
            }
            centers
        })
        .concat()
    }
}

fn length(values: &[f32]) -> f32 {
    values.iter().map(|v| v * v).sum::<f32>().max(1e-20).sqrt()
}

fn members_of(ids: &[u32], clusters: usize) -> Vec<Vec<u32>> {
    let mut members = vec![Vec::new(); clusters];
    for (row, &id) in ids.iter().enumerate() {
        members[id as usize].push(row as u32);
    }
    members
}

fn best_first(scores: &[f32], count: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    let better = |a: &u32, b: &u32| scores[*b as usize].total_cmp(&scores[*a as usize]);
    order.select_nth_unstable_by(count - 1, better);
    order.truncate(count);
    order.sort_unstable_by(better);
    order
}

pub fn best_and_chance(exact: &[f32]) -> (usize, f32) {
    let best = (0..exact.len()).max_by(|&a, &b| exact[a].total_cmp(&exact[b]));
    let best = best.unwrap_or(0);
    let all: f32 = exact.iter().map(|v| (v - exact[best]).exp()).sum();
    (best, 1.0 / all)
}

impl Clusters {
    pub fn of(device: &Device, w: &Weights) -> Res<Self> {
        if w.storage != Storage::MxFp8 || w.rows % CLUSTERS != 0 {
            return Err(format!("no clusters of {} {:?} words", w.rows, w.storage).into());
        }
        let (s, gpu) = (&device.stream, gpu::load(&device.context)?);
        let words = Words::new(
            w.plain.codes.to_host_vec(s)?,
            w.plain.scales.to_host_vec(s)?,
            w.cols,
        );
        let apart = w.rows / CLUSTERS;
        let first: Vec<Vec<u32>> = (0..CLUSTERS)
            .map(|c| vec![(c * apart + c % apart) as u32])
            .collect();
        let mut centers = words.directions(&first);
        let products = device.zeroed::<f32>(AT_ONCE * w.rows)?;
        let codes = device.zeroed::<u8>(AT_ONCE * w.cols * DIGITS)?;
        let tops = device.zeroed::<f32>(AT_ONCE)?;
        let (found, ids) = (device.zeroed::<f32>(w.rows)?, device.zeroed::<u32>(w.rows)?);
        let mut members = Vec::new();
        for _ in 0..TURNS {
            for start in (0..CLUSTERS).step_by(AT_ONCE) {
                let x = device.vector(&centers[start * w.cols..][..AT_ONCE * w.cols])?;
                let input = Digits {
                    codes: ptr(&codes),
                    tops: ptr(&tops),
                    whole: null_mut(),
                    count: DIGITS,
                    rest: 0,
                };
                device.split(AT_ONCE, ptr(&x), w.cols, input)?;
                let (name, stride, output) = ("cluster", w.cols, ptr(&products));
                let (bent, finish) = (Digits::NONE, STORE);
                let batch = DigitBatch {
                    name,
                    weights: w,
                    input,
                    stride,
                    output,
                    bent,
                    finish,
                };
                device.gemm_digits(AT_ONCE, batch)?;
                unsafe {
                    let (blocks, rows) = (grid(w.rows / BLOCK as usize, BLOCK), w.rows as u32);
                    let (count, start) = (AT_ONCE as u32, start as u32);
                    gpu.nearest(
                        s,
                        blocks,
                        output,
                        rows,
                        count,
                        start,
                        ptr(&found),
                        ptr(&ids),
                    )?;
                }
                s.synchronize()?;
            }
            members = members_of(&ids.to_host_vec(s)?, CLUSTERS);
            centers = words.directions(&members);
        }
        let means = words.means(&members);
        let halves = means
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes());
        let means = Matrix {
            storage: Storage::Bf16,
            rows: CLUSTERS,
            cols: w.cols,
            codes: halves.collect(),
            scales: Vec::new(),
        };
        Ok(Self {
            centers: device.upload(&means.convert(Storage::MxFp8)?)?,
            scores: device.zeroed(CLUSTERS)?,
            members,
            lines: RefCell::new(device.zeroed(READ)?),
            exact: device.zeroed(READ)?,
        })
    }

    pub fn best(&self, device: &Device, w: &Weights, state: *const f32) -> Res<(u32, f32)> {
        let s = &device.stream;
        let single = |name, weights, output| Single {
            name,
            weights,
            input: state,
            norm: None,
            mode: PLAIN,
            output,
            finish: STORE,
        };
        device.gemv(single("centers", &self.centers, ptr(&self.scores)))?;
        let order = best_first(&self.scores.to_host_vec(s)?, LEADING);
        let near = order
            .iter()
            .flat_map(|&cluster| &self.members[cluster as usize]);
        let mut lines: Vec<u32> = near.take(READ).copied().collect();
        lines.resize(READ, u32::MAX);
        self.lines.borrow_mut().copy_from_host(s, &lines)?;
        let lines_there = ptr(&self.lines.borrow());
        device.gemv_lines(single("members", w, ptr(&self.exact)), lines_there, READ)?;
        let exact = self.exact.to_host_vec(s)?;
        let (best, chance) = best_and_chance(&exact);
        Ok((lines[best], chance))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centers_point_where_their_words_point() {
        let one = (0..256).find(|&c| MxFp8::value(c, 0) == 1.0).unwrap() as u8;
        let row = |at: usize| (0..SCALE_GROUP).map(move |i| if i == at { one } else { 0 });
        let codes: Vec<u8> = row(0).chain(row(1)).chain(row(1)).collect();
        let words = Words::new(codes, vec![128, 127, 127], SCALE_GROUP);
        let members = vec![vec![0, 1], vec![2], vec![]];
        let directions = words.directions(&members);
        assert!((directions[0] - 0.5f32.sqrt()).abs() < 1e-6);
        assert!((directions[1] - 0.5f32.sqrt()).abs() < 1e-6);
        assert_eq!(directions[SCALE_GROUP + 1], 1.0);
        let means = words.means(&members);
        assert_eq!(&means[..2], &[1.0, 0.5]);
        assert!(means[2 * SCALE_GROUP..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn every_word_is_in_the_cluster_it_was_given() {
        assert_eq!(members_of(&[2, 0, 2], 3), [vec![1], vec![], vec![0, 2]]);
    }

    #[test]
    fn the_best_clusters_come_first() {
        assert_eq!(best_first(&[0.5, 3.0, -1.0, 2.0], 3), [1, 3, 0]);
        let (best, chance) = best_and_chance(&[1.0, 1.0, f32::MIN]);
        assert!(best < 2 && chance == 0.5);
    }
}
