use super::vision::{Encoder, TEXT};
use crate::device::{Device, Res, ptr};
use crate::models::{block::rotary_table, images::Encoded};
use crate::picture::{Format, Placed};

use cuda_core::DeviceBuffer;

pub const ROTARY: usize = 64;

#[derive(Clone)]
struct Grid {
    first: usize,
    end: usize,
    cols: usize,
    base: usize,
    skip: usize,
}

impl Grid {
    fn new(start: usize, cols: usize, rows: usize, previous: Option<&Self>) -> Res<Self> {
        if previous.is_some_and(|g| start <= g.end) || cols == 0 || rows == 0 {
            return Err("invalid image placement".into());
        }
        let before = previous.map_or(0, |g| g.skip);
        let first = start + 1;
        let cells = rows * cols;
        Ok(Self {
            first,
            end: first + cells,
            cols,
            base: first - before,
            skip: before + cells - cols.max(rows),
        })
    }

    fn angles(&self, theta: f64) -> Vec<f32> {
        rotary_table(self.end - self.first, theta, ROTARY, |cell, i| {
            self.base
                + match i % 3 {
                    1 if i < 33 => cell / self.cols,
                    2 if i < 30 => cell % self.cols,
                    _ => 0,
                }
        })
    }
}

struct Frame {
    grid: Grid,
    angles: std::sync::Arc<DeviceBuffer<f32>>,
    data: Option<Encoded>,
}

pub struct Images {
    frames: Vec<Frame>,
    theta: f64,
}

impl Images {
    pub fn new(theta: f64) -> Self {
        Self {
            frames: Vec::new(),
            theta,
        }
    }

    pub fn prefix(&self, pos: usize) -> Self {
        let frames = self
            .frames
            .iter()
            .take_while(|f| f.grid.end <= pos)
            .map(|f| Frame {
                grid: f.grid.clone(),
                angles: f.angles.clone(),
                data: None,
            })
            .collect();
        Self {
            frames,
            theta: self.theta,
        }
    }

    pub fn place(&mut self, d: &Device, encoder: &Encoder, image: &Placed) -> Res<()> {
        let plan = image.picture.plan;
        if plan.format != Format::Qwen {
            return Err("unexpected image format".into());
        }
        let cols = plan.cells_x as usize;
        let rows = plan.cells_y as usize;
        let grid = Grid::new(image.start, cols, rows, self.frames.last().map(|f| &f.grid))?;
        let rows = encoder.encode(d, &image.picture.values, cols * 2, rows * 2)?;
        let angles = d.vector(&grid.angles(self.theta))?;
        d.now().synchronize()?;
        let image = Encoded {
            start: image.start,
            plan,
            rows,
        };
        self.frames.push(Frame {
            grid,
            angles: std::sync::Arc::new(angles),
            data: Some(image),
        });
        Ok(())
    }

    pub fn insert(
        &self,
        d: &Device,
        update: &DeviceBuffer<f32>,
        pos: usize,
        count: usize,
    ) -> Res<()> {
        for frame in &self.frames {
            if let Some(image) = &frame.data {
                image.insert(d, update, TEXT, pos, count)?;
            }
        }
        Ok(())
    }

    pub fn rope(&self, text: &DeviceBuffer<f32>, pos: usize) -> Res<*mut f32> {
        for frame in self.frames.iter().rev() {
            let grid = &frame.grid;
            if pos >= grid.end {
                return Ok(ptr(text).wrapping_add((pos - grid.skip) * ROTARY));
            }
            if pos >= grid.first {
                return Ok(ptr(&frame.angles).wrapping_add((pos - grid.first) * ROTARY));
            }
        }
        Ok(ptr(text).wrapping_add(pos * ROTARY))
    }

    pub fn rewind(&mut self, pos: usize) {
        self.frames.retain(|f| f.grid.end <= pos);
    }

    pub fn release(&mut self) {
        for frame in &mut self.frames {
            frame.data = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_coordinates_and_text_resume_after_multiple_grids() -> Res<()> {
        let a = Grid::new(3, 3, 2, None)?;
        assert_eq!((a.first, a.end, a.end - a.skip), (4, 10, 7));
        let b = Grid::new(11, 2, 5, Some(&a))?;
        assert_eq!((b.first, b.base, b.end, b.end - b.skip), (12, 9, 22, 14));
        let angles = b.angles(1.0);
        let cell = &angles[7 * ROTARY..8 * ROTARY];
        for (i, coord) in [(0, 9), (1, 12), (2, 10), (29, 10), (30, 9), (31, 12)] {
            assert_eq!(cell[i], (coord as f64).cos() as f32);
            assert_eq!(cell[i + 32], (coord as f64).sin() as f32);
        }
        assert!(Grid::new(a.end, 1, 1, Some(&a)).is_err());
        Ok(())
    }
}
