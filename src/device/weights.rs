use super::{Device, Res, grid, ptr};
use crate::kernels::sheets::{SHEET_ROWS, STEP};
use crate::kernels::{BLOCK, TILE_ROWS, fast};
use crate::matrix::{Matrix, Storage};
use crate::packed::{Form, Packed};
use cuda_core::DeviceBuffer;

pub struct Pair {
    pub codes: DeviceBuffer<u8>,
    pub scales: DeviceBuffer<u8>,
}

impl Pair {
    fn upload(device: &Device, m: &Matrix) -> Res<Self> {
        const NO_SCALES: [u8; 8] = [0; 8];
        let scales = if m.scales.is_empty() {
            &NO_SCALES
        } else {
            &m.scales[..]
        };
        let pair = Self {
            codes: DeviceBuffer::from_host(&device.stream, &m.codes)?,
            scales: DeviceBuffer::from_host(&device.stream, scales)?,
        };
        device.count_weights(pair.bytes());
        Ok(pair)
    }

    pub fn bytes(&self) -> usize {
        self.codes.len() + self.scales.len()
    }
}

pub struct Weights {
    pub storage: Storage,
    pub rows: usize,
    pub cols: usize,
    pub plain: Pair,
    pub packed: Option<Packed>,
    pub doubled: Option<Pair>,
    pub sheet: Option<Pair>,
    pub(super) signs: Option<DeviceBuffer<f32>>,
}

#[derive(Clone, Copy, Default)]
pub struct Copies {
    pub form: Option<Form>,
    pub doubled: bool,
    pub sheet: bool,
}

impl Device {
    pub fn upload(&self, m: &Matrix) -> Res<Weights> {
        self.upload_with(m, Copies::default())
    }

    pub fn upload_with(&self, m: &Matrix, copies: Copies) -> Res<Weights> {
        let plain = Pair::upload(self, m)?;
        let packed = copies.form.map(|form| Packed::of(self, m, form));
        let packed = packed.transpose()?;
        let doubled = if copies.doubled && m.storage == Storage::Bf16 {
            if m.cols % fast::LINE as usize != 0 || m.rows % TILE_ROWS as usize != 0 {
                return Err(
                    format!("{} x {} does not fit the fast product", m.rows, m.cols).into(),
                );
            }
            Some(Pair::upload(self, &m.doubled())?)
        } else {
            None
        };
        let sheet = match copies.sheet {
            true => Some(self.sheet_of(&plain, m)?),
            false => None,
        };
        let Matrix {
            storage,
            rows,
            cols,
            ..
        } = *m;
        Ok(Weights {
            storage,
            rows,
            cols,
            plain,
            packed,
            doubled,
            sheet,
            signs: None,
        })
    }

    fn sheet_of(&self, plain: &Pair, m: &Matrix) -> Res<Pair> {
        let fits = matches!(m.storage, Storage::MxFp8 | Storage::Bf16);
        if !fits || m.rows % SHEET_ROWS != 0 || m.cols % STEP != 0 {
            return Err(format!("no sheet of {} x {} {:?}", m.rows, m.cols, m.storage).into());
        }
        let (s, g, cols) = (&self.stream, &self.sheets, m.cols as u32);
        let sheet = Pair {
            codes: self.zeroed(plain.codes.len())?,
            scales: self.zeroed(plain.scales.len())?,
        };
        let blocks = |len: usize| grid(len.div_ceil(BLOCK as usize), BLOCK);
        let (codes, scales) = (blocks(plain.codes.len()), blocks(plain.scales.len()));
        unsafe {
            if m.storage == Storage::Bf16 {
                let blocks = blocks(plain.codes.len() / 2);
                let (from, to) = (
                    ptr(&plain.codes) as *const u16,
                    ptr(&sheet.codes) as *mut u16,
                );
                g.arrange::<u16>(s, blocks, from, to, cols)?;
            } else {
                g.arrange::<u8>(s, codes, ptr(&plain.codes), ptr(&sheet.codes), cols)?;
                g.arrange_scales(s, scales, ptr(&plain.scales), ptr(&sheet.scales), cols)?;
            }
        }
        s.synchronize()?;
        self.count_weights(sheet.bytes());
        Ok(sheet)
    }
}
