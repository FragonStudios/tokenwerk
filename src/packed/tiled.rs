use super::codes::LANE;
use crate::kernels::packed::{CHUNK, LINE};
use crate::kernels::tiles::TILE;
use crate::matrix::Matrix;
use crate::threads::in_parallel;

const GROUP: usize = 32;

pub fn tiled(m: &Matrix, parts: usize) -> Matrix {
    let (steps, groups) = (m.cols / TILE / parts, m.cols / GROUP / parts);
    let bytes = m.codes.len() / (m.rows * m.cols);
    let code = |place: usize| {
        let at = place / bytes;
        let (step, lane, i) = (at / CHUNK, at / LANE % LINE, at % LANE);
        let (stream, step) = (step / steps, step % steps);
        let row = stream / parts * TILE + lane / 4 + 8 * (i / 2 % 2);
        let col = (stream % parts * steps + step) * TILE + 2 * (lane % 4) + i % 2 + 8 * (i / 4);
        m.codes[(row * m.cols + col) * bytes + place % bytes]
    };
    let scale = |at: usize| {
        let (stream, at) = (at / (TILE * groups), at % (TILE * groups));
        let group = stream % parts * groups + at / TILE;
        m.scales[(stream / parts * TILE + at % TILE) * (m.cols / GROUP) + group]
    };
    Matrix {
        storage: m.storage,
        rows: m.rows * parts,
        cols: m.cols / parts,
        codes: in_parallel(m.codes.len(), |range| range.map(code).collect::<Vec<_>>()).concat(),
        scales: (0..m.scales.len()).map(scale).collect(),
    }
}
