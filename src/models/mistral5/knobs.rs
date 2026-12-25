use super::Mistral5;
use super::rows::LONG_CHUNK;
use crate::device::Res;
use crate::models::Knob;

const FEWEST: usize = 1024;
const MEGABYTES: [usize; 11] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48];
const THREADS: [usize; 4] = [256, 512, 768, 1024];
const LONG: usize = 4096;

impl Mistral5 {
    pub fn all_knobs(&self) -> Vec<Knob> {
        let most = self.space.tokens;
        let halves = std::iter::successors(Some(LONG_CHUNK), |n| Some(n / 2));
        let halves = halves.take_while(|&n| n >= FEWEST).filter(|&n| n < most);
        let tokens: Vec<usize> = [most].into_iter().chain(halves).collect();
        let device = &self.device;
        let knob = |name, read, values: &[usize], now| Knob {
            name,
            read,
            values: values.to_vec(),
            now,
        };
        let (shared, ahead) = (device.prefers_shared.get(), device.has_ahead.get());
        let (megabytes, threads) = (device.megabytes.get(), self.lifters.get());
        vec![
            knob("read_megabytes", Some(LONG), &MEGABYTES, megabytes),
            knob("read_tokens", Some(most), &tokens, self.chunk.get()),
            knob("expert_threads", None, &THREADS, threads),
            knob("shared_memory_first", None, &[0, 1], shared as usize),
            knob("small_kernels_ahead", None, &[0, 1], ahead as usize),
        ]
    }

    pub fn turn_knob(&self, name: &str, value: usize) -> Res<()> {
        let knob = self.all_knobs().into_iter().find(|knob| knob.name == name);
        if !knob.is_some_and(|knob| knob.values.contains(&value)) {
            return Err(format!("{name} cannot be {value}").into());
        }
        match name {
            "read_megabytes" => self.device.megabytes.set(value),
            "read_tokens" => self.chunk.set(value),
            "shared_memory_first" => self.device.prefers_shared.set(value > 0),
            "small_kernels_ahead" => self.device.has_ahead.set(value > 0),
            _ => self.lifters.set(value),
        }
        Ok(())
    }
}
