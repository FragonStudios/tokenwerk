use crate::device::{Memory, memory_of};
use crate::models::{Recipe, Room};
use cuda_core::CudaContext;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

pub const CONTEXT: usize = 131_072;
const SHARE: usize = 16;
const LEAST_SHARE: usize = 32;
const BESIDE_THE_GPU: usize = 2_000_000_000;

pub struct Space {
    pub free: usize,
    spare: usize,
    beside: usize,
    rooms: Vec<Room>,
}

fn gigabytes(bytes: usize) -> f64 {
    bytes as f64 / 1e9
}

pub fn parse_spare(text: &str) -> Res<usize> {
    let gigabytes: f64 = text.parse()?;
    match (0.0..1e6).contains(&gigabytes) {
        true => Ok((1e9 * gigabytes) as usize),
        false => Err("--spare GIGABYTES".into()),
    }
}

impl Space {
    pub fn of(
        recipe: &Recipe,
        file: usize,
        context: usize,
        copies: usize,
        spare: Option<usize>,
    ) -> Res<Self> {
        let memory = memory_of(&*CudaContext::new(0)?)?;
        let room = |slots| recipe.room(file, context, slots).with_copies(copies);
        let rooms = (1..=room(1).most).map(room).collect();
        Ok(Self::within(memory, spare, rooms))
    }

    fn within(memory: Memory, spare: Option<usize>, rooms: Vec<Room>) -> Self {
        let Memory { free, all, .. } = memory;
        let (least, beside) = match memory.is_shared {
            true => (all / LEAST_SHARE, BESIDE_THE_GPU),
            false => (0, 0),
        };
        Self {
            free,
            spare: spare.unwrap_or(all / SHARE).max(least),
            beside,
            rooms,
        }
    }

    pub fn with_images(mut self, format: crate::picture::Format) -> Self {
        use crate::{
            models::{hybrid, mistral5},
            picture,
        };
        let (fixed, values) = match format {
            picture::Format::Mistral => {
                let cells = (picture::MAX_SIDE / picture::CELL) as usize;
                let retained =
                    cells * cells * (mistral5::vision::TEXT + 3 * (picture::CELL as usize).pow(2));
                (mistral5::vision::WEIGHT_BYTES + (1 << 30), retained)
            }
            picture::Format::Qwen => {
                let cells = picture::qwen::MAX_CELLS as usize;
                let retained = cells * (hybrid::vision::TEXT + 6 * 32 * 32 + 64);
                (hybrid::vision::EXTRA_BYTES + (512 << 20), retained)
            }
        };
        let decode = picture::MAX_PIXELS as usize * 8;
        self.beside += fixed + picture::ACTIVE_IMAGES * (values * size_of::<f32>() + decode);
        self
    }

    pub fn taken(&self, slots: usize) -> usize {
        let room = &self.rooms[slots - 1];
        self.beside + room.weights + slots * room.slot
    }

    fn fitting(&self) -> usize {
        let fits = |&slots: &usize| self.taken(slots) + self.spare <= self.free;
        (1..=self.rooms.len()).rev().find(fits).unwrap_or(0)
    }

    pub fn told(&self) -> String {
        let fitting = self.fitting();
        let room = &self.rooms[fitting.max(1) - 1];
        format!(
            "{:.1} GB are free, {:.1} GB of them stay free for others (--spare), the model takes about {:.1} GB and every request at once {:.2} GB: room for {fitting}",
            gigabytes(self.free),
            gigabytes(self.spare),
            gigabytes(self.beside + room.weights),
            gigabytes(room.slot)
        )
    }

    pub fn most(&self) -> Result<usize, String> {
        match self.fitting() {
            0 => Err("not even one request fits into the free memory".into()),
            fitting => Ok(fitting),
        }
    }

    pub fn lowered(&self, asked: usize) -> Result<(usize, Option<String>), String> {
        match self.most()? {
            fitting if fitting < asked => {
                let most = self.rooms.len();
                let why = match fitting == most {
                    true => format!("this model writes up to {most} requests at once"),
                    false => format!("{asked} requests at once do not fit"),
                };
                Ok((fitting, Some(format!("{why}, going on with {fitting}"))))
            }
            _ => Ok((asked, None)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn space(free: usize, slot: usize) -> Space {
        let room = |slots| Room {
            weights: if slots > 1 { 60 } else { 50 } * 1_000_000_000,
            slot,
            copy: 0,
            most: 64,
        };
        Space {
            free: free * 1_000_000_000,
            spare: 8_000_000_000,
            beside: 0,
            rooms: (1..=64).map(room).collect(),
        }
    }

    #[test]
    fn image_workspace_is_reserved_once_for_all_slots() {
        let plain = space(80, 1_000_000_000);
        let images = space(80, 1_000_000_000).with_images(crate::picture::Format::Mistral);
        let qwen = space(80, 1_000_000_000).with_images(crate::picture::Format::Qwen);
        assert!((1_900_000_000..2_200_000_000).contains(&(qwen.taken(1) - plain.taken(1))));
        assert!(images.fitting() < plain.fitting());
        assert!(images.taken(1) - plain.taken(1) >= 3_300_000_000 + (1 << 30));
        assert_eq!(
            images.taken(2) - plain.taken(2),
            images.taken(8) - plain.taken(8)
        );
    }

    #[test]
    fn every_whole_number_can_be_the_largest_that_fits() {
        for fitting in 2..64 {
            let own = space(68 + fitting, 1_000_000_000);
            assert_eq!(own.fitting(), fitting);
            assert!(own.taken(fitting) + own.spare <= own.free);
            assert_eq!(own.lowered(fitting).unwrap(), (fitting, None));
            let (count, line) = own.lowered(64).unwrap();
            let line = line.unwrap();
            assert_eq!(count, fitting);
            assert!(
                line.ends_with(&format!("going on with {fitting}")),
                "{line}"
            );
        }
    }

    #[test]
    fn one_request_needs_less_than_two_and_only_none_ends_the_start() {
        assert_eq!(
            [57, 59, 68, 69].map(|free| space(free, 1_000_000_000).fitting()),
            [0, 1, 1, 1]
        );
        assert!(space(57, 1_000_000_000).lowered(16).is_err());
        assert!(space(57, 1_000_000_000).most().is_err());
        assert_eq!(space(60, 1_000_000_000).lowered(16).unwrap().0, 1);
        let (count, line) = space(500, 1_000_000_000).lowered(65).unwrap();
        assert!(count == 64 && line.unwrap().contains("up to 64"));
    }

    #[test]
    fn what_the_program_takes_beside_the_gpu_counts_where_memory_is_shared() {
        const GB: usize = 1_000_000_000;
        let of = |is_shared, spare| {
            let memory = Memory {
                free: 100 * GB,
                all: 128 * GB,
                is_shared,
            };
            Space::within(memory, spare, space(0, GB).rooms)
        };
        assert_eq!(of(true, None).fitting(), 100 - 8 - 2 - 60);
        assert_eq!(of(false, None).fitting(), 100 - 8 - 60);
        assert_eq!(of(true, Some(20 * GB)).fitting(), 100 - 20 - 2 - 60);
        assert!(of(true, Some(1_000 * GB)).most().is_err());
    }

    #[test]
    fn shared_memory_is_never_filled_to_the_end() {
        const GB: usize = 1_000_000_000;
        let of = |is_shared| {
            let memory = Memory {
                free: 100 * GB,
                all: 128 * GB,
                is_shared,
            };
            Space::within(memory, Some(0), space(0, GB).rooms)
        };
        assert_eq!(of(true).fitting(), 100 - 4 - 2 - 60);
        assert!(of(true).told().contains("4.0 GB of them stay free"));
        assert_eq!(of(false).fitting(), 100 - 60);
    }

    #[test]
    fn the_margin_is_read_in_gigabytes() {
        assert_eq!(parse_spare("2.5").unwrap(), 2_500_000_000);
        assert!(parse_spare("-1").is_err() && parse_spare("NaN").is_err());
    }
}
