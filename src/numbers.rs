use crate::device::{Res, gpu_and_driver};
use crate::matrix::Storage;
use crate::source::Source;
use crate::sums;
use crate::tune::{self, Origin, Stored};
use std::path::{Path, PathBuf};

pub struct Numbers {
    pub origin: Origin,
    pub place: Option<PathBuf>,
}

fn engine(program: &[u8]) -> String {
    let sum = sums::add(sums::START, program);
    format!("{} {sum:016x}", env!("CARGO_PKG_VERSION"))
}

impl Numbers {
    pub fn of(model: &Path, source: &dyn Source, target: Option<Storage>) -> Res<Self> {
        let (gpu, driver) = gpu_and_driver()?;
        let weights = target.map_or(String::new(), |target| format!("{target:?}"));
        let name = tune::name_of(model, &weights, &gpu);
        Ok(Self {
            place: tune::folder().map(|folder| folder.join(format!("{name}.tuned"))),
            origin: Origin {
                gpu,
                driver,
                engine: engine(&std::fs::read(std::env::current_exe()?)?),
                model: format!("{:016x}", source.file().check_sum()),
            },
        })
    }

    pub fn stored(&self) -> Stored {
        let place = self.place.as_ref();
        place.map_or(Stored::None, |place| tune::stored(place, &self.origin))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_build_that_differs_in_one_byte_is_another_engine() {
        let program = vec![7u8; 10_000_000];
        for at in [0, 5_000, 6_000_000, 9_999_999] {
            let mut other = program.clone();
            other[at] = 8;
            assert_ne!(engine(&other), engine(&program), "{at}");
        }
    }
}
