use std::cell::RefCell;
use std::collections::BTreeMap;

const GB10_BYTES: f64 = 273e9;
const GB10_PRODUCTS: f64 = 62.6e12;

#[derive(Clone, Copy, Default)]
pub struct Work {
    pub bytes: usize,
    pub products: usize,
}

impl Work {
    fn least_seconds(self) -> f64 {
        (self.bytes as f64 / GB10_BYTES).max(self.products as f64 / GB10_PRODUCTS)
    }
}

#[derive(Default)]
struct Entry {
    launches: usize,
    seconds: f64,
    least: f64,
    bytes: f64,
}

#[derive(Default)]
pub struct Profile(
    RefCell<BTreeMap<&'static str, Entry>>,
    RefCell<BTreeMap<&'static str, (usize, usize)>>,
);

impl Profile {
    pub fn add(&self, name: &'static str, seconds: f64, work: Work) {
        let mut entries = self.0.borrow_mut();
        let entry = entries.entry(name).or_default();
        entry.launches += 1;
        entry.seconds += seconds;
        entry.least += work.least_seconds();
        entry.bytes += work.bytes as f64;
    }

    pub fn count_active(&self, name: &'static str, active: usize, units: usize) {
        let mut counts = self.1.borrow_mut();
        let count = counts.entry(name).or_default();
        count.0 += active;
        count.1 += units;
    }

    pub fn print(&self, title: &str) {
        let mut entries = self.0.borrow_mut();
        let total: f64 = entries.values().map(|e| e.seconds).sum();
        let least: f64 = entries.values().map(|e| e.least).sum();
        println!(
            "{title}: {:.1} ms on the GPU, {:.1} ms at the limits of a GB10",
            total * 1e3,
            least * 1e3
        );
        let mut sorted: Vec<_> = entries.iter().collect();
        sorted.sort_by(|a, b| (b.1.seconds - b.1.least).total_cmp(&(a.1.seconds - a.1.least)));
        for (name, e) in sorted {
            println!(
                "  {name:<14} {:>6} launches {:>8.1} us each {:>5.1} % of the time {:>6.1} % of the limit {:>6.1} GB/s {:>8.2} ms lost",
                e.launches,
                e.seconds * 1e6 / e.launches as f64,
                e.seconds * 100.0 / total,
                e.least * 100.0 / e.seconds,
                e.bytes / e.seconds / 1e9,
                (e.seconds - e.least) * 1e3,
            );
        }
        entries.clear();
        for (name, (active, all)) in std::mem::take(&mut *self.1.borrow_mut()) {
            println!(
                "  {name:<14} {:>5.1} % of the units active",
                active as f64 * 100.0 / all as f64
            );
        }
    }
}
