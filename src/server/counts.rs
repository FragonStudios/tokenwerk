use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

const BOUNDS: [f64; 8] = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0];

#[derive(Default)]
pub struct Number(AtomicU64);

#[derive(Default)]
pub struct Times {
    each: [Number; BOUNDS.len() + 1],
    microseconds: Number,
}

#[derive(Default)]
pub struct Counts {
    pub images: Number,
    pub stopped: Number,
    pub cut: Number,
    pub called: Number,
    pub left: Number,
    pub failed: Number,
    pub refused: Number,
    pub read: Number,
    pub reused: Number,
    pub written: Number,
    pub reading: Number,
    pub writing: Number,
    pub kept: Number,
    pub waited: Times,
    pub first: Times,
}

pub struct Fixed {
    pub slots: usize,
    pub memory: usize,
}

impl Number {
    pub fn add(&self, more: usize) {
        self.0.fetch_add(more as u64, Relaxed);
    }

    pub fn set(&self, now: usize) {
        self.0.store(now as u64, Relaxed);
    }

    fn get(&self) -> u64 {
        self.0.load(Relaxed)
    }
}

impl Times {
    pub fn add(&self, time: Duration) {
        let at = BOUNDS.partition_point(|&bound| bound < time.as_secs_f64());
        self.each[at].add(1);
        self.microseconds.add(time.as_micros() as usize);
    }

    fn write(&self, out: &mut String, name: &str) {
        let mut below = 0;
        let bounds = BOUNDS.iter().map(f64::to_string);
        let bounds = bounds.chain(["+Inf".into()]);
        for (bound, count) in bounds.zip(&self.each) {
            below += count.get();
            let _ = writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {below}");
        }
        let sum = self.microseconds.get() as f64 / 1e6;
        let _ = writeln!(out, "{name}_sum {sum}\n{name}_count {below}");
    }
}

impl Counts {
    pub fn finished(&self, how: &str) {
        let own = match how {
            "length" => &self.cut,
            "tool_calls" => &self.called,
            _ => &self.stopped,
        };
        own.add(1);
    }

    pub fn write(&self, fixed: &Fixed, waiting: usize) -> String {
        let mut out = String::new();
        let mut family = |name: &str, kind: &str, help: &str, values: &[(&str, u64)]| {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
            for (label, value) in values {
                let _ = writeln!(out, "{name}{label} {value}");
            }
        };
        family(
            "tokenwerk_images_total",
            "counter",
            "Images in requests started.",
            &[("", self.images.get())],
        );
        family(
            "tokenwerk_requests_total",
            "counter",
            "Requests that ended, by result.",
            &[
                ("{result=\"stop\"}", self.stopped.get()),
                ("{result=\"length\"}", self.cut.get()),
                ("{result=\"tool_calls\"}", self.called.get()),
                ("{result=\"left\"}", self.left.get()),
                ("{result=\"failed\"}", self.failed.get()),
                ("{result=\"refused\"}", self.refused.get()),
            ],
        );
        family(
            "tokenwerk_requests",
            "gauge",
            "Requests now.",
            &[
                ("{state=\"waiting\"}", waiting as u64),
                ("{state=\"reading\"}", self.reading.get()),
                ("{state=\"writing\"}", self.writing.get()),
            ],
        );
        family(
            "tokenwerk_tokens_total",
            "counter",
            "Tokens of prompts read or reused from a kept context, and tokens written.",
            &[
                ("{kind=\"read\"}", self.read.get()),
                ("{kind=\"reused\"}", self.reused.get()),
                ("{kind=\"written\"}", self.written.get()),
            ],
        );
        family(
            "tokenwerk_slots",
            "gauge",
            "Slots there are, in use, and holding a context for later.",
            &[
                ("{state=\"all\"}", fixed.slots as u64),
                ("{state=\"used\"}", self.reading.get() + self.writing.get()),
                ("{state=\"kept\"}", self.kept.get()),
            ],
        );
        family(
            "tokenwerk_memory_bytes",
            "gauge",
            "Memory for the model and all slots, taken at the start.",
            &[("", fixed.memory as u64)],
        );
        let times = [
            (
                "waiting",
                "From the arrival of a request to its slot.",
                &self.waited,
            ),
            (
                "first_token",
                "From the arrival of a request to its first token.",
                &self.first,
            ),
        ];
        for (name, help, times) in times {
            let name = format!("tokenwerk_{name}_seconds");
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
            times.write(&mut out, &name);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn started_images_are_counted() {
        let counts = Counts::default();
        counts.images.add(2);
        let text = counts.write(
            &Fixed {
                slots: 1,
                memory: 0,
            },
            0,
        );
        assert!(text.contains("tokenwerk_images_total 2\n"));
    }

    #[test]
    fn times_fall_into_buckets_that_add_up() {
        let times = Times::default();
        for milliseconds in [50, 100, 700, 700, 61_000] {
            times.add(Duration::from_millis(milliseconds));
        }
        let mut out = String::new();
        times.write(&mut out, "t");
        let counts = out.lines().map(|line| line.split_once(' ').unwrap().1);
        let counts: Vec<&str> = counts.collect();
        assert_eq!(
            counts,
            ["2", "2", "4", "4", "4", "4", "4", "4", "5", "62.55", "5"]
        );
        assert!(
            out.contains("t_bucket{le=\"0.5\"} 2\n") && out.contains("t_bucket{le=\"+Inf\"} 5\n")
        );
    }
}
