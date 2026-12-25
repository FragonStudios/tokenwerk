use std::ops::Range;

pub fn in_parallel<T: Send>(count: usize, work: impl Fn(Range<usize>) -> T + Sync) -> Vec<T> {
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let each = count.div_ceil(workers).max(1);
    std::thread::scope(|scope| {
        let all: Vec<_> = (0..count)
            .step_by(each)
            .map(|first| {
                let work = &work;
                scope.spawn(move || work(first..count.min(first + each)))
            })
            .collect();
        all.into_iter()
            .map(|w| w.join().expect("a worker panicked"))
            .collect()
    })
}
