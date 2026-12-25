use super::Job;
use super::counts::Counts;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

#[derive(Default)]
struct Waiting {
    jobs: VecDeque<Job>,
    is_closed: bool,
}

pub struct Line {
    waiting: Mutex<Waiting>,
    come: Condvar,
    most: usize,
    counts: Arc<Counts>,
}

fn is_left(job: &Job) -> bool {
    job.gone.load(Ordering::Relaxed)
}

impl Line {
    pub fn new(most: usize, counts: Arc<Counts>) -> Self {
        Self {
            waiting: Mutex::default(),
            come: Condvar::new(),
            most,
            counts,
        }
    }

    fn held(&self) -> MutexGuard<'_, Waiting> {
        self.waiting.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn push(&self, job: Job) -> bool {
        let mut waiting = self.held();
        let before = waiting.jobs.len();
        waiting.jobs.retain(|job| !is_left(job));
        self.counts.left.add(before - waiting.jobs.len());
        let has_room = !waiting.is_closed && waiting.jobs.len() < self.most;
        if has_room {
            waiting.jobs.push_back(job);
            self.come.notify_one();
        }
        has_room
    }

    pub fn waiting(&self) -> usize {
        self.held().jobs.iter().filter(|job| !is_left(job)).count()
    }

    pub fn is_closed(&self) -> bool {
        self.held().is_closed
    }

    pub fn next(&self, is_idle: bool, patience: Option<Duration>) -> Option<Job> {
        let end = patience.map(|patience| Instant::now() + patience);
        let mut waiting = self.held();
        loop {
            while let Some(job) = waiting.jobs.pop_front() {
                if !is_left(&job) {
                    return Some(job);
                }
                self.counts.left.add(1);
            }
            if !is_idle || waiting.is_closed {
                return None;
            }
            let left = end.map(|end| end.saturating_duration_since(Instant::now()));
            waiting = match left {
                Some(left) if left.is_zero() => return None,
                Some(left) => {
                    let woken = self.come.wait_timeout(waiting, left);
                    woken.unwrap_or_else(PoisonError::into_inner).0
                }
                None => {
                    let woken = self.come.wait(waiting);
                    woken.unwrap_or_else(PoisonError::into_inner)
                }
            };
        }
    }

    pub fn close(&self) {
        let mut waiting = self.held();
        waiting.is_closed = true;
        waiting.jobs.clear();
        self.come.notify_all();
    }
}
