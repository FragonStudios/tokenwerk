use super::counts::Counts;
use super::line::Line;
use super::work::{Answer, Speaker};
use super::{Engine, Event, Job};
use std::panic::{AssertUnwindSafe, catch_unwind};

const MOST_FAILED: usize = 3;
const BROKEN: &str = "the engine failed at this request";

struct Seat<'a> {
    slot: usize,
    answer: Answer<'a>,
    read: usize,
}

fn sit<'a>(
    speaker: &'a Speaker,
    engine: &mut dyn Engine,
    mut job: Job,
    counts: &Counts,
) -> Option<Seat<'a>> {
    counts.waited.add(job.came.elapsed());
    let (prompt, events) = (std::mem::take(&mut job.prompt), job.events.clone());
    let words = prompt.words.len();
    let images = prompt.images.len();
    let begun = catch_unwind(AssertUnwindSafe(|| {
        let answer = speaker.answer(job);
        let (slot, kept) = engine.begin(prompt)?;
        let read = words - kept;
        Ok((Seat { slot, answer, read }, kept))
    }));
    let (event, seat) = match begun.unwrap_or(Err(BROKEN.into())) {
        Ok((seat, kept)) => {
            counts.reused.add(kept);
            if images > 0 {
                counts.images.add(images);
            }
            (Event::Start(words, kept), Some(seat))
        }
        Err(why) => {
            counts.failed.add(1);
            (Event::Failed(500, why), None)
        }
    };
    let _ = events.send(event);
    seat
}

fn take(answer: &mut Answer, new: &[u32], counts: &Counts) -> bool {
    let goes_on = catch_unwind(AssertUnwindSafe(|| {
        let goes_on = answer.take(new);
        if !goes_on {
            counts.finished(answer.finish());
        }
        goes_on
    }));
    goes_on.unwrap_or_else(|_| {
        counts.failed.add(1);
        answer.fail(BROKEN.into());
        false
    })
}

fn show(seats: &[Seat], engine: &dyn Engine, counts: &Counts) {
    let writing = seats.iter().filter(|seat| seat.answer.words() > 0).count();
    counts.writing.set(writing);
    counts.reading.set(seats.len() - writing);
    counts.kept.set(engine.kept());
}

pub fn work_off(line: &Line, speaker: &Speaker, engine: &mut dyn Engine, counts: &Counts) {
    let (mut seats, mut failed): (Vec<Seat>, usize) = (Vec::new(), 0);
    while failed < MOST_FAILED {
        seats.retain(|seat| {
            let is_left = seat.answer.is_left();
            if is_left {
                counts.left.add(1);
                engine.end(seat.slot);
            }
            !is_left
        });
        let patience = engine.tidy();
        show(&seats, engine, counts);
        while engine.has_room() {
            let Some(job) = line.next(seats.is_empty(), patience) else {
                break;
            };
            match sit(speaker, engine, job, counts) {
                Some(seat) => seats.push(seat),
                None => failed += 1,
            }
            if failed == MOST_FAILED {
                return;
            }
        }
        if seats.is_empty() {
            match line.is_closed() {
                true => return,
                false => continue,
            }
        }
        show(&seats, engine, counts);
        let (mut has_failed, mut has_written) = (false, false);
        for (slot, found) in engine.step() {
            let Some(at) = seats.iter().position(|seat| seat.slot == slot) else {
                engine.end(slot);
                continue;
            };
            let Seat { answer, read, .. } = &mut seats[at];
            let goes_on = match found {
                Ok(new) => {
                    let before = answer.words();
                    let had_words = before > 0;
                    if !had_words && !new.is_empty() {
                        counts.first.add(answer.age());
                        counts.read.add(*read);
                    }
                    let goes_on = take(answer, &new, counts);
                    counts.written.add(answer.words() - before);
                    has_written |= !new.is_empty() && (had_words || !goes_on);
                    goes_on
                }
                Err(why) => {
                    has_failed = true;
                    counts.failed.add(1);
                    answer.fail(why);
                    false
                }
            };
            if !goes_on {
                engine.end(slot);
                seats.remove(at);
            }
        }
        failed = match (has_failed, has_written) {
            (true, _) => failed + 1,
            (false, true) => 0,
            _ => failed,
        };
    }
}
