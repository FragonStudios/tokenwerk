use crate::bench::Text;
use crate::models::{Model, beat_all, start_all};
use crate::rounds::Copying;
use crate::setting::{Setting, Usual};
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

pub const AHEAD: usize = 4;

pub fn run(
    m: &mut dyn Model,
    texts: &[Text],
    agents: &[usize],
    settings: &str,
    max_new: usize,
    usual: &dyn Fn(usize) -> Usual,
) -> Res<()> {
    let (mut compared, mut different) = (0, 0);
    let mut alone: Vec<Vec<u32>> = Vec::new();
    let set = |m: &mut dyn Model, setting: &str, agents: usize| -> Res<Copying> {
        let (setting, usual) = (Setting::read(setting)?, usual(agents));
        setting.turn(m, &usual)?;
        let rule = setting.over(&usual)?;
        m.tune_crowd(rule.guessing, setting.reading)?;
        Ok(rule.copying)
    };
    set(m, settings.split(',').next().unwrap_or(settings), 1)?;
    for text in texts {
        let mut writers = start_all(m, std::slice::from_ref(&text.ids))?;
        let mut ids = vec![writers[0].last()];
        while ids.len() < max_new {
            ids.extend(beat_all(m, &mut writers, &Copying::OFF)?.swap_remove(0));
        }
        ids.truncate(max_new);
        alone.push(ids);
    }
    if let Some(p) = &m.device().profile {
        p.print("alone");
    }
    for setting in settings.split(',') {
        for &count in agents {
            let prompts: Vec<Vec<u32>> = (0..count)
                .map(|a| texts[a % texts.len()].ids.clone())
                .collect();
            let read: usize = prompts.iter().map(Vec::len).sum();
            let copying = set(m, setting, count)?;
            let t = Instant::now();
            let mut writers = start_all(m, &prompts)?;
            let mut out: Vec<Vec<u32>> = writers.iter().map(|w| vec![w.last()]).collect();
            let reading = t.elapsed().as_secs_f64();
            if let Some(p) = &m.device().profile {
                p.print("prompts");
            }
            let (t, mut beats, mut rows) = (Instant::now(), 0.0, 0);
            while out.iter().any(|o| o.len() < max_new) {
                for (all, new) in out.iter_mut().zip(beat_all(m, &mut writers, &copying)?) {
                    all.extend(new);
                }
                beats += 1.0;
                rows += m.last_beat().rows;
            }
            let writing = t.elapsed().as_secs_f64();
            let written: usize = out.iter().map(|o| o.len() - 1).sum();
            let capped = count * (max_new - 1);
            println!(
                "{setting:<10} {count:>3} agents  together {:>6.1} tok/s  each {:>5.1} tok/s  {:>6.2} ms per beat  {:.2} tokens and {:.2} rows per agent and beat | only the first {max_new}: {:>6.1} tok/s | read {:.0} tok/s",
                written as f64 / writing,
                written as f64 / writing / count as f64,
                writing * 1e3 / beats,
                written as f64 / beats / count as f64,
                rows as f64 / beats / count as f64,
                capped as f64 / writing,
                read as f64 / reading,
            );
            if let Some(p) = &m.device().profile {
                p.print(setting);
            }
            for (agent, ids) in out.iter().enumerate() {
                let text = agent % texts.len();
                compared += 1;
                if let Some(at) = ids.iter().zip(&alone[text]).position(|(a, b)| a != b) {
                    different += 1;
                    println!(
                        "  {setting}, {count} agents: agent {agent}, text {text} differs at {at}"
                    );
                }
                if agent >= texts.len() {
                    continue;
                }
                let ids: Vec<String> = ids[..max_new].iter().map(u32::to_string).collect();
                println!("ids {count} {text} {}", ids.join(","));
            }
        }
    }
    println!("{different} of {compared} texts differ from the same text alone");
    Ok(())
}
