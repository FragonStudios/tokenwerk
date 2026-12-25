use crate::device::MOST_ROWS;
use crate::models::Model;
use crate::rounds::{Writer, read};
use crate::setting::{Reading, Setting, Usual};
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

pub struct Text {
    name: String,
    pub ids: Vec<u32>,
}

pub fn texts(
    path: &Path,
    lengths: &[usize],
    tok: &Tokenizer,
    first: Option<u32>,
) -> Res<Vec<Text>> {
    let encode = |text: &str| -> Res<Vec<u32>> {
        let found = tok.encode(text, false).map_err(|e| e.to_string())?;
        Ok(first.iter().chain(found.get_ids()).copied().collect())
    };
    let all = std::fs::read_to_string(path)?;
    if lengths.is_empty() {
        let line = |line: &str| -> Res<Text> {
            let name = line.chars().take(24).collect();
            if let Some(list) = line.strip_prefix("ids ") {
                let ids = list.split(',').map(str::parse).collect::<Result<_, _>>()?;
                return Ok(Text { name, ids });
            }
            Ok(Text {
                name,
                ids: encode(&line.replace("\\n", "\n"))?,
            })
        };
        return all.lines().map(line).collect();
    }
    let ids = encode(&all)?;
    let cut = |&n: &usize| {
        let part = ids
            .get(..n)
            .ok_or(format!("the text has only {} tokens", ids.len()))?;
        Ok(Text {
            name: format!("{n} tokens"),
            ids: part.to_vec(),
        })
    };
    lengths.iter().map(cut).collect()
}

fn best_words(m: &mut dyn Model, name: &str) -> Res<()> {
    let device = m.device();
    let logits = device.logits.to_host_vec(&device.stream)?;
    let mut order: Vec<usize> = (0..logits.len() / MOST_ROWS).collect();
    let falling = |&a: &usize, &b: &usize| logits[b].total_cmp(&logits[a]);
    order.select_nth_unstable_by(256, falling);
    order.truncate(256);
    order.sort_by(falling);
    let best = order.iter().map(|&i| format!("{i}={:.5}", logits[i]));
    println!("top {name} {}", best.collect::<Vec<_>>().join(","));
    Ok(())
}

fn read_and_show(m: &mut dyn Model, ids: &[u32], every: usize, name: &str) -> Res<u32> {
    let chunk = m.chunk();
    for (i, part) in ids.chunks(chunk).enumerate() {
        m.forward(part, i * chunk)?;
        let done = i * chunk + part.len();
        for place in (every..=done).step_by(every).filter(|p| *p > i * chunk) {
            m.greedy_after(place - i * chunk)?;
            best_words(m, &format!("{name}@{place}"))?;
        }
    }
    m.greedy_after((ids.len() - 1) % chunk + 1)
}

pub fn run(
    m: &mut dyn Model,
    texts: &[Text],
    settings: &str,
    max_new: usize,
    each: bool,
    usual: &Usual,
) -> Res<()> {
    let mut wanted: Vec<Vec<u32>> = Vec::new();
    let tops = std::env::var("TW_TOP").map_or(0, |v| v.parse().unwrap_or(1));
    for setting in settings.split_whitespace() {
        let mut total = [0.0f64; 5];
        let mut speeds = String::new();
        let mut differ = Vec::new();
        for (n, text) in texts.iter().enumerate() {
            let used = Setting::read(setting)?;
            let rule = used.over(usual)?;
            used.turn(m, usual)?;
            m.tune(rule.guessing.most, used.reading)?;
            let t = Instant::now();
            let name = format!("{setting} {n}");
            let first = match tops {
                0 | 1 => read(m, &text.ids)?,
                every => read_and_show(m, &text.ids, every, &name)?,
            };
            let mut out = vec![first];
            let reading = t.elapsed().as_secs_f64();
            if tops > 0 {
                best_words(m, &name)?;
            }
            let mut writer = Writer::new(&text.ids, out[0], rule);
            let (t, mut rounds) = (Instant::now(), 0.0);
            while out.len() < max_new {
                out.extend(writer.round(m)?);
                rounds += 1.0;
            }
            let (writing, written) = (t.elapsed().as_secs_f64(), (out.len() - 1) as f64);
            let length = text.ids.len() as f64;
            for (sum, v) in total
                .iter_mut()
                .zip([length, reading, written, writing, rounds])
            {
                *sum += v;
            }
            speeds += &format!(" {:.0}", written / writing);
            if each {
                println!(
                    "{setting:<14} {:<24} read {:>7.1} tok/s  {:>7.2} s   write {:>5.1} tok/s  {:.2} per round  {:.1} ms per round",
                    text.name,
                    length / reading,
                    reading,
                    written / writing,
                    written / rounds,
                    writing * 1000.0 / rounds
                );
            }
            out.truncate(max_new);
            if std::env::var("TW_IDS").is_ok() {
                let ids: Vec<String> = out.iter().map(u32::to_string).collect();
                println!("ids {setting} {n} {}", ids.join(","));
            }
            if wanted.len() <= n {
                wanted.push(out);
            } else if let Some(at) = wanted[n].iter().zip(&out).position(|(a, b)| a != b) {
                differ.push((n, at, out[at]));
            }
        }
        let [length, reading, written, writing, rounds] = total;
        println!(
            "{setting:<14} read {:>7.1} tok/s   write {:>5.1} tok/s  {:.2} per round  {:.1} ms per round |{speeds}",
            length / reading,
            written / writing,
            written / rounds,
            writing * 1000.0 / rounds
        );
        if let Some(p) = &m.device().profile {
            p.print(setting);
        }
        for (n, at, other) in differ {
            m.tune(0, Reading::Exact)?;
            let all: Vec<u32> = texts[n]
                .ids
                .iter()
                .chain(&wanted[n][..at])
                .copied()
                .collect();
            read(m, &all)?;
            let device = m.device();
            let logits = device.logits.to_host_vec(&device.stream)?;
            let top = logits[..logits.len() / MOST_ROWS]
                .iter()
                .copied()
                .fold(f32::MIN, f32::max);
            let below = |token: u32| top - logits[token as usize];
            println!(
                "  \"{}\" differs at {at}: {:.4} and {:.4} below the best",
                texts[n].name,
                below(wanted[n][at]),
                below(other)
            );
        }
    }
    m.tune(0, Reading::Usual)
}

pub fn rounds(m: &mut dyn Model, texts: &[Text], max_new: usize) -> Res<()> {
    let (mut compared, mut unequal) = (0, 0);
    for text in texts {
        let (mut words, mut wanted) = (Vec::new(), Vec::new());
        for most in 1..=m.most_guesses(text.ids.len()) + 1 {
            m.tune(0, Reading::Usual)?;
            let first = read(m, &text.ids)?;
            if most == 1 {
                words.push(first);
            }
            let (mut at, mut places, mut others) = (0, 0, 0);
            while at + 1 < max_new {
                let window = &words[at..(at + most).min(max_new - 1)];
                let found = m.check(window, text.ids.len() + at)?;
                for (row, &word) in found.iter().enumerate() {
                    let own = (m.greedy_after(row + 1)?, m.sum_of_scores()?);
                    if most == 1 {
                        words.push(word);
                        wanted.push(own);
                    }
                    let is_equal = own.0 == word && own == wanted[at + row];
                    others += !is_equal as usize;
                    places += 1;
                }
                at += found.len();
            }
            println!(
                "{:<24} rounds of {most}: {others} of {places} places differ",
                text.name
            );
            compared += places;
            unequal += others;
        }
    }
    if compared == 0 || unequal > 0 {
        return Err(format!("{unequal} of {compared} places differ").into());
    }
    Ok(())
}
