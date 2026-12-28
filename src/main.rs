#![feature(f16)]

mod bench;
mod clusters;
mod columns;
mod device;
mod format;
mod kept;
mod kernels;
mod limits;
mod many;
mod matrix;
mod models;
mod numbers;
mod outline;
mod packed;
mod picture;
mod profile;
mod recall;
mod repeats;
mod rounds;
mod server;
mod serving;
mod setting;
mod sharing;
mod source;
mod space;
mod sums;
mod thin;
mod threads;
mod tune;

use std::path::PathBuf;
use std::time::Instant;

const LONG: usize = 512;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|a| a == "--limits") {
        return limits::print();
    }
    if args.next_if(|a| a == "--mxfp4").is_some() {
        let (Some(input), Some(out), None) = (args.next(), args.next(), args.next()) else {
            return Err("usage: tokenwerk --mxfp4 MODEL NEW_DIRECTORY".into());
        };
        return source::mxfp4::export(input.as_ref(), out.as_ref());
    }
    if std::env::args().any(|a| a == "--serve") {
        return serving::main(std::env::args().skip(1));
    }
    if args.next_if(|a| a == "--image-rows").is_some() {
        return models::mistral5::vision::write_rows(args);
    }
    let mut is_tuning = args.next_if(|a| a == "--tune").is_some();
    let mut is_untuned = false;
    let path = PathBuf::from(
        args.next()
            .ok_or("usage: tokenwerk [--tune] MODEL [--context N] [--spare GIGABYTES] [--untuned] [--max-new N] [--profile] [--weights int8|fp8] [--trace FILE] [--drafts N] [--steps N] [--bench FILE [--rounds] [--lengths 128,1024 | --agents 1,2,4 [--crowd 3:0.5]]] [--ids 1,2,3 | PROMPT]")?,
    );
    let (mut max_new, mut ids, mut prompt) =
        (64usize, None, String::from("The capital of Austria is"));
    let mut profiled = false;
    let mut target = None;
    let mut trace = None;
    let mut drafts = None;
    let mut steps = None;
    let mut bench = None;
    let mut by_rounds = false;
    let mut lengths = Vec::new();
    let mut agents: Vec<usize> = Vec::new();
    let mut crowd = String::from("usual");
    let (mut served, mut spare) = (space::CONTEXT, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--max-new" => max_new = args.next().ok_or("--max-new N")?.parse()?,
            "--ids" => {
                let list = args.next().ok_or("--ids 1,2,3")?;
                ids = Some(
                    list.split(',')
                        .map(|v| v.trim().parse())
                        .collect::<Result<Vec<u32>, _>>()?,
                );
            }
            "--weights" => {
                target = Some(match args.next().as_deref() {
                    Some("int8") => matrix::Storage::Int8,
                    Some("fp8") => matrix::Storage::MxFp8,
                    _ => return Err("--weights int8|fp8".into()),
                });
            }
            "--trace" => trace = Some(args.next().ok_or("--trace FILE")?),
            "--drafts" => drafts = Some(args.next().ok_or("--drafts N")?.parse()?),
            "--steps" => steps = Some(args.next().ok_or("--steps N")?.parse()?),
            "--profile" => profiled = true,
            "--tune" => is_tuning = true,
            "--untuned" => is_untuned = true,
            "--rounds" => by_rounds = true,
            "--bench" => bench = Some(args.next().ok_or("--bench FILE")?),
            "--lengths" => {
                let list = args.next().ok_or("--lengths 128,1024")?;
                lengths = list
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()?;
            }
            "--agents" => {
                let list = args.next().ok_or("--agents 1,2,4")?;
                agents = list.split(',').map(str::parse).collect::<Result<_, _>>()?;
            }
            "--context" => served = args.next().ok_or("--context N")?.parse()?,
            "--spare" => {
                let gigabytes = args.next().ok_or("--spare GIGABYTES")?;
                spare = Some(space::parse_spare(&gigabytes)?);
            }
            "--crowd" => crowd = args.next().ok_or("--crowd GUESSES:CONFIDENCE[,...]")?,
            _ => prompt = a,
        }
    }
    let source = source::open(&path)?;
    let recipe = source.recipe()?;
    let (first, last) = (recipe.first_token(), recipe.last_token());
    let extra = recipe.extra_stops();
    let stopped = |token: u32| token == last || extra.contains(&token);
    let tok = source.tokenizer()?;
    let ids = match ids {
        Some(v) => v,
        None => source::encode(&tok, first, &prompt)?,
    };
    if ids.is_empty() {
        return Err("an empty prompt".into());
    }
    let is_measuring = bench.is_some() || trace.is_some() || steps.is_some() || profiled;
    let texts = match bench {
        Some(path) => bench::texts(path.as_ref(), &lengths, &tok, first)?,
        None => Vec::new(),
    };
    let mut numbers = numbers::Numbers::of(source.as_ref(), target)?;
    if is_untuned && !is_tuning {
        numbers.place = None;
    }
    let stored = match is_tuning {
        true => tune::Stored::None,
        false => numbers.stored(),
    };
    if !is_tuning {
        eprintln!("{}", stored.told());
    }
    let place = numbers.place;
    if is_tuning && place.is_none() {
        return Err("no folder for the numbers: set TW_TUNED, XDG_CACHE_HOME or HOME".into());
    }
    let space = match is_tuning && agents.is_empty() {
        true => {
            let context = served.max(tune::CONTEXT).next_multiple_of(256);
            let file = source::size_of(&path)? + source.expansion(false);
            let space = space::Space::of(&recipe, file, context, kept::COPIES, spare)?;
            eprintln!("with {context} tokens each: {}", space.told());
            Some(space)
        }
        false => None,
    };
    let is_first = !is_measuring
        && recipe.most_context() > tune::ROOM
        && matches!(stored, tune::Stored::Missing(_) | tune::Stored::Begun(_));
    let longest = texts.iter().map(|t| t.ids.len()).max().unwrap_or(ids.len());
    let t = Instant::now();
    let most = match &space {
        Some(space) => space.most()?,
        None => agents.iter().copied().max().unwrap_or(1),
    };
    let ahead = if agents.is_empty() {
        max_new
    } else {
        many::AHEAD
            .checked_mul(max_new)
            .ok_or("context length overflow")?
    };
    let least = match (is_tuning || is_first, agents.is_empty()) {
        (false, _) => 0,
        (_, true) => tune::CONTEXT,
        _ => tune::CONTEXT_TOGETHER,
    };
    let context = recipe.context_for(longest, ahead, least)?;
    let mut m = recipe.load(source.as_ref(), target, context, steps, most)?;
    if trace.is_some() {
        *m.trace()? = Some(Vec::new());
    }
    eprintln!(
        "loaded {:.2} GB in {:.1} s",
        m.device().weight_bytes.get() as f64 / 1e9,
        t.elapsed().as_secs_f64()
    );

    let encode = |text: &str| source::encode(&tok, first, text);
    let job = place.map(|path| tune::Job {
        path,
        origin: numbers.origin,
        encode: &encode,
        end: last,
        context,
        at_once: space.as_ref().map(|space| tune::AtOnce {
            most,
            memory: Box::new(|count| space.taken(count)),
        }),
    });
    if let Some(job) = job.as_ref().filter(|_| is_tuning) {
        match agents.is_empty() {
            true => tune::run(m.as_mut(), job)?,
            false => tune::run_together(m.as_mut(), job, &agents)?,
        };
        return Ok(());
    }
    let tuned = stored.tuned();
    let usual = tune::apply(m.as_mut(), tuned)?;
    m.device().profile = profiled.then(profile::Profile::default);
    if !agents.is_empty() {
        let each: Vec<_> = (0..=most)
            .map(|count| tune::together(m.as_ref(), &usual, tuned, count))
            .collect();
        let of = |count: usize| each[count].clone();
        return many::run(m.as_mut(), &texts, &agents, &crowd, max_new, &of);
    }
    if by_rounds {
        return bench::rounds(m.as_mut(), &texts, max_new);
    }
    if !texts.is_empty() {
        let settings = std::env::var("TW_SWEEP").unwrap_or("usual".into());
        let each = !lengths.is_empty() || longest > LONG;
        return bench::run(m.as_mut(), &texts, &settings, max_new, each, &usual);
    }
    let mut rule = usual.now;
    match drafts {
        Some(0) => rule = rounds::Writing::PLAIN,
        Some(most) => rule.guessing.most = most,
        None => (),
    }
    let reading = match trace {
        Some(_) => setting::Reading::Exact,
        None => setting::Reading::Usual,
    };
    m.tune(rule.guessing.most, reading)?;
    let t = Instant::now();
    let mut next = rounds::read(m.as_mut(), &ids)?;
    let read = t.elapsed().as_secs_f64();
    if let Some(p) = &m.device().profile {
        p.print("prompt");
    }
    if let Some(file) = trace {
        let values = m.trace()?.take().unwrap_or_default();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(file, bytes)?;
    }
    let mut writer = rounds::Writer::new(&ids, next, rule);
    let mut out = vec![next];
    let mut rounds = 0;
    let t = Instant::now();
    while !stopped(next) && out.len() < max_new {
        for token in writer.round(m.as_mut())? {
            next = token;
            out.push(token);
            if stopped(token) || out.len() == max_new {
                break;
            }
        }
        rounds += 1;
    }
    let took = t.elapsed().as_secs_f64();
    if let Some(p) = &m.device().profile {
        p.print("output");
    }
    println!(
        "ids {}",
        out.iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    println!(
        "text {}",
        tok.decode(&out, false)
            .map_err(|e| e.to_string())?
            .replace('\n', "\\n")
    );
    println!(
        "prompt {} tokens {:.1} tok/s, output {} tokens {:.1} tok/s in {rounds} rounds",
        ids.len(),
        ids.len() as f64 / read,
        out.len(),
        out.len().saturating_sub(1) as f64 / took
    );
    if let Some(job) = job.filter(|_| is_first) {
        eprintln!(
            "measuring the numbers of this model for the next start, which goes on if you stop it; --untuned leaves it out"
        );
        if let Err(e) = tune::run(m.as_mut(), &job) {
            eprintln!("not tuned, the shipped numbers stay: {e}");
        }
    }
    Ok(())
}
