use super::crowd::{Crowd, home, rows_of};
use super::delta::Delta;
use super::drafter::{DRAFTS, Drafter};
use super::experts::{ExpertBuffers, Experts, Feed, LIFTERS, UpCodes};
use super::rows::{CODES, FINE, Rows, Space, WHOLE};
use super::sparse::{SearchBuffers, Sparse};
use super::{Block, Config, FINDER_ROWS, Gpu, Mistral5, Mixer, Port, RATES, STREAMS};
use crate::clusters::Clusters;
use crate::columns::{Columns, Rowwise};
use crate::device::{Copies, Device, Res, Weights, grid, ptr};
use crate::kernels::experts::{EXPERT_VALUES, EXPERTS, HALF_VALUES, INNER, LATENT, PACKED_GROUP};
use crate::kernels::sparse::{FINDER, FINDERS, ROW, WIDTH};
use crate::kernels::{
    BLOCK, TILE_ROWS, choose, choose_once, columns, delta, delta_few, expert_up, experts, gather,
    pairs, search, sigmoid, sparse, streams, whole,
};
use crate::matrix::Matrix;
use crate::outline::Outline;
use crate::packed::{Form, narrow_scales};
use crate::recall::Recall;
use crate::source::{PackedExperts, Source};
use crate::thin::Thin;
use cuda_core::DeviceBuffer;
use std::cell::{Cell, RefCell};

type FormOf = fn(usize, usize) -> Form;
type Halves = (UpCodes, Columns);

struct Loader<'a> {
    source: &'a dyn Source,
    device: &'a Device,
    gpu: &'a Gpu,
    config: &'a Config,
    context: usize,
    agents: usize,
}

impl Loader<'_> {
    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Res<Matrix> {
        let matrix = self.source.matrix(name, rows, cols)?;
        Ok(matrix.fill_rows(TILE_ROWS as usize))
    }

    fn upload(&self, matrix: &Matrix, form: Option<Form>) -> Res<Weights> {
        let sheet = self.agents > 1;
        let copies = Copies {
            form,
            doubled: true,
            sheet,
        };
        self.device.upload_with(matrix, copies)
    }

    fn weights(&self, name: &str, rows: usize, cols: usize) -> Res<Weights> {
        self.upload(&self.matrix(name, rows, cols)?, None)
    }

    fn packed(&self, name: &str, rows: usize, cols: usize) -> Res<Weights> {
        self.in_tiles(name, (rows, cols), Form::tiles)
    }

    fn small(&self, name: &str, rows: usize, cols: usize) -> Res<Weights> {
        self.in_tiles(name, (rows, cols), Form::small)
    }

    fn in_tiles(&self, name: &str, size: (usize, usize), form: FormOf) -> Res<Weights> {
        let m = self.matrix(name, size.0, size.1)?;
        self.upload(&m, Some(form(m.rows, m.cols)))
    }

    fn turned(&self, weights: Weights) -> Res<(Weights, Option<Columns>)> {
        let columns = Columns::of(self.device, &self.gpu.columns, &weights)?;
        Ok((weights, columns))
    }

    fn vector(&self, name: &str, len: usize) -> Res<DeviceBuffer<f32>> {
        self.device.vector(&self.source.vector(name, len)?)
    }

    fn mapped(&self, name: &str, len: usize, f: impl Fn(f32) -> f32) -> Res<DeviceBuffer<f32>> {
        let values: Vec<f32> = self.source.vector(name, len)?.into_iter().map(f).collect();
        self.device.vector(&values)
    }

    fn port(&self, name: &str) -> Res<Port> {
        let keep = |v: f32| 1.0 - self.config.max_forget * sigmoid(-v);
        Ok(Port {
            read: self.mapped(&format!("{name}_read"), STREAMS, sigmoid)?,
            norm: self.vector(&format!("{name}_norm"), self.config.hidden)?,
            keep: self.mapped(&format!("{name}_retain"), STREAMS, keep)?,
            take: self.mapped(&format!("{name}_write"), STREAMS, |v| 2.0 * sigmoid(v))?,
        })
    }

    fn delta(&self, at: &str) -> Res<Delta> {
        let (hidden, heads) = (self.config.hidden, self.config.delta_heads);
        let (values, channels) = (heads * delta::VALUE, self.config.channels());
        let name = |part: &str| format!("{at}.gdp_{part}");
        let notes = match self.agents {
            1 => 1,
            agents => agents * delta::LOG * heads * delta::NOTE,
        };
        Ok(Delta {
            input: self.packed(&name("in"), channels + values, hidden)?,
            rates: self.small(&name("ab"), heads * (1 + delta::ROUNDS), hidden)?,
            convolution: self.vector(&name("conv"), channels * (1 + delta::HISTORY as usize))?,
            speed: self.mapped(&name("a_log"), heads, |v| -v.exp())?,
            bias: self.vector(&name("dt_bias"), heads)?,
            norm: self.vector(&name("norm"), values)?,
            output: self.small(&name("out"), hidden, values)?,
            history: self
                .device
                .zeroed(self.agents * channels * delta::RING as usize)?,
            state: self
                .device
                .zeroed(home(self.agents) * values * delta::KEY)?,
            log: self.device.zeroed(notes)?,
            copies: None,
        })
    }

    fn sparse(&self, at: &str) -> Res<Sparse> {
        let (hidden, queries) = (self.config.hidden, self.config.heads * WIDTH);
        let name = |part: &str| format!("{at}.{part}");
        let norm = |part: &str, len: usize| -> Res<_> {
            Ok([
                self.vector(&name(part), len)?,
                self.vector(&name(&format!("{part}_b")), len)?,
            ])
        };
        Ok(Sparse {
            qkv: self.packed(&name("attn_qkv"), queries + ROW, hidden)?,
            output: self.packed(&name("attn_out"), hidden, queries)?,
            find_query: self.small(&name("idx_q"), FINDERS * FINDER, hidden)?,
            find_key: self.small(&name("idx_kw"), FINDER_ROWS, hidden)?,
            query_norm: norm("idx_q_norm", hidden)?,
            key_norm: norm("idx_k_norm", FINDER)?,
            cache: self.device.zeroed(self.agents * self.context * ROW)?,
            index: self.device.zeroed(self.agents * self.context * FINDER)?,
            cache_scales: self
                .device
                .zeroed(self.agents * self.context * ROW / FINDER)?,
            index_scales: self.device.zeroed(self.agents * self.context)?,
        })
    }

    fn dense_feed(&self, at: &str) -> Res<Feed> {
        let (hidden, ffn) = (self.config.hidden, self.config.ffn);
        let down = self.matrix(&format!("{at}.ffn_down"), hidden, ffn)?;
        let down = down.split_columns(INNER).into_iter();
        Ok(Feed {
            up: self.packed(&format!("{at}.ffn_up"), ffn, hidden)?,
            down: down
                .map(|part| self.turned(self.upload(&part, None)?))
                .collect::<Res<_>>()?,
            experts: None,
        })
    }

    fn routed_feed(&self, at: &str, all: Halves) -> Res<Feed> {
        let hidden = self.config.hidden;
        let down = self.weights(&format!("{at}.shexp_down"), hidden, INNER)?;
        Ok(Feed {
            up: self.packed(&format!("{at}.shexp_up"), INNER, hidden)?,
            down: vec![self.turned(down)?],
            experts: Some(self.experts(at, all)?),
        })
    }

    fn experts(&self, at: &str, (up, down): Halves) -> Res<Experts> {
        let hidden = self.config.hidden;
        let name = |part: &str| format!("{at}.moe_{part}");
        Ok(Experts {
            router: self.small(&name("router"), EXPERTS, hidden)?,
            bias: self.vector(&name("router_bias"), EXPERTS)?,
            enter: self.small(&name("lat_down"), LATENT, hidden)?,
            latent_norm: self.vector(&name("lat_norm"), LATENT)?,
            leave: self.small(&name("lat_up"), hidden, LATENT)?,
            up,
            down,
        })
    }

    fn drafter(&self, all: Halves, space: Space, output: &Weights) -> Res<Drafter> {
        let (hidden, device) = (self.config.hidden, self.device);
        let norm = |part: &str| self.vector(&format!("mtp.{part}"), hidden);
        let enter = self.matrix("mtp.eh_proj", hidden, 2 * hidden)?;
        let [token, state] = &enter.split_columns(hidden)[..] else {
            return Err("mtp.eh_proj has other parts".into());
        };
        let pairs = Form::tiles(hidden, hidden);
        Ok(Drafter {
            drafts: DRAFTS,
            words: Clusters::of(device, output)?,
            token_norm: norm("enorm")?,
            state_norm: norm("hnorm")?,
            enter: [
                self.upload(token, Some(pairs))?,
                self.upload(state, Some(pairs))?,
            ],
            mixer_norm: norm("attn_norm")?,
            mixer: self.sparse("mtp")?,
            expert_norm: norm("moe_norm")?,
            feed_norm: norm("ffn_norm")?,
            feed: self.routed_feed("mtp", all)?,
            norm: norm("norm")?,
            one: device.vector(&[1.0])?,
            ids: device.zeroed(space.tokens)?,
            entered: Rows::new(device, space, hidden)?.needs(CODES | WHOLE),
            guessed: Rows::new(device, Space::of(1), hidden)?,
            base: device.zeroed(space.tokens * hidden)?,
            drafted: Rows::new(device, space, hidden)?,
            tokens: Vec::new(),
            entered_from: 0,
            done: 0,
            last: 0,
            next: 0,
            ready: None,
        })
    }
}

struct Unpacker {
    file: PackedExperts,
    host: Vec<u8>,
    packed: DeviceBuffer<u8>,
    done: usize,
}

impl Unpacker {
    fn next(&mut self, device: &Device, gpu: &Gpu) -> Res<Halves> {
        const HALF: usize = HALF_VALUES / 32;
        let s = &device.stream;
        self.file.read(self.done, &mut self.host)?;
        self.done += 1;
        self.packed.copy_from_host(s, &self.host)?;
        let up = UpCodes {
            codes: device.zeroed(EXPERTS * HALF * 2)?,
            narrow: DeviceBuffer::from_host(s, &narrow_scales(&self.host)?)?,
        };
        device.count_weights(8 * (up.codes.len() + up.narrow.len()));
        let packed: *const u8 = ptr(&self.packed);
        let blocks = grid(EXPERTS * HALF / BLOCK as usize, BLOCK);
        unsafe {
            gpu.experts.unpack_up(s, blocks, packed, ptr(&up.codes))?;
        }
        let second = unsafe { packed.add(HALF * PACKED_GROUP) };
        let from = Rowwise {
            is_packed: true,
            rows: LATENT,
            cols: INNER,
            parts: EXPERTS,
            apart: EXPERT_VALUES,
            codes: second,
            scales: second,
        };
        Ok((up, Columns::turned(device, &gpu.columns, from)?))
    }
}

impl Mistral5 {
    pub fn load(
        config: Config,
        source: &dyn Source,
        context: usize,
        layers: Option<usize>,
        agents: usize,
    ) -> Res<Self> {
        let device = Device::open(config.eps, config.vocab)?;
        let gpu = Gpu {
            streams: streams::gpu::load(&device.context)?,
            delta: delta::gpu::load(&device.context)?,
            delta_few: delta_few::gpu::load(&device.context)?,
            choose: choose::gpu::load(&device.context)?,
            choose_once: choose_once::gpu::load(&device.context)?,
            expert_up: expert_up::gpu::load(&device.context)?,
            sparse: sparse::gpu::load(&device.context)?,
            experts: experts::gpu::load(&device.context)?,
            search: search::gpu::load(&device.context)?,
            gather: gather::gpu::load(&device.context)?,
            pairs: pairs::gpu::load(&device.context)?,
            columns: columns::gpu::load(&device.context)?,
            whole: whole::gpu::load(&device.context)?,
        };
        let layer_bytes = EXPERTS * EXPERT_VALUES / 32 * PACKED_GROUP;
        let mut experts = Unpacker {
            file: source.experts(layer_bytes)?,
            host: vec![0; layer_bytes],
            packed: device.zeroed(layer_bytes)?,
            done: 0,
        };
        let load = Loader {
            source,
            device: &device,
            gpu: &gpu,
            config: &config,
            context,
            agents,
        };
        let hidden = config.hidden;
        let steps = config.pattern.as_bytes();
        let steps = &steps[..layers.unwrap_or(steps.len()).min(steps.len())];
        let mut blocks = Vec::new();
        for (i, step) in steps.iter().enumerate() {
            let at = format!("blk.{i}");
            let mixer = match step {
                b'M' => Some(Mixer::Delta(load.delta(&at)?)),
                b'*' => Some(Mixer::Sparse(load.sparse(&at)?)),
                b'-' => None,
                b'E' if i > 0 && matches!(steps[i - 1], b'M' | b'*') => continue,
                _ => return Err(format!("layer pattern: step {i}").into()),
            };
            let is_routed = mixer.is_some() && steps.get(i + 1) == Some(&b'E');
            let routed = match is_routed {
                true => Some((
                    load.mapped(&format!("{at}.moe_read"), STREAMS, sigmoid)?,
                    load.vector(&format!("{at}.moe_norm"), hidden)?,
                )),
                false => None,
            };
            let feed = match (&mixer, is_routed) {
                (None, _) => Some(load.dense_feed(&at)?),
                (_, true) => Some(load.routed_feed(&at, experts.next(&device, &gpu)?)?),
                _ => None,
            };
            let with_port = |part: &str| load.port(&format!("{at}.{part}"));
            blocks.push(Block {
                mixer: match mixer {
                    Some(mixer) => Some((with_port("attn")?, mixer)),
                    None => None,
                },
                routed,
                feed: match feed {
                    Some(feed) => Some((with_port("ffn")?, feed)),
                    None => None,
                },
            });
        }
        let space = Space::of(context);
        let chunk = space.tokens;
        let (channels, used) = (config.channels(), config.used_experts);
        let words = load.matrix("output", config.vocab, hidden)?;
        let (output, outline) = (
            load.upload(&words, Some(Form::of(words.rows, 1)))?,
            Outline::of(&device, &words)?,
        );
        drop(words);
        let last = experts.next(&device, &gpu)?;
        device.stream.synchronize()?;
        drop(experts);
        let drafter = load.drafter(last, space, &output)?;
        let thin = match agents {
            1 => None,
            _ => Some(Thin::of(&device, &output, agents)?),
        };
        let few = rows_of(agents);
        let reach = (context > config.chosen).then_some((few, context, config.chosen));
        Ok(Self {
            vision: None,
            embed: device.upload(&load.matrix("token_embd", config.vocab, hidden)?)?,
            output,
            outline,
            readout: load.mapped("readout", STREAMS, sigmoid)?,
            start: Port {
                read: device.vector(&[1.0; STREAMS])?,
                norm: device.vector(&[1.0])?,
                keep: device.vector(&[0.0; STREAMS])?,
                take: device.vector(&[1.0; STREAMS])?,
            },
            norm: load.vector("output_norm", hidden)?,
            blocks,
            ids: RefCell::new(device.zeroed(chunk)?),
            streams: device.zeroed(STREAMS * space.floats() * hidden)?,
            x: Rows::new(&device, space, hidden)?.needs(CODES | WHOLE),
            routed: Rows::new(&device, space, hidden)?.needs(CODES | WHOLE),
            joined: Rows::new(&device, space, config.heads * WIDTH)?,
            update: device.zeroed(chunk * hidden)?,
            wide: device.zeroed(space.floats() * (channels + config.delta_heads * delta::VALUE))?,
            mixed: device.zeroed(few * channels)?,
            rates: device.zeroed(chunk * RATES)?,
            opened: device.zeroed(space.codes() * config.ffn)?,
            experts: ExpertBuffers::new(&device, space, used, hidden)?,
            search: SearchBuffers::new(&device, space, hidden, reach)?,
            recall: Recall::new(&device, few, config.heads, config.chosen)?,
            trace: RefCell::new(None),
            slot: Cell::new(0),
            digits: Cell::new(1),
            fine: Cell::new(FINE),
            chunk: Cell::new(chunk),
            lifters: Cell::new(LIFTERS),
            lean_updates: Cell::new(false),
            goes_on: Cell::new(false),
            wanted: Cell::new(None),
            drafter: RefCell::new(drafter),
            crowd: Crowd::new(&device, agents, hidden, thin)?,
            context,
            space,
            gpu,
            config,
            device,
        })
    }
}
