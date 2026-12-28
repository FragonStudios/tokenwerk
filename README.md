# Tokenwerk

An LLM inference engine written in Rust, including its GPU kernels. The kernels are compiled with
[NVIDIA CUDA Rust](https://github.com/NVIDIA/cuda-rust) (`cuda-oxide`), so there is no CUDA C++ in this repository.

**Status: version 0.1, early.** It runs Mistral and Qwen from the command line and serves Mistral 5 Nano
and Qwen3.8 through the OpenAI Chat Completions API. CUDA Rust itself is an early-stage research project.

## What works

- Qwen3 with tied embeddings and 128-wide heads (tested: Qwen3-0.6B)
- Qwen3.8-27B in BF16 or mixed MXFP4 with gated DeltaNet, full attention, optional multi-token prediction,
  parallel decoding, image input and function calls
- Ternary Bonsai 2.5 27B from a PTQ1_0 GGUF, with a Q4_0 draft layer and an optional Q8_0 vision projector
- Mistral 5 Nano from a `.basalt` pack with text and optional vision weights, DeltaProduct layers, sparse attention,
  three residual streams and 512 experts per layer
- Files: `safetensors` checkpoints, GGUF and `.basalt` packs of one file, with the tokenizer from the GGUF or the pack
- Weights include BF16, F16 (untested), INT8 (GGUF Q8_0), MXFP8 and MXFP4 for experts or dense MLPs. `--weights int8|fp8`
  converts the BF16 weights of Qwen3 while loading
- Greedy decoding; Qwen3 with up to 4096 tokens of context
- Prompts in batches on the tensor cores, up to 1024 tokens for Qwen3 and 16,384 for Mistral 5 Nano (4,096 if read
  exactly)
- Copying ahead: when the last words stood in the prompt or the answer before, the words that followed there are checked
  in one pass, up to seven at a time. It needs no drafter. It is on where several tokens are computed as exactly as one:
  Mistral 5 Nano and Qwen3 in BF16. With INT8 and MXFP8 weights Qwen3 reads less exactly than it writes, so copying stays
  off there
- `--tune MODEL`: the engine measures its own numbers (how long rounds are, when to guess and to copy, how much to read at
  once) and stores them in a small file for the next start
- `--profile`: time and throughput of every kernel
- `--trace FILE`: the residual streams of Mistral 5 Nano after every step, for a comparison with a reference
- Tested on an NVIDIA GB10 (arm64, `sm_121`), CUDA 13.0

For Mistral 5 Nano also:

- Guessing ahead: the model's own drafter proposes up to three tokens, the model checks them in one pass. The text is the
  same as without guesses. The next word is looked up in 4,096 clusters of similar words instead of the whole list
- The experts run beside the mixer of the same layer, in a second stream of the GPU. A third one takes the small products
  whose results are needed later in the layer
- 8-bit weights are stored a second time in packed form (Huffman codes for the exponents, no loss) and unpacked inside the
  kernel, because writing is limited by the memory
- Prompts are read with 8-bit floating point on the tensor cores: most inputs are rounded once or twice, with one scale
  per 32 values; the experts' input becomes whole numbers of 8 bits, with one step per token. Asked to read exactly, the
  engine splits every input value into three or four digits instead, so the result stays close to exact arithmetic
- A product with many tokens goes over as many of them at a time as fit into the shared cache, and one warp of every
  block only orders the copies while the others multiply; in the first half of the experts the last warp that is done with a
  copy orders the next one
- The search for the 2,048 most useful earlier positions runs on the tensor cores too: a sample of the keys gives a
  threshold, one pass over all keys collects what lies above it. The result is the same as from sorting everything
- While writing, the search counts its scores into 4,096 bins on the way, so one more pass finds the 2,048 best. Attention
  over them takes two launches spread over the whole chip: one rates the positions and lays their values side by side, the
  other collects them. Rounds of one to eight words give the same bits
- Several requests at once: up to 64 rows a round, so 16 agents with three guesses each or 32 with one. Each agent writes
  its own text. They guess and copy, each from its own text; rows left over go to the words most likely right
- Requests come and go while others write: a prompt is read in parts between the beats, and a request that is alone goes
  the fast way with copies

Image support is experimental. Sampling is still pending.

## Measured

Qwen3-0.6B on a GB10, up to 200 greedy tokens per prompt, compared with llama.cpp b11515 on the same weights. One run
each, 2026-12-22, in tokens per second:

| Prompt | BF16 output | llama.cpp | BF16 prompt | llama.cpp | INT8 output | llama.cpp | INT8 prompt | llama.cpp |
|---|---|---|---|---|---|---|---|---|
| English, 5 tokens | 170 | 172 | 470 | 416 | 261 | 222 | 315 | 661 |
| German, 14 tokens | 170 | 171 | 1,299 | 1,072 | 261 | 240 | 872 | 1,138 |
| Code, 5 tokens | 170 | 172 | 472 | 657 | 261 | 261 | 314 | 1,041 |
| Chat, 22 tokens | 172 | 171 | 2,029 | 341 | 262 | 257 | 1,366 | 3,523 |
| Long, 349 tokens | 165 | 168 | 21,159 | 17,246 | 245 | 237 | 15,930 | 19,934 |
| Longer, 1,959 tokens | 137 | 149 | 22,835 | 24,624 | 189 | 198 | 18,253 | 22,938 |

llama.cpp varies by about 10 % from run to run on the short prompts.

Five of the six BF16 texts and four of the six INT8 texts are equal token for token. The others split where both tokens
are almost equally likely: 35.5 % and 35.1 % (BF16), 22.5 % and 21.3 %, 44.1 % and 45.2 % (INT8). `tests/compare.py`
prints these numbers.

### Mistral 5 Nano

The MXFP4 release as a `.basalt` pack on the same GB10, 2026-12-25, greedy, in tokens per second. One request alone takes
60 GB: the weights take 54 GB, the rest are copies in other forms that make writing and reading faster. The server with 16
slots of 131,072 tokens takes 90 GB.

| Writing, one request alone | One word a round | Up to 3 guesses | Guesses and up to 7 copied words, the usual way |
|---|---|---|---|
| 12 short prompts (prose in several languages, code, tables), 64 tokens each | 53 | 79 | 79 |
| 12 tasks of a coding agent, prompts of 1,057 to 3,565 tokens, 440 tokens each | 52 | 112 | 151 |

Compared on 2026-12-23: if the prompts are read exactly (`/exact`), all 17 texts are equal to stored reference texts, token for token, with and
without guesses. In the usual, rounded way 16 are. The text with 2,147 tokens leaves the stored one at a place
where the scores of the two words are 0.014 apart. Of the 12 tasks of the coding agent 5 get another text in the rounded
way, at places where the two words are 0.03 to 0.57 apart. Guesses and copied words changed none of the 29 texts.

| Length of the prompt | Reading, exact (`3:0.225/exact`) | Reading, rounded (the usual way) | Writing after it |
|---|---|---|---|
| 1,024 | 1,734 | 3,737 | 82 |
| 4,096 | 1,993 | 5,740 | 78 |
| 16,384 | 1,885 | 6,607 | 75 |
| 32,768 | 1,848 | 6,393 | 60 |
| 126,106 (another text, 2026-12-24) | not measured | 5,980 | 78 |

The rounded way is less exact: at 1,200 places in 60 short texts its next-word scores are 0.0037 away from exact reading
(mean KL divergence; the exact way 0.0008), and the best word is the same at 97 % of them (the exact way 98 %). In our tests
both ways find the same facts in long prompts.

Through the server, tuned, with rounded reading, from the first request to the last answer and with the reading of the
prompts. Half of the requests are free texts, half are changes to a file of about 700 tokens, 250 tokens each:

| Requests at once | All together | Time of an answer | First word after |
|---|---|---|---|
| 2 | 112 | 3.2 s | 0.3 s |
| 4 | 138 | 5.8 s | 0.5 s |
| 8 | 182 | 9.1 s | 0.8 s |
| 12 | 218 | 11.7 s | 1.3 s |
| 16 | 237 | 14.2 s | 1.7 s |

With clients that send the next request at once, 16 of them get 265 tokens per second together and 28 of them 319. One
client alone writes free texts at 81 and changes to files at 96.

| Conversation so far | First message, first word after | Next message, context kept |
|---|---|---|
| 3,150 tokens | 0.57 s | 0.10 s |
| 23,700 tokens | 3.9 s | 0.14 s |
| 81,300 tokens | 13.8 s | 0.21 s |

A request beside others often gets a slightly different text than alone, because its prompt is read in other parts and
rounded in other places. Alone it got the same text every time. In a test of four hours with up to 24 clients of three
owners and of none, about 6,600 requests, clients that left and broken requests, none failed, and nobody was ever told the
secret word of another.

With `/exact` prompts still go through three 8-bit digits per value (four up to 64 tokens), which is not quite exact. On
five texts of several thousand tokens the scores of the best 256 words differ from an exact reference by 0.07 to 0.14
(standard deviation).

On a 6-token prompt, all 72 steps of the model matched Basalt's PyTorch reference to a relative error of 5e-6 (v0.1.0,
2026-12-22).

## Structure

| Part | Job | Adding something new |
|---|---|---|
| `source/` | reads a file into named tensors | one reader per file type |
| `format.rs` | how the GPU reads a number format | one `Format` per number format |
| `kernels/` | the GPU kernels, most of them generic over the format | only for new mathematics |
| `device/` | holds the weights in the forms the kernels read and starts the matrix products | one form per kernel |
| `packed.rs`, `clusters.rs`, `thin.rs`, `columns.rs`, `outline.rs` | prepare the weights while loading: packed, grouped, as signs, turned, in 4 bits | only if a copy pays off |
| `recall.rs` | attention of a few rows over the chosen positions of an 8-bit cache | nothing, it knows heads and positions only |
| `rounds.rs`, `repeats.rs` | write round by round: find an earlier repeat, decide between copying and the drafter | nothing, they know only tokens |
| `space.rs` | how many requests fit into the free memory | nothing, the model says what a slot takes |
| `sharing.rs` | takes turns: whose prompt is read next, how much of it, who writes alone or with others | nothing, it knows only slots |
| `setting.rs` | reads the one string that says how to write and how to read | only for a new choice |
| `tune/`, `numbers.rs` | measures rounds, walks through texts, searches the best limits, keeps them in a file and finds the file that fits at a start | nothing, it asks the model what it offers |
| `bench.rs`, `many.rs`, `profile.rs`, `limits.rs` | measure and compare: texts, several agents, every kernel, the chip itself | nothing |
| `models/` | settings, tensor names and the order of the kernels | one recipe per model |

The compiler builds a separate kernel for every format, so a format costs nothing at run time.

## Build

Needs Linux, an NVIDIA driver for CUDA 13, the CUDA Toolkit 13.0 or newer, `clang` with `libclang`, and `rustup`.

```sh
cargo install --git https://github.com/NVIDIA/cuda-rust.git cargo-oxide
cargo oxide build --arch sm_121a
```

`--arch` is the GPU's compute capability. With the `a` the binary runs only on this one kind of chip; the fast way of
reading needs it. The first build also compiles the CUDA Rust compiler backend.

## Run

For Qwen the model is a directory with `config.json`, `tokenizer.json` and either `model.safetensors` or
`model.safetensors.index.json` with its weight shards in the same directory. The loader checks the tensor-to-shard
mapping. The older Qwen3 decoder also reads GGUF with tied embeddings.

[Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
uses a `qwen35` GGUF with Prism Hadamard metadata. Pass the original checkpoint directly.
For image input put `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` next to the model.
The server enables images automatically when the projector is present. Use `--no-images` for text only.

```sh
target/release/tokenwerk --serve 127.0.0.1:8003 --context 8192 --name bonsai Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
```

At load time Tokenwerk expands each 28-byte PTQ1_0 block to 32 bytes of two-bit codes and its
original two-byte scale. The CUDA kernels read these codes directly for embeddings, batched products
and single-token decoding. They apply signed, normalized 1024-point Hadamard transforms on the GPU.
The loader converts the small floating-point delta projections, Q4_0 draft matrices and vision
matrices to BF16. The files on disk stay unchanged. The hybrid decoder can verify one draft token
per step. Other model architectures still need a compatible loader and execution plan.

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) uses the `qwen3_5` architecture. The text decoder reads the
layer order from the configuration, runs grouped gated DeltaNet or gated full attention at each layer and projects
through a separate output matrix. Keep `generation_config.json` with the model to include all its stop tokens.
The CLI accepts raw completion prompts. For chat-style input, render the checkpoint's template before passing the
prompt to the CLI. This decoder supports greedy output and reads native BF16 or mixed MXFP4 Safetensors.
Use the server for images and function calls.

To create a smaller checkpoint once on the CPU, supply a new output directory. Keep the BF16 source for
quality comparisons. Conversion is lossy and needs about 31 GB of free disk space for Qwen3.8-27B.

```sh
target/release/tokenwerk --mxfp4 path/to/Qwen3.8-27B path/to/Qwen3.8-27B-MXFP4
target/release/tokenwerk path/to/Qwen3.8-27B-MXFP4 --max-new 64 "The capital of Austria is"
```

The loader recognizes the format automatically, including when serving. Only the decoder's gate, up and
down projections use MXFP4. Attention, DeltaNet, embeddings, the output head, vision and MTP retain
their original precision. The converted checkpoint has its own tuning profile.
The `tokenwerk=mxfp4-mlp-v1` Safetensors metadata identifies a Tokenwerk-specific layout.
Each U8 tensor has shape `[rows, columns / 32, 17]`. Each block starts with an E8M0 scale followed by
16 bytes of E2M1 pairs, low nibble first. The GPU reads these packed weights during both prompt
processing and generation. Other loaders need explicit support for this layout.

To compare the two checkpoints on a short fixed sequence, set `TW_QWEN_PACK` to the original directory
and `TW_QWEN_MXFP4` to the converted one. The test loads one decoder layer at a time and scores each
position against the full vocabulary. It reports top-1 agreement, mean KL divergence and perplexity.
The layers are read from disk between GPU calls, so timings from this test do not measure generation speed.

```sh
cargo oxide test --arch sm_121a -- --release -- --ignored --nocapture mxfp4_full_decoder_compared_with_bf16
```

With a shared-embedding MTP layer in the checkpoint, Qwen3.8 can propose one more token per step.
The main decoder checks both positions together. It keeps the second recurrent state only if the first
prediction matches the proposal. A checkpoint without MTP tensors uses ordinary greedy decoding.
The tuner can choose different rules for single and concurrent requests. Use `--drafts 0` to disable
proposals for a single CLI completion.

The two text decoders share the matrix projections, SwiGLU, residual additions, rotary tables and reading controls.
The hybrid decoder batches projections for up to 128 prompt tokens while updating recurrent state in order.
During generation the BF16 and MXFP4 matrix-vector kernels share weight loads across groups of two, four or eight
rows and keep the same summation order as a single row. The final group can be partially filled.
A sequence starts at position zero. The server can resume an unchanged prefix at a saved chunk boundary.
The KV cache grows with context length while recurrent state has a fixed size per layer.

```sh
target/release/tokenwerk path/to/Qwen3.8-27B --max-new 64 "The capital of Austria is"
```

Mistral 5 Nano takes a `.basalt` pack. It guesses up to three tokens ahead, `--drafts 0` turns that off:

```sh
target/release/tokenwerk path/to/model.basalt --max-new 200 "Write a haiku about the sea."
```

Start either model with the same server options.

```sh
target/release/tokenwerk --serve 0.0.0.0:8003 --context 131072 --name llm path/to/model.basalt
target/release/tokenwerk --serve 127.0.0.1:8003 --context 8192 --name llm path/to/Qwen3.8-27B
```

Both serve `GET /health`, `GET /metrics`, `GET /v1/models` and `POST /v1/chat/completions`, with and without `stream`.
The response separates thinking into `reasoning_content`. Qwen3.8 can decode up to eight requests at once.
The server limits concurrency according to memory, tuning and `--together`, then queues additional requests.
Slots share weights and batch their projections. Each keeps its own attention cache, DeltaNet state
and image positions. Restoring a prefix also restores the hidden state used for the next proposal.
It accepts an optional initial system message, user messages and assistant history. It uses the checkpoint's default
`xhigh` reasoning effort. Choose `low`, `medium` or `xhigh` with `reasoning_effort`. To skip thinking, send
`"chat_template_kwargs":{"enable_thinking":false}` or `"reasoning_effort":"none"`. Keep the server behind a gateway.

Both models support function calls. Qwen3.8 returns a call once the closing tag arrives, including in streaming mode.
Incomplete calls, unknown functions and arguments that fail the supported schema checks stay in the answer as text.
The checks cover types, required fields, properties, additional properties, array items, constants and enumerations.
Validate arguments in the application before running a tool. Return one `tool` message per call in order.

Mistral 5 Nano writes up to `--together` requests at once (the number
[Tuning](#tuning) found, 16 without one), the others wait in line. Every one of them has a slot of the whole context, 1.0 GB
with 131,072 tokens. A number that does not fit into the free memory is lowered to the largest that does, with one line
about it; only if not even one fits the server ends. `--spare` gigabytes stay free for the rest of the machine, a sixteenth
of all memory unless told otherwise: where the GPU and the programs share one memory, those need it, and there it is never
less than a thirty-second, because a machine that runs out of it stands still. While
others write, a prompt is read in parts of `--part` tokens (2,048): larger ones read faster and let the others wait longer.
The number is rounded up to one at which the model can cut a text without another rounding.
Prompts that end with their next part are read first, as long as the others wait no longer than `--pause` seconds (0.5) for
their next words. This time is only lent: from eight pauses on, reading and writing share the time half and half, as a
longer prompt does from the start. Requests that write together guess and copy like one alone; each copies only from its
own text.
A fault ends only its own request, unless the engine fails in a beat for all.
`temperature`, `top_p` and the like are accepted and ignored: the answer is always the most likely word. `--reading
usual` reads faster and less exactly, `exact` is the default. There is no key, so keep it behind a gateway. After three
failures of the engine in a row the server ends, so let something start it again. The server loads a matching [tuning profile](#tuning) at startup.
On a cold start it measures before accepting requests. Allow several extra minutes for readiness on the first run.
Persist the profile directory across restarts. A missing cache location or a failed measurement leaves the server
on its shipped settings. If the tuning run used the same context capacity and slot count as the server,
the engine clears the trial state and keeps the model loaded.

### Pictures

Mistral 5 Nano packs and Qwen3.8-27B checkpoints with vision weights enable images by default.
Use `--no-images` to skip loading the encoder and reject image inputs. Models without vision weights run in text mode.

In a user message, mix text and image parts in the order they should appear. Use a PNG or JPEG data URL.
The server never fetches a remote URL. Replace the ellipsis with the base64 data.

```json
{"role":"user","content":[
  {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}},
  {"type":"text","text":"What is printed on the sign?"}
]}
```

With images enabled, the server accepts up to 16 MiB per body. The 4 MiB limit still applies to the
body excluding image URLs. Active and queued requests share a 64 MiB body budget. Requests that exceed
the body size limit return HTTP 413. A full body or image budget returns HTTP 503 so clients can retry.

Each picture may have up to 16,777,216 pixels. Up to four pictures may appear in a request,
including the history, with eight in progress across the server. `tokenwerk_images_total` in `/metrics`
counts images in started requests. Changing image bytes stops prefix reuse at that image.

For Qwen3.8-27B the server uses the [checkpoint's patch and normalization settings](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/preprocessor_config.json).
To bound the GPU workspace it limits the resized image to 1,024 cells of 32 × 32 pixels.
It rejects aspect ratios above 200 to 1. Each cell contributes one vector of 5,120 values.
The image adds two boundary tokens. The decoder uses separate row and column positions inside the grid
and resumes text positions after its longer side. Video input is unavailable.

To check the Mistral vision encoder alone, run the following command with a new output file. Each 28 × 28 cell
produces 3,072 little-endian float32 values in row order. The file omits text separators. Additional input
and output pairs share the same loaded encoder. The Basalt vision encoder serves as a numerical reference.

```sh
target/release/tokenwerk --image-rows path/to/model.basalt input.png rows.f32
```

The GPU integration test exercises two image slots, partial prefix reuse and a cut inside an image.
It needs CUDA and a vision pack. Run it from the same directory as the build.

```sh
TW_VISION_PACK=path/to/model.basalt cargo oxide test --arch sm_121a -- --release -- --ignored image_rows_stay_in_their_slot_across_cuts
```

The CUDA test `qwen_vision_matches_reference` needs the Qwen checkpoint directory in `TW_QWEN_PACK` and
a reference file in `TW_QWEN_ROWS`. The test defines the 24 input patches for a grid four patches wide
and six high. Supply the six merged vectors as little-endian float32 values in row order.
Optionally set `TW_QWEN_WHITE` to the 64 reference vectors for a white 256 × 256 PNG.
These checks load the vision weights separately from the text decoder.

The CUDA test `mtp_matches_reference` reads a hybrid checkpoint from `TW_MTP_PACK`.
Set `TW_MTP_GOLD` to a directory with two row-major little-endian float32 arrays.
`hidden.bin` contains eight target states after final normalization, each with `hidden_size` elements.
`logits.bin` contains the eight corresponding MTP outputs projected through the full vocabulary head.
Use token IDs `480,350,261,198,33,275,83,68` at positions zero through seven. The test compares
the top token, its probability and the cosine similarity of the entire logit vector at each position.
The other MTP tests generate small checkpoints locally and exercise both acceptance and rejection.

### Saved context

An agent sends its whole history with every message. If the request has the header `X-Tokenwerk-Owner`, its slot keeps
what was read, and the next request of the same owner that begins the same reads only what is new, with the same words as
without it. `usage.prompt_tokens_details.cached_tokens` says how many tokens that were. A context is forgotten `--keep`
minutes after its last use (30, 0 turns it off) or when another request needs the slot: first the oldest one of the owner
who holds the most slots, among equals the oldest of all. Then its slot is cleared on the GPU. Without the header, or with an empty one, nothing is ever used again and the slot is cleared at the
end of the request.

Qwen3.8 saves the recurrent state and convolution history at complete prompt chunks. It reuses the corresponding
prefix of the attention cache in place. A change in the middle of the prompt causes the server to read again from
the last matching checkpoint. Prompts shorter than 256 tokens are read in full. The 27B configuration uses
151.5 MiB per checkpoint, or 606 MiB for all four. Use `--keep 0` to disable this allocation and reuse.

**The server cannot check who sets that header.** Whoever can choose the value can find out from `cached_tokens` and from
the time to the first word whether the owner of that value has sent the same text. So the gateway has to set it from the
key of the client on every request and overwrite what a client sent, never pass it on. The value is compared as a whole,
byte by byte; it is not logged and not shown. Two such headers in one request are refused.

`GET /metrics` has numbers for running it in the text form of Prometheus: requests by result, waiting, reading and
writing, tokens read, reused and written, slots, memory, the time to a slot and to the first token. No texts, no owners.
Still, they tell how much others use the server, and like every path here they need no key: a gateway must not hand
`/metrics` to the outside.

Speed over several texts, one per line in a file, or over one long text cut to several lengths, or with several agents:

```sh
TW_SWEEP="0 3:0.225" target/release/tokenwerk path/to/model.basalt --bench texts.txt
target/release/tokenwerk path/to/model.basalt --bench long.txt --lengths 128,1024,4096
target/release/tokenwerk path/to/model.basalt --bench texts.txt --agents 1,4,16 --crowd 0:0:0,3:0.5
```

A round may check up to eight words at once and must give the same scores as word by word, bit for bit. After a change of
kernels or sizes, `--rounds` compares that at every place and fails if one differs; one length should be above 2,048:

```sh
target/release/tokenwerk path/to/model.basalt --bench long.txt --lengths 2042,3000,32768 --max-new 33 --rounds
```

With several agents every text is compared with itself written alone and without copies. `tests/short.ids` has eight
prompts of 3 to 12 tokens for it, given as token numbers of Mistral 5 Nano: prompts shorter than a round once ran into
the memory of the next agent.

A setting has two parts, `guesses:confidence:alone:agreed:copied/groups:megabytes`. Whatever is left out is the usual way,
which is what the last tuning found, or the numbers shipped with the engine. `usual` alone means all of it, `shipped` means
the shipped numbers even if there are tuned ones. What a setting says always wins over the tuned numbers.

- Before the slash, how to write: how many tokens to guess at most, how sure the drafter has to be to keep a guess, behind
  how many repeated tokens to copy without asking the drafter, from how many on to copy if its first guess agrees, and how
  many tokens to copy at once. 0 turns copying off (`3:0.225:0`). For a model without a drafter it looks like `0:0:4`.
  `5:0.3-0.75` keeps a guess from 0.3 on and tries another one behind it from 0.75 on.
- After the slash, how to read: `exact` for the most exact way of the model, or which groups of inputs of Mistral 5 Nano
  are rounded twice instead of once (the sum of 1 mixer outputs, 2 inputs of the search, 4 of the dense layers, 8 inside
  them, 16 of the delta layers, 32 of the sparse attention, 64 its queries; usually 111). The last number is how many
  megabytes of inputs a product takes at a time (usually 8). `3:0.225/exact` reads exactly and writes the usual way.

### Tuning

Normal startup needs no tuning command. The server measures before its first request, while the command line
measures after its first answer. A later start reads the saved profile. To repeat a completed measurement
or to measure particular agent counts, use the following commands.

```sh
target/release/tokenwerk --tune path/to/model.basalt
target/release/tokenwerk --tune path/to/model.basalt --agents 4,16
```

`--tune` without `--agents` also finds how many requests at once bring the most tokens per second in all. The most that fit
follow from the free memory, for slots of `--context` tokens (131,072, give the one of the server) and with `--spare` as
above. It measures the beats of 2, 4, 8, ... and of the most that fit, then between the best number and its neighbours;
every whole number counts. Totals are for requests that come and go: a text counts up to its end, then the next one takes
its slot. The smallest number within 2 % of the highest total is stored for the server. The table shows the others, with the
speed of each request and the memory; `--together` takes another one.

Profiles are text files in `$TW_TUNED`, `$XDG_CACHE_HOME/tokenwerk` or `~/.cache/tokenwerk`.
Moving or renaming a model preserves its profile. The key uses a sampled fingerprint of the weights,
the requested weight format, GPU, driver and engine build. The fingerprint is for cache lookup only.
Older files named after the model path require one new measurement. The server reports the profile
it uses. Interrupted measurements resume at the last saved step.
`--untuned` starts without the file and measures nothing. Tuning changes no text: numbers that change a score are left
alone, and values that turn out to change one are refused.

It works in four steps: try the numbers a kernel leaves free (megabytes per product, tokens read at once, threads),
measure rounds of every length behind short and long prompts, walk through 40 texts of five kinds and note at every
place what the drafter guesses and what a copy would bring, also behind long other texts, where short repeats happen by
accident, then search the limits that are fastest on these times and places. A part (guessing, copying) is only switched
on if it also wins on texts that were not used for choosing it. At the end the engine writes five other texts with the
numbers found and with the shipped ones and compares the times with the calculated ones. If the numbers found are more
than 1 % slower after that, the shipped ones stay.

To compare with llama.cpp, start `llama-server` with the BF16 GGUF of the same model, then:

```sh
python3 tests/compare.py path/to/Qwen3-0.6B --server http://127.0.0.1:8080
```

## Licence

The Apache License 2.0 with one additional condition, see [LICENSE](LICENSE): whoever uses Tokenwerk in or for a commercial
product or service, hosted ones included, credits it where its users can find it, with "Powered by Tokenwerk by Fragon
Studios" and a link to this repository. Private use, research, teaching and use inside your own organisation need no such
credit.

The texts for tuning in `src/tune/texts.txt` were written for this repository and have the same licence. The formulas of
Mistral 5 Nano follow Mistral's reference implementation (Apache-2.0) and the PyTorch reference of the Basalt engine (MIT), which also defines the `.basalt` file. The faster way of reading
takes four ideas from Basalt, with kernels of our own: inputs rounded once to 8-bit floating point, one warp per block
that only orders the copies (in Basalt after NInfer), a search threshold from a sample, and long attention on the tensor
cores. The model weights have their own licence.
