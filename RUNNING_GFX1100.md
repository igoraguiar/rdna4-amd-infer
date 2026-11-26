# Running Qwen3.8-27B on the RX 7900 XTX (gfx1100)

This guide covers building the engine for RDNA3 (`gfx1100`), running **Qwen3.8-27B UD-Q4_K_XL** as an
OpenAI-compatible server or from the command line, every option that matters on this card with its
trade-offs, and measured results.

The gfx1100 port is a proof of concept. Answer quality has had smoke tests only, not a systematic evaluation.

## 1. Requirements

| | |
|---|---|
| GPU | Radeon RX 7900 XTX (gfx1100, 96 CUs, 24 GB). Other gfx1100 cards with 24 GB should work but were not tested. |
| OS / driver | Linux with ROCm. Tested on ROCm 10.2 (AMD clang 24) under `/opt/rocm`, kernel 7.3. |
| Model | `Qwen3.8-27B-UD-Q4_K_XL.gguf` from `unsloth/Qwen3.8-27B-GGUF` (17.7 GB on disk, revision `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`). |
| Host tools | `gcc`, `make`; Python 3 with NumPy for the checks. |

Download the model with the Hugging Face CLI if it is not cached yet:

```bash
hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_XL.gguf
```

## 2. Build

```bash
make -C engine -j2 gfx1100        # build-gfx1100/ie-run, ie-serve, ie_kernels.hsaco
make -C engine gfx1100-q8         # optional: build-gfx1100/ie_kernels_q8.hsaco (Q8_0 KV cache)
```

`ROCM_PATH` is detected automatically. The build uses `/opt/rocm/core` when it contains `bin/amdclang`
(ROCm 10's split layout), otherwise `/opt/rocm`. Set it yourself for any other location:
`make -C engine gfx1100 ROCM_PATH=/path/to/rocm`. The launcher and `tools/check_gfx1100.py` use the same detection.

Everything goes into `engine/build-gfx1100/`, separate from the RDNA4 (`gfx1201`) build in `engine/build/`.

## 3. Quick start

### Server (recommended)

```bash
sh engine/serve-gfx1100.sh                       # the cached model, or MODEL_GGUF=/path/to/file.gguf
sh engine/serve-gfx1100.sh /path/to/Qwen3.8-27B-UD-Q4_K_XL.gguf --port 8091
```

The API listens at `http://127.0.0.1:8090/v1` (`/v1/models`, `/v1/chat/completions`, streaming supported):

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"q","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

Every response's `usage` includes `prompt_token/s`, `response_token/s`, `prompt_ms`, `response_ms` and,
with drafts, `mtp_tokens_per_step`.

Options after the model path go straight to `ie-serve` and override the launcher defaults. Without a
model path, the options start at `$1` (for example `sh engine/serve-gfx1100.sh --draft 5`).

### Command line (`ie-run`)

`ie-run` takes token ids, not text. It is meant for benchmarks, perplexity and KLD runs. When you run it
directly, set the same environment as the launcher (see 4.1) or you will measure a different configuration:

```bash
export IE_Q5K_NATIVE=1 IE_EMBED_HOST=0 IE_GEMM_MIN=17 IE_SALUKI_KERNELS=0 IE_INKLING_KERNELS=0 IE_MK=0 IE_GDN_SPLIT=2
M=/path/to/Qwen3.8-27B-UD-Q4_K_XL.gguf
cd engine
./build-gfx1100/ie-run $M --backend gpu --hsaco build-gfx1100/ie_kernels.hsaco \
  --tokens-file prompt.txt --n 64 --draft 0 --chunk 1024
```

`ie-run` writes the decoded text to stdout. It writes `prefill:` and `gpu: ... tokens/s` lines to stderr.
`--tokens-file` takes ids separated by commas or white space.

## 4. Options

### 4.1 What the launcher sets

`engine/serve-gfx1100.sh` runs `ie-serve --backend gpu --hsaco build-gfx1100/ie_kernels.hsaco
--host 127.0.0.1 --port 8090 --ctx 8192 --chunk 1024 --draft 0` with this environment:

| Variable | Launcher value | Effect | Change it? |
|---|---|---|---|
| `IE_Q5K_NATIVE` | `1` | Keeps Q5_K weights native. With `0` (the engine default for qwen35), Q5_K is requantized to Q8_0 at load. | Keep `1`. With `0`, weights take 21.6 GB instead of 17.0 GB: decode drops to 33.5 tok/s (from 39.5) and only ~128 MB of VRAM stays free, so even a 2K-token `--ppl` run runs out of memory. It also adds requantization error. Prefill with the int8 path is a little faster (1,256 vs 1,184 tok/s), but A2 with native Q5_K beats both (1,387). |
| `IE_EMBED_HOST` | `0` | Keeps the token embedding table in VRAM. | `1` frees VRAM but makes embedding a host round trip. |
| `IE_GEMM_MIN` | `17` | Below 17 tokens (MTP verify, short tails), use the token-reuse GEMV kernels instead of 64-token WMMA tiles. | Keep. Lower values waste a whole tile (T=2: 177 vs 29 ms). |
| `IE_SALUKI_KERNELS`, `IE_INKLING_KERNELS`, `IE_MK` | `0` | Turns off the RDNA4-only modules and persistent megakernels. | Keep `0`: they target gfx12. |
| `IE_GDN_SPLIT` | `2` | Runs the Gated DeltaNet sequence kernel on 2 workgroups per value head. | Keep. Bit-identical, about 5 ms faster per 512-token chunk. |
| `ROCM_PATH` | detected | Adds `$ROCM_PATH/lib` to `LD_LIBRARY_PATH`. | Only for a non-standard ROCm location. |
| `MODEL_GGUF` | — | Model path when none is given. | — |
| `IE_API_KEY` | — | Requires `Authorization: Bearer KEY`. Same as `--api-key`. | Set it when you listen beyond localhost. |

### 4.2 Performance and memory options

| Option | Default | Pros | Cons |
|---|---|---|---|
| `IE_GEMM_A2=1` (env) | off | **+16-17% prefill.** Q5_K/IQ4_XS prompt GEMMs run as the fp16 kernel `ie_gemm_a5` (1.28x faster than int8 `ie_gemm_kx` on this model). Decode is unchanged. | Not bit-identical to the int8 path. Weights and activations are rounded to fp16. Measured KLD vs the int8 path: mean 2.1e-4, max 2.1e-3, which is the same drift as the decode-arithmetic fallback (`IE_GEMM_KX=0`, mean 2.0e-4) or as changing the chunk size. New, so off by default. |
| `--chunk N` (1-1024) | launcher 1024 (engine 512) | Larger chunks mean fewer weight passes per prompt: 1024 is 6% faster than 512. | Uses a bigger activation arena: ~180 MB more VRAM at 1024 than 512. Different chunk sizes give slightly different logits (not bit-identical). |
| `--draft D` (1-8) | launcher 0 (engine 3 when the file has an MTP head; this one does) | **2-2.5x decode** with the model's own MTP head: `--draft 5` averages 97 tok/s (115-123 on code), `--draft 3` 87 tok/s. No extra model file, ~190 MB VRAM. | Gains depend on the text: prose and translation get ~75-80 tok/s, code 115-123. Greedy output is not guaranteed to match plain decoding: an earlier test found differences on 5 of 12 prompts (plain decoding at chunk 512 vs chunk 1 already differed on 4 of 12), so fidelity is not settled. Outside the validated profile. |
| `--draft-pmin P` | 0.6 | Stops drafting when the MTP probability drops below P. Higher values give fewer wasted drafts on hard text. | Not tuned on gfx1100. |
| `--ctx N` | launcher 8192 | Up to 65,536 (the model's limit). The KV cache is mapped as the context grows, so a large `--ctx` costs nothing until it is used. | Long contexts slow decode: 40.1 tok/s near 0, 32.9 at 32K, 28.2 at 60K. A full 64K fp16 KV cache needs ~4.3 GB, about all the VRAM left after loading. |
| `--hsaco build-gfx1100/ie_kernels_q8.hsaco` | fp16 KV | Q8_0 KV cache: 1,088 instead of 2,048 bytes per position and layer (−47%, ~2 GB saved at 64K). Quality matches fp16 KV within noise (KLD mean 2.1e-4 vs the fp16 reference). | ~3% slower decode at 32K (31.9 vs 32.9 tok/s). Build it with `make -C engine gfx1100-q8`. Experimental. Only useful if you need the VRAM for something else, because 64K already fits in fp16. |
| `--no-cache` | prompt cache on | Every request computes its prompt from scratch (reproducible timing). | Loses the prefix cache: a repeated 5,632-token prompt takes 49 ms instead of ~5 s. |
| `IE_CHUNK=N` (env) | — | Same as `--chunk` when the flag is not given. | — |
| `IE_GEMM_KX=0` (env) | on | Debug: runs prompt GEMMs with the decode arithmetic (`ie_gexp_t`). | Very slow: 95 tok/s prefill. |
| `IE_KV_GROW=0` (env) | grow | Allocates the whole KV array up front. | Holds VRAM for the full `--ctx` from the start. |

### 4.3 Server options (`ie-serve`)

| Option | Use |
|---|---|
| `--host ADDR`, `--port N` | Listen address (launcher: 127.0.0.1:8090). Use `0.0.0.0` or a Tailscale address for remote access, together with `--api-key`. |
| `--api-key KEY`, `--name ID` | Bearer authentication. `ID` is the model id in `/v1/models`. |
| `--temp T --top-k K --top-p P` | Defaults when a request sets none. Thinking: from the file's `general.sampling.*`, else 0.6/20/0.95. No thinking: 0.7/20/0.8. |
| `--think-temp T`, `--tool-temp T` | Default temperature for thinking requests, or for non-thinking requests with tools. |
| `--no-think` | Ends the prompt with an empty `<think></think>`: no reasoning text, faster answers. |
| `--effort xhigh\|medium\|low`, `--reasoning-budget N` | Reasoning effort, or a cap on the reasoning block in tokens. |
| `--think-in-content` | Puts the reasoning in `content` as `<think>...</think>` instead of `reasoning_content`. |
| `--dry-multiplier M` (`--dry-base`, `--dry-allowed-length`) | Loop penalty for long repeated spans. Sampling only (temperature > 0). |
| `--queue N` | Maximum waiting requests (default 8). Beyond that the server returns HTTP 503. |
| `--show-template` | Prints the model's chat template and exits. |
| `--lora FILE`, `--mmproj FILE`, `--dflash FILE` | Exist in the engine but are **not validated on gfx1100**. The vision path is excluded from this port. |

### 4.4 `ie-run` options

`--tokens 1,2,3` or `--tokens-file FILE`, `--n N` (tokens to generate), `--ctx N`, `--chunk N`,
`--draft D` (`--draft-pmin`, `--mtp FILE`), `--temp/--top-k/--top-p/--seed`, `--stop`, `--dump-logits FILE`,
`--info`, and for quality checks `--ppl [--ppl-first N] [--kld-save FILE | --kld FILE]`. A KLD comparison
between two configurations looks like this:

```bash
IE_GEMM_A2=0 ./build-gfx1100/ie-run $M --backend gpu --hsaco build-gfx1100/ie_kernels.hsaco \
  --tokens-file prompt.txt --draft 0 --chunk 1024 --ppl --kld-save ref.kld
IE_GEMM_A2=1 ./build-gfx1100/ie-run $M ... --ppl --kld ref.kld     # prints "kld: ... mean ..., max ..."
```

## 5. Recommended profiles

| Goal | Command |
|---|---|
| Validated default (exact int8 prompt path, plain decode) | `sh engine/serve-gfx1100.sh` |
| Fastest prompt processing (RAG, long documents, agents) | `IE_GEMM_A2=1 sh engine/serve-gfx1100.sh` |
| Fastest interactive generation, especially code | `IE_GEMM_A2=1 sh engine/serve-gfx1100.sh --draft 5` |
| Long context | `IE_GEMM_A2=1 sh engine/serve-gfx1100.sh --ctx 65536` |
| Long context with VRAM to spare | `... --ctx 65536 --hsaco $PWD/engine/build-gfx1100/ie_kernels_q8.hsaco` |

## 6. Benchmark results

Measured on 2026-11-26 on an RX 7900 XTX: ROCm 10.2, idle GPU, desktop running, greedy decoding,
`--no-think`. Server rows come from `ie-serve` (launched by `serve-gfx1100.sh`) and are averaged over six
256-token chat answers (code, C, bash, a technical explanation, history prose, translation). The cold
prompt is a 5,632-token "summarize this document" request. `ie-run` rows use synthetic token prompts.

### Server, by configuration

| Configuration | Decode tok/s (mean of 6) | Tokens per step | Cold prefill, 5,632 tokens | Cached repeat | VRAM free after load |
|---|---:|---:|---:|---:|---:|
| Launcher default (chunk 1024, no drafts) | 40.1 | 1 | 1,139 tok/s (4.94 s) | 49 ms | 4.3 GB |
| `IE_GEMM_A2=1` | 40.1 | 1 | **1,324 tok/s (4.25 s)** | 52 ms | 4.3 GB |
| `--chunk 512` | 40.1 | 1 | 1,077 tok/s (5.22 s) | 50 ms | 4.5 GB |
| `--draft 3` | 87.2 (74-101) | 2.5-3.5 | 1,133 tok/s | 51 ms | 4.1 GB |
| `--draft 5` | **97.3** (75-123) | 2.7-4.7 | 1,133 tok/s | 51 ms | 4.1 GB |
| `--draft 5` + `IE_GEMM_A2=1` | 95.4 (73-115) | 2.6-4.5 | 1,321 tok/s | 51 ms | 4.1 GB |
| Q8_0 KV module | 40.0 | 1 | 1,132 tok/s | 51 ms | 4.5 GB |
| `--ctx 32768` / `--ctx 65536` | 40.1 / 40.1 | 1 | 1,134 / 1,134 tok/s | 49-50 ms | 4.3 GB |

With drafts, speed follows how predictable the text is. Code answers reached 4.4-4.7 tokens per step
(115-123 tok/s), prose and translation 2.6-2.9 (73-80 tok/s). The small differences between the two
`--draft 5` rows are within run-to-run variation of acceptance.

### Prefill engine A/B (`ie-run`, 2,049 synthetic tokens, chunk 1024)

| | Prefill | Q5_K/IQ4_XS GEMM time |
|---|---:|---:|
| int8 `ie_gemm_kx` (default) | 1,184 tok/s | 1,212 ms |
| `IE_GEMM_A2=1` (`ie_gemm_a5`) | **1,387 tok/s (+17%)** | 947 ms |
| `IE_Q5K_NATIVE=0` (Q5_K as Q8_0), int8 | 1,256 tok/s | — (decode 33.5 vs 39.5 tok/s, 128 MB VRAM free) |
| `IE_Q5K_NATIVE=0` + `IE_GEMM_A2=1` (A2 then covers only IQ4_XS) | 1,320 tok/s | — |

Where the A2 prefill goes (kernel trace, 1,494 ms): `ie_gemm_a5` 947 ms, `ie_gemm_q6kr` 129, `ie_gemm_q4kr` 120,
`ie_gemm_q8r` 71, Gated DeltaNet ~65, attention 28, SwiGLU 27. The fp16 activation conversion
(`ie_q8_f16n`) adds 6.7 ms in total.

### Long context (`ie-run`, synthetic tokens, `IE_GEMM_A2=1`)

| Prompt | KV | Prefill | Decode after the prompt |
|---|---|---:|---:|
| ~0 tokens | fp16 | — | 40.4 tok/s (686 GB/s of weights) |
| 32,000 tokens | fp16 | 1,155 tok/s (27.7 s) | 32.9 tok/s |
| 32,000 tokens | Q8_0 | 1,140 tok/s (28.1 s) | 31.9 tok/s |
| 60,000 tokens (`--ctx 65536`) | fp16 | 989 tok/s (60.7 s) | 28.2 tok/s |

### Quality checks (KLD over 2,048 positions vs the default int8 path)

| Configuration | Mean KLD | Max KLD |
|---|---:|---:|
| `IE_GEMM_A2=1` | 2.07e-4 | 2.1e-3 |
| `IE_GEMM_KX=0` (decode arithmetic) | 2.04e-4 | 5.0e-3 |
| int8, chunk 300 instead of 1024 | 1.63e-4 | 2.2e-3 |
| Q8_0 KV module | 2.07e-4 | 4.3e-3 |

The prompt is synthetic (random tokens), so the distributions are nearly flat. These numbers compare
arithmetic paths with each other. They do not measure answer quality.

## 7. Validation

```bash
make -C engine -j2 gfx1100-check                                         # WMMA bridges + CPU/GPU logits on tiny models
python3 engine/tools/check_gfx1100.py --model /path/to/MODEL.gguf        # + a temporary server smoke test
python3 engine/tools/check_gfx1100.py --benchmark --model /path/to/MODEL.gguf   # + sustained decode, long prefill, prefix cache
```

Results and logs go to `engine/build-gfx1100/`. The tiny fixtures don't reach the A2 kernel (their shapes
are too small), so check `IE_GEMM_A2=1` on the real model with the KLD commands in 4.4.

## 8. Troubleshooting

- **The build stops at the `amdclang ... ie_kernels.c` line with no error message:** the compiler path is
  wrong. Pass `ROCM_PATH=` explicitly and check that `$ROCM_PATH/bin/amdclang` exists.
- **`cannot open build/ie_kernels.hsaco`:** `ie-run` and `ie-serve` default to the RDNA4 module path.
  Pass `--hsaco engine/build-gfx1100/ie_kernels.hsaco` (the launcher does this for you).
- **Numbers far from the tables:** check that the GPU is idle (`amd-smi` or `rocm-smi --showuse`) and that
  the launcher environment (4.1) is set. Without `IE_Q5K_NATIVE=1`, the log shows `weights 21580 MB`
  instead of `16989 MB`.
- **Out of VRAM at long context:** use the Q8_0 KV module, a smaller `--chunk`, or close other GPU users.
  The desktop compositor takes some VRAM too.
