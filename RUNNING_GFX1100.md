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
make -C engine gfx1100-q4         # optional: build-gfx1100/ie_kernels_q4.hsaco (4-bit KV cache, use with IE_KV_ROT=1)
make -C engine gfx1100-q5         # optional: build-gfx1100/ie_kernels_q5.hsaco (Q5_1 KV cache, use with IE_KV_ROT=1)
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
model path, the options start at `$1` (for example `sh engine/serve-gfx1100.sh --draft 0`).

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
--host 127.0.0.1 --port 8090 --ctx 8192 --chunk 1024 --draft 5 --draft-pmin 0.45` with this environment:

| Variable | Launcher value | Effect | Change it? |
|---|---|---|---|
| `IE_Q5K_NATIVE` | `1` | Keeps Q5_K weights native. With `0` (the engine default for qwen35), Q5_K is requantized to Q8_0 at load. | Keep `1`. With `0`, weights take 21.6 GB instead of 17.0 GB: decode drops to 33.5 tok/s (from 39.5) and only ~128 MB of VRAM stays free, so even a 2K-token `--ppl` run runs out of memory. It also adds requantization error. Prefill with the int8 path is a little faster (1,256 vs 1,184 tok/s), but A2 with native Q5_K beats both (1,457). |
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
| `IE_GEMM_A2=0` (env) | A2 on | **A2 (default since 2026-11-27): +22-23% prefill.** The prompt GEMMs of every weight kind in this model (Q5_K, IQ4_XS, Q4_K, Q6_K, Q8_0) run as the fp16 kernel `ie_gemm_a5` instead of the int8 kernels. Decode is unchanged. `IE_GEMM_A2=0` switches back to the int8 kernels; `IE_GEMM_A2_Q4K=0`, `IE_GEMM_A2_Q6K=0` or `IE_GEMM_A2_Q8=0` keeps the int8 kernel for that one kind. | Not bit-identical to the int8 path. Weights and activations are rounded to fp16. Measured KLD vs the int8 path: mean 2.0e-4, max 2.6e-3, which is the same drift as the decode-arithmetic fallback (`IE_GEMM_KX=0`, mean 2.0e-4) or as changing the chunk size. |
| `--chunk N` (1-1024) | launcher 1024 (engine 512) | Larger chunks mean fewer weight passes per prompt: 1024 is 6% faster than 512. | Uses a bigger activation arena: ~180 MB more VRAM at 1024 than 512. Different chunk sizes give slightly different logits (not bit-identical). |
| `--draft D` (0-8) | launcher 5 since 2026-11-27 (engine 3 when the file has an MTP head; this one does); 0 = plain decoding | **2.4x decode** with the model's own MTP head: `--draft 5` averages 103.3 tok/s with the launcher's `--draft-pmin 0.45` (121-124 on code), `--draft 3` 87 tok/s (measured before the verify kernel work, so likely a little higher now). `--draft 6` and `7` are no faster (101.7, 100.2). No extra model file, ~190 MB VRAM. | Gains depend on the text: prose and translation get ~78-81 tok/s, code 120-129. Greedy output matches plain decoding: 12 of 12 chat answers byte-identical (2026-11-27, after `AL_VZ`; 7 of 12 diverged at a near-tie before). The same with the q8_0, Q5_1 and 4-bit KV modules since `AL_VZQ` (2026-11-27; before it 6, 4 and 5 of 12). Checked for greedy decoding only. |
| `IE_MTP_TREE`, `IE_MTP_TREE_W` | tree on, W 15 | The MTP drafts form a tree (up to W nodes) verified in one run. Measured 2026-11-27 at `--draft 5`: tree 103.3 tok/s vs chain (`IE_MTP_TREE=0`) 99.4 (3.9-4.6 vs 3.8-4.0 tokens per step on code); W 7 / 9 / 11 / 15 give 103.1 / 103.4 / 103.4 / 103.3 (the trees rarely use more than ~7 nodes). A step is ~37 ms: drafts 4.0 ms, verify 33.2 ms (`IE_SPEC_TIME=1`). | Keep the defaults. |
| `--draft-pmin P` | launcher 0.45 (engine 0.6) | Stops drafting when the MTP probability drops below P. Measured at `--draft 5`: 0.3 102.1, 0.4 103.6, 0.45 104.6, 0.5 103.8, 0.6 101.8, 0.75 100.9 tok/s. | Only used with `--draft`. |
| `--ctx N` | launcher 8192 | Up to 65,536 (the model's limit). The KV cache is mapped as the context grows, so a large `--ctx` costs nothing until it is used. | Long contexts slow decode: 40.1 tok/s near 0, 32.9 at 32K, 28.2 at 60K. A full 64K fp16 KV cache needs ~4.3 GB, about all the VRAM left after loading. |
| `--hsaco build-gfx1100/ie_kernels_q8.hsaco` | fp16 KV | Q8_0 KV cache: 1,088 instead of 2,048 bytes per position and layer (−47%, ~2 GB saved at 64K). KLD vs fp16 KV: mean 1.7e-4, max 1.5e-3, same top token 98.6% (2,048 random-token positions, 2026-11-27). | Decode at 32K: 30.3 vs 26.8 ms/token for fp16 (unchanged by `AL_VZQ`, which made `--draft 5` exact with this module: 12 of 12, was 6) (−12%, since `AL_NAT` the native gfx11 WMMA attention is fp16-only); prefill 1,232 vs 1,294 tok/s. Build it with `make -C engine gfx1100-q8`, and **rebuild it whenever you rebuild `gfx1100`**: a stale module crashes with a GPU memory access fault (the Nov 26 build did on Nov 27). Experimental. |
| `--hsaco build-gfx1100/ie_kernels_q4.hsaco` (+ `IE_KV_ROT=1`) | fp16 KV | 4-bit KV cache: 640 bytes per position and layer (−69%), so ~3.2x the context of fp16 in the same VRAM. `IE_KV_ROT=1` (Walsh-Hadamard per head, no speed cost) lowers the error: KLD mean 7.3e-4, max 1.2e-2, same top token 96.5% (without rotation: 1.0e-3, 4.5e-2, 96.2%). | Decode at 32K: 31.3 ms/token (−14% vs fp16; 31.0 before `AL_VZQ`, which made `--draft 5` exact: 12 of 12, was 5). **Prefill at 32K is 40% slower (777 vs 1,294 tok/s)**: the native prompt attention `ie_attn_pl` reads only fp16 or q8, so this module falls back to `ie_attn_fa2`. Error is ~4x the q8 module's. Build it with `make -C engine gfx1100-q4` (rebuild with `gfx1100`). Experimental, measured 2026-11-27. |
| `--hsaco build-gfx1100/ie_kernels_q5.hsaco` or `IE_KV_Q5=1` (+ `IE_KV_ROT=1`) | fp16 KV | **Q5_1 KV cache** (llama.cpp's `q5_1` numbers in our own layout: the 4-bit record plus a 32-bit word of fifth bits per block of 32): 768 bytes per position and layer (−62%), ~24.6 KB per token, ~2.7x the context of fp16 in the same VRAM. With `IE_KV_ROT=1`: KLD mean 3.0e-4, max 3.3e-3, same top token 97.7% (without rotation: 3.9e-4, 1.1e-2, 97.5%). That is 2.4x lower mean KLD than the rotated 4-bit cache and 1.75x the q8 module's, for 70% of q8's memory. | About the speed of the 4-bit module (the same kernels plus the fifth bits): decode at 32K 31.5 ms/token (31.0 before `AL_VZQ`; `--draft 5` exact, 12 of 12, was 4), **prefill at 32K 775 tok/s (−40%, `ie_attn_fa2` fallback)**. The MTP tree is off, as with 4-bit. Build it with `make -C engine gfx1100-q5` (rebuild with `gfx1100`). Experimental, measured 2026-11-27. |
| `--no-cache` | prompt cache on | Every request computes its prompt from scratch (reproducible timing). | Loses the prefix cache: a repeated 5,632-token prompt takes 49 ms instead of ~5 s. |
| `IE_CHUNK=N` (env) | — | Same as `--chunk` when the flag is not given. | — |
| `IE_GEMM_KX=0` (env) | on | Debug: runs prompt GEMMs with the decode arithmetic (`ie_gexp_t`). | Very slow: 95 tok/s prefill. |
| `IE_KV_GROW=0` (env) | grow | Allocates the whole KV array up front. | Holds VRAM for the full `--ctx` from the start. |
| `IE_TS2_MIN=N`, `IE_IQ4_TR8_MIN=N` (env) | 5, 4 | Debug: the fewest verify tokens for the Q6_K/Q4_K `_ts2` kernels and the IQ4_XS `_tr8` kernel (fewer tokens use `_tr8` / `_tr`). The defaults were measured on this model with `IE_VERIFY_BENCH=1`. | Every choice gives bitwise the same results. |
| `IE_SWIGLU1=0`, `IE_MULTI1=0` (env) | on | Debug: one-token gate + up + SwiGLU, and one-token GEMVs of one input (q/k/v, GDN in_proj + beta/alpha), back to separate launches. | The fused launches are bitwise the same and 0.5 ms/token faster. |
| `IE_NORM_FUSE=1` (env) | off | Folds each RMSNorm into the last workgroup of the GEMV before it (129 fewer launches per token). | Slower on this card: 25.45 vs 24.87 ms/token. |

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
| `IE_SPEED_LOG=S` (env) | Live speed on stderr every S seconds (fractions allowed; off by default): `prefill: done/total tokens, N tok/s` while a prompt is processed and `[id] decode: N tokens, X tok/s (Y over the last Z s)` while it generates. The prefill line synchronizes the GPU after each chunk, which can slow prefill slightly, so leave it off for benchmarks. Example: `IE_SPEED_LOG=2 sh engine/serve-gfx1100.sh`. Each request's summary line reports prefill and decode tok/s without it. |
| `--lora FILE`, `--mmproj FILE`, `--dflash FILE` | Exist in the engine but are **not validated on gfx1100**. The vision path is excluded from this port. |

### 4.4 `ie-run` options

`--tokens 1,2,3` or `--tokens-file FILE`, `--n N` (tokens to generate), `--ctx N`, `--chunk N`,
`--draft D` (`--draft-pmin`, `--mtp FILE`), `--temp/--top-k/--top-p/--seed`, `--stop`, `--dump-logits FILE`,
`--info`, and for quality checks `--ppl [--ppl-first N] [--kld-save FILE | --kld FILE]`. A KLD comparison
between two configurations looks like this:

```bash
IE_GEMM_A2=0 ./build-gfx1100/ie-run $M --backend gpu --hsaco build-gfx1100/ie_kernels.hsaco \
  --tokens-file prompt.txt --draft 0 --chunk 1024 --ppl --kld-save ref.kld
./build-gfx1100/ie-run $M ... --ppl --kld ref.kld                    # prints "kld: ... mean ..., max ..."
```

## 5. Recommended profiles

| Goal | Command |
|---|---|
| Default (fp16 prompt GEMMs, MTP drafts `--draft 5`) | `sh engine/serve-gfx1100.sh` |
| Plain decoding (no MTP head, ~190 MB less VRAM) | `sh engine/serve-gfx1100.sh --draft 0` |
| Exact int8 prompt path (the earlier validated profile) | `IE_GEMM_A2=0 sh engine/serve-gfx1100.sh --draft 0` |
| Long context | `sh engine/serve-gfx1100.sh --ctx 65536` |
| Long context with VRAM to spare | `... --ctx 65536 --hsaco $PWD/engine/build-gfx1100/ie_kernels_q8.hsaco` |

## 6. Benchmark results

Measured on 2026-11-26 on an RX 7900 XTX: ROCm 10.2, idle GPU, desktop running, greedy decoding,
`--no-think`. Server rows come from `ie-serve` (launched by `serve-gfx1100.sh`) and are averaged over six
256-token chat answers (code, C, bash, a technical explanation, history prose, translation). The cold
prompt is a 5,632-token "summarize this document" request. `ie-run` rows use synthetic token prompts.

### Server, by configuration

| Configuration | Decode tok/s (mean of 6) | Tokens per step | Cold prefill, 5,632 tokens | Cached repeat | VRAM free after load |
|---|---:|---:|---:|---:|---:|
| `--draft 0` (chunk 1024, no drafts, A2; the launcher default before 2026-11-27) | **42.7** | 1 | **1,467 tok/s (3.84 s)** | 48 ms | 4.3 GB |
| `IE_GEMM_A2=0` (int8 prompt GEMMs) | 40.2 | 1 | 1,137 tok/s (4.95 s) | 51 ms | 4.3 GB |
| `--chunk 512` | 40.1 | 1 | 1,077 tok/s (5.22 s) | 50 ms | 4.5 GB |
| `--draft 3` | 87.2 (74-101) | 2.5-3.5 | 1,133 tok/s | 51 ms | 4.1 GB |
| Launcher default: `--draft 5 --draft-pmin 0.45` | **103.3** (80-124) | 2.8-4.6 | 1,467 tok/s | 48 ms | 4.1 GB |
| `--draft 5 --draft-pmin 0.6` (the engine default) | 101.8 (79-124) | 2.7-4.5 | 1,411 tok/s | 50 ms | 4.1 GB |
| Q8_0 KV module | 40.0 | 1 | 1,132 tok/s | 51 ms | 4.5 GB |
| `--ctx 32768` / `--ctx 65536` | 40.1 / 40.1 | 1 | 1,134 / 1,134 tok/s | 49-50 ms | 4.3 GB |

With drafts, speed follows how predictable the text is. Code answers reached 4.4-4.7 tokens per step
(120-129 tok/s), prose and translation 2.6-2.9 (78-81 tok/s). The first, `--draft 5` and `IE_GEMM_A2=0` rows were measured on
2026-11-27 with all of that day's kernel work (verify GEMVs, A2 for all kinds, fused SwiGLU and multi-GEMV
launches, nontemporal weight loads). At the start of that day: decode 40.1, `--draft 5` 97.3, cold prefill 1,139. The `--chunk 512`, `--draft 3`, Q8_0 KV and `--ctx` rows are from 2026-11-26. The small differences between the two
`--draft 5` rows are within run-to-run variation of acceptance. The `--draft 5` row was remeasured after `AL_VZ` (exact
MTP): the old kernels give 105.2 tok/s in the same session, with the same 26.9 ms per step; the drafts now follow
plain decoding's text, which accepted slightly fewer tokens on two prose prompts (2.94 vs 3.16, 2.75 vs 2.91 per step).

### Prefill engine A/B (`ie-run`, 2,049 synthetic tokens, chunk 1024)

| | Prefill | Q5_K/IQ4_XS GEMM time |
|---|---:|---:|
| int8 `ie_gemm_kx` (`IE_GEMM_A2=0`) | 1,186 tok/s | 1,212 ms |
| A2, Q5_K/IQ4_XS only (`IE_GEMM_A2_Q4K=0 IE_GEMM_A2_Q6K=0 IE_GEMM_A2_Q8=0`) | 1,387 tok/s (+17%) | 947 ms |
| A2, all kinds (default) | **1,540 tok/s (+30%)** | — |
| `IE_Q5K_NATIVE=0` (Q5_K as Q8_0), int8 | 1,256 tok/s | — (decode 33.5 vs 39.5 tok/s, 128 MB VRAM free) |
| `IE_Q5K_NATIVE=0` + A2 (A2 then covers only IQ4_XS) | 1,320 tok/s | — |

Where the A2 prefill went on 2026-11-27 before the occupancy work (kernel trace, 1,386 ms): `ie_gemm_a5` 1,191 ms
(all GEMMs, about 42 T MAC/s), Gated DeltaNet ~95, attention 28, SwiGLU 27, RMSNorm 15, `ie_q8_f16n` 8.4. Since then
`ie_gemm_a5` runs 3 workgroups per WGP (swizzled 40 KiB LDS, 240 VGPRs) and its token tiles are dispatched next to
each other: 1,457 -> 1,540 tok/s.

### Long context (`ie-run`, synthetic tokens, A2)

| Prompt | KV | Prefill | Decode after the prompt |
|---|---|---:|---:|
| ~0 tokens | fp16 | — | 42.5 tok/s |
| 16,384 tokens | fp16 | 1,427 tok/s (11.5 s) | 39.7 tok/s |
| 32,000 tokens | fp16 | 1,296 tok/s (24.7 s) | 37.6 tok/s |
| 32,000 tokens | Q8_0 (2026-11-26 build) | 1,140 tok/s (28.1 s) | 31.9 tok/s |
| 60,000 tokens (`--ctx 65536`, 2026-11-26 build) | fp16 | 989 tok/s (60.7 s) | 28.2 tok/s |

### Quality checks (KLD over 2,048 positions vs the int8 path, `IE_GEMM_A2=0`)

| Configuration | Mean KLD | Max KLD |
|---|---:|---:|
| A2, all kinds (default) | 2.04e-4 | 2.6e-3 |
| A2, Q5_K/IQ4_XS only | 2.07e-4 | 2.1e-3 |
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
are too small), so check A2 against `IE_GEMM_A2=0` on the real model with the KLD commands in 4.4.

## 8. Troubleshooting

- **The build stops at the `amdclang ... ie_kernels.c` line with no error message:** the compiler path is
  wrong. Pass `ROCM_PATH=` explicitly and check that `$ROCM_PATH/bin/amdclang` exists.
- **`cannot open build/ie_kernels.hsaco`:** `ie-run` and `ie-serve` default to the RDNA4 module path.
  Pass `--hsaco engine/build-gfx1100/ie_kernels.hsaco` (the launcher does this for you).
- **Numbers far from the tables:** check that the GPU is idle (`amd-smi` or `rocm-smi --showuse`) and that
  the launcher environment (4.1) is set. Without `IE_Q5K_NATIVE=1`, the log shows `weights 21580 MB`
  instead of `16989 MB`.
- **Out of VRAM at long context:** the KV cache is mapped as it grows, so a `--ctx` that does not fit only fails when the conversation gets there (`HIP error 2 (out of memory) in H.MemCreate(h, b->kv_chunk, ...)`). fp16 KV costs ~65.5 KB per position on Qwen3.8/Kvark-27B (16 attention layers x 4,096 bytes), q8 ~34.8 KB, Q5_1 ~24.6 KB, 4-bit ~20.5 KB; since 2026-11-27 the engine checks this at startup, right after the `VRAM free after loading` line. When the full `--ctx` fits it prints one line (`gpu: KV cache at the full --ctx ...: fits`). When it does not, it prints a `gpu: WARNING: --ctx N does not fit in VRAM` block: about where generation will stop, the KV bytes per token, what the full context needs against what is free, a `--ctx` that fits, and how many positions the q8_0, Q5_1 and 4-bit modules would hold (with the variables that pick them). It keeps `IE_KV_FIT_MARGIN_MB` (default 64) spare. Checked against real runs (fp16, `--ctx 131072`, 4.25 GB free): it printed 65,536, and prompts of 62,000 and 65,000 tokens ran while 66,000 and 69,000 ran out. Free VRAM moves a little between runs (the compositor), so the limit can move by one 4,096-position step. It is a warning, not a refusal: a long `--ctx` that is never used costs nothing. Use the Q8_0, Q5_1 or 4-bit KV module, a smaller `--chunk`, a smaller GGUF, or close other GPU users.
  The desktop compositor takes some VRAM too.
