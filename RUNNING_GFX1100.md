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
make -C engine -j2 gfx1100        # build-gfx1100/ie-run, ie-serve, ie_kernels.hsaco, ie_mk.hsaco, ie_mk_mtp.hsaco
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
export IE_Q5K_NATIVE=1 IE_EMBED_HOST=0 IE_GEMM_MIN=17 IE_SALUKI_KERNELS=0 IE_INKLING_KERNELS=0 IE_MK=1 IE_GDN_SPLIT=2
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
| `IE_SALUKI_KERNELS`, `IE_INKLING_KERNELS` | `0` | Turns off the RDNA4-only Saluki and Inkling modules. | Keep `0`: they target gfx12. |
| `IE_MK` | `1` | Persistent megakernel (`build-gfx1100/ie_mk.hsaco` for 1-token decode, `build-gfx1100/ie_mk_mtp.hsaco` for `T=2..IE_MK_TMAX` speculative verify). | On by default since 2026-11-28. Bitwise identical to `IE_MK=0`, works with all KV cache formats (`fp16`, `IE_KV_Q8=1`, `IE_KV_Q4=1`, `IE_KV_Q5=1`, `IE_KV_ROT=1`) and `IE_KV_GROW=1`, and cuts `T=1..4` step latency by `0.1-0.8 ms`. Set `IE_MK=0` to disable. See 4.2. |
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
| `--hsaco build-gfx1100/ie_kernels_q8.hsaco` | fp16 KV | Q8_0 KV cache: 1,088 instead of 2,048 bytes per position and layer (−47%, ~2 GB saved at 64K). KLD vs fp16 KV: mean 1.7e-4, max 1.5e-3, same top token 98.6% (2,048 random-token positions, 2026-11-27). | At 32K, native WMMA reduced plain decode from 30.26 to 26.45 ms/token. FP16 KV measured 26.82 ms/token in the same benchmark. Q8 prefill reached 1,235 tok/s. Build with `make -C engine gfx1100-q8`. Experimental. |
| `--hsaco build-gfx1100/ie_kernels_q4.hsaco` (+ `IE_KV_ROT=1`) | fp16 KV | The 4-bit cache uses 640 bytes per position and attention layer per array, giving ~3.2× the context of fp16 in the same VRAM. With rotation, prefill at 32K reached **1,192 tok/s** (previously 777). | At 32K, native WMMA reduced plain decode from 31.34 to 27.12 ms/token. Against fp16 KV at 2,048 random-token positions, mean KLD was 7.38e-4, max 1.51e-2, with 96.68% top-token agreement. The earlier FA2 run without rotation gave a mean of 1.04e-3 and 96.19% agreement. Build with `make -C engine gfx1100-q4`. |
| `--hsaco build-gfx1100/ie_kernels_q5.hsaco` or `IE_KV_Q5=1` (+ `IE_KV_ROT=1`) | fp16 KV | The Q5_1 cache stores a scale, a minimum, nibbles and 32 fifth bits per block of 32 values. It uses 768 bytes per position and attention layer per array (~24.6 KB per token on this model). With rotation, prefill at 32K reached **1,191 tok/s** (previously 775). Mean KLD against fp16 KV was 2.99e-4, max 3.79e-3, with 97.66% top-token agreement. The earlier FA2 run without rotation gave a mean of 3.86e-4 and 97.46% agreement. | At 32K, native WMMA reduced plain decode from 31.43 to 27.57 ms/token. Both Q4 and Q5 use chain MTP. Their gfx1100 modules use `ie_attn_pl` for eligible prompt chunks. Set `IE_ATTN_PL=0` to use the previous prompt dispatch. Build with `make -C engine gfx1100-q5`. |
| `--no-cache` | prompt cache on | Every request computes its prompt from scratch (reproducible timing). | Loses the prefix cache: a repeated 5,632-token prompt takes 49 ms instead of ~5 s. |
| `IE_CHUNK=N` (env) | — | Same as `--chunk` when the flag is not given. | — |
| `IE_GEMM_KX=0` (env) | on | Debug: runs prompt GEMMs with the decode arithmetic (`ie_gexp_t`). | Very slow: 95 tok/s prefill. |
| `IE_KV_GROW=0` (env) | grow | Allocates the whole KV array up front. | Holds VRAM for the full `--ctx` from the start. |
| `IE_TS2_MIN=N`, `IE_IQ4_TR8_MIN=N` (env) | 5, 4 | Debug: the fewest verify tokens for the Q6_K/Q4_K `_ts2` kernels and the IQ4_XS `_tr8` kernel (fewer tokens use `_tr8` / `_tr`). The defaults were measured on this model with `IE_VERIFY_BENCH=1`. | Every choice gives bitwise the same results. |
| `IE_SWIGLU1=0`, `IE_MULTI1=0` (env) | on | Debug: one-token gate + up + SwiGLU, and one-token GEMVs of one input (q/k/v, GDN in_proj + beta/alpha), back to separate launches. | The fused launches are bitwise the same and 0.5 ms/token faster. |
| `IE_NORM_FUSE=1` (env) | off | Folds each RMSNorm into the last workgroup of the GEMV before it (129 fewer launches per token). | Slower on this card: 25.45 vs 24.87 ms/token. |
| `IE_MK=1` (env) | on (`1`) | **Persistent megakernel on gfx1100 (added 2026-11-28, launcher default):** replaces ~600 per-step HIP kernel launches with `build-gfx1100/ie_mk.hsaco` (1-token decode, 128 WGs, 192 VGPRs) and `build-gfx1100/ie_mk_mtp.hsaco` (`T=2..IE_MK_TMAX` speculative verify, 96 WGs = 1 WG/CU across all 96 CUs, 224 VGPRs). Both modules fuse lazy GDN state replay, register sliding-window Conv1D and `v_readlane_b32` state sweeps into `ie_gdn1`. Supports `IE_KV_GROW=1` and all quantized/rotated KV modules (`IE_KV_Q8=1`, `IE_KV_Q4=1`, `IE_KV_Q5=1`, `IE_KV_ROT=1`) by flushing piecewise around external attention/KV kernels (`ie_attn_long_fd`, `ie_qkn_rope_kv_rot`). **100% bitwise-identical logits** (`max_diff = 0.000e+00`) and byte-identical greedy output vs `IE_MK=0`. Cuts `T=1` decode by ~0.5-0.8 ms/token (`24.94 -> 23.96-24.41 ms/token`, `40.1 -> 41.0-41.7 tok/s`) and `T=2..4` verify by `0.10-0.35 ms/step`. | Allocates ~60 MB of VRAM for the 4-slot command ring (`mk_cmd`, `mk_bar`, `mk_done`). |
| `IE_MK_TMAX=N` (env) | 4 | Maximum verify batch size `T` routed through `ie_mk_mtp.hsaco` when `IE_MK=1`. At `T <= 4` (`ie_gemv_q5kq8_tr4`), the persistent megakernel beats individual stream launches; at `T >= 5` (e.g. when 4-5 drafts pass `--draft-pmin` or on prompt-lookup steps `T=9..16`), `gpu_verify` automatically dispatches direct stream launches (`ie_gdn1p` + `ie_gemv_q6kq8_ts2` + `ie_gemv_q5kq8_tr8/tr16`). | Raising `IE_MK_TMAX` above 4 (up to 16) works and remains bitwise identical, but `T >= 5` runs faster on the `_tr8`/`_tr16`/`_ts2` stream kernels than on `ie_mk_mtp.hsaco`'s 4-row `_tr4` GEMV loop. |
| `IE_MK_MTP=0\|1\|2\|3` (env) | 3 | Controls where `IE_MK=1` is used during speculative decoding: `3` = verify steps (`T=2..IE_MK_TMAX`) + `T=1` decode; `1` = verify steps + MTP draft steps + `T=1` decode; `2` = MTP draft steps + `T=1` decode; `0` = `T=1` decode only (`gpu_verify` and MTP drafts use stream launches). | Keep `3` (default). |
| `IE_MK_NP=N`, `IE_MK_NP_MTP=N` (env) | 128, 96 | Persistent workgroup count for `ie_mk.hsaco` (decode) and `ie_mk_mtp.hsaco` (verify). At startup `gpu_open` probes co-residency (`128 -> 96 -> 64 -> 32`) via `hipModuleOccupancyMaxActiveBlocksPerMultiprocessor` so `ie_mk_mtp.hsaco` (224 VGPRs, 29.8 KiB LDS) automatically lands on 96 WGs (1 WG/CU across all 96 CUs on RX 7900 XTX). | Setting a count above co-residency capacity will hang at the device grid barrier. Leave at the auto-probed defaults unless testing smaller grids (`64`, `32`). |
| `IE_MK_PF=MB` (env) | 16 | Weight prefetch budget in MiB issued via `s_prefetch_data` during megakernel grid barriers after non-GEMV phases (`0` disables prefetch). | Keep `16`. |
| `IE_MK_JOIN=0\|1`, `IE_MK_FREE=0\|1` (env) | 1, 1 | Debug: `IE_MK_JOIN=1` joins adjacent megakernel phases that need no device grid barrier between them (reducing ~600 phases to ~233 barriers per token); `IE_MK_FREE=1` lets wave 0 spin on the atomic grid barrier while compute waves skip redundant `s_barrier` calls. | Only set `0` to debug phase synchronization. |
| `IE_MK_SKIP=k1,k2,...`, `IE_MK_PROF=1` (env) | off | Debug / profiling for `IE_MK=1`: `IE_MK_SKIP` comma-separated kernel suffixes (e.g. `IE_MK_SKIP=gdn1,rmsnorm_mt`) forces those kernels to flush and run as external HIP launches; `IE_MK_PROF=1` accumulates per-kernel 100 MHz `s_memrealtime` ticks across megakernel phases and prints a breakdown on exit. | `IE_MK_PROF=1` adds minor per-phase clock read overhead. |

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
| `--mmproj FILE` | **Validated 2026-11-29** with the Unsloth `mmproj-BF16.gguf` (same revision as the pinned model): BF16 (GGUF type 30) weights are re-typed to F16 once at load (value-preserving; F16's mantissa is wider than BF16's), so the CPU fallback and the gfx1100 scalar vision kernels (`build-gfx1100/ie_vision_kernels.hsaco`, built by `make gfx1100`) both work. GPU↔CPU cos_sim = 1.000000000; `llama-mtmd-debug` row0 within 0.006. Encode ~130 ms for a 64→256×256 image and ~1.5 s for 1344×768. An opt-in F16 WMMA GEMM path (`IE_VISION_WMMA=1`) reuses the R14 engine + gfx11 bridge for `qkv/out/up/dn/mm.0/mm.2` (cos_sim 0.999999935, GPU↔CPU max diff ~0.02 from F16 activations); profiling shows it does not speed up 1344×768 because the scalar `ie_vis_attn` (hd=72, ~1.1 s of the ~1.4 s) — not the GEMMs — dominates, so a WMMA hd=72 attention kernel is the remaining win. Inkling-2 (`inkling2v`) vision is out of scope: its LLM is not ported. |
| `--lora FILE`, `--dflash FILE` | Exist in the engine but are **not validated on gfx1100**. |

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
| Default (fp16 prompt GEMMs, megakernel, MTP drafts `--draft 5`) | `sh engine/serve-gfx1100.sh` |
| Rotated Q5_1 KV cache (persistent megakernel, `~2.7x` KV capacity) | `IE_KV_Q5=1 IE_KV_ROT=1 sh engine/serve-gfx1100.sh` |
| Plain decoding (no MTP head, ~190 MB less VRAM; megakernel on) | `sh engine/serve-gfx1100.sh --draft 0` |
| Plain decoding without megakernel (opt out) | `IE_MK=0 sh engine/serve-gfx1100.sh --draft 0` |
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

### 2026-11-28: `ie_gdn1p` RDNA3 optimizations and persistent megakernel (`IE_MK=1`)

Two updates landed on 2026-11-28 for `gfx1100`:

1. **`ie_gdn1p` / `ie_gdn1` multi-token Gated DeltaNet optimization (`765957b`):**
   - Overlapped `S_slot_own` (`4 x float4` per thread) global loads with the lazy speculative state copy (`ie_gdn_lazy_step`) so the ~500-cycle VRAM load latency is hidden behind the register copy.
   - Replaced redundant per-token global `conv_state` / `x_in` re-reads in Phase 1 with a 4-tap register sliding window (`c0, c1, c2, c3`), cutting Phase 1 global loads across `T` tokens by `3.3x`.
   - Replaced 32-way strided LDS column accesses (`lds_k`, `lds_v`, `lds_q`, `lds_out`) and the `lds_kk[16][160]` L2-norm scratch array with coalesced `lds_vec[4][128]` staging and wave32 `v_readlane_b32` scalar broadcasts across the two state sweeps (`s00..s03`, `s10..s13`), dropping LDS from `39,552 B` to `29,312 B` (4 WGs/WGP fit) and `ie_gdn1p` register usage from 253 to 220 VGPRs.
   - In standalone 48-layer cold-cache microbenchmarks (`build-gfx1100/bench_gdn1p`, 48x 16 MB state slots = 768 MB cycled), 48-layer `ie_gdn1p` time dropped by **6.5% at `T=2`** (`2.201 -> 2.057 ms`), **13.5% at `T=4`** (`2.573 -> 2.227 ms`), **17.4% at `T=6`** (`2.976 -> 2.459 ms`), and **21.0% at `T=8`** (`3.400 -> 2.687 ms`).

2. **Persistent megakernel port (`ie_mk.hsaco` and `ie_mk_mtp.hsaco`, `a620604`):**
   - Compiled `ie_mk.c` for `gfx1100` (`wave32`, hardware `s_barrier` + `atomic_work_item_fence` across 96 CUs), adding `ie_rmsnorm_mt`, `ie_rmsnorm_f`, `ie_attn_unrot`, `ie_gemv_q5kq8*`, `ie_gemv_iq4xsq8*`, `ie_gemv_q8q8_ts`, `ie_gemv_q8q8_t`, `ie_embed_q8_batch`, and fused lazy-replay `ie_gdn1` to `MK_DECODE` and `MK_MTP`.
   - Enabled piecewise megakernel flushing around external KV/attention kernels so `IE_MK=1` works with `IE_KV_Q5=1`, `IE_KV_Q8=1`, `IE_KV_Q4=1`, `IE_KV_ROT=1`, `IE_KV_GROW=1`, and `ie_attn_long_fd` while producing **100% bitwise-identical logits** (`max_diff = 0.000e+00`) to `IE_MK=0`.

Measured on `Kvark-Sparkle-1.0-27B-Q5_K_M.gguf` (`IE_Q5K_NATIVE=1 IE_KV_Q5=1 IE_KV_ROT=1 IE_EMBED_HOST=0 IE_GEMM_MIN=17 IE_GDN_SPLIT=2`):

#### `IE_VERIFY_BENCH=1` (`ms/step` across 20 iterations, 64-token context)

| Batch size `T` | Before `765957b` (`IE_MK=0`) | After `765957b` (`IE_MK=0`) | With `IE_MK=1` (`IE_MK_TMAX=4`) | Total delta vs baseline | Active path under `IE_MK=1` |
|---:|---:|---:|---:|---:|---|
| `T=1` | 24.94 ms (40.1 tok/s) | 24.83 ms (40.3 tok/s) | **24.41 ms (41.0 tok/s)** | **−0.53 ms (+2.2%)** | `ie_mk.hsaco` (128 WGs) |
| `T=2` | 29.75 ms (67.2 tok/s) | 29.38 ms (68.1 tok/s) | **29.04 ms (68.9 tok/s)** | **−0.71 ms (+2.4%)** | `ie_mk_mtp.hsaco` (96 WGs) |
| `T=3` | 30.89 ms (97.1 tok/s) | 30.28 ms (99.1 tok/s) | **30.08 ms (99.7 tok/s)** | **−0.81 ms (+2.7%)** | `ie_mk_mtp.hsaco` (96 WGs) |
| `T=4` | 32.02 ms (124.9 tok/s) | 31.32 ms (127.7 tok/s) | **31.22 ms (128.1 tok/s)** | **−0.80 ms (+2.6%)** | `ie_mk_mtp.hsaco` (96 WGs) |
| `T=5` | 31.97 ms (156.4 tok/s) | 31.30 ms (159.7 tok/s) | **31.27 ms (159.9 tok/s)** | **−0.70 ms (+2.2%)** | stream (`ie_gdn1p` + `_ts2` + `_tr8`) |
| `T=6` | 32.78 ms (183.0 tok/s) | 31.97 ms (187.7 tok/s) | **31.94 ms (187.9 tok/s)** | **−0.84 ms (+2.6%)** | stream (`ie_gdn1p` + `_ts2` + `_tr8`) |
| `T=7` | 33.78 ms (207.2 tok/s) | 32.91 ms (212.7 tok/s) | **32.92 ms (212.6 tok/s)** | **−0.86 ms (+2.6%)** | stream (`ie_gdn1p` + `_ts2` + `_tr8`) |
| `T=8` | 34.81 ms (229.8 tok/s) | 33.93 ms (235.8 tok/s) | **33.91 ms (235.9 tok/s)** | **−0.90 ms (+2.7%)** | stream (`ie_gdn1p` + `_ts2` + `_tr8`) |
| `T=16` | 48.03 ms (333.1 tok/s) | 46.84 ms (341.6 tok/s) | **46.88 ms (341.3 tok/s)** | **−1.15 ms (+2.5%)** | stream (`ie_gdn1p` + `_ts2` + `_tr16`) |

#### End-to-end `ie-run` and `ie-serve` (`IE_MK=0` vs `IE_MK=1`, greedy, 100% byte-identical outputs)

| Workload | `IE_MK=0` (after `765957b`) | `IE_MK=1` (after `a620604`) | Output agreement |
|---|---:|---:|---|
| `ie-run --n 128 --draft 0` (mean of 3 prompts) | 40.3 tok/s (24.81 ms/tok) | **41.5 tok/s (24.08 ms/tok, +3.0%)** | 3/3 byte-identical |
| `ie-run --n 128 --draft 3 --draft-pmin 0.45` (mean of 3 prompts) | 73.8 tok/s | **74.5 tok/s (+0.9%)** | 3/3 byte-identical (`mtp_steps=167`, `acc=381/501`) |
| `ie-run --n 128 --draft 5 --draft-pmin 0.45` (mean of 3 prompts) | 71.2 tok/s | **71.8 tok/s (+0.8%)** | 3/3 byte-identical (`mtp_steps=170`, `acc=385/554`) |
| `ie-serve --draft 5 --draft-pmin 0.45` (mean of 4x 256-tok chat prompts: Python, C, SQL, prose) | 89.2 tok/s (73.4-109.1) | **89.7 tok/s (73.8-109.3)** | 4/4 byte-identical (1,024 tokens) |

## 7. Validation

```bash
make -C engine -j2 gfx1100-check                                         # WMMA bridges + CPU/GPU logits on tiny models
python3 engine/tools/check_gfx1100.py --model /path/to/MODEL.gguf        # + a temporary server smoke test
IE_MK=1 IE_MK_TMAX=16 python3 engine/tools/check_gfx1100.py             # + megakernel (ie_mk.hsaco + ie_mk_mtp.hsaco) verification
python3 engine/tools/check_gfx1100.py --benchmark --model /path/to/MODEL.gguf   # + sustained decode, long prefill, prefix cache
```

Results and logs go to `engine/build-gfx1100/`. The tiny fixtures don't reach the A2 kernel (their shapes
are too small), so check A2 against `IE_GEMM_A2=0` on the real model with the KLD commands in 4.4.

## 8. Troubleshooting

- **The build stops at the `amdclang ... ie_kernels.c` line with no error message:** the compiler path is
  wrong. Pass `ROCM_PATH=` explicitly and check that `$ROCM_PATH/bin/amdclang` exists.
- **`cannot open build/ie_kernels.hsaco`:** `ie-run` and `ie-serve` default to the RDNA4 module path.
  Pass `--hsaco engine/build-gfx1100/ie_kernels.hsaco` (the launcher does this for you).
- **Kernel ABI error at startup.** The diagnostic names the loaded `.hsaco` and the version the host expects.
  Rebuild the named module and the host from the same sources. For example, `make -C engine gfx1100-q8`
  rebuilds the host, base module and Q8 sibling. Use `gfx1100-q4` or `gfx1100-q5` for those formats.
- **Numbers far from the tables:** check that the GPU is idle (`amd-smi` or `rocm-smi --showuse`) and that
  the launcher environment (4.1) is set. Without `IE_Q5K_NATIVE=1`, the log shows `weights 21580 MB`
  instead of `16989 MB`.
- **Out of VRAM at long context:** the KV cache is mapped as it grows, so a `--ctx` that does not fit only fails when the conversation gets there (`HIP error 2 (out of memory) in H.MemCreate(h, b->kv_chunk, ...)`). fp16 KV costs ~65.5 KB per position on Qwen3.8/Kvark-27B (16 attention layers x 4,096 bytes), q8 ~34.8 KB, Q5_1 ~24.6 KB, 4-bit ~20.5 KB; since 2026-11-27 the engine checks this at startup, right after the `VRAM free after loading` line. When the full `--ctx` fits it prints one line (`gpu: KV cache at the full --ctx ...: fits`). When it does not, it prints a `gpu: WARNING: --ctx N does not fit in VRAM` block: about where generation will stop, the KV bytes per token, what the full context needs against what is free, a `--ctx` that fits, and how many positions the q8_0, Q5_1 and 4-bit modules would hold (with the variables that pick them). It keeps `IE_KV_FIT_MARGIN_MB` (default 64) spare. Checked against real runs (fp16, `--ctx 131072`, 4.25 GB free): it printed 65,536, and prompts of 62,000 and 65,000 tokens ran while 66,000 and 69,000 ran out. Free VRAM moves a little between runs (the compositor), so the limit can move by one 4,096-position step. It is a warning, not a refusal: a long `--ctx` that is never used costs nothing. Use the Q8_0, Q5_1 or 4-bit KV module, a smaller `--chunk`, a smaller GGUF, or close other GPU users.
  The desktop compositor takes some VRAM too.
