# RX 7900 XTX long-context inference handoff

## Resume here

Use the `gfx1100-qwen38-poc` branch. The latest engine change is `a91529a` (after research baseline `dedc80f`).
Experiment 1 (**grouped verification attention + factored single-plane WMMA for Q5_1 and Q4 KV**) is complete and
verified on the RX 7900 XTX. Start next with **Experiment 2: sampled proposals for DFlash2 and the linear MTP path**
(see [Prioritized experiments](#prioritized-experiments)).

This supersedes the [previous KV handoff](2026-11-27-16-02-56-gfx1100-q5-kv-exact-mtp-vram-warning.md) as the starting
point. That file has the detailed implementation history and the established regression commands. The fork
comparison and capacity measurements in the sections below describe the research baseline (`dedc80f`); the
[Q4/Q5 multi-pair follow-up](#follow-up-on-q4q5-multi-pair-verification-and-factored-wmma) records the `a91529a`
measurements on the same prompts.

| Completed in the engine | Commit |
|---|---|
| Q5_1 KV, exact greedy MTP verification across the quantized formats, and a startup VRAM fit report | `5e57cf1`, `8207dee` |
| Fast prompt attention for rotated Q4 and Q5_1 KV | `e3e6daa` |
| Kernel-module ABI checks | `7738735` |
| Native gfx11 WMMA for quantized decode at head dimension 256, including Q8 multi-pair verification | `5c09439` |
| Single-KV-pass multi-pair verification (`ie_attn_long_mp`) and factored single-plane WMMA for Q4 and Q5_1 KV | `a91529a` |

Run from the checkout root to build the main binaries, FP16 module, and all three quantized modules in one command.

```sh
make -C engine -j4 gfx1100-q8 gfx1100-q5 gfx1100-q4
```

The launcher uses FP16 by default. Select Q8 with `IE_KV_Q8=1`, rotated Q5_1 with `IE_KV_Q5=1 IE_KV_ROT=1`, or
rotated Q4 with `IE_KV_Q4=1 IE_KV_ROT=1`. Select one quantized format per run. The selection applies to both K and V.
Use `make -C engine gfx1100-check` for the regression suite. Rebuild the affected quantized modules along with the
base module when changing kernels. An intentional clean rebuild starts with
`make -C engine B=build-gfx1100 clean`, which removes that build directory and `tools/__pycache__` under `engine/`.
[Running guide](../RUNNING_GFX1100.md#42-performance-and-memory-options) ·
[Prior ABI and attention validation](2026-11-27-16-02-56-gfx1100-q5-kv-exact-mtp-vram-warning.md#follow-up-on-kernel-module-compatibility)

## Verified Kvark-Sparkle profile

The following is the measured host-embedding configuration with sampling set per request. Replace `KVARK_GGUF`
with the local path to `Kvark-Sparkle-1.0-27B-Q5_K_M.gguf`. The benchmark used cold prompts and the launcher's
`--draft-pmin 0.45`. The optional `IE_SPEC_TIME=1` reports time for drafting and verification.

```sh
IE_EMBED_HOST=1 IE_KV_Q5=1 IE_KV_ROT=1 IE_SPEC_TIME=1 \
  sh engine/serve-gfx1100.sh "$KVARK_GGUF" \
  --ctx 163840 --chunk 512 --draft 5 --no-cache
```

Omit `--no-cache` for ordinary serving with prompt reuse.

- GPU-resident embeddings gave a startup fit estimate of **135,168 tokens**. Pinned host embeddings freed
  **1.35 GB** and raised free VRAM at startup from **3.57 to 4.92 GB**. Actual prompt and generated tokens both
  count toward context capacity. Check the startup estimate when changing the chunk size, model, or GPU load.
- At **63,851 prompt tokens** and **512 generated tokens**, generation was **51.6 tok/s** with GPU embeddings and
  **51.4 tok/s** with host embeddings. Cold prefill was **916** and **918 tok/s** respectively.
- With host embeddings, **162,892 prompt tokens plus 512 generated tokens** completed in **298 seconds**.
  Prefill took **281.8 seconds** at **578 tok/s** and generation ran at **31.6 tok/s**. Each step emitted
  **1.83 tokens** on average and took **56.10 ms for target verification** and **1.81 ms for drafting**.
  This was a constructed source-code prompt and one seed. It establishes near-full capacity and a performance
  baseline for that prompt. The user's 98,304-token reasoning budget is a normal serving setting. The benchmark
  capped total generation at 512.

[GPU-embedding log](/tmp/gfx1100-fork-research-e6F94H/kvark-q5.log) ·
[Host-embedding log](/tmp/gfx1100-fork-research-e6F94H/kvark-host-deep.log)

## Same-card comparison with the RX 7900 XTX llama.cpp fork

Fork commit `370042ce5d866353f47eecdbfdc656bc4db6a7c0` was built with Vulkan. Both engines used the same cached
`Qwen3.8-27B-UD-Q4_K_XL.gguf` and, for DFlash2, the same `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`. They used Q8 K and V,
512-token prefill chunks, a 34,816-token context limit, and cold coding prompts of exactly 15,992 or 32,119 tokens.
Requests generated 512 tokens with thinking on, temperature 1, top-k 20, top-p 0.95, min-p 0, and neutral penalties.
At 16K the table averages seeds 1234 and 2718. At 32K it uses seed 1234. Matching request settings control the
workload. The engines have different arithmetic and sampling implementations, so sampled continuations can differ.

| Engine and drafter | 16K generation (tok/s) | 32K generation (tok/s) | 32K cold prefill (tok/s) | 32K total (s) |
|---|---:|---:|---:|---:|
| Fork, DFlash2, 4 drafts, rejection sampling | 95.2 | 102.6 | 994 | 37.33 |
| Fork, MTP, up to 3 drafts, rejection sampling | 88.9 | 87.0 | 871 | 42.80 |
| Engine, MTP, launcher default `--draft 5` | 68.9 | 63.7 | 1,152 | 35.92 |
| Engine, DFlash2, 4 drafts in a chain | 67.8 | 62.1 | 1,143 | 36.36 |

- At 32K the fork with DFlash2 trades roughly 4.4 seconds of extra cold prefill for faster generation. The
  measured rates imply a crossover around **745 generated tokens** on that prompt. Treat it as an estimate
  for this workload.
- At 16K, engine MTP and fork DFlash2 each emitted roughly 2.7–2.8 tokens per step. Dividing emitted tokens per
  step by generation throughput gives roughly **40 ms per step for our MTP path and 29 ms for fork DFlash2**.
  This includes the drafter and the verifier. It motivates profiling the target-model pass before increasing draft width.
- On the fork, switching from exact matching to rejection sampling with DFlash2 raised the 16K mean from
  **84.0 to 95.2 tok/s**, up **14.2%** and **12.5%** on the two seeds. Full draft vocabulary with rejection
  sampling averaged **98.0 tok/s** versus **95.2** with 65,536 rows. Evidence for the vocabulary change is
  limited to those two trials. The full-vocabulary 4K warm-up touched **110.1 tok/s** over 64 output tokens.
- On our 32K Q4_K_XL prompt, `IE_MTP_TREE=0` changed Q8 MTP from **2.71 to 2.18 tokens per step** while
  generation stayed at **63.7 tok/s**. Rotated Q5 on the same target ran at **56.0 tok/s**, **1,129 tok/s
  prefill**, and **1.99 tokens per step**. Cache format changes the logits and can change acceptance.
- The fork's published sweep used an earlier commit (`8a0b44bdd`), UD-Q4_K_M target, and 1,024 generated tokens.
  It reports **87.4, 88.8, 93.2, 89.8 and 69.1 tok/s** at 16K, 32K, 48K, 64K and 128K. It also reports
  **106 tok/s at 16K** with IQ3_S. Our earlier **103.3 tok/s** is from short greedy chat prompts. Use the
  same-card table as the sampled Q4_K_XL baseline and the Kvark run as the long-context Q5 baseline.
- At the end of the 32K DFlash2 request, card-wide VRAM use was **18,923 MiB** for the fork and **23,152 MiB**
  for our engine. The backends have different allocation strategies. The engine also loads the model's
  built-in MTP head in this configuration even with `IE_DFLASH_AUTO=0`. If DFlash2 becomes a candidate
  for deep contexts, profile those allocations and test the capacity on the actual target model.

[Local raw results](/tmp/gfx1100-fork-research-e6F94H/results.jsonl) ·
[Fork depth benchmark](https://github.com/vansh-visariya/rx7900-xtx/blob/master/docs/rdna3/BENCHMARKS.md) ·
[Fork README](https://github.com/vansh-visariya/rx7900-xtx/blob/master/README.md) ·
[Short greedy benchmark](../RUNNING_GFX1100.md#server-by-configuration)

### Reproduction details

The temporary [runner](/tmp/gfx1100-fork-research-e6F94H/research.py) and
[chat messages](/tmp/gfx1100-fork-research-e6F94H/prompts.json) may expire. The runner expects the fork's
`docs/rdna3/depth_bench.py` in the working tree. The local `../llama.cpp` repository contains the pinned commit
and the benchmark binary under `build-vk-vansh-visariya-rx7900-xtx/bin/`. Use a separate worktree at the pinned
commit if the active checkout is on another branch and point the runner's `ll` and `binary` paths accordingly.
Recreate prompts using the script's `corpus("89be5cc8a")` and `TASKS["explain"]`. The user message contains
`Session d{depth}s{seed}.`, then `Here are source files from the project:`, a source prefix, and the task,
with a blank line between each part. Trim the source prefix using the fork's `/apply-template` and
`/tokenize` endpoints and send the same messages to both `/v1/chat/completions` endpoints. The near-capacity
run joined the 64K, 32K and 64K source prefixes and the first 85% of the 4K prefix, then appended the task.
Set `max_tokens=512`, `cache_prompt=false`, `timings_per_token=true` and
`chat_template_kwargs.enable_thinking=true`. Warm each server on a separate ~4K prompt with 64 output tokens.
Get prefill and generation rates from the fork's `timings` and our engine's `usage`, and use cold wall-clock
request time to compare total latency. For new experiments, collect tokens per verify step, draft and
verify time, and VRAM at the same filled depth.

- Fork server uses `llama serve` in the existing Vulkan build. Apply the published DFlash2 flags with
  `-c 34816 --cache-ram 0 --ctx-checkpoints 3 -b 512 -ub 512 --parallel 1 --reasoning on`.
  Keep `--spec-accept rejection -bs --spec-draft-vocab 65536` for the main run. Use
  `--spec-type draft-mtp --spec-draft-n-max 3` for MTP. For the two DFlash2 comparisons, independently vary
  `--spec-accept exact` and `--spec-draft-vocab 0`, with the other settings at baseline.
- Engine server uses `IE_KV_Q8=1 IE_KV_ROT=0` with the launcher and
  `--ctx 34816 --no-cache --chunk 512 --draft 5`. For the isolated DFlash2 run add `--dflash FILE` and
  `IE_DFLASH_N=4 IE_DFLASH_AUTO=0 IE_DFLASH_TREE=0 IE_DFLASH_PMIN=0 IE_LOOKUP=0`. Use the Kvark profile above
  and the same sampling for the production-relevant Q5 baseline.

## Follow-up on Q4/Q5 multi-pair verification and factored WMMA (`a91529a`)

Experiment 1 is implemented for both **Q5_1** and **Q4** KV caches at head dimension 256 in
[ie_attn_long_q4.inc](../engine/kernels/ie_attn_long_q4.inc) and
[ie_attn_long_mp_q4.inc](../engine/kernels/ie_attn_long_mp_q4.inc), wired into
[ie_kernels.c](../engine/kernels/ie_kernels.c), [hip.c](../engine/src/hip.c), and
[attn_long_bench.py](../engine/tools/attn_long_bench.py) (`--mp` now accepts `--q4` and `--q5`).

- **Factored single-plane affine `(q, d, m)` WMMA (`ie_attn_long` and `ie_attn_long_mp`)**: Unpacks unsigned 4-bit
  and 5-bit integers `q in [0, 31]` directly to exact FP16 (`(0x6400 | q) - 1024.0h`), cutting WMMAs from 96 to 64
  per split and halving V^T LDS scratch (2 planes → 1). In `K Q^T`, `d` and `m * sum(Q_blk)` are applied in FP32
  per 32-dim block (with fixed binary-tree `qsum` so `ie_attn_long` and `ie_attn_long_mp` stay bitwise identical).
  In `P V`, per-key `vd` uses power-of-2 wave-exponent scaling and the scalar bias `sum P * vm` accumulates per pair
  across `kt = 0..7` and is added once when writing split partials. Preserves `AL_VZQ` (`q = d = m = 0` on masked
  boundary keys), native gfx11 WMMA row mapping (`al_acc_row`), and the rotated `ie_attn_unrot` epilogue.
- **Multi-pair-group kernel (`ie_attn_long_mp`, `npg = 2..3`)**: Streams Q in two 128-dim halves (`blocks 0..3`,
  `4..7`) into `mp_lds` so each K block is unpacked/permuted once across all active pair groups, and pipelines V
  through a 2-pass 16×16 LDS transpose while leaving `vd`/`vm` in LDS until pre-WMMA. Linear Q4/Q5 dispatch is
  enabled in `hip.c` (`b->kvq4 && !trp`), with Q8 Saluki multi-pair paths explicitly gated on `b->kvq8`.
- **Resources (gfx1100)**:
  - `ie_kernels_q5.hsaco`: `ie_attn_long` 19,008 B LDS / 153 VGPR / 0 scratch / 0 spills (4 WGs/WGP);
    `ie_attn_long_mp` 32,448 B LDS / 192 VGPR / 0 scratch / 0 spills (**4 WGs/WGP**).
  - `ie_kernels_q4.hsaco`: `ie_attn_long` 19,008 B LDS / 145 VGPR / 0 scratch / 0 spills (4 WGs/WGP);
    `ie_attn_long_mp` 32,448 B LDS / 190 VGPR / 0 scratch / 0 spills (**4 WGs/WGP**).
  - gfx1201 cross-build: `ie_attn_long_mp` 32,448 B LDS / 150 VGPR (Q5) and 148 VGPR (Q4), 0 spills.

Fixed-input kernel timings (`attn_long_bench.py`, RX 7900 XTX):

| Format & case | Baseline (µs/layer) | `a91529a` (µs/layer) | Change |
|---|---:|---:|---:|
| Q5_1, 32K, `T=1`, gate+oq | 235.0 | **173.1** | -26.3% |
| Q4, 32K, `T=1`, gate+oq | 193.0 | **133.2** | -31.0% |
| Q5_1, 32K, `T=6`, gate+oq (`--mp`) | 563.0 (533.7 re-meas.) | **325.5** | -42.2% (faster than Q8's 332.8) |
| Q4, 32K, `T=6`, gate+oq (`--mp`) | 521.0 (500.8 re-meas.) | **308.6** | -40.8% |
| Q5_1, 32K, `T=6`, rotated (no gate/oq) | 541.6 | **298.2** | -44.9% |
| Q5_1, 64K, `T=6`, rotated (no gate/oq) | 1,058.8 | **594.8** | -43.8% |
| Q5_1, 163K, `T=6`, rotated (no gate/oq) | 2,547.7 | **1,383.2** | -45.7% |

Server generation on the exact cached prompts from `prompts.json` (`IE_KV_Q5=1 IE_KV_ROT=1`, `--chunk 512 --draft 5 --no-cache`, temp 1, seed 1234, 512 output tokens, thinking on):

| Model & prompt depth | Verify ms/step (before → after) | Generation tok/s (before → after) | Tokens/step (before → after) |
|---|---:|---:|---:|
| Qwen3.8-27B Q4_K_XL, 32,119 | — → **31.66 ms** | 56.0 → **65.0 tok/s** (+16.1%) | 1.99 → 2.19 |
| Kvark-Sparkle Q5_K_M (`IE_EMBED_HOST=1`), 32,119 | 34.56 → **32.91 ms** (-4.8%) | 55.3 → **60.9 tok/s** (+10.1%) | 2.02 → 2.12 |
| Kvark-Sparkle Q5_K_M (`IE_EMBED_HOST=1`), 63,851 | 39.56 → **35.58 ms** (-10.1%) | 51.4 → **54.0 tok/s** (+5.1%) | 2.13 → 2.02 |
| Kvark-Sparkle Q5_K_M (`IE_EMBED_HOST=1`), 162,892 | 56.10 → **46.39 ms** (-17.3%) | 31.6 → **35.4 tok/s** (+12.0%) | 1.83 → 1.71 |

Verification:
- Direct bitwise checks (`attn_long_bench.py --mp --check --pos 15,127,128,1022,3001 --T 2,3,4,6,8 --dist peaked`,
  both `--gate --oq` and without): all `T=1` and split-chunk comparisons `bitwise equal: True` for Q5_1, Q4, and Q8
  (including `--check-tree` on Q8). Float64 relative error dropped ~4× (e.g., `1.65e-5` → `3.90e-6` at `pos=3001, T=8`).
- `make -C engine gfx1100-check`: `validation passed`.
- Paired greedy `--draft 0` vs `--draft 5` (`Qwen3.8-27B-UD-Q4_K_XL`, `IE_KV_ROT=1 IE_ATTN_LONG_MIN=1`, 4K coding
  prompt + chat prompts): **6/6 byte-identical** for rotated Q5_1 and **4/4 byte-identical** for rotated Q4, with
  `atl_mp:` dispatch confirmed via `IE_DBG_ATL=10`.

## Prioritized experiments

1. ~~**Reuse K and V across verify tokens with rotated Q5_1.**~~ **Done (`a91529a`).** Implemented for both Q5_1 and
   Q4 along with factored single-plane `(q, d, m)` WMMA; see the follow-up section above.
2. **Bring sampled proposals to DFlash2 and the linear MTP path.** The existing MTP tree can store a
   stochastic proposal distribution. The DFlash2 selector and linear MTP currently produce deterministic
   proposals. Have `df_draft` sample from the scores conditioned on the chosen predecessor, including the
   selector's score adjustment and any truncation. Pass the exact sparse proposal probabilities to
   `spec_rej_step`, which already supports stochastic proposals and samples the residual target distribution.
   Handle lookup substitutions according to how they were chosen. Test joint output probabilities on small
   distributions, including sampler state and reasoning-budget transitions, and preserve greedy behavior.
   Compare tokens per step and total speed at temperature 1. Evaluate Kvark's own MTP path directly. The
   Qwen3.8 DFlash2 drafter's acceptance with Kvark is unmeasured. Consider block verification after tokenwise
   sampling works. The fork's offline IQ3_S analysis estimated **+1.6% tokens per cycle** for block verification
   and **+2.7%** with draft nucleus sampling as well.
   [Engine generation code](../engine/src/gen.c) ·
   [Fork tokenwise rejection](https://github.com/vansh-visariya/rx7900-xtx/commit/c545f3dc554c70e717dff239a7f101d6c3563b61) ·
   [Fork block verification](https://github.com/vansh-visariya/rx7900-xtx/commit/121eb1995e8333f5bc0e0613ec437812fe3113d0)
3. **Profile and shorten the target-model pass.** Profile by operation and verify width with both Q4_K_XL
   and Kvark Q5_K_M. Start on the 5120 × 6144 Q5_K and Q6_K projections, measured at 478 and 389 GB/s
   respectively in an earlier verify profile. Compare small-batch shapes at two through six tokens before
   considering a dedicated grid or split-K. The fork unpacks quantized weights once per batch and fuses
   several matvec epilogues. Our batched GEMVs already reuse unpacked weights, and we already run GDN
   rollback by replay and return GPU top-k candidates. Evaluate remaining multi-token fusions, such as
   GDN input projection with beta and alpha, on measured shapes. The prior estimate for launch fusion was
   roughly **0.8–1.0 ms per 37 ms step**. Graphics-queue tuning in the fork is Vulkan-specific. Earlier
   HIP graph and generic RMSNorm fusion experiments already have results in the prior notes.
   [Projection profile](2026-11-27-01-30-00-gfx1100-verify-gemv-a2-all-kinds.md#where-time-goes-now) ·
   [Verify timings and fusion estimate](2026-11-27-11-04-57-gfx1100-exact-mtp-draft-default.md#where-an-mtp-steps-time-goes-ie_spec_time1-code-prompt) ·
   [Prior kernel experiments](2026-11-27-gfx1100-a2-default-native-attn-occupancy.md#negative-results-today-dont-redo) ·
   [Fork optimization notes](https://github.com/vansh-visariya/rx7900-xtx/blob/master/docs/rdna3/OPTIMIZATIONS.md)
4. **Test KV range splitting for long prompt attention.** `ie_attn_pl` currently dispatches one workgroup per
   KV head and 16-token query tile. Tune split count using that geometry and the observed occupancy on gfx1100.
   Include the partial-softmax reduction cost, causal fidelity, and the larger scratch footprint in the comparison.
   Try 512- and 1,024-token chunks where they fit. The fork measured **+2.1% end-to-end prefill at 64K** and
   **+3.6% at 128K** with its own layout. Compare end-to-end time on rotated Q5 before adopting the split.
   [Prompt kernel](../engine/kernels/ie_attn_pl.inc) ·
   [Fork split-K experiment](https://github.com/vansh-visariya/rx7900-xtx/commit/4f8da63d092f83000fa92ff8fe311b843121fc1b)

Consider tree verification with rotated Q5 after the linear kernel. `gpu_tree_ok` currently excludes rotated
KV and Q4/Q5 on Qwen3.5/3.8. Supporting a tree needs ancestor visibility in the quantized kernel, correct
rotation on output, and the same causal masking guarantees as the linear path. Use a compacted ancestor-path
reference and measure tokens per second. The 32K Q8 tree experiment shows how a higher acceptance rate can be
offset by longer verification. [Backend implementation](../engine/src/hip.c) ·
[Tree regression method](2026-11-27-16-02-56-gfx1100-q5-kv-exact-mtp-vram-warning.md#follow-up-on-quantized-decode)

## Open items from the KV handoff

- **Independent K and V formats.** Q8_0 K with Q5_1 V is a candidate for a quality/capacity tradeoff. The
  29 KiB per token estimate is for the 16 target attention layers. Include the MTP KV layer and allocation
  rounding when sizing the full runtime. Compare quality, throughput, and VRAM against uniform Q8 and rotated Q5.
- **Validate head dimension 128 for Q5.** Use a Qwen3 model with rotation disabled. Follow the existing KLD
  recipe and compare chunked attention with single-token attention.
- **Optional gfx12/Windows Q5 packaging.** The current gfx1100 performance work takes priority.

[Prior open work and code pointers](2026-11-27-16-02-56-gfx1100-q5-kv-exact-mtp-vram-warning.md#resume-here) ·
[KV quality measurement recipe](2026-11-27-14-31-48-gfx1100-kv-quant.md#how-to-measure-the-scratch-scripts-may-be-gone)

## Suggested skills

- `.claude/skills/handoff/SKILL.md` when handing off the next implementation and benchmark results.
