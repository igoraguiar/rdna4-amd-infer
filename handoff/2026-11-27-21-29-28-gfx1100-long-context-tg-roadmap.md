# RX 7900 XTX Long-Context & High-TG Inference Handoff

## Resume here

Use the `gfx1100-qwen38-poc` branch in `/home/igor/opt/rdna4-amd-infer`. HEAD is `2d4f2ca` (latest engine code change: `a91529a`, after research baseline `dedc80f`).

This supersedes [2026-11-27-18-51-03-gfx1100-long-context-inference.md](2026-11-27-18-51-03-gfx1100-long-context-inference.md) as the active starting point. That file preserves the full `dedc80f` → `a91529a` benchmark methodology and reproduction script details; [2026-11-27-16-02-56-gfx1100-q5-kv-exact-mtp-vram-warning.md](2026-11-27-16-02-56-gfx1100-q5-kv-exact-mtp-vram-warning.md) preserves the KV implementation history and established regression commands.

**Start next with Tier 1 of the [Prioritized roadmap](#prioritized-roadmap):**
- **Fastest low-risk TG win (host-only, `engine/src/gen.c`):** **Item 2 — Stochastic proposals + lossless rejection + block verification + draft nucleus** (+13% to +25% tok/s at `temp > 0`).
- **Largest GPU step-time win (kernel, `engine/kernels/`):** **Item 1 — Flash-Decoding persistent-split verify attention** (−3.3 ms/step @ 32K, −6.6 ms/step @ 64K, **−15.0 ms/step @ 163K**).

### Completed engine milestones (through `a91529a`)

| Completed in the engine | Commit |
|---|---|
| Q5_1 KV, exact greedy MTP verification across quantized formats (`AL_VZQ`), startup VRAM fit report | `5e57cf1`, `8207dee` |
| Fast prompt attention (`ie_attn_pl`) for rotated Q4 and Q5_1 KV | `e3e6daa` |
| Kernel-module ABI checks (`ie_kernel_abi_version`) | `7738735` |
| Native gfx11 WMMA for quantized decode at head dimension 256, including Q8 multi-pair verification | `5c09439` |
| Single-KV-pass multi-pair verification (`ie_attn_long_mp`) and factored single-plane WMMA for Q4 and Q5_1 KV | `a91529a` |

### Build and regression commands

Run from the checkout root to build the host binaries, FP16 module, and all three quantized KV modules together (always rebuild affected quantized modules when editing kernels):

```sh
make -C engine -j4 gfx1100-q8 gfx1100-q5 gfx1100-q4
```

- Regression suite: `make -C engine gfx1100-check`
- Clean rebuild: `make -C engine B=build-gfx1100 clean`
- KV format selection (launcher defaults to FP16): `IE_KV_Q8=1`, `IE_KV_Q5=1 IE_KV_ROT=1`, or `IE_KV_Q4=1 IE_KV_ROT=1` (one format per run; applies to both K and V).
- Reference guides: [RUNNING_GFX1100.md](../RUNNING_GFX1100.md#42-performance-and-memory-options) · [Prior ABI & attention validation](2026-11-27-16-02-56-gfx1100-q5-kv-exact-mtp-vram-warning.md#follow-up-on-kernel-module-compatibility)

---

## Current Baselines & Same-Card Fork Dissection

### Verified Kvark-Sparkle Q5_K_M production profile (`a91529a`)

```sh
IE_EMBED_HOST=1 IE_KV_Q5=1 IE_KV_ROT=1 IE_SPEC_TIME=1 \
  sh engine/serve-gfx1100.sh "$KVARK_GGUF" \
  --ctx 163840 --chunk 512 --draft 5 --no-cache
```

*(Omit `--no-cache` for ordinary serving with prompt reuse. `IE_EMBED_HOST=1` frees 1.35 GB VRAM and raises startup fit from 135,168 to ~188,416 tokens.)*

Server generation on the cached coding prompts (`temp=1.0, top_k=20, top_p=0.95`, seed 1234, 512 output tokens, thinking on):

| Model & prompt depth | Verify ms/step (`dedc80f` → `a91529a`) | Generation tok/s (`dedc80f` → `a91529a`) | Tokens/step | Cold prefill (tok/s) |
|---|---:|---:|---:|---:|
| Qwen3.8-27B Q4_K_XL (Q5_1 rot), 32,119 | — → **31.66 ms** | 56.0 → **65.0 tok/s** (+16.1%) | 2.19 | ~1,129 |
| Kvark-Sparkle Q5_K_M (`IE_EMBED_HOST=1`), 32,119 | 34.56 → **32.91 ms** (-4.8%) | 55.3 → **60.9 tok/s** (+10.1%) | 2.12 | ~1,128 |
| Kvark-Sparkle Q5_K_M (`IE_EMBED_HOST=1`), 63,851 | 39.56 → **35.58 ms** (-10.1%) | 51.4 → **54.0 tok/s** (+5.1%) | 2.02 | ~918 |
| Kvark-Sparkle Q5_K_M (`IE_EMBED_HOST=1`), 162,892 | 56.10 → **46.39 ms** (-17.3%) | 31.6 → **35.4 tok/s** (+12.0%) | 1.71 | ~578 (281.8 s) |

### Same-card comparison with `vansh-visariya/rx7900-xtx` (`370042ce5`)

Both engines ran on the same RX 7900 XTX with `Qwen3.8-27B-UD-Q4_K_XL.gguf`, `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`, `Q8_0` KV, 512-token chunks, `ctx=34816`, `temp=1.0, top_k=20, top_p=0.95`, thinking on, 512 generated tokens (32K prompt = 32,119 tokens, seed 1234; see [Reproduction details](2026-11-27-18-51-03-gfx1100-long-context-inference.md#reproduction-details) and `/tmp/gfx1100-fork-research-e6F94H/results.jsonl`):

| Configuration (32K prompt, Q8_0 KV) | TG (tok/s) | Tokens/step | **Total ms/step** | Cold prefill (tok/s) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| **Fork DFlash2** (`n=4`, rejection, 65K vocab) | **102.6** | **3.05** | **29.6 ms** | 994 | 18,923 |
| **Fork MTP** (`n=3`, rejection, 65K vocab) | **87.0** | **2.70** | **31.0 ms** | 871 | 18,271 |
| **Our Engine DFlash2** (`n=4`, exact match) | 62.1 | 2.42 | **39.0 ms** | **1,143** | 23,152 |
| **Our Engine MTP** (Q8 chain `IE_MTP_TREE=0`) | 63.7 | 2.18 | **34.2 ms** | **1,152** | 21,420 |
| **Our Engine MTP** (Q8 tree default) | 63.7 | 2.71 | **42.5 ms** | **1,152** | 21,452 |

*(Fork 4K warmup with full draft vocab + rejection reached **110.1 tok/s** over 64 tokens at 3.47 tok/step. Our engine already **beats the fork by +16% to +32% on prefill** via `ie_gemm_a5`.)*

**Key structural takeaway:** The TG gap (`62–65 → 102+ tok/s`) is the product of **two independent multipliers**:
1. **Acceptance (`tokens/step`):** `2.18–2.42 → 2.70–3.05+` (**+20% to +30%**) from stochastic proposals + lossless rejection / block verification.
2. **Step latency (`ms/step`):** `39.0 ms → 29.6 ms` (**−9.4 ms/step** at 32K for identical DFlash2 `T=5`, widening to **~15+ ms/step** at 163K).

---

## Audit Findings: Exact Root Causes of the Latency, Spill & VRAM Gaps

### 1. Verify attention (`ie_attn_long_mp`) is 2.4×–2.7× slower than the fork's `flash_attn_cm1_gqa.comp`

Even after `a91529a`, same-card RX 7900 XTX kernel timings show a massive gap:

| Context depth | Fork `flash_attn_cm1_gqa.comp` (5 tok, Q8_0, `be049893c`) | Our `ie_attn_long_mp` (6 tok, Q8_0) | Our `ie_attn_long_mp` (6 tok, Q5_1 rot) | 16-layer delta (ours vs fork) |
|---|---:|---:|---:|---:|
| **16K** | **68.1 µs/layer** (1.09 ms) | — | — | — |
| **32K** | **~125 µs/layer** (~2.00 ms) | 332.8 µs/layer (5.32 ms) | 298.2 µs/layer (4.77 ms) | **+2.8 to +3.3 ms/step** |
| **64K** | **240.7 µs/layer** (3.85 ms, **592 GB/s**) | — | 594.8 µs/layer (9.52 ms, **169 GB/s**) | **+5.7 to +6.6 ms/step** |
| **128K** | **451.2 µs/layer** (7.22 ms) | — | — | — |
| **163K** | **~575 µs/layer** (~9.2 ms est. Q8; **~7.1 ms** at Q5 size) | — | **1,383.2 µs/layer (22.13 ms)** | **+13 to +15 ms/step** |

**Verified root causes in [ie_attn_long_mp_q8.inc](../engine/kernels/ie_attn_long_mp_q8.inc) & [ie_attn_long_mp_q4.inc](../engine/kernels/ie_attn_long_mp_q4.inc):**
- **Tiny split size (`AL_CH = 128` keys/WG, [ie_kernels.c:4022](../engine/kernels/ie_kernels.c#L4022)):** Launches 1,024 WGs at 32K and 5,120 WGs at 163K. Every 128-key WG reloads `Q` from global memory, writes a full 260-float partial per `(token, head)` to `part`, and reads it back in a two-level atomic merge.
  - At 32K (`T=6`, 144 pairs): `part` write+read = **76 MB/layer** vs Q5_1 KV = **50 MB/layer** (**1.5× the KV cache**).
  - At 163K (`T=6`, 144 pairs): `part` write+read + level-2 merge = **~437 MB/layer** vs Q5_1 KV = **256 MB/layer** (**1.7× the KV cache**).
  - At 163K Kvark, `ie_attn_long_mp` consumes **22.13 ms of the 46.39 ms verify step (48%!)**.
- **Double-plane FP16 (`hi + lo`) on `Q` and `P`:** Doubles WMMA count (4 WMMAs per 32-dim block instead of 2) and doubles `mp_lds` usage. Both `flash_attn_cm1_gqa.comp` and our own `ie_attn_pl` use single-plane FP16 operands with FP32 accumulators.
- **Serial LDS stalls:** `mp_q4_vprep` / `mp_q8_vprep` issues 4 `IE_WAIT_LDS` (`s_waitcnt lgkmcnt(0)`) stalls per 16-key tile (32 per 128-key split), whereas `flash_attn_cm1_gqa.comp` (`be049893c`) pipelines V+mask loads at loop start, issues raw next-K loads right after `S`, and packs transposed `V^T` in one pass.

### 2. ELF resource audit of `engine/build-gfx1100/ie_kernels_q5.hsaco` (`llvm-readobj --notes`)

| Kernel | VGPR | SGPR | LDS (B) | Scratch (B) | Spills | w/SIMD | Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| `ie_attn_pl` | 240 | 60 | 32,768 | **192** | **47** | 6 | **47 VGPR spills!** `PL_D=3` (144 VGPRs in `pl_slot`) exceeds `waves_per_eu(6, 6)` cap |
| `ie_gdn1p` | **253** | 63 | 39,552 | 0 | 0 | 6 | Launches **`nv=48` WGs on 96 CUs** (50% GPU idle!) due to `st[64]`/thread |
| `ie_gemv_q6kq8_tr8` | **253** | 33 | 0 | 0 | 0 | 6 | Launches only **`5120/64 = 80` WGs on 96 CUs** (16 CUs idle!) for 5120-row shapes |
| `ie_gemv_q6kq8_ts2` | 185 | 24 | 0 | 0 | 0 | 8 | 160 WGs on 96 CUs (33% tail waste) AND **missing `TR_TB` batched activation loads** |
| `ie_gemv_q5kq8_tr4` / `_tr8` | 101 / 149 | 49 / 61 | 0 | 0 | 0 | 14 / 10 | Healthy occupancy; 5120×6144 bandwidth (478 GB/s) limited by grid/split-K shape |
| `ie_attn_long_mp` | 192 | 68 | 32,448 | 0 | 0 | 8 | 4 WGs/WGP; bottleneck is `AL_CH=128` `part` traffic + double-plane WMMAs (above) |
| `ie_gemm_a5` | 240 | 72 | 40,960 | 0 | 0 | 6 | 3 WGs/WGP, 0 spills (already beats fork prefill) |

### 3. Unfused `T = 2..8` verify launches (~256 extra launches/step)

In [hip.c:9556-9566](../engine/src/hip.c#L9556-L9566), `ie_gemv_swiglu1` and `ie_gemv_multi1` are strictly gated on `T == 1u`. During every speculative verify step (`T = 2..8`), Qwen3.8-27B / Kvark Q5_K_M falls back to separate launches:
- 64 FFN layers: `gate` + `up` + `ie_swiglu` = 128 extra launches + ~45 MB extra FP32 SwiGLU round-trip (only `OP_GEMV_Q4K` has `ie_gemv_q4k_swiglu`, which does not cover Q5_K/IQ4_XS/Q6_K).
- 48 GDN layers: `in_proj` + `beta` + `alpha` = 96 extra launches (tiny 48-row Q8 GEMVs underfilling 96 CUs).
- 16 Attention layers: `q` + `k` + `v` = 32 extra launches.

### 4. DFlash2 VRAM bugs (~1.1 GB wasted) & pipeline overhead

Explains why `engine-df` used **23,152 MiB** vs fork's **18,923 MiB** at 32K:
- **Bug 1 (`graph_cap_logits`, [model.c:2530-2534](../engine/src/model.c#L2530-L2534)):** Caps `g->logits` and `g->mtp_logits` to 16 rows, **omitting `g->df_logits`**. This allocates `248,320 × 4 × g->T` = **508.6 MB** at `--chunk 512` (or **1.02 GB** at `--chunk 1024`) instead of 15.9 MB — directly matching `engine-df.log`'s arena jump (`148 MB → 712 MB`).
- **Bug 2 (MTP head still loaded):** Even with `IE_DFLASH_AUTO=0`, `blk.64` (350.9 MB) + `out_draft` (110.1 MB) = **461 MB** remain in VRAM.
- **Bug 3 (`dfk`/`dfv` precision, [hip.c:3482](../engine/src/hip.c#L3482)):** DFlash KV ring is FP32 (85.2 MB) instead of FP16 (42.6 MB).
- **Draft head & sync overhead:** `model_make_df_head` ([model.c:2164](../engine/src/model.c#L2164)) skips the 65K shortlist for DFlash2 (`m->df->has_sel`), so `df_logits` reads the full 248K-row Q6_K `m->out` (~1.04 GB/step); `df_ctx` runs synchronously at the start of the next step instead of behind target verify; `df_draft` calls `malloc`/`free` 3× per step.

### 5. Unique HIP advantage over Vulkan: Persistent Megakernel (`ie_mk.c`)

The fork saves **−1.2 to −1.4 ms/step** via RADV's graphics queue (`0db9b4bc0`) + command-buffer replay (`89b508138`). On HIP, HIP graphs still hit a ~2.6–3.3 µs/launch hardware floor (`~650–800 launches ≈ 2.0–2.6 ms/step`). Our codebase **already has** a cooperative persistent megakernel ([ie_mk.c](../engine/kernels/ie_mk.c)) with GPU-side grid barriers and `mk_grid_sync_pf` next-GEMV weight prefetching. It is disabled on gfx1100 (`IE_MK=0` in [serve-gfx1100.sh:33](../engine/serve-gfx1100.sh#L33)) only because `MK_MTP` ([Makefile:138](../engine/Makefile#L138)) was configured for gfx1201 and does not yet include `ie_gemv_q5kq8_tr4/tr8`, `ie_gemv_iq4xsq8_tr8`, `ie_rmsnorm_mt`, and `ie_gdn1p`.

---

## Prioritized Roadmap

### Tier 1 — Highest Impact (Target: 95–115+ tok/s @ 32K, 55–65+ tok/s @ 163K)

1. **Flash-Decoding persistent-split verify attention (Q5_1, Q4, Q8_0)** *(inspired by `flash_attn_cm1_gqa.comp` + `be049893c`)*
   - **Design:** Replace 128-key `ie_attn_long_mp` splits with a persistent split-K loop (`~16–32` splits per KV head = `64–128` WGs total, looping over `1K–4K` keys/WG). Keep `O` in FP32 WMMA accumulators across the split with online softmax rescaling, load `Q` once per WG, use single-plane FP16 `Q`/`P` (matching `ie_attn_pl` & fork precision), pipeline V loads with `S` and next-K loads after `S`, and merge the tiny 16–32 split partials in a lightweight final reduction (zero per-128-key atomics, **40×–50× less `part` traffic**).
   - **Exactness gate:** Use deterministic fixed split boundaries (independent of `T` on interior splits) + `AL_VZQ` zeroing of masked V rows on the single tail block so greedy `--draft 5` remains **byte-identical** to `--draft 0`. Validate via `attn_long_bench.py --mp --check` (float64 error & KLD against FP16/FP32 ref) and paired greedy 12-prompt identity check.
   - **Code pointers:** [ie_attn_long_mp_q4.inc](../engine/kernels/ie_attn_long_mp_q4.inc) · [ie_attn_long_mp_q8.inc](../engine/kernels/ie_attn_long_mp_q8.inc) · [hip.c](../engine/src/hip.c) · [Fork commit `be049893c`](https://github.com/vansh-visariya/rx7900-xtx/commit/be049893c)
   - **Expected gain:** **−3.3 ms/step @ 32K**, **−6.6 ms/step @ 64K**, **−15.0 ms/step @ 163K** (**+45–50% TG at 163K**).

2. **Stochastic proposals + lossless rejection + block verification + draft nucleus** *(expands prior Experiment 2; fork `c545f3dc5` + `121eb1995`)*
   - **Design:**
     - Have `df_draft` ([gen.c:767](../engine/src/gen.c#L767)) and the linear MTP chain ([gen.c:2060-2155](../engine/src/gen.c#L2060-L2155)) sample conditioned on the chosen predecessor (including selector adjustment and any truncation), populating exact sparse `qnode` for `spec_rej_step` ([gen.c:1519](../engine/src/gen.c#L1519)). Handle lookup substitutions as point-mass (`qnode[j].n = 0`).
     - Add **Block Verification** (Sun et al. 2024, Alg. 2, `--spec-accept block`) and **Draft Nucleus Sampling** (`--spec-draft-top-p`): fork measured **+1.6%** for block verification and **+2.7%** with draft nucleus on top of tokenwise rejection at ~0 ms GPU cost.
   - **Verification gate:** Exact joint-distribution unit test on toy distributions (like fork's `test-spec-rejection.cpp`), sampler state / DRY / reasoning-budget transitions, and preserved greedy `--draft 5 == --draft 0` identity. Measure on both Qwen3.8-27B Q4_K_XL and Kvark-Sparkle Q5_K_M (evaluating Kvark's own MTP path directly).
   - **Code pointers:** [gen.c](../engine/src/gen.c) · [Fork tokenwise rejection `c545f3dc5`](https://github.com/vansh-visariya/rx7900-xtx/commit/c545f3dc554c70e717dff239a7f101d6c3563b61) · [Fork block verification `121eb1995`](https://github.com/vansh-visariya/rx7900-xtx/commit/121eb1995e8333f5bc0e0613ec437812fe3113d0)
   - **Expected gain:** **+13% to +25% tok/s** at `temp > 0`.

3. **Multi-token (`T = 2..8`) verify launch & SwiGLU fusion** *(extends `ie_gemv_multi1` / `ie_gemv_swiglu1` + fork `747ecb2c0`)*
   - **Design:** Parameterize the `_tr4`/`_tr8`/`_ts` GEMV bodies with a workgroup-index argument (matching `sw1_rows`), and build `ie_gemv_multi_tr` (for `in_proj + beta + alpha` and `q + k + v`) and `ie_gemv_swiglu_tr` (fused `gate + up + SwiGLU + Q8` for Q5_K/IQ4_XS/Q6_K/Q4_K at `T = 2..8`). Watch VGPR budget: pair heavy GEMVs only with compatible or small kernels (e.g., `in_proj` + `q8q8_ts`).
   - **Code pointers:** [hip.c:4544-4637](../engine/src/hip.c#L4544-L4637) · [hip.c:9555-9575](../engine/src/hip.c#L9555-L9575) · [ie_kernels.c:8989-9031](../engine/kernels/ie_kernels.c#L8989-L9031)
   - **Expected gain:** **−1.2 to −1.8 ms/step** across all depths (removes ~256 launches + ~45 MB SwiGLU traffic).

4. **Port persistent megakernel (`ie_mk.c`) to gfx1100 verify/decode** *(unique HIP win)*
   - **Design:** Create a `gfx1100` verify megakernel target (`ie_mk_gfx1100_ver.hsaco`) covering the steady-state per-layer kernels (`ie_rmsnorm_mt`, `ie_gemv_q5kq8_tr4/tr8`, `ie_gemv_iq4xsq8_tr8`, `ie_gemv_q6kq8_ts2`, `ie_gemv_q4kq8_ts2`, `ie_gemv_q8q8_ts`, `ie_swiglu`, `ie_gdn1p`), flushing piecewise only around long-context attention if attention exceeds the cooperative VGPR/LDS budget (target ≤192 VGPRs for 2 WGs/CU = 192 resident WGs on 96 CUs). Re-test `mk_grid_sync_pf` weight prefetching safely within exact matrix bounds.
   - **Code pointers:** [ie_mk.c](../engine/kernels/ie_mk.c) · [hip.c:1636-1760](../engine/src/hip.c#L1636-L1760) · [Makefile:126-172](../engine/Makefile#L126-L172)
   - **Expected gain:** **−1.5 to −2.2 ms/step** at all depths (beats Vulkan's graphics-queue trick without desktop UI lag).

### Tier 2 — High-Value Kernel, GDN & DFlash2 Fixes

5. **Split `ie_gdn1p` across value columns (`2` or `4` WGs/head)** *(borrowing fork's `gated_delta_net.comp`)*
   - **Design:** Shard the 128 value columns across 2 WGs/head (`96` WGs = 100% of 96 CUs, `st[32]`) or 4 WGs/head (`192` WGs = 2 WGs/CU, `st[16]`), dropping VGPRs from **253 → ~90–120** and doubling occupancy. Combine the gated RMSNorm sum-of-squares across the 2–4 WGs via a tiny per-head atomic/LDS tail (preserving bitwise or <1e-6 parity).
   - **Code pointers:** [ie_kernels.c:5033-5195](../engine/kernels/ie_kernels.c#L5033-L5195) · [hip.c:6286-6292](../engine/src/hip.c#L6286-L6292)
   - **Expected gain:** **−0.6 to −0.8 ms/step**.

6. **Optimize `5120 × 6144` verify GEMVs (`Q6_K` @ 389 GB/s, `Q5_K` @ 478 GB/s)** *(borrowing `mul_mat_vecq.comp` small-WG balance)*
   - **Design:** Profile `5120 × 6144` at `T = 2..6` on both Q4_K_XL and Kvark Q5_K_M (`engine/tools/gemv_proto/ab.py`).
     - Add `TR_TB` batched activation loads to `Q6K_TS_BODY` / `Q4K_TS_BODY` at 4 rows/wave (dropping `ie_gemv_q6kq8_tr8`'s 253 VGPRs and fixing the 80-WG / 160-WG CU underfill on `rows=5120`).
     - Test smaller rows/WG or split-K specifically for `rows = 5120` Q5_K/Q6_K so all 96 CUs run balanced waves.
   - **Code pointers:** [ie_kernels.c:987-1141](../engine/kernels/ie_kernels.c#L987-L1141) · [ie_kernels.c:8856-8981](../engine/kernels/ie_kernels.c#L8856-L8981) · [Projection profile](2026-11-27-01-30-00-gfx1100-verify-gemv-a2-all-kinds.md#where-time-goes-now)
   - **Expected gain:** **−0.8 to −1.5 ms/step** (strongest on Kvark Q5_K_M).

7. **Fix DFlash2 VRAM bugs (~1.1 GB) & overlap draft pipeline** *(code audit + fork `c545f3dc5`)*
   - **Fixes:**
     - Add `g->df_logits` to `graph_cap_logits` ([model.c:2530-2534](../engine/src/model.c#L2530-L2534)) → saves **508 MB** (`--chunk 512`) or **1.02 GB** (`--chunk 1024`).
     - Skip loading `blk.64` + `out_draft` when `--dflash` is set with `IE_DFLASH_AUTO=0` → saves **461 MB**.
     - Store `dfk`/`dfv` in FP16 instead of FP32 ([hip.c:3482](../engine/src/hip.c#L3482)) → saves **42.6 MB**.
   - **Speedups:** Overlap `df_ctx` feature injection behind verify (`LLAMA_DFLASH_DEV_INJECT` pattern), overlap SSE detokenization/streaming behind draft (`LLAMA_SPEC_DEFER` pattern), reuse scratch buffers in `df_draft` (eliminate 3× `malloc`/`free`/step), and benchmark 65K Q2_K/Q4_K `df_head` vs full `m->out` (fork saw ~0.9 ms/step saved with 65K, slight acceptance tradeoff).
   - **Expected gain:** **~1.0–1.5 GB VRAM recovered** (enables DFlash2 at 128K–163K) + **−1.0 to −1.8 ms/step** on DFlash2.

### Tier 3 — Long-Context Prefill & Secondary Wins

8. **Eliminate 47 VGPR spills in Q5_1 `ie_attn_pl` + test KV range split-K** *(ELF audit + fork `4f8da63d0`)*
   - Reduce `PL_D` from `3 → 2` (or compact `pl_slot` staging) under `IE_KV_Q4`/`IE_KV_Q5` in [ie_attn_pl.inc](../engine/kernels/ie_attn_pl.inc) to eliminate the **47 VGPR spills / 192 B scratch** (and test `waves_per_eu(8, 8)` = 4 WGs/WGP).
   - Add KV range splitting (2–4 splits at ≥16K) for `ie_attn_pl`, which currently launches only `4 × 32 = 128` WGs at `--chunk 512` (fork measured +2.1% @ 64K and +3.6% @ 128K). Compare end-to-end 64K/163K prefill time and scratch footprint on rotated Q5_1.
9. **Requantize MTP head (`blk.64`, 350 MB Q6_K → Q4_K at load):** Saves ~0.17 ms per draft pass (~0.5–0.7 ms/step on multi-pass MTP) + ~115 MB VRAM; target verify keeps outputs exact.
10. **Fuse SwiGLU + Q8 into `ie_gemm_a5` prefill epilogue:** ~2% prefill speedup (~26 ms per 2K tokens).
11. **Tree verification for rotated Q5_1 / Q4 KV (`gpu_tree_ok`, [hip.c:11652](../engine/src/hip.c#L11652)):** Revisit *after* Item 1 (Flash-Decoding verify attention) lands so `T = 6..8` no longer pays a high attention cost. Requires ancestor visibility, rotated output epilogue, and compacted ancestor-path bitwise checks.

---

## Projected Throughput Targets (RX 7900 XTX, `temp = 1.0`, Thinking On)

| Workload | Current (`a91529a`) | After Tier 1 (#1–#4) | After Tier 1 + Tier 2 (#5–#7) |
|---|---:|---:|---:|
| **Qwen3.8 Q4_K_XL @ 32K (Q8/Q5_1)** | 65.0 tok/s | **~95–108 tok/s** | **~110–125+ tok/s** |
| **Kvark-Sparkle Q5_K_M @ 64K (Q5_1 rot)** | 54.0 tok/s | **~75–85 tok/s** | **~85–95+ tok/s** |
| **Kvark-Sparkle Q5_K_M @ 163K (Q5_1 rot)** | 35.4 tok/s | **~55–65 tok/s** | **~62–72+ tok/s** |

---

## What *Not* to Borrow or Redo

- **Already matched or beaten vs fork:**
  - `ie_gemm_a5` already uses Wave32 FP16 WMMA with FP32 accumulators and XOR-swizzled LDS (prefill is already +16–32% faster than fork's `7c6edce5f`/`f7efcc725`).
  - GDN rollback by replay (`ie_gdn_replay`), GPU top-k (`ie_topk_max`/`ie_topk_sel`), and fused DFlash conv (`ie_df_conv`) are already implemented.
  - RADV graphics queue (`GGML_VK_ALLOW_GRAPHICS_QUEUE`) is Vulkan-specific; Item 4 (`ie_mk.c`) is the superior HIP equivalent.
- **Confirmed negative results on gfx1100 (do not redo):**
  - HIP graphs for decode (~0.4 ms saved; ~2.6 µs launch floor remains).
  - `IE_NORM_FUSE=1` (slower), `GEMV_U=3/4` (flat/−2%), `Q5K_TR_R=1/4` (slower than 2), row-per-lane GEMV (uncoalesced), `A5_NT` (−6%), `ie_attn_long_e` for large launches, software-prefetching next weight step in `gemv_q5k_tr_run` (−5–10%), WMMA for verify GEMVs (int8 WMMA rate equals `v_dot4` on RDNA3). See [Prior negative results](2026-11-27-gfx1100-a2-default-native-attn-occupancy.md#negative-results-today-dont-redo).

---

## Open Items Carried Forward from the KV Handoff

- **Independent K and V formats:** `Q8_0` K + `Q5_1` V (~29 KiB/token across 16 attention layers, plus MTP KV layer and allocation rounding). Measure KLD, throughput, and VRAM vs uniform Q8 and rotated Q5_1.
- **Validate head dimension 128 for Q5_1:** Run KLD + chunked-vs-single-token check on a Qwen3 hd=128 model with rotation off ([KV quality recipe](2026-11-27-14-31-48-gfx1100-kv-quant.md#how-to-measure-the-scratch-scripts-may-be-gone)).
- **Optional gfx12/Windows Q5 packaging:** Deferred behind gfx1100 TG work.

---

## Gotchas & Verification Rules

- **Line endings:** `engine/kernels/ie_kernels.c` and `engine/Makefile` use CRLF (`\r\n`, with a bare LF around line 2436 of `ie_kernels.c`). Preserve line endings when editing.
- **Stale KV modules:** Always rebuild `gfx1100-q8`, `gfx1100-q5`, and `gfx1100-q4` together after kernel edits; ABI checks catch signature mismatches, not behavioral drift.
- **gfx11 WMMA zero leak:** On gfx11, `wmma(A, B)` depends on `B[k]` even when `A[k] == 0` if `A[k ^ 1] != 0`. Always zero masked V rows (`AL_VZQ`) whenever bitwise parity across batch sizes matters.
- **Infinity Cache trap:** Standalone GEMV microbenchmarks must rotate >96 MB of weight copies (`engine/tools/gemv_proto/ab.py` rotates >400 MB) or repeat runs falsely read >1 TB/s.
- **Strict verification:** Every kernel or speculative change must pass `make -C engine gfx1100-check`, independent numerical reference checks (no relaxed tolerances), paired greedy `--draft 0` vs `--draft 5` identity checks, and raw before/after server benchmarks reporting `tok/s`, `tokens/step`, `draft ms`, `verify ms`, and VRAM at matched depth.

## Suggested skills

- `.claude/skills/handoff/SKILL.md` when handing off the next implementation and benchmark results.
