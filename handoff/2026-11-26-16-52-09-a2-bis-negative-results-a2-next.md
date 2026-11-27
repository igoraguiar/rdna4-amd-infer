# gfx1100: A2-bis negative results + what is left (A2)

Branch: `gfx1100-qwen38-poc` (HEAD `01d4f40`, ahead 17 of origin, tree clean).
Date: 2026-11-26. Model: Qwen3.8-27B UD-Q4_K_XL in the HF cache (`engine/build-gfx1100/` is git-ignored).
Hardware: R9700 / R9700 RX 7900 XTX (gfx1100, 96 CUs), ROCm under `/opt/rocm` (amdclang 24).
GPU must be IDLE for benchmarks — `rocm-smi` check; contamination from other GPU use is a real, observed failure mode.

## Where things stand

A1 is committed and verified: `--chunk 1024` default + one batched embed launch per chunk
(`ie_embed_q8_batch`, one H2D upload per chunk through a 16-slot pinned ring). See
`BACKLOG.md` ("Host-level prefill wins, 2026-11-26") and the A1 section of
`handoff/2026-11-26-gfx1100-analysis-and-proposals.md`.

| Run (2,049 synthetic tokens) | tok/s |
|---|---|
| Prefill chunk 128 (committed baseline) | 933.4 |
| Prefill chunk 512 | 1,118.0 |
| Prefill chunk 1024 (default) | **1,180–1,185** |
| Per-token embed path at chunk 1024 (same tree) | 1,159 |
| Plain decode | ~39.4 tok/s (65 layers) |
| MTP `--draft 5` | 148.6 tok/s (synthetic tokens) |

Verification green on the committed tree: `make gfx1100-check` all fixtures pass
(max relative logit error 2e-7; greedy + prefill chunks match). Byte-identical log-probabilities
between the batched and per-token embed paths at chunk 1024.

The standalone kx harness (s3 diagonal: `analysis/bench_one.py`, one module, one shape — all
`build-gfx1100/` is git-ignored and was rebuilt from scratch each session):

| Shape (kind Q5_K=5 / IQ4_XS=6) | median ms |
|---|---|
| Q5_K 5120x17408 t=512 | **1.70** (baseline, idle GPU) |
| IQ4_XS 5120x17408 t=512 | **1.56** |
| Q5_K 10240x5120 t=512 | 0.93 |
| Q5_K 17408x5120 t=512 | 1.51 |

Per the committed A-1 analysis, `ie_gemm_kx` (Q5_K + IQ4_XS, 916 launches) is **68.3%** of prefill
(1,264 ms of 1,850 ms, chunk 512, 2,049 tokens). Everything else is <10% per kernel
(`ie_gemm_q6kr` 131 ms, `ie_gemm_q4kr` 120 ms, `ie_attn_pl` 29 ms, `ie_gdn_seq_wmma_gnorm` 64 ms,
`ie_swiglu` 26 ms, `ie_rmsnorm_mt` 15.5 ms — `ie_rmsnorm_mt` is already batched per chunk: one
launch with `grid.y = T`). The 32.6 ms `fillBuffer` launches are one-time model-load memsets —
NOT in the prefill path (corrected in A1; the A-3 handoff misidentification).

## What was tried this session and failed (all reverted)

A2-bis: restructure the int8 GEMM (`ie_gemm_kx`) — same tile/occupancy, hoist `sw*dx`, precompute
clamp addresses, drop exec-mask instructions. Measured on the standalone harness (idle GPU):

1. **KX_T 128 → 64** ("16 rows x 64 tokens per wave, 2 workgroups per CU"), 16 rows per wave,
   `acc = 4*f8` per wave lane (halved accumulators): **flat** Q5_K (1.68 vs 1.70 ms), slightly
   worse IQ4_XS (1.59 vs 1.56), VGPRs unchanged (192). Reverted.
   — The 2-workgroups-per-CU occupancy goal needs ≤96 VGPRs, which this knob cannot reach:
   192 VGPRs is pinned by the other value lifetimes; 64 f32 accumulators were never the bottleneck.
2. **KX_JG 2 → 4** (four token tiles per unpack): **worse** (Q5_K 2.09 ms, IQ4_XS 1.62 ms). Reverted.
3. **Removing the dead-code `nk` clamp** (`if (k >= nk) break` around the 4-block K step):
   **catastrophic** (Q5_K 6.91 ms, 4x worse). The branch is a scheduler anchor — it keeps the 4
   K-blocks apart ("the branch keeps the blocks apart for the scheduler"), and the kernel also
   relies on the `__builtin_amdgcn_sched_barrier(0)` after each block. Do NOT remove either.
   Reverted.

Also checked: the main launch grids (`src/hip.c` `(T + 127u) / 128u`) use KX_T=128 (tokens/
workgroup); changing KX_T in `kernels/ie_kernels.c` must be done together with the grid in
`src/hip.c` line ~5272. Note the Inkling-2 `K_INK_LC_WFG_GATE_R2` launch uses GK_T=64 with
`/64u` — do not touch it.

## Why A2 is the only real remaining prefill lever

- 68% of prefill = `ie_gemm_kx` (Q5_K + IQ4_XS, int8 WMMA). Everything else is ~30% total.
- The kernel is issue-bound: per wave per K step (~128 K, 16 rows x 128 tokens), 64 WMMA +
  ~1,480 VALU issue slots (epilogue per tile: sub/mul/fma for `sw * dx * (c - zm)`, plus the
  nibble unpack) + ~1,067 scalar instructions (273 `s_delay_alu`, 155 `s_waitcnt`, 177
  `s_and_saveexec` + 201 branches/exec restores). 255→192 VGPRs measured on the committed tree;
  occupancy is one workgroup per CU (2-3x under the hardware ceiling). Unused 64 VGPR headroom
  that cannot be refilled without a different tile architecture.
- The committed int8 kernel is ~1.4x off its WMMA-fed ceiling (123-137 T MAC/s microbenchmark
  vs ~27-31 T MAC/s actual; ~22%).
- A3 (fuse `ie_swiglu` + Q8 quant into the gate/up epilogue, ~1.4% + one round trip) is
  **rejected** this session: the epilogue needs gate row r and up row r in the same workgroup
  (the [gate|up] concatenated layout puts them in different row tiles), which doubles the
  accumulator VGPRs → spills on top of the 192-VGPR ceiling → worse. `ie_rmsnorm_mt` is
  already batched (one launch per chunk, grid.y = T) — nothing to do.

**A2 gate (committed in the analysis handoff, `handoff/2026-11-26-gfx1100-analysis-and-proposals.md`):**
standalone `5,120 x 17,408 x 512` Q5_K under 1.15 ms (1.4x) via `engine/build-gfx1100/analysis/bench_one.py`
(baseline is 1.70 ms today), before touching the tree; `ie_gemm_kx` stays as fallback behind an env switch.
Target: Q5_K/IQ4_XS 27-31 → 50-60 T MAC/s; with Q6_K/Q4_K/Q8_0 moved to the same family, prefill of
about 1,500-1,800 tok/s at chunk 1,024.

## Required fixes before starting A2

1. **Fix `bench_one.py` argument parsing** — done this session (it used `sys.orig_argv`, now
   reads plain `argv`): `python3 analysis/bench_one.py 5 5120 17408 512` works.
   `analysis/bench_one.py` re-reads the committed kernel via `engine/build-gfx1100/kx-jg4kb2/bench.py`;
   a standalone kernel experiment must be built in a fresh `kx-*` work dir (see the A1/kx-jg4kb2 precedent:
   run the harness against a work dir, not the shared committed hsaco).
2. **Measurement discipline:** GPU idle (`rocm-smi` — show `GPU% 0%` and 0MHz-to-idle before
   benching), no concurrent builds, and re-measure stale numbers when the numbers look surprising
   (contamination was observed once and double-counted as a 4x regression).
3. **Commit hygiene:** `kernels/ie_kernels.c` is committed with CRLF line endings. Any Python
   `open(path).read()` + `write()` rewrite will normalize to LF and produce a 18k-line diff;
   in-place sed/git checkout is safest. `engine/build-gfx1100/` is git-ignored and disposable.

## Suggested skills

- `pi-lens-lsp-navigation` / `pi-lens-ast-grep` — navigating the C engine and the kernels
  (`engine/src/hip.c`, `engine/kernels/ie_kernels.c`; both committed with mixed line endings —
  respect the file in-place).
- `git-commit` — when the work is validated and committed (conventional-commits messages with emoji;
  stage only the files you intentionally changed).
- Do NOT use the `parse-document` skill (no document work in this session).
- Development hygiene: use the existing test harness `make gfx1100-check` (all fixtures incl.
  qwen2, llama-k, qwen35, qwen35-wide — must stay green) and the A/B harness
  (`engine/build-gfx1100/analysis/bench_one.py`) rather than trusting single runs.

## State of the tree (as of 2026-11-26 16:52)

`git status` clean on branch `gfx1100-qwen38-poc`. HEAD = `01d4f40` (A1). No uncommitted work.
The user's uncommitted `serve-gfx1100.sh` edits were reverted per explicit instruction; all
experiments (KX_T=64, KX_JG=4, nk-clamp removal) were reverted. All A2-bis negative results
are in this file for the next session.

Next session: do A2 (the fp16-in-LDS WMMA GEMM family). Cold start: read
`handoff/2026-11-26-gfx1100-analysis-and-proposals.md` (sections 1-3, especially the A2 gate
and A2-bis), then `BACKLOG.md`, then `engine/kernels/ie_kernels.c` around `ie_gemm_kx`
(line ~1865; the `#ifndef KX_T #define KX_T 128u` at line ~1895), then the standalone harness.
