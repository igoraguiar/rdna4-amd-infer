# gfx1100 RX 7900 XTX: further inference-performance opportunities (research session)

Branch `gfx1100-qwen38-poc`. Continues `handoff/2026-11-28-20-24-15-gfx1100-gdn1p-and-megakernel.md`.

This session was **research only** — no tree changes. Goal: identify *additional* RX 7900 XTX
performance opportunities beyond the open options already in the prior handoff, and ground them in
measured numbers on the current `IE_MK=1` tree.

## What was measured this session (idle GPU, current build, `IE_MK=1`)

Model: `Qwen3.8-27B-UD-Q4_K_XL.gguf` (pinned HF cache snapshot
`4af51b3542f775b0a8e4b310bfb3f17e01c306c9`). Env: `IE_Q5K_NATIVE=1 IE_EMBED_HOST=0 IE_GEMM_MIN=17
IE_SALUKI_KERNELS=0 IE_INKLING_KERNELS=0 IE_MK=1 IE_GDN_SPLIT=2`.

- **Decode `T=1`** (`IE_MK_PROF=1 --draft 0 --n 32`): 42.7 tok/s, 23.43 ms/token, 16,989 MB
  weights/token = **725 GB/s effective**. Megakernel phase share: `ie_gemv_q5kq8` 46% (~9.9 ms),
  `ie_gemv_iq4xsq8` 23% (~4.9), `ie_gemv_q6kq8` 13% (~2.8), `q4kq8`+`q8q8` 13% (~2.7), GDN/rmsnorm/swiglu 5% (~1.2),
  barriers + ~16 external HIP launches ~8% (~1.8 ms). Matches the 2026-11-26 analysis breakdown.
- **Verify `--draft 5 --draft-pmin 0.45`** (`IE_MK_PROF=1 IE_SPEC_TIME=1`): step 29.0 ms,
  drafts **1.65 ms**, verify **27.4 ms (94%)**. Effective verify bandwidth ~620 GB/s (vs 725 decode,
  800+ in isolated GEMV microbenches). MTP `blk.64` = 350.9 MB (Q6_K); draft-head shortlist already Q2_K (110 MB).

CPU/GPU note for the next session: `/dev/kfd` is accessible and `rocm-smi`/`rocprofv3` work from
the sandbox in this session, so profiled `ie-run` runs are possible directly (model load ~1–2 min per run).

## Ranked opportunities (the session's findings)

1. **Verify GEMV shape/occupancy tuning** (est. −0.8…−1.5 ms/step). 5120×6144 projections run at
   389–677 GB/s; `ie_gemv_q6kq8_tr8` launches 80 WGs on 96 CUs; `_ts2` 160 WGs (33% tail waste)
   and lacks `TR_TB` batched-activation loads; `ie_gemv_iq4xsq8_tr` measured 160 µs vs `q5kq8_tr4` 75 µs.
   Fix: `TR_TB` at 4 rows/wave for `Q6K_TS_BODY`/`Q4K_TS_BODY`, split-K for 5120-row shapes.
2. **Megakernel `T≥5` coverage** (est. −1…−2 ms/step at T=5..8). `IE_MK_TMAX=4` drops verify to
   stream launches (`ie_gdn1p` + `_ts2` + `_tr8`) the moment 4–5 drafts are accepted. Add 256-thread
   `_tr8`/`_ts2` to `MK_MTP` while holding ≤256 VGPRs (96 WGs co-resident). Already "open option 3"
   in the prior handoff; now quantified.
3. **MTP layer requantization** (est. ~+1.5%, needs sign-off). `blk.64` Q6_K → Q4_K at load
   (~0.17 ms/draft; verify output exact, acceptance-only risk).
4. **Long-context `ie_attn_long_fd` occupancy + `atl_fd_ch` sweep** (est. −3…−6 ms/step @ 64K,
   −10+ @ 163K). Currently 2 WGs/WGP (64 KiB LDS `_Static_assert`); 3 WGs/WGP needs ≤~42 KiB LDS;
   `atl_fd_ch` (256→2048) never swept at 32K/64K/163K.
5. **Decode tail**: ~16 external HIP launches + barriers ~1.8 ms/token (7.8%). Short-context
   attention variant in `MK_DECODE` could recover part (est. −0.3…−0.6 ms/token).
6. **DFlash2 repair** (est. −1…−1.8 ms/step + ~1.1 GB VRAM). Three VRAM bugs (`graph_cap_logits`
   missing `df_logits` 508 MB, unused MTP block 461 MB, fp32 `dfk`/`dfv` 42.6 MB) + synchronous
   `df_ctx` + 3× `malloc/free`/step. See `2026-11-27-21-29-28-gfx1100-long-context-tg-roadmap.md` Item 7.
7. **Prefill `ie_gemm_a5`** (marginal, ~5–10%). Already 1540 tok/s, 3 WGs/WGP, 42 T MAC/s;
   dequant/epilogue-issue-bound, not WMMA-bound.

### Do NOT re-propose (negative results already recorded)
HIP graph for decode; `IE_NORM_FUSE=1`; `GEMV_U=3/4`; rows-per-wave 1/4; software-prefetch next
weight step; WMMA for verify GEMVs; 2-WG/head GDN split; A2-bis int8 restructure. Full list in
`2026-11-27-21-29-28-gfx1100-long-context-tg-roadmap.md` §"What *Not* to Borrow or Redo" and
`2026-11-26-16-52-09-a2-bis-negative-results-a2-next.md`.

## Recommended next session

Lead with findings **1 + 2** (pure verify-bandwidth wins, no quality change, validatable with
`IE_VERIFY_BENCH=1` and `engine/tools/gemv_proto/` ab.py/q6ab.py). Keep **3** gated on user sign-off.
Follow with **4** (long context) and **6** (DFlash2 repair). Items 5 and 7 are the smaller tail.
The approved deliverable is an *augmented* version of
`handoff/2026-11-28-20-24-15-gfx1100-gdn1p-and-megakernel.md` ("Open options for next sessions")
carrying these findings.

## Key reference files (read, don't duplicate)

- Active starting handoff: `handoff/2026-11-28-20-24-15-gfx1100-gdn1p-and-megakernel.md`
- Roadmap + negative results: `handoff/2026-11-27-21-29-28-gfx1100-long-context-tg-roadmap.md`
- Verify GEMV analysis: `handoff/2026-11-27-01-30-00-gfx1100-verify-gemv-a2-all-kinds.md`
- A2 prefill analysis/proposals: `handoff/2026-11-26-gfx1100-analysis-and-proposals.md`
- Running guide (options & numbers): `RUNNING_GFX1100.md`
- GEMV A/B harness notes: `engine/tools/gemv_proto/README.txt`

## How to run things (verified this session)

```bash
cd engine
M=/home/igor/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q4_K_XL.gguf
export IE_Q5K_NATIVE=1 IE_EMBED_HOST=0 IE_GEMM_MIN=17 IE_SALUKI_KERNELS=0 IE_INKLING_KERNELS=0 IE_MK=1 IE_GDN_SPLIT=2 LD_LIBRARY_PATH=/opt/rocm/lib
# decode phase profile:
IE_MK_PROF=1 ./build-gfx1100/ie-run "$M" --backend gpu --hsaco build-gfx1100/ie_kernels.hsaco --tokens 1,2,3,4,5 --n 32 --draft 0 --chunk 1024
# verify phase profile:
IE_MK_PROF=1 IE_SPEC_TIME=1 ./build-gfx1100/ie-run "$M" --backend gpu --hsaco build-gfx1100/ie_kernels.hsaco --tokens 1,2,3,4,5 --n 40 --draft 5 --draft-pmin 0.45 --chunk 1024
```

## Gotchas

- `engine/kernels/ie_kernels.c`, `engine/src/gen.c`, `engine/Makefile` are CRLF — preserve line endings.
- Always rebuild `gfx1100-q8`, `gfx1100-q5`, `gfx1100-q4` together after kernel edits.
- `engine/build-gfx1100/` is git-ignored and disposable.
- Standalone GEMV benchmarks must rotate >96 MB of weight copies (Infinity Cache) — `ab.py` already does.

## Suggested skills

- `git-commit` — when findings become validated code changes.
- `dev-log` — to append timestamped entries as kernel work lands.
- `pi-lens-lsp-navigation` / `pi-lens-ast-grep` — navigating `engine/src/hip.c`,
  `engine/src/model.c`, and `engine/kernels/ie_kernels.c` (large files, mixed line endings).
- `parse-document` — unnecessary here (no document work); do **not** invoke.