# gfx1100 verify-step profile: Item 3 fusion was a no-op

Branch `gfx1100-qwen38-poc`, HEAD `0b5b17e`. Continues `handoff/2026-11-27-21-29-28-gfx1100-long-context-tg-roadmap.md`.

## Done so far
| Commit | What |
|---|---|
| `c91d2d1` | Roadmap Tier 1 Item 2: stochastic MTP/DFlash2 proposals, block verification (`--spec-accept exact\|rejection\|block`, `--spec-draft-top-p`). |
| `28836dd` | Item 1: Flash-Decoding verify attention `ie_attn_long_fd`. Kvark Q5_K_M temp 1: 64K 65.0 to 77.7 tok/s, 163K 44.7 to 66.1. |
| `0b5b17e` | `engine/tools/gemv_proto/q6ab.py`, a Q6_K verify GEMV bench (bitwise vs T=1 kernel, rotated weights). |

Working tree is clean apart from the untracked `.agents/` and `.claude/`.

## This session: Item 3 and the Q5_K bandwidth hypothesis (both negative)
**1. The roadmap's Q5_K GEMV bandwidth premise was a profiler artifact.**
`IE_PROFILE=2` reports 546 GB/s for the Q5_K GEMVs because it puts an event between every op. In isolation (`engine/tools/gemv_proto/ab.py` and `q6ab.py`) the kernels run at 85% or more of the ~960 GB/s peak, measured at T=6:

| Kernel | Shape | Bandwidth |
|---|---|---|
| Q5_K `_tr8` | 17408x5120 | 821 GB/s |
| Q5_K `_tr8` | 10240x5120 | 809 GB/s |
| Q5_K `_tr8` | 5120x17408 | 816 GB/s |
| Q5_K `_tr8` | 5120x6144 | 677 GB/s |
| Q6_K `_ts2` | 5120x17408 | 725 GB/s |
| Q6_K `_ts2` | 10240x5120 | 787 GB/s |
| Q6_K `_ts2` | 1024x5120 | 352 GB/s |

Retuning these would save about 0.5 ms at most.

**2. Fused Q5_K `[gate | up]` + SwiGLU + Q8 at T=2..16 gave no speedup, so it was reverted (not committed).**
- Design: new kernels `ie_gemv_q5k_swiglu_tr4/tr8/tr16`. Each reused `gemv_q5k_tr_run` with a workgroup-index parameter. Workgroups were ordered 4 per 32-value block (2 gate, 2 up), with a last-workgroup tail using a counter like `ie_gemv_swiglu1`. It was dispatched from a `q5k_sw_tr_fuse` hook in the `hip.c` run loop.
- It had 0 spills (102/150/168 VGPRs).
- A/B with `IE_VERIFY_BENCH=1` (Kvark Q5_K_M, two runs each):

| Verify T | Fusion off | Fusion on |
|---|---|---|
| 2 | 27.53–27.60 ms | 27.38–27.41 ms |
| 4 | 29.27–29.34 ms | 29.15–29.17 ms |
| 6 | 30.95–30.99 ms | 30.91–30.97 ms |
| 8 | 32.73–32.85 ms | 32.81–32.84 ms |
| 12 | 39.37–39.49 ms | 39.99–40.04 ms |

- The per-op profile confirmed the fused kernel was active: `ie_swiglu` dropped from 0.54 to 0.27 ms.
- Conclusion: removing 64 launches saved nothing, so launch gaps are not the cost I assumed (~8 µs each). The remaining unfused launches (`in_proj`/`beta`/`alpha`, `q`/`k`/`v`) are probably not worth fusing either.

## Verify-step budget (Kvark Q5_K_M, T=6, ~31 ms unprofiled)
- GEMV weight streaming is about 23 ms. It reads 18.3 GB per step: Q5_K 13.9 GB, Q6_K about 4.4 GB, plus the LM head.
- Other ops: `ie_gdn` 1.6 ms, rmsnorm 1.3 ms, attention 0.9 ms (at 4K context), swiglu 0.5 ms.
- About 5 ms is unattributed. It is probably dependency tails and gaps between the ~600 launches, but the swiglu fusion experiment did not confirm that.
- Draft is ~3.5 ms, T=1 step is ~25 ms. Every −3 ms of verify is roughly +7–8 tok/s.
- Prior-session notes in `engine/tools/gemv_proto/README.txt`: sclk drops to ~2727 MHz at T=6 under the 327 W power cap, and `rocprofv3` inflates gaps.

## Open options (none started)
1. **Roadmap Item 4: persistent megakernel `ie_mk.c` port to gfx1100** (see the roadmap doc). It targets the unattributed ~5 ms and the 3.5 ms draft step.
2. **Split `ie_gdn1p` over 2 workgroups per head (48 to 96 WGs).** The older README estimates about −0.6 ms at T=6; it needs a cross-workgroup sum for the gated norm.
3. **Reduce weight bytes per step.** Candidates are requantizing the MTP layer (Q6_K) to Q4_K at load, or FFN requantization. These change quality or acceptance, so they need user sign-off.
4. **Item 1 follow-ups.** Tune `atl_fd_ch` at 32K/64K for T=6, or raise occupancy above 2 WGs/WGP.

The last message to the user asked them to choose between 1 and 2; no answer yet.

## How to run things
- Rebuild after kernel edits: `make -C engine -j4 gfx1100-q8 gfx1100-q5 gfx1100-q4 gfx1100` (needs sandbox bypass for `/opt/rocm`).
- Per-op verify profile: `IE_PROFILE=2 IE_VERIFY_BENCH=6 IE_VERIFY_BENCH_TEXT=1 IE_Q5K_NATIVE=1 IE_GEMM_MIN=17 IE_SALUKI_KERNELS=0 IE_INKLING_KERNELS=0 IE_MK=0 IE_GDN_SPLIT=2 IE_EMBED_HOST=1 IE_KV_Q5=1 IE_KV_ROT=1 engine/build-gfx1100/ie-run <Kvark-Sparkle-1.0-27B-Q5_K_M.gguf> --backend gpu --hsaco engine/build-gfx1100/ie_kernels.hsaco --ctx 4096 --tokens 1,2,...,32 --n 40 --draft 5`. Plain `ie-run` without the `IE_Q5K_NATIVE`, `IE_GEMM_MIN` and `--hsaco` settings hits an out-of-memory error at load.
- Model loading takes about 1–2 minutes per `ie-run`.
- Isolated GEMV benches: `engine/tools/gemv_proto/ab.py /tmp/rl.hsaco <rows,cols,T>` (Q5_K; build `rl.c` first with `build.sh`) and `q6ab.py <rows,cols,T>` (Q6_K, `KT=` selects the kernel).
- Scratch harnesses in `/home/igor/.gemini/antigravity-cli/brain/1b93382e-ba0c-4606-a944-490417854a07/scratch/`: `bench_item2.py` (`run_server_case`) and `bench_item1.py`. Prompts are in `/tmp/gfx1100-fork-research-e6F94H/prompts.json` if that directory still exists.
- Verification gates for any change:
  - `make -C engine gfx1100-check`
  - `tools/attn_long_bench.py --fd --check` if attention is touched
  - paired greedy `--draft 0` vs `--draft 5` byte-identical
  - matched before/after server benchmarks at 32K/64K/163K (tok/s, tokens/step, draft and verify ms, VRAM)

## Gotchas
- `engine/kernels/ie_kernels.c`, `engine/src/gen.c` and `engine/Makefile` are CRLF. Preserve line endings (Python with `newline=''`). `hip.c` is LF.
- The sandbox blocks `/opt/rocm`, `/dev/kfd`, the HF cache, `/home/igor/opt/llama.cpp`, localhost ports and git commits. Use bypass only for those.
- Always rebuild q8, q5 and q4 together after kernel edits.

## Suggested skills
- `run-workflow` or the `research` subagent, if exploring Item 4 (the megakernel port) in parallel.
- `antigravity-guide` is not needed. No other skills apply.
