# gfx1100: faster MTP verify GEMVs, A2 for every weight kind, docs refreshed

Branch `gfx1100-qwen38-poc`. Nothing has been pushed.
Previous handoff: `2026-11-26-22-10-10-a2-integrated-running-doc.md`.

## Commits this session

| Commit | What |
|---|---|
| `7c1d70b` | Verify (MTP) GEMVs: `ie_gemv_q5kq8_tr*`, `ie_gemv_iq4xsq8_tr8/16` and the Q6_K `_tr` bodies issue the activation loads of up to 8 tokens (`TR_TB`, token `min(j, T-1)`) before any dot product, and accumulate with a uniform select instead of `if (j < T)`. FMA order per (row, token) is unchanged, so they stay bitwise equal to the T=1 kernels. New defaults: `IE_TS2_MIN` 2 → 5 (Q6_K/Q4_K with 2-4 tokens use `_tr8`), new `IE_IQ4_TR8_MIN=4`. Also: `IE_NORM_FUSE=1` now accepts Q5_K/IQ4_XS and T>1 (separate norm launch after the GEMM; `norm_launch` helper), and `IE_TR_ROWS` (for modules built with other `Q5K_TR_R`/`IQ4_TR8_R`). |
| `d141158` | `ie_gemm_a5` (A2) also covers MAT_Q4K (kind 3), MAT_Q6K (kind 4) and MAT_Q8 (kind 2). Only the fetch and dequant differ. One host helper, `a5_launch`. Off switches per kind: `IE_GEMM_A2_Q4K=0`, `IE_GEMM_A2_Q6K=0`, `IE_GEMM_A2_Q8=0`. |
| (this commit) | Updated README and RUNNING_GFX1100.md numbers. New `engine/tools/gemv_proto/` (A/B harness for verify GEMVs plus a launch-gap microbenchmark; see its README.txt). |

## Results (launcher env, Qwen3.8-27B UD-Q4_K_XL)

| Measurement | Before | After |
|---|---:|---:|
| Verify run, `IE_VERIFY_BENCH=1`, T = 2/4/6/8 (ms) | 29.1 / 30.8 / 32.7 / 35.7 | 27.8 / 30.1 / 31.6 / 33.7 (T=1: 24.7) |
| Server `--draft 5`, mean of 6 chat prompts | 97.5 tok/s | **101.8 tok/s** (same tokens per step) |
| `ie-run --draft 5`, synthetic | 147.6 tok/s | 153.0 tok/s (output byte-identical) |
| Prefill, 2,049 tokens, `IE_GEMM_A2=1` | 1,387 tok/s | **1,457 tok/s** (Q4_K +1.8%, Q6_K +2.3%, Q8_0 +0.6%) |
| Server cold prefill, 5,632 tokens, A2 | 1,324 tok/s | 1,387 tok/s |

Unchanged: the int8 default is 1,137-1,186 tok/s; plain decode is 40.2 tok/s.

A2 KLD vs the int8 path is mean 2.04e-4, max 2.6e-3 (chunks 300 and 77: 2.07e-4 / 2.00e-4). `make gfx1100-check` passes. `--draft 6/7` is no faster than 5 (101.7, 100.2).

## Where time goes now

**Verify at T=6 (31.6 ms; T=1 is 24.7):**
- Q5_K `_tr8`: 12.3 ms (T=1: 10.4)
- IQ4_XS `_tr8`: 6.0 (5.0)
- Q6_K `_ts2`: 4.3 (3.2)
- Q4_K: 1.9 (1.4)
- `ie_gdn1p`: 1.5 (gdn1: 0.46)

The 5120×6144 projections are the worst shapes (Q5_K at 478 GB/s, Q6_K at 389 GB/s). An MTP step is about 90% verify; the 3.7 drafts per step take 0.73 ms each.

**Decode at T=1 (24.8 ms):**
- GEMVs: 21.2 ms at ~800 GB/s. The lm_head reaches 917 GB/s; the 5120×6144 shapes reach only 615-636.
- Launch gaps: ~2.8 ms (~650 launches).

**Prefill with A2 (1,386 ms):**
- `ie_gemm_a5`: 1,191 ms (~42 T MAC/s, 70% of peak)
- GDN: ~95
- Attention: 28
- SwiGLU: 27
- RMSNorm: 15

## Negative results (don't redo)

- **`GEMV_U` 3 or 4** for the T=1 GEMVs: flat or −2%.
- **Rows per wave 1 or 4** in Q5_K/IQ4_XS `_tr`: both slower than 2.
- **Software-prefetching the next step's weights** in `gemv_q5k_tr_run`: 5-10% slower in the harness. Reverted.
- **Removing the per-token branch alone** (without batching the loads) changed nothing. The gain came from batching up to 8 loads. `TR_TB=4` is worse than 8.
- **Q6_K `_ts2` with the batched loads:** slower (VGPR pressure at 8 rows per wave). Only the `_tr` body has the change.
- **Row-per-lane GEMV with scalar-loaded activations** (`tools/gemv_proto/rl.c`): correct but not faster (uncoalesced weight reads).
- **HIP graph for decode:** only 0.4-0.6 µs saved per launch (about 3.0 → 2.6 µs). Not worth it.
- **`IE_NORM_FUSE=1`** (norm in the GEMV's last workgroup): 25.45 vs 24.87 ms/token. Slower, same as on the R9700.

## Gotchas

- **Infinity Cache:** standalone GEMV benchmarks must rotate weight copies larger than 96 MB, or repeats run above 1 TB/s. `ab.py` does this.
- **`IE_VERIFY_BENCH`:** `IE_VERIFY_BENCH=1 IE_VERIFY_BENCH_TEXT=1 ie-run ... --draft 5` prints the verify time for T = 1..16, the quickest way to evaluate verify kernels. With `rocprofv3` and `IE_VERIFY_BENCH=T`, one T can be traced. The scratchpad scripts `vt.sh`/`vb.py`/`vshape.py` did this, but they are not in the repo.
- **CRLF:** `kernels/ie_kernels.c` is still CRLF. Edit with `newline=''` in Python.

## Open decisions / next steps

1. **Make A2 the default (needs the user's OK).** It is now +23% prefill (1,186 → 1,457) with KLD 2.0e-4. If approved, flip `a2_on()` to default 1, keep `IE_GEMM_A2=0` as the off switch, and update the docs.
2. **Commit `engine/tools/a2_proto/`?** Still untracked, from the previous session.
3. **Verify, remaining ideas:**
   - (a) Split `ie_gdn1p` over 2 workgroups per head (48 → 96 WGs); about −0.6 ms at T=6. The gated norm then needs a cross-WG sum.
   - (b) Q6_K/Q4_K `_ts2` at T≥5: try the batched loads at 4 rows per wave.
   - (c) The 5120×6144 shapes at T=1 and T>1: more workgroups (split-K), or a dedicated kernel.
4. **MTP drafts:** requantizing the MTP layer (Q6_K, 350 MB) to Q4_K at load would cut ~0.17 ms per draft. Acceptance-only risk; verify keeps the output exact.
5. **Prefill:** fusing SwiGLU into the gate/up GEMM epilogue (~2%), and GDN (~7% of prefill).
