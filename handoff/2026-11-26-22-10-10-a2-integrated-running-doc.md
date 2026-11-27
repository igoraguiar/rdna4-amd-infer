# gfx1100: A2 fp16 GEMM integrated (IE_GEMM_A2=1), ROCM_PATH detection, RUNNING_GFX1100.md

Branch `gfx1100-qwen38-poc`, HEAD `25d39b1`. Nothing has been pushed.
Previous handoff: `2026-11-26-a2-fp16-gemm-prototype.md`. It covered the standalone prototype, whose gate was met.

## Commits this session

| Commit | What |
|---|---|
| `650587f` | `ie_q8_f16n` and `ie_gemm_a5` are in `engine/kernels/ie_kernels.c` (guarded by `__gfx1100__`, after `ie_gemm_kx`). They are dispatched from `src/hip.c` on the `OP_GEMV_Q5K`/`OP_GEMV_IQ4XS` T>1 path when `IE_GEMM_A2=1`. **The default is off.** |
| `7216470` | `ROCM_PATH` is auto-detected: `/opt/rocm/core` if `bin/amdclang` exists there, else `/opt/rocm`. Applied in the Makefile, `serve-gfx1100.sh` and `tools/check_gfx1100.py`. |
| `25d39b1` | `RUNNING_GFX1100.md` at the repo root covers build, run, every option with pros and cons, profiles, benchmarks, validation and troubleshooting. README fixes: the chunk size is 1024, not 128; the hardcoded ROCm path is gone; it links to the new doc. |

## How A2 is wired (hip.c)

- **Kernels:** `K_GEMM_A5` and `K_Q8_F16N` are loaded optionally. `b->has_a5` is set at open, and `a2_on()` reads `IE_GEMM_A2`.
- **Buffer:** fp16 K panels reuse `b->xh`. Its sizing now also counts Q5_K/IQ4_XS ops at nb*64 bytes per token when A2 is on.
- **Panel layout:** `xh[(b/2)*nx*64 + row*64 + 32(b&1) + k]` (halves).
- **Conversion cache:** the converter is skipped when `(src, T, nb, xs)` matches, `xh_n == launch_n`, and `mk.rec` is not set. One run did 420 conversions for 458 a5 launches, totalling 6.7 ms.
- **Launch:** grid (rows+63)/64 x (T+255)/256, 64 rows x 256 tokens per WG. Q5_K is kind 5. Every other kind takes the IQ4_XS path.
- **Fallback:** if any guard fails, `ie_gemm_kx` runs unchanged.

## Results (all with the serve-gfx1100.sh env)

**Speed**
- `ie-run` prefill, 2,049 tokens at chunk 1024: **1,184 → 1,387 tok/s (+17%)**. kx takes 1,212 ms and a5 takes 947 ms.
- Server cold prefill on a 5,632-token prompt: 1,139 → 1,324 tok/s. Decode is unchanged at 40.1 tok/s.

**KLD vs the int8 path** (2,048 random-token positions)

| Configuration | Mean | Max |
|---|---:|---:|
| A2 | 2.07e-4 | 2.1e-3 |
| `IE_GEMM_KX=0` | 2.04e-4 | 5.0e-3 |
| Q8 KV module | 2.07e-4 | 4.3e-3 |

A2's error is the same size as the other alternative paths'. Ragged chunks of 300 and 77 are fine. This compares code paths only; it is not a quality eval.

**Other measurements** (full table in RUNNING_GFX1100.md)

| Setup | Result |
|---|---|
| `--draft 5` | 97 tok/s mean decode: code 115-123, prose 73-80 |
| `--draft 5` + A2 | 95.4 tok/s |
| 32k prompt | prefill 1,155 tok/s, decode 32.9 tok/s |
| 60k prompt (ctx 65536) | prefill 989 tok/s, decode 28.2 tok/s |
| Q8 KV | Decode cost is negligible. Only saves VRAM: 1,088 vs 2,048 B per position and layer. |
| `IE_Q5K_NATIVE=0` | **Corrected finding:** prefill is slightly faster with the int8 kernels (1,256 vs 1,184), but decode drops to 33.5 tok/s and only 128 MB of VRAM is left free. `--ppl` runs out of memory (OOM). Keep the launcher's `IE_Q5K_NATIVE=1`. |

**`make gfx1100-check`**
- Passes.
- The tiny fixtures never reach a5, so they don't test it.
- The llama-k (8.9e-4) and qwen35-wide (8.8e-3) deviations are pre-existing on HEAD; they are not regressions.

## Gotchas

- **Benchmarks need the launcher env.** A bare `ie-run` requantizes Q5_K to Q8, so `ie_gemm_q8r` dominates. In that setup A2 shows only +5%. Use:
  `IE_Q5K_NATIVE=1 IE_EMBED_HOST=0 IE_GEMM_MIN=17 IE_SALUKI_KERNELS=0 IE_INKLING_KERNELS=0 IE_MK=0 IE_GDN_SPLIT=2`
- **`ie-run` defaults `--hsaco` to `build/ie_kernels.hsaco`.** Pass `--hsaco build-gfx1100/ie_kernels.hsaco`.
- **A bad `ROCM_PATH` used to fail silently** in the kernel build. It's now auto-detected, but check it first if a build produces nothing.
- **`kernels/ie_kernels.c` and `engine/Makefile` are CRLF.** Preserve the `\r\n` line endings when editing.
- **The server benchmark harness was in the scratchpad** (`sbench.py`: start the launcher, run 6 chat prompts plus a long cold/warm prompt, print JSON). It is not in the repo. Reuse its approach if needed.

## Open decisions / next steps

1. **Make A2 the default.** This needs the user's OK on the fp16 numerics. If approved, flip `a2_on()` to default 1 (keep `IE_GEMM_A2=0` as the off switch) and update RUNNING_GFX1100.md and the README.
2. **Q6_K, Q4_K and Q8_0 variants of a5** (the original handoff's steps 3-5). Only the dequant into LDS (`a5_dq`/`a5_word`) differs per format; the fragment and math code is shared. Profile first to see which of these kinds has the most remaining prefill time.
3. **Untracked files to decide on:**
   - `engine/tools/a2_proto/` (a4.c, a5.c, ab3.py, build.sh, loops.py, peak.c, peak.py) is the standalone A/B harness and the peak-rate microbenchmark. Worth committing if more variants are coming.
   - Two handoff files: `2026-11-26-a2-fp16-gemm-prototype.md` and `2026-11-26-16-52-09-a2-bis-negative-results-a2-next.md`.
4. **Reference: the real WMMA peak is ~60 T MAC/s.** a5 reaches 40-43 T MAC/s (~70%) on large shapes, so there is little headroom left in the GEMM itself.
