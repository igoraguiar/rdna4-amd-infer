# gfx1100: exact MTP (AL_VZ), `--draft 5` launcher default, verify-cost analysis

Branch `gfx1100-qwen38-poc`. Nothing has been pushed.
Previous handoff: `2026-11-27-gfx1100-a2-default-native-attn-occupancy.md` (its items 1 and 5 are done; 2-4 still open, with new numbers below).

The user's direction: this branch is dedicated to their RX 7900 XTX, so gfx1100-specialized changes are welcome. They approved A2 earlier and approved `--draft 5` as the launcher default in this session. They asked that every discovery and result be documented (docs, kernel comments, handoffs).

## Results

| | Before | Now |
|---|---:|---:|
| `--draft 5` output equal to `--draft 0` (12 chat prompts) | 5 of 12 | **12 of 12** |
| Launcher default decode (6 prompts) | 42.6 tok/s (no drafts) | **103.6 tok/s** (`--draft 5`) |
| `--draft 0` decode | 42.6 | 42.7 |
| Cold prefill, 5,632 tokens | 1,463 tok/s | 1,467-1,476 |

`--draft 5` with the fix gives 103.3 tok/s against 105.2 with the old kernels in the same session. The per-step time is the same (26.9 ms per 4.57-token step on code). The drafts now follow plain decoding's text, which accepted slightly fewer tokens on two prose prompts.

## Commits (after `7fa9ef8`)

| Commit | What |
|---|---|
| `07529d9` | `tools/a2_proto/` committed (the A2/A4/A5 prototypes). Its `build.sh` defaults to the missing `a2.c` (use `SRC=a5.c`), and `ab3.py` has an absolute engine path. |
| `d502971` | **`AL_VZ`** in `ie_attn_long` (see below), `tools/a2_proto/wmma_zero.py`, and `tools/attn_long_bench.py` now runs on Linux. |
| `9811bf7`, `6e7c104` | Docs; `serve-gfx1100.sh` defaults to `--draft 5 --draft-pmin 0.45`. |
| `fc550ee` | `IE_VERIFY_BENCH_REPS` (src/gen.c), `ab.py` `TRW`, findings in `tools/gemv_proto/README.txt`. |
| (this commit) | MTP tree sweep row in RUNNING_GFX1100.md, this handoff. |

## The MTP fidelity bug (fixed)

- **Cause:** a gfx11 WMMA's f32 result depends on B[k] even where A[k] = 0, when A[k ^ 1] (its K pair) is not 0. Zero pairs or aligned quads are fine. `python3 engine/tools/a2_proto/wmma_zero.py` reproduces it.
- **Effect:** in `ie_attn_long`'s P V, P = 0 for masked keys. A token inside a verify chunk therefore saw the next token's real V row, where a lone token saw a clamped copy of its own last row: ~1 ulp on even tokens, then divergence at near-ties.
- **Fix (`AL_VZ`, gfx1100 f16 KV only):** tiles with masked keys are computed once per token of the workgroup, with that token's masked V rows set to 0, in both the native and the tree P V paths. `attn_long_bench.py --check` is bitwise at every position and T tested. Verify time is unchanged within 0.15 ms; `gfx1100-check` passes.
- **Not covered:** the Q8 KV P V (`al_q8_pv_tile`) and `ie_attn_long128` probably have the same leak. Neither is on the default path. Check them with `attn_long_bench.py --q8 --check` if the Q8 KV build matters.
- **Lesson for any gfx11 kernel:** don't rely on "multiply by 0" to hide data when bitwise reproducibility across batch shapes matters; zero the other operand.

## Where an MTP step's time goes (`IE_SPEC_TIME=1`, code prompt)

- A step is ~37 ms: drafts 4.0 ms, verify 33.2 ms. 46 of 57 steps use the MTP tree.
- Unprofiled verify ms by T: 23.5 (1) / 26.8 (2) / 28.9 (4) / 30.7 (6) / 32.8 (8) / 36.5 (9; `_tr16` kernels) / 46.1 (16).
- GEMVs per verify step: 20.7 / 22.9 / 24.4 / 25.9 ms at T = 1/2/4/6. In isolation (`tools/gemv_proto/ab.py`), Q5_K `_tr` at T = 2-4 is flat; the step from T = 1 is up to ~15% on 17408-row shapes but within ab.py's ~10% run-to-run noise.
- Every verify T runs at the 327 W power cap: 2,837 MHz at T = 1, 2,876 at T = 2, 2,727 at T = 6.
- Real launch gaps are ~3.3 us. `rocprofv3 --kernel-trace` shows 7.6 us after ~1/3 of the large GEMVs, but that is profiler overhead (31.58 vs 30.75 ms at T = 6).

## Negative results this session (don't redo)

- **MTP tree width:** `IE_MTP_TREE_W` 7/9/11/15 give 103.1/103.4/103.4/103.3 tok/s. Chain mode (`IE_MTP_TREE=0`) gives 99.4.
- **Q5_K `_tr` with 1 row per wave** (`-DQ5K_TR_R=1`, `TRW=8`): no better at T = 2-4, worse at T = 6.
- **`GEMV_NT=0`:** the profiler's 7.6 us gaps stay; they are not caused by nontemporal loads.
- **WMMA for verify GEMVs (analysis only):** RDNA3's int8 WMMA rate equals `v_dot4`'s, and the dot4s are already ~8 of ~12 VALU ops per (block, token), so there is little to gain.
- **Draft LM head:** already a 65,536-token Q2_K shortlist (110 MB); the 4 ms of drafts per step are mostly the MTP layer.

## Open items (with this session's sizing)

1. **Verify launch fusion for T > 1** (gate + up + SwiGLU, q/k/v, GDN in_proj + β/α `ie_gemv_q8q8_ts`). It removes ~176 launches at ~3.3 us gap + 2-3 us run each: ~0.8-1 ms of a 37 ms step (~2.5%). The bodies need a workgroup-index parameter instead of `wgid()` (as `sw1_rows` does for T = 1). A fused kernel takes the larger VGPR count of its parts, so pair a big GEMV only with a small one (e.g. in_proj + `q8q8_ts`).
2. **RMSNorm** (129 launches, 4.3-4.9 us each + gap). Folding it into the next GEMV was slower before (`IE_NORM_FUSE`). A last-workgroup fold into the previous GEMV would add a serial tail about the size of the saved gap: likely a wash. A faster norm kernel (2.5 us) would save ~0.25 ms.
3. **Q6_K `_tr8`** at 253 VGPRs (6 waves/SIMD) for verify T = 2-4: unchanged.
4. **The Q8 KV and `ie_attn_long128` paths:** check for the WMMA zero leak (see above).

## How to measure

- **Scratch tools:** `/tmp/claude-1000/-home-igor-opt-rdna4-amd-infer/887f226f-b9f9-455e-aa97-3ff6b3fc9527/scratchpad/` has `sbench.py` (6-prompt server bench, `TAG ENV=VAL -- opts`), `fid.py` (12-prompt `--draft 0` vs `--draft 5` identity check), `vt.sh` + `vb.py` + `gaps.py` (rocprofv3 verify traces), `pw.sh` (clock and power during the verify bench), and `kvar.sh` (kernel variant build with `-D` flags). The folder may be cleared; copy what you need.
- **Remember** that the launcher now drafts by default: pass `--draft 0` to measure plain decoding.

## Suggested skills

- `/code-review` on `d502971` if you change `al_body` again (the per-token loop and native row mapping `2 v + hl`).
- `/handoff` at the end of the next session.
