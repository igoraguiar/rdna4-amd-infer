# gfx1100: A2 default, fused one-token launches, native attention WMMA, occupancy

Branch `gfx1100-qwen38-poc`. Nothing has been pushed.
Previous handoff: `2026-11-27-01-30-00-gfx1100-verify-gemv-a2-all-kinds.md`.

The user's direction: this branch is dedicated to their RX 7900 XTX, so gfx1100-specialized changes are welcome. They approved A2 as the default.

## Results (server, 6 chat prompts, cold 5,632-token prompt)

| | Start of 2026-11-27 | Now |
|---|---:|---:|
| Default decode | 40.1 tok/s | **42.6** |
| Default cold prefill | 1,139 tok/s | **1,463** |
| `--draft 5` | 97.3 tok/s | **105.1** (launcher `--draft-pmin 0.45`) |

`ie-run` measurements:

| Measurement | Start | Now |
|---|---:|---:|
| Prefill, 2,049 tokens | 1,186 tok/s | **1,540** |
| Prefill, 16k tokens | — | 1,427 tok/s |
| Prefill, 32k tokens | 1,155 tok/s | **1,296** |
| Decode at 32k context | 32.9 tok/s | **37.6** |
| Verify ms, T = 1/2/6/8 | 24.7 / 29.1 / 32.7 / 35.7 | 23.5 / 26.9 / 30.7 / 32.7 |

## Commits (after `ba30440`)

| Commit | What |
|---|---|
| `bb2724c`, `d168532` | A2 is on by default (`IE_GEMM_A2=0` turns it off). `gfx1100-check` now runs its exact chunk comparisons with `IE_GEMM_A2=0` and checks A2 by KLD (`--ppl --kld`; `--dump-logits` runs one token at a time and never reaches the GEMMs). |
| `d841cf3` | `ie_gemv_swiglu1`: one-token gate + up + SwiGLU + Q8 for any mix of K-quant/Q8 kinds. The GEMV grid is unchanged; the last of each block's 8 workgroups (per-block atomic counter) does the SwiGLU. Bitwise the same. |
| `9cbe4a1` | `ie_attn_pl` QK loop unroll 1: −12% prompt attention. |
| `83e0178` | Nontemporal weight loads (`GEMV_NT`) in the T=1 and verify GEMVs: −1.7% decode. |
| `006fed0` | `ie_gemm_a5` workgroup swizzle (`A5_SWZ`): token tiles of a row tile dispatched together share weights in L2, +1% prefill. `A5_NT` (nontemporal) is worse and stays off. |
| `26b11d8`, `beff016` | `ie_gemv_multi1`: 2-4 one-token GEMVs of one input in one launch (scalar args, which the packed-args kmeta check needs). |
| `c21e384` | Launcher `--draft-pmin 0.45`. |
| `f872a24` | **Native gfx11 WMMA in `ie_attn_long`** (`AL_NAT`). The gfx12 bridge cost about 48 `ds_bpermute` per WMMA. Bitwise the same; 1.9× decode/verify attention. |
| `6a7ca1d` | Native WMMA in `ie_gdn_wy_wmma`. |
| `d7268a1` | **`ie_gemm_a5` at 3 workgroups per WGP:** XOR-swizzled 32-dword LDS rows (40 KiB, `A5_XS`) plus `waves_per_eu(6)` (240 VGPRs, `A5_WPE`). +4.5% prefill. |
| `88f4893` | `ie_attn_pl` `waves_per_eu(6)`: 3 workgroups per WGP, 9 VGPRs spilled, −6.6% prompt attention. |

## gfx1100 lessons (check these first in any kernel)

1. **The gfx12 WMMA bridge (`kernels/ie_wmma_gfx11.inc`) is expensive.** Audit with `llvm-objdump` and count `ds_bpermute` per kernel. The native recipe: build the operand in the bridge's K order with `al_n16` (halves 0-3 low, 0-3 high, 4-7, 4-7), take the partner half with `v_permlanex16`, and keep the accumulator native across the chain, converting once at the end. That is bitwise the same as the bridge.
2. **Occupancy is in workgroups per WGP.** It is limited by 128 KiB of LDS per WGP and by VGPRs, where 240 VGPRs allows 6 waves/EU. Check with `-Rpass-analysis=kernel-resource-usage` on the IR after the Makefile's `sed` (`amdgpu-flat-work-group-size=256`), otherwise the numbers are wrong. Nudging a kernel just under a threshold (`waves_per_eu`) paid off twice today.
3. **Decode runs at the power cap** (≈330 W, 2.9 GHz). The memory and fabric clocks are at max, so fewer VALU instructions count even in "memory-bound" kernels.
4. **HIP graphs, `HIP_FORCE_DEV_KERNARG`, `GPU_MAX_HW_QUEUES` and `IE_SLAB_MB` did not help.** The ~3 µs floor between dependent kernels stays; only fewer launches help.

## Negative results today (don't redo)

- **Rejected verify-GEMV and kernel variants:**
  - `GEMV_U` 3/4/6 for T=1 GEMVs, per shape too (harness).
  - Prefetching the next weight step in the `_tr` kernels.
  - Rows per wave 1/4.
  - A row-per-lane GEMV.
  - Q6_K `_ts2` with batched loads.
- **Prefill:**
  - Dequant by all 8 waves in a5: −3%. Waves 4-7 overlap their WMMAs with waves 0-3's VALU work.
  - `A5_NT`: −6%.
  - Chunk 2048: −1.4%, +370 MB.
- **Prompt attention:** unroll 4 (flat), `waves_per_eu(8)` (spills, worse). A Q-reload ablation shows reloads are only 11% of it.
- **`ie_attn_long_e` for large launches:** worse. For small ones it equals `ie_attn_long`.
- **`IE_NORM_FUSE=1`:** slower.

## Open issues / next steps

1. **MTP fidelity.**
   - **Symptom:** 7 of 12 chat answers with `--draft 5` diverge from plain decoding at a near-tie. It was pre-existing; the session-start kernels show it too.
   - **Ruled out:** GEMVs (`IE_GEMV_NOBATCH=1`), `gdn1p` (`IE_GDN1P=0`), records, tree, long-attention `_e`.
   - **Lead:** `ie_attn_long` is **not** bitwise equal for a token alone versus inside a chunk. Even tokens of the chunk differ by ~1 ulp (`attn_long_bench.py --pos 3000 --T 1,2 --check`; a Linux port is in the scratchpad, just swap the DLL load for `/opt/rocm/lib/libamdhip64.so`). Odd tokens match.
   - **Reproduce:** get the prompt ids with `IE_SERVE_DEBUG=1` (LRU-cache prompt), then `ie-run --draft 2 --n 256` vs `--draft 0`; the output differs at byte 641.
   - **Why it matters:** fixing it would make speculative decoding exact, so `--draft 5` could become the launcher default (+147% TG).
2. **Verify launch fusion for T>1:** gate+up+SwiGLU, q/k/v, in_proj+β/α (~140 launches, ~1 ms, ~2-3% MTP). This needs the `_tr`/`TS` bodies callable with a workgroup offset.
3. **RMSNorm launches** (129 per token, ~1.2 ms decode, ~1.4 ms verify) are the largest remaining launch overhead.
4. **Q6_K `_tr8`** at 253 VGPRs (5 waves/EU) is used for verify T=2-4.
5. **`a2_proto/`** is still untracked.
