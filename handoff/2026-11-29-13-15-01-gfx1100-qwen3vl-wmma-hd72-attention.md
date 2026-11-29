# gfx1100 qwen3vl WMMA hd=72 attention — the real Phase-2 win landed (2.8×)

Branch `gfx1100-qwen38-poc`. Continues `handoff/2026-11-29-12-35-56-gfx1100-qwen3vl-wmma-gemm-attn-bottleneck.md`.
That session landed the WMMA GEMMs but profiled the scalar `ie_vis_attn` as the real bottleneck
(~1.1 s of ~1.5 s at 1344×768) and deferred the attention kernel. **This session built it** and made
the WMMA path the default.

## What was done

1. **`ie_vis_attn_wmma_hd72`** (`engine/kernels/ie_vision_attn_hd72.inc`, included at the bottom of
   `ie_vision_kernels.c` after `ie_vision_wmma_r14.inc`): bidirectional f16 WMMA FlashAttention for
   `hd=72`, which is not a multiple of 16 — head dims are **zero-padded 72→80 (= 5×16 WMMA K-tiles)**
   in the K/V/Q LDS/fragments, so pad columns contribute 0 to scores and 0 to output (bit-consistent
   with scalar up to f16 rounding). RoPE is NOT fused (qwen3vl applies it separately). Mirrors the
   proven R14 `ie_vis_attn_wmma_hd64` fragment contract via `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`
   (native gfx1201 / gfx11 bridge); BQ=128 (8 waves × 16 Q rows), BK=64, 20,480 B LDS (3 WGs/CU).
   122 VGPR (gfx1100) / 116 (gfx1201), 0 spills.
2. **`ie_vis_rope2d_f16`** (`ie_vision_kernels.c`): f16 in-place twin of `ie_vis_rope2d` so the f16
   Q/K feed the WMMA attention (rcos/rsin stay f32). 20 VGPR / 0 spills.
3. **Host rewire** (`engine/src/vision.c`, `vit_run_qwen35_wmma_gpu`): qkv GEMM now emits f16
   (`out_f16=1`), then `k_rope16` → `k_attn_hd72` → `out` GEMM reads f16 `d_att` directly. The
   `ie_vis_cast_f16` kernel + `qwen_cast_f16` helper are **removed** (attention now emits f16); the
   patch embedding streams `pos_emb` into `d_x` first and folds `+pos_emb` as an in-place residual
   (`C` aliases `res`), dropping the extra f32 pos buffer. `d_att`/`d_qf` shrink to f16.
4. **Default flip**: `IE_VISION_WMMA=0` now *disables* the WMMA path (falls back to the f32 scalar
   kernels); the default is WMMA. `vision_test.c` GPU↔CPU tolerance relaxed to `max_diff > 0.1 ||
   cos_sim < 0.99999` (f16-activation appropriate) while the independent `llama-mtmd-debug` row0 oracle
   check stays strict (0.01).
5. **Docs**: `README.md` (counts → 266/14 ViT; § gfx1100 image note), `RUNNING_GFX1100.md`,
   `engine/SERVE.md`.

## Validation (pinned `mmproj-Q8_0.gguf`, the Q8_0/F16 mix)

- Default (WMMA): `vision_test` **ALL PASSED**, GPU↔CPU cos_sim 0.999999827 (max diff 0.0476),
  `llama-mtmd-debug` row0 `[-0.2858,-0.6617,-0.3765]` within 0.007 of the oracle. **1344×768 =
  0.52 s** (was 1.48 s scalar = **2.8× faster**). 64→256×256 ~130 ms unchanged (launch-bound there).
- `IE_VISION_WMMA=0` (scalar): ALL PASSED, cos_sim 1.000000000, 1344×768 = 1.47 s.
- gfx1100 **and** gfx1201 vision hsacos compile clean (0 warnings/errors); new kernels 0 spills.

## Remaining (perf tail, not correctness)

- The attention is ~0.3 s of the ~0.52 s at 1344×768 — still far from the R14 hd=64 suite. Headroom:
  - My K/V LDS uses a plain non-swizzled layout (bank conflicts) and the gfx11 bridge re-shuffles
    fragments on **every** WMMA call (`engine/kernels/ie_wmma_gfx11.inc`); retaining native fragments
    across the 5 K-tiles would cut that.
  - The 5th V/K-tile is half padding (8 real + 8 zero dims) — 11% wasted WMMA; a 64-WMMA + 8-scalar
    tail, or an 80-wide non-padded variant, would avoid it.
  - 122 VGPR → 2 WGs/CU; trimming to ≤ 100 VGPR would buy occupancy.
  - *(Optional)* fold RoPE into the attention to drop the separate ~35 ms `ie_vis_rope2d_f16` pass
    (mirror the inkling inline interleaved RoPE, but for qwen's precomputed-rcos/rsin layout).
- Optional, unchanged from prior handoff: persistent projector residency (drop per-image PCIe stream).

## Notes for the next session

- Build/test (unchanged): `make B=build-gfx1100 GPU_ARCH=gfx1100 GPU_CC=/opt/rocm/bin/amdclang
  GPU_LD=/opt/rocm/lib/llvm/bin/ld.lld build-gfx1100/ie_vision_kernels.hsaco`; then the `gcc` line in
  `handoff/2026-11-29-03-11-47-...` to build `vision_test`, then
  `./build-gfx1100/vision_test ~/var/gguf/unsloth/Qwen3.8-27B-GGUF/mmproj-Q8_0.gguf
  build-gfx1100/ie_kernels.hsaco` (use `IE_VISION_WMMA=0` for the f32 scalar reference).
- The hd72 kernel reuses `vis_r14_h8/vis_r14_f8`, `vis_r14_lane_pin`, `vis_r14_xrow_f` from
  `ie_vision_wmma_r14.inc` but defines its own `VIS72_LDSP`/`VIS72_LOG2E` (the R14 ones are `#undef`'d
  at that include's end).
- AMDGPU builtins in `ie_vision_*.inc`/`.c` raise clangd "unknown builtin" false positives on the host
  LSP — ignore; the files compile with `amdclang --target=amdgcn-amd-amdhsa`.
- `.agents/`/`.claude/` are user dirs — do not commit.

## Suggested skills

- `git-commit` — for the further perf-torque commits.
- `pi-lens-lsp-navigation` / `pi-lens-ast-grep` — `engine/kernels/ie_vision_attn_hd72.inc`,
  `engine/kernels/ie_vision_wmma_r14.inc`, `engine/kernels/ie_wmma_gfx11.inc`.
- `dev-log` — not used in this repo; handoffs are the log.
- `parse-document` — unnecessary; do **not** invoke.