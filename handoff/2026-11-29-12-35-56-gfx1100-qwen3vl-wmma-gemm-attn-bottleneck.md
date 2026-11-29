# gfx1100 qwen3vl WMMA GEMM path (Phase 2) — landed, but attention is the real bottleneck

Branch `gfx1100-qwen38-poc`. Continues `handoff/2026-11-29-03-11-47-gfx1100-image-vision-phase1.md`.
This session implemented the Phase-2 "qwen3vl WMMA path" from that handoff (the GEMM half) and,
critically, **profiled it to discover the GEMMs were never the bottleneck** — the scalar `ie_vis_attn`
is. Per the user's decision, the WMMA-GEMM foundation is committed (gated behind `IE_VISION_WMMA=1`
so the default stays full-f32) and the attention kernel is deferred to the next session.

## What was done

1. **`ie_vis_cast_f16` kernel** (`engine/kernels/ie_vision_kernels.c`): f32→f16 elementwise cast,
   grid `((n+255)/256,1,1)`, 5 VGPR / 0 spills. Feeds the `attn_out` WMMA GEMM around the scalar
   f32 attention (casts `d_att` f32 → f16 into the reused `d_h` scratch).
2. **qwen3vl WMMA host path** (`engine/src/vision.c`, `vit_run_qwen35_wmma_gpu` + helpers
   `qwen_wmma_gemm`/`qwen_ln_f16`/`qwen_cast_f16`): routes `qkv/out/up/dn/mm.0/mm.2` through the R14
   WMMA engine (`ie_vis_gemm_wmma_f16`/`_q8`, reusing `ink_wmma_gemm`'s dispatch); `k_ln_f16`
   (`ie_vis_layernorm_f16`, `D=1152` general fallback) emits the f16 activations; RoPE (`ie_vis_rope2d`)
   and attention (`ie_vis_attn`, `hd=72`) stay scalar f32; `d_x` residual stream and `mm.2` output stay
   f32 (f16 roundings do not accumulate across layers). Patch embedding stays on `ie_vis_gemm_f32`
   (w_patch is F32).
3. **Opt-in gate**: `IE_VISION_WMMA=1` selects the WMMA path; default stays the f32 scalar path
   (`IE_VISION_CPU`/`IE_VISION_WMMA` read in `vision_encode_f32`). Inkling-2 unchanged (WMMA default).
4. **Validation** (pinned `mmproj-Q8_0.gguf`, the Q8_0/F16 mix, sha256
   `f827456eac2734e2051a614f9176007881c69d320376e52394809f95883059ee`):
   - Default (scalar): `vision_test` **ALL PASSED**, GPU↔CPU max_abs_diff 1.3e-4, cos_sim 1.000000000,
     1344×768 ~1.47 s.
   - `IE_VISION_WMMA=1`: cos_sim 0.999999935 (correct), GPU↔CPU max_abs_diff 0.020 (F16 activations),
     1344×768 ~1.42 s — **no net speedup** (see finding below). The `vision_test` GPU↔CPU 1e-3
     threshold *does* trip under WMMA mode by design; it is an opt-in precision tradeoff.
   - gfx1100 **and** gfx1201 `ie_vision_kernels.hsaco` both compile clean (0 warnings); `ie_vis_cast_f16`
     present in both.
5. **Docs**: `RUNNING_GFX1100.md`, `engine/SERVE.md`, `README.md` (ViT kernel count 12→13).

## Critical finding (profiling at 1344×768, 4032 patches)

| stage | time |
|---|---|
| scalar `ie_vis_attn` (hd=72, unchanged) | **~1101 ms** |
| WMMA GEMMs (qkv/out/up/dn/mm.0/mm.2) | ~198 ms |
| RoPE (`ie_vis_rope2d`) | ~70 ms |
| f32→f16 cast | ~2 ms |

The prior handoffs' assumption that "the GEMMs are the big one" was **wrong**: attention is ~80% of
encode time, so WMMA-izing only the GEMMs moved 1344×768 from ~1.50 s to ~1.42 s. The GEMMs are now
fast enough that they are no longer the target.

## Remaining (the actual next step)

- **`hd=72` WMMA attention** is the real win (~1.1 s on the table). Two complications vs the existing
  `ie_vis_attn_wmma_hd64` (`engine/kernels/ie_vision_wmma_r14.inc`):
  - `hd=72` is not a multiple of 16 (16x16x16 WMMA tile), so it needs pad-to-80 (with masked V/Q/K) or
    a 64-WMMA + 8-scalar tail.
  - qwen3vl RoPE is applied by the separate `ie_vis_rope2d` (precomputed `rcos`/`rsin` in `[N, hd/2]`,
    first qtr = pos_w, second qtr = pos_h), unlike the inkling kernel's inline interleaved RoPE. Either
    keep `ie_vis_rope2d` + a generic bidirectional attention, or fold the qwen rope layout in.
  - Then drop the `qwen_cast_f16` (attention would emit f16 directly) and the `hd=72` attention's f32
    buffer, and enable the WMMA path by default.
- *(Optional, smaller)* remove the per-WMMA-call shuffle boundary in `engine/kernels/ie_wmma_gfx11.inc`
  (retain native gfx11 fragments across K iterations) — the GEMMs are at ~20 TFLOPS effective, not peak.
- That is the full path to the handoff's "~24×" target (GEMMs done, attention next, bridge tuning last).

## Notes for the next session

- Build/test (unchanged from the prior handoff): kernel build via `make B=build-gfx1100
  GPU_ARCH=gfx1100 GPU_CC=/opt/rocm/bin/amdclang GPU_LD=/opt/rocm/lib/llvm/bin/ld.lld
  build-gfx1100/ie_vision_kernels.hsaco`; `vision_test` build and `./build-gfx1100/vision_test
  ~/var/gguf/unsloth/Qwen3.8-27B-GGUF/mmproj-Q8_0.gguf build-gfx1100/ie_kernels.hsaco`.
- The host-side AMDGPU builtins in `ie_vision_kernels.c` trigger clangd "unknown builtin" false
  positives on the host LSP — ignore (the file compiles with amdclang targeting amdgcn).
- `IE_VISION_WMMA=1` is meant for kernel-parity work on the attention kernel; do not ship it as default
  until the WMMA attention lands and wins back the precision/speed tradeoff.
- `.agents/` and `.claude/` at repo root are user dirs — do not commit.

## Suggested skills

- `git-commit` — when the WMMA attention kernel lands.
- `pi-lens-lsp-navigation` / `pi-lens-ast-grep` — navigating `engine/kernels/ie_vision_wmma_r14.inc`
  (`ie_vis_attn_wmma_hd64` as the hd=72 template) and `engine/src/vision.c`.
- `dev-log` — not used in this repo; handoffs are the log.
- `parse-document` — unnecessary; do **not** invoke.