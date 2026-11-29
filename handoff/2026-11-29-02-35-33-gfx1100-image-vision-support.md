# gfx1100 image (ViT vision) support — investigation & recommendations

Branch `gfx1100-qwen38-poc`. Continues `handoff/2026-11-28-21-53-15-gfx1100-next-perf-opportunities.md`.

This session was **research only — no tree changes**. Goal: establish whether image support
(`--mmproj` ViT vision) works and is efficient on the gfx1100 RX 7900 XTX port, and produce
recommendations. Scope is the Qwen3.8-27B target model (`unsloth/Qwen3.8-27B-GGUF` snapshot
`4af51b3542f775b0a8e4b310bfb3f17e01c306c9`); Inkling-2 vision is out of scope (its LLM isn't ported).

## Bottom line

Image support is **broken on gfx1100 at three independent layers**, and the target model's projector
uses a weight format nothing in `vision.c` understands. Nothing can decode an image today. Each
blocker is small and independently fixable; the *efficient* (WMMA) path is within ~2 kernel-line
changes of compiling, but the *working* path begins with the scalar kernels.

## Current architecture (4 stages)

`engine/src/vision.c` + `engine/kernels/ie_vision_kernels.c` implement a full ViT projector. Flow:
decode URL → resize/normalize/patch/RoPE (pure C) → ViT+projector encode (GPU or CPU) → inject
embeddings into the decoder (`serve.c` image-pad expansion; `hip.c` OP_EMBED/OP_RMSNORM row injection).

Two architectures auto-detected from `clip.vision.projector_type`:
- **`qwen3vl`** (Qwen3.8/Saluki) → scalar FMA kernels (`ie_vis_layernorm`, `ie_vis_gemm_q8/f16/f32`,
  `ie_vis_rope2d`, `ie_vis_attn`) — no WMMA.
- **`inkling2v`** (Inkling-2-Mini) → RDNA4 WMMA kernels (`ie_vision_wmma_r14.inc`), the "24.4× faster" suite.

| Stage | gfx1100 status |
|---|---|
| Decode `data:image` / `file://` → RGB (`decode_image_rgb`) | ❌ Linux stub (Windows WIC only) |
| Resize/normalize/patch/RoPE (`prep_inputs` etc.) | ✅ portable |
| ViT + projector encode (`vit_run_gpu`/`vit_run_cpu` + `ie_vision_kernels.hsaco`) | ❌ hsaco not built; BF16 unsupported |
| Embedding injection (serve.c / hip.c) | ✅ portable |

## Blockers (all must be cleared for "working")

1. **Linux image decode is a stub.** `engine/src/vision.c:625-628` returns "image decoding requires
   Windows WIC" on non-Windows. B64/file plumbing (`url_to_bytes`) is fine; only pixel decode is missing.
2. **The target mmproj is all-BF16, and BF16 is unhandled.** `mmproj-BF16.gguf` (461 MB) has BF16
   (GGUF type 30) for every `attn_qkv/attn_out/ffn_up/ffn_down` and `mm.0`/`mm.2` weight; `patch_embd`
   and LN/biases are F32. `cpu_gemm_range` (vision.c ~1422) and `gpu_gemm_t` (vision.c:1281) handle only
   Q8_0 (8) and F16 (1); type 30 → `ie_die`.
3. **`ie_vision_kernels.hsaco` is not built for gfx1100.** `engine/Makefile` target `gfx1100:` omits it,
   and the kernel file has two gfx1201-only constructs (next section).

## What was verified empirically (reproducible)

### Scalar qwen3vl kernels port with one asm change
Omitting `ie_vision_wmma_r14.inc` and swapping `s_wait_dscnt`→`s_waitcnt lgkmcnt(0)` builds a valid
gfx1100 hsaco. Register/LDS profile:

| Kernel | VGPR | LDS |
|---|---|---|
| `ie_vis_layernorm` | 14 | 32 B |
| `ie_vis_gemm_q8` | 102 | 16,896 B |
| `ie_vis_gemm_f16` | 85 | 8,704 B |
| `ie_vis_gemm_f32` | 85 | 8,704 B |
| `ie_vis_rope2d` | 19 | 0 |
| `ie_vis_attn` | 38 | 24,576 B |

Pure FMA ("CUDA-core") kernels — no matrix cores.

### The RDNA4 WMMA Vision Suite also compiles+links for gfx1100
With exactly **two** changes it builds a valid hsaco:
- add `#include "ie_wmma_gfx11.inc"` to `ie_vision_kernels.c` (the existing gfx12→gfx11
  "fragment contract" bridge; validates `__builtin_amdgcn_wmma_*_w32_gfx12` on gfx1100).
- fix `lbarrier`'s `s_wait_dscnt 0x0` → `ie_wmma_gfx11.inc`'s `IE_WAIT_LDS` pattern.

Resulting gfx1100 WMMA kernels: `ie_vis_gemm_wmma_f16` 116 VGPR / 12,288 B LDS,
`ie_vis_gemm_wmma_q8` 108 VGPR / 12,288 B LDS, `ie_vis_attn_wmma_hd64` 100 VGPR / 16,384 B LDS
(all 0 spills), `layernorm_f16` 23, `patch_prep_f16` 24, `merge_2x2_f16` 13.

The fp16 bridge path used (`ie11_wmma_f16`) is already validated by `tools/wmma_gfx1100_check.c
--bridge` (run by `make gfx1100-check`).

### Confirmed gfx1201-only constructs in the kernel file
- `engine/kernels/ie_vision_kernels.c:25` — `s_wait_dscnt` (RDNA4; gfx1100 wants `s_waitcnt`).
- `engine/kernels/ie_vision_kernels.c:387` — unconditional `#include "ie_vision_wmma_r14.inc"`;
  its `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` requires RDNA4 `wmma-128b-insts` feature
  (compiler: "needs target feature wmma-128b-insts").

### Tooling & validation harness
- `engine/tests/vision_test.c` — qwen3vl GPU↔CPU↔`llama-mtmd-debug` oracle + a 1344×768 timing case.
- `engine/tests/inkling2_vision_test.c` — Inkling-2 parity.
- `engine/tools/gguf_tensors.py` — dump GGUF tensors/shapes/types (used to confirm BF16).
- `vision_test` defaults to a Q8_0 mmproj (`mmproj-Underdog-Saluki-27B-1.0-Q8_0.gguf`) **not present
  locally**; the only available Qwen3.8 projector is BF16 (`mmproj-BF16.gguf`).

## Efficiency analysis

- gfx1100 **has** native WMMA, and the whole LLM path already uses it via `ie_wmma_gfx11.inc`. The
  efficient Qwen3.8 image path reuse vector exists but is not wired to `qwen3vl`.
- Scalar path is ~24× slower than WMMA (README: Inkling-2 WMMA 53.4 ms @ 1040×1040 vs "24.4× faster
  than scalar ViT" → scalar ≈ 1.3 s at that size).
- WMMA carve-outs: the R14 suite is inkling2v-only and targets `hd=64`; Qwen3.8 is `hd=72`, so a
  `qwen3vl` WMMA path needs new host dispatch + an hd-72 attention variant. GEMM engine reuses cleanly.
- "Zero persistent VRAM" design re-streams the 461 MB projector over PCIe per image (~15–20 ms); the
  8-slot embedding LRU dedups repeats. Acceptable for now.
- BF16→F16 conversion at load is precision-safe (F16 has *more* mantissa bits than BF16; exponent
  range is irrelevant for ViT values) and is the lowest-risk correctness route.

## Recommendations

### Phase 1 — make it work (low risk)
1. **Linux decoder**: vendor `stb_image.h` (available at `/home/igor/opt/nib/third_party/stb_image.h`)
   behind the existing `#ifdef _WIN32` (keep WIC on Windows). alternates: system `libjpeg`/`libpng`.
2. **BF16 projector support**: convert BF16→F16 once in `vision_open`; mirror in `cpu_gemm_range`
   (CPU parity) and feed F16 to `gpu_gemm_t`.
3. **Build the hsaco**: add `ie_vision_kernels.hsaco` to the `gfx1100:` Makefile target; apply the two
   kernel fixes (bridge include + asm, both `#if defined(__gfx1100__)` guarded).
4. **Validate**: `vision_test` GPU↔CPU↔mtmd on the BF16 (or converted-F16) mmproj, + `ie-serve`
   `data:image/...;base64` round-trip smoke test.

### Phase 2 — make it efficient
5. **qwen3vl WMMA GEMMs**: new F16 WMMA kernels reusing R14 GEMM engine + bridge, for
   `qkv` (1152→3456), `out` (1152→1152), `up` (→4304), `down` (→1152), `mm.0`/`mm.2` (4608).
6. **hd=72 WMMA attention**: keep scalar `ie_vis_attn` initially (generic, hd≤96); WMMA variant only
   if attention dominates profiling.
7. *(Optional)* persistent projector-weight residency to drop the per-image PCIe stream.

### Do NOT do now
- Native BF16 WMMA pipeline (`ie11_wmma_bf16` exists): more work than F16 conversion, no accuracy gain.
- Inkling-2 vision: WMMA suite already compiles for gfx1100, but the Inkling-2 LLM isn't ported.

## Key reference files

- Active prior handoff: `handoff/2026-11-28-21-53-15-gfx1100-next-perf-opportunities.md`
- Running guide (options & numbers): `RUNNING_GFX1100.md` (line ~139: `--mmproj` "not validated on gfx1100")
- Vision host: `engine/src/vision.c`, `engine/src/vision.h`
- Vision kernels: `engine/kernels/ie_vision_kernels.c`, `engine/kernels/ie_vision_wmma_r14.inc`,
  `engine/kernels/ie_wmma_gfx11.inc` (gfx12→gfx11 WMMA bridge)
- Vision tests: `engine/tests/vision_test.c`, `engine/tests/inkling2_vision_test.c`
- Build: `engine/Makefile` (`gfx1100:` target), `engine/tools/build-vision-kernels.sh`
- GGUF inspect tool: `engine/tools/gguf_tensors.py`
- Serve/mmproj docs: `engine/SERVE.md`, `README.md` (§ ViT vision)

## Build/run environment

- Compiler: `/opt/rocm/bin/amdclang` (clang 24.0.0git), linker `/opt/rocm/lib/llvm/bin/ld.lld`.
- gfx1100 kernel compile line (mirror the Makefile recipe):
  `amdclang -x c -std=c11 --target=amdgcn-amd-amdhsa -mcpu=gfx1100 -nogpulib -O3 -Icore -Ikernels ...`
- Target model: `unsloth/Qwen3.8-27B-GGUF` snapshot `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`
  (`Qwen3.8-27B-UD-Q4_K_XL.gguf`); projector `mmproj-BF16.gguf` (same snapshot).
- Env (from `engine/serve-gfx1100.sh`): `IE_Q5K_NATIVE=1 IE_EMBED_HOST=0 IE_GEMM_MIN=17
  IE_SALUKI_KERNELS=0 IE_INKLING_KERNELS=0 IE_MK=1 IE_GDN_SPLIT=2`.

## Gotchas

- `engine/kernels/ie_kernels.c`, `engine/src/gen.c` are CRLF — preserve line endings (also mind when
  editing `vision.c`/`ie_vision_kernels.c`; check with `file`/`git diff`).
- Rebuild `gfx1100-q8`, `gfx1100-q5`, `gfx1100-q4` together after kernel edits.
- `engine/build-gfx1100/` is git-ignored and disposable.
- `ie_wmma_gfx11.inc` is `#include`d at the **top** of `ie_kernels.c`; `ie_vision_kernels.c` currently
  does **not** include it — that is the single gap preventing WMMA vision from building on gfx1100.

## Suggested skills

- `git-commit` — when the Phase-1 changes become validated commits.
- `dev-log` — timestamped entries as decode/BF16/kernel work lands.
- `pi-lens-lsp-navigation` / `pi-lens-ast-grep` — navigating `engine/src/vision.c` (1.9k lines),
  `engine/src/hip.c` (large, mixed line endings), and `engine/kernels/ie_vision_*.inc`.
- `parse-document` — unnecessary here (no document work); do **not** invoke.