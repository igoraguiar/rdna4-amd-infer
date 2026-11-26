# Handoff: gfx1100 prefill, KX_T=128, GDN split, speed logging

Date: 2026-11-25
Branch: `gfx1100-qwen38-poc` (nothing pushed). Head: `9feda7b`. Tree clean. `make gfx1100-check` passes.
Continues: `handoff/2026-11-24-17-19-03-gfx1100-prefill-native-wmma.md`

## Result

Cold 3,104-token prompt through ie-serve, Qwen3.8-27B UD-Q4_K_XL on RX 7900 XTX:

| | Start | Now |
|---|---|---|
| chunk 512 | ~940 tok/s | ~990 |
| chunk 128 | ~800 tok/s | ~830 |

Backlog target is ~1300 tok/s. Logits are bit-identical to the previous kernels (27B, 1,500-token prompts, 2 seeds, chunk 512 and 128).

## Commits (newest first)

- `9feda7b` `ie_gdn_seq_wmma_gnorm`: `IE_GDN_SPLIT` (1/2/4) splits the value columns across workgroups. Saves ~4-5 ms/chunk. `serve-gfx1100.sh` defaults it to 2. With split > 1 the fused gated RMSNorm is skipped and the separate `ie_gnorm` runs. Not honored with the saluki kernel.
- `5d19d67` BACKLOG: scale math attempt 1 (failed).
- `b1cffe1` ie-serve: prefill tok/s in the request summary line, plus `IE_SPEED_LOG=S` for live prefill and decode speed every S seconds. Prefill logging calls a weak `gpu_vis_sync()` per chunk, because chunks are queued asynchronously.
- `9d47ffe` BACKLOG: gemm_kx ablations.
- `dd1738b` `ie_gemm_kx`: KX_T=128 tokens per workgroup (was 64), token tiles processed in groups of KX_JG=2 (0 VGPR spills; KX_JG=4 spills). Main gain. The two dense K_GEMM_KX launches in `src/hip.c` use `(T+127)/128` tiles.

## Failed and reverted

- 2x2 wave tiling in `ie_gemm_kx`: slower.
- Zero-accumulator + `v_cvt_f32_i32` scale math: slower (cvt doesn't dual-issue like sub/mul/fma).
- The "no unpack" ablation was weak (only swapped the mask/shift/spread for raw/xor bytes), so don't over-trust it.

## Current profile (~498 ms/chunk of 512)

Q5_K `ie_gemm_kx` ~212 ms (floor ~149, about 55 ms of headroom), IQ4_XS ~114, GDN ~35-40, attention ~27.

## Next options, each worth roughly 2%

1. Native gfx11 bf16 WMMA layout for `ie_gdn_seq_wmma_gnorm` (~27 ms, maybe ~10 ms gain). It still uses the `ie_wmma_gfx11.inc` shim with `ds_bpermute` conversions. State registers and epilogue layouts change, so it's a careful multi-hour rewrite. Measure the shim's share first.
2. Native layout for `ie_attn_pl` (~26 ms). A tuned gfx12 fp16 flash-attention kernel with producer/consumer waves, so it's the riskiest.
3. Q5_K epilogue (~4 VALU ops per element per K block): no cheap idea left.

## Untested

- gfx12 build of the changed kernels
- `--draft`/MTP decode after these changes
- grouped/MoE callers of `ie_gemm_kx`
- contexts over 8K
- concurrent requests
- HTTP non-MTP decode loop with `IE_SPEED_LOG`

## Gotchas

- `engine/kernels/ie_kernels.c` and `src/gen.c` are CRLF. Edit with byte-preserving scripts. `ie_gdn_wmma.inc` and `serve.c` are LF.
- Ablation builds: `make gfx1100 GPU_CFLAGS=...` alone doesn't regenerate the `.ll`. Delete `build-gfx1100/ie_kernels.{ll,o,hsaco}` and call the sub-make directly.
- Profiling: `IE_PROFILE=2` for op level, `rocprofv3 --kernel-trace --stats -f csv` for kernel level. Prefill timing needs `gpu_vis_sync()`.
- Register limit is 255 VGPRs.
