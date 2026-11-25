# BACKLOG

- [ ] MTP support
- [ ] Image input support
- [ ] Improved prompt processing speed - Goal is near 1300 tok/s
- [ ] Improved token generation speed - Gol is around 100 tok/s

## 2x2 wave tiling in ie_gemm_kx: tried, slower (2026-11-24)
KX_WI=2 x KX_WJ=2 per wave (4 row waves x 2 token waves, GK_R stays 128, hip.c
unchanged), `make gfx1100-check` passed. Cold 3,104-token prefill: chunk 512
~940 -> ~880 tok/s, chunk 128 ~800 -> ~745. Reverted. Likely cause (not
profiled): halves LDS B loads per WMMA but doubles the A nibble unpack per
WMMA (one unpack feeds 2 WMMA pairs instead of 4), and unpack/scale math are
the measured VALU costs. Untried: more tokens per wave (WJ=8, GK_T=128), which
needs hip.c's 64-token grid changed.

### Follow-up: 128 tokens per workgroup (KX_T=128) worked
`ie_gemm_kx`: KX_T=128 tokens per workgroup, 16 rows x 128 tokens per wave, processed KX_JG=2 token
tiles at a time (the unpacked weights are reused across all 8; JG=4 spilled 193 VGPRs, JG=2 and 1: 0
spills). src/hip.c grids use (T + 127) / 128. Cold 3,104-token prefill: chunk 512 ~940 -> ~990 tok/s,
chunk 128 ~800 -> ~830. `make gfx1100-check` passes. Not verified: real-model greedy output, gfx12 build.

### Re-profile and ablations after KX_T=128 (chunk 512, 2,049 synthetic tokens, ms of ops)
Q5_K / IQ4_XS: baseline ~203-206 / ~111-113 (run-to-run noise ~±5). No min term 193 / 114; no
unpack (mask/shift/spread replaced by raw bytes) 203 / 107; no scale math 178 / 103; all three removed
149 / 86. Note: build ablations by deleting build-gfx1100/ie_kernels.{ll,o,hsaco} and calling the
sub-make with GPU_CFLAGS=...; `make gfx1100 GPU_CFLAGS=...` alone does not rebuild the .ll.

### Scale math, attempt 1 (reverted): zero WMMA accumulator + v_cvt_f32_i32
The gfx1100 asm fills the 0x4B400000 accumulator (8 VGPRs) with v_dual_mov for each j tile and k. Using a
zero accumulator (held in registers, 0 spills) and `__builtin_convertvector(c, f8)` instead of the bias
trick removed the fills but is slower: chunk 512 ~990 -> ~930 tok/s. v_cvt_f32_i32 apparently does not
dual-issue (VOPD) like the sub it replaces. Per element and K block the epilogue is sub, mul, fma, fma (4 VALU).

### GDN column split (IE_GDN_SPLIT)
ie_gdn_seq_wmma_gnorm with nv * split workgroups, each owning 128 / split value columns (idle waves only
stage LDS), then the separate ie_gnorm. Chunk 512 `ie_gdn` row: 38-41 ms -> 35-36 ms (split 2); split 4 is
slower (54 ms). Logits bit-identical to split 1 (1,500-token prompt). serve-gfx1100.sh defaults it to 2; the
code default is 1 (gfx12 untested). Per-wave latency is unchanged, so the rest is the gfx11 bf16 pair shim
(ie11_wmma_bf16_pair) in that kernel: a native-layout version is the larger remaining GDN win.
