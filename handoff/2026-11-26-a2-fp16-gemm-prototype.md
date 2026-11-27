# gfx1100: A2 fp16-in-LDS GEMM prototype — gate met (standalone), not integrated

Branch `gfx1100-qwen38-poc`, HEAD `01d4f40` (unchanged; nothing committed this session).
Prototype sources (untracked, copied out of the git-ignored build dir): `engine/tools/a2_proto/`.
Work dir with all variants/hsacos: `engine/build-gfx1100/kx-a2/` (git-ignored, disposable).

## Correction to the analysis handoff: the WMMA ceiling is ~60 T MAC/s, not 123-137

`tools/a2_proto/peak.c` (register-fed, 8 independent accumulators, 768-1536 WGs):
fp16 WMMA 55-60 T MAC/s, int8 WMMA 60-61 T MAC/s. This matches AMD's 123 TFLOPS fp16 spec
(= 61 T MAC/s). The old `analysis/w2.c` reads wave-uniform, loop-invariant LDS addresses and
over-reports by ~2x. Consequences:
- `ie_gemm_kx` today runs at 27-31 T MAC/s = 45-52% of peak (not 22%).
- the A2 "50-60 T MAC/s" target is ~100% of peak: unrealistic. Realistic: 40-45 (70-75%).
- int8 and fp16 WMMA have the same rate on gfx1100 (this part of the analysis holds).

## Result (standalone A/B harness, same process, interleaved trials, GPU idle)

`ie_gemm_a5` (`tools/a2_proto/a5.c`, built with `-DA5_R=64u`), vs committed `ie_gemm_kx`:

| shape (kind rows x cols x T) | kx ms | a5 ms | speedup | a5 T MAC/s |
|---|---:|---:|---:|---:|
| Q5_K 5120x17408x512 (gate) | 1.54-1.58 | **1.134-1.170** (median ~1.14) | 1.35x | 40 |
| IQ4_XS 5120x17408x512 | 1.47-1.50 | 1.14-1.17 | 1.28x | 40 |
| Q5_K 17408x5120x512 | 1.44 | 1.10 | 1.31x | 41 |
| Q5_K 10240x5120x512 | 0.86 | 0.66 | 1.30x | 41 |
| Q5_K 5120x17408x1024 | 2.85 | 2.14 | 1.33x | 43 |
| IQ4_XS 5120x17408x1024 | 2.73 | 2.14 | 1.28x | 43 |
| Q5_K 17408x5120x1024 | 2.83 | 2.18 | 1.30x | 42 |
| IQ4_XS 6144x5120x1024 | 0.94 | 0.76 | 1.23x | 42 |
| Q5_K 135x256x129 (edge) | 0.023 | 0.018 | 1.33x | — |

Gate "standalone Q5_K 5120x17408x512 under 1.15 ms": **met in absolute terms (median ~1.14 ms)**,
narrowly; the same-run ratio is 1.35x (the 1.70 ms baseline in the old handoff was a noisier
measurement; kx measures 1.54-1.64 ms in this harness). Plus the activation conversion
(`ie_q8_f16n`, currently 0.01-0.05 ms, unoptimized): 1.185 ms with it.

Numerics (vs an f64 reference built from the same random blocks, `REF=1 python3 ab3.py ...`):
kx 1e-7 relative rms (essentially exact); a5 **3.5e-4 rms, 2.4e-3 max** relative to output rms
(fp16 rounding of weights and activations). Must be validated on the real model with
`ie-run --ppl --kld-save` + `make gfx1100-check` (tolerances there may need a fp16 allowance).

## Design of ie_gemm_a5 (what worked)

- Workgroup = 64 rows x 256 tokens, 8 waves; wave = 32 rows x 64 tokens (2x4 tiles, 64 f32 acc).
  K step 64 (2 blocks), single LDS buffer (two barriers per step), row stride 36 dwords. 215 VGPRs, 45 KB LDS.
- Weights: waves 0-3 only (thread = row t/2, block 2s + (t&1)): one 16-byte load per thread, 2 register
  sets of prefetch; dequant to fp16 in **natural K order**: `v_perm(0x64646464, nibbles, sel)` builds
  two `0x64xx` halves (= 1024 + q), Q5 bit 4 merged per word with one `mul_u24` spread
  (`((h >> s) & 0xF0) * 0x00204081 & 0x10101010`), then `pk_add(-1024)` + `pk_fma(ds, -dm)` (exact q,
  one rounding). IQ4_XS: `ie_iq4_map` then xor 0x80 and the same trick with -1152.
  The next step's dequant runs after the barrier, alongside this step's WMMA (software pipeline).
- Activations: pre-converted once per GEMM by `ie_q8_f16n` into K panels
  `xh[(b/2) * nx * 64 + row * 64 + k]` (fp16 of q * d, natural order): staging is a coalesced
  16-byte copy (8 threads per 128-byte line), all 8 waves.
- Same kernel arguments as `ie_gemm_kx` except `X` -> `xh` and `xs` -> `nx` (Q8 rows in the panel);
  `list/offs/xdiv/res` paths are written but only the dense (list = NULL) path was tested.

## What did not work (measured, reverted in the prototype)

- v1 (`a2.c`): in-kernel int8->fp16 activation conversion with 8-byte per-lane loads: parity with kx.
  Cause: scattered narrow global loads (each wave load touching 16 lines). Prefetch depth 1/2/4 flat.
- Hand-interleaving the dequant words between K16 WMMA groups (`A4_SPLIT=1`): 6% worse.
- 128 x 128 workgroup (a4): 1.21-1.25 ms; the dequant per MAC (each weight once per 128 tokens) was
  the remaining cost. 64 x 256 halves it -> 1.14 ms.
- 32 x 512 workgroup: spills (256 VGPRs, 116 spills) and 78 KB LDS. Not viable.
- Halving LDS fragment reads: only ~5%: LDS read bandwidth is not the limit.

## Ablation numbers that explain the budget (5120x17408x512)

math only, no barriers ~0.95 ms; + barriers ~1.02; + dequant (128x128 tile) ~1.22; 64x256 tile 1.14.
The 5120-row shapes lose ~8-10% to 160 workgroups on 96 CUs (83% fill); split-K by 3 (480 WGs)
would fix it but needs a deterministic reduction.

## Next steps (in order)

1. Integration behind an env switch (`IE_GEMM_A2=1`, default off until KLD is clean), keeping
   `ie_gemm_kx` as the fallback: add `ie_gemm_a5` + `ie_q8_f16n` to `kernels/ie_kernels.c`
   (respect CRLF: edit in place), allocate the fp16 panel buffer in the arena
   (T x cols x 2 bytes: 35.6 MB for 1024 x 17408), launch the converter once per distinct GEMM input
   (gate and up share one), grid `(rows + 63) / 64, (T + 255) / 256`.
2. Validate: `make gfx1100-check`, `ie-run --ppl --kld-save` KLD vs the int8 path, prefill tok/s at
   chunk 1024 (expected ~+15-17% end to end from Q5_K/IQ4_XS alone: 68% of prefill x 1.3x).
3. Speed up `ie_q8_f16n` (thread per 16-byte chunk; or fuse into the producers of the Q8 rows).
4. Q6_K / Q4_K / Q8_0 entries in the same family (another ~24% of prefill).
5. Optional: split-K for the 5120-row shapes; LDS double buffer with an XOR swizzle (40 KB).

Commands: `cd engine/tools/a2_proto && SRC=a5.c ./build.sh a5_64.hsaco -DA5_R=64u &&
R_A=64 T_A=256 KN=ie_gemm_a5 CN=ie_q8_f16n NOCONV=1 TRIALS=16 python3 ab3.py a5_64.hsaco 5,5120,17408,512`
(`NOCONV=1`: converter run once outside the timing; `REF=1`: f64 reference check, small shapes only).
