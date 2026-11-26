# gfx1100 (RX 7900 XTX) analysis and improvement proposals

Date: 2026-11-26. Branch `gfx1100-qwen38-poc`, HEAD `5f3cd05`, tree clean.
Model: Qwen3.8-27B UD-Q4_K_XL (64 layers, dim 5120, ffn 17408, 16.99 GB of weights).
GPU idle, desktop active, ROCm under `/opt/rocm` (Clang 24). Nothing in the tree was changed.
Microbenchmarks and traces: `engine/build-gfx1100/analysis/` (see its README.txt).

## 1. Measurements (this session)

### End to end (`ie-run`, 2,049-token synthetic prompt)

| Run | Result |
|---|---|
| Prefill, chunk 256 / 512 / 1024 | 1,040 / 1,099-1,108 / 1,166 tok/s (2,049 tokens, includes one decoded token) |
| Plain decode | 39.4 tok/s, 25.38 ms/token, 669 GB/s of weights (960 GB/s peak) |
| MTP `--draft 3` (ie-run default) | 109.9 tok/s, 97.9% accepted, 3.66 tok/step |
| MTP `--draft 5` | 148.6 tok/s, 96.3% accepted, 5.57 tok/step (synthetic tokens: acceptance is not representative of text) |
| `IE_GEMM_H=1` (existing fp16 GEMM for Q4_K) | 901 tok/s: `ie_gemm_q4k_h`/`_h256` take 574.7 ms vs 120.4 ms for int8 `ie_gemm_q4kr` (4.75x slower) |

Clocks under load: 2.29 GHz and 231 W during `ie_gemm_kx`; 3.04 GHz and 327 W (power cap) during a pure
WMMA loop; 2.9 GHz / 327 W, memory 1,249 MHz during decode.

### Where a decode step goes (rocprofv3 kernel trace, plain decode, 656 launches per token)

| Part | ms/token | Share |
|---|---:|---:|
| `ie_gemv_q5kq8` (158 launches) | 10.47 | 41% |
| `ie_gemv_iq4xsq8` (71) | 5.01 | 20% |
| `ie_gemv_q6kq8` (43) + `q4kq8` (31) + `q8q8` (78) | 5.86 | 23% |
| `ie_attn_long`, `ie_rmsnorm_mt` (129), `ie_gdn1` (48), `ie_swiglu`, rope | 2.32 | 9% |
| inter-kernel gaps (launch latency) | 1.7-2.7 | 7-11% |

The five GEMV families read 16.99 GB in 21.35 ms: 796 GB/s inside the kernels (83% of peak). The
remaining ~20% of the step is small kernels and launch gaps, not weight bandwidth.

### Where prefill goes (2,048 tokens in chunks of 512, kernel trace)

| Part | ms | Share |
|---|---:|---:|
| `ie_gemm_kx` (Q5_K + IQ4_XS, 916 launches) | 1,264 | 69% |
| `ie_gemm_q6kr` / `q4kr` / `q8r` | 131 / 120 / 89 | 24% |
| `ie_gdn_seq_wmma_gnorm` + `ie_gdn_wy_wmma` + `ie_gdn_prep_ring` | 64 + 23 + 13 | 5.5% |
| `ie_attn_pl` | 29 | 1.6% |
| `ie_swiglu` (256) | 26 | 1.4% |
| `ie_embed_q8`: one launch per token (2,049), `fillBuffer` (1,127), `ie_rmsnorm_mt` | 15.5 + 32.6 + 14.8 | 3.5% |

Per 512-token chunk the model needs 12.67 TMAC (Q5_K 49.5%, IQ4_XS 29.6%, Q6_K 8.7%, Q4_K 8.1%, rest 4%).
`ie_gemm_kx` runs Q5_K at 27-28.5 T MAC/s and IQ4_XS at ~31 T MAC/s (direct: 5,120 x 17,408 x 512 in
1.60-1.67 ms), i.e. 55-63 TFLOPS, 36-41% of the advertised 153 INT8 TOPS.

### Hardware ceilings (microbenchmarks, `analysis/w2.c`)

- WMMA-fed-from-LDS loop, 8 independent 16x16x16 chains per wave-step: **int8 and fp16 run at the same
  rate** (123-137 T MAC/s at ~3 GHz, about 200-230 MACs per clock per SIMD). On RDNA3 the int8 WMMA has no
  throughput advantage over fp16; RDNA4 (the design target of these kernels) has 2x int8 over fp16.
- VALU: 1 wave-instruction per clock per SIMD, 2 when paired into `v_dual_*` (VOPD).
- So one WMMA costs about 20-25 issue slots, during which 20-25 VALU instructions (40-50 with VOPD) fit.

### Why `ie_gemm_kx` is at ~22% of the WMMA-fed rate (ISA, `llvm-objdump` of the committed hsaco)

Per wave per K step (4 blocks of 32 = 128 K, 16 rows x 128 tokens): 64 WMMA, ~1,480 VALU issue slots
(epilogue per 16x16 tile pair: 8 `sub`, 8 `mul` (sw*dx recomputed per k), 8 `fmac`, 8 `fmac` for the min term,
plus the nibble unpack: `v_perm`, `v_mul_lo_u32`, `v_bfi`, ...), ~1,067 scalar instructions (273
`s_delay_alu`, 155 `s_waitcnt`, 177 `s_and_saveexec` + 201 branches/exec restores from the clamp and
`if (k >= nk)` predication, 185 `s_or_b32`). The measured time (about 14,000 clocks per workgroup step)
matches WMMA 34-45% + VALU 35-45% + scalar 15%: the kernel is issue-bound, with only 2 waves per SIMD
(255 VGPRs, 52 KiB LDS: one workgroup per CU) and `s_barrier`s every step. The grid for 5,120 x 512
is 40 x 4 = 160 workgroups on 96 CUs: 83% utilisation.

## 2. What this means

1. The int8 WMMA + per-32-element scale epilogue that is right on RDNA4 is the wrong formulation on
   RDNA3: int8 buys no WMMA rate here, and its epilogue costs 3-4 VALU per output element per 32-element
   block. Every ablation so far (2x2 tiling, scale math, 2-block steps, JG=4) only moved work inside the
   same issue budget, which is why they were flat or slower.
2. The existing fp16 attempt (`ie_gemm_q4k_h`, RDNA4 shape: 64 rows x 512 tokens per workgroup, 128
   accumulator VGPRs, 38 VGPR spills, 46 KiB LDS) is not evidence against fp16 on RDNA3; it is evidence
   against that tile.
3. Decode is already at 83% of memory bandwidth inside the GEMVs; plain decode cannot pass ~45-47 tok/s.
   The path to the 100 tok/s goal is MTP (already 110-149 tok/s on synthetic text) plus removing the 20%
   of the step that is launch gaps and tiny kernels.
4. Free wins exist in the host path: chunk 1024 (+6%), per-token embedding launches, buffer fills.

## 3. Proposals (ordered by expected gain per effort)

### A. Prefill toward 1,300+ tok/s

**A1. Host-level, no kernel work (~+7%). DONE 2026-11-26 (chunk 1024 + batched embed).**
`serve-gfx1100.sh` now defaults to `--chunk 1024` (1,166 -> 1,185 tok/s; arena 52 MB -> 276 MB,
~4.1 GB free; `gpu_chunk_clamp` allows 1024 for non-Inkling2). The batched embed
(`ie_embed_q8_batch`, grid.y = T, 8 blocks per workgroup, pinned 16-slot ring for the token ids,
Inkling-2 R2 pattern) replaced the per-token launches for non-Inkling2 models: one launch per
chunk (plus the MTP KV pass), 2,049 launches -> 5 on the 2,049-token prompt, and bitwise-identical
log-probabilities (byte-identical `--kld-save` dumps vs the per-token path at chunk 1024; KL = 0.000000,
top token 100%; `make gfx1100-check` green). `IE_EMBED_BATCH=0` forces the per-token path. Measured:
chunk 128: 933.4 tok/s; chunk 512: 1,118.0 (pre-change: ~1,099); chunk 1024: 1,180-1,185
(per-token at 1024 with the same tree: 1,159).
*Correction to the fillBuffer note:* the 1,127 `fillBuffer` launches (~33 ms) are NOT in the timed
prefill path. A 2,049-token trace shows ALL 1,125 fillBuffers and 175 copyBuffers between the model
load and the first `ie_embed_q8` (the streaming load's slab memsets and H2D copies). They are
one-time, ~33 ms over the whole load, and identical at every chunk size; leaving them alone was
the right call.

**A2. A new RDNA3 GEMM family: dequantize to fp16 in LDS, fp16 WMMA, no per-block math (main item).**
For each workgroup tile, once per K step: dequantize the 128 x 32 weight block to fp16
(w = d*sc*q - dmin*m; IQ4_XS through its table, Q6_K/Q4_K/Q5_K/Q8_0 likewise) into LDS, stage the fp16
activations (from `ie_q8_f16`), and run the K loop as pure WMMA chains into one f32 accumulator per
output element. Costs per WMMA: 20-25 issue slots (same as int8) + about 1 VALU (the dequant of 32
weights per lane is shared by 8 token tiles) + LDS reads. That replaces today's 25-35 VALU + ~17
scalar slots per WMMA. Design constraints that the failed `ie_gemm_q4k_h` violated:
- per-wave state small enough for 2 workgroups per CU: 16 rows x 64 tokens per wave (32 accumulator
  VGPRs, target <= 96 VGPRs total), LDS <= 32 KiB per workgroup with a 64-element K step;
- 4 or more independent WMMA chains per wave (token tiles), double-buffered A and B fragments,
  no `s_barrier` inside the K step (LDS ring with `s_waitcnt` only);
- separate entry per weight kind (dequant routine inlined), no `kind` branches, no exec-mask
  predication in the loop (clamp addresses once, as the KX_T=128 code does);
- grid multiple of 96 CUs: 128 x 128 tiles give 160 workgroups for 5,120 rows (83%); use 64 x 128
  tiles or split-K over the 2 token halves of a 1,024 chunk to fill the machine.
Expected: Q5_K and IQ4_XS from 27-31 to 50-60 T MAC/s (1.7-2.1x); with Q6_K/Q4_K/Q8_0 moved to the same
family (another 340 ms per 2,048 tokens) prefill of about 1,500-1,800 tok/s at chunk 1,024.
Gate before integration: standalone `5,120 x 17,408 x 512` Q5_K under 1.15 ms (1.4x) using
`analysis/bench_one.py` as the A/B harness; keep `ie_gemm_kx` as the fallback behind an env switch.
Numerics: fp16 weights add a 2^-11 relative rounding (about 1% of the energy of the existing 4-bit
quantization error); activations fp16 as `ie_q8_f16` already does. Validate with the existing KLD
harness (`ie-run --ppl --kld-save`) and the gfx1100 regression suite, not by bit-equality with the
int8 path (which cannot hold for a different summation order).

**A2-bis. Lower-risk variant if A2 stalls: restructure the int8 kernel.** Same tile/occupancy changes
(2 workgroups per CU, 16 x 64 per wave), hoist `sw*dx` out of the element loop (one `v_dual_mul` pair
per tile instead of 8 per k), precompute clamp addresses to drop the 380 exec-mask instructions,
remove `s_delay_alu` sources by giving the scheduler independent chains. Upper bound about 1.25-1.35x
(the epilogue's 3 VALU per element remain).

**A3. Non-GEMM prefill (about 220 ms per 2,048 tokens).** Fuse `ie_swiglu` (+Q8 quantization) into
the epilogue of the gate/up GEMMs (saves a 79 MB round trip per layer, 26 ms), batch `ie_rmsnorm_mt`
per chunk. `ie_gdn_seq_wmma_gnorm` (64 ms) is now 3.5%: further GDN work is below the GEMM work.

### B. Decode

**B1. Remove launch overhead (about 20% of a plain step, also paid twice per MTP step).** Options, in
order of fit with this code base: (a) capture the decode step as a HIP graph (the host already has
piecewise graph support for Inkling, `IE_INKLING_GRAPH`); (b) port the megakernel (`kernels/ie_mk.c`,
`IE_MK=1`, decode at 192 VGPRs on gfx1201) to gfx1100; (c) fuse the 129 `ie_rmsnorm_mt` and 48
`ie_gdn1` launches into neighbours (`gemv_norm_tail` exists). Plain decode 39.4 -> about 45 tok/s.

**B2. MTP is the 100 tok/s path; its per-step cost is verify (one full weight read, >= 21 ms) plus
drafts.** Measure `--draft 7` on text (it was faster on 2 of 4 prompts); every extra accepted token
per step is worth about 15%. B1 applies to both the verify and the draft sequences.

**B3. Fidelity before tuning drafts.** Greedy text equality is the wrong oracle: plain decode at
chunk 512 vs chunk 1 already differs on 4 of 12 prompts, so top-2 gaps near ties are common. Establish
an FP32-reference top-1 agreement / KLD over a corpus (the `--kld-save` path exists) as the acceptance
criterion for the GEMM changes too.

### C. Infrastructure

- Move `analysis/agg.py`, `bench_one.py` and the previous sessions' `pf.py`/`bench.py` from
  `build-gfx1100/*` into `engine/tools/` so the next session starts with a one-command prefill/decode
  kernel breakdown.
- `rocprof-compute` refuses gfx1100 (only gfx1150+); `rocprofv3 --kernel-trace` works and is enough.
- Clocks are power-limited (327 W): a WMMA-bound kernel also runs at a higher clock than the current
  VALU-heavy one (3.0 vs 2.3 GHz), which the T MAC/s estimates above do not count.
