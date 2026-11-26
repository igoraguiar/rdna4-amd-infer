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
chunk 128 ~800 -> ~830. `make gfx1100-check` passes. Not verified at the time: real-model
greedy output, gfx1201 build. Subsequently verified: the 64-token greedy MTP run matches
bridge-vs-native (`attn-native/mtp-bridge-512.log` vs `mtp-native-512.log`, attention
session) and the gfx1201 shared module compiles cleanly (fresh build in 2026-11-26,
only a benign unused-function warning that the kx_nib guard now removes).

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
slower (54 ms). Logits bit-identical to split 1 (1,500-token prompt).
`serve-gfx1100.sh` defaults it to 2 and the engine defaults to 1. Per-wave
latency was unchanged, leaving the gfx11 BF16 pair shim as the next target.

### Native gfx1100 GDN recurrence

`ie_gdn_seq_wmma_gnorm` keeps the state and accumulators in the gfx11 layout. It
loads replicated A fragments from LDS and uses half-wave exchanges to build B,
preserving the bridge's BF16 product and K order. The gfx1100 kernel goes from
2,944 static `ds_bpermute_b32` instructions to zero and uses 250 VGPRs with no
spills. At split 2 on the RX 7900 XTX, the median synthetic 48-head kernel time
went from 0.122 to 0.063 ms for 128 tokens and from 0.412 to 0.206 ms for 512.
Raw output, fused quantized output, and recurrent state matched bit for bit
across 45 cases covering split 1/2/4 and partial 16- and 32-token tiles.
On Qwen3.8-27B UD-Q4_K_XL with 2,049 input tokens, the profiled GDN cost
dropped from 33.0 to 23.0 ms per 512-token chunk. Median throughput over
three uncached 3,104-token HTTP requests rose from 1,016.2 to 1,033.2 tok/s
at chunk 512 and from 851.0 to 865.5 tok/s at chunk 128.

Saved log-probabilities were bit-identical on two 1,501-token prompts
with chunks of 128 and 512.
The bridge and native modules produced the same 64 greedy tokens in one
`--draft 5` run. The gfx1100 regression suite passed, including the wide
Qwen fixture. The shared gfx1201 module compiled, with runtime verification
on gfx1100.

### Native gfx1100 prompt attention

`ie_attn_pl` keeps the QK and PV accumulators in the native gfx11 layout.
It loads replicated K, Q, and V fragments and uses half-wave exchanges for
the softmax inputs, packed probabilities, and output stores. The FP16 KV
kernel uses 247 VGPRs with zero spills and removes all 1,032 static
`ds_bpermute_b32` instructions from the bridge version.

On the RX 7900 XTX, the median direct kernel time at position 1,536 and
chunk 512 fell from 2.417 to 0.807 ms. On the pinned Qwen3.8-27B
UD-Q4_K_XL with 2,049 fixed input IDs, the attention row fell from 26.8 to
7.9 ms per 512-token chunk. Profiled prefill rose from 1,073.2 to 1,108.0
tok/s. For three uncached 3,104-token HTTP requests per build and chunk
size, median prefill throughput including HTTP overhead improved from
1,033.2 to 1,084.0 tok/s at chunk 512 and from 862.0 to 904.2 tok/s at chunk
128. Saved log-probabilities matched bit for bit on both 1,501-token
prompts at their respective chunk sizes, as did all 64 greedy tokens in
the draft-5 run. The gfx1100 regression suite passed. The gfx1201 shared
module compiled. Runtime coverage was on gfx1100.

Direct comparison passed 36 bitwise cases each for FP16 and Q8 KV,
covering partial tiles, fused Q8 output, and both Q input paths. At
position 7,680 and chunk 512 the Q8 kernel took 2.893 ms with the
occupancy target and 3.204 ms with the target removed, compared with
10.022 ms through the bridge. The benchmark logs and modules are in
`engine/build-gfx1100/attn-native/`.

### Two K blocks per step in ie_gemm_kx (2026-11-26)

Reducing the step from four 32-element blocks to two cut LDS use from
52 to 28 KiB and VGPRs from 255 to 202. All ten Q5_K and IQ4_XS cases
matched bit for bit. Latency increased in every case. At 5,120 x 17,408
and chunk 512, median Q5_K latency rose from
1.599 to 1.702 ms and IQ4_XS rose from 1.483 to 1.524 ms. The experiment
is saved under `engine/build-gfx1100/kx-kb2/`.

### Two K blocks per step, JG=4 (2026-11-26, follow-up)
`ie_gemm_kx`: GK_KB 4 -> 2 with KX_JG 2 -> 4 (one unpack feeds 4 token tiles,
GK_R stays 128, GK_WJ 8). kx-kb2's resource win (LDS 52 -> 28 KiB, 255 -> 202
VGPRs) and the JG=2 -> 4 unpack amortization were combined; jg4kb4 spills (193
VGPRs, documented above). Bitwise identical to the baseline. Direct timing
(bench.py, kinds 5/6, rows x cols, t) shows the smaller step dominates the win:
kind=5: 135x256 t=129 0.0283 -> 0.0293; 5120x17408 t=128 0.4565 -> 0.5272;
t=512 1.5650 -> 1.6868; 17408x5120 t=512 1.4750 -> 1.5593; 10240x5120 t=512 0.8642 -> 0.9153.
kind=6: 135x256 0.0160 -> 0.0157; 5120x17408 t=128 0.4320 -> 0.4454; t=512 1.4622 -> 1.4924;
17408x5120 t=512 1.3908 -> 1.3887; 10240x5120 t=512 0.8539 -> 0.8475.
Not merged. Experiment saved under `engine/build-gfx1100/kx-jg4kb2/`.

### Host-level prefill wins, 2026-11-26 (chunk 1024 + one batched embed)
`serve-gfx1100.sh`: default chunk 128 -> 1024 (arena 52 MB -> 276 MB, ~4.1 GB free,
no kernel changes). New `ie_embed_q8_batch` (kernels/ie_kernels.c): one launch per prompt
chunk (grid.y = T, one wave per block, 8 blocks per workgroup) instead of one per token,
with an H2D upload of the token ids through a 16-slot pinned ring (the Inkling-2 pattern).
Wired in `run_ops` for the non-Inkling2 archs: gated on `T > 1`, Q8 embedding,
`escale` in {0, 1}, no vision rows, and the megakernel-not-active (else the per-token launches
stay, so MTP verify with the megakernel is untouched). `IE_EMBED_BATCH=0` forces the per-token
path (A/B testing). On Qwen3.8-27B UD-Q4_K_XL (2,049 synthetic tokens), this tree:
chunk 128: 933.4 tok/s; chunk 512: 1,118.0 tok/s (+ batched embed; the pre-change tree: ~1,099);
chunk 1024: 1,180-1,185 tok/s (per-token at 1024 with the same tree: 1,159).
The launcher's default is chunk 1024.
Byte-identical log-probabilities (--kld-save/-kld over every scored position) between the
batched and per-token paths at chunk 1024; `make gfx1100-check` green.
The handoff's "remove the 1,127 fillBuffer launches (33 ms) from the prefill path" is a
misidentification: those fillBuffers happen during model load (the streaming-load slab
memsets and the ~175 H2D copies), never in the timed prefill. They are one-time, 32.6 ms over
the whole load. Left unchanged.
