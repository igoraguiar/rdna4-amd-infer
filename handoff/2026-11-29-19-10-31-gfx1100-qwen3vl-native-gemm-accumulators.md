# gfx1100 qwen3vl — R14 GEMM engine on native WMMA accumulators (GEMMs 3.1×, encode 245 ms)

Branch `gfx1100-qwen38-poc`. Continues `handoff/2026-11-29-16-13-00-gfx1100-qwen3vl-native-pv-accumulators.md`,
whose top remaining item was the R14 GEMM engine (~220 ms of ~312 ms of kernel time at 1344×768,
~16 TFLOP/s) because `ie11_wmma_f16` re-shuffled fragments on every call. Scope confirmed with the
user: accumulators only, tiling/LDS untouched, no bridge changes.

**Outcome: the two WMMA GEMMs chain their accumulators in the native gfx11 layout across the K loop.
GEMM kernel time 214.6 → 69.3 ms (3.1×), 1344×768 encode 388 → 245 ms (−37%), 5.9× vs the scalar
suite. GPU output is bit-identical to the previous commit (cb64 and 1344×768 raw dumps), the gfx1201
hsaco is byte-identical, and the gfx1100 kernels use *fewer* VGPRs (116 → 103, 108 → 95).**

## What was done

1. **Placement layer in `engine/kernels/ie_vision_wmma_r14.inc`** (same shape as the hd72 one):
   `vis_r14_gfrag` (replicated operand: `ie11_h16` on gfx1100, `vis_r14_h8` elsewhere),
   `vis_r14_gacc` (accumulator: native `ie11_f8` on gfx1100, `vis_r14_f8` elsewhere),
   `vis_r14_g_rep` (`ie11_rep_16` / identity), `vis_r14_g_mma` (native `v_wmma` / `_gfx12` builtin),
   `vis_r14_g_acc_out` (`ie11_from_native` / identity), `VIS_R14_GACC_ZERO`.
2. **`vis_r14_gemm_mma_ks`**: the four operand fragments are replicated once each and each feeds its
   two WMMAs; the four accumulators stay native for the whole K loop (main loop and the K%32==16
   tail). Main loop: **320 → 64 `ds_bpermute` for 8 `v_wmma`** (the compiler had already CSE'd the
   shared operand replications in the old code; what is gone is 32 C/D permutations per WMMA).
3. **`vis_r14_gemm_epilogue`**: takes the native accumulators and canonicalises all four **first**,
   wave-uniformly, then runs the untouched body (`acc` aliases `acc_n` on gfx1201). The epilogue
   needs the canonical layout because a lane's 8 elements are 8 consecutive m rows there, vs
   alternating rows natively, and it does bias/ls/res vector loads and 16 B stores with them.
4. **Docs**: `README.md`, `RUNNING_GFX1100.md`, `engine/SERVE.md` — 3.7× → **5.9×** vs scalar,
   0.40 s → **0.25 s** at 1344×768 (cb64 line refreshed from a stale ~130 ms to ~80 ms).

Not touched, on purpose: `ie_wmma_gfx11.inc` (shared with the LLM path), the BM=128/BN=64/BK=32
tiling and 12,288 B LDS layout, the barrier structure, `ie_vis_attn_wmma_hd64` (Inkling-2 only).

## Result (pinned `mmproj-Q8_0.gguf`, same-session A/B, identical instrumentation)

| | before (62e0ba4) | after |
|---|---|---|
| qkv / out / up / dn (kernel-only, N=4032, 27 blk) | 54.6 / 19.0 / 68.1 / 67.5 ms | **17.7 / 6.4 / 21.6 / 21.4 ms** |
| mm0 / mm2 (N=1008) | 2.5 / 2.9 ms | **0.8 / 1.2 ms** |
| all six GEMMs | 214.6 ms (~16 TFLOP/s) | **69.3 ms (~49 TFLOP/s of 3.40 TFLOP)** |
| attn hd72 (sync-timed, unchanged kernel) | 83.3–83.8 ms | 85.5–86.0 ms |
| ViT stage sum (ln, qkv, rope, attn, out, up, dn, mm0, mm2) | 303.8 ms | **160.5 ms** |
| 1344×768 encode (wall) | 388.2–389.2 ms | **244.7–246.7 ms** |
| 64→256×256 cb64 (wall) | 85.6–86.9 ms | **77.9–79.1 ms** |
| scalar suite (`IE_VISION_WMMA=0`) | 1453 ms | 1453 ms (5.9× gap) |
| `ie_vis_gemm_wmma_f16` / `_q8` regs gfx1100 | 116 / 108 VGPR | **103 / 95 VGPR**, 0 spills, LDS 12,288 B unchanged |
| gfx1201 `ie_vision_kernels.hsaco` | — | **byte-identical** to the HEAD build |
| GPU output | — | **bit-identical** (cb64 + 1344×768 embeddings, `cmp` of raw f32 dumps) |

Kernel-only = temporary sync after each GEMM's weight H2D, then launch → sync; the weight streams
themselves (PCIe) measured separately at ~49 ms per encode in both runs. Previous handoffs' "GEMMs
incl. weight streams" numbers are therefore not directly comparable to the rows above; the attention
row is (single launch, no H2D) and matches the last handoff's 85.3–85.5 ms.

## Validation

- `vision_test` ALL PASSED ×4 on the final clean build: cos_sim 0.999999827, max_abs_diff 0.0476456,
  row0 `[-0.2858,-0.6617,-0.3765]` — the previous commits' numbers, as expected from bit-identity.
  The `llama-mtmd-debug` oracle was not re-run (embeddings are byte-identical, so it cannot move).
- `IE_VISION_WMMA=0`: ALL PASSED, cos_sim 1.000000000.
- `wmma_gfx1100_check`: native, `--bridge`, `--bf16`, `--bf16-pair`, `--chain` all 0 mismatches.
- gfx1100 and gfx1201 vision kernels compile with 0 warnings; only `ie_vis_gemm_wmma_f16/q8` differ
  in the gfx1100 disassembly (every other kernel, incl. hd72 and hd64, instruction-identical).
- Tail paths are exercised by the model itself: `dn` has K=4304 (K%32==16 tail), `up` M=4304
  (M tail), mm0/mm2 N=1008 and cb64 N=16 (N tails). All bit-identical.
- **Negative control (negative)**: moving the canonicalisation under the divergent `gm >= M` /
  `gn >= N` guards did **not** change the output (0 / 5,160,960 entries). With these shapes the
  guards are shuffle-safe: gm differs by 8 between the half-waves, so `gm >= M` diverges only when
  M % 16 == 8 (all current M are multiples of 16), and `gn >= N` diverges across `rl`, but
  `ie11_from_native` reads its partner at `l ^ 16`, which shares `rl` and the predicate. The
  wave-uniform placement is still the rule (it is free and does not depend on those accidents), but
  `vision_test` cannot detect that particular misplacement — do not read a pass as proof of it.

## Remaining (perf tail, priority order)

- **Attention is the largest block again**: 85.5–86 ms of ~160 ms of kernel time. Unchanged items
  from the previous handoff: the 5th V/K tile is half padding (11% wasted WMMA; 64-WMMA + 8-scalar
  tail or an 80-wide variant); 144 VGPR / 1 WG/CU showed no measurable cost.
- **GEMMs at ~49 TFLOP/s**: per BK=32 step a wave now does 8 WMMAs, 64 shuffles, 16 LDS fragment
  reads, 6 LDS writes, 3 global loads and **2 barriers**. Next levers, in order of cheapness:
  (a) measure with rocprof whether the step is LDS-bandwidth or barrier bound;
  (b) two K steps per barrier pair (load 64 K into LDS, then 4 `mma_ks`) — LDS 12 → 24 KB drops
  5 → 2 WGs/WGP, so it is a trade to time, not a given;
  (c) the per-WG tile (BM=128×BN=64 over 8 waves) fixes 32 accumulators per wave; a wider per-wave
  tile would need 16+ accumulators (≥128 VGPR) and is not obviously a win at 1–2 WGs/CU.
- **Weight streams ~49 ms per encode** (27 × 4 GEMMs over PCIe; the projector is streamed per
  image by design, "zero-persistent-VRAM"). Residency would cost ~600 MB for the Q8_0 mix and
  overlap most of it — the VRAM-budget call is the user's.
- Patch embedding (`ie_vis_gemm_f32`, w_patch F32, K=1200) plus patch/pos H2D account for most of
  the ~35 ms between the stage sum + streams and the 245 ms wall; not profiled separately.

## Notes for the next session

- **Rule for the gfx11 bridge** (unchanged, now applied in the GEMM too): `ie11_from_native`,
  `ie11_to_native`, `ie11_rep_16`/`ie11_expand_16` and `vis_r14_xrow_f` are `ds_bpermute` shuffles;
  never call them under a divergent branch. See the negative control above for why a *passing*
  `vision_test` does not prove the placement was uniform.
- A native accumulator can be chained across `v_wmma` calls **and** read back only via
  `ie11_from_native`; both are bit-exact (`--chain`, and the bit-identical dumps here).
- `ie_vision_wmma_r14.inc` is vision-only: `ie_kernels.c` includes just `ie_wmma_gfx11.inc`. The
  "shared with the LLM path" caveat in the previous handoff applies to the bridge, not the engine.
- **Measurement method** used here (temporary, reverted): `IE_VIS_PROF` in
  `vit_run_qwen35_wmma_gpu`/`qwen_wmma_gemm` — sync after the weight H2D, time launch → sync per
  GEMM (stage id from the shape), sync → launch → sync for ln/rope/attn, weight streams summed
  separately, one `PROF N=…` line per encode. `IE_VIS_DUMP=<prefix>` in `vision_test.c` writes
  `<prefix>_cb64.bin` / `<prefix>_hd.bin` (raw f32 embeddings) for `cmp`.
- `IE_VISION_HSACO=<path>` overrides the vision hsaco outright (`resolve_vis_hsaco`), so the test
  can run any hsaco without copying `ie_kernels.hsaco` next to it. Build products are
  reproducible: a scratch rebuild of HEAD was byte-identical to the committed-time artifact.
- Register/LDS readout on Linux: `/opt/rocm/lib/llvm/bin/llvm-readelf --notes <hsaco>` and grep the
  yaml `.name/.vgpr_count/.vgpr_spill_count/.group_segment_fixed_size`; the repo's
  `tools/kernel_regs.py` hardcodes a Windows `.rocm-venv` readelf path. Instruction counts:
  `llvm-objdump -d --no-show-raw-insn`, split per kernel at `<name>:` lines.
- gfx1100 VGPR budget for the GEMM's occupancy: WGP mode, 12,288 B LDS → 5 WGs/WGP = 10 waves/SIMD
  → ≤153 VGPR keeps occupancy (1536 VGPRs per SIMD in wave32). The 103/95 after this change is
  well inside it; the hd72 attention at 144 is LDS-bound at 2 WGs/WGP anyway.
- Build/test (unchanged):
  `make B=build-gfx1100 GPU_ARCH=gfx1100 GPU_CC=/opt/rocm/bin/amdclang GPU_LD=/opt/rocm/lib/llvm/bin/ld.lld build-gfx1100/ie_vision_kernels.hsaco`,
  the `gcc` line in `handoff/2026-11-29-03-11-47-...` for `vision_test`, then
  `./build-gfx1100/vision_test ~/var/gguf/unsloth/Qwen3.8-27B-GGUF/mmproj-Q8_0.gguf build-gfx1100/ie_kernels.hsaco`.
- First run after idle is ~15% slower; take the second/third sample. Wall numbers moved 388 → 393 ms
  between runs of the *same* hsaco across the afternoon (clocks/thermal) — always A/B in one session.
- `.agents/`/`.claude/` are user dirs — do not commit.

## Suggested skills

- `git-commit` — for further perf commits.
- `pi-lens-lsp-navigation` / `pi-lens-ast-grep` — `engine/kernels/ie_vision_wmma_r14.inc` (next:
  K-step/barrier structure of the GEMM engine), `engine/kernels/ie_vision_attn_hd72.inc` (pad tile),
  `engine/kernels/ie_wmma_gfx11.inc`, `engine/src/vision.c`.
- `dev-log` — not used in this repo; handoffs are the log.
- `parse-document` — unnecessary here; do **not** invoke.
