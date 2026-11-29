# gfx1100 qwen3vl hd=72 attention — LDS bank-conflict fix +12%, native-accumulator finding

Branch `gfx1100-qwen38-poc`. Continues `handoff/2026-11-29-13-15-01-gfx1100-qwen3vl-wmma-hd72-attention.md`
(which landed the hd=72 WMMA attention at 0.52 s / 1344×768 and listed the perf tail).
This session took the first two items off that list, profiled the whole ViT properly, and stopped
short of the third (it produces wrong results — analysis below).

## What was done

1. **Per-kernel profile of the WMMA ViT** (temporary `IE_VIS_PROF` instrumentation in
   `engine/src/vision.c`, reverted before commit). At 1344×768 (N=4032 patches, 27 blocks), before:

   | ln | qkv | rope | **attn** | out | up | dn | mm | total |
   |----|-----|------|----------|-----|----|----|----|-------|
   | 4.1 | 56.2 | 2.0 | **210.5 (49%)** | 19.7 | 69.7 | 68.2 | 5.4 | 431 ms |

   Two corrections to the prior handoff: **RoPE is 2 ms, not ~35 ms** (so fusing it into the
   attention is pointless — that optional item is now permanently dropped), and the attention really
   was half the encode.

2. **LDS bank conflicts** (`ie_vision_attn_hd72.inc`). The R14 hd=64 kernel's LDS is XOR-swizzled;
   the hd=72 kernel used plain row-major tiles, so the fragment gathers were heavily conflicted
   (`vt` worst case: 64-half rows put all 16 lanes on one bank). Fixed with padded row strides that
   need no swizzle and stay 16 B aligned — both strides are odd in units of 16 B chunks, so
   `rl`-strided gathers hit all 8 bank groups:
   - `k`: 80 → `VIS72_KSTR=88` halves, banks `(3*rl + c) mod 8`.
   - `vt`: 64 → `VIS72_VTSTR=72` halves, banks `(rl + c8) mod 8`.
   LDS 20,480 → 22,784 B (still 2 WGs/CU — the kernel was already VGPR-limited). Alone: 210.5 → 178.2 ms.

3. **gfx11 bridge shuffle cuts**. `ie_wmma_gfx11.inc` gained two reusable helpers: `ie11_rep_16()`
   (replicate an 8-half A/B fragment once) and `ie11_wmma_f16_pa()` (same contract as
   `ie11_wmma_f16` with A/B already replicated, so only the C permutation is paid). The hd=72 kernel
   now has a small `vis72_rep`/`vis72_qk_mma`/`vis72_pv_mma` placement layer that is the identity on
   gfx1201:
   - Q and softmax-P fragments replicated once per use instead of once per tile.
   - The QK accumulator stays in the native gfx11 layout across the whole 5-tile reduction and is
     canonicalised once (`vis72_qk_out`), removing 4×16 shuffles per 16-key step.
   178.2 → **136.9 ms**, and the GPU output is **bit-identical** to before the change
   (cos_sim 0.999999827, max_abs_diff 0.0476456, row0 unchanged), i.e. this is a pure scheduling win.

   Note the `__builtin_amdgcn_sched_barrier(0)` in the QK loop: without it clang LICMs the Q
   replication into 5 live 32 B registers, taking the kernel from 121 to 154 VGPR and 1 WG/CU
   (~1% slower, no correctness change).

4. **Docs**: `README.md`, `RUNNING_GFX1100.md`, `engine/SERVE.md` — 2.8× → **3.1×** vs the scalar
   suite, 0.52 s → **0.47 s** at 1344×768, oracle tolerance stated as 0.01.

## Result

| | before | after |
|---|---|---|
| attention @ N=4032 | 210.5 ms | **136.9 ms (1.54×)** |
| ViT kernel time @ N=4032 | 431 ms | **363 ms** |
| 1344×768 encode (wall) | 522 ms | **~465 ms** |
| 64→256×256 (cb64) | 111 ms | 114–122 ms (launch-bound) |
| scalar suite (`IE_VISION_WMMA=0`) | 1486 ms | 1486 ms |
| regs (gfx1100 / gfx1201) | 122 / 116 VGPR, 0 spills | **121 / 114 VGPR, 0 spills** |
| LDS | 20,480 B | 22,784 B (2 WGs/CU) |

After: `ln 4.1 | qkv 56.5 | rope 2.1 | attn 136.9 | out 19.8 | up 70.0 | dn 68.2 | mm 5.5` = 363 ms.
Attention now runs ~15 TFLOP/s of padded-tile FLOPs and the GEMMs ~16 TFLOP/s — i.e. everything in
the ViT is limited by the same thing, not by the matrix cores.

## Validation (pinned `mmproj-Q8_0.gguf`)

- `vision_test` **ALL PASSED**: GPU↔CPU cos_sim 0.999999827, max_abs_diff 0.0476; row0
  `[-0.2858,-0.6617,-0.3765]`, i.e. identical to the previous commit's output.
- `llama-mtmd-debug` (`app-b12649-mix`, `-ngl 0 -p encode -n 64 --image cb`): oracle row0
  `[-0.2917,-0.6601,-0.3829]` vs ours → max delta **0.0098**. Independently reproduced as
  LLM-independent (same result with the Q3/Q4/Q5 text models). `app-b12651` produces a completely
  different oracle (~±0.01), so pin the build when quoting this number.
- `IE_VISION_WMMA=0` (scalar f32 reference): ALL PASSED, cos_sim 1.000000000, 1486 ms.
- gfx1100 **and** gfx1201 vision hsacos compile clean, 0 warnings, 0 spills.
  `tools/wmma_gfx1100_check --bridge`: 0/16384 mismatches. `ie_kernels.hsaco` (LLM) rebuilds clean
  (pre-existing `loop not unrolled` warning at `kernels/ie_kernels.c:1187`).

## Open: native PV accumulators give wrong results (~50 ms on the table)

Keeping the 5 PV accumulators in the native gfx11 layout too — removing another 80 of the remaining
~190 shuffles per 16-key step — takes the attention to **85.7 ms** (another 1.6×) but produces
wrong output, reproducibly and *bit-identically* across three different code shapes (separate
fragment loads, per-MMA scheduling barriers, both QK placements):

- symptoms: every odd head dim of the padded 5th tile is exactly `0.0` (dims 65/67/69/71 of each
  head), everything else matches to the f16 bit; cos_sim vs CPU 0.98698;
- the zeros sit in native slots (lanes ≥ 16, v < 4), i.e. hardware `m = 1,3,5,7`;
- static analysis says it *should* be equivalent: `ie11_from_native(ie11_to_native(x)) == x`
  (verified by simulation over the 256 accumulator lanes), native layout is `(m = 2v+g, n = lane&15)`
  and canonical is `(m = 8g+v, n = lane&15)`, both `ie11_to_native` and `ie11_from_native` are
  faithful to those layouts, and QK's native accumulator (verified) uses the identical mechanism;
- the disassembly does contain 5 textually identical `v_wmma` for the score chain in *both* the
  correct and the broken builds, so that pattern is not the difference.

Next concrete step: extend `tools/wmma_gfx1100_check.c` with a **chained-native** case — a nonzero
accumulator, ≥2 `v_wmma` calls fed straight back as `c` (no `ie11_wmma_f16` round trip in between),
compared against the existing bridge path. `ie11_wmma_bf16_pair` already chains natively inside one
call and passes, which localises the question to accumulation *across* calls. If that test passes,
the bug is in the hd=72 kernel's pad-tile path (`vt` rows 72..79 zero) and the check should be
re-run with a non-padded head dim; if it fails, the gfx11 C/D layouts differ and the bridge's
`from_native` only works immediately after `to_native`, which makes native accumulation impossible
and closes this line of work.

## Remaining (perf tail, unchanged priority order)

- **R14 GEMM engine**, now the biggest block (209 of 363 ms: qkv 56, up 70, dn 68, out 20) at
  ~16 TFLOP/s. Same root cause as the attention had: `ie11_wmma_f16` re-shuffles fragments on every
  call, and the engine runs 2 WGs/CU. This is shared with the LLM path on gfx1100, so it is a
  bigger-blast-radius change than this session's.
- The 5th V/K tile is half padding (8 real + 8 zero dims, 11% wasted WMMA); a 64-WMMA + 8-scalar
  tail or an 80-wide non-padded variant.
- *(Optional, unchanged)* persistent projector residency to drop the per-image PCIe stream.

## Notes for the next session

- Build/test (unchanged):
  `make B=build-gfx1100 GPU_ARCH=gfx1100 GPU_CC=/opt/rocm/bin/amdclang GPU_LD=/opt/rocm/lib/llvm/bin/ld.lld build-gfx1100/ie_vision_kernels.hsaco`,
  then the `gcc` line in `handoff/2026-11-29-03-11-47-...` for `vision_test`, then
  `./build-gfx1100/vision_test ~/var/gguf/unsloth/Qwen3.8-27B-GGUF/mmproj-Q8_0.gguf build-gfx1100/ie_kernels.hsaco`.
- `vision_test` prints only 6 of 5120 dims per row; to diff two kernel variants properly, dump `d_att`
  (`gpu_vis_d2h`) under an env guard and compare with numpy — that is how the "odd pad dims are zero"
  signature was found. Revert the dump before committing.
- First run after idle is ~15% slower (clocks ramp); take the second/third sample.
- `llama-mtmd-debug` needs `-ngl 0`; `--image cb` is the built-in checkerboard (no PNG needed).
- `__llvm-readelf --notes <hsaco> | grep -A8 <kernel>` is the fast way to read VGPR/spill/LDS.
- AMDGPU builtins in `ie_vision_*.inc`/`.c` still raise clangd "unknown builtin" false positives on
  the host LSP — ignore.
- `.agents/`/`.claude/` are user dirs — do not commit.

## Suggested skills

- `git-commit` — for further perf commits.
- `pi-lens-lsp-navigation` / `pi-lens-ast-grep` — `engine/kernels/ie_vision_attn_hd72.inc`,
  `engine/kernels/ie_wmma_gfx11.inc`, `engine/kernels/ie_vision_wmma_r14.inc`.
- `dev-log` — not used in this repo; handoffs are the log.
- `parse-document` — unnecessary here; do **not** invoke.