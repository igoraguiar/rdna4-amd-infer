# gfx1100 qwen3vl — weight streams overlapped + host path trimmed (encode 245 → 183 ms); barrier finding recorded, not shipped

Branch `gfx1100-qwen38-poc`. Continues `handoff/2026-11-29-19-10-31-gfx1100-qwen3vl-native-gemm-accumulators.md`.
Scope confirmed with the user up front: the handoff's priority list was re-measured first, then (1) overlap the
weight streams, (2) the host-side item, (3) the attention pad tile and (4) the GEMM barrier structure as
A/B experiments, kept only if faster. Two commits landed, two experiments are negative results below.

**Outcome: 1344×768 encode 244.5–247.3 → 182–186 ms (−25%, ~8× the scalar suite), output bit-identical at
every step (raw f32 dumps of the cb64 and 1344×768 embeddings). cb64 unchanged (~78 ms). No kernel change.**

## What was done

1. **`2dbdbed` — overlap the weight streams with compute** (`engine/src/vision.c`). Profiling showed ~54 ms of
   GPU idle per encode: `qwen_wmma_gemm` streamed every weight tensor synchronously on the compute stream
   (13–14 GB/s pageable mmap, strictly copy → kernel → copy). Ported the Inkling-2 staging that already lived
   in the same file: `qwen_calc_pack`/`qwen_fill_pack` (one contiguous pinned payload per block: weights,
   biases, LN vectors; plain memcpy, everything is already in device format), two device slots
   (`2 × ~25 MB`, sized by mm.2), the copy stream `vis_cs`, `ev_h2d`/`ev_done` ping-pong, and three stage
   payloads (patch embedding, post-LN + mm.0, mm.2) sharing the slots. The shared lazy init is now
   `vis_staging_init()` (Inkling-2 uses it too, behaviour unchanged — not runnable here, no inkling2v mmproj).
   Zero persistent VRAM preserved: the slots are part of the per-encode temporary arena (was one ~10 MB `d_w`).
   Measured: 42 ms of kernel time now overlaps an H2D; GPU idle inside the encode window 54 → 7.6 ms
   (1.3 ms before block 0 while the host fills its pack, 1.3 ms for the mm.2 copy with nothing left to
   overlap, the rest ~12 µs launch gaps). Kernels run ~6% slower while a copy is in flight (attention
   +5.6 ms, Q8 GEMMs +2.6 ms) — still a net −42 ms of GPU window.
2. **`490cc12` — host path**: the "~35 ms outside the kernel window" was **not** patch embedding (0.8 ms)
   nor mostly `prep_inputs` (10 ms): **18.8 ms was `fnv1a64` over the 20.6 MB embedding** (byte-serial, at
   the 3-cycle multiply chain floor, not parallelisable). Replaced by `vis_hash64` (4 multiply-rotate lanes
   per 64 KiB block, block digests folded in order so the value is independent of any future split; 0.6 ms).
   Nothing persisted changes: `vision_encode_url` overwrites `out->hash` with the **URL** hash, and that
   URL hash is what names disk-checkpoint pieces — it keeps its exact FNV-1a. `prep_inputs` is split over
   up to 16 pthreads with a 256-token floor (same job pattern as `cpu_gemm_t_ex`; per-token math unchanged).
   `vision_test` prints the embedding hash (cb64 `f9df52590c946dfc`, 1344×768 `95cc4bc23c7a1aac` at HEAD
   numerics) so bit-identity between builds is visible without dumping files.
3. **Test hardening (this commit)**: `vision_test` only ever compared the **cb64** embeddings against the
   CPU run; the 1344×768 line was unchecked. It now fails on any non-finite / |x| ≥ 1e4 entry of the
   1344×768 output (negative control: the NaN-producing barrier builds below fail, committed build passes).

## Result (pinned `mmproj-Q8_0.gguf`, same-session A/B at each step; the GPU drifted ~+3 ms over the evening)

| | 00c7c31 | after 2dbdbed | after 490cc12 |
|---|---|---|---|
| 1344×768 encode (wall) | 244.5–247.3 ms | 207.7–210.7 ms | **182.0–186.4 ms** |
| 64→256×256 cb64 (wall) | 77.8–79.1 ms | 77.5–81.8 ms | 77.4–82.6 ms |
| scalar suite (`IE_VISION_WMMA=0`) | 1453–1457 ms | — | 1453–1457 ms (7.9×) |
| GPU kernel time in the encode window (rocprof) | 155.3 ms | 164.2 ms (copies in flight) | same |
| GPU idle in the window (copies + launches) | ~54 ms | 7.6 ms | same |
| host time outside the window | ~35 ms | ~35 ms | ~7 ms |
| GPU output | — | bit-identical | bit-identical |

## Validation

- `vision_test` ALL PASSED ×N on each commit: cos_sim 0.999999827, max_abs_diff 0.0476456, row0
  `[-0.2858,-0.6617,-0.3765]`; `IE_VISION_WMMA=0` ALL PASSED (cos_sim 1.000000000). `llama-mtmd-debug`
  oracle not re-run (embeddings byte-identical).
- gfx1100 `ie_vision_kernels.hsaco` is **byte-identical** to the previous handoff's build (no kernel change);
  gfx1201 untouched. vision.c is arch-independent host code, so gfx1201 gets the same overlap.
- Not exercised: the Inkling-2 path after the `vis_staging_init` refactor (pure code motion, identical
  caps/flags) — run `tests/inkling2_vision_test.c` on an inkling2v mmproj when one is available.

## Corrected profile of the encode (rocprofv3 kernel + memory-copy traces, this session)

1344×768 at HEAD: attention 84.2 ms, Q8 GEMMs 45.0, F16 GEMM 20.4, LN 2.8, RoPE 1.3, patch emb 0.8;
weight H2D 42.9 ms (+ inputs 2.7, mm.0/mm.2 3.6, D2H 1.5); host ~25 ms of which 18.8 was the hash.
After the two commits the encode is ~160 ms of kernels + ~8 ms idle + ~7 ms host + ~5 ms input/output
copies and allocs.

## Negative results (nothing kept)

- **Attention pad tile (handoff item 1)**: dropping the 5th QK and PV tile *entirely* (2 WMMAs, 16
  `ds_bpermute`, 2 LDS reads per 16-key step) saves 12 ms of 186 (attention ≈ 86 → 74 ms). That is the
  ceiling for any exact replacement. A scalar tail needs ≥ 64 packed-dot instructions (realistically ~260
  VALU ops with conversions) per step for QK + PV; at ~120 G wave-instructions/s over 27.9M wave-steps
  that is 15–60 ms of issue time — more than it can save. The hd72 kernel is not WMMA-bound; the "11%
  wasted FLOPs" was true but irrelevant. Do not retry.
- **GEMM barrier structure (handoff item 2b)**: the ablation that matters is the barrier itself.
  `lbarrier()` on gfx1100 is `s_waitcnt lgkmcnt(0)` + `s_barrier` (RDNA4's `s_wait_dscnt` is LDS-only; the
  RDNA3 mapping also waits for VMEM). Removing the wait from the two GEMM main-loop barriers saves
  **~31 ms of 186** (same as removing the barriers entirely). Variant E (`vmcnt(0)` + `s_barrier` at the
  Q8 loop's second barrier only) is bit-identical and as slow as base → the cost is the **VMEM** wait at
  the second barrier, where the next K step's three global loads are in flight (prefetch depth 1). But
  every variant that actually dropped a wait (A all bare; B/C one barrier each; D Q8 #2 + tails) produced
  **all-NaN 1344×768 output while cb64 stayed bit-identical**, and builds A and D hung under `rocprofv3`
  kernel tracing. Variant F (bare second barrier in the Q8 main loop only, everything else full) is
  bit-identical but gains nothing — so the 31 ms needs more than that one barrier removed, and the NaN
  needs one of the *other* bare barriers (GEMM K-tails, hd72, or the scalar vision kernels). I could not
  attribute it cleanly before stopping; nothing is shipped.
  Evidence for the next attempt: the compiler's own OpenCL lowering emits `ds_store_b128; s_barrier` with
  no LGKM wait (and `s_wait_dscnt 0x0` only before consuming `ds_load` results, which are not
  scoreboarded) on both gfx1100 and gfx1201, so a bare `s_barrier` *should* order prior LDS stores; my
  inline-asm probes of that were inconclusive (compiler-inserted waits / register-aliasing bugs in the
  probes). The 100%-NaN (not sporadic) and the profiler hang smell structural (compiler wait-count
  model vs. the hand-written barrier) rather than a timing race. Next step: a standalone harness for
  `ie_vis_gemm_wmma_q8` with synthetic data in `tools/wmma_gfx1100_check.c` (dump LDS/accumulators per
  K step) and bisect there, not through the ViT.
  **The same `lgkmcnt(0)`-before-barrier pattern is in the LLM path** (`ie_kernels.c` `lbarrier` via
  `IE_WAIT_LDS` in `ie_wmma_gfx11.inc`) — if the GEMM finding generalises, that is a much larger prize
  (and a much larger blast radius).

## Remaining (priority order)

- **The 31 ms barrier wait** above — biggest single item, blocked on understanding the NaN.
- Host prep ~2 ms, input H2D 2.7 ms (pageable; pinned input buffers would also remove the 1.3 ms gap
  before block 0), mm.2 copy 1.3 ms (needs a third slot or a 47 MB pack to hide).
- Attention 84 ms: structural (BQ/BK, LDS layout) only; the pad tile is closed.
- Weight residency (~0 ms exposed already) is moot now.

## Notes for the next session

- **Measurement**: `rocprofv3 --kernel-trace` and `--memory-copy-trace` (CSV) work and cost ~2 ms; split
  the trace at the second `ie_vis_gemm_f32` launch for the 1344×768 encode. PMC counters: only
  `SQ_WAVES` and `SQ_BUSY_CYCLES` read non-zero (every `SQ_INSTS_*`/stall counter is 0 in application and
  kernel replay); `rocprof-compute` does not support gfx1100; `--replay-mode kernel` corrupts the output.
  Ablation builds (temporary hsaco edits, `IE_VISION_HSACO=<file>` to run them) are the method that works.
- **`vision_test` blind spot fixed**: it compared only cb64. Always check the `GPU 1344x768 sanity` line
  and the printed hashes; `IE_VIS_DUMP=<prefix>` (temporary, in a scratch copy of the test) still gives
  raw dumps for `cmp`.
- `vision_open` silently falls back to **CPU** if `IE_VISION_HSACO` points at a missing file: the
  1344×768 encode then takes ~8 minutes. Check the `GPU WMMA zero-persistent-VRAM` line before looping.
- `pkill -f <pattern>` kills the invoking shell when the pattern appears in the command line (cost one
  shell). Use `ps | grep` + explicit PIDs.
- Two `rocprofv3` runs on the GPU at once double every number — always sequential.
- Kernels run ~6% slower with an H2D copy in flight; A/B against HEAD must use the same hsaco and the
  same streaming code to be comparable.
- Build/test unchanged: `make B=build-gfx1100 GPU_ARCH=gfx1100 GPU_CC=/opt/rocm/bin/amdclang
  GPU_LD=/opt/rocm/lib/llvm/bin/ld.lld build-gfx1100/ie_vision_kernels.hsaco`, the `gcc` line from
  `handoff/2026-11-29-03-11-47-...` for `vision_test`, run from `engine/`.
- `.agents/`/`.claude/` are user dirs — do not commit.

## Suggested skills

- `git-commit` — for further perf commits.
- `pi-lens-lsp-navigation` / `pi-lens-ast-grep` — `engine/src/vision.c` (`vit_run_qwen35_wmma_gpu`,
  `vis_staging_init`, `vis_hash64`, `prep_inputs`), `engine/kernels/ie_vision_wmma_r14.inc` (barrier
  structure, next), `engine/kernels/ie_kernels.c` (`lbarrier`, LLM path, same pattern).
- `dev-log` — not used in this repo; handoffs are the log.
- `parse-document` — unnecessary here; do **not** invoke.
