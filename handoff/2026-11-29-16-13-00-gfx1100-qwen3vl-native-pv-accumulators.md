# gfx1100 qwen3vl hd=72 attention — native PV accumulators landed (attn 1.6×), root cause of the "zeros" found

Branch `gfx1100-qwen38-poc`. Continues `handoff/2026-11-29-14-27-02-gfx1100-qwen3vl-hd72-attn-lds-native-acc.md`,
whose open item was: keeping the five PV accumulators in the native gfx11 layout gives 85.7 ms but
wrong output (zeros in every odd head dim of the padded 5th tile), and the next step was a
**chained-native** WMMA check to decide whether the hardware or the kernel was at fault.

**Outcome: the hardware is fine, the bug was a divergent lane shuffle in the epilogue, it is fixed, and
the native PV accumulators are now the default.** GPU output is bit-identical to the previous commit
(both the cb64 and the full 1344×768 embeddings, `cmp` of raw dumps).

## What was done

1. **Chained-native check** (`tools/wmma_gfx1100_check.c --chain`, kernel `wmma_f16_chain` in
   `tools/wmma_gfx1100_kernel.c`, wired into `tools/check_gfx1100.py`'s `wmma_checks`). It mirrors the
   hd72 PV loop: five accumulators, per-column rescale between steps (online softmax), tile 4 with A
   rows 8..15 zeroed (the padded V tile), a different A per tile and B per step, `steps` ∈ {1,2,4,8},
   zero and nonzero initial accumulators, `ie11_rep_16` operands, `sched_barrier`. The same kernel
   runs the identical loop through the bridge under a runtime `mode` bit, so the host compares
   **native chain vs bridge chain bit for bit** and each against a double-precision CPU model.
   Result: `0 / 81920 bitwise mismatches; vs CPU 0 / 163840`. Negative control (epilogue
   `from_native` dropped): 70143 / 81920 — the check is sensitive. `ie11_wmma_bf16_pair` already
   chained natively; this closes the question for FP16 and for the exact PV shape.

2. **Root cause of the previous session's wrong result** — reproduced to the digit
   (`cos_sim 0.986978576` vs CPU, i.e. the handoff's 0.98698). `ie11_from_native` is a
   `ds_bpermute` lane shuffle and needs all 32 lanes active. The natural-looking epilogue
   (`const ov = vis72_o_out(o[4]) * inv` *inside* `if (hl_o == 0u)`) runs it with lanes 16..31
   inactive; `from_native` at lane `l < 16` reads `c[v>>1]` for odd `v` from lane `l+16`, i.e.
   native elements 0..3 of the high half-wave — exactly the handoff's "lanes ≥ 16, v < 4" — and gets
   0. In the dumped `d_att` of block 0 (N=4032, 16 heads): **dims 65/67/69/71 are exactly 0.0 in
   100% of rows, and every other entry (dims 0..63, 64/66/68/70) is bit-identical** to the correct
   output (258048 / 4644864 = 5.56% = 4/72 of entries). That is why it was bit-identical across
   code shapes: none of them touched the epilogue. The earlier static analysis was right — the
   chained accumulation is equivalent; only the placement of the canonicalisation was wrong.

3. **Fix + native PV** (`engine/kernels/ie_vision_attn_hd72.inc`): `vis72_o_acc` (native on gfx1100,
   `vis_r14_f8` on gfx1201), `vis72_pv_mma` (native `v_wmma`, no bridge round trip),
   `vis72_o_out` (`from_native` once, identity on gfx1201). The epilogue canonicalises all five
   accumulators **before** the divergent `q_out < N` / `hl_o == 0` guards; on gfx1201 it aliases `o`
   so the RDNA4 code is unchanged (hd72 disassembly byte-identical to the previous commit, 115 VGPR).
   Per-row `m`/`ls`/rescale need no permutation: in both layouts a lane holds one query row (its
   column) across all 8 accumulator elements.

4. **VGPR**: 121 → **144** on gfx1100 (1 WG/CU instead of 2). The five chained accumulators must sit
   in aligned 8-VGPR tuples for the whole key loop; the allocator can no longer overlap them with
   dead operand registers. Tried and rejected (all 144 VGPR, no timing change): barrier before or
   after each PV MMA, no barrier, hybrid (4 native + tile-4 round-tripped: also 144 and *slower*,
   412 ms), `__attribute__((amdgpu_waves_per_eu(4)))` (compiler keeps 144 / 0 spills, hint ignored).
   Kernel time is the same, consistent with the earlier observation that 1 vs 2 WGs/CU is ~1% here.
   Not worth further effort unless the register budget is needed for something else.

5. **Docs**: `README.md`, `RUNNING_GFX1100.md`, `engine/SERVE.md` — 3.1× → **3.7×** vs the scalar
   suite, 0.47 s → **0.40 s** at 1344×768.

## Result (pinned `mmproj-Q8_0.gguf`, same-session A/B)

| | before (d38c486) | after |
|---|---|---|
| `ie_vis_attn_wmma_hd72` @ N=4032 (sync-timed, 27 blocks) | 136.1–136.5 ms | **85.3–85.5 ms (1.60×)** |
| ViT kernel time (sync per launch, GEMMs incl. weight streams) | 483–487 ms | 436–437 ms |
| 1344×768 encode (wall) | 443.8–445.6 ms | **394.3–396.8 ms (−11%)** |
| scalar suite (`IE_VISION_WMMA=0`) | 1458 ms | 1458 ms |
| regs gfx1100 | 121 VGPR, 0 spills | **144 VGPR, 0 spills** (1 WG/CU) |
| regs gfx1201 | 115 VGPR | 115 VGPR, code byte-identical |
| GPU output | — | **bit-identical** (cb64 + 1344×768 embeddings) |

The attention now runs ~24 TFLOP/s of padded-tile FLOPs; the GEMMs (~16 TFLOP/s) are the bulk of the
remaining ViT time.

## Validation

- `vision_test` ALL PASSED (×3, and ×4 after each epilogue variant): cos_sim 0.999999827,
  max_abs_diff 0.0476456, row0 `[-0.2858,-0.6617,-0.3765]` — the previous commit's numbers. The
  `llama-mtmd-debug` oracle check was not re-run: the embeddings are byte-identical, so any
  downstream result is too.
- `IE_VISION_WMMA=0`: ALL PASSED, cos_sim 1.000000000.
- `wmma_gfx1100_check`: all five modes (native, `--bridge`, `--bf16`, `--bf16-pair`, `--chain`) 0
  mismatches, directly and through `check_gfx1100.py`.
- gfx1100 and gfx1201 vision kernels compile with 0 warnings; gfx1201 hd72 disassembly identical to
  the committed build.

## Remaining (perf tail, priority order)

- **R14 GEMM engine** — now clearly the biggest block (qkv/out/up/dn/mm ≈ 220 of the ~312 ms
  of kernel time at 1344×768, previous handoff's method with the attention updated) at ~16 TFLOP/s. Same root cause the attention had: `ie11_wmma_f16` re-shuffles
  fragments on every call, and the engine runs 2 WGs/CU. Shared with the LLM path on gfx1100, so a
  bigger-blast-radius change. The lesson from this session applies directly: a native accumulator
  **can** be chained across calls, but its canonicalisation must be wave-uniform.
- The 5th V/K tile is half padding (11% wasted WMMA); a 64-WMMA + 8-scalar tail or an 80-wide variant.
- *(Optional, unchanged)* persistent projector residency to drop the per-image PCIe stream.
- hd72 at 144 VGPR / 1 WG/CU: no measurable cost, so low priority; see item 4 for what was tried.

## Notes for the next session

- **Rule for the gfx11 bridge**: `ie11_from_native`, `ie11_to_native`, `ie11_rep_16`/`ie11_expand_16`
  and `vis_r14_xrow_f` are `ds_bpermute` shuffles. Never call them under a divergent branch; reads
  from inactive lanes return 0 (not garbage), which makes the symptom look like "a zeroed operand"
  rather than a shuffle bug. `q_out < N` is divergent in the last WG whenever N % 16 ≠ 0, and
  `hl_o == 0` always is. (`vis_r14_xrow_f` under `q_out < N` is safe only because its partner lane
  `l ^ 16` shares `rl` and so the same predicate.)
- **Float accumulators in the check kernel must be `ie11_f8`**, not `ie11_i8`: with the int vector,
  `o[t][v] *= rsc` is an integer multiply of the bit pattern that both paths share, so the bitwise
  comparison still says "identical" while the CPU comparison fails. Cost one build cycle.
- Bit-identity method: temporary `IE_VIS_DUMP` in `vision_test.c` writing `e_gpu.embd` and
  `e_hd.embd` to files, `cmp` against a run with the committed hsaco (copy it to a dir with the
  `ie_vision_kernels.hsaco` name; `resolve_vis_hsaco` derives it from the hint's dir). For the
  attention alone, dump `d_att` after block 0's `k_attn_hd72` launch in `vit_run_qwen35_wmma_gpu`
  (`gpu_vis_sync` + `gpu_vis_d2h`, N×nh×72 f16) and inspect with numpy. Revert before committing.
- Per-kernel timing: a temporary `IE_VIS_PROF` (sync → `now_ms()` → launch → sync) around each ViT
  call is good for the attention (single launch, no H2D) but inflates the GEMMs with their per-block
  weight streams; the previous handoff's GEMM numbers came from a different method.
- If `vision_test` is given a hsaco path whose directory lacks `ie_vision_kernels.hsaco`, it silently
  falls back to CPU: the 1344×768 encode takes ~8 **minutes**. Check the printed `GPU ... ms` before
  looping over runs. Also, `pkill -f vision_test` kills the invoking shell too (its command line
  contains the pattern).
- Build/test (unchanged):
  `make B=build-gfx1100 GPU_ARCH=gfx1100 GPU_CC=/opt/rocm/bin/amdclang GPU_LD=/opt/rocm/lib/llvm/bin/ld.lld build-gfx1100/ie_vision_kernels.hsaco`,
  then the `gcc` line in `handoff/2026-11-29-03-11-47-...` for `vision_test`, then
  `./build-gfx1100/vision_test ~/var/gguf/unsloth/Qwen3.8-27B-GGUF/mmproj-Q8_0.gguf build-gfx1100/ie_kernels.hsaco`.
  Check: `make B=build-gfx1100 GPU_CC=/opt/rocm/bin/amdclang GPU_LD=/opt/rocm/lib/llvm/bin/ld.lld gfx1100-check-build`
  then `LD_LIBRARY_PATH=/opt/rocm/lib ./build-gfx1100/wmma_gfx1100_check build-gfx1100/wmma_gfx1100.hsaco --chain`.
- First run after idle is ~15% slower (clocks ramp); take the second/third sample.
- `.agents/`/`.claude/` are user dirs — do not commit.

## Suggested skills

- `git-commit` — for further perf commits.
- `pi-lens-lsp-navigation` / `pi-lens-ast-grep` — `engine/kernels/ie_vision_attn_hd72.inc`,
  `engine/kernels/ie_wmma_gfx11.inc`, `engine/kernels/ie_vision_wmma_r14.inc` (next: the R14 GEMM
  engine's accumulators), `engine/tools/wmma_gfx1100_kernel.c`.
- `dev-log` — not used in this repo; handoffs are the log.
- `parse-document` — unnecessary here; do **not** invoke.
