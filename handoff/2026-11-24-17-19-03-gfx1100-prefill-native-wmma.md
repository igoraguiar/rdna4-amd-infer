# Handoff: gfx1100 prefill, native WMMA layout

Continues `2026-11-24-15-24-28-gfx1100-mtp-q5k.md` (ROCm paths, launcher,
MTP fidelity notes still apply). Priorities live in `BACKLOG.md`.

## Repository state

- Branch `gfx1100-qwen38-poc`, HEAD `ee63d64`, not pushed. Tree clean.
- Commits this session: `250cb1d` (ie_gemm_kx native layout), `17b85a6`
  (ie_gemm_q4kr/q8r/q6kr), `9de7bae` (ie_gemm_kx per-kind specialization),
  `f5a8d5e` (BACKLOG + handoffs), `ee63d64` (README).
- `engine/kernels/ie_kernels.c` is still CRLF. Edit with byte-preserving
  scripts (read bytes, replace `\r\n`, write back) and check `git diff --stat`.
- The server on 8090 was NOT running at session start and was not started.
  Benchmarks used port 18090 and were stopped afterwards.

## Result

Prefill, cold 3,104-token prompt through `ie-serve` (includes tokenizing and
one decoded token), same prompt for before and after:

| Chunk | Before | Now |
|---|---|---|
| 512 | 366 tok/s | ~940 |
| 128 | 315 tok/s | ~800 |

Ops time per 512-token chunk (`IE_PROFILE=2`, 2,049 synthetic tokens):
1,350 -> 714 -> 528 -> 503 ms. Backlog target is ~1300 tok/s: not reached.

## What changed

On gfx1100 the engine used a shim (`ie_wmma_gfx11.inc`) that converts operands
and accumulator between the gfx12 and native gfx11 WMMA layouts on every WMMA
(~40 `ds_bpermute` each). The hot GEMMs now call the native builtins:

- Native iu8 WMMA needs A and B replicated in both lane halves; the
  accumulator is interleaved: element v of lane half h is row `2v + h`.
- A fragments come straight from the nibble block (low nibbles with
  activation bytes 0..15, high nibbles with bytes 16..31); B from LDS 16 B x2.
- Scale tables (`gk_sw`, `gk_mw`, `gr_sw`) are stored permuted
  (`IE_NPERM`) so the f8 read at `8h` still yields rows `2v + h`; the
  epilogue maps rows with `IE_NROW`. The fp16 min-term WMMA (`IE_MINWMMA`)
  also runs native. Macros are at the top of `ie_kernels.c`; the gfx12 path
  is unchanged behind `#if defined(__gfx1100__)`.
- `ie_gemm_q8r`: holding both 16 B halves of a 32 B block spilled 102 VGPRs,
  so the other half comes from `permlanex16` (0 spills, 253 VGPRs).
- `ie_gemm_kx` is now `ie_gemm_kx_body` (always_inline) plus a `switch(kind)`
  wrapper for kinds 0/3/5/6/8: straight-line K loop per kind (+7-10%).

## Verified

- `make gfx1100-check` passed after each commit (also qwen35-wide).
- Greedy output of the real 27B model, 1,500-token prompts (two seeds),
  40 tokens, identical between the pre-change hsaco and the new one.
  Text only; logits were not compared. Sum order vs the old kernels is not
  confirmed bitwise equal.
- Not tested: the gfx12 build of these kernels, contexts over 8K, sampling,
  concurrent requests, MTP/`--draft` after the change, answer quality.

## Profile now (chunk 512, ~503 ms)

Q5_K (`ie_gemm_kx`) 214 ms, IQ4_XS (`ie_gemm_kx`) 119 ms, `ie_gdn` 38 ms,
`ie_attn_long` 27 ms; Q4_K/Q6_K/Q8 shapes are each under ~14 ms.

Ablations of `ie_gemm_kx` (output wrong, timing only; Q5_K 231 ms at the
time): no min term -10 ms, no nibble unpack -40 ms, no scale math -37 ms,
all three removed 136 ms. So ~136 ms is WMMA + LDS + loads + barriers, which
may be near the int8 WMMA limit (estimated from spec, not measured).

## Ideas, not done

- 2x2 wave tiling in `ie_gemm_kx` (e.g. WI=2, WJ=2 per wave) to halve LDS B
  loads per WMMA; needs a register-budget retune (204 VGPRs now) and changes
  `GK_R`, which `src/hip.c` hardcodes as 128 rows per workgroup.
- `v_mul_lo_u32` (quarter rate) in the Q5_K high-bit spread: `ie_spread4`
  folds to a multiply by 0x2040810; a 24-bit multiply was not tried.
- A repacked Q5_K high-bit layout would cut unpack ops, but the GEMV kernels
  share it.
- Reducing the `ie_gdn` and `ie_attn_long` times.
- Decode (95.8 tok/s with `--draft 5`) and MTP fidelity are unchanged; see
  the previous handoff.

## Local artifacts (git-ignored, `engine/build-gfx1100/mtp-session/`)

`pf.py CHUNK` (starts a server on 18090, posts a 3,104-token prompt three
times, reports tok/s; the third run hits the prefix cache, ignore it),
`pf3_512.out`/`pf4_512.out` (profiles), plus the earlier bench scripts.
`ie-run` profile recipe: set `IE_Q5K_NATIVE=1 IE_EMBED_HOST=0 IE_GEMM_MIN=17
IE_SALUKI_KERNELS=0 IE_INKLING_KERNELS=0 IE_MK=0 IE_PROFILE=2`, run
`build-gfx1100/ie-run MODEL --backend gpu --hsaco build-gfx1100/ie_kernels.hsaco
--tokens <2049 ids> --n 1 --ctx 4096 --chunk 512`. The server does not print
the profile on SIGTERM. Never dump `HF_*` variables.
