# gfx1100 KV cache handoff

## Resume here

Use the local `gfx1100-qwen38-poc` branch in `/home/igor/opt/rdna4-amd-infer`. The latest implementation commit
is `5c09439`. Three items from the original plan are complete and tested on the RX 7900 XTX.

| Step | Completed work | Commit |
|---|---|---|
| 1 | Q4 and Q5 prompt attention | `e3e6daa` |
| 2 | Kernel module ABI checks at load | `7738735` |
| 3 | Native gfx11 WMMA for quantized decode at head dimension 256 | `5c09439` |

**Open work**

- **4. Independent K and V formats**, if selected. The current launcher chooses one format for both arrays.
  The proposed Q8_0 keys with Q5_1 values would use 29 KiB/token on Qwen3.8-27B. Quality and speed still need
  measurement. Start with the shared `kvrowb` in `engine/src/hip.c` and `KVR`/`KVROWP` in `engine/kernels/ie_kernels.c`.
- **5. Verify Q5 at head dimension 128.** This is the next validation task if mixed K/V is deferred.
  Use a Qwen3 model with 128-dimensional heads, compare Q5 logits with FP16 KV on identical prompt tokens,
  and check chunked output against single-token output. The current `attn_long_bench.py` accepts only head dimension
  256. Leave rotation off for Qwen3. The earlier handoff contains the [KLD recipe](2026-11-27-14-31-48-gfx1100-kv-quant.md#how-to-measure-the-scratch-scripts-may-be-gone).
- **6. Optional gfx12/Windows Q5 packaging** remains open.

Run this from the repository root to build the main binaries, FP16 module and all three quantized variants together.

```sh
make -C engine -j4 gfx1100-q8 gfx1100-q5 gfx1100-q4
```

`make -C engine gfx1100-check` builds the regression fixtures and runs the gfx1100 suite. The follow-ups below give
the measured baselines and commands for the quantized attention checks. The last 13-prompt chat comparison used
`/tmp/quant-decode-wmma/identity.py` and `prompts.json` in the same directory.

## Follow-up on prompt speed

Step 1 of the recommendations below is implemented on gfx1100. The Q4 and Q5 modules now export `ie_attn_pl`. Each
producer lane stages eight compressed values per row, evaluates the affine dequantization in FP32 and rounds to the
same FP16 operand precision used by FA2. On a causal boundary, the consumer zeros future V entries for each distinct
visible prefix.

On the same Qwen3.8-27B UD-Q4_K_XL benchmark (32,768 tokens, rotated KV, 1,024-token chunks, draft 0), Q5_1 rose from
775 to **1,191 tok/s** and Q4 from 777 to **1,192 tok/s**. Decode measured 31.42 and 31.34 ms/token respectively.
The 2,048-position mean KLD against FP16 KV was 2.99e-4 for Q5 and 7.38e-4 for Q4. Against FA2 with the same
quantized cache (`IE_ATTN_PL=0 IE_ATTN_FA_MIN=0` for the reference), the means were 2.72e-4 and 4.22e-4.

For both formats, greedy `--draft 5` matched `--draft 0` byte for byte on the 12 chat prompts below plus a
1,672-token prompt spanning two prefill chunks (13/13 each, prompt caching disabled).

From `engine/`, the direct causal check is reproducible with the following command. Repeat with `q4` in both places.
The sampled rows matched single-token launches bitwise, including on unaligned boundaries and with peaked scores.

```sh
LD_LIBRARY_PATH=/opt/rocm/lib OPENBLAS_NUM_THREADS=1 python3 tools/attn_pf_bench.py \
  --hsaco build-gfx1100/ie_kernels_q5.hsaco --q5 --pos 8199 --T 512 \
  --kernels fa2,pl --check --check-causal --dist peaked --nogate
```

## Follow-up on kernel module compatibility

Step 2 is implemented. The host reads `ie_kernel_abi_version` from each inference module at load time. ABI 1 covers
the base and KV variants, megakernels, Saluki, Inkling and vision. An unversioned or incompatible module stops startup
with the selected path, the expected ABI and rebuild guidance. Bump `IE_KERNEL_ABI_VERSION` in
`engine/core/ie_kernel_abi.h` when changing an existing launch signature, shared layout or megakernel call table
incompatibly.

On gfx1100, FP16, FP32, Q8, Q4 and Q5 all completed a tiny Qwen35 decode. The host rejected an older unversioned
module and an ABI-0 fixture. The optional Saluki (explicit and automatic), Inkling, megakernel and vision loaders
also rejected the ABI-0 fixture. All nine gfx1201 auxiliary modules cross-built and exported the four-byte ABI symbol.

## Follow-up on quantized decode

Step 3 extends native gfx11 WMMA to the 256-dimensional Q4, Q5_1 and Q8_0 decode kernels, including the early V-load
variant and Q8 multi-pair verification. The score accumulator returns to contiguous key rows before softmax so its
reduction order is preserved. The weighted V sum writes partials directly from native row `2*v + hl`. The same row
mapping selects each token's result on a causal or tree boundary. Q8 excludes masked block scales as well as V values.
A compiler scheduling barrier between Q8 score blocks keeps their native operands within the register budget. The
compiled Q8 long, early-load and multi-pair kernels use 174, 183 and 225 VGPRs respectively, with zero scratch bytes
per lane in all three.

The RX 7900 XTX measurements below use Qwen3.8-27B UD-Q4_K_XL, a 32,768-token prompt, 1,024-token prefill chunks
and 128 tokens of plain decode. Q4 and Q5 used rotated KV. Each format produced the same 128 token IDs with both
modules. FP16 KV measured 26.82 ms/token in the same run configuration.

| KV cache | Previous decode (ms/token) | Native decode (ms/token) | Previous → native attention (µs/layer) |
|---|---:|---:|---:|
| Q4 | 31.34 | 27.12 | 490 → 193 |
| Q5_1 | 31.43 | 27.57 | 520 → 235 |
| Q8_0 | 30.26 | 26.45 | 408 → 162 |

The kernel timings use `attn_long_bench.py --pos 32768 --T 1 --layers 8 --reps 64 --gate --oq --kernels long --time`.
Q8 multi-pair attention at six tokens fell from 882 to 346 µs/layer with `--mp`. The 116 seeded comparisons matched
the previous modules bitwise, including the early-load path, split chunks and Q8 multi-pair verification. A separate
Q8 tree check matched all 140 nodes to their ancestor paths across 20 combinations of position and chunk size.

Greedy `--draft 5` and `--draft 0` produced byte-identical answers on all 13 chat prompts for each format
(39/39, prompt cache disabled). Q8 used unrotated KV with the launcher's tree settings. The gfx1100 regression
suite passed. The gfx1201 Q4, Q5, Q8 and Saluki modules also cross-compiled.

The benchmark now supports the production Q8 multi-pair dispatch with `--mp`. For a branched verify,
`--check-tree` compares every node bitwise with a single-token launch over its compacted ancestor path.
Run from `engine/` on the RX 7900 XTX.

```sh
LD_LIBRARY_PATH=/opt/rocm/lib OPENBLAS_NUM_THREADS=1 python3 tools/attn_long_bench.py \
  --hsaco build-gfx1100/ie_kernels_q8.hsaco --q8 --kernels long --mp --check --check-tree \
  --pos 15,127,1022,3001 --T 2,4,6,8,15 --dist peaked --gate --oq
```

## Original handoff at `24f1595`

The remaining sections record the state before steps 1–3. Use “Resume here” above for the current work list.

Branch `gfx1100-qwen38-poc`. Nothing has been pushed.
Previous handoff: `2026-11-27-14-31-48-gfx1100-kv-quant.md`. Its plan step 1 (Q5_1) is done. Step 2 (separate K and V
formats) is moved down the list below, since Q5_1 turned out better than expected. Its "not done" startup warning is done.

**Recommendation for the next session: work on speed.** The quantized KV caches are now accurate and exact under MTP.
What they still cost is prefill time: 40% for Q5_1 and 4-bit. They also cost 12-17% decode time at long context. The
user runs long-context reasoning (`--ctx 163840`, `--reasoning-budget 98304`) with 27B GGUFs such as
Kvark-Sparkle-1.0-27B Q5_K_M, so prompt speed with the Q5_1 cache is what they feel most.

## Commits this session

| Commit | What |
|---|---|
| `5e57cf1` | Q5_1 KV cache (`ie_kernels_q5.hsaco`, `IE_KV_Q5=1`, `make -C engine gfx1100-q5`). `AL_VZQ`: exact `--draft 5` with the q8_0, Q5_1 and 4-bit KV modules. `tools/attn_long_bench.py --q5`. |
| `8207dee` | Startup warning when the full `--ctx` won't fit in free VRAM (`kv_fit_report` in `src/hip.c`). |
| this file | Handoff. |

## Q5_1 KV cache (5e57cf1)

- **Layout** (our own; the cache is never shared with llama.cpp): the 4-bit record (hd/2 bytes of nibbles, then hd/32
  fp16 `(d, m)` pairs) and then hd/32 u32 words of fifth bits. Bit j of word b is bit 4 of value 32 b + j. Values are
  q = 0..31, d = (max - min)/31, value = fmaf(q, d, m). That is 192 bytes per head for hd 256 (96 for hd 128), 768 per
  position and layer, 24.6 KB per token on Qwen3.8/Kvark-27B (16 full-attention layers).
- **How it is built:** `-DIE_KV_Q4 -DIE_KV_Q5`. IE_KV_Q4 stays defined, so every 4-bit path is reused. Each one ORs in
  `KVQ_HB(word, bit)` (0 in the 4-bit build). `kvq_store` writes the fifth bits with one `__builtin_amdgcn_ballot_w32`.
  The module has both markers, `ie_kv_q4` and `ie_kv_q5`. The host sets `kvq4` and `kvq5`, so every `!b->kvq4` guard
  applies to Q5 too: no tree, no `ie_attn_pl`, no megakernel.
- **Disk prompt cache:** `IE_KV_Q5` is added to the signature only when it is set, so existing cache files keep their
  signature.

Measured on Qwen3.8-27B UD-Q4_K_XL with the serve-gfx1100.sh env, `--draft 0 --chunk 1024`. KLD is against fp16 KV over
2,048 random-token positions. Speed is a 32,768-token random prompt plus 128 decoded tokens, after `AL_VZQ`.

| KV module | Bytes per position and layer | KLD mean / max | Same top token | Decode at 32K | Prefill at 32K |
|---|---:|---|---:|---:|---:|
| fp16 | 2,048 | — | — | 26.85 ms/token | 1,294 tok/s |
| q8_0 | 1,088 | 1.71e-4 / 1.46e-3 | 98.58% | 30.29 ms/token | 1,231 tok/s |
| **Q5_1 + `IE_KV_ROT=1`** | **768** | **2.99e-4 / 3.28e-3** | **97.71%** | **31.47 ms/token** | **775 tok/s** |
| Q5_1 | 768 | 3.86e-4 / 1.12e-2 | 97.46% | | |
| 4-bit + `IE_KV_ROT=1` | 640 | 7.33e-4 / 1.20e-2 | 96.53% | 31.34 ms/token | 777 tok/s |
| 4-bit | 640 | 1.04e-3 / 4.55e-2 | 96.19% | | |

The 4-bit KLD numbers are the same as before this session to every digit (the 4-bit build is unchanged). The previous
handoff predicted a Q5_1 KLD of ~2-3e-4. With rotation it landed at the top of that range.

## AL_VZQ: exact MTP with quantized KV (5e57cf1)

- **Found:** `--draft 5` vs `--draft 0`, 12 greedy chat answers. Byte-identical: q8_0 6 of 12, 4-bit 5 of 12, Q5_1 4 of
  12 (fp16: 12 of 12 since `AL_VZ`, d502971). This was never measured before. In `tools/attn_long_bench.py --check`, a
  token of a chunk differed from the same token alone by ~1e-9 to 7e-9 with every quantized module.
- **Cause:** the gfx11 WMMA zero leak (memory `gfx1100-wmma-zero-leak`). `AL_VZ` only covered fp16. q8_0 had a second
  leak: its P V scales by the wave maximum of the 16 keys' block scales, and that maximum included the masked keys. A
  masked key is a later token's real key in a chunk, but a clamped copy of the last row for a lone token.
- **Fix (`AL_VZQ`, gfx1100, default 1):** the tile with masked keys runs once per token of the workgroup, with that
  token's masked V rows 0. For 4-bit/Q5_1 that is the dequantized hi and lo planes, in `al_body`. For q8_0 it is the int8
  values and the block scale, in `al_q8_pv_tile` and in the tail loop of `ie_attn_long_mp`. The rule uses each token's
  depth, so it also covers the q8_0 tree path. Tiles without masked keys are untouched (the WMMA order per accumulator is
  unchanged).
- **Result:** 12 of 12 for all three modules. The bench shows a token in a chunk is now bitwise the token alone (T 1, 2,
  4, 6; 3K and 27K positions). Decode cost at 32K: 4-bit 31.02 → 31.34, Q5_1 31.03 → 31.47 ms/token; q8_0 30.41 → 30.29
  (noise).
- **Gap:** the bench does not run `ie_attn_long_mp` (2-3 pair groups, the `--draft 5` verify). Only the 12-prompt check
  covers it.

## Startup VRAM warning (8207dee)

- `kv_fit_report` runs right after the `VRAM free after loading` line. It applies when the KV cache is mapped as it grows
  (`kv_grow == 1`). With `IE_KV_GROW=0` the full array is allocated at load and fails there.
- When the full context fits it prints one line. Otherwise it prints a WARNING block: where generation will stop, the
  format, arrays and bytes per token, need / mapped / still to map, free VRAM, a `--ctx` that fits, and the positions the
  q8_0, Q5_1 and 4-bit modules would hold (with the env vars that pick them).
- The estimate counts whole `IE_KV_GROW_STEP` steps (4,096 positions), because a step is what fails. It keeps
  `IE_KV_FIT_MARGIN_MB` (default 64) spare.
- **Checked** (fp16 KV, `--ctx 131072`, `--chunk 1024`, 4.25 GB free): it printed 65,536. Prompts of 62,000 and 65,000
  tokens ran, 66,000 and 69,000 ran out. A 256 MB margin gave 61,440 (one step short).
- Free VRAM depends on `--chunk`: the engine default of 512 leaves ~180 MB more than 1024 (4.44 vs 4.25 GB). It also
  moves a little with the compositor. So the printed limit can move by one step between runs.

## Original recommendations

1. **Q5_1/4-bit prompt attention in `ie_attn_pl` (biggest win).** `ie_attn_pl.inc` is compiled out under `IE_KV_Q4`
   (`kernels/ie_kernels.c`, the `#if !defined(IE_KV_Q4) && !defined(IE_SALUKI_ATTN_MP)` around the include, ~line 9039
   now). The host gates it with `!b->kvq4` (`src/hip.c`, `pl_ok`, ~line 6455), so prompt chunks fall back to
   `ie_attn_fa2`: 775 vs 1,231 tok/s (q8) at 32K. Expected: close to q8, so a 100K-token prompt finishes about 2
   minutes sooner.
   - `ie_attn_pl` already has an int8 path (`IE_KV_Q8`/`PL_W8`). The 4-bit/Q5 K and V dequantize to f32 exactly (fmaf of
     q, d, m) and split into an fp16 hi + lo plane, the way `al_body` does it.
   - Check the zero leak there too (masked V rows 0 in the boundary tile). Compare with fa2 by KLD and with the identity
     check.
2. **A version check for kernel modules.** Compile a constant (for example the ABI or a git hash) into every `.hsaco`,
   and have the host compare it at load. A stale module would then stop with a clear message, not `Memory access fault
   by GPU ... Page not present`. That happened this week with the Nov 26 q8 module. Today `make gfx1100` does not
   rebuild `_q8`, `_q4` or `_q5`. Small job.
3. **`AL_NAT` for quantized K/V in decode.** Native gfx11 WMMA in `ie_attn_long` is fp16-only (`AL_NAT` is under
   `!IE_KV_QUANT`), so quantized decode at 32K is 12-17% slower than fp16 (30.3-31.5 vs 26.85 ms/token). Convert the
   4-bit/Q5 and q8 S = K Qᵀ and P V loops to the native layout (`al_n16`, `al_wn`, `al_from_n`). Keep `AL_VZQ` in the
   native loop (the fp16 one shows how: rows `2 v + hl`). A riskier idea from the previous handoff: compute Q·Kᵀ
   directly on int8 K with gfx11 int8 WMMA (the same rate as fp16) and skip dequantizing K.
4. **Separate K and V formats (the previous step 2, now lower).** Q5_1 + rotation is at 3.0e-4 KLD for 70% of q8's
   memory. K q8_0 + V Q5_1 would use 1,856 bytes per position and attention layer for both arrays (1,088 K + 768 V).
   The proposed quality comparison is against both uniform formats. It needs separate
   `KVROWP`/`KVR` for kc and vc and separate host row sizes. Only worth it if the user wants more quality at a given
   size.
5. **Verify the hd-128 Q5 path.** `ie_attn_long128.inc` (Qwen3 models) has the Q5 change, but nothing ran it. The bench
   only does hd 256 (`--hd` other than 256 exits), and no hd-128 GGUF is downloaded (only metadata for Qwen3-4B
   variants). Download a small Qwen3 GGUF and run the KLD recipe with `ie_kernels_q5.hsaco`. `AL_VZQ` is not in
   `ie_attn_long128` either: MTP is a qwen35 feature, but chunked decode on Qwen3 would see the same 1-ulp difference.
6. **Not done on purpose:** a Q5 variant in `build-win.sh` and `tools/build-kernel-variant.sh` (the gfx12/Windows
   builds). Add it if the user wants Q5_1 there.

Note for the user's Kvark runs: the GGUF's 262,144 context needs room for the KV cache. With Q5_1 next to Kvark's 19 GB
of weights, the estimate is roughly 130K tokens. The new startup line prints the real number.

## How to measure (scratch scripts may be gone)

The KLD recipe and the speed run are as in the previous handoff, with `--hsaco build-gfx1100/ie_kernels_q5.hsaco` and
`IE_KV_ROT=1`. Speed: `--ctx 33000 --n 128 --draft 0 --chunk 1024` on a 32,768-token random prompt (seed 2), then
`| tr '\r' '\n' | grep -a -E '^(prefill|wall):'`.

Decode kernel checks: `LD_LIBRARY_PATH=/opt/rocm/lib python3 tools/attn_long_bench.py --hsaco
build-gfx1100/ie_kernels_q5.hsaco --q5 --check --pos 3000,27000 --T 1,2,4,6`. All lines should say `bitwise equal:
True`.

MTP identity check. Save as `fid.py`, then run `python3 -I fid.py IE_KV_Q5=1 IE_KV_ROT=1` (about 8 minutes per module):

```python
import json,os,subprocess,sys,time,urllib.request,pickle
ENGINE="/home/igor/opt/rdna4-amd-infer/engine"; S=os.path.dirname(os.path.abspath(__file__))
prompts=["Write a complete Python implementation of an LRU cache using a doubly linked list and a dict, with docstrings and tests.",
 "Explain how a CPU branch predictor works, with examples of when it fails.",
 "Write a C function that parses an IPv4 address string into a uint32_t, handling all error cases.",
 "Describe the causes and consequences of the French Revolution in about 300 words.",
 "Write a bash script that finds the 10 largest files under a directory and prints them human-readably.",
 "Translate into Portuguese and then explain the grammar: 'The committee, having reviewed the proposal, decided to postpone the vote.'",
 "List the first 20 prime numbers and explain the sieve of Eratosthenes.",
 "Write a haiku about GPUs, then explain its structure.",
 "What is the difference between TCP and UDP? Give use cases.",
 "Write a Rust function that reverses the words of a sentence in place.",
 "Summarize the plot of Hamlet in five sentences.",
 "Explain gradient descent to a high school student."]
KV=dict(x.split("=") for x in sys.argv[1:])
def serve(opts,port):
    log=open(f"{S}/fid-{port}.log","w")
    p=subprocess.Popen(["sh",f"{ENGINE}/serve-gfx1100.sh","--port",str(port),"--no-think",*opts],stdout=log,stderr=log,env=dict(os.environ,**KV))
    base=f"http://127.0.0.1:{port}"
    for _ in range(600):
        try: urllib.request.urlopen(base+"/v1/models",timeout=2); break
        except Exception: time.sleep(1)
    out=[]
    for c in prompts:
        body={"model":"q","messages":[{"role":"user","content":c}],"max_tokens":256,"temperature":0}
        r=urllib.request.Request(base+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
        out.append(json.load(urllib.request.urlopen(r,timeout=900))["choices"][0]["message"]["content"])
    p.terminate(); p.wait(timeout=60); return out
a=serve(["--draft","0"],8101); b=serve(["--draft","5","--draft-pmin","0.45"],8102)
print("identical", sum(x==y for x,y in zip(a,b)), "of", len(a), [x==y for x,y in zip(a,b)])
```

VRAM warning: start with a large `--ctx` and a short prompt, then `grep -a -E "VRAM free|will stop|  fits "`. To check
the limit, prefill random prompts just below and just above the printed value. Pass `--chunk 1024`, the launcher's
value, or free VRAM differs.

## Gotchas

- `engine/kernels/ie_kernels.c` and `engine/Makefile` have CRLF line endings, and line 2436 of ie_kernels.c has a bare
  LF. Edit them with a script that matches `\r\n`, or the whole file shows up in the diff. This session used a small
  Python helper: replace exact strings, with `\n` turned into `\r\n` when the file is CRLF, and require exactly one match.
- Rebuild `gfx1100-q4`, `gfx1100-q5` and `gfx1100-q8` with every `gfx1100` build (memory `gfx1100-kv-modules-stale`).
- On random tokens the decoded text is binary-looking garbage: use `grep -a`.

## Suggested skills

- `/code-review` on the `ie_attn_pl` 4-bit/Q5 path when it is written (the dequantization, and the masked-row zeroing).
- `/handoff` at the end of the next session.
