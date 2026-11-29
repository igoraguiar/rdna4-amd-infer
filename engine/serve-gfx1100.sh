#!/bin/sh
# RX 7900 XTX / Qwen3.8-27B UD-Q4_K_XL starting profile.
#   sh engine/serve-gfx1100.sh [MODEL.gguf] [ie-serve options]
# Defaults: 8K context, 1024-token prefill chunks, MTP drafts (--draft 5), fp16 KV.
# --draft 5 is exact on gfx1100 since AL_VZ (greedy output = --draft 0 on 12/12 chat prompts): 103.3 vs 42.7 tok/s.
# --draft-pmin 0.45: 104.6 vs 101.8 tok/s at --draft 5 on 6 chat prompts (0.6 engine default). --draft 0: plain decoding.
# (1024 measured ~6% faster than 512 on the 2,049-token synthetic prompt: 1,166 vs
#  1,099-1,108 tok/s; the arena grows ~120 MB, still ~4.3 GB free on a 25 GB card.)
# Extra options are last and override the defaults. IE_API_KEY is honored.
# Before starting, prints an overview on stderr: GGUF (name, size, path, symlink target), ROCm, IE_* env, full command.
# IE_SPEED_LOG=S: live prefill/decode tok/s on stderr every S seconds (off by default; the prefill line
#   synchronizes each chunk, so leave it off for benchmarks), e.g. IE_SPEED_LOG=2 sh engine/serve-gfx1100.sh
set -eu
hub_cache=${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}
model_path=${MODEL_GGUF:-$hub_cache/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q4_K_XL.gguf}
case ${1:-} in
  -h|--help) echo "usage: $0 [MODEL.gguf] [ie-serve options]"; exit 0 ;;
  ''|--*) ;; # use the pinned cached model (or MODEL_GGUF)
  *) model_path=$1; shift ;;
esac
engine_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -z "${ROCM_PATH:-}" ]; then # /opt/rocm/core (ROCm 10 split layout) when it holds amdclang, else /opt/rocm
  if [ -x /opt/rocm/core/bin/amdclang ]; then ROCM_PATH=/opt/rocm/core; else ROCM_PATH=/opt/rocm; fi
fi
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Qwen's legacy Q5_K->Q8 default wastes memory and requantizes this model.
export IE_Q5K_NATIVE=${IE_Q5K_NATIVE:-1}
export IE_EMBED_HOST=${IE_EMBED_HOST:-0}
# 2..16 tokens use the token-reuse GEMV kernels (Q5_K: ie_gemv_q5kq8_tr*);
# the 64-token WMMA tiles cost a whole tile below that (T=2: 177 vs 29 ms).
export IE_GEMM_MIN=${IE_GEMM_MIN:-17}
# These optional modules target gfx12 only.
# IE_MK: the persistent megakernel (ported to gfx1100 on 2026-11-28). Bitwise-identical
# output; cuts T=1 decode ~0.5 ms and T=2..4 verify 0.1-0.35 ms. IE_MK=0 to opt out.
export IE_SALUKI_KERNELS=${IE_SALUKI_KERNELS:-0} IE_INKLING_KERNELS=${IE_INKLING_KERNELS:-0} IE_MK=${IE_MK:-1}
# ie_gdn_seq_wmma_gnorm on 2 workgroups per value head (96 CUs, 48 heads): -5 ms per 512-token chunk, bit-identical.
export IE_GDN_SPLIT=${IE_GDN_SPLIT:-2}
if [ ! -f "$model_path" ]; then
  echo "missing GGUF: $model_path" >&2
  exit 1
fi
if [ ! -x "$engine_dir/build-gfx1100/ie-serve" ] || [ ! -f "$engine_dir/build-gfx1100/ie_kernels.hsaco" ]; then
  echo "build first: make -C $engine_dir gfx1100 ROCM_PATH=$ROCM_PATH" >&2
  exit 1
fi
set -- "$engine_dir/build-gfx1100/ie-serve" "$model_path" \
  --backend gpu --hsaco "$engine_dir/build-gfx1100/ie_kernels.hsaco" \
  --host 127.0.0.1 --port 8090 --ctx 8192 --chunk 1024 --draft 5 --draft-pmin 0.45 "$@"
# Overview of what is about to run (stderr, so stdout stays clean). IE_API_KEY is masked.
shq() { case $1 in *[!A-Za-z0-9_./:=,+-]*|'') printf "'%s'" "$(printf %s "$1" | sed "s/'/'\\\\''/g")" ;; *) printf %s "$1" ;; esac; }
{
  real_model=$(readlink -f -- "$model_path")
  echo "== serve-gfx1100 =="
  echo "model : $(basename -- "$model_path") ($(du -Lh -- "$model_path" | cut -f1))"
  echo "        $model_path"
  [ "$real_model" = "$model_path" ] || echo "        -> $real_model"
  echo "rocm  : $ROCM_PATH"
  echo "env   :$(env | grep '^IE_' | sort | sed 's/^IE_API_KEY=.*/IE_API_KEY=***/' | tr '\n' ' ' | sed 's/^/ /;s/ $//')"
  printf 'cmd   :'; for a in "$@"; do printf ' '; shq "$a"; done; echo
  echo "=================="
} >&2
exec "$@"
