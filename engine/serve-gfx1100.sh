#!/bin/sh
# RX 7900 XTX / Qwen3.8-27B UD-Q4_K_XL starting profile.
#   sh engine/serve-gfx1100.sh [MODEL.gguf] [ie-serve options]
# Defaults: 8K context, 128-token prefill chunks, no drafts, fp16 KV.
# Extra options are last and override the defaults. IE_API_KEY is honored.
set -eu
hub_cache=${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}
model_path=${MODEL_GGUF:-$hub_cache/models--unsloth--Qwen3.8-27B-GGUF/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q4_K_XL.gguf}
case ${1:-} in
  -h|--help) echo "usage: $0 [MODEL.gguf] [ie-serve options]"; exit 0 ;;
  ''|--*) ;; # use the pinned cached model (or MODEL_GGUF)
  *) model_path=$1; shift ;;
esac
engine_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
: "${ROCM_PATH:=/opt/rocm/core}"
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Qwen's legacy Q5_K->Q8 default wastes memory and requantizes this model.
export IE_Q5K_NATIVE=${IE_Q5K_NATIVE:-1}
export IE_EMBED_HOST=${IE_EMBED_HOST:-0}
# Native Q5_K projections exceed the old short-token staging buffer; use
# matrix cores from T=2 instead of rereading each matrix for every token.
export IE_GEMM_MIN=${IE_GEMM_MIN:-2}
# These optional modules and persistent-kernel presets target gfx12.
export IE_SALUKI_KERNELS=0 IE_INKLING_KERNELS=0 IE_MK=0
if [ ! -f "$model_path" ]; then
  echo "missing GGUF: $model_path" >&2
  exit 1
fi
if [ ! -x "$engine_dir/build-gfx1100/ie-serve" ] || [ ! -f "$engine_dir/build-gfx1100/ie_kernels.hsaco" ]; then
  echo "build first: make -C $engine_dir gfx1100 ROCM_PATH=$ROCM_PATH" >&2
  exit 1
fi
exec "$engine_dir/build-gfx1100/ie-serve" "$model_path" \
  --backend gpu --hsaco "$engine_dir/build-gfx1100/ie_kernels.hsaco" \
  --host 127.0.0.1 --port 8090 --ctx 8192 --chunk 128 --draft 0 "$@"
