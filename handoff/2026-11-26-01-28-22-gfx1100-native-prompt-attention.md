# gfx1100 native prompt attention handoff

## Starting point

Continue prefill tuning on `gfx1100-qwen38-poc` toward the target in
[BACKLOG.md](../BACKLOG.md). Commit `0d6adee` finished the prompt-attention
work from the [previous handoff](2026-11-26-00-33-26-gfx1100-native-gdn-wmma.md).
The implementation is in [ie_attn_pl.inc](../engine/kernels/ie_attn_pl.inc).
The backlog records throughput, parity coverage, the Q8 occupancy experiment,
and the two-K-block GEMM trial.

Use `0d6adee` as the baseline for new tuning and `ba94ef6` if reproducing
the attention comparison. The gfx1201 shared module compiled during this
session. Its runtime check still needs an RDNA4 device.

## Resume profiling

- Start with `engine/build-gfx1100/attn-native/timing-native-512.log`.
  Q5_K and IQ4_XS now account for about 70% of the timed ops. The profile
  labels prompt attention `ie_attn_long`. The dispatch trace in
  `baseline_kernel_stats.csv` identifies the kernel as `ie_attn_pl`.
- Review the GEMM ablations in [BACKLOG.md](../BACKLOG.md) before choosing
  the next experiment. The smaller K step reduced register and LDS use,
  and the direct timings in `engine/build-gfx1100/kx-kb2/kernel.log`
  show the resulting latency cost.
- Use separate build directories and hold prompt IDs, chunk size, and
  `IE_GDN_SPLIT` fixed within each A/B run. For HTTP use `--no-cache` and
  `IE_SPEED_LOG=0`. For batched numerical comparisons use `ie-run --ppl
  --ppl-first N --kld-save FILE`. `--dump-logits` forces single-token
  prefill.

## Local reproduction

- ROCm is under `/opt/rocm`. GPU runs need host access on this machine
  because the sandbox lacks `/dev/kfd`. Run the regression suite with
  `make -C engine gfx1100-check ROCM_PATH=/opt/rocm`.
- The ignored `engine/build-gfx1100/attn-native/` directory contains
  `validate.py`, the tested candidate HSACOs, `model-http-mtp.log`,
  `check.log`, and per-run logs. The harness uses the pre-attention FP16
  HSACO in `engine/build-gfx1100/gdn-native/` and imports that directory's
  `validate.py` for the real-model runs. Run the attention harness with
  `kernel q8` for direct parity or `model http mtp` for real-model A/B.
  It writes logs next to itself.
- The benchmark uses the cached revision pinned by
  [serve-gfx1100.sh](../engine/serve-gfx1100.sh). The saved modules, fixtures,
  and harnesses are machine-local build artifacts.

## Suggested skills

- Use `hf-cli` if you need to locate or restore the pinned GGUF from the
  Hugging Face Hub.
