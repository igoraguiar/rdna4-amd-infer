gemv_proto: A/B harness for the multi-token (MTP verify) GEMV kernels on gfx1100.

  sh build.sh rl.c /tmp/rl.hsaco                       # build a prototype module (prints VGPRs / spills)
  python3 ab.py /tmp/rl.hsaco [rows,cols,T ...]        # engine ie_gemv_q5kq8 (x T) and _tr4/_tr8 vs rl_q5k*
  ENG=other.hsaco python3 ab.py ...                    # A/B another build of kernels/ie_kernels.c
  sh build.sh gap.c /tmp/gap.hsaco && python3 gap.py /tmp/gap.hsaco   # launch gap: stream vs HIP graph

ab.py rotates > 400 MB of weight copies (the 96 MB Infinity Cache otherwise serves repeats at > 1 TB/s),
warms the clocks up, and takes the median of 5 trials. It checks that the engine _tr kernel is bitwise
equal to the T = 1 kernel, and prints the prototype's max error / rms.

Results (2026-11-27):
- rl.c (one row per lane, 8 waves split K, activations through scalar loads): correct (err ~1e-6), but
  no faster than the engine kernels (600-700 GB/s): the per-lane weight reads are uncoalesced. Dropped.
- gap.py: 650 dependent kernels, ~3.0-3.6 us each on a stream, ~2.6-2.95 us in a HIP graph (1 workgroup:
  4.5 vs 2.8). A decode graph would save ~0.4 ms of a 24.8 ms token: not worth it.
