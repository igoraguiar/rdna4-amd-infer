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

Results (2026-11-27, later):
- TRW=8 ENG=<-DQ5K_TR_R=1 build> python3 ab.py ...: Q5_K _tr with 1 row per wave (8 rows per workgroup) is no
  better at T = 2-4 and worse at T = 6 (17408x5120: 88.6 vs 76.3 us; 34816x5120: 176.6 vs 143.1). Keep 2.
- Run-to-run noise of ab.py is ~10% (17408x5120 T=2 _tr: 66.0 us in one run, 73.9 in another); compare A/B
  in the same run.
- In the model, the verify GEMVs cost 20.7 (T=1, fused swiglu1/multi1) / 22.9 (T=2) / 24.4 (T=4) / 25.9 ms
  (T=6) per step. Every verify T runs at the 327 W power cap; sclk is 2,837 MHz at T=1 decode, 2,876 at T=2,
  2,727 at T=6 (IE_VERIFY_BENCH=T IE_VERIFY_BENCH_REPS=300 with hwmon freq1_input / power1_average sampled).
- rocprofv3 --kernel-trace inflates the gaps: ~1/3 of the launches after a large GEMV show 7.6 us instead of
  3.2 us under the profiler (verify T=6: 31.58 ms profiled, 30.75 unprofiled), and a GEMV -> RMSNorm pair in
  isolation costs only the norm's 4.1 us. The real launch floor is ~3.3 us.
- WMMA for the verify GEMVs (not built): on RDNA3 the int8 WMMA rate (~60 T MAC/s) equals v_dot4 at full rate
  (4096 MACs per 32 cycles per SIMD either way), and the dot4s are ~8 of the ~12 VALU ops per (block, token)
  in the _tr loops, so WMMA could remove at most the other ~4, less its layout shuffles and per-block scales.
