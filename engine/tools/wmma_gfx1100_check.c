/* Hardware correctness gate for the gfx1100 port (Linux, HIP loaded dynamically).
 * Build/run from engine/:
 *   make gfx1100-check-build GPU_CC=/opt/rocm/core/bin/amdclang GPU_LD=/opt/rocm/core/lib/llvm/bin/ld.lld
 *   LD_LIBRARY_PATH=/opt/rocm/core/lib build/wmma_gfx1100_check build/wmma_gfx1100.hsaco
 * Checks signed INT8 and FP16->FP32 WMMA against CPU products, including
 * nonzero outputs, signed extrema, and multiple independent matrices.
 * --bridge routes the FP16/INT8 products through kernels/ie_wmma_gfx11.inc;
 * --chain additionally runs the hd=72 attention's PV loop shape with the
 * accumulator kept in the native gfx11 layout across several v_wmma calls and
 * compares it bit for bit with the same loop through the bridge.
 * This is a lane-layout check, not an inference performance benchmark. */
#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *lib;
static const char *(*error_string)(int);
static void check(int rc, const char *what) {
  if (rc) {
    fprintf(stderr, "%s: %s (%d)\n", what, error_string(rc), rc);
    exit(1);
  }
}
#define HIP(call) check((call), #call)
static void *symbol(const char *name) {
  void *p = dlsym(lib, name);
  if (!p) { fprintf(stderr, "missing HIP symbol %s\n", name); exit(1); }
  return p;
}
typedef int (*hip_launch_fn)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                              unsigned, void *, void **, void **);
typedef int (*hip_sync_fn)(void);
typedef int (*hip_copy_fn)(void *, const void *, size_t, int);
static float u32_as_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t state = 1;
static uint32_t next(void) {
  state ^= state << 13; state ^= state >> 17; state ^= state << 5;
  return state;
}

/* CPU model of wmma_f16_chain: tile t accumulator entry (m, n) after `steps`
 * rescaled products. Also returns a bound on the magnitudes that fed it, so the
 * caller can scale the FP32 tolerance the same way the bridge check does. */
static double chain_ref(const _Float16 *a, const _Float16 *bt, unsigned t, unsigned m, unsigned n,
                        unsigned steps, int init_nz, double *scale_out) {
  double val = init_nz ? (double)((int)m * 17 - (int)n * 3) : 0.0, scale = init_nz ? fabs(val) : 0.0;
  for (unsigned s = 0; s < steps; s++) {
    const double r = 1.0 + (double)(s + 1) * (n + 1) / 128.0;
    double prod = 0, abs_terms = 0;
    for (unsigned k = 0; k < 16; k++) {
      const double av = (t == 4 && m >= 8) ? 0.0 : (double)a[((m + 3 * t) & 15) * 16 + k];
      const double bv = (double)bt[n * 16 + ((k + 5 * s) & 15)];
      prod += av * bv; abs_terms += fabs(av * bv);
    }
    scale = fabs(r) * scale + fabs(r * val) + abs_terms;
    val = r * val + prod;
  }
  *scale_out = scale;
  return val;
}

/* Runs the chained-native loop and its bridge twin on identical inputs and
 * compares them bit for bit, then each against chain_ref. */
static void check_chain(void *kh, hip_launch_fn launch, hip_sync_fn sync, hip_copy_fn copy, void *da, void *db, void *dc,
                        const _Float16 *ah, const _Float16 *bh, unsigned steps, int init_nz,
                        unsigned *bad_bits, unsigned *bad_cpu) {
  uint32_t cn[5 * 256], cc[5 * 256];
  unsigned mode = init_nz ? 2u : 0u;
  void *args[] = {&da, &db, &dc, &steps, &mode};
  HIP(copy(da, ah, 512, 1)); HIP(copy(db, bh, 512, 1));
  HIP(launch(kh, 1, 1, 1, 32, 1, 1, 0, NULL, args, NULL));
  HIP(sync()); HIP(copy(cn, dc, sizeof cn, 2));
  mode |= 1u;
  HIP(launch(kh, 1, 1, 1, 32, 1, 1, 0, NULL, args, NULL));
  HIP(sync()); HIP(copy(cc, dc, sizeof cc, 2));
  const double nops = steps * 20.0 + 2.0;
  for (unsigned t = 0; t < 5; t++) for (unsigned m = 0; m < 16; m++) for (unsigned n = 0; n < 16; n++) {
    const unsigned idx = t * 256 + m * 16 + n;
    double scale;
    const double ref = chain_ref(ah, bh, t, m, n, steps, init_nz, &scale);
    if (cn[idx] != cc[idx]) {
      if ((*bad_bits)++ < 8) fprintf(stderr, "chain steps=%u init=%d tile %u row %u col %u: native %.9g bridge %.9g\n",
                                      steps, init_nz, t, m, n, u32_as_f32(cn[idx]), u32_as_f32(cc[idx]));
    }
    const double tol = (nops * FLT_EPSILON / (1.0 - nops * FLT_EPSILON)) * scale;
    const double en = fabs((double)u32_as_f32(cn[idx]) - ref);
    const double ec = fabs((double)u32_as_f32(cc[idx]) - ref);
    if (!isfinite(ref) || en > tol || ec > tol) {
      if ((*bad_cpu)++ < 8) fprintf(stderr, "chain steps=%u init=%d tile %u row %u col %u: native %.9g bridge %.9g CPU %.9g (tol %.3g)\n",
                                    steps, init_nz, t, m, n, u32_as_f32(cn[idx]), u32_as_f32(cc[idx]), ref, tol);
    }
  }
}

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3 || (argc == 3 && strcmp(argv[2], "--bridge") && strcmp(argv[2], "--bf16") && strcmp(argv[2], "--bf16-pair") && strcmp(argv[2], "--chain"))) {
    fprintf(stderr, "usage: %s KERNEL.hsaco [--bridge|--bf16|--bf16-pair|--chain]\n", argv[0]); return 2;
  }
  const int bridge = argc == 3, pair = bridge && !strcmp(argv[2], "--bf16-pair");
  const int bf16 = pair || (bridge && !strcmp(argv[2], "--bf16")), chain = bridge && !strcmp(argv[2], "--chain");
  lib = dlopen("libamdhip64.so", RTLD_NOW);
  if (!lib) lib = dlopen("libamdhip64.so.7", RTLD_NOW);
  if (!lib) { fprintf(stderr, "cannot load HIP: %s\n", dlerror()); return 1; }
  error_string = symbol("hipGetErrorString");
  int (*init)(unsigned) = symbol("hipInit");
  int (*alloc)(void **, size_t) = symbol("hipMalloc");
  int (*release)(void *) = symbol("hipFree");
  hip_copy_fn copy = symbol("hipMemcpy");
  int (*load)(void **, const char *) = symbol("hipModuleLoad");
  int (*unload)(void *) = symbol("hipModuleUnload");
  int (*get)(void **, void *, const char *) = symbol("hipModuleGetFunction");
  hip_launch_fn launch = symbol("hipModuleLaunchKernel");
  hip_sync_fn sync = symbol("hipDeviceSynchronize");
  HIP(init(0));
  void *module, *ki, *kh, *da, *db, *dc;
  HIP(load(&module, argv[1]));
  HIP(get(&ki, module, bridge ? "wmma_i8_bridge" : "wmma_i8"));
  HIP(get(&kh, module, pair ? "wmma_bf16_pair_bridge" : bf16 ? "wmma_bf16_bridge" : chain ? "wmma_f16_chain" : bridge ? "wmma_f16_bridge" : "wmma_f16"));
  HIP(alloc(&da, 512)); HIP(alloc(&db, 512)); HIP(alloc(&dc, 5 * 1024));
  void *args[] = {&da, &db, &dc};
  unsigned bad_i = 0, bad_h = 0, bad_bits = 0, bad_cpu = 0;
  double max_abs = 0, max_scaled = 0;
  for (unsigned trial = 0; trial < 64; trial++) {
    signed char ai[256], bi[256];
    _Float16 ah[256], bh[256];
    int ci[256]; float ch[256];
    for (unsigned i = 0; i < 256; i++) {
      ai[i] = (signed char)((int)(next() % 256) - 128);
      bi[i] = (signed char)((int)(next() % 256) - 128);
      /* Binary fractions isolate accumulation error from input conversion. */
      ah[i] = (_Float16)(((int)(next() % 65) - 32) / 8.0f);
      bh[i] = (_Float16)(((int)(next() % 65) - 32) / 8.0f);
      ci[i] = 0x12345678; ch[i] = NAN;
    }
    HIP(copy(da, ai, sizeof ai, 1)); HIP(copy(db, bi, sizeof bi, 1));
    HIP(copy(dc, ci, sizeof ci, 1));
    HIP(launch(ki, 1, 1, 1, 32, 1, 1, 0, NULL, args, NULL));
    HIP(sync()); HIP(copy(ci, dc, sizeof ci, 2));
    HIP(copy(da, ah, sizeof ah, 1)); HIP(copy(db, bh, sizeof bh, 1));
    HIP(copy(dc, ch, sizeof ch, 1));
    if (chain) {
      /* steps 1/2/4/8, alternating zero and nonzero initial accumulators. */
      for (unsigned m = 0; m < 16; m++) for (unsigned n = 0; n < 16; n++) {
        int ri = 0;
        for (unsigned k = 0; k < 16; k++) ri += ai[m * 16 + k] * bi[n * 16 + k];
        bad_i += ci[m * 16 + n] != 2 * ri + (int)m * 17 - (int)n * 3;
      }
      check_chain(kh, launch, sync, copy, da, db, dc, ah, bh, 1u << (trial % 4u), trial & 1u, &bad_bits, &bad_cpu);
      continue;
    }
    HIP(launch(kh, 1, 1, 1, 32, 1, 1, 0, NULL, args, NULL));
    HIP(sync()); HIP(copy(ch, dc, sizeof ch, 2));
    for (unsigned m = 0; m < 16; m++) for (unsigned n = 0; n < 16; n++) {
      int ri = 0; double rh = 0, abs_terms = 0;
      for (unsigned k = 0; k < 16; k++) {
        ri += ai[m * 16 + k] * bi[n * 16 + k];
        const double term = (double)ah[m * 16 + k] * (double)bh[n * 16 + k];
        rh += term; abs_terms += fabs(term);
      }
      if (bridge) {
        const int initial = (int)m * 17 - (int)n * 3;
        const double factor = pair ? 2.0 * (1.0 + 1.0 / 128.0 + 1.0 / 256.0) : 2.0;
        ri = 2 * ri + initial; rh = factor * rh + initial;
        abs_terms = factor * abs_terms + abs(initial);
      }
      bad_i += ci[m * 16 + n] != ri;
      /* FP32 WMMA accumulation need not equal the CPU's reduction bitwise.
       * Scale the error bound by the absolute dot product, including when
       * cancellation makes the answer close to zero (16 FP32 additions). */
      const double err = fabs((double)ch[m * 16 + n] - rh);
      const double nops = pair ? 97.0 : bridge ? 33.0 : 16.0;
      const double tol = (nops * FLT_EPSILON / (1.0 - nops * FLT_EPSILON)) * abs_terms;
      if (err > max_abs) max_abs = err;
      if (abs_terms && err / abs_terms > max_scaled) max_scaled = err / abs_terms;
      if (!isfinite(ch[m * 16 + n]) || err > tol) {
        if (bad_h < 8) fprintf(stderr, "FP16 trial %u row %u col %u: GPU %.9g CPU %.9g\n",
                               trial, m, n, ch[m * 16 + n], rh);
        bad_h++;
      }
    }
  }
  printf("gfx1100 INT8 WMMA%s: %u / 16384 mismatches\n", bridge ? " bridge" : "", bad_i);
  if (chain) {
    /* 64 trials x 5 tiles x 256 entries; each trial compares two launches. */
    printf("gfx1100 FP16 chained-native WMMA (steps 1..8, zero/nonzero init) vs bridge: %u / 81920 bitwise mismatches; vs CPU: %u / 163840\n",
           bad_bits, bad_cpu);
    bad_h = bad_bits + bad_cpu;
  } else {
    printf("gfx1100 %s WMMA%s: %u / 16384 mismatches\n", pair ? "BF16-pair" : bf16 ? "BF16" : "FP16", bridge ? " bridge" : "", bad_h);
    printf("FP16 max absolute error %.9g; max error / sum(abs(products)) %.9g\n", max_abs, max_scaled);
  }
  HIP(release(da)); HIP(release(db)); HIP(release(dc)); HIP(unload(module));
  dlclose(lib);
  return bad_i || bad_h;
}
