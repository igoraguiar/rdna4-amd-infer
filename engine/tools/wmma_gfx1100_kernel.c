/* RDNA3 wave32 WMMA layout probe. Both half-waves replicate the full K
 * fragment; accumulator v in lane l covers row 2*v+l/16, column l%16.
 * This differs from the gfx12 kernels' partitioned inputs and contiguous rows. */
typedef int i4 __attribute__((ext_vector_type(4)));
typedef int i8 __attribute__((ext_vector_type(8)));
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
#include "../kernels/ie_wmma_gfx11.inc"
#define G __attribute__((address_space(1)))
#define K __attribute__((amdgpu_kernel, visibility("protected")))

K void wmma_i8(const G signed char *a, const G signed char *bt, G int *out) {
  const unsigned l = __builtin_amdgcn_workitem_id_x();
  const i4 av = *(const G i4 *)(a + (l % 16) * 16);
  const i4 bv = *(const G i4 *)(bt + (l % 16) * 16);
  const i8 zero = {0};
  const i8 c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, av, 1, bv, zero, 0);
  for (unsigned v = 0; v < 8; v++) out[(2 * v + l / 16) * 16 + l % 16] = c[v];
}

K void wmma_f16(const G _Float16 *a, const G _Float16 *bt, G float *out) {
  const unsigned l = __builtin_amdgcn_workitem_id_x();
  const h16 av = *(const G h16 *)(a + (l % 16) * 16);
  const h16 bv = *(const G h16 *)(bt + (l % 16) * 16);
  const f8 zero = {0};
  const f8 c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av, bv, zero);
  for (unsigned v = 0; v < 8; v++) out[(2 * v + l / 16) * 16 + l % 16] = c[v];
}

/* Exercise the engine's gfx12 contract with nonzero accumulators and two
 * products. This catches A/B packing and both accumulator permutations. */
K void wmma_i8_bridge(const G signed char *a, const G signed char *bt, G int *out) {
  const unsigned l = __builtin_amdgcn_workitem_id_x(), g = l / 16u, col = l % 16u;
  const ie11_i2 av = *(const G ie11_i2 *)(a + col * 16u + 8u * g);
  const ie11_i2 bv = *(const G ie11_i2 *)(bt + col * 16u + 8u * g);
  i8 c;
  for (unsigned v = 0; v < 8; v++) c[v] = (int)(8u * g + v) * 17 - (int)col * 3;
  c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, av, 1, bv, c, 0);
  c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, av, 1, bv, c, 0);
  for (unsigned v = 0; v < 8; v++) out[(8u * g + v) * 16u + col] = c[v];
}

#define BRIDGE_FLOAT(name, scalar, vector, wmma, convert) \
K void name(const G _Float16 *a, const G _Float16 *bt, G float *out) { \
  const unsigned l = __builtin_amdgcn_workitem_id_x(), g = l / 16u, col = l % 16u; \
  vector av, bv; f8 c; \
  for (unsigned v = 0; v < 8; v++) { \
    const unsigned k = 4u * g + v % 4u + 8u * (v / 4u); \
    av[v] = convert(a[col * 16u + k]); bv[v] = convert(bt[col * 16u + k]); \
    c[v] = (float)((int)(8u * g + v) * 17 - (int)col * 3); \
  } \
  c = wmma(av, bv, c); c = wmma(av, bv, c); \
  for (unsigned v = 0; v < 8; v++) out[(8u * g + v) * 16u + col] = c[v]; \
}
static inline _Float16 as_half(_Float16 x) { return x; }
static inline __bf16 as_bfloat(_Float16 x) {
  const unsigned short bits = (unsigned short)(__builtin_bit_cast(unsigned, (float)x) >> 16);
  return __builtin_bit_cast(__bf16, bits);
}
BRIDGE_FLOAT(wmma_f16_bridge, _Float16, ie11_h8, ie11_wmma_f16, as_half)
BRIDGE_FLOAT(wmma_bf16_bridge, __bf16, ie11_b8, ie11_wmma_bf16, as_bfloat)

static inline f8 pair_probe(ie11_b8 ah, ie11_b8 bh, f8 c) {
  ie11_b8 al, bl;
#pragma unroll
  for (unsigned i = 0; i < 8; i++) {
    const unsigned short a = (unsigned short)(__builtin_bit_cast(unsigned, (float)ah[i] / 128.0f) >> 16);
    const unsigned short b = (unsigned short)(__builtin_bit_cast(unsigned, (float)bh[i] / 256.0f) >> 16);
    al[i] = __builtin_bit_cast(__bf16, a); bl[i] = __builtin_bit_cast(__bf16, b);
  }
  return ie11_wmma_bf16_pair(ah, al, bh, bl, c);
}
BRIDGE_FLOAT(wmma_bf16_pair_bridge, __bf16, ie11_b8, pair_probe, as_bfloat)

/* Chained-native FP16 accumulation, mirroring the hd=72 attention's PV loop
 * (engine/kernels/ie_vision_attn_hd72.inc): five accumulators, one per
 * head-dim tile, start in the native layout and are fed straight back as `c`
 * through `steps` v_wmma calls with no ie11_wmma_f16 round trip in between;
 * each column is rescaled between steps the way online softmax does, and the
 * result is canonicalised once at the end. Tile 4 zero-pads A rows 8..15 like
 * the padded 5th V tile, every step uses a different B, and every tile a
 * different A, so nothing can be CSE'd. mode bit 0 runs the identical loop
 * through the bridge (canonical accumulator) so the host can compare the two
 * bit for bit; mode bit 1 selects a nonzero initial accumulator. */
K void wmma_f16_chain(const G _Float16 *a, const G _Float16 *bt, G float *out,
                      unsigned steps, unsigned mode) {
  const unsigned l = __builtin_amdgcn_workitem_id_x(), g = l / 16u, col = l % 16u;
  ie11_f8 o[5];
  for (unsigned t = 0; t < 5; t++) {
    ie11_f8 c = {0.0f};
    if (mode & 2u) for (unsigned v = 0; v < 8; v++) c[v] = (float)((int)(8u * g + v) * 17 - (int)col * 3);
    o[t] = (mode & 1u) ? c : __builtin_bit_cast(ie11_f8, ie11_to_native(__builtin_bit_cast(ie11_i8, c)));
  }
#pragma clang loop unroll(disable)
  for (unsigned s = 0; s < steps; s++) {
    const float rsc = 1.0f + (float)(s + 1u) * (float)(col + 1u) / 128.0f;
    ie11_h8 bv;
    for (unsigned v = 0; v < 8; v++) {
      bv[v] = bt[col * 16u + ((8u * g + v + 5u * s) & 15u)];
      o[0][v] *= rsc; o[1][v] *= rsc; o[2][v] *= rsc; o[3][v] *= rsc; o[4][v] *= rsc;
    }
    const ie11_h16 br = ie11_rep_16(bv);
#pragma unroll
    for (unsigned t = 0; t < 5; t++) {
      ie11_h8 av;
      for (unsigned v = 0; v < 8; v++)
        av[v] = (t == 4u && col >= 8u) ? (_Float16)0 : a[((col + 3u * t) & 15u) * 16u + 8u * g + v];
      const ie11_h16 ar = ie11_rep_16(av);
      if (mode & 1u) o[t] = ie11_wmma_f16_pa(ar, br, o[t]);
      else o[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ar, br, o[t]);
    }
    __builtin_amdgcn_sched_barrier(0);
  }
  for (unsigned t = 0; t < 5; t++) {
    const ie11_f8 c = (mode & 1u) ? o[t] : __builtin_bit_cast(ie11_f8, ie11_from_native(__builtin_bit_cast(ie11_i8, o[t])));
    for (unsigned v = 0; v < 8; v++) out[t * 256u + (8u * g + v) * 16u + col] = c[v];
  }
}
