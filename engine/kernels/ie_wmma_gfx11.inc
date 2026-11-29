/* RDNA3 implementation of the gfx12 fragment contract used by the engine.
 * Native gfx11 WMMA requires replicated A/B fragments and interleaved C
 * rows. Shuffle at the boundary so existing tiling and epilogues stay valid.
 * Correctness bridge: hot kernels can subsequently retain native fragments
 * across K iterations to eliminate these conversions.
 * Reference: AMD ROCm Optimization Guide, RDNA3/RDNA4 dense WMMA builtins.
 */
#ifndef IE_WMMA_GFX11_INC
#define IE_WMMA_GFX11_INC
#if defined(__gfx1100__)
#define IE_WAIT_LDS "s_waitcnt lgkmcnt(0)"
#else
#define IE_WAIT_LDS "s_wait_dscnt 0x0"
#endif
#if defined(__gfx1100__)
typedef int ie11_i2 __attribute__((ext_vector_type(2)));
typedef int ie11_i4 __attribute__((ext_vector_type(4)));
typedef int ie11_i8 __attribute__((ext_vector_type(8)));
typedef short ie11_s16 __attribute__((ext_vector_type(16)));
typedef float ie11_f8 __attribute__((ext_vector_type(8)));
typedef _Float16 ie11_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 ie11_h16 __attribute__((ext_vector_type(16)));
typedef __bf16 ie11_b8 __attribute__((ext_vector_type(8)));

static inline __attribute__((always_inline)) int ie11_shuffle(int v, unsigned lane) {
  return __builtin_amdgcn_ds_bpermute(lane * 4u, v);
}
static inline __attribute__((always_inline)) ie11_i8 ie11_to_native(ie11_i8 c) {
  const unsigned l = __builtin_amdgcn_workitem_id_x() & 31u, g = l >> 4;
  ie11_i8 d;
#pragma unroll
  for (unsigned v = 0; v < 8; v++) {
    const unsigned src = (l & 15u) + 16u * (v >> 2);
    const int even = ie11_shuffle(c[(2u * v) & 7u], src);
    const int odd = ie11_shuffle(c[(2u * v + 1u) & 7u], src);
    d[v] = g ? odd : even;
  }
  return d;
}
static inline __attribute__((always_inline)) ie11_i8 ie11_from_native(ie11_i8 c) {
  const unsigned l = __builtin_amdgcn_workitem_id_x() & 31u, g = l >> 4;
  ie11_i8 d;
#pragma unroll
  for (unsigned v = 0; v < 8; v++) {
    const unsigned src = (l & 15u) + 16u * (v & 1u);
    const int low = ie11_shuffle(c[v >> 1], src);
    const int high = ie11_shuffle(c[4u + (v >> 1)], src);
    d[v] = g ? high : low;
  }
  return d;
}
static inline __attribute__((always_inline)) ie11_i4 ie11_expand_i8(ie11_i2 a) {
  const unsigned l = __builtin_amdgcn_workitem_id_x() & 15u;
  return (ie11_i4){ie11_shuffle(a[0], l), ie11_shuffle(a[1], l),
                   ie11_shuffle(a[0], l + 16u), ie11_shuffle(a[1], l + 16u)};
}
/* FP16/BF16 gfx12 registers: low half-wave K={0..3,8..11},
 * high half-wave K={4..7,12..15}. Replicate all 16 in K order. */
static inline __attribute__((always_inline)) ie11_i8 ie11_expand_16(ie11_i4 a) {
  const unsigned l = __builtin_amdgcn_workitem_id_x() & 15u;
  return (ie11_i8){ie11_shuffle(a[0], l), ie11_shuffle(a[1], l),
                   ie11_shuffle(a[0], l + 16u), ie11_shuffle(a[1], l + 16u),
                   ie11_shuffle(a[2], l), ie11_shuffle(a[3], l),
                   ie11_shuffle(a[2], l + 16u), ie11_shuffle(a[3], l + 16u)};
}
/* Replicate a 8-half A/B fragment into the 16-half native operand. Exposed so a
 * caller that reuses one operand across several MMA tiles (an attention P
 * fragment, say) can replicate it once instead of once per call. */
static inline __attribute__((always_inline)) ie11_h16 ie11_rep_16(ie11_h8 a) {
  return __builtin_bit_cast(ie11_h16, ie11_expand_16(__builtin_bit_cast(ie11_i4, a)));
}
/* Integer flags must remain compile-time constants, so dispatch through a
 * macro rather than losing them as function parameters. */
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(sa, a, sb, b, c, clamp) \
  ie11_from_native(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32( \
      sa, ie11_expand_i8(a), sb, ie11_expand_i8(b), ie11_to_native(c), clamp))

static inline __attribute__((always_inline)) ie11_f8 ie11_wmma_f16(ie11_h8 a, ie11_h8 b, ie11_f8 c) {
  const ie11_h16 ar = __builtin_bit_cast(ie11_h16, ie11_expand_16(__builtin_bit_cast(ie11_i4, a)));
  const ie11_h16 br = __builtin_bit_cast(ie11_h16, ie11_expand_16(__builtin_bit_cast(ie11_i4, b)));
  const ie11_f8 cr = __builtin_bit_cast(ie11_f8, ie11_to_native(__builtin_bit_cast(ie11_i8, c)));
  const ie11_f8 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ar, br, cr);
  return __builtin_bit_cast(ie11_f8, ie11_from_native(__builtin_bit_cast(ie11_i8, d)));
}
/* Same contract with the A/B replication already done by the caller (see
 * ie11_rep_16); only the C permutation is left to pay. */
static inline __attribute__((always_inline)) ie11_f8 ie11_wmma_f16_pa(ie11_h16 ar, ie11_h16 br, ie11_f8 c) {
  const ie11_f8 cr = __builtin_bit_cast(ie11_f8, ie11_to_native(__builtin_bit_cast(ie11_i8, c)));
  const ie11_f8 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ar, br, cr);
  return __builtin_bit_cast(ie11_f8, ie11_from_native(__builtin_bit_cast(ie11_i8, d)));
}
static inline __attribute__((always_inline)) ie11_f8 ie11_wmma_bf16(ie11_b8 a, ie11_b8 b, ie11_f8 c) {
  const ie11_s16 ar = __builtin_bit_cast(ie11_s16, ie11_expand_16(__builtin_bit_cast(ie11_i4, a)));
  const ie11_s16 br = __builtin_bit_cast(ie11_s16, ie11_expand_16(__builtin_bit_cast(ie11_i4, b)));
  const ie11_f8 cr = __builtin_bit_cast(ie11_f8, ie11_to_native(__builtin_bit_cast(ie11_i8, c)));
  const ie11_f8 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ar, br, cr);
  return __builtin_bit_cast(ie11_f8, ie11_from_native(__builtin_bit_cast(ie11_i8, d)));
}
/* Gated DeltaNet uses three BF16 products to retain FP32 input precision.
 * Keep the accumulator in native gfx11 layout across all three, and share
 * the replicated high fragments instead of shuffling them a second time. */
static inline __attribute__((always_inline)) ie11_f8 ie11_wmma_bf16_pair(
    ie11_b8 ah, ie11_b8 al, ie11_b8 bh, ie11_b8 bl, ie11_f8 c) {
  const ie11_s16 a_hi = __builtin_bit_cast(ie11_s16, ie11_expand_16(__builtin_bit_cast(ie11_i4, ah)));
  const ie11_s16 a_lo = __builtin_bit_cast(ie11_s16, ie11_expand_16(__builtin_bit_cast(ie11_i4, al)));
  const ie11_s16 b_hi = __builtin_bit_cast(ie11_s16, ie11_expand_16(__builtin_bit_cast(ie11_i4, bh)));
  const ie11_s16 b_lo = __builtin_bit_cast(ie11_s16, ie11_expand_16(__builtin_bit_cast(ie11_i4, bl)));
  ie11_f8 d = __builtin_bit_cast(ie11_f8, ie11_to_native(__builtin_bit_cast(ie11_i8, c)));
  d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_hi, b_hi, d);
  d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_hi, b_lo, d);
  d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_lo, b_hi, d);
  return __builtin_bit_cast(ie11_f8, ie11_from_native(__builtin_bit_cast(ie11_i8, d)));
}
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 ie11_wmma_f16
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12 ie11_wmma_bf16
#endif
#endif
