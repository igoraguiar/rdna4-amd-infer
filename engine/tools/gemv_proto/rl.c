/* Row-per-lane multi-token GEMV prototype (gfx1100), MAT_Q5K, T = 1 .. RL_MAXT tokens.
 * Workgroup: 32 rows (lane l = row 32 g + l), 8 waves split K: wave w does the chunks c = w, w + 8, ... of RL_BU blocks.
 * The activations of a (chunk, token) are wave-uniform: scalar loads. Partial sums of the 8 waves are added in LDS
 * in wave order. Layouts as the engine (core/ie_core.h, core/ie_ext.h): Q5_K nibble words (r nb + b) 4 + w, high-bit
 * words at rows nb 4 + r nb + b; qs: (sc | mn << 8) at r nb + b, then (d, dmin) f16 at rows nb + (r nb / 8 + b / 8) 2;
 * x (token stride xs bytes): 32 nb int8, nb f32 scales, nb i32 sums. */
#include <stdbool.h>
#define G __attribute__((address_space(1)))
#define LDS __attribute__((address_space(3), loader_uninitialized))
#define KERNEL __attribute__((amdgpu_kernel, visibility("protected"))) void
typedef unsigned int u32;
typedef unsigned short u16;
typedef _Float16 f16;
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x8 __attribute__((ext_vector_type(8)));
typedef float f4 __attribute__((ext_vector_type(4)));
static inline u32 tid(void) { return __builtin_amdgcn_workitem_id_x(); }
static inline u32 spread4(u32 x) { return ((x & 15u) * 0x00204081u) & 0x01010101u; }
static inline u32 dot4_us(u32 acc, u32 a, u32 b) { return (u32)__builtin_amdgcn_sudot4(false, (int)a, true, (int)b, (int)acc, false); }
static inline u32 dot4_ss(u32 acc, u32 a, u32 b) { return (u32)__builtin_amdgcn_sudot4(true, (int)a, true, (int)b, (int)acc, false); }
#ifndef RL_BU
#define RL_BU 4u
#endif
#ifndef RL_MAXT
#define RL_MAXT 8u
#endif
static LDS float rl_red[8u * RL_MAXT * 32u];

static inline __attribute__((always_inline)) void rl_q5k_run(const u32 MAXT, const G u32 *__restrict__ qw, const G u16 *__restrict__ qs,
    const G unsigned char *__restrict__ xq, G float *y, u32 rows, u32 nb, u32 T, u32 xs, u32 ys, const G float *res, u32 rs) {
#pragma clang fp contract(off)
  const u32 l = tid() & 31u, w = __builtin_amdgcn_readfirstlane(tid() >> 5);
  const u32 r = __builtin_amdgcn_workgroup_id_x() * 32u + l, rr = r < rows ? r : rows - 1u;
  const G u32 *wrow = qw + (unsigned long)rr * nb * 4u;
  const G u32 *hrow = qw + (unsigned long)rows * nb * 4u + (unsigned long)rr * nb;
  const G u16 *smr = qs + (unsigned long)rr * nb;
  const G f16 *ddr = (const G f16 *)qs + (unsigned long)rows * nb + (unsigned long)rr * (nb / 8u) * 2u;
  float acc[RL_MAXT];
#pragma clang loop unroll(full)
  for (u32 j = 0; j < MAXT; j++) acc[j] = 0.0f;
  const u32 nch = nb / RL_BU;
  for (u32 c = w; c < nch; c += 8u) {
    const u32 b0 = c * RL_BU;
    u32x4 w4[RL_BU];
    u32 hb[RL_BU], sm[RL_BU];
#pragma clang loop unroll(full)
    for (u32 i = 0; i < RL_BU; i++) w4[i] = *(const G u32x4 *)(wrow + (b0 + i) * 4u);
    if (RL_BU == 4u) {
      const u32x4 h = *(const G u32x4 *)(hrow + b0);
      hb[0] = h.x, hb[1] = h.y, hb[2] = h.z, hb[3] = h.w;
      const u32x4 s2 = *(const G u32x4 *)(smr + b0 - (b0 & 7u) ); /* 8 u16 of the super-block */
      const u32 sw = (b0 & 4u) ? 2u : 0u;
      const u32 s01 = sw ? s2.z : s2.x, s23 = sw ? s2.w : s2.y;
      sm[0] = s01 & 0xFFFFu, sm[1] = s01 >> 16, sm[2] = s23 & 0xFFFFu, sm[3] = s23 >> 16;
    } else {
#pragma clang loop unroll(full)
      for (u32 i = 0; i < RL_BU; i++) hb[i] = hrow[b0 + i], sm[i] = smr[b0 + i];
    }
    const float dv = (float)ddr[(b0 >> 3) * 2u], mv = (float)ddr[(b0 >> 3) * 2u + 1u];
    u32 wm[RL_BU][8];
    float sc[RL_BU], mm[RL_BU];
#pragma clang loop unroll(full)
    for (u32 i = 0; i < RL_BU; i++) {
      const u32 wq[4] = {w4[i].x, w4[i].y, w4[i].z, w4[i].w};
#pragma clang loop unroll(full)
      for (u32 k = 0; k < 4u; k++) {
        wm[i][2u * k] = (wq[k] & 0x0F0F0F0Fu) | (spread4(hb[i] >> (4u * k)) << 4u);
        wm[i][2u * k + 1u] = ((wq[k] >> 4u) & 0x0F0F0F0Fu) | (spread4(hb[i] >> (16u + 4u * k)) << 4u);
      }
      sc[i] = dv * (float)(sm[i] & 63u), mm[i] = mv * (float)(sm[i] >> 8);
    }
#pragma clang loop unroll(full)
    for (u32 j = 0; j < MAXT; j++) {
      if (j < T) {
        const G unsigned char *xj = xq + (unsigned long)j * xs;
        const f4 da = *(const G f4 *)(xj + 32u * nb + 4u * b0);
        const u32x4 as = *(const G u32x4 *)(xj + 36u * nb + 4u * b0);
        const float dav[4] = {da.x, da.y, da.z, da.w};
        const u32 asv[4] = {as.x, as.y, as.z, as.w};
#pragma clang loop unroll(full)
        for (u32 i = 0; i < RL_BU; i++) {
          const u32x8 a = *(const G u32x8 *)(xj + 32u * (b0 + i));
          u32 d = 0u;
          d = dot4_us(dot4_us(d, wm[i][0], a.s0), wm[i][1], a.s4);
          d = dot4_us(dot4_us(d, wm[i][2], a.s1), wm[i][3], a.s5);
          d = dot4_us(dot4_us(d, wm[i][4], a.s2), wm[i][5], a.s6);
          d = dot4_us(dot4_us(d, wm[i][6], a.s3), wm[i][7], a.s7);
          const float x = dav[i & 3u] * (float)(int)asv[i & 3u];
          acc[j] = __builtin_fmaf(-mm[i], x, __builtin_fmaf(sc[i] * (float)(int)d, dav[i & 3u], acc[j]));
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (u32 j = 0; j < MAXT; j++) rl_red[(w * MAXT + j) * 32u + l] = acc[j];
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  for (u32 t = tid(); t < MAXT * 32u; t += 256u) {
    const u32 j = t >> 5, ll = t & 31u, row = __builtin_amdgcn_workgroup_id_x() * 32u + ll;
    float s = 0.0f;
    for (u32 v = 0; v < 8u; v++) s += rl_red[(v * MAXT + j) * 32u + ll];
    if (j < T && row < rows) {
      if (res) s = ((const G float *)((const G unsigned char *)res + (unsigned long)j * rs))[row] + s;
      ((G float *)((G unsigned char *)y + (unsigned long)j * ys))[row] = s;
    }
  }
}
KERNEL rl_q5k8(const G u32 *qw, const G u16 *qs, const G unsigned char *xq, G float *y, u32 rows, u32 nb, u32 T, u32 xs, u32 ys,
               const G float *res, u32 rs) {
  rl_q5k_run(8u, qw, qs, xq, y, rows, nb, T, xs, ys, res, rs);
}
KERNEL rl_q5k4(const G u32 *qw, const G u16 *qs, const G unsigned char *xq, G float *y, u32 rows, u32 nb, u32 T, u32 xs, u32 ys,
               const G float *res, u32 rs) {
  rl_q5k_run(4u, qw, qs, xq, y, rows, nb, T, xs, ys, res, rs);
}
KERNEL rl_q5k1(const G u32 *qw, const G u16 *qs, const G unsigned char *xq, G float *y, u32 rows, u32 nb, u32 T, u32 xs, u32 ys,
               const G float *res, u32 rs) {
  rl_q5k_run(1u, qw, qs, xq, y, rows, nb, T, xs, ys, res, rs);
}
