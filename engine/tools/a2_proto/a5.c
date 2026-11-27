/* A2 v2 prototype (gfx1100): Q5_K / IQ4_XS weights dequantized to fp16 in LDS, fp16 activations
 * pre-converted by ie_q8_f16n into K panels, fp16 WMMA with f32 accumulators.
 * ie_q8_f16n: xh[(b / 2) * nx * 64 + row * 64 + 32 (b & 1) + 2 a + {0, 1}] = x[row][32 b + a], x[row][32 b + a + 16]  (a < 16)
 * (one 64-wide K step of a Q8 row = 128 contiguous bytes; dword a of each 32-block = the pair (a, a + 16)).
 * ie_gemm_a3: workgroup 128 rows x 128 tokens, 8 waves: wave w = rows 32 (w & 3) .. + 31 x tokens 64 (w >> 2) .. + 63.
 * K step 64 (2 blocks): thread t stages weight row t / 2 block 2 s + (t & 1), and 64 bytes of the activation panel. */
#define G __attribute__((address_space(1)))
#define LDS __attribute__((address_space(3), loader_uninitialized))
#define LDSP __attribute__((address_space(3)))
#define KERNEL __attribute__((amdgpu_kernel, visibility("protected"))) void
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef signed char i8;
typedef _Float16 f16;
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
static inline u32 tid(void) { return __builtin_amdgcn_workitem_id_x(); }

#ifndef A3_S
#define A3_S 36u /* LDS row stride, dwords (32 + 4) */
#endif
#ifndef A4_SPLIT
#define A4_SPLIT 0
#endif
#ifndef A3_EARLY
#define A3_EARLY 0
#endif
#ifndef A3_PF
#define A3_PF 1u
#endif

static inline void lbar(void) {
#ifdef A3_NOBAR
  __asm__ volatile("" ::: "memory"); return;
#endif
  __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  __asm__ volatile("" ::: "memory");
}
static inline u32 iq4_map(u32 n4) {
  const u32 sel = n4 & 0x07070707u;
  const u32 lo = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel), hi = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel);
  const u32 m = ((n4 >> 3u) & 0x01010101u) * 255u;
  return (hi & m) | (lo & ~m);
}
static inline h2 ash2(u32 x) { return __builtin_bit_cast(h2, x); }
static inline u32 asu(h2 x) { return __builtin_bit_cast(u32, x); }

/* one thread per (row, block): 32 int8 + d -> 16 dwords of fp16 pairs */
KERNEL ie_q8_f16n(const G u8 *X, G u32 *xh, u32 nb, u32 nx, u32 xs) {
  const u32 i = __builtin_amdgcn_workgroup_id_x() * 256u + tid();
  if (i >= nb * nx) return;
  const u32 row = i / nb, b = i % nb; /* consecutive threads: consecutive blocks of a row (coalesced reads) */
  const G u8 *xr = X + (unsigned long)row * xs;
  const u32x4 lo = *(const G u32x4 *)(xr + 32u * b), hi = *(const G u32x4 *)(xr + 32u * b + 16u);
  const float d = ((const G float *)(xr + 32u * nb))[b];
  u32 o[16];
#pragma unroll
  for (u32 a = 0; a < 16u; a++) { /* natural order: dword a = (x[2 a], x[2 a + 1]) */
    const u32 wv = a < 8u ? (a < 4u ? (a < 2u ? lo.x : lo.y) : (a < 6u ? lo.z : lo.w)) : (a < 12u ? (a < 10u ? hi.x : hi.y) : (a < 14u ? hi.z : hi.w));
    const u32 sh = 16u * (a & 1u);
    const float x0 = (float)(i8)(wv >> sh) * d, x1 = (float)(i8)(wv >> (sh + 8u)) * d;
    o[a] = asu((h2){(f16)x0, (f16)x1});
  }
  G u32x4 *dst = (G u32x4 *)(xh + ((unsigned long)(b >> 1) * nx + row) * 32u + 16u * (b & 1u));
  dst[0] = (u32x4){o[0], o[1], o[2], o[3]};
  dst[1] = (u32x4){o[4], o[5], o[6], o[7]};
  dst[2] = (u32x4){o[8], o[9], o[10], o[11]};
  dst[3] = (u32x4){o[12], o[13], o[14], o[15]};
}

typedef struct { u32x4 w, x0, x1, x2, x3; u32 h, dd; u16 s; } a3r;
static inline __attribute__((always_inline)) void a3_fetch(a3r *r, u32 s, const G u8 *wq, const G u32 *hw, const G u16 *sw, const G u32 *dd,
                                                           const G u32x4 *xp, u32 xstep, const u32 kind) {
  const u32 b = 2u * s; /* this thread's block: b + c (c folded into the pointers) */
  r->w = *(const G u32x4 *)(wq + b * 16u);
  r->h = kind == 5u ? hw[b] : 0u;
  r->s = sw[b];
  r->dd = dd[b >> 3];
  const G u32x4 *x = xp + (unsigned long)s * xstep;
  r->x0 = x[0], r->x1 = x[1], r->x2 = x[2], r->x3 = x[3];
}
/* 16 dwords of fp16 weight pairs: dword a = (weight a, weight a + 16) of the block */
static inline __attribute__((always_inline)) void a4_scales(const a3r *r, const u32 kind, h2 *ds2o, h2 *dm2o) {
  const h2 dd2 = ash2(r->dd);
  float dsf, dmf;
  if (kind == 5u) dsf = (float)dd2[0] * (float)(r->s & 63u), dmf = (float)dd2[1] * (float)(r->s >> 8);
  else dsf = (float)dd2[0] * (float)((int)(r->s & 63u) - 32), dmf = 0.0f;
  const f16 ds = (f16)dsf, dm = (f16)(-dmf);
  *ds2o = (h2){ds, ds}, *dm2o = (h2){dm, dm};
}
/* word wi of the block: low nibbles = weights 4 wi .. + 3 (dwords 2 wi, + 1), high = 16 + 4 wi .. (dwords 8 + 2 wi, + 1) */
static inline __attribute__((always_inline)) void a4_word(const a3r *r, const u32 kind, u32 wi, h2 ds2, h2 dm2, u32 *ow) {
  const u32 k64 = 0x64646464u;
  const u32 wd = wi == 0u ? r->w.x : wi == 1u ? r->w.y : wi == 2u ? r->w.z : r->w.w;
  u32 L = wd & 0x0F0F0F0Fu, H = (wd >> 4) & 0x0F0F0F0Fu;
  if (kind == 5u) { /* bit 4 of byte e = bit (4 wi + e) of h (L), bit (16 + 4 wi + e) (H) */
    const u32 xl = (wi == 0u ? r->h << 4 : r->h >> (4u * wi - 4u)) & 0xF0u, xh = (r->h >> (16u + 4u * wi - 4u)) & 0xF0u;
    L |= (xl * 0x00204081u) & 0x10101010u;
    H |= (xh * 0x00204081u) & 0x10101010u;
#pragma unroll
    for (u32 e = 0; e < 2u; e++) {
      const u32 sel = e ? 0x04030402u : 0x04010400u;
      const h2 ql = ash2(__builtin_amdgcn_perm(k64, L, sel)) - (h2){(f16)1024.0f, (f16)1024.0f};
      const h2 qh = ash2(__builtin_amdgcn_perm(k64, H, sel)) - (h2){(f16)1024.0f, (f16)1024.0f};
      ow[2u * wi + e] = asu(__builtin_elementwise_fma(ql, ds2, dm2));
      ow[8u + 2u * wi + e] = asu(__builtin_elementwise_fma(qh, ds2, dm2));
    }
  } else { /* IQ4_XS: int8 table values, as unsigned (+128) */
    L = iq4_map(L) ^ 0x80808080u, H = iq4_map(H) ^ 0x80808080u;
#pragma unroll
    for (u32 e = 0; e < 2u; e++) {
      const u32 sel = e ? 0x04030402u : 0x04010400u;
      const h2 ql = ash2(__builtin_amdgcn_perm(k64, L, sel)) - (h2){(f16)1152.0f, (f16)1152.0f};
      const h2 qh = ash2(__builtin_amdgcn_perm(k64, H, sel)) - (h2){(f16)1152.0f, (f16)1152.0f};
      ow[2u * wi + e] = asu(ql * ds2);
      ow[8u + 2u * wi + e] = asu(qh * ds2);
    }
  }
}
static inline __attribute__((always_inline)) void a3_dequant(const a3r *r, const u32 kind, u32 *ow) {
  h2 ds2, dm2;
  a4_scales(r, kind, &ds2, &dm2);
#pragma unroll
  for (u32 wi = 0; wi < 4u; wi++) a4_word(r, kind, wi, ds2, dm2, ow);
}
static inline __attribute__((always_inline)) h16 a3_frag(const LDSP u32 *p) {
  const u32x4 x0 = *(const LDSP u32x4 *)p, x1 = *(const LDSP u32x4 *)(p + 4);
  return __builtin_bit_cast(h16, (u32x8)__builtin_shufflevector(x0, x1, 0, 1, 2, 3, 4, 5, 6, 7));
}

#ifndef A5_R
#define A5_R 64u /* rows per workgroup: A5_R / 32 row groups of waves */
#endif
#define A5_RG (A5_R / 32u)
#define A5_TG (8u / A5_RG)
#define A5_T (64u * A5_TG) /* tokens per workgroup */
#define A5_NX (A5_T / 32u) /* 16-byte activation chunks per thread per K step */
static LDS u32 a5_w[A5_R * A3_S] __attribute__((aligned(16)));
static LDS u32 a5_x[A5_T * A3_S] __attribute__((aligned(16)));
typedef struct { u32x4 w; u32 h, dd; u16 s; } a5w;
static inline __attribute__((always_inline)) void a5_fetchw(a5w *r, u32 s, const G u8 *wq, const G u32 *hw, const G u16 *sw, const G u32 *dd, const u32 kind) {
  const u32 b = 2u * s;
  r->w = *(const G u32x4 *)(wq + b * 16u);
  r->h = kind == 5u ? hw[b] : 0u;
  r->s = sw[b];
  r->dd = dd[b >> 3];
}
static inline __attribute__((always_inline)) void a5_dq(const a5w *w, const u32 kind, u32 *ow) {
  a3r r;
  r.w = w->w, r.h = w->h, r.dd = w->dd, r.s = w->s;
  a3_dequant(&r, kind, ow);
}
static inline __attribute__((always_inline)) void a5_math(f8 acc[2][4], u32 rg, u32 tg, u32 l) {
#pragma unroll
  for (u32 f = 0; f < 4u; f++) {
    const u32 off = 16u * (f >> 1) + 8u * (f & 1u);
    h16 af[2], bf[4];
#pragma unroll
    for (u32 i = 0; i < 2u; i++) af[i] = a3_frag(a5_w + (32u * rg + 16u * i + (l & 15u)) * A3_S + off);
#pragma unroll
    for (u32 j = 0; j < 4u; j++) bf[j] = a3_frag(a5_x + (64u * tg + 16u * j + (l & 15u)) * A3_S + off);
#pragma unroll
    for (u32 i = 0; i < 2u; i++)
#pragma unroll
      for (u32 j = 0; j < 4u; j++) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf[j], acc[i][j]);
  }
}
static inline __attribute__((always_inline)) void a5_body(const G u32 *qw, const G u16 *qs, const G u32 *xh, u32 nx, G u8 *Y, u32 rows, u32 nb,
                                                          const G u32 *list, const G u32 *offs, u32 np, u32 ys, u32 xdiv,
                                                          const u32 kind, const G u8 *res, u32 rs) {
  const u32 e = list ? __builtin_amdgcn_workgroup_id_y() : 0u;
  const u32 p0 = list ? offs[e] : __builtin_amdgcn_workgroup_id_y() * A5_T;
  const u32 p1 = list ? offs[e + 1u] : (p0 + A5_T < np ? p0 + A5_T : np);
  const u32 T = p1 > p0 ? p1 - p0 : 0u;
  const u32 rbase = __builtin_amdgcn_workgroup_id_x() * A5_R, t0 = tid(), w = __builtin_amdgcn_readfirstlane(t0 >> 5), l = t0 & 31u;
  const u32 h = l >> 4, rg = w % A5_RG, tg = w / A5_RG;
  const int dqw = w < A5_R * 2u / 32u; /* wave-uniform: this wave dequantizes weights */
  if (T == 0u || rbase >= rows) return;
#define A5_PID(tk_) (list ? list[p0 + (tk_)] : p0 + (tk_))
  for (u32 tbase = 0; tbase < T; tbase += A5_T) {
    const u32 c = t0 & 1u, sl = (t0 >> 1) % A5_R;
    const u32 sr = rbase + sl < rows ? rbase + sl : rows - 1u;
    const G u8 *wq = (const G u8 *)qw + ((unsigned long)sr * nb + c) * 16u;
    const G u32 *hw = qw + (unsigned long)rows * nb * 4u + (unsigned long)sr * nb + c;
    const G u16 *sw = qs + (unsigned long)sr * nb + c;
    const G u32 *dd = (const G u32 *)((const G f16 *)qs + (unsigned long)rows * nb) + (unsigned long)sr * (nb >> 3);
    /* activations: chunk i = t0 + 256 v: token i / 8, 16-byte chunk i % 8 of its 128-byte K step */
    const G u32x4 *xp[A5_NX];
#pragma unroll
    for (u32 v = 0; v < A5_NX; v++) {
      const u32 i = t0 + 256u * v, tk = tbase + (i >> 3), stk = tk < T ? tk : T - 1u;
      xp[v] = (const G u32x4 *)(xh + (unsigned long)(A5_PID(stk) / xdiv) * 32u) + (i & 7u);
    }
    const u32 xstep = nx * 8u; /* u32x4 per K step */
    f8 acc[2][4];
#pragma unroll
    for (u32 i = 0; i < 2u; i++)
#pragma unroll
      for (u32 j = 0; j < 4u; j++) acc[i][j] = (f8)(0.0f);
    const u32 ns = nb >> 1;
    a5w R[2];
    u32x4 rx[A5_NX];
    u32 ow[16];
    if (dqw) {
      a5_fetchw(&R[0], 0u, wq, hw, sw, dd, kind);
      if (ns > 1u) a5_fetchw(&R[1], 1u, wq, hw, sw, dd, kind);
    }
#pragma unroll
    for (u32 v = 0; v < A5_NX; v++) rx[v] = xp[v][0];
    if (dqw) a5_dq(&R[0], kind, ow);
#pragma unroll 1
    for (u32 s = 0; s < ns; s += 2u) {
#pragma unroll
      for (u32 q = 0; q < 2u; q++) {
        lbar(); /* the previous step's math is done with LDS */
        if (dqw) {
          LDSP u32 *wd = a5_w + sl * A3_S + 16u * c;
#pragma unroll
          for (u32 v = 0; v < 4u; v++) *(LDSP u32x4 *)(wd + 4u * v) = (u32x4){ow[4 * v], ow[4 * v + 1], ow[4 * v + 2], ow[4 * v + 3]};
          if (s + q + 2u < ns) a5_fetchw(&R[q], s + q + 2u, wq, hw, sw, dd, kind);
        }
#pragma unroll
        for (u32 v = 0; v < A5_NX; v++) {
          const u32 i = t0 + 256u * v;
          *(LDSP u32x4 *)(a5_x + (i >> 3) * A3_S + 4u * (i & 7u)) = rx[v];
        }
        if (s + q + 1u < ns) {
#pragma unroll
          for (u32 v = 0; v < A5_NX; v++) rx[v] = xp[v][(unsigned long)(s + q + 1u) * xstep];
        }
        lbar();
        if (dqw && s + q + 1u < ns) a5_dq(&R[q ^ 1u], kind, ow);
        a5_math(acc, rg, tg, l);
      }
    }
#pragma unroll
    for (u32 i = 0; i < 2u; i++)
#pragma unroll
      for (u32 j = 0; j < 4u; j++) {
        const u32 t = tbase + 64u * tg + 16u * j + (l & 15u);
        if (t >= T) continue;
        const u32 pid = A5_PID(t);
        G float *yr = (G float *)(Y + (unsigned long)pid * ys);
        const G float *rr = res ? (const G float *)(res + (unsigned long)pid * rs) : 0;
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const u32 r = rbase + 32u * rg + 16u * i + 2u * v + h;
          if (r < rows) yr[r] = rr ? rr[r] + acc[i][j][v] : acc[i][j][v];
        }
      }
    lbar();
  }
#undef A5_PID
}

KERNEL ie_gemm_a5(const G u32 *qw0, const G u16 *qs0, const G u32 *xh, G u8 *Y, u32 rows, u32 nb, const G u32 *list,
                  const G u32 *offs, u32 np, u32 qwn, u32 qsn, u32 nx, u32 ys, u32 xdiv, u32 kind, const G u8 *res, u32 rs) {
  const u32 e = list ? __builtin_amdgcn_workgroup_id_y() : 0u;
  const G u32 *qw = qw0 + (unsigned long)e * qwn;
  const G u16 *qs = qs0 + (unsigned long)e * qsn;
  if (kind == 5u) a5_body(qw, qs, xh, nx, Y, rows, nb, list, offs, np, ys, xdiv, 5u, res, rs);
  else a5_body(qw, qs, xh, nx, Y, rows, nb, list, offs, np, ys, xdiv, 6u, res, rs);
}
