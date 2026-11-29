/* ============================================================================
 * ie_vision_attn_hd72.inc -- qwen3vl (hd=72) bidirectional f16 WMMA FlashAttention.
 *
 * Included at the very bottom of kernels/ie_vision_kernels.c (after
 * ie_vision_wmma_r14.inc), reusing that file's vis_r14_h8/vis_r14_f8 fragment
 * vector types, vis_r14_lane_pin/vis_r14_xrow_f, and the same WMMA fragment
 * contract (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`, bridged to native
 * gfx11 or used natively on gfx1201). The R14 attention is hd=64; qwen3.8 is
 * hd=72, which is not a multiple of 16, so head dims are zero-padded to 80
 * (= 5 x 16 WMMA K-tiles). Padding columns contribute 0 to scores (Q/K pad = 0)
 * and 0 to the output (V pad = 0), so the result is bit-consistent with the
 * scalar hd=72 attention up to f16 rounding.
 *
 * RoPE is NOT applied here: qwen3vl runs ie_vis_rope2d_f16 on Q/K first. The
 * attention is fully bidirectional (all N keys) with a single 1/sqrt(hd) scale
 * folded into Q (x LOG2_E so softmax uses exp2).
 *
 * Geometry: BQ=128 (8 waves x 16 Q rows), BK=64, 20,480 B LDS (3 WGs/CU).
 * Grid: ((N + 127) / 128, nh, 1), Block: (256, 1, 1).
 * ========================================================================== */

#define VIS72_LDSP  __attribute__((address_space(3)))
#define VIS72_LOG2E 1.44269504088896340736f

typedef struct {
  f16 k[64u * 80u];  /* 10,240 B: K[64 keys, 80 dims] */
  f16 vt[80u * 64u]; /* 10,240 B: V^T[80 dims, 64 keys] */
} vis72_attn_lds_t;

static LDS vis72_attn_lds_t vis72_attn_lds __attribute__((aligned(16)));
_Static_assert(sizeof(vis72_attn_lds_t) == 20480u, "vis72_attn_lds_t must be 20,480 B (3 WGs/CU)");

/* Load a BK=64 key tile and its transposed V^T into LDS, padding dims 72..79 with 0.
 * k_base/v_base point at head h's slice of qkv (element offsets); row_stride = 3*D. */
static inline __attribute__((always_inline)) void vis72_attn_load_kv(
    const G f16 *k_base, const G f16 *v_base, unsigned long row_stride, u32 k0, u32 N, int check_bounds) {
  for (u32 idx = tid(); idx < 64u * 80u; idx += NT) {
    const u32 r = idx / 80u;
    const u32 c = idx - r * 80u;
    const int ok = (!check_bounds) || (k0 + r < N);
    f16 kk = (f16)0.0f, vv = (f16)0.0f;
    if (ok && c < 72u) {
      const G f16 *kp = k_base + (unsigned long)(k0 + r) * row_stride + c;
      const G f16 *vp = v_base + (unsigned long)(k0 + r) * row_stride + c;
      kk = *kp;
      vv = *vp;
    }
    vis72_attn_lds.k[r * 80u + c] = kk;
    vis72_attn_lds.vt[c * 64u + r] = vv;
  }
}

/* 16 keys (1 WMMA tile) of QK^T: 5 K-tiles of 16 head dims each (= 80 padded). */
static inline __attribute__((always_inline)) vis_r14_f8 vis72_attn_qk(
    const vis_r14_h8 qa[5], u32 kb16) {
  const u32 l = vis_r14_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 r = (kb16 << 4u) + rl;
  vis_r14_f8 sa = (vis_r14_f8)(0.0f);
#pragma unroll
  for (u32 t = 0u; t < 5u; t++) {
    const vis_r14_h8 kf = *(const VIS72_LDSP vis_r14_h8 *)(vis72_attn_lds.k + (u32)(r * 80u + (t << 4u) + (hl << 3u)));
    sa = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qa[t], sa);
  }
  __builtin_amdgcn_sched_barrier(0);
  return sa;
}

/* P V^T accumulation: 5 head tiles of 16, each V^T[head][key] fragment. */
static inline __attribute__((always_inline)) void vis72_attn_pv(
    vis_r14_h8 pb, vis_r14_f8 o[5], u32 kb16) {
  const u32 l = vis_r14_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 c8 = (kb16 << 1u) + hl;
#pragma unroll
  for (u32 t = 0u; t < 5u; t++) {
    const u32 head = (t << 4u) + rl;
    const vis_r14_h8 vf = *(const VIS72_LDSP vis_r14_h8 *)(vis72_attn_lds.vt + (u32)(head * 64u + (c8 << 3u)));
    o[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pb, o[t]);
  }
  __builtin_amdgcn_sched_barrier(0);
}

/* Process 16 keys (1 WMMA score tile) with online flash softmax, updating o/m/ls. */
static inline __attribute__((always_inline)) void vis72_attn_step16(
    const vis_r14_h8 qa[5], vis_r14_f8 o[5], float *m_io, float *ls_io,
    u32 kb16, u32 rem, int check_mask) {
  vis_r14_f8 s = vis72_attn_qk(qa, kb16);

  if (check_mask) {
    const u32 hl = vis_r14_lane_pin() >> 4u;
    const u32 kbase = (kb16 << 4u) + (hl << 3u);
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      if (kbase + v >= rem) s[v] = -__builtin_inff();
    }
  }

  float mx = s[0];
#pragma unroll
  for (u32 v = 1u; v < 8u; v++) mx = __builtin_fmaxf(mx, s[v]);
  mx = __builtin_fmaxf(mx, vis_r14_xrow_f(mx));

  float m = *m_io;
  float ls = *ls_io;
  const float mn = __builtin_fmaxf(m, mx);
  if (mn != -__builtin_inff()) {
    if (mn != m) {
      const float rsc = (m == -__builtin_inff()) ? 0.0f : __builtin_amdgcn_exp2f(m - mn);
      o[0] *= rsc;
      o[1] *= rsc;
      o[2] *= rsc;
      o[3] *= rsc;
      o[4] *= rsc;
      ls *= rsc;
      m = mn;
    }
    vis_r14_h8 p;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const float e = __builtin_amdgcn_exp2f(s[v] - mn);
      ls += e;
      p[v] = (f16)e;
    }
    vis72_attn_pv(p, o, kb16);
  }
  *m_io = m;
  *ls_io = ls;
}

KERNEL ie_vis_attn_wmma_hd72(const G f16 *qkv, G f16 *out, u32 N, u32 nh, float scale) {
  if (N == 0u || nh == 0u) return;

  const u32 q_wg = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_x() << 7u));
  const u32 h = (u32)__builtin_amdgcn_readfirstlane((int)wgid_y());
  if (q_wg >= N || h >= nh) return;

  const u32 hd = 72u;
  const u32 D = nh * hd;
  const unsigned long row_stride = (unsigned long)(3u * D);
  const G f16 *q_base = qkv + (unsigned long)(h * hd);
  const G f16 *k_base = q_base + (unsigned long)D;
  const G f16 *v_base = k_base + (unsigned long)D;

  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(tid() >> 5u));
  const u32 q_sub0 = q_wg + (w << 4u);

  /* Q fragments: 5 chunks of 16 head dims; chunk 4 (dims 64..79) has 8 real + 8 pad. */
  vis_r14_h8 qa[5];
  {
    const u32 l_init = vis_r14_lane_pin();
    const u32 rl_i = l_init & 15u, hl_i = l_init >> 4u;
    const u32 q_idx = (q_sub0 + rl_i < N) ? (q_sub0 + rl_i) : (N - 1u);
    const float qsc = scale * VIS72_LOG2E;
    const G f16 *qp = q_base + (unsigned long)q_idx * row_stride;
    qa[0] = *(const G vis_r14_h8 *)(qp + (0u << 4u) + (hl_i << 3u));
    qa[1] = *(const G vis_r14_h8 *)(qp + (1u << 4u) + (hl_i << 3u));
    qa[2] = *(const G vis_r14_h8 *)(qp + (2u << 4u) + (hl_i << 3u));
    qa[3] = *(const G vis_r14_h8 *)(qp + (3u << 4u) + (hl_i << 3u));
    qa[4] = (hl_i == 0u) ? *(const G vis_r14_h8 *)(qp + (4u << 4u)) : (vis_r14_h8)(0.0f);
#pragma unroll
    for (u32 ks = 0u; ks < 5u; ks++) {
      qa[ks] = (vis_r14_h8){
          (f16)((float)qa[ks][0] * qsc), (f16)((float)qa[ks][1] * qsc),
          (f16)((float)qa[ks][2] * qsc), (f16)((float)qa[ks][3] * qsc),
          (f16)((float)qa[ks][4] * qsc), (f16)((float)qa[ks][5] * qsc),
          (f16)((float)qa[ks][6] * qsc), (f16)((float)qa[ks][7] * qsc)};
    }
  }

  vis_r14_f8 o[5];
  o[0] = (vis_r14_f8)(0.0f);
  o[1] = (vis_r14_f8)(0.0f);
  o[2] = (vis_r14_f8)(0.0f);
  o[3] = (vis_r14_f8)(0.0f);
  o[4] = (vis_r14_f8)(0.0f);
  float m = -__builtin_inff();
  float ls = 0.0f;

  u32 k0 = 0u;
#pragma clang loop unroll(disable)
  for (; k0 + 64u <= N; k0 += 64u) {
    vis72_attn_load_kv(k_base, v_base, row_stride, k0, N, 0);
    lbarrier();
#pragma clang loop unroll(disable)
    for (u32 kb16 = 0u; kb16 < 4u; kb16++) {
      vis72_attn_step16(qa, o, &m, &ls, kb16, 64u, 0);
    }
    lbarrier();
  }

  if (k0 < N) {
    const u32 rem = N - k0;
    const u32 nkb = (rem + 15u) >> 4u;
    vis72_attn_load_kv(k_base, v_base, row_stride, k0, N, 1);
    lbarrier();
#pragma clang loop unroll(disable)
    for (u32 kb16 = 0u; kb16 < nkb; kb16++) {
      vis72_attn_step16(qa, o, &m, &ls, kb16, rem, 1);
    }
    lbarrier();
  }

  const u32 l_out = vis_r14_lane_pin();
  const u32 rl_o = l_out & 15u, hl_o = l_out >> 4u;
  const u32 q_out = q_sub0 + rl_o;
  if (q_out < N) {
    const float inv = 1.0f / (ls + vis_r14_xrow_f(ls));
    G f16 *op = out + (unsigned long)q_out * (unsigned long)D + (unsigned long)(h * hd) + (hl_o << 3u);
    /* Full tiles 0..3 (dims 0..63); tile 4 (dims 64..71) only when hl_o == 0. */
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) {
      const vis_r14_f8 ov = o[nt] * inv;
      *(G vis_r14_h8 *)(op + (nt << 4u)) = (vis_r14_h8){
          (f16)ov[0], (f16)ov[1], (f16)ov[2], (f16)ov[3],
          (f16)ov[4], (f16)ov[5], (f16)ov[6], (f16)ov[7]};
    }
    if (hl_o == 0u) {
      const vis_r14_f8 ov = o[4] * inv;
      *(G vis_r14_h8 *)(op + (4u << 4u)) = (vis_r14_h8){
          (f16)ov[0], (f16)ov[1], (f16)ov[2], (f16)ov[3],
          (f16)ov[4], (f16)ov[5], (f16)ov[6], (f16)ov[7]};
    }
  }
}