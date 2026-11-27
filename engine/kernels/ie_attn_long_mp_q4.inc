/* ie_attn_long_mp_q4.inc -- single-KV-pass multi-pair-group long attention for IE_KV_Q4 / IE_KV_Q5 (hd 256).
 *
 * Uses the same factored affine (q, d, m) single-plane WMMA math as ie_attn_long_q4.inc across npg = 2 .. 3 pair
 * groups (up to 48 (token, head) pairs per KV head) inside one workgroup while fitting in <= 32 KiB LDS
 * (32,448 B -> 4 WGs/WGP on gfx1100, 2 WGs/WGP on gfx1201) without scratch spills:
 *   1) Loads the 128-key K slice ONCE per split into 20 (Q4) or 24 (Q5) VGPRs, then streams Q in two 128-dim halves
 *      (blocks 0..3, then 4..7) for all active pair groups into mp_lds (26,112 B) along with per-block qsum in
 *      mp_lds + MP_OFF_SC (768 B), so each K block is unpacked, permuted, and readlane'd ONCE across pg = 0 .. npg - 1.
 *   2) Prefetches V tile 0 ahead of Phase 2's softmax, writes (M, L) to part, and stages P_pg (hi + lo fp16 planes,
 *      up to 3 x 8,704 = 26,112 B) into mp_lds.
 *   3) Streams V tiles kt = 0 .. 7 ONCE with 1-tile software-pipelined global prefetch (3-4 VGPRs), unpacks exact
 *      integers q in [0, 31] into a 2-pass 16x16 wave-private LDS transpose (4,096 B across 8 waves), and reuses
 *      (b0, b1, vd, vm, w_sc) across all active pair groups pg = 0 .. npg - 1 (4 WMMAs per pg per tile). Boundary
 *      tiles zero each token's masked V rows (q, d, m = 0) so outputs are bitwise identical to ie_attn_long (T = 1).
 *   4) Adds the per-pair scalar bias mb_pg once, writes partials from native WMMA rows, and runs the two-level merge.
 */
#if defined(IE_KV_Q4) && !defined(IE_MEGA) && !defined(IE_KV_F32) && !defined(IE_SALUKI_ATTN_MP)

#define MP_PG_HALVES (32u * AL_PS)                        /* 16 rows hi + 16 rows lo per pair group (8,704 B) */
#define MP_OFF_SC (3u * MP_PG_HALVES * 2u)                /* 26,112 B: Q half-slice or P staging for pg = 0, 1, 2 */
#define MP_BYTES (MP_OFF_SC + 8u * 16u * AL_SS * 2u)      /* + 4,096 B (8 waves x 16 x 16 halves V^T scratch) = 30,208 B */
_Static_assert(MP_BYTES >= 3u * MP_PG_HALVES * 2u, "mp_lds holds Q half-slices or P for 3 pair groups");
_Static_assert(MP_BYTES >= 8u * 1024u, "mp_lds holds the merge staging");
_Static_assert(MP_BYTES + 48u * 4u + sizeof(al_red) + sizeof(al_q4_vd) + sizeof(al_q4_vm) <= 32768u,
               "ie_attn_long_mp (Q4/Q5) fits <= 32 KiB LDS");

static LDS u8 mp_lds[MP_BYTES] __attribute__((aligned(16)));
static LDS u32 mp_last[48];

/* Load one 128-dim half of Q * (1/16) (c = 0: blocks 0..3 = dims 0..127; c = 1: blocks 4..7 = dims 128..255) for all
 * active pair groups pg = 0 .. npg - 1 into mp_lds, and store the 4 per-block Q sums into mp_lds + MP_OFF_SC using the
 * exact same binary-tree reduction order as al_body. */
static inline __attribute__((always_inline)) void mp_q4_load_q_half(const G float *q, u32 npg, u32 npair, u32 grp,
                                                                    u32 kh, u32 qst, u32 c) {
  const u32 r = tid() >> 4, col = tid() & 15u;
  const u32 d0 = 128u * c + 8u * col;
  LDSP float *mp_qsum = (LDSP float *)(mp_lds + MP_OFF_SC);
#pragma unroll
  for (u32 pg = 0; pg < 3u; pg++) {
    if (pg < npg) {
      const u32 i = 16u * pg + r;
      h8 hi = (h8)(0.0f), lo = (h8)(0.0f);
      float s8 = 0.0f;
      if (i < npair) {
        const u32 j = i / grp, h = kh * grp + i % grp;
        const G float *qp = (const G float *)((const G u8 *)q + (unsigned long)j * qst) + (unsigned long)h * 256ul + d0;
        const f32x4 x0 = ((const G f32x4 *)qp)[0], x1 = ((const G f32x4 *)qp)[1];
        s8 = al_q4_sum8(x0, x1);
#pragma unroll
        for (u32 e = 0; e < 4u; e++) {
          const float v0 = x0[e] * 0.0625f;
          const f16 hv0 = (f16)v0;
          hi[e] = hv0;
          lo[e] = (f16)(v0 - (float)hv0);
          const float v1 = x1[e] * 0.0625f;
          const f16 hv1 = (f16)v1;
          hi[4u + e] = hv1;
          lo[4u + e] = (f16)(v1 - (float)hv1);
        }
      }
      const float qs16 = s8 + shfl_xor_f(s8, 1u);
      const float qs32 = qs16 + shfl_xor_f(qs16, 2u);
      if ((col & 3u) == 0u) mp_qsum[(pg * 16u + r) * 4u + (col >> 2)] = qs32;
      LDSP f16 *qh = (LDSP f16 *)mp_lds + pg * MP_PG_HALVES, *ql = qh + 16u * AL_PS;
      *(LDSP h8 *)(qh + r * AL_PS + 8u * col) = hi;
      *(LDSP h8 *)(ql + r * AL_PS + 8u * col) = lo;
    }
  }
}

/* 2-pass 16x16 wave-private V^T transpose + power-of-2 wave-exponent normalization for one 16-key tile.
 * Leaves vd/vm in LDS (al_q4_vd/al_q4_vm) so al_q4_pv_accum loads them only before WMMA, keeping VGPRs <= 192. */
static inline __attribute__((always_inline)) void mp_q4_vprep(u32x2 vrk, u32 vdmk, u32 vhbk, LDSP f16 *sc, u32 w,
                                                              u32 hl, u32 rl, al_frag *b0_out, al_frag *b1_out,
                                                              float *w_sc_out) {
  const h8 vh0 = al_q4_to_h8(vrk[0], vhbk & 0xffu);
  const h8 vh1 = al_q4_to_h8(vrk[1], (vhbk >> 8) & 0xffu);
  const float vd_f = al_lo(vdmk), vm_f = al_hi(vdmk);
  const float vsm = wave_max_pos(hl == 0u ? __builtin_fabsf(vd_f) : 0.0f);
  const u32 vbits = F2I(vsm) & 0x7f800000u;
  const float inv_w = vbits ? I2F((264u << 23) - vbits) : 0.0f;
  *w_sc_out = vbits ? I2F(vbits - (10u << 23)) : 0.0f;
  if (hl == 0u) {
#pragma unroll
    for (u32 e = 0; e < 8u; e++) {
      sc[e * AL_SS + rl] = vh0[e];
      sc[(8u + e) * AL_SS + rl] = vh1[e];
    }
    al_q4_vd[w][rl] = vd_f * inv_w;
    al_q4_vm[w][rl] = vm_f;
  }
  __asm__ volatile(IE_WAIT_LDS ::: "memory");
  *b0_out = al_load_frag(sc + rl * AL_SS, 8u, hl);
  __asm__ volatile(IE_WAIT_LDS ::: "memory");
  if (hl == 1u) {
#pragma unroll
    for (u32 e = 0; e < 8u; e++) {
      sc[e * AL_SS + rl] = vh0[e];
      sc[(8u + e) * AL_SS + rl] = vh1[e];
    }
  }
  __asm__ volatile(IE_WAIT_LDS ::: "memory");
  *b1_out = al_load_frag(sc + rl * AL_SS, 8u, hl);
  __asm__ volatile(IE_WAIT_LDS ::: "memory");
}

KERNEL ie_attn_long_mp(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 pos,
                       u32 n_head, u32 n_kv, u32 T, u32 npg, G u32 *count, G u32 *gcount, u32 gmax, G u8 *oq,
                       const G float *gate, u32 gstride, u32 qst, u32 ost, u32 oqst, u32 gst, u32 pstride,
                       const G u8 *tr) {
  (void)tr; /* linear verify only (the host does not ask for a tree with Q4/Q5 KV) */
  const u32 grp = n_head / n_kv;
  const u32 wbeg = __builtin_amdgcn_readfirstlane(npg >> 5);
  npg = __builtin_amdgcn_readfirstlane(npg & 31u);
  if (npg == 0u || npg > 3u) return;
  const u32 wskip = __builtin_amdgcn_readfirstlane(wbeg >= 256u ? wbeg / AL_CH - 1u : 0u);
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() % n_kv);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() / n_kv);
  const u32 psg = __builtin_amdgcn_readfirstlane(sg ? sg + wskip : 0u);
  const u32 w = tid() >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 npair = __builtin_amdgcn_readfirstlane(grp * T);
  const u32 kend = __builtin_amdgcn_readfirstlane(pos + T);
  const u32 c0 = __builtin_amdgcn_readfirstlane(psg * AL_CH);
  if (c0 >= kend) return; /* workgroup-uniform */
  const int vz_tail = __builtin_amdgcn_readfirstlane(AL_VZQ && c0 + AL_CH > pos + 1u);
  const v8f zero = (v8f)(0.0f);
  const unsigned long pst = pstride;

  /* Phase 1: load 16 keys per wave ONCE, then stream Q in two 128-dim halves (blocks 0..3 and 4..7) for all active
   * pair groups so each K block is unpacked, permuted, and readlane'd ONCE across pg = 0 .. npg - 1. */
  const u32 kb = c0 + 16u * w;
  const int kon = kb < kend;
  v8f s_pg[3] = {zero, zero, zero};
  {
    u32x2 kq[8];
    u32x4 kdm = (u32x4)(0u);
    u32 khb[4] = {0u, 0u, 0u, 0u};
    if (kon) {
      const unsigned long row = kb + rl < kend ? kb + rl : kend - 1u;
      al_q4_kload(kc, row, n_kv, kh, hl, kq, &kdm, khb);
    }
    const LDSP float *mp_qsum = (const LDSP float *)(mp_lds + MP_OFF_SC);
#pragma unroll
    for (u32 c = 0; c < 2u; c++) {
      mp_q4_load_q_half(q, npg, npair, grp, kh, qst, c);
      lbarrier();
      if (kon && !(AL_DBG & 4)) {
        const int bl = c ? 16 : 0;
#pragma unroll
        for (u32 blk_lo = 0; blk_lo < 4u; blk_lo++) {
#if AL_NAT
          __builtin_amdgcn_sched_barrier(0);
#endif
          const u32 blk = 4u * c + blk_lo;
#ifdef IE_KV_Q5
          const u32 h16 = khb[blk >> 1] >> (16u * (blk & 1u));
#else
          const u32 h16 = 0u;
#endif
          const al_frag kb0 = al_reg_frag(al_q4_to_h8(kq[blk][0], h16 & 0xffu), hl);
          const al_frag kb1 = al_reg_frag(al_q4_to_h8(kq[blk][1], (h16 >> 8) & 0xffu), hl);
          const u32 dm_w = kdm[blk_lo];
          const float my_kd = al_lo(dm_w), my_km = al_hi(dm_w);
          float kd_v[8], km_v[8];
#pragma unroll
          for (u32 v = 0; v < 8u; v++) {
            const float d0 = I2F(__builtin_amdgcn_readlane(F2I(my_kd), bl + (int)al_acc_row(v, 0u)));
            const float d1 = I2F(__builtin_amdgcn_readlane(F2I(my_kd), bl + (int)al_acc_row(v, 1u)));
            const float m0 = I2F(__builtin_amdgcn_readlane(F2I(my_km), bl + (int)al_acc_row(v, 0u)));
            const float m1 = I2F(__builtin_amdgcn_readlane(F2I(my_km), bl + (int)al_acc_row(v, 1u)));
            kd_v[v] = hl ? d1 : d0;
            km_v[v] = hl ? m1 : m0;
          }
#pragma unroll
          for (u32 pg = 0; pg < 3u; pg++) {
            if (pg < npg) {
#if AL_NAT
              __builtin_amdgcn_sched_barrier(0);
#endif
              const LDSP f16 *qh = (const LDSP f16 *)mp_lds + pg * MP_PG_HALVES, *ql = qh + 16u * AL_PS;
              const u32 qoff = rl * AL_PS + 32u * blk_lo;
              const al_frag qh0 = al_load_frag(qh + qoff, 16u, hl);
              const al_frag ql0 = al_load_frag(ql + qoff, 16u, hl);
              const al_frag qh1 = al_load_frag(qh + qoff + 8u, 16u, hl);
              const al_frag ql1 = al_load_frag(ql + qoff + 8u, 16u, hl);
              v8f t = al_wmma(kb0, qh0, zero);
              t = al_wmma(kb0, ql0, t);
              t = al_wmma(kb1, qh1, t);
              t = al_wmma(kb1, ql1, t);
              const float qs = mp_qsum[(pg * 16u + rl) * 4u + blk_lo];
#pragma unroll
              for (u32 v = 0; v < 8u; v++)
                s_pg[pg][v] = __builtin_fmaf(t[v], kd_v[v], __builtin_fmaf(km_v[v], qs, s_pg[pg][v]));
            }
          }
        }
      }
      __asm__ volatile(IE_WAIT_LDS ::: "memory");
      if (c == 0u) lbarrier();
    }
#if AL_NAT
    if (kon && !(AL_DBG & 4)) {
#pragma unroll
      for (u32 pg = 0; pg < 3u; pg++)
        if (pg < npg) s_pg[pg] = al_from_n(s_pg[pg]);
    }
#endif
  }

  /* Phase 2: issue V tile-0 global prefetch ahead of softmax, write (M, L) directly to part, and stage P_pg into mp_lds. */
  u32x2 vr_cur = (u32x2)(0u);
  u32 vdm_cur = 0u;
#ifdef IE_KV_Q5
  u32 vhb_cur = 0u;
#endif
  if (c0 < kend && !(AL_DBG & 2)) {
    const unsigned long row0 = c0 + rl < kend ? c0 + rl : kend - 1u;
    const G u8 *rec0 = (const G u8 *)vc + (row0 * n_kv + kh) * (unsigned long)KVR(256u);
    vr_cur = *(const G u32x2 *)(rec0 + 16ul * w + 8ul * hl);
    vdm_cur = *(const G u32 *)(rec0 + 128ul + 4ul * w);
#ifdef IE_KV_Q5
    vhb_cur = *(const G u32 *)(rec0 + KVQ_HBO(256ul) + 4ul * w) >> (16u * hl);
#endif
  }

#pragma unroll
  for (u32 pg = 0; pg < 3u; pg++) {
    if (pg < npg) {
      const u32 ci = 16u * pg + rl;
      const u32 cj = ci < npair ? ci / grp : 0u;
      const u32 cpj = pos + cj;
      const u32 cmax = (wbeg && !sg) ? 63u : cpj;
      float sv[8], mx = -__builtin_inff();
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        sv[v] = kb + 8u * hl + v <= cmax ? s_pg[pg][v] : -__builtin_inff();
        mx = __builtin_fmaxf(mx, sv[v]);
      }
      mx = __builtin_fmaxf(mx, I2F(xrow_i(F2I(mx))));
      if (hl == 0u) al_red[0][16u * w + rl] = mx;
      lbarrier();
      float M = al_red[0][rl];
#pragma unroll
      for (u32 x = 1; x < 8u; x++) M = __builtin_fmaxf(M, al_red[0][16u * x + rl]);
      h8 ph8, pl8;
      float ls = 0.0f;
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const float p = kb + 8u * hl + v <= cmax ? __builtin_expf(sv[v] - M) : 0.0f;
        ls += p;
        const f16 hv = (f16)p;
        ph8[v] = hv;
        pl8[v] = (f16)(p - (float)hv);
      }
      ls += I2F(xrow_i(F2I(ls)));
      if (hl == 0u) al_red[1][16u * w + rl] = ls;
      LDSP f16 *pp = (LDSP f16 *)mp_lds + pg * MP_PG_HALVES;
      *(LDSP h8 *)(pp + rl * AL_PS + 16u * w + 8u * hl) = ph8;
      *(LDSP h8 *)(pp + 16u * AL_PS + rl * AL_PS + 16u * w + 8u * hl) = pl8;
      lbarrier();
      float L = al_red[1][rl];
#pragma unroll
      for (u32 x = 1; x < 8u; x++) L += al_red[1][16u * x + rl];
      if (!(AL_DBG & 1) && w == 0u && hl == 0u && ci < npair && c0 <= cpj) {
        const u32 h = kh * grp + ci % grp, ns = al_ns(cpj) - wskip;
        G float *pp_ml = part + (unsigned long)cj * pst + ((unsigned long)h * (ns + al_ng(ns)) + sg) * AL_PSZ;
        pp_ml[0] = M;
        pp_ml[1] = L;
      }
    }
  }

  /* Phase 3: single-pass software-pipelined O = P V across kt = 0 .. 7, reusing transposed V across pg = 0 .. npg - 1. */
  v8f acc[3][2] = {{zero, zero}, {zero, zero}, {zero, zero}};
  float mb_pg[3] = {0.0f, 0.0f, 0.0f};
  {
    LDSP f16 *sc = (LDSP f16 *)(mp_lds + MP_OFF_SC) + w * (16u * AL_SS);
    if (!vz_tail) {
#pragma nounroll
      for (u32 kt = 0; kt < 8u; kt++) {
        if (c0 + 16u * kt >= kend || (AL_DBG & 2)) break;
        u32x2 vr_nxt = (u32x2)(0u);
        u32 vdm_nxt = 0u;
#ifdef IE_KV_Q5
        u32 vhb_nxt = 0u;
#endif
        if (kt + 1u < 8u && c0 + 16u * (kt + 1u) < kend) {
          const unsigned long nrow = c0 + 16u * (kt + 1u) + rl < kend ? c0 + 16u * (kt + 1u) + rl : kend - 1u;
          const G u8 *nrec = (const G u8 *)vc + (nrow * n_kv + kh) * (unsigned long)KVR(256u);
          vr_nxt = *(const G u32x2 *)(nrec + 16ul * w + 8ul * hl);
          vdm_nxt = *(const G u32 *)(nrec + 128ul + 4ul * w);
#ifdef IE_KV_Q5
          vhb_nxt = *(const G u32 *)(nrec + KVQ_HBO(256ul) + 4ul * w) >> (16u * hl);
#endif
        }
        al_frag b0, b1;
        float w_sc;
#ifdef IE_KV_Q5
        mp_q4_vprep(vr_cur, vdm_cur, vhb_cur, sc, w, hl, rl, &b0, &b1, &w_sc);
#else
        mp_q4_vprep(vr_cur, vdm_cur, 0u, sc, w, hl, rl, &b0, &b1, &w_sc);
#endif
#pragma unroll
        for (u32 pg = 0; pg < 3u; pg++) {
          if (pg < npg) {
#if AL_NAT
            __builtin_amdgcn_sched_barrier(0);
#endif
            al_q4_pv_accum(b0, b1, w_sc, (const LDSP f16 *)mp_lds + pg * MP_PG_HALVES, kt, w, hl, rl, 0xffu, 1,
                           &acc[pg][0], &acc[pg][1], &mb_pg[pg]);
          }
        }
        __asm__ volatile(IE_WAIT_LDS ::: "memory");
        vr_cur = vr_nxt;
        vdm_cur = vdm_nxt;
#ifdef IE_KV_Q5
        vhb_cur = vhb_nxt;
#endif
      }
    } else {
#pragma nounroll
      for (u32 kt = 0; kt < 8u; kt++) {
        if (c0 + 16u * kt >= kend || (AL_DBG & 2)) break;
        if (c0 + 16u * kt + 15u > pos) {
          const u32 key = c0 + 16u * kt + rl;
#pragma nounroll
          for (u32 jj = 0; jj < T; jj++) {
            if (c0 > pos + jj) continue;
            const int vz = key > pos + jj; /* a key token jj does not see: q, d, m = 0 (AL_VZQ) */
            const u32x2 vrj = vz ? (u32x2)(0u) : vr_cur;
            const u32 vdmj = vz ? 0u : vdm_cur;
#ifdef IE_KV_Q5
            const u32 vhbj = vz ? 0u : vhb_cur;
#else
            const u32 vhbj = 0u;
#endif
            al_frag b0, b1;
            float w_sc;
            mp_q4_vprep(vrj, vdmj, vhbj, sc, w, hl, rl, &b0, &b1, &w_sc);
#pragma unroll
            for (u32 pg = 0; pg < 3u; pg++) {
              if (pg < npg && 16u * pg / grp <= jj && jj <= (16u * pg + 15u) / grp) {
#if AL_NAT
                __builtin_amdgcn_sched_barrier(0);
#endif
                u32 vmask = 0u;
#pragma unroll
                for (u32 v = 0; v < 8u; v++)
                  if ((16u * pg + al_acc_row(v, hl)) / grp == jj) vmask |= 1u << v;
                al_q4_pv_accum(b0, b1, w_sc, (const LDSP f16 *)mp_lds + pg * MP_PG_HALVES, kt, w, hl, rl, vmask,
                               (16u * pg + rl) / grp == jj, &acc[pg][0], &acc[pg][1], &mb_pg[pg]);
#if AL_NAT
                __builtin_amdgcn_sched_barrier(0);
#endif
              }
            }
            __asm__ volatile(IE_WAIT_LDS ::: "memory");
          }
        } else {
          al_frag b0, b1;
          float w_sc;
#ifdef IE_KV_Q5
          mp_q4_vprep(vr_cur, vdm_cur, vhb_cur, sc, w, hl, rl, &b0, &b1, &w_sc);
#else
          mp_q4_vprep(vr_cur, vdm_cur, 0u, sc, w, hl, rl, &b0, &b1, &w_sc);
#endif
#pragma unroll
          for (u32 pg = 0; pg < 3u; pg++) {
            if (pg < npg) {
#if AL_NAT
              __builtin_amdgcn_sched_barrier(0);
#endif
              al_q4_pv_accum(b0, b1, w_sc, (const LDSP f16 *)mp_lds + pg * MP_PG_HALVES, kt, w, hl, rl, 0xffu, 1,
                             &acc[pg][0], &acc[pg][1], &mb_pg[pg]);
            }
          }
          __asm__ volatile(IE_WAIT_LDS ::: "memory");
        }
        if (kt + 1u < 8u && c0 + 16u * (kt + 1u) < kend) {
          const unsigned long nrow = c0 + 16u * (kt + 1u) + rl < kend ? c0 + 16u * (kt + 1u) + rl : kend - 1u;
          const G u8 *nrec = (const G u8 *)vc + (nrow * n_kv + kh) * (unsigned long)KVR(256u);
          vr_cur = *(const G u32x2 *)(nrec + 16ul * w + 8ul * hl);
          vdm_cur = *(const G u32 *)(nrec + 128ul + 4ul * w);
#ifdef IE_KV_Q5
          vhb_cur = *(const G u32 *)(nrec + KVQ_HBO(256ul) + 4ul * w) >> (16u * hl);
#endif
        }
      }
    }
    __asm__ volatile(IE_WAIT_LDS ::: "memory");
  }

  /* Phase 4: add scalar bias mb_pg once, write split partials for all active pair groups, and run two-level merge. */
#pragma unroll
  for (u32 pg = 0; pg < 3u; pg++) {
    if (pg < npg) {
      const float mb_tot = mb_pg[pg] + I2F(xrow_i(F2I(mb_pg[pg])));
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 pi = 16u * pg + al_acc_row(v, hl);
        if (pi < npair) {
          const u32 j = pi / grp, h = kh * grp + pi % grp;
          if (c0 <= pos + j) {
            const float mb0 = I2F(__builtin_amdgcn_readlane(F2I(mb_tot), (int)al_acc_row(v, 0u)));
            const float mb1 = I2F(__builtin_amdgcn_readlane(F2I(mb_tot), (int)al_acc_row(v, 1u)));
            const float mb_v = hl ? mb1 : mb0;
            const u32 ns = al_ns(pos + j) - wskip;
            G float *pp = part + (unsigned long)j * pst + ((unsigned long)h * (ns + al_ng(ns)) + sg) * AL_PSZ + 4u;
            pp[32u * w + rl] = acc[pg][0][v] + mb_v;
            pp[32u * w + 16u + rl] = acc[pg][1][v] + mb_v;
          }
        }
      }
    }
  }
  if (AL_DBG & 1) return;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (w < npg && hl == 0u) {
    const u32 ci = 16u * w + rl;
    u32 last = 0u;
    if (ci < npair) {
      const u32 cj = ci / grp, cpj = pos + cj;
      if (c0 <= cpj) {
        const u32 ns = al_ns(cpj) - wskip, g = sg / AL_G, in_g = ns - g * AL_G < AL_G ? ns - g * AL_G : AL_G;
        const unsigned long gi = ((unsigned long)cj * n_head + kh * grp + ci % grp) * gmax + g;
        last = __scoped_atomic_fetch_add(&gcount[gi], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u == in_g;
      }
    }
    mp_last[ci] = last;
  }
  barrier();
  for (u32 pi = w; pi < 16u * npg; pi += 8u) {
    if (!mp_last[pi]) continue;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const u32 j = pi / grp, h = kh * grp + pi % grp, ns = al_ns(pos + j) - wskip, ng = al_ng(ns), g = sg / AL_G;
    const u32 in_g = ns - g * AL_G < AL_G ? ns - g * AL_G : AL_G;
    G float *pb = part + (unsigned long)j * pst + (unsigned long)h * (ns + ng) * AL_PSZ;
    G float *ox = out ? (G float *)((G u8 *)out + (unsigned long)j * ost) + (unsigned long)h * 256ul : (G float *)0;
    G u8 *oqx = oq ? oq + (unsigned long)j * oqst : oq;
    const G float *gxh = gate ? (const G float *)((const G u8 *)gate + (unsigned long)j * gst) + (unsigned long)h * gstride : gate;
    float M2, L2;
    f32x4 a0, a1;
    al_msum(pb + (unsigned long)g * AL_G * AL_PSZ, in_g, &M2, &L2, &a0, &a1);
    if (l == 0u) gcount[((unsigned long)j * n_head + h) * gmax + g] = 0u;
    if (ng == 1u) {
      al_final(a0, a1, L2, ox, oqx, gxh, h * 8u, n_head * 8u, (LDSP float *)mp_lds + w * 256u);
      continue;
    }
    G float *gp = pb + (unsigned long)(ns + g) * AL_PSZ;
    if (l == 0u) gp[0] = M2, gp[1] = L2;
    *(G f32x4 *)(gp + 4u + 4u * l) = a0;
    *(G f32x4 *)(gp + 132u + 4u * l) = a1;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    u32 done = 0u;
    if (l == 0u) done = __scoped_atomic_fetch_add(&count[j * n_head + h], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u == ng;
    if (!__builtin_amdgcn_readfirstlane(done)) continue;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    al_msum(pb + (unsigned long)ns * AL_PSZ, ng, &M2, &L2, &a0, &a1);
    if (l == 0u) count[j * n_head + h] = 0u;
    al_final(a0, a1, L2, ox, oqx, gxh, h * 8u, n_head * 8u, (LDSP float *)mp_lds + w * 256u);
  }
}

#endif /* IE_KV_Q4 && !IE_MEGA && !IE_KV_F32 && !IE_SALUKI_ATTN_MP */
