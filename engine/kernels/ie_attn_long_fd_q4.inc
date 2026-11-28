/* ie_attn_long_fd_q4.inc -- Flash-Decoding persistent-split multi-pair-group verify attention for IE_KV_Q4 / IE_KV_Q5 (hd 256).
 *
 * v3 pre-swizzled native-WMMA direct-FP16 pipelined persistent split-K kernel (hd = 256, 8 waves, up to 3 pg / WG):
 *   1) Pre-swizzles fd_q, fd_p, and fd_vsc into native gfx11 ie11_h16 layout (AL_NAT) so every fragment load is two
 *      contiguous ds_load_b128 directly into WMMA operand registers (zero v_dual_mov_b32 shuffles, minimal I$ footprint).
 *   2) Software-pipelines global KV loads across 128-key chunks (K prologue, all 8 V tiles before S, next K right after S).
 *   3) Direct FP16 dequantization (q * d + m via v_pk_fma_f16) + direct FP32 WMMA accumulation into s_pg and acc.
 *   4) Race-free 2-barrier online softmax in base-2 log space (branchless hardware v_exp_f32 / exp2f), wave-uniform
 *      alpha==1 skip, and bitwise-exact zero-weight chunk skip (M_cur < M_old - 33.0f -> all p < 2^-33 -> +0.0h).
 *   5) Preserves AL_VZQ masked V zeroing + fused al_wmma(..., acc) on the single tail chunk for 100% bitwise T=1 parity.
 */
#if defined(IE_KV_Q4) && !defined(IE_MEGA) && !defined(IE_KV_F32) && !defined(IE_SALUKI_ATTN_MP)

#define FD_QS 264u  /* padded 256 + 8 halves: optimal 2-way LDS load pattern */
#define FD_PS 136u  /* padded 128 + 8 halves: optimal 2-way LDS load pattern */
#define FD_VSS 24u  /* padded 16 + 8 halves: optimal 2-way LDS load pattern on V^T */

typedef f16 fd_h4 __attribute__((ext_vector_type(4)));

static LDS f16 fd_q[3u * 16u * FD_QS] __attribute__((aligned(16)));       /* 25,344 B: persistent Q (pre-swizzled) */
static LDS f16 fd_p[3u * 16u * FD_PS] __attribute__((aligned(16)));       /* 13,056 B: single-plane P (pre-swizzled) */
static LDS f16 fd_vsc[8u * 32u * FD_VSS] __attribute__((aligned(16)));    /* 12,288 B: wave-private 32x16 V^T scratch */
static LDS float fd_red_m[3u * 128u] __attribute__((aligned(16)));        /*  1,536 B: softmax max reduction */
static LDS float fd_red_l[3u * 128u] __attribute__((aligned(16)));        /*  1,536 B: softmax sum reduction */
static LDS float fd_m[3u][16u] __attribute__((aligned(16)));              /*    192 B: running max (log2) */
static LDS float fd_l[3u][16u] __attribute__((aligned(16)));              /*    192 B: running sum */
static LDS u32 fd_last[48u] __attribute__((aligned(16)));                 /*    192 B: single-level merge flags */

_Static_assert(sizeof(fd_q) >= 8u * 1024u, "fd_q holds al_final staging");
_Static_assert(sizeof(fd_q) + sizeof(fd_p) + sizeof(fd_vsc) + sizeof(fd_red_m) + sizeof(fd_red_l) +
               sizeof(fd_m) + sizeof(fd_l) + sizeof(fd_last) <= 65536u,
               "ie_attn_long_fd (Q4/Q5) fits <= 64 KiB LDS (2 WGs/WGP on gfx1100)");

/* Unpack 8 unsigned 4-bit (Q4) or 5-bit (Q5) integers and dequantize directly to FP16 (q * d + m via v_pk_fma_f16). */
static inline __attribute__((always_inline)) h8 fd_q4_deq_h8(u32 kw, u32 kh5, al_h2 dd, al_h2 mm) {
  u32 ev = kw & 0x0f0f0f0fu;
  u32 od = (kw >> 4) & 0x0f0f0f0fu;
#ifdef IE_KV_Q5
  ev |= ((kh5 & 0x55u) * 0x00410410u) & 0x10101010u;
  od |= (((kh5 >> 1) & 0x55u) * 0x00410410u) & 0x10101010u;
#else
  (void)kh5;
#endif
  const u32 mg = 0x64646464u;
  const al_h2 bias = {(f16)1024.0f, (f16)1024.0f};
  const al_h2 e02 = (__builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, ev, 0x04010400u)) - bias) * dd + mm;
  const al_h2 e46 = (__builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, ev, 0x04030402u)) - bias) * dd + mm;
  const al_h2 o13 = (__builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, od, 0x04010400u)) - bias) * dd + mm;
  const al_h2 o57 = (__builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, od, 0x04030402u)) - bias) * dd + mm;
  return (h8){e02[0], o13[0], e02[1], o13[1], e46[0], o57[0], e46[1], o57[1]};
}

/* Load full 256-dim single-plane FP16 Q * (log2(e)/16) ONCE per workgroup into pre-swizzled fd_q. */
static inline __attribute__((always_inline)) void fd_q4_load_q(const G float *q, u32 pg0, u32 npg_loc, u32 npair,
                                                               u32 grp, u32 kh, u32 qst) {
  const u32 r = tid() >> 4, col = tid() & 15u, d0 = 16u * col;
  const float qscale = 0.0625f * 1.4426950408889634f;
#pragma unroll
  for (u32 pg = 0; pg < 3u; pg++) {
    if (pg < npg_loc) {
      const u32 i = 16u * (pg0 + pg) + r;
      h8 h0 = (h8)(0.0f), h1 = (h8)(0.0f);
      if (i < npair) {
        const u32 j = i / grp, h = kh * grp + i % grp;
        const G float *qp = (const G float *)((const G u8 *)q + (unsigned long)j * qst) + (unsigned long)h * 256ul + d0;
        const f32x4 x0 = ((const G f32x4 *)qp)[0], x1 = ((const G f32x4 *)qp)[1];
        const f32x4 x2 = ((const G f32x4 *)qp)[2], x3 = ((const G f32x4 *)qp)[3];
#pragma unroll
        for (u32 e = 0; e < 4u; e++) {
          h0[e] = (f16)(x0[e] * qscale);
          h0[4u + e] = (f16)(x1[e] * qscale);
          h1[e] = (f16)(x2[e] * qscale);
          h1[4u + e] = (f16)(x3[e] * qscale);
        }
      }
#if AL_NAT
      /* Store each 32-dim block pre-swizzled into [q0: 0..3,16..19,4..7,20..23][q1: 8..11,24..27,12..15,28..31]. */
      LDSP f16 *qp_blk = fd_q + pg * (16u * FD_QS) + r * FD_QS + 32u * (col >> 1) + 4u * (col & 1u);
      *(LDSP fd_h4 *)(qp_blk + 0u) = (fd_h4){h0[0], h0[1], h0[2], h0[3]};
      *(LDSP fd_h4 *)(qp_blk + 8u) = (fd_h4){h0[4], h0[5], h0[6], h0[7]};
      *(LDSP fd_h4 *)(qp_blk + 16u) = (fd_h4){h1[0], h1[1], h1[2], h1[3]};
      *(LDSP fd_h4 *)(qp_blk + 24u) = (fd_h4){h1[4], h1[5], h1[6], h1[7]};
#else
      LDSP f16 *qp_lds = fd_q + pg * (16u * FD_QS) + r * FD_QS + d0;
      *(LDSP h8 *)(qp_lds) = h0;
      *(LDSP h8 *)(qp_lds + 8u) = h1;
#endif
    }
  }
}

/* Direct FP16 dequant + pre-swizzled 1-pass 32x16 wave-private V^T transpose (zero al_n16 shuffle on read). */
static inline __attribute__((always_inline)) void fd_q4_vprep(u32x2 vrk, u32 vdmk, u32 vhbk, LDSP f16 *sc, u32 hl,
                                                              u32 rl, u32 col_n16, al_frag *b0_out, al_frag *b1_out) {
  const f16 dh = __builtin_bit_cast(f16, (u16)(vdmk & 0xffffu));
  const f16 mh = __builtin_bit_cast(f16, (u16)(vdmk >> 16));
  const al_h2 dd = {dh, dh}, mm = {mh, mh};
  const h8 vh0 = fd_q4_deq_h8(vrk[0], vhbk & 0xffu, dd, mm);
  const h8 vh1 = fd_q4_deq_h8(vrk[1], (vhbk >> 8) & 0xffu, dd, mm);
#pragma unroll
  for (u32 e = 0; e < 8u; e++) {
    sc[(16u * hl + e) * FD_VSS + col_n16] = vh0[e];
    sc[(16u * hl + 8u + e) * FD_VSS + col_n16] = vh1[e];
  }
  __asm__ volatile(IE_WAIT_LDS ::: "memory");
#if AL_NAT
  *b0_out = *(const LDSP al_frag *)(sc + rl * FD_VSS);
  *b1_out = *(const LDSP al_frag *)(sc + (16u + rl) * FD_VSS);
#else
  *b0_out = al_load_frag(sc + rl * FD_VSS, 8u, hl);
  *b1_out = al_load_frag(sc + (16u + rl) * FD_VSS, 8u, hl);
#endif
}

static inline __attribute__((always_inline)) al_frag fd_load_pre(const LDSP f16 *base, u32 stride, u32 hl) {
#if AL_NAT
  (void)stride, (void)hl;
  return *(const LDSP al_frag *)base;
#else
  return al_load_frag(base, stride, hl);
#endif
}

KERNEL ie_attn_long_fd(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 pos,
                       u32 n_head, u32 n_kv, u32 T, u32 npg, u32 sch, G u32 *count, G u8 *oq,
                       const G float *gate, u32 gstride, u32 qst, u32 ost, u32 oqst, u32 gst, u32 pstride,
                       const G u8 *tr) {
  (void)tr; /* linear verify only for Q4/Q5 */
  const u32 grp = n_head / n_kv;
  const u32 npair = __builtin_amdgcn_readfirstlane(grp * T);
  const u32 kend = __builtin_amdgcn_readfirstlane(pos + T);
  const u32 smx = __builtin_amdgcn_readfirstlane((kend - 1u) / sch + 1u);
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() % n_kv);
  const u32 tmp = __builtin_amdgcn_readfirstlane(wgid() / n_kv);
  const u32 sg = __builtin_amdgcn_readfirstlane(tmp % smx);
  const u32 pg0 = __builtin_amdgcn_readfirstlane(3u * (tmp / smx));
  const u32 npg_loc = __builtin_amdgcn_readfirstlane(npg > pg0 ? (npg - pg0 < 3u ? npg - pg0 : 3u) : 0u);
  const u32 c_beg = __builtin_amdgcn_readfirstlane(sg * sch);
  if (c_beg >= kend || npg_loc == 0u) return;
  const u32 c_end = __builtin_amdgcn_readfirstlane(c_beg + sch < kend ? c_beg + sch : kend);
  const u32 w = tid() >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 col_n16 = AL_NAT ? ((rl & 3u) | ((rl & 8u) >> 1) | ((rl & 4u) << 1)) : rl;
  const v8f zero = (v8f)(0.0f);
  const unsigned long pst = pstride;

  /* Prologue: issue first chunk's K load BEFORE loading Q so K hides behind Q load + barrier. */
  u32x2 kq[8];
  u32x4 kdm = (u32x4)(0u);
  u32 khb[4] = {0u, 0u, 0u, 0u};
  if (c_beg + 16u * w < c_end) {
    const unsigned long row0 = c_beg + 16u * w + rl < c_end ? c_beg + 16u * w + rl : c_end - 1u;
    al_q4_kload(kc, row0, n_kv, kh, hl, kq, &kdm, khb);
  }

  fd_q4_load_q(q, pg0, npg_loc, npair, grp, kh, qst);
  if (w < npg_loc && hl == 0u) {
    fd_m[w][rl] = -__builtin_inff();
    fd_l[w][rl] = 0.0f;
  }
  lbarrier();

  v8f acc[3][2] = {{zero, zero}, {zero, zero}, {zero, zero}};
  LDSP f16 *sc = fd_vsc + w * (32u * FD_VSS);

#pragma nounroll
  for (u32 c0 = c_beg; c0 < c_end; c0 += 128u) {
    const u32 kb = c0 + 16u * w;
    const int kon = kb < c_end;
    const int vz_tail = __builtin_amdgcn_readfirstlane(AL_VZQ && c0 + 128u > pos + 1u);

    /* Step 1: issue ALL 8 V tiles of chunk c0 ahead of S = K Q^T on interior chunks (hides V behind S + Softmax). */
    u32x2 vr[8];
    u32 vdm[8];
#ifdef IE_KV_Q5
    u32 vhb[8];
#endif
    if (!vz_tail && !(AL_DBG & 2)) {
#pragma unroll
      for (u32 kt = 0; kt < 8u; kt++) {
        if (c0 + 16u * kt < c_end) {
          const unsigned long vrow = c0 + 16u * kt + rl < c_end ? c0 + 16u * kt + rl : c_end - 1u;
          const G u8 *vrec = (const G u8 *)vc + (vrow * n_kv + kh) * (unsigned long)KVR(256u);
          vr[kt] = *(const G u32x2 *)(vrec + 16ul * w + 8ul * hl);
          vdm[kt] = *(const G u32 *)(vrec + 128ul + 4ul * w);
#ifdef IE_KV_Q5
          vhb[kt] = *(const G u32 *)(vrec + KVQ_HBO(256ul) + 4ul * w) >> (16u * hl);
#endif
        }
      }
    }

    /* Step 2: direct FP16 K Q^T using pre-swizzled fd_q (zero al_n16 shuffles, zero readlane, zero qsum). */
    v8f s_pg[3] = {zero, zero, zero};
    if (kon && !(AL_DBG & 4)) {
#pragma unroll
      for (u32 blk = 0; blk < 8u; blk++) {
#if AL_NAT
        __builtin_amdgcn_sched_barrier(0);
#endif
        const u32 dm_self = kdm[blk & 3u];
        const u32 dm_other = (u32)__builtin_amdgcn_permlanex16((int)dm_self, (int)dm_self, 0x76543210u, 0xfedcba98u, false, false);
        const u32 dm_w = (blk & 4u) ? (hl ? dm_self : dm_other) : (hl ? dm_other : dm_self);
        const f16 dh = __builtin_bit_cast(f16, (u16)(dm_w & 0xffffu));
        const f16 mh = __builtin_bit_cast(f16, (u16)(dm_w >> 16));
        const al_h2 dd = {dh, dh}, mm = {mh, mh};
#ifdef IE_KV_Q5
        const u32 h16 = khb[blk >> 1] >> (16u * (blk & 1u));
#else
        const u32 h16 = 0u;
#endif
        const al_frag kb0 = al_reg_frag(fd_q4_deq_h8(kq[blk][0], h16 & 0xffu, dd, mm), hl);
        const al_frag kb1 = al_reg_frag(fd_q4_deq_h8(kq[blk][1], (h16 >> 8) & 0xffu, dd, mm), hl);
#pragma unroll
        for (u32 pg = 0; pg < 3u; pg++) {
          if (pg < npg_loc) {
            const LDSP f16 *qh = fd_q + pg * (16u * FD_QS) + rl * FD_QS + 32u * blk;
            const al_frag q0 = fd_load_pre(qh, 16u, hl);
            const al_frag q1 = fd_load_pre(qh + (AL_NAT ? 16u : 8u), 16u, hl);
            s_pg[pg] = al_wmma(kb0, q0, s_pg[pg]);
            s_pg[pg] = al_wmma(kb1, q1, s_pg[pg]);
          }
        }
      }
#if AL_NAT
#pragma unroll
      for (u32 pg = 0; pg < 3u; pg++)
        if (pg < npg_loc) s_pg[pg] = al_from_n(s_pg[pg]);
#endif
    }

    /* Step 3: issue NEXT chunk's K load right after S (hides K latency behind Softmax + all 8 P V tiles). */
    if (c0 + 128u + 16u * w < c_end) {
      const unsigned long nkrow = c0 + 128u + 16u * w + rl < c_end ? c0 + 128u + 16u * w + rl : c_end - 1u;
      al_q4_kload(kc, nkrow, n_kv, kh, hl, kq, &kdm, khb);
    }

    /* Step 4: race-free 2-barrier online softmax with hardware exp2f + alpha==1 skip + bitwise-exact zero-weight skip. */
#pragma unroll
    for (u32 pg = 0; pg < 3u; pg++) {
      if (pg < npg_loc) {
        const u32 ci = 16u * (pg0 + pg) + rl;
        const u32 cj = ci < npair ? ci / grp : 0u;
        const u32 cpj = pos + cj;
        const u32 cmax = cpj < c_end - 1u ? cpj : c_end - 1u;
        float mx = -__builtin_inff();
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const float sv = (kb + 8u * hl + v <= cmax) ? s_pg[pg][v] : -__builtin_inff();
          s_pg[pg][v] = sv;
          mx = __builtin_fmaxf(mx, sv);
        }
        mx = __builtin_fmaxf(mx, I2F(xrow_i(F2I(mx))));
        if (hl == 0u) fd_red_m[pg * 128u + 16u * w + rl] = mx;
      }
    }
    lbarrier();

    float m_new_arr[3] = {0.0f, 0.0f, 0.0f};
    float alpha_arr[3] = {0.0f, 0.0f, 0.0f};
    u32 active_mask = 0u;
#pragma unroll
    for (u32 pg = 0; pg < 3u; pg++) {
      if (pg < npg_loc) {
        float M_cur = fd_red_m[pg * 128u + rl];
#pragma unroll
        for (u32 x = 1u; x < 8u; x++) M_cur = __builtin_fmaxf(M_cur, fd_red_m[pg * 128u + 16u * x + rl]);
        const float M_old = fd_m[pg][rl];
        /* Workgroup-uniform exact zero-weight skip: if every row has M_old > -inf and M_cur < M_old - 33, then every
         * p = exp2f(s - M_old) < 2^-33 rounds to +0.0h in fp16 and L_blk < 128 * 2^-33 = 2^-26 < 0.25 ULP of L >= 1. */
        if (c0 > c_beg && !vz_tail && __builtin_amdgcn_ballot_w32(!(M_old > -__builtin_inff() && M_cur < M_old - 33.0f)) == 0u)
          continue;
        active_mask |= 1u << pg;
        const float M_new = __builtin_fmaxf(M_old, M_cur);
        const float alpha = (M_old == -__builtin_inff()) ? 0.0f : (M_old == M_new ? 1.0f : __builtin_amdgcn_exp2f(M_old - M_new));
        m_new_arr[pg] = M_new;
        alpha_arr[pg] = alpha;
        if (c0 > c_beg && __builtin_amdgcn_ballot_w32(alpha != 1.0f)) {
#pragma unroll
          for (u32 v = 0; v < 8u; v++) {
            const float a0 = I2F(__builtin_amdgcn_readlane(F2I(alpha), (int)al_acc_row(v, 0u)));
            const float a1 = I2F(__builtin_amdgcn_readlane(F2I(alpha), (int)al_acc_row(v, 1u)));
            const float av = hl ? a1 : a0;
            acc[pg][0][v] *= av;
            acc[pg][1][v] *= av;
          }
        }
        const float M_adj = (M_new > -__builtin_inff()) ? M_new : 0.0f;
        h8 ph8;
        float ls = 0.0f;
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const float p = __builtin_amdgcn_exp2f(s_pg[pg][v] - M_adj);
          ls += p;
          ph8[v] = (f16)p;
        }
        ls += I2F(xrow_i(F2I(ls)));
        if (hl == 0u) fd_red_l[pg * 128u + 16u * w + rl] = ls;
#if AL_NAT
        /* Store pre-swizzled into [lo0..3, hi0..3, lo4..7, hi4..7] so P loads directly as al_frag. */
        LDSP f16 *pp_tile = fd_p + pg * (16u * FD_PS) + rl * FD_PS + 16u * w + 4u * hl;
        *(LDSP fd_h4 *)(pp_tile + 0u) = (fd_h4){ph8[0], ph8[1], ph8[2], ph8[3]};
        *(LDSP fd_h4 *)(pp_tile + 8u) = (fd_h4){ph8[4], ph8[5], ph8[6], ph8[7]};
#else
        *(LDSP h8 *)(fd_p + pg * (16u * FD_PS) + rl * FD_PS + 16u * w + 8u * hl) = ph8;
#endif
      }
    }
    lbarrier();

    if (w == 0u && hl == 0u && active_mask) {
#pragma unroll
      for (u32 pg = 0; pg < 3u; pg++) {
        if (active_mask & (1u << pg)) {
          float L_blk = fd_red_l[pg * 128u + rl];
#pragma unroll
          for (u32 x = 1u; x < 8u; x++) L_blk += fd_red_l[pg * 128u + 16u * x + rl];
          fd_m[pg][rl] = m_new_arr[pg];
          fd_l[pg][rl] = __builtin_fmaf(alpha_arr[pg], fd_l[pg][rl], L_blk);
        }
      }
    }

    /* Step 5: direct FP16 O += P V using pre-swizzled fd_p & fd_vsc (zero al_n16 shuffles, zero permlanex16). */
    if (!vz_tail) {
      if (active_mask && !(AL_DBG & 2)) {
#pragma unroll
        for (u32 kt = 0; kt < 8u; kt++) {
          if (c0 + 16u * kt < c_end) {
#if AL_NAT
            __builtin_amdgcn_sched_barrier(0);
#endif
            al_frag b0, b1;
#ifdef IE_KV_Q5
            fd_q4_vprep(vr[kt], vdm[kt], vhb[kt], sc, hl, rl, col_n16, &b0, &b1);
#else
            fd_q4_vprep(vr[kt], vdm[kt], 0u, sc, hl, rl, col_n16, &b0, &b1);
#endif
#pragma unroll
            for (u32 pg = 0; pg < 3u; pg++) {
              if (active_mask & (1u << pg)) {
                const al_frag ph = fd_load_pre(fd_p + pg * (16u * FD_PS) + rl * FD_PS + 16u * kt, 8u, hl);
                acc[pg][0] = al_wmma(ph, b0, acc[pg][0]);
                acc[pg][1] = al_wmma(ph, b1, acc[pg][1]);
              }
            }
            __asm__ volatile("" ::: "memory");
          }
        }
      }
    } else if (!(AL_DBG & 2)) {
      const u32 jlo_wg = (16u * pg0) / grp;
      const u32 jhi_wg = (16u * (pg0 + npg_loc) - 1u) / grp < T - 1u ? (16u * (pg0 + npg_loc) - 1u) / grp : T - 1u;
#pragma nounroll
      for (u32 kt = 0; kt < 8u; kt++) {
        if (c0 + 16u * kt >= c_end) break;
        const unsigned long vrow = c0 + 16u * kt + rl < c_end ? c0 + 16u * kt + rl : c_end - 1u;
        const G u8 *vrec = (const G u8 *)vc + (vrow * n_kv + kh) * (unsigned long)KVR(256u);
        const u32x2 vr_t = *(const G u32x2 *)(vrec + 16ul * w + 8ul * hl);
        const u32 vdm_t = *(const G u32 *)(vrec + 128ul + 4ul * w);
#ifdef IE_KV_Q5
        const u32 vhb_t = *(const G u32 *)(vrec + KVQ_HBO(256ul) + 4ul * w) >> (16u * hl);
#else
        const u32 vhb_t = 0u;
#endif
        if (c0 + 16u * kt + 15u > pos) {
          const u32 key = c0 + 16u * kt + rl;
#pragma nounroll
          for (u32 jj = jlo_wg; jj <= jhi_wg; jj++) {
            if (c0 > pos + jj) continue;
            const int vz = key > pos + jj; /* AL_VZQ: zero masked V rows for token jj */
            al_frag b0, b1;
            fd_q4_vprep(vz ? (u32x2)(0u) : vr_t, vz ? 0u : vdm_t, vz ? 0u : vhb_t, sc, hl, rl, col_n16, &b0, &b1);
#pragma unroll
            for (u32 pg = 0; pg < 3u; pg++) {
              const u32 pbase = 16u * (pg0 + pg);
              if (pg < npg_loc && pbase / grp <= jj && jj <= (pbase + 15u) / grp) {
                const al_frag ph = fd_load_pre(fd_p + pg * (16u * FD_PS) + rl * FD_PS + 16u * kt, 8u, hl);
                const v8f t0 = al_wmma(ph, b0, acc[pg][0]);
                const v8f t1 = al_wmma(ph, b1, acc[pg][1]);
#pragma unroll
                for (u32 v = 0; v < 8u; v++) {
                  if ((pbase + al_acc_row(v, hl)) / grp == jj) {
                    acc[pg][0][v] = t0[v];
                    acc[pg][1][v] = t1[v];
                  }
                }
              }
            }
            __asm__ volatile(IE_WAIT_LDS ::: "memory");
          }
        } else {
          al_frag b0, b1;
          fd_q4_vprep(vr_t, vdm_t, vhb_t, sc, hl, rl, col_n16, &b0, &b1);
#pragma unroll
          for (u32 pg = 0; pg < 3u; pg++) {
            if (pg < npg_loc) {
              const al_frag ph = fd_load_pre(fd_p + pg * (16u * FD_PS) + rl * FD_PS + 16u * kt, 8u, hl);
              acc[pg][0] = al_wmma(ph, b0, acc[pg][0]);
              acc[pg][1] = al_wmma(ph, b1, acc[pg][1]);
            }
          }
          __asm__ volatile(IE_WAIT_LDS ::: "memory");
        }
      }
    }
  }

  /* Phase 4: write ONE split partial per (j, h) and run single-level atomic merge. */
  if (w == 0u && hl == 0u) {
#pragma unroll
    for (u32 pg = 0; pg < 3u; pg++) {
      if (pg < npg_loc) {
        const u32 ci = 16u * (pg0 + pg) + rl;
        if (ci < npair) {
          const u32 cj = ci / grp, cpj = pos + cj;
          if (c_beg <= cpj && !(AL_DBG & 1)) {
            const u32 h = kh * grp + ci % grp, ns = cpj / sch + 1u;
            G float *pp_ml = part + (unsigned long)cj * pst + ((unsigned long)h * ns + sg) * AL_PSZ;
            const float m_log2 = fd_m[pg][rl];
            pp_ml[0] = (m_log2 > -__builtin_inff()) ? (m_log2 * 0.6931471805599453f) : -__builtin_inff();
            pp_ml[1] = fd_l[pg][rl];
          }
        }
      }
    }
  }
#pragma unroll
  for (u32 pg = 0; pg < 3u; pg++) {
    if (pg < npg_loc) {
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 pi = 16u * (pg0 + pg) + al_acc_row(v, hl);
        if (pi < npair) {
          const u32 j = pi / grp, h = kh * grp + pi % grp;
          if (c_beg <= pos + j) {
            const u32 ns = (pos + j) / sch + 1u;
            G float *pp = part + (unsigned long)j * pst + ((unsigned long)h * ns + sg) * AL_PSZ + 4u;
            pp[32u * w + rl] = acc[pg][0][v];
            pp[32u * w + 16u + rl] = acc[pg][1][v];
          }
        }
      }
    }
  }
  if (AL_DBG & 1) return;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  barrier();
  if (w < npg_loc && hl == 0u) {
    const u32 ci = 16u * (pg0 + w) + rl;
    u32 last = 0u;
    if (ci < npair) {
      const u32 cj = ci / grp, cpj = pos + cj;
      if (c_beg <= cpj) {
        const u32 ns = cpj / sch + 1u;
        last = __scoped_atomic_fetch_add(&count[cj * n_head + kh * grp + ci % grp], 1u, __ATOMIC_RELAXED,
                                         __MEMORY_SCOPE_DEVICE) + 1u == ns;
      }
    }
    fd_last[16u * w + rl] = last;
  }
  barrier();
  for (u32 li = w; li < 16u * npg_loc; li += 8u) {
    if (!fd_last[li]) continue;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const u32 pi = 16u * pg0 + li;
    const u32 j = pi / grp, h = kh * grp + pi % grp, ns = (pos + j) / sch + 1u;
    G float *pb = part + (unsigned long)j * pst + (unsigned long)h * ns * AL_PSZ;
    G float *ox = out ? (G float *)((G u8 *)out + (unsigned long)j * ost) + (unsigned long)h * 256ul : (G float *)0;
    G u8 *oqx = oq ? oq + (unsigned long)j * oqst : oq;
    const G float *gxh = gate ? (const G float *)((const G u8 *)gate + (unsigned long)j * gst) + (unsigned long)h * gstride : gate;
    float M2, L2;
    f32x4 a0, a1;
    al_msum(pb, ns, &M2, &L2, &a0, &a1);
    if (l == 0u) count[j * n_head + h] = 0u;
    al_final(a0, a1, L2, ox, oqx, gxh, h * 8u, n_head * 8u, (LDSP float *)fd_q + w * 256u);
  }
}

#undef FD_QS
#undef FD_PS
#undef FD_VSS
#endif /* IE_KV_Q4 && !IE_MEGA && !IE_KV_F32 && !IE_SALUKI_ATTN_MP */
