/* ie_attn_long_fd_q8.inc -- Flash-Decoding persistent-split multi-pair-group verify attention for IE_KV_Q8 (hd 256).
 *
 * v3 pre-swizzled native-WMMA direct-FP16 pipelined persistent split-K kernel (linear + tree tr != NULL, hd = 256):
 *   1) Pre-swizzles fd_q, fd_p, and fd_vsc into native gfx11 ie11_h16 layout (AL_NAT) so every fragment load is two
 *      contiguous ds_load_b128 directly into WMMA operand registers (zero v_dual_mov_b32 shuffles, minimal I$ footprint).
 *   2) Software-pipelines K (prologue + post-S next-K) and rolling 4-tile V buffer + per-block sched_barrier(0) for
 *      0 VGPR spills on Q8_0.
 *   3) Direct FP16 dequantization (q * s via v_pk_mul_f16) + direct FP32 WMMA accumulation into s_pg and acc.
 *   4) Race-free 2-barrier online softmax in base-2 log space (branchless hardware v_exp_f32 / exp2f), wave-uniform
 *      alpha==1 skip, and bitwise-exact zero-weight chunk skip (M_cur < M_old - 33.0f -> all p < 2^-33 -> +0.0h).
 *   5) Preserves AL_VZQ masked V zeroing, tree ancestor remapping, and fused al_wmma(..., acc) for 100% bitwise parity.
 */
#if defined(IE_KV_Q8) && !defined(IE_MEGA) && !defined(IE_KV_F32) && !defined(IE_SALUKI_ATTN_MP)

#define FD_QS 264u
#define FD_PS 136u
#define FD_VSS 24u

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
               "ie_attn_long_fd (Q8) fits <= 64 KiB LDS (2 WGs/WGP on gfx1100)");

/* Unpack 8 signed int8 bytes in (w0, w1) and scale directly to FP16 (q * s via v_pk_mul_f16). */
static inline __attribute__((always_inline)) h8 fd_i8_deq_h8(u32 w0, u32 w1, al_h2 ss) {
  const u32 mg = 0x64646464u, x0 = w0 ^ 0x80808080u, x1 = w1 ^ 0x80808080u;
  const al_h2 bias = {(f16)1152.0f, (f16)1152.0f};
  const al_h2 q0 = (__builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, x0, 0x04010400u)) - bias) * ss;
  const al_h2 q1 = (__builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, x0, 0x04030402u)) - bias) * ss;
  const al_h2 q2 = (__builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, x1, 0x04010400u)) - bias) * ss;
  const al_h2 q3 = (__builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, x1, 0x04030402u)) - bias) * ss;
  return (h8){q0[0], q0[1], q1[0], q1[1], q2[0], q2[1], q3[0], q3[1]};
}

static inline __attribute__((always_inline)) void fd_q8_load_q(const G float *q, u32 pg0, u32 npg_loc, u32 npair,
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

static inline __attribute__((always_inline)) al_frag fd_q8_load_pre(const LDSP f16 *base, u32 stride, u32 hl) {
#if AL_NAT
  (void)stride, (void)hl;
  return *(const LDSP al_frag *)base;
#else
  return al_load_frag(base, stride, hl);
#endif
}

/* Broadcast hl==0's 8 fp16 block scales to hl==1 in 4 permlanex16 ops (zero extra VGPRs / VMEM loads). */
static inline __attribute__((always_inline)) u32x4 fd_q8_bcast_ksc(u32x4 ksc4, u32 hl) {
#pragma unroll
  for (u32 i = 0; i < 4u; i++) {
    const u32 o = (u32)__builtin_amdgcn_permlanex16((int)ksc4[i], (int)ksc4[i], 0x76543210u, 0xfedcba98u, false, false);
    if (hl) ksc4[i] = o;
  }
  return ksc4;
}

/* Single-pg direct-FP16 K Q^T helper used ONLY on the cold tree tail chunk (reuses caller's kq[8], zero spills). */
static inline __attribute__((always_inline)) v8f fd_q8_kqt_pg(const u32x4 kq[8], u32x4 ksc4, const LDSP f16 *qh,
                                                              u32 hl, u32 rl) {
  ksc4 = fd_q8_bcast_ksc(ksc4, hl);
  v8f s = (v8f)(0.0f);
#pragma unroll
  for (u32 blk = 0; blk < 8u; blk++) {
#if AL_NAT
    __builtin_amdgcn_sched_barrier(0);
#endif
    const u32 kw = ksc4[blk >> 1];
    const f16 sh = __builtin_bit_cast(f16, (u16)((blk & 1u) ? (kw >> 16) : kw));
    const al_h2 ss = {sh, sh};
    const al_frag kb0 = al_reg_frag(fd_i8_deq_h8(kq[blk][0], kq[blk][1], ss), hl);
    const al_frag kb1 = al_reg_frag(fd_i8_deq_h8(kq[blk][2], kq[blk][3], ss), hl);
    const LDSP f16 *qb = qh + rl * FD_QS + 32u * blk;
    const al_frag q0 = fd_q8_load_pre(qb, 16u, hl);
    const al_frag q1 = fd_q8_load_pre(qb + (AL_NAT ? 16u : 8u), 16u, hl);
    s = al_wmma(kb0, q0, s);
    s = al_wmma(kb1, q1, s);
  }
#if AL_NAT
  return al_from_n(s);
#else
  return s;
#endif
}

/* Direct FP16 dequant + pre-swizzled 1-pass 32x16 wave-private V^T transpose (zero al_n16 shuffle on read). */
static inline __attribute__((always_inline)) void fd_q8_vprep(u32x4 vrk, f16 vsck, LDSP f16 *sc, u32 hl, u32 rl,
                                                              u32 col_n16, al_frag *b0_out, al_frag *b1_out) {
  const al_h2 ss = {vsck, vsck};
  const h8 vh0 = fd_i8_deq_h8(vrk[0], vrk[1], ss);
  const h8 vh1 = fd_i8_deq_h8(vrk[2], vrk[3], ss);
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

KERNEL ie_attn_long_fd(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out, u32 pos,
                       u32 n_head, u32 n_kv, u32 T, u32 npg, u32 sch, G u32 *count, G u8 *oq,
                       const G float *gate, u32 gstride, u32 qst, u32 ost, u32 oqst, u32 gst, u32 pstride,
                       const G u8 *tr) {
#define FD_DJ(j) (tr ? (u32)tr[TR_DEP + (j)] : (j))
  const u32 grp = n_head / n_kv;
  const u32 npair = __builtin_amdgcn_readfirstlane(grp * T);
  const u32 kend = __builtin_amdgcn_readfirstlane(pos + (tr ? (u32)tr[368] : T));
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
  u32x4 kq[8];
  u32x4 ksc4 = (u32x4)(0u);
  if (c_beg + 16u * w < c_end && !(tr != (const G u8 *)0 && c_beg + 128u > pos)) {
    const unsigned long row0 = c_beg + 16u * w + rl < c_end ? c_beg + 16u * w + rl : c_end - 1u;
    al_q8_kload(kc, row0, n_kv, kh, hl, kq, &ksc4);
  }

  fd_q8_load_q(q, pg0, npg_loc, npair, grp, kh, qst);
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
    const int is_tail = __builtin_amdgcn_readfirstlane(tr != (const G u8 *)0 && c0 + 128u > pos);
    const int vz_tail = __builtin_amdgcn_readfirstlane(AL_VZQ && c0 + 128u > pos);

    /* Step 1: prefetch first 2 V tiles (rolling 2-tile buffer keeps Q8 at 0 VGPR spills). */
    u32x4 vr[2];
    f16 vsc[2];
    if (!is_tail && !vz_tail && !(AL_DBG & 2)) {
#pragma unroll
      for (u32 kt = 0; kt < 2u; kt++) {
        if (c0 + 16u * kt < c_end) {
          const unsigned long vrow = c0 + 16u * kt + rl < c_end ? c0 + 16u * kt + rl : c_end - 1u;
          const G u8 *vrec = (const G u8 *)vc + (vrow * n_kv + kh) * 272ul;
          vr[kt] = *(const G u32x4 *)(vrec + 32ul * w + 16ul * hl);
          vsc[kt] = ((const G f16 *)(vrec + 256ul))[w];
        }
      }
    }

    /* Step 2: direct FP16 K Q^T using pre-swizzled fd_q + per-block sched_barrier(0) to keep live VGPRs minimal. */
    v8f s_pg[3] = {zero, zero, zero};
    if (!is_tail) {
      if (kon && !(AL_DBG & 4)) {
        const u32x4 ksc_b = fd_q8_bcast_ksc(ksc4, hl);
#pragma unroll
        for (u32 blk = 0; blk < 8u; blk++) {
#if AL_NAT
          __builtin_amdgcn_sched_barrier(0);
#endif
          const u32 kw = ksc_b[blk >> 1];
          const f16 sh = __builtin_bit_cast(f16, (u16)((blk & 1u) ? (kw >> 16) : kw));
          const al_h2 ss = {sh, sh};
          const al_frag kb0 = al_reg_frag(fd_i8_deq_h8(kq[blk][0], kq[blk][1], ss), hl);
          const al_frag kb1 = al_reg_frag(fd_i8_deq_h8(kq[blk][2], kq[blk][3], ss), hl);
#pragma unroll
          for (u32 pg = 0; pg < 3u; pg++) {
            if (pg < npg_loc) {
              const LDSP f16 *qh = fd_q + pg * (16u * FD_QS) + rl * FD_QS + 32u * blk;
              const al_frag q0 = fd_q8_load_pre(qh, 16u, hl);
              const al_frag q1 = fd_q8_load_pre(qh + (AL_NAT ? 16u : 8u), 16u, hl);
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
    } else if (kon && !(AL_DBG & 4)) {
      /* Cold tree tail chunk: single fd_q8_kqt_pg call site reusing kq[8] / ksc4 in place (minimal code & VGPRs). */
#pragma nounroll
      for (u32 pg = 0; pg < npg_loc; pg++) {
        const LDSP f16 *qh = fd_q + pg * (16u * FD_QS);
        const u32 pbase = 16u * (pg0 + pg);
        const u32 ci = pbase + rl;
        const u32 cj = ci < npair ? ci / grp : 0u;
        const int need_tree = kb + 15u >= pos;
        const u32 jlo = need_tree ? (pbase / grp) : 0u;
        const u32 jhi = need_tree ? ((pbase + 15u) / grp < T - 1u ? (pbase + 15u) / grp : T - 1u) : 0u;
        v8f stmp = zero;
#pragma nounroll
        for (u32 jj = jlo; jj <= jhi; jj++) {
          const u32 raw_k = kb + rl < c_end ? kb + rl : c_end - 1u;
          const unsigned long trow = need_tree ? (unsigned long)al_q8_trow(tr, jj, raw_k, pos) : (unsigned long)raw_k;
          al_q8_kload(kc, trow, n_kv, kh, hl, kq, &ksc4);
          const v8f sj = fd_q8_kqt_pg(kq, ksc4, qh, hl, rl);
          if (!need_tree || cj == jj) stmp = sj;
        }
        if (pg == 0u) s_pg[0] = stmp;
        else if (pg == 1u) s_pg[1] = stmp;
        else s_pg[2] = stmp;
      }
    }

    /* Step 3: issue NEXT chunk's K load right after S (hides K latency behind Softmax + all 8 P V tiles). */
    if (c0 + 128u + 16u * w < c_end && !(tr != (const G u8 *)0 && c0 + 256u > pos)) {
      const unsigned long nkrow = c0 + 128u + 16u * w + rl < c_end ? c0 + 128u + 16u * w + rl : c_end - 1u;
      al_q8_kload(kc, nkrow, n_kv, kh, hl, kq, &ksc4);
    }

    /* Step 4: race-free 2-barrier online softmax with hardware exp2f + alpha==1 skip + bitwise-exact zero-weight skip. */
#pragma unroll
    for (u32 pg = 0; pg < 3u; pg++) {
      if (pg < npg_loc) {
        const u32 ci = 16u * (pg0 + pg) + rl;
        const u32 cj = ci < npair ? ci / grp : 0u;
        const u32 cpj = pos + FD_DJ(cj);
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
        if (c0 > c_beg && !is_tail && !vz_tail &&
            __builtin_amdgcn_ballot_w32(!(M_old > -__builtin_inff() && M_cur < M_old - 33.0f)) == 0u)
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

    /* Step 5: direct FP16 O += P V with rolling 2-tile V prefetch + pre-swizzled fd_p & fd_vsc. */
    if (!is_tail && !vz_tail) {
      if (active_mask && !(AL_DBG & 2)) {
#pragma unroll
        for (u32 kt = 0; kt < 8u; kt++) {
          if (c0 + 16u * kt < c_end) {
#if AL_NAT
            __builtin_amdgcn_sched_barrier(0);
#endif
            al_frag b0, b1;
            fd_q8_vprep(vr[kt & 1u], vsc[kt & 1u], sc, hl, rl, col_n16, &b0, &b1);
            if (kt < 6u && c0 + 16u * (kt + 2u) < c_end) {
              const unsigned long vrow = c0 + 16u * (kt + 2u) + rl < c_end ? c0 + 16u * (kt + 2u) + rl : c_end - 1u;
              const G u8 *vrec = (const G u8 *)vc + (vrow * n_kv + kh) * 272ul;
              vr[kt & 1u] = *(const G u32x4 *)(vrec + 32ul * w + 16ul * hl);
              vsc[kt & 1u] = ((const G f16 *)(vrec + 256ul))[w];
            }
#pragma unroll
            for (u32 pg = 0; pg < 3u; pg++) {
              if (active_mask & (1u << pg)) {
                const al_frag ph = fd_q8_load_pre(fd_p + pg * (16u * FD_PS) + rl * FD_PS + 16u * kt, 8u, hl);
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
        if (c0 + 16u * kt + 15u >= pos) {
#pragma nounroll
          for (u32 jj = jlo_wg; jj <= jhi_wg; jj++) {
            if (c0 > pos + FD_DJ(jj)) continue;
            const unsigned long key = c0 + 16u * kt + rl < c_end ? c0 + 16u * kt + rl : c_end - 1u;
            const unsigned long trow = tr ? al_q8_trow(tr, jj, (u32)key, pos) : key;
            const G u8 *trec = (const G u8 *)vc + (trow * n_kv + kh) * 272ul;
            const int vz = AL_VZQ && c0 + 16u * kt + rl > pos + FD_DJ(jj);
            const u32x4 vrj = vz ? (u32x4)(0u) : *(const G u32x4 *)(trec + 32ul * w + 16ul * hl);
            const f16 vsj = vz ? (f16)0.0f : ((const G f16 *)(trec + 256ul))[w];
            al_frag b0, b1;
            fd_q8_vprep(vrj, vsj, sc, hl, rl, col_n16, &b0, &b1);
#pragma unroll
            for (u32 pg = 0; pg < 3u; pg++) {
              const u32 pbase = 16u * (pg0 + pg);
              if (pg < npg_loc && pbase / grp <= jj && jj <= (pbase + 15u) / grp) {
                const al_frag ph = fd_q8_load_pre(fd_p + pg * (16u * FD_PS) + rl * FD_PS + 16u * kt, 8u, hl);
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
          const unsigned long vrow = c0 + 16u * kt + rl < c_end ? c0 + 16u * kt + rl : c_end - 1u;
          const G u8 *vrec = (const G u8 *)vc + (vrow * n_kv + kh) * 272ul;
          const u32x4 vr_t = *(const G u32x4 *)(vrec + 32ul * w + 16ul * hl);
          const f16 vsc_t = ((const G f16 *)(vrec + 256ul))[w];
          al_frag b0, b1;
          fd_q8_vprep(vr_t, vsc_t, sc, hl, rl, col_n16, &b0, &b1);
#pragma unroll
          for (u32 pg = 0; pg < 3u; pg++) {
            if (pg < npg_loc) {
              const al_frag ph = fd_q8_load_pre(fd_p + pg * (16u * FD_PS) + rl * FD_PS + 16u * kt, 8u, hl);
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
          const u32 cj = ci / grp, cpj = pos + FD_DJ(cj);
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
          if (c_beg <= pos + FD_DJ(j)) {
            const u32 ns = (pos + FD_DJ(j)) / sch + 1u;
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
      const u32 cj = ci / grp, cpj = pos + FD_DJ(cj);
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
    const u32 j = pi / grp, h = kh * grp + pi % grp, ns = (pos + FD_DJ(j)) / sch + 1u;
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
#undef FD_DJ
}

#undef FD_QS
#undef FD_PS
#undef FD_VSS
#endif /* IE_KV_Q8 && !IE_MEGA && !IE_KV_F32 && !IE_SALUKI_ATTN_MP */
