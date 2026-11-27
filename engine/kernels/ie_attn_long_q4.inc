/* ie_attn_long_q4.inc -- single-plane factored affine (q, d, m) WMMA path for ie_attn_long under IE_KV_Q4 / IE_KV_Q5.
 *
 * Mirrors ie_attn_long_q8.inc for 4-bit (q in 0..15) and Q5_1 (q in 0..31) KV caches, cutting WMMA count by 33.3%
 * (96 -> 64 WMMAs per split: 48 -> 32 in K Q^T and 48 -> 32 in P V) and halving V^T LDS scratch (2 planes -> 1 plane):
 *   - Every unsigned 4-bit / 5-bit integer q in [0, 31] is 100% exact in a single fp16 (zero lo plane needed).
 *   - S^T = K Q^T: per 32-element block blk = 0 .. 7, K_i = q_i * d + m gives
 *       K_blk . Q_blk = d * (q_blk . Q_blk) + m * sum(Q_blk).
 *     Four WMMAs (kb0*qh0, kb0*ql0, kb1*qh1, kb1*ql1) accumulate q_blk . Q_blk into fresh fp32 t = 0, then
 *     s[v] = fmaf(t[v], d_v, fmaf(m_v, qsum[rl][blk], s[v])).
 *   - O = P V: wave w (0 .. 7) computes output columns 32*w .. 32*w + 31 = ONE single Q4/Q5 block w, so every key
 *     rl (0 .. 15) has one (vd, vm) pair shared by all 32 columns:
 *       sum_r P_r (q_{r,c} * vd_r + vm_r) = sum_r (P_r * vd_r) * q_{r,c} + sum_r P_r * vm_r.
 *     V integers transpose once through sc as a single fp16 plane; per-key vd is power-of-2 wave-normalized and
 *     folded into P (4 WMMAs instead of 6), while the scalar bias sum_r P_r * vm_r accumulates per pair across
 *     kt = 0 .. 7 and is added once when writing split partials.
 */
#ifdef IE_KV_Q4

static LDS float al_q4_vd[8][16] __attribute__((aligned(16)));
static LDS float al_q4_vm[8][16] __attribute__((aligned(16)));

/* Fixed binary-tree sum of 8 scaled query elements so ie_attn_long and ie_attn_long_mp produce bitwise identical qsum. */
static inline __attribute__((always_inline)) float al_q4_sum8(f32x4 x0, f32x4 x1) {
  const f32x4 s = x0 * 0.0625f + x1 * 0.0625f;
  return (s[0] + s[1]) + (s[2] + s[3]);
}

/* Unpack 8 unsigned 4-bit (Q4) or 5-bit (Q5) integers in kw (and low 8 bits of kh5) directly to 8 exact fp16 integers
 * in [0, 31]. Placing q in the low 5 mantissa bits of 1024.0h (0x6400) equals 1024 + q exactly; subtracting 1024.0h
 * yields the exact fp16 integer without fmaf or hi/lo splitting. */
static inline __attribute__((always_inline)) h8 al_q4_to_h8(u32 kw, u32 kh5) {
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
  const al_h2 e02 = __builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, ev, 0x04010400u)) - bias;
  const al_h2 e46 = __builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, ev, 0x04030402u)) - bias;
  const al_h2 o13 = __builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, od, 0x04010400u)) - bias;
  const al_h2 o57 = __builtin_bit_cast(al_h2, __builtin_amdgcn_perm(mg, od, 0x04030402u)) - bias;
  return (h8){e02[0], o13[0], e02[1], o13[1], e46[0], o57[0], e46[1], o57[1]};
}

/* Load one key row's 8 blocks so lane (hl, rl) holds dims 32*blk + 16*hl .. +15 of key rl.
 * hl == 0 loads (d, m) for blocks 0..3 and hl == 1 loads (d, m) for blocks 4..7 (4 VGPRs total).
 * For Q5, packs each lane's 8 x 16 fifth bits into 4 VGPRs khb[0..3]. */
static inline __attribute__((always_inline)) void al_q4_kload(const G kvt *kc, unsigned long row, u32 n_kv, u32 kh,
                                                              u32 hl, u32x2 kq[8], u32x4 *kdm, u32 khb[4]) {
  const G u8 *rec = (const G u8 *)kc + (row * n_kv + kh) * (unsigned long)KVR(256u);
#pragma unroll
  for (u32 blk = 0; blk < 8u; blk++) kq[blk] = *(const G u32x2 *)(rec + 16ul * blk + 8ul * hl);
  *kdm = *(const G u32x4 *)(rec + 128ul + 16ul * hl);
#ifdef IE_KV_Q5
  const u32x4 h0 = *(const G u32x4 *)(rec + KVQ_HBO(256ul));
  const u32x4 h1 = *(const G u32x4 *)(rec + KVQ_HBO(256ul) + 16ul);
  const u32 sel = hl ? 0x07060302u : 0x05040100u;
  khb[0] = __builtin_amdgcn_perm(h0[1], h0[0], sel);
  khb[1] = __builtin_amdgcn_perm(h0[3], h0[2], sel);
  khb[2] = __builtin_amdgcn_perm(h1[1], h1[0], sel);
  khb[3] = __builtin_amdgcn_perm(h1[3], h1[2], sel);
#else
  (void)khb;
#endif
}

static inline __attribute__((always_inline)) v8f al_q4_kqt_blocks(const u32x2 kq[8], u32x4 kdm, const u32 khb[4],
                                                                  const LDSP f16 *qh, const LDSP f16 *ql,
                                                                  const LDSP float *qsum, u32 hl, u32 rl) {
  const v8f zero = (v8f)(0.0f);
  v8f s = zero;
#pragma unroll
  for (u32 blk = 0; blk < 8u; blk++) {
#if AL_NAT
    __builtin_amdgcn_sched_barrier(0);
#endif
    const u32 qoff = rl * AL_QS + 32u * blk;
    const al_frag qh0 = al_load_frag(qh + qoff, 16u, hl);
    const al_frag ql0 = al_load_frag(ql + qoff, 16u, hl);
    const al_frag qh1 = al_load_frag(qh + qoff + 8u, 16u, hl);
    const al_frag ql1 = al_load_frag(ql + qoff + 8u, 16u, hl);
#ifdef IE_KV_Q5
    const u32 h16 = khb[blk >> 1] >> (16u * (blk & 1u));
#else
    (void)khb;
    const u32 h16 = 0u;
#endif
    const al_frag kb0 = al_reg_frag(al_q4_to_h8(kq[blk][0], h16 & 0xffu), hl);
    const al_frag kb1 = al_reg_frag(al_q4_to_h8(kq[blk][1], (h16 >> 8) & 0xffu), hl);
    v8f t = al_wmma(kb0, qh0, zero);
    t = al_wmma(kb0, ql0, t);
    t = al_wmma(kb1, qh1, t);
    t = al_wmma(kb1, ql1, t);
    const u32 dm_w = kdm[blk & 3u];
    const float my_kd = al_lo(dm_w), my_km = al_hi(dm_w);
    const float qs = qsum[rl * 8u + blk];
    const int bl = (blk & 4u) ? 16 : 0;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const float d0 = I2F(__builtin_amdgcn_readlane(F2I(my_kd), bl + (int)al_acc_row(v, 0u)));
      const float d1 = I2F(__builtin_amdgcn_readlane(F2I(my_kd), bl + (int)al_acc_row(v, 1u)));
      const float m0 = I2F(__builtin_amdgcn_readlane(F2I(my_km), bl + (int)al_acc_row(v, 0u)));
      const float m1 = I2F(__builtin_amdgcn_readlane(F2I(my_km), bl + (int)al_acc_row(v, 1u)));
      s[v] = __builtin_fmaf(t[v], hl ? d1 : d0, __builtin_fmaf(hl ? m1 : m0, qs, s[v]));
    }
  }
#if AL_NAT
  return al_from_n(s); /* softmax reduces the keys in the original order */
#else
  return s;
#endif
}

static inline __attribute__((always_inline)) void al_q4_pv_accum(al_frag b0, al_frag b1, float w_sc,
                                                                 const LDSP f16 *pp, u32 kt, u32 w, u32 hl, u32 rl,
                                                                 u32 vmask, int add_mb, v8f *acc0, v8f *acc1,
                                                                 float *mb_acc) {
  const v8f zero = (v8f)(0.0f);
  const h8 ah = *(const LDSP h8 *)(pp + rl * AL_PS + 16u * kt + 8u * hl);
  const h8 al = *(const LDSP h8 *)(pp + 16u * AL_PS + rl * AL_PS + 16u * kt + 8u * hl);
  const v8f vd = *(const LDSP v8f *)(&al_q4_vd[w][8u * hl]);
  const v8f vm = *(const LDSP v8f *)(&al_q4_vm[w][8u * hl]);
  h8 ahs, als;
  float mb = 0.0f;
#pragma unroll
  for (u32 e = 0; e < 8u; e++) {
    const float p = (float)ah[e] + (float)al[e];
    mb = __builtin_fmaf(p, vm[e], mb);
    const float p_sc = p * vd[e];
    const f16 hv = (f16)p_sc;
    ahs[e] = hv;
    als[e] = (f16)(p_sc - (float)hv);
  }
  if (add_mb) *mb_acc += mb;
#if AL_NAT
  __builtin_amdgcn_sched_barrier(0);
#endif
  const al_frag ph = al_reg_frag(ahs, hl), pl = al_reg_frag(als, hl);
  v8f t0 = al_wmma(ph, b0, zero);
  if (!(AL_DBG & 16)) t0 = al_wmma(pl, b0, t0);
#pragma unroll
  for (u32 v = 0; v < 8u; v++) {
    if (vmask & (1u << v)) (*acc0)[v] = __builtin_fmaf(t0[v], w_sc, (*acc0)[v]);
  }
  v8f t1 = al_wmma(ph, b1, zero);
  if (!(AL_DBG & 16)) t1 = al_wmma(pl, b1, t1);
#pragma unroll
  for (u32 v = 0; v < 8u; v++) {
    if (vmask & (1u << v)) (*acc1)[v] = __builtin_fmaf(t1[v], w_sc, (*acc1)[v]);
  }
}

/* Single-plane V^T transpose + 4-WMMA P V step + scalar bias accumulation for one 16-key tile kt and wave w. */
static inline __attribute__((always_inline)) void al_q4_pv_step(u32x2 vrk, u32 vdmk, u32 vhbk, const LDSP f16 *pp,
                                                                LDSP f16 *sc, u32 kt, u32 w, u32 hl, u32 rl,
                                                                u32 vmask, int add_mb, v8f *acc0, v8f *acc1,
                                                                float *mb_acc) {
  const h8 vh0 = al_q4_to_h8(vrk[0], vhbk & 0xffu);
  const h8 vh1 = al_q4_to_h8(vrk[1], (vhbk >> 8) & 0xffu);
  const float vd_f = al_lo(vdmk), vm_f = al_hi(vdmk);
  const float vsm = wave_max_pos(hl == 0u ? __builtin_fabsf(vd_f) : 0.0f);
  const u32 vbits = F2I(vsm) & 0x7f800000u;
  const float inv_w = vbits ? I2F((264u << 23) - vbits) : 0.0f;
  const float w_sc = vbits ? I2F(vbits - (10u << 23)) : 0.0f;
#pragma unroll
  for (u32 e = 0; e < 8u; e++) {
    sc[(16u * hl + e) * AL_SS + rl] = vh0[e];
    sc[(16u * hl + 8u + e) * AL_SS + rl] = vh1[e];
  }
  if (hl == 0u) {
    al_q4_vd[w][rl] = vd_f * inv_w;
    al_q4_vm[w][rl] = vm_f;
  }
  __asm__ volatile(IE_WAIT_LDS ::: "memory");
  const al_frag b0 = al_load_frag(sc + rl * AL_SS, 8u, hl);
  const al_frag b1 = al_load_frag(sc + (16u + rl) * AL_SS, 8u, hl);
  al_q4_pv_accum(b0, b1, w_sc, pp, kt, w, hl, rl, vmask, add_mb, acc0, acc1, mb_acc);
  __asm__ volatile(IE_WAIT_LDS ::: "memory");
}

static inline __attribute__((always_inline)) void al_q4_pv_tile(u32x2 vrk, u32 vdmk, u32 vhbk, const LDSP f16 *pp,
                                                                LDSP f16 *sc, u32 pos, u32 c0, u32 kt, u32 pg, u32 grp,
                                                                u32 T, u32 w, u32 hl, u32 rl, v8f acc[2],
                                                                float *mb_acc) {
  if (AL_VZQ && c0 + 16u * kt + 15u > pos) {
    const u32 jlo = 16u * pg / grp, jhi = (16u * pg + 15u) / grp < T - 1u ? (16u * pg + 15u) / grp : T - 1u;
    const u32 key = c0 + 16u * kt + rl;
    for (u32 jj = jlo; jj <= jhi; jj++) {
      if (c0 > pos + jj) continue;
      const int vz = key > pos + jj; /* a key token jj does not see: q, d, m = 0 (AL_VZQ) */
      const u32x2 vrj = vz ? (u32x2)(0u) : vrk;
      const u32 vdmj = vz ? 0u : vdmk;
      const u32 vhbj = vz ? 0u : vhbk;
      u32 vmask = 0u;
#pragma unroll
      for (u32 v = 0; v < 8u; v++)
        if ((16u * pg + al_acc_row(v, hl)) / grp == jj) vmask |= 1u << v;
      al_q4_pv_step(vrj, vdmj, vhbj, pp, sc, kt, w, hl, rl, vmask, (16u * pg + rl) / grp == jj,
                    &acc[0], &acc[1], mb_acc);
    }
    return;
  }
  al_q4_pv_step(vrk, vdmk, vhbk, pp, sc, kt, w, hl, rl, 0xffu, 1, &acc[0], &acc[1], mb_acc);
}

#endif /* IE_KV_Q4 */
