/* spec_rej_test.c -- exact joint-distribution and state-transition verification for
 * spec_qdist_from_scores, spec_qdist_draw, and spec_verify_chain (exact, tokenwise rejection,
 * and Sun et al. 2024 Alg. 2 block verification) including:
 *   1. Context-dependent 3-token joint distribution with imperfect stochastic drafter (top_k, top_p, draft_top_p)
 *   2. Block verification strictly dominating tokenwise rejection on rescue chains
 *   3. Mixed stochastic + deterministic (lookup point-mass qnode.n == 0) chains
 *   4. Deep zero-target-prob drafts (rho[1] > 0, rho[2] > 0, rho[3] == 0)
 *   5. DRY penalty state & dry_hits parity across verify modes
 *   6. Reasoning-budget exhaustion transitions mid-block
 *   7. Stop / EOS / rem_tokens mid-block truncation
 *   8. Greedy (temp == 0) exact argmax preservation */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/gen.h"

static int fails;
#define CHECK(c, msg)                                   \
  do {                                                  \
    if (!(c)) fprintf(stderr, "FAIL %s\n", msg), fails++; \
    else printf("ok   %s\n", msg);                      \
  } while (0)

enum { V_TOY = 5 };

/* Deterministic toy target logits conditioned on prefix (len = 0, 1, 2): */
static void target_logits(const uint32_t *pref, uint32_t len, float *lg) {
  static const float base[V_TOY] = {1.2f, 0.9f, 0.4f, -0.3f, -1.1f};
  uint32_t h = 17u;
  for (uint32_t i = 0; i < len; i++) h = h * 31u + pref[i] + 3u;
  for (uint32_t v = 0; v < V_TOY; v++) {
    const int s = (int)(((h + v * 7u) % 11u)) - 5;
    lg[v] = base[v] + 0.35f * (float)s;
  }
}

/* Imperfect toy drafter logits conditioned on prefix (including occasional strong mismatch & support drop): */
static void draft_logits(const uint32_t *pref, uint32_t len, float *lg) {
  target_logits(pref, len, lg);
  uint32_t h = 53u;
  for (uint32_t i = 0; i < len; i++) h = h * 19u + pref[i] + 5u;
  for (uint32_t v = 0; v < V_TOY; v++) {
    const int s = (int)(((h + v * 13u) % 9u)) - 4;
    lg[v] += 0.45f * (float)s;
  }
}

/* Exact target distribution matching sample_cands (temp, top_k, top_p) with optional forced reasoning-end. */
static void exact_target_dist(const sampler *sp, const float *lg, int force_end, double *p_out) {
  for (uint32_t v = 0; v < V_TOY; v++) p_out[v] = 0.0;
  if (force_end) {
    p_out[sp->reasoning_end_plus_one - 1u] = 1.0;
    return;
  }
  uint32_t id[V_TOY];
  float val[V_TOY];
  for (uint32_t v = 0; v < V_TOY; v++) id[v] = v, val[v] = lg[v];
  for (uint32_t i = 1; i < V_TOY; i++) {
    float vv = val[i];
    uint32_t ii = id[i], j = i;
    while (j && (val[j - 1] < vv || (val[j - 1] == vv && id[j - 1] > ii)))
      val[j] = val[j - 1], id[j] = id[j - 1], j--;
    val[j] = vv, id[j] = ii;
  }
  uint32_t m = sample_k(sp, V_TOY);
  if (m > V_TOY) m = V_TOY;
  double w[V_TOY], z = 0.0;
  for (uint32_t i = 0; i < m; i++) {
    w[i] = (double)expf((val[i] - val[0]) / sp->temp);
    z += w[i];
  }
  if (sp->top_p < 1.0f && m > 1u) {
    double c = 0.0;
    uint32_t keep = 0;
    while (keep < m && c < (double)sp->top_p * z) c += w[keep++];
    if (!keep) keep = 1u, c = w[0];
    m = keep, z = c;
  }
  for (uint32_t i = 0; i < m; i++) p_out[id[i]] = w[i] / z;
}

static sampler make_sampler(float temp, uint32_t top_k, float top_p, uint64_t seed) {
  sampler sp;
  memset(&sp, 0, sizeof sp);
  sp.temp = temp, sp.top_k = top_k, sp.top_p = top_p, sp.rng = seed;
  sp.vocab = V_TOY;
  sp.dry_reset = -1;
  sp.idx = malloc(64 * sizeof(uint32_t));
  sp.pr = malloc(64 * sizeof(float));
  return sp;
}

static void free_sampler(sampler *sp) {
  free(sp->idx), free(sp->pr), free(sp->dry_h), free(sp->dry_bits), free(sp->dry_head), free(sp->dry_prev);
}

/* Run N Monte Carlo 3-token episodes under the given verify mode and compare empirical 125-cell joint distribution
 * against the exact analytical target joint distribution. */
static void test_joint_3tok(const char *label, int mode, float temp, uint32_t top_k, float top_p, float draft_top_p,
                            int mixed_det, int force_zero_d3, int reasoning_cap, int64_t stop_tok,
                            double *avg_acc_out) {
  sampler sp = make_sampler(temp, top_k, top_p, 0x123456789abcdef1ull + (uint64_t)mode * 97u);
  uint64_t drng = 0xfeedfacecafebeefull + (uint64_t)mode * 131u;

  /* Exact analytical joint distribution over 3-token sequences (with optional stop token absorbing remaining slots). */
  double exact[V_TOY * V_TOY * V_TOY];
  memset(exact, 0, sizeof exact);
  for (uint32_t t0 = 0; t0 < V_TOY; t0++) {
    float lg0[V_TOY];
    double p0[V_TOY];
    target_logits(NULL, 0, lg0);
    if (reasoning_cap > 0) sp.reasoning_end_plus_one = 4u + 1u, sp.reasoning_left = (uint32_t)reasoning_cap;
    else sp.reasoning_end_plus_one = 0u, sp.reasoning_left = 0u;
    exact_target_dist(&sp, lg0, sp.reasoning_end_plus_one && !sp.reasoning_left, p0);
    if (p0[t0] == 0.0) continue;
    if (stop_tok >= 0 && (int64_t)t0 == stop_tok) {
      exact[(t0 * V_TOY + 0) * V_TOY + 0] += p0[t0];
      continue;
    }
    uint32_t r_end1_1 = sp.reasoning_end_plus_one, r_left_1 = sp.reasoning_left;
    if (r_end1_1) {
      if (t0 == r_end1_1 - 1u) r_end1_1 = 0u;
      else if (r_left_1) r_left_1--;
    }
    for (uint32_t t1 = 0; t1 < V_TOY; t1++) {
      uint32_t p1_pref[1] = {t0};
      float lg1[V_TOY];
      double p1[V_TOY];
      target_logits(p1_pref, 1, lg1);
      sp.reasoning_end_plus_one = r_end1_1, sp.reasoning_left = r_left_1;
      exact_target_dist(&sp, lg1, r_end1_1 && !r_left_1, p1);
      if (p1[t1] == 0.0) continue;
      if (stop_tok >= 0 && (int64_t)t1 == stop_tok) {
        exact[(t0 * V_TOY + t1) * V_TOY + 0] += p0[t0] * p1[t1];
        continue;
      }
      uint32_t r_end1_2 = r_end1_1, r_left_2 = r_left_1;
      if (r_end1_2) {
        if (t1 == r_end1_2 - 1u) r_end1_2 = 0u;
        else if (r_left_2) r_left_2--;
      }
      uint32_t p2_pref[2] = {t0, t1};
      float lg2[V_TOY];
      double p2[V_TOY];
      target_logits(p2_pref, 2, lg2);
      sp.reasoning_end_plus_one = r_end1_2, sp.reasoning_left = r_left_2;
      exact_target_dist(&sp, lg2, r_end1_2 && !r_left_2, p2);
      for (uint32_t t2 = 0; t2 < V_TOY; t2++)
        exact[(t0 * V_TOY + t1) * V_TOY + t2] += p0[t0] * p1[t1] * p2[t2];
    }
  }

  const uint32_t N = 250000u;
  uint32_t counts[V_TOY * V_TOY * V_TOY];
  memset(counts, 0, sizeof counts);
  uint64_t total_acc = 0, total_steps = 0;
  int rstate_ok = 1;

  for (uint32_t ep = 0; ep < N; ep++) {
    uint32_t seq[3] = {0, 0, 0};
    uint32_t len = 0;
    if (reasoning_cap > 0) sp.reasoning_end_plus_one = 4u + 1u, sp.reasoning_left = (uint32_t)reasoning_cap, sp.reasoning_limited = 0;
    else sp.reasoning_end_plus_one = 0u, sp.reasoning_left = 0u, sp.reasoning_limited = 0;

    while (len < 3u) {
      const uint32_t rem = 3u - len;
      const uint32_t nd = 3u; /* always propose 3 drafts even when rem < 3 to stress rem_tokens capping */
      uint32_t drafts[3];
      spec_qdist qn[3];
      memset(qn, 0, sizeof qn);
      uint32_t cur_pref[6];
      for (uint32_t i = 0; i < len; i++) cur_pref[i] = seq[i];

      for (uint32_t j = 0; j < nd; j++) {
        float dl[V_TOY];
        uint32_t ids[V_TOY] = {0, 1, 2, 3, 4};
        draft_logits(cur_pref, len + j, dl);
        if (mixed_det && j == 1u) {
          /* Deterministic point-mass lookup draft at position 1 */
          drafts[j] = (cur_pref[len] + 2u) % V_TOY;
          qn[j].n = 0u;
        } else if (force_zero_d3 && j == 2u) {
          /* Force a draft token outside target top_k (zero target prob) to test deep rho[3] == 0 backward pass */
          float tl[V_TOY];
          target_logits(cur_pref, len + j, tl);
          uint32_t worst = 0;
          for (uint32_t v = 1; v < V_TOY; v++) if (tl[v] < tl[worst]) worst = v;
          drafts[j] = worst;
          qn[j].n = 0u;
        } else {
          spec_qdist_from_scores(&sp, V_TOY, draft_top_p, dl, ids, V_TOY, &qn[j]);
          drafts[j] = qn[j].id[spec_qdist_draw(&qn[j], &drng)];
        }
        cur_pref[len + j] = drafts[j];
      }

      /* Build target verify rows lg[0..nd] */
      float lg_rows[4 * V_TOY];
      for (uint32_t j = 0; j <= nd; j++) target_logits(cur_pref, len + j, lg_rows + j * V_TOY);

      uint32_t a_out[4] = {0};
      const int64_t stops[1] = {stop_tok};
      const uint32_t k = spec_verify_chain(&sp, V_TOY, mode, nd, drafts, qn, NULL, NULL, 0u, 0, lg_rows, V_TOY, a_out,
                                           stop_tok >= 0 ? stops : NULL, stop_tok >= 0 ? 1u : 0u, -1, 0, rem);
      total_acc += k;
      total_steps++;
      int stopped = 0;
      for (uint32_t j = 0; j <= k && len < 3u; j++) {
        seq[len++] = a_out[j];
        if (stop_tok >= 0 && (int64_t)a_out[j] == stop_tok) { stopped = 1; break; }
      }
      if (stopped) break;
    }

    /* Check reasoning budget final state matches sequential commit of seq[0..len-1] */
    if (reasoning_cap > 0) {
      uint32_t e_end1 = 4u + 1u, e_left = (uint32_t)reasoning_cap;
      int e_lim = 0;
      for (uint32_t i = 0; i < len; i++) {
        if (e_end1) {
          if (seq[i] == e_end1 - 1u) e_lim = !e_left, e_end1 = 0u;
          else if (e_left) e_left--;
        }
      }
      if (sp.reasoning_end_plus_one != e_end1 || sp.reasoning_left != e_left || sp.reasoning_limited != e_lim)
        rstate_ok = 0;
    }

    counts[(seq[0] * V_TOY + seq[1]) * V_TOY + seq[2]]++;
  }

  double tv = 0.0, max_err = 0.0, max_z = 0.0;
  for (uint32_t i = 0; i < V_TOY * V_TOY * V_TOY; i++) {
    const double emp = (double)counts[i] / (double)N;
    const double ex = exact[i];
    const double diff = fabs(emp - ex);
    tv += 0.5 * diff;
    if (diff > max_err) max_err = diff;
    if (ex == 0.0 && counts[i] != 0) max_z = 999.0;
    else if (ex > 1e-6) {
      const double se = sqrt(ex * (1.0 - ex) / (double)N);
      const double z = diff / se;
      if (z > max_z) max_z = z;
    }
  }
  const double avg_acc = (double)total_acc / (double)total_steps;
  if (avg_acc_out) *avg_acc_out = avg_acc;
  char msg[256];
  snprintf(msg, sizeof msg, "%s (TV=%.5f, max_err=%.5f, max_z=%.2f, avg_acc=%.4f)", label, tv, max_err, max_z, avg_acc);
  CHECK(tv < 0.008 && max_err < 0.0035 && max_z < 5.0 && rstate_ok, msg);
  free_sampler(&sp);
}

/* Test rescue chain specifically: p0(0) < q0(0) followed by p1(0) > q1(0) -> block MUST strictly beat tokenwise. */
static void test_block_dominance(void) {
  /* V = 2:
   * Step 0: target p0 = (0.4, 0.6), draft q0 = (0.7, 0.3) -> p0(0)/q0(0) = 4/7
   * Step 1 (after tok 0): target p1 = (0.9, 0.1), draft q1 = (0.5, 0.5) -> p1(0)/q1(0) = 1.8
   * Joint ratio for (0, 0): (4/7) * 1.8 = 7.2/7 > 1 -> block accepts (0, 0) with prob 1.0 vs tokenwise 4/7! */
  const float lg_p0[2] = {logf(0.4f), logf(0.6f)};
  const float lg_p1_0[2] = {logf(0.9f), logf(0.1f)};
  const float lg_p1_1[2] = {logf(0.2f), logf(0.8f)};
  const float lg_q0[2] = {logf(0.7f), logf(0.3f)};
  const float lg_q1_0[2] = {logf(0.5f), logf(0.5f)};
  const float lg_q1_1[2] = {logf(0.6f), logf(0.4f)};
  const uint32_t ids[2] = {0, 1};

  double acc_rate[3] = {0};
  const int modes[3] = {SPEC_ACCEPT_EXACT, SPEC_ACCEPT_REJECTION, SPEC_ACCEPT_BLOCK};
  const uint32_t N = 200000u;

  for (int mi = 0; mi < 3; mi++) {
    sampler sp = make_sampler(1.0f, 2u, 1.0f, 0xabcdef1234567891ull + (uint64_t)mi * 17u);
    sp.vocab = 2u;
    uint64_t drng = 0x1122334455667789ull + (uint64_t)mi * 31u;
    uint32_t c2[4] = {0};
    uint64_t acc_sum = 0, steps = 0;
    for (uint32_t ep = 0; ep < N; ep++) {
      uint32_t seq[2] = {0, 0}, len = 0;
      while (len < 2u) {
        spec_qdist qn[2];
        memset(qn, 0, sizeof qn);
        uint32_t dr[2];
        if (len == 0u) {
          spec_qdist_from_scores(&sp, 2u, 1.0f, lg_q0, ids, 2u, &qn[0]);
          dr[0] = qn[0].id[spec_qdist_draw(&qn[0], &drng)];
          spec_qdist_from_scores(&sp, 2u, 1.0f, dr[0] == 0 ? lg_q1_0 : lg_q1_1, ids, 2u, &qn[1]);
          dr[1] = qn[1].id[spec_qdist_draw(&qn[1], &drng)];
          float lg[3 * 2];
          memcpy(lg, lg_p0, sizeof lg_p0);
          memcpy(lg + 2, dr[0] == 0 ? lg_p1_0 : lg_p1_1, 8);
          memcpy(lg + 4, lg_p0, 8);
          uint32_t a[3];
          uint32_t k = spec_verify_chain(&sp, 2u, modes[mi], 2u, dr, qn, NULL, NULL, 0u, 0, lg, 2u, a, NULL, 0u, -1, 0, 3u);
          acc_sum += k, steps++;
          for (uint32_t j = 0; j <= k && len < 2u; j++) seq[len++] = a[j];
        } else {
          spec_qdist_from_scores(&sp, 2u, 1.0f, seq[0] == 0 ? lg_q1_0 : lg_q1_1, ids, 2u, &qn[0]);
          dr[0] = qn[0].id[spec_qdist_draw(&qn[0], &drng)];
          float lg[2 * 2];
          memcpy(lg, seq[0] == 0 ? lg_p1_0 : lg_p1_1, 8);
          memcpy(lg + 2, lg_p0, 8);
          uint32_t a[2];
          uint32_t k = spec_verify_chain(&sp, 2u, modes[mi], 1u, dr, qn, NULL, NULL, 0u, 0, lg, 2u, a, NULL, 0u, -1, 0, 1u);
          acc_sum += k, steps++;
          seq[len++] = a[0];
        }
      }
      c2[seq[0] * 2u + seq[1]]++;
    }
    const double ex[4] = {0.4 * 0.9, 0.4 * 0.1, 0.6 * 0.2, 0.6 * 0.8};
    double max_err = 0.0;
    for (int i = 0; i < 4; i++) {
      double e = fabs((double)c2[i] / (double)N - ex[i]);
      if (e > max_err) max_err = e;
    }
    acc_rate[mi] = (double)acc_sum / (double)steps;
    char msg[160];
    snprintf(msg, sizeof msg, "rescue-2tok mode=%d exactness (max_err=%.5f, acc=%.4f)", modes[mi], max_err, acc_rate[mi]);
    CHECK(max_err < 0.0035, msg);
    free_sampler(&sp);
  }
  char msg[160];
  snprintf(msg, sizeof msg, "block > rejection > exact on rescue chain (%.4f > %.4f > %.4f)", acc_rate[2], acc_rate[1], acc_rate[0]);
  CHECK(acc_rate[2] > acc_rate[1] + 0.08 && acc_rate[1] > acc_rate[0] + 0.05, msg);
}

/* Test DRY penalty state & hit counting under SPEC_ACCEPT_BLOCK vs exact autoregressive sampling. */
static void test_dry_block_exactness(void) {
  /* History: [0, 1, 2, 0, 1] with dry_allowed=2 -> continuing with 2 triggers penalty on token 2!
   * When depth 0 emits 1 (completing [0, 1]), depth 1 must penalize token 2 (because [0, 1, 2] already occurred!). */
  const uint32_t hist[4] = {0, 1, 2, 0};
  const float lg0[V_TOY] = {0.2f, 1.8f, 0.4f, 0.1f, -0.5f}; /* favors tok 1 */
  const float lg1[V_TOY] = {0.3f, 0.2f, 2.5f, 0.5f, -0.2f}; /* strongly favors tok 2 before DRY, penalized after [0, 1]! */
  const float lg2[V_TOY] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
  const float q0_sc[V_TOY] = {0.3f, 1.5f, 0.5f, 0.2f, -0.4f};
  const float q1_sc[V_TOY] = {0.2f, 0.3f, 2.0f, 0.6f, -0.1f};
  const uint32_t ids[V_TOY] = {0, 1, 2, 3, 4};

  /* Compute exact 2-token distribution with DRY applied after hist + seq[0] */
  double exact[V_TOY * V_TOY];
  memset(exact, 0, sizeof exact);
  {
    sampler ref = make_sampler(1.0f, 5u, 1.0f, 777u);
    ref.dry_mult = 3.0f, ref.dry_base = 1.75f, ref.dry_allowed = 2u, ref.dry_reset = -1;
    double p0[V_TOY];
    exact_target_dist(&ref, lg0, 0, p0); /* hist=[0,1,2,0] has no earlier [2,0], so no DRY at step 0 */
    for (uint32_t t0 = 0; t0 < V_TOY; t0++) {
      float lg1_adj[V_TOY];
      memcpy(lg1_adj, lg1, sizeof lg1);
      if (t0 == 1u) lg1_adj[2] -= 3.0f; /* [0, 1] matched hist[0..1], so tok 2 gets -dry_mult * base^0 */
      double p1[V_TOY];
      exact_target_dist(&ref, lg1_adj, 0, p1);
      for (uint32_t t1 = 0; t1 < V_TOY; t1++) exact[t0 * V_TOY + t1] = p0[t0] * p1[t1];
    }
    free_sampler(&ref);
  }

  sampler sp = make_sampler(1.0f, 5u, 1.0f, 0x9988776655443321ull);
  sp.dry_mult = 3.0f, sp.dry_base = 1.75f, sp.dry_allowed = 2u, sp.dry_reset = -1;
  uint64_t drng = 0x554433221100ffedull;
  const uint32_t N = 200000u;
  uint32_t cnt[V_TOY * V_TOY];
  memset(cnt, 0, sizeof cnt);
  int dry_len_ok = 1, dry_hits_ok = 1;

  for (uint32_t ep = 0; ep < N; ep++) {
    dry_begin(&sp);
    dry_commit(&sp, hist, 4u);
    uint32_t seq[2] = {0, 0}, len = 0;
    while (len < 2u) {
      spec_qdist qn[2];
      memset(qn, 0, sizeof qn);
      uint32_t dr[2];
      float lg_rows[3 * V_TOY];
      uint32_t a[3];
      if (len == 0u) {
        spec_qdist_from_scores(&sp, V_TOY, 1.0f, q0_sc, ids, V_TOY, &qn[0]);
        dr[0] = qn[0].id[spec_qdist_draw(&qn[0], &drng)];
        spec_qdist_from_scores(&sp, V_TOY, 1.0f, q1_sc, ids, V_TOY, &qn[1]);
        dr[1] = qn[1].id[spec_qdist_draw(&qn[1], &drng)];
        memcpy(lg_rows, lg0, sizeof lg0);
        memcpy(lg_rows + V_TOY, lg1, sizeof lg1);
        memcpy(lg_rows + 2 * V_TOY, lg2, sizeof lg2);
        const uint32_t k = spec_verify_chain(&sp, V_TOY, SPEC_ACCEPT_BLOCK, 2u, dr, qn, NULL, NULL, 0u, 0, lg_rows,
                                             V_TOY, a, NULL, 0u, -1, 0, 2u);
        for (uint32_t j = 0; j <= k && len < 2u; j++) seq[len++] = a[j];
      } else {
        spec_qdist_from_scores(&sp, V_TOY, 1.0f, q1_sc, ids, V_TOY, &qn[0]);
        dr[0] = qn[0].id[spec_qdist_draw(&qn[0], &drng)];
        memcpy(lg_rows, lg1, sizeof lg1);
        memcpy(lg_rows + V_TOY, lg2, sizeof lg2);
        const uint32_t k = spec_verify_chain(&sp, V_TOY, SPEC_ACCEPT_BLOCK, 1u, dr, qn, NULL, NULL, 0u, 0, lg_rows,
                                             V_TOY, a, NULL, 0u, -1, 0, 1u);
        seq[len++] = a[0];
        (void)k;
      }
    }
    if (sp.dry_n != 6u || sp.dry_h[4] != seq[0] || sp.dry_h[5] != seq[1]) dry_len_ok = 0;
    const uint32_t exp_hits = (seq[0] == 1u) ? 1u : 0u;
    if (sp.dry_hits != exp_hits) dry_hits_ok = 0;
    cnt[seq[0] * V_TOY + seq[1]]++;
  }
  double max_err = 0.0;
  for (uint32_t i = 0; i < V_TOY * V_TOY; i++) {
    double e = fabs((double)cnt[i] / (double)N - exact[i]);
    if (e > max_err) max_err = e;
  }
  char msg[160];
  snprintf(msg, sizeof msg, "DRY + block verification exactness (max_err=%.5f, dry_h=%d, dry_hits=%d)",
           max_err, dry_len_ok, dry_hits_ok);
  CHECK(max_err < 0.0035 && dry_len_ok && dry_hits_ok, msg);
  free_sampler(&sp);
}

static void test_greedy_preserved(void) {
  sampler sp = make_sampler(0.0f, 4u, 0.95f, 1u);
  const float lg[4 * V_TOY] = {
      0.1f, 3.0f, 0.2f, 0.0f, -1.0f, /* argmax 1 */
      0.1f, 0.2f, 4.0f, 0.0f, -1.0f, /* argmax 2 */
      0.1f, 0.2f, 0.3f, 5.0f, -1.0f, /* argmax 3 */
      6.0f, 0.2f, 0.3f, 0.0f, -1.0f  /* argmax 0 */
  };
  const uint32_t dr[3] = {1u, 2u, 4u}; /* draft 2 mismatches (4 != 3) */
  spec_qdist qn[3];
  memset(qn, 0, sizeof qn);
  uint32_t a[4] = {0};
  const uint32_t k = spec_verify_chain(&sp, V_TOY, SPEC_ACCEPT_BLOCK, 3u, dr, qn, NULL, NULL, 0u, 0, lg, V_TOY, a,
                                       NULL, 0u, -1, 0, 4u);
  CHECK(k == 2u && a[0] == 1u && a[1] == 2u && a[2] == 3u, "greedy (temp=0): exact argmax preserved in block mode");
  free_sampler(&sp);
}

int main(void) {
  double acc_rej = 0.0, acc_blk = 0.0, acc_nuc = 0.0;
  test_joint_3tok("3-tok stochastic (rejection, top_k=4, top_p=0.90)", SPEC_ACCEPT_REJECTION, 1.0f, 4u, 0.90f, 1.0f, 0, 0, 0, -1, &acc_rej);
  test_joint_3tok("3-tok stochastic (block,     top_k=4, top_p=0.90)", SPEC_ACCEPT_BLOCK, 1.0f, 4u, 0.90f, 1.0f, 0, 0, 0, -1, &acc_blk);
  test_joint_3tok("3-tok draft nucleus (block, draft_top_p=0.70)", SPEC_ACCEPT_BLOCK, 1.0f, 4u, 0.90f, 0.70f, 0, 0, 0, -1, &acc_nuc);
  test_joint_3tok("3-tok mixed stoch+lookup (block)", SPEC_ACCEPT_BLOCK, 1.0f, 4u, 0.95f, 1.0f, 1, 0, 0, -1, NULL);
  test_joint_3tok("3-tok zero-target-prob d3 (block, top_k=3)", SPEC_ACCEPT_BLOCK, 1.0f, 3u, 1.0f, 1.0f, 0, 1, 0, -1, NULL);
  test_joint_3tok("3-tok reasoning budget=1 (block)", SPEC_ACCEPT_BLOCK, 1.0f, 4u, 0.95f, 0.85f, 0, 0, 1, -1, NULL);
  test_joint_3tok("3-tok stop token=2 mid-block (block)", SPEC_ACCEPT_BLOCK, 1.0f, 4u, 0.95f, 1.0f, 0, 0, 0, 2, NULL);
  test_block_dominance();
  test_dry_block_exactness();
  test_greedy_preserved();
  if (fails) {
    fprintf(stderr, "spec_rej_test: %d FAIL(s)\n", fails);
    return 1;
  }
  printf("spec_rej_test: all passed\n");
  return 0;
}
