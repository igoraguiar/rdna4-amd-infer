/* Lossless Q3_K -> Q6_K block expansion. Q3_K's signed 3-bit integers
 * and signed 6-bit scales fit Q6_K exactly; the fp16 super-scale is copied.
 * Layout reference: ggml block_q3_K / block_q6_K and dequantize_row_q3_K.
 * This helper is tested, not part of the formally verified core. */
#ifndef IE_Q3K_H
#define IE_Q3K_H
#include <stdint.h>
#include <string.h>

static inline int ie_q3k_scale(const uint8_t *b, unsigned s) {
  return (int)(((b[96u + s % 8u] >> (4u * (s / 8u))) & 15u) |
               (((b[104u + s % 4u] >> (2u * (s / 4u))) & 3u) << 4)) - 32;
}
static inline int ie_q3k_quant(const uint8_t *b, unsigned e) {
  const unsigned group = e / 32u;
  return (int)((b[32u + (e / 128u) * 32u + e % 32u] >> (2u * (group % 4u))) & 3u)
         - ((b[e % 32u] & (1u << group)) ? 0 : 4);
}
static inline void ie_q3k_to_q6k(const uint8_t *src, uint8_t *dst) {
  memset(dst, 0, 210);
  for (unsigned e = 0; e < 256; e++) {
    const unsigned q = (unsigned)(ie_q3k_quant(src, e) + 32);
    const unsigned half = e / 128u, group = (e / 32u) % 4u, j = e % 32u;
    dst[half * 64u + (group & 1u) * 32u + j] |= (uint8_t)((q & 15u) << (4u * (group / 2u)));
    dst[128u + half * 32u + j] |= (uint8_t)((q >> 4) << (2u * group));
  }
  for (unsigned s = 0; s < 16; s++) dst[192u + s] = (uint8_t)(int8_t)ie_q3k_scale(src, s);
  memcpy(dst + 208, src + 108, 2);
}
#endif
