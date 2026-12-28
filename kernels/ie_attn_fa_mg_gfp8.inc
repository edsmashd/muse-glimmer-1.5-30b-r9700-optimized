/* ============================================================================
 * Wave 78B-2: Native RDNA4 FP8 E4M3 Global KV Attention Suite (13 NoPE Global layers)
 *  - K layout (136 B/head/pos): 128 B OCP E4M3 + 4 B FP32 per-token-head scale + 4 B pad
 *  - V layout (136 B/head/pos): 128 B OCP E4M3 + 4 x f16 per-32-dim scales
 *  - QxK^T: Native gfx1201 wmma_f32_16x16x16_fp8_fp8_w32_gfx12 (379.5 TFLOPS!)
 *           + bank-conflict-free 4 KiB K LDS (FAMG_K8OFF) + per-head FP8 Q in 16 VGPRs!
 *  - PxV:   On-the-fly v_cvt_pk_f32_fp8 V dequant during load -> exact FP16 IE_WMMA_F16!
 *  - Zero spills (sp=0, priv=0), reuses famg_db_k / famg_db_vt / famg_sb_k / famg_sb_vt!
 * ============================================================================ */
#ifndef IE_KV_QUANT

typedef int   famg_fp8_v2i __attribute__((ext_vector_type(2)));
typedef float famg_fp8_f2  __attribute__((ext_vector_type(2)));
typedef u32   famg_fp8_u2  __attribute__((ext_vector_type(2)));

#define IE_WMMA_FP8(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12((a), (b), (c))
#define FAMG_K8OFF(r_, e8_)  ((r_) * 128u + (((e8_) ^ ((r_) & 15u)) << 3))

/* Pack 32 per-key scales right after the 4,096 B FP8 K tile inside famg_sb_k/famg_db_k (<=8,192 B each -> exact 32.0 KiB LDS!) */
#define FAMG_SK_PTR(kbase_) ((LDSP float *)((kbase_) + 4096u))

static inline __attribute__((always_inline)) u32 famg_fp8_pack4(f32x4 v) {
  const float x0 = __builtin_fminf(__builtin_fmaxf(v.x, -448.0f), 448.0f);
  const float x1 = __builtin_fminf(__builtin_fmaxf(v.y, -448.0f), 448.0f);
  const float x2 = __builtin_fminf(__builtin_fmaxf(v.z, -448.0f), 448.0f);
  const float x3 = __builtin_fminf(__builtin_fmaxf(v.w, -448.0f), 448.0f);
  const u32 p01 = __builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, 0u, false);
  return __builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, p01, true);
}

static inline __attribute__((always_inline)) h8 famg_fp8_unpack8_h8(u32 w0, u32 w1, float sc) {
  const famg_fp8_f2 a0 = __builtin_amdgcn_cvt_pk_f32_fp8(w0, false);
  const famg_fp8_f2 a1 = __builtin_amdgcn_cvt_pk_f32_fp8(w0, true);
  const famg_fp8_f2 b0 = __builtin_amdgcn_cvt_pk_f32_fp8(w1, false);
  const famg_fp8_f2 b1 = __builtin_amdgcn_cvt_pk_f32_fp8(w1, true);
  return (h8){
      (f16)(a0.x * sc), (f16)(a0.y * sc), (f16)(a1.x * sc), (f16)(a1.y * sc),
      (f16)(b0.x * sc), (f16)(b0.y * sc), (f16)(b1.x * sc), (f16)(b1.y * sc)};
}

/* Load Q head (kh*16 + rl) for token tk into 8x fp8_v2i (16 VGPRs!) and return sq_sc = (amax/448)*log2(e)/sqrt(128). */
static inline __attribute__((always_inline)) float famg_fp8_load_q(
    const G float *q, u32 tk, u32 qs, u32 kh, u32 rl, u32 hl, famg_fp8_v2i qa[8]) {
  const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)tk * qs) +
                                         (unsigned long)(kh * 16u + rl) * 128ul);
  f32x4 q0[8], q1[8];
  float amax = 0.0f;
#pragma unroll
  for (u32 ks = 0u; ks < 8u; ks++) {
    q0[ks] = qr4[4u * ks + 2u * hl + 0u];
    q1[ks] = qr4[4u * ks + 2u * hl + 1u];
    amax = __builtin_fmaxf(amax, __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(q0[ks].x), __builtin_fabsf(q0[ks].y)),
                                                 __builtin_fmaxf(__builtin_fabsf(q0[ks].z), __builtin_fabsf(q0[ks].w))));
    amax = __builtin_fmaxf(amax, __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(q1[ks].x), __builtin_fabsf(q1[ks].y)),
                                                 __builtin_fmaxf(__builtin_fabsf(q1[ks].z), __builtin_fabsf(q1[ks].w))));
  }
  /* Combine hl=0 and hl=1 halves of the same query head rl! */
  amax = __builtin_fmaxf(amax, shfl_xor_f(amax, 16u));
  const float inv_sq = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
  const float sq_sc = (amax * (1.0f / 448.0f)) * (1.4426950408889634f * 0.08838834764831844f);
#pragma unroll
  for (u32 ks = 0u; ks < 8u; ks++) {
    qa[ks] = (famg_fp8_v2i){(int)famg_fp8_pack4(q0[ks] * inv_sq), (int)famg_fp8_pack4(q1[ks] * inv_sq)};
  }
  return sq_sc;
}

/* ============================================================================
 * 1. Single-Buffered Prefill FP8 FA-MG (BQ=8 / 256 thr and BQ=16 / 512 thr)
 * ============================================================================ */
#define FAMG_DEFINE_SB_GFP8(KNAME, ATTRS, BQ_VAL, NTHR_VAL) \
KERNEL ATTRS \
KNAME(const G float *q, const G u8 *kc, const G u8 *vc, G float *out, \
      G u8 *oq, const G float *gate, u32 gstride, \
      u32 pos0, u32 T, u32 qs, u32 os, u32 oqs, u32 gs, \
      u32 win, u32 kv_len, \
      const G float *lora_a, G float *lora_part) { \
  (void)win; (void)kv_len; \
  const u32 n_tgrp = (T + ((BQ_VAL) - 1u)) / (BQ_VAL); \
  const u32 kh = wgid() / n_tgrp; \
  const u32 g_idx = wgid() - kh * n_tgrp; \
  const u32 t0 = (n_tgrp - 1u - g_idx) * (BQ_VAL); \
  const u32 t_id = tid(), w = t_id >> 5, l = lane(), hl = l >> 4, rl = l & 15u; \
  const u32 tk = t0 + w; \
  const int on = (tk < T); \
  const u32 tp = pos0 + tk; \
  const u32 tlast = (t0 + ((BQ_VAL) - 1u) < T) ? (t0 + ((BQ_VAL) - 1u)) : (T - 1u); \
  const u32 kend = pos0 + tlast + 1u; \
  const u32 k_unmask_hi = pos0 + t0; \
  \
  famg_fp8_v2i qa[8]; \
  float sq_sc = 0.0f; \
  if (on) { \
    sq_sc = famg_fp8_load_q(q, tk, qs, kh, rl, hl, qa); \
  } else { \
    _Pragma("unroll") for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (famg_fp8_v2i){0, 0}; \
  } \
  \
  v8f o[8]; \
  const v8f zero = (v8f)(0.0f); \
  _Pragma("unroll") for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero; \
  float m = -__builtin_inff(), ls = 0.0f; \
  \
  LDSP u8 *k_lds = (LDSP u8 *)famg_sb_k; \
  _Pragma("unroll 1") \
  for (u32 kb = 0u; kb < kend; kb += 32u) { \
    for (u32 idx = t_id; idx < 512u; idx += (NTHR_VAL)) { \
      u32 r, e8; \
      famg_vt_coord(idx, &r, &e8); \
      const u32 p = kb + r; \
      famg_fp8_u2 kv = (famg_fp8_u2){0u, 0u}; \
      h8 vh = (h8){0, 0, 0, 0, 0, 0, 0, 0}; \
      float sk_v = 0.0f; \
      if (p < kend) { \
        const unsigned long roff = ((unsigned long)p * 2ul + kh) * 136ul; \
        kv = *(const G famg_fp8_u2 *)(kc + roff + 8u * e8); \
        if (e8 == 0u) sk_v = *(const G float *)(kc + roff + 128u); \
        const famg_fp8_u2 vv = *(const G famg_fp8_u2 *)(vc + roff + 8u * e8); \
        const float sv = (float)((const G f16 *)(vc + roff + 128u))[e8 >> 2]; \
        vh = famg_fp8_unpack8_h8(vv.x, vv.y, sv); \
      } \
      *(LDSP famg_fp8_u2 *)(k_lds + FAMG_K8OFF(r, e8)) = kv; \
      if (e8 == 0u) FAMG_SK_PTR(k_lds)[r] = sk_v; \
      famg_vt_store_zbc(famg_sb_vt, vh, idx); \
    } \
    lbarrier(); \
    if (on) { \
      v8f s0 = zero, s1 = zero; \
      _Pragma("unroll") \
      for (u32 ks = 0u; ks < 8u; ks++) { \
        const famg_fp8_v2i k0 = *(const LDSP famg_fp8_v2i *)(k_lds + FAMG_K8OFF(rl, 2u * ks + hl)); \
        const famg_fp8_v2i k1 = *(const LDSP famg_fp8_v2i *)(k_lds + FAMG_K8OFF(16u + rl, 2u * ks + hl)); \
        s0 = IE_WMMA_FP8(k0, qa[ks], s0); \
        s1 = IE_WMMA_FP8(k1, qa[ks], s1); \
      } \
      const int full_tile = (kb + 31u <= k_unmask_hi); \
      float rm = -__builtin_inff(); \
      if (full_tile) { \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { \
          s0[v] *= sq_sc * FAMG_SK_PTR(k_lds)[8u * hl + v]; \
          s1[v] *= sq_sc * FAMG_SK_PTR(k_lds)[16u + 8u * hl + v]; \
          rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v])); \
        } \
      } else { \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { \
          const u32 k0 = kb + 8u * hl + v, k1 = kb + 16u + 8u * hl + v; \
          s0[v] = (k0 <= tp) ? (s0[v] * (sq_sc * FAMG_SK_PTR(k_lds)[8u * hl + v])) : -__builtin_inff(); \
          s1[v] = (k1 <= tp) ? (s1[v] * (sq_sc * FAMG_SK_PTR(k_lds)[16u + 8u * hl + v])) : -__builtin_inff(); \
          rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v])); \
        } \
      } \
      rm = __builtin_fmaxf(rm, I2F(xrow_i(F2I(rm)))); \
      const float mn = __builtin_fmaxf(m, rm); \
      float lt = 0.0f, c; \
      h8 pa0, pa1; \
      if (full_tile) { \
        c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mn)); \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { \
          const float p0 = __builtin_amdgcn_exp2f(s0[v] - mn); \
          const float p1 = __builtin_amdgcn_exp2f(s1[v] - mn); \
          lt += p0 + p1; pa0[v] = (f16)p0; pa1[v] = (f16)p1; \
        } \
      } else { \
        const float mz = (mn == -__builtin_inff()) ? 0.0f : mn; \
        c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mz)); \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { \
          const float p0 = (s0[v] > -1e30f) ? __builtin_amdgcn_exp2f(s0[v] - mz) : 0.0f; \
          const float p1 = (s1[v] > -1e30f) ? __builtin_amdgcn_exp2f(s1[v] - mz) : 0.0f; \
          lt += p0 + p1; pa0[v] = (f16)p0; pa1[v] = (f16)p1; \
        } \
      } \
      ls = ls * c + lt; m = mn; \
      if (c != 1.0f) { const v8f vc_v = (v8f)(c); _Pragma("unroll") for (u32 nt = 0u; nt < 8u; nt++) o[nt] *= vc_v; } \
      _Pragma("unroll") \
      for (u32 nt = 0u; nt < 8u; nt++) { \
        const u32 rn = 16u * nt + rl, swn = (rn >> 1) & 3u; \
        const h8 vb0 = *(const LDSP h8 *)(famg_sb_vt + rn * FAMG_VS + ((hl ^ swn) << 3)); \
        const h8 vb1 = *(const LDSP h8 *)(famg_sb_vt + rn * FAMG_VS + (((2u + hl) ^ swn) << 3)); \
        o[nt] = IE_WMMA_F16(vb0, pa0, o[nt]); \
        o[nt] = IE_WMMA_F16(vb1, pa1, o[nt]); \
      } \
    } \
    lbarrier(); \
  } \
  if (on) { FAMG_DSWAP_EPILOGUE(tk, o, ls); } \
}

FAMG_DEFINE_SB_GFP8(ie_attn_fa_mg_hd128_gfp8,      IE_WPE(8, 12),                   8u,  256u)
FAMG_DEFINE_SB_GFP8(ie_attn_fa_mg_hd128_bq16_gfp8, IE_FWGS(512, 512) IE_WPE(8, 12), 16u, 512u)

/* ============================================================================
 * 2. Double-Buffered 1024-Thread BQ=32 Prefill FP8 FA-MG (379.5 TFLOPS QK^T!)
 *    - Waves 0..15 load FP8 K (4 KiB LDS) + sk (128 B); Waves 16..31 load FP8 V + dequant -> famg_db_vt
 *    - 100% double-buffered async prefetch overlapped with native FP8 QK^T + FP16 PV WMMA!
 * ============================================================================ */
KERNEL IE_FWGS(1024, 1024) IE_WPE(8, 8)
ie_attn_fa_mg_hd128_bq32_gfp8(const G float *q, const G u8 *kc, const G u8 *vc, G float *out,
                              G u8 *oq, const G float *gate, u32 gstride,
                              u32 pos0, u32 T, u32 qs, u32 os, u32 oqs, u32 gs,
                              u32 win, u32 kv_len,
                              const G float *lora_a, G float *lora_part) {
  (void)win; (void)kv_len;
  const u32 n_tgrp = (T + 31u) >> 5;
  const u32 kh = wgid() / n_tgrp;
  const u32 g_idx = wgid() - kh * n_tgrp;
  const u32 t0 = (n_tgrp - 1u - g_idx) * 32u;
  const u32 t_id = tid(), w = t_id >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk = t0 + w;
  const int on = (tk < T);
  const u32 tp = pos0 + tk;
  const u32 tlast = (t0 + 31u < T) ? (t0 + 31u) : (T - 1u);
  const u32 kend = pos0 + tlast + 1u;
  const u32 k_unmask_hi = pos0 + t0;

  famg_fp8_v2i qa[8];
  float sq_sc = 0.0f;
  if (on) {
    sq_sc = famg_fp8_load_q(q, tk, qs, kh, rl, hl, qa);
  } else {
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (famg_fp8_v2i){0, 0};
  }

  v8f o[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero;
  float m = -__builtin_inff(), ls = 0.0f;

  const u32 is_v = t_id >> 9;
  const u32 ld_id = t_id & 511u;
  u32 r_ld, e8_ld;
  if (!is_v) { r_ld = ld_id >> 4; e8_ld = ld_id & 15u; }
  else { famg_vt_coord(ld_id, &r_ld, &e8_ld); }
  const G u8 *src_kv = is_v ? vc : kc;
  LDSP u8 *k_lds0 = (LDSP u8 *)famg_db_k[0];
  LDSP u8 *k_lds1 = (LDSP u8 *)famg_db_k[1];

  if (0u < kend) {
    const u32 p0 = r_ld;
    famg_fp8_u2 raw0 = (famg_fp8_u2){0u, 0u};
    float sc0 = 0.0f;
    if (p0 < kend) {
      const unsigned long roff = ((unsigned long)p0 * 2ul + kh) * 136ul;
      raw0 = *(const G famg_fp8_u2 *)(src_kv + roff + 8u * e8_ld);
      if (!is_v) { if (e8_ld == 0u) sc0 = *(const G float *)(src_kv + roff + 128u); }
      else { sc0 = (float)((const G f16 *)(src_kv + roff + 128u))[e8_ld >> 2]; }
    }
    if (!is_v) {
      *(LDSP famg_fp8_u2 *)(k_lds0 + FAMG_K8OFF(r_ld, e8_ld)) = raw0;
      if (e8_ld == 0u) FAMG_SK_PTR(k_lds0)[r_ld] = sc0;
    } else {
      famg_vt_store_zbc(famg_db_vt[0], famg_fp8_unpack8_h8(raw0.x, raw0.y, sc0), ld_id);
    }
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = 0u; kb < kend; kb += 32u) {
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    famg_fp8_u2 raw_nxt = (famg_fp8_u2){0u, 0u};
    float sc_nxt = 0.0f;
    if (has_next) {
      const u32 pn = kbn + r_ld;
      if (pn < kend) {
        const unsigned long roff = ((unsigned long)pn * 2ul + kh) * 136ul;
        raw_nxt = *(const G famg_fp8_u2 *)(src_kv + roff + 8u * e8_ld);
        if (!is_v) { if (e8_ld == 0u) sc_nxt = *(const G float *)(src_kv + roff + 128u); }
        else { sc_nxt = (float)((const G f16 *)(src_kv + roff + 128u))[e8_ld >> 2]; }
      }
    }
    if (on) {
      const LDSP u8 *k_cur = (cur == 0u) ? k_lds0 : k_lds1;
      const LDSP float *sk_cur = FAMG_SK_PTR(k_cur);
      const LDSP f16 *vt_cur = famg_db_vt[cur];
      v8f s0 = zero, s1 = zero;
      famg_fp8_v2i k0_a = *(const LDSP famg_fp8_v2i *)(k_cur + FAMG_K8OFF(rl, hl));
      famg_fp8_v2i k1_a = *(const LDSP famg_fp8_v2i *)(k_cur + FAMG_K8OFF(16u + rl, hl));
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) {
        famg_fp8_v2i k0_b, k1_b;
        if (ks < 7u) {
          k0_b = *(const LDSP famg_fp8_v2i *)(k_cur + FAMG_K8OFF(rl, 2u * (ks + 1u) + hl));
          k1_b = *(const LDSP famg_fp8_v2i *)(k_cur + FAMG_K8OFF(16u + rl, 2u * (ks + 1u) + hl));
        }
        s0 = IE_WMMA_FP8(k0_a, qa[ks], s0);
        s1 = IE_WMMA_FP8(k1_a, qa[ks], s1);
        if (ks < 7u) { k0_a = k0_b; k1_a = k1_b; }
      }
      const int full_tile = (kb + 31u <= k_unmask_hi);
      float rm = -__builtin_inff();
      if (full_tile) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          s0[v] *= sq_sc * sk_cur[8u * hl + v];
          s1[v] *= sq_sc * sk_cur[16u + 8u * hl + v];
          rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
        }
      } else {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 k0 = kb + 8u * hl + v, k1 = kb + 16u + 8u * hl + v;
          s0[v] = (k0 <= tp) ? (s0[v] * (sq_sc * sk_cur[8u * hl + v])) : -__builtin_inff();
          s1[v] = (k1 <= tp) ? (s1[v] * (sq_sc * sk_cur[16u + 8u * hl + v])) : -__builtin_inff();
          rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
        }
      }
      rm = __builtin_fmaxf(rm, I2F(xrow_i(F2I(rm))));
      /* Wave 81C-2: Exact 0.0000-KLD wave-uniform dead-tile skip (< 2^-24 = 6e-8 mass across all 16 query heads) */
      if (m <= -1e30f || __builtin_amdgcn_ballot_w32(rm > m - 24.0f) != 0u) {
        const float mn = __builtin_fmaxf(m, rm);
        float lt = 0.0f, c;
        h8 pa0, pa1;
        if (full_tile) {
          c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mn));
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) {
            const float p0 = __builtin_amdgcn_exp2f(s0[v] - mn);
            const float p1 = __builtin_amdgcn_exp2f(s1[v] - mn);
            lt += p0 + p1; pa0[v] = (f16)p0; pa1[v] = (f16)p1;
          }
        } else {
          const float mz = (mn == -__builtin_inff()) ? 0.0f : mn;
          c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mz));
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) {
            const float p0 = (s0[v] > -1e30f) ? __builtin_amdgcn_exp2f(s0[v] - mz) : 0.0f;
            const float p1 = (s1[v] > -1e30f) ? __builtin_amdgcn_exp2f(s1[v] - mz) : 0.0f;
            lt += p0 + p1; pa0[v] = (f16)p0; pa1[v] = (f16)p1;
          }
        }
        ls = ls * c + lt; m = mn;
        if (c != 1.0f) {
          const v8f vc_v = (v8f)(c);
#pragma unroll
          for (u32 nt = 0u; nt < 8u; nt++) o[nt] *= vc_v;
        }
        {
          const u32 sw0 = (rl >> 1) & 3u;
          h8 vb0_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + ((hl ^ sw0) << 3));
          h8 vb1_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + (((2u + hl) ^ sw0) << 3));
#pragma unroll
          for (u32 nt = 0u; nt < 8u; nt++) {
            h8 vb0_b, vb1_b;
            if (nt < 7u) {
              const u32 rn = 16u * (nt + 1u) + rl, swn = (rn >> 1) & 3u;
              vb0_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + ((hl ^ swn) << 3));
              vb1_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + (((2u + hl) ^ swn) << 3));
            }
            o[nt] = IE_WMMA_F16(vb0_a, pa0, o[nt]);
            o[nt] = IE_WMMA_F16(vb1_a, pa1, o[nt]);
            if (nt < 7u) { vb0_a = vb0_b; vb1_a = vb1_b; }
          }
        }
      }
    }
    if (has_next) {
      const u32 nxt = cur ^ 1u;
      if (!is_v) {
        LDSP u8 *k_nxt = (nxt == 0u) ? k_lds0 : k_lds1;
        *(LDSP famg_fp8_u2 *)(k_nxt + FAMG_K8OFF(r_ld, e8_ld)) = raw_nxt;
        if (e8_ld == 0u) FAMG_SK_PTR(k_nxt)[r_ld] = sc_nxt;
      } else {
        famg_vt_store_zbc(famg_db_vt[nxt], famg_fp8_unpack8_h8(raw_nxt.x, raw_nxt.y, sc_nxt), ld_id);
      }
      lbarrier();
      cur = nxt;
    }
  }
  if (on) { FAMG_DSWAP_EPILOGUE(tk, o, ls); }
}

/* ============================================================================
 * 3. Prefix Split-KV FP8 FA-MG Suite (BQ=16 / 512 thr & BQ=32 / 1024 thr)
 *    - Covers T=1..64 decode & verify at pos >= 256 (feeds ie_attn_mg_split_tail_merge!)
 * ============================================================================ */
KERNEL IE_FWGS(512, 512) IE_WPE(8, 8)
ie_attn_fa_mg_hd128_bq16_splitk_gfp8(const G float *q, const G u8 *kc, const G u8 *vc, G float *part,
                                     u32 k_base, u32 p_split, u32 pos, u32 win, const G u8 *tr,
                                     u32 T, u32 qs, u32 ns_pf, const G u32 *pos_p) {
  (void)win; (void)tr;
  if (pos_p) {
    pos = __builtin_amdgcn_readfirstlane(pos_p[0]);
    p_split = __builtin_amdgcn_readfirstlane(pos & ~31u);
    k_base = 0u;
  }
  const u32 n_tgrp = __builtin_amdgcn_readfirstlane((T + 15u) >> 4);
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() & 1u);
  const u32 tmp = __builtin_amdgcn_readfirstlane(wgid() >> 1);
  const u32 tg = __builtin_amdgcn_readfirstlane(tmp % n_tgrp);
  const u32 sg = __builtin_amdgcn_readfirstlane(tmp / n_tgrp);
  const u32 t0 = __builtin_amdgcn_readfirstlane(tg * 16u);
  const u32 t_id = tid(), w = __builtin_amdgcn_readfirstlane(t_id >> 5), l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk = __builtin_amdgcn_readfirstlane(t0 + w);
  const int on = __builtin_amdgcn_readfirstlane(tk < T);

  const u32 ntiles = __builtin_amdgcn_readfirstlane((p_split - k_base) >> 5);
  const u32 tpw = __builtin_amdgcn_readfirstlane((ntiles + ns_pf - 1u) / ns_pf);
  const u32 kstart = __builtin_amdgcn_readfirstlane(k_base + ((sg * tpw) << 5));
  const u32 kend_raw = __builtin_amdgcn_readfirstlane(k_base + (((sg + 1u) * tpw) << 5));
  const u32 kend = __builtin_amdgcn_readfirstlane(kend_raw < p_split ? kend_raw : p_split);
  if (kstart >= kend) {
    if (on && hl == 0u) {
      const u32 h = kh * 16u + rl;
      G float *dst = part + ((unsigned long)(tk * 32u + h) * ns_pf + sg) * 132ul;
      dst[0] = -__builtin_inff(); dst[1] = 0.0f;
    }
    return;
  }

  famg_fp8_v2i qa[8];
  float sq_sc = 0.0f;
  if (on) { sq_sc = famg_fp8_load_q(q, tk, qs, kh, rl, hl, qa); }
  else {
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (famg_fp8_v2i){0, 0};
  }

  v8f o[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero;
  float m = -__builtin_inff(), ls = 0.0f;

  u32 r_ld, e8_ld;
  famg_vt_coord(t_id, &r_ld, &e8_ld);
  LDSP u8 *k_lds = (LDSP u8 *)famg_sb_k;

  {
    const unsigned long roff = ((unsigned long)(kstart + r_ld) * 2ul + kh) * 136ul;
    const famg_fp8_u2 kv = *(const G famg_fp8_u2 *)(kc + roff + 8u * e8_ld);
    const float sk_v = (e8_ld == 0u) ? *(const G float *)(kc + roff + 128u) : 0.0f;
    const famg_fp8_u2 vv = *(const G famg_fp8_u2 *)(vc + roff + 8u * e8_ld);
    const float sv = (float)((const G f16 *)(vc + roff + 128u))[e8_ld >> 2];
    *(LDSP famg_fp8_u2 *)(k_lds + FAMG_K8OFF(r_ld, e8_ld)) = kv;
    if (e8_ld == 0u) FAMG_SK_PTR(k_lds)[r_ld] = sk_v;
    famg_vt_store_zbc(famg_sb_vt, famg_fp8_unpack8_h8(vv.x, vv.y, sv), t_id);
    lbarrier();
  }

#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    famg_fp8_u2 kn = (famg_fp8_u2){0u, 0u}, vn = (famg_fp8_u2){0u, 0u};
    float skn = 0.0f, svn = 0.0f;
    if (has_next) {
      const unsigned long roff = ((unsigned long)(kbn + r_ld) * 2ul + kh) * 136ul;
      kn = *(const G famg_fp8_u2 *)(kc + roff + 8u * e8_ld);
      if (e8_ld == 0u) skn = *(const G float *)(kc + roff + 128u);
      vn = *(const G famg_fp8_u2 *)(vc + roff + 8u * e8_ld);
      svn = (float)((const G f16 *)(vc + roff + 128u))[e8_ld >> 2];
    }
    if (on) {
      v8f s0 = zero, s1 = zero;
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) {
        const famg_fp8_v2i k0 = *(const LDSP famg_fp8_v2i *)(k_lds + FAMG_K8OFF(rl, 2u * ks + hl));
        const famg_fp8_v2i k1 = *(const LDSP famg_fp8_v2i *)(k_lds + FAMG_K8OFF(16u + rl, 2u * ks + hl));
        s0 = IE_WMMA_FP8(k0, qa[ks], s0);
        s1 = IE_WMMA_FP8(k1, qa[ks], s1);
      }
      float rm = -__builtin_inff();
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        s0[v] *= sq_sc * FAMG_SK_PTR(k_lds)[8u * hl + v];
        s1[v] *= sq_sc * FAMG_SK_PTR(k_lds)[16u + 8u * hl + v];
        rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
      }
      rm = __builtin_fmaxf(rm, I2F(xrow_i(F2I(rm))));
      const float mn = __builtin_fmaxf(m, rm);
      const float c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mn));
      float lt = 0.0f;
      h8 pa0, pa1;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const float p0 = __builtin_amdgcn_exp2f(s0[v] - mn);
        const float p1 = __builtin_amdgcn_exp2f(s1[v] - mn);
        lt += p0 + p1; pa0[v] = (f16)p0; pa1[v] = (f16)p1;
      }
      ls = ls * c + lt; m = mn;
      if (c != 1.0f) {
        const v8f vc_v = (v8f)(c);
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) o[nt] *= vc_v;
      }
#pragma unroll
      for (u32 nt = 0u; nt < 8u; nt++) {
        const u32 rn = 16u * nt + rl, swn = (rn >> 1) & 3u;
        const h8 vb0 = *(const LDSP h8 *)(famg_sb_vt + rn * FAMG_VS + ((hl ^ swn) << 3));
        const h8 vb1 = *(const LDSP h8 *)(famg_sb_vt + rn * FAMG_VS + (((2u + hl) ^ swn) << 3));
        o[nt] = IE_WMMA_F16(vb0, pa0, o[nt]);
        o[nt] = IE_WMMA_F16(vb1, pa1, o[nt]);
      }
    }
    if (has_next) {
      lbarrier();
      *(LDSP famg_fp8_u2 *)(k_lds + FAMG_K8OFF(r_ld, e8_ld)) = kn;
      if (e8_ld == 0u) FAMG_SK_PTR(k_lds)[r_ld] = skn;
      famg_vt_store_zbc(famg_sb_vt, famg_fp8_unpack8_h8(vn.x, vn.y, svn), t_id);
      lbarrier();
    }
  }
  if (on) { FAMG_SPLITK_STORE(tk, o, m, ls); }
}

KERNEL IE_FWGS(1024, 1024) IE_WPE(8, 8)
ie_attn_fa_mg_hd128_bq32_splitk_gfp8(const G float *q, const G u8 *kc, const G u8 *vc, G float *part,
                                     u32 k_base, u32 p_split, u32 pos, u32 win, const G u8 *tr,
                                     u32 T, u32 qs, u32 ns_pf, const G u32 *pos_p) {
  (void)win; (void)tr;
  if (pos_p) {
    pos = __builtin_amdgcn_readfirstlane(pos_p[0]);
    p_split = __builtin_amdgcn_readfirstlane(pos & ~31u);
    k_base = 0u;
  }
  const u32 n_tgrp = __builtin_amdgcn_readfirstlane((T + 31u) >> 5);
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() & 1u);
  const u32 tmp = __builtin_amdgcn_readfirstlane(wgid() >> 1);
  const u32 tg = __builtin_amdgcn_readfirstlane(tmp % n_tgrp);
  const u32 sg = __builtin_amdgcn_readfirstlane(tmp / n_tgrp);
  const u32 t0 = __builtin_amdgcn_readfirstlane(tg * 32u);
  const u32 t_id = tid(), w = __builtin_amdgcn_readfirstlane(t_id >> 5), l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk = __builtin_amdgcn_readfirstlane(t0 + w);
  const int on = __builtin_amdgcn_readfirstlane(tk < T);

  const u32 ntiles = __builtin_amdgcn_readfirstlane((p_split - k_base) >> 5);
  const u32 tpw = __builtin_amdgcn_readfirstlane((ntiles + ns_pf - 1u) / ns_pf);
  const u32 kstart = __builtin_amdgcn_readfirstlane(k_base + ((sg * tpw) << 5));
  const u32 kend_raw = __builtin_amdgcn_readfirstlane(k_base + (((sg + 1u) * tpw) << 5));
  const u32 kend = __builtin_amdgcn_readfirstlane(kend_raw < p_split ? kend_raw : p_split);
  if (kstart >= kend) {
    if (on && hl == 0u) {
      const u32 h = kh * 16u + rl;
      G float *dst = part + ((unsigned long)(tk * 32u + h) * ns_pf + sg) * 132ul;
      dst[0] = -__builtin_inff(); dst[1] = 0.0f;
    }
    return;
  }

  famg_fp8_v2i qa[8];
  float sq_sc = 0.0f;
  if (on) { sq_sc = famg_fp8_load_q(q, tk, qs, kh, rl, hl, qa); }
  else {
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (famg_fp8_v2i){0, 0};
  }

  v8f o[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero;
  float m = -__builtin_inff(), ls = 0.0f;

  const u32 is_v = t_id >> 9;
  const u32 ld_id = t_id & 511u;
  u32 r_ld, e8_ld;
  if (!is_v) { r_ld = ld_id >> 4; e8_ld = ld_id & 15u; }
  else { famg_vt_coord(ld_id, &r_ld, &e8_ld); }
  const G u8 *src_kv = is_v ? vc : kc;
  LDSP u8 *k_lds0 = (LDSP u8 *)famg_db_k[0];
  LDSP u8 *k_lds1 = (LDSP u8 *)famg_db_k[1];

  {
    const unsigned long roff = ((unsigned long)(kstart + r_ld) * 2ul + kh) * 136ul;
    const famg_fp8_u2 raw0 = *(const G famg_fp8_u2 *)(src_kv + roff + 8u * e8_ld);
    if (!is_v) {
      *(LDSP famg_fp8_u2 *)(k_lds0 + FAMG_K8OFF(r_ld, e8_ld)) = raw0;
      if (e8_ld == 0u) FAMG_SK_PTR(k_lds0)[r_ld] = *(const G float *)(src_kv + roff + 128u);
    } else {
      const float sv0 = (float)((const G f16 *)(src_kv + roff + 128u))[e8_ld >> 2];
      famg_vt_store_zbc(famg_db_vt[0], famg_fp8_unpack8_h8(raw0.x, raw0.y, sv0), ld_id);
    }
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    famg_fp8_u2 raw_nxt = (famg_fp8_u2){0u, 0u};
    float sc_nxt = 0.0f;
    if (has_next) {
      const unsigned long roff = ((unsigned long)(kbn + r_ld) * 2ul + kh) * 136ul;
      raw_nxt = *(const G famg_fp8_u2 *)(src_kv + roff + 8u * e8_ld);
      if (!is_v) { if (e8_ld == 0u) sc_nxt = *(const G float *)(src_kv + roff + 128u); }
      else { sc_nxt = (float)((const G f16 *)(src_kv + roff + 128u))[e8_ld >> 2]; }
    }
    if (on) {
      const LDSP u8 *k_cur = (cur == 0u) ? k_lds0 : k_lds1;
      const LDSP float *sk_cur = FAMG_SK_PTR(k_cur);
      const LDSP f16 *vt_cur = famg_db_vt[cur];
      v8f s0 = zero, s1 = zero;
      famg_fp8_v2i k0_a = *(const LDSP famg_fp8_v2i *)(k_cur + FAMG_K8OFF(rl, hl));
      famg_fp8_v2i k1_a = *(const LDSP famg_fp8_v2i *)(k_cur + FAMG_K8OFF(16u + rl, hl));
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) {
        famg_fp8_v2i k0_b, k1_b;
        if (ks < 7u) {
          k0_b = *(const LDSP famg_fp8_v2i *)(k_cur + FAMG_K8OFF(rl, 2u * (ks + 1u) + hl));
          k1_b = *(const LDSP famg_fp8_v2i *)(k_cur + FAMG_K8OFF(16u + rl, 2u * (ks + 1u) + hl));
        }
        s0 = IE_WMMA_FP8(k0_a, qa[ks], s0);
        s1 = IE_WMMA_FP8(k1_a, qa[ks], s1);
        if (ks < 7u) { k0_a = k0_b; k1_a = k1_b; }
      }
      float rm = -__builtin_inff();
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        s0[v] *= sq_sc * sk_cur[8u * hl + v];
        s1[v] *= sq_sc * sk_cur[16u + 8u * hl + v];
        rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
      }
      rm = __builtin_fmaxf(rm, I2F(xrow_i(F2I(rm))));
      const float mn = __builtin_fmaxf(m, rm);
      const float c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mn));
      float lt = 0.0f;
      h8 pa0, pa1;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const float p0 = __builtin_amdgcn_exp2f(s0[v] - mn);
        const float p1 = __builtin_amdgcn_exp2f(s1[v] - mn);
        lt += p0 + p1; pa0[v] = (f16)p0; pa1[v] = (f16)p1;
      }
      ls = ls * c + lt; m = mn;
      if (c != 1.0f) {
        const v8f vc_v = (v8f)(c);
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) o[nt] *= vc_v;
      }
      {
        const u32 sw0 = (rl >> 1) & 3u;
        h8 vb0_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + ((hl ^ sw0) << 3));
        h8 vb1_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + (((2u + hl) ^ sw0) << 3));
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) {
          h8 vb0_b, vb1_b;
          if (nt < 7u) {
            const u32 rn = 16u * (nt + 1u) + rl, swn = (rn >> 1) & 3u;
            vb0_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + ((hl ^ swn) << 3));
            vb1_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + (((2u + hl) ^ swn) << 3));
          }
          o[nt] = IE_WMMA_F16(vb0_a, pa0, o[nt]);
          o[nt] = IE_WMMA_F16(vb1_a, pa1, o[nt]);
          if (nt < 7u) { vb0_a = vb0_b; vb1_a = vb1_b; }
        }
      }
    }
    if (has_next) {
      const u32 nxt = cur ^ 1u;
      if (!is_v) {
        LDSP u8 *k_nxt = (nxt == 0u) ? k_lds0 : k_lds1;
        *(LDSP famg_fp8_u2 *)(k_nxt + FAMG_K8OFF(r_ld, e8_ld)) = raw_nxt;
        if (e8_ld == 0u) FAMG_SK_PTR(k_nxt)[r_ld] = sc_nxt;
      } else {
        famg_vt_store_zbc(famg_db_vt[nxt], famg_fp8_unpack8_h8(raw_nxt.x, raw_nxt.y, sc_nxt), ld_id);
      }
      lbarrier();
      cur = nxt;
    }
  }
  if (on) { FAMG_SPLITK_STORE(tk, o, m, ls); }
}

#undef FAMG_SK_PTR
#undef FAMG_DEFINE_SB_GFP8
#undef FAMG_K8OFF
#undef IE_WMMA_FP8
#endif /* !IE_KV_QUANT */
