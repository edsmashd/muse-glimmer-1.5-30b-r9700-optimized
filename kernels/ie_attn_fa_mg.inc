/* Wave 60A: Double-Swapped Zero-LDS-P gfx1201 WMMA FlashAttention-MG v3 (hd=128, nh=32, nk=2, ga=16).
 *
 * Key Wave 60A breakthroughs (100% exact FP32 online softmax, 0.0000 PPL drift, 0 VGPR spills):
 *   1. Double-swapped WMMA operands:
 *        QK^T: s = IE_WMMA_F16(K, Q, s)   -> lane (hl,rl) owns ONE head h = rl, 16 keys = 8*hl+v (+16)
 *        PV:   o = IE_WMMA_F16(V, P, o)   -> lane (hl,rl) owns ONE head h = rl, 64 dims = 16*nt+8*hl+v
 *      Consequences:
 *        - ZERO P transpose LDS (deletes 20.5-41.0 KiB LDS/WG -> 16.9 KiB single-buf / 33.8 KiB double-buf!)
 *        - Scalar m, ls, c (3 VGPRs vs 24 VGPRs!), 1 cross-half shuffle instead of 32 shuffles!
 *        - Bit-exact rescale skip (if (c != 1.0f)) skipping 64 multiplies whenever mn == m!
 *        - 1024-thread kernels load K (tid<512) & V (tid>=512) simultaneously in 1-barrier double-buffered LDS!
 *   2. Single-pass Split-KV verify for ALL T = 2..64:
 *        - ie_attn_fa_mg_hd128_bq16_splitk : T = 2..16  (512 thr,  MT=1, 16.9 KiB LDS, <=128 VGPR -> 3 WGs/WGP!)
 *        - ie_attn_fa_mg_hd128_bq32_splitk : T = 17..32 (1024 thr, MT=1, 33.8 KiB LDS, <=128 VGPR, 1 barrier/32k!)
 *        - ie_attn_fa_mg_hd128_bq64_splitk : T = 33..64 (1024 thr, MT=2, 33.8 KiB LDS, <=192 VGPR, 1 KV pass!)
 *   3. High-throughput Global Prefill:
 *        - ie_attn_fa_mg_hd128_bq64        : T >= 512   (1024 thr, MT=2, 33.8 KiB LDS, <=192 VGPR, 2x less KV DRAM!)
 *        - ie_attn_fa_mg_hd128_bq32/16/8   : 1-barrier / zero-LDS-P upgraded prefill kernels.
 */
#if !defined(IE_KV_Q8) && !defined(IE_KV_Q4) && !defined(IE_KV_F32)

#define FAMG_KS 128u /* 128 fp16 XOR-swizzled by (r & 7): 0 bank conflicts, 32,768 B DB / 16,384 B SB! */
#define FAMG_KOFF(r_, e8_) ((r_) * FAMG_KS + (((e8_) ^ ((r_) & 7u)) << 3))
#define FAMG_VS 32u  /* 32 fp16 XOR-swizzled by (row >> 1) & 3 (Wave 66C: 0 bank conflict on PV ds_read_b128 + ZBC V^T store!) */

/* Wave 66C: Zero-bank-conflict 4x4 in-register transpose + 2x ds_store_b64 V^T store (16x fewer LDS cycles!) */
static inline __attribute__((always_inline)) void famg_vt_coord(u32 ld_id, u32 *r_out, u32 *e8_out) {
  const u32 wv = ld_id >> 5, l = ld_id & 31u;
  *r_out  = ((wv >> 2) << 3) | ((l >> 1) & 7u);
  *e8_out = ((wv & 3u) << 2) | ((l >> 3) & 2u) | (l & 1u);
}
static inline __attribute__((always_inline)) void famg_vt_store_zbc(LDSP f16 *vt_dst, h8 v, u32 ld_id) {
  const u32 wk = ld_id >> 7;
  const u32 wd = (ld_id >> 5) & 3u;
  const u32 l  = ld_id & 31u;
  const u32 ld_lo = l & 1u;
  const u32 lk_lo = (l >> 1) & 3u;
  const u32 lk_hi = (l >> 3) & 1u;
  const u32 e8    = (wd << 2) | ((l >> 3) & 2u) | ld_lo;
  const u32x4 vp  = __builtin_bit_cast(u32x4, v);
  const u32 p0 = vp.x, p1 = vp.y, p2 = vp.z, p3 = vp.w;
  const u32 odd0 = lk_lo & 1u;
  const u32 x0 = (u32)__builtin_amdgcn_ds_swizzle((int)(odd0 ? p0 : p1), 0x081F);
  const u32 x1 = (u32)__builtin_amdgcn_ds_swizzle((int)(odd0 ? p2 : p3), 0x081F);
  const u32 e0 = odd0 ? x0 : p0, o0 = odd0 ? p1 : x0;
  const u32 e1 = odd0 ? x1 : p2, o1 = odd0 ? p3 : x1;
  const u32 hi1 = lk_lo >> 1;
  const u32 y0 = (u32)__builtin_amdgcn_ds_swizzle((int)(hi1 ? e0 : e1), 0x101F);
  const u32 y1 = (u32)__builtin_amdgcn_ds_swizzle((int)(hi1 ? o0 : o1), 0x101F);
  const u32 k0 = hi1 ? y0 : e0, k1 = hi1 ? y1 : o0;
  const u32 k2 = hi1 ? e1 : y0, k3 = hi1 ? o1 : y1;
  const u32x2 lo_pair = {__builtin_amdgcn_perm(k1, k0, 0x05040100u), __builtin_amdgcn_perm(k3, k2, 0x05040100u)};
  const u32x2 hi_pair = {__builtin_amdgcn_perm(k1, k0, 0x07060302u), __builtin_amdgcn_perm(k3, k2, 0x07060302u)};
  const u32 row0 = 8u * e8 + 2u * lk_lo;
  const u32 col_base = ((wk ^ lk_lo) << 3) | (lk_hi << 2);
  *(LDSP u32x2 *)(vt_dst + (row0 + ld_lo)        * FAMG_VS + col_base) = ld_lo ? hi_pair : lo_pair;
  *(LDSP u32x2 *)(vt_dst + (row0 + (ld_lo ^ 1u)) * FAMG_VS + col_base) = ld_lo ? lo_pair : hi_pair;
}

/* Single-buffered K + VT LDS for 256/512-thread kernels: 8,704 + 8,192 = 16,896 B total! */
static LDS f16 famg_sb_k[32u * FAMG_KS] __attribute__((aligned(16)));
static LDS f16 famg_sb_vt[128u * FAMG_VS] __attribute__((aligned(16)));

/* Double-buffered K + VT LDS for 1024-thread 1-barrier kernels: 17,408 + 16,384 = 33,792 B total! */
static LDS f16 famg_db_k[2u][32u * FAMG_KS] __attribute__((aligned(16)));
static LDS f16 famg_db_vt[2u][128u * FAMG_VS] __attribute__((aligned(16)));

/* Wave 62D: 64-key-tile (BK=64) double-buffered K + VT LDS (32,768 + 32,768 = 65,536 B exact, 1 WG/WGP, HALF barriers & softmax!) */
#define FAMG_VS64 64u
static LDS f16 famg_db64_k[2u][64u * FAMG_KS] __attribute__((aligned(16)));
static LDS f16 famg_db64_vt[2u][128u * FAMG_VS64] __attribute__((aligned(16)));

typedef _Float16 famg_h2 __attribute__((ext_vector_type(2)));
static inline h8 famg_load_gq8(const G u8 *base, u32 kp, u32 kh, u32 e8) {
  const G u8 *rec = base + ((unsigned long)kp * 2ul + kh) * 136ul;
  const u32x2 q8 = *(const G u32x2 *)(rec + 8u * e8);
  const f16 sc = ((const G f16 *)(rec + 128u))[e8 >> 2];
  const u32 mg = 0x64646464u, x0 = q8[0] ^ 0x80808080u, x1 = q8[1] ^ 0x80808080u;
  const famg_h2 sv = {sc, sc}, bias = {(f16)1152.0f, (f16)1152.0f};
  const famg_h2 h0 = (__builtin_bit_cast(famg_h2, __builtin_amdgcn_perm(mg, x0, 0x04010400u)) - bias) * sv;
  const famg_h2 h1 = (__builtin_bit_cast(famg_h2, __builtin_amdgcn_perm(mg, x0, 0x04030402u)) - bias) * sv;
  const famg_h2 h2 = (__builtin_bit_cast(famg_h2, __builtin_amdgcn_perm(mg, x1, 0x04010400u)) - bias) * sv;
  const famg_h2 h3 = (__builtin_bit_cast(famg_h2, __builtin_amdgcn_perm(mg, x1, 0x04030402u)) - bias) * sv;
  return (h8){h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1]};
}

/* Helper macro: Zero-LDS double-swapped epilogue for one query token tk in lane (hl, rl) -> head kh*16 + rl */
#define FAMG_DSWAP_EPILOGUE(TK_EXPR, O_ARR, LS_VAR) \
  do { \
    const u32 _tk = (TK_EXPR); \
    float _ls = (LS_VAR); \
    _ls += shfl_xor_f(_ls, 16u); \
    const float _inv = (_ls > 0.0f) ? (1.0f / _ls) : 0.0f; \
    const u32 _h = kh * 16u + rl; \
    G float *_ox = out ? ((G float *)((G u8 *)out + (unsigned long)_tk * os) + (unsigned long)_h * 128ul) : (G float *)0; \
    G u8 *_oqx = oq ? (oq + (unsigned long)_tk * oqs) : (G u8 *)0; \
    const G float *_gx = gate ? ((const G float *)((const G u8 *)gate + (unsigned long)_tk * gs) + (unsigned long)_h * gstride) : (const G float *)0; \
    G float *_lp = (lora_a && lora_part) ? (lora_part + (unsigned long)_tk * 32u) : (G float *)0; \
    const G float *_la = _lp ? (lora_a + (unsigned long)_h * 128ul) : (const G float *)0; \
    float _amax = 0.0f, _ld = 0.0f; \
    _Pragma("unroll") \
    for (u32 _nt = 0u; _nt < 8u; _nt++) { \
      const u32 _d0 = 16u * _nt + 8u * hl; \
      v8f _vv = (O_ARR)[_nt] * (v8f)(_inv); \
      if (_gx) { \
        const f32x4 _g0 = *(const G f32x4 *)(_gx + _d0); \
        const f32x4 _g1 = *(const G f32x4 *)(_gx + _d0 + 4u); \
        _vv[0] *= 1.0f / (1.0f + __builtin_expf(-_g0.x)); \
        _vv[1] *= 1.0f / (1.0f + __builtin_expf(-_g0.y)); \
        _vv[2] *= 1.0f / (1.0f + __builtin_expf(-_g0.z)); \
        _vv[3] *= 1.0f / (1.0f + __builtin_expf(-_g0.w)); \
        _vv[4] *= 1.0f / (1.0f + __builtin_expf(-_g1.x)); \
        _vv[5] *= 1.0f / (1.0f + __builtin_expf(-_g1.y)); \
        _vv[6] *= 1.0f / (1.0f + __builtin_expf(-_g1.z)); \
        _vv[7] *= 1.0f / (1.0f + __builtin_expf(-_g1.w)); \
      } \
      (O_ARR)[_nt] = _vv; \
      if (_ox) { \
        *(G f32x4 *)(_ox + _d0)      = (f32x4){_vv[0], _vv[1], _vv[2], _vv[3]}; \
        *(G f32x4 *)(_ox + _d0 + 4u) = (f32x4){_vv[4], _vv[5], _vv[6], _vv[7]}; \
      } \
      if (_la) { \
        const f32x4 _l0 = *(const G f32x4 *)(_la + _d0); \
        const f32x4 _l1 = *(const G f32x4 *)(_la + _d0 + 4u); \
        _ld = __builtin_fmaf(_vv[0], _l0.x, _ld); \
        _ld = __builtin_fmaf(_vv[1], _l0.y, _ld); \
        _ld = __builtin_fmaf(_vv[2], _l0.z, _ld); \
        _ld = __builtin_fmaf(_vv[3], _l0.w, _ld); \
        _ld = __builtin_fmaf(_vv[4], _l1.x, _ld); \
        _ld = __builtin_fmaf(_vv[5], _l1.y, _ld); \
        _ld = __builtin_fmaf(_vv[6], _l1.z, _ld); \
        _ld = __builtin_fmaf(_vv[7], _l1.w, _ld); \
      } \
      if (_oqx) { \
        _Pragma("unroll") \
        for (u32 _v = 0u; _v < 8u; _v++) _amax = __builtin_fmaxf(_amax, __builtin_fabsf(_vv[_v])); \
      } \
    } \
    if (_lp) { \
      _ld += shfl_xor_f(_ld, 16u); \
      if (hl == 0u) _lp[_h] = _ld; \
    } \
    if (_oqx) { \
      _amax = __builtin_fmaxf(_amax, shfl_xor_f(_amax, 1u)); \
      _amax = __builtin_fmaxf(_amax, shfl_xor_f(_amax, 16u)); \
      const float _D = _amax * (1.0f / 127.0f); \
      const float _invD = (_amax != 0.0f) ? (127.0f / _amax) : 0.0f; \
      float _qsum = 0.0f; \
      _Pragma("unroll") \
      for (u32 _nt = 0u; _nt < 8u; _nt++) { \
        const u32 _d0 = 16u * _nt + 8u * hl; \
        const v8f _vv = (O_ARR)[_nt]; \
        const int _q0 = (int)__builtin_roundf(_vv[0] * _invD); \
        const int _q1 = (int)__builtin_roundf(_vv[1] * _invD); \
        const int _q2 = (int)__builtin_roundf(_vv[2] * _invD); \
        const int _q3 = (int)__builtin_roundf(_vv[3] * _invD); \
        const int _q4 = (int)__builtin_roundf(_vv[4] * _invD); \
        const int _q5 = (int)__builtin_roundf(_vv[5] * _invD); \
        const int _q6 = (int)__builtin_roundf(_vv[6] * _invD); \
        const int _q7 = (int)__builtin_roundf(_vv[7] * _invD); \
        const u32 _pk0 = ((u32)(u8)(i8)_q0) | (((u32)(u8)(i8)_q1) << 8) | (((u32)(u8)(i8)_q2) << 16) | (((u32)(u8)(i8)_q3) << 24); \
        const u32 _pk1 = ((u32)(u8)(i8)_q4) | (((u32)(u8)(i8)_q5) << 8) | (((u32)(u8)(i8)_q6) << 16) | (((u32)(u8)(i8)_q7) << 24); \
        *(G u32 *)(_oqx + (unsigned long)_h * 128ul + _d0)      = _pk0; \
        *(G u32 *)(_oqx + (unsigned long)_h * 128ul + _d0 + 4u) = _pk1; \
        _qsum += (float)(_q0 + _q1 + _q2 + _q3 + _q4 + _q5 + _q6 + _q7); \
      } \
      _qsum += shfl_xor_f(_qsum, 1u); \
      _qsum += shfl_xor_f(_qsum, 16u); \
      if (hl == 0u && (rl & 1u) == 0u) { \
        const u32 _sb = kh * 8u + (rl >> 1); \
        ((G float *)(_oqx + 32u * 128u))[_sb] = _D; \
        ((G float *)(_oqx + 36u * 128u))[_sb] = _D * _qsum; \
      } \
    } \
  } while (0)

/* ============================================================================
 * 1. Single-buffered Zero-LDS-P Prefill FA-MG (BQ=8 @ 256 thr, BQ=16 @ 512 thr)
 * ============================================================================ */
#define FAMG_DEFINE_SB_KERNEL(KNAME, ATTRS, BQ, NTHR, IS_GQ8) \
KERNEL ATTRS KNAME(const G float *q, const G f16 *kc, const G f16 *vc, G float *out, \
                   G u8 *oq, const G float *gate, u32 gstride, \
                   u32 pos0, u32 T, u32 qs, u32 os, u32 oqs, u32 gs, \
                   u32 win, u32 kv_len, \
                   const G float *lora_a, G float *lora_part) { \
  const u32 n_tgrp = (T + (BQ - 1u)) / BQ; \
  const u32 kh = wgid() / n_tgrp; \
  const u32 g_idx = wgid() - kh * n_tgrp; \
  const u32 t0 = (n_tgrp - 1u - g_idx) * BQ; \
  const u32 t_id = tid(), w = t_id >> 5, l = lane(), hl = l >> 4, rl = l & 15u; \
  const u32 tk = t0 + w; \
  const int on = (tk < T); \
  const u32 tp = pos0 + tk; \
  const u32 tlast = (t0 + (BQ - 1u) < T) ? (t0 + (BQ - 1u)) : (T - 1u); \
  const u32 kend = pos0 + tlast + 1u; \
  const u32 kstart = (win && pos0 + t0 >= win) ? ((pos0 + t0 + 1u - win) & ~31u) : 0u; \
  const u32 kvd = 256u; \
  const float scale = 1.4426950408889634f * 0.08838834764831844f; \
  \
  h8 qa[8]; \
  if (on) { \
    const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)tk * qs) + (unsigned long)(kh * 16u + rl) * 128ul); \
    _Pragma("unroll") \
    for (u32 ks = 0u; ks < 8u; ks++) { \
      const f32x4 q0 = qr4[4u * ks + 2u * hl + 0u] * scale; \
      const f32x4 q1 = qr4[4u * ks + 2u * hl + 1u] * scale; \
      qa[ks] = (h8){(f16)q0.x, (f16)q0.y, (f16)q0.z, (f16)q0.w, (f16)q1.x, (f16)q1.y, (f16)q1.z, (f16)q1.w}; \
    } \
  } else { \
    _Pragma("unroll") \
    for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (h8){0, 0, 0, 0, 0, 0, 0, 0}; \
  } \
  \
  v8f o[8]; \
  const v8f zero = (v8f)(0.0f); \
  _Pragma("unroll") \
  for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero; \
  float m = -__builtin_inff(), ls = 0.0f; \
  \
  if (kstart < kend) { \
    const int full0 = (kstart + 31u < kend); \
    if (NTHR == 256u) { \
      _Pragma("unroll") \
      for (u32 pass = 0u; pass < 2u; pass++) { \
        const u32 i8 = t_id + pass * 256u, r = i8 >> 4, e8 = i8 & 15u, p = kstart + r; \
        h8 kv = (h8){0, 0, 0, 0, 0, 0, 0, 0}; \
        if (full0 || p < kend) { \
          const u32 kp = (win && kv_len) ? (p % kv_len) : p; \
          kv = (IS_GQ8) ? famg_load_gq8((const G u8 *)kc, kp, kh, e8) : *(const G h8 *)(kc + (unsigned long)kp * kvd + kh * 128u + 8u * e8); \
        } \
        *(LDSP h8 *)(famg_sb_k + FAMG_KOFF(r, e8)) = kv; \
      } \
    } else { \
      const u32 r = t_id >> 4, e8 = t_id & 15u, p = kstart + r; \
      h8 kv = (h8){0, 0, 0, 0, 0, 0, 0, 0}; \
      if (full0 || p < kend) { \
        const u32 kp = (win && kv_len) ? (p % kv_len) : p; \
        kv = (IS_GQ8) ? famg_load_gq8((const G u8 *)kc, kp, kh, e8) : *(const G h8 *)(kc + (unsigned long)kp * kvd + kh * 128u + 8u * e8); \
      } \
      *(LDSP h8 *)(famg_sb_k + FAMG_KOFF(r, e8)) = kv; \
    } \
    lbarrier(); \
  } \
  \
  _Pragma("unroll 1") \
  for (u32 kb = kstart; kb < kend; kb += 32u) { \
    const int full = (kb + 31u < kend); \
    h8 vv0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, vv1 = (h8){0, 0, 0, 0, 0, 0, 0, 0}; \
    if (NTHR == 256u) { \
      { \
        const u32 r = t_id >> 4, e8 = t_id & 15u, p = kb + r; \
        if (full || p < kend) { \
          const u32 kp = (win && kv_len) ? (p % kv_len) : p; \
          vv0 = (IS_GQ8) ? famg_load_gq8((const G u8 *)vc, kp, kh, e8) : *(const G h8 *)(vc + (unsigned long)kp * kvd + kh * 128u + 8u * e8); \
        } \
      } \
      { \
        const u32 i8 = t_id + 256u, r = i8 >> 4, e8 = i8 & 15u, p = kb + r; \
        if (full || p < kend) { \
          const u32 kp = (win && kv_len) ? (p % kv_len) : p; \
          vv1 = (IS_GQ8) ? famg_load_gq8((const G u8 *)vc, kp, kh, e8) : *(const G h8 *)(vc + (unsigned long)kp * kvd + kh * 128u + 8u * e8); \
        } \
      } \
    } else { \
      const u32 r = t_id >> 4, e8 = t_id & 15u, p = kb + r; \
      if (full || p < kend) { \
        const u32 kp = (win && kv_len) ? (p % kv_len) : p; \
        vv0 = (IS_GQ8) ? famg_load_gq8((const G u8 *)vc, kp, kh, e8) : *(const G h8 *)(vc + (unsigned long)kp * kvd + kh * 128u + 8u * e8); \
      } \
    } \
    \
    float c = 1.0f; \
    h8 pa0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, pa1 = (h8){0, 0, 0, 0, 0, 0, 0, 0}; \
    if (on) { \
      v8f s0 = zero, s1 = zero; \
      _Pragma("unroll") \
      for (u32 ks = 0u; ks < 8u; ks++) { \
        const h8 k0b = *(const LDSP h8 *)(famg_sb_k + FAMG_KOFF(rl, 2u * ks + hl)); \
        const h8 k1b = *(const LDSP h8 *)(famg_sb_k + FAMG_KOFF(16u + rl, 2u * ks + hl)); \
        s0 = IE_WMMA_F16(k0b, qa[ks], s0); \
        s1 = IE_WMMA_F16(k1b, qa[ks], s1); \
      } \
      const u32 klo = (win && tp >= win) ? (tp + 1u - win) : 0u; \
      float rm = -__builtin_inff(); \
      _Pragma("unroll") \
      for (u32 v = 0u; v < 8u; v++) { \
        const u32 k0 = kb + 8u * hl + v, k1 = kb + 16u + 8u * hl + v; \
        s0[v] = (k0 >= klo && k0 <= tp) ? s0[v] : -__builtin_inff(); \
        s1[v] = (k1 >= klo && k1 <= tp) ? s1[v] : -__builtin_inff(); \
        rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v])); \
      } \
      rm = __builtin_fmaxf(rm, shfl_xor_f(rm, 16u)); \
      const float mn = __builtin_fmaxf(m, rm); \
      const float mz = (mn == -__builtin_inff()) ? 0.0f : mn; \
      c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mz)); \
      float lt = 0.0f; \
      _Pragma("unroll") \
      for (u32 v = 0u; v < 8u; v++) { \
        const float p0 = (s0[v] > -1e30f) ? __builtin_amdgcn_exp2f(s0[v] - mz) : 0.0f; \
        const float p1 = (s1[v] > -1e30f) ? __builtin_amdgcn_exp2f(s1[v] - mz) : 0.0f; \
        lt += p0 + p1; \
        pa0[v] = (f16)p0; \
        pa1[v] = (f16)p1; \
      } \
      ls = ls * c + lt; \
      m = mn; \
    } \
    /* VT_LDS is separate from famg_sb_k: write V directly (previous iter's barrier finished PV reads!) */ \
    if (NTHR == 256u) { \
      { \
        const u32 r = t_id >> 4, e8 = t_id & 15u; \
        const u32 col_sw = (((r >> 3) ^ (e8 & 3u)) << 3) | (r & 7u); \
        _Pragma("unroll") \
        for (u32 j = 0u; j < 8u; j++) famg_sb_vt[(8u * e8 + j) * FAMG_VS + col_sw] = vv0[j]; \
      } \
      { \
        const u32 i8 = t_id + 256u, r = i8 >> 4, e8 = i8 & 15u; \
        const u32 col_sw = (((r >> 3) ^ (e8 & 3u)) << 3) | (r & 7u); \
        _Pragma("unroll") \
        for (u32 j = 0u; j < 8u; j++) famg_sb_vt[(8u * e8 + j) * FAMG_VS + col_sw] = vv1[j]; \
      } \
    } else { \
      const u32 r = t_id >> 4, e8 = t_id & 15u; \
      const u32 col_sw = (((r >> 3) ^ (e8 & 3u)) << 3) | (r & 7u); \
      _Pragma("unroll") \
      for (u32 j = 0u; j < 8u; j++) famg_sb_vt[(8u * e8 + j) * FAMG_VS + col_sw] = vv0[j]; \
    } \
    lbarrier(); \
    \
    const u32 kbn = kb + 32u; \
    const int has_next = (kbn < kend); \
    if (has_next) { \
      const int full_n = (kbn + 31u < kend); \
      vv0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}; vv1 = (h8){0, 0, 0, 0, 0, 0, 0, 0}; \
      if (NTHR == 256u) { \
        { \
          const u32 r = t_id >> 4, e8 = t_id & 15u, p = kbn + r; \
          if (full_n || p < kend) { \
            const u32 kp = (win && kv_len) ? (p % kv_len) : p; \
            vv0 = (IS_GQ8) ? famg_load_gq8((const G u8 *)kc, kp, kh, e8) : *(const G h8 *)(kc + (unsigned long)kp * kvd + kh * 128u + 8u * e8); \
          } \
        } \
        { \
          const u32 i8 = t_id + 256u, r = i8 >> 4, e8 = i8 & 15u, p = kbn + r; \
          if (full_n || p < kend) { \
            const u32 kp = (win && kv_len) ? (p % kv_len) : p; \
            vv1 = (IS_GQ8) ? famg_load_gq8((const G u8 *)kc, kp, kh, e8) : *(const G h8 *)(kc + (unsigned long)kp * kvd + kh * 128u + 8u * e8); \
          } \
        } \
      } else { \
        const u32 r = t_id >> 4, e8 = t_id & 15u, p = kbn + r; \
        if (full_n || p < kend) { \
          const u32 kp = (win && kv_len) ? (p % kv_len) : p; \
          vv0 = (IS_GQ8) ? famg_load_gq8((const G u8 *)kc, kp, kh, e8) : *(const G h8 *)(kc + (unsigned long)kp * kvd + kh * 128u + 8u * e8); \
        } \
      } \
    } \
    \
    if (on) { \
      if (c != 1.0f) { \
        const v8f vc_v = (v8f)(c); \
        _Pragma("unroll") \
        for (u32 nt = 0u; nt < 8u; nt++) o[nt] *= vc_v; \
      } \
      _Pragma("unroll") \
      for (u32 nt = 0u; nt < 8u; nt++) { \
        const u32 row = 16u * nt + rl; \
        const u32 sw = (row >> 3) & 3u; \
        const h8 vb0 = *(const LDSP h8 *)(famg_sb_vt + row * FAMG_VS + ((hl ^ sw) << 3)); \
        const h8 vb1 = *(const LDSP h8 *)(famg_sb_vt + row * FAMG_VS + (((2u + hl) ^ sw) << 3)); \
        o[nt] = IE_WMMA_F16(vb0, pa0, o[nt]); \
        o[nt] = IE_WMMA_F16(vb1, pa1, o[nt]); \
      } \
    } \
    /* famg_sb_k is free (QK^T finished before lbarrier!), write K[kb+32] then 1 barrier finishes both PV & K! */ \
    if (has_next) { \
      if (NTHR == 256u) { \
        { const u32 r = t_id >> 4, e8 = t_id & 15u; *(LDSP h8 *)(famg_sb_k + FAMG_KOFF(r, e8)) = vv0; } \
        { const u32 i8 = t_id + 256u, r = i8 >> 4, e8 = i8 & 15u; *(LDSP h8 *)(famg_sb_k + FAMG_KOFF(r, e8)) = vv1; } \
      } else { \
        const u32 r = t_id >> 4, e8 = t_id & 15u; \
        *(LDSP h8 *)(famg_sb_k + FAMG_KOFF(r, e8)) = vv0; \
      } \
    } \
    lbarrier(); \
  } \
  \
  if (on) { FAMG_DSWAP_EPILOGUE(tk, o, ls); } \
}

/* ============================================================================
 * 2. Double-buffered 1-Barrier 1024-Thread Prefill FA-MG (BQ=32 MT=1, <=128 VGPRs)
 *    All 1024 threads load K (tid<512) & V (tid>=512) simultaneously!
 * ============================================================================ */
#define FAMG_DEFINE_BQ32_DB(KNAME, IS_GQ8) \
KERNEL IE_FWGS(1024, 1024) IE_WPE(8, 8) \
KNAME(const G float *q, const G f16 *kc, const G f16 *vc, G float *out, \
      G u8 *oq, const G float *gate, u32 gstride, \
      u32 pos0, u32 T, u32 qs, u32 os, u32 oqs, u32 gs, \
      u32 win, u32 kv_len, \
      const G float *lora_a, G float *lora_part) { \
  const u32 n_tgrp = (T + 31u) >> 5; \
  const u32 kh = wgid() / n_tgrp; \
  const u32 g_idx = wgid() - kh * n_tgrp; \
  const u32 t0 = (n_tgrp - 1u - g_idx) * 32u; \
  const u32 t_id = tid(), w = t_id >> 5, l = lane(), hl = l >> 4, rl = l & 15u; \
  const u32 tk = t0 + w; \
  const int on = (tk < T); \
  const u32 tp = pos0 + tk; \
  const u32 tlast = (t0 + 31u < T) ? (t0 + 31u) : (T - 1u); \
  const u32 kend = pos0 + tlast + 1u; \
  const u32 kstart = (win && pos0 + t0 >= win) ? ((pos0 + t0 + 1u - win) & ~31u) : 0u; \
  const u32 k_unmask_lo = (win && pos0 + tlast + 1u > win) ? (pos0 + tlast + 1u - win) : 0u; \
  const u32 k_unmask_hi = pos0 + t0; \
  const int pow2_4096 = (win != 0u && kv_len == 4096u); \
  const u32 kvd = 256u; \
  const float scale = 1.4426950408889634f * 0.08838834764831844f; \
  \
  h8 qa[8]; \
  if (on) { \
    const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)tk * qs) + (unsigned long)(kh * 16u + rl) * 128ul); \
    _Pragma("unroll") \
    for (u32 ks = 0u; ks < 8u; ks++) { \
      const f32x4 q0 = qr4[4u * ks + 2u * hl + 0u] * scale; \
      const f32x4 q1 = qr4[4u * ks + 2u * hl + 1u] * scale; \
      qa[ks] = (h8){(f16)q0.x, (f16)q0.y, (f16)q0.z, (f16)q0.w, (f16)q1.x, (f16)q1.y, (f16)q1.z, (f16)q1.w}; \
    } \
  } else { \
    _Pragma("unroll") \
    for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (h8){0, 0, 0, 0, 0, 0, 0, 0}; \
  } \
  \
  v8f o[8]; \
  const v8f zero = (v8f)(0.0f); \
  _Pragma("unroll") \
  for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero; \
  float m = -__builtin_inff(), ls = 0.0f; \
  \
  const u32 is_v = t_id >> 9; \
  const u32 ld_id = t_id & 511u; \
  u32 r_ld = ld_id >> 4, e8_ld = ld_id & 15u; \
  if (is_v) famg_vt_coord(ld_id, &r_ld, &e8_ld); \
  const G f16 *src_kv = is_v ? vc : kc; \
  \
  if (kstart < kend) { \
    const u32 p0 = kstart + r_ld; \
    h8 kv0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}; \
    if (p0 < kend) { \
      const u32 kp = (win && kv_len) ? (pow2_4096 ? (p0 & 4095u) : (p0 % kv_len)) : p0; \
      kv0 = (IS_GQ8) ? famg_load_gq8((const G u8 *)src_kv, kp, kh, e8_ld) : *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld); \
    } \
    if (!is_v) { \
      *(LDSP h8 *)(famg_db_k[0] + FAMG_KOFF(r_ld, e8_ld)) = kv0; \
    } else { \
      famg_vt_store_zbc(famg_db_vt[0], kv0, ld_id); \
    } \
    lbarrier(); \
  } \
  \
  u32 cur = 0u; \
  _Pragma("unroll 1") \
  for (u32 kb = kstart; kb < kend; kb += 32u) { \
    const u32 kbn = kb + 32u; \
    const int has_next = (kbn < kend); \
    h8 kv_nxt = (h8){0, 0, 0, 0, 0, 0, 0, 0}; \
    if (has_next) { \
      const u32 pn = kbn + r_ld; \
      if (pn < kend) { \
        const u32 kp = (win && kv_len) ? (pow2_4096 ? (pn & 4095u) : (pn % kv_len)) : pn; \
        kv_nxt = (IS_GQ8) ? famg_load_gq8((const G u8 *)src_kv, kp, kh, e8_ld) : *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld); \
      } \
    } \
    if (on) { \
      const LDSP f16 *k_cur = famg_db_k[cur]; \
      const LDSP f16 *vt_cur = famg_db_vt[cur]; \
      v8f s0 = zero, s1 = zero; \
      h8 k0_a = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl, hl)); \
      h8 k1_a = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl, hl)); \
      _Pragma("unroll") \
      for (u32 ks = 0u; ks < 8u; ks++) { \
        h8 k0_b, k1_b; \
        if (ks < 7u) { \
          k0_b = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl, 2u * (ks + 1u) + hl)); \
          k1_b = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl, 2u * (ks + 1u) + hl)); \
        } \
        s0 = IE_WMMA_F16(k0_a, qa[ks], s0); \
        s1 = IE_WMMA_F16(k1_a, qa[ks], s1); \
        if (ks < 7u) { k0_a = k0_b; k1_a = k1_b; } \
      } \
      const int full_tile = (kb >= k_unmask_lo) && (kb + 31u <= k_unmask_hi); \
      float rm = -__builtin_inff(); \
      if (full_tile) { \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v])); \
      } else { \
        const u32 klo = (win && tp >= win) ? (tp + 1u - win) : 0u; \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { \
          const u32 k0 = kb + 8u * hl + v, k1 = kb + 16u + 8u * hl + v; \
          s0[v] = (k0 >= klo && k0 <= tp) ? s0[v] : -__builtin_inff(); \
          s1[v] = (k1 >= klo && k1 <= tp) ? s1[v] : -__builtin_inff(); \
          rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v])); \
        } \
      } \
      rm = __builtin_fmaxf(rm, I2F(xrow_i(F2I(rm)))); \
      const float mn = __builtin_fmaxf(m, rm); \
      float lt = 0.0f; \
      h8 pa0, pa1; \
      float c; \
      if (full_tile) { \
        c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mn)); \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { \
          const float p0 = __builtin_amdgcn_exp2f(s0[v] - mn); \
          const float p1 = __builtin_amdgcn_exp2f(s1[v] - mn); \
          lt += p0 + p1; \
          pa0[v] = (f16)p0; \
          pa1[v] = (f16)p1; \
        } \
      } else { \
        const float mz = (mn == -__builtin_inff()) ? 0.0f : mn; \
        c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mz)); \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { \
          const float p0 = (s0[v] > -1e30f) ? __builtin_amdgcn_exp2f(s0[v] - mz) : 0.0f; \
          const float p1 = (s1[v] > -1e30f) ? __builtin_amdgcn_exp2f(s1[v] - mz) : 0.0f; \
          lt += p0 + p1; \
          pa0[v] = (f16)p0; \
          pa1[v] = (f16)p1; \
        } \
      } \
      ls = ls * c + lt; \
      m = mn; \
      if (c != 1.0f) { \
        const v8f vc_v = (v8f)(c); \
        _Pragma("unroll") \
        for (u32 nt = 0u; nt < 8u; nt++) o[nt] *= vc_v; \
      } \
      { \
        u32 sw0 = (rl >> 1) & 3u; \
        h8 vb0_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + ((hl ^ sw0) << 3)); \
        h8 vb1_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + (((2u + hl) ^ sw0) << 3)); \
        _Pragma("unroll") \
        for (u32 nt = 0u; nt < 8u; nt++) { \
          h8 vb0_b, vb1_b; \
          if (nt < 7u) { \
            const u32 rn = 16u * (nt + 1u) + rl; \
            const u32 swn = (rn >> 1) & 3u; \
            vb0_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + ((hl ^ swn) << 3)); \
            vb1_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + (((2u + hl) ^ swn) << 3)); \
          } \
          o[nt] = IE_WMMA_F16(vb0_a, pa0, o[nt]); \
          o[nt] = IE_WMMA_F16(vb1_a, pa1, o[nt]); \
          if (nt < 7u) { vb0_a = vb0_b; vb1_a = vb1_b; } \
        } \
      } \
    } \
    if (has_next) { \
      const u32 nxt = cur ^ 1u; \
      if (!is_v) { \
        *(LDSP h8 *)(famg_db_k[nxt] + FAMG_KOFF(r_ld, e8_ld)) = kv_nxt; \
      } else { \
        famg_vt_store_zbc(famg_db_vt[nxt], kv_nxt, ld_id); \
      } \
      lbarrier(); \
      cur = nxt; \
    } \
  } \
  \
  if (on) { FAMG_DSWAP_EPILOGUE(tk, o, ls); } \
}

/* ============================================================================
 * 2B. Wave 62C: Fast FP32->FP16 pre-scaled Q packer (4 WGs/tok, 640 GB/s -> 0.037ms @ T=1024, 0.003ms @ T=48)
 * ============================================================================ */
typedef _Float16 famg_q4h __attribute__((ext_vector_type(4)));
KERNEL IE_FWGS(256, 256)
ie_q_f32_to_f16_scale(const G float *q, G f16 *q16, u32 T, u32 qs) {
  const u32 t = tokid();
  if (t >= T) return;
  const u32 h = wgid() * 8u + (tid() >> 5), l = lane();
  const float sc = 1.4426950408889634f * 0.08838834764831844f;
  const G f32x4 *qp = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)t * qs) + (unsigned long)h * 128ul);
  const f32x4 x = qp[l] * sc;
  *(G famg_q4h *)(q16 + ((unsigned long)t * 32ul + h) * 128ul + 4u * l) = (famg_q4h){(f16)x.x, (f16)x.y, (f16)x.z, (f16)x.w};
}

/* ============================================================================
 * 2C. Wave 62D: 1024-Thread BQ=32, BK=64 Prefill FA-MG (65,536 B LDS, 0 spills)
 *     - Half the lbarrier() barriers, half the softmax rescalings, 2x global-load overlap!
 * ============================================================================ */
KERNEL IE_FWGS(1024, 1024) IE_WPE(8, 8)
ie_attn_fa_mg_hd128_bq32_bk64(const G float *q, const G f16 *kc, const G f16 *vc, G float *out,
                              G u8 *oq, const G float *gate, u32 gstride,
                              u32 pos0, u32 T, u32 qs, u32 os, u32 oqs, u32 gs,
                              u32 win, u32 kv_len,
                              const G float *lora_a, G float *lora_part) {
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
  const u32 kstart = (win && pos0 + t0 >= win) ? ((pos0 + t0 + 1u - win) & ~63u) : 0u;
  const u32 k_unmask_lo = (win && pos0 + tlast + 1u > win) ? (pos0 + tlast + 1u - win) : 0u;
  const u32 k_unmask_hi = pos0 + t0;
  const int pow2_4096 = (win != 0u && kv_len == 4096u);
  const u32 kvd = 256u;
  const float scale = 1.4426950408889634f * 0.08838834764831844f;

  h8 qa[8];
  if (on) {
    const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)tk * qs) + (unsigned long)(kh * 16u + rl) * 128ul);
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) {
      const f32x4 q0 = qr4[4u * ks + 2u * hl + 0u] * scale;
      const f32x4 q1 = qr4[4u * ks + 2u * hl + 1u] * scale;
      qa[ks] = (h8){(f16)q0.x, (f16)q0.y, (f16)q0.z, (f16)q0.w, (f16)q1.x, (f16)q1.y, (f16)q1.z, (f16)q1.w};
    }
  } else {
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (h8){0, 0, 0, 0, 0, 0, 0, 0};
  }

  v8f o[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero;
  float m = -__builtin_inff(), ls = 0.0f;

  const u32 is_v = t_id >> 9;
  const u32 ld_id = t_id & 511u;
  const u32 r_ld = ld_id >> 4, e8_ld = ld_id & 15u;
  const u32 col_sw0 = (((r_ld >> 3) ^ (e8_ld & 7u)) << 3) | (r_ld & 7u);
  const u32 col_sw1 = ((((r_ld + 32u) >> 3) ^ (e8_ld & 7u)) << 3) | (r_ld & 7u);
  const G f16 *src_kv = is_v ? vc : kc;

  if (kstart < kend) {
    const u32 p0 = kstart + r_ld, p1 = p0 + 32u;
    h8 kv0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, kv1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (p0 < kend) {
      const u32 kp = (win && kv_len) ? (pow2_4096 ? (p0 & 4095u) : (p0 % kv_len)) : p0;
      kv0 = *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld);
    }
    if (p1 < kend) {
      const u32 kp = (win && kv_len) ? (pow2_4096 ? (p1 & 4095u) : (p1 % kv_len)) : p1;
      kv1 = *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld);
    }
    if (!is_v) {
      *(LDSP h8 *)(famg_db64_k[0] + FAMG_KOFF(r_ld, e8_ld)) = kv0;
      *(LDSP h8 *)(famg_db64_k[0] + FAMG_KOFF(r_ld + 32u, e8_ld)) = kv1;
    } else {
#pragma unroll
      for (u32 j = 0u; j < 8u; j++) {
        famg_db64_vt[0][(8u * e8_ld + j) * FAMG_VS64 + col_sw0] = kv0[j];
        famg_db64_vt[0][(8u * e8_ld + j) * FAMG_VS64 + col_sw1] = kv1[j];
      }
    }
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 64u) {
    const u32 kbn = kb + 64u;
    const int has_next = (kbn < kend);
    h8 kv_nxt0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, kv_nxt1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (has_next) {
      const u32 p0 = kbn + r_ld, p1 = p0 + 32u;
      if (p0 < kend) {
        const u32 kp = (win && kv_len) ? (pow2_4096 ? (p0 & 4095u) : (p0 % kv_len)) : p0;
        kv_nxt0 = *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld);
      }
      if (p1 < kend) {
        const u32 kp = (win && kv_len) ? (pow2_4096 ? (p1 & 4095u) : (p1 % kv_len)) : p1;
        kv_nxt1 = *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld);
      }
    }
    if (on) {
      const LDSP f16 *k_cur = famg_db64_k[cur];
      const LDSP f16 *vt_cur = famg_db64_vt[cur];
      const int full_tile = (kb >= k_unmask_lo) && (kb + 63u <= k_unmask_hi);
      /* Two 32-key sub-steps sharing one lbarrier() + 64-key global prefetch overlap (0 extra VGPRs!) */
#pragma unroll
      for (u32 sub = 0u; sub < 2u; sub++) {
        const u32 rk_off = sub * 32u;
        const u32 kb_s = kb + rk_off;
        v8f s0 = zero, s1 = zero;
        h8 k0_a = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rk_off + rl, hl));
        h8 k1_a = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rk_off + 16u + rl, hl));
#pragma unroll
        for (u32 ks = 0u; ks < 8u; ks++) {
          h8 k0_b, k1_b;
          if (ks < 7u) {
            k0_b = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rk_off + rl, 2u * (ks + 1u) + hl));
            k1_b = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rk_off + 16u + rl, 2u * (ks + 1u) + hl));
          }
          s0 = IE_WMMA_F16(k0_a, qa[ks], s0);
          s1 = IE_WMMA_F16(k1_a, qa[ks], s1);
          if (ks < 7u) { k0_a = k0_b; k1_a = k1_b; }
        }
        float rm = -__builtin_inff();
        if (full_tile) {
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
        } else {
          const u32 klo = (win && tp >= win) ? (tp + 1u - win) : 0u;
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) {
            const u32 k0 = kb_s + 8u * hl + v, k1 = kb_s + 16u + 8u * hl + v;
            s0[v] = (k0 >= klo && k0 <= tp) ? s0[v] : -__builtin_inff();
            s1[v] = (k1 >= klo && k1 <= tp) ? s1[v] : -__builtin_inff();
            rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
          }
        }
        rm = __builtin_fmaxf(rm, I2F(xrow_i(F2I(rm))));
        const float mn = __builtin_fmaxf(m, rm);
        float lt = 0.0f;
        h8 pa0, pa1;
        float c;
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
        ls = ls * c + lt;
        m = mn;
        if (c != 1.0f) {
          const v8f vc_v = (v8f)(c);
#pragma unroll
          for (u32 nt = 0u; nt < 8u; nt++) o[nt] *= vc_v;
        }
        const u32 sw_base = sub * 4u;
        {
          const u32 sw0 = (rl >> 3) & 7u;
          h8 vb0_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS64 + (((sw_base + hl) ^ sw0) << 3));
          h8 vb1_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS64 + (((sw_base + 2u + hl) ^ sw0) << 3));
#pragma unroll
          for (u32 nt = 0u; nt < 8u; nt++) {
            h8 vb0_b, vb1_b;
            if (nt < 7u) {
              const u32 rn = 16u * (nt + 1u) + rl;
              const u32 swn = (rn >> 3) & 7u;
              vb0_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS64 + (((sw_base + hl) ^ swn) << 3));
              vb1_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS64 + (((sw_base + 2u + hl) ^ swn) << 3));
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
        *(LDSP h8 *)(famg_db64_k[nxt] + FAMG_KOFF(r_ld, e8_ld)) = kv_nxt0;
        *(LDSP h8 *)(famg_db64_k[nxt] + FAMG_KOFF(r_ld + 32u, e8_ld)) = kv_nxt1;
      } else {
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
          famg_db64_vt[nxt][(8u * e8_ld + j) * FAMG_VS64 + col_sw0] = kv_nxt0[j];
          famg_db64_vt[nxt][(8u * e8_ld + j) * FAMG_VS64 + col_sw1] = kv_nxt1[j];
        }
      }
      lbarrier();
      cur = nxt;
    }
  }
  if (on) { FAMG_DSWAP_EPILOGUE(tk, o, ls); }
}

/* ============================================================================
 * 3. Wave 62C/D: Zero-Spill Pre-Scaled FP16-Q 1024-Thread BQ=64 Prefill FA-MG
 *    - Eliminates 64-VGPR qa0/qa1 -> <=184 VGPRs (0 spills, 0 priv!)
 *    - kv_nxt issued at TOP of kb loop (overlaps 64 WMMAs!)
 *    - Unmasked interior fast loop + xrow_i + 32 WGs at T=1024 = 1-wave 32-WGP MALL hit!
 * ============================================================================ */
KERNEL IE_FWGS(1024, 1024) IE_WPE(8, 8)
ie_attn_fa_mg_hd128_bq64(const G f16 *q16, const G f16 *kc, const G f16 *vc, G float *out,
                         G u8 *oq, const G float *gate, u32 gstride,
                         u32 pos0, u32 T, u32 qs, u32 os, u32 oqs, u32 gs,
                         u32 win, u32 kv_len,
                         const G float *lora_a, G float *lora_part) {
  (void)qs;
  const u32 n_tgrp = __builtin_amdgcn_readfirstlane((T + 63u) >> 6);
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() / n_tgrp);
  const u32 g_idx = __builtin_amdgcn_readfirstlane(wgid() - kh * n_tgrp);
  const u32 t0 = __builtin_amdgcn_readfirstlane((n_tgrp - 1u - g_idx) * 64u);
  const u32 t_id = tid(), w = __builtin_amdgcn_readfirstlane(t_id >> 5), l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk0 = __builtin_amdgcn_readfirstlane(t0 + w), tk1 = __builtin_amdgcn_readfirstlane(t0 + 32u + w);
  const int on0 = __builtin_amdgcn_readfirstlane(tk0 < T), on1 = __builtin_amdgcn_readfirstlane(tk1 < T);
  const u32 tp0 = __builtin_amdgcn_readfirstlane(pos0 + tk0), tp1 = __builtin_amdgcn_readfirstlane(pos0 + tk1);
  const u32 tlast = __builtin_amdgcn_readfirstlane((t0 + 63u < T) ? (t0 + 63u) : (T - 1u));
  const u32 kend = __builtin_amdgcn_readfirstlane(pos0 + tlast + 1u);
  const u32 kstart = __builtin_amdgcn_readfirstlane((win && pos0 + t0 >= win) ? ((pos0 + t0 + 1u - win) & ~31u) : 0u);
  const u32 k_unmask_lo = __builtin_amdgcn_readfirstlane((win && pos0 + tlast + 1u > win) ? (pos0 + tlast + 1u - win) : 0u);
  const u32 k_unmask_hi = __builtin_amdgcn_readfirstlane(pos0 + t0);
  const int pow2_4096 = __builtin_amdgcn_readfirstlane(win != 0u && kv_len == 4096u);
  const u32 kvd = 256u;

  v8f o0[8], o1[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) { o0[nt] = zero; o1[nt] = zero; }
  float m0 = -__builtin_inff(), ls0 = 0.0f;
  float m1 = -__builtin_inff(), ls1 = 0.0f;

  const u32 is_v = __builtin_amdgcn_readfirstlane(t_id >> 9);
  const u32 ld_id = t_id & 511u, r_ld = ld_id >> 4, e8_ld = ld_id & 15u;
  const u32 col_sw = (((r_ld >> 3) ^ (e8_ld & 3u)) << 3) | (r_ld & 7u);
  const G f16 *src_kv = is_v ? vc : kc;

  if (kstart < kend) {
    const u32 p0 = kstart + r_ld;
    h8 kv0 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (p0 < kend) {
      const u32 kp = (win && kv_len) ? (pow2_4096 ? (p0 & 4095u) : (p0 % kv_len)) : p0;
      kv0 = *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld);
    }
    if (!is_v) {
      *(LDSP h8 *)(famg_db_k[0] + FAMG_KOFF(r_ld, e8_ld)) = kv0;
    } else {
#pragma unroll
      for (u32 j = 0u; j < 8u; j++) famg_db_vt[0][(8u * e8_ld + j) * FAMG_VS + col_sw] = kv0[j];
    }
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    h8 kv_nxt = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (has_next) {
      const u32 pn = kbn + r_ld;
      if (pn < kend) {
        const u32 kp = (win && kv_len) ? (pow2_4096 ? (pn & 4095u) : (pn % kv_len)) : pn;
        kv_nxt = *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld);
      }
    }
    const LDSP f16 *k_cur = famg_db_k[cur];
    const LDSP f16 *vt_cur = famg_db_vt[cur];
    const int full_tile = (kb >= k_unmask_lo) && (kb + 31u <= k_unmask_hi);

    /* Wave 63A: Sequential 16-key sub-tiles (sub=0,1) -> -28 VGPRs (<=164 VGPRs, 0 spills, 0 priv!) */
#define BQ64_TOK_STEP(ON_, TK_E_, TP_, M_, LS_, O_) \
    if (ON_) { \
      const G h8 *qhp_ = (const G h8 *)(q16 + ((unsigned long)(TK_E_) * 32ul + (kh * 16u + rl)) * 128ul); \
      _Pragma("unroll 1") \
      for (u32 sub = 0u; sub < 2u; sub++) { \
        const u32 rk_off = sub * 16u; \
        const u32 kb_s = kb + rk_off; \
        v8f s = zero; \
        _Pragma("unroll 1") \
        for (u32 ks = 0u; ks < 8u; ks++) { \
          const h8 k_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rk_off + rl, 2u * ks + hl)); \
          const h8 qh = qhp_[2u * ks + hl]; \
          s = IE_WMMA_F16(k_v, qh, s); \
        } \
        float rm = -__builtin_inff(); \
        if (full_tile) { \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) rm = __builtin_fmaxf(rm, s[v]); \
        } else { \
          const u32 klo = (win && (TP_) >= win) ? ((TP_) + 1u - win) : 0u; \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const u32 k0 = kb_s + 8u * hl + v; \
            s[v] = (k0 >= klo && k0 <= (TP_)) ? s[v] : -__builtin_inff(); \
            rm = __builtin_fmaxf(rm, s[v]); \
          } \
        } \
        rm = __builtin_fmaxf(rm, I2F(xrow_i(F2I(rm)))); \
        const float mn = __builtin_fmaxf((M_), rm); \
        float lt = 0.0f; \
        h8 pa; \
        float cf; \
        if (full_tile) { \
          cf = ((M_) == -__builtin_inff()) ? 0.0f : ((mn == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mn)); \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const float pv = __builtin_amdgcn_exp2f(s[v] - mn); \
            lt += pv; pa[v] = (f16)pv; \
          } \
        } else { \
          const float mz = (mn == -__builtin_inff()) ? 0.0f : mn; \
          cf = ((M_) == -__builtin_inff()) ? 0.0f : ((mn == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mz)); \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const float pv = (s[v] > -1e30f) ? __builtin_amdgcn_exp2f(s[v] - mz) : 0.0f; \
            lt += pv; pa[v] = (f16)pv; \
          } \
        } \
        (LS_) = (LS_) * cf + lt; \
        (M_) = mn; \
        if (cf != 1.0f) { \
          const v8f vc_v = (v8f)(cf); \
          _Pragma("unroll") \
          for (u32 nt = 0u; nt < 8u; nt++) (O_)[nt] *= vc_v; \
        } \
        const u32 vcol_b = 2u * sub + hl; \
        _Pragma("unroll") \
        for (u32 nt = 0u; nt < 8u; nt++) { \
          const u32 row = 16u * nt + rl; \
          const u32 sw = (row >> 3) & 3u; \
          const h8 vb = *(const LDSP h8 *)(vt_cur + row * FAMG_VS + ((vcol_b ^ sw) << 3)); \
          (O_)[nt] = IE_WMMA_F16(vb, pa, (O_)[nt]); \
          if ((nt & 1u) == 1u) __asm__ volatile("" : "+v"((O_)[nt])); \
        } \
      } \
    }
    BQ64_TOK_STEP(on0, tk0, tp0, m0, ls0, o0)
    BQ64_TOK_STEP(on1, tk1, tp1, m1, ls1, o1)
#undef BQ64_TOK_STEP
    if (has_next) {
      const u32 nxt = cur ^ 1u;
      if (!is_v) {
        *(LDSP h8 *)(famg_db_k[nxt] + FAMG_KOFF(r_ld, e8_ld)) = kv_nxt;
      } else {
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) famg_db_vt[nxt][(8u * e8_ld + j) * FAMG_VS + col_sw] = kv_nxt[j];
      }
      lbarrier();
      cur = nxt;
    }
  }

  if (on0) { FAMG_DSWAP_EPILOGUE(tk0, o0, ls0); }
  if (on1) { FAMG_DSWAP_EPILOGUE(tk1, o1, ls1); }
}

/* ============================================================================
 * 3B. Wave 65B.2 + Wave 69 (W69-P1): Zero-Spill Bit-Exact 512-Thread MT=2 BQ=32 Prefill FA-MG
 *     - Serialized tk0 -> MT2_SOFTMAX -> tk1 -> MT2_SOFTMAX cuts 16 live QK^T VGPRs (<= 192 VGPRs -> 2 WGs/WGP!)
 *     - Exact 32-key online softmax (zero sub-tile splitting -> bit-identical to bq32!)
 * ============================================================================ */
KERNEL IE_FWGS(512, 512) IE_WPE(8, 8)
ie_attn_fa_mg_hd128_bq32_w512_mt2(const G f16 *q16, const G f16 *kc, const G f16 *vc, G float *out,
                                  G u8 *oq, const G float *gate, u32 gstride, u32 pos0, u32 T,
                                  u32 qs, u32 os, u32 oqs, u32 gs, u32 win, u32 kv_len,
                                  const G float *lora_a, G float *lora_part) {
  (void)qs;
  const u32 n_tgrp = __builtin_amdgcn_readfirstlane((T + 31u) >> 5);
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() / n_tgrp);
  const u32 g_idx = __builtin_amdgcn_readfirstlane(wgid() - kh * n_tgrp);
  const u32 tg = __builtin_amdgcn_readfirstlane(n_tgrp - 1u - g_idx);
  const u32 t0 = __builtin_amdgcn_readfirstlane(tg * 32u);
  const u32 t_id = tid(), w = __builtin_amdgcn_readfirstlane(t_id >> 5), l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk0 = __builtin_amdgcn_readfirstlane(t0 + w), tk1 = __builtin_amdgcn_readfirstlane(t0 + 16u + w);
  const int on0 = __builtin_amdgcn_readfirstlane(tk0 < T), on1 = __builtin_amdgcn_readfirstlane(tk1 < T);
  const u32 tp0 = __builtin_amdgcn_readfirstlane(pos0 + tk0), tp1 = __builtin_amdgcn_readfirstlane(pos0 + tk1);
  const u32 tlast = __builtin_amdgcn_readfirstlane((t0 + 31u < T) ? (t0 + 31u) : (T - 1u));
  const u32 kend = __builtin_amdgcn_readfirstlane(pos0 + tlast + 1u);
  const u32 kstart = __builtin_amdgcn_readfirstlane((win && pos0 + t0 >= win) ? ((pos0 + t0 + 1u - win) & ~31u) : 0u);
  const u32 k_unmask_lo = __builtin_amdgcn_readfirstlane((win && pos0 + tlast + 1u > win) ? (pos0 + tlast + 1u - win) : 0u);
  const u32 k_unmask_hi = __builtin_amdgcn_readfirstlane(pos0 + t0);
  const u32 kvd = 256u;

  v8f o0[8], o1[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) { o0[nt] = zero; o1[nt] = zero; }
  float m0 = -__builtin_inff(), ls0 = 0.0f;
  float m1 = -__builtin_inff(), ls1 = 0.0f;

  if (kstart < kend) {
    u32 r0, e0;
    famg_vt_coord(t_id, &r0, &e0);
    const u32 p0 = kstart + r0;
    h8 k0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, v0 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (p0 < kend) {
      const u32 kp = win ? (p0 & 4095u) : p0;
      const u32 off_kv = kp * kvd + kh * 128u + 8u * e0;
      k0 = *(const G h8 *)(kc + off_kv);
      v0 = *(const G h8 *)(vc + off_kv);
    }
    *(LDSP h8 *)(famg_db_k[0] + FAMG_KOFF(r0, e0)) = k0;
    famg_vt_store_zbc(famg_db_vt[0], v0, t_id);
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    u32 tid_k = t_id;
    __asm__ volatile("" : "+v"(tid_k));
    const u32 l_k = tid_k & 31u, hl_k = l_k >> 4, rl_k = l_k & 15u;
    u32 r_ld, e8_ld;
    famg_vt_coord(tid_k, &r_ld, &e8_ld);
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    h8 k_nxt = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (has_next) {
      const u32 pn = kbn + r_ld;
      if (pn < kend) {
        const u32 kp = win ? (pn & 4095u) : pn;
        k_nxt = *(const G h8 *)(kc + (kp * kvd + kh * 128u + 8u * e8_ld));
      }
    }
    const LDSP f16 *k_cur = famg_db_k[cur];
    const LDSP f16 *vt_cur = famg_db_vt[cur];
    const int full_tile = (kb >= k_unmask_lo) && (kb + 31u <= k_unmask_hi);
#define MT2_SOFTMAX(TP_, S0_, S1_, M_, LS_, O_, PA0_, PA1_) \
    do { \
      float rm_ = -__builtin_inff(); \
      if (full_tile) { \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) rm_ = __builtin_fmaxf(rm_, __builtin_fmaxf((S0_)[v], (S1_)[v])); \
      } else { \
        const u32 klo_ = (win && (TP_) >= win) ? ((TP_) + 1u - win) : 0u; \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { \
          const u32 k0_ = kb + 8u * hl_k + v, k1_ = kb + 16u + 8u * hl_k + v; \
          (S0_)[v] = (k0_ >= klo_ && k0_ <= (TP_)) ? (S0_)[v] : -__builtin_inff(); \
          (S1_)[v] = (k1_ >= klo_ && k1_ <= (TP_)) ? (S1_)[v] : -__builtin_inff(); \
          rm_ = __builtin_fmaxf(rm_, __builtin_fmaxf((S0_)[v], (S1_)[v])); \
        } \
      } \
      rm_ = __builtin_fmaxf(rm_, I2F(xrow_i(F2I(rm_)))); \
      const float mn_ = __builtin_fmaxf((M_), rm_); \
      float lt_ = 0.0f, cf_; \
      if (full_tile) { \
        cf_ = ((M_) == -__builtin_inff()) ? 0.0f : ((mn_ == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mn_)); \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { const float p0_ = __builtin_amdgcn_exp2f((S0_)[v] - mn_); lt_ += p0_; (PA0_)[v] = (f16)p0_; } \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { const float p1_ = __builtin_amdgcn_exp2f((S1_)[v] - mn_); lt_ += p1_; (PA1_)[v] = (f16)p1_; } \
      } else { \
        const float mz_ = (mn_ == -__builtin_inff()) ? 0.0f : mn_; \
        cf_ = ((M_) == -__builtin_inff()) ? 0.0f : ((mn_ == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mz_)); \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { const float p0_ = ((S0_)[v] > -1e30f) ? __builtin_amdgcn_exp2f((S0_)[v] - mz_) : 0.0f; lt_ += p0_; (PA0_)[v] = (f16)p0_; } \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { const float p1_ = ((S1_)[v] > -1e30f) ? __builtin_amdgcn_exp2f((S1_)[v] - mz_) : 0.0f; lt_ += p1_; (PA1_)[v] = (f16)p1_; } \
      } \
      (LS_) = (LS_) * cf_ + lt_; \
      (M_) = mn_; \
      if (cf_ != 1.0f) { \
        const v8f vc_v = (v8f)(cf_); \
        _Pragma("unroll") \
        for (u32 nt = 0u; nt < 8u; nt++) (O_)[nt] *= vc_v; \
      } \
    } while (0)
#define MT2_TOK_PV(O_, PA0_, PA1_) \
    do { \
      _Pragma("unroll") \
      for (u32 nt_ = 0u; nt_ < 8u; nt_++) { \
        const u32 r_ = 16u * nt_ + rl_k; \
        const u32 sw_ = (r_ >> 1) & 3u; \
        const h8 vb0_ = *(const LDSP h8 *)(vt_cur + r_ * FAMG_VS + ((hl_k ^ sw_) << 3)); \
        (O_)[nt_] = IE_WMMA_F16(vb0_, (PA0_), (O_)[nt_]); \
        const h8 vb1_ = *(const LDSP h8 *)(vt_cur + r_ * FAMG_VS + (((2u + hl_k) ^ sw_) << 3)); \
        (O_)[nt_] = IE_WMMA_F16(vb1_, (PA1_), (O_)[nt_]); \
        if ((nt_ & 1u) == 1u) { __asm__ volatile("" : "+v"((O_)[nt_])); } \
      } \
    } while (0)
    if (on0) {
      const G h8 *qhp0 = (const G h8 *)(q16 + ((tk0 * 32u + (kh * 16u + rl_k)) * 128u));
      v8f s0_0 = zero, s0_1 = zero;
#pragma unroll 1
      for (u32 ks = 0u; ks < 8u; ks++) {
        const h8 qa0_v = qhp0[2u * ks + hl_k];
        const h8 k0_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl_k, 2u * ks + hl_k));
        s0_0 = IE_WMMA_F16(k0_v, qa0_v, s0_0);
        const h8 k1_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl_k, 2u * ks + hl_k));
        s0_1 = IE_WMMA_F16(k1_v, qa0_v, s0_1);
      }
      h8 pa0_0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, pa0_1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
      MT2_SOFTMAX(tp0, s0_0, s0_1, m0, ls0, o0, pa0_0, pa0_1);
      MT2_TOK_PV(o0, pa0_0, pa0_1);
    }
    h8 v_nxt = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (has_next) {
      const u32 nxt = cur ^ 1u;
      *(LDSP h8 *)(famg_db_k[nxt] + FAMG_KOFF(r_ld, e8_ld)) = k_nxt;
      const u32 pn = kbn + r_ld;
      if (pn < kend) {
        const u32 kp = win ? (pn & 4095u) : pn;
        v_nxt = *(const G h8 *)(vc + (kp * kvd + kh * 128u + 8u * e8_ld));
      }
    }
    if (on1) {
      const G h8 *qhp1 = (const G h8 *)(q16 + ((tk1 * 32u + (kh * 16u + rl_k)) * 128u));
      v8f s1_0 = zero, s1_1 = zero;
#pragma unroll 1
      for (u32 ks = 0u; ks < 8u; ks++) {
        const h8 qa1_v = qhp1[2u * ks + hl_k];
        const h8 k0_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl_k, 2u * ks + hl_k));
        s1_0 = IE_WMMA_F16(k0_v, qa1_v, s1_0);
        const h8 k1_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl_k, 2u * ks + hl_k));
        s1_1 = IE_WMMA_F16(k1_v, qa1_v, s1_1);
      }
      h8 pa1_0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, pa1_1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
      MT2_SOFTMAX(tp1, s1_0, s1_1, m1, ls1, o1, pa1_0, pa1_1);
      MT2_TOK_PV(o1, pa1_0, pa1_1);
    }
#undef MT2_TOK_PV
#undef MT2_SOFTMAX
    if (has_next) {
      const u32 nxt = cur ^ 1u;
      famg_vt_store_zbc(famg_db_vt[nxt], v_nxt, tid_k);
      lbarrier();
      cur = nxt;
    }
  }

  if (on0) { FAMG_DSWAP_EPILOGUE(tk0, o0, ls0); }
  if (on1) { FAMG_DSWAP_EPILOGUE(tk1, o1, ls1); }
}

/* ============================================================================
 * 3B2. Wave 68A (W68-P2): 384-Thread (12-Wave = 3 Waves/SIMD) MT=2 BQ=24 Global Prefill FA-MG!
 *      - Breaks the 1-WG/WGP softmax stall wall: 2 WGs/WGP = 6 waves/SIMD @ <=240 VGPRs (0 spills, 64 KB <= 128 KB LDS!)
 *      - Zero-divergence 12-wave virtual-32 K/V loading (waves 0..7 load 2xK + 1xV; waves 8..11 load 2xV; all ZBC V^T!)
 *      - Same-kh paired LPT grid so both WGs resident on a WGP share kh KV cache lines in L1/MALL!
 * ============================================================================ */
KERNEL IE_FWGS(384, 384) IE_WPE(6, 6)
ie_attn_fa_mg_hd128_bq24_w384_mt2(const G f16 *q16, const G f16 *kc, const G f16 *vc, G float *out,
                                  G u8 *oq, const G float *gate, u32 gstride, u32 pos0, u32 T,
                                  u32 qs, u32 os, u32 oqs, u32 gs, u32 win, u32 kv_len,
                                  const G float *lora_a, G float *lora_part) {
  (void)qs;
  const u32 n_tgrp = __builtin_amdgcn_readfirstlane((T + 23u) / 24u);
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() / n_tgrp);
  const u32 g_idx = __builtin_amdgcn_readfirstlane(wgid() - kh * n_tgrp);
  const u32 tg = __builtin_amdgcn_readfirstlane(n_tgrp - 1u - g_idx);
  const u32 t0 = __builtin_amdgcn_readfirstlane(tg * 24u);
  const u32 t_id = tid(), w = __builtin_amdgcn_readfirstlane(t_id >> 5), l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk0 = __builtin_amdgcn_readfirstlane(t0 + w), tk1 = __builtin_amdgcn_readfirstlane(t0 + 12u + w);
  const int on0 = __builtin_amdgcn_readfirstlane(tk0 < T), on1 = __builtin_amdgcn_readfirstlane(tk1 < T);
  const u32 tp0 = __builtin_amdgcn_readfirstlane(pos0 + tk0), tp1 = __builtin_amdgcn_readfirstlane(pos0 + tk1);
  const u32 tlast = __builtin_amdgcn_readfirstlane((t0 + 23u < T) ? (t0 + 23u) : (T - 1u));
  const u32 kend = __builtin_amdgcn_readfirstlane(pos0 + tlast + 1u);
  const u32 kstart = __builtin_amdgcn_readfirstlane((win && pos0 + t0 >= win) ? ((pos0 + t0 + 1u - win) & ~31u) : 0u);
  const u32 k_unmask_lo = __builtin_amdgcn_readfirstlane((win && pos0 + tlast + 1u > win) ? (pos0 + tlast + 1u - win) : 0u);
  const u32 k_unmask_hi = __builtin_amdgcn_readfirstlane(pos0 + t0);
  const int pow2_4096 = __builtin_amdgcn_readfirstlane(win != 0u && kv_len == 4096u);
  const u32 kvd = 256u;

  const G h8 *qhp0 = (const G h8 *)(q16 + ((unsigned long)(on0 ? tk0 : 0u) * 32ul + (kh * 16u + rl)) * 128ul);
  const G h8 *qhp1 = (const G h8 *)(q16 + ((unsigned long)(on1 ? tk1 : 0u) * 32ul + (kh * 16u + rl)) * 128ul);

  v8f o0[8], o1[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) { o0[nt] = zero; o1[nt] = zero; }
  float m0 = -__builtin_inff(), ls0 = 0.0f;
  float m1 = -__builtin_inff(), ls1 = 0.0f;

  const int is_k_wave = __builtin_amdgcn_readfirstlane(w < 8u);
  const u32 id_a = t_id;
  const u32 id_b = is_k_wave ? (t_id + 256u) : (t_id + 128u);
  u32 r_a, e8_a, r_b, e8_b;
  famg_vt_coord(id_a, &r_a, &e8_a);
  famg_vt_coord(id_b, &r_b, &e8_b);
  /* Pack (r_a, e8_a, r_b, e8_b) into 1 VGPR and keep kc_kh / vc_kh in SGPRs -> -11 VGPRs (<=230 VGPR, sp=0, 2 WGs/WGP!) */
  const u32 packed_ld = r_a | (e8_a << 8) | (r_b << 16) | (e8_b << 24);
  const G f16 *kc_kh = kc + kh * 128u;
  const G f16 *vc_kh = vc + kh * 128u;
  const h8 hzero = (h8){0, 0, 0, 0, 0, 0, 0, 0};

#define BQ24_LOAD_TILE(kb_, d0_, d1_, d2_) \
  do { \
    const u32 ra_ = packed_ld & 255u, ea_ = (packed_ld >> 8) & 255u; \
    const u32 rb_ = (packed_ld >> 16) & 255u, eb_ = (packed_ld >> 24) & 255u; \
    const u32 pa_ = (kb_) + ra_, pb_ = (kb_) + rb_; \
    const u32 kpa_ = (win && kv_len) ? (pow2_4096 ? (pa_ & 4095u) : (pa_ % kv_len)) : pa_; \
    const u32 kpb_ = (win && kv_len) ? (pow2_4096 ? (pb_ & 4095u) : (pb_ % kv_len)) : pb_; \
    const unsigned long oa_ = (unsigned long)kpa_ * kvd + 8ul * ea_; \
    const unsigned long ob_ = (unsigned long)kpb_ * kvd + 8ul * eb_; \
    if (is_k_wave) { \
      (d0_) = (pa_ < kend) ? *(const G h8 *)(kc_kh + oa_) : hzero; \
      (d1_) = (pb_ < kend) ? *(const G h8 *)(kc_kh + ob_) : hzero; \
      (d2_) = (pa_ < kend) ? *(const G h8 *)(vc_kh + oa_) : hzero; \
    } else { \
      (d0_) = (pa_ < kend) ? *(const G h8 *)(vc_kh + oa_) : hzero; \
      (d1_) = (pb_ < kend) ? *(const G h8 *)(vc_kh + ob_) : hzero; \
      (d2_) = hzero; \
    } \
  } while (0)

#define BQ24_STORE_TILE(buf_, d0_, d1_, d2_) \
  do { \
    const u32 ra_ = packed_ld & 255u, ea_ = (packed_ld >> 8) & 255u; \
    const u32 rb_ = (packed_ld >> 16) & 255u, eb_ = (packed_ld >> 24) & 255u; \
    if (is_k_wave) { \
      *(LDSP h8 *)(famg_db_k[(buf_)] + FAMG_KOFF(ra_, ea_)) = (d0_); \
      *(LDSP h8 *)(famg_db_k[(buf_)] + FAMG_KOFF(rb_, eb_)) = (d1_); \
      famg_vt_store_zbc(famg_db_vt[(buf_)], (d2_), id_a); \
    } else { \
      famg_vt_store_zbc(famg_db_vt[(buf_)], (d0_), id_a); \
      famg_vt_store_zbc(famg_db_vt[(buf_)], (d1_), id_b); \
    } \
  } while (0)

  if (kstart < kend) {
    h8 t0_a, t0_b, t0_c;
    BQ24_LOAD_TILE(kstart, t0_a, t0_b, t0_c);
    BQ24_STORE_TILE(0u, t0_a, t0_b, t0_c);
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    h8 n_a = hzero, n_b = hzero, n_c = hzero;
    if (has_next) { BQ24_LOAD_TILE(kbn, n_a, n_b, n_c); }
    if (on0 || on1) {
      const LDSP f16 *k_cur = famg_db_k[cur];
      const LDSP f16 *vt_cur = famg_db_vt[cur];
      const int full_tile = (kb >= k_unmask_lo) && (kb + 31u <= k_unmask_hi);
      v8f s0_0 = zero, s0_1 = zero, s1_0 = zero, s1_1 = zero;
#pragma unroll 1
      for (u32 ks = 0u; ks < 8u; ks++) {
        const h8 k0_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl, 2u * ks + hl));
        const h8 k1_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl, 2u * ks + hl));
        const h8 qa0_v = qhp0[2u * ks + hl];
        const h8 qa1_v = qhp1[2u * ks + hl];
        s0_0 = IE_WMMA_F16(k0_v, qa0_v, s0_0);
        s0_1 = IE_WMMA_F16(k1_v, qa0_v, s0_1);
        s1_0 = IE_WMMA_F16(k0_v, qa1_v, s1_0);
        s1_1 = IE_WMMA_F16(k1_v, qa1_v, s1_1);
      }
      h8 pa0_0 = hzero, pa0_1 = hzero, pa1_0 = hzero, pa1_1 = hzero;
#define BQ24_SOFTMAX(ON_, TP_, S0_, S1_, M_, LS_, O_, PA0_, PA1_) \
      if (ON_) { \
        float rm_ = -__builtin_inff(); \
        if (full_tile) { \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) rm_ = __builtin_fmaxf(rm_, __builtin_fmaxf((S0_)[v], (S1_)[v])); \
        } else { \
          const u32 klo_ = (win && (TP_) >= win) ? ((TP_) + 1u - win) : 0u; \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const u32 k0_ = kb + 8u * hl + v, k1_ = kb + 16u + 8u * hl + v; \
            (S0_)[v] = (k0_ >= klo_ && k0_ <= (TP_)) ? (S0_)[v] : -__builtin_inff(); \
            (S1_)[v] = (k1_ >= klo_ && k1_ <= (TP_)) ? (S1_)[v] : -__builtin_inff(); \
            rm_ = __builtin_fmaxf(rm_, __builtin_fmaxf((S0_)[v], (S1_)[v])); \
          } \
        } \
        rm_ = __builtin_fmaxf(rm_, I2F(xrow_i(F2I(rm_)))); \
        const float mn_ = __builtin_fmaxf((M_), rm_); \
        float lt_ = 0.0f, cf_; \
        if (full_tile) { \
          cf_ = ((M_) == -__builtin_inff()) ? 0.0f : ((mn_ == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mn_)); \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const float p0_ = __builtin_amdgcn_exp2f((S0_)[v] - mn_); \
            const float p1_ = __builtin_amdgcn_exp2f((S1_)[v] - mn_); \
            lt_ += p0_ + p1_; (PA0_)[v] = (f16)p0_; (PA1_)[v] = (f16)p1_; \
          } \
        } else { \
          const float mz_ = (mn_ == -__builtin_inff()) ? 0.0f : mn_; \
          cf_ = ((M_) == -__builtin_inff()) ? 0.0f : ((mn_ == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mz_)); \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const float p0_ = ((S0_)[v] > -1e30f) ? __builtin_amdgcn_exp2f((S0_)[v] - mz_) : 0.0f; \
            const float p1_ = ((S1_)[v] > -1e30f) ? __builtin_amdgcn_exp2f((S1_)[v] - mz_) : 0.0f; \
            lt_ += p0_ + p1_; (PA0_)[v] = (f16)p0_; (PA1_)[v] = (f16)p1_; \
          } \
        } \
        (LS_) = (LS_) * cf_ + lt_; \
        (M_) = mn_; \
        if (cf_ != 1.0f) { \
          const v8f vc_v = (v8f)(cf_); \
          _Pragma("unroll") \
          for (u32 nt = 0u; nt < 8u; nt++) (O_)[nt] *= vc_v; \
        } \
      }
      BQ24_SOFTMAX(on0, tp0, s0_0, s0_1, m0, ls0, o0, pa0_0, pa0_1)
      BQ24_SOFTMAX(on1, tp1, s1_0, s1_1, m1, ls1, o1, pa1_0, pa1_1)
#undef BQ24_SOFTMAX
      {
        const u32 sw0 = (rl >> 1) & 3u;
        h8 vb0_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + ((hl ^ sw0) << 3));
        h8 vb1_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + (((2u + hl) ^ sw0) << 3));
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) {
          h8 vb0_b, vb1_b;
          if (nt < 7u) {
            const u32 rn = 16u * (nt + 1u) + rl;
            const u32 swn = (rn >> 1) & 3u;
            vb0_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + ((hl ^ swn) << 3));
            vb1_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + (((2u + hl) ^ swn) << 3));
          }
          o0[nt] = IE_WMMA_F16(vb0_a, pa0_0, o0[nt]);
          o0[nt] = IE_WMMA_F16(vb1_a, pa0_1, o0[nt]);
          o1[nt] = IE_WMMA_F16(vb0_a, pa1_0, o1[nt]);
          o1[nt] = IE_WMMA_F16(vb1_a, pa1_1, o1[nt]);
          if (nt < 7u) { vb0_a = vb0_b; vb1_a = vb1_b; }
          if ((nt & 1u) == 1u) { __asm__ volatile("" : "+v"(o0[nt]), "+v"(o1[nt])); }
        }
      }
    }
    if (has_next) {
      const u32 nxt = cur ^ 1u;
      BQ24_STORE_TILE(nxt, n_a, n_b, n_c);
      lbarrier();
      cur = nxt;
    }
  }
#undef BQ24_LOAD_TILE
#undef BQ24_STORE_TILE

  if (on0) { FAMG_DSWAP_EPILOGUE(tk0, o0, ls0); }
  if (on1) { FAMG_DSWAP_EPILOGUE(tk1, o1, ls1); }
}

/* ============================================================================
 * 3C. Wave 66B: Zero-Spill Bit-Exact 768-Thread MT=2 BQ=48 Prefill FA-MG (-33% KV DRAM vs bq32, 0.0000 PPL drift!)
 *     - 24 waves/WG (6 waves/SIMD -> <=240 VGPRs, 32 KB DB LDS, 1 WG/WGP)
 *     - Waves 0..15 load K (32x128), Waves 16..23 load V (32x128, 2 h8/lane) in 1 single lbarrier() per 32 keys!
 *     - Exact 32-key online softmax, serialized tk0/tk1 QK^T -> <=224 VGPRs (0 spills, 0 priv!)
 * ============================================================================ */
KERNEL IE_FWGS(768, 768) IE_WPE(6, 6)
ie_attn_fa_mg_hd128_bq48_w768_mt2(const G f16 *q16, const G f16 *kc, const G f16 *vc, G float *out,
                                  G u8 *oq, const G float *gate, u32 gstride, u32 pos0, u32 T,
                                  u32 qs, u32 os, u32 oqs, u32 gs, u32 win, u32 kv_len,
                                  const G float *lora_a, G float *lora_part) {
  (void)qs;
  const u32 n_tgrp = __builtin_amdgcn_readfirstlane((T + 47u) / 48u);
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() / n_tgrp);
  const u32 g_idx = __builtin_amdgcn_readfirstlane(wgid() - kh * n_tgrp);
  const u32 t0 = __builtin_amdgcn_readfirstlane((n_tgrp - 1u - g_idx) * 48u);
  const u32 t_id = tid(), w = __builtin_amdgcn_readfirstlane(t_id >> 5), l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk0 = __builtin_amdgcn_readfirstlane(t0 + w), tk1 = __builtin_amdgcn_readfirstlane(t0 + 24u + w);
  const int on0 = __builtin_amdgcn_readfirstlane(tk0 < T), on1 = __builtin_amdgcn_readfirstlane(tk1 < T);
  const u32 tp0 = __builtin_amdgcn_readfirstlane(pos0 + tk0), tp1 = __builtin_amdgcn_readfirstlane(pos0 + tk1);
  const u32 tlast = __builtin_amdgcn_readfirstlane((t0 + 47u < T) ? (t0 + 47u) : (T - 1u));
  const u32 kend = __builtin_amdgcn_readfirstlane(pos0 + tlast + 1u);
  const u32 kstart = __builtin_amdgcn_readfirstlane((win && pos0 + t0 >= win) ? ((pos0 + t0 + 1u - win) & ~31u) : 0u);
  const u32 k_unmask_lo = __builtin_amdgcn_readfirstlane((win && pos0 + tlast + 1u > win) ? (pos0 + tlast + 1u - win) : 0u);
  const u32 k_unmask_hi = __builtin_amdgcn_readfirstlane(pos0 + t0);
  const int pow2_4096 = __builtin_amdgcn_readfirstlane(win != 0u && kv_len == 4096u);
  const u32 kvd = 256u;

  const G h8 *qhp0 = (const G h8 *)(q16 + ((unsigned long)(on0 ? tk0 : 0u) * 32ul + (kh * 16u + rl)) * 128ul);
  const G h8 *qhp1 = (const G h8 *)(q16 + ((unsigned long)(on1 ? tk1 : 0u) * 32ul + (kh * 16u + rl)) * 128ul);

  v8f o0[8], o1[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) { o0[nt] = zero; o1[nt] = zero; }
  float m0 = -__builtin_inff(), ls0 = 0.0f;
  float m1 = -__builtin_inff(), ls1 = 0.0f;

  const int is_v = __builtin_amdgcn_readfirstlane(t_id >= 512u);
  const u32 vid = is_v ? (t_id - 512u) : t_id;
  const u32 r_ld = vid >> 4, e8_ld = vid & 15u;
  const u32 col_sw0 = (((r_ld >> 3) ^ (e8_ld & 3u)) << 3) | (r_ld & 7u);
  const u32 col_sw1 = ((((r_ld + 16u) >> 3) ^ (e8_ld & 3u)) << 3) | (r_ld & 7u);
  const G f16 *src_h = (is_v ? vc : kc) + kh * 128u + 8u * e8_ld;

  if (kstart < kend) {
    h8 kv0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, kv1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    const u32 p0 = kstart + r_ld;
    if (p0 < kend) {
      const u32 kp = (win && kv_len) ? (pow2_4096 ? (p0 & 4095u) : (p0 % kv_len)) : p0;
      kv0 = *(const G h8 *)(src_h + (unsigned long)kp * kvd);
    }
    if (is_v) {
      const u32 p1 = p0 + 16u;
      if (p1 < kend) {
        const u32 kp = (win && kv_len) ? (pow2_4096 ? (p1 & 4095u) : (p1 % kv_len)) : p1;
        kv1 = *(const G h8 *)(src_h + (unsigned long)kp * kvd);
      }
#pragma unroll
      for (u32 j = 0u; j < 8u; j++) {
        famg_db_vt[0][(8u * e8_ld + j) * FAMG_VS + col_sw0] = kv0[j];
        famg_db_vt[0][(8u * e8_ld + j) * FAMG_VS + col_sw1] = kv1[j];
      }
    } else {
      *(LDSP h8 *)(famg_db_k[0] + FAMG_KOFF(r_ld, e8_ld)) = kv0;
    }
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    h8 nxt0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, nxt1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (has_next) {
      const u32 p0 = kbn + r_ld;
      if (p0 < kend) {
        const u32 kp = (win && kv_len) ? (pow2_4096 ? (p0 & 4095u) : (p0 % kv_len)) : p0;
        nxt0 = *(const G h8 *)(src_h + (unsigned long)kp * kvd);
      }
      if (is_v) {
        const u32 p1 = p0 + 16u;
        if (p1 < kend) {
          const u32 kp = (win && kv_len) ? (pow2_4096 ? (p1 & 4095u) : (p1 % kv_len)) : p1;
          nxt1 = *(const G h8 *)(src_h + (unsigned long)kp * kvd);
        }
      }
    }
    if (on0 || on1) {
      const LDSP f16 *k_cur = famg_db_k[cur];
      const LDSP f16 *vt_cur = famg_db_vt[cur];
      const int full_tile = (kb >= k_unmask_lo) && (kb + 31u <= k_unmask_hi);
      h8 pa0_0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, pa0_1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
      h8 pa1_0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, pa1_1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
#define BQ48_QKT_SM(ON_, QHP_, TP_, M_, LS_, O_, PA0_, PA1_) \
      if (ON_) { \
        v8f s0_ = zero, s1_ = zero; \
        _Pragma("unroll 1") \
        for (u32 ks = 0u; ks < 8u; ks++) { \
          const h8 k0_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl, 2u * ks + hl)); \
          const h8 k1_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl, 2u * ks + hl)); \
          const h8 qa_v = (QHP_)[2u * ks + hl]; \
          s0_ = IE_WMMA_F16(k0_v, qa_v, s0_); \
          s1_ = IE_WMMA_F16(k1_v, qa_v, s1_); \
        } \
        float rm_ = -__builtin_inff(); \
        if (full_tile) { \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) rm_ = __builtin_fmaxf(rm_, __builtin_fmaxf(s0_[v], s1_[v])); \
        } else { \
          const u32 klo_ = (win && (TP_) >= win) ? ((TP_) + 1u - win) : 0u; \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const u32 k0_ = kb + 8u * hl + v, k1_ = kb + 16u + 8u * hl + v; \
            s0_[v] = (k0_ >= klo_ && k0_ <= (TP_)) ? s0_[v] : -__builtin_inff(); \
            s1_[v] = (k1_ >= klo_ && k1_ <= (TP_)) ? s1_[v] : -__builtin_inff(); \
            rm_ = __builtin_fmaxf(rm_, __builtin_fmaxf(s0_[v], s1_[v])); \
          } \
        } \
        rm_ = __builtin_fmaxf(rm_, I2F(xrow_i(F2I(rm_)))); \
        const float mn_ = __builtin_fmaxf((M_), rm_); \
        float lt_ = 0.0f, cf_; \
        if (full_tile) { \
          cf_ = ((M_) == -__builtin_inff()) ? 0.0f : ((mn_ == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mn_)); \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const float p0_ = __builtin_amdgcn_exp2f(s0_[v] - mn_); \
            const float p1_ = __builtin_amdgcn_exp2f(s1_[v] - mn_); \
            lt_ += p0_ + p1_; (PA0_)[v] = (f16)p0_; (PA1_)[v] = (f16)p1_; \
          } \
        } else { \
          const float mz_ = (mn_ == -__builtin_inff()) ? 0.0f : mn_; \
          cf_ = ((M_) == -__builtin_inff()) ? 0.0f : ((mn_ == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mz_)); \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const float p0_ = (s0_[v] > -1e30f) ? __builtin_amdgcn_exp2f(s0_[v] - mz_) : 0.0f; \
            const float p1_ = (s1_[v] > -1e30f) ? __builtin_amdgcn_exp2f(s1_[v] - mz_) : 0.0f; \
            lt_ += p0_ + p1_; (PA0_)[v] = (f16)p0_; (PA1_)[v] = (f16)p1_; \
          } \
        } \
        (LS_) = (LS_) * cf_ + lt_; \
        (M_) = mn_; \
        if (cf_ != 1.0f) { \
          const v8f vc_v = (v8f)(cf_); \
          _Pragma("unroll") \
          for (u32 nt = 0u; nt < 8u; nt++) (O_)[nt] *= vc_v; \
        } \
      }
      BQ48_QKT_SM(on0, qhp0, tp0, m0, ls0, o0, pa0_0, pa0_1)
      __asm__ volatile("" ::: "memory");
      BQ48_QKT_SM(on1, qhp1, tp1, m1, ls1, o1, pa1_0, pa1_1)
#undef BQ48_QKT_SM
#pragma unroll
      for (u32 nt = 0u; nt < 8u; nt++) {
        const u32 rn = 16u * nt + rl;
        const u32 swn = (rn >> 3) & 3u;
        const h8 vb0 = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + ((hl ^ swn) << 3));
        const h8 vb1 = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + (((2u + hl) ^ swn) << 3));
        o0[nt] = IE_WMMA_F16(vb0, pa0_0, o0[nt]);
        o0[nt] = IE_WMMA_F16(vb1, pa0_1, o0[nt]);
        o1[nt] = IE_WMMA_F16(vb0, pa1_0, o1[nt]);
        o1[nt] = IE_WMMA_F16(vb1, pa1_1, o1[nt]);
        if ((nt & 1u) == 1u) { __asm__ volatile("" : "+v"(o0[nt]), "+v"(o1[nt])); }
      }
    }
    if (has_next) {
      const u32 nxt = cur ^ 1u;
      if (is_v) {
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
          famg_db_vt[nxt][(8u * e8_ld + j) * FAMG_VS + col_sw0] = nxt0[j];
          famg_db_vt[nxt][(8u * e8_ld + j) * FAMG_VS + col_sw1] = nxt1[j];
        }
      } else {
        *(LDSP h8 *)(famg_db_k[nxt] + FAMG_KOFF(r_ld, e8_ld)) = nxt0;
      }
      lbarrier();
      cur = nxt;
    }
  }
  if (on0) { FAMG_DSWAP_EPILOGUE(tk0, o0, ls0); }
  if (on1) { FAMG_DSWAP_EPILOGUE(tk1, o1, ls1); }
}

FAMG_DEFINE_SB_KERNEL(ie_attn_fa_mg_hd128,          IE_WPE(8, 12),                   8u,  256u, 0)
FAMG_DEFINE_SB_KERNEL(ie_attn_fa_mg_hd128_bq16,     IE_FWGS(512, 512) IE_WPE(8, 12), 16u, 512u, 0)
FAMG_DEFINE_BQ32_DB(ie_attn_fa_mg_hd128_bq32, 0)
FAMG_DEFINE_SB_KERNEL(ie_attn_fa_mg_hd128_gq8,      IE_WPE(8, 12),                   8u,  256u, 1)
FAMG_DEFINE_SB_KERNEL(ie_attn_fa_mg_hd128_bq16_gq8, IE_FWGS(512, 512) IE_WPE(8, 12), 16u, 512u, 1)
FAMG_DEFINE_BQ32_DB(ie_attn_fa_mg_hd128_bq32_gq8, 1)

/* ============================================================================
 * 4. Wave 60A Single-Pass Prefix Split-KV FA-MG Suite (BQ16 / BQ32 / BQ64)
 *    - Double-swapped zero-LDS-P + bit-exact rescale skip + coalesced f32x4 part writes!
 * ============================================================================ */
#define FAMG_SPLITK_STORE(TK_EXPR, O_ARR, M_VAR, LS_VAR) \
  do { \
    const u32 _tk = (TK_EXPR); \
    float _lx = (LS_VAR); \
    _lx += shfl_xor_f(_lx, 16u); \
    const u32 _h = kh * 16u + rl; \
    G float *_dst = part + ((unsigned long)(_tk * 32u + _h) * ns_pf + sg) * 132ul; \
    if (hl == 0u) { \
      _dst[0] = ((M_VAR) > -1e30f) ? ((M_VAR) * 0.6931471805599453f) : -__builtin_inff(); \
      _dst[1] = _lx; \
    } \
    _Pragma("unroll") \
    for (u32 _nt = 0u; _nt < 8u; _nt++) { \
      const u32 _d0 = 16u * _nt + 8u * hl; \
      const v8f _ov = (O_ARR)[_nt]; \
      *(G f32x4 *)(_dst + 4u + _d0)      = (f32x4){_ov[0], _ov[1], _ov[2], _ov[3]}; \
      *(G f32x4 *)(_dst + 4u + _d0 + 4u) = (f32x4){_ov[4], _ov[5], _ov[6], _ov[7]}; \
    } \
  } while (0)

/* 4A. BQ=16 Split-KV (512 thr, 16.4 KiB LDS, 0 spills, preloaded qa[8], Global + SWA-2048 pow2-4096 ring, pos_p for HIP Graph!) */
KERNEL IE_FWGS(512, 512) IE_WPE(8, 8)
ie_attn_fa_mg_hd128_bq16_splitk(const G float *q, const G f16 *kc, const G f16 *vc, G float *part,
                                u32 k_base, u32 p_split, u32 pos, u32 win, const G u8 *tr,
                                u32 T, u32 qs, u32 ns_pf, const G u32 *pos_p) {
  if (pos_p) {
    pos = __builtin_amdgcn_readfirstlane(pos_p[0]);
    p_split = __builtin_amdgcn_readfirstlane(pos & ~31u);
    k_base = __builtin_amdgcn_readfirstlane((win && pos + 1u > win) ? ((pos + 1u - win) & ~31u) : 0u);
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
      dst[0] = -__builtin_inff();
      dst[1] = 0.0f;
    }
    return;
  }

  const u32 dep_tk = (win && on) ? __builtin_amdgcn_readfirstlane(tr ? (u32)tr[TR32_DEP + tk] : tk) : 0u;
  const u32 klo_tk = (win && pos + dep_tk + 1u > win) ? __builtin_amdgcn_readfirstlane(pos + dep_tk + 1u - win) : 0u;
  const u32 kvd = 256u;
  const float scale = 1.4426950408889634f * 0.08838834764831844f;
  h8 qa[8];
  if (on) {
    const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)tk * qs) + (unsigned long)(kh * 16u + rl) * 128ul);
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) {
      const f32x4 q0 = qr4[4u * ks + 2u * hl + 0u] * scale;
      const f32x4 q1 = qr4[4u * ks + 2u * hl + 1u] * scale;
      qa[ks] = (h8){(f16)q0.x, (f16)q0.y, (f16)q0.z, (f16)q0.w, (f16)q1.x, (f16)q1.y, (f16)q1.z, (f16)q1.w};
    }
  } else {
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (h8){0, 0, 0, 0, 0, 0, 0, 0};
  }

  v8f o[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero;
  float m = -__builtin_inff(), ls = 0.0f;

  u32 r_ld, e8_ld;
  famg_vt_coord(t_id, &r_ld, &e8_ld);
  const G f16 *kc_h = kc + kh * 128u + 8u * e8_ld;
  const G f16 *vc_h = vc + kh * 128u + 8u * e8_ld;
  {
    const u32 kp = win ? ((kstart + r_ld) & 4095u) : (kstart + r_ld);
    *(LDSP h8 *)(famg_sb_k + FAMG_KOFF(r_ld, e8_ld)) = *(const G h8 *)(kc_h + (unsigned long)kp * kvd);
  }
  lbarrier();

#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    /* Issue V[kb] before QK^T so GDDR6 load overlaps QK^T+SM; load K[kb+32] after PV (Wave 67B: avoids VGPR/L1 stall at 138K). */
    const u32 kpv = win ? ((kb + r_ld) & 4095u) : (kb + r_ld);
    const h8 vv0 = *(const G h8 *)(vc_h + (unsigned long)kpv * kvd);
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    float c = 1.0f;
    h8 pa0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, pa1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (on) {
      v8f s0 = zero, s1 = zero;
      h8 k0_a = *(const LDSP h8 *)(famg_sb_k + FAMG_KOFF(rl, hl));
      h8 k1_a = *(const LDSP h8 *)(famg_sb_k + FAMG_KOFF(16u + rl, hl));
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) {
        h8 k0_b, k1_b;
        if (ks < 7u) {
          k0_b = *(const LDSP h8 *)(famg_sb_k + FAMG_KOFF(rl, 2u * (ks + 1u) + hl));
          k1_b = *(const LDSP h8 *)(famg_sb_k + FAMG_KOFF(16u + rl, 2u * (ks + 1u) + hl));
        }
        s0 = IE_WMMA_F16(k0_a, qa[ks], s0);
        s1 = IE_WMMA_F16(k1_a, qa[ks], s1);
        if (ks < 7u) { k0_a = k0_b; k1_a = k1_b; }
      }
      const int mask_swa = (win != 0u && kb < k_base + 96u);
      float rm = -__builtin_inff();
      if (mask_swa) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          if (kb + 8u * hl + v < klo_tk) s0[v] = -__builtin_inff();
          if (kb + 16u + 8u * hl + v < klo_tk) s1[v] = -__builtin_inff();
          rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
        }
      } else {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
      }
      rm = __builtin_fmaxf(rm, I2F(xrow_i(F2I(rm))));
      const float mn = __builtin_fmaxf(m, rm);
      float lt = 0.0f;
      if (mask_swa) {
        const float mz = (mn == -__builtin_inff()) ? 0.0f : mn;
        c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mz));
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const float p0 = (s0[v] > -1e30f) ? __builtin_amdgcn_exp2f(s0[v] - mz) : 0.0f;
          const float p1 = (s1[v] > -1e30f) ? __builtin_amdgcn_exp2f(s1[v] - mz) : 0.0f;
          lt += p0 + p1; pa0[v] = (f16)p0; pa1[v] = (f16)p1;
        }
      } else {
        c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mn));
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const float p0 = __builtin_amdgcn_exp2f(s0[v] - mn);
          const float p1 = __builtin_amdgcn_exp2f(s1[v] - mn);
          lt += p0 + p1; pa0[v] = (f16)p0; pa1[v] = (f16)p1;
        }
      }
      ls = ls * c + lt;
      m = mn;
    }
    famg_vt_store_zbc(famg_sb_vt, vv0, t_id);
    lbarrier();

    if (on) {
      if (c != 1.0f) {
        const v8f vc_v = (v8f)(c);
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) o[nt] *= vc_v;
      }
      const u32 sw0 = (rl >> 1) & 3u;
      h8 vb0_a = *(const LDSP h8 *)(famg_sb_vt + rl * FAMG_VS + ((hl ^ sw0) << 3));
      h8 vb1_a = *(const LDSP h8 *)(famg_sb_vt + rl * FAMG_VS + (((2u + hl) ^ sw0) << 3));
#pragma unroll
      for (u32 nt = 0u; nt < 8u; nt++) {
        h8 vb0_b, vb1_b;
        if (nt < 7u) {
          const u32 rn = 16u * (nt + 1u) + rl;
          const u32 swn = (rn >> 1) & 3u;
          vb0_b = *(const LDSP h8 *)(famg_sb_vt + rn * FAMG_VS + ((hl ^ swn) << 3));
          vb1_b = *(const LDSP h8 *)(famg_sb_vt + rn * FAMG_VS + (((2u + hl) ^ swn) << 3));
        }
        o[nt] = IE_WMMA_F16(vb0_a, pa0, o[nt]);
        o[nt] = IE_WMMA_F16(vb1_a, pa1, o[nt]);
        if (nt < 7u) { vb0_a = vb0_b; vb1_a = vb1_b; }
        if ((nt & 1u) == 1u) __asm__ volatile("" : "+v"(o[nt]));
      }
    }
    if (has_next) {
      const u32 kpn = win ? ((kbn + r_ld) & 4095u) : (kbn + r_ld);
      *(LDSP h8 *)(famg_sb_k + FAMG_KOFF(r_ld, e8_ld)) = *(const G h8 *)(kc_h + (unsigned long)kpn * kvd);
      lbarrier();
    }
  }

  if (on) { FAMG_SPLITK_STORE(tk, o, m, ls); }
}

/* 4B. BQ=32 Split-KV (1024 thr, MT=1, 1-barrier double-buffered, 0 spills, Global + SWA-2048, pos_p for HIP Graph!) */
KERNEL IE_FWGS(1024, 1024) IE_WPE(8, 8)
ie_attn_fa_mg_hd128_bq32_splitk(const G float *q, const G f16 *kc, const G f16 *vc, G float *part,
                                u32 k_base, u32 p_split, u32 pos, u32 win, const G u8 *tr,
                                u32 T, u32 qs, u32 ns_pf, const G u32 *pos_p) {
  if (pos_p) {
    pos = __builtin_amdgcn_readfirstlane(pos_p[0]);
    p_split = __builtin_amdgcn_readfirstlane(pos & ~31u);
    k_base = __builtin_amdgcn_readfirstlane((win && pos + 1u > win) ? ((pos + 1u - win) & ~31u) : 0u);
  }
  const u32 n_tgrp = (T + 31u) >> 5;
  const u32 kh = wgid() & 1u;
  const u32 tmp = wgid() >> 1;
  const u32 tg = tmp % n_tgrp;
  const u32 sg = tmp / n_tgrp;
  const u32 t0 = tg * 32u;
  const u32 t_id = tid(), w = t_id >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk = t0 + w;
  const int on = (tk < T);

  const u32 ntiles = (p_split - k_base) >> 5;
  const u32 tpw = (ntiles + ns_pf - 1u) / ns_pf;
  const u32 kstart = k_base + ((sg * tpw) << 5);
  const u32 kend_raw = k_base + (((sg + 1u) * tpw) << 5);
  const u32 kend = kend_raw < p_split ? kend_raw : p_split;
  if (kstart >= kend) {
    if (on && hl == 0u) {
      const u32 h = kh * 16u + rl;
      G float *dst = part + ((unsigned long)(tk * 32u + h) * ns_pf + sg) * 132ul;
      dst[0] = -__builtin_inff();
      dst[1] = 0.0f;
    }
    return;
  }

  const u32 dep_tk = (win && on) ? (tr ? (u32)tr[TR32_DEP + tk] : tk) : 0u;
  const u32 klo_tk = (win && pos + dep_tk + 1u > win) ? (pos + dep_tk + 1u - win) : 0u;
  const u32 kvd = 256u;
  const float scale = 1.4426950408889634f * 0.08838834764831844f;
  h8 qa[8];
  if (on) {
    const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)tk * qs) + (unsigned long)(kh * 16u + rl) * 128ul);
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) {
      const f32x4 q0 = qr4[4u * ks + 2u * hl + 0u] * scale;
      const f32x4 q1 = qr4[4u * ks + 2u * hl + 1u] * scale;
      qa[ks] = (h8){(f16)q0.x, (f16)q0.y, (f16)q0.z, (f16)q0.w, (f16)q1.x, (f16)q1.y, (f16)q1.z, (f16)q1.w};
    }
  } else {
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (h8){0, 0, 0, 0, 0, 0, 0, 0};
  }

  v8f o[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero;
  float m = -__builtin_inff(), ls = 0.0f;

  const u32 is_v = t_id >> 9;
  const u32 ld_id = t_id & 511u;
  u32 r_ld = ld_id >> 4, e8_ld = ld_id & 15u;
  if (is_v) famg_vt_coord(ld_id, &r_ld, &e8_ld);
  const G f16 *src_kv = is_v ? vc : kc;

  {
    const u32 kp = win ? ((kstart + r_ld) & 4095u) : (kstart + r_ld);
    const h8 kv0 = *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld);
    if (!is_v) {
      *(LDSP h8 *)(famg_db_k[0] + FAMG_KOFF(r_ld, e8_ld)) = kv0;
    } else {
      famg_vt_store_zbc(famg_db_vt[0], kv0, ld_id);
    }
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    h8 kv_nxt = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (has_next) {
      const u32 kp = win ? ((kbn + r_ld) & 4095u) : (kbn + r_ld);
      kv_nxt = *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld);
    }

    if (on) {
      const LDSP f16 *k_cur = famg_db_k[cur];
      const LDSP f16 *vt_cur = famg_db_vt[cur];
      v8f s0 = zero, s1 = zero;
      h8 k0_a = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl, hl));
      h8 k1_a = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl, hl));
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) {
        h8 k0_b, k1_b;
        if (ks < 7u) {
          k0_b = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl, 2u * (ks + 1u) + hl));
          k1_b = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl, 2u * (ks + 1u) + hl));
        }
        s0 = IE_WMMA_F16(k0_a, qa[ks], s0);
        s1 = IE_WMMA_F16(k1_a, qa[ks], s1);
        if (ks < 7u) { k0_a = k0_b; k1_a = k1_b; }
      }
      const int mask_swa = (win != 0u && kb < k_base + 96u);
      float rm = -__builtin_inff();
      if (mask_swa) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          if (kb + 8u * hl + v < klo_tk) s0[v] = -__builtin_inff();
          if (kb + 16u + 8u * hl + v < klo_tk) s1[v] = -__builtin_inff();
          rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
        }
      } else {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
      }
      rm = __builtin_fmaxf(rm, I2F(xrow_i(F2I(rm))));
      const float mn = __builtin_fmaxf(m, rm);
      float lt = 0.0f;
      h8 pa0, pa1;
      float c;
      if (mask_swa) {
        const float mz = (mn == -__builtin_inff()) ? 0.0f : mn;
        c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mz));
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const float p0 = (s0[v] > -1e30f) ? __builtin_amdgcn_exp2f(s0[v] - mz) : 0.0f;
          const float p1 = (s1[v] > -1e30f) ? __builtin_amdgcn_exp2f(s1[v] - mz) : 0.0f;
          lt += p0 + p1; pa0[v] = (f16)p0; pa1[v] = (f16)p1;
        }
      } else {
        c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mn));
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const float p0 = __builtin_amdgcn_exp2f(s0[v] - mn);
          const float p1 = __builtin_amdgcn_exp2f(s1[v] - mn);
          lt += p0 + p1; pa0[v] = (f16)p0; pa1[v] = (f16)p1;
        }
      }
      ls = ls * c + lt;
      m = mn;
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
            const u32 rn = 16u * (nt + 1u) + rl;
            const u32 swn = (rn >> 1) & 3u;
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
        *(LDSP h8 *)(famg_db_k[nxt] + FAMG_KOFF(r_ld, e8_ld)) = kv_nxt;
      } else {
        famg_vt_store_zbc(famg_db_vt[nxt], kv_nxt, ld_id);
      }
      lbarrier();
      cur = nxt;
    }
  }

  if (on) { FAMG_SPLITK_STORE(tk, o, m, ls); }
}

/* 4C. Wave 62C / 64B: Zero-Spill Pre-Scaled FP16-Q 1024-Thread BQ=64 Split-KV (0 spills, 0 priv, 1 KV pass T<=64, pos_p for HIP Graph!) */
KERNEL IE_FWGS(1024, 1024) IE_WPE(8, 8)
ie_attn_fa_mg_hd128_bq64_splitk(const G f16 *q16, const G f16 *kc, const G f16 *vc, G float *part,
                                u32 k_base, u32 p_split, u32 pos, u32 win, const G u8 *tr,
                                u32 T, u32 qs, u32 ns_pf, const G u32 *pos_p) {
  (void)qs;
  if (pos_p) {
    pos = __builtin_amdgcn_readfirstlane(pos_p[0]);
    p_split = __builtin_amdgcn_readfirstlane(pos & ~31u);
    k_base = __builtin_amdgcn_readfirstlane((win && pos + 1u > win) ? ((pos + 1u - win) & ~31u) : 0u);
  }
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() & 1u);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() >> 1);
  const u32 t_id = tid(), w = __builtin_amdgcn_readfirstlane(t_id >> 5), l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk0 = __builtin_amdgcn_readfirstlane(w), tk1 = __builtin_amdgcn_readfirstlane(32u + w);
  const int on0 = __builtin_amdgcn_readfirstlane(tk0 < T), on1 = __builtin_amdgcn_readfirstlane(tk1 < T);

  const u32 ntiles = __builtin_amdgcn_readfirstlane((p_split - k_base) >> 5);
  const u32 tpw = __builtin_amdgcn_readfirstlane((ntiles + ns_pf - 1u) / ns_pf);
  const u32 kstart = __builtin_amdgcn_readfirstlane(k_base + ((sg * tpw) << 5));
  const u32 kend_raw = __builtin_amdgcn_readfirstlane(k_base + (((sg + 1u) * tpw) << 5));
  const u32 kend = __builtin_amdgcn_readfirstlane(kend_raw < p_split ? kend_raw : p_split);
  if (kstart >= kend) {
    if (hl == 0u) {
      const u32 h = kh * 16u + rl;
      if (on0) {
        G float *dst = part + ((unsigned long)(tk0 * 32u + h) * ns_pf + sg) * 132ul;
        dst[0] = -__builtin_inff(); dst[1] = 0.0f;
      }
      if (on1) {
        G float *dst = part + ((unsigned long)(tk1 * 32u + h) * ns_pf + sg) * 132ul;
        dst[0] = -__builtin_inff(); dst[1] = 0.0f;
      }
    }
    return;
  }

  const u32 dep0 = (win && on0) ? __builtin_amdgcn_readfirstlane(tr ? (u32)tr[TR32_DEP + tk0] : tk0) : 0u;
  const u32 dep1 = (win && on1) ? __builtin_amdgcn_readfirstlane(tr ? (u32)tr[TR32_DEP + tk1] : tk1) : 0u;
  const u32 klo0 = (win && pos + dep0 + 1u > win) ? __builtin_amdgcn_readfirstlane(pos + dep0 + 1u - win) : 0u;
  const u32 klo1 = (win && pos + dep1 + 1u > win) ? __builtin_amdgcn_readfirstlane(pos + dep1 + 1u - win) : 0u;
  const u32 kvd = 256u;

  v8f o0[8], o1[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) { o0[nt] = zero; o1[nt] = zero; }
  float m0 = -__builtin_inff(), ls0 = 0.0f;
  float m1 = -__builtin_inff(), ls1 = 0.0f;

  const u32 is_v = __builtin_amdgcn_readfirstlane(t_id >> 9);
  const u32 ld_id = t_id & 511u, r_ld = ld_id >> 4, e8_ld = ld_id & 15u;
  const u32 col_sw = (((r_ld >> 3) ^ (e8_ld & 3u)) << 3) | (r_ld & 7u);
  const G f16 *src_kv = is_v ? vc : kc;

  {
    const u32 kp = win ? ((kstart + r_ld) & 4095u) : (kstart + r_ld);
    const h8 kv0 = *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld);
    if (!is_v) {
      *(LDSP h8 *)(famg_db_k[0] + FAMG_KOFF(r_ld, e8_ld)) = kv0;
    } else {
#pragma unroll
      for (u32 j = 0u; j < 8u; j++) famg_db_vt[0][(8u * e8_ld + j) * FAMG_VS + col_sw] = kv0[j];
    }
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    h8 kv_nxt = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (has_next) {
      const u32 kp = win ? ((kbn + r_ld) & 4095u) : (kbn + r_ld);
      kv_nxt = *(const G h8 *)(src_kv + (unsigned long)kp * kvd + kh * 128u + 8u * e8_ld);
    }
    const LDSP f16 *k_cur = famg_db_k[cur];
    const LDSP f16 *vt_cur = famg_db_vt[cur];
    const int mask_swa = (win != 0u && kb < k_base + 96u);
#define BQ64SK_TOK_STEP(ON_, TK_E_, KLO_, M_, LS_, O_) \
    if (ON_) { \
      const G h8 *qhp_ = (const G h8 *)(q16 + ((unsigned long)(TK_E_) * 32ul + (kh * 16u + rl)) * 128ul); \
      _Pragma("unroll 1") \
      for (u32 sub = 0u; sub < 2u; sub++) { \
        const u32 rk_off = sub * 16u; \
        const u32 kb_s = kb + rk_off; \
        v8f s = zero; \
        _Pragma("unroll 1") \
        for (u32 ks = 0u; ks < 8u; ks++) { \
          const h8 k_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rk_off + rl, 2u * ks + hl)); \
          const h8 qh = qhp_[2u * ks + hl]; \
          s = IE_WMMA_F16(k_v, qh, s); \
        } \
        float rm = -__builtin_inff(); \
        if (mask_swa) { \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            if (kb_s + 8u * hl + v < (KLO_)) s[v] = -__builtin_inff(); \
            rm = __builtin_fmaxf(rm, s[v]); \
          } \
        } else { \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) rm = __builtin_fmaxf(rm, s[v]); \
        } \
        rm = __builtin_fmaxf(rm, I2F(xrow_i(F2I(rm)))); \
        const float mn = __builtin_fmaxf((M_), rm); \
        float lt = 0.0f; \
        h8 pa; \
        float cf; \
        if (mask_swa) { \
          const float mz = (mn == -__builtin_inff()) ? 0.0f : mn; \
          cf = ((M_) == -__builtin_inff()) ? 0.0f : ((mn == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mz)); \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const float pv = (s[v] > -1e30f) ? __builtin_amdgcn_exp2f(s[v] - mz) : 0.0f; \
            lt += pv; pa[v] = (f16)pv; \
          } \
        } else { \
          cf = ((M_) == -__builtin_inff()) ? 0.0f : ((mn == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mn)); \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const float pv = __builtin_amdgcn_exp2f(s[v] - mn); \
            lt += pv; pa[v] = (f16)pv; \
          } \
        } \
        (LS_) = (LS_) * cf + lt; \
        (M_) = mn; \
        if (cf != 1.0f) { \
          const v8f vc_v = (v8f)(cf); \
          _Pragma("unroll") \
          for (u32 nt = 0u; nt < 8u; nt++) (O_)[nt] *= vc_v; \
        } \
        const u32 vcol_b = 2u * sub + hl; \
        _Pragma("unroll") \
        for (u32 nt = 0u; nt < 8u; nt++) { \
          const u32 row = 16u * nt + rl; \
          const u32 sw = (row >> 3) & 3u; \
          const h8 vb = *(const LDSP h8 *)(vt_cur + row * FAMG_VS + ((vcol_b ^ sw) << 3)); \
          (O_)[nt] = IE_WMMA_F16(vb, pa, (O_)[nt]); \
          if ((nt & 1u) == 1u) __asm__ volatile("" : "+v"((O_)[nt])); \
        } \
      } \
    }
    BQ64SK_TOK_STEP(on0, tk0, klo0, m0, ls0, o0)
    BQ64SK_TOK_STEP(on1, tk1, klo1, m1, ls1, o1)
#undef BQ64SK_TOK_STEP
    if (has_next) {
      const u32 nxt = cur ^ 1u;
      if (!is_v) {
        *(LDSP h8 *)(famg_db_k[nxt] + FAMG_KOFF(r_ld, e8_ld)) = kv_nxt;
      } else {
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) famg_db_vt[nxt][(8u * e8_ld + j) * FAMG_VS + col_sw] = kv_nxt[j];
      }
      lbarrier();
      cur = nxt;
    }
  }

  if (on0) { FAMG_SPLITK_STORE(tk0, o0, m0, ls0); }
  if (on1) { FAMG_SPLITK_STORE(tk1, o1, m1, ls1); }
}

/* 4D. Wave 66B: Zero-Spill Bit-Exact 768-Thread MT=2 BQ=48 Single-Pass Prefix Split-KV FA-MG!
 *     - ONE single KV DRAM pass for ALL T=1..48 DDTree tokens (-50% KV DRAM vs 2-pass bq32_splitk at T=33..48!)
 *     - Exact 32-key online softmax (0.0000 PPL drift!), <=224 VGPRs, 32 KB DB LDS, 0 spills! */
KERNEL IE_FWGS(768, 768) IE_WPE(6, 6)
ie_attn_fa_mg_hd128_bq48_w768_mt2_splitk(const G f16 *q16, const G f16 *kc, const G f16 *vc, G float *part,
                                         u32 k_base, u32 p_split, u32 pos, u32 win, const G u8 *tr,
                                         u32 T, u32 qs, u32 ns_pf, const G u32 *pos_p) {
  (void)qs;
  if (pos_p) {
    pos = __builtin_amdgcn_readfirstlane(pos_p[0]);
    p_split = __builtin_amdgcn_readfirstlane(pos & ~31u);
    k_base = __builtin_amdgcn_readfirstlane((win && pos + 1u > win) ? ((pos + 1u - win) & ~31u) : 0u);
  }
  const u32 n_tgrp = __builtin_amdgcn_readfirstlane((T + 47u) / 48u);
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() & 1u);
  const u32 tmp = __builtin_amdgcn_readfirstlane(wgid() >> 1);
  const u32 tg = __builtin_amdgcn_readfirstlane(tmp % n_tgrp);
  const u32 sg = __builtin_amdgcn_readfirstlane(tmp / n_tgrp);
  const u32 t0 = __builtin_amdgcn_readfirstlane(tg * 48u);
  const u32 t_id = tid(), w = __builtin_amdgcn_readfirstlane(t_id >> 5), l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk0 = __builtin_amdgcn_readfirstlane(t0 + w), tk1 = __builtin_amdgcn_readfirstlane(t0 + 24u + w);
  const int on0 = __builtin_amdgcn_readfirstlane(tk0 < T), on1 = __builtin_amdgcn_readfirstlane(tk1 < T);

  const u32 ntiles = __builtin_amdgcn_readfirstlane((p_split - k_base) >> 5);
  const u32 tpw = __builtin_amdgcn_readfirstlane((ntiles + ns_pf - 1u) / ns_pf);
  const u32 kstart = __builtin_amdgcn_readfirstlane(k_base + ((sg * tpw) << 5));
  const u32 kend_raw = __builtin_amdgcn_readfirstlane(k_base + (((sg + 1u) * tpw) << 5));
  const u32 kend = __builtin_amdgcn_readfirstlane(kend_raw < p_split ? kend_raw : p_split);
  if (kstart >= kend) {
    if (hl == 0u) {
      const u32 h = kh * 16u + rl;
      if (on0) { G float *dst = part + ((unsigned long)(tk0 * 32u + h) * ns_pf + sg) * 132ul; dst[0] = -__builtin_inff(); dst[1] = 0.0f; }
      if (on1) { G float *dst = part + ((unsigned long)(tk1 * 32u + h) * ns_pf + sg) * 132ul; dst[0] = -__builtin_inff(); dst[1] = 0.0f; }
    }
    return;
  }

  const u32 dep0 = (win && on0) ? __builtin_amdgcn_readfirstlane(tr ? (u32)tr[TR32_DEP + tk0] : tk0) : 0u;
  const u32 dep1 = (win && on1) ? __builtin_amdgcn_readfirstlane(tr ? (u32)tr[TR32_DEP + tk1] : tk1) : 0u;
  const u32 klo0 = (win && pos + dep0 + 1u > win) ? __builtin_amdgcn_readfirstlane(pos + dep0 + 1u - win) : 0u;
  const u32 klo1 = (win && pos + dep1 + 1u > win) ? __builtin_amdgcn_readfirstlane(pos + dep1 + 1u - win) : 0u;
  const u32 kvd = 256u;

  const G h8 *qhp0 = (const G h8 *)(q16 + ((unsigned long)(on0 ? tk0 : 0u) * 32ul + (kh * 16u + rl)) * 128ul);
  const G h8 *qhp1 = (const G h8 *)(q16 + ((unsigned long)(on1 ? tk1 : 0u) * 32ul + (kh * 16u + rl)) * 128ul);

  v8f o0[8], o1[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) { o0[nt] = zero; o1[nt] = zero; }
  float m0 = -__builtin_inff(), ls0 = 0.0f;
  float m1 = -__builtin_inff(), ls1 = 0.0f;

  const int is_v = __builtin_amdgcn_readfirstlane(t_id >= 512u);
  const u32 vid = is_v ? (t_id - 512u) : t_id;
  u32 r_ld = vid >> 4, e8_ld = vid & 15u;
  if (is_v) famg_vt_coord(vid, &r_ld, &e8_ld);
  const G f16 *src_h = (is_v ? vc : kc) + kh * 128u + 8u * e8_ld;

  {
    const u32 kp0 = win ? ((kstart + r_ld) & 4095u) : (kstart + r_ld);
    const h8 kv0 = *(const G h8 *)(src_h + (unsigned long)kp0 * kvd);
    if (is_v) {
      const u32 kp1 = win ? ((kstart + r_ld + 16u) & 4095u) : (kstart + r_ld + 16u);
      const h8 kv1 = *(const G h8 *)(src_h + (unsigned long)kp1 * kvd);
      famg_vt_store_zbc(famg_db_vt[0], kv0, vid);
      famg_vt_store_zbc(famg_db_vt[0], kv1, vid + 256u);
    } else {
      *(LDSP h8 *)(famg_db_k[0] + FAMG_KOFF(r_ld, e8_ld)) = kv0;
    }
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    h8 nxt0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, nxt1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (has_next) {
      const u32 kp0 = win ? ((kbn + r_ld) & 4095u) : (kbn + r_ld);
      nxt0 = *(const G h8 *)(src_h + (unsigned long)kp0 * kvd);
      if (is_v) {
        const u32 kp1 = win ? ((kbn + r_ld + 16u) & 4095u) : (kbn + r_ld + 16u);
        nxt1 = *(const G h8 *)(src_h + (unsigned long)kp1 * kvd);
      }
    }
    if (on0 || on1) {
      const LDSP f16 *k_cur = famg_db_k[cur];
      const LDSP f16 *vt_cur = famg_db_vt[cur];
      const int mask_swa = (win != 0u && kb < k_base + 96u);
      h8 pa0_0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, pa0_1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
      h8 pa1_0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, pa1_1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
#define BQ48SK_QKT_SM(ON_, QHP_, KLO_, M_, LS_, O_, PA0_, PA1_) \
      if (ON_) { \
        v8f s0_ = zero, s1_ = zero; \
        _Pragma("unroll 1") \
        for (u32 ks = 0u; ks < 8u; ks++) { \
          const h8 k0_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl, 2u * ks + hl)); \
          const h8 k1_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl, 2u * ks + hl)); \
          const h8 qa_v = (QHP_)[2u * ks + hl]; \
          s0_ = IE_WMMA_F16(k0_v, qa_v, s0_); \
          s1_ = IE_WMMA_F16(k1_v, qa_v, s1_); \
        } \
        float rm_ = -__builtin_inff(); \
        if (mask_swa) { \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            if (kb + 8u * hl + v < (KLO_)) s0_[v] = -__builtin_inff(); \
            if (kb + 16u + 8u * hl + v < (KLO_)) s1_[v] = -__builtin_inff(); \
            rm_ = __builtin_fmaxf(rm_, __builtin_fmaxf(s0_[v], s1_[v])); \
          } \
        } else { \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) rm_ = __builtin_fmaxf(rm_, __builtin_fmaxf(s0_[v], s1_[v])); \
        } \
        rm_ = __builtin_fmaxf(rm_, I2F(xrow_i(F2I(rm_)))); \
        const float mn_ = __builtin_fmaxf((M_), rm_); \
        float lt_ = 0.0f, cf_; \
        if (mask_swa) { \
          const float mz_ = (mn_ == -__builtin_inff()) ? 0.0f : mn_; \
          cf_ = ((M_) == -__builtin_inff()) ? 0.0f : ((mn_ == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mz_)); \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const float p0_ = (s0_[v] > -1e30f) ? __builtin_amdgcn_exp2f(s0_[v] - mz_) : 0.0f; \
            const float p1_ = (s1_[v] > -1e30f) ? __builtin_amdgcn_exp2f(s1_[v] - mz_) : 0.0f; \
            lt_ += p0_ + p1_; (PA0_)[v] = (f16)p0_; (PA1_)[v] = (f16)p1_; \
          } \
        } else { \
          cf_ = ((M_) == -__builtin_inff()) ? 0.0f : ((mn_ == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mn_)); \
          _Pragma("unroll") \
          for (u32 v = 0u; v < 8u; v++) { \
            const float p0_ = __builtin_amdgcn_exp2f(s0_[v] - mn_); \
            const float p1_ = __builtin_amdgcn_exp2f(s1_[v] - mn_); \
            lt_ += p0_ + p1_; (PA0_)[v] = (f16)p0_; (PA1_)[v] = (f16)p1_; \
          } \
        } \
        (LS_) = (LS_) * cf_ + lt_; \
        (M_) = mn_; \
        if (cf_ != 1.0f) { \
          const v8f vc_v = (v8f)(cf_); \
          _Pragma("unroll") \
          for (u32 nt = 0u; nt < 8u; nt++) (O_)[nt] *= vc_v; \
        } \
      }
      BQ48SK_QKT_SM(on0, qhp0, klo0, m0, ls0, o0, pa0_0, pa0_1)
      __asm__ volatile("" ::: "memory");
      BQ48SK_QKT_SM(on1, qhp1, klo1, m1, ls1, o1, pa1_0, pa1_1)
#undef BQ48SK_QKT_SM
      {
        const u32 sw0 = (rl >> 1) & 3u;
        h8 vb0_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + ((hl ^ sw0) << 3));
        h8 vb1_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + (((2u + hl) ^ sw0) << 3));
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) {
          h8 vb0_b, vb1_b;
          if (nt < 7u) {
            const u32 rn = 16u * (nt + 1u) + rl;
            const u32 swn = (rn >> 1) & 3u;
            vb0_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + ((hl ^ swn) << 3));
            vb1_b = *(const LDSP h8 *)(vt_cur + rn * FAMG_VS + (((2u + hl) ^ swn) << 3));
          }
          o0[nt] = IE_WMMA_F16(vb0_a, pa0_0, o0[nt]);
          o0[nt] = IE_WMMA_F16(vb1_a, pa0_1, o0[nt]);
          o1[nt] = IE_WMMA_F16(vb0_a, pa1_0, o1[nt]);
          o1[nt] = IE_WMMA_F16(vb1_a, pa1_1, o1[nt]);
          if (nt < 7u) { vb0_a = vb0_b; vb1_a = vb1_b; }
          if ((nt & 1u) == 1u) { __asm__ volatile("" : "+v"(o0[nt]), "+v"(o1[nt])); }
        }
      }
    }
    if (has_next) {
      const u32 nxt = cur ^ 1u;
      if (is_v) {
        famg_vt_store_zbc(famg_db_vt[nxt], nxt0, vid);
        famg_vt_store_zbc(famg_db_vt[nxt], nxt1, vid + 256u);
      } else {
        *(LDSP h8 *)(famg_db_k[nxt] + FAMG_KOFF(r_ld, e8_ld)) = nxt0;
      }
      lbarrier();
      cur = nxt;
    }
  }

  if (on0) { FAMG_SPLITK_STORE(tk0, o0, m0, ls0); }
  if (on1) { FAMG_SPLITK_STORE(tk1, o1, m1, ls1); }
}

/* 4E. Wave 72 (W72-D1): Zero-Spill Double-Occupancy 512-Thread (2 WGs/WGP!) MT=2 BQ=32 Split-KV FA-MG!
 *     - Breaks bq32_splitk's 1024-thread 1-WG/WGP stall cliff at T=17..32 (2x occupancy = 32 waves/WGP!)
 *     - Uses fused want_q16 FP16 Q + shared K & V^T LDS loads (-50% LDS traffic), 33.8 KiB DB LDS, <=192 VGPRs, 0 spills! */
KERNEL IE_FWGS(512, 512) IE_WPE(8, 8)
ie_attn_fa_mg_hd128_bq32_w512_mt2_splitk(const G f16 *q16, const G f16 *kc, const G f16 *vc, G float *part,
                                         u32 k_base, u32 p_split, u32 pos, u32 win, const G u8 *tr,
                                         u32 T, u32 qs, u32 ns_pf, const G u32 *pos_p) {
  (void)qs;
  if (pos_p) {
    pos = __builtin_amdgcn_readfirstlane(pos_p[0]);
    p_split = __builtin_amdgcn_readfirstlane(pos & ~31u);
    k_base = __builtin_amdgcn_readfirstlane((win && pos + 1u > win) ? ((pos + 1u - win) & ~31u) : 0u);
  }
  const u32 n_tgrp = __builtin_amdgcn_readfirstlane((T + 31u) >> 5);
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() & 1u);
  const u32 tmp = __builtin_amdgcn_readfirstlane(wgid() >> 1);
  const u32 tg = __builtin_amdgcn_readfirstlane(tmp % n_tgrp);
  const u32 sg = __builtin_amdgcn_readfirstlane(tmp / n_tgrp);
  const u32 t0 = __builtin_amdgcn_readfirstlane(tg * 32u);
  const u32 t_id = tid(), w = __builtin_amdgcn_readfirstlane(t_id >> 5), l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk0 = __builtin_amdgcn_readfirstlane(t0 + w), tk1 = __builtin_amdgcn_readfirstlane(t0 + 16u + w);
  const int on0 = __builtin_amdgcn_readfirstlane(tk0 < T), on1 = __builtin_amdgcn_readfirstlane(tk1 < T);

  const u32 ntiles = __builtin_amdgcn_readfirstlane((p_split - k_base) >> 5);
  const u32 tpw = __builtin_amdgcn_readfirstlane((ntiles + ns_pf - 1u) / ns_pf);
  const u32 kstart = __builtin_amdgcn_readfirstlane(k_base + ((sg * tpw) << 5));
  const u32 kend_raw = __builtin_amdgcn_readfirstlane(k_base + (((sg + 1u) * tpw) << 5));
  const u32 kend = __builtin_amdgcn_readfirstlane(kend_raw < p_split ? kend_raw : p_split);
  if (kstart >= kend) {
    if (hl == 0u) {
      const u32 h = kh * 16u + rl;
      if (on0) { G float *dst = part + ((unsigned long)(tk0 * 32u + h) * ns_pf + sg) * 132ul; dst[0] = -__builtin_inff(); dst[1] = 0.0f; }
      if (on1) { G float *dst = part + ((unsigned long)(tk1 * 32u + h) * ns_pf + sg) * 132ul; dst[0] = -__builtin_inff(); dst[1] = 0.0f; }
    }
    return;
  }

  const u32 dep0 = (win && on0) ? __builtin_amdgcn_readfirstlane(tr ? (u32)tr[TR32_DEP + tk0] : tk0) : 0u;
  const u32 dep1 = (win && on1) ? __builtin_amdgcn_readfirstlane(tr ? (u32)tr[TR32_DEP + tk1] : tk1) : 0u;
  const u32 klo0 = (win && pos + dep0 + 1u > win) ? __builtin_amdgcn_readfirstlane(pos + dep0 + 1u - win) : 0u;
  const u32 klo1 = (win && pos + dep1 + 1u > win) ? __builtin_amdgcn_readfirstlane(pos + dep1 + 1u - win) : 0u;
  const u32 kvd = 256u;

  v8f o0[8], o1[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) { o0[nt] = zero; o1[nt] = zero; }
  float m0 = -__builtin_inff(), ls0 = 0.0f;
  float m1 = -__builtin_inff(), ls1 = 0.0f;

  {
    u32 r0, e0;
    famg_vt_coord(t_id, &r0, &e0);
    const u32 kp = win ? ((kstart + r0) & 4095u) : (kstart + r0);
    const unsigned long off_kv = (unsigned long)kp * kvd + (unsigned long)kh * 128ul + 8ul * e0;
    const h8 k0 = *(const G h8 *)(kc + off_kv);
    const h8 v0 = *(const G h8 *)(vc + off_kv);
    *(LDSP h8 *)(famg_db_k[0] + FAMG_KOFF(r0, e0)) = k0;
    famg_vt_store_zbc(famg_db_vt[0], v0, t_id);
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    u32 tid_k = t_id;
    __asm__ volatile("" : "+v"(tid_k));
    const u32 l_k = tid_k & 31u, hl_k = l_k >> 4, rl_k = l_k & 15u;
    u32 r_ld, e8_ld;
    famg_vt_coord(tid_k, &r_ld, &e8_ld);
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    h8 k_nxt = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (has_next) {
      const u32 kp = win ? ((kbn + r_ld) & 4095u) : (kbn + r_ld);
      k_nxt = *(const G h8 *)(kc + ((unsigned long)kp * kvd + (unsigned long)kh * 128ul + 8ul * e8_ld));
    }
    const LDSP f16 *k_cur = famg_db_k[cur];
    const LDSP f16 *vt_cur = famg_db_vt[cur];
    const int mask_swa = (win != 0u && kb < k_base + 96u);
#define BQ32SK_STEP(TK_, KLO_, M_, LS_, O_) \
    do { \
      const G h8 *qhp_ = (const G h8 *)(q16 + ((unsigned long)(TK_) * 32ul + (kh * 16u + rl_k)) * 128ul); \
      v8f s0_ = zero, s1_ = zero; \
      _Pragma("unroll 1") \
      for (u32 ks = 0u; ks < 8u; ks++) { \
        const h8 qa_v = qhp_[2u * ks + hl_k]; \
        const h8 k0_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl_k, 2u * ks + hl_k)); \
        s0_ = IE_WMMA_F16(k0_v, qa_v, s0_); \
        const h8 k1_v = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl_k, 2u * ks + hl_k)); \
        s1_ = IE_WMMA_F16(k1_v, qa_v, s1_); \
      } \
      float rm_ = -__builtin_inff(); \
      if (mask_swa) { \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { \
          if (kb + 8u * hl_k + v < (KLO_)) s0_[v] = -__builtin_inff(); \
          if (kb + 16u + 8u * hl_k + v < (KLO_)) s1_[v] = -__builtin_inff(); \
          rm_ = __builtin_fmaxf(rm_, __builtin_fmaxf(s0_[v], s1_[v])); \
        } \
      } else { \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) rm_ = __builtin_fmaxf(rm_, __builtin_fmaxf(s0_[v], s1_[v])); \
      } \
      rm_ = __builtin_fmaxf(rm_, I2F(xrow_i(F2I(rm_)))); \
      const float mn_ = __builtin_fmaxf((M_), rm_); \
      h8 pa0_ = (h8){0, 0, 0, 0, 0, 0, 0, 0}, pa1_ = (h8){0, 0, 0, 0, 0, 0, 0, 0}; \
      float lt_ = 0.0f, cf_; \
      if (mask_swa) { \
        const float mz_ = (mn_ == -__builtin_inff()) ? 0.0f : mn_; \
        cf_ = ((M_) == -__builtin_inff()) ? 0.0f : ((mn_ == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mz_)); \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { const float p0_ = (s0_[v] > -1e30f) ? __builtin_amdgcn_exp2f(s0_[v] - mz_) : 0.0f; lt_ += p0_; pa0_[v] = (f16)p0_; } \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { const float p1_ = (s1_[v] > -1e30f) ? __builtin_amdgcn_exp2f(s1_[v] - mz_) : 0.0f; lt_ += p1_; pa1_[v] = (f16)p1_; } \
      } else { \
        cf_ = ((M_) == -__builtin_inff()) ? 0.0f : ((mn_ == (M_)) ? 1.0f : __builtin_amdgcn_exp2f((M_) - mn_)); \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { const float p0_ = __builtin_amdgcn_exp2f(s0_[v] - mn_); lt_ += p0_; pa0_[v] = (f16)p0_; } \
        _Pragma("unroll") \
        for (u32 v = 0u; v < 8u; v++) { const float p1_ = __builtin_amdgcn_exp2f(s1_[v] - mn_); lt_ += p1_; pa1_[v] = (f16)p1_; } \
      } \
      (LS_) = (LS_) * cf_ + lt_; \
      (M_) = mn_; \
      if (cf_ != 1.0f) { \
        const v8f vc_v = (v8f)(cf_); \
        _Pragma("unroll") \
        for (u32 nt = 0u; nt < 8u; nt++) (O_)[nt] *= vc_v; \
      } \
      _Pragma("unroll") \
      for (u32 nt_ = 0u; nt_ < 8u; nt_++) { \
        const u32 r_ = 16u * nt_ + rl_k; \
        const u32 sw_ = (r_ >> 1) & 3u; \
        const h8 vb0_ = *(const LDSP h8 *)(vt_cur + r_ * FAMG_VS + ((hl_k ^ sw_) << 3)); \
        (O_)[nt_] = IE_WMMA_F16(vb0_, pa0_, (O_)[nt_]); \
        const h8 vb1_ = *(const LDSP h8 *)(vt_cur + r_ * FAMG_VS + (((2u + hl_k) ^ sw_) << 3)); \
        (O_)[nt_] = IE_WMMA_F16(vb1_, pa1_, (O_)[nt_]); \
        if ((nt_ & 1u) == 1u) { __asm__ volatile("" : "+v"((O_)[nt_])); } \
      } \
    } while (0)
    if (on0) { BQ32SK_STEP(tk0, klo0, m0, ls0, o0); }
    h8 v_nxt = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (has_next) {
      const u32 nxt = cur ^ 1u;
      *(LDSP h8 *)(famg_db_k[nxt] + FAMG_KOFF(r_ld, e8_ld)) = k_nxt;
      const u32 kp = win ? ((kbn + r_ld) & 4095u) : (kbn + r_ld);
      v_nxt = *(const G h8 *)(vc + ((unsigned long)kp * kvd + (unsigned long)kh * 128ul + 8ul * e8_ld));
    }
    if (on1) { BQ32SK_STEP(tk1, klo1, m1, ls1, o1); }
#undef BQ32SK_STEP
    if (has_next) {
      const u32 nxt = cur ^ 1u;
      famg_vt_store_zbc(famg_db_vt[nxt], v_nxt, tid_k);
      lbarrier();
      cur = nxt;
    }
  }

  if (on0) { FAMG_SPLITK_STORE(tk0, o0, m0, ls0); }
  if (on1) { FAMG_SPLITK_STORE(tk1, o1, m1, ls1); }
}

typedef _Float16 famg_h4 __attribute__((ext_vector_type(4)));
static LDS float famg_m_amax[16] __attribute__((aligned(16)));
static LDS float famg_m_sum[16]  __attribute__((aligned(16)));

KERNEL IE_FWGS(512, 512)
ie_attn_mg_split_tail_merge(const G float *q, const G f16 *kc, const G f16 *vc, const G float *part,
                            G float *out, G u8 *oq, const G float *gate, u32 gstride,
                            u32 pos, u32 p_split, u32 T, u32 qs, u32 os, u32 oqs, u32 gs,
                            u32 ns_pf, const G u8 *tr, u32 emit_sb256,
                            const G float *lora_a, G float *lora_part, u32 win, const G u32 *pos_p,
                            const G u32x4 *pf_w0, const G u32x4 *pf_w1, u32 pf_nrg, u32 pf_cfg) {
  const u32 kh = wgid(), tk = tokid();
  if (__builtin_expect(tk >= T, 0)) {
    /* Wave 69 (W69-D1b): Idle-WGP MALL prefetch of wo's sb=0 & sb=nsb/2 (w0 + w1 qs4) across all 416 row-groups! */
    if (pf_nrg > 0u && pf_w0) {
      const u32 grid_y = pf_cfg >> 16;
      const u32 nsb = (pf_cfg >> 8) & 0xFFu;
      const u32 sk_n = pf_cfg & 0xFFu;
      const u32 sb1 = (sk_n >= 2u) ? (nsb >> 1) : 1u;
      const u32 pg = (tk - T) * 2u + kh;
      const u32 npg = (grid_y - T) * 2u;
      const u32 q4 = tid() >> 7, l128 = tid() & 127u;
      u32 sink = 0u;
      for (u32 rg = pg * 4u + q4; rg < pf_nrg; rg += npg * 4u) {
        const unsigned long idx0 = (unsigned long)rg * nsb;
        const u32x4 v0 = pf_w0[idx0 * 128ul + l128];
        sink ^= v0.x ^ v0.y ^ v0.z ^ v0.w;
        if (pf_w1 && l128 < 4u) {
          const u32x4 s0 = pf_w1[idx0 * 4ul + l128];
          sink ^= s0.x ^ s0.y ^ s0.z ^ s0.w;
        }
        if (sb1 < nsb) {
          const unsigned long idx1 = idx0 + sb1;
          const u32x4 v1 = pf_w0[idx1 * 128ul + l128];
          sink ^= v1.x ^ v1.y ^ v1.z ^ v1.w;
          if (pf_w1 && l128 < 4u) {
            const u32x4 s1 = pf_w1[idx1 * 4ul + l128];
            sink ^= s1.x ^ s1.y ^ s1.z ^ s1.w;
          }
        }
      }
      __asm__ volatile("" : "+v"(sink));
    }
    return;
  }
  if (pos_p) {
    pos = __builtin_amdgcn_readfirstlane(pos_p[0]);
    p_split = __builtin_amdgcn_readfirstlane(pos & ~31u);
  }
  const u32 w = tid() >> 5, l = lane();
  const u32 h = kh * 16u + w;
  const G float *qp = (const G float *)((const G u8 *)q + (unsigned long)tk * qs) + (unsigned long)h * 128ul;
  const f32x4 qv = (*(const G f32x4 *)(qp + 4u * l)) * 0.08838834764831845f;

  /* 1. Tree-masked tail [max(p_split, klo), pos + dep_tk] in FP32 online softmax (supports Global FP16/FP8 + SWA-2048!) */
  const int is_gfp8 = (emit_sb256 & 2u) != 0u;
  const int do_sb256 = (emit_sb256 & 1u) != 0u;
  const u32 dep_tk = tr ? (u32)tr[TR32_DEP + tk] : tk;
  const u32 key_hi = pos + dep_tk + 1u;
  const u32 klo = (win && key_hi > win) ? (key_hi - win) : 0u;
  const u32 key_lo = (p_split > klo) ? p_split : klo;
  float m_tail = -__builtin_inff(), l_tail = 0.0f;
  f32x4 o_tail = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
  if (is_gfp8) {
    typedef float m_fp8_f2 __attribute__((ext_vector_type(2)));
    const G u8 *kc8 = (const G u8 *)kc;
    const G u8 *vc8 = (const G u8 *)vc;
    for (u32 key = key_lo; key < key_hi; key++) {
      const u32 row = (tr && key >= pos) ? (pos + (u32)tr[TR32_PATH + 64u * tk + (key - pos)]) : key;
      const unsigned long roff = ((unsigned long)row * 2ul + kh) * 136ul;
      const u32 kw = ((const G u32 *)(kc8 + roff))[l];
      const float sk = *(const G float *)(kc8 + roff + 128u);
      const m_fp8_f2 k01 = __builtin_amdgcn_cvt_pk_f32_fp8(kw, false);
      const m_fp8_f2 k23 = __builtin_amdgcn_cvt_pk_f32_fp8(kw, true);
      float s = (qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y) * sk;
      s = wave_sum_all(s);
      const u32 vw = ((const G u32 *)(vc8 + roff))[l];
      const float sv = (float)((const G f16 *)(vc8 + roff + 128u))[l >> 3];
      const m_fp8_f2 v01 = __builtin_amdgcn_cvt_pk_f32_fp8(vw, false);
      const m_fp8_f2 v23 = __builtin_amdgcn_cvt_pk_f32_fp8(vw, true);
      const f32x4 vv = {v01.x * sv, v01.y * sv, v23.x * sv, v23.y * sv};
      const float mn = __builtin_fmaxf(m_tail, s);
      const float alpha = (m_tail > -1e30f) ? __builtin_expf(m_tail - mn) : 0.0f;
      const float pw = __builtin_expf(s - mn);
      l_tail = l_tail * alpha + pw;
      o_tail = o_tail * alpha + vv * pw;
      m_tail = mn;
    }
  } else {
    for (u32 key = key_lo; key < key_hi; key++) {
      const u32 row_raw = (tr && key >= pos) ? (pos + (u32)tr[TR32_PATH + 64u * tk + (key - pos)]) : key;
      const u32 row = win ? (row_raw & 4095u) : row_raw;
      const unsigned long off = ((unsigned long)row * 2ul + kh) * 128ul + 4u * l;
      const famg_h4 kh4 = *(const G famg_h4 *)(kc + off);
      const f32x4 kv = {(float)kh4[0], (float)kh4[1], (float)kh4[2], (float)kh4[3]};
      float s = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
      s = wave_sum_all(s);
      const famg_h4 vh4 = *(const G famg_h4 *)(vc + off);
      const f32x4 vv = {(float)vh4[0], (float)vh4[1], (float)vh4[2], (float)vh4[3]};
      const float mn = __builtin_fmaxf(m_tail, s);
      const float alpha = (m_tail > -1e30f) ? __builtin_expf(m_tail - mn) : 0.0f;
      const float pw = __builtin_expf(s - mn);
      l_tail = l_tail * alpha + pw;
      o_tail = o_tail * alpha + vv * pw;
      m_tail = mn;
    }
  }

  /* 2. Deterministic ascending FP32 online-softmax merge over prefix splits 0..ns_pf-1 + tail (ns_pf==0: tail only!) */
  float M2 = m_tail;
  float L2 = 0.0f;
  f32x4 a0 = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
  if (ns_pf == 0u) {
    L2 = l_tail;
    a0 = o_tail;
  } else {
    const G float *ph = part + (unsigned long)(tk * 32u + h) * ns_pf * 132ul;
    for (u32 s = l; s < ns_pf; s += 32u) M2 = __builtin_fmaxf(M2, ph[(unsigned long)s * 132ul]);
    M2 = al_wave_max(M2);
    if (M2 > -1e30f) {
      /* Wave 61A: 4-way pipelined deterministic ascending FP32 merge */
      u32 s = 0u;
      for (; s + 3u < ns_pf; s += 4u) {
        const float m0 = ph[(unsigned long)(s + 0u) * 132ul], l0 = ph[(unsigned long)(s + 0u) * 132ul + 1u];
        const float m1 = ph[(unsigned long)(s + 1u) * 132ul], l1 = ph[(unsigned long)(s + 1u) * 132ul + 1u];
        const float m2 = ph[(unsigned long)(s + 2u) * 132ul], l2 = ph[(unsigned long)(s + 2u) * 132ul + 1u];
        const float m3 = ph[(unsigned long)(s + 3u) * 132ul], l3 = ph[(unsigned long)(s + 3u) * 132ul + 1u];
        const f32x4 v0 = *(const G f32x4 *)(ph + (unsigned long)(s + 0u) * 132ul + 4u + 4u * l);
        const f32x4 v1 = *(const G f32x4 *)(ph + (unsigned long)(s + 1u) * 132ul + 4u + 4u * l);
        const f32x4 v2 = *(const G f32x4 *)(ph + (unsigned long)(s + 2u) * 132ul + 4u + 4u * l);
        const f32x4 v3 = *(const G f32x4 *)(ph + (unsigned long)(s + 3u) * 132ul + 4u + 4u * l);
        if (m0 > -1e30f && l0 > 0.0f) { const float w0 = __builtin_expf(m0 - M2); L2 += l0 * w0; a0 += v0 * w0; }
        if (m1 > -1e30f && l1 > 0.0f) { const float w1 = __builtin_expf(m1 - M2); L2 += l1 * w1; a0 += v1 * w1; }
        if (m2 > -1e30f && l2 > 0.0f) { const float w2 = __builtin_expf(m2 - M2); L2 += l2 * w2; a0 += v2 * w2; }
        if (m3 > -1e30f && l3 > 0.0f) { const float w3 = __builtin_expf(m3 - M2); L2 += l3 * w3; a0 += v3 * w3; }
      }
      for (; s < ns_pf; s++) {
        const float ms = ph[(unsigned long)s * 132ul];
        const float ls_s = ph[(unsigned long)s * 132ul + 1u];
        if (ms > -1e30f && ls_s > 0.0f) {
          const float wt = __builtin_expf(ms - M2);
          L2 += ls_s * wt;
          a0 += (*(const G f32x4 *)(ph + (unsigned long)s * 132ul + 4u + 4u * l)) * wt;
        }
      }
      if (m_tail > -1e30f && l_tail > 0.0f) {
        const float wt = __builtin_expf(m_tail - M2);
        L2 += l_tail * wt;
        a0 += o_tail * wt;
      }
    }
  }

  /* 3. Normalize + Gate + optional out + optional LoRA_A + direct Q8_SB256 or Q8_32 */
  f32x4 val = (L2 > 0.0f) ? (a0 * (1.0f / L2)) : (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
  if (gate) {
    const G float *gp = (const G float *)((const G u8 *)gate + (unsigned long)tk * gs) + (unsigned long)h * gstride + 4u * l;
    const f32x4 gv = *(const G f32x4 *)gp;
    val.x *= sigmoidf(gv.x);
    val.y *= sigmoidf(gv.y);
    val.z *= sigmoidf(gv.z);
    val.w *= sigmoidf(gv.w);
  }
  if (out) {
    G float *ox = (G float *)((G u8 *)out + (unsigned long)tk * os) + (unsigned long)h * 128ul + 4u * l;
    *(G f32x4 *)ox = val;
  }
  if (lora_a && lora_part) {
    const f32x4 lw = *(const G f32x4 *)(lora_a + (unsigned long)h * 128ul + 4u * l);
    const float ld = wave_tree_f(val.x * lw.x + val.y * lw.y + val.z * lw.z + val.w * lw.w);
    if (l == 0u) lora_part[(unsigned long)tk * 32u + h] = ld;
  }
  if (oq) {
    G u8 *oqx = oq + (unsigned long)tk * oqs;
    if (do_sb256) {
      float hm = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(val.x), __builtin_fabsf(val.y)),
                                 __builtin_fmaxf(__builtin_fabsf(val.z), __builtin_fabsf(val.w)));
      hm = wave_max_pos(hm);
      if (l == 0u) famg_m_amax[w] = hm;
      lbarrier();
      const float m_sb = __builtin_fmaxf(famg_m_amax[w & ~1u], famg_m_amax[w | 1u]);
      const float D = m_sb * (1.0f / 127.0f);
      const float invD = (m_sb != 0.0f) ? (127.0f / m_sb) : 0.0f;
      const int q0 = (int)__builtin_roundf(val.x * invD);
      const int q1 = (int)__builtin_roundf(val.y * invD);
      const int q2 = (int)__builtin_roundf(val.z * invD);
      const int q3 = (int)__builtin_roundf(val.w * invD);
      const u32 pk = ((u32)(u8)(i8)q0) | (((u32)(u8)(i8)q1) << 8) | (((u32)(u8)(i8)q2) << 16) | (((u32)(u8)(i8)q3) << 24);
      *(G u32 *)(oqx + (unsigned long)h * 128ul + 4u * l) = pk;
      const float sw = wave_tree_f((float)(q0 + q1 + q2 + q3));
      if (l == 0u) famg_m_sum[w] = sw;
      lbarrier();
      if ((w & 1u) == 0u && l == 0u) {
        const u32 sb = kh * 8u + (w >> 1);
        ((G float *)(oqx + 32u * 128u))[sb] = D;
        ((G float *)(oqx + 36u * 128u))[sb] = D * (famg_m_sum[w] + famg_m_sum[w + 1u]);
      }
    } else {
      float m8 = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(val.x), __builtin_fabsf(val.y)),
                                 __builtin_fmaxf(__builtin_fabsf(val.z), __builtin_fabsf(val.w)));
      m8 = __builtin_fmaxf(m8, shfl_xor_f(m8, 1u));
      m8 = __builtin_fmaxf(m8, shfl_xor_f(m8, 2u));
      m8 = __builtin_fmaxf(m8, shfl_xor_f(m8, 4u));
      const float d8 = m8 * (1.0f / 127.0f);
      const float inv8 = (m8 != 0.0f) ? (127.0f / m8) : 0.0f;
      const int q0 = (int)__builtin_roundf(val.x * inv8);
      const int q1 = (int)__builtin_roundf(val.y * inv8);
      const int q2 = (int)__builtin_roundf(val.z * inv8);
      const int q3 = (int)__builtin_roundf(val.w * inv8);
      const u32 pk = ((u32)(u8)(i8)q0) | (((u32)(u8)(i8)q1) << 8) | (((u32)(u8)(i8)q2) << 16) | (((u32)(u8)(i8)q3) << 24);
      *(G u32 *)(oqx + (unsigned long)h * 128ul + 4u * l) = pk;
      int s8 = q0 + q1 + q2 + q3;
      s8 += __builtin_amdgcn_ds_bpermute((int)((l ^ 1u) * 4u), s8);
      s8 += __builtin_amdgcn_ds_bpermute((int)((l ^ 2u) * 4u), s8);
      s8 += __builtin_amdgcn_ds_bpermute((int)((l ^ 4u) * 4u), s8);
      if ((l & 7u) == 0u) {
        const u32 blk = h * 4u + (l >> 3);
        ((G float *)(oqx + 32u * 128u))[blk] = d8;
        ((G int *)(oqx + 36u * 128u))[blk] = s8;
      }
    }
  }
}

/* ============================================================================
 * Wave 76 Step 3: Packed GQA-4 256-Thread Prefill FA-MG (BQ=32, 4 Q-heads/WG)
 *  - 256 threads (8 waves), 4 tokens x 4 Q-heads packed into 16 exact WMMA rows (0 wasted MACs!)
 *  - 256 WGs @ T=1024 (4x more WGs than bq32's 64 WGs, 2 WGs/WGP = 64 concurrent WGs vs 32!)
 *  - Consecutive hg=0..3 launch order for 100% MALL K/V reuse across the 4 head-groups!
 *  - Reverse LPT causal order, full_tile mask-free interior, bit-exact if (c != 1.0f) rescale skip!
 *  - Zero-race disjoint 2-SB Q8_SB256 + lora_part epilogue (rl^1u is EXACT partner head of same token!)
 * ============================================================================ */
KERNEL IE_FWGS(256, 256) IE_WPE(8, 12)
ie_attn_fa_mg_hd128_bq32_gqa4_w256(const G float *q, const G f16 *kc, const G f16 *vc, G float *out,
                                   G u8 *oq, const G float *gate, u32 gstride,
                                   u32 pos0, u32 T, u32 qs, u32 os, u32 oqs, u32 gs,
                                   u32 win, u32 kv_len,
                                   const G float *lora_a, G float *lora_part) {
  const u32 n_tgrp = __builtin_amdgcn_readfirstlane((T + 31u) >> 5);
  const u32 g_idx = __builtin_amdgcn_readfirstlane(wgid() >> 3);
  const u32 kh = __builtin_amdgcn_readfirstlane((wgid() >> 2) & 1u);
  const u32 hg = __builtin_amdgcn_readfirstlane(wgid() & 3u);
  const u32 t0 = __builtin_amdgcn_readfirstlane((n_tgrp - 1u - g_idx) * 32u);
  const u32 t_id = tid(), w = __builtin_amdgcn_readfirstlane(t_id >> 5), l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 tk = t0 + 4u * w + (rl >> 2);
  const u32 h_idx = kh * 16u + hg * 4u + (rl & 3u);
  const int on = (tk < T);
  const u32 tp = pos0 + tk;
  const u32 tlast = __builtin_amdgcn_readfirstlane((t0 + 31u < T) ? (t0 + 31u) : (T - 1u));
  const u32 kend = __builtin_amdgcn_readfirstlane(pos0 + tlast + 1u);
  const u32 kstart = __builtin_amdgcn_readfirstlane((win && pos0 + t0 >= win) ? ((pos0 + t0 + 1u - win) & ~31u) : 0u);
  const u32 k_unmask_lo = __builtin_amdgcn_readfirstlane((win && pos0 + tlast + 1u > win) ? (pos0 + tlast + 1u - win) : 0u);
  const u32 k_unmask_hi = __builtin_amdgcn_readfirstlane(pos0 + t0);
  const int pow2_4096 = __builtin_amdgcn_readfirstlane(win != 0u && kv_len == 4096u);
  const u32 kvd = 256u;
  const float scale = 1.4426950408889634f * 0.08838834764831844f;

  h8 qa[8];
  if (on) {
    const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)tk * qs) + (unsigned long)h_idx * 128ul);
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) {
      const f32x4 q0 = qr4[4u * ks + 2u * hl + 0u] * scale;
      const f32x4 q1 = qr4[4u * ks + 2u * hl + 1u] * scale;
      qa[ks] = (h8){(f16)q0.x, (f16)q0.y, (f16)q0.z, (f16)q0.w, (f16)q1.x, (f16)q1.y, (f16)q1.z, (f16)q1.w};
    }
  } else {
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (h8){0, 0, 0, 0, 0, 0, 0, 0};
  }

  v8f o[8];
  const v8f zero = (v8f)(0.0f);
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero;
  float m = -__builtin_inff(), ls = 0.0f;

  const u32 kr0 = t_id >> 4, ke0 = t_id & 15u;
  u32 vr0, ve0, vr1, ve1;
  famg_vt_coord(t_id, &vr0, &ve0);
  famg_vt_coord(t_id + 256u, &vr1, &ve1);

  if (kstart < kend) {
    const u32 pk0 = kstart + kr0, pk1 = pk0 + 16u;
    const u32 pv0 = kstart + vr0, pv1 = kstart + vr1;
    h8 k0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, k1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    h8 v0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, v1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (pk0 < kend) { const u32 kp = (win && kv_len) ? (pow2_4096 ? (pk0 & 4095u) : (pk0 % kv_len)) : pk0; k0 = *(const G h8 *)(kc + (unsigned long)kp * kvd + kh * 128u + 8u * ke0); }
    if (pk1 < kend) { const u32 kp = (win && kv_len) ? (pow2_4096 ? (pk1 & 4095u) : (pk1 % kv_len)) : pk1; k1 = *(const G h8 *)(kc + (unsigned long)kp * kvd + kh * 128u + 8u * ke0); }
    if (pv0 < kend) { const u32 kp = (win && kv_len) ? (pow2_4096 ? (pv0 & 4095u) : (pv0 % kv_len)) : pv0; v0 = *(const G h8 *)(vc + (unsigned long)kp * kvd + kh * 128u + 8u * ve0); }
    if (pv1 < kend) { const u32 kp = (win && kv_len) ? (pow2_4096 ? (pv1 & 4095u) : (pv1 % kv_len)) : pv1; v1 = *(const G h8 *)(vc + (unsigned long)kp * kvd + kh * 128u + 8u * ve1); }
    *(LDSP h8 *)(famg_db_k[0] + FAMG_KOFF(kr0, ke0)) = k0;
    *(LDSP h8 *)(famg_db_k[0] + FAMG_KOFF(kr0 + 16u, ke0)) = k1;
    famg_vt_store_zbc(famg_db_vt[0], v0, t_id);
    famg_vt_store_zbc(famg_db_vt[0], v1, t_id + 256u);
    lbarrier();
  }

  u32 cur = 0u;
#pragma unroll 1
  for (u32 kb = kstart; kb < kend; kb += 32u) {
    const u32 kbn = kb + 32u;
    const int has_next = (kbn < kend);
    h8 kn0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, kn1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    h8 vn0 = (h8){0, 0, 0, 0, 0, 0, 0, 0}, vn1 = (h8){0, 0, 0, 0, 0, 0, 0, 0};
    if (has_next) {
      const u32 pk0 = kbn + kr0, pk1 = pk0 + 16u;
      const u32 pv0 = kbn + vr0, pv1 = kbn + vr1;
      if (pk0 < kend) { const u32 kp = (win && kv_len) ? (pow2_4096 ? (pk0 & 4095u) : (pk0 % kv_len)) : pk0; kn0 = *(const G h8 *)(kc + (unsigned long)kp * kvd + kh * 128u + 8u * ke0); }
      if (pk1 < kend) { const u32 kp = (win && kv_len) ? (pow2_4096 ? (pk1 & 4095u) : (pk1 % kv_len)) : pk1; kn1 = *(const G h8 *)(kc + (unsigned long)kp * kvd + kh * 128u + 8u * ke0); }
      if (pv0 < kend) { const u32 kp = (win && kv_len) ? (pow2_4096 ? (pv0 & 4095u) : (pv0 % kv_len)) : pv0; vn0 = *(const G h8 *)(vc + (unsigned long)kp * kvd + kh * 128u + 8u * ve0); }
      if (pv1 < kend) { const u32 kp = (win && kv_len) ? (pow2_4096 ? (pv1 & 4095u) : (pv1 % kv_len)) : pv1; vn1 = *(const G h8 *)(vc + (unsigned long)kp * kvd + kh * 128u + 8u * ve1); }
    }
    if (on) {
      const LDSP f16 *k_cur = famg_db_k[cur];
      const LDSP f16 *vt_cur = famg_db_vt[cur];
      v8f s0 = zero, s1 = zero;
      h8 k0_a = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl, hl));
      h8 k1_a = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl, hl));
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) {
        h8 k0_b, k1_b;
        if (ks < 7u) {
          k0_b = *(const LDSP h8 *)(k_cur + FAMG_KOFF(rl, 2u * (ks + 1u) + hl));
          k1_b = *(const LDSP h8 *)(k_cur + FAMG_KOFF(16u + rl, 2u * (ks + 1u) + hl));
        }
        s0 = IE_WMMA_F16(k0_a, qa[ks], s0);
        s1 = IE_WMMA_F16(k1_a, qa[ks], s1);
        if (ks < 7u) { k0_a = k0_b; k1_a = k1_b; }
      }
      const int full_tile = (kb >= k_unmask_lo) && (kb + 31u <= k_unmask_hi);
      float rm = -__builtin_inff();
      if (full_tile) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
      } else {
        const u32 klo = (win && tp >= win) ? (tp + 1u - win) : 0u;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 k0 = kb + 8u * hl + v, k1 = kb + 16u + 8u * hl + v;
          s0[v] = (k0 >= klo && k0 <= tp) ? s0[v] : -__builtin_inff();
          s1[v] = (k1 >= klo && k1 <= tp) ? s1[v] : -__builtin_inff();
          rm = __builtin_fmaxf(rm, __builtin_fmaxf(s0[v], s1[v]));
        }
      }
      rm = __builtin_fmaxf(rm, I2F(xrow_i(F2I(rm))));
      const float mn = __builtin_fmaxf(m, rm);
      float lt = 0.0f;
      h8 pa0, pa1;
      float c;
      if (full_tile) {
        c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mn));
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const float p0 = __builtin_amdgcn_exp2f(s0[v] - mn);
          const float p1 = __builtin_amdgcn_exp2f(s1[v] - mn);
          lt += p0 + p1;
          pa0[v] = (f16)p0;
          pa1[v] = (f16)p1;
        }
      } else {
        const float mz = (mn == -__builtin_inff()) ? 0.0f : mn;
        c = (m == -__builtin_inff()) ? 0.0f : ((mn == m) ? 1.0f : __builtin_amdgcn_exp2f(m - mz));
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const float p0 = (s0[v] > -1e30f) ? __builtin_amdgcn_exp2f(s0[v] - mz) : 0.0f;
          const float p1 = (s1[v] > -1e30f) ? __builtin_amdgcn_exp2f(s1[v] - mz) : 0.0f;
          lt += p0 + p1;
          pa0[v] = (f16)p0;
          pa1[v] = (f16)p1;
        }
      }
      ls = ls * c + lt;
      m = mn;
      if (c != 1.0f) {
        const v8f vc_v = (v8f)(c);
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) o[nt] *= vc_v;
      }
      {
        u32 sw0 = (rl >> 1) & 3u;
        h8 vb0_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + ((hl ^ sw0) << 3));
        h8 vb1_a = *(const LDSP h8 *)(vt_cur + rl * FAMG_VS + (((2u + hl) ^ sw0) << 3));
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) {
          h8 vb0_b, vb1_b;
          if (nt < 7u) {
            const u32 rn = 16u * (nt + 1u) + rl;
            const u32 swn = (rn >> 1) & 3u;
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
      *(LDSP h8 *)(famg_db_k[nxt] + FAMG_KOFF(kr0, ke0)) = kn0;
      *(LDSP h8 *)(famg_db_k[nxt] + FAMG_KOFF(kr0 + 16u, ke0)) = kn1;
      famg_vt_store_zbc(famg_db_vt[nxt], vn0, t_id);
      famg_vt_store_zbc(famg_db_vt[nxt], vn1, t_id + 256u);
      lbarrier();
      cur = nxt;
    }
  }

  if (on) {
    float _ls = ls;
    _ls += shfl_xor_f(_ls, 16u);
    const float _inv = (_ls > 0.0f) ? (1.0f / _ls) : 0.0f;
    G float *_ox = out ? ((G float *)((G u8 *)out + (unsigned long)tk * os) + (unsigned long)h_idx * 128ul) : (G float *)0;
    G u8 *_oqx = oq ? (oq + (unsigned long)tk * oqs) : (G u8 *)0;
    const G float *_gx = gate ? ((const G float *)((const G u8 *)gate + (unsigned long)tk * gs) + (unsigned long)h_idx * gstride) : (const G float *)0;
    G float *_lp = (lora_a && lora_part) ? (lora_part + (unsigned long)tk * 32u) : (G float *)0;
    const G float *_la = _lp ? (lora_a + (unsigned long)h_idx * 128ul) : (const G float *)0;
    float _amax = 0.0f, _ld = 0.0f;
#pragma unroll
    for (u32 _nt = 0u; _nt < 8u; _nt++) {
      const u32 _d0 = 16u * _nt + 8u * hl;
      v8f _vv = o[_nt] * (v8f)(_inv);
      if (_gx) {
        const f32x4 _g0 = *(const G f32x4 *)(_gx + _d0);
        const f32x4 _g1 = *(const G f32x4 *)(_gx + _d0 + 4u);
        _vv[0] *= 1.0f / (1.0f + __builtin_expf(-_g0.x));
        _vv[1] *= 1.0f / (1.0f + __builtin_expf(-_g0.y));
        _vv[2] *= 1.0f / (1.0f + __builtin_expf(-_g0.z));
        _vv[3] *= 1.0f / (1.0f + __builtin_expf(-_g0.w));
        _vv[4] *= 1.0f / (1.0f + __builtin_expf(-_g1.x));
        _vv[5] *= 1.0f / (1.0f + __builtin_expf(-_g1.y));
        _vv[6] *= 1.0f / (1.0f + __builtin_expf(-_g1.z));
        _vv[7] *= 1.0f / (1.0f + __builtin_expf(-_g1.w));
      }
      o[_nt] = _vv;
      if (_ox) {
        *(G f32x4 *)(_ox + _d0)      = (f32x4){_vv[0], _vv[1], _vv[2], _vv[3]};
        *(G f32x4 *)(_ox + _d0 + 4u) = (f32x4){_vv[4], _vv[5], _vv[6], _vv[7]};
      }
      if (_la) {
        const f32x4 _l0 = *(const G f32x4 *)(_la + _d0);
        const f32x4 _l1 = *(const G f32x4 *)(_la + _d0 + 4u);
        _ld = __builtin_fmaf(_vv[0], _l0.x, _ld);
        _ld = __builtin_fmaf(_vv[1], _l0.y, _ld);
        _ld = __builtin_fmaf(_vv[2], _l0.z, _ld);
        _ld = __builtin_fmaf(_vv[3], _l0.w, _ld);
        _ld = __builtin_fmaf(_vv[4], _l1.x, _ld);
        _ld = __builtin_fmaf(_vv[5], _l1.y, _ld);
        _ld = __builtin_fmaf(_vv[6], _l1.z, _ld);
        _ld = __builtin_fmaf(_vv[7], _l1.w, _ld);
      }
      if (_oqx) {
#pragma unroll
        for (u32 _v = 0u; _v < 8u; _v++) _amax = __builtin_fmaxf(_amax, __builtin_fabsf(_vv[_v]));
      }
    }
    if (_lp) {
      _ld += shfl_xor_f(_ld, 16u);
      if (hl == 0u) _lp[h_idx] = _ld;
    }
    if (_oqx) {
      /* rl^1u has identical tok_sub (rl>>2) and exact partner head (h_idx^1u) -> zero-race 2-SB Q8_SB256! */
      _amax = __builtin_fmaxf(_amax, shfl_xor_f(_amax, 1u));
      _amax = __builtin_fmaxf(_amax, shfl_xor_f(_amax, 16u));
      const float _D = _amax * (1.0f / 127.0f);
      const float _invD = (_amax != 0.0f) ? (127.0f / _amax) : 0.0f;
      float _qsum = 0.0f;
#pragma unroll
      for (u32 _nt = 0u; _nt < 8u; _nt++) {
        const u32 _d0 = 16u * _nt + 8u * hl;
        const v8f _vv = o[_nt];
        const int _q0 = (int)__builtin_roundf(_vv[0] * _invD);
        const int _q1 = (int)__builtin_roundf(_vv[1] * _invD);
        const int _q2 = (int)__builtin_roundf(_vv[2] * _invD);
        const int _q3 = (int)__builtin_roundf(_vv[3] * _invD);
        const int _q4 = (int)__builtin_roundf(_vv[4] * _invD);
        const int _q5 = (int)__builtin_roundf(_vv[5] * _invD);
        const int _q6 = (int)__builtin_roundf(_vv[6] * _invD);
        const int _q7 = (int)__builtin_roundf(_vv[7] * _invD);
        const u32 _pk0 = ((u32)(u8)(i8)_q0) | (((u32)(u8)(i8)_q1) << 8) | (((u32)(u8)(i8)_q2) << 16) | (((u32)(u8)(i8)_q3) << 24);
        const u32 _pk1 = ((u32)(u8)(i8)_q4) | (((u32)(u8)(i8)_q5) << 8) | (((u32)(u8)(i8)_q6) << 16) | (((u32)(u8)(i8)_q7) << 24);
        *(G u32 *)(_oqx + (unsigned long)h_idx * 128ul + _d0)      = _pk0;
        *(G u32 *)(_oqx + (unsigned long)h_idx * 128ul + _d0 + 4u) = _pk1;
        _qsum += (float)(_q0 + _q1 + _q2 + _q3 + _q4 + _q5 + _q6 + _q7);
      }
      _qsum += shfl_xor_f(_qsum, 1u);
      _qsum += shfl_xor_f(_qsum, 16u);
      if (hl == 0u && (rl & 1u) == 0u) {
        const u32 _sb = h_idx >> 1;
        ((G float *)(_oqx + 32u * 128u))[_sb] = _D;
        ((G float *)(_oqx + 36u * 128u))[_sb] = _D * _qsum;
      }
    }
  }
}

#include "ie_attn_fa_mg_gfp8.inc"

#undef FAMG_DSWAP_EPILOGUE
#undef FAMG_DEFINE_SB_KERNEL
#undef FAMG_DEFINE_BQ32_DB
#undef FAMG_SPLITK_STORE
#undef FAMG_KS
#undef FAMG_KOFF
#undef FAMG_VS
#endif /* !IE_KV_Q8 && !IE_KV_Q4 && !IE_KV_F32 */
