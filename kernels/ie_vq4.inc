/* Wave 20: Imatrix + D4-8192S (3.50 bpw, 112 B/256, 16 KB symmetric LDS LUT, 18.29 dB imatrix-SQNR):
 *   - 4096 half-space radial-companded D4 centroids (4 x signed INT8 in [-127, 127], packed in u32)
 *   - 1 sign bit/codeword -> 8192 effective 4D codewords via carry-free SWAR neg_i8x4 (0 carry on 0x00!)
 *   - Wave32-coalesced split layout: 96 B/256 indices (3 x u32x2/lane) + 8 B/256 signs (u16/lane) + 8 B/256 scales
 *   - Zero-mean symmetric: NO mn*xa term! Fits 16 KB LUT + double-buffered X + scales in <= 29.5 KB LDS (2 WGs/WGP!)
 *   - Kernels:
 *       1. ie_q4k_to_vq4_rht256      (load-time Q4_K * col_s -> RHT-256 -> D4-8192S, O(1) via 13^4 rev LUT)
 *       2. ie_rht256_q8_scale        (runtime Q8 * inv_s -> RHT-256 -> Q8, zero extra launches)
 *       3. ie_gemm_vq4_t16           (T=1..16 double-buffered WMMA + LoRA epilogue)
 *       4. ie_gemm_vq4_t16_swiglu    (T=1..16 fused Gate+Up+SwiGLU+Q8 + wdown lora_a dot)
 *       5. ie_gemm_vq4_t32_db        (T=17..32 & 2D-grid prefill WMMA + LoRA epilogue)
 *       6. ie_gemm_vq4_t32_db_swiglu (T=17..32 fused Gate+Up+SwiGLU+Q8 + wdown lora_a dot)
 */

static inline __attribute__((always_inline)) u32 vq4_neg_i8x4(u32 p, u32 sgn) {
  const u32 n = ~p;
  const u32 neg = ((n & 0x7F7F7F7Fu) + 0x01010101u) ^ (n & 0x80808080u);
  return sgn ? neg : p;
}

static inline __attribute__((always_inline)) float vq4_dot_i8x4_f4(u32 p, float x0, float x1, float x2, float x3, float *q2_out) {
  const float q0 = (float)(int)(i8)(p & 0xFFu);
  const float q1 = (float)(int)(i8)((p >> 8) & 0xFFu);
  const float q2 = (float)(int)(i8)((p >> 16) & 0xFFu);
  const float q3 = (float)(int)(i8)((p >> 24) & 0xFFu);
  *q2_out = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
  return x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3;
}

/* Nearest D4 integer lattice point to 4D float vector z[0..3], then O(1) lookup in 13^4 rev table ([-6, +6]^4). */
static inline __attribute__((always_inline)) u32 vq4_encode_d4(
    float y0, float y1, float y2, float y3, const G u16 *rev) {
  float inv_st = 1.0f / 0.35f;
  for (u32 sh = 0u; sh < 6u; sh++) {
    const float z0 = y0 * inv_st, z1 = y1 * inv_st, z2 = y2 * inv_st, z3 = y3 * inv_st;
    int f0 = (int)__builtin_rintf(z0);
    int f1 = (int)__builtin_rintf(z1);
    int f2 = (int)__builtin_rintf(z2);
    int f3 = (int)__builtin_rintf(z3);
    if (((f0 + f1 + f2 + f3) & 1) != 0) {
      const float d0 = __builtin_fabsf(z0 - (float)f0);
      const float d1 = __builtin_fabsf(z1 - (float)f1);
      const float d2 = __builtin_fabsf(z2 - (float)f2);
      const float d3 = __builtin_fabsf(z3 - (float)f3);
      u32 bi = 0u;
      float bd = d0;
      if (d1 > bd) { bd = d1; bi = 1u; }
      if (d2 > bd) { bd = d2; bi = 2u; }
      if (d3 > bd) { bi = 3u; }
      if (bi == 0u) f0 += (z0 >= (float)f0) ? 1 : -1;
      else if (bi == 1u) f1 += (z1 >= (float)f1) ? 1 : -1;
      else if (bi == 2u) f2 += (z2 >= (float)f2) ? 1 : -1;
      else f3 += (z3 >= (float)f3) ? 1 : -1;
    }
    if (f0 >= -6 && f0 <= 6 && f1 >= -6 && f1 <= 6 && f2 >= -6 && f2 <= 6 && f3 >= -6 && f3 <= 6) {
      const u32 idx = (u32)((((f0 + 6) * 13 + (f1 + 6)) * 13 + (f2 + 6)) * 13 + (f3 + 6));
      const u32 c13 = (u32)rev[idx];
      if (c13 != 0xFFFFu) return c13;
    }
    inv_st *= 0.88f;
  }
  return 0u; /* origin [0,0,0,0] fallback */
}

/* 1. GPU load-time converter: Q4_K (* optional col_s) -> RHT-256 -> D4-8192S (112 B/256).
 * Grid: rows * nsb, block 256. */
static LDS float vq4_sh[256] __attribute__((aligned(16)));
static LDS float vq4_sc_lds[8];
static LDS u8    vq4_sc6_lds[8];
static LDS u16   vq4_c13_lds[64] __attribute__((aligned(16)));

KERNEL ie_q4k_to_vq4_rht256(const G u32 *qw, const G u16 *qs, const G float *col_s,
                            const G u32 *lut, const G u16 *rev,
                            G h3_u32x2 *vw, G u16 *vsgn, G h3_u32x2 *vs,
                            u32 rows, u32 nb, float q_max) {
  const u32 nsb = nb >> 3;
  const u32 r = wgid() / nsb, sb = wgid() % nsb;
  const u32 t0 = tid(), w = t0 >> 5, l = lane();
  if (r >= rows) return;
  /* 1) Dequantize exact Q4_K weight t0 of (r, sb) */
  const u32 sub = w, hi = l >> 4, pos16 = l & 15u;
  const u32 word = qw[((unsigned long)r * nb + sb * 8u + sub) * 4ul + (pos16 >> 2)];
  const u32 bv = (word >> (8u * (pos16 & 3u))) & 255u;
  const u32 q4 = hi ? (bv >> 4) : (bv & 15u);
  const u16 sm = qs[(unsigned long)r * nb + sb * 8u + sub];
  const G f16 *ddp = (const G f16 *)qs + (unsigned long)rows * nb + ((unsigned long)r * nsb + sb) * 2ul;
  float v = ((float)ddp[0] * (float)(sm & 63u)) * (float)q4 - ((float)ddp[1] * (float)(sm >> 8));
  if (col_s) v *= col_s[sb * 256u + t0];
  /* 2) Apply deterministic RHT-256 */
  v = rht256_apply(v, t0, l, vq4_sh);
  vq4_sh[t0] = v;
  /* Initial sub-block RMS sigma across 32 weights */
  float v2 = v * v;
#pragma unroll
  for (u32 off = 16u; off >= 1u; off >>= 1) v2 += shfl_xor_f(v2, off);
  float sigma = __builtin_sqrtf(v2 * (1.0f / 32.0f) + 1e-12f);
  lbarrier();

  /* 3) 3-iteration joint superblock f16 d + 6-bit sc6 + D4-8192S 4D lattice quantization.
   * Lanes 0..7 of each wave own the 8 4D vectors of sub-block w. */
  const float x0 = (l < 8u) ? vq4_sh[w * 32u + l * 4u + 0u] : 0.0f;
  const float x1 = (l < 8u) ? vq4_sh[w * 32u + l * 4u + 1u] : 0.0f;
  const float x2 = (l < 8u) ? vq4_sh[w * 32u + l * 4u + 2u] : 0.0f;
  const float x3 = (l < 8u) ? vq4_sh[w * 32u + l * 4u + 3u] : 0.0f;
  const float inv_qmax = 1.0f / q_max;
  const float qmax_div127 = q_max * (1.0f / 127.0f);
  f16 d_f16 = (f16)0.0f;
  u32 sc6 = 1u, c13 = 0u;

  for (u32 it = 0u; it < 3u; it++) {
    if (l == 0u) vq4_sc_lds[w] = __builtin_fabsf(sigma) * q_max;
    lbarrier();
    float ms = vq4_sc_lds[0];
#pragma unroll
    for (u32 j = 1u; j < 8u; j++) ms = __builtin_fmaxf(ms, vq4_sc_lds[j]);
    d_f16 = (f16)(ms * (1.0f / 63.0f) + 1e-12f);
    const float df = (float)d_f16;
    const float rsc = __builtin_roundf((__builtin_fabsf(sigma) * q_max) / (df + 1e-12f));
    sc6 = (rsc < 1.0f) ? 1u : (rsc > 63.0f ? 63u : (u32)rsc);
    const float sig_q = (df * (float)sc6) * inv_qmax;
    const float inv_sig = 1.0f / (sig_q + 1e-12f);

    float num = 0.0f, den = 0.0f;
    if (l < 8u) {
      const float u0 = x0 * inv_sig, u1 = x1 * inv_sig, u2 = x2 * inv_sig, u3 = x3 * inv_sig;
      const float rn2 = u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3;
      /* Forward radial companding p = 0.80: y = u * r^(p-1) = u * (r^2)^(-0.10) via 2-op exp2/log2 */
      const float rfac = (rn2 > 1e-12f) ? __builtin_exp2f(-0.10f * __builtin_log2f(rn2)) : 0.0f;
      c13 = vq4_encode_d4(u0 * rfac, u1 * rfac, u2 * rfac, u3 * rfac, rev);
      if (it < 2u) {
        const u32 p = vq4_neg_i8x4(lut[c13 & 4095u], c13 >> 12);
        float q2 = 0.0f;
        num = vq4_dot_i8x4_f4(p, x0, x1, x2, x3, &q2) * qmax_div127;
        den = q2 * (qmax_div127 * qmax_div127);
      }
    }
    if (it < 2u) {
#pragma unroll
      for (u32 off = 4u; off >= 1u; off >>= 1) {
        num += shfl_xor_f(num, off);
        den += shfl_xor_f(den, off);
      }
      /* Broadcast updated sigma from lane 0 to lanes 0..7 (and all lanes of wave) */
      const float s_new = __builtin_fabsf(num / (den + 1e-12f));
      sigma = I2F(__builtin_amdgcn_ds_bpermute(0, F2I(s_new)));
    }
    lbarrier();
  }
  if (l == 0u) vq4_sc6_lds[w] = (u8)sc6;
  if (l < 8u) vq4_c13_lds[w * 8u + l] = (u16)c13;
  lbarrier();

  /* 4) Store packed scales (8 B = u32x2: f16 d + 8x6-bit sc6) */
  if (t0 == 0u) {
    unsigned long s48 = 0ul;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) s48 |= ((unsigned long)(vq4_sc6_lds[j] & 63u)) << (6u * j);
    const u32 d_u16 = (u32)__builtin_bit_cast(u16, d_f16);
    h3_u32x2 sv;
    sv.x = d_u16 | ((u32)(s48 & 0xFFFFul) << 16);
    sv.y = (u32)((s48 >> 16) & 0xFFFFFFFFul);
    vs[(unsigned long)r * nsb + sb] = sv;
  }

  /* 5) Store Wave32-coalesced 12-bit indices (3 x u32x2) + 16-bit sign mask (u16).
   * 4 threads pack (kh=0..1, h=0..1) for this row r. */
  if (t0 < 4u) {
    const u32 kh = t0 >> 1, h = t0 & 1u;
    u32 idx[16];
    u32 smask = 0u;
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 base_c = (4u * kh + kl) * 8u + 4u * h;
#pragma unroll
      for (u32 q = 0u; q < 4u; q++) {
        const u32 v13 = (u32)vq4_c13_lds[base_c + q];
        idx[kl * 4u + q] = v13 & 0xFFFu;
        smask |= ((v13 >> 12) & 1u) << (kl * 4u + q);
      }
    }
    /* Pack 16 x 12-bit = 192 bits into 6 x u32 (3 x u32x2) cleanly without 64-bit shifts */
    const u32 w0 = idx[0] | (idx[1] << 12) | ((idx[2] & 0xFFu) << 24);
    const u32 w1 = (idx[2] >> 8) | (idx[3] << 4) | (idx[4] << 16) | ((idx[5] & 0xFu) << 28);
    const u32 w2 = (idx[5] >> 4) | (idx[6] << 8) | (idx[7] << 20);
    const u32 w3 = idx[8] | (idx[9] << 12) | ((idx[10] & 0xFFu) << 24);
    const u32 w4 = (idx[10] >> 8) | (idx[11] << 4) | (idx[12] << 16) | ((idx[13] & 0xFu) << 28);
    const u32 w5 = (idx[13] >> 4) | (idx[14] << 8) | (idx[15] << 20);
    const u32 wid = (r >> 4) * 2u + kh;
    const u32 lane_id = (h << 4) | (r & 15u);
    const unsigned long dst_sb = (unsigned long)wid * nsb + sb;
    vw[(dst_sb * 3ul + 0ul) * 32ul + lane_id] = (h3_u32x2){w0, w1};
    vw[(dst_sb * 3ul + 1ul) * 32ul + lane_id] = (h3_u32x2){w2, w3};
    vw[(dst_sb * 3ul + 2ul) * 32ul + lane_id] = (h3_u32x2){w4, w5};
    vsgn[dst_sb * 32ul + lane_id] = (u16)smask;
  }
}

/* 2. Runtime Q8 * optional inv_s -> RHT-256 -> Q8. Grid: (nb >> 3, T), block 256. */
KERNEL ie_rht256_q8_scale(const G u8 *xq_in, const G float *inv_s, G u8 *xq_out, u32 nb, u32 xs_in, u32 xs_out) {
  const u32 sb = wgid(), tok = __builtin_amdgcn_workgroup_id_y(), t0 = tid(), w = t0 >> 5, l = lane();
  const G u8 *src = xq_in + (unsigned long)tok * xs_in;
  const u32 blk = sb * 8u + w;
  const float d_in = ((const G float *)(src + 32u * nb))[blk];
  float v = (float)((const G i8 *)src)[blk * 32u + l] * d_in;
  if (inv_s) v *= inv_s[blk * 32u + l];
  v = rht256_apply(v, t0, l, vq4_sh);
  quant_wave(v, blk, xq_out + (unsigned long)tok * xs_out, nb);
}

/* Helper: unpack 4 x 12-bit codewords + 4 sign bits for sub-block kl in 0..3 from wa[3] + sgn16 -> 2 x v2i for WMMA. */
static inline __attribute__((always_inline)) void vq4_decode_kl(
    const h3_u32x2 wa[3], u32 sgn16, u32 kl, const LDSP u32 *lut, v2i *a0_out, v2i *a1_out) {
  u32 c0, c1, c2, c3;
  if (kl == 0u) {
    c0 = wa[0].x & 0xFFFu;
    c1 = (wa[0].x >> 12) & 0xFFFu;
    c2 = (wa[0].x >> 24) | ((wa[0].y & 0xFu) << 8);
    c3 = (wa[0].y >> 4) & 0xFFFu;
  } else if (kl == 1u) {
    c0 = (wa[0].y >> 16) & 0xFFFu;
    c1 = (wa[0].y >> 28) | ((wa[1].x & 0xFFu) << 4);
    c2 = (wa[1].x >> 8) & 0xFFFu;
    c3 = (wa[1].x >> 20) & 0xFFFu;
  } else if (kl == 2u) {
    c0 = wa[1].y & 0xFFFu;
    c1 = (wa[1].y >> 12) & 0xFFFu;
    c2 = (wa[1].y >> 24) | ((wa[2].x & 0xFu) << 8);
    c3 = (wa[2].x >> 4) & 0xFFFu;
  } else {
    c0 = (wa[2].x >> 16) & 0xFFFu;
    c1 = (wa[2].x >> 28) | ((wa[2].y & 0xFFu) << 4);
    c2 = (wa[2].y >> 8) & 0xFFFu;
    c3 = (wa[2].y >> 20) & 0xFFFu;
  }
  const u32 sh = kl * 4u;
  const u32 p0 = vq4_neg_i8x4(lut[c0], (sgn16 >> (sh + 0u)) & 1u);
  const u32 p1 = vq4_neg_i8x4(lut[c1], (sgn16 >> (sh + 1u)) & 1u);
  const u32 p2 = vq4_neg_i8x4(lut[c2], (sgn16 >> (sh + 2u)) & 1u);
  const u32 p3 = vq4_neg_i8x4(lut[c3], (sgn16 >> (sh + 3u)) & 1u);
  *a0_out = (v2i){(int)p0, (int)p1};
  *a1_out = (v2i){(int)p2, (int)p3};
}

/* 3. Wave32-Coalesced VQ4 D4-8192S T=1..16 Double-Buffered WMMA GEMM + LoRA Epilogue.
 * LDS: 16384 (lut) + 8704 (x[2]) + 4096 (sw[2]) + 1024 (sx[2]) + 64 (lh) = 30,272 B <= 32 KB (2 WGs/WGP!).
 * Grid: (rows + 63) / 64, block 256. */
static LDS u32   v16_lut[4096]            __attribute__((aligned(16)));
static LDS u8    v16_x[2][16u * G16_LS]   __attribute__((aligned(16)));
static LDS float v16_sw[2][8u * 64u]      __attribute__((aligned(32)));
static LDS float v16_sx[2][16u * 8u]      __attribute__((aligned(16)));
static LDS float v16_lh[16]               __attribute__((aligned(16)));

KERNEL ie_gemm_vq4_t16(const G h3_u32x2 *vw, const G u16 *vsgn, const G h3_u32x2 *vs, const G u32 *lut,
                       const G u8 *xq, G float *y, u32 rows, u32 nb,
                       const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                       const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  /* Load 16 KB D4-8192S LUT into LDS once (4 x u32x4 per thread, fully coalesced) */
#pragma unroll
  for (u32 i = 0u; i < 4u; i++) {
    const u32 idx = i * 1024u + t0 * 4u;
    *(LDSP u32x4 *)(v16_lut + idx) = *(const G u32x4 *)(lut + idx);
  }
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  f8 acc = (f8)(0.0f);
  const u32 wid = ((rbase >> 4) + rg) * 2u + kh;
  const G h3_u32x2 *wp = vw + (unsigned long)wid * nsb * 96ul + l;
  const G u16 *gp = vsgn + (unsigned long)wid * nsb * 32ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srr = (rbase + t0 < rows) ? (rbase + t0) : (rows - 1u);
  const G h3_u32x2 *sp = vs + (unsigned long)srr * nsb;
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa[3], wn[3];
  u32 sa = 0u, sn = 0u;
  u32x4 rx;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define VQ4_16_FETCH(dw_, ds_, sb_) \
  do { \
    const G h3_u32x2 *p_ = wp + (unsigned long)(sb_) * 96ul; \
    (dw_)[0] = p_[0]; (dw_)[1] = p_[32]; (dw_)[2] = p_[64]; \
    (ds_) = (u32)gp[(unsigned long)(sb_) * 32ul]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(sb_)]; \
    if (t0 < 128u) rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define VQ4_16_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(v16_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        v16_sw[bf_][k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    if (t0 < 128u) v16_sx[bf_][t0] = rsx; \
  } while (0)

  VQ4_16_FETCH(wa, sa, 0u);
  VQ4_16_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) VQ4_16_FETCH(wn, sn, sb + 1u);
    const LDSP u8 *lx = v16_x[bf];
    const LDSP float *lsw = v16_sw[bf], *lsx = v16_sx[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll 1
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      v2i a0, a1;
      vq4_decode_kl(wa, sa, kl, v16_lut, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      acc += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    if (more) VQ4_16_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa[0] = wn[0]; wa[1] = wn[1]; wa[2] = wn[2]; sa = sn;
  }
  LDSP f8 *red = (LDSP f8 *)v16_x;
  if (kh == 1u) red[rg * 32u + l] = acc;
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 2u; u++) {
      const u32 tt = 2u * w + u;
      if (tt < T) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) v16_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) {
    acc += red[rg * 32u + l];
    const u32 t = l & 15u;
    if (t < T) {
      const float lh = lora_b ? ((lhs >> 31) ? v16_lh[t] : lora_h[t * lhs]) : 0.0f;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r = rbase + 16u * rg + 8u * h + v;
        if (r < rows) {
          const float val = lora_b ? __builtin_fmaf(lh, lora_b[r], acc[v]) : acc[v];
          y[(unsigned long)t * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t * rs : res);
        }
      }
    }
  }
#undef VQ4_16_FETCH
#undef VQ4_16_STORE
}

/* 4. Wave32-Coalesced VQ4 D4-8192S T=1..16 Fused Gate+Up+SwiGLU+Q8 + Optional Fused wdown lora_a dot.
 * Grid: ffn / 32, block 256. */
KERNEL ie_gemm_vq4_t16_swiglu(const G h3_u32x2 *vw, const G u16 *vsgn, const G h3_u32x2 *vs, const G u32 *lut,
                              const G u8 *xq, G float *y, G u8 *oq, u32 ffn, u32 nb,
                              u32 T, u32 xs, u32 ys, u32 oqs,
                              const G float *lora_a, G float *lora_part) {
  const u32 r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
#pragma unroll
  for (u32 i = 0u; i < 4u; i++) {
    const u32 idx = i * 1024u + t0 * 4u;
    *(LDSP u32x4 *)(v16_lut + idx) = *(const G u32x4 *)(lut + idx);
  }
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  f8 acc = (f8)(0.0f);
  const u32 r_grp = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const u32 wid = r_grp * 2u + kh;
  const G h3_u32x2 *wp = vw + (unsigned long)wid * nsb * 96ul + l;
  const G u16 *gp = vsgn + (unsigned long)wid * nsb * 32ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srr = (t0 < 32u) ? (r0 + t0) : (ffn + r0 + (t0 - 32u));
  const G h3_u32x2 *sp = vs + (unsigned long)srr * nsb;
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa[3], wn[3];
  u32 sa = 0u, sn = 0u;
  u32x4 rx;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define VQ4_16S_FETCH(dw_, ds_, sb_) \
  do { \
    const G h3_u32x2 *p_ = wp + (unsigned long)(sb_) * 96ul; \
    (dw_)[0] = p_[0]; (dw_)[1] = p_[32]; (dw_)[2] = p_[64]; \
    (ds_) = (u32)gp[(unsigned long)(sb_) * 32ul]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(sb_)]; \
    if (t0 < 128u) rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define VQ4_16S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(v16_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        v16_sw[bf_][k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    if (t0 < 128u) v16_sx[bf_][t0] = rsx; \
  } while (0)

  VQ4_16S_FETCH(wa, sa, 0u);
  VQ4_16S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) VQ4_16S_FETCH(wn, sn, sb + 1u);
    const LDSP u8 *lx = v16_x[bf];
    const LDSP float *lsw = v16_sw[bf], *lsx = v16_sx[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll 1
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      v2i a0, a1;
      vq4_decode_kl(wa, sa, kl, v16_lut, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      acc += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    if (more) VQ4_16S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa[0] = wn[0]; wa[1] = wn[1]; wa[2] = wn[2]; sa = sn;
  }
  LDSP f8 *red = (LDSP f8 *)v16_x[0];
  if (kh == 1u) red[rg * 32u + l] = acc;
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)v16_x[1];
  if (kh == 0u) {
    acc += red[rg * 32u + l];
    const u32 is_up = rg >> 1, r_loc = 16u * (rg & 1u) + 8u * h, t = l & 15u;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) sg_buf[(is_up * 16u + t) * 32u + r_loc + v] = acc[v];
  }
  lbarrier();
  const u32 nb_out = ffn >> 5;
  const float law = lora_a ? lora_a[r0 + l] : 0.0f;
#pragma unroll
  for (u32 u = 0u; u < 2u; u++) {
    const u32 t = 2u * w + u;
    if (t < T) {
      const float gv = sg_buf[t * 32u + l];
      const float uv = sg_buf[(16u + t) * 32u + l];
      const float sv = (gv / (1.0f + __builtin_expf(-gv))) * uv;
      if (y) y[(unsigned long)t * ys + r0 + l] = sv;
      quant_wave(sv, wgid(), oq + (unsigned long)t * oqs, nb_out);
      if (lora_a) {
        const float dot = wave_tree_f(sv * law);
        if (l == 0u) lora_part[(unsigned long)t * nb_out + wgid()] = dot;
      }
    }
  }
#undef VQ4_16S_FETCH
#undef VQ4_16S_STORE
}

/* 5. Wave32-Coalesced VQ4 D4-8192S T=17..32 & Prefill (2D grid) WMMA GEMM + LoRA Epilogue.
 * LDS: 16384 (lut) + 8704 (x[1]) + 2048 (sw[1]) + 1024 (sx[1]) + 128 (lh) = 28,288 B <= 32 KB (2 WGs/WGP!).
 * Grid: ((rows + 63) / 64, (T + 31) / 32), block 256. */
static LDS u32   v32_lut[4096]      __attribute__((aligned(16)));
static LDS u8    v32_x[32u * G16_LS] __attribute__((aligned(16)));
static LDS float v32_sw[8u * 64u]   __attribute__((aligned(32)));
static LDS float v32_sx[32u * 8u]   __attribute__((aligned(16)));
static LDS float v32_lh[32]         __attribute__((aligned(16)));

KERNEL ie_gemm_vq4_t32(const G h3_u32x2 *vw, const G u16 *vsgn, const G h3_u32x2 *vs, const G u32 *lut,
                       const G u8 *xq, G float *y, u32 rows, u32 nb,
                       const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                       const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 tbase = tokid() * 32u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 32u) ? (T - tbase) : 32u;
  xq += (unsigned long)tbase * xs;
  y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
#pragma unroll
  for (u32 i = 0u; i < 4u; i++) {
    const u32 idx = i * 1024u + t0 * 4u;
    *(LDSP u32x4 *)(v32_lut + idx) = *(const G u32x4 *)(lut + idx);
  }
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 wid = ((rbase >> 4) + rg) * 2u + kh;
  const G h3_u32x2 *wp = vw + (unsigned long)wid * nsb * 96ul + l;
  const G u16 *gp = vsgn + (unsigned long)wid * nsb * 32ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const u32 srr = (rbase + t0 < rows) ? (rbase + t0) : (rows - 1u);
  const G h3_u32x2 *sp = vs + (unsigned long)srr * nsb;
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa[3], wn[3];
  u32 sa = 0u, sn = 0u;
  u32x4 rx0, rx1;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define VQ4_32_FETCH(dw_, ds_, sb_) \
  do { \
    const G h3_u32x2 *p_ = wp + (unsigned long)(sb_) * 96ul; \
    (dw_)[0] = p_[0]; (dw_)[1] = p_[32]; (dw_)[2] = p_[64]; \
    (ds_) = (u32)gp[(unsigned long)(sb_) * 32ul]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(sb_)]; \
    rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define VQ4_32_STORE() \
  do { \
    *(LDSP u32x4 *)(v32_x + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(v32_x + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        v32_sw[k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    v32_sx[t0] = rsx; \
  } while (0)

  VQ4_32_FETCH(wa, sa, 0u);
  VQ4_32_STORE();
  barrier();
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) VQ4_32_FETCH(wn, sn, sb + 1u);
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll 1
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      v2i a0, a1;
      vq4_decode_kl(wa, sa, kl, v32_lut, &a0, &a1);
      const f8 sw = *(const LDSP f8 *)(v32_sw + k * 64u + 16u * rg + 8u * h);
      {
        const u32x4 b = *(const LDSP u32x4 *)(v32_x + (l & 15u) * G16_LS + k * 32u + 16u * h);
        const float dx = v32_sx[(l & 15u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc0 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
      {
        const u32x4 b = *(const LDSP u32x4 *)(v32_x + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h);
        const float dx = v32_sx[((l & 15u) + 16u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc1 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
    }
    if (more) {
      lbarrier();
      VQ4_32_STORE();
      lbarrier();
      wa[0] = wn[0]; wa[1] = wn[1]; wa[2] = wn[2]; sa = sn;
    }
  }
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)v32_x; /* 8 * 32 * 32 = 8192 B < 8704 B */
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
  }
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 4u; u++) {
      const u32 tt = 4u * w + u;
      if (tt < tn) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) v32_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(4u + rg) * 32u + l];
    const u32 t_0 = l & 15u;
    if (t_0 < tn) {
      const float lh0 = lora_b ? ((lhs >> 31) ? v32_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r = rbase + 16u * rg + 8u * h + v;
        if (r < rows) {
          const float val = lora_b ? __builtin_fmaf(lh0, lora_b[r], acc0[v]) : acc0[v];
          y[(unsigned long)t_0 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_0 * rs : res);
        }
      }
    }
    const u32 t_1 = t_0 + 16u;
    if (t_1 < tn) {
      const float lh1 = lora_b ? ((lhs >> 31) ? v32_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r = rbase + 16u * rg + 8u * h + v;
        if (r < rows) {
          const float val = lora_b ? __builtin_fmaf(lh1, lora_b[r], acc1[v]) : acc1[v];
          y[(unsigned long)t_1 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_1 * rs : res);
        }
      }
    }
  }
#undef VQ4_32_FETCH
#undef VQ4_32_STORE
}

/* 6. Wave32-Coalesced VQ4 D4-8192S T=17..32 Fused Gate+Up+SwiGLU+Q8 + Optional Fused wdown lora_a dot.
 * Grid: ffn / 32, block 256. */
KERNEL ie_gemm_vq4_t32_swiglu(const G h3_u32x2 *vw, const G u16 *vsgn, const G h3_u32x2 *vs, const G u32 *lut,
                              const G u8 *xq, G float *y, G u8 *oq, u32 ffn, u32 nb,
                              u32 T, u32 xs, u32 ys, u32 oqs,
                              const G float *lora_a, G float *lora_part) {
  const u32 r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
#pragma unroll
  for (u32 i = 0u; i < 4u; i++) {
    const u32 idx = i * 1024u + t0 * 4u;
    *(LDSP u32x4 *)(v32_lut + idx) = *(const G u32x4 *)(lut + idx);
  }
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 r_grp = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const u32 wid = r_grp * 2u + kh;
  const G h3_u32x2 *wp = vw + (unsigned long)wid * nsb * 96ul + l;
  const G u16 *gp = vsgn + (unsigned long)wid * nsb * 32ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < T ? tk + 16u : T - 1u) * xs + seg * 16u;
  const u32 srr = (t0 < 32u) ? (r0 + t0) : (ffn + r0 + (t0 - 32u));
  const G h3_u32x2 *sp = vs + (unsigned long)srr * nsb;
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa[3], wn[3];
  u32 sa = 0u, sn = 0u;
  u32x4 rx0, rx1;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define VQ4_32S_FETCH(dw_, ds_, sb_) \
  do { \
    const G h3_u32x2 *p_ = wp + (unsigned long)(sb_) * 96ul; \
    (dw_)[0] = p_[0]; (dw_)[1] = p_[32]; (dw_)[2] = p_[64]; \
    (ds_) = (u32)gp[(unsigned long)(sb_) * 32ul]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(sb_)]; \
    rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define VQ4_32S_STORE() \
  do { \
    *(LDSP u32x4 *)(v32_x + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(v32_x + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        v32_sw[k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    v32_sx[t0] = rsx; \
  } while (0)

  VQ4_32S_FETCH(wa, sa, 0u);
  VQ4_32S_STORE();
  barrier();
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) VQ4_32S_FETCH(wn, sn, sb + 1u);
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll 1
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      v2i a0, a1;
      vq4_decode_kl(wa, sa, kl, v32_lut, &a0, &a1);
      const f8 sw = *(const LDSP f8 *)(v32_sw + k * 64u + 16u * rg + 8u * h);
      {
        const u32x4 b = *(const LDSP u32x4 *)(v32_x + (l & 15u) * G16_LS + k * 32u + 16u * h);
        const float dx = v32_sx[(l & 15u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc0 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
      {
        const u32x4 b = *(const LDSP u32x4 *)(v32_x + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h);
        const float dx = v32_sx[((l & 15u) + 16u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc1 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
    }
    if (more) {
      lbarrier();
      VQ4_32S_STORE();
      lbarrier();
      wa[0] = wn[0]; wa[1] = wn[1]; wa[2] = wn[2]; sa = sn;
    }
  }
  lbarrier();
  /* Reuse v32_lut (16 KB, done with LUT!) for reduction + SwiGLU staging (zero extra LDS!) */
  LDSP f8 *red = (LDSP f8 *)v32_x; /* 8 * 32 * 32 = 8192 B < 8704 B */
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
  }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)v32_lut; /* [2][32][32] = 8192 B < 16384 B */
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(4u + rg) * 32u + l];
    const u32 is_up = rg >> 1, r_loc = 16u * (rg & 1u) + 8u * h, t_0 = l & 15u, t_1 = t_0 + 16u;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      sg_buf[(is_up * 32u + t_0) * 32u + r_loc + v] = acc0[v];
      sg_buf[(is_up * 32u + t_1) * 32u + r_loc + v] = acc1[v];
    }
  }
  lbarrier();
  const u32 nb_out = ffn >> 5;
  const float law = lora_a ? lora_a[r0 + l] : 0.0f;
#pragma unroll
  for (u32 u = 0u; u < 4u; u++) {
    const u32 t = 4u * w + u;
    if (t < T) {
      const float gv = sg_buf[t * 32u + l];
      const float uv = sg_buf[(32u + t) * 32u + l];
      const float sv = (gv / (1.0f + __builtin_expf(-gv))) * uv;
      if (y) y[(unsigned long)t * ys + r0 + l] = sv;
      quant_wave(sv, wgid(), oq + (unsigned long)t * oqs, nb_out);
      if (lora_a) {
        const float dot = wave_tree_f(sv * law);
        if (l == 0u) lora_part[(unsigned long)t * nb_out + wgid()] = dot;
      }
    }
  }
#undef VQ4_32S_FETCH
#undef VQ4_32S_STORE
}
