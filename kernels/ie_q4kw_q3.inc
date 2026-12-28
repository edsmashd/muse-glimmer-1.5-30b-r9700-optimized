/* ======================================================================================================
 * Wave 30A: Zero-LUT, Zero-LDS-LUT Q3KW_G256 (100 B/256 = 3.125 bpw, -24.24% DRAM vs Q4KW_G256!).
 *   - 64 B/256 low 2-bit plane (1 x u32x4 per lane, coalesced 512 B/wave)
 *   - 32 B/256 high 1-bit plane (1 x u32x2 per lane, coalesced 256 B/wave)
 *   -  4 B/256 Group-256 f16x2 scale {eff_s_q3, eff_m_q3}
 *   - Unpacks 16 x 3-bit weights [0..7] in 4 shift/mask VALU ops (ZERO LDS LUT, ZERO bank conflicts,
 *     2 FEWER VGPRs than G256 -> <= 108 VGPRs 3 WGs/CU on t16, <= 184 VGPRs 2 WGs/CU 0 spills on t32_db!).
 * ====================================================================================================== */

typedef unsigned int q3_u32x2 __attribute__((ext_vector_type(2)));

static inline __attribute__((always_inline)) void q3_decode_kl(
    u32x4 lo2, q3_u32x2 hi1, u32 kl, v2i *a0_out, v2i *a1_out) {
  const u32 wl = (kl == 0u) ? lo2.x : (kl == 1u) ? lo2.y : (kl == 2u) ? lo2.z : lo2.w;
  const u32 wh = (kl == 0u) ? hi1.x : (kl == 1u) ? (hi1.x >> 4) : (kl == 2u) ? hi1.y : (hi1.y >> 4);
  const u32 q0 = wl & 0x07070707u;
  const u32 q1 = (wl >> 3) & 0x07070707u;
  const u32 q2 = ((wl >> 6) & 0x03030303u) | ((wh >> 1) & 0x04040404u);
  const u32 q3 = wh & 0x07070707u;
  *a0_out = (v2i){(int)q0, (int)q1};
  *a1_out = (v2i){(int)q2, (int)q3};
}

/* 1. Instant GPU load-time repack: Q4_K (qw, qs) -> Q3KW_G256 (96 B/256 payload + 4 B/256 scale = 100 B/256).
 * Uses unbiased midpoint quantization q3 = q4 >> 1 (s_out = 2*eff_s, m_out = 0.5*eff_s - eff_m).
 * Tile stride in dst_w (u32): 384 u32s/tile = 192 u32s per kh half (128 u32 lo2 + 64 u32 hi1). */
KERNEL ie_q4k_to_q3kw_g256(const G u32 *qw, const G u16 *qs, G u32 *dst_w, G u32 *dst_s4,
                           G u32 *non_g256, u32 rows, u32 nb) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 w = tid() >> 5, l = lane();
  const u32 tile_id = wgid() * 4u + (w >> 1);
  if (tile_id >= nrg * nsb) return;
  const u32 kh = w & 1u, h = l >> 4, r16 = l & 15u;
  const u32 rg16 = tile_id / nsb, sb = tile_id - rg16 * nsb;
  const u32 r = rg16 * 16u + r16;
  const G u8 *wp = (const G u8 *)qw + ((unsigned long)r * nb + 8u * sb + 4u * kh) * 16ul;
  u32 lo_w[4], hi_n[4];
#pragma unroll
  for (u32 kl = 0u; kl < 4u; kl++) {
    const u32x4 raw = *(const G u32x4 *)(wp + kl * 16u);
    const u32x4 nb4 = h ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
    const u32 qx = (nb4.x >> 1) & 0x07070707u;
    const u32 qy = (nb4.y >> 1) & 0x07070707u;
    const u32 qz = (nb4.z >> 1) & 0x07070707u;
    const u32 qw3 = (nb4.w >> 1) & 0x07070707u;
    lo_w[kl] = qx | (qy << 3) | ((qz & 0x03030303u) << 6);
    hi_n[kl] = qw3 | ((qz & 0x04040404u) << 1);
  }
  G u32 *dst = dst_w + ((unsigned long)tile_id * 2ul + kh) * 192ul;
  ((G u32x4 *)(dst))[l] = (u32x4){lo_w[0], lo_w[1], lo_w[2], lo_w[3]};
  ((G q3_u32x2 *)(dst + 128u))[l] = (q3_u32x2){hi_n[0] | (hi_n[1] << 4), hi_n[2] | (hi_n[3] << 4)};
  if (kh == 0u && h == 0u) {
    const G u16 *swp = qs + (unsigned long)r * nb + 8u * sb;
    const G u16 *ddp = qs + (unsigned long)rows * nb + ((unsigned long)r * nsb + sb) * 2ul;
    const u16 v0 = swp[0];
    const u32 sc0 = (u32)(v0 & 63u), mn0 = (u32)((v0 >> 8) & 63u);
    u32 diff = 0u;
#pragma unroll
    for (u32 k = 1u; k < 8u; k++) {
      const u16 vk = swp[k];
      diff |= ((u32)(vk & 63u) ^ sc0) | (((u32)((vk >> 8) & 63u)) ^ mn0);
    }
    if (diff) *non_g256 = 1u;
    const f16 d_h  = __builtin_bit_cast(f16, ddp[0]);
    const f16 dm_h = __builtin_bit_cast(f16, ddp[1]);
    const float eff_s = (float)d_h * (float)sc0;
    const float eff_m = (float)dm_h * (float)mn0;
    const f16 s_out = (f16)(2.0f * eff_s);
    const f16 m_out = (f16)(0.5f * eff_s - eff_m);
    dst_s4[(unsigned long)tile_id * 16ul + r16] =
        (u32)__builtin_bit_cast(u16, s_out) | ((u32)__builtin_bit_cast(u16, m_out) << 16);
  }
}

/* 1b. Wave 46: Exact pre-quantized 3-bit G256 repack (NO >> 1 shift; sets *non_g256=1 if any nibble >= 8 or non-G256).
 * Preserves GPTQ/LDLQ/QAT 3-bit codes {0..7} and FP16 (d, -dmin) BIT-EXACTLY! */
KERNEL ie_q4k_to_q3kw_g256_exact(const G u32 *qw, const G u16 *qs, G u32 *dst_w, G u32 *dst_s4,
                                 G u32 *non_g256, u32 rows, u32 nb) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 w = tid() >> 5, l = lane();
  const u32 tile_id = wgid() * 4u + (w >> 1);
  if (tile_id >= nrg * nsb) return;
  const u32 kh = w & 1u, h = l >> 4, r16 = l & 15u;
  const u32 rg16 = tile_id / nsb, sb = tile_id - rg16 * nsb;
  const u32 r = rg16 * 16u + r16;
  const G u8 *wp = (const G u8 *)qw + ((unsigned long)r * nb + 8u * sb + 4u * kh) * 16ul;
  u32 lo_w[4], hi_n[4], ovf = 0u;
#pragma unroll
  for (u32 kl = 0u; kl < 4u; kl++) {
    const u32x4 raw = *(const G u32x4 *)(wp + kl * 16u);
    const u32x4 nb4 = h ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
    ovf |= (nb4.x | nb4.y | nb4.z | nb4.w) & 0x08080808u;
    const u32 qx = nb4.x & 0x07070707u;
    const u32 qy = nb4.y & 0x07070707u;
    const u32 qz = nb4.z & 0x07070707u;
    const u32 qw3 = nb4.w & 0x07070707u;
    lo_w[kl] = qx | (qy << 3) | ((qz & 0x03030303u) << 6);
    hi_n[kl] = qw3 | ((qz & 0x04040404u) << 1);
  }
  if (ovf) *non_g256 = 1u;
  G u32 *dst = dst_w + ((unsigned long)tile_id * 2ul + kh) * 192ul;
  ((G u32x4 *)(dst))[l] = (u32x4){lo_w[0], lo_w[1], lo_w[2], lo_w[3]};
  ((G q3_u32x2 *)(dst + 128u))[l] = (q3_u32x2){hi_n[0] | (hi_n[1] << 4), hi_n[2] | (hi_n[3] << 4)};
  if (kh == 0u && h == 0u) {
    const G u16 *swp = qs + (unsigned long)r * nb + 8u * sb;
    const G u16 *ddp = qs + (unsigned long)rows * nb + ((unsigned long)r * nsb + sb) * 2ul;
    const u16 v0 = swp[0];
    const u32 sc0 = (u32)(v0 & 63u), mn0 = (u32)((v0 >> 8) & 63u);
    u32 diff = 0u;
#pragma unroll
    for (u32 k = 1u; k < 8u; k++) {
      const u16 vk = swp[k];
      diff |= ((u32)(vk & 63u) ^ sc0) | (((u32)((vk >> 8) & 63u)) ^ mn0);
    }
    if (diff) *non_g256 = 1u;
    const f16 d_h  = __builtin_bit_cast(f16, ddp[0]);
    const f16 dm_h = __builtin_bit_cast(f16, ddp[1]);
    const f16 s_out = (f16)((float)d_h * (float)sc0);
    const f16 m_out = (f16)(-(float)dm_h * (float)mn0);
    dst_s4[(unsigned long)tile_id * 16ul + r16] =
        (u32)__builtin_bit_cast(u16, s_out) | ((u32)__builtin_bit_cast(u16, m_out) << 16);
  }
}

/* 2. T=1..16 Q3KW_G256 GEMM + LoRA + Argmax (100 B/256, ZERO LDS LUT, 3 WGs/CU!). */
KERNEL IE_WPE(12, 16) ie_gemm_q3kw_g256_t16(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                            const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                            const G float *lora_h, const G float *lora_b, u32 lhs,
                                            G float *am_val, G u32 *am_idx) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 la0, ln0, rx;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q3G16_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) { rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; } \
  } while (0)
#define Q3G16_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      g16g_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 128u) { g16w_sx[bf_][t0] = rsx; g16w_sa[bf_][t0] = (float)rsa * rsx; } \
  } while (0)

  Q3G16_FETCH(0u, la0, ha0);
  Q3G16_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q3G16_FETCH(sb + 1u, ln0, hn0);
    const LDSP u8 *lx = g16w_x[bf];
    const LDSP float *lsx = g16w_sx[bf], *lsa = g16w_sa[bf];
    const v8i zm = (v8i)(0x4B400000);
    f8 s_acc = (f8)(0.0f);
    float xa_sum = 0.0f;
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      xa_sum += lsa[(l & 15u) * 8u + k];
      v2i a0, a1;
      q3_decode_kl(la0, ha0, kl, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    const f8 sw = *(const LDSP f8 *)(g16g_sw[bf] + 16u * rg + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g_mn[bf] + 16u * rg + 8u * h);
    acc += sw * s_acc + mn * xa_sum;
    if (more) Q3G16_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  LDSP f8 *red = (LDSP f8 *)g16w_x;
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
        if (l == 0u) g16w_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (y) {
    if (kh == 0u) {
      acc += red[rg * 32u + l];
      const u32 t = l & 15u;
      if (t < T) {
        const float lh = lora_b ? ((lhs >> 31) ? g16w_lh[t] : lora_h[t * lhs]) : 0.0f;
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
  } else if (am_val) {
    const u32 nv_tok = ys, nwg = rs;
    LDSP float *am_v = (LDSP float *)(g16w_x[1]);
    LDSP u32   *am_i = (LDSP u32   *)(g16w_x[1] + 256u);
    if (kh == 0u) {
      acc += red[rg * 32u + l];
      const u32 t = l & 15u;
      float bv = -__builtin_inff();
      u32 bi = 0u;
      if (t < T) {
        const float lh = lora_b ? ((lhs >> 31) ? g16w_lh[t] : lora_h[t * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < nv_tok) {
            float val = lora_b ? __builtin_fmaf(lh, lora_b[r], acc[v]) : acc[v];
            if (bias) val += bias[r];
            if (val > bv || (val == bv && r < bi)) { bv = val; bi = r; }
          }
        }
      }
      const float bv2 = I2F(xrow_i(F2I(bv)));
      const u32 bi2 = xrow_i(bi);
      if (bv2 > bv || (bv2 == bv && bi2 < bi)) { bv = bv2; bi = bi2; }
      if (h == 0u && t < T) { am_v[rg * 16u + t] = bv; am_i[rg * 16u + t] = bi; }
    }
    lbarrier();
    if (w == 0u && l < T) {
      float bv = am_v[l];
      u32 bi = am_i[l];
#pragma unroll
      for (u32 g1 = 1u; g1 < 4u; g1++) {
        const float v1 = am_v[g1 * 16u + l];
        const u32 i1 = am_i[g1 * 16u + l];
        if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
      }
      am_val[(unsigned long)l * nwg + wgid()] = bv;
      am_idx[(unsigned long)l * nwg + wgid()] = bi;
    }
  }
#undef Q3G16_FETCH
#undef Q3G16_STORE
}

/* 3. T=1..16 Fused SwiGLU Q3KW_G256 (100 B/256, ZERO LDS LUT, 3 WGs/CU!). */
KERNEL IE_WPE(12, 16) ie_gemm_q3kw_g256_t16_swiglu(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                   u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                   const G float *lora_a, G float *lora_part,
                                                   const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 la0, ln0, rx;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q3G16S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) { rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; } \
  } while (0)
#define Q3G16S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      g16g_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 128u) { g16w_sx[bf_][t0] = rsx; g16w_sa[bf_][t0] = (float)rsa * rsx; } \
  } while (0)

  Q3G16S_FETCH(0u, la0, ha0);
  Q3G16S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q3G16S_FETCH(sb + 1u, ln0, hn0);
    const LDSP u8 *lx = g16w_x[bf];
    const LDSP float *lsx = g16w_sx[bf], *lsa = g16w_sa[bf];
    const v8i zm = (v8i)(0x4B400000);
    f8 s_acc = (f8)(0.0f);
    float xa_sum = 0.0f;
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      xa_sum += lsa[(l & 15u) * 8u + k];
      v2i a0, a1;
      q3_decode_kl(la0, ha0, kl, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    const f8 sw = *(const LDSP f8 *)(g16g_sw[bf] + 16u * rg + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g_mn[bf] + 16u * rg + 8u * h);
    acc += sw * s_acc + mn * xa_sum;
    if (more) Q3G16S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  LDSP f8 *red = (LDSP f8 *)g16w_x[0];
  if (kh == 1u) red[rg * 32u + l] = acc;
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g16w_x[1];
  if (kh == 0u) {
    acc += red[rg * 32u + l];
    const u32 is_up = rg >> 1, r_loc = 16u * (rg & 1u) + 8u * h, t = l & 15u;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) sg_buf[(is_up * 16u + t) * 32u + r_loc + v] = acc[v];
  }
  lbarrier();
  const u32 nb_out = (ffn_full ? ffn_full : ffn) >> 5;
  const u32 wg_out = (ch_off >> 5) + wgid();
  const u32 r0_out = ch_off + r0;
  const float law = lora_a ? lora_a[r0_out + l] : 0.0f;
  const float isv = out_inv_s ? out_inv_s[r0_out + l] : 1.0f;
#pragma unroll
  for (u32 u = 0u; u < 2u; u++) {
    const u32 t = 2u * w + u;
    if (t < T) {
      const float gv = sg_buf[t * 32u + l];
      const float uv = sg_buf[(16u + t) * 32u + l];
      const float sv = (gv / (1.0f + __builtin_expf(-gv))) * uv;
      if (y) y[(unsigned long)t * ys + r0_out + l] = sv;
      if (lora_a) {
        const float dot = wave_tree_f(sv * law);
        if (l == 0u) lora_part[(unsigned long)t * nb_out + wg_out] = dot;
      }
      float svq = out_inv_s ? (sv * isv) : sv;
      if (out_rht32) svq = rht32_apply(svq, l);
      quant_wave(svq, wg_out, oq + (unsigned long)t * oqs, nb_out);
    }
  }
#undef Q3G16S_FETCH
#undef Q3G16S_STORE
}

/* 4. T=17..32 True Double-Buffered Q3KW_G256 (100 B/256, 22.6 KB LDS, 1 barrier/iter, <=144 VGPR -> 10 waves/SIMD32!). */
KERNEL IE_WPE(10, 10) ie_gemm_q3kw_g256_t32_db(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                               const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                               const G float *lora_h, const G float *lora_b, u32 lhs,
                                               G float *am_val, G u32 *am_idx) {
  const u32 tbase = tokid() * 32u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 32u) ? (T - tbase) : 32u;
  xq += (unsigned long)tbase * xs;
  if (y) y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb;

  u32x4 la0, ln0, rx0, rx1;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q3G32_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
    rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q3G32_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32db_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32db_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g32db_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32db_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g32db_sx[bf_][t0] = rsx; \
    g32db_sa[bf_][t0] = (float)rsa * rsx; \
  } while (0)

#define Q3G32_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx = g32db_x[bf_]; \
    const LDSP float *lsx = g32db_sx[bf_], *lsa = g32db_sa[bf_]; \
    const v8i zm = (v8i)(0x4B400000); \
    f8 s_acc0 = (f8)(0.0f), s_acc1 = (f8)(0.0f); \
    float xa0_sum = 0.0f, xa1_sum = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 k = 4u * kh + kl; \
      v2i a0, a1; \
      q3_decode_kl(la0, ha0, kl, &a0, &a1); \
      const float dx0 = lsx[(l & 15u) * 8u + k]; \
      const float dx1 = lsx[((l & 15u) + 16u) * 8u + k]; \
      xa0_sum += lsa[(l & 15u) * 8u + k]; \
      xa1_sum += lsa[((l & 15u) + 16u) * 8u + k]; \
      { \
        const u32x4 b0w = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h); \
        const v2i b0 = {(int)b0w.x, (int)b0w.y}, b1 = {(int)b0w.z, (int)b0w.w}; \
        v8i c0 = IE_WMMA_IU8(1, a0, 1, b0, zm, 0); \
        c0 = IE_WMMA_IU8(1, a1, 1, b1, c0, 0); \
        s_acc0 += dx0 * (__builtin_bit_cast(f8, c0) - 12582912.0f); \
      } \
      { \
        const u32x4 b1w = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h); \
        const v2i b2 = {(int)b1w.x, (int)b1w.y}, b3 = {(int)b1w.z, (int)b1w.w}; \
        v8i c1 = IE_WMMA_IU8(1, a0, 1, b2, zm, 0); \
        c1 = IE_WMMA_IU8(1, a1, 1, b3, c1, 0); \
        s_acc1 += dx1 * (__builtin_bit_cast(f8, c1) - 12582912.0f); \
      } \
    } \
    const f8 sw = *(const LDSP f8 *)(g32db_sw[bf_] + 16u * rg + 8u * h); \
    const f8 mn = *(const LDSP f8 *)(g32db_mn[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw, s_acc0, acc0); \
    acc0 = __builtin_elementwise_fma(mn, (f8)(xa0_sum), acc0); \
    acc1 = __builtin_elementwise_fma(sw, s_acc1, acc1); \
    acc1 = __builtin_elementwise_fma(mn, (f8)(xa1_sum), acc1); \
  } while (0)

  Q3G32_FETCH(0u, la0, ha0);
  Q3G32_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q3G32_FETCH(sb + 1u, ln0, hn0);
    Q3G32_COMPUTE(bf);
    Q3G32_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  Q3G32_COMPUTE(bf);
  lbarrier();
#undef Q3G32_COMPUTE
  LDSP f8 *red = (LDSP f8 *)g32db_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; }
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 4u; u++) {
      const u32 tt = 4u * w + u;
      if (tt < tn) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g32g_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (y) {
    if (kh == 0u) {
      acc0 += red[rg * 32u + l];
      acc1 += red[(4u + rg) * 32u + l];
      const u32 t_0 = l & 15u;
      if (t_0 < tn) {
        const float lh0 = lora_b ? ((lhs >> 31) ? g32g_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
        const float lh1 = lora_b ? ((lhs >> 31) ? g32g_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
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
  } else if (am_val) {
    const u32 nv_tok = ys, nwg = rs;
    LDSP float *am_v = (LDSP float *)(g32db_sx[0]);
    LDSP u32   *am_i = (LDSP u32   *)(g32db_sx[0] + 128u);
    if (kh == 0u) {
      acc0 += red[rg * 32u + l];
      acc1 += red[(4u + rg) * 32u + l];
      const u32 t_0 = l & 15u, t_1 = t_0 + 16u;
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_0 < tn) {
          const float lh0 = lora_b ? ((lhs >> 31) ? g32g_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) {
            const u32 r = rbase + 16u * rg + 8u * h + v;
            if (r < nv_tok) {
              float val = lora_b ? __builtin_fmaf(lh0, lora_b[r], acc0[v]) : acc0[v];
              if (bias) val += bias[r];
              if (val > bv || (val == bv && r < bi)) { bv = val; bi = r; }
            }
          }
        }
        const float bv2 = I2F(xrow_i(F2I(bv))); const u32 bi2 = xrow_i(bi);
        if (bv2 > bv || (bv2 == bv && bi2 < bi)) { bv = bv2; bi = bi2; }
        if (h == 0u && t_0 < tn) { am_v[rg * 32u + t_0] = bv; am_i[rg * 32u + t_0] = bi; }
      }
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_1 < tn) {
          const float lh1 = lora_b ? ((lhs >> 31) ? g32g_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) {
            const u32 r = rbase + 16u * rg + 8u * h + v;
            if (r < nv_tok) {
              float val = lora_b ? __builtin_fmaf(lh1, lora_b[r], acc1[v]) : acc1[v];
              if (bias) val += bias[r];
              if (val > bv || (val == bv && r < bi)) { bv = val; bi = r; }
            }
          }
        }
        const float bv2 = I2F(xrow_i(F2I(bv))); const u32 bi2 = xrow_i(bi);
        if (bv2 > bv || (bv2 == bv && bi2 < bi)) { bv = bv2; bi = bi2; }
        if (h == 0u && t_1 < tn) { am_v[rg * 32u + t_1] = bv; am_i[rg * 32u + t_1] = bi; }
      }
    }
    lbarrier();
    if (w == 0u && l < tn) {
      float bv = am_v[l]; u32 bi = am_i[l];
#pragma unroll
      for (u32 g1 = 1u; g1 < 4u; g1++) {
        const float v1 = am_v[g1 * 32u + l]; const u32 i1 = am_i[g1 * 32u + l];
        if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
      }
      am_val[(unsigned long)(tbase + l) * nwg + wgid()] = bv;
      am_idx[(unsigned long)(tbase + l) * nwg + wgid()] = bi;
    }
  }
#undef Q3G32_FETCH
#undef Q3G32_STORE
}

/* 5. T=17..32 True Double-Buffered Fused SwiGLU Q3KW_G256 (100 B/256, 22.5 KB LDS, <=144 VGPR -> 10 waves/SIMD32!). */
KERNEL IE_WPE(10, 10) ie_gemm_q3kw_g256_t32_db_swiglu(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                      u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                      const G float *lora_a, G float *lora_part,
                                                      const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < T ? tk + 16u : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 la0, ln0, rx0, rx1;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q3G32S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
    rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q3G32S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32db_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32db_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g32db_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32db_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g32db_sx[bf_][t0] = rsx; \
    g32db_sa[bf_][t0] = (float)rsa * rsx; \
  } while (0)

#define Q3G32S_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx = g32db_x[bf_]; \
    const LDSP float *lsx = g32db_sx[bf_], *lsa = g32db_sa[bf_]; \
    const v8i zm = (v8i)(0x4B400000); \
    f8 s_acc0 = (f8)(0.0f), s_acc1 = (f8)(0.0f); \
    float xa0_sum = 0.0f, xa1_sum = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 k = 4u * kh + kl; \
      v2i a0, a1; \
      q3_decode_kl(la0, ha0, kl, &a0, &a1); \
      const float dx0 = lsx[(l & 15u) * 8u + k]; \
      const float dx1 = lsx[((l & 15u) + 16u) * 8u + k]; \
      xa0_sum += lsa[(l & 15u) * 8u + k]; \
      xa1_sum += lsa[((l & 15u) + 16u) * 8u + k]; \
      { \
        const u32x4 b0w = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h); \
        const v2i b0 = {(int)b0w.x, (int)b0w.y}, b1 = {(int)b0w.z, (int)b0w.w}; \
        v8i c0 = IE_WMMA_IU8(1, a0, 1, b0, zm, 0); \
        c0 = IE_WMMA_IU8(1, a1, 1, b1, c0, 0); \
        s_acc0 += dx0 * (__builtin_bit_cast(f8, c0) - 12582912.0f); \
      } \
      { \
        const u32x4 b1w = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h); \
        const v2i b2 = {(int)b1w.x, (int)b1w.y}, b3 = {(int)b1w.z, (int)b1w.w}; \
        v8i c1 = IE_WMMA_IU8(1, a0, 1, b2, zm, 0); \
        c1 = IE_WMMA_IU8(1, a1, 1, b3, c1, 0); \
        s_acc1 += dx1 * (__builtin_bit_cast(f8, c1) - 12582912.0f); \
      } \
    } \
    const f8 sw = *(const LDSP f8 *)(g32db_sw[bf_] + 16u * rg + 8u * h); \
    const f8 mn = *(const LDSP f8 *)(g32db_mn[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw, s_acc0, acc0); \
    acc0 = __builtin_elementwise_fma(mn, (f8)(xa0_sum), acc0); \
    acc1 = __builtin_elementwise_fma(sw, s_acc1, acc1); \
    acc1 = __builtin_elementwise_fma(mn, (f8)(xa1_sum), acc1); \
  } while (0)

  Q3G32S_FETCH(0u, la0, ha0);
  Q3G32S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q3G32S_FETCH(sb + 1u, ln0, hn0);
    Q3G32S_COMPUTE(bf);
    Q3G32S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  Q3G32S_COMPUTE(bf);
  lbarrier();
#undef Q3G32S_COMPUTE
  LDSP f8 *red = (LDSP f8 *)g32db_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g32db_x[1];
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
  const u32 nb_out = (ffn_full ? ffn_full : ffn) >> 5;
  const u32 wg_out = (ch_off >> 5) + wgid();
  const u32 r0_out = ch_off + r0;
  const float law = lora_a ? lora_a[r0_out + l] : 0.0f;
  const float isv = out_inv_s ? out_inv_s[r0_out + l] : 1.0f;
#pragma unroll
  for (u32 u = 0u; u < 4u; u++) {
    const u32 t = 4u * w + u;
    if (t < T) {
      const float gv = sg_buf[t * 32u + l];
      const float uv = sg_buf[(32u + t) * 32u + l];
      const float sv = (gv / (1.0f + __builtin_expf(-gv))) * uv;
      if (y) y[(unsigned long)t * ys + r0_out + l] = sv;
      if (lora_a) {
        const float dot = wave_tree_f(sv * law);
        if (l == 0u) lora_part[(unsigned long)t * nb_out + wg_out] = dot;
      }
      float svq = out_inv_s ? (sv * isv) : sv;
      if (out_rht32) svq = rht32_apply(svq, l);
      quant_wave(svq, wg_out, oq + (unsigned long)t * oqs, nb_out);
    }
  }
#undef Q3G32S_FETCH
#undef Q3G32S_STORE
}

/* Wave 50A: T=17..32 R32 Double-Buffered Q3KW_G256 (32 rows/WG, 128 threads -> 208 WGs for DFlash wdown 6656x19968!). */
__attribute__((amdgpu_flat_work_group_size(128, 128)))
KERNEL IE_WPE(8, 10) ie_gemm_q3kw_g256_t32_r32(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                               const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                               const G float *lora_h, const G float *lora_b, u32 lhs,
                                               G float *am_val, G u32 *am_idx) {
  (void)am_val; (void)am_idx;
  const u32 tbase = tokid() * 32u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 32u) ? (T - tbase) : 32u;
  xq += (unsigned long)tbase * xs;
  if (y) y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (wgid() * 2u + rg < nrg) ? (wgid() * 2u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 8u < tn ? tk + 8u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp3 = xq + (unsigned long)(tk + 24u < tn ? tk + 24u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 2u + (t0 >> 4) < nrg) ? (wgid() * 2u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp0 = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;
  const G float *sxp1 = (const G float *)(xq + (unsigned long)(sxt + 16u < tn ? sxt + 16u : tn - 1u) * xs + 32u * nb) + sxb;
  const G int *sap0 = (const G int *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb;
  const G int *sap1 = (const G int *)(xq + (unsigned long)(sxt + 16u < tn ? sxt + 16u : tn - 1u) * xs + 36u * nb) + sxb;

  u32x4 la0, ln0, rx0, rx1, rx2, rx3;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx0 = 0.0f, rsx1 = 0.0f;
  int rsa0 = 0, rsa1 = 0;

#define Q3G32R_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    rx3 = *(const G u32x4 *)(xp3 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx0 = sxp0[(sb_) * 8u]; rsx1 = sxp1[(sb_) * 8u]; \
    rsa0 = sap0[(sb_) * 8u]; rsa1 = sap1[(sb_) * 8u]; \
  } while (0)
#define Q3G32R_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32r_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32r_x[bf_] + (tk + 8u) * G16_LS + seg * 16u) = rx1; \
    *(LDSP u32x4 *)(g32r_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx2; \
    *(LDSP u32x4 *)(g32r_x[bf_] + (tk + 24u) * G16_LS + seg * 16u) = rx3; \
    if (t0 < 32u) { \
      g32r_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32r_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g32r_sx[bf_][t0] = rsx0; g32r_sx[bf_][t0 + 128u] = rsx1; \
    g32r_sa[bf_][t0] = (short)rsa0; g32r_sa[bf_][t0 + 128u] = (short)rsa1; \
  } while (0)
#define Q3G32R_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx = g32r_x[bf_]; \
    const LDSP float *lsx = g32r_sx[bf_]; \
    const LDSP short *lsa = g32r_sa[bf_]; \
    const v8i zm = (v8i)(0x4B400000); \
    f8 s_acc0 = (f8)(0.0f), s_acc1 = (f8)(0.0f); \
    float xa0_sum = 0.0f, xa1_sum = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 k = 4u * kh + kl; \
      v2i a0, a1; \
      q3_decode_kl(la0, ha0, kl, &a0, &a1); \
      const float dx0 = lsx[(l & 15u) * 8u + k]; \
      const float dx1 = lsx[((l & 15u) + 16u) * 8u + k]; \
      xa0_sum += (float)lsa[(l & 15u) * 8u + k] * dx0; \
      xa1_sum += (float)lsa[((l & 15u) + 16u) * 8u + k] * dx1; \
      { \
        const u32x4 b0w = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h); \
        const v2i b0 = {(int)b0w.x, (int)b0w.y}, b1 = {(int)b0w.z, (int)b0w.w}; \
        v8i c0 = IE_WMMA_IU8(1, a0, 1, b0, zm, 0); \
        c0 = IE_WMMA_IU8(1, a1, 1, b1, c0, 0); \
        s_acc0 += dx0 * (__builtin_bit_cast(f8, c0) - 12582912.0f); \
      } \
      { \
        const u32x4 b1w = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h); \
        const v2i b2 = {(int)b1w.x, (int)b1w.y}, b3 = {(int)b1w.z, (int)b1w.w}; \
        v8i c1 = IE_WMMA_IU8(1, a0, 1, b2, zm, 0); \
        c1 = IE_WMMA_IU8(1, a1, 1, b3, c1, 0); \
        s_acc1 += dx1 * (__builtin_bit_cast(f8, c1) - 12582912.0f); \
      } \
    } \
    const f8 sw = *(const LDSP f8 *)(g32r_sw[bf_] + 16u * rg + 8u * h); \
    const f8 mn = *(const LDSP f8 *)(g32r_mn[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw, s_acc0, acc0); \
    acc0 = __builtin_elementwise_fma(mn, (f8)(xa0_sum), acc0); \
    acc1 = __builtin_elementwise_fma(sw, s_acc1, acc1); \
    acc1 = __builtin_elementwise_fma(mn, (f8)(xa1_sum), acc1); \
  } while (0)

  Q3G32R_FETCH(0u, la0, ha0);
  Q3G32R_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q3G32R_FETCH(sb + 1u, ln0, hn0);
    Q3G32R_COMPUTE(bf);
    Q3G32R_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  Q3G32R_COMPUTE(bf);
  LDSP f8 *red = (LDSP f8 *)g32r_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(2u + rg) * 32u + l] = acc1; }
  lbarrier();
  if (kh == 0u && y) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(2u + rg) * 32u + l];
    const u32 t_0 = l & 15u;
    if (t_0 < tn) {
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r = rbase + 16u * rg + 8u * h + v;
        if (r < rows) y[(unsigned long)t_0 * ys + r] = epilogue(acc0[v], r, bias, res ? res + (unsigned long)t_0 * rs : res);
      }
    }
    const u32 t_1 = t_0 + 16u;
    if (t_1 < tn) {
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r = rbase + 16u * rg + 8u * h + v;
        if (r < rows) y[(unsigned long)t_1 * ys + r] = epilogue(acc1[v], r, bias, res ? res + (unsigned long)t_1 * rs : res);
      }
    }
  }
#undef Q3G32R_FETCH
#undef Q3G32R_STORE
#undef Q3G32R_COMPUTE
}

/* Wave 59A: Deterministic Split-K Double-Buffered T=17..32 R32 Q3KW_G256 (20,992 B LDS -> 192 WGs concurrent!). */
__attribute__((amdgpu_flat_work_group_size(128, 128)))
KERNEL IE_WPE(8, 10) ie_gemm_q3kw_g256_t32_r32_sk(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                                  const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                                  const G float *lora_h, const G float *lora_b, u32 lhs,
                                                  u32 sk_n, u32 sk_f32) {
  (void)lora_h; (void)lora_b; (void)lhs;
  const u32 tbase = tokid() * 32u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 32u) ? (T - tbase) : 32u;
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4, nrg32 = (rows + 31u) >> 5;
  const u32 sk = (sk_n > 1u) ? sk_n : 1u;
  const u32 sk_id = (sk > 1u) ? (wgid() / nrg32) : 0u;
  const u32 rwg = wgid() - sk_id * nrg32;
  const u32 sb_per = (sk > 1u) ? ((nsb + sk - 1u) / sk) : nsb;
  const u32 sb0 = sk_id * sb_per;
  const u32 sb1 = (sb0 + sb_per < nsb) ? (sb0 + sb_per) : nsb;
  if (sb0 >= sb1) return;

  xq += (unsigned long)tbase * xs;
  if (sk > 1u) y += (unsigned long)sk_id * (unsigned long)sk_f32;
  y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;

  const u32 rbase = rwg * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (rwg * 2u + rg < nrg) ? (rwg * 2u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 8u < tn ? tk + 8u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp3 = xq + (unsigned long)(tk + 24u < tn ? tk + 24u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 2u + (t0 >> 4) < nrg) ? (rwg * 2u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp0 = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;
  const G float *sxp1 = (const G float *)(xq + (unsigned long)(sxt + 16u < tn ? sxt + 16u : tn - 1u) * xs + 32u * nb) + sxb;
  const G int *sap0 = (const G int *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb;
  const G int *sap1 = (const G int *)(xq + (unsigned long)(sxt + 16u < tn ? sxt + 16u : tn - 1u) * xs + 36u * nb) + sxb;

  u32x4 la0, ln0, rx0, rx1, rx2, rx3;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx0 = 0.0f, rsx1 = 0.0f;
  int rsa0 = 0, rsa1 = 0;

#define Q3G32RSK_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    rx3 = *(const G u32x4 *)(xp3 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx0 = sxp0[(sb_) * 8u]; rsx1 = sxp1[(sb_) * 8u]; \
    rsa0 = sap0[(sb_) * 8u]; rsa1 = sap1[(sb_) * 8u]; \
  } while (0)
#define Q3G32RSK_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32r_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32r_x[bf_] + (tk + 8u) * G16_LS + seg * 16u) = rx1; \
    *(LDSP u32x4 *)(g32r_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx2; \
    *(LDSP u32x4 *)(g32r_x[bf_] + (tk + 24u) * G16_LS + seg * 16u) = rx3; \
    if (t0 < 32u) { \
      g32r_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32r_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g32r_sx[bf_][t0] = rsx0; g32r_sx[bf_][t0 + 128u] = rsx1; \
    g32r_sa[bf_][t0] = (short)rsa0; g32r_sa[bf_][t0 + 128u] = (short)rsa1; \
  } while (0)
#define Q3G32RSK_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx = g32r_x[bf_]; \
    const LDSP float *lsx = g32r_sx[bf_]; \
    const LDSP short *lsa = g32r_sa[bf_]; \
    const v8i zm = (v8i)(0x4B400000); \
    f8 s_acc0 = (f8)(0.0f), s_acc1 = (f8)(0.0f); \
    float xa0_sum = 0.0f, xa1_sum = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 k = 4u * kh + kl; \
      v2i a0, a1; \
      q3_decode_kl(la0, ha0, kl, &a0, &a1); \
      const float dx0 = lsx[(l & 15u) * 8u + k]; \
      const float dx1 = lsx[((l & 15u) + 16u) * 8u + k]; \
      xa0_sum += (float)lsa[(l & 15u) * 8u + k] * dx0; \
      xa1_sum += (float)lsa[((l & 15u) + 16u) * 8u + k] * dx1; \
      { \
        const u32x4 b0w = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h); \
        const v2i b0 = {(int)b0w.x, (int)b0w.y}, b1 = {(int)b0w.z, (int)b0w.w}; \
        v8i c0 = IE_WMMA_IU8(1, a0, 1, b0, zm, 0); \
        c0 = IE_WMMA_IU8(1, a1, 1, b1, c0, 0); \
        s_acc0 += dx0 * (__builtin_bit_cast(f8, c0) - 12582912.0f); \
      } \
      { \
        const u32x4 b1w = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h); \
        const v2i b2 = {(int)b1w.x, (int)b1w.y}, b3 = {(int)b1w.z, (int)b1w.w}; \
        v8i c1 = IE_WMMA_IU8(1, a0, 1, b2, zm, 0); \
        c1 = IE_WMMA_IU8(1, a1, 1, b3, c1, 0); \
        s_acc1 += dx1 * (__builtin_bit_cast(f8, c1) - 12582912.0f); \
      } \
    } \
    const f8 sw = *(const LDSP f8 *)(g32r_sw[bf_] + 16u * rg + 8u * h); \
    const f8 mn = *(const LDSP f8 *)(g32r_mn[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw, s_acc0, acc0); \
    acc0 = __builtin_elementwise_fma(mn, (f8)(xa0_sum), acc0); \
    acc1 = __builtin_elementwise_fma(sw, s_acc1, acc1); \
    acc1 = __builtin_elementwise_fma(mn, (f8)(xa1_sum), acc1); \
  } while (0)

  Q3G32RSK_FETCH(sb0, la0, ha0);
  Q3G32RSK_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb + 1u < sb1; sb++) {
    Q3G32RSK_FETCH(sb + 1u, ln0, hn0);
    Q3G32RSK_COMPUTE(bf);
    Q3G32RSK_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  Q3G32RSK_COMPUTE(bf);
  LDSP f8 *red = (LDSP f8 *)g32r_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(2u + rg) * 32u + l] = acc1; }
  lbarrier();
  if (kh == 0u && y) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(2u + rg) * 32u + l];
    const u32 t_0 = l & 15u;
    if (t_0 < tn) {
      if (sk_id == 0u) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) y[(unsigned long)t_0 * ys + r] = epilogue(acc0[v], r, bias, res ? res + (unsigned long)t_0 * rs : res);
        }
      } else {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) y[(unsigned long)t_0 * ys + r] = acc0[v];
        }
      }
    }
    const u32 t_1 = t_0 + 16u;
    if (t_1 < tn) {
      if (sk_id == 0u) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) y[(unsigned long)t_1 * ys + r] = epilogue(acc1[v], r, bias, res ? res + (unsigned long)t_1 * rs : res);
        }
      } else {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) y[(unsigned long)t_1 * ys + r] = acc1[v];
        }
      }
    }
  }
#undef Q3G32RSK_FETCH
#undef Q3G32RSK_STORE
#undef Q3G32RSK_COMPUTE
}

/* Wave 43D: Single-Pass T=33..48 Fused SwiGLU Q3KW_G256 (100 B/256, single-buffered 15.9 KB LDS -> 4 WGs/CU!).
 * Eliminates T=33..48 double-stream on Wave 44 PeriNorm Split wgu and DFlash Q3 FFN (IE_Q3KW_DF_FFN=1/2)! */
static LDS u8    g48q3_x[48u * G16_LS] __attribute__((aligned(16)));
static LDS float g48q3_sw[64u]         __attribute__((aligned(32)));
static LDS float g48q3_mn[64u]         __attribute__((aligned(32)));
static LDS float g48q3_sx[48u * 8u]    __attribute__((aligned(16)));
static LDS short g48q3_sa[48u * 8u]    __attribute__((aligned(16)));
static LDS float g48q3_lh[48u]         __attribute__((aligned(16)));

/* Wave 45A: Single-Pass T=33..48 Non-SwiGLU Q3KW_G256 (<=144 VGPRs via u=0..2 sub-tiling, 3 WGs/CU!). */
KERNEL IE_WPE(8, 12) ie_gemm_q3kw_g256_t48_db(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                              const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                              const G float *lora_h, const G float *lora_b, u32 lhs,
                                              G float *am_val, G u32 *am_idx) {
  const u32 tbase = tokid() * 48u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 48u) ? (T - tbase) : 48u;
  xq += (unsigned long)tbase * xs;
  if (y) y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f);
  const u32 rg16 = (wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk + 32u < tn ? tk + 32u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp0 = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;
  const G int   *sap0 = (const G int   *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb;
  const u32 sxt1 = (t0 < 128u) ? (sxt + 32u) : 0u;
  const G float *sxp1 = (const G float *)(xq + (unsigned long)(sxt1 < tn ? sxt1 : tn - 1u) * xs + 32u * nb) + sxb;
  const G int   *sap1 = (const G int   *)(xq + (unsigned long)(sxt1 < tn ? sxt1 : tn - 1u) * xs + 36u * nb) + sxb;

  u32x4 la0, ln0, rx0, rx1, rx2;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx0 = 0.0f, rsx1 = 0.0f;
  int rsa0 = 0, rsa1 = 0;

#define Q3G48_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx0 = sxp0[(sb_) * 8u]; rsa0 = sap0[(sb_) * 8u]; \
    if (t0 < 128u) { rsx1 = sxp1[(sb_) * 8u]; rsa1 = sap1[(sb_) * 8u]; } \
  } while (0)
#define Q3G48_STORE() \
  do { \
    *(LDSP u32x4 *)(g48q3_x + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g48q3_x + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    *(LDSP u32x4 *)(g48q3_x + (tk + 32u) * G16_LS + seg * 16u) = rx2; \
    if (t0 < 64u) { \
      g48q3_sw[t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g48q3_mn[t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g48q3_sx[t0] = rsx0; g48q3_sa[t0] = (short)rsa0; \
    if (t0 < 128u) { g48q3_sx[256u + t0] = rsx1; g48q3_sa[256u + t0] = (short)rsa1; } \
  } while (0)

  Q3G48_FETCH(0u, la0, ha0);
  Q3G48_STORE();
  lbarrier();
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q3G48_FETCH(sb + 1u, ln0, hn0);
    const LDSP u8 *lx = g48q3_x;
    const LDSP float *lsx = g48q3_sx;
    const LDSP short *lsa = g48q3_sa;
    const v8i zm = (v8i)(0x4B400000);
#pragma clang loop unroll(disable)
    for (u32 u = 0u; u < 3u; u++) {
      const u32 tu = (l & 15u) + u * 16u;
      f8 s_acc = (f8)(0.0f);
      float xa_sum = 0.0f;
#pragma unroll
      for (u32 kl = 0u; kl < 4u; kl++) {
        const u32 k = 4u * kh + kl;
        v2i a0, a1;
        q3_decode_kl(la0, ha0, kl, &a0, &a1);
        const float dx = lsx[tu * 8u + k];
        xa_sum += (float)lsa[tu * 8u + k] * dx;
        const u32x4 bw = *(const LDSP u32x4 *)(lx + tu * G16_LS + k * 32u + 16u * h);
        const v2i b0 = {(int)bw.x, (int)bw.y}, b1 = {(int)bw.z, (int)bw.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
      const f8 sw = *(const LDSP f8 *)(g48q3_sw + 16u * rg + 8u * h);
      if (u == 0u) acc0 += sw * s_acc;
      else if (u == 1u) acc1 += sw * s_acc;
      else acc2 += sw * s_acc;
      const f8 mn = *(const LDSP f8 *)(g48q3_mn + 16u * rg + 8u * h);
      if (u == 0u) acc0 += mn * xa_sum;
      else if (u == 1u) acc1 += mn * xa_sum;
      else acc2 += mn * xa_sum;
    }
    if (more) {
      lbarrier();
      Q3G48_STORE();
      lbarrier();
      la0 = ln0; ha0 = hn0;
    }
  }
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g48q3_x;
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; red[(8u + rg) * 32u + l] = acc2; }
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 6u; u++) {
      const u32 tt = 6u * w + u;
      if (tt < tn) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g48q3_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (y) {
    if (kh == 0u) {
      acc0 += red[rg * 32u + l];
      acc1 += red[(4u + rg) * 32u + l];
      acc2 += red[(8u + rg) * 32u + l];
      const u32 t_0 = l & 15u;
      if (t_0 < tn) {
        const float lh0 = lora_b ? ((lhs >> 31) ? g48q3_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
        const float lh1 = lora_b ? ((lhs >> 31) ? g48q3_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh1, lora_b[r], acc1[v]) : acc1[v];
            y[(unsigned long)t_1 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_1 * rs : res);
          }
        }
      }
      const u32 t_2 = t_0 + 32u;
      if (t_2 < tn) {
        const float lh2 = lora_b ? ((lhs >> 31) ? g48q3_lh[t_2] : lora_h[t_2 * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh2, lora_b[r], acc2[v]) : acc2[v];
            y[(unsigned long)t_2 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_2 * rs : res);
          }
        }
      }
    }
  } else if (am_val) {
    const u32 nv_tok = ys, nwg = rs;
    LDSP float *am_v = (LDSP float *)(g48q3_sx);
    LDSP u32   *am_i = (LDSP u32   *)(g48q3_sx + 192u);
    if (kh == 0u) {
      acc0 += red[rg * 32u + l];
      acc1 += red[(4u + rg) * 32u + l];
      acc2 += red[(8u + rg) * 32u + l];
      const u32 t_0 = l & 15u, t_1 = t_0 + 16u, t_2 = t_0 + 32u;
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_0 < tn) {
          const float lh0 = lora_b ? ((lhs >> 31) ? g48q3_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) {
            const u32 r = rbase + 16u * rg + 8u * h + v;
            if (r < nv_tok) {
              float val = lora_b ? __builtin_fmaf(lh0, lora_b[r], acc0[v]) : acc0[v];
              if (bias) val += bias[r];
              if (val > bv || (val == bv && r < bi)) { bv = val; bi = r; }
            }
          }
        }
        const float bv2 = I2F(xrow_i(F2I(bv))); const u32 bi2 = xrow_i(bi);
        if (bv2 > bv || (bv2 == bv && bi2 < bi)) { bv = bv2; bi = bi2; }
        if (h == 0u && t_0 < tn) { am_v[rg * 48u + t_0] = bv; am_i[rg * 48u + t_0] = bi; }
      }
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_1 < tn) {
          const float lh1 = lora_b ? ((lhs >> 31) ? g48q3_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) {
            const u32 r = rbase + 16u * rg + 8u * h + v;
            if (r < nv_tok) {
              float val = lora_b ? __builtin_fmaf(lh1, lora_b[r], acc1[v]) : acc1[v];
              if (bias) val += bias[r];
              if (val > bv || (val == bv && r < bi)) { bv = val; bi = r; }
            }
          }
        }
        const float bv2 = I2F(xrow_i(F2I(bv))); const u32 bi2 = xrow_i(bi);
        if (bv2 > bv || (bv2 == bv && bi2 < bi)) { bv = bv2; bi = bi2; }
        if (h == 0u && t_1 < tn) { am_v[rg * 48u + t_1] = bv; am_i[rg * 48u + t_1] = bi; }
      }
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_2 < tn) {
          const float lh2 = lora_b ? ((lhs >> 31) ? g48q3_lh[t_2] : lora_h[t_2 * lhs]) : 0.0f;
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) {
            const u32 r = rbase + 16u * rg + 8u * h + v;
            if (r < nv_tok) {
              float val = lora_b ? __builtin_fmaf(lh2, lora_b[r], acc2[v]) : acc2[v];
              if (bias) val += bias[r];
              if (val > bv || (val == bv && r < bi)) { bv = val; bi = r; }
            }
          }
        }
        const float bv2 = I2F(xrow_i(F2I(bv))); const u32 bi2 = xrow_i(bi);
        if (bv2 > bv || (bv2 == bv && bi2 < bi)) { bv = bv2; bi = bi2; }
        if (h == 0u && t_2 < tn) { am_v[rg * 48u + t_2] = bv; am_i[rg * 48u + t_2] = bi; }
      }
    }
    lbarrier();
    if (w == 0u) {
      if (l < tn) {
        float bv = am_v[l]; u32 bi = am_i[l];
#pragma unroll
        for (u32 g1 = 1u; g1 < 4u; g1++) {
          const float v1 = am_v[g1 * 48u + l]; const u32 i1 = am_i[g1 * 48u + l];
          if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
        }
        am_val[(unsigned long)(tbase + l) * nwg + wgid()] = bv;
        am_idx[(unsigned long)(tbase + l) * nwg + wgid()] = bi;
      }
      const u32 l2 = l + 32u;
      if (l2 < tn) {
        float bv = am_v[l2]; u32 bi = am_i[l2];
#pragma unroll
        for (u32 g1 = 1u; g1 < 4u; g1++) {
          const float v1 = am_v[g1 * 48u + l2]; const u32 i1 = am_i[g1 * 48u + l2];
          if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
        }
        am_val[(unsigned long)(tbase + l2) * nwg + wgid()] = bv;
        am_idx[(unsigned long)(tbase + l2) * nwg + wgid()] = bi;
      }
    }
  }
#undef Q3G48_FETCH
#undef Q3G48_STORE
}

KERNEL IE_WPE(8, 12) ie_gemm_q3kw_g256_t48_db_swiglu(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                     u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                     const G float *lora_a, G float *lora_part,
                                                     const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < T ? tk + 16u : T - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk + 32u < T ? tk + 32u : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp0 = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int   *sap0 = (const G int   *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;
  const u32 sxt1 = (t0 < 128u) ? (sxt + 32u) : 0u;
  const G float *sxp1 = (const G float *)(xq + (unsigned long)(sxt1 < T ? sxt1 : T - 1u) * xs + 32u * nb) + sxb;
  const G int   *sap1 = (const G int   *)(xq + (unsigned long)(sxt1 < T ? sxt1 : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 la0, ln0, rx0, rx1, rx2;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx0 = 0.0f, rsx1 = 0.0f;
  int rsa0 = 0, rsa1 = 0;

#define Q3G48S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx0 = sxp0[(sb_) * 8u]; rsa0 = sap0[(sb_) * 8u]; \
    if (t0 < 128u) { rsx1 = sxp1[(sb_) * 8u]; rsa1 = sap1[(sb_) * 8u]; } \
  } while (0)
#define Q3G48S_STORE() \
  do { \
    *(LDSP u32x4 *)(g48q3_x + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g48q3_x + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    *(LDSP u32x4 *)(g48q3_x + (tk + 32u) * G16_LS + seg * 16u) = rx2; \
    if (t0 < 64u) { \
      g48q3_sw[t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g48q3_mn[t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g48q3_sx[t0] = rsx0; g48q3_sa[t0] = (short)rsa0; \
    if (t0 < 128u) { g48q3_sx[256u + t0] = rsx1; g48q3_sa[256u + t0] = (short)rsa1; } \
  } while (0)

  Q3G48S_FETCH(0u, la0, ha0);
  Q3G48S_STORE();
  lbarrier();
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q3G48S_FETCH(sb + 1u, ln0, hn0);
    const LDSP u8 *lx = g48q3_x;
    const LDSP float *lsx = g48q3_sx;
    const LDSP short *lsa = g48q3_sa;
    const v8i zm = (v8i)(0x4B400000);
#pragma clang loop unroll(disable)
    for (u32 u = 0u; u < 3u; u++) {
      const u32 tu = (l & 15u) + u * 16u;
      f8 s_acc = (f8)(0.0f);
      float xa_sum = 0.0f;
#pragma unroll
      for (u32 kl = 0u; kl < 4u; kl++) {
        const u32 k = 4u * kh + kl;
        v2i a0, a1;
        q3_decode_kl(la0, ha0, kl, &a0, &a1);
        const float dx = lsx[tu * 8u + k];
        xa_sum += (float)lsa[tu * 8u + k] * dx;
        const u32x4 bw = *(const LDSP u32x4 *)(lx + tu * G16_LS + k * 32u + 16u * h);
        const v2i b0 = {(int)bw.x, (int)bw.y}, b1 = {(int)bw.z, (int)bw.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
      const f8 sw = *(const LDSP f8 *)(g48q3_sw + 16u * rg + 8u * h);
      if (u == 0u) acc0 += sw * s_acc;
      else if (u == 1u) acc1 += sw * s_acc;
      else acc2 += sw * s_acc;
      const f8 mn = *(const LDSP f8 *)(g48q3_mn + 16u * rg + 8u * h);
      if (u == 0u) acc0 += mn * xa_sum;
      else if (u == 1u) acc1 += mn * xa_sum;
      else acc2 += mn * xa_sum;
    }
    if (more) {
      lbarrier();
      Q3G48S_STORE();
      lbarrier();
      la0 = ln0; ha0 = hn0;
    }
  }
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g48q3_x;
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; red[(8u + rg) * 32u + l] = acc2; }
  lbarrier();
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(4u + rg) * 32u + l];
    acc2 += red[(8u + rg) * 32u + l];
  }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g48q3_x;
  if (kh == 0u) {
    const u32 is_up = rg >> 1, r_loc = 16u * (rg & 1u) + 8u * h, t_0 = l & 15u, t_1 = t_0 + 16u, t_2 = t_0 + 32u;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      sg_buf[(is_up * 48u + t_0) * 32u + r_loc + v] = acc0[v];
      sg_buf[(is_up * 48u + t_1) * 32u + r_loc + v] = acc1[v];
      sg_buf[(is_up * 48u + t_2) * 32u + r_loc + v] = acc2[v];
    }
  }
  lbarrier();
  const u32 nb_out = (ffn_full ? ffn_full : ffn) >> 5;
  const u32 wg_out = (ch_off >> 5) + wgid();
  const u32 r0_out = ch_off + r0;
  const float law = lora_a ? lora_a[r0_out + l] : 0.0f;
  const float isv = out_inv_s ? out_inv_s[r0_out + l] : 1.0f;
#pragma unroll
  for (u32 u = 0u; u < 6u; u++) {
    const u32 t = 6u * w + u;
    if (t < T) {
      const float gv = sg_buf[t * 32u + l];
      const float uv = sg_buf[(48u + t) * 32u + l];
      const float sv = (gv / (1.0f + __builtin_expf(-gv))) * uv;
      if (y) y[(unsigned long)t * ys + r0_out + l] = sv;
      if (lora_a) {
        const float dot = wave_tree_f(sv * law);
        if (l == 0u) lora_part[(unsigned long)t * nb_out + wg_out] = dot;
      }
      float svq = out_inv_s ? (sv * isv) : sv;
      if (out_rht32) svq = rht32_apply(svq, l);
      quant_wave(svq, wg_out, oq + (unsigned long)t * oqs, nb_out);
    }
  }
#undef Q3G48S_FETCH
#undef Q3G48S_STORE
}

/* Wave 31A (Carbon Rank #1): Tail-Wave Q3KW_G256 T=1..16 R32 (32 rows/WG, 128 threads = 4 waves).
 * Eliminates the 104-WG (62.5% CU occ) tail wave on DFlash-2 5x wdown + df_ctx fc (208 WGs across 64 CUs!). */
__attribute__((amdgpu_flat_work_group_size(128, 128)))
KERNEL ie_gemm_q3kw_g256_t16_r32(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                 const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                 const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (wgid() * 2u + rg < nrg) ? (wgid() * 2u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk0 = t0 >> 4, tk1 = tk0 + 8u, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk0 < T ? tk0 : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk1 < T ? tk1 : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 2u + (t0 >> 4) < nrg) ? (wgid() * 2u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 la0, ln0, rx0, rx1;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q3G32R_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q3G32R_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w32_x[bf_] + tk0 * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g16w32_x[bf_] + tk1 * G16_LS + seg * 16u) = rx1; \
    if (t0 < 32u) { \
      g16g32_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g32_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g16w32_sx[bf_][t0] = rsx; g16w32_sa[bf_][t0] = (float)rsa * rsx; \
  } while (0)

  Q3G32R_FETCH(0u, la0, ha0);
  Q3G32R_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q3G32R_FETCH(sb + 1u, ln0, hn0);
    const LDSP u8 *lx = g16w32_x[bf];
    const LDSP float *lsx = g16w32_sx[bf], *lsa = g16w32_sa[bf];
    const v8i zm = (v8i)(0x4B400000);
    f8 s_acc = (f8)(0.0f);
    float xa_sum = 0.0f;
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      xa_sum += lsa[(l & 15u) * 8u + k];
      v2i a0, a1;
      q3_decode_kl(la0, ha0, kl, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    const f8 sw = *(const LDSP f8 *)(g16g32_sw[bf] + 16u * rg + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g32_mn[bf] + 16u * rg + 8u * h);
    acc += sw * s_acc + mn * xa_sum;
    if (more) Q3G32R_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  LDSP f8 *red = (LDSP f8 *)g16w32_x;
  if (kh == 1u) red[rg * 32u + l] = acc;
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 4u; u++) {
      const u32 tt = 4u * w + u;
      if (tt < T) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g16w32_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) {
    acc += red[rg * 32u + l];
    const u32 t = l & 15u;
    if (t < T) {
      const float lh = lora_b ? ((lhs >> 31) ? g16w32_lh[t] : lora_h[t * lhs]) : 0.0f;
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
#undef Q3G32R_FETCH
#undef Q3G32R_STORE
}

/* Wave 59A: Deterministic Split-K Double-Buffered T=1..16 R32 Q3KW_G256 (for DFlash T<=16 & df_ctx!). */
__attribute__((amdgpu_flat_work_group_size(128, 128)))
KERNEL ie_gemm_q3kw_g256_t16_r32_sk(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                    const G float *lora_h, const G float *lora_b, u32 lhs,
                                    u32 sk_n, u32 sk_f32) {
  (void)lora_h; (void)lora_b; (void)lhs;
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4, nrg32 = (rows + 31u) >> 5;
  const u32 sk = (sk_n > 1u) ? sk_n : 1u;
  const u32 sk_id = (sk > 1u) ? (wgid() / nrg32) : 0u;
  const u32 rwg = wgid() - sk_id * nrg32;
  const u32 sb_per = (sk > 1u) ? ((nsb + sk - 1u) / sk) : nsb;
  const u32 sb0 = sk_id * sb_per;
  const u32 sb1 = (sb0 + sb_per < nsb) ? (sb0 + sb_per) : nsb;
  if (sb0 >= sb1) return;
  if (sk > 1u) y += (unsigned long)sk_id * (unsigned long)sk_f32;

  const u32 rbase = rwg * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (rwg * 2u + rg < nrg) ? (rwg * 2u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk0 = t0 >> 4, tk1 = tk0 + 8u, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk0 < T ? tk0 : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk1 < T ? tk1 : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 2u + (t0 >> 4) < nrg) ? (rwg * 2u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 la0, ln0, rx0, rx1;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q3G16RSK_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q3G16RSK_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w32_x[bf_] + tk0 * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g16w32_x[bf_] + tk1 * G16_LS + seg * 16u) = rx1; \
    if (t0 < 32u) { \
      g16g32_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g32_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g16w32_sx[bf_][t0] = rsx; g16w32_sa[bf_][t0] = (float)rsa * rsx; \
  } while (0)

  Q3G16RSK_FETCH(sb0, la0, ha0);
  Q3G16RSK_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb < sb1; sb++) {
    const int more = sb + 1u < sb1;
    if (more) Q3G16RSK_FETCH(sb + 1u, ln0, hn0);
    const LDSP u8 *lx = g16w32_x[bf];
    const LDSP float *lsx = g16w32_sx[bf], *lsa = g16w32_sa[bf];
    const v8i zm = (v8i)(0x4B400000);
    f8 s_acc = (f8)(0.0f);
    float xa_sum = 0.0f;
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      xa_sum += lsa[(l & 15u) * 8u + k];
      v2i a0, a1;
      q3_decode_kl(la0, ha0, kl, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    const f8 sw = *(const LDSP f8 *)(g16g32_sw[bf] + 16u * rg + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g32_mn[bf] + 16u * rg + 8u * h);
    acc += sw * s_acc + mn * xa_sum;
    if (more) Q3G16RSK_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  LDSP f8 *red = (LDSP f8 *)g16w32_x;
  if (kh == 1u) red[rg * 32u + l] = acc;
  lbarrier();
  if (kh == 0u) {
    acc += red[rg * 32u + l];
    const u32 t = l & 15u;
    if (t < T) {
      if (sk_id == 0u) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) y[(unsigned long)t * ys + r] = epilogue(acc[v], r, bias, res ? res + (unsigned long)t * rs : res);
        }
      } else {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) y[(unsigned long)t * ys + r] = acc[v];
        }
      }
    }
  }
#undef Q3G16RSK_FETCH
#undef Q3G16RSK_STORE
}

/* Wave 60B: Pure-INT32 Q8_SB256 T=17..32 Split-K Q3KW_G256 (19.0 KB LDS, <=128 VGPR vs 224 VGPR t32_r32_sk!).
 * Works for sk_n >= 1 (sk_n==1 is standard non-SK GEMM), 256 thr = 64 rows/WG, zero inner-loop FP32 VALU! */
KERNEL IE_FWGS(256, 256) IE_WPE(12, 12) ie_gemm_q3kw_g256_t32_sb_sk(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y,
                                                  u32 rows, u32 nb, const G float *bias, const G float *res,
                                                  u32 T, u32 xs, u32 ys, u32 rs,
                                                  const G float *lora_h, const G float *lora_b, u32 lhs,
                                                  u32 sk_n, u32 sk_f32) {
  (void)lora_h; (void)lora_b; (void)lhs;
  const u32 tbase = tokid() * 32u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 32u) ? (T - tbase) : 32u;
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4, nrg64 = (rows + 63u) >> 6;
  const u32 sk = (sk_n > 1u) ? sk_n : 1u;
  const u32 sk_id = (sk > 1u) ? (wgid() / nrg64) : 0u;
  const u32 rwg = wgid() - sk_id * nrg64;
  const u32 sb_per = (sk > 1u) ? ((nsb + sk - 1u) / sk) : nsb;
  const u32 sb0 = sk_id * sb_per;
  const u32 sb1 = (sb0 + sb_per < nsb) ? (sb0 + sb_per) : nsb;
  if (sb0 >= sb1) return;

  xq += (unsigned long)tbase * xs;
  if (sk > 1u) y += (unsigned long)sk_id * (unsigned long)sk_f32;
  y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;

  const u32 rbase = rwg * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (rwg * 4u + rg < nrg) ? (rwg * 4u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 4u + (t0 >> 4) < nrg) ? (rwg * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 la0, ln0, rx0, rx1;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q3SB32SK_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 32u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
  } while (0)
#define Q3SB32SK_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32sb_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g32sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 32u) { g32sb_sx[bf_][t0] = rsx; g32sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q3SB32SK_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g32sb_x[bf_]; \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u; \
    const v8i zm = (v8i)(0x4B400000); \
    v8i c0 = zm, c1 = zm; \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      v2i a0, a1; \
      q3_decode_kl(la0, ha0, kl, &a0, &a1); \
      const u32 loff = (4u * kh + kl) * 32u + 16u * h; \
      const u32x4 b0w = *(const LDSP u32x4 *)(lx_ + tu0 * G16_LS + loff); \
      const u32x4 b1w = *(const LDSP u32x4 *)(lx_ + tu1 * G16_LS + loff); \
      c0 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)b0w.x, (int)b0w.y}), c0, 0); \
      c1 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)b1w.x, (int)b1w.y}), c1, 0); \
      c0 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)b0w.z, (int)b0w.w}), c0, 0); \
      c1 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)b1w.z, (int)b1w.w}), c1, 0); \
    } \
    const f8 sw = *(const LDSP f8 *)(g32sb_sw[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw * (f8)(g32sb_sx[bf_][tu0]), __builtin_bit_cast(f8, c0) - 12582912.0f, acc0); \
    acc1 = __builtin_elementwise_fma(sw * (f8)(g32sb_sx[bf_][tu1]), __builtin_bit_cast(f8, c1) - 12582912.0f, acc1); \
    if (kh == 0u) { \
      const f8 mn = *(const LDSP f8 *)(g32sb_mn[bf_] + 16u * rg + 8u * h); \
      acc0 = __builtin_elementwise_fma(mn, (f8)(g32sb_sa[bf_][tu0]), acc0); \
      acc1 = __builtin_elementwise_fma(mn, (f8)(g32sb_sa[bf_][tu1]), acc1); \
    } \
  } while (0)

  Q3SB32SK_FETCH(sb0, la0, ha0);
  Q3SB32SK_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb + 1u < sb1; sb++) {
    Q3SB32SK_FETCH(sb + 1u, ln0, hn0);
    Q3SB32SK_COMPUTE(bf);
    Q3SB32SK_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  Q3SB32SK_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g32sb_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; }
  lbarrier();
  if (kh == 0u) {
    acc0 += red[rg * 32u + l]; acc1 += red[(4u + rg) * 32u + l];
    const u32 t_0 = l & 15u, t_1 = t_0 + 16u;
    if (t_0 < tn) {
      if (sk_id == 0u) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) { const u32 r = rbase + 16u * rg + 8u * h + v; if (r < rows) y[(unsigned long)t_0 * ys + r] = epilogue(acc0[v], r, bias, res ? res + (unsigned long)t_0 * rs : res); }
      } else {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) { const u32 r = rbase + 16u * rg + 8u * h + v; if (r < rows) y[(unsigned long)t_0 * ys + r] = acc0[v]; }
      }
    }
    if (t_1 < tn) {
      if (sk_id == 0u) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) { const u32 r = rbase + 16u * rg + 8u * h + v; if (r < rows) y[(unsigned long)t_1 * ys + r] = epilogue(acc1[v], r, bias, res ? res + (unsigned long)t_1 * rs : res); }
      } else {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) { const u32 r = rbase + 16u * rg + 8u * h + v; if (r < rows) y[(unsigned long)t_1 * ys + r] = acc1[v]; }
      }
    }
  }
#undef Q3SB32SK_FETCH
#undef Q3SB32SK_STORE
#undef Q3SB32SK_COMPUTE
}

/* Wave 66B: 32-row / 128-thread Pure-INT32 Q8_SB256 T=17..32 Q3KW_G256 Split-K + Coalesced f32x4 Epilogue!
 * Doubles WGP occupancy on DFlash-2 10x aconv/fconv (1664x6656: 26 -> 52 WGs!) and on df_sk>1 DFlash GEMMs! */
KERNEL IE_FWGS(128, 128) IE_WPE(8, 12) ie_gemm_q3kw_g256_t32_r32_sb_sk(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y,
                                                                      u32 rows, u32 nb, const G float *bias, const G float *res,
                                                                      u32 T, u32 xs, u32 ys, u32 rs,
                                                                      const G float *lora_h, const G float *lora_b, u32 lhs,
                                                                      u32 sk_n, u32 sk_f32) {
  (void)lora_h; (void)lora_b; (void)lhs;
  const u32 tbase = tokid() * 32u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 32u) ? (T - tbase) : 32u;
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4, nrg32 = (rows + 31u) >> 5;
  const u32 sk = (sk_n > 1u) ? sk_n : 1u;
  const u32 sk_id = (sk > 1u) ? (wgid() / nrg32) : 0u;
  const u32 rwg = wgid() - sk_id * nrg32;
  const u32 sb_per = (sk > 1u) ? ((nsb + sk - 1u) / sk) : nsb;
  const u32 sb0 = sk_id * sb_per;
  const u32 sb1 = (sb0 + sb_per < nsb) ? (sb0 + sb_per) : nsb;
  if (sb0 >= sb1) return;

  xq += (unsigned long)tbase * xs;
  if (sk > 1u) y += (unsigned long)sk_id * (unsigned long)sk_f32;
  y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;

  const u32 rbase = rwg * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (rwg * 2u + rg < nrg) ? (rwg * 2u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 8u < tn ? tk + 8u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp3 = xq + (unsigned long)(tk + 24u < tn ? tk + 24u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 2u + (t0 >> 4) < nrg) ? (rwg * 2u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 la0, ln0, rx0, rx1, rx2, rx3;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q3SB32RSK_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    rx3 = *(const G u32x4 *)(xp3 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) { rs1 = sp[(unsigned long)(sb_) * 16ul]; rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
  } while (0)
#define Q3SB32RSK_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32sb_x[bf_] + (tk + 8u) * G16_LS + seg * 16u) = rx1; \
    *(LDSP u32x4 *)(g32sb_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx2; \
    *(LDSP u32x4 *)(g32sb_x[bf_] + (tk + 24u) * G16_LS + seg * 16u) = rx3; \
    if (t0 < 32u) { \
      g32sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
      g32sb_sx[bf_][t0] = rsx; g32sb_sa[bf_][t0] = rsa; \
    } \
  } while (0)
#define Q3SB32RSK_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g32sb_x[bf_]; \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u; \
    const v8i zm = (v8i)(0x4B400000); \
    v8i c0 = zm, c1 = zm; \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      v2i a0, a1; \
      q3_decode_kl(la0, ha0, kl, &a0, &a1); \
      const u32 loff = (4u * kh + kl) * 32u + 16u * h; \
      const u32x4 b0w = *(const LDSP u32x4 *)(lx_ + tu0 * G16_LS + loff); \
      const u32x4 b1w = *(const LDSP u32x4 *)(lx_ + tu1 * G16_LS + loff); \
      c0 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)b0w.x, (int)b0w.y}), c0, 0); \
      c1 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)b1w.x, (int)b1w.y}), c1, 0); \
      c0 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)b0w.z, (int)b0w.w}), c0, 0); \
      c1 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)b1w.z, (int)b1w.w}), c1, 0); \
    } \
    const f8 sw = *(const LDSP f8 *)(g32sb_sw[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw * (f8)(g32sb_sx[bf_][tu0]), __builtin_bit_cast(f8, c0) - 12582912.0f, acc0); \
    acc1 = __builtin_elementwise_fma(sw * (f8)(g32sb_sx[bf_][tu1]), __builtin_bit_cast(f8, c1) - 12582912.0f, acc1); \
    if (kh == 0u) { \
      const f8 mn = *(const LDSP f8 *)(g32sb_mn[bf_] + 16u * rg + 8u * h); \
      acc0 = __builtin_elementwise_fma(mn, (f8)(g32sb_sa[bf_][tu0]), acc0); \
      acc1 = __builtin_elementwise_fma(mn, (f8)(g32sb_sa[bf_][tu1]), acc1); \
    } \
  } while (0)

  Q3SB32RSK_FETCH(sb0, la0, ha0);
  Q3SB32RSK_STORE(0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb + 1u < sb1; sb++) {
    Q3SB32RSK_FETCH(sb + 1u, ln0, hn0);
    Q3SB32RSK_COMPUTE(bf);
    Q3SB32RSK_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  Q3SB32RSK_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g32sb_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(2u + rg) * 32u + l] = acc1; }
  lbarrier();
  if (kh == 0u) { acc0 += red[rg * 32u + l]; acc1 += red[(2u + rg) * 32u + l]; }
  lbarrier();
  LDSP float *lt = (LDSP float *)g32sb_x[0];
  if (kh == 0u) {
    LDSP float *p0 = lt + (l & 15u) * 36u + 16u * rg + 8u * h;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) { p0[v] = acc0[v]; p0[16u * 36u + v] = acc1[v]; }
  }
  lbarrier();
  const int fast_f4 = (rbase + 32u <= rows) && ((ys & 3u) == 0u) && (sk_id != 0u || !res || ((rs & 3u) == 0u));
  const u32 c4_ = l & 7u, r4_ = rbase + 4u * c4_;
#pragma unroll
  for (u32 u = 0u; u < 2u; u++) {
    const u32 tk_ = 8u * w + 4u * u + (l >> 3);
    if (tk_ < tn) {
      f32x4 vv_ = *(const LDSP f32x4 *)(lt + tk_ * 36u + 4u * c4_);
      if (sk_id == 0u) {
        if (fast_f4) {
          if (bias) vv_ += *(const G f32x4 *)(bias + r4_);
          if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_);
          *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
        } else {
          const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res;
          if (r4_ + 0u < rows) y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(vv_.x, r4_ + 0u, bias, rp_);
          if (r4_ + 1u < rows) y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(vv_.y, r4_ + 1u, bias, rp_);
          if (r4_ + 2u < rows) y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(vv_.z, r4_ + 2u, bias, rp_);
          if (r4_ + 3u < rows) y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(vv_.w, r4_ + 3u, bias, rp_);
        }
      } else if (fast_f4) {
        *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
      } else {
        if (r4_ + 0u < rows) y[(unsigned long)tk_ * ys + r4_ + 0u] = vv_.x;
        if (r4_ + 1u < rows) y[(unsigned long)tk_ * ys + r4_ + 1u] = vv_.y;
        if (r4_ + 2u < rows) y[(unsigned long)tk_ * ys + r4_ + 2u] = vv_.z;
        if (r4_ + 3u < rows) y[(unsigned long)tk_ * ys + r4_ + 3u] = vv_.w;
      }
    }
  }
#undef Q3SB32RSK_FETCH
#undef Q3SB32RSK_STORE
#undef Q3SB32RSK_COMPUTE
}

/* Wave 60B: Pure-INT32 Q8_SB256 T=17..32 SwiGLU Q3KW_G256 + 8-WG atomic Q8_SB256 tail (0 requant launches!) */
KERNEL IE_FWGS(256, 256) IE_WPE(12, 12) ie_gemm_q3kw_g256_t32_sb_swiglu(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                      u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                      const G float *lora_a, G float *lora_part,
                                                      const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off,
                                                      G u8 *oq_tmp, G u32 *sb_done) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < T ? tk + 16u : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  u32x4 la0, ln0, rx0, rx1;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q3SB32S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 32u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
  } while (0)
#define Q3SB32S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32sb_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g32sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 32u) { g32sb_sx[bf_][t0] = rsx; g32sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q3SB32S_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g32sb_x[bf_]; \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u; \
    const v8i zm = (v8i)(0x4B400000); \
    v8i c0 = zm, c1 = zm; \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      v2i a0, a1; \
      q3_decode_kl(la0, ha0, kl, &a0, &a1); \
      const u32 loff = (4u * kh + kl) * 32u + 16u * h; \
      const u32x4 b0w = *(const LDSP u32x4 *)(lx_ + tu0 * G16_LS + loff); \
      const u32x4 b1w = *(const LDSP u32x4 *)(lx_ + tu1 * G16_LS + loff); \
      c0 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)b0w.x, (int)b0w.y}), c0, 0); \
      c1 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)b1w.x, (int)b1w.y}), c1, 0); \
      c0 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)b0w.z, (int)b0w.w}), c0, 0); \
      c1 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)b1w.z, (int)b1w.w}), c1, 0); \
    } \
    const f8 sw = *(const LDSP f8 *)(g32sb_sw[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw * (f8)(g32sb_sx[bf_][tu0]), __builtin_bit_cast(f8, c0) - 12582912.0f, acc0); \
    acc1 = __builtin_elementwise_fma(sw * (f8)(g32sb_sx[bf_][tu1]), __builtin_bit_cast(f8, c1) - 12582912.0f, acc1); \
    if (kh == 0u) { \
      const f8 mn = *(const LDSP f8 *)(g32sb_mn[bf_] + 16u * rg + 8u * h); \
      acc0 = __builtin_elementwise_fma(mn, (f8)(g32sb_sa[bf_][tu0]), acc0); \
      acc1 = __builtin_elementwise_fma(mn, (f8)(g32sb_sa[bf_][tu1]), acc1); \
    } \
  } while (0)

  Q3SB32S_FETCH(0u, la0, ha0);
  Q3SB32S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q3SB32S_FETCH(sb + 1u, ln0, hn0);
    Q3SB32S_COMPUTE(bf);
    Q3SB32S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  Q3SB32S_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g32sb_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g32sb_x[1];
  if (kh == 0u) {
    acc0 += red[rg * 32u + l]; acc1 += red[(4u + rg) * 32u + l];
    const u32 is_up = rg >> 1, r_loc = 16u * (rg & 1u) + 8u * h, t_0 = l & 15u, t_1 = t_0 + 16u;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      sg_buf[(is_up * 32u + t_0) * 32u + r_loc + v] = acc0[v];
      sg_buf[(is_up * 32u + t_1) * 32u + r_loc + v] = acc1[v];
    }
  }
  lbarrier();
  const u32 nb_out = (ffn_full ? ffn_full : ffn) >> 5;
  const u32 wg_out = (ch_off >> 5) + wgid();
  const u32 r0_out = ch_off + r0;
  const float law = lora_a ? lora_a[r0_out + l] : 0.0f;
  const float isv = out_inv_s ? out_inv_s[r0_out + l] : 1.0f;
  const int fuse_sb = (oq != (G u8 *)0 && oq_tmp != (G u8 *)0 && sb_done != (G u32 *)0 && (ch_off & 255u) == 0u);
  G u8 *q32_dst = fuse_sb ? oq_tmp : oq;
#pragma unroll
  for (u32 u = 0u; u < 4u; u++) {
    const u32 t = 4u * w + u;
    if (t < T) {
      const float gv = sg_buf[t * 32u + l];
      const float uv = sg_buf[(32u + t) * 32u + l];
      const float sv = (gv / (1.0f + __builtin_expf(-gv))) * uv;
      if (y) y[(unsigned long)t * ys + r0_out + l] = sv;
      if (lora_a) {
        const float dot = wave_tree_f(sv * law);
        if (l == 0u) lora_part[(unsigned long)t * nb_out + wg_out] = dot;
      }
      float svq = out_inv_s ? (sv * isv) : sv;
      if (out_rht32) svq = rht32_apply(svq, l);
      quant_wave(svq, wg_out, q32_dst + (unsigned long)t * oqs, nb_out);
    }
  }
  Q4SB_SWIGLU_FUSE_TAIL(g32sb_x[0]);
#undef Q3SB32S_FETCH
#undef Q3SB32S_STORE
#undef Q3SB32S_COMPUTE
}

/* Wave 67B (D1): 32-row / 128-thread Pure-INT32 Q8_SB256 T=1..16 Q3KW_G256 Split-K + Coalesced f32x4 Epilogue!
 * Unlocks pure-INT32 Q8_SB256 on 95%+ of DFlash steps where IE_DF_ADAPT_N=1 clamps T=16! */
KERNEL IE_FWGS(128, 128) IE_WPE(8, 12) ie_gemm_q3kw_g256_t16_r32_sb_sk(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y,
                                                                      u32 rows, u32 nb, const G float *bias, const G float *res,
                                                                      u32 T, u32 xs, u32 ys, u32 rs,
                                                                      const G float *lora_h, const G float *lora_b, u32 lhs,
                                                                      u32 sk_n, u32 sk_f32) {
  (void)lora_h; (void)lora_b; (void)lhs;
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4, nrg32 = (rows + 31u) >> 5;
  const u32 sk = (sk_n > 1u) ? sk_n : 1u;
  const u32 sk_id = (sk > 1u) ? (wgid() / nrg32) : 0u;
  const u32 rwg = wgid() - sk_id * nrg32;
  const u32 sb_per = (sk > 1u) ? ((nsb + sk - 1u) / sk) : nsb;
  const u32 sb0 = sk_id * sb_per;
  const u32 sb1 = (sb0 + sb_per < nsb) ? (sb0 + sb_per) : nsb;
  if (sb0 >= sb1) return;
  if (sk > 1u) y += (unsigned long)sk_id * (unsigned long)sk_f32;

  const u32 rbase = rwg * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f);
  const u32 rg16 = (rwg * 2u + rg < nrg) ? (rwg * 2u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 8u < T ? tk + 8u : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 2u + (t0 >> 4) < nrg) ? (rwg * 2u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  u32x4 la0, ln0, rx0, rx1;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q3SB16RSK_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 16u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
  } while (0)
#define Q3SB16RSK_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g16sb_x[bf_] + (tk + 8u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 32u) { \
      g16sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 16u) { g16sb_sx[bf_][t0] = rsx; g16sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q3SB16RSK_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g16sb_x[bf_]; \
    const u32 tu0 = l & 15u; \
    v8i c0 = (v8i)(0x4B400000); \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      v2i a0, a1; \
      q3_decode_kl(la0, ha0, kl, &a0, &a1); \
      const u32 loff = (4u * kh + kl) * 32u + 16u * h; \
      const u32x4 b0w = *(const LDSP u32x4 *)(lx_ + tu0 * G16_LS + loff); \
      c0 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)b0w.x, (int)b0w.y}), c0, 0); \
      c0 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)b0w.z, (int)b0w.w}), c0, 0); \
    } \
    const f8 sw = *(const LDSP f8 *)(g16sb_sw[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw * (f8)(g16sb_sx[bf_][tu0]), __builtin_bit_cast(f8, c0) - 12582912.0f, acc0); \
    if (kh == 0u) { \
      const f8 mn = *(const LDSP f8 *)(g16sb_mn[bf_] + 16u * rg + 8u * h); \
      acc0 = __builtin_elementwise_fma(mn, (f8)(g16sb_sa[bf_][tu0]), acc0); \
    } \
  } while (0)

  Q3SB16RSK_FETCH(sb0, la0, ha0);
  Q3SB16RSK_STORE(0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb + 1u < sb1; sb++) {
    Q3SB16RSK_FETCH(sb + 1u, ln0, hn0);
    Q3SB16RSK_COMPUTE(bf);
    Q3SB16RSK_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  Q3SB16RSK_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g16sb_x[0];
  if (kh == 1u) red[rg * 32u + l] = acc0;
  lbarrier();
  if (kh == 0u) acc0 += red[rg * 32u + l];
  lbarrier();
  LDSP float *lt = (LDSP float *)g16sb_x[0];
  if (kh == 0u) {
    LDSP float *p0 = lt + (l & 15u) * 36u + 16u * rg + 8u * h;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) p0[v] = acc0[v];
  }
  lbarrier();
  const int fast_f4 = (rbase + 32u <= rows) && ((ys & 3u) == 0u) && (sk_id != 0u || !res || ((rs & 3u) == 0u));
  const u32 tk_ = 4u * w + (l >> 3), c4_ = l & 7u, r4_ = rbase + 4u * c4_;
  if (tk_ < T) {
    f32x4 vv_ = *(const LDSP f32x4 *)(lt + tk_ * 36u + 4u * c4_);
    if (sk_id == 0u) {
      if (fast_f4) {
        if (bias) vv_ += *(const G f32x4 *)(bias + r4_);
        if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_);
        *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
      } else {
        const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res;
        if (r4_ + 0u < rows) y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(vv_.x, r4_ + 0u, bias, rp_);
        if (r4_ + 1u < rows) y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(vv_.y, r4_ + 1u, bias, rp_);
        if (r4_ + 2u < rows) y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(vv_.z, r4_ + 2u, bias, rp_);
        if (r4_ + 3u < rows) y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(vv_.w, r4_ + 3u, bias, rp_);
      }
    } else if (fast_f4) {
      *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
    } else {
      if (r4_ + 0u < rows) y[(unsigned long)tk_ * ys + r4_ + 0u] = vv_.x;
      if (r4_ + 1u < rows) y[(unsigned long)tk_ * ys + r4_ + 1u] = vv_.y;
      if (r4_ + 2u < rows) y[(unsigned long)tk_ * ys + r4_ + 2u] = vv_.z;
      if (r4_ + 3u < rows) y[(unsigned long)tk_ * ys + r4_ + 3u] = vv_.w;
    }
  }
#undef Q3SB16RSK_FETCH
#undef Q3SB16RSK_STORE
#undef Q3SB16RSK_COMPUTE
}

/* Wave 67B (D1): Pure-INT32 Q8_SB256 T=1..16 SwiGLU Q3KW_G256 + 8-WG atomic Q8_SB256 tail (0 requant launches!) */
KERNEL IE_FWGS(256, 256) IE_WPE(12, 12) ie_gemm_q3kw_g256_t16_sb_swiglu(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                      u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                      const G float *lora_a, G float *lora_part,
                                                      const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off,
                                                      G u8 *oq_tmp, G u32 *sb_done) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  u32x4 la0, ln0, rx0;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q3SB16S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 16u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
  } while (0)
#define Q3SB16S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    if (t0 < 64u) { \
      g16sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 16u) { g16sb_sx[bf_][t0] = rsx; g16sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q3SB16S_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g16sb_x[bf_]; \
    const u32 tu0 = l & 15u; \
    v8i c0 = (v8i)(0x4B400000); \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      v2i a0, a1; \
      q3_decode_kl(la0, ha0, kl, &a0, &a1); \
      const u32 loff = (4u * kh + kl) * 32u + 16u * h; \
      const u32x4 b0w = *(const LDSP u32x4 *)(lx_ + tu0 * G16_LS + loff); \
      c0 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)b0w.x, (int)b0w.y}), c0, 0); \
      c0 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)b0w.z, (int)b0w.w}), c0, 0); \
    } \
    const f8 sw = *(const LDSP f8 *)(g16sb_sw[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw * (f8)(g16sb_sx[bf_][tu0]), __builtin_bit_cast(f8, c0) - 12582912.0f, acc0); \
    if (kh == 0u) { \
      const f8 mn = *(const LDSP f8 *)(g16sb_mn[bf_] + 16u * rg + 8u * h); \
      acc0 = __builtin_elementwise_fma(mn, (f8)(g16sb_sa[bf_][tu0]), acc0); \
    } \
  } while (0)

  Q3SB16S_FETCH(0u, la0, ha0);
  Q3SB16S_STORE(0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q3SB16S_FETCH(sb + 1u, ln0, hn0);
    Q3SB16S_COMPUTE(bf);
    Q3SB16S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  Q3SB16S_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g16sb_x[0];
  if (kh == 1u) red[rg * 32u + l] = acc0;
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g16sb_x[1];
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    const u32 is_up = rg >> 1, r_loc = 16u * (rg & 1u) + 8u * h, t_0 = l & 15u;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) sg_buf[(is_up * 16u + t_0) * 32u + r_loc + v] = acc0[v];
  }
  lbarrier();
  const u32 nb_out = (ffn_full ? ffn_full : ffn) >> 5;
  const u32 wg_out = (ch_off >> 5) + wgid();
  const u32 r0_out = ch_off + r0;
  const float law = lora_a ? lora_a[r0_out + l] : 0.0f;
  const float isv = out_inv_s ? out_inv_s[r0_out + l] : 1.0f;
  const int fuse_sb = (oq != (G u8 *)0 && oq_tmp != (G u8 *)0 && sb_done != (G u32 *)0 && (ch_off & 255u) == 0u);
  G u8 *q32_dst = fuse_sb ? oq_tmp : oq;
#pragma unroll
  for (u32 u = 0u; u < 2u; u++) {
    const u32 t = 2u * w + u;
    if (t < T) {
      const float gv = sg_buf[t * 32u + l];
      const float uv = sg_buf[(16u + t) * 32u + l];
      const float sv = (gv / (1.0f + __builtin_expf(-gv))) * uv;
      if (y) y[(unsigned long)t * ys + r0_out + l] = sv;
      if (lora_a) {
        const float dot = wave_tree_f(sv * law);
        if (l == 0u) lora_part[(unsigned long)t * nb_out + wg_out] = dot;
      }
      float svq = out_inv_s ? (sv * isv) : sv;
      if (out_rht32) svq = rht32_apply(svq, l);
      quant_wave(svq, wg_out, q32_dst + (unsigned long)t * oqs, nb_out);
    }
  }
  Q4SB_SWIGLU_FUSE_TAIL(g16sb_x[0]);
#undef Q3SB16S_FETCH
#undef Q3SB16S_STORE
#undef Q3SB16S_COMPUTE
}

/* Wave 67B (P3): 128-row x 128-tok 2x4 WMMA Pure-INT32 Q8_SB256 Q3KW_G256 Prefill!
 * Eliminates 32x GDDR6 re-reads of d->fc (86.5 MB) + wkv_all (26.6 MB) inside sec==2 df_ctx during pf1024 (-4..5 ms)! */
KERNEL IE_FWGS(256, 256) IE_WPE(4, 8) ie_gemm_q3kw_g256_t128_sb(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                               const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                               const G float *lora_h, const G float *lora_b, u32 lhs,
                                               G float *am_val, G u32 *am_idx) {
  (void)lora_h; (void)lora_b; (void)lhs; (void)am_val; (void)am_idx;
  /* Wave 69 (W69-P3b): Zero-VGPR 4x8 2D MALL superblock swizzle for df_ctx fc + wkv_all */
  const u32 n_rb = __builtin_amdgcn_readfirstlane((rows + 127u) >> 7);
  const u32 n_tt = __builtin_amdgcn_readfirstlane((T + 127u) >> 7);
  const u32 swz_r = 4u;
  u32 tt, rb;
  if (n_tt > 1u && (n_rb % swz_r) == 0u) {
    const u32 grp = __builtin_amdgcn_readfirstlane(swz_r * n_tt);
    const u32 sb_g = __builtin_amdgcn_readfirstlane(wgid() / grp);
    const u32 rem = __builtin_amdgcn_readfirstlane(wgid() - sb_g * grp);
    tt = __builtin_amdgcn_readfirstlane(rem % n_tt);
    rb = __builtin_amdgcn_readfirstlane(sb_g * swz_r + (rem / n_tt));
  } else {
    tt = __builtin_amdgcn_readfirstlane(wgid() % n_tt);
    rb = __builtin_amdgcn_readfirstlane(wgid() / n_tt);
  }
  const u32 tbase = __builtin_amdgcn_readfirstlane(tt * 128u);
  if (tbase >= T) return;
  const u32 tn = __builtin_amdgcn_readfirstlane((T - tbase < 128u) ? (T - tbase) : 128u);
  xq += (unsigned long)tbase * xs;
  if (y) y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;

  const u32 nsb = __builtin_amdgcn_readfirstlane(nb >> 3);
  const u32 nkh = __builtin_amdgcn_readfirstlane(nsb << 1);
  const u32 nrg = __builtin_amdgcn_readfirstlane((rows + 15u) >> 4);
  const u32 rbase = __builtin_amdgcn_readfirstlane(rb * 128u);
  const u32 t0 = tid(), w = __builtin_amdgcn_readfirstlane(t0 >> 5), l = lane(), h = l >> 4, t_lo = l & 15u;
  const u32 wy = __builtin_amdgcn_readfirstlane(w >> 1), wx = __builtin_amdgcn_readfirstlane(w & 1u);
  const u32 tx0 = 64u * wx + t_lo;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);
  v8i ic0 = (v8i)(0x4B400000), ic1 = (v8i)(0x4B400000), ic2 = (v8i)(0x4B400000), ic3 = (v8i)(0x4B400000);
  v8i ic4 = (v8i)(0x4B400000), ic5 = (v8i)(0x4B400000), ic6 = (v8i)(0x4B400000), ic7 = (v8i)(0x4B400000);

  const u32 rg0 = __builtin_amdgcn_readfirstlane((rb * 8u + 2u * wy < nrg) ? (rb * 8u + 2u * wy) : (nrg - 1u));
  const u32 rg1 = __builtin_amdgcn_readfirstlane((rb * 8u + 2u * wy + 1u < nrg) ? (rb * 8u + 2u * wy + 1u) : (nrg - 1u));
  const G u32 *wp0 = pw + (unsigned long)rg0 * nsb * 384ul;
  const unsigned long wp_d1 = (unsigned long)(rg1 - rg0) * (unsigned long)nsb * 384ul;

  const u32 tk = t0 >> 2, seg = t0 & 3u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 64u < tn ? tk + 64u : tn - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (rb * 8u + srg_loc < nrg) ? (rb * 8u + srg_loc) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 la0, la1, ln0, ln1, rx0, rx1;
  q3_u32x2 ha0, ha1, hn0, hn1;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q3K64P_FETCH_W(kh_idx_, d0_, h0_, d1_, h1_) \
  do { \
    const G u32 *w0_ = wp0 + (unsigned long)(kh_idx_) * 192ul; \
    const G u32 *w1_ = w0_ + wp_d1; \
    (d0_) = ((const G u32x4 *)(w0_))[l]; \
    (h0_) = ((const G q3_u32x2 *)(w0_ + 128u))[l]; \
    (d1_) = ((const G u32x4 *)(w1_))[l]; \
    (h1_) = ((const G q3_u32x2 *)(w1_ + 128u))[l]; \
  } while (0)

#define Q3K64P_FETCH_X(st_, do_sc_) \
  do { \
    const unsigned long xo_ = (unsigned long)(st_) * 64ul; \
    rx0 = *(const G u32x4 *)(xp0 + xo_); \
    rx1 = *(const G u32x4 *)(xp1 + xo_); \
    if ((do_sc_) && t0 < 128u) { \
      const u32 sb_ = (st_) >> 2; \
      rs1 = sp[(unsigned long)sb_ * 16ul]; \
      rsx = sxp[sb_]; \
      rsa = sap[sb_]; \
    } \
  } while (0)

#define Q3K64P_STORE_X(bf_, st_, do_sc_) \
  do { \
    *(LDSP u32x4 *)(g128k_x[bf_] + tk * K64_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g128k_x[bf_] + (tk + 64u) * K64_LS + seg * 16u) = rx1; \
    if ((do_sc_) && t0 < 128u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      g128k_sw[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g128k_mn[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
      g128k_sx[sbf_][t0] = rsx; \
      g128k_sa[sbf_][t0] = rsa; \
    } \
  } while (0)

#define Q3K64P_WMMA_KL(lx_, o_off_, kl_) \
  do { \
    v2i a00_, a01_, a10_, a11_; \
    q3_decode_kl(la0, ha0, (kl_), &a00_, &a01_); \
    q3_decode_kl(la1, ha1, (kl_), &a10_, &a11_); \
    { \
      const u32x4 b0_ = *(const LDSP u32x4 *)((lx_) + (tx0) * K64_LS + (o_off_)); \
      const u32x4 b1_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 16u) * K64_LS + (o_off_)); \
      const v2i b0l_ = {(int)b0_.x, (int)b0_.y}, b0h_ = {(int)b0_.z, (int)b0_.w}; \
      const v2i b1l_ = {(int)b1_.x, (int)b1_.y}, b1h_ = {(int)b1_.z, (int)b1_.w}; \
      ic0 = IE_WMMA_IU8(1, a00_, 1, b0l_, ic0, 0); ic4 = IE_WMMA_IU8(1, a10_, 1, b0l_, ic4, 0); \
      ic1 = IE_WMMA_IU8(1, a00_, 1, b1l_, ic1, 0); ic5 = IE_WMMA_IU8(1, a10_, 1, b1l_, ic5, 0); \
      ic0 = IE_WMMA_IU8(1, a01_, 1, b0h_, ic0, 0); ic4 = IE_WMMA_IU8(1, a11_, 1, b0h_, ic4, 0); \
      ic1 = IE_WMMA_IU8(1, a01_, 1, b1h_, ic1, 0); ic5 = IE_WMMA_IU8(1, a11_, 1, b1h_, ic5, 0); \
      __asm__ volatile("" : "+v"(ic0), "+v"(ic1), "+v"(ic4), "+v"(ic5)); \
    } \
    { \
      const u32x4 b2_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 32u) * K64_LS + (o_off_)); \
      const u32x4 b3_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 48u) * K64_LS + (o_off_)); \
      const v2i b2l_ = {(int)b2_.x, (int)b2_.y}, b2h_ = {(int)b2_.z, (int)b2_.w}; \
      const v2i b3l_ = {(int)b3_.x, (int)b3_.y}, b3h_ = {(int)b3_.z, (int)b3_.w}; \
      ic2 = IE_WMMA_IU8(1, a00_, 1, b2l_, ic2, 0); ic6 = IE_WMMA_IU8(1, a10_, 1, b2l_, ic6, 0); \
      ic3 = IE_WMMA_IU8(1, a00_, 1, b3l_, ic3, 0); ic7 = IE_WMMA_IU8(1, a10_, 1, b3l_, ic7, 0); \
      ic2 = IE_WMMA_IU8(1, a01_, 1, b2h_, ic2, 0); ic6 = IE_WMMA_IU8(1, a11_, 1, b2h_, ic6, 0); \
      ic3 = IE_WMMA_IU8(1, a01_, 1, b3h_, ic3, 0); ic7 = IE_WMMA_IU8(1, a11_, 1, b3h_, ic7, 0); \
    } \
  } while (0)

#define Q3K64P_FLUSH(sbf_) \
  do { \
    { \
      const f8 sw0_ = *(const LDSP f8 *)(g128k_sw[sbf_] + 32u * wy + 8u * h); \
      acc0 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0]),       __builtin_bit_cast(f8, ic0) - 12582912.0f, acc0); \
      acc1 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0 + 16u]), __builtin_bit_cast(f8, ic1) - 12582912.0f, acc1); \
      acc2 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0 + 32u]), __builtin_bit_cast(f8, ic2) - 12582912.0f, acc2); \
      acc3 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0 + 48u]), __builtin_bit_cast(f8, ic3) - 12582912.0f, acc3); \
      ic0 = (v8i)(0x4B400000); ic1 = (v8i)(0x4B400000); ic2 = (v8i)(0x4B400000); ic3 = (v8i)(0x4B400000); \
    } \
    __asm__ volatile("" ::: "memory"); \
    { \
      const f8 sw1_ = *(const LDSP f8 *)(g128k_sw[sbf_] + 32u * wy + 16u + 8u * h); \
      acc4 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0]),       __builtin_bit_cast(f8, ic4) - 12582912.0f, acc4); \
      acc5 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0 + 16u]), __builtin_bit_cast(f8, ic5) - 12582912.0f, acc5); \
      acc6 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0 + 32u]), __builtin_bit_cast(f8, ic6) - 12582912.0f, acc6); \
      acc7 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0 + 48u]), __builtin_bit_cast(f8, ic7) - 12582912.0f, acc7); \
      ic4 = (v8i)(0x4B400000); ic5 = (v8i)(0x4B400000); ic6 = (v8i)(0x4B400000); ic7 = (v8i)(0x4B400000); \
    } \
    __asm__ volatile("" ::: "memory"); \
    { \
      const f8 mn0_ = *(const LDSP f8 *)(g128k_mn[sbf_] + 32u * wy + 8u * h); \
      acc0 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0]),       acc0); \
      acc1 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0 + 16u]), acc1); \
      acc2 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0 + 32u]), acc2); \
      acc3 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0 + 48u]), acc3); \
    } \
    __asm__ volatile("" ::: "memory"); \
    { \
      const f8 mn1_ = *(const LDSP f8 *)(g128k_mn[sbf_] + 32u * wy + 16u + 8u * h); \
      acc4 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0]),       acc4); \
      acc5 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0 + 16u]), acc5); \
      acc6 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0 + 32u]), acc6); \
      acc7 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0 + 48u]), acc7); \
    } \
  } while (0)

  Q3K64P_FETCH_W(0u, la0, ha0, la1, ha1);
  Q3K64P_FETCH_X(0u, 1);
  Q3K64P_STORE_X(0u, 0u, 1);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 kh_i = 0u; kh_i < nkh; kh_i++) {
    const u32 st0 = kh_i << 1;
    const u32 st1 = st0 + 1u;
    /* Half 0 (kl = 0, 1): prefetch X[st1] only; W already in la0/ha0/la1/ha1! */
    Q3K64P_FETCH_X(st1, 0);
    {
      const LDSP u8 *lx_ = g128k_x[bf];
      Q3K64P_WMMA_KL(lx_, 16u * h,       0u);
      Q3K64P_WMMA_KL(lx_, 32u + 16u * h, 1u);
    }
    Q3K64P_STORE_X(bf ^ 1u, st1, 0);
    lbarrier();
    bf ^= 1u;
    /* Half 1 (kl = 2, 3): prefetch next kh W + X[st1+1] (plus scales on sb boundary) */
    const int has_nxt = (kh_i + 1u < nkh);
    const int nxt_sb = ((kh_i & 1u) == 1u);
    if (has_nxt) {
      Q3K64P_FETCH_W(kh_i + 1u, ln0, hn0, ln1, hn1);
      Q3K64P_FETCH_X(st1 + 1u, nxt_sb);
    }
    {
      const LDSP u8 *lx_ = g128k_x[bf];
      Q3K64P_WMMA_KL(lx_, 16u * h,       2u);
      Q3K64P_WMMA_KL(lx_, 32u + 16u * h, 3u);
    }
    if (nxt_sb) {
      const u32 sbf_ = (kh_i >> 1) & 1u;
      Q3K64P_FLUSH(sbf_);
    }
    if (has_nxt) {
      Q3K64P_STORE_X(bf ^ 1u, st1 + 1u, nxt_sb);
      lbarrier();
      bf ^= 1u;
      la0 = ln0; ha0 = hn0; la1 = ln1; ha1 = hn1;
    }
  }
  lbarrier();

  if (y) {
    LDSP float *lt = (LDSP float *)g128k_x[0];
    const int fast_f4 = (rbase + 128u <= rows) && ((ys & 3u) == 0u) && (!res || ((rs & 3u) == 0u));
#define Q3SB128_COAL_PASS(p_, a_r0_, a_r1_) \
    do { \
      const u32 t_off0_ = (p_) * 16u; \
      if (t_off0_ < tn) { \
        LDSP float *p0_ = lt + (16u * wx + t_lo) * 132u + 32u * wy + 8u * h; \
        _Pragma("unroll") for (u32 v_ = 0u; v_ < 8u; v_++) { p0_[v_] = (a_r0_)[v_]; p0_[16u + v_] = (a_r1_)[v_]; } \
        lbarrier(); \
        _Pragma("unroll") \
        for (u32 u_ = 0u; u_ < 4u; u_++) { \
          const u32 loc_t_ = 4u * w + u_; \
          const u32 tk_ = (loc_t_ < 16u) ? (t_off0_ + loc_t_) : (64u + t_off0_ + (loc_t_ - 16u)); \
          if (tk_ < tn) { \
            const u32 r4_ = rbase + 4u * l; \
            f32x4 vv_ = *(const LDSP f32x4 *)(lt + loc_t_ * 132u + 4u * l); \
            if (fast_f4) { \
              if (bias) vv_ += *(const G f32x4 *)(bias + r4_); \
              if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_); \
              *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_; \
            } else { \
              const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res; \
              if (r4_ + 0u < rows) y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(vv_.x, r4_ + 0u, bias, rp_); \
              if (r4_ + 1u < rows) y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(vv_.y, r4_ + 1u, bias, rp_); \
              if (r4_ + 2u < rows) y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(vv_.z, r4_ + 2u, bias, rp_); \
              if (r4_ + 3u < rows) y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(vv_.w, r4_ + 3u, bias, rp_); \
            } \
          } \
        } \
        lbarrier(); \
      } \
    } while (0)
    Q3SB128_COAL_PASS(0u, acc0, acc4);
    Q3SB128_COAL_PASS(1u, acc1, acc5);
    Q3SB128_COAL_PASS(2u, acc2, acc6);
    Q3SB128_COAL_PASS(3u, acc3, acc7);
#undef Q3SB128_COAL_PASS
  }
#undef Q3K64P_FETCH_W
#undef Q3K64P_FETCH_X
#undef Q3K64P_STORE_X
#undef Q3K64P_WMMA_KL
#undef Q3K64P_FLUSH
}

/* Wave 75: Pure-INT32 Q8_SB256 T=33..48 SwiGLU Q3KW_G256 + 8-WG atomic Q8_SB256 tail (sp=0, priv=0) */
KERNEL IE_FWGS(256, 256) IE_WPE(10, 10) ie_gemm_q3kw_g256_t48_sb_swiglu(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                      u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                      const G float *lora_a, G float *lora_part,
                                                      const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off,
                                                      G u8 *oq_tmp, G u32 *sb_done) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 192ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < T ? tk + 16u : T - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk + 32u < T ? tk + 32u : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  u32x4 la0, ln0, rx0, rx1, rx2;
  q3_u32x2 ha0, hn0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q3SB48S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 384ul; \
    (d0_) = ((const G u32x4 *)(wcur_))[l]; \
    (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 48u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
  } while (0)
#define Q3SB48S_STORE(bf_) \
  do { \
    const u32 sw_off_ = (seg ^ (tk & 7u)) * 16u; \
    *(LDSP u32x4 *)(g48sb_x[bf_] + tk * G48_LS + sw_off_) = rx0; \
    *(LDSP u32x4 *)(g48sb_x[bf_] + (tk + 16u) * G48_LS + sw_off_) = rx1; \
    *(LDSP u32x4 *)(g48sb_x[bf_] + (tk + 32u) * G48_LS + sw_off_) = rx2; \
    if (t0 < 64u) { \
      g48sb_sw[bf_][t0] = __builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g48sb_mn[bf_][t0] = __builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 48u) { g48sb_sx[bf_][t0] = rsx; g48sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q3SB48S_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g48sb_x[bf_]; \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u, tu2 = tu0 + 32u, swr_ = tu0 & 7u; \
    const v8i zm = (v8i)(0x4B400000); \
    v8i c0 = zm, c1 = zm, c2 = zm; \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      v2i a0, a1; \
      q3_decode_kl(la0, ha0, kl, &a0, &a1); \
      const u32 loff = (((4u * kh + kl) * 2u + h) ^ swr_) * 16u; \
      const LDSP u8 *xp_sw_ = lx_ + tu0 * G48_LS + loff; \
      const u32x4 b0w = *(const LDSP u32x4 *)(xp_sw_); \
      const u32x4 b1w = *(const LDSP u32x4 *)(xp_sw_ + 4096u); \
      const u32x4 b2w = *(const LDSP u32x4 *)(xp_sw_ + 8192u); \
      c0 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)b0w.x, (int)b0w.y}), c0, 0); \
      c1 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)b1w.x, (int)b1w.y}), c1, 0); \
      c2 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)b2w.x, (int)b2w.y}), c2, 0); \
      c0 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)b0w.z, (int)b0w.w}), c0, 0); \
      c1 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)b1w.z, (int)b1w.w}), c1, 0); \
      c2 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)b2w.z, (int)b2w.w}), c2, 0); \
    } \
    const q4sb_h8 swh_ = *(const LDSP q4sb_h8 *)(g48sb_sw[bf_] + 16u * rg + 8u * h); \
    const f8 sw = {(float)swh_[0], (float)swh_[1], (float)swh_[2], (float)swh_[3], (float)swh_[4], (float)swh_[5], (float)swh_[6], (float)swh_[7]}; \
    acc0 = __builtin_elementwise_fma(sw * (f8)(g48sb_sx[bf_][tu0]), __builtin_bit_cast(f8, c0) - 12582912.0f, acc0); \
    acc1 = __builtin_elementwise_fma(sw * (f8)(g48sb_sx[bf_][tu1]), __builtin_bit_cast(f8, c1) - 12582912.0f, acc1); \
    acc2 = __builtin_elementwise_fma(sw * (f8)(g48sb_sx[bf_][tu2]), __builtin_bit_cast(f8, c2) - 12582912.0f, acc2); \
    if (kh == 0u) { \
      const q4sb_h8 mnh_ = *(const LDSP q4sb_h8 *)(g48sb_mn[bf_] + 16u * rg + 8u * h); \
      const f8 mn = {(float)mnh_[0], (float)mnh_[1], (float)mnh_[2], (float)mnh_[3], (float)mnh_[4], (float)mnh_[5], (float)mnh_[6], (float)mnh_[7]}; \
      acc0 = __builtin_elementwise_fma(mn, (f8)(g48sb_sa[bf_][tu0]), acc0); \
      acc1 = __builtin_elementwise_fma(mn, (f8)(g48sb_sa[bf_][tu1]), acc1); \
      acc2 = __builtin_elementwise_fma(mn, (f8)(g48sb_sa[bf_][tu2]), acc2); \
    } \
  } while (0)

  Q3SB48S_FETCH(0u, la0, ha0);
  Q3SB48S_STORE(0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q3SB48S_FETCH(sb + 1u, ln0, hn0);
    Q3SB48S_COMPUTE(bf);
    Q3SB48S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    la0 = ln0; ha0 = hn0;
  }
  Q3SB48S_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g48sb_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; red[(8u + rg) * 32u + l] = acc2; }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g48sb_x[1];
  if (kh == 0u) {
    acc0 += red[rg * 32u + l]; acc1 += red[(4u + rg) * 32u + l]; acc2 += red[(8u + rg) * 32u + l];
    const u32 is_up = rg >> 1, r_loc = 16u * (rg & 1u) + 8u * h, t_0 = l & 15u, t_1 = t_0 + 16u, t_2 = t_0 + 32u;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      sg_buf[(is_up * 48u + t_0) * 32u + r_loc + v] = acc0[v];
      sg_buf[(is_up * 48u + t_1) * 32u + r_loc + v] = acc1[v];
      sg_buf[(is_up * 48u + t_2) * 32u + r_loc + v] = acc2[v];
    }
  }
  lbarrier();
  const u32 nb_out = (ffn_full ? ffn_full : ffn) >> 5;
  const u32 wg_out = (ch_off >> 5) + wgid();
  const u32 r0_out = ch_off + r0;
  const float law = lora_a ? lora_a[r0_out + l] : 0.0f;
  const float isv = out_inv_s ? out_inv_s[r0_out + l] : 1.0f;
  const int fuse_sb = (oq != (G u8 *)0 && oq_tmp != (G u8 *)0 && sb_done != (G u32 *)0 && (ch_off & 255u) == 0u);
  G u8 *q32_dst = fuse_sb ? oq_tmp : oq;
#pragma unroll
  for (u32 u = 0u; u < 6u; u++) {
    const u32 t = 6u * w + u;
    if (t < T) {
      const float gv = sg_buf[t * 32u + l];
      const float uv = sg_buf[(48u + t) * 32u + l];
      const float sv = (gv / (1.0f + __builtin_expf(-gv))) * uv;
      if (y) y[(unsigned long)t * ys + r0_out + l] = sv;
      if (lora_a) {
        const float dot = wave_tree_f(sv * law);
        if (l == 0u) lora_part[(unsigned long)t * nb_out + wg_out] = dot;
      }
      float svq = out_inv_s ? (sv * isv) : sv;
      if (out_rht32) svq = rht32_apply(svq, l);
      quant_wave(svq, wg_out, q32_dst + (unsigned long)t * oqs, nb_out);
    }
  }
  Q4SB_SWIGLU_FUSE_TAIL(g48sb_x[0]);
#undef Q3SB48S_FETCH
#undef Q3SB48S_STORE
#undef Q3SB48S_COMPUTE
}

/* Wave 76B: 256-thread 4x2 Wave Grid (FULL 2x4 tile reuse + single-b streaming -> <=216 VGPRs),
 * FETCH_X-before-FETCH_W + SWZ_T=8 MALL panel swizzle for Q3KW_G256 SwiGLU Prefill! */
KERNEL IE_FWGS(256, 256) IE_WPE(7, 8) ie_gemm_q3kw_g256_t128_sb_swiglu(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                      u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                      const G float *lora_a, G float *lora_part,
                                                      const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off,
                                                      G u8 *oq_tmp, G u32 *sb_done) {
  const u32 n_rb = __builtin_amdgcn_readfirstlane((ffn + 63u) >> 6);
  const u32 n_tt = __builtin_amdgcn_readfirstlane((T + 127u) >> 7);
  const u32 swz_t = __builtin_amdgcn_readfirstlane((n_tt > 8u) ? 8u : n_tt);
  u32 rb, tt;
  if ((n_rb & 3u) == 0u && n_tt > 1u) {
    const u32 tp_wgs = __builtin_amdgcn_readfirstlane(n_rb * swz_t);
    const u32 tp = __builtin_amdgcn_readfirstlane((swz_t < n_tt) ? (wgid() / tp_wgs) : 0u);
    const u32 loc_wg = __builtin_amdgcn_readfirstlane(wgid() - tp * tp_wgs);
    const u32 tt_base = __builtin_amdgcn_readfirstlane(tp * swz_t);
    const u32 cur_st = __builtin_amdgcn_readfirstlane((n_tt - tt_base < swz_t) ? (n_tt - tt_base) : swz_t);
    const u32 grp = __builtin_amdgcn_readfirstlane(4u * cur_st);
    const u32 sb4 = __builtin_amdgcn_readfirstlane(loc_wg / grp);
    const u32 rem = __builtin_amdgcn_readfirstlane(loc_wg - sb4 * grp);
    tt = __builtin_amdgcn_readfirstlane(tt_base + (rem % cur_st));
    rb = __builtin_amdgcn_readfirstlane(sb4 * 4u + (rem / cur_st));
  } else {
    tt = __builtin_amdgcn_readfirstlane(wgid() % n_tt);
    rb = __builtin_amdgcn_readfirstlane(wgid() / n_tt);
  }
  const u32 tbase = __builtin_amdgcn_readfirstlane(tt * 128u);
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 128u) ? (T - tbase) : 128u;
  xq += (unsigned long)tbase * xs;
  if (y) y += (unsigned long)tbase * ys;
  if (oq) oq += (unsigned long)tbase * oqs;
  const u32 nb_out = (ffn_full ? ffn_full : ffn) >> 5;
  if (lora_part) lora_part += (unsigned long)tbase * nb_out;

  const u32 nsb = __builtin_amdgcn_readfirstlane(nb >> 3);
  const u32 nkh = __builtin_amdgcn_readfirstlane(nsb << 1);
  const u32 r0 = __builtin_amdgcn_readfirstlane(rb * 64u);
  const u32 t0 = tid(), w = __builtin_amdgcn_readfirstlane(t0 >> 5), l = lane(), h = l >> 4, t_lo = l & 15u;
  const u32 is_up = __builtin_amdgcn_readfirstlane(w >> 2);
  const u32 rw = __builtin_amdgcn_readfirstlane((w >> 1) & 1u);
  const u32 wx = __builtin_amdgcn_readfirstlane(w & 1u);
  const u32 tx0 = 64u * wx + t_lo;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);
  v8i ic0 = (v8i)(0x4B400000), ic1 = (v8i)(0x4B400000), ic2 = (v8i)(0x4B400000), ic3 = (v8i)(0x4B400000);
  v8i ic4 = (v8i)(0x4B400000), ic5 = (v8i)(0x4B400000), ic6 = (v8i)(0x4B400000), ic7 = (v8i)(0x4B400000);

  const u32 rg0 = __builtin_amdgcn_readfirstlane((is_up ? ((ffn + r0) >> 4) : (r0 >> 4)) + 2u * rw);
  const G u32 *wp0 = pw + (unsigned long)rg0 * nsb * 384ul;
  const unsigned long wp_d1 = (unsigned long)nsb * 384ul;

  const u32 tk = t0 >> 2, seg = t0 & 3u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 64u < tn ? tk + 64u : tn - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 4u) ? ((r0 >> 4) + srg_loc) : ((srg_loc < 8u) ? (((ffn + r0) >> 4) + (srg_loc - 4u)) : (r0 >> 4));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 la0, la1, ln0, ln1, rx0, rx1;
  q3_u32x2 ha0, ha1, hn0, hn1;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q3SW128_FETCH_W(kh_idx_, d0_, h0_, d1_, h1_) \
  do { \
    const G u32 *w0_ = wp0 + (unsigned long)(kh_idx_) * 192ul; \
    const G u32 *w1_ = w0_ + wp_d1; \
    (d0_) = ((const G u32x4 *)(w0_))[l]; \
    (h0_) = ((const G q3_u32x2 *)(w0_ + 128u))[l]; \
    (d1_) = ((const G u32x4 *)(w1_))[l]; \
    (h1_) = ((const G q3_u32x2 *)(w1_ + 128u))[l]; \
  } while (0)
#define Q3SW128_FETCH_X(st_, do_sc_) \
  do { \
    const unsigned long xo_ = (unsigned long)(st_) * 64ul; \
    rx0 = *(const G u32x4 *)(xp0 + xo_); \
    rx1 = *(const G u32x4 *)(xp1 + xo_); \
    if ((do_sc_) && t0 < 128u) { \
      const u32 sb_ = (st_) >> 2; \
      rs1 = sp[(unsigned long)sb_ * 16ul]; \
      rsx = sxp[sb_]; \
      rsa = sap[sb_]; \
    } \
  } while (0)
#define Q3SW128_STORE_X(bf_, st_, do_sc_) \
  do { \
    *(LDSP u32x4 *)(g128k_x[bf_] + tk * K64_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g128k_x[bf_] + (tk + 64u) * K64_LS + seg * 16u) = rx1; \
    if ((do_sc_) && t0 < 128u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      g128k_sw[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g128k_mn[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
      g128k_sx[sbf_][t0] = rsx; \
      g128k_sa[sbf_][t0] = rsa; \
    } \
  } while (0)
#define Q3SW128_WMMA_KL(lx_, o_off_, kl_) \
  do { \
    v2i a00_, a01_, a10_, a11_; \
    q3_decode_kl(la0, ha0, (kl_), &a00_, &a01_); \
    q3_decode_kl(la1, ha1, (kl_), &a10_, &a11_); \
    { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0) * K64_LS + (o_off_)); \
      ic0 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic0, 0); \
      ic4 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic4, 0); \
      ic0 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic0, 0); \
      ic4 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic4, 0); } \
    { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 16u) * K64_LS + (o_off_)); \
      ic1 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic1, 0); \
      ic5 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic5, 0); \
      ic1 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic1, 0); \
      ic5 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic5, 0); } \
    { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 32u) * K64_LS + (o_off_)); \
      ic2 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic2, 0); \
      ic6 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic6, 0); \
      ic2 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic2, 0); \
      ic6 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic6, 0); } \
    { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 48u) * K64_LS + (o_off_)); \
      ic3 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic3, 0); \
      ic7 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic7, 0); \
      ic3 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic3, 0); \
      ic7 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic7, 0); } \
  } while (0)
#define Q3SW128_FLUSH(sbf_) \
  do { \
    const u32 swb_ = 64u * is_up + 32u * rw; \
    { \
      const f8 sw0_ = *(const LDSP f8 *)(g128k_sw[sbf_] + swb_ + 8u * h); \
      acc0 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0]),       __builtin_bit_cast(f8, ic0) - 12582912.0f, acc0); \
      acc1 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0 + 16u]), __builtin_bit_cast(f8, ic1) - 12582912.0f, acc1); \
      acc2 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0 + 32u]), __builtin_bit_cast(f8, ic2) - 12582912.0f, acc2); \
      acc3 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0 + 48u]), __builtin_bit_cast(f8, ic3) - 12582912.0f, acc3); \
      ic0 = (v8i)(0x4B400000); ic1 = (v8i)(0x4B400000); ic2 = (v8i)(0x4B400000); ic3 = (v8i)(0x4B400000); \
    } \
    { \
      const f8 sw1_ = *(const LDSP f8 *)(g128k_sw[sbf_] + swb_ + 16u + 8u * h); \
      acc4 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0]),       __builtin_bit_cast(f8, ic4) - 12582912.0f, acc4); \
      acc5 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0 + 16u]), __builtin_bit_cast(f8, ic5) - 12582912.0f, acc5); \
      acc6 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0 + 32u]), __builtin_bit_cast(f8, ic6) - 12582912.0f, acc6); \
      acc7 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0 + 48u]), __builtin_bit_cast(f8, ic7) - 12582912.0f, acc7); \
      ic4 = (v8i)(0x4B400000); ic5 = (v8i)(0x4B400000); ic6 = (v8i)(0x4B400000); ic7 = (v8i)(0x4B400000); \
    } \
    { \
      const f8 mn0_ = *(const LDSP f8 *)(g128k_mn[sbf_] + swb_ + 8u * h); \
      acc0 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0]),       acc0); \
      acc1 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0 + 16u]), acc1); \
      acc2 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0 + 32u]), acc2); \
      acc3 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0 + 48u]), acc3); \
    } \
    { \
      const f8 mn1_ = *(const LDSP f8 *)(g128k_mn[sbf_] + swb_ + 16u + 8u * h); \
      acc4 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0]),       acc4); \
      acc5 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0 + 16u]), acc5); \
      acc6 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0 + 32u]), acc6); \
      acc7 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0 + 48u]), acc7); \
    } \
  } while (0)

  Q3SW128_FETCH_X(0u, 1);
  Q3SW128_FETCH_W(0u, la0, ha0, la1, ha1);
  Q3SW128_STORE_X(0u, 0u, 1);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 kh_i = 0u; kh_i < nkh; kh_i++) {
    const u32 st0 = kh_i << 1;
    const u32 st1 = st0 + 1u;
    Q3SW128_FETCH_X(st1, 0);
    {
      const LDSP u8 *lx_ = g128k_x[bf];
      Q3SW128_WMMA_KL(lx_, 16u * h,       0u);
      Q3SW128_WMMA_KL(lx_, 32u + 16u * h, 1u);
    }
    Q3SW128_STORE_X(bf ^ 1u, st1, 0);
    lbarrier();
    bf ^= 1u;
    const int has_nxt = (kh_i + 1u < nkh);
    const int nxt_sb = ((kh_i & 1u) == 1u);
    if (has_nxt) {
      Q3SW128_FETCH_X(st1 + 1u, nxt_sb);
      Q3SW128_FETCH_W(kh_i + 1u, ln0, hn0, ln1, hn1);
    }
    {
      const LDSP u8 *lx_ = g128k_x[bf];
      Q3SW128_WMMA_KL(lx_, 16u * h,       2u);
      Q3SW128_WMMA_KL(lx_, 32u + 16u * h, 3u);
    }
    if (nxt_sb) {
      const u32 sbf_ = (kh_i >> 1) & 1u;
      Q3SW128_FLUSH(sbf_);
    }
    if (has_nxt) {
      Q3SW128_STORE_X(bf ^ 1u, st1 + 1u, nxt_sb);
      lbarrier();
      bf ^= 1u;
      la0 = ln0; ha0 = hn0; la1 = ln1; ha1 = hn1;
    }
  }
  lbarrier();
#undef Q3SW128_FETCH_W
#undef Q3SW128_FETCH_X
#undef Q3SW128_STORE_X
#undef Q3SW128_WMMA_KL
#undef Q3SW128_FLUSH

  LDSP float *sg_out = (LDSP float *)g128k_x[0];
  const u32 r_loc = 32u * rw + 8u * h;
  const u32 wg_out0 = (ch_off >> 5) + rb * 2u;
  const u32 r0_out = ch_off + r0;
  const float law0 = lora_a ? lora_a[r0_out + l] : 0.0f;
  const float law1 = lora_a ? lora_a[r0_out + 32u + l] : 0.0f;
  const float isv0 = out_inv_s ? out_inv_s[r0_out + l] : 1.0f;
  const float isv1 = out_inv_s ? out_inv_s[r0_out + 32u + l] : 1.0f;

  const int fuse_sb = (oq != (G u8 *)0 && oq_tmp != (G u8 *)0 && sb_done != (G u32 *)0 && (ch_off & 255u) == 0u);
  G u8 *q32_dst = fuse_sb ? (oq_tmp + (unsigned long)tbase * oqs) : oq;
  for (u32 p = 0u; p < 4u; p++) {
    const u32 t_off0 = p * 16u;
    if (t_off0 >= tn) break;
    const f8 ga_ = (p == 0u) ? acc0 : ((p == 1u) ? acc1 : ((p == 2u) ? acc2 : acc3));
    const f8 gb_ = (p == 0u) ? acc4 : ((p == 1u) ? acc5 : ((p == 2u) ? acc6 : acc7));
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      sg_out[(is_up * 32u + 16u * wx + t_lo) * 64u + r_loc + v] = ga_[v];
      sg_out[(is_up * 32u + 16u * wx + t_lo) * 64u + r_loc + 16u + v] = gb_[v];
    }
    lbarrier();
#pragma unroll
    for (u32 u = 0u; u < 4u; u++) {
      const u32 tj = 4u * w + u;
      const u32 t = (tj < 16u) ? (t_off0 + tj) : (64u + t_off0 + (tj - 16u));
      if (t >= tn) continue;
      const float g0 = sg_out[tj * 64u + l];
      const float u0 = sg_out[(32u + tj) * 64u + l];
      const float g1 = sg_out[tj * 64u + 32u + l];
      const float u1 = sg_out[(32u + tj) * 64u + 32u + l];
      const float sv0 = (g0 / (1.0f + __builtin_expf(-g0))) * u0;
      const float sv1 = (g1 / (1.0f + __builtin_expf(-g1))) * u1;
      if (y) {
        y[(unsigned long)t * ys + r0_out + l] = sv0;
        y[(unsigned long)t * ys + r0_out + 32u + l] = sv1;
      }
      if (lora_a) {
        const float dot0 = wave_tree_f(sv0 * law0);
        const float dot1 = wave_tree_f(sv1 * law1);
        if (l == 0u) {
          lora_part[(unsigned long)t * nb_out + wg_out0] = dot0;
          lora_part[(unsigned long)t * nb_out + wg_out0 + 1u] = dot1;
        }
      }
      float q0 = out_inv_s ? (sv0 * isv0) : sv0;
      float q1 = out_inv_s ? (sv1 * isv1) : sv1;
      if (out_rht32) { q0 = rht32_apply(q0, l); q1 = rht32_apply(q1, l); }
      quant_wave(q0, wg_out0, q32_dst + (unsigned long)t * oqs, nb_out);
      quant_wave(q1, wg_out0 + 1u, q32_dst + (unsigned long)t * oqs, nb_out);
    }
    lbarrier();
  }
  if (fuse_sb) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    barrier();
    const u32 sb = (ch_off >> 8) + (rb >> 2);
    const u32 nsb_out = nb_out >> 3;
    const u32 c_idx = tt * nsb_out + sb;
    LDSP u32 *last_f = (LDSP u32 *)g128k_x[0];
    if (t0 == 0u) {
      const u32 prev = __scoped_atomic_fetch_add(sb_done + c_idx, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      last_f[0] = (prev == 3u) ? 1u : 0u;
    }
    lbarrier();
    if (last_f[0]) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      if (t0 == 0u) __scoped_atomic_store_n(sb_done + c_idx, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
      const u32 blk = 8u * sb + (l >> 2), e0 = 8u * (l & 3u);
      typedef u32 rq2_u32x2 __attribute__((ext_vector_type(2)));
      for (u32 t = w; t < tn; t += 8u) {
        const G u8 *qin = q32_dst + (unsigned long)t * oqs;
        G u8 *qout = oq + (unsigned long)t * oqs;
        const float d = ((const G float *)(qin + 32u * nb_out))[blk];
        const rq2_u32x2 w2 = *(const G rq2_u32x2 *)(qin + blk * 32u + e0);
        const u32 w0 = w2.x, w1 = w2.y;
        float v[8], m = 0.0f;
        v[0] = (float)(i8)(w0) * d;       v[1] = (float)(i8)(w0 >> 8) * d;
        v[2] = (float)(i8)(w0 >> 16) * d; v[3] = (float)(i8)(w0 >> 24) * d;
        v[4] = (float)(i8)(w1) * d;       v[5] = (float)(i8)(w1 >> 8) * d;
        v[6] = (float)(i8)(w1 >> 16) * d; v[7] = (float)(i8)(w1 >> 24) * d;
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) m = __builtin_fmaxf(m, __builtin_fabsf(v[e]));
        m = wave_max_pos(m);
        const float D = m * (1.0f / 127.0f);
        const float invD = (m != 0.0f) ? (127.0f / m) : 0.0f;
        int qv[8];
        float sum = 0.0f;
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) { qv[e] = (int)__builtin_roundf(v[e] * invD); sum += (float)qv[e]; }
        const u32 o0 = ((u32)(u8)(i8)qv[0]) | (((u32)(u8)(i8)qv[1]) << 8) | (((u32)(u8)(i8)qv[2]) << 16) | (((u32)(u8)(i8)qv[3]) << 24);
        const u32 o1 = ((u32)(u8)(i8)qv[4]) | (((u32)(u8)(i8)qv[5]) << 8) | (((u32)(u8)(i8)qv[6]) << 16) | (((u32)(u8)(i8)qv[7]) << 24);
        *(G rq2_u32x2 *)(qout + blk * 32u + e0) = (rq2_u32x2){o0, o1};
        sum = wave_tree_f(sum);
        if (l == 0u) {
          ((G float *)(qout + 32u * nb_out))[sb] = D;
          ((G float *)(qout + 36u * nb_out))[sb] = D * sum;
        }
      }
    }
  }
}
