/* ======================================================================================================
 * Wave 29: Q4KW_PAIR7 (116 B/256 = 3.625 bpw, -19.44% DRAM vs Q4KW, -12.12% vs Q4KW_G256!!).
 *
 * ZERO RHT! ZERO offline .h11b file! Instant ~200 ms GPU load-time repack directly from UD-Q4_K_XL!
 *   - 2D 0.125-step symmetric Lloyd-Max pair codebook on UD-Q4_K_XL's exact 16-level QAT grid:
 *     128 pairs (7 bits/pair = 112 B/256), universal rel-MSE = 0.504% (2.2x LOWER than H11 RHT-256!).
 *   - 4 B/256 Group-256 f16x2 scales: {0.125f * eff_s, -eff_m} (0.125f folded into scale at load time!).
 *   - 256 B LDS pair LUT (p7_lut[128]), 3x dwordx2 + 1x dword coalesced loads, 0 spills, 3 WGs/CU!
 * ====================================================================================================== */

static const u8 IE_P7_ENC[256] = {
    1u,   1u,   1u,   2u,   2u,   3u,   3u,   4u,   5u,   5u,   6u,   6u,   7u,   7u,   7u,   7u,
    0u,   1u,   1u,   1u,   2u,   3u,   3u,   4u,   5u,   5u,   6u,   6u,   7u,   7u,   7u,   7u,
    0u,   0u,   1u,   1u,   8u,   8u,   9u,   9u,  10u,  10u,  11u,  11u,  12u,  12u,   7u,  13u,
    0u,   0u,  14u,  15u,  15u,  16u,  17u,  18u,  19u,  20u,  11u,  11u,  12u,  12u,  13u,  13u,
    0u,   0u,  14u,  14u,  22u,  23u,  24u,  25u,  26u,  27u,  28u,  28u,  21u,  21u,  13u,  13u,
   29u,  29u,  30u,  31u,  32u,  33u,  34u,  35u,  36u,  37u,  38u,  39u,  40u,  41u,  13u,  13u,
   29u,  29u,  30u,  42u,  43u,  44u,  45u,  46u,  47u,  48u,  49u,  50u,  40u,  41u,  51u,  51u,
   52u,  52u,  53u,  53u,  54u,  55u,  56u,  57u,  58u,  59u,  60u,  61u,  62u,  63u,  51u,  51u,
   64u,  64u,  65u,  66u,  67u,  68u,  69u,  70u,  71u,  72u,  73u,  74u,  75u,  63u,  76u,  76u,
   64u,  64u,  65u,  77u,  78u,  79u,  80u,  81u,  82u,  83u,  84u,  85u,  86u,  86u,  87u,  87u,
   88u,  88u,  89u,  89u,  90u,  91u,  92u,  93u,  94u,  95u,  96u,  97u,  98u,  99u,  87u,  87u,
   88u,  88u,  89u,  89u,  90u, 100u, 101u, 102u, 103u, 104u, 105u, 106u, 107u,  99u, 108u, 108u,
  109u, 109u, 110u, 110u, 111u, 112u, 112u, 113u, 114u, 115u, 116u, 117u, 107u, 118u, 118u, 108u,
  109u, 109u, 110u, 110u, 111u, 119u, 119u, 120u, 120u, 121u, 121u, 117u, 117u, 118u, 118u, 118u,
  109u, 109u, 122u, 122u, 123u, 123u, 124u, 124u, 125u, 126u, 126u, 127u, 127u, 127u, 118u, 118u,
  109u, 122u, 122u, 122u, 123u, 123u, 124u, 124u, 125u, 126u, 126u, 127u, 127u, 127u, 127u, 118u,
};

static const u16 IE_P7_DEC[128] = {
  0x1A05u, 0x0C14u, 0x041Eu, 0x052Cu, 0x0538u, 0x0544u, 0x0453u, 0x0668u, 0x1025u, 0x1034u, 0x1044u, 0x1553u, 0x1563u, 0x2274u, 0x1F14u, 0x181Du,
  0x1828u, 0x1830u, 0x1838u, 0x1840u, 0x1848u, 0x2063u, 0x2020u, 0x2028u, 0x2030u, 0x2038u, 0x2040u, 0x2048u, 0x2053u, 0x2C05u, 0x2C10u, 0x2818u,
  0x2820u, 0x2828u, 0x2830u, 0x2838u, 0x2840u, 0x2848u, 0x2850u, 0x2858u, 0x2D60u, 0x2D68u, 0x3018u, 0x3020u, 0x3028u, 0x3030u, 0x3038u, 0x3040u,
  0x3048u, 0x3050u, 0x3058u, 0x3473u, 0x3805u, 0x3815u, 0x3820u, 0x3828u, 0x3830u, 0x3838u, 0x3840u, 0x3848u, 0x3850u, 0x3858u, 0x3860u, 0x3C68u,
  0x4405u, 0x4410u, 0x4018u, 0x4020u, 0x4028u, 0x4030u, 0x4038u, 0x4040u, 0x4048u, 0x4050u, 0x4058u, 0x4060u, 0x4073u, 0x4818u, 0x4820u, 0x4828u,
  0x4830u, 0x4838u, 0x4840u, 0x4848u, 0x4850u, 0x4858u, 0x4863u, 0x4C73u, 0x5304u, 0x5315u, 0x5320u, 0x5028u, 0x5030u, 0x5038u, 0x5040u, 0x5048u,
  0x5050u, 0x5058u, 0x5060u, 0x5368u, 0x5828u, 0x5830u, 0x5838u, 0x5840u, 0x5848u, 0x5850u, 0x5858u, 0x5B60u, 0x5A74u, 0x6504u, 0x6315u, 0x6320u,
  0x602Du, 0x6038u, 0x6040u, 0x6048u, 0x6050u, 0x6459u, 0x646Cu, 0x682Du, 0x683Cu, 0x684Cu, 0x7414u, 0x7425u, 0x7334u, 0x7340u, 0x734Cu, 0x735Eu,
};

static LDS u16 p7_lut[128u] __attribute__((aligned(16)));

static inline __attribute__((always_inline)) u32 p7_lut_pair2(u32 c0, u32 c1) {
  return (u32)p7_lut[c0] | ((u32)p7_lut[c1] << 16);
}

static inline __attribute__((always_inline)) void p7_decode_kl(
    h3_u32x2 q0, h3_u32x2 q1, h3_u32x2 q2, u32 q3, u32 kl, u32 l, v2i *a0_out, v2i *a1_out) {
  (void)l;
  u32 lo, hi;
  if (kl == 0u) {
    lo = q0.x;
    hi = q0.y & 0xFFFFFFu;
  } else if (kl == 1u) {
    lo = (q0.y >> 24) | (q1.x << 8);
    hi = (q1.x >> 24) | ((q1.y & 0xFFFFu) << 8);
  } else if (kl == 2u) {
    lo = (q1.y >> 16) | (q2.x << 16);
    hi = (q2.x >> 16) | ((q2.y & 0xFFu) << 16);
  } else {
    lo = (q2.y >> 8) | (q3 << 24);
    hi = q3 >> 8;
  }
  const u32 c0 = lo & 0x7Fu;
  const u32 c1 = (lo >> 7) & 0x7Fu;
  const u32 c2 = (lo >> 14) & 0x7Fu;
  const u32 c3 = (lo >> 21) & 0x7Fu;
  const u32 c4 = ((lo >> 28) & 0xFu) | ((hi & 0x7u) << 4);
  const u32 c5 = (hi >> 3) & 0x7Fu;
  const u32 c6 = (hi >> 10) & 0x7Fu;
  const u32 c7 = (hi >> 17) & 0x7Fu;
  *a0_out = (v2i){(int)p7_lut_pair2(c0, c1), (int)p7_lut_pair2(c2, c3)};
  *a1_out = (v2i){(int)p7_lut_pair2(c4, c5), (int)p7_lut_pair2(c6, c7)};
}

/* 1. Instant GPU repack: Q4_K (qw, qs) -> Q4KW_PAIR7 (112 B/256 payload + 4 B/256 G256 f16x2 scale = 116 B/256!).
 * Grid: ((rows/16) * nsb + 3) / 4, block 256. 0 LDS, 0 barriers! */
KERNEL ie_q4k_to_q4kw_p7(const G u32 *qw, const G u16 *qs, G u32 *dst_w, G u32 *dst_s4,
                         G u32 *non_g256, u32 rows, u32 nb) {
  const u32 nsb = nb >> 3, nrg = rows >> 4;
  const u32 w = tid() >> 5, l = lane();
  const u32 tile_id = wgid() * 4u + (w >> 1);
  if (tile_id >= nrg * nsb) return;
  const u32 kh = w & 1u, h = l >> 4, r16 = l & 15u;
  const u32 rg16 = tile_id / nsb, sb = tile_id - rg16 * nsb;
  const u32 r = rg16 * 16u + r16;
  const G u8 *wp = (const G u8 *)qw + ((unsigned long)r * nb + 8u * sb + 4u * kh) * 16ul;
  u32 lo[4], hi_w[4];
#pragma unroll
  for (u32 kl = 0u; kl < 4u; kl++) {
    const u32x4 raw = *(const G u32x4 *)(wp + kl * 16u);
    const u32x4 nb4 = h ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
    const u32 c0 = (u32)IE_P7_ENC[(nb4.x & 15u) | (((nb4.x >> 8) & 15u) << 4)];
    const u32 c1 = (u32)IE_P7_ENC[((nb4.x >> 16) & 15u) | (((nb4.x >> 24) & 15u) << 4)];
    const u32 c2 = (u32)IE_P7_ENC[(nb4.y & 15u) | (((nb4.y >> 8) & 15u) << 4)];
    const u32 c3 = (u32)IE_P7_ENC[((nb4.y >> 16) & 15u) | (((nb4.y >> 24) & 15u) << 4)];
    const u32 c4 = (u32)IE_P7_ENC[(nb4.z & 15u) | (((nb4.z >> 8) & 15u) << 4)];
    const u32 c5 = (u32)IE_P7_ENC[((nb4.z >> 16) & 15u) | (((nb4.z >> 24) & 15u) << 4)];
    const u32 c6 = (u32)IE_P7_ENC[(nb4.w & 15u) | (((nb4.w >> 8) & 15u) << 4)];
    const u32 c7 = (u32)IE_P7_ENC[((nb4.w >> 16) & 15u) | (((nb4.w >> 24) & 15u) << 4)];
    lo[kl]   = c0 | (c1 << 7) | (c2 << 14) | (c3 << 21) | ((c4 & 0xFu) << 28);
    hi_w[kl] = (c4 >> 4) | (c5 << 3) | (c6 << 10) | (c7 << 17);
  }
  const u32 pk0 = lo[0];
  const u32 pk1 = (hi_w[0] & 0xFFFFFFu) | (lo[1] << 24);
  const u32 pk2 = (lo[1] >> 8) | ((hi_w[1] & 0xFFu) << 24);
  const u32 pk3 = (hi_w[1] >> 8) | (lo[2] << 16);
  const u32 pk4 = (lo[2] >> 16) | ((hi_w[2] & 0xFFFFu) << 16);
  const u32 pk5 = (hi_w[2] >> 16) | (lo[3] << 8);
  const u32 pk6 = (lo[3] >> 24) | (hi_w[3] << 8);
  G u32 *dst = dst_w + ((unsigned long)tile_id * 2ul + kh) * 224ul;
  ((G h3_u32x2 *)(dst +   0u))[l] = (h3_u32x2){pk0, pk1};
  ((G h3_u32x2 *)(dst +  64u))[l] = (h3_u32x2){pk2, pk3};
  ((G h3_u32x2 *)(dst + 128u))[l] = (h3_u32x2){pk4, pk5};
  dst[192u + l] = pk6;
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
    const f16 s_out = (f16)((float)d_h * (float)sc0 * 0.125f);
    const f16 m_out = (f16)(-(float)dm_h * (float)mn0);
    dst_s4[(unsigned long)tile_id * 16ul + r16] =
        (u32)__builtin_bit_cast(u16, s_out) | ((u32)__builtin_bit_cast(u16, m_out) << 16);
  }
}

/* 2. Wave 29 T=1..16 Q4KW_PAIR7 GEMM + LoRA + Fused Argmax (116 B/256, 3 WGs/CU!). */
KERNEL IE_WPE(12, 16) ie_gemm_q4kw_p7_t16(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                          const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                          const G float *lora_h, const G float *lora_b, u32 lhs,
                                          G float *am_val, G u32 *am_idx) {
  const u32 nsb = nb >> 3, nrg = rows >> 4;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  if (t0 < 128u) p7_lut[t0] = IE_P7_DEC[t0];
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 224ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  h3_u32x2 qa0, qa1, qa2, qn0, qn1, qn2;
  u32 qa3, qn3;
  u32x4 rx;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define P7G16_FETCH(sb_, d0_, d1_, d2_, d3_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 448ul; \
    (d0_) = ((const G h3_u32x2 *)(wcur_ +   0u))[l]; \
    (d1_) = ((const G h3_u32x2 *)(wcur_ +  64u))[l]; \
    (d2_) = ((const G h3_u32x2 *)(wcur_ + 128u))[l]; \
    (d3_) = wcur_[192u + l]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) { rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; } \
  } while (0)
#define P7G16_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      g16g_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 128u) { g16w_sx[bf_][t0] = rsx; g16w_sa[bf_][t0] = (float)rsa * rsx; } \
  } while (0)

  P7G16_FETCH(0u, qa0, qa1, qa2, qa3);
  P7G16_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) P7G16_FETCH(sb + 1u, qn0, qn1, qn2, qn3);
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
      p7_decode_kl(qa0, qa1, qa2, qa3, kl, l, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    const f8 sw = *(const LDSP f8 *)(g16g_sw[bf] + 16u * rg + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g_mn[bf] + 16u * rg + 8u * h);
    acc += sw * s_acc + mn * xa_sum;
    if (more) P7G16_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    qa0 = qn0; qa1 = qn1; qa2 = qn2; qa3 = qn3;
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
#undef P7G16_FETCH
#undef P7G16_STORE
}

/* 3. Wave 29 T=1..16 Fused SwiGLU Q4KW_PAIR7 (116 B/256, 3 WGs/CU!). */
KERNEL IE_WPE(12, 16) ie_gemm_q4kw_p7_t16_swiglu(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                 u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                 const G float *lora_a, G float *lora_part,
                                                 const G float *out_inv_s, u32 out_rht32) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  if (t0 < 128u) p7_lut[t0] = IE_P7_DEC[t0];
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 224ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  h3_u32x2 qa0, qa1, qa2, qn0, qn1, qn2;
  u32 qa3, qn3;
  u32x4 rx;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define P7G16S_FETCH(sb_, d0_, d1_, d2_, d3_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 448ul; \
    (d0_) = ((const G h3_u32x2 *)(wcur_ +   0u))[l]; \
    (d1_) = ((const G h3_u32x2 *)(wcur_ +  64u))[l]; \
    (d2_) = ((const G h3_u32x2 *)(wcur_ + 128u))[l]; \
    (d3_) = wcur_[192u + l]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) { rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; } \
  } while (0)
#define P7G16S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      g16g_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 128u) { g16w_sx[bf_][t0] = rsx; g16w_sa[bf_][t0] = (float)rsa * rsx; } \
  } while (0)

  P7G16S_FETCH(0u, qa0, qa1, qa2, qa3);
  P7G16S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) P7G16S_FETCH(sb + 1u, qn0, qn1, qn2, qn3);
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
      p7_decode_kl(qa0, qa1, qa2, qa3, kl, l, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    const f8 sw = *(const LDSP f8 *)(g16g_sw[bf] + 16u * rg + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g_mn[bf] + 16u * rg + 8u * h);
    acc += sw * s_acc + mn * xa_sum;
    if (more) P7G16S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    qa0 = qn0; qa1 = qn1; qa2 = qn2; qa3 = qn3;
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
  const u32 nb_out = ffn >> 5;
  const float law = lora_a ? lora_a[r0 + l] : 0.0f;
  const float isv = out_inv_s ? out_inv_s[r0 + l] : 1.0f;
#pragma unroll
  for (u32 u = 0u; u < 2u; u++) {
    const u32 t = 2u * w + u;
    if (t < T) {
      const float gv = sg_buf[t * 32u + l];
      const float uv = sg_buf[(16u + t) * 32u + l];
      const float sv = (gv / (1.0f + __builtin_expf(-gv))) * uv;
      if (y) y[(unsigned long)t * ys + r0 + l] = sv;
      if (lora_a) {
        const float dot = wave_tree_f(sv * law);
        if (l == 0u) lora_part[(unsigned long)t * nb_out + wgid()] = dot;
      }
      float svq = sv;
      if (out_rht32) svq = rht32_apply(out_inv_s ? (sv * isv) : sv, l);
      quant_wave(svq, wgid(), oq + (unsigned long)t * oqs, nb_out);
    }
  }
#undef P7G16S_FETCH
#undef P7G16S_STORE
}

/* 4. Wave 29 T=17..32 Double-Buffered Q4KW_PAIR7 (116 B/256, 2 WGs/CU!). */
KERNEL IE_WPE(8, 12) ie_gemm_q4kw_p7_t32_db(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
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

  const u32 nsb = nb >> 3, nrg = rows >> 4;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  if (t0 < 128u) p7_lut[t0] = IE_P7_DEC[t0];
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u);
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 224ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb;

  h3_u32x2 qa0, qa1, qa2, qn0, qn1, qn2;
  u32 qa3, qn3;
  u32x4 rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define P7G32_FETCH(sb_, d0_, d1_, d2_, d3_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 448ul; \
    (d0_) = ((const G h3_u32x2 *)(wcur_ +   0u))[l]; \
    (d1_) = ((const G h3_u32x2 *)(wcur_ +  64u))[l]; \
    (d2_) = ((const G h3_u32x2 *)(wcur_ + 128u))[l]; \
    (d3_) = wcur_[192u + l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
    rsa = sap[(sb_) * 8u]; \
  } while (0)
#define P7G32_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32w_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32w_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g16g_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g32w_sx[bf_][t0] = rsx; \
    g32w_sa[bf_][t0] = (short)rsa; \
  } while (0)

  P7G32_FETCH(0u, qa0, qa1, qa2, qa3);
  P7G32_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) P7G32_FETCH(sb + 1u, qn0, qn1, qn2, qn3);
    const LDSP u8 *lx = g32w_x[bf];
    const LDSP float *lsx = g32w_sx[bf];
    const LDSP short *lsa = g32w_sa[bf];
    const v8i zm = (v8i)(0x4B400000);
    f8 s_acc0 = (f8)(0.0f), s_acc1 = (f8)(0.0f);
    float xa0_sum = 0.0f, xa1_sum = 0.0f;
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      v2i a0, a1;
      p7_decode_kl(qa0, qa1, qa2, qa3, kl, l, &a0, &a1);
      const float dx0 = lsx[(l & 15u) * 8u + k];
      const float dx1 = lsx[((l & 15u) + 16u) * 8u + k];
      xa0_sum += (float)lsa[(l & 15u) * 8u + k] * dx0;
      xa1_sum += (float)lsa[((l & 15u) + 16u) * 8u + k] * dx1;
      {
        const u32x4 b0w = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
        const v2i b0 = {(int)b0w.x, (int)b0w.y}, b1 = {(int)b0w.z, (int)b0w.w};
        v8i c0 = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c0 = IE_WMMA_IU8(1, a1, 1, b1, c0, 0);
        s_acc0 += dx0 * (__builtin_bit_cast(f8, c0) - 12582912.0f);
      }
      {
        const u32x4 b1w = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h);
        const v2i b2 = {(int)b1w.x, (int)b1w.y}, b3 = {(int)b1w.z, (int)b1w.w};
        v8i c1 = IE_WMMA_IU8(1, a0, 1, b2, zm, 0);
        c1 = IE_WMMA_IU8(1, a1, 1, b3, c1, 0);
        s_acc1 += dx1 * (__builtin_bit_cast(f8, c1) - 12582912.0f);
      }
    }
    const f8 sw = *(const LDSP f8 *)(g16g_sw[bf] + 16u * rg + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g_mn[bf] + 16u * rg + 8u * h);
    acc0 += sw * s_acc0 + mn * xa0_sum;
    acc1 += sw * s_acc1 + mn * xa1_sum;
    if (more) P7G32_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    qa0 = qn0; qa1 = qn1; qa2 = qn2; qa3 = qn3;
  }
  LDSP f8 *red = (LDSP f8 *)g32w_x[0];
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
        if (l == 0u) g32w_lh[tt] = s;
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
        const float lh0 = lora_b ? ((lhs >> 31) ? g32w_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
        const float lh1 = lora_b ? ((lhs >> 31) ? g32w_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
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
    LDSP float *am_v = (LDSP float *)(g32w_x[1]);
    LDSP u32   *am_i = (LDSP u32   *)(g32w_x[1] + 512u);
    if (kh == 0u) {
      acc0 += red[rg * 32u + l];
      acc1 += red[(4u + rg) * 32u + l];
      const u32 t_0 = l & 15u, t_1 = t_0 + 16u;
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_0 < tn) {
          const float lh0 = lora_b ? ((lhs >> 31) ? g32w_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
          const float lh1 = lora_b ? ((lhs >> 31) ? g32w_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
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
#undef P7G32_FETCH
#undef P7G32_STORE
}

/* 5. Wave 29 T=17..32 Fused SwiGLU Q4KW_PAIR7 (116 B/256, 2 WGs/CU!). */
KERNEL IE_WPE(8, 12) ie_gemm_q4kw_p7_t32_db_swiglu(const G u32 *pw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                   u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                   const G float *lora_a, G float *lora_part,
                                                   const G float *out_inv_s, u32 out_rht32) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  if (t0 < 128u) p7_lut[t0] = IE_P7_DEC[t0];
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32 *wp = pw + ((unsigned long)rg16 * nsb * 2ul + kh) * 224ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < T ? tk + 16u : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  h3_u32x2 qa0, qa1, qa2, qn0, qn1, qn2;
  u32 qa3, qn3;
  u32x4 rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define P7G32S_FETCH(sb_, d0_, d1_, d2_, d3_) \
  do { \
    const G u32 *wcur_ = wp + (unsigned long)(sb_) * 448ul; \
    (d0_) = ((const G h3_u32x2 *)(wcur_ +   0u))[l]; \
    (d1_) = ((const G h3_u32x2 *)(wcur_ +  64u))[l]; \
    (d2_) = ((const G h3_u32x2 *)(wcur_ + 128u))[l]; \
    (d3_) = wcur_[192u + l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
    rsa = sap[(sb_) * 8u]; \
  } while (0)
#define P7G32S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32w_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32w_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g16g_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g32w_sx[bf_][t0] = rsx; \
    g32w_sa[bf_][t0] = (short)rsa; \
  } while (0)

  P7G32S_FETCH(0u, qa0, qa1, qa2, qa3);
  P7G32S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) P7G32S_FETCH(sb + 1u, qn0, qn1, qn2, qn3);
    const LDSP u8 *lx = g32w_x[bf];
    const LDSP float *lsx = g32w_sx[bf];
    const LDSP short *lsa = g32w_sa[bf];
    const v8i zm = (v8i)(0x4B400000);
    f8 s_acc0 = (f8)(0.0f), s_acc1 = (f8)(0.0f);
    float xa0_sum = 0.0f, xa1_sum = 0.0f;
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      v2i a0, a1;
      p7_decode_kl(qa0, qa1, qa2, qa3, kl, l, &a0, &a1);
      const float dx0 = lsx[(l & 15u) * 8u + k];
      const float dx1 = lsx[((l & 15u) + 16u) * 8u + k];
      xa0_sum += (float)lsa[(l & 15u) * 8u + k] * dx0;
      xa1_sum += (float)lsa[((l & 15u) + 16u) * 8u + k] * dx1;
      {
        const u32x4 b0w = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
        const v2i b0 = {(int)b0w.x, (int)b0w.y}, b1 = {(int)b0w.z, (int)b0w.w};
        v8i c0 = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c0 = IE_WMMA_IU8(1, a1, 1, b1, c0, 0);
        s_acc0 += dx0 * (__builtin_bit_cast(f8, c0) - 12582912.0f);
      }
      {
        const u32x4 b1w = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h);
        const v2i b2 = {(int)b1w.x, (int)b1w.y}, b3 = {(int)b1w.z, (int)b1w.w};
        v8i c1 = IE_WMMA_IU8(1, a0, 1, b2, zm, 0);
        c1 = IE_WMMA_IU8(1, a1, 1, b3, c1, 0);
        s_acc1 += dx1 * (__builtin_bit_cast(f8, c1) - 12582912.0f);
      }
    }
    const f8 sw = *(const LDSP f8 *)(g16g_sw[bf] + 16u * rg + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g_mn[bf] + 16u * rg + 8u * h);
    acc0 += sw * s_acc0 + mn * xa0_sum;
    acc1 += sw * s_acc1 + mn * xa1_sum;
    if (more) P7G32S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    qa0 = qn0; qa1 = qn1; qa2 = qn2; qa3 = qn3;
  }
  LDSP f8 *red = (LDSP f8 *)g32w_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g32w_x[1];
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
  const float isv = out_inv_s ? out_inv_s[r0 + l] : 1.0f;
#pragma unroll
  for (u32 u = 0u; u < 4u; u++) {
    const u32 t = 4u * w + u;
    if (t < T) {
      const float gv = sg_buf[t * 32u + l];
      const float uv = sg_buf[(32u + t) * 32u + l];
      const float sv = (gv / (1.0f + __builtin_expf(-gv))) * uv;
      if (y) y[(unsigned long)t * ys + r0 + l] = sv;
      if (lora_a) {
        const float dot = wave_tree_f(sv * law);
        if (l == 0u) lora_part[(unsigned long)t * nb_out + wgid()] = dot;
      }
      float svq = sv;
      if (out_rht32) svq = rht32_apply(out_inv_s ? (sv * isv) : sv, l);
      quant_wave(svq, wgid(), oq + (unsigned long)t * oqs, nb_out);
    }
  }
#undef P7G32S_FETCH
#undef P7G32S_STORE
}
