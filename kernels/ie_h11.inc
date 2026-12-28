/* Wave 20c: Coalesced Zero-Bank-Conflict H37_K11 (3.75 bpw, 120 B/256, 256B LDS pair LUT, 4 vectorized loads)
 * + Coalesced Zero-LDS H3R (3.25 bpw, 104 B/256, 3x dwordx2 loads, 1x v_perm_b32!) + Fused RHT-32 / RHT-256!
 *
 * Key Wave 20c RDNA4 hardware fixes over Wave 20b:
 *   1. Scale layout transposed from row-major [rows][nsb] -> wave-coalesced [rows/16][nsb][16] (16x less scale DRAM!).
 *   2. H11 weights packed as 3x u32x2 + 1x u32 (4 coalesced loads instead of 7 scalar dwords) and decoded via
 *      256-byte LDS pair LUT h11_pair_lut[128] (2 instructions/pair instead of 28 VALU ops -> 9x less ALU!).
 *   3. Added H3R SwiGLU kernels (ie_gemm_h3r32_t16_swiglu + t32_db_swiglu) and optional RHT-256 mode on converters
 *      so wdown / attn can use 256-wide Hadamard outlier spreading with ZERO extra launch for wgu/attn_qkvg!
 */

/* rht32_apply is defined in ie_kernels.c right after shfl_xor_f. */

/* 256-byte LDS pair decode LUT for H37_K11 (121 entries x 2 B = 242 B -> 0 occupancy cost, 9x fewer ALU ops!). */
static LDS u16 h11_pair_lut[128] __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void h11_init_pair_lut(u32 t0) {
  if (t0 < 121u) {
    const u32 d1 = (t0 * 187u) >> 11;
    const u32 d0 = t0 - d1 * 11u;
    const u32 s_lo = (d0 < 8u ? d0 : 12u) | ((d1 < 8u ? d1 : 12u) << 8) | 0x0C0C0000u;
    const u32 s_hi = (d0 >= 8u ? d0 - 8u : 12u) | ((d1 >= 8u ? d1 - 8u : 12u) << 8) | 0x0C0C0000u;
    const u32 p2 = __builtin_amdgcn_perm(0x281300EDu, 0xD8C2A781u, s_lo) |
                   __builtin_amdgcn_perm(0u, 0x007F593Eu, s_hi);
    h11_pair_lut[t0] = (u16)(p2 & 0xFFFFu);
  }
}

static inline __attribute__((always_inline)) u32 h11_lut_pair2(u32 c0, u32 c1) {
  return (u32)h11_pair_lut[c0] | ((u32)h11_pair_lut[c1] << 16);
}

/* Decode 56 bits (8 x 7-bit pair codes = 16 weights) for sub-block kl in 0..3 from (q0, q1, q2, q3) -> (a0, a1). */
static inline __attribute__((always_inline)) void h11_decode_kl_lut(
    h3_u32x2 q0, h3_u32x2 q1, h3_u32x2 q2, u32 q3, u32 kl, v2i *a0_out, v2i *a1_out) {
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
  *a0_out = (v2i){(int)h11_lut_pair2(c0, c1), (int)h11_lut_pair2(c2, c3)};
  *a1_out = (v2i){(int)h11_lut_pair2(c4, c5), (int)h11_lut_pair2(c6, c7)};
}

/* 1. Load-time GPU converter: Q4_K (* optional col_s) -> RHT-32 or RHT-256 -> H37_K11 (120 B/256, coalesced scales!).
 * Grid: rows * nsb, block 256. */
static LDS float h11_rht_sh[256] __attribute__((aligned(16)));
static LDS float h11_sc_lds[8];
static LDS u8    h11_sc6_lds[8];
static LDS u8    h11_idx_lds[256] __attribute__((aligned(16)));

KERNEL ie_q4k_to_h11_rht32(const G u32 *qw, const G u16 *qs, const G float *col_s,
                           G u32 *hw, G h3_u32x2 *hs, u32 rows, u32 nb, u32 use_rht256) {
  const u32 nsb = nb >> 3;
  const u32 r = wgid() / nsb, sb = wgid() % nsb;
  const u32 t0 = tid(), w = t0 >> 5, l = lane();
  if (r >= rows) return;
  const u32 sub = w, hi = l >> 4, pos16 = l & 15u;
  const u32 word = qw[((unsigned long)r * nb + sb * 8u + sub) * 4ul + (pos16 >> 2)];
  const u32 bv = (word >> (8u * (pos16 & 3u))) & 255u;
  const u32 q4 = hi ? (bv >> 4) : (bv & 15u);
  const u16 sm = qs[(unsigned long)r * nb + sb * 8u + sub];
  const G f16 *ddp = (const G f16 *)qs + (unsigned long)rows * nb + ((unsigned long)r * nsb + sb) * 2ul;
  float v = ((float)ddp[0] * (float)(sm & 63u)) * (float)q4 - ((float)ddp[1] * (float)(sm >> 8));
  if (col_s) v *= col_s[sb * 256u + t0];
  v = use_rht256 ? rht256_apply(v, t0, l, h11_rht_sh) : rht32_apply(v, l);
  float v2 = v * v;
#pragma unroll
  for (u32 off = 16u; off >= 1u; off >>= 1) v2 += shfl_xor_f(v2, off);
  float s = __builtin_sqrtf(v2 * (1.0f / 32.0f) + 1e-12f) * 1.95f;
  const float norm[11] = {-1.0f, -89.0f/127.0f, -62.0f/127.0f, -40.0f/127.0f, -19.0f/127.0f, 0.0f,
                           19.0f/127.0f, 40.0f/127.0f, 62.0f/127.0f, 89.0f/127.0f, 1.0f};
  const float bnd[10]  = {-108.0f/127.0f, -75.5f/127.0f, -51.0f/127.0f, -29.5f/127.0f, -9.5f/127.0f,
                             9.5f/127.0f,  29.5f/127.0f,  51.0f/127.0f,  75.5f/127.0f, 108.0f/127.0f};
  f16 d_f16 = (f16)0.0f;
  u32 sc6 = 1u, qidx = 5u;
  for (u32 it = 0u; it < 3u; it++) {
    if (l == 0u) h11_sc_lds[w] = __builtin_fabsf(s);
    lbarrier();
    float ms = h11_sc_lds[0];
#pragma unroll
    for (u32 j = 1u; j < 8u; j++) ms = __builtin_fmaxf(ms, h11_sc_lds[j]);
    d_f16 = (f16)(ms * (1.0f / 63.0f) + 1e-12f);
    const float df = (float)d_f16;
    float rsc = __builtin_roundf(__builtin_fabsf(s) / (df + 1e-12f));
    sc6 = (rsc < 1.0f) ? 1u : (rsc > 63.0f ? 63u : (u32)rsc);
    const float scale = df * (float)sc6;
    const float u = v / (scale + 1e-12f);
    qidx = 0u;
#pragma unroll
    for (u32 j = 0u; j < 10u; j++) qidx += (u >= bnd[j]) ? 1u : 0u;
    if (it < 2u) {
      const float qv = norm[qidx];
      float num = v * qv, den = qv * qv;
#pragma unroll
      for (u32 off = 16u; off >= 1u; off >>= 1) {
        num += shfl_xor_f(num, off);
        den += shfl_xor_f(den, off);
      }
      s = __builtin_fabsf(num / (den + 1e-12f));
    }
    lbarrier();
  }
  if (l == 0u) h11_sc6_lds[w] = (u8)sc6;
  h11_idx_lds[t0] = (u8)qidx;
  lbarrier();
  /* Store wave-coalesced scales in [rows/16][nsb][16] layout (matches Q4KW 100% coalesced reads!). */
  if (t0 == 0u) {
    unsigned long s48 = 0ul;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) s48 |= ((unsigned long)(h11_sc6_lds[j] & 63u)) << (6u * j);
    const u32 d_u16 = (u32)__builtin_bit_cast(u16, d_f16);
    h3_u32x2 sv;
    sv.x = d_u16 | ((u32)(s48 & 0xFFFFul) << 16);
    sv.y = (u32)((s48 >> 16) & 0xFFFFFFFFul);
    hs[((unsigned long)(r >> 4) * nsb + sb) * 16ul + (r & 15u)] = sv;
  }
  /* Store vectorized 3 x u32x2 + 1 x u32 per lane inside 224-u32 superblock (896 B, 128B aligned!). */
  if (t0 < 4u) {
    const u32 kh = t0 >> 1, h = t0 & 1u;
    u32 lo[4], hi_w[4];
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 base = (4u * kh + kl) * 32u + 16u * h;
      u32 c[8];
#pragma unroll
      for (u32 p = 0u; p < 8u; p++)
        c[p] = (u32)h11_idx_lds[base + 2u * p] + 11u * (u32)h11_idx_lds[base + 2u * p + 1u];
      lo[kl] = c[0] | (c[1] << 7) | (c[2] << 14) | (c[3] << 21) | ((c[4] & 0xFu) << 28);
      hi_w[kl] = (c[4] >> 4) | (c[5] << 3) | (c[6] << 10) | (c[7] << 17);
    }
    const u32 pk0 = lo[0];
    const u32 pk1 = (hi_w[0] & 0xFFFFFFu) | (lo[1] << 24);
    const u32 pk2 = (lo[1] >> 8) | ((hi_w[1] & 0xFFu) << 24);
    const u32 pk3 = (hi_w[1] >> 8) | (lo[2] << 16);
    const u32 pk4 = (lo[2] >> 16) | ((hi_w[2] & 0xFFFFu) << 16);
    const u32 pk5 = (hi_w[2] >> 16) | (lo[3] << 8);
    const u32 pk6 = (lo[3] >> 24) | (hi_w[3] << 8);
    const u32 wid = (r >> 4) * 2u + kh;
    const u32 lane_id = (h << 4) | (r & 15u);
    G u32 *dst = hw + ((unsigned long)wid * nsb + sb) * 224ul;
    ((G h3_u32x2 *)(dst +   0u))[lane_id] = (h3_u32x2){pk0, pk1};
    ((G h3_u32x2 *)(dst +  64u))[lane_id] = (h3_u32x2){pk2, pk3};
    ((G h3_u32x2 *)(dst + 128u))[lane_id] = (h3_u32x2){pk4, pk5};
    dst[192u + lane_id] = pk6;
  }
}

/* 1b. Direct Q8_0 (* optional col_s) -> RHT-32 or RHT-256 -> H37_K11 (120 B/256, zero double-quant!). */
KERNEL ie_q8_to_h11_rht32(const G i8 *qw, const G f16 *qs, const G float *col_s,
                          G u32 *hw, G h3_u32x2 *hs, u32 rows, u32 nb, u32 use_rht256) {
  const u32 nsb = nb >> 3;
  const u32 r = wgid() / nsb, sb = wgid() % nsb;
  const u32 t0 = tid(), w = t0 >> 5, l = lane();
  if (r >= rows) return;
  const unsigned long bi = (unsigned long)ie_q8_dst_scale(r, sb * 8u + w, nb);
  float v = (float)qw[bi * 32ul + l] * (float)qs[bi];
  if (col_s) v *= col_s[sb * 256u + t0];
  v = use_rht256 ? rht256_apply(v, t0, l, h11_rht_sh) : rht32_apply(v, l);
  float v2 = v * v;
#pragma unroll
  for (u32 off = 16u; off >= 1u; off >>= 1) v2 += shfl_xor_f(v2, off);
  float s = __builtin_sqrtf(v2 * (1.0f / 32.0f) + 1e-12f) * 1.95f;
  const float norm[11] = {-1.0f, -89.0f/127.0f, -62.0f/127.0f, -40.0f/127.0f, -19.0f/127.0f, 0.0f,
                           19.0f/127.0f, 40.0f/127.0f, 62.0f/127.0f, 89.0f/127.0f, 1.0f};
  const float bnd[10]  = {-108.0f/127.0f, -75.5f/127.0f, -51.0f/127.0f, -29.5f/127.0f, -9.5f/127.0f,
                             9.5f/127.0f,  29.5f/127.0f,  51.0f/127.0f,  75.5f/127.0f, 108.0f/127.0f};
  f16 d_f16 = (f16)0.0f;
  u32 sc6 = 1u, qidx = 5u;
  for (u32 it = 0u; it < 3u; it++) {
    if (l == 0u) h11_sc_lds[w] = __builtin_fabsf(s);
    lbarrier();
    float ms = h11_sc_lds[0];
#pragma unroll
    for (u32 j = 1u; j < 8u; j++) ms = __builtin_fmaxf(ms, h11_sc_lds[j]);
    d_f16 = (f16)(ms * (1.0f / 63.0f) + 1e-12f);
    const float df = (float)d_f16;
    float rsc = __builtin_roundf(__builtin_fabsf(s) / (df + 1e-12f));
    sc6 = (rsc < 1.0f) ? 1u : (rsc > 63.0f ? 63u : (u32)rsc);
    const float scale = df * (float)sc6;
    const float u = v / (scale + 1e-12f);
    qidx = 0u;
#pragma unroll
    for (u32 j = 0u; j < 10u; j++) qidx += (u >= bnd[j]) ? 1u : 0u;
    if (it < 2u) {
      const float qv = norm[qidx];
      float num = v * qv, den = qv * qv;
#pragma unroll
      for (u32 off = 16u; off >= 1u; off >>= 1) { num += shfl_xor_f(num, off); den += shfl_xor_f(den, off); }
      s = __builtin_fabsf(num / (den + 1e-12f));
    }
    lbarrier();
  }
  if (l == 0u) h11_sc6_lds[w] = (u8)sc6;
  h11_idx_lds[t0] = (u8)qidx;
  lbarrier();
  if (t0 == 0u) {
    unsigned long s48 = 0ul;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) s48 |= ((unsigned long)(h11_sc6_lds[j] & 63u)) << (6u * j);
    const u32 d_u16 = (u32)__builtin_bit_cast(u16, d_f16);
    h3_u32x2 sv;
    sv.x = d_u16 | ((u32)(s48 & 0xFFFFul) << 16);
    sv.y = (u32)((s48 >> 16) & 0xFFFFFFFFul);
    hs[((unsigned long)(r >> 4) * nsb + sb) * 16ul + (r & 15u)] = sv;
  }
  if (t0 < 4u) {
    const u32 kh = t0 >> 1, h = t0 & 1u;
    u32 lo[4], hi_w[4];
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 base = (4u * kh + kl) * 32u + 16u * h;
      u32 c[8];
#pragma unroll
      for (u32 p = 0u; p < 8u; p++)
        c[p] = (u32)h11_idx_lds[base + 2u * p] + 11u * (u32)h11_idx_lds[base + 2u * p + 1u];
      lo[kl] = c[0] | (c[1] << 7) | (c[2] << 14) | (c[3] << 21) | ((c[4] & 0xFu) << 28);
      hi_w[kl] = (c[4] >> 4) | (c[5] << 3) | (c[6] << 10) | (c[7] << 17);
    }
    const u32 pk0 = lo[0];
    const u32 pk1 = (hi_w[0] & 0xFFFFFFu) | (lo[1] << 24);
    const u32 pk2 = (lo[1] >> 8) | ((hi_w[1] & 0xFFu) << 24);
    const u32 pk3 = (hi_w[1] >> 8) | (lo[2] << 16);
    const u32 pk4 = (lo[2] >> 16) | ((hi_w[2] & 0xFFFFu) << 16);
    const u32 pk5 = (hi_w[2] >> 16) | (lo[3] << 8);
    const u32 pk6 = (lo[3] >> 24) | (hi_w[3] << 8);
    const u32 wid = (r >> 4) * 2u + kh;
    const u32 lane_id = (h << 4) | (r & 15u);
    G u32 *dst = hw + ((unsigned long)wid * nsb + sb) * 224ul;
    ((G h3_u32x2 *)(dst +   0u))[lane_id] = (h3_u32x2){pk0, pk1};
    ((G h3_u32x2 *)(dst +  64u))[lane_id] = (h3_u32x2){pk2, pk3};
    ((G h3_u32x2 *)(dst + 128u))[lane_id] = (h3_u32x2){pk4, pk5};
    dst[192u + lane_id] = pk6;
  }
}

/* 2. Fallback Q8 * inv_s -> RHT-32 -> Q8. Grid: (nb + 7) / 8, T; block 256 (0 LDS, 0 barriers!). */
KERNEL ie_rht32_q8_scale(const G u8 *xq_in, const G float *inv_s, G u8 *xq_out, u32 nb, u32 xs_in, u32 xs_out) {
  const u32 blk = wgid() * 8u + (tid() >> 5);
  if (blk >= nb) return;
  const u32 tok = __builtin_amdgcn_workgroup_id_y(), l = lane();
  const G u8 *src = xq_in + (unsigned long)tok * xs_in;
  const float d_in = ((const G float *)(src + 32u * nb))[blk];
  float v = (float)((const G i8 *)src)[blk * 32u + l] * d_in;
  if (inv_s) v *= inv_s[blk * 32u + l];
  v = rht32_apply(v, l);
  quant_wave(v, blk, xq_out + (unsigned long)tok * xs_out, nb);
}

/* 3. Coalesced H37_K11 T=1..16 Double-Buffered WMMA GEMM + LoRA Epilogue (14.1 KB LDS -> 4 WGs/WGP!). */
static LDS u8    h11_16_x[2][16u * G16_LS] __attribute__((aligned(16)));
static LDS float h11_16_sw[2][8u * 64u]    __attribute__((aligned(32)));
static LDS float h11_16_sx[2][16u * 8u]    __attribute__((aligned(16)));
static LDS float h11_16_lh[16]             __attribute__((aligned(16)));

KERNEL IE_WPE(12, 16) ie_gemm_h11_t16(const G u32 *hw, const G h3_u32x2 *hs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                       const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                       const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  h11_init_pair_lut(t0);
  f8 acc = (f8)(0.0f);
  const u32 wid = ((rbase >> 4) + rg) * 2u + kh;
  const G u32 *wp = hw + (unsigned long)wid * nsb * 224ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (rbase >> 4) + (t0 >> 4);
  const u32 srg_c = (srg16 < (rows >> 4)) ? srg16 : ((rows >> 4) - 1u);
  const G h3_u32x2 *sp = hs + (unsigned long)srg_c * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa0, wa1, wa2, wn0, wn1, wn2;
  u32 wa3, wn3;
  u32x4 rx;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define H11_16_FETCH(d0_, d1_, d2_, d3_, sb_) \
  do { \
    const G u32 *p_ = wp + (unsigned long)(sb_) * 224ul; \
    (d0_) = ((const G h3_u32x2 *)(p_ +   0u))[l]; \
    (d1_) = ((const G h3_u32x2 *)(p_ +  64u))[l]; \
    (d2_) = ((const G h3_u32x2 *)(p_ + 128u))[l]; \
    (d3_) = p_[192u + l]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define H11_16_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(h11_16_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        h11_16_sw[bf_][k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    if (t0 < 128u) h11_16_sx[bf_][t0] = rsx; \
  } while (0)

  H11_16_FETCH(wa0, wa1, wa2, wa3, 0u);
  H11_16_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) H11_16_FETCH(wn0, wn1, wn2, wn3, sb + 1u);
    const LDSP u8 *lx = h11_16_x[bf];
    const LDSP float *lsw = h11_16_sw[bf], *lsx = h11_16_sx[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      v2i a0, a1;
      h11_decode_kl_lut(wa0, wa1, wa2, wa3, kl, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      acc += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    if (more) H11_16_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1; wa2 = wn2; wa3 = wn3;
  }
  LDSP f8 *red = (LDSP f8 *)h11_16_x;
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
        if (l == 0u) h11_16_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) {
    acc += red[rg * 32u + l];
    const u32 t = l & 15u;
    if (t < T) {
      const float lh = lora_b ? ((lhs >> 31) ? h11_16_lh[t] : lora_h[t * lhs]) : 0.0f;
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
#undef H11_16_FETCH
#undef H11_16_STORE
}

/* 4. Coalesced H37_K11 T=1..16 Fused Gate+Up+SwiGLU + wdown lora_a dot + Optional Fused RHT-32 + inv_s + Q8! */
KERNEL IE_WPE(12, 16) ie_gemm_h11_t16_swiglu(const G u32 *hw, const G h3_u32x2 *hs, const G u8 *xq, G float *y, G u8 *oq,
                              u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                              const G float *lora_a, G float *lora_part,
                              const G float *out_inv_s, u32 out_rht32) {
  const u32 r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  h11_init_pair_lut(t0);
  f8 acc = (f8)(0.0f);
  const u32 r_grp = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const u32 wid = r_grp * 2u + kh;
  const G u32 *wp = hw + (unsigned long)wid * nsb * 224ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G h3_u32x2 *sp = hs + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa0, wa1, wa2, wn0, wn1, wn2;
  u32 wa3, wn3;
  u32x4 rx;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define H11_16S_FETCH(d0_, d1_, d2_, d3_, sb_) \
  do { \
    const G u32 *p_ = wp + (unsigned long)(sb_) * 224ul; \
    (d0_) = ((const G h3_u32x2 *)(p_ +   0u))[l]; \
    (d1_) = ((const G h3_u32x2 *)(p_ +  64u))[l]; \
    (d2_) = ((const G h3_u32x2 *)(p_ + 128u))[l]; \
    (d3_) = p_[192u + l]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define H11_16S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(h11_16_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        h11_16_sw[bf_][k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    if (t0 < 128u) h11_16_sx[bf_][t0] = rsx; \
  } while (0)

  H11_16S_FETCH(wa0, wa1, wa2, wa3, 0u);
  H11_16S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) H11_16S_FETCH(wn0, wn1, wn2, wn3, sb + 1u);
    const LDSP u8 *lx = h11_16_x[bf];
    const LDSP float *lsw = h11_16_sw[bf], *lsx = h11_16_sx[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      v2i a0, a1;
      h11_decode_kl_lut(wa0, wa1, wa2, wa3, kl, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      acc += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    if (more) H11_16S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1; wa2 = wn2; wa3 = wn3;
  }
  LDSP f8 *red = (LDSP f8 *)h11_16_x[0];
  if (kh == 1u) red[rg * 32u + l] = acc;
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)h11_16_x[1];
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
#undef H11_16S_FETCH
#undef H11_16S_STORE
}

/* 5. Coalesced H37_K11 TRUE DOUBLE-BUFFERED T=17..32 & 2D-Grid Prefill WMMA GEMM + LoRA Epilogue (23.4 KB LDS!). */
static LDS u8    h11_32_x[2][32u * G16_LS] __attribute__((aligned(16)));
static LDS float h11_32_sw[2][8u * 64u]    __attribute__((aligned(32)));
static LDS float h11_32_sx[2][32u * 8u]    __attribute__((aligned(16)));
static LDS float h11_32_lh[32]             __attribute__((aligned(16)));

KERNEL IE_WPE(8, 12) ie_gemm_h11_t32_db(const G u32 *hw, const G h3_u32x2 *hs, const G u8 *xq, G float *y, u32 rows, u32 nb,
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
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  h11_init_pair_lut(t0);
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 wid = ((rbase >> 4) + rg) * 2u + kh;
  const G u32 *wp = hw + (unsigned long)wid * nsb * 224ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (rbase >> 4) + (t0 >> 4);
  const u32 srg_c = (srg16 < (rows >> 4)) ? srg16 : ((rows >> 4) - 1u);
  const G h3_u32x2 *sp = hs + (unsigned long)srg_c * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa0, wa1, wa2, wn0, wn1, wn2;
  u32 wa3, wn3;
  u32x4 rx0, rx1;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define H11_32_FETCH(d0_, d1_, d2_, d3_, sb_) \
  do { \
    const G u32 *p_ = wp + (unsigned long)(sb_) * 224ul; \
    (d0_) = ((const G h3_u32x2 *)(p_ +   0u))[l]; \
    (d1_) = ((const G h3_u32x2 *)(p_ +  64u))[l]; \
    (d2_) = ((const G h3_u32x2 *)(p_ + 128u))[l]; \
    (d3_) = p_[192u + l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define H11_32_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(h11_32_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(h11_32_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        h11_32_sw[bf_][k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    h11_32_sx[bf_][t0] = rsx; \
  } while (0)

  H11_32_FETCH(wa0, wa1, wa2, wa3, 0u);
  H11_32_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) H11_32_FETCH(wn0, wn1, wn2, wn3, sb + 1u);
    const LDSP u8 *lx = h11_32_x[bf];
    const LDSP float *lsw = h11_32_sw[bf], *lsx = h11_32_sx[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      v2i a0, a1;
      h11_decode_kl_lut(wa0, wa1, wa2, wa3, kl, &a0, &a1);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      {
        const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
        const float dx = lsx[(l & 15u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc0 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
      {
        const u32x4 b = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h);
        const float dx = lsx[((l & 15u) + 16u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc1 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
    }
    if (more) H11_32_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1; wa2 = wn2; wa3 = wn3;
  }
  LDSP f8 *red = (LDSP f8 *)h11_32_x[0];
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
        if (l == 0u) h11_32_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(4u + rg) * 32u + l];
    const u32 t_0 = l & 15u;
    if (t_0 < tn) {
      const float lh0 = lora_b ? ((lhs >> 31) ? h11_32_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
      const float lh1 = lora_b ? ((lhs >> 31) ? h11_32_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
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
#undef H11_32_FETCH
#undef H11_32_STORE
}

/* 6. Coalesced H37_K11 TRUE DOUBLE-BUFFERED T=17..32 Fused Gate+Up+SwiGLU + wdown lora_a + Optional RHT-32 + Q8! */
KERNEL IE_WPE(8, 12) ie_gemm_h11_t32_db_swiglu(const G u32 *hw, const G h3_u32x2 *hs, const G u8 *xq, G float *y, G u8 *oq,
                                 u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                 const G float *lora_a, G float *lora_part,
                                 const G float *out_inv_s, u32 out_rht32) {
  const u32 r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  h11_init_pair_lut(t0);
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 r_grp = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const u32 wid = r_grp * 2u + kh;
  const G u32 *wp = hw + (unsigned long)wid * nsb * 224ul;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < T ? tk + 16u : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G h3_u32x2 *sp = hs + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa0, wa1, wa2, wn0, wn1, wn2;
  u32 wa3, wn3;
  u32x4 rx0, rx1;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define H11_32S_FETCH(d0_, d1_, d2_, d3_, sb_) \
  do { \
    const G u32 *p_ = wp + (unsigned long)(sb_) * 224ul; \
    (d0_) = ((const G h3_u32x2 *)(p_ +   0u))[l]; \
    (d1_) = ((const G h3_u32x2 *)(p_ +  64u))[l]; \
    (d2_) = ((const G h3_u32x2 *)(p_ + 128u))[l]; \
    (d3_) = p_[192u + l]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define H11_32S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(h11_32_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(h11_32_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        h11_32_sw[bf_][k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    h11_32_sx[bf_][t0] = rsx; \
  } while (0)

  H11_32S_FETCH(wa0, wa1, wa2, wa3, 0u);
  H11_32S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) H11_32S_FETCH(wn0, wn1, wn2, wn3, sb + 1u);
    const LDSP u8 *lx = h11_32_x[bf];
    const LDSP float *lsw = h11_32_sw[bf], *lsx = h11_32_sx[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      v2i a0, a1;
      h11_decode_kl_lut(wa0, wa1, wa2, wa3, kl, &a0, &a1);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      {
        const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
        const float dx = lsx[(l & 15u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc0 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
      {
        const u32x4 b = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h);
        const float dx = lsx[((l & 15u) + 16u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc1 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
    }
    if (more) H11_32S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1; wa2 = wn2; wa3 = wn3;
  }
  LDSP f8 *red = (LDSP f8 *)h11_32_x[0];
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
  }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)h11_32_x[1];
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
#undef H11_32S_FETCH
#undef H11_32S_STORE
}

/* 7. Coalesced Zero-LDS H3R (3.25 bpw, 104 B/256, 3x dwordx2, 1x v_perm_b32, RHT-32 or RHT-256 + Imatrix!). */
KERNEL ie_q4k_to_h3r32(const G u32 *qw, const G u16 *qs, const G float *col_s,
                       G h3_u32x2 *hw, G h3_u32x2 *hs, u32 rows, u32 nb, u32 use_rht256) {
  const u32 nsb = nb >> 3;
  const u32 r = wgid() / nsb, sb = wgid() % nsb;
  const u32 t0 = tid(), w = t0 >> 5, l = lane();
  if (r >= rows) return;
  const u32 sub = w, hi = l >> 4, pos16 = l & 15u;
  const u32 word = qw[((unsigned long)r * nb + sb * 8u + sub) * 4ul + (pos16 >> 2)];
  const u32 bv = (word >> (8u * (pos16 & 3u))) & 255u;
  const u32 q4 = hi ? (bv >> 4) : (bv & 15u);
  const u16 sm = qs[(unsigned long)r * nb + sb * 8u + sub];
  const G f16 *ddp = (const G f16 *)qs + (unsigned long)rows * nb + ((unsigned long)r * nsb + sb) * 2ul;
  float v = ((float)ddp[0] * (float)(sm & 63u)) * (float)q4 - ((float)ddp[1] * (float)(sm >> 8));
  if (col_s) v *= col_s[sb * 256u + t0];
  v = use_rht256 ? rht256_apply(v, t0, l, h11_rht_sh) : rht32_apply(v, l);
  float v2 = v * v;
#pragma unroll
  for (u32 off = 16u; off >= 1u; off >>= 1) v2 += shfl_xor_f(v2, off);
  float s = __builtin_sqrtf(v2 * (1.0f / 32.0f) + 1e-12f) * 1.7479f;
  const float norm[8] = {-1.0f, -79.0f/127.0f, -45.0f/127.0f, -14.0f/127.0f,
                          14.0f/127.0f, 45.0f/127.0f, 79.0f/127.0f, 1.0f};
  const float bnd[7]  = {-103.0f/127.0f, -62.0f/127.0f, -29.5f/127.0f, 0.0f,
                          29.5f/127.0f,  62.0f/127.0f,  103.0f/127.0f};
  f16 d_f16 = (f16)0.0f;
  u32 sc6 = 1u, qidx = 4u;
  for (u32 it = 0u; it < 3u; it++) {
    if (l == 0u) h11_sc_lds[w] = __builtin_fabsf(s);
    lbarrier();
    float ms = h11_sc_lds[0];
#pragma unroll
    for (u32 j = 1u; j < 8u; j++) ms = __builtin_fmaxf(ms, h11_sc_lds[j]);
    d_f16 = (f16)(ms * (1.0f / 63.0f) + 1e-12f);
    const float df = (float)d_f16;
    float rsc = __builtin_roundf(__builtin_fabsf(s) / (df + 1e-12f));
    sc6 = (rsc < 1.0f) ? 1u : (rsc > 63.0f ? 63u : (u32)rsc);
    const float scale = df * (float)sc6;
    const float u = v / (scale + 1e-12f);
    qidx = 0u;
#pragma unroll
    for (u32 j = 0u; j < 7u; j++) qidx += (u >= bnd[j]) ? 1u : 0u;
    if (it < 2u) {
      const float qv = norm[qidx];
      float num = v * qv, den = qv * qv;
#pragma unroll
      for (u32 off = 16u; off >= 1u; off >>= 1) {
        num += shfl_xor_f(num, off);
        den += shfl_xor_f(den, off);
      }
      s = __builtin_fabsf(num / (den + 1e-12f));
    }
    lbarrier();
  }
  if (l == 0u) h11_sc6_lds[w] = (u8)sc6;
  h11_idx_lds[t0] = (u8)qidx;
  lbarrier();
  /* Store wave-coalesced scales [rows/16][nsb][16]! */
  if (t0 == 0u) {
    unsigned long s48 = 0ul;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) s48 |= ((unsigned long)(h11_sc6_lds[j] & 63u)) << (6u * j);
    const u32 d_u16 = (u32)__builtin_bit_cast(u16, d_f16);
    h3_u32x2 sv;
    sv.x = d_u16 | ((u32)(s48 & 0xFFFFul) << 16);
    sv.y = (u32)((s48 >> 16) & 0xFFFFFFFFul);
    hs[((unsigned long)(r >> 4) * nsb + sb) * 16ul + (r & 15u)] = sv;
  }
  if (t0 < 4u) {
    const u32 kh = t0 >> 1, h = t0 & 1u;
    unsigned long v48[4];
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 base_t = (4u * kh + kl) * 32u + 16u * h;
      unsigned long acc = 0ul;
#pragma unroll
      for (u32 k = 0u; k < 16u; k++) acc |= ((unsigned long)(h11_idx_lds[base_t + k] & 7u)) << (3u * k);
      v48[kl] = acc;
    }
    const u32 w0 = (u32)(v48[0] & 0xFFFFFFFFul);
    const u32 w1 = (u32)((v48[0] >> 32) & 0xFFFFul) | ((u32)(v48[1] & 0xFFFFul) << 16);
    const u32 w2 = (u32)((v48[1] >> 16) & 0xFFFFFFFFul);
    const u32 w3 = (u32)(v48[2] & 0xFFFFFFFFul);
    const u32 w4 = (u32)((v48[2] >> 32) & 0xFFFFul) | ((u32)(v48[3] & 0xFFFFul) << 16);
    const u32 w5 = (u32)((v48[3] >> 16) & 0xFFFFFFFFul);
    const u32 wid = (r >> 4) * 2u + kh;
    const u32 lane_id = (h << 4) | (r & 15u);
    const unsigned long dst_base = ((unsigned long)wid * nsb + sb) * 3ul;
    hw[(dst_base + 0ul) * 32ul + lane_id] = (h3_u32x2){w0, w1};
    hw[(dst_base + 1ul) * 32ul + lane_id] = (h3_u32x2){w2, w3};
    hw[(dst_base + 2ul) * 32ul + lane_id] = (h3_u32x2){w4, w5};
  }
}

/* 7b. Direct Q8_0 (* optional col_s) -> RHT-32 or RHT-256 -> H3R (104 B/256, zero double-quant!). */
KERNEL ie_q8_to_h3r32(const G i8 *qw, const G f16 *qs, const G float *col_s,
                      G h3_u32x2 *hw, G h3_u32x2 *hs, u32 rows, u32 nb, u32 use_rht256) {
  const u32 nsb = nb >> 3;
  const u32 r = wgid() / nsb, sb = wgid() % nsb;
  const u32 t0 = tid(), w = t0 >> 5, l = lane();
  if (r >= rows) return;
  const unsigned long bi = (unsigned long)ie_q8_dst_scale(r, sb * 8u + w, nb);
  float v = (float)qw[bi * 32ul + l] * (float)qs[bi];
  if (col_s) v *= col_s[sb * 256u + t0];
  v = use_rht256 ? rht256_apply(v, t0, l, h11_rht_sh) : rht32_apply(v, l);
  float v2 = v * v;
#pragma unroll
  for (u32 off = 16u; off >= 1u; off >>= 1) v2 += shfl_xor_f(v2, off);
  float s = __builtin_sqrtf(v2 * (1.0f / 32.0f) + 1e-12f) * 1.7479f;
  const float norm[8] = {-1.0f, -79.0f/127.0f, -45.0f/127.0f, -14.0f/127.0f,
                          14.0f/127.0f, 45.0f/127.0f, 79.0f/127.0f, 1.0f};
  const float bnd[7]  = {-103.0f/127.0f, -62.0f/127.0f, -29.5f/127.0f, 0.0f,
                          29.5f/127.0f,  62.0f/127.0f,  103.0f/127.0f};
  f16 d_f16 = (f16)0.0f;
  u32 sc6 = 1u, qidx = 4u;
  for (u32 it = 0u; it < 3u; it++) {
    if (l == 0u) h11_sc_lds[w] = __builtin_fabsf(s);
    lbarrier();
    float ms = h11_sc_lds[0];
#pragma unroll
    for (u32 j = 1u; j < 8u; j++) ms = __builtin_fmaxf(ms, h11_sc_lds[j]);
    d_f16 = (f16)(ms * (1.0f / 63.0f) + 1e-12f);
    const float df = (float)d_f16;
    float rsc = __builtin_roundf(__builtin_fabsf(s) / (df + 1e-12f));
    sc6 = (rsc < 1.0f) ? 1u : (rsc > 63.0f ? 63u : (u32)rsc);
    const float scale = df * (float)sc6;
    const float u = v / (scale + 1e-12f);
    qidx = 0u;
#pragma unroll
    for (u32 j = 0u; j < 7u; j++) qidx += (u >= bnd[j]) ? 1u : 0u;
    if (it < 2u) {
      const float qv = norm[qidx];
      float num = v * qv, den = qv * qv;
#pragma unroll
      for (u32 off = 16u; off >= 1u; off >>= 1) { num += shfl_xor_f(num, off); den += shfl_xor_f(den, off); }
      s = __builtin_fabsf(num / (den + 1e-12f));
    }
    lbarrier();
  }
  if (l == 0u) h11_sc6_lds[w] = (u8)sc6;
  h11_idx_lds[t0] = (u8)qidx;
  lbarrier();
  if (t0 == 0u) {
    unsigned long s48 = 0ul;
#pragma unroll
    for (u32 j = 0u; j < 8u; j++) s48 |= ((unsigned long)(h11_sc6_lds[j] & 63u)) << (6u * j);
    const u32 d_u16 = (u32)__builtin_bit_cast(u16, d_f16);
    h3_u32x2 sv;
    sv.x = d_u16 | ((u32)(s48 & 0xFFFFul) << 16);
    sv.y = (u32)((s48 >> 16) & 0xFFFFFFFFul);
    hs[((unsigned long)(r >> 4) * nsb + sb) * 16ul + (r & 15u)] = sv;
  }
  if (t0 < 4u) {
    const u32 kh = t0 >> 1, h = t0 & 1u;
    unsigned long v48[4];
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 base_t = (4u * kh + kl) * 32u + 16u * h;
      unsigned long acc = 0ul;
#pragma unroll
      for (u32 k = 0u; k < 16u; k++) acc |= ((unsigned long)(h11_idx_lds[base_t + k] & 7u)) << (3u * k);
      v48[kl] = acc;
    }
    const u32 w0 = (u32)(v48[0] & 0xFFFFFFFFul);
    const u32 w1 = (u32)((v48[0] >> 32) & 0xFFFFul) | ((u32)(v48[1] & 0xFFFFul) << 16);
    const u32 w2 = (u32)((v48[1] >> 16) & 0xFFFFFFFFul);
    const u32 w3 = (u32)(v48[2] & 0xFFFFFFFFul);
    const u32 w4 = (u32)((v48[2] >> 32) & 0xFFFFul) | ((u32)(v48[3] & 0xFFFFul) << 16);
    const u32 w5 = (u32)((v48[3] >> 16) & 0xFFFFFFFFul);
    const u32 wid = (r >> 4) * 2u + kh;
    const u32 lane_id = (h << 4) | (r & 15u);
    const unsigned long dst_base = ((unsigned long)wid * nsb + sb) * 3ul;
    hw[(dst_base + 0ul) * 32ul + lane_id] = (h3_u32x2){w0, w1};
    hw[(dst_base + 1ul) * 32ul + lane_id] = (h3_u32x2){w2, w3};
    hw[(dst_base + 2ul) * 32ul + lane_id] = (h3_u32x2){w4, w5};
  }
}

static inline __attribute__((always_inline)) u32 h3r32_perm4(u32 b12) {
  return __builtin_amdgcn_perm(0x7F4F2D0Eu, 0xF2D3B181u,
    (b12 & 7u) | (((b12 >> 3) & 7u) << 8) | (((b12 >> 6) & 7u) << 16) | (((b12 >> 9) & 7u) << 24));
}

static inline __attribute__((always_inline)) void h3r32_decode_kl(
    h3_u32x2 w0, h3_u32x2 w1, h3_u32x2 w2, u32 kl, v2i *a0_out, v2i *a1_out) {
  u32 lo, hi;
  if (kl == 0u) {
    lo = w0.x & 0xFFFFFFu;
    hi = (w0.x >> 24) | ((w0.y & 0xFFFFu) << 8);
  } else if (kl == 1u) {
    lo = (w0.y >> 16) | ((w1.x & 0xFFu) << 16);
    hi = w1.x >> 8;
  } else if (kl == 2u) {
    lo = w1.y & 0xFFFFFFu;
    hi = (w1.y >> 24) | ((w2.x & 0xFFFFu) << 8);
  } else {
    lo = (w2.x >> 16) | ((w2.y & 0xFFu) << 16);
    hi = w2.y >> 8;
  }
  *a0_out = (v2i){(int)h3r32_perm4(lo), (int)h3r32_perm4(lo >> 12)};
  *a1_out = (v2i){(int)h3r32_perm4(hi), (int)h3r32_perm4(hi >> 12)};
}

/* 8. Coalesced Zero-LDS H3R (3.25 bpw, 104 B/256) T=1..16 Double-Buffered WMMA GEMM + LoRA Epilogue (13.6 KB LDS!). */
KERNEL IE_WPE(12, 16) ie_gemm_h3r32_t16(const G h3_u32x2 *hw, const G h3_u32x2 *hs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                         const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                         const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  f8 acc = (f8)(0.0f);
  const u32 wid = ((rbase >> 4) + rg) * 2u + kh;
  const G h3_u32x2 *wp = hw + (unsigned long)wid * nsb * 96ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (rbase >> 4) + (t0 >> 4);
  const u32 srg_c = (srg16 < (rows >> 4)) ? srg16 : ((rows >> 4) - 1u);
  const G h3_u32x2 *sp = hs + (unsigned long)srg_c * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa0, wa1, wa2, wn0, wn1, wn2;
  u32x4 rx;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define H3R16_FETCH(d0_, d1_, d2_, sb_) \
  do { \
    const G h3_u32x2 *p_ = wp + (unsigned long)(sb_) * 96ul; \
    (d0_) = p_[0]; (d1_) = p_[32]; (d2_) = p_[64]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define H3R16_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(h11_16_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        h11_16_sw[bf_][k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    if (t0 < 128u) h11_16_sx[bf_][t0] = rsx; \
  } while (0)

  H3R16_FETCH(wa0, wa1, wa2, 0u);
  H3R16_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) H3R16_FETCH(wn0, wn1, wn2, sb + 1u);
    const LDSP u8 *lx = h11_16_x[bf];
    const LDSP float *lsw = h11_16_sw[bf], *lsx = h11_16_sx[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      v2i a0, a1;
      h3r32_decode_kl(wa0, wa1, wa2, kl, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      acc += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    if (more) H3R16_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1; wa2 = wn2;
  }
  LDSP f8 *red = (LDSP f8 *)h11_16_x;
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
        if (l == 0u) h11_16_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) {
    acc += red[rg * 32u + l];
    const u32 t = l & 15u;
    if (t < T) {
      const float lh = lora_b ? ((lhs >> 31) ? h11_16_lh[t] : lora_h[t * lhs]) : 0.0f;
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
#undef H3R16_FETCH
#undef H3R16_STORE
}

/* 9. Coalesced Zero-LDS H3R T=1..16 Fused Gate+Up+SwiGLU + wdown lora_a + Optional Fused RHT-32 + Q8! */
KERNEL IE_WPE(12, 16) ie_gemm_h3r32_t16_swiglu(const G h3_u32x2 *hw, const G h3_u32x2 *hs, const G u8 *xq, G float *y, G u8 *oq,
                                u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                const G float *lora_a, G float *lora_part,
                                const G float *out_inv_s, u32 out_rht32) {
  const u32 r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  f8 acc = (f8)(0.0f);
  const u32 r_grp = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const u32 wid = r_grp * 2u + kh;
  const G h3_u32x2 *wp = hw + (unsigned long)wid * nsb * 96ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G h3_u32x2 *sp = hs + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa0, wa1, wa2, wn0, wn1, wn2;
  u32x4 rx;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define H3R16S_FETCH(d0_, d1_, d2_, sb_) \
  do { \
    const G h3_u32x2 *p_ = wp + (unsigned long)(sb_) * 96ul; \
    (d0_) = p_[0]; (d1_) = p_[32]; (d2_) = p_[64]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define H3R16S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(h11_16_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        h11_16_sw[bf_][k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    if (t0 < 128u) h11_16_sx[bf_][t0] = rsx; \
  } while (0)

  H3R16S_FETCH(wa0, wa1, wa2, 0u);
  H3R16S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) H3R16S_FETCH(wn0, wn1, wn2, sb + 1u);
    const LDSP u8 *lx = h11_16_x[bf];
    const LDSP float *lsw = h11_16_sw[bf], *lsx = h11_16_sx[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      v2i a0, a1;
      h3r32_decode_kl(wa0, wa1, wa2, kl, &a0, &a1);
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      acc += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    if (more) H3R16S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1; wa2 = wn2;
  }
  LDSP f8 *red = (LDSP f8 *)h11_16_x[0];
  if (kh == 1u) red[rg * 32u + l] = acc;
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)h11_16_x[1];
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
#undef H3R16S_FETCH
#undef H3R16S_STORE
}

/* 10. Coalesced Zero-LDS H3R TRUE DOUBLE-BUFFERED T=17..32 & 2D-Grid Prefill WMMA GEMM + LoRA Epilogue (23.1 KB LDS!). */
KERNEL IE_WPE(8, 12) ie_gemm_h3r32_t32_db(const G h3_u32x2 *hw, const G h3_u32x2 *hs, const G u8 *xq, G float *y, u32 rows, u32 nb,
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
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 wid = ((rbase >> 4) + rg) * 2u + kh;
  const G h3_u32x2 *wp = hw + (unsigned long)wid * nsb * 96ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (rbase >> 4) + (t0 >> 4);
  const u32 srg_c = (srg16 < (rows >> 4)) ? srg16 : ((rows >> 4) - 1u);
  const G h3_u32x2 *sp = hs + (unsigned long)srg_c * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa0, wa1, wa2, wn0, wn1, wn2;
  u32x4 rx0, rx1;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define H3R32_FETCH(d0_, d1_, d2_, sb_) \
  do { \
    const G h3_u32x2 *p_ = wp + (unsigned long)(sb_) * 96ul; \
    (d0_) = p_[0]; (d1_) = p_[32]; (d2_) = p_[64]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define H3R32_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(h11_32_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(h11_32_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        h11_32_sw[bf_][k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    h11_32_sx[bf_][t0] = rsx; \
  } while (0)

  H3R32_FETCH(wa0, wa1, wa2, 0u);
  H3R32_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) H3R32_FETCH(wn0, wn1, wn2, sb + 1u);
    const LDSP u8 *lx = h11_32_x[bf];
    const LDSP float *lsw = h11_32_sw[bf], *lsx = h11_32_sx[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      v2i a0, a1;
      h3r32_decode_kl(wa0, wa1, wa2, kl, &a0, &a1);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      {
        const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
        const float dx = lsx[(l & 15u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc0 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
      {
        const u32x4 b = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h);
        const float dx = lsx[((l & 15u) + 16u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc1 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
    }
    if (more) H3R32_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1; wa2 = wn2;
  }
  LDSP f8 *red = (LDSP f8 *)h11_32_x[0];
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
        if (l == 0u) h11_32_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(4u + rg) * 32u + l];
    const u32 t_0 = l & 15u;
    if (t_0 < tn) {
      const float lh0 = lora_b ? ((lhs >> 31) ? h11_32_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
      const float lh1 = lora_b ? ((lhs >> 31) ? h11_32_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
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
#undef H3R32_FETCH
#undef H3R32_STORE
}

/* 11. Coalesced Zero-LDS H3R TRUE DOUBLE-BUFFERED T=17..32 Fused Gate+Up+SwiGLU + wdown lora_a + Optional RHT-32 + Q8! */
KERNEL IE_WPE(8, 12) ie_gemm_h3r32_t32_db_swiglu(const G h3_u32x2 *hw, const G h3_u32x2 *hs, const G u8 *xq, G float *y, G u8 *oq,
                                   u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                   const G float *lora_a, G float *lora_part,
                                   const G float *out_inv_s, u32 out_rht32) {
  const u32 r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, nsb = nb >> 3;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 r_grp = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const u32 wid = r_grp * 2u + kh;
  const G h3_u32x2 *wp = hw + (unsigned long)wid * nsb * 96ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < T ? tk + 16u : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G h3_u32x2 *sp = hs + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;

  h3_u32x2 wa0, wa1, wa2, wn0, wn1, wn2;
  u32x4 rx0, rx1;
  h3_u32x2 rhs = {0u, 0u};
  float rsx = 0.0f;

#define H3R32S_FETCH(d0_, d1_, d2_, sb_) \
  do { \
    const G h3_u32x2 *p_ = wp + (unsigned long)(sb_) * 96ul; \
    (d0_) = p_[0]; (d1_) = p_[32]; (d2_) = p_[64]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rhs = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
  } while (0)
#define H3R32S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(h11_32_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(h11_32_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      const float fd_ = (float)__builtin_bit_cast(f16, (u16)(rhs.x & 0xFFFFu)) * (1.0f / 127.0f); \
      const unsigned long s48_ = ((unsigned long)(rhs.x >> 16)) | (((unsigned long)rhs.y) << 16); \
      _Pragma("unroll") for (u32 k_ = 0u; k_ < 8u; k_++) \
        h11_32_sw[bf_][k_ * 64u + t0] = fd_ * (float)((u32)((s48_ >> (6u * k_)) & 63ul)); \
    } \
    h11_32_sx[bf_][t0] = rsx; \
  } while (0)

  H3R32S_FETCH(wa0, wa1, wa2, 0u);
  H3R32S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) H3R32S_FETCH(wn0, wn1, wn2, sb + 1u);
    const LDSP u8 *lx = h11_32_x[bf];
    const LDSP float *lsw = h11_32_sw[bf], *lsx = h11_32_sx[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      v2i a0, a1;
      h3r32_decode_kl(wa0, wa1, wa2, kl, &a0, &a1);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      {
        const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
        const float dx = lsx[(l & 15u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc0 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
      {
        const u32x4 b = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h);
        const float dx = lsx[((l & 15u) + 16u) * 8u + k];
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        acc1 += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
    }
    if (more) H3R32S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1; wa2 = wn2;
  }
  LDSP f8 *red = (LDSP f8 *)h11_32_x[0];
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
  }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)h11_32_x[1];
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
#undef H3R32S_FETCH
#undef H3R32S_STORE
}
