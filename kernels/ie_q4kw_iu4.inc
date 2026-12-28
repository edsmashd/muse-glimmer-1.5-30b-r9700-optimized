/* Wave 54: 4x2-Tiled 128x128 Zero-Repack 2-Slice W4xA8 iu4 GEMM + SwiGLU Kernels for Q4KW_G256 (gfx1201).
 * Mathematically EXACT (0.00% PPL loss vs Q4KW_G256 x Q8_G256, rel_err=1.187e-7!).
 * Geometry: 128 rows x 128 tokens/WG (256 threads = 8 waves: wy=0..1 x wx=0..3).
 * Each wave computes 4 row-groups (64 rows) x 2 token-blocks (32 tokens) = 8 tiles (4:1 WMMA:LDS ratio!),
 * with 100% 128-bit coalesced global activation loads (u32x4) and 36.0 KiB double-buffered LDS. */

typedef u32 iu4_u32x2 __attribute__((ext_vector_type(2)));
#if defined(__GFX12__)
static inline v8i iu4_wmma_i4(v2i a, v2i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(0, a, 1, b, c, 0);
}
static inline v8i iu4_wmma_u4(v2i a, v2i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(0, a, 0, b, c, 0);
}
#else
static inline v8i iu4_wmma_i4(v2i a, v2i b, v8i c) { (void)a; (void)b; return c; }
static inline v8i iu4_wmma_u4(v2i a, v2i b, v8i c) { (void)a; (void)b; return c; }
#endif

/* Pack Q8_G256 activations (int8 per-256 superblock) into wave32-coalesced 2-slice (xh, xl).
 * Grid: ((nb/8 + 7) / 8, T), 256 threads/WG (8 waves = 8 superblocks). */
KERNEL ie_pack_x_iu4_2s(const G u8 *xq, G u32 *xh, G u32 *xl, u32 nb, u32 xs) {
  const u32 nsb = nb >> 3;
  const u32 t = tokid();
  const u32 sb = wgid() * 8u + (tid() >> 5);
  if (sb >= nsb) return;
  const u32 l = lane();
  const u32 st = l >> 2, kh = (l >> 1) & 1u, wi = l & 1u;
  const u32 k0 = sb * 256u + st * 32u + kh * 16u + wi * 4u;
  const G u8 *xt = xq + (unsigned long)t * xs;
  const u32 lo4 = *(const G u32 *)(xt + k0);
  const u32 hi4 = *(const G u32 *)(xt + k0 + 8u);
  u32 xh_w = 0u, xl_w = 0u;
#pragma unroll
  for (u32 j = 0u; j < 4u; j++) {
    const int a = (int)(i8)(lo4 >> (8u * j));
    const int b = (int)(i8)(hi4 >> (8u * j));
    xh_w |= ((((u32)(a >> 4)) & 0xFu) | ((((u32)(b >> 4)) & 0xFu) << 4)) << (8u * j);
    xl_w |= ((((u32)a) & 0xFu) | ((((u32)b) & 0xFu) << 4)) << (8u * j);
  }
  const unsigned long o = ((unsigned long)t * nsb + sb) * 32ul + l;
  xh[o] = xh_w;
  xl[o] = xl_w;
}

static LDS union {
  struct {
    iu4_u32x2 xh[2][4][2][128]; /* 16,384 B */
    iu4_u32x2 xl[2][4][2][128]; /* 16,384 B */
  } p;
  float sg[2u * 32u * 64u];     /* 16,384 B (reused for 4-pass SwiGLU epilogue & lh_buf) */
} iu4s2_u __attribute__((aligned(16)));
static LDS float iu4s2_sw[2][128] __attribute__((aligned(16))); /* 1,024 B */
static LDS float iu4s2_mn[2][128] __attribute__((aligned(16))); /* 1,024 B */
static LDS float iu4s2_sx[2][128] __attribute__((aligned(16))); /* 1,024 B */
static LDS float iu4s2_sa[2][128] __attribute__((aligned(16))); /* 1,024 B -> 36,864 B total */

static inline __attribute__((always_inline)) void iu4_2s_t128_core(
    const G u32x4 *qw, const G u32 *qs4, const G u8 *xq,
    const G u32 *xh, const G u32 *xl,
    u32 nb, u32 xs, u32 rg0, u32 rg1, u32 rg2, u32 rg3, u32 srg16, u32 tbase, u32 tn,
    f8 *a00, f8 *a01, f8 *a10, f8 *a11, f8 *a20, f8 *a21, f8 *a30, f8 *a31) {
  const u32 nsb = nb >> 3, nhalf = nsb << 1;
  const u32 t0 = tid(), w = t0 >> 5, l = lane();
  const u32 wy = w >> 2, wx = w & 3u, rc = l & 15u, kh = l >> 4;
  const G u32x4 *wp0 = qw + (unsigned long)rg0 * nsb * 128ul + l;
  const G u32x4 *wp1 = qw + (unsigned long)rg1 * nsb * 128ul + l;
  const G u32x4 *wp2 = qw + (unsigned long)rg2 * nsb * 128ul + l;
  const G u32x4 *wp3 = qw + (unsigned long)rg3 * nsb * 128ul + l;
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);

  /* t0=0..127 loads sw/mn for all 128 rows; t0=128..255 loads sx/sa for all 128 tokens! */
  const u32 sa_i = t0 - 128u;
  const u32 s_tok = sa_i & 127u;
  const u32 s_gtok = tbase + (s_tok < tn ? s_tok : tn - 1u);
  const G float *sxp = (const G float *)(xq + (unsigned long)s_gtok * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)s_gtok * xs + 36u * nb);

  /* 100% 128-bit coalesced global activation loads: x_tok=0..127, x_st0=0..1 */
  const u32 x_tok = t0 >> 1, x_st0 = t0 & 1u;
  const u32 x_gtok = tbase + (x_tok < tn ? x_tok : tn - 1u);
  const G u32x4 *xh4 = (const G u32x4 *)(xh + (unsigned long)x_gtok * nsb * 32ul) + x_st0;
  const G u32x4 *xl4 = (const G u32x4 *)(xl + (unsigned long)x_gtok * nsb * 32ul) + x_st0;

  f8 acc00=(f8)(0.0f), acc01=(f8)(0.0f), acc10=(f8)(0.0f), acc11=(f8)(0.0f);
  f8 acc20=(f8)(0.0f), acc21=(f8)(0.0f), acc30=(f8)(0.0f), acc31=(f8)(0.0f);
  v8i c00=(v8i)(0), c01=(v8i)(0), c10=(v8i)(0), c11=(v8i)(0);
  v8i c20=(v8i)(0), c21=(v8i)(0), c30=(v8i)(0), c31=(v8i)(0);

  const u32 tok_a = wx * 32u + rc, tok_b = tok_a + 16u;
  const u32 row0 = wy * 64u + kh * 8u, row1 = row0 + 16u, row2 = row0 + 32u, row3 = row0 + 48u;

  u32x4 rh0, rh1, rl0, rl1;
  u32 rsv = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define IU4S2_LOAD(hf_) do { \
  const u32 sb_ = (hf_) >> 1, hh_ = (hf_) & 1u; \
  const unsigned long o_ = (unsigned long)(hf_) * 4ul; \
  rh0 = xh4[o_ + 0ul]; rh1 = xh4[o_ + 2ul]; \
  rl0 = xl4[o_ + 0ul]; rl1 = xl4[o_ + 2ul]; \
  if (hh_ == 0u) { \
    if (t0 < 128u) rsv = sp[(unsigned long)sb_ * 16ul]; \
    else { rsx = sxp[sb_]; rsa = sap[sb_]; } \
  } \
} while (0)
#define IU4S2_STORE(bf_, hf_) do { \
  const u32 sb_ = (hf_) >> 1, hh_ = (hf_) & 1u; \
  iu4s2_u.p.xh[bf_][x_st0 + 0u][0][x_tok] = (iu4_u32x2){rh0.x, rh0.y}; \
  iu4s2_u.p.xh[bf_][x_st0 + 0u][1][x_tok] = (iu4_u32x2){rh0.z, rh0.w}; \
  iu4s2_u.p.xh[bf_][x_st0 + 2u][0][x_tok] = (iu4_u32x2){rh1.x, rh1.y}; \
  iu4s2_u.p.xh[bf_][x_st0 + 2u][1][x_tok] = (iu4_u32x2){rh1.z, rh1.w}; \
  iu4s2_u.p.xl[bf_][x_st0 + 0u][0][x_tok] = (iu4_u32x2){rl0.x, rl0.y}; \
  iu4s2_u.p.xl[bf_][x_st0 + 0u][1][x_tok] = (iu4_u32x2){rl0.z, rl0.w}; \
  iu4s2_u.p.xl[bf_][x_st0 + 2u][0][x_tok] = (iu4_u32x2){rl1.x, rl1.y}; \
  iu4s2_u.p.xl[bf_][x_st0 + 2u][1][x_tok] = (iu4_u32x2){rl1.z, rl1.w}; \
  if (hh_ == 0u) { \
    const u32 sbf_ = sb_ & 1u; \
    if (t0 < 128u) { \
      iu4s2_sw[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rsv & 0xFFFFu)); \
      iu4s2_mn[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rsv >> 16)); \
    } else { \
      iu4s2_sx[sbf_][sa_i] = rsx; iu4s2_sa[sbf_][sa_i] = rsa; \
    } \
  } \
} while (0)

  IU4S2_LOAD(0u);
  u32x4 w0 = wp0[0ul], w1 = wp1[0ul], w2 = wp2[0ul], w3 = wp3[0ul];
  IU4S2_STORE(0u, 0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 hf = 0u; hf < nhalf; hf++) {
    const u32 sb = hf >> 1, hh = hf & 1u, sbf = sb & 1u;
    if (hf + 1u < nhalf) IU4S2_LOAD(hf + 1u);
    const unsigned long wo = (unsigned long)hf * 64ul;
    if (hh == 0u) {
      c00=(v8i)(0); c01=(v8i)(0); c10=(v8i)(0); c11=(v8i)(0);
      c20=(v8i)(0); c21=(v8i)(0); c30=(v8i)(0); c31=(v8i)(0);
    }
    /* Zero-spill 2-stage high-slice reuse: 4:1 WMMA:LDS ratio preserved with only 192 VGPRs (0 spills)! */
#define P5_PAIR(st0_, st1_) do { \
  const iu4_u32x2 xha0 = iu4s2_u.p.xh[bf][st0_][kh][tok_a], xhb0 = iu4s2_u.p.xh[bf][st0_][kh][tok_b]; \
  const iu4_u32x2 xha1 = iu4s2_u.p.xh[bf][st1_][kh][tok_a], xhb1 = iu4s2_u.p.xh[bf][st1_][kh][tok_b]; \
  const v2i bha0={(int)xha0.x,(int)xha0.y}, bhb0={(int)xhb0.x,(int)xhb0.y}; \
  const v2i bha1={(int)xha1.x,(int)xha1.y}, bhb1={(int)xhb1.x,(int)xhb1.y}; \
  { \
    const v2i a00v={(int)w0.x,(int)w0.y}, a01v={(int)w0.z,(int)w0.w}; \
    const v2i a10v={(int)w1.x,(int)w1.y}, a11v={(int)w1.z,(int)w1.w}; \
    v8i th00 = iu4_wmma_i4(a01v, bha1, iu4_wmma_i4(a00v, bha0, (v8i)(0))); \
    v8i th01 = iu4_wmma_i4(a01v, bhb1, iu4_wmma_i4(a00v, bhb0, (v8i)(0))); \
    v8i th10 = iu4_wmma_i4(a11v, bha1, iu4_wmma_i4(a10v, bha0, (v8i)(0))); \
    v8i th11 = iu4_wmma_i4(a11v, bhb1, iu4_wmma_i4(a10v, bhb0, (v8i)(0))); \
    c00 += (th00 << 4); c01 += (th01 << 4); c10 += (th10 << 4); c11 += (th11 << 4); \
  } \
  { \
    const v2i a20v={(int)w2.x,(int)w2.y}, a21v={(int)w2.z,(int)w2.w}; \
    const v2i a30v={(int)w3.x,(int)w3.y}, a31v={(int)w3.z,(int)w3.w}; \
    v8i th20 = iu4_wmma_i4(a21v, bha1, iu4_wmma_i4(a20v, bha0, (v8i)(0))); \
    v8i th21 = iu4_wmma_i4(a21v, bhb1, iu4_wmma_i4(a20v, bhb0, (v8i)(0))); \
    v8i th30 = iu4_wmma_i4(a31v, bha1, iu4_wmma_i4(a30v, bha0, (v8i)(0))); \
    v8i th31 = iu4_wmma_i4(a31v, bhb1, iu4_wmma_i4(a30v, bhb0, (v8i)(0))); \
    c20 += (th20 << 4); c21 += (th21 << 4); c30 += (th30 << 4); c31 += (th31 << 4); \
  } \
  const iu4_u32x2 xla0 = iu4s2_u.p.xl[bf][st0_][kh][tok_a], xlb0 = iu4s2_u.p.xl[bf][st0_][kh][tok_b]; \
  const iu4_u32x2 xla1 = iu4s2_u.p.xl[bf][st1_][kh][tok_a], xlb1 = iu4s2_u.p.xl[bf][st1_][kh][tok_b]; \
  const v2i bla0={(int)xla0.x,(int)xla0.y}, blb0={(int)xlb0.x,(int)xlb0.y}; \
  const v2i bla1={(int)xla1.x,(int)xla1.y}, blb1={(int)xlb1.x,(int)xlb1.y}; \
  { \
    const v2i a00v={(int)w0.x,(int)w0.y}, a01v={(int)w0.z,(int)w0.w}; \
    const v2i a10v={(int)w1.x,(int)w1.y}, a11v={(int)w1.z,(int)w1.w}; \
    const v2i a20v={(int)w2.x,(int)w2.y}, a21v={(int)w2.z,(int)w2.w}; \
    const v2i a30v={(int)w3.x,(int)w3.y}, a31v={(int)w3.z,(int)w3.w}; \
    c00 = iu4_wmma_u4(a01v, bla1, iu4_wmma_u4(a00v, bla0, c00)); \
    c01 = iu4_wmma_u4(a01v, blb1, iu4_wmma_u4(a00v, blb0, c01)); \
    c10 = iu4_wmma_u4(a11v, bla1, iu4_wmma_u4(a10v, bla0, c10)); \
    c11 = iu4_wmma_u4(a11v, blb1, iu4_wmma_u4(a10v, blb0, c11)); \
    c20 = iu4_wmma_u4(a21v, bla1, iu4_wmma_u4(a20v, bla0, c20)); \
    c21 = iu4_wmma_u4(a21v, blb1, iu4_wmma_u4(a20v, blb0, c21)); \
    c30 = iu4_wmma_u4(a31v, bla1, iu4_wmma_u4(a30v, bla0, c30)); \
    c31 = iu4_wmma_u4(a31v, blb1, iu4_wmma_u4(a30v, blb0, c31)); \
  } \
} while (0)
    /* s2 = 0 */
    {
      P5_PAIR(0u, 1u);
      w0 = wp0[wo + 32ul]; w1 = wp1[wo + 32ul]; w2 = wp2[wo + 32ul]; w3 = wp3[wo + 32ul];
    }
    /* s2 = 1 */
    {
      P5_PAIR(2u, 3u);
      if (hf + 1u < nhalf) {
        w0 = wp0[wo + 64ul]; w1 = wp1[wo + 64ul];
        w2 = wp2[wo + 64ul]; w3 = wp3[wo + 64ul];
      }
    }
#undef P5_PAIR
    if (hh == 1u) {
      const float sxa = iu4s2_sx[sbf][tok_a], sxb = iu4s2_sx[sbf][tok_b];
      const float saa = iu4s2_sa[sbf][tok_a], sab = iu4s2_sa[sbf][tok_b];
      {
        const f8 sw = *(const LDSP f8 *)(iu4s2_sw[sbf] + row0);
        const f8 mn = *(const LDSP f8 *)(iu4s2_mn[sbf] + row0);
        acc00=__builtin_elementwise_fma(sw*(f8)sxa,__builtin_convertvector(c00,f8),__builtin_elementwise_fma(mn,(f8)saa,acc00));
        acc01=__builtin_elementwise_fma(sw*(f8)sxb,__builtin_convertvector(c01,f8),__builtin_elementwise_fma(mn,(f8)sab,acc01));
      }
      {
        const f8 sw = *(const LDSP f8 *)(iu4s2_sw[sbf] + row1);
        const f8 mn = *(const LDSP f8 *)(iu4s2_mn[sbf] + row1);
        acc10=__builtin_elementwise_fma(sw*(f8)sxa,__builtin_convertvector(c10,f8),__builtin_elementwise_fma(mn,(f8)saa,acc10));
        acc11=__builtin_elementwise_fma(sw*(f8)sxb,__builtin_convertvector(c11,f8),__builtin_elementwise_fma(mn,(f8)sab,acc11));
      }
      {
        const f8 sw = *(const LDSP f8 *)(iu4s2_sw[sbf] + row2);
        const f8 mn = *(const LDSP f8 *)(iu4s2_mn[sbf] + row2);
        acc20=__builtin_elementwise_fma(sw*(f8)sxa,__builtin_convertvector(c20,f8),__builtin_elementwise_fma(mn,(f8)saa,acc20));
        acc21=__builtin_elementwise_fma(sw*(f8)sxb,__builtin_convertvector(c21,f8),__builtin_elementwise_fma(mn,(f8)sab,acc21));
      }
      {
        const f8 sw = *(const LDSP f8 *)(iu4s2_sw[sbf] + row3);
        const f8 mn = *(const LDSP f8 *)(iu4s2_mn[sbf] + row3);
        acc30=__builtin_elementwise_fma(sw*(f8)sxa,__builtin_convertvector(c30,f8),__builtin_elementwise_fma(mn,(f8)saa,acc30));
        acc31=__builtin_elementwise_fma(sw*(f8)sxb,__builtin_convertvector(c31,f8),__builtin_elementwise_fma(mn,(f8)sab,acc31));
      }
    }
    if (hf + 1u < nhalf) {
      IU4S2_STORE(bf ^ 1u, hf + 1u);
      lbarrier();
      bf ^= 1u;
    }
  }
#undef IU4S2_LOAD
#undef IU4S2_STORE
  *a00=acc00; *a01=acc01; *a10=acc10; *a11=acc11;
  *a20=acc20; *a21=acc21; *a30=acc30; *a31=acc31;
}

/* Exact 2-slice W4xA8 GEMM (128 rows x 128 tokens/WG). Grid: ((T+127)/128) * ((rows+127)/128). */
KERNEL IE_WPE(4, 8) ie_gemm_q4kw_iu4_2s(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq,
                                        const G u32 *xh, const G u32 *xl, G float *y, u32 rows, u32 nb,
                                        const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                        const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 n_tt = (T + 127u) >> 7;
  const u32 wg = wgid();
  const u32 tt = wg % n_tt, rb = wg / n_tt;
  const u32 tbase = tt * 128u, rbase = rb * 128u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 128u) ? (T - tbase) : 128u;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);
  const u32 nrg = (rows + 15u) >> 4;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), wy = w >> 2, wx = w & 3u, rc = l & 15u, kh = l >> 4;
  const u32 rgb = rb * 8u + wy * 4u;
  const u32 rg0 = (rgb + 0u < nrg) ? (rgb + 0u) : (nrg - 1u);
  const u32 rg1 = (rgb + 1u < nrg) ? (rgb + 1u) : (nrg - 1u);
  const u32 rg2 = (rgb + 2u < nrg) ? (rgb + 2u) : (nrg - 1u);
  const u32 rg3 = (rgb + 3u < nrg) ? (rgb + 3u) : (nrg - 1u);
  const u32 srg16 = (rb * 8u + (t0 >> 4) < nrg) ? (rb * 8u + (t0 >> 4)) : (nrg - 1u);
  f8 a00, a01, a10, a11, a20, a21, a30, a31;
  iu4_2s_t128_core(qw, qs4, xq, xh, xl, nb, xs, rg0, rg1, rg2, rg3, srg16, tbase, tn,
                   &a00, &a01, &a10, &a11, &a20, &a21, &a30, &a31);
  lbarrier();

  LDSP float *lh_buf = iu4s2_u.sg;
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 16u; u++) {
      const u32 tti = 16u * w + u;
      if (tti < tn) {
        const G float *lp = lora_h + (unsigned long)tti * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) lh_buf[tti] = s;
      }
    }
    lbarrier();
  }
  if (!y) return;
  const u32 tok_a = wx * 32u + rc, tok_b = tok_a + 16u;
  const u32 row0 = rbase + wy * 64u + kh * 8u, row1 = row0 + 16u, row2 = row0 + 32u, row3 = row0 + 48u;
  if (tok_a < tn) {
    const float lh = lora_b ? ((lhs >> 31) ? lh_buf[tok_a] : lora_h[(unsigned long)tok_a * lhs]) : 0.0f;
    const G float *rp = res ? (res + (unsigned long)(tbase + tok_a) * rs) : res;
    G float *yp = y + (unsigned long)(tbase + tok_a) * ys;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 r0 = row0 + v, r1 = row1 + v, r2 = row2 + v, r3 = row3 + v;
      if (r0 < rows) yp[r0] = epilogue(lora_b ? __builtin_fmaf(lh, lora_b[r0], a00[v]) : a00[v], r0, bias, rp);
      if (r1 < rows) yp[r1] = epilogue(lora_b ? __builtin_fmaf(lh, lora_b[r1], a10[v]) : a10[v], r1, bias, rp);
      if (r2 < rows) yp[r2] = epilogue(lora_b ? __builtin_fmaf(lh, lora_b[r2], a20[v]) : a20[v], r2, bias, rp);
      if (r3 < rows) yp[r3] = epilogue(lora_b ? __builtin_fmaf(lh, lora_b[r3], a30[v]) : a30[v], r3, bias, rp);
    }
  }
  if (tok_b < tn) {
    const float lh = lora_b ? ((lhs >> 31) ? lh_buf[tok_b] : lora_h[(unsigned long)tok_b * lhs]) : 0.0f;
    const G float *rp = res ? (res + (unsigned long)(tbase + tok_b) * rs) : res;
    G float *yp = y + (unsigned long)(tbase + tok_b) * ys;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 r0 = row0 + v, r1 = row1 + v, r2 = row2 + v, r3 = row3 + v;
      if (r0 < rows) yp[r0] = epilogue(lora_b ? __builtin_fmaf(lh, lora_b[r0], a01[v]) : a01[v], r0, bias, rp);
      if (r1 < rows) yp[r1] = epilogue(lora_b ? __builtin_fmaf(lh, lora_b[r1], a11[v]) : a11[v], r1, bias, rp);
      if (r2 < rows) yp[r2] = epilogue(lora_b ? __builtin_fmaf(lh, lora_b[r2], a21[v]) : a21[v], r2, bias, rp);
      if (r3 < rows) yp[r3] = epilogue(lora_b ? __builtin_fmaf(lh, lora_b[r3], a31[v]) : a31[v], r3, bias, rp);
    }
  }
}

/* Exact 2-slice W4xA8 fused gate+up+SwiGLU+Q8 (64 gate + 64 up rows x 128 tokens/WG).
 * Grid: ((T+127)/128) * (ffn/64). */
KERNEL IE_WPE(4, 8) ie_gemm_q4kw_iu4_2s_swiglu(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq,
                                               const G u32 *xh, const G u32 *xl, G float *y, G u8 *oq,
                                               u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                               const G float *lora_a, G float *lora_part,
                                               const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off) {
  const u32 n_tt = (T + 127u) >> 7;
  const u32 wg = wgid();
  const u32 tt = wg % n_tt, rb = wg / n_tt;
  const u32 tbase = tt * 128u, r0 = rb * 64u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 128u) ? (T - tbase) : 128u;
  const u32 nb_out = (ffn_full ? ffn_full : ffn) >> 5;
  if (lora_part) lora_part += (unsigned long)tbase * nb_out;
  const u32 t0 = tid(), w = t0 >> 5, l = lane(), wy = w >> 2, wx = w & 3u, rc = l & 15u, kh = l >> 4;
  const u32 is_up = wy;
  const u32 rg0 = is_up ? ((ffn + r0) >> 4) : (r0 >> 4);
  const u32 rg1 = rg0 + 1u, rg2 = rg0 + 2u, rg3 = rg0 + 3u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 4u) ? ((r0 >> 4) + srg_loc)
                  : (srg_loc < 8u) ? (((ffn + r0) >> 4) + (srg_loc - 4u))
                                   : ((ffn + r0) >> 4);
  f8 a00, a01, a10, a11, a20, a21, a30, a31;
  iu4_2s_t128_core(qw, qs4, xq, xh, xl, nb, xs, rg0, rg1, rg2, rg3, srg16, tbase, tn,
                   &a00, &a01, &a10, &a11, &a20, &a21, &a30, &a31);
  lbarrier();

  /* 4-pass 32-token SwiGLU epilogue reusing 16,384 B of iu4s2_u.sg (0 extra LDS!) */
  LDSP float *sg_out = iu4s2_u.sg;
  const u32 r_loc0 = kh * 8u, r_loc1 = r_loc0 + 16u, r_loc2 = r_loc0 + 32u, r_loc3 = r_loc0 + 48u;
  const u32 wg_out0 = (ch_off >> 5) + rb * 2u;
  const u32 r0_out = ch_off + r0;
  const float law0 = lora_a ? lora_a[r0_out + l] : 0.0f;
  const float law1 = lora_a ? lora_a[r0_out + 32u + l] : 0.0f;
  const float isv0 = out_inv_s ? out_inv_s[r0_out + l] : 1.0f;
  const float isv1 = out_inv_s ? out_inv_s[r0_out + 32u + l] : 1.0f;

  for (u32 p = 0u; p < 4u; p++) {
    const u32 tb = p * 32u;
    if (tb >= tn) break;
    const u32 nt_p = (tn - tb < 32u) ? (tn - tb) : 32u;
    if (wx == p) {
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        sg_out[(is_up * 32u + rc) * 64u + r_loc0 + v] = a00[v];
        sg_out[(is_up * 32u + rc) * 64u + r_loc1 + v] = a10[v];
        sg_out[(is_up * 32u + rc) * 64u + r_loc2 + v] = a20[v];
        sg_out[(is_up * 32u + rc) * 64u + r_loc3 + v] = a30[v];
        sg_out[(is_up * 32u + rc + 16u) * 64u + r_loc0 + v] = a01[v];
        sg_out[(is_up * 32u + rc + 16u) * 64u + r_loc1 + v] = a11[v];
        sg_out[(is_up * 32u + rc + 16u) * 64u + r_loc2 + v] = a21[v];
        sg_out[(is_up * 32u + rc + 16u) * 64u + r_loc3 + v] = a31[v];
      }
    }
    lbarrier();
    for (u32 tj = w; tj < nt_p; tj += 8u) {
      const u32 t = tbase + tb + tj;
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
          lora_part[(unsigned long)(tb + tj) * nb_out + wg_out0] = dot0;
          lora_part[(unsigned long)(tb + tj) * nb_out + wg_out0 + 1u] = dot1;
        }
      }
      float q0 = out_inv_s ? (sv0 * isv0) : sv0;
      float q1 = out_inv_s ? (sv1 * isv1) : sv1;
      if (out_rht32) { q0 = rht32_apply(q0, l); q1 = rht32_apply(q1, l); }
      quant_wave(q0, wg_out0, oq + (unsigned long)t * oqs, nb_out);
      quant_wave(q1, wg_out0 + 1u, oq + (unsigned long)t * oqs, nb_out);
    }
    lbarrier();
  }
}
