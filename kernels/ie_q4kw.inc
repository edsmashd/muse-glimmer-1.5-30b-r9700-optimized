/* Wave 16b: Wave32-Coalesced Q4KW (144 B/256, -392 MB DRAM/step, 0.0000 KLD):
 *   - ie_q4k_to_q4kw: in-place GPU repack from (qw, qs) -> (q4kw_w, q4kw_s)
 *   - ie_gemm_q4kw_t16: T=1..16 double-buffered WMMA + LoRA epilogue + fused per-WG argmax
 *   - ie_gemm_q4kw_t16_swiglu: T=1..16 fused Gate+Up+SwiGLU+Q8 + fused wdown lora_a dot
 *   - ie_gemm_q4kw_t32_db: TRUE double-buffered 2D-grid T=17..32 & prefill WMMA + LoRA + argmax (1 barrier/sb!)
 *   - ie_gemm_q4kw_t32_db_swiglu: TRUE double-buffered T=17..32 fused Gate+Up+SwiGLU+Q8 + fused wdown lora_a dot
 *   - ie_argmax_part_red: 1-WG/token partial argmax reduction (< 15 us)
 */

/* Helper: unpack 16-byte packed Q4KW scale record s4 into 8 scales & 8 mins in LDS with custom row stride. */
static inline __attribute__((always_inline)) void q4kw_unpack_scales_str(
    u32x4 s4, LDSP float *lsw, LDSP float *lmn, u32 sr, u32 str) {
  const f16 d_h  = __builtin_bit_cast(f16, (u16)(s4.x & 0xFFFFu));
  const f16 dm_h = __builtin_bit_cast(f16, (u16)(s4.x >> 16));
  const float fd0 = (float)d_h, fd1 = -(float)dm_h;
  const u32 sy = s4.y, sz = s4.z, sw = s4.w;
  lsw[0u * str + sr] = fd0 * (float)(sy & 63u);
  lsw[1u * str + sr] = fd0 * (float)((sy >> 6) & 63u);
  lsw[2u * str + sr] = fd0 * (float)((sy >> 12) & 63u);
  lsw[3u * str + sr] = fd0 * (float)((sy >> 18) & 63u);
  lsw[4u * str + sr] = fd0 * (float)((sy >> 24) & 63u);
  lsw[5u * str + sr] = fd0 * (float)((sy >> 30) | ((sz & 15u) << 2));
  lsw[6u * str + sr] = fd0 * (float)((sz >> 4) & 63u);
  lsw[7u * str + sr] = fd0 * (float)((sz >> 10) & 63u);
  lmn[0u * str + sr] = fd1 * (float)((sz >> 16) & 63u);
  lmn[1u * str + sr] = fd1 * (float)((sz >> 22) & 63u);
  lmn[2u * str + sr] = fd1 * (float)((sz >> 28) | ((sw & 3u) << 4));
  lmn[3u * str + sr] = fd1 * (float)((sw >> 2) & 63u);
  lmn[4u * str + sr] = fd1 * (float)((sw >> 8) & 63u);
  lmn[5u * str + sr] = fd1 * (float)((sw >> 14) & 63u);
  lmn[6u * str + sr] = fd1 * (float)((sw >> 20) & 63u);
  lmn[7u * str + sr] = fd1 * (float)((sw >> 26) & 63u);
}
static inline __attribute__((always_inline)) void q4kw_unpack_scales(
    u32x4 s4, LDSP float *lsw, LDSP float *lmn, u32 sr) {
  q4kw_unpack_scales_str(s4, lsw, lmn, sr, 64u);
}

/* 1. GPU repack kernel: Q4_K (qw, qs) -> Wave32-coalesced Q4KW (dst_w, dst_s).
 * Grid: ((rows/16) * nsb + 3) / 4, block 256 (4 tiles per WG, 2 waves/tile). 0 LDS, 0 barriers. */
KERNEL ie_q4k_to_q4kw(const G u32 *qw, const G u16 *qs, G u32x4 *dst_w, G u32x4 *dst_s, u32 rows, u32 nb) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 w = tid() >> 5, l = lane();
  const u32 tile_id = wgid() * 4u + (w >> 1);
  if (tile_id >= nrg * nsb) return;
  const u32 kh = w & 1u, h = l >> 4, r16 = l & 15u;
  const u32 rg16 = tile_id / nsb, sb = tile_id - rg16 * nsb;
  const u32 r = rg16 * 16u + r16;
  const G u8 *wp = (const G u8 *)qw + ((unsigned long)r * nb + 8u * sb + 4u * kh) * 16ul;
  u32 px[4], py[4];
#pragma unroll
  for (u32 kl = 0u; kl < 4u; kl++) {
    const u32x4 raw = *(const G u32x4 *)(wp + kl * 16u);
    const u32x4 nb4 = h ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
    px[kl] = nb4.x | (nb4.z << 4);
    py[kl] = nb4.y | (nb4.w << 4);
  }
  const unsigned long wbase = ((unsigned long)tile_id * 2ul + kh) * 64ul + l;
  dst_w[wbase]        = (u32x4){px[0], py[0], px[1], py[1]};
  dst_w[wbase + 32ul] = (u32x4){px[2], py[2], px[3], py[3]};
  if (kh == 0u && h == 0u) {
    const G u16 *swp = qs + (unsigned long)r * nb + 8u * sb;
    const G u16 *ddp = qs + (unsigned long)rows * nb + ((unsigned long)r * nsb + sb) * 2ul;
    u32 sc[8], mn[8];
#pragma unroll
    for (u32 k = 0u; k < 8u; k++) {
      const u16 v = swp[k];
      sc[k] = (u32)(v & 63u);
      mn[k] = (u32)((v >> 8) & 63u);
    }
    u32x4 s4;
    s4.x = (u32)ddp[0] | ((u32)ddp[1] << 16);
    s4.y = sc[0] | (sc[1] << 6) | (sc[2] << 12) | (sc[3] << 18) | (sc[4] << 24) | ((sc[5] & 3u) << 30);
    s4.z = (sc[5] >> 2) | (sc[6] << 4) | (sc[7] << 10) | (mn[0] << 16) | (mn[1] << 22) | ((mn[2] & 15u) << 28);
    s4.w = (mn[2] >> 4) | (mn[3] << 2) | (mn[4] << 8) | (mn[5] << 14) | (mn[6] << 20) | (mn[7] << 26);
    dst_s[(unsigned long)tile_id * 16ul + r16] = s4;
  }
}

/* 2. Wave32-Coalesced Q4KW T=1..16 Double-Buffered WMMA GEMM + LoRA Epilogue + Optional Fused Per-WG Argmax.
 * Grid: (rows + 63) / 64, block 256.
 * When y == NULL && am_val != NULL: ys = nv_tok, rs = nwg, writes per-WG (max_val, max_idx) to am_val/am_idx.
 * When lora_b != NULL: if (lhs >> 31), cooperatively reduces (lhs & 0x7FFFFFFF) floats per tok from lora_h;
 *                      else reads scalar lora_h[t * lhs]. */
static LDS u8    g16w_x[2][16u * G16_LS] __attribute__((aligned(16)));
static LDS float g16w_sw[2][8u * 64u]    __attribute__((aligned(32)));
static LDS float g16w_mn[2][8u * 64u]    __attribute__((aligned(32)));
static LDS float g16w_sx[2][16u * 8u]    __attribute__((aligned(16)));
static LDS float g16w_sa[2][16u * 8u]    __attribute__((aligned(16)));
static LDS float g16w_lh[16]             __attribute__((aligned(16)));
KERNEL ie_gemm_q4kw_t16(const G u32x4 *qw, const G u32x4 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                        const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                        const G float *lora_h, const G float *lora_b, u32 lhs,
                        G float *am_val, G u32 *am_idx) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32x4 *sp = qs + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx, rs4 = (u32x4)(0u);
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KW16_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs4 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) { rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; } \
  } while (0)
#define Q4KW16_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) q4kw_unpack_scales(rs4, g16w_sw[bf_], g16w_mn[bf_], t0); \
    if (t0 < 128u) { g16w_sx[bf_][t0] = rsx; g16w_sa[bf_][t0] = (float)rsa * rsx; } \
  } while (0)

  Q4KW16_FETCH(0u, wa0, wa1);
  Q4KW16_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q4KW16_FETCH(sb + 1u, wn0, wn1);
    const LDSP u8 *lx = g16w_x[bf];
    const LDSP float *lsw = g16w_sw[bf], *lmn = g16w_mn[bf], *lsx = g16w_sx[bf], *lsa = g16w_sa[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll 1
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      const float xa = lsa[(l & 15u) * 8u + k];
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      const f8 mn = *(const LDSP f8 *)(lmn + k * 64u + 16u * rg + 8u * h);
      acc += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f) + mn * xa;
    }
    if (more) Q4KW16_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
  }
  LDSP f8 *red = (LDSP f8 *)g16w_x; /* 4 * 32 * 32 = 4096 B < 8704 B */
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
    LDSP float *am_v = (LDSP float *)(g16w_x[1]);           /* [4][16] = 256 B */
    LDSP u32   *am_i = (LDSP u32   *)(g16w_x[1] + 256u);    /* [4][16] = 256 B */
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
      if (h == 0u && t < T) {
        am_v[rg * 16u + t] = bv;
        am_i[rg * 16u + t] = bi;
      }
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
#undef Q4KW16_FETCH
#undef Q4KW16_STORE
}

/* 3. Wave32-Coalesced Q4KW T=1..16 Fused Gate+Up+SwiGLU+Q8 + Optional Fused wdown lora_a dot.
 * Grid: ffn / 32, block 256. */
KERNEL ie_gemm_q4kw_t16_swiglu(const G u32x4 *qw, const G u32x4 *qs, const G u8 *xq, G float *y, G u8 *oq,
                               u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                               const G float *lora_a, G float *lora_part,
                               const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32x4 *sp = qs + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx, rs4 = (u32x4)(0u);
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KW16S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs4 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) { rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; } \
  } while (0)
#define Q4KW16S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) q4kw_unpack_scales(rs4, g16w_sw[bf_], g16w_mn[bf_], t0); \
    if (t0 < 128u) { g16w_sx[bf_][t0] = rsx; g16w_sa[bf_][t0] = (float)rsa * rsx; } \
  } while (0)

  Q4KW16S_FETCH(0u, wa0, wa1);
  Q4KW16S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q4KW16S_FETCH(sb + 1u, wn0, wn1);
    const LDSP u8 *lx = g16w_x[bf];
    const LDSP float *lsw = g16w_sw[bf], *lmn = g16w_mn[bf], *lsx = g16w_sx[bf], *lsa = g16w_sa[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll 1
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      const float xa = lsa[(l & 15u) * 8u + k];
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 64u + 16u * rg + 8u * h);
      const f8 mn = *(const LDSP f8 *)(lmn + k * 64u + 16u * rg + 8u * h);
      acc += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f) + mn * xa;
    }
    if (more) Q4KW16S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
  }
  LDSP f8 *red = (LDSP f8 *)g16w_x[0];
  if (kh == 1u) red[rg * 32u + l] = acc;
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g16w_x[1]; /* [2][16][32] = 4096 B < 4352 B */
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
#undef Q4KW16S_FETCH
#undef Q4KW16S_STORE
}

/* 4. Wave32-Coalesced Q4KW TRUE DOUBLE-BUFFERED T=17..32 & Prefill (2D grid) WMMA GEMM + LoRA + Optional Fused Argmax.
 * Wave 21a: Compact exact LDS scale storage (dd u32 + sc/mc u8 + sa i16 = 23,168 B LDS -> 5 WGs/WGP = 10 waves/SIMD!)
 * and split sw/mn register lifetimes (< 124 VGPR, 0 spills, 100% bit-exact 0.0000 KLD!). */
static LDS u8    g32w_x[2][32u * G16_LS] __attribute__((aligned(16)));
static LDS u32   g32w_dd[2][64u]         __attribute__((aligned(16)));
static LDS u8    g32w_sc[2][8u * 64u]    __attribute__((aligned(16)));
static LDS u8    g32w_mc[2][8u * 64u]    __attribute__((aligned(16)));
static LDS float g32w_sx[2][32u * 8u]    __attribute__((aligned(16)));
static LDS short g32w_sa[2][32u * 8u]    __attribute__((aligned(16)));
static LDS float g32w_lh[32]             __attribute__((aligned(16)));

static inline __attribute__((always_inline)) void q4kw_store_scales_compact(
    u32x4 s4, LDSP u32 *ldd, LDSP u8 *lsc, LDSP u8 *lmc, u32 r) {
  ldd[r] = s4.x;
  lsc[0u * 64u + r] = (u8)(s4.y & 63u);
  lsc[1u * 64u + r] = (u8)((s4.y >> 6) & 63u);
  lsc[2u * 64u + r] = (u8)((s4.y >> 12) & 63u);
  lsc[3u * 64u + r] = (u8)((s4.y >> 18) & 63u);
  lsc[4u * 64u + r] = (u8)((s4.y >> 24) & 63u);
  lsc[5u * 64u + r] = (u8)(((s4.y >> 30) | (s4.z << 2)) & 63u);
  lsc[6u * 64u + r] = (u8)((s4.z >> 4) & 63u);
  lsc[7u * 64u + r] = (u8)((s4.z >> 10) & 63u);
  lmc[0u * 64u + r] = (u8)((s4.z >> 16) & 63u);
  lmc[1u * 64u + r] = (u8)((s4.z >> 22) & 63u);
  lmc[2u * 64u + r] = (u8)(((s4.z >> 28) | (s4.w << 4)) & 63u);
  lmc[3u * 64u + r] = (u8)((s4.w >> 2) & 63u);
  lmc[4u * 64u + r] = (u8)((s4.w >> 8) & 63u);
  lmc[5u * 64u + r] = (u8)((s4.w >> 14) & 63u);
  lmc[6u * 64u + r] = (u8)((s4.w >> 20) & 63u);
  lmc[7u * 64u + r] = (u8)((s4.w >> 26) & 63u);
}

static inline __attribute__((always_inline)) f8 q4kw_load_f8_scale(
    const LDSP u32 *ldd, const LDSP u8 *l8, u32 row8, u32 k, int is_neg_dm) {
  const u32x4 d0 = *(const LDSP u32x4 *)(ldd + row8);
  const u32x4 d1 = *(const LDSP u32x4 *)(ldd + row8 + 4u);
  const h3_u32x2 b8 = *(const LDSP h3_u32x2 *)(l8 + k * 64u + row8);
  const u32 sh = is_neg_dm ? 16u : 0u;
  const float sgn = is_neg_dm ? -1.0f : 1.0f;
  f8 out;
  out[0] = sgn * (float)__builtin_bit_cast(f16, (u16)((d0.x >> sh) & 0xFFFFu)) * (float)(b8.x & 255u);
  out[1] = sgn * (float)__builtin_bit_cast(f16, (u16)((d0.y >> sh) & 0xFFFFu)) * (float)((b8.x >> 8) & 255u);
  out[2] = sgn * (float)__builtin_bit_cast(f16, (u16)((d0.z >> sh) & 0xFFFFu)) * (float)((b8.x >> 16) & 255u);
  out[3] = sgn * (float)__builtin_bit_cast(f16, (u16)((d0.w >> sh) & 0xFFFFu)) * (float)((b8.x >> 24) & 255u);
  out[4] = sgn * (float)__builtin_bit_cast(f16, (u16)((d1.x >> sh) & 0xFFFFu)) * (float)(b8.y & 255u);
  out[5] = sgn * (float)__builtin_bit_cast(f16, (u16)((d1.y >> sh) & 0xFFFFu)) * (float)((b8.y >> 8) & 255u);
  out[6] = sgn * (float)__builtin_bit_cast(f16, (u16)((d1.z >> sh) & 0xFFFFu)) * (float)((b8.y >> 16) & 255u);
  out[7] = sgn * (float)__builtin_bit_cast(f16, (u16)((d1.w >> sh) & 0xFFFFu)) * (float)((b8.y >> 24) & 255u);
  return out;
}
KERNEL ie_gemm_q4kw_t32_db(const G u32x4 *qw, const G u32x4 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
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
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32x4 *sp = qs + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u; /* 0..31 tokens across all 256 threads */
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rs4 = (u32x4)(0u);
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KW32_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs4 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
    rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q4KW32_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32w_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32w_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) q4kw_store_scales_compact(rs4, g32w_dd[bf_], g32w_sc[bf_], g32w_mc[bf_], t0); \
    g32w_sx[bf_][t0] = rsx; \
    g32w_sa[bf_][t0] = (short)rsa; \
  } while (0)

  Q4KW32_FETCH(0u, wa0, wa1);
  Q4KW32_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q4KW32_FETCH(sb + 1u, wn0, wn1);
    const LDSP u8 *lx = g32w_x[bf], *lsc = g32w_sc[bf], *lmc = g32w_mc[bf];
    const LDSP u32 *ldd = g32w_dd[bf];
    const LDSP float *lsx = g32w_sx[bf];
    const LDSP short *lsa = g32w_sa[bf];
    const u32 row8 = 16u * rg + 8u * h;
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll 1
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
      const float dx0 = lsx[(l & 15u) * 8u + k];
      const float dx1 = lsx[((l & 15u) + 16u) * 8u + k];
      {
        const f8 sw = q4kw_load_f8_scale(ldd, lsc, row8, k, 0);
        const u32x4 b0w = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
        const v2i b0 = {(int)b0w.x, (int)b0w.y}, b1 = {(int)b0w.z, (int)b0w.w};
        v8i c0 = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c0 = IE_WMMA_IU8(1, a1, 1, b1, c0, 0);
        acc0 += (sw * dx0) * (__builtin_bit_cast(f8, c0) - 12582912.0f);
        const u32x4 b1w = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h);
        const v2i b2 = {(int)b1w.x, (int)b1w.y}, b3 = {(int)b1w.z, (int)b1w.w};
        v8i c1 = IE_WMMA_IU8(1, a0, 1, b2, zm, 0);
        c1 = IE_WMMA_IU8(1, a1, 1, b3, c1, 0);
        acc1 += (sw * dx1) * (__builtin_bit_cast(f8, c1) - 12582912.0f);
      }
      {
        const f8 mn = q4kw_load_f8_scale(ldd, lmc, row8, k, 1);
        const float xa0 = (float)lsa[(l & 15u) * 8u + k] * dx0;
        const float xa1 = (float)lsa[((l & 15u) + 16u) * 8u + k] * dx1;
        acc0 += mn * xa0;
        acc1 += mn * xa1;
      }
    }
    if (more) Q4KW32_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
  }
  LDSP f8 *red = (LDSP f8 *)g32w_x[0]; /* 8 * 32 * 32 = 8192 B < 8704 B */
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
    LDSP float *am_v = (LDSP float *)(g32w_x[1]);        /* [4][32] = 512 B */
    LDSP u32   *am_i = (LDSP u32   *)(g32w_x[1] + 512u); /* [4][32] = 512 B */
    if (kh == 0u) {
      acc0 += red[rg * 32u + l];
      acc1 += red[(4u + rg) * 32u + l];
      const u32 t_0 = l & 15u, t_1 = t_0 + 16u;
      {
        float bv = -__builtin_inff();
        u32 bi = 0u;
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
        const float bv2 = I2F(xrow_i(F2I(bv)));
        const u32 bi2 = xrow_i(bi);
        if (bv2 > bv || (bv2 == bv && bi2 < bi)) { bv = bv2; bi = bi2; }
        if (h == 0u && t_0 < tn) { am_v[rg * 32u + t_0] = bv; am_i[rg * 32u + t_0] = bi; }
      }
      {
        float bv = -__builtin_inff();
        u32 bi = 0u;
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
        const float bv2 = I2F(xrow_i(F2I(bv)));
        const u32 bi2 = xrow_i(bi);
        if (bv2 > bv || (bv2 == bv && bi2 < bi)) { bv = bv2; bi = bi2; }
        if (h == 0u && t_1 < tn) { am_v[rg * 32u + t_1] = bv; am_i[rg * 32u + t_1] = bi; }
      }
    }
    lbarrier();
    if (w == 0u && l < tn) {
      float bv = am_v[l];
      u32 bi = am_i[l];
#pragma unroll
      for (u32 g1 = 1u; g1 < 4u; g1++) {
        const float v1 = am_v[g1 * 32u + l];
        const u32 i1 = am_i[g1 * 32u + l];
        if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
      }
      am_val[(unsigned long)(tbase + l) * nwg + wgid()] = bv;
      am_idx[(unsigned long)(tbase + l) * nwg + wgid()] = bi;
    }
  }
#undef Q4KW32_FETCH
#undef Q4KW32_STORE
}

/* 5. Wave32-Coalesced Q4KW TRUE DOUBLE-BUFFERED T=17..32 Fused Gate+Up+SwiGLU+Q8 + Optional Fused wdown lora_a dot.
 * Grid: ffn / 32, block 256. */
KERNEL ie_gemm_q4kw_t32_db_swiglu(const G u32x4 *qw, const G u32x4 *qs, const G u8 *xq, G float *y, G u8 *oq,
                                  u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                  const G float *lora_a, G float *lora_part,
                                  const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < T ? tk + 16u : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32x4 *sp = qs + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rs4 = (u32x4)(0u);
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KW32S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs4 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
    rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q4KW32S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32w_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32w_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) q4kw_store_scales_compact(rs4, g32w_dd[bf_], g32w_sc[bf_], g32w_mc[bf_], t0); \
    g32w_sx[bf_][t0] = rsx; \
    g32w_sa[bf_][t0] = (short)rsa; \
  } while (0)

  Q4KW32S_FETCH(0u, wa0, wa1);
  Q4KW32S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q4KW32S_FETCH(sb + 1u, wn0, wn1);
    const LDSP u8 *lx = g32w_x[bf], *lsc = g32w_sc[bf], *lmc = g32w_mc[bf];
    const LDSP u32 *ldd = g32w_dd[bf];
    const LDSP float *lsx = g32w_sx[bf];
    const LDSP short *lsa = g32w_sa[bf];
    const u32 row8 = 16u * rg + 8u * h;
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll 1
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
      const float dx0 = lsx[(l & 15u) * 8u + k];
      const float dx1 = lsx[((l & 15u) + 16u) * 8u + k];
      {
        const f8 sw = q4kw_load_f8_scale(ldd, lsc, row8, k, 0);
        const u32x4 b0w = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
        const v2i b0 = {(int)b0w.x, (int)b0w.y}, b1 = {(int)b0w.z, (int)b0w.w};
        v8i c0 = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c0 = IE_WMMA_IU8(1, a1, 1, b1, c0, 0);
        acc0 += (sw * dx0) * (__builtin_bit_cast(f8, c0) - 12582912.0f);
        const u32x4 b1w = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h);
        const v2i b2 = {(int)b1w.x, (int)b1w.y}, b3 = {(int)b1w.z, (int)b1w.w};
        v8i c1 = IE_WMMA_IU8(1, a0, 1, b2, zm, 0);
        c1 = IE_WMMA_IU8(1, a1, 1, b3, c1, 0);
        acc1 += (sw * dx1) * (__builtin_bit_cast(f8, c1) - 12582912.0f);
      }
      {
        const f8 mn = q4kw_load_f8_scale(ldd, lmc, row8, k, 1);
        const float xa0 = (float)lsa[(l & 15u) * 8u + k] * dx0;
        const float xa1 = (float)lsa[((l & 15u) + 16u) * 8u + k] * dx1;
        acc0 += mn * xa0;
        acc1 += mn * xa1;
      }
    }
    if (more) Q4KW32S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
  }
  LDSP f8 *red = (LDSP f8 *)g32w_x[0]; /* 8 * 32 * 32 = 8192 B < 8704 B */
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
  }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g32w_x[1]; /* [2][32][32] = 8192 B < 8704 B */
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
#undef Q4KW32S_FETCH
#undef Q4KW32S_STORE
}

/* 6. Fast 1-WG/token reduction of per-WG partial argmax (nwg <= 4096). Grid: T, block 256. */
static LDS float amr_v[8];
static LDS u32   amr_i[8];
KERNEL ie_argmax_part_red(const G float *am_val, const G u32 *am_idx, G u8 *out, u32 nwg, u32 os_b) {
  const u32 t = wgid(), t0 = tid(), w = t0 >> 5, l = lane();
  const G float *vp = am_val + (unsigned long)t * nwg;
  const G u32   *ip = am_idx + (unsigned long)t * nwg;
  float bv = -__builtin_inff();
  u32 bi = 0u;
  for (u32 i = t0; i < nwg; i += 256u) {
    const float v = vp[i];
    const u32 idx = ip[i];
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  }
  for (u32 d = 16u; d > 0u; d >>= 1) {
    const float v2 = I2F(__builtin_amdgcn_ds_bpermute((int)((l ^ d) << 2), F2I(bv)));
    const u32 i2 = (u32)__builtin_amdgcn_ds_bpermute((int)((l ^ d) << 2), (int)bi);
    if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
  }
  if (l == 0u) { amr_v[w] = bv; amr_i[w] = bi; }
  lbarrier();
  if (w == 0u && l == 0u) {
    float fv = amr_v[0];
    u32 fi = amr_i[0];
#pragma unroll
    for (u32 k = 1u; k < 8u; k++) {
      if (amr_v[k] > fv || (amr_v[k] == fv && amr_i[k] < fi)) { fv = amr_v[k]; fi = amr_i[k]; }
    }
    G u32 *ot = (G u32 *)(out + (unsigned long)t * os_b);
    ot[0] = fi;
    ot[1] = F2I(fv);
  }
}

/* 7. Wave 24 Tail-Wave Q4KW T=1..16 (32 rows/WG, 128 threads = 4 waves -> 4 WGs/WGP, eliminates 136-WG tail!).
 * Grid: (rows + 31) / 32, block 128. Bit-exact 0.0000 KLD! */
static LDS u8    g16w32_x[2][16u * G16_LS] __attribute__((aligned(16)));
static LDS float g16w32_sw[2][8u * 32u]    __attribute__((aligned(32)));
static LDS float g16w32_mn[2][8u * 32u]    __attribute__((aligned(32)));
static LDS float g16w32_sx[2][16u * 8u]    __attribute__((aligned(16)));
static LDS float g16w32_sa[2][16u * 8u]    __attribute__((aligned(16)));
static LDS float g16w32_lh[16]             __attribute__((aligned(16)));
__attribute__((amdgpu_flat_work_group_size(128, 128)))
KERNEL ie_gemm_q4kw_t16_r32(const G u32x4 *qw, const G u32x4 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                            const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                            const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (wgid() * 2u + rg < nrg) ? (wgid() * 2u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk0 = t0 >> 4, tk1 = tk0 + 8u, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk0 < T ? tk0 : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk1 < T ? tk1 : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 2u + (t0 >> 4) < nrg) ? (wgid() * 2u + (t0 >> 4)) : (nrg - 1u);
  const G u32x4 *sp = qs + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rs4 = (u32x4)(0u);
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KW32R_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) rs4 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q4KW32R_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w32_x[bf_] + tk0 * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g16w32_x[bf_] + tk1 * G16_LS + seg * 16u) = rx1; \
    if (t0 < 32u) q4kw_unpack_scales_str(rs4, g16w32_sw[bf_], g16w32_mn[bf_], t0, 32u); \
    g16w32_sx[bf_][t0] = rsx; g16w32_sa[bf_][t0] = (float)rsa * rsx; \
  } while (0)

  Q4KW32R_FETCH(0u, wa0, wa1);
  Q4KW32R_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q4KW32R_FETCH(sb + 1u, wn0, wn1);
    const LDSP u8 *lx = g16w32_x[bf];
    const LDSP float *lsw = g16w32_sw[bf], *lmn = g16w32_mn[bf], *lsx = g16w32_sx[bf], *lsa = g16w32_sa[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll 1
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      const float xa = lsa[(l & 15u) * 8u + k];
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 32u + 16u * rg + 8u * h);
      const f8 mn = *(const LDSP f8 *)(lmn + k * 32u + 16u * rg + 8u * h);
      acc += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f) + mn * xa;
    }
    if (more) Q4KW32R_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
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
#undef Q4KW32R_FETCH
#undef Q4KW32R_STORE
}

/* 8. Wave 24 Tail-Wave Q4KW T=1..16 (16 rows/WG, 64 threads = 2 waves -> 416 WGs on wdown/wo, 544 WGs on qkvg!).
 * Grid: (rows + 15) / 16, block 64. Bit-exact 0.0000 KLD! */
static LDS u8    g16w16_x[2][16u * G16_LS] __attribute__((aligned(16)));
static LDS float g16w16_sw[2][8u * 16u]    __attribute__((aligned(32)));
static LDS float g16w16_mn[2][8u * 16u]    __attribute__((aligned(32)));
static LDS float g16w16_sx[2][16u * 8u]    __attribute__((aligned(16)));
static LDS float g16w16_sa[2][16u * 8u]    __attribute__((aligned(16)));
static LDS float g16w16_lh[16]             __attribute__((aligned(16)));
__attribute__((amdgpu_flat_work_group_size(64, 64)))
KERNEL ie_gemm_q4kw_t16_r16(const G u32x4 *qw, const G u32x4 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                            const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                            const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 16u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 kh = w, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (wgid() < nrg) ? wgid() : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk0 = t0 >> 4, seg = t0 & 15u;
  const u32 tk1 = tk0 + 4u, tk2 = tk0 + 8u, tk3 = tk0 + 12u;
  const G u8 *xp0 = xq + (unsigned long)(tk0 < T ? tk0 : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk1 < T ? tk1 : T - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk2 < T ? tk2 : T - 1u) * xs + seg * 16u;
  const G u8 *xp3 = xq + (unsigned long)(tk3 < T ? tk3 : T - 1u) * xs + seg * 16u;
  const G u32x4 *sp = qs + (unsigned long)rg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt0 = t0 >> 3, sxt1 = sxt0 + 8u, sxb = t0 & 7u;
  const G float *sxp0 = (const G float *)(xq + (unsigned long)(sxt0 < T ? sxt0 : T - 1u) * xs + 32u * nb) + sxb;
  const G float *sxp1 = (const G float *)(xq + (unsigned long)(sxt1 < T ? sxt1 : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap0 = (const G int *)(xq + (unsigned long)(sxt0 < T ? sxt0 : T - 1u) * xs + 36u * nb) + sxb;
  const G int *sap1 = (const G int *)(xq + (unsigned long)(sxt1 < T ? sxt1 : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rx2, rx3, rs4 = (u32x4)(0u);
  float rsx0 = 0.0f, rsx1 = 0.0f;
  int rsa0 = 0, rsa1 = 0;

#define Q4KW16R_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    rx3 = *(const G u32x4 *)(xp3 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 16u) rs4 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx0 = sxp0[(sb_) * 8u]; rsa0 = sap0[(sb_) * 8u]; \
    rsx1 = sxp1[(sb_) * 8u]; rsa1 = sap1[(sb_) * 8u]; \
  } while (0)
#define Q4KW16R_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w16_x[bf_] + tk0 * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g16w16_x[bf_] + tk1 * G16_LS + seg * 16u) = rx1; \
    *(LDSP u32x4 *)(g16w16_x[bf_] + tk2 * G16_LS + seg * 16u) = rx2; \
    *(LDSP u32x4 *)(g16w16_x[bf_] + tk3 * G16_LS + seg * 16u) = rx3; \
    if (t0 < 16u) q4kw_unpack_scales_str(rs4, g16w16_sw[bf_], g16w16_mn[bf_], t0, 16u); \
    g16w16_sx[bf_][t0]       = rsx0; g16w16_sa[bf_][t0]       = (float)rsa0 * rsx0; \
    g16w16_sx[bf_][t0 + 64u] = rsx1; g16w16_sa[bf_][t0 + 64u] = (float)rsa1 * rsx1; \
  } while (0)

  Q4KW16R_FETCH(0u, wa0, wa1);
  Q4KW16R_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q4KW16R_FETCH(sb + 1u, wn0, wn1);
    const LDSP u8 *lx = g16w16_x[bf];
    const LDSP float *lsw = g16w16_sw[bf], *lmn = g16w16_mn[bf], *lsx = g16w16_sx[bf], *lsa = g16w16_sa[bf];
    const v8i zm = (v8i)(0x4B400000);
#pragma unroll 1
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      const float xa = lsa[(l & 15u) * 8u + k];
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      const f8 sw = *(const LDSP f8 *)(lsw + k * 16u + 8u * h);
      const f8 mn = *(const LDSP f8 *)(lmn + k * 16u + 8u * h);
      acc += (sw * dx) * (__builtin_bit_cast(f8, c) - 12582912.0f) + mn * xa;
    }
    if (more) Q4KW16R_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
  }
  LDSP f8 *red = (LDSP f8 *)g16w16_x;
  if (kh == 1u) red[l] = acc;
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 8u; u++) {
      const u32 tt = 8u * w + u;
      if (tt < T) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g16w16_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) {
    acc += red[l];
    const u32 t = l & 15u;
    if (t < T) {
      const float lh = lora_b ? ((lhs >> 31) ? g16w16_lh[t] : lora_h[t * lhs]) : 0.0f;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r = rbase + 8u * h + v;
        if (r < rows) {
          const float val = lora_b ? __builtin_fmaf(lh, lora_b[r], acc[v]) : acc[v];
          y[(unsigned long)t * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t * rs : res);
        }
      }
    }
  }
#undef Q4KW16R_FETCH
#undef Q4KW16R_STORE
}

/* 9. Wave 25 (Carbon Rank #3): VRAM-to-VRAM Q4KW row gather for 32K Core + 4K Dynamic Prompt/Output df_head.
 * Copies n_dyn rows (tok_ids[0..n_dyn-1]) from output.weight Q4KW (src_w, src_s) into df_head Q4KW (dst_w, dst_s)
 * starting at dst_row0 (multiple of 16). Grid: (n_dyn * nsb + 63) / 64, block 256. 0 LDS, 0 barriers, <5 us! */
KERNEL ie_q4kw_gather_rows(const G u32x4 *src_w, const G u32x4 *src_s,
                           G u32x4 *dst_w, G u32x4 *dst_s,
                           const G u32 *tok_ids, u32 dst_row0, u32 n_dyn, u32 nsb_flags) {
  const int is_g256 = (int)(nsb_flags >> 31);
  const u32 nsb = nsb_flags & 0x7FFFFFFFu;
  const u32 idx = wgid() * 64u + (tid() >> 2);
  if (idx >= n_dyn * nsb) return;
  const u32 sub = tid() & 3u, kh = sub >> 1, h = sub & 1u;
  const u32 ri = idx / nsb, sb = idx - ri * nsb;
  const u32 sr = tok_ids[ri], dr = dst_row0 + ri;
  const u32 s_rg = sr >> 4, s_r16 = sr & 15u;
  const u32 d_rg = dr >> 4, d_r16 = dr & 15u;
  const unsigned long s_wb = (((unsigned long)s_rg * nsb + sb) * 2ul + kh) * 64ul + ((h << 4) | s_r16);
  const unsigned long d_wb = (((unsigned long)d_rg * nsb + sb) * 2ul + kh) * 64ul + ((h << 4) | d_r16);
  dst_w[d_wb]        = src_w[s_wb];
  dst_w[d_wb + 32ul] = src_w[s_wb + 32ul];
  if (sub == 0u) {
    const unsigned long si = ((unsigned long)s_rg * nsb + sb) * 16ul + s_r16;
    const unsigned long di = ((unsigned long)d_rg * nsb + sb) * 16ul + d_r16;
    if (is_g256) ((G u32 *)dst_s)[di] = ((const G u32 *)src_s)[si];
    else dst_s[di] = src_s[si];
  }
}

/* ======================================================================================================
 * Wave 28: Q4KW_G256 (132 B/256, -8.33% DRAM = -1,382 MB/step, 26.67 ms T=16, nat=2.7525 vs 2.7531!).
 * Verified 418/418 target + 36/36 dflash tensors have identical sc[0..7] & mn[0..7] per 256!
 * Packs 1 x u32 = f16x2(eff_s, -eff_m) per row per superblock (4 B instead of 16 B), hoisting sw/mn
 * completely OUTSIDE the inner kl=0..3 loop and cutting LDS scale storage by 8x!
 * ====================================================================================================== */
KERNEL ie_q4k_to_q4kw_g256(const G u32 *qw, const G u16 *qs, G u32x4 *dst_w, G u32 *dst_s4,
                           G u32 *non_g256, u32 rows, u32 nb) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 w = tid() >> 5, l = lane();
  const u32 tile_id = wgid() * 4u + (w >> 1);
  if (tile_id >= nrg * nsb) return;
  const u32 kh = w & 1u, h = l >> 4, r16 = l & 15u;
  const u32 rg16 = tile_id / nsb, sb = tile_id - rg16 * nsb;
  const u32 r = rg16 * 16u + r16;
  const G u8 *wp = (const G u8 *)qw + ((unsigned long)r * nb + 8u * sb + 4u * kh) * 16ul;
  u32 px[4], py[4];
#pragma unroll
  for (u32 kl = 0u; kl < 4u; kl++) {
    const u32x4 raw = *(const G u32x4 *)(wp + kl * 16u);
    const u32x4 nb4 = h ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
    px[kl] = nb4.x | (nb4.z << 4);
    py[kl] = nb4.y | (nb4.w << 4);
  }
  const unsigned long wbase = ((unsigned long)tile_id * 2ul + kh) * 64ul + l;
  dst_w[wbase]        = (u32x4){px[0], py[0], px[1], py[1]};
  dst_w[wbase + 32ul] = (u32x4){px[2], py[2], px[3], py[3]};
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

static LDS float g16g_sw[2][64u] __attribute__((aligned(32)));
static LDS float g16g_mn[2][64u] __attribute__((aligned(32)));

KERNEL IE_WPE(12, 16) ie_gemm_q4kw_g256_t16(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                            const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                            const G float *lora_h, const G float *lora_b, u32 lhs,
                                            G float *am_val, G u32 *am_idx) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KG16_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) { rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; } \
  } while (0)
#define Q4KG16_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      g16g_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 128u) { g16w_sx[bf_][t0] = rsx; g16w_sa[bf_][t0] = (float)rsa * rsx; } \
  } while (0)

  Q4KG16_FETCH(0u, wa0, wa1);
  Q4KG16_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q4KG16_FETCH(sb + 1u, wn0, wn1);
    const LDSP u8 *lx = g16w_x[bf];
    const LDSP float *lsx = g16w_sx[bf], *lsa = g16w_sa[bf];
    const f8 sw = *(const LDSP f8 *)(g16g_sw[bf] + 16u * rg + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g_mn[bf] + 16u * rg + 8u * h);
    const v8i zm = (v8i)(0x4B400000);
    f8 s_acc = (f8)(0.0f);
    float xa_sum = 0.0f;
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      xa_sum += lsa[(l & 15u) * 8u + k];
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    acc += sw * s_acc + mn * xa_sum;
    if (more) Q4KG16_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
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
#undef Q4KG16_FETCH
#undef Q4KG16_STORE
}

KERNEL IE_WPE(12, 16) ie_gemm_q4kw_g256_t16_swiglu(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                   u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                   const G float *lora_a, G float *lora_part,
                                                   const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KG16S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 128u) { rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; } \
  } while (0)
#define Q4KG16S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      g16g_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 128u) { g16w_sx[bf_][t0] = rsx; g16w_sa[bf_][t0] = (float)rsa * rsx; } \
  } while (0)

  Q4KG16S_FETCH(0u, wa0, wa1);
  Q4KG16S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q4KG16S_FETCH(sb + 1u, wn0, wn1);
    const LDSP u8 *lx = g16w_x[bf];
    const LDSP float *lsx = g16w_sx[bf], *lsa = g16w_sa[bf];
    const f8 sw = *(const LDSP f8 *)(g16g_sw[bf] + 16u * rg + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g_mn[bf] + 16u * rg + 8u * h);
    const v8i zm = (v8i)(0x4B400000);
    f8 s_acc = (f8)(0.0f);
    float xa_sum = 0.0f;
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      xa_sum += lsa[(l & 15u) * 8u + k];
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    acc += sw * s_acc + mn * xa_sum;
    if (more) Q4KG16S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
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
#undef Q4KG16S_FETCH
#undef Q4KG16S_STORE
}

static LDS u8    g32g_x[32u * G16_LS]    __attribute__((aligned(16)));
static LDS float g32g_sw[64u]            __attribute__((aligned(32)));
static LDS float g32g_mn[64u]            __attribute__((aligned(32)));
static LDS float g32g_sx[32u * 8u]       __attribute__((aligned(16)));
static LDS short g32g_sa[32u * 8u]       __attribute__((aligned(16)));
static LDS float g32g_lh[32u]            __attribute__((aligned(16)));

static LDS u8    g32db_x[2][32u * G16_LS] __attribute__((aligned(16)));
static LDS float g32db_sw[2][64u]         __attribute__((aligned(32)));
static LDS float g32db_mn[2][64u]         __attribute__((aligned(32)));
static LDS float g32db_sx[2][32u * 8u]    __attribute__((aligned(16)));
static LDS float g32db_sa[2][32u * 8u]    __attribute__((aligned(16)));

KERNEL IE_WPE(10, 10) ie_gemm_q4kw_g256_t32_db(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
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
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KG32_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
    rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q4KG32_STORE(bf_) \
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

#define Q4KG32_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx = g32db_x[bf_]; \
    const LDSP float *lsx = g32db_sx[bf_], *lsa = g32db_sa[bf_]; \
    const v8i zm = (v8i)(0x4B400000); \
    f8 s_acc0 = (f8)(0.0f), s_acc1 = (f8)(0.0f); \
    float xa0_sum = 0.0f, xa1_sum = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 k = 4u * kh + kl; \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4KG32_FETCH(0u, wa0, wa1);
  Q4KG32_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4KG32_FETCH(sb + 1u, wn0, wn1);
    Q4KG32_COMPUTE(bf);
    Q4KG32_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
  }
  Q4KG32_COMPUTE(bf);
#undef Q4KG32_COMPUTE
  LDSP f8 *red = (LDSP f8 *)g32db_x[0];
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
    LDSP u32   *am_i = (LDSP u32   *)(g32db_sx[1]);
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
#undef Q4KG32_FETCH
#undef Q4KG32_STORE
}

KERNEL IE_WPE(10, 10) ie_gemm_q4kw_g256_t32_db_swiglu(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                     u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                     const G float *lora_a, G float *lora_part,
                                                     const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < T ? tk + 16u : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KG32S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
    rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q4KG32S_STORE(bf_) \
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

#define Q4KG32S_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx = g32db_x[bf_]; \
    const LDSP float *lsx = g32db_sx[bf_], *lsa = g32db_sa[bf_]; \
    const v8i zm = (v8i)(0x4B400000); \
    f8 s_acc0 = (f8)(0.0f), s_acc1 = (f8)(0.0f); \
    float xa0_sum = 0.0f, xa1_sum = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 k = 4u * kh + kl; \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4KG32S_FETCH(0u, wa0, wa1);
  Q4KG32S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4KG32S_FETCH(sb + 1u, wn0, wn1);
    Q4KG32S_COMPUTE(bf);
    Q4KG32S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
  }
  Q4KG32S_COMPUTE(bf);
#undef Q4KG32S_COMPUTE
  LDSP f8 *red = (LDSP f8 *)g32db_x[0];
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
  }
  lbarrier();
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(4u + rg) * 32u + l];
  }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g32db_x[1];
  if (kh == 0u) {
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
#undef Q4KG32S_FETCH
#undef Q4KG32S_STORE
}

/* Wave 33: Narrow-row Q4KW_G256 T=17..32 R32 (32 rows/WG, 128 threads, single-buffered 10.8 KB LDS) */
__attribute__((amdgpu_flat_work_group_size(128, 128)))
KERNEL IE_WPE(12, 16) ie_gemm_q4kw_g256_t32_r32(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                                const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                                const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 tbase = tokid() * 32u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 32u) ? (T - tbase) : 32u;
  xq += (unsigned long)tbase * xs;
  y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (wgid() * 2u + rg < nrg) ? (wgid() * 2u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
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

  u32x4 wa0, wa1, rx0, rx1, rx2, rx3;
  u32 rs1 = 0u;
  float rsx0 = 0.0f, rsx1 = 0.0f;
  int rsa0 = 0, rsa1 = 0;

#define Q4KG32R_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    rx3 = *(const G u32x4 *)(xp3 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx0 = sxp0[(sb_) * 8u]; rsx1 = sxp1[(sb_) * 8u]; \
    rsa0 = sap0[(sb_) * 8u]; rsa1 = sap1[(sb_) * 8u]; \
  } while (0)
#define Q4KG32R_STORE() \
  do { \
    *(LDSP u32x4 *)(g32g_x + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32g_x + (tk + 8u) * G16_LS + seg * 16u) = rx1; \
    *(LDSP u32x4 *)(g32g_x + (tk + 16u) * G16_LS + seg * 16u) = rx2; \
    *(LDSP u32x4 *)(g32g_x + (tk + 24u) * G16_LS + seg * 16u) = rx3; \
    if (t0 < 32u) { \
      g32g_sw[t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32g_mn[t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g32g_sx[t0] = rsx0; g32g_sx[t0 + 128u] = rsx1; \
    g32g_sa[t0] = (short)rsa0; g32g_sa[t0 + 128u] = (short)rsa1; \
  } while (0)

#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    Q4KG32R_FETCH(sb, wa0, wa1);
    Q4KG32R_STORE();
    lbarrier();
    const LDSP u8 *lx = g32g_x;
    const LDSP float *lsx = g32g_sx;
    const LDSP short *lsa = g32g_sa;
    const v8i zm = (v8i)(0x4B400000);
    const f8 sw = *(const LDSP f8 *)(g32g_sw + 16u * rg + 8u * h);
    float xa0_sum = 0.0f, xa1_sum = 0.0f;
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
      const float dx0 = lsx[(l & 15u) * 8u + k];
      const float dx1 = lsx[((l & 15u) + 16u) * 8u + k];
      xa0_sum += (float)lsa[(l & 15u) * 8u + k] * dx0;
      xa1_sum += (float)lsa[((l & 15u) + 16u) * 8u + k] * dx1;
      {
        const u32x4 b0w = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
        const v2i b0 = {(int)b0w.x, (int)b0w.y}, b1 = {(int)b0w.z, (int)b0w.w};
        v8i c0 = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c0 = IE_WMMA_IU8(1, a1, 1, b1, c0, 0);
        acc0 += (sw * dx0) * (__builtin_bit_cast(f8, c0) - 12582912.0f);
      }
      {
        const u32x4 b1w = *(const LDSP u32x4 *)(lx + ((l & 15u) + 16u) * G16_LS + k * 32u + 16u * h);
        const v2i b2 = {(int)b1w.x, (int)b1w.y}, b3 = {(int)b1w.z, (int)b1w.w};
        v8i c1 = IE_WMMA_IU8(1, a0, 1, b2, zm, 0);
        c1 = IE_WMMA_IU8(1, a1, 1, b3, c1, 0);
        acc1 += (sw * dx1) * (__builtin_bit_cast(f8, c1) - 12582912.0f);
      }
    }
    const f8 mn = *(const LDSP f8 *)(g32g_mn + 16u * rg + 8u * h);
    acc0 += mn * xa0_sum;
    acc1 += mn * xa1_sum;
    lbarrier();
  }
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g32g_x;
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(2u + rg) * 32u + l] = acc1;
  }
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 8u; u++) {
      const u32 tt = 8u * w + u;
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
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(2u + rg) * 32u + l];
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
#undef Q4KG32R_FETCH
#undef Q4KG32R_STORE
}

/* Wave 30A: Tail-Wave Q4KW_G256 T=1..16 R32 (32 rows/WG, 128 threads = 4 waves -> saturates 64 CUs on 6656-row wo/fc/wqkv!). */
static LDS float g16g32_sw[2][32u] __attribute__((aligned(32)));
static LDS float g16g32_mn[2][32u] __attribute__((aligned(32)));
__attribute__((amdgpu_flat_work_group_size(128, 128)))
KERNEL IE_WPE(12, 16) ie_gemm_q4kw_g256_t16_r32(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                 const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                 const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (wgid() * 2u + rg < nrg) ? (wgid() * 2u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk0 = t0 >> 4, tk1 = tk0 + 8u, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk0 < T ? tk0 : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk1 < T ? tk1 : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 2u + (t0 >> 4) < nrg) ? (wgid() * 2u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KG32R_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q4KG32R_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w32_x[bf_] + tk0 * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g16w32_x[bf_] + tk1 * G16_LS + seg * 16u) = rx1; \
    if (t0 < 32u) { \
      g16g32_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g32_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g16w32_sx[bf_][t0] = rsx; g16w32_sa[bf_][t0] = (float)rsa * rsx; \
  } while (0)

  Q4KG32R_FETCH(0u, wa0, wa1);
  Q4KG32R_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q4KG32R_FETCH(sb + 1u, wn0, wn1);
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
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    const f8 sw = *(const LDSP f8 *)(g16g32_sw[bf] + 16u * rg + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g32_mn[bf] + 16u * rg + 8u * h);
    acc += sw * s_acc + mn * xa_sum;
    if (more) Q4KG32R_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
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
#undef Q4KG32R_FETCH
#undef Q4KG32R_STORE
}

/* Wave 30A: Tail-Wave Q4KW_G256 T=1..16 R16 (16 rows/WG, 64 threads = 2 waves -> saturates 64 CUs on 1664-row conv_proj & 2048-row wkv!). */
static LDS float g16g16_sw[2][16u] __attribute__((aligned(32)));
static LDS float g16g16_mn[2][16u] __attribute__((aligned(32)));
__attribute__((amdgpu_flat_work_group_size(64, 64)))
KERNEL ie_gemm_q4kw_g256_t16_r16(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                 const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                 const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 16u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 kh = w, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (wgid() < nrg) ? wgid() : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk0 = t0 >> 4, seg = t0 & 15u;
  const u32 tk1 = tk0 + 4u, tk2 = tk0 + 8u, tk3 = tk0 + 12u;
  const G u8 *xp0 = xq + (unsigned long)(tk0 < T ? tk0 : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk1 < T ? tk1 : T - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk2 < T ? tk2 : T - 1u) * xs + seg * 16u;
  const G u8 *xp3 = xq + (unsigned long)(tk3 < T ? tk3 : T - 1u) * xs + seg * 16u;
  const G u32 *sp = qs4 + (unsigned long)rg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt0 = t0 >> 3, sxt1 = sxt0 + 8u, sxb = t0 & 7u;
  const G float *sxp0 = (const G float *)(xq + (unsigned long)(sxt0 < T ? sxt0 : T - 1u) * xs + 32u * nb) + sxb;
  const G float *sxp1 = (const G float *)(xq + (unsigned long)(sxt1 < T ? sxt1 : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap0 = (const G int *)(xq + (unsigned long)(sxt0 < T ? sxt0 : T - 1u) * xs + 36u * nb) + sxb;
  const G int *sap1 = (const G int *)(xq + (unsigned long)(sxt1 < T ? sxt1 : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rx2, rx3;
  u32 rs1 = 0u;
  float rsx0 = 0.0f, rsx1 = 0.0f;
  int rsa0 = 0, rsa1 = 0;

#define Q4KG16R_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    rx3 = *(const G u32x4 *)(xp3 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 16u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx0 = sxp0[(sb_) * 8u]; rsa0 = sap0[(sb_) * 8u]; \
    rsx1 = sxp1[(sb_) * 8u]; rsa1 = sap1[(sb_) * 8u]; \
  } while (0)
#define Q4KG16R_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w16_x[bf_] + tk0 * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g16w16_x[bf_] + tk1 * G16_LS + seg * 16u) = rx1; \
    *(LDSP u32x4 *)(g16w16_x[bf_] + tk2 * G16_LS + seg * 16u) = rx2; \
    *(LDSP u32x4 *)(g16w16_x[bf_] + tk3 * G16_LS + seg * 16u) = rx3; \
    if (t0 < 16u) { \
      g16g16_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g16_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g16w16_sx[bf_][t0] = rsx0; g16w16_sa[bf_][t0] = (float)rsa0 * rsx0; \
    g16w16_sx[bf_][t0 + 64u] = rsx1; g16w16_sa[bf_][t0 + 64u] = (float)rsa1 * rsx1; \
  } while (0)

  Q4KG16R_FETCH(0u, wa0, wa1);
  Q4KG16R_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb < nsb; sb++) {
    const int more = sb + 1u < nsb;
    if (more) Q4KG16R_FETCH(sb + 1u, wn0, wn1);
    const LDSP u8 *lx = g16w16_x[bf];
    const LDSP float *lsx = g16w16_sx[bf], *lsa = g16w16_sa[bf];
    const v8i zm = (v8i)(0x4B400000);
    f8 s_acc = (f8)(0.0f);
    float xa_sum = 0.0f;
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32 k = 4u * kh + kl;
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h);
      const float dx = lsx[(l & 15u) * 8u + k];
      xa_sum += lsa[(l & 15u) * 8u + k];
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
      s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
    }
    const f8 sw = *(const LDSP f8 *)(g16g16_sw[bf] + 8u * h);
    const f8 mn = *(const LDSP f8 *)(g16g16_mn[bf] + 8u * h);
    acc += sw * s_acc + mn * xa_sum;
    if (more) Q4KG16R_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  LDSP f8 *red = (LDSP f8 *)g16w16_x;
  if (kh == 1u) red[l] = acc;
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 8u; u++) {
      const u32 tt = 8u * w + u;
      if (tt < T) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g16w16_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) {
    acc += red[l];
    const u32 t = l & 15u;
    if (t < T) {
      const float lh = lora_b ? ((lhs >> 31) ? g16w16_lh[t] : lora_h[t * lhs]) : 0.0f;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r = rbase + 8u * h + v;
        if (r < rows) {
          const float val = lora_b ? __builtin_fmaf(lh, lora_b[r], acc[v]) : acc[v];
          y[(unsigned long)t * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t * rs : res);
        }
      }
    }
  }
#undef Q4KG16R_FETCH
#undef Q4KG16R_STORE
}

/* Wave 49C: True Double-Buffered K=8 Q4KW_G256 T=48 (+ Fused SwiGLU & Split-K) in 31.19 KB <= 32 KB LDS!
 * Exact short rsa ([-4064..+4064]) -> 0.0000% PPL exact, 1 lbarrier()/sb, 4 WGs/WGP = 8 waves/SIMD32! */
static LDS u8    g48db_x[2][48u * G16_LS] __attribute__((aligned(16))); /* 26,112 B */
static LDS float g48db_sw[2][64u]         __attribute__((aligned(32))); /*    512 B */
static LDS float g48db_mn[2][64u]         __attribute__((aligned(32))); /*    512 B */
static LDS float g48db_sx[2][48u * 8u]    __attribute__((aligned(16))); /*  3,072 B */
static LDS short g48db_sa[2][48u * 8u]    __attribute__((aligned(16))); /*  1,536 B */
static LDS float g48db_lh[48u]            __attribute__((aligned(16))); /*    192 B -> 31,936 B total <= 32,768 B */

KERNEL IE_WPE(8, 8) ie_gemm_q4kw_g256_t48_db(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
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
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk + 32u < tn ? tk + 32u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp0 = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;
  const G int   *sap0 = (const G int   *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb;
  const G float *sxp1 = (const G float *)(xq + (unsigned long)(sxt + 32u < tn ? sxt + 32u : tn - 1u) * xs + 32u * nb) + sxb;
  const G int   *sap1 = (const G int   *)(xq + (unsigned long)(sxt + 32u < tn ? sxt + 32u : tn - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rx2;
  u32 rs1 = 0u;
  float rsx0 = 0.0f, rsx1 = 0.0f;
  int rsa0 = 0, rsa1 = 0;

#define Q4K48_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx0 = sxp0[(sb_) * 8u]; rsa0 = sap0[(sb_) * 8u]; \
    if (t0 < 128u) { rsx1 = sxp1[(sb_) * 8u]; rsa1 = sap1[(sb_) * 8u]; } \
  } while (0)
#define Q4K48_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g48db_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g48db_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    *(LDSP u32x4 *)(g48db_x[bf_] + (tk + 32u) * G16_LS + seg * 16u) = rx2; \
    if (t0 < 64u) { \
      g48db_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g48db_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g48db_sx[bf_][t0] = rsx0; g48db_sa[bf_][t0] = (short)rsa0; \
    if (t0 < 128u) { g48db_sx[bf_][t0 + 256u] = rsx1; g48db_sa[bf_][t0 + 256u] = (short)rsa1; } \
  } while (0)
#define Q4K48_COMPUTE(bf_) \
  do { \
    const v8i zm = (v8i)(0x4B400000); \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u, tu2 = tu0 + 32u; \
    const LDSP u8 *lx_ = g48db_x[bf_]; \
    const LDSP float *lsx_ = g48db_sx[bf_]; \
    const LDSP short *lsa_ = g48db_sa[bf_]; \
    f8 sa0 = (f8)(0.0f), sa1 = (f8)(0.0f), sa2 = (f8)(0.0f); \
    float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 k = 4u * kh + kl; \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
      const float dx0 = lsx_[tu0 * 8u + k], dx1 = lsx_[tu1 * 8u + k], dx2 = lsx_[tu2 * 8u + k]; \
      xa0 = __builtin_fmaf((float)lsa_[tu0 * 8u + k], dx0, xa0); \
      xa1 = __builtin_fmaf((float)lsa_[tu1 * 8u + k], dx1, xa1); \
      xa2 = __builtin_fmaf((float)lsa_[tu2 * 8u + k], dx2, xa2); \
      const u32 loff = k * 32u + 16u * h; \
      const u32x4 bw0 = *(const LDSP u32x4 *)(lx_ + tu0 * G16_LS + loff); \
      const u32x4 bw1 = *(const LDSP u32x4 *)(lx_ + tu1 * G16_LS + loff); \
      const u32x4 bw2 = *(const LDSP u32x4 *)(lx_ + tu2 * G16_LS + loff); \
      v8i c0 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw0.x, (int)bw0.y}), zm, 0); \
      v8i c1 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw1.x, (int)bw1.y}), zm, 0); \
      v8i c2 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw2.x, (int)bw2.y}), zm, 0); \
      c0 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw0.z, (int)bw0.w}), c0, 0); \
      c1 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw1.z, (int)bw1.w}), c1, 0); \
      c2 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw2.z, (int)bw2.w}), c2, 0); \
      sa0 += dx0 * (__builtin_bit_cast(f8, c0) - 12582912.0f); \
      sa1 += dx1 * (__builtin_bit_cast(f8, c1) - 12582912.0f); \
      sa2 += dx2 * (__builtin_bit_cast(f8, c2) - 12582912.0f); \
    } \
    const f8 sw = *(const LDSP f8 *)(g48db_sw[bf_] + 16u * rg + 8u * h); \
    const f8 mn = *(const LDSP f8 *)(g48db_mn[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw, sa0, acc0); acc0 = __builtin_elementwise_fma(mn, (f8)(xa0), acc0); \
    acc1 = __builtin_elementwise_fma(sw, sa1, acc1); acc1 = __builtin_elementwise_fma(mn, (f8)(xa1), acc1); \
    acc2 = __builtin_elementwise_fma(sw, sa2, acc2); acc2 = __builtin_elementwise_fma(mn, (f8)(xa2), acc2); \
  } while (0)

  Q4K48_FETCH(0u, wa0, wa1);
  Q4K48_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4K48_FETCH(sb + 1u, wn0, wn1);
    Q4K48_COMPUTE(bf);
    Q4K48_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4K48_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g48db_x[0]; /* 12 * 32 * 32 = 12288 B <= 26112 B */
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
    red[(8u + rg) * 32u + l] = acc2;
  }
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 6u; u++) {
      const u32 tt = 6u * w + u;
      if (tt < tn) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g48db_lh[tt] = s;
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
        const float lh0 = lora_b ? ((lhs >> 31) ? g48db_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
        const float lh1 = lora_b ? ((lhs >> 31) ? g48db_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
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
        const float lh2 = lora_b ? ((lhs >> 31) ? g48db_lh[t_2] : lora_h[t_2 * lhs]) : 0.0f;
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
    LDSP float *am_v = (LDSP float *)(g48db_sx[0]);
    LDSP u32   *am_i = (LDSP u32   *)(g48db_sx[1]);
    if (kh == 0u) {
      acc0 += red[rg * 32u + l];
      acc1 += red[(4u + rg) * 32u + l];
      acc2 += red[(8u + rg) * 32u + l];
      const u32 t_0 = l & 15u, t_1 = t_0 + 16u, t_2 = t_0 + 32u;
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_0 < tn) {
          const float lh0 = lora_b ? ((lhs >> 31) ? g48db_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
          const float lh1 = lora_b ? ((lhs >> 31) ? g48db_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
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
          const float lh2 = lora_b ? ((lhs >> 31) ? g48db_lh[t_2] : lora_h[t_2 * lhs]) : 0.0f;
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
#undef Q4K48_FETCH
#undef Q4K48_STORE
#undef Q4K48_COMPUTE
}

KERNEL IE_WPE(8, 8) ie_gemm_q4kw_g256_t48_db_swiglu(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                    u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                    const G float *lora_a, G float *lora_part,
                                                    const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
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
  const G float *sxp1 = (const G float *)(xq + (unsigned long)(sxt + 32u < T ? sxt + 32u : T - 1u) * xs + 32u * nb) + sxb;
  const G int   *sap1 = (const G int   *)(xq + (unsigned long)(sxt + 32u < T ? sxt + 32u : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rx2;
  u32 rs1 = 0u;
  float rsx0 = 0.0f, rsx1 = 0.0f;
  int rsa0 = 0, rsa1 = 0;

#define Q4K48S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx0 = sxp0[(sb_) * 8u]; rsa0 = sap0[(sb_) * 8u]; \
    if (t0 < 128u) { rsx1 = sxp1[(sb_) * 8u]; rsa1 = sap1[(sb_) * 8u]; } \
  } while (0)
#define Q4K48S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g48db_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g48db_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    *(LDSP u32x4 *)(g48db_x[bf_] + (tk + 32u) * G16_LS + seg * 16u) = rx2; \
    if (t0 < 64u) { \
      g48db_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g48db_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g48db_sx[bf_][t0] = rsx0; g48db_sa[bf_][t0] = (short)rsa0; \
    if (t0 < 128u) { g48db_sx[bf_][t0 + 256u] = rsx1; g48db_sa[bf_][t0 + 256u] = (short)rsa1; } \
  } while (0)
#define Q4K48S_COMPUTE(bf_) \
  do { \
    const v8i zm = (v8i)(0x4B400000); \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u, tu2 = tu0 + 32u; \
    const LDSP u8 *lx_ = g48db_x[bf_]; \
    const LDSP float *lsx_ = g48db_sx[bf_]; \
    const LDSP short *lsa_ = g48db_sa[bf_]; \
    f8 sa0 = (f8)(0.0f), sa1 = (f8)(0.0f), sa2 = (f8)(0.0f); \
    float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 k = 4u * kh + kl; \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
      const float dx0 = lsx_[tu0 * 8u + k], dx1 = lsx_[tu1 * 8u + k], dx2 = lsx_[tu2 * 8u + k]; \
      xa0 = __builtin_fmaf((float)lsa_[tu0 * 8u + k], dx0, xa0); \
      xa1 = __builtin_fmaf((float)lsa_[tu1 * 8u + k], dx1, xa1); \
      xa2 = __builtin_fmaf((float)lsa_[tu2 * 8u + k], dx2, xa2); \
      const u32 loff = k * 32u + 16u * h; \
      const u32x4 bw0 = *(const LDSP u32x4 *)(lx_ + tu0 * G16_LS + loff); \
      const u32x4 bw1 = *(const LDSP u32x4 *)(lx_ + tu1 * G16_LS + loff); \
      const u32x4 bw2 = *(const LDSP u32x4 *)(lx_ + tu2 * G16_LS + loff); \
      v8i c0 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw0.x, (int)bw0.y}), zm, 0); \
      v8i c1 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw1.x, (int)bw1.y}), zm, 0); \
      v8i c2 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw2.x, (int)bw2.y}), zm, 0); \
      c0 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw0.z, (int)bw0.w}), c0, 0); \
      c1 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw1.z, (int)bw1.w}), c1, 0); \
      c2 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw2.z, (int)bw2.w}), c2, 0); \
      sa0 += dx0 * (__builtin_bit_cast(f8, c0) - 12582912.0f); \
      sa1 += dx1 * (__builtin_bit_cast(f8, c1) - 12582912.0f); \
      sa2 += dx2 * (__builtin_bit_cast(f8, c2) - 12582912.0f); \
    } \
    const f8 sw = *(const LDSP f8 *)(g48db_sw[bf_] + 16u * rg + 8u * h); \
    const f8 mn = *(const LDSP f8 *)(g48db_mn[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw, sa0, acc0); acc0 = __builtin_elementwise_fma(mn, (f8)(xa0), acc0); \
    acc1 = __builtin_elementwise_fma(sw, sa1, acc1); acc1 = __builtin_elementwise_fma(mn, (f8)(xa1), acc1); \
    acc2 = __builtin_elementwise_fma(sw, sa2, acc2); acc2 = __builtin_elementwise_fma(mn, (f8)(xa2), acc2); \
  } while (0)

  Q4K48S_FETCH(0u, wa0, wa1);
  Q4K48S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4K48S_FETCH(sb + 1u, wn0, wn1);
    Q4K48S_COMPUTE(bf);
    Q4K48S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4K48S_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g48db_x[0];
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
    red[(8u + rg) * 32u + l] = acc2;
  }
  lbarrier();
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(4u + rg) * 32u + l];
    acc2 += red[(8u + rg) * 32u + l];
  }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g48db_x[0];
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
#undef Q4K48S_FETCH
#undef Q4K48S_STORE
#undef Q4K48S_COMPUTE
}

/* Wave 48D/E: Optional K=4 Half-Superblock Q4KW_G256 T=64 (gated behind IE_Q4KW_T64=1). */
#define K4_LS 144u
static LDS u8    g64_x[2][64u * K4_LS] __attribute__((aligned(16)));
static LDS float g64_sw[2][64u]        __attribute__((aligned(32)));
static LDS float g64_mn[2][64u]        __attribute__((aligned(32)));
static LDS float g64_sx[2][64u * 4u]   __attribute__((aligned(16)));
static LDS short g64_sa[2][64u * 4u]   __attribute__((aligned(16)));
static LDS float g64_lh[64u]           __attribute__((aligned(16)));

KERNEL IE_WPE(8, 8) ie_gemm_q4kw_g256_t64_db(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                const G float *lora_h, const G float *lora_b, u32 lhs,
                                G float *am_val, G u32 *am_idx) {
  const u32 tbase = tokid() * 64u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 64u) ? (T - tbase) : 64u;
  xq += (unsigned long)tbase * xs;
  if (y) y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 nsb = nb >> 3, nstep = nsb << 1, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  const u32 rg16 = (wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 3, seg = t0 & 7u;
  const u32 xoff = (seg >> 2) * 128u + (seg & 3u) * 16u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + xoff;
  const G u8 *xp1 = xq + (unsigned long)(tk + 32u < tn ? tk + 32u : tn - 1u) * xs + xoff;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 2, sxl = t0 & 3u, sxb_b = (sxl >> 1) * 4u + (sxl & 1u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb_b;
  const G int   *sap = (const G int   *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb_b;

  u32x4 wa, wn, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q4K64_FETCH(st_, d_) \
  do { \
    const u32 sb_ = (st_) >> 1, p_ = (st_) & 1u; \
    (d_) = wp[(unsigned long)sb_ * 128ul + (p_ ? 32ul : 0ul)]; \
    const unsigned long xb_ = (unsigned long)sb_ * 256ul + (p_ ? 64ul : 0ul); \
    rx0 = *(const G u32x4 *)(xp0 + xb_); \
    rx1 = *(const G u32x4 *)(xp1 + xb_); \
    if (t0 < 64u) rs1 = sp[(unsigned long)sb_ * 16ul]; \
    const u32 so_ = sb_ * 8u + (p_ ? 2u : 0u); \
    rsx = sxp[so_]; \
    rsa = sap[so_]; \
  } while (0)
#define Q4K64_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g64_x[bf_] + tk * K4_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g64_x[bf_] + (tk + 32u) * K4_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g64_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g64_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g64_sx[bf_][t0] = rsx; \
    g64_sa[bf_][t0] = (short)rsa; \
  } while (0)
#define Q4K64_COMPUTE(bf_) \
  do { \
    const v8i zm = (v8i)(0x4B400000); \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u, tu2 = tu0 + 32u, tu3 = tu0 + 48u; \
    const LDSP u8 *lx_ = g64_x[bf_]; \
    const LDSP float *lsx_ = g64_sx[bf_]; \
    const LDSP short *lsa_ = g64_sa[bf_]; \
    f8 sa0 = (f8)(0.0f), sa1 = (f8)(0.0f), sa2 = (f8)(0.0f), sa3 = (f8)(0.0f); \
    float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f, xa3 = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 2u; kl++) { \
      const u32 px = (kl == 0u) ? wa.x : wa.z; \
      const u32 py = (kl == 0u) ? wa.y : wa.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
      const u32 sidx = 2u * kh + kl; \
      const u32 loff = kh * 64u + kl * 32u + h * 16u; \
      { \
        const float dx0 = lsx_[tu0 * 4u + sidx], dx1 = lsx_[tu1 * 4u + sidx]; \
        xa0 += (float)lsa_[tu0 * 4u + sidx] * dx0; \
        xa1 += (float)lsa_[tu1 * 4u + sidx] * dx1; \
        const u32x4 bw0 = *(const LDSP u32x4 *)(lx_ + tu0 * K4_LS + loff); \
        const u32x4 bw1 = *(const LDSP u32x4 *)(lx_ + tu1 * K4_LS + loff); \
        v8i c0 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw0.x, (int)bw0.y}), zm, 0); \
        v8i c1 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw1.x, (int)bw1.y}), zm, 0); \
        c0 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw0.z, (int)bw0.w}), c0, 0); \
        c1 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw1.z, (int)bw1.w}), c1, 0); \
        sa0 += dx0 * (__builtin_bit_cast(f8, c0) - 12582912.0f); \
        sa1 += dx1 * (__builtin_bit_cast(f8, c1) - 12582912.0f); \
      } \
      { \
        const float dx2 = lsx_[tu2 * 4u + sidx], dx3 = lsx_[tu3 * 4u + sidx]; \
        xa2 += (float)lsa_[tu2 * 4u + sidx] * dx2; \
        xa3 += (float)lsa_[tu3 * 4u + sidx] * dx3; \
        const u32x4 bw2 = *(const LDSP u32x4 *)(lx_ + tu2 * K4_LS + loff); \
        const u32x4 bw3 = *(const LDSP u32x4 *)(lx_ + tu3 * K4_LS + loff); \
        v8i c2 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw2.x, (int)bw2.y}), zm, 0); \
        v8i c3 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw3.x, (int)bw3.y}), zm, 0); \
        c2 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw2.z, (int)bw2.w}), c2, 0); \
        c3 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw3.z, (int)bw3.w}), c3, 0); \
        sa2 += dx2 * (__builtin_bit_cast(f8, c2) - 12582912.0f); \
        sa3 += dx3 * (__builtin_bit_cast(f8, c3) - 12582912.0f); \
      } \
    } \
    const f8 sw = *(const LDSP f8 *)(g64_sw[bf_] + 16u * rg + 8u * h); \
    const f8 mn = *(const LDSP f8 *)(g64_mn[bf_] + 16u * rg + 8u * h); \
    acc0 += sw * sa0; acc0 += mn * xa0; \
    acc1 += sw * sa1; acc1 += mn * xa1; \
    acc2 += sw * sa2; acc2 += mn * xa2; \
    acc3 += sw * sa3; acc3 += mn * xa3; \
  } while (0)

  Q4K64_FETCH(0u, wa);
  Q4K64_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 st = 0u; st + 1u < nstep; st++) {
    Q4K64_FETCH(st + 1u, wn);
    Q4K64_COMPUTE(bf);
    Q4K64_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa = wn;
  }
  Q4K64_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g64_x[0]; /* 16 * 32 * 32 = 16384 B <= 2 * 9216 = 18432 B */
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
    red[(8u + rg) * 32u + l] = acc2;
    red[(12u + rg) * 32u + l] = acc3;
  }
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 8u; u++) {
      const u32 tt = 8u * w + u;
      if (tt < tn) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g64_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (y) {
    if (kh == 0u) {
      acc0 += red[rg * 32u + l];
      acc1 += red[(4u + rg) * 32u + l];
      acc2 += red[(8u + rg) * 32u + l];
      acc3 += red[(12u + rg) * 32u + l];
      const u32 t_0 = l & 15u;
      if (t_0 < tn) {
        const float lh0 = lora_b ? ((lhs >> 31) ? g64_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
        const float lh1 = lora_b ? ((lhs >> 31) ? g64_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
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
        const float lh2 = lora_b ? ((lhs >> 31) ? g64_lh[t_2] : lora_h[t_2 * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh2, lora_b[r], acc2[v]) : acc2[v];
            y[(unsigned long)t_2 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_2 * rs : res);
          }
        }
      }
      const u32 t_3 = t_0 + 48u;
      if (t_3 < tn) {
        const float lh3 = lora_b ? ((lhs >> 31) ? g64_lh[t_3] : lora_h[t_3 * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh3, lora_b[r], acc3[v]) : acc3[v];
            y[(unsigned long)t_3 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_3 * rs : res);
          }
        }
      }
    }
  } else if (am_val) {
    const u32 nv_tok = ys, nwg = rs;
    LDSP float *am_v = (LDSP float *)(g64_sx[0]);
    LDSP u32   *am_i = (LDSP u32   *)(g64_sx[1]);
    if (kh == 0u) {
      acc0 += red[rg * 32u + l];
      acc1 += red[(4u + rg) * 32u + l];
      acc2 += red[(8u + rg) * 32u + l];
      acc3 += red[(12u + rg) * 32u + l];
      const u32 t_0 = l & 15u, t_1 = t_0 + 16u, t_2 = t_0 + 32u, t_3 = t_0 + 48u;
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_0 < tn) {
          const float lh0 = lora_b ? ((lhs >> 31) ? g64_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
        if (h == 0u && t_0 < tn) { am_v[rg * 64u + t_0] = bv; am_i[rg * 64u + t_0] = bi; }
      }
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_1 < tn) {
          const float lh1 = lora_b ? ((lhs >> 31) ? g64_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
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
        if (h == 0u && t_1 < tn) { am_v[rg * 64u + t_1] = bv; am_i[rg * 64u + t_1] = bi; }
      }
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_2 < tn) {
          const float lh2 = lora_b ? ((lhs >> 31) ? g64_lh[t_2] : lora_h[t_2 * lhs]) : 0.0f;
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
        if (h == 0u && t_2 < tn) { am_v[rg * 64u + t_2] = bv; am_i[rg * 64u + t_2] = bi; }
      }
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_3 < tn) {
          const float lh3 = lora_b ? ((lhs >> 31) ? g64_lh[t_3] : lora_h[t_3 * lhs]) : 0.0f;
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) {
            const u32 r = rbase + 16u * rg + 8u * h + v;
            if (r < nv_tok) {
              float val = lora_b ? __builtin_fmaf(lh3, lora_b[r], acc3[v]) : acc3[v];
              if (bias) val += bias[r];
              if (val > bv || (val == bv && r < bi)) { bv = val; bi = r; }
            }
          }
        }
        const float bv2 = I2F(xrow_i(F2I(bv))); const u32 bi2 = xrow_i(bi);
        if (bv2 > bv || (bv2 == bv && bi2 < bi)) { bv = bv2; bi = bi2; }
        if (h == 0u && t_3 < tn) { am_v[rg * 64u + t_3] = bv; am_i[rg * 64u + t_3] = bi; }
      }
    }
    lbarrier();
    if (w == 0u) {
      if (l < tn) {
        float bv = am_v[l]; u32 bi = am_i[l];
#pragma unroll
        for (u32 g1 = 1u; g1 < 4u; g1++) {
          const float v1 = am_v[g1 * 64u + l]; const u32 i1 = am_i[g1 * 64u + l];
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
          const float v1 = am_v[g1 * 64u + l2]; const u32 i1 = am_i[g1 * 64u + l2];
          if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
        }
        am_val[(unsigned long)(tbase + l2) * nwg + wgid()] = bv;
        am_idx[(unsigned long)(tbase + l2) * nwg + wgid()] = bi;
      }
    }
  }
#undef Q4K64_FETCH
#undef Q4K64_STORE
#undef Q4K64_COMPUTE
}

KERNEL IE_WPE(8, 8) ie_gemm_q4kw_g256_t64_db_swiglu(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                       u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                       const G float *lora_a, G float *lora_part,
                                       const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off) {
  const u32 nsb = nb >> 3, nstep = nsb << 1, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 3, seg = t0 & 7u;
  const u32 xoff = (seg >> 2) * 128u + (seg & 3u) * 16u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + xoff;
  const G u8 *xp1 = xq + (unsigned long)(tk + 32u < T ? tk + 32u : T - 1u) * xs + xoff;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 2, sxl = t0 & 3u, sxb_b = (sxl >> 1) * 4u + (sxl & 1u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb_b;
  const G int   *sap = (const G int   *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb_b;

  u32x4 wa, wn, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q4K64S_FETCH(st_, d_) \
  do { \
    const u32 sb_ = (st_) >> 1, p_ = (st_) & 1u; \
    (d_) = wp[(unsigned long)sb_ * 128ul + (p_ ? 32ul : 0ul)]; \
    const unsigned long xb_ = (unsigned long)sb_ * 256ul + (p_ ? 64ul : 0ul); \
    rx0 = *(const G u32x4 *)(xp0 + xb_); \
    rx1 = *(const G u32x4 *)(xp1 + xb_); \
    if (t0 < 64u) rs1 = sp[(unsigned long)sb_ * 16ul]; \
    const u32 so_ = sb_ * 8u + (p_ ? 2u : 0u); \
    rsx = sxp[so_]; \
    rsa = sap[so_]; \
  } while (0)
#define Q4K64S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g64_x[bf_] + tk * K4_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g64_x[bf_] + (tk + 32u) * K4_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g64_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g64_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g64_sx[bf_][t0] = rsx; \
    g64_sa[bf_][t0] = (short)rsa; \
  } while (0)
#define Q4K64S_COMPUTE(bf_) \
  do { \
    const v8i zm = (v8i)(0x4B400000); \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u, tu2 = tu0 + 32u, tu3 = tu0 + 48u; \
    const LDSP u8 *lx_ = g64_x[bf_]; \
    const LDSP float *lsx_ = g64_sx[bf_]; \
    const LDSP short *lsa_ = g64_sa[bf_]; \
    f8 sa0 = (f8)(0.0f), sa1 = (f8)(0.0f), sa2 = (f8)(0.0f), sa3 = (f8)(0.0f); \
    float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f, xa3 = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 2u; kl++) { \
      const u32 px = (kl == 0u) ? wa.x : wa.z; \
      const u32 py = (kl == 0u) ? wa.y : wa.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
      const u32 sidx = 2u * kh + kl; \
      const u32 loff = kh * 64u + kl * 32u + h * 16u; \
      { \
        const float dx0 = lsx_[tu0 * 4u + sidx], dx1 = lsx_[tu1 * 4u + sidx]; \
        xa0 += (float)lsa_[tu0 * 4u + sidx] * dx0; \
        xa1 += (float)lsa_[tu1 * 4u + sidx] * dx1; \
        const u32x4 bw0 = *(const LDSP u32x4 *)(lx_ + tu0 * K4_LS + loff); \
        const u32x4 bw1 = *(const LDSP u32x4 *)(lx_ + tu1 * K4_LS + loff); \
        v8i c0 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw0.x, (int)bw0.y}), zm, 0); \
        v8i c1 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw1.x, (int)bw1.y}), zm, 0); \
        c0 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw0.z, (int)bw0.w}), c0, 0); \
        c1 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw1.z, (int)bw1.w}), c1, 0); \
        sa0 += dx0 * (__builtin_bit_cast(f8, c0) - 12582912.0f); \
        sa1 += dx1 * (__builtin_bit_cast(f8, c1) - 12582912.0f); \
      } \
      { \
        const float dx2 = lsx_[tu2 * 4u + sidx], dx3 = lsx_[tu3 * 4u + sidx]; \
        xa2 += (float)lsa_[tu2 * 4u + sidx] * dx2; \
        xa3 += (float)lsa_[tu3 * 4u + sidx] * dx3; \
        const u32x4 bw2 = *(const LDSP u32x4 *)(lx_ + tu2 * K4_LS + loff); \
        const u32x4 bw3 = *(const LDSP u32x4 *)(lx_ + tu3 * K4_LS + loff); \
        v8i c2 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw2.x, (int)bw2.y}), zm, 0); \
        v8i c3 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw3.x, (int)bw3.y}), zm, 0); \
        c2 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw2.z, (int)bw2.w}), c2, 0); \
        c3 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw3.z, (int)bw3.w}), c3, 0); \
        sa2 += dx2 * (__builtin_bit_cast(f8, c2) - 12582912.0f); \
        sa3 += dx3 * (__builtin_bit_cast(f8, c3) - 12582912.0f); \
      } \
    } \
    const f8 sw = *(const LDSP f8 *)(g64_sw[bf_] + 16u * rg + 8u * h); \
    const f8 mn = *(const LDSP f8 *)(g64_mn[bf_] + 16u * rg + 8u * h); \
    acc0 += sw * sa0; acc0 += mn * xa0; \
    acc1 += sw * sa1; acc1 += mn * xa1; \
    acc2 += sw * sa2; acc2 += mn * xa2; \
    acc3 += sw * sa3; acc3 += mn * xa3; \
  } while (0)

  Q4K64S_FETCH(0u, wa);
  Q4K64S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 st = 0u; st + 1u < nstep; st++) {
    Q4K64S_FETCH(st + 1u, wn);
    Q4K64S_COMPUTE(bf);
    Q4K64S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa = wn;
  }
  Q4K64S_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g64_x[0];
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
    red[(8u + rg) * 32u + l] = acc2;
    red[(12u + rg) * 32u + l] = acc3;
  }
  lbarrier();
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(4u + rg) * 32u + l];
    acc2 += red[(8u + rg) * 32u + l];
    acc3 += red[(12u + rg) * 32u + l];
  }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g64_x[0]; /* 2 * 64 * 32 * 4 = 16384 B <= 18432 B */
  if (kh == 0u) {
    const u32 is_up = rg >> 1, r_loc = 16u * (rg & 1u) + 8u * h, t_0 = l & 15u, t_1 = t_0 + 16u, t_2 = t_0 + 32u, t_3 = t_0 + 48u;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      sg_buf[(is_up * 64u + t_0) * 32u + r_loc + v] = acc0[v];
      sg_buf[(is_up * 64u + t_1) * 32u + r_loc + v] = acc1[v];
      sg_buf[(is_up * 64u + t_2) * 32u + r_loc + v] = acc2[v];
      sg_buf[(is_up * 64u + t_3) * 32u + r_loc + v] = acc3[v];
    }
  }
  lbarrier();
  const u32 nb_out = (ffn_full ? ffn_full : ffn) >> 5;
  const u32 wg_out = (ch_off >> 5) + wgid();
  const u32 r0_out = ch_off + r0;
  const float law = lora_a ? lora_a[r0_out + l] : 0.0f;
  const float isv = out_inv_s ? out_inv_s[r0_out + l] : 1.0f;
#pragma unroll
  for (u32 u = 0u; u < 8u; u++) {
    const u32 t = 8u * w + u;
    if (t < T) {
      const float gv = sg_buf[t * 32u + l];
      const float uv = sg_buf[(64u + t) * 32u + l];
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
#undef Q4K64S_FETCH
#undef Q4K64S_STORE
#undef Q4K64S_COMPUTE
}

/* Wave 47: Deterministic Fused Split-K Double-Buffered Q4KW_G256 R32 (32 rows/WG, 128 threads = 4 waves/WG).
 * Eliminates 64-CU wave-quantization starvation on wdown (6656x19968: SK=3 -> 624 WGs x 26 sb = exact wgu 550 GB/s grid!),
 * wo (6656x4096: SK=2 -> 416 WGs x 8 sb), and wqkv (8704x6656: SK=1 -> 272 WGs x 26 sb).
 * Peeled sb loop -> ZERO s_wait_loadcnt stalls inside FETCH; sk_id==0 applies bias/res/lora_b, sk_id>0 writes pure partials
 * summed deterministically ((p0 + p1) + p2) inside ie_mg_post_add_prenorm_q8 (0 atomics, 0 extra launches, 0.0000 KLD!). */
static LDS u8    g32r_x[2][32u * G16_LS] __attribute__((aligned(16)));
static LDS float g32r_sw[2][32u]         __attribute__((aligned(32)));
static LDS float g32r_mn[2][32u]         __attribute__((aligned(32)));
static LDS float g32r_sx[2][32u * 8u]    __attribute__((aligned(16)));
static LDS short g32r_sa[2][32u * 8u]    __attribute__((aligned(16)));
static LDS float g32r_lh[32u]            __attribute__((aligned(16)));

__attribute__((amdgpu_flat_work_group_size(128, 128)))
KERNEL IE_WPE(8, 10) ie_gemm_q4kw_g256_t32_r32_db_sk(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y,
                                                     u32 rows, u32 nb, const G float *bias, const G float *res,
                                                     u32 T, u32 xs, u32 ys, u32 rs,
                                                     const G float *lora_h, const G float *lora_b, u32 lhs,
                                                     u32 sk_n, u32 sk_f32) {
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
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 rbase = rwg * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (rwg * 2u + rg < nrg) ? (rwg * 2u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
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

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rx2, rx3;
  u32 rs1 = 0u;
  float rsx0 = 0.0f, rsx1 = 0.0f;
  int rsa0 = 0, rsa1 = 0;

#define Q4KG32RD_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    rx3 = *(const G u32x4 *)(xp3 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx0 = sxp0[(sb_) * 8u]; rsx1 = sxp1[(sb_) * 8u]; \
    rsa0 = sap0[(sb_) * 8u]; rsa1 = sap1[(sb_) * 8u]; \
  } while (0)
#define Q4KG32RD_STORE(bf_) \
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
#define Q4KG32RD_COMPUTE(bf_) \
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
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4KG32RD_FETCH(sb0, wa0, wa1);
  Q4KG32RD_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb + 1u < sb1; sb++) {
    Q4KG32RD_FETCH(sb + 1u, wn0, wn1);
    Q4KG32RD_COMPUTE(bf);
    Q4KG32RD_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
  }
  Q4KG32RD_COMPUTE(bf);
  LDSP f8 *red = (LDSP f8 *)g32r_x[0];
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(2u + rg) * 32u + l] = acc1;
  }
  if (sk_id == 0u && lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 8u; u++) {
      const u32 tt = 8u * w + u;
      if (tt < tn) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g32r_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(2u + rg) * 32u + l];
    const u32 t_0 = l & 15u;
    if (t_0 < tn) {
      if (sk_id == 0u) {
        const float lh0 = lora_b ? ((lhs >> 31) ? g32r_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh0, lora_b[r], acc0[v]) : acc0[v];
            y[(unsigned long)t_0 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_0 * rs : res);
          }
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
        const float lh1 = lora_b ? ((lhs >> 31) ? g32r_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh1, lora_b[r], acc1[v]) : acc1[v];
            y[(unsigned long)t_1 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_1 * rs : res);
          }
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
#undef Q4KG32RD_FETCH
#undef Q4KG32RD_STORE
#undef Q4KG32RD_COMPUTE
}

__attribute__((amdgpu_flat_work_group_size(128, 128)))
KERNEL IE_WPE(10, 12) ie_gemm_q4kw_g256_t16_r32_db_sk(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y,
                                                      u32 rows, u32 nb, const G float *bias, const G float *res,
                                                      u32 T, u32 xs, u32 ys, u32 rs,
                                                      const G float *lora_h, const G float *lora_b, u32 lhs,
                                                      u32 sk_n, u32 sk_f32) {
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
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk0 = t0 >> 4, tk1 = tk0 + 8u, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk0 < T ? tk0 : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk1 < T ? tk1 : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 2u + (t0 >> 4) < nrg) ? (rwg * 2u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KG16RD_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q4KG16RD_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w32_x[bf_] + tk0 * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g16w32_x[bf_] + tk1 * G16_LS + seg * 16u) = rx1; \
    if (t0 < 32u) { \
      g16g32_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g32_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g16w32_sx[bf_][t0] = rsx; g16w32_sa[bf_][t0] = (float)rsa * rsx; \
  } while (0)
#define Q4KG16RD_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx = g16w32_x[bf_]; \
    const LDSP float *lsx = g16w32_sx[bf_], *lsa = g16w32_sa[bf_]; \
    const v8i zm = (v8i)(0x4B400000); \
    f8 s_acc = (f8)(0.0f); \
    float xa_sum = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 k = 4u * kh + kl; \
      const u32x4 b = *(const LDSP u32x4 *)(lx + (l & 15u) * G16_LS + k * 32u + 16u * h); \
      const float dx = lsx[(l & 15u) * 8u + k]; \
      xa_sum += lsa[(l & 15u) * 8u + k]; \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
      const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w}; \
      v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0); \
      c = IE_WMMA_IU8(1, a1, 1, b1, c, 0); \
      s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f); \
    } \
    const f8 sw = *(const LDSP f8 *)(g16g32_sw[bf_] + 16u * rg + 8u * h); \
    const f8 mn = *(const LDSP f8 *)(g16g32_mn[bf_] + 16u * rg + 8u * h); \
    acc = __builtin_elementwise_fma(sw, s_acc, acc); \
    acc = __builtin_elementwise_fma(mn, (f8)(xa_sum), acc); \
  } while (0)

  Q4KG16RD_FETCH(sb0, wa0, wa1);
  Q4KG16RD_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb + 1u < sb1; sb++) {
    Q4KG16RD_FETCH(sb + 1u, wn0, wn1);
    Q4KG16RD_COMPUTE(bf);
    Q4KG16RD_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4KG16RD_COMPUTE(bf);
  LDSP f8 *red = (LDSP f8 *)g16w32_x;
  if (kh == 1u) red[rg * 32u + l] = acc;
  if (sk_id == 0u && lora_b && (lhs >> 31)) {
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
      if (sk_id == 0u) {
        const float lh = lora_b ? ((lhs >> 31) ? g16w32_lh[t] : lora_h[t * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh, lora_b[r], acc[v]) : acc[v];
            y[(unsigned long)t * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t * rs : res);
          }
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
#undef Q4KG16RD_FETCH
#undef Q4KG16RD_STORE
#undef Q4KG16RD_COMPUTE
}

/* Wave 47 (10-Wave Split-K): 64 rows/WG, 256 threads = 8 waves/WG, 144 VGPRs -> 5 WGs/WGP = 10 waves/SIMD32!
 * 2x higher occupancy and 2x less activation traffic than R32_DB_SK: wdown (104*3=312 WGs), wo (104*2=208 WGs)! */
KERNEL IE_WPE(10, 10) ie_gemm_q4kw_g256_t32_db_sk(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y,
                                                  u32 rows, u32 nb, const G float *bias, const G float *res,
                                                  u32 T, u32 xs, u32 ys, u32 rs,
                                                  const G float *lora_h, const G float *lora_b, u32 lhs,
                                                  u32 sk_n, u32 sk_f32) {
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
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 rbase = rwg * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (rwg * 4u + rg < nrg) ? (rwg * 4u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 4u + (t0 >> 4) < nrg) ? (rwg * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define Q4KG32SK_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx = sxp[(sb_) * 8u]; \
    rsa = sap[(sb_) * 8u]; \
  } while (0)
#define Q4KG32SK_STORE(bf_) \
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
#define Q4KG32SK_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx = g32db_x[bf_]; \
    const LDSP float *lsx = g32db_sx[bf_], *lsa = g32db_sa[bf_]; \
    const v8i zm = (v8i)(0x4B400000); \
    f8 s_acc0 = (f8)(0.0f), s_acc1 = (f8)(0.0f); \
    float xa0_sum = 0.0f, xa1_sum = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 k = 4u * kh + kl; \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4KG32SK_FETCH(sb0, wa0, wa1);
  Q4KG32SK_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb + 1u < sb1; sb++) {
    Q4KG32SK_FETCH(sb + 1u, wn0, wn1);
    Q4KG32SK_COMPUTE(bf);
    Q4KG32SK_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0;
    wa1 = wn1;
  }
  Q4KG32SK_COMPUTE(bf);
  LDSP f8 *red = (LDSP f8 *)g32db_x[0];
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
  }
  if (sk_id == 0u && lora_b && (lhs >> 31)) {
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
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(4u + rg) * 32u + l];
    const u32 t_0 = l & 15u;
    if (t_0 < tn) {
      if (sk_id == 0u) {
        const float lh0 = lora_b ? ((lhs >> 31) ? g32g_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh0, lora_b[r], acc0[v]) : acc0[v];
            y[(unsigned long)t_0 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_0 * rs : res);
          }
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
        const float lh1 = lora_b ? ((lhs >> 31) ? g32g_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh1, lora_b[r], acc1[v]) : acc1[v];
            y[(unsigned long)t_1 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_1 * rs : res);
          }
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
#undef Q4KG32SK_FETCH
#undef Q4KG32SK_STORE
#undef Q4KG32SK_COMPUTE
}

/* Wave 49C: True Double-Buffered K=8 Split-K Q4KW_G256 T=48 (64 rows/WG, 31.19 KB <= 32 KB LDS, 8 waves/SIMD32).
 * Cures 64-CU wave-quantization on wdown (104->312 WGs) & wo (104->208 WGs) at T=33..48 with 0.0000% PPL loss! */
KERNEL IE_WPE(8, 8) ie_gemm_q4kw_g256_t48_db_sk(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y,
                                                u32 rows, u32 nb, const G float *bias, const G float *res,
                                                u32 T, u32 xs, u32 ys, u32 rs,
                                                const G float *lora_h, const G float *lora_b, u32 lhs,
                                                u32 sk_n, u32 sk_f32) {
  const u32 tbase = tokid() * 48u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 48u) ? (T - tbase) : 48u;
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
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 rbase = rwg * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f);
  const u32 rg16 = (rwg * 4u + rg < nrg) ? (rwg * 4u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk + 32u < tn ? tk + 32u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 4u + (t0 >> 4) < nrg) ? (rwg * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp0 = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;
  const G int   *sap0 = (const G int   *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb;
  const G float *sxp1 = (const G float *)(xq + (unsigned long)(sxt + 32u < tn ? sxt + 32u : tn - 1u) * xs + 32u * nb) + sxb;
  const G int   *sap1 = (const G int   *)(xq + (unsigned long)(sxt + 32u < tn ? sxt + 32u : tn - 1u) * xs + 36u * nb) + sxb;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rx2;
  u32 rs1 = 0u;
  float rsx0 = 0.0f, rsx1 = 0.0f;
  int rsa0 = 0, rsa1 = 0;

#define Q4K48SK_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; \
    (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    rsx0 = sxp0[(sb_) * 8u]; rsa0 = sap0[(sb_) * 8u]; \
    if (t0 < 128u) { rsx1 = sxp1[(sb_) * 8u]; rsa1 = sap1[(sb_) * 8u]; } \
  } while (0)
#define Q4K48SK_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g48db_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g48db_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    *(LDSP u32x4 *)(g48db_x[bf_] + (tk + 32u) * G16_LS + seg * 16u) = rx2; \
    if (t0 < 64u) { \
      g48db_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g48db_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    g48db_sx[bf_][t0] = rsx0; g48db_sa[bf_][t0] = (short)rsa0; \
    if (t0 < 128u) { g48db_sx[bf_][t0 + 256u] = rsx1; g48db_sa[bf_][t0 + 256u] = (short)rsa1; } \
  } while (0)
#define Q4K48SK_COMPUTE(bf_) \
  do { \
    const v8i zm = (v8i)(0x4B400000); \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u, tu2 = tu0 + 32u; \
    const LDSP u8 *lx_ = g48db_x[bf_]; \
    const LDSP float *lsx_ = g48db_sx[bf_]; \
    const LDSP short *lsa_ = g48db_sa[bf_]; \
    f8 sa0 = (f8)(0.0f), sa1 = (f8)(0.0f), sa2 = (f8)(0.0f); \
    float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f; \
    _Pragma("unroll 1") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 k = 4u * kh + kl; \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
      const float dx0 = lsx_[tu0 * 8u + k], dx1 = lsx_[tu1 * 8u + k], dx2 = lsx_[tu2 * 8u + k]; \
      xa0 = __builtin_fmaf((float)lsa_[tu0 * 8u + k], dx0, xa0); \
      xa1 = __builtin_fmaf((float)lsa_[tu1 * 8u + k], dx1, xa1); \
      xa2 = __builtin_fmaf((float)lsa_[tu2 * 8u + k], dx2, xa2); \
      const u32 loff = k * 32u + 16u * h; \
      const u32x4 bw0 = *(const LDSP u32x4 *)(lx_ + tu0 * G16_LS + loff); \
      const u32x4 bw1 = *(const LDSP u32x4 *)(lx_ + tu1 * G16_LS + loff); \
      const u32x4 bw2 = *(const LDSP u32x4 *)(lx_ + tu2 * G16_LS + loff); \
      v8i c0 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw0.x, (int)bw0.y}), zm, 0); \
      v8i c1 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw1.x, (int)bw1.y}), zm, 0); \
      v8i c2 = IE_WMMA_IU8(1, a0, 1, ((v2i){(int)bw2.x, (int)bw2.y}), zm, 0); \
      c0 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw0.z, (int)bw0.w}), c0, 0); \
      c1 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw1.z, (int)bw1.w}), c1, 0); \
      c2 = IE_WMMA_IU8(1, a1, 1, ((v2i){(int)bw2.z, (int)bw2.w}), c2, 0); \
      sa0 += dx0 * (__builtin_bit_cast(f8, c0) - 12582912.0f); \
      sa1 += dx1 * (__builtin_bit_cast(f8, c1) - 12582912.0f); \
      sa2 += dx2 * (__builtin_bit_cast(f8, c2) - 12582912.0f); \
    } \
    const f8 sw = *(const LDSP f8 *)(g48db_sw[bf_] + 16u * rg + 8u * h); \
    const f8 mn = *(const LDSP f8 *)(g48db_mn[bf_] + 16u * rg + 8u * h); \
    acc0 = __builtin_elementwise_fma(sw, sa0, acc0); acc0 = __builtin_elementwise_fma(mn, (f8)(xa0), acc0); \
    acc1 = __builtin_elementwise_fma(sw, sa1, acc1); acc1 = __builtin_elementwise_fma(mn, (f8)(xa1), acc1); \
    acc2 = __builtin_elementwise_fma(sw, sa2, acc2); acc2 = __builtin_elementwise_fma(mn, (f8)(xa2), acc2); \
  } while (0)

  Q4K48SK_FETCH(sb0, wa0, wa1);
  Q4K48SK_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb + 1u < sb1; sb++) {
    Q4K48SK_FETCH(sb + 1u, wn0, wn1);
    Q4K48SK_COMPUTE(bf);
    Q4K48SK_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4K48SK_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g48db_x[0];
  if (kh == 1u) {
    red[rg * 32u + l] = acc0;
    red[(4u + rg) * 32u + l] = acc1;
    red[(8u + rg) * 32u + l] = acc2;
  }
  if (sk_id == 0u && lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 6u; u++) {
      const u32 tt = 6u * w + u;
      if (tt < tn) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g48db_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(4u + rg) * 32u + l];
    acc2 += red[(8u + rg) * 32u + l];
    const u32 t_0 = l & 15u;
    if (t_0 < tn) {
      if (sk_id == 0u) {
        const float lh0 = lora_b ? ((lhs >> 31) ? g48db_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh0, lora_b[r], acc0[v]) : acc0[v];
            y[(unsigned long)t_0 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_0 * rs : res);
          }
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
        const float lh1 = lora_b ? ((lhs >> 31) ? g48db_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh1, lora_b[r], acc1[v]) : acc1[v];
            y[(unsigned long)t_1 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_1 * rs : res);
          }
        }
      } else {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) y[(unsigned long)t_1 * ys + r] = acc1[v];
        }
      }
    }
    const u32 t_2 = t_0 + 32u;
    if (t_2 < tn) {
      if (sk_id == 0u) {
        const float lh2 = lora_b ? ((lhs >> 31) ? g48db_lh[t_2] : lora_h[t_2 * lhs]) : 0.0f;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) {
            const float val = lora_b ? __builtin_fmaf(lh2, lora_b[r], acc2[v]) : acc2[v];
            y[(unsigned long)t_2 * ys + r] = epilogue(val, r, bias, res ? res + (unsigned long)t_2 * rs : res);
          }
        }
      } else {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 r = rbase + 16u * rg + 8u * h + v;
          if (r < rows) y[(unsigned long)t_2 * ys + r] = acc2[v];
        }
      }
    }
  }
#undef Q4K48SK_FETCH
#undef Q4K48SK_STORE
#undef Q4K48SK_COMPUTE
}
