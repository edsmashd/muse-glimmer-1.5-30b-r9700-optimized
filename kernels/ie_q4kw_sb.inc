/* Wave 50B: Pure-INT32 Back-to-Back WMMA Q4KW_G256_SB Kernels (Per-256 Activation Scale Q8_G256).
 * Verified PPL on Muse Glimmer 1.5 30B: nat=2.7507 (vs 2.7508), c2=3.0099 (vs 3.0154) — 0.00% PPL loss!
 * Eliminates 75% of inner-loop VALU (v_sub/v_fma), eliminates s_acc0..3 (-16..-32 VGPRs), shrinks
 * scale LDS by 8x, and enables TRUE K=8 double-buffered T=64 (half the barriers of K=4 t64_db!). */

/* 0. Requantize standard Q8 (per-32 scale) -> Q8_G256 (1 scale D + pre-scaled xa=D*sum256 per 256-elem superblock).
 * Wave 76: 4-token-per-WG pipelined prefetch (grid = ((nsb+7)/8, (T+3)/4)) -> overlaps load latency across tokens! */
KERNEL ie_requant_sb256(const G u8 *qin, G u8 *qout, u32 nb, u32 is, u32 os, u32 T) {
  const u32 sb = wgid() * 8u + (tid() >> 5), l = lane();
  if (8u * sb >= nb) return;
  const u32 tbase = tokid() * 4u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 4u) ? (T - tbase) : 4u;
  const u32 blk = 8u * sb + (l >> 2), e0 = 8u * (l & 3u);
  typedef u32 rq_u32x2 __attribute__((ext_vector_type(2)));
  const G u8 *qi_cur = qin + (unsigned long)tbase * is;
  G u8 *qo_cur = qout + (unsigned long)tbase * os;
  float d_cur = ((const G float *)(qi_cur + 32u * nb))[blk];
  rq_u32x2 w2_cur = *(const G rq_u32x2 *)(qi_cur + blk * 32u + e0);
#pragma unroll 1
  for (u32 u = 0u; u < tn; u++) {
    float d_nxt = 0.0f;
    rq_u32x2 w2_nxt = {0u, 0u};
    if (u + 1u < tn) {
      const G u8 *qi_nxt = qi_cur + is;
      d_nxt = ((const G float *)(qi_nxt + 32u * nb))[blk];
      w2_nxt = *(const G rq_u32x2 *)(qi_nxt + blk * 32u + e0);
    }
    float v[8], m = 0.0f;
    const u32 w0 = w2_cur.x, w1 = w2_cur.y;
    v[0] = (float)(i8)(w0) * d_cur;
    v[1] = (float)(i8)(w0 >> 8) * d_cur;
    v[2] = (float)(i8)(w0 >> 16) * d_cur;
    v[3] = (float)(i8)(w0 >> 24) * d_cur;
    v[4] = (float)(i8)(w1) * d_cur;
    v[5] = (float)(i8)(w1 >> 8) * d_cur;
    v[6] = (float)(i8)(w1 >> 16) * d_cur;
    v[7] = (float)(i8)(w1 >> 24) * d_cur;
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) m = __builtin_fmaxf(m, __builtin_fabsf(v[e]));
    m = wave_max_pos(m);
    const float D = m * (1.0f / 127.0f);
    const float invD = (m != 0.0f) ? (127.0f / m) : 0.0f;
    int q[8];
    float sum = 0.0f;
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
      q[e] = (int)__builtin_roundf(v[e] * invD);
      sum += (float)q[e];
    }
    const u32 o0 = ((u32)(u8)(i8)q[0]) | (((u32)(u8)(i8)q[1]) << 8) | (((u32)(u8)(i8)q[2]) << 16) | (((u32)(u8)(i8)q[3]) << 24);
    const u32 o1 = ((u32)(u8)(i8)q[4]) | (((u32)(u8)(i8)q[5]) << 8) | (((u32)(u8)(i8)q[6]) << 16) | (((u32)(u8)(i8)q[7]) << 24);
    *(G rq_u32x2 *)(qo_cur + blk * 32u + e0) = (rq_u32x2){o0, o1};
    sum = wave_tree_f(sum);
    if (l == 0u) {
      ((G float *)(qo_cur + 32u * nb))[sb] = D;
      ((G float *)(qo_cur + 36u * nb))[sb] = D * sum;
    }
    qi_cur += is;
    qo_cur += os;
    d_cur = d_nxt;
    w2_cur = w2_nxt;
  }
}

/* Wave 60B: Shared 8-WG atomic Q8_32 -> Q8_SB256 tail for 32-row/WG SwiGLU kernels (-52 ie_requant_sb256 launches!) */
#define Q4SB_SWIGLU_FUSE_TAIL(last_lds_ptr_) \
  do { \
    if (fuse_sb) { \
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); \
      barrier(); \
      const u32 sb_ = (ch_off >> 8) + (wgid() >> 3); \
      LDSP u32 *last_f_ = (LDSP u32 *)(last_lds_ptr_); \
      if (t0 == 0u) { \
        const u32 prev_ = __scoped_atomic_fetch_add(sb_done + sb_, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); \
        last_f_[0] = (prev_ == 7u) ? 1u : 0u; \
      } \
      lbarrier(); \
      if (last_f_[0]) { \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); \
        if (t0 == 0u) __scoped_atomic_store_n(sb_done + sb_, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE); \
        const u32 blk_ = 8u * sb_ + (l >> 2), e0_ = 8u * (l & 3u); \
        typedef u32 rq2_u32x2_ __attribute__((ext_vector_type(2))); \
        for (u32 t_ = w; t_ < T; t_ += 8u) { \
          const G u8 *qin_ = oq_tmp + (unsigned long)t_ * oqs; \
          G u8 *qout_ = oq + (unsigned long)t_ * oqs; \
          const float d_ = ((const G float *)(qin_ + 32u * nb_out))[blk_]; \
          const rq2_u32x2_ w2_ = *(const G rq2_u32x2_ *)(qin_ + blk_ * 32u + e0_); \
          const u32 w0_ = w2_.x, w1_ = w2_.y; \
          float v_[8], m_ = 0.0f; \
          v_[0] = (float)(i8)(w0_) * d_;       v_[1] = (float)(i8)(w0_ >> 8) * d_; \
          v_[2] = (float)(i8)(w0_ >> 16) * d_; v_[3] = (float)(i8)(w0_ >> 24) * d_; \
          v_[4] = (float)(i8)(w1_) * d_;       v_[5] = (float)(i8)(w1_ >> 8) * d_; \
          v_[6] = (float)(i8)(w1_ >> 16) * d_; v_[7] = (float)(i8)(w1_ >> 24) * d_; \
          _Pragma("unroll") \
          for (u32 e_ = 0u; e_ < 8u; e_++) m_ = __builtin_fmaxf(m_, __builtin_fabsf(v_[e_])); \
          m_ = wave_max_pos(m_); \
          const float D_ = m_ * (1.0f / 127.0f); \
          const float invD_ = (m_ != 0.0f) ? (127.0f / m_) : 0.0f; \
          int qv_[8]; \
          float sum_ = 0.0f; \
          _Pragma("unroll") \
          for (u32 e_ = 0u; e_ < 8u; e_++) { qv_[e_] = (int)__builtin_roundf(v_[e_] * invD_); sum_ += (float)qv_[e_]; } \
          const u32 o0_ = ((u32)(u8)(i8)qv_[0]) | (((u32)(u8)(i8)qv_[1]) << 8) | (((u32)(u8)(i8)qv_[2]) << 16) | (((u32)(u8)(i8)qv_[3]) << 24); \
          const u32 o1_ = ((u32)(u8)(i8)qv_[4]) | (((u32)(u8)(i8)qv_[5]) << 8) | (((u32)(u8)(i8)qv_[6]) << 16) | (((u32)(u8)(i8)qv_[7]) << 24); \
          *(G rq2_u32x2_ *)(qout_ + blk_ * 32u + e0_) = (rq2_u32x2_){o0_, o1_}; \
          sum_ = wave_tree_f(sum_); \
          if (l == 0u) { \
            ((G float *)(qout_ + 32u * nb_out))[sb_] = D_; \
            ((G float *)(qout_ + 36u * nb_out))[sb_] = D_ * sum_; \
          } \
        } \
      } \
    } \
  } while (0)

/* ============================================================================
 * 0B. Wave 63A: T=1..16 True Double-Buffered Pure-INT32 WMMA Q4KW_G256_SB (10.0 KB LDS, <=108 VGPR -> 6 WGs/WGP!)
 *     Eliminates Q8_32 inner-loop FP32 VALU, 2x activation reads, and the T=15->16 cliff!
 * ============================================================================ */
static LDS u8    g16sb_x[2][16u * G16_LS] __attribute__((aligned(16))); /*  8,704 B */
static LDS float g16sb_sw[2][64u]         __attribute__((aligned(32))); /*    512 B */
static LDS float g16sb_mn[2][64u]         __attribute__((aligned(32))); /*    512 B */
static LDS float g16sb_sx[2][16u]         __attribute__((aligned(16))); /*    128 B */
static LDS float g16sb_sa[2][16u]         __attribute__((aligned(16))); /*    128 B */
static LDS float g16sb_lh[16u]            __attribute__((aligned(16))); /*     64 B -> 10,048 B total */

KERNEL IE_FWGS(256, 256) IE_WPE(12, 12) ie_gemm_q4kw_g256_t16_sb(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                                                 const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                                                 const G float *lora_h, const G float *lora_b, u32 lhs,
                                                                 G float *am_val, G u32 *am_idx) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f);
  const u32 rg16 = (wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB16_FETCH(sb_, d0_, d1_) \
  do { \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 16u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    __builtin_amdgcn_sched_barrier(0); \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
  } while (0)
#define Q4SB16_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    if (t0 < 64u) { \
      g16sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 16u) { g16sb_sx[bf_][t0] = rsx; g16sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q4SB16_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g16sb_x[bf_]; \
    const u32 tu0 = l & 15u; \
    v8i c0 = (v8i)(0x4B400000); \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4SB16_FETCH(0u, wa0, wa1);
  Q4SB16_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4SB16_FETCH(sb + 1u, wn0, wn1);
    Q4SB16_COMPUTE(bf);
    Q4SB16_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4SB16_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g16sb_x[0];
  if (kh == 1u) red[rg * 32u + l] = acc0;
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 2u; u++) {
      const u32 tt = 2u * w + u;
      if (tt < T) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g16sb_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (y) {
    if (kh == 0u) acc0 += red[rg * 32u + l];
    lbarrier();
    LDSP float *lt = (LDSP float *)g16sb_x[0];
    if (kh == 0u) {
      LDSP float *p0 = lt + (l & 15u) * 68u + 16u * rg + 8u * h;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) p0[v] = acc0[v];
    }
    lbarrier();
    const u32 tk_ = 2u * w + (l >> 4), c4_ = l & 15u;
    if (tk_ < T) {
      const float lh_ = lora_b ? ((lhs >> 31) ? g16sb_lh[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f;
      const u32 r4_ = rbase + 4u * c4_;
      f32x4 vv_ = *(const LDSP f32x4 *)(lt + tk_ * 68u + 4u * c4_);
      if ((rbase + 64u <= rows) && ((ys & 3u) == 0u) && (!res || ((rs & 3u) == 0u))) {
        if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_);
        if (bias) vv_ += *(const G f32x4 *)(bias + r4_);
        if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_);
        *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
      } else {
        const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res;
        if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); }
        if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); }
        if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); }
        if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); }
      }
    }
  } else if (am_val) {
    const u32 nv_tok = ys, nwg = rs;
    LDSP float *am_v = (LDSP float *)(g16sb_x[1]);
    LDSP u32   *am_i = (LDSP u32   *)(g16sb_x[1] + 256u);
    if (kh == 0u) {
      acc0 += red[rg * 32u + l];
      const u32 t_0 = l & 15u;
      float bv = -__builtin_inff(); u32 bi = 0u;
      if (t_0 < T) {
        const float lh0 = lora_b ? ((lhs >> 31) ? g16sb_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
      if (h == 0u && t_0 < T) { am_v[rg * 16u + t_0] = bv; am_i[rg * 16u + t_0] = bi; }
    }
    lbarrier();
    if (w == 0u && l < T) {
      float bv = am_v[l]; u32 bi = am_i[l];
#pragma unroll
      for (u32 g1 = 1u; g1 < 4u; g1++) {
        const float v1 = am_v[g1 * 16u + l]; const u32 i1 = am_i[g1 * 16u + l];
        if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
      }
      am_val[(unsigned long)l * nwg + wgid()] = bv;
      am_idx[(unsigned long)l * nwg + wgid()] = bi;
    }
  }
#undef Q4SB16_FETCH
#undef Q4SB16_STORE
#undef Q4SB16_COMPUTE
}

/* Wave 67B (V1): 32-row / 128-thread T=1..16 Pure-INT32 Q8_SB256 Q4KW_G256 + Coalesced f32x4 Epilogue!
 * Fixes the T<=16 wqkvg (8704 rows: 136=128+8 cliff -> 272 WGs) and wo (6656 rows: 104 -> 208 WGs) wave-tail! */
KERNEL IE_FWGS(128, 128) IE_WPE(8, 12) ie_gemm_q4kw_g256_t16_sb_r32(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                                                    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                                                    const G float *lora_h, const G float *lora_b, u32 lhs,
                                                                    G float *am_val, G u32 *am_idx) {
  (void)am_val; (void)am_idx;
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4;
  const u32 rbase = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f);
  const u32 rg16 = (wgid() * 2u + rg < nrg) ? (wgid() * 2u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u; /* 128 thr = 8 toks x 16 segs -> 2 loads for 16 toks */
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 8u < T ? tk + 8u : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 2u + (t0 >> 4) < nrg) ? (wgid() * 2u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB16R_FETCH(sb_, d0_, d1_) \
  do { \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 16u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    __builtin_amdgcn_sched_barrier(0); \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
  } while (0)
#define Q4SB16R_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g16sb_x[bf_] + (tk + 8u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 32u) { \
      g16sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 16u) { g16sb_sx[bf_][t0] = rsx; g16sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q4SB16R_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g16sb_x[bf_]; \
    const u32 tu0 = l & 15u; \
    v8i c0 = (v8i)(0x4B400000); \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4SB16R_FETCH(0u, wa0, wa1);
  Q4SB16R_STORE(0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4SB16R_FETCH(sb + 1u, wn0, wn1);
    Q4SB16R_COMPUTE(bf);
    Q4SB16R_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4SB16R_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g16sb_x[0];
  if (kh == 1u) red[rg * 32u + l] = acc0;
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 4u; u++) {
      const u32 tt = 4u * w + u;
      if (tt < T) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g16sb_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (y) {
    if (kh == 0u) acc0 += red[rg * 32u + l];
    lbarrier();
    LDSP float *lt = (LDSP float *)g16sb_x[0];
    if (kh == 0u) {
      LDSP float *p0 = lt + (l & 15u) * 36u + 16u * rg + 8u * h;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) p0[v] = acc0[v];
    }
    lbarrier();
    const u32 tk_ = 4u * w + (l >> 3), c4_ = l & 7u;
    if (tk_ < T) {
      const float lh_ = lora_b ? ((lhs >> 31) ? g16sb_lh[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f;
      const u32 r4_ = rbase + 4u * c4_;
      f32x4 vv_ = *(const LDSP f32x4 *)(lt + tk_ * 36u + 4u * c4_);
      if ((rbase + 32u <= rows) && ((ys & 3u) == 0u) && (!res || ((rs & 3u) == 0u))) {
        if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_);
        if (bias) vv_ += *(const G f32x4 *)(bias + r4_);
        if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_);
        *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
      } else {
        const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res;
        if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); }
        if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); }
        if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); }
        if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); }
      }
    }
  }
#undef Q4SB16R_FETCH
#undef Q4SB16R_STORE
#undef Q4SB16R_COMPUTE
}

KERNEL IE_FWGS(256, 256) IE_WPE(12, 12) ie_gemm_q4kw_g256_t16_sb_sk(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y,
                                                                    u32 rows, u32 nb, const G float *bias, const G float *res,
                                                                    u32 T, u32 xs, u32 ys, u32 rs,
                                                                    const G float *lora_h, const G float *lora_b, u32 lhs,
                                                                    u32 sk_n, u32 sk_f32) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4, nrg64 = (rows + 63u) >> 6;
  const u32 sk = (sk_n > 1u) ? sk_n : 1u;
  const u32 sk_id = (sk > 1u) ? (wgid() / nrg64) : 0u;
  const u32 rwg = wgid() - sk_id * nrg64;
  const u32 sb_per = (sk > 1u) ? ((nsb + sk - 1u) / sk) : nsb;
  const u32 sb0 = sk_id * sb_per;
  const u32 sb1 = (sb0 + sb_per < nsb) ? (sb0 + sb_per) : nsb;
  if (sb0 >= sb1) return;
  if (sk > 1u) y += (unsigned long)sk_id * (unsigned long)sk_f32;

  const u32 rbase = rwg * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f);
  const u32 rg16 = (rwg * 4u + rg < nrg) ? (rwg * 4u + rg) : (nrg - 1u);
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 4u + (t0 >> 4) < nrg) ? (rwg * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB16SK_FETCH(sb_, d0_, d1_) \
  do { \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 16u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    __builtin_amdgcn_sched_barrier(0); \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
  } while (0)
#define Q4SB16SK_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    if (t0 < 64u) { \
      g16sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 16u) { g16sb_sx[bf_][t0] = rsx; g16sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q4SB16SK_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g16sb_x[bf_]; \
    const u32 tu0 = l & 15u; \
    v8i c0 = (v8i)(0x4B400000); \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4SB16SK_FETCH(sb0, wa0, wa1);
  Q4SB16SK_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb + 1u < sb1; sb++) {
    Q4SB16SK_FETCH(sb + 1u, wn0, wn1);
    Q4SB16SK_COMPUTE(bf);
    Q4SB16SK_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4SB16SK_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g16sb_x[0];
  if (kh == 1u) red[rg * 32u + l] = acc0;
  if (sk_id == 0u && lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 2u; u++) {
      const u32 tt = 2u * w + u;
      if (tt < T) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g16sb_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) acc0 += red[rg * 32u + l];
  lbarrier();
  LDSP float *lt = (LDSP float *)g16sb_x[0];
  if (kh == 0u) {
    LDSP float *p0 = lt + (l & 15u) * 68u + 16u * rg + 8u * h;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) p0[v] = acc0[v];
  }
  lbarrier();
  const u32 tk_ = 2u * w + (l >> 4), c4_ = l & 15u;
  if (tk_ < T) {
    const u32 r4_ = rbase + 4u * c4_;
    f32x4 vv_ = *(const LDSP f32x4 *)(lt + tk_ * 68u + 4u * c4_);
    const int fast_f4 = (rbase + 64u <= rows) && ((ys & 3u) == 0u) && (sk_id != 0u || !res || ((rs & 3u) == 0u));
    if (sk_id == 0u) {
      const float lh_ = lora_b ? ((lhs >> 31) ? g16sb_lh[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f;
      if (fast_f4) {
        if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_);
        if (bias) vv_ += *(const G f32x4 *)(bias + r4_);
        if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_);
        *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
      } else {
        const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res;
        if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); }
        if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); }
        if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); }
        if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); }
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
#undef Q4SB16SK_FETCH
#undef Q4SB16SK_STORE
#undef Q4SB16SK_COMPUTE
}

/* Wave 63A: T=1..16 True Double-Buffered Pure-INT32 WMMA SwiGLU + 8-WG Atomic Q8_SB256 Tail (10.0 KB LDS, <=108 VGPR -> 6 WGs/WGP!) */
KERNEL IE_FWGS(256, 256) IE_WPE(12, 12) ie_gemm_q4kw_g256_t16_sb_swiglu(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                                        u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                                        const G float *lora_a, G float *lora_part,
                                                                        const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off,
                                                                        G u8 *oq_tmp, G u32 *sb_done) {
  const u32 nsb = nb >> 3, r0 = wgid() * 32u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f);
  const u32 rg16 = (rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u));
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB16S_FETCH(sb_, d0_, d1_) \
  do { \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 16u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    __builtin_amdgcn_sched_barrier(0); \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
  } while (0)
#define Q4SB16S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    if (t0 < 64u) { \
      g16sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 16u) { g16sb_sx[bf_][t0] = rsx; g16sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q4SB16S_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g16sb_x[bf_]; \
    const u32 tu0 = l & 15u; \
    v8i c0 = (v8i)(0x4B400000); \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4SB16S_FETCH(0u, wa0, wa1);
  Q4SB16S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4SB16S_FETCH(sb + 1u, wn0, wn1);
    Q4SB16S_COMPUTE(bf);
    Q4SB16S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4SB16S_COMPUTE(bf);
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
#undef Q4SB16S_FETCH
#undef Q4SB16S_STORE
#undef Q4SB16S_COMPUTE
}

/* ============================================================================
 * 1. T=17..32 True Double-Buffered Pure-INT32 WMMA Q4KW_G256_SB (19.0 KB LDS -> 12 waves/SIMD32!)
 * ============================================================================ */
static LDS u8    g32sb_x[2][32u * G16_LS] __attribute__((aligned(16))); /* 17,408 B */
static LDS float g32sb_sw[2][64u]         __attribute__((aligned(32))); /*    512 B */
static LDS float g32sb_mn[2][64u]         __attribute__((aligned(32))); /*    512 B */
static LDS float g32sb_sx[2][32u]         __attribute__((aligned(16))); /*    256 B */
static LDS float g32sb_sa[2][32u]         __attribute__((aligned(16))); /*    256 B */
static LDS float g32sb_lh[32u]            __attribute__((aligned(16))); /*    128 B -> 19,072 B total */

KERNEL IE_FWGS(256, 256) IE_WPE(12, 12) ie_gemm_q4kw_g256_t32_sb(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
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
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB32_FETCH(sb_, d0_, d1_) \
  do { \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 32u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    __builtin_amdgcn_sched_barrier(0); \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
  } while (0)
#define Q4SB32_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32sb_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g32sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 32u) { g32sb_sx[bf_][t0] = rsx; g32sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q4SB32_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g32sb_x[bf_]; \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u; \
    const v8i zm = (v8i)(0x4B400000); \
    v8i c0 = zm, c1 = zm; \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4SB32_FETCH(0u, wa0, wa1);
  Q4SB32_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4SB32_FETCH(sb + 1u, wn0, wn1);
    Q4SB32_COMPUTE(bf);
    Q4SB32_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4SB32_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g32sb_x[0];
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
        if (l == 0u) g32sb_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (y) {
    if (kh == 0u) { acc0 += red[rg * 32u + l]; acc1 += red[(4u + rg) * 32u + l]; }
    lbarrier();
    LDSP float *lt = (LDSP float *)g32sb_x[0];
    if (kh == 0u) {
      LDSP float *p0 = lt + (l & 15u) * 68u + 16u * rg + 8u * h;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) { p0[v] = acc0[v]; p0[16u * 68u + v] = acc1[v]; }
    }
    lbarrier();
    const int fast_f4 = (rbase + 64u <= rows) && ((ys & 3u) == 0u) && (!res || ((rs & 3u) == 0u));
    const u32 c4_ = l & 15u, r4_ = rbase + 4u * c4_;
#pragma unroll
    for (u32 u = 0u; u < 2u; u++) {
      const u32 tk_ = 4u * w + 2u * u + (l >> 4);
      if (tk_ < tn) {
        const float lh_ = lora_b ? ((lhs >> 31) ? g32sb_lh[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f;
        f32x4 vv_ = *(const LDSP f32x4 *)(lt + tk_ * 68u + 4u * c4_);
        if (fast_f4) {
          if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_);
          if (bias) vv_ += *(const G f32x4 *)(bias + r4_);
          if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_);
          *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
        } else {
          const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res;
          if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); }
          if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); }
          if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); }
          if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); }
        }
      }
    }
  } else if (am_val) {
    const u32 nv_tok = ys, nwg = rs;
    LDSP float *am_v = (LDSP float *)(g32sb_x[1]);
    LDSP u32   *am_i = (LDSP u32   *)(g32sb_x[1] + 512u);
    if (kh == 0u) {
      acc0 += red[rg * 32u + l];
      acc1 += red[(4u + rg) * 32u + l];
      const u32 t_0 = l & 15u, t_1 = t_0 + 16u;
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_0 < tn) {
          const float lh0 = lora_b ? ((lhs >> 31) ? g32sb_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
          const float lh1 = lora_b ? ((lhs >> 31) ? g32sb_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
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
#undef Q4SB32_FETCH
#undef Q4SB32_STORE
#undef Q4SB32_COMPUTE
}

KERNEL IE_FWGS(256, 256) IE_WPE(12, 12) ie_gemm_q4kw_g256_t32_sb_swiglu(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                      u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                      const G float *lora_a, G float *lora_part,
                                                      const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off,
                                                      G u8 *oq_tmp, G u32 *sb_done) {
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
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB32S_FETCH(sb_, d0_, d1_) \
  do { \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 32u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    __builtin_amdgcn_sched_barrier(0); \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
  } while (0)
#define Q4SB32S_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32sb_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g32sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 32u) { g32sb_sx[bf_][t0] = rsx; g32sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q4SB32S_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g32sb_x[bf_]; \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u; \
    const v8i zm = (v8i)(0x4B400000); \
    v8i c0 = zm, c1 = zm; \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4SB32S_FETCH(0u, wa0, wa1);
  Q4SB32S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4SB32S_FETCH(sb + 1u, wn0, wn1);
    Q4SB32S_COMPUTE(bf);
    Q4SB32S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4SB32S_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g32sb_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; }
  lbarrier();
  LDSP float *sg_buf = (LDSP float *)g32sb_x[1];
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
#undef Q4SB32S_FETCH
#undef Q4SB32S_STORE
#undef Q4SB32S_COMPUTE
}

/* Wave 60B: Deterministic Split-K True Double-Buffered Pure-INT32 T=17..32 Q4KW_G256_SB (19.0 KB LDS, <=128 VGPR -> 6 WGs/WGP!) */
KERNEL IE_FWGS(256, 256) IE_WPE(12, 12) ie_gemm_q4kw_g256_t32_sb_sk(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y,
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
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB32SK_FETCH(sb_, d0_, d1_) \
  do { \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 32u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    __builtin_amdgcn_sched_barrier(0); \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
  } while (0)
#define Q4SB32SK_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32sb_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g32sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 32u) { g32sb_sx[bf_][t0] = rsx; g32sb_sa[bf_][t0] = rsa; } \
  } while (0)
#define Q4SB32SK_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g32sb_x[bf_]; \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u; \
    const v8i zm = (v8i)(0x4B400000); \
    v8i c0 = zm, c1 = zm; \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4SB32SK_FETCH(sb0, wa0, wa1);
  Q4SB32SK_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb + 1u < sb1; sb++) {
    Q4SB32SK_FETCH(sb + 1u, wn0, wn1);
    Q4SB32SK_COMPUTE(bf);
    Q4SB32SK_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4SB32SK_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g32sb_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; }
  if (sk_id == 0u && lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 4u; u++) {
      const u32 tt = 4u * w + u;
      if (tt < tn) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g32sb_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) { acc0 += red[rg * 32u + l]; acc1 += red[(4u + rg) * 32u + l]; }
  lbarrier();
  LDSP float *lt = (LDSP float *)g32sb_x[0];
  if (kh == 0u) {
    LDSP float *p0 = lt + (l & 15u) * 68u + 16u * rg + 8u * h;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) { p0[v] = acc0[v]; p0[16u * 68u + v] = acc1[v]; }
  }
  lbarrier();
  const int fast_f4 = (rbase + 64u <= rows) && ((ys & 3u) == 0u) && (sk_id != 0u || !res || ((rs & 3u) == 0u));
  const u32 c4_ = l & 15u, r4_ = rbase + 4u * c4_;
#pragma unroll
  for (u32 u = 0u; u < 2u; u++) {
    const u32 tk_ = 4u * w + 2u * u + (l >> 4);
    if (tk_ < tn) {
      f32x4 vv_ = *(const LDSP f32x4 *)(lt + tk_ * 68u + 4u * c4_);
      if (sk_id == 0u) {
        const float lh_ = lora_b ? ((lhs >> 31) ? g32sb_lh[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f;
        if (fast_f4) {
          if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_);
          if (bias) vv_ += *(const G f32x4 *)(bias + r4_);
          if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_);
          *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
        } else {
          const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res;
          if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); }
          if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); }
          if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); }
          if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); }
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
#undef Q4SB32SK_FETCH
#undef Q4SB32SK_STORE
#undef Q4SB32SK_COMPUTE
}

/* ============================================================================
 * 2. T=33..48 True Double-Buffered Pure-INT32 WMMA Q4KW_G256_SB (Wave 59B: 26,048 B LDS XOR-swizzle -> 5 WGs/WGP = 160 WGs!)
 * ============================================================================ */
#define G48_LS 256u
typedef f16 q4sb_h8 __attribute__((ext_vector_type(8)));
static LDS u8    g48sb_x[2][48u * G48_LS] __attribute__((aligned(16))); /* 24,576 B */
static LDS f16   g48sb_sw[2][64u]         __attribute__((aligned(32))); /*    256 B */
static LDS f16   g48sb_mn[2][64u]         __attribute__((aligned(32))); /*    256 B */
static LDS float g48sb_sx[2][48u]         __attribute__((aligned(16))); /*    384 B */
static LDS float g48sb_sa[2][48u]         __attribute__((aligned(16))); /*    384 B */
static LDS float g48sb_lh[48u]            __attribute__((aligned(16))); /*    192 B -> 26,048 B total (5*26048=130240<=131072!) */

KERNEL IE_WPE(10, 10) ie_gemm_q4kw_g256_t48_sb(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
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
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rx2;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB48_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 48u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
  } while (0)
#define Q4SB48_STORE(bf_) \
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
#define Q4SB48_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g48sb_x[bf_]; \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u, tu2 = tu0 + 32u, swr_ = tu0 & 7u; \
    const v8i zm = (v8i)(0x4B400000); \
    v8i c0 = zm, c1 = zm, c2 = zm; \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4SB48_FETCH(0u, wa0, wa1);
  Q4SB48_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4SB48_FETCH(sb + 1u, wn0, wn1);
    Q4SB48_COMPUTE(bf);
    Q4SB48_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4SB48_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g48sb_x[0];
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
        if (l == 0u) g48sb_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (y) {
    if (kh == 0u) { acc0 += red[rg * 32u + l]; acc1 += red[(4u + rg) * 32u + l]; acc2 += red[(8u + rg) * 32u + l]; }
    lbarrier();
    LDSP float *lt = (LDSP float *)g48sb_x[0];
    if (kh == 0u) {
      LDSP float *p0 = lt + (l & 15u) * 68u + 16u * rg + 8u * h;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) { p0[v] = acc0[v]; p0[16u * 68u + v] = acc1[v]; p0[32u * 68u + v] = acc2[v]; }
    }
    lbarrier();
    const int fast_f4 = (rbase + 64u <= rows) && ((ys & 3u) == 0u) && (!res || ((rs & 3u) == 0u));
    const u32 c4_ = l & 15u, r4_ = rbase + 4u * c4_;
#pragma unroll
    for (u32 u = 0u; u < 3u; u++) {
      const u32 tk_ = 6u * w + 2u * u + (l >> 4);
      if (tk_ < tn) {
        const float lh_ = lora_b ? ((lhs >> 31) ? g48sb_lh[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f;
        f32x4 vv_ = *(const LDSP f32x4 *)(lt + tk_ * 68u + 4u * c4_);
        if (fast_f4) {
          if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_);
          if (bias) vv_ += *(const G f32x4 *)(bias + r4_);
          if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_);
          *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
        } else {
          const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res;
          if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); }
          if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); }
          if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); }
          if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); }
        }
      }
    }
  } else if (am_val) {
    const u32 nv_tok = ys, nwg = rs;
    LDSP float *am_v = (LDSP float *)(g48sb_x[1]);
    LDSP u32   *am_i = (LDSP u32   *)(g48sb_x[1] + 768u);
    if (kh == 0u) {
      acc0 += red[rg * 32u + l]; acc1 += red[(4u + rg) * 32u + l]; acc2 += red[(8u + rg) * 32u + l];
      const u32 t_0 = l & 15u, t_1 = t_0 + 16u, t_2 = t_0 + 32u;
      {
        float bv = -__builtin_inff(); u32 bi = 0u;
        if (t_0 < tn) {
          const float lh0 = lora_b ? ((lhs >> 31) ? g48sb_lh[t_0] : lora_h[t_0 * lhs]) : 0.0f;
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
          const float lh1 = lora_b ? ((lhs >> 31) ? g48sb_lh[t_1] : lora_h[t_1 * lhs]) : 0.0f;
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
          const float lh2 = lora_b ? ((lhs >> 31) ? g48sb_lh[t_2] : lora_h[t_2 * lhs]) : 0.0f;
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
#undef Q4SB48_FETCH
#undef Q4SB48_STORE
#undef Q4SB48_COMPUTE
}

KERNEL IE_WPE(10, 10) ie_gemm_q4kw_g256_t48_sb_swiglu(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                     u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                     const G float *lora_a, G float *lora_part,
                                                     const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off,
                                                     G u8 *oq_tmp, G u32 *sb_done) {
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
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rx2;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB48S_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 48u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
  } while (0)
#define Q4SB48S_STORE(bf_) \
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
#define Q4SB48S_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g48sb_x[bf_]; \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u, tu2 = tu0 + 32u, swr_ = tu0 & 7u; \
    const v8i zm = (v8i)(0x4B400000); \
    v8i c0 = zm, c1 = zm, c2 = zm; \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4SB48S_FETCH(0u, wa0, wa1);
  Q4SB48S_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4SB48S_FETCH(sb + 1u, wn0, wn1);
    Q4SB48S_COMPUTE(bf);
    Q4SB48S_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4SB48S_COMPUTE(bf);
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
#undef Q4SB48S_FETCH
#undef Q4SB48S_STORE
#undef Q4SB48S_COMPUTE
}

KERNEL IE_WPE(10, 10) ie_gemm_q4kw_g256_t48_sb_sk(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y,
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
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rx2;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB48SK_FETCH(sb_, d0_, d1_) \
  do { \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
    if (t0 < 48u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
  } while (0)
#define Q4SB48SK_STORE(bf_) \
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
#define Q4SB48SK_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g48sb_x[bf_]; \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u, tu2 = tu0 + 32u, swr_ = tu0 & 7u; \
    const v8i zm = (v8i)(0x4B400000); \
    v8i c0 = zm, c1 = zm, c2 = zm; \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4SB48SK_FETCH(sb0, wa0, wa1);
  Q4SB48SK_STORE(0u);
  barrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = sb0; sb + 1u < sb1; sb++) {
    Q4SB48SK_FETCH(sb + 1u, wn0, wn1);
    Q4SB48SK_COMPUTE(bf);
    Q4SB48SK_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4SB48SK_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g48sb_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; red[(8u + rg) * 32u + l] = acc2; }
  if (sk_id == 0u && lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 6u; u++) {
      const u32 tt = 6u * w + u;
      if (tt < tn) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g48sb_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (kh == 0u) { acc0 += red[rg * 32u + l]; acc1 += red[(4u + rg) * 32u + l]; acc2 += red[(8u + rg) * 32u + l]; }
  lbarrier();
  LDSP float *lt = (LDSP float *)g48sb_x[0];
  if (kh == 0u) {
    LDSP float *p0 = lt + (l & 15u) * 68u + 16u * rg + 8u * h;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) { p0[v] = acc0[v]; p0[16u * 68u + v] = acc1[v]; p0[32u * 68u + v] = acc2[v]; }
  }
  lbarrier();
  const int fast_f4 = (rbase + 64u <= rows) && ((ys & 3u) == 0u) && (sk_id != 0u || !res || ((rs & 3u) == 0u));
  const u32 c4_ = l & 15u, r4_ = rbase + 4u * c4_;
#pragma unroll
  for (u32 u = 0u; u < 3u; u++) {
    const u32 tk_ = 6u * w + 2u * u + (l >> 4);
    if (tk_ < tn) {
      f32x4 vv_ = *(const LDSP f32x4 *)(lt + tk_ * 68u + 4u * c4_);
      if (sk_id == 0u) {
        const float lh_ = lora_b ? ((lhs >> 31) ? g48sb_lh[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f;
        if (fast_f4) {
          if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_);
          if (bias) vv_ += *(const G f32x4 *)(bias + r4_);
          if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_);
          *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
        } else {
          const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res;
          if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); }
          if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); }
          if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); }
          if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); }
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
#undef Q4SB48SK_FETCH
#undef Q4SB48SK_STORE
#undef Q4SB48SK_COMPUTE
}

/* ============================================================================
 * 3. Wave 78C-1: T=49..64 Quarter-SB (64B) 4rg x 2wx Pure-INT32 WMMA Q4KW_G256_SB
 *    - 11,264 B LDS (3x smaller than W77 33,792 B -> 6+ WGs/WGP = 3 WGs/CU!)
 *    - ~105 VGPR (zero kh split-K reduction, 2 accumulators/wave -> kills T=64 cliff!)
 *    - Coalesced 128-bit f32x4 store epilogue + 16-SB deferred mn*sa (0.0000 KLD!)
 * ============================================================================ */
#define G64_LS 80u
static LDS u8    g64sb_x[2][64u * G64_LS] __attribute__((aligned(16))); /* 10,240 B */
static LDS f16   g64sb_sw[2][64u]         __attribute__((aligned(32))); /*    256 B */
static LDS f16   g64sb_mn[2][64u]         __attribute__((aligned(32))); /*    256 B */
static LDS float g64sb_sx[2][64u]         __attribute__((aligned(16))); /*    512 B */
static LDS float g64sb_sa[2][64u]         __attribute__((aligned(16))); /*    512 B */
static LDS float g64sb_lh[64u]            __attribute__((aligned(16))); /*    256 B -> 12,032 B total (3 WGs/CU!) */

KERNEL IE_FWGS(256, 256) IE_WPE(8, 12) ie_gemm_q4kw_g256_t64_sb(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                             const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                             const G float *lora_h, const G float *lora_b, u32 lhs,
                                             G float *am_val, G u32 *am_idx) {
  const u32 tbase = __builtin_amdgcn_readfirstlane(tokid() * 64u);
  if (tbase >= T) return;
  const u32 tn = __builtin_amdgcn_readfirstlane((T - tbase < 64u) ? (T - tbase) : 64u);
  xq += (unsigned long)tbase * xs;
  if (y) y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 nsb = __builtin_amdgcn_readfirstlane(nb >> 3);
  const u32 nstep = __builtin_amdgcn_readfirstlane(nsb << 2);
  const u32 nrg = __builtin_amdgcn_readfirstlane((rows + 15u) >> 4);
  const u32 rbase = __builtin_amdgcn_readfirstlane(wgid() * 64u);
  const u32 t0 = tid(), w = __builtin_amdgcn_readfirstlane(t0 >> 5), l = lane(), h = l >> 4, t_lo = l & 15u;
  const u32 rg = __builtin_amdgcn_readfirstlane(w >> 1), wx = __builtin_amdgcn_readfirstlane(w & 1u);
  const u32 tx0 = 32u * wx + t_lo;

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  v8i ic0 = (v8i)(0x4B400000), ic1 = (v8i)(0x4B400000);

  const u32 rg16 = __builtin_amdgcn_readfirstlane((wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u));
  const G u32x4 *wp = qw + ((unsigned long)rg16 * nsb) * 128ul + l;
  const u32 tk = t0 >> 2, seg = t0 & 3u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 wa, wn, rx0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB64_FETCH(st_, d_) \
  do { \
    const u32 sb_ = (st_) >> 2, ks_ = (st_) & 3u; \
    (d_) = wp[(unsigned long)sb_ * 128ul + (unsigned long)ks_ * 32ul]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(st_) * 64ul); \
    if (ks_ == 0u && t0 < 64u) { rs1 = sp[(unsigned long)sb_ * 16ul]; rsx = sxp[sb_]; rsa = sap[sb_]; } \
  } while (0)
#define Q4SB64_STORE(bf_, st_) \
  do { \
    *(LDSP u32x4 *)(g64sb_x[bf_] + tk * G64_LS + seg * 16u) = rx0; \
    if (((st_) & 3u) == 0u && t0 < 64u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      g64sb_sw[sbf_][t0] = __builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g64sb_mn[sbf_][t0] = __builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
      g64sb_sx[sbf_][t0] = rsx; \
      g64sb_sa[sbf_][t0] = rsa; \
    } \
  } while (0)
#define Q4SB64_WMMA(lx_, o_off_, wx_, wy_) \
  do { \
    const v2i a0_ = {(int)((wx_) & 0x0F0F0F0Fu), (int)((wy_) & 0x0F0F0F0Fu)}; \
    const v2i a1_ = {(int)(((wx_) >> 4) & 0x0F0F0F0Fu), (int)(((wy_) >> 4) & 0x0F0F0F0Fu)}; \
    const u32x4 b0_ = *(const LDSP u32x4 *)((lx_) + tx0 * G64_LS + (o_off_)); \
    const u32x4 b1_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 16u) * G64_LS + (o_off_)); \
    ic0 = IE_WMMA_IU8(1, a0_, 1, ((v2i){(int)b0_.x, (int)b0_.y}), ic0, 0); \
    ic1 = IE_WMMA_IU8(1, a0_, 1, ((v2i){(int)b1_.x, (int)b1_.y}), ic1, 0); \
    ic0 = IE_WMMA_IU8(1, a1_, 1, ((v2i){(int)b0_.z, (int)b0_.w}), ic0, 0); \
    ic1 = IE_WMMA_IU8(1, a1_, 1, ((v2i){(int)b1_.z, (int)b1_.w}), ic1, 0); \
  } while (0)
#define Q4SB64_COMPUTE(bf_, st_) \
  do { \
    const LDSP u8 *lx_ = g64sb_x[bf_]; \
    Q4SB64_WMMA(lx_, 16u * h,       wa.x, wa.y); \
    Q4SB64_WMMA(lx_, 32u + 16u * h, wa.z, wa.w); \
    if (((st_) & 3u) == 3u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      const q4sb_h8 swh_ = *(const LDSP q4sb_h8 *)(g64sb_sw[sbf_] + 16u * rg + 8u * h); \
      const f8 sw_ = {(float)swh_[0], (float)swh_[1], (float)swh_[2], (float)swh_[3], (float)swh_[4], (float)swh_[5], (float)swh_[6], (float)swh_[7]}; \
      const q4sb_h8 mnh_ = *(const LDSP q4sb_h8 *)(g64sb_mn[sbf_] + 16u * rg + 8u * h); \
      const f8 mn_ = {(float)mnh_[0], (float)mnh_[1], (float)mnh_[2], (float)mnh_[3], (float)mnh_[4], (float)mnh_[5], (float)mnh_[6], (float)mnh_[7]}; \
      acc0 = __builtin_elementwise_fma(sw_ * (f8)(g64sb_sx[sbf_][tx0]),       __builtin_bit_cast(f8, ic0) - 12582912.0f, __builtin_elementwise_fma(mn_, (f8)(g64sb_sa[sbf_][tx0]),       acc0)); \
      acc1 = __builtin_elementwise_fma(sw_ * (f8)(g64sb_sx[sbf_][tx0 + 16u]), __builtin_bit_cast(f8, ic1) - 12582912.0f, __builtin_elementwise_fma(mn_, (f8)(g64sb_sa[sbf_][tx0 + 16u]), acc1)); \
      ic0 = (v8i)(0x4B400000); ic1 = (v8i)(0x4B400000); \
    } \
  } while (0)

  Q4SB64_FETCH(0u, wa);
  Q4SB64_STORE(0u, 0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 st = 0u; st + 1u < nstep; st++) {
    Q4SB64_FETCH(st + 1u, wn);
    Q4SB64_COMPUTE(bf, st);
    Q4SB64_STORE(bf ^ 1u, st + 1u);
    lbarrier();
    bf ^= 1u;
    wa = wn;
  }
  Q4SB64_COMPUTE(bf, nstep - 1u);
  lbarrier();
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 8u; u++) {
      const u32 tt = 8u * w + u;
      if (tt < tn) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g64sb_lh[tt] = s;
      }
    }
    lbarrier();
  }
  if (y) {
    /* 2-pass coalesced 128-bit f32x4 epilogue inside 10,240 B g64sb_x[0..1] (32 * 68 * 4 = 8,704 B) */
    LDSP float *lt = (LDSP float *)g64sb_x[0];
    const int fast_f4 = (rbase + 64u <= rows) && ((ys & 3u) == 0u) && (!res || ((rs & 3u) == 0u));
#define Q4SB64_COAL_PASS(t_off_, acc_) \
    do { \
      LDSP float *p0_ = lt + (16u * wx + t_lo) * 68u + 16u * rg + 8u * h; \
      _Pragma("unroll") for (u32 v_ = 0u; v_ < 8u; v_++) p0_[v_] = (acc_)[v_]; \
      lbarrier(); \
      _Pragma("unroll") \
      for (u32 u_ = 0u; u_ < 4u; u_++) { \
        const u32 loc_t_ = 4u * w + u_; \
        const u32 tk_ = (loc_t_ < 16u) ? ((t_off_) + loc_t_) : (32u + (t_off_) + (loc_t_ - 16u)); \
        if (tk_ < tn && l < 16u) { \
          const float lh_ = lora_b ? ((lhs >> 31) ? g64sb_lh[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f; \
          const u32 r4_ = rbase + 4u * l; \
          f32x4 vv_ = *(const LDSP f32x4 *)(lt + loc_t_ * 68u + 4u * l); \
          if (fast_f4) { \
            if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_); \
            if (bias) vv_ += *(const G f32x4 *)(bias + r4_); \
            if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_); \
            *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_; \
          } else { \
            const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res; \
            if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); } \
            if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); } \
            if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); } \
            if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); } \
          } \
        } \
      } \
      lbarrier(); \
    } while (0)
    Q4SB64_COAL_PASS(0u,  acc0);
    Q4SB64_COAL_PASS(16u, acc1);
#undef Q4SB64_COAL_PASS
  } else if (am_val) {
    const u32 nv_tok = ys, nwg = rs;
    LDSP float *am_v = (LDSP float *)(g64sb_x[0]);
    LDSP u32   *am_i = (LDSP u32   *)(g64sb_x[0] + 1024u);
    #define Q4SB64_AM(tt_, acc_) do { \
      float bv = -__builtin_inff(); u32 bi = 0u; \
      if ((tt_) < tn) { \
        const float lh_ = lora_b ? ((lhs >> 31) ? g64sb_lh[tt_] : lora_h[(tt_) * lhs]) : 0.0f; \
        _Pragma("unroll") for (u32 v = 0u; v < 8u; v++) { \
          const u32 r = rbase + 16u * rg + 8u * h + v; \
          if (r < nv_tok) { \
            float val = lora_b ? __builtin_fmaf(lh_, lora_b[r], (acc_)[v]) : (acc_)[v]; \
            if (bias) val += bias[r]; \
            if (val > bv || (val == bv && r < bi)) { bv = val; bi = r; } \
          } \
        } \
      } \
      const float bv2 = I2F(xrow_i(F2I(bv))); const u32 bi2 = xrow_i(bi); \
      if (bv2 > bv || (bv2 == bv && bi2 < bi)) { bv = bv2; bi = bi2; } \
      if (h == 0u && (tt_) < tn) { am_v[rg * 64u + (tt_)] = bv; am_i[rg * 64u + (tt_)] = bi; } \
    } while (0)
    Q4SB64_AM(tx0, acc0); Q4SB64_AM(tx0 + 16u, acc1);
    #undef Q4SB64_AM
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
#undef Q4SB64_FETCH
#undef Q4SB64_STORE
#undef Q4SB64_WMMA
#undef Q4SB64_COMPUTE
}

KERNEL IE_FWGS(256, 256) IE_WPE(8, 12) ie_gemm_q4kw_g256_t64_sb_swiglu(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
                                                    u32 ffn, u32 nb, u32 T, u32 xs, u32 ys, u32 oqs,
                                                    const G float *lora_a, G float *lora_part,
                                                    const G float *out_inv_s, u32 out_rht32, u32 ffn_full, u32 ch_off,
                                                    G u8 *oq_tmp, G u32 *sb_done) {
  const u32 nsb = __builtin_amdgcn_readfirstlane(nb >> 3);
  const u32 nstep = __builtin_amdgcn_readfirstlane(nsb << 2);
  const u32 r0 = __builtin_amdgcn_readfirstlane(wgid() * 32u);
  const u32 t0 = tid(), w = __builtin_amdgcn_readfirstlane(t0 >> 5), l = lane(), h = l >> 4, t_lo = l & 15u;
  const u32 rg = __builtin_amdgcn_readfirstlane(w >> 1), wx = __builtin_amdgcn_readfirstlane(w & 1u);
  const u32 tx0 = 32u * wx + t_lo;

  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  v8i ic0 = (v8i)(0x4B400000), ic1 = (v8i)(0x4B400000);

  const u32 rg16 = __builtin_amdgcn_readfirstlane((rg < 2u) ? ((r0 >> 4) + rg) : (((ffn + r0) >> 4) + (rg - 2u)));
  const G u32x4 *wp = qw + ((unsigned long)rg16 * nsb) * 128ul + l;
  const u32 tk = t0 >> 2, seg = t0 & 3u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 2u) ? ((r0 >> 4) + srg_loc) : (((ffn + r0) >> 4) + (srg_loc - 2u));
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  u32x4 wa, wn, rx0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB64S_FETCH(st_, d_) \
  do { \
    const u32 sb_ = (st_) >> 2, ks_ = (st_) & 3u; \
    (d_) = wp[(unsigned long)sb_ * 128ul + (unsigned long)ks_ * 32ul]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(st_) * 64ul); \
    if (ks_ == 0u && t0 < 64u) { rs1 = sp[(unsigned long)sb_ * 16ul]; rsx = sxp[sb_]; rsa = sap[sb_]; } \
  } while (0)
#define Q4SB64S_STORE(bf_, st_) \
  do { \
    *(LDSP u32x4 *)(g64sb_x[bf_] + tk * G64_LS + seg * 16u) = rx0; \
    if (((st_) & 3u) == 0u && t0 < 64u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      g64sb_sw[sbf_][t0] = __builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g64sb_mn[sbf_][t0] = __builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
      g64sb_sx[sbf_][t0] = rsx; \
      g64sb_sa[sbf_][t0] = rsa; \
    } \
  } while (0)
#define Q4SB64S_WMMA(lx_, o_off_, wx_, wy_) \
  do { \
    const v2i a0_ = {(int)((wx_) & 0x0F0F0F0Fu), (int)((wy_) & 0x0F0F0F0Fu)}; \
    const v2i a1_ = {(int)(((wx_) >> 4) & 0x0F0F0F0Fu), (int)(((wy_) >> 4) & 0x0F0F0F0Fu)}; \
    const u32x4 b0_ = *(const LDSP u32x4 *)((lx_) + tx0 * G64_LS + (o_off_)); \
    const u32x4 b1_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 16u) * G64_LS + (o_off_)); \
    ic0 = IE_WMMA_IU8(1, a0_, 1, ((v2i){(int)b0_.x, (int)b0_.y}), ic0, 0); \
    ic1 = IE_WMMA_IU8(1, a0_, 1, ((v2i){(int)b1_.x, (int)b1_.y}), ic1, 0); \
    ic0 = IE_WMMA_IU8(1, a1_, 1, ((v2i){(int)b0_.z, (int)b0_.w}), ic0, 0); \
    ic1 = IE_WMMA_IU8(1, a1_, 1, ((v2i){(int)b1_.z, (int)b1_.w}), ic1, 0); \
  } while (0)
#define Q4SB64S_COMPUTE(bf_, st_) \
  do { \
    const LDSP u8 *lx_ = g64sb_x[bf_]; \
    Q4SB64S_WMMA(lx_, 16u * h,       wa.x, wa.y); \
    Q4SB64S_WMMA(lx_, 32u + 16u * h, wa.z, wa.w); \
    if (((st_) & 3u) == 3u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      const q4sb_h8 swh_ = *(const LDSP q4sb_h8 *)(g64sb_sw[sbf_] + 16u * rg + 8u * h); \
      const f8 sw_ = {(float)swh_[0], (float)swh_[1], (float)swh_[2], (float)swh_[3], (float)swh_[4], (float)swh_[5], (float)swh_[6], (float)swh_[7]}; \
      const q4sb_h8 mnh_ = *(const LDSP q4sb_h8 *)(g64sb_mn[sbf_] + 16u * rg + 8u * h); \
      const f8 mn_ = {(float)mnh_[0], (float)mnh_[1], (float)mnh_[2], (float)mnh_[3], (float)mnh_[4], (float)mnh_[5], (float)mnh_[6], (float)mnh_[7]}; \
      acc0 = __builtin_elementwise_fma(sw_ * (f8)(g64sb_sx[sbf_][tx0]),       __builtin_bit_cast(f8, ic0) - 12582912.0f, __builtin_elementwise_fma(mn_, (f8)(g64sb_sa[sbf_][tx0]),       acc0)); \
      acc1 = __builtin_elementwise_fma(sw_ * (f8)(g64sb_sx[sbf_][tx0 + 16u]), __builtin_bit_cast(f8, ic1) - 12582912.0f, __builtin_elementwise_fma(mn_, (f8)(g64sb_sa[sbf_][tx0 + 16u]), acc1)); \
      ic0 = (v8i)(0x4B400000); ic1 = (v8i)(0x4B400000); \
    } \
  } while (0)

  Q4SB64S_FETCH(0u, wa);
  Q4SB64S_STORE(0u, 0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 st = 0u; st + 1u < nstep; st++) {
    Q4SB64S_FETCH(st + 1u, wn);
    Q4SB64S_COMPUTE(bf, st);
    Q4SB64S_STORE(bf ^ 1u, st + 1u);
    lbarrier();
    bf ^= 1u;
    wa = wn;
  }
  Q4SB64S_COMPUTE(bf, nstep - 1u);
  lbarrier();
  /* 2-pass SwiGLU epilogue inside 10,240 B g64sb_x[0..1] (2 * 32 * 32 * 4 = 8,192 B, all 8 waves active!) */
  LDSP float *sg_buf = (LDSP float *)g64sb_x[0];
  const u32 is_up = rg >> 1, r_loc = 16u * (rg & 1u) + 8u * h;
  const u32 nb_out = (ffn_full ? ffn_full : ffn) >> 5;
  const u32 wg_out = (ch_off >> 5) + wgid();
  const u32 r0_out = ch_off + r0;
  const float law = lora_a ? lora_a[r0_out + l] : 0.0f;
  const float isv = out_inv_s ? out_inv_s[r0_out + l] : 1.0f;
  const int fuse_sb = (oq != (G u8 *)0 && oq_tmp != (G u8 *)0 && sb_done != (G u32 *)0 && (ch_off & 255u) == 0u);
  G u8 *q32_dst = fuse_sb ? oq_tmp : oq;
#define Q4SB64S_EPI_PASS(t_off_, acc_) \
  do { \
    _Pragma("unroll") \
    for (u32 v_ = 0u; v_ < 8u; v_++) \
      sg_buf[(is_up * 32u + 16u * wx + t_lo) * 32u + r_loc + v_] = (acc_)[v_]; \
    lbarrier(); \
    _Pragma("unroll") \
    for (u32 u_ = 0u; u_ < 4u; u_++) { \
      const u32 tj_ = 4u * w + u_; \
      const u32 t_ = (tj_ < 16u) ? ((t_off_) + tj_) : (32u + (t_off_) + (tj_ - 16u)); \
      if (t_ < T) { \
        const float gv_ = sg_buf[tj_ * 32u + l]; \
        const float uv_ = sg_buf[(32u + tj_) * 32u + l]; \
        const float sv_ = (gv_ / (1.0f + __builtin_expf(-gv_))) * uv_; \
        if (y) y[(unsigned long)t_ * ys + r0_out + l] = sv_; \
        if (lora_a) { \
          const float dot_ = wave_tree_f(sv_ * law); \
          if (l == 0u) lora_part[(unsigned long)t_ * nb_out + wg_out] = dot_; \
        } \
        float svq_ = out_inv_s ? (sv_ * isv) : sv_; \
        if (out_rht32) svq_ = rht32_apply(svq_, l); \
        quant_wave(svq_, wg_out, q32_dst + (unsigned long)t_ * oqs, nb_out); \
      } \
    } \
    lbarrier(); \
  } while (0)
  Q4SB64S_EPI_PASS(0u,  acc0);
  Q4SB64S_EPI_PASS(16u, acc1);
#undef Q4SB64S_EPI_PASS
  Q4SB_SWIGLU_FUSE_TAIL(g64sb_x[0]);
#undef Q4SB64S_FETCH
#undef Q4SB64S_STORE
#undef Q4SB64S_WMMA
#undef Q4SB64S_COMPUTE
}

/* ============================================================================
 * 4. Wave 51C-3: Full K=256 Superblock Pure-INT32 WMMA Q4KW_G256_SB Prefill
 *    - t128_sb:        64 rows x 128 tok (416 WGs on wo/wdown -> 0 tail, HALF barriers, ~150 VGPR, 36 KiB LDS -> 3 WGs/WGP!)
 *    - t128_sb_swiglu: 64 ffn (128 rows) x 128 tok (195.4 TOPS = 98% of R9700 dense INT8 peak!)
 *    MALL-swizzled grid: tt = wgid() % n_tt (FAST), rb = wgid() / n_tt (SLOW)
 * ============================================================================ */
#define K64_LS 80u /* 64 + 16 B pad -> 5 * 16 B, zero bank conflict on u32x4 loads (128 KiB/WGP fits 5 WGs/WGP!) */
static LDS u8    g128k_x[2][128u * K64_LS] __attribute__((aligned(16))); /* 20,480 B */
static LDS float g128k_sw[2][128u]         __attribute__((aligned(32))); /*  1,024 B */
static LDS float g128k_mn[2][128u]         __attribute__((aligned(32))); /*  1,024 B (used by q3/split only; 0 B in t128_sb!) */
static LDS float g128k_sx[2][128u]         __attribute__((aligned(16))); /*  1,024 B */
static LDS float g128k_sa[2][128u]         __attribute__((aligned(16))); /*  1,024 B (used by q3/split only; 0 B in t128_sb!) */

/* Wave 77 (M4 Silicon Winner): IE_WPE(4,8) zero-spill + 4-way b0..b3 interleaved WMMA + FETCH->COMPUTE->STORE + Deferred mn*sa! */
KERNEL IE_FWGS(256, 256) IE_WPE(4, 8) ie_gemm_q4kw_g256_t128_sb(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                               const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                               const G float *lora_h, const G float *lora_b, u32 lhs,
                                               G float *am_val, G u32 *am_idx) {
  (void)am_val; (void)am_idx;
  const u32 n_rb = __builtin_amdgcn_readfirstlane((rows + 127u) >> 7);
  const u32 n_tt = __builtin_amdgcn_readfirstlane((T + 127u) >> 7);
  const u32 swz_r = __builtin_amdgcn_readfirstlane((nb > 256u) ? 2u : 4u);
  const u32 swz_t = __builtin_amdgcn_readfirstlane((nb > 256u && n_tt > 8u) ? 8u : n_tt);
  u32 tt, rb;
  if (n_tt > 1u && (n_rb % swz_r) == 0u) {
    const u32 tp_wgs = __builtin_amdgcn_readfirstlane(n_rb * swz_t);
    const u32 tp = __builtin_amdgcn_readfirstlane((swz_t < n_tt) ? (wgid() / tp_wgs) : 0u);
    const u32 loc_wg = __builtin_amdgcn_readfirstlane(wgid() - tp * tp_wgs);
    const u32 tt_base = __builtin_amdgcn_readfirstlane(tp * swz_t);
    const u32 cur_st = __builtin_amdgcn_readfirstlane((n_tt - tt_base < swz_t) ? (n_tt - tt_base) : swz_t);
    const u32 grp = __builtin_amdgcn_readfirstlane(swz_r * cur_st);
    const u32 sb_g = __builtin_amdgcn_readfirstlane(loc_wg / grp);
    const u32 rem = __builtin_amdgcn_readfirstlane(loc_wg - sb_g * grp);
    tt = __builtin_amdgcn_readfirstlane(tt_base + (rem % cur_st));
    rb = __builtin_amdgcn_readfirstlane(sb_g * swz_r + (rem / cur_st));
  } else {
    tt = __builtin_amdgcn_readfirstlane(wgid() % n_tt);
    rb = __builtin_amdgcn_readfirstlane(wgid() / n_tt);
  }
  const u32 tbase = __builtin_amdgcn_readfirstlane(tt * 128u);
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 128u) ? (T - tbase) : 128u;
  const int y_bf16 = __builtin_amdgcn_readfirstlane((ys >> 31) != 0u);
  const u32 ys_v = __builtin_amdgcn_readfirstlane(ys & 0x7FFFFFFFu);
  xq += (unsigned long)tbase * xs;
  if (y) y = y_bf16 ? (G float *)((G u16 *)y + (unsigned long)tbase * ys_v) : (y + (unsigned long)tbase * ys_v);
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 nsb = __builtin_amdgcn_readfirstlane(nb >> 3);
  const u32 nstep = __builtin_amdgcn_readfirstlane(nsb << 2);
  const u32 nrg = __builtin_amdgcn_readfirstlane((rows + 15u) >> 4);
  const u32 rbase = __builtin_amdgcn_readfirstlane(rb * 128u);
  const u32 t0 = tid(), w = __builtin_amdgcn_readfirstlane(t0 >> 5), l = lane(), h = l >> 4, t_lo = l & 15u;
  /* 4x2 Wave Grid: wy=w>>1 (0..3 -> 2 row-groups=32 rows), wx=w&1 (0..1 -> 4 tok-tiles=64 toks) */
  const u32 wy = __builtin_amdgcn_readfirstlane(w >> 1), wx = __builtin_amdgcn_readfirstlane(w & 1u);
  const u32 tx0 = 64u * wx + t_lo;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);
  v8i ic0 = (v8i)(0x4B400000), ic1 = (v8i)(0x4B400000), ic2 = (v8i)(0x4B400000), ic3 = (v8i)(0x4B400000);
  v8i ic4 = (v8i)(0x4B400000), ic5 = (v8i)(0x4B400000), ic6 = (v8i)(0x4B400000), ic7 = (v8i)(0x4B400000);

  const u32 rg0 = __builtin_amdgcn_readfirstlane((rb * 8u + 2u * wy < nrg) ? (rb * 8u + 2u * wy) : (nrg - 1u));
  const u32 rg1 = __builtin_amdgcn_readfirstlane((rb * 8u + 2u * wy + 1u < nrg) ? (rb * 8u + 2u * wy + 1u) : (nrg - 1u));
  const G u32x4 *wp0 = qw + ((unsigned long)rg0 * nsb) * 128ul + l;
  const unsigned long wp_d1 = (unsigned long)(rg1 - rg0) * (unsigned long)nsb * 128ul;

  const u32 tk = t0 >> 2, seg = t0 & 3u;
  const u32 xp0_off = (tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const u32 xp1_off = (tk + 64u < tn ? tk + 64u : tn - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 8u && rb * 8u + srg_loc < nrg) ? (rb * 8u + srg_loc) : (nrg - 1u);
  const u32 sp_off = srg16 * nsb * 16u + (t0 & 15u);
  const u32 ts_off = (t0 < tn ? t0 : tn - 1u) * xs;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;

#define Q4K64P_FETCH(st_, d0_, d1_) \
  do { \
    const u32 sb_ = (st_) >> 2, ks_ = (st_) & 3u; \
    const unsigned long woff_ = (unsigned long)sb_ * 128ul + (unsigned long)ks_ * 32ul; \
    (d0_) = wp0[woff_]; \
    (d1_) = wp0[wp_d1 + woff_]; \
    const u32 xo_ = (st_) * 64u; \
    rx0 = *(const G u32x4 *)(xq + (unsigned long)(xp0_off + xo_)); \
    rx1 = *(const G u32x4 *)(xq + (unsigned long)(xp1_off + xo_)); \
    if (ks_ == 0u && t0 < 128u) { \
      rs1 = qs4[(unsigned long)sp_off + (unsigned long)sb_ * 16ul]; \
      rsx = ((const G float *)(xq + (unsigned long)ts_off + 32u * nb))[sb_]; \
    } \
  } while (0)

#define Q4K64P_STORE(bf_, st_) \
  do { \
    *(LDSP u32x4 *)(g128k_x[bf_] + tk * K64_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g128k_x[bf_] + (tk + 64u) * K64_LS + seg * 16u) = rx1; \
    if (((st_) & 3u) == 0u && t0 < 128u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      g128k_sw[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g128k_sx[sbf_][t0] = rsx; \
    } \
  } while (0)

/* 4-way b0..b3 interleaved WMMA (exact M4 220.5 TOPS silicon winner, sp=0, priv=0!) */
#define Q4K64P_WMMA_2X4(lx_, o_off_, wx0_, wy0_, wx1_, wy1_) \
  do { \
    const v2i a00_ = {(int)((wx0_) & 0x0F0F0F0Fu), (int)((wy0_) & 0x0F0F0F0Fu)}; \
    const v2i a01_ = {(int)(((wx0_) >> 4) & 0x0F0F0F0Fu), (int)(((wy0_) >> 4) & 0x0F0F0F0Fu)}; \
    const v2i a10_ = {(int)((wx1_) & 0x0F0F0F0Fu), (int)((wy1_) & 0x0F0F0F0Fu)}; \
    const v2i a11_ = {(int)(((wx1_) >> 4) & 0x0F0F0F0Fu), (int)(((wy1_) >> 4) & 0x0F0F0F0Fu)}; \
    const u32x4 b0_ = *(const LDSP u32x4 *)((lx_) + (tx0) * K64_LS + (o_off_)); \
    const u32x4 b1_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 16u) * K64_LS + (o_off_)); \
    const u32x4 b2_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 32u) * K64_LS + (o_off_)); \
    const u32x4 b3_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 48u) * K64_LS + (o_off_)); \
    ic0 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b0_.x, (int)b0_.y}), ic0, 0); \
    ic4 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b0_.x, (int)b0_.y}), ic4, 0); \
    ic1 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b1_.x, (int)b1_.y}), ic1, 0); \
    ic5 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b1_.x, (int)b1_.y}), ic5, 0); \
    ic2 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b2_.x, (int)b2_.y}), ic2, 0); \
    ic6 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b2_.x, (int)b2_.y}), ic6, 0); \
    ic3 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b3_.x, (int)b3_.y}), ic3, 0); \
    ic7 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b3_.x, (int)b3_.y}), ic7, 0); \
    ic0 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b0_.z, (int)b0_.w}), ic0, 0); \
    ic4 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b0_.z, (int)b0_.w}), ic4, 0); \
    ic1 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b1_.z, (int)b1_.w}), ic1, 0); \
    ic5 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b1_.z, (int)b1_.w}), ic5, 0); \
    ic2 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b2_.z, (int)b2_.w}), ic2, 0); \
    ic6 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b2_.z, (int)b2_.w}), ic6, 0); \
    ic3 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b3_.z, (int)b3_.w}), ic3, 0); \
    ic7 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b3_.z, (int)b3_.w}), ic7, 0); \
  } while (0)

#define Q4K64P_FLUSH_SW(u0_, u1_, u2_, u3_, icA_, icB_, icC_, icD_, accA_, accB_, accC_, accD_, sw_, sbf_) \
  do { \
    (accA_) = __builtin_elementwise_fma((sw_) * (f8)(g128k_sx[sbf_][u0_]), __builtin_bit_cast(f8, (icA_)) - 12582912.0f, (accA_)); \
    (accB_) = __builtin_elementwise_fma((sw_) * (f8)(g128k_sx[sbf_][u1_]), __builtin_bit_cast(f8, (icB_)) - 12582912.0f, (accB_)); \
    (accC_) = __builtin_elementwise_fma((sw_) * (f8)(g128k_sx[sbf_][u2_]), __builtin_bit_cast(f8, (icC_)) - 12582912.0f, (accC_)); \
    (accD_) = __builtin_elementwise_fma((sw_) * (f8)(g128k_sx[sbf_][u3_]), __builtin_bit_cast(f8, (icD_)) - 12582912.0f, (accD_)); \
    (icA_) = (v8i)(0x4B400000); (icB_) = (v8i)(0x4B400000); (icC_) = (v8i)(0x4B400000); (icD_) = (v8i)(0x4B400000); \
  } while (0)

#define Q4K64P_COMPUTE(bf_, st_, sw0_base_) \
  do { \
    const LDSP u8 *lx_ = g128k_x[bf_]; \
    Q4K64P_WMMA_2X4(lx_, 16u * h,       wa0.x, wa0.y, wa1.x, wa1.y); \
    Q4K64P_WMMA_2X4(lx_, 32u + 16u * h, wa0.z, wa0.w, wa1.z, wa1.w); \
    if (((st_) & 3u) == 3u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      { \
        const f8 sw0_ = *(const LDSP f8 *)(g128k_sw[sbf_] + (sw0_base_) + 8u * h); \
        Q4K64P_FLUSH_SW(tx0, tx0 + 16u, tx0 + 32u, tx0 + 48u, ic0, ic1, ic2, ic3, acc0, acc1, acc2, acc3, sw0_, sbf_); \
      } \
      { \
        const f8 sw1_ = *(const LDSP f8 *)(g128k_sw[sbf_] + (sw0_base_) + 16u + 8u * h); \
        Q4K64P_FLUSH_SW(tx0, tx0 + 16u, tx0 + 32u, tx0 + 48u, ic4, ic5, ic6, ic7, acc4, acc5, acc6, acc7, sw1_, sbf_); \
      } \
    } \
  } while (0)

#define Q4K64P_DEFER_MN(sw0_base_) \
  do { \
    LDSP float *d_mn_ = (LDSP float *)g128k_x[0]; \
    LDSP float *d_sa_ = d_mn_ + 1024u; \
    const u32 t1_sa_ = (t0 >= 128u) ? (t0 - 128u) : 0u; \
    const G float *sap1_ = (const G float *)(xq + (unsigned long)((t1_sa_ < tn ? t1_sa_ : tn - 1u) * xs) + 36u * nb); \
    _Pragma("unroll 1") \
    for (u32 sb0_ = 0u; sb0_ < nsb; sb0_ += 8u) { \
      const u32 sb_n_ = (nsb - sb0_ < 8u) ? (nsb - sb0_) : 8u; \
      if (t0 < 128u) { \
        for (u32 k_ = 0u; k_ < sb_n_; k_++) \
          d_mn_[k_ * 128u + t0] = (float)__builtin_bit_cast(f16, (u16)(qs4[(unsigned long)sp_off + (unsigned long)(sb0_ + k_) * 16ul] >> 16)); \
      } else { \
        for (u32 k_ = 0u; k_ < sb_n_; k_++) \
          d_sa_[k_ * 128u + t1_sa_] = sap1_[sb0_ + k_]; \
      } \
      lbarrier(); \
      for (u32 k_ = 0u; k_ < sb_n_; k_++) { \
        const f8 mn0_ = *(const LDSP f8 *)(d_mn_ + k_ * 128u + (sw0_base_) + 8u * h); \
        const f8 mn1_ = *(const LDSP f8 *)(d_mn_ + k_ * 128u + (sw0_base_) + 16u + 8u * h); \
        const float sa0_ = d_sa_[k_ * 128u + tx0]; \
        const float sa1_ = d_sa_[k_ * 128u + tx0 + 16u]; \
        const float sa2_ = d_sa_[k_ * 128u + tx0 + 32u]; \
        const float sa3_ = d_sa_[k_ * 128u + tx0 + 48u]; \
        acc0 = __builtin_elementwise_fma(mn0_, (f8)(sa0_), acc0); \
        acc1 = __builtin_elementwise_fma(mn0_, (f8)(sa1_), acc1); \
        acc2 = __builtin_elementwise_fma(mn0_, (f8)(sa2_), acc2); \
        acc3 = __builtin_elementwise_fma(mn0_, (f8)(sa3_), acc3); \
        acc4 = __builtin_elementwise_fma(mn1_, (f8)(sa0_), acc4); \
        acc5 = __builtin_elementwise_fma(mn1_, (f8)(sa1_), acc5); \
        acc6 = __builtin_elementwise_fma(mn1_, (f8)(sa2_), acc6); \
        acc7 = __builtin_elementwise_fma(mn1_, (f8)(sa3_), acc7); \
      } \
      lbarrier(); \
    } \
  } while (0)

  Q4K64P_FETCH(0u, wa0, wa1);
  Q4K64P_STORE(0u, 0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 st = 0u; st + 1u < nstep; st++) {
    Q4K64P_FETCH(st + 1u, wn0, wn1);
    Q4K64P_COMPUTE(bf, st, 32u * wy);
    Q4K64P_STORE(bf ^ 1u, st + 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4K64P_COMPUTE(bf, nstep - 1u, 32u * wy);
  lbarrier();
  Q4K64P_DEFER_MN(32u * wy);

  LDSP float *lh_buf = g128k_sx[0];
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
  if (y) {
    LDSP float *lt = (LDSP float *)g128k_x[0];
    const int fast_f4 = (rbase + 128u <= rows) && ((ys_v & 3u) == 0u) && (!res || ((rs & 3u) == 0u));
#define Q4SB128_COAL_PASS(p_, a_r0_, a_r1_) \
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
            const float lh_ = lora_b ? ((lhs >> 31) ? lh_buf[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f; \
            const u32 r4_ = rbase + 4u * l; \
            f32x4 vv_ = *(const LDSP f32x4 *)(lt + loc_t_ * 132u + 4u * l); \
            if (fast_f4) { \
              if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_); \
              if (bias) vv_ += *(const G f32x4 *)(bias + r4_); \
              if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_); \
              if (y_bf16) { \
                typedef u32 sb_bf16_u2 __attribute__((ext_vector_type(2))); \
                const u32x4 uv_ = __builtin_bit_cast(u32x4, vv_); \
                const u32 b0_ = (uv_.x + 0x7FFFu + ((uv_.x >> 16) & 1u)) >> 16; \
                const u32 b1_ = (uv_.y + 0x7FFFu + ((uv_.y >> 16) & 1u)) >> 16; \
                const u32 b2_ = (uv_.z + 0x7FFFu + ((uv_.z >> 16) & 1u)) >> 16; \
                const u32 b3_ = (uv_.w + 0x7FFFu + ((uv_.w >> 16) & 1u)) >> 16; \
                *(G sb_bf16_u2 *)((G u16 *)y + (unsigned long)tk_ * ys_v + r4_) = (sb_bf16_u2){b0_ | (b1_ << 16), b2_ | (b3_ << 16)}; \
              } else { \
                *(G f32x4 *)(y + (unsigned long)tk_ * ys_v + r4_) = vv_; \
              } \
            } else { \
              const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res; \
              if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys_v + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); } \
              if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys_v + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); } \
              if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys_v + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); } \
              if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys_v + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); } \
            } \
          } \
        } \
        lbarrier(); \
      } \
    } while (0)
    Q4SB128_COAL_PASS(0u, acc0, acc4);
    Q4SB128_COAL_PASS(1u, acc1, acc5);
    Q4SB128_COAL_PASS(2u, acc2, acc6);
    Q4SB128_COAL_PASS(3u, acc3, acc7);
#undef Q4SB128_COAL_PASS
  }
}

/* Wave 66B.2: 4-Wave (128-thr) 64-row x 128-tok Pure-INT32 2x4 WMMA Q4KW_G256_SB!
 * XOR-swizzled 64B/row DB LDS (16,384 + 512 + 2,048 = 18,944 B -> 6 WGs/WGP = 192 slots!),
 * FULL double-buffered wn0/wn1 prefetch (<=240 VGPRs, 0 spills), eliminates wdown/wqkv wave-tail! */
static LDS u8    g128r64_x[2][128u * 64u] __attribute__((aligned(16))); /* 16,384 B */
static LDS f16   g128r64_sw[2][64u]       __attribute__((aligned(32))); /*    256 B */
static LDS f16   g128r64_mn[2][64u]       __attribute__((aligned(32))); /*    256 B */
static LDS float g128r64_sx[2][128u]      __attribute__((aligned(16))); /*  1,024 B */
static LDS float g128r64_sa[2][128u]      __attribute__((aligned(16))); /*  1,024 B -> 18,944 B total (6 WGs/WGP!) */

KERNEL IE_FWGS(128, 128) IE_WPE(6, 8) ie_gemm_q4kw_g256_t128_r64_sb(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                                                    const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                                                    const G float *lora_h, const G float *lora_b, u32 lhs,
                                                                    G float *am_val, G u32 *am_idx) {
  (void)am_val; (void)am_idx;
  const u32 n_tt = __builtin_amdgcn_readfirstlane((T + 127u) >> 7);
  const u32 tt = __builtin_amdgcn_readfirstlane(wgid() % n_tt);
  const u32 rb = __builtin_amdgcn_readfirstlane(wgid() / n_tt);
  const u32 tbase = __builtin_amdgcn_readfirstlane(tt * 128u);
  if (tbase >= T) return;
  const u32 tn = __builtin_amdgcn_readfirstlane((T - tbase < 128u) ? (T - tbase) : 128u);
  xq += (unsigned long)tbase * xs;
  if (y) y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 nsb = __builtin_amdgcn_readfirstlane(nb >> 3);
  const u32 nstep = __builtin_amdgcn_readfirstlane(nsb << 2);
  const u32 nrg = __builtin_amdgcn_readfirstlane((rows + 15u) >> 4);
  const u32 rbase = __builtin_amdgcn_readfirstlane(rb * 64u);
  const u32 t0 = tid(), w = __builtin_amdgcn_readfirstlane(t0 >> 5), l = lane(), h = l >> 4, t_lo = l & 15u;
  const u32 wy = __builtin_amdgcn_readfirstlane(w >> 1), wx = __builtin_amdgcn_readfirstlane(w & 1u);
  const u32 tx0 = 64u * wx + t_lo;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);
  v8i ic0 = (v8i)(0x4B400000), ic1 = (v8i)(0x4B400000), ic2 = (v8i)(0x4B400000), ic3 = (v8i)(0x4B400000);
  v8i ic4 = (v8i)(0x4B400000), ic5 = (v8i)(0x4B400000), ic6 = (v8i)(0x4B400000), ic7 = (v8i)(0x4B400000);

  const u32 rg0 = __builtin_amdgcn_readfirstlane((rb * 4u + 2u * wy < nrg) ? (rb * 4u + 2u * wy) : (nrg - 1u));
  const u32 rg1 = __builtin_amdgcn_readfirstlane((rb * 4u + 2u * wy + 1u < nrg) ? (rb * 4u + 2u * wy + 1u) : (nrg - 1u));
  const G u32x4 *wp0 = qw + ((unsigned long)rg0 * nsb) * 128ul + l;
  const unsigned long wp_d1 = (unsigned long)(rg1 - rg0) * (unsigned long)nsb * 128ul;

  const u32 tk = t0 >> 2, seg = t0 & 3u, sw_s = (seg ^ (tk & 3u)) << 4;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 32u < tn ? tk + 32u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk + 64u < tn ? tk + 64u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp3 = xq + (unsigned long)(tk + 96u < tn ? tk + 96u : tn - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (rb * 4u + (srg_loc < 4u ? srg_loc : 3u) < nrg) ? (rb * 4u + (srg_loc < 4u ? srg_loc : 3u)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rx2, rx3;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define R64_FETCH(st_, d0_, d1_) \
  do { \
    const u32 sb_ = (st_) >> 2, ks_ = (st_) & 3u; \
    const unsigned long woff_ = (unsigned long)sb_ * 128ul + (unsigned long)ks_ * 32ul; \
    (d0_) = wp0[woff_]; \
    (d1_) = wp0[wp_d1 + woff_]; \
    const unsigned long xo_ = (unsigned long)(st_) * 64ul; \
    rx0 = *(const G u32x4 *)(xp0 + xo_); \
    rx1 = *(const G u32x4 *)(xp1 + xo_); \
    rx2 = *(const G u32x4 *)(xp2 + xo_); \
    rx3 = *(const G u32x4 *)(xp3 + xo_); \
    if (ks_ == 0u) { \
      if (t0 < 64u) rs1 = sp[(unsigned long)sb_ * 16ul]; \
      rsx = sxp[sb_]; rsa = sap[sb_]; \
    } \
  } while (0)
#define R64_STORE(bf_, st_) \
  do { \
    *(LDSP u32x4 *)(g128r64_x[bf_] + (tk) * 64u + sw_s) = rx0; \
    *(LDSP u32x4 *)(g128r64_x[bf_] + (tk + 32u) * 64u + sw_s) = rx1; \
    *(LDSP u32x4 *)(g128r64_x[bf_] + (tk + 64u) * 64u + sw_s) = rx2; \
    *(LDSP u32x4 *)(g128r64_x[bf_] + (tk + 96u) * 64u + sw_s) = rx3; \
    if (((st_) & 3u) == 0u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      if (t0 < 64u) { \
        g128r64_sw[sbf_][t0] = __builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
        g128r64_mn[sbf_][t0] = __builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
      } \
      g128r64_sx[sbf_][t0] = rsx; g128r64_sa[sbf_][t0] = rsa; \
    } \
  } while (0)
#define R64_WMMA(lx_, seg_b_, wx0_, wy0_, wx1_, wy1_) \
  do { \
    const u32 off_sw_ = ((seg_b_) ^ (t_lo & 3u)) << 4; \
    const v2i a00_ = {(int)((wx0_) & 0x0F0F0F0Fu), (int)((wy0_) & 0x0F0F0F0Fu)}; \
    const v2i a01_ = {(int)(((wx0_) >> 4) & 0x0F0F0F0Fu), (int)(((wy0_) >> 4) & 0x0F0F0F0Fu)}; \
    const v2i a10_ = {(int)((wx1_) & 0x0F0F0F0Fu), (int)((wy1_) & 0x0F0F0F0Fu)}; \
    const v2i a11_ = {(int)(((wx1_) >> 4) & 0x0F0F0F0Fu), (int)(((wy1_) >> 4) & 0x0F0F0F0Fu)}; \
    { \
      const u32x4 b0_ = *(const LDSP u32x4 *)((lx_) + (tx0) * 64u + off_sw_); \
      const u32x4 b1_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 16u) * 64u + off_sw_); \
      const v2i b0l_ = {(int)b0_.x, (int)b0_.y}, b0h_ = {(int)b0_.z, (int)b0_.w}; \
      const v2i b1l_ = {(int)b1_.x, (int)b1_.y}, b1h_ = {(int)b1_.z, (int)b1_.w}; \
      ic0 = IE_WMMA_IU8(1, a00_, 1, b0l_, ic0, 0); ic4 = IE_WMMA_IU8(1, a10_, 1, b0l_, ic4, 0); \
      ic1 = IE_WMMA_IU8(1, a00_, 1, b1l_, ic1, 0); ic5 = IE_WMMA_IU8(1, a10_, 1, b1l_, ic5, 0); \
      ic0 = IE_WMMA_IU8(1, a01_, 1, b0h_, ic0, 0); ic4 = IE_WMMA_IU8(1, a11_, 1, b0h_, ic4, 0); \
      ic1 = IE_WMMA_IU8(1, a01_, 1, b1h_, ic1, 0); ic5 = IE_WMMA_IU8(1, a11_, 1, b1h_, ic5, 0); \
      __asm__ volatile("" : "+v"(ic0), "+v"(ic1), "+v"(ic4), "+v"(ic5)); \
    } \
    { \
      const u32x4 b2_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 32u) * 64u + off_sw_); \
      const u32x4 b3_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 48u) * 64u + off_sw_); \
      const v2i b2l_ = {(int)b2_.x, (int)b2_.y}, b2h_ = {(int)b2_.z, (int)b2_.w}; \
      const v2i b3l_ = {(int)b3_.x, (int)b3_.y}, b3h_ = {(int)b3_.z, (int)b3_.w}; \
      ic2 = IE_WMMA_IU8(1, a00_, 1, b2l_, ic2, 0); ic6 = IE_WMMA_IU8(1, a10_, 1, b2l_, ic6, 0); \
      ic3 = IE_WMMA_IU8(1, a00_, 1, b3l_, ic3, 0); ic7 = IE_WMMA_IU8(1, a10_, 1, b3l_, ic7, 0); \
      ic2 = IE_WMMA_IU8(1, a01_, 1, b2h_, ic2, 0); ic6 = IE_WMMA_IU8(1, a11_, 1, b2h_, ic6, 0); \
      ic3 = IE_WMMA_IU8(1, a01_, 1, b3h_, ic3, 0); ic7 = IE_WMMA_IU8(1, a11_, 1, b3h_, ic7, 0); \
    } \
  } while (0)
#define R64_COMPUTE(bf_, st_) \
  do { \
    const LDSP u8 *lx_ = g128r64_x[bf_]; \
    R64_WMMA(lx_, h,       wa0.x, wa0.y, wa1.x, wa1.y); \
    R64_WMMA(lx_, 2u + h,  wa0.z, wa0.w, wa1.z, wa1.w); \
    if (((st_) & 3u) == 3u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      { \
        const q4sb_h8 swh_ = *(const LDSP q4sb_h8 *)(g128r64_sw[sbf_] + 32u * wy + 8u * h); \
        const f8 sw0_ = {(float)swh_[0], (float)swh_[1], (float)swh_[2], (float)swh_[3], (float)swh_[4], (float)swh_[5], (float)swh_[6], (float)swh_[7]}; \
        acc0 = __builtin_elementwise_fma(sw0_ * (f8)(g128r64_sx[sbf_][tx0]),       __builtin_bit_cast(f8, ic0) - 12582912.0f, acc0); \
        acc1 = __builtin_elementwise_fma(sw0_ * (f8)(g128r64_sx[sbf_][tx0 + 16u]), __builtin_bit_cast(f8, ic1) - 12582912.0f, acc1); \
        acc2 = __builtin_elementwise_fma(sw0_ * (f8)(g128r64_sx[sbf_][tx0 + 32u]), __builtin_bit_cast(f8, ic2) - 12582912.0f, acc2); \
        acc3 = __builtin_elementwise_fma(sw0_ * (f8)(g128r64_sx[sbf_][tx0 + 48u]), __builtin_bit_cast(f8, ic3) - 12582912.0f, acc3); \
        ic0 = (v8i)(0x4B400000); ic1 = (v8i)(0x4B400000); ic2 = (v8i)(0x4B400000); ic3 = (v8i)(0x4B400000); \
      } \
      __asm__ volatile("" ::: "memory"); \
      { \
        const q4sb_h8 swh_ = *(const LDSP q4sb_h8 *)(g128r64_sw[sbf_] + 32u * wy + 16u + 8u * h); \
        const f8 sw1_ = {(float)swh_[0], (float)swh_[1], (float)swh_[2], (float)swh_[3], (float)swh_[4], (float)swh_[5], (float)swh_[6], (float)swh_[7]}; \
        acc4 = __builtin_elementwise_fma(sw1_ * (f8)(g128r64_sx[sbf_][tx0]),       __builtin_bit_cast(f8, ic4) - 12582912.0f, acc4); \
        acc5 = __builtin_elementwise_fma(sw1_ * (f8)(g128r64_sx[sbf_][tx0 + 16u]), __builtin_bit_cast(f8, ic5) - 12582912.0f, acc5); \
        acc6 = __builtin_elementwise_fma(sw1_ * (f8)(g128r64_sx[sbf_][tx0 + 32u]), __builtin_bit_cast(f8, ic6) - 12582912.0f, acc6); \
        acc7 = __builtin_elementwise_fma(sw1_ * (f8)(g128r64_sx[sbf_][tx0 + 48u]), __builtin_bit_cast(f8, ic7) - 12582912.0f, acc7); \
        ic4 = (v8i)(0x4B400000); ic5 = (v8i)(0x4B400000); ic6 = (v8i)(0x4B400000); ic7 = (v8i)(0x4B400000); \
      } \
      __asm__ volatile("" ::: "memory"); \
      { \
        const q4sb_h8 mnh_ = *(const LDSP q4sb_h8 *)(g128r64_mn[sbf_] + 32u * wy + 8u * h); \
        const f8 mn0_ = {(float)mnh_[0], (float)mnh_[1], (float)mnh_[2], (float)mnh_[3], (float)mnh_[4], (float)mnh_[5], (float)mnh_[6], (float)mnh_[7]}; \
        acc0 = __builtin_elementwise_fma(mn0_, (f8)(g128r64_sa[sbf_][tx0]),       acc0); \
        acc1 = __builtin_elementwise_fma(mn0_, (f8)(g128r64_sa[sbf_][tx0 + 16u]), acc1); \
        acc2 = __builtin_elementwise_fma(mn0_, (f8)(g128r64_sa[sbf_][tx0 + 32u]), acc2); \
        acc3 = __builtin_elementwise_fma(mn0_, (f8)(g128r64_sa[sbf_][tx0 + 48u]), acc3); \
      } \
      __asm__ volatile("" ::: "memory"); \
      { \
        const q4sb_h8 mnh_ = *(const LDSP q4sb_h8 *)(g128r64_mn[sbf_] + 32u * wy + 16u + 8u * h); \
        const f8 mn1_ = {(float)mnh_[0], (float)mnh_[1], (float)mnh_[2], (float)mnh_[3], (float)mnh_[4], (float)mnh_[5], (float)mnh_[6], (float)mnh_[7]}; \
        acc4 = __builtin_elementwise_fma(mn1_, (f8)(g128r64_sa[sbf_][tx0]),       acc4); \
        acc5 = __builtin_elementwise_fma(mn1_, (f8)(g128r64_sa[sbf_][tx0 + 16u]), acc5); \
        acc6 = __builtin_elementwise_fma(mn1_, (f8)(g128r64_sa[sbf_][tx0 + 32u]), acc6); \
        acc7 = __builtin_elementwise_fma(mn1_, (f8)(g128r64_sa[sbf_][tx0 + 48u]), acc7); \
      } \
    } \
  } while (0)

  R64_FETCH(0u, wa0, wa1);
  R64_STORE(0u, 0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 st = 0u; st + 1u < nstep; st++) {
    R64_FETCH(st + 1u, wn0, wn1);
    R64_COMPUTE(bf, st);
    R64_STORE(bf ^ 1u, st + 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  R64_COMPUTE(bf, nstep - 1u);
  lbarrier();

  LDSP float *lh_buf = g128r64_sx[0];
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 32u; u++) {
      const u32 tti = 32u * w + u;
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
  if (y) {
    LDSP float *lt = (LDSP float *)g128r64_x[0]; /* 32 * 68 * 4 = 8,704 B <= 16,384 B */
    const int fast_f4 = (rbase + 64u <= rows) && ((ys & 3u) == 0u) && (!res || ((rs & 3u) == 0u));
    const u32 c4_ = l & 15u, r4_ = rbase + 4u * c4_;
#define R64_COAL_PASS(p_, a_r0_, a_r1_) \
    do { \
      const u32 t_off0_ = (p_) * 16u; \
      if (t_off0_ < tn) { \
        LDSP float *p0_ = lt + (16u * wx + t_lo) * 68u + 32u * wy + 8u * h; \
        _Pragma("unroll") for (u32 v_ = 0u; v_ < 8u; v_++) { p0_[v_] = (a_r0_)[v_]; p0_[16u + v_] = (a_r1_)[v_]; } \
        lbarrier(); \
        _Pragma("unroll") \
        for (u32 u_ = 0u; u_ < 4u; u_++) { \
          const u32 loc_t_ = 8u * w + 2u * u_ + (l >> 4); \
          const u32 tk_ = (loc_t_ < 16u) ? (t_off0_ + loc_t_) : (64u + t_off0_ + (loc_t_ - 16u)); \
          if (tk_ < tn) { \
            const float lh_ = lora_b ? ((lhs >> 31) ? lh_buf[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f; \
            f32x4 vv_ = *(const LDSP f32x4 *)(lt + loc_t_ * 68u + 4u * c4_); \
            if (fast_f4) { \
              if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_); \
              if (bias) vv_ += *(const G f32x4 *)(bias + r4_); \
              if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_); \
              *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_; \
            } else { \
              const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res; \
              if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); } \
              if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); } \
              if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); } \
              if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); } \
            } \
          } \
        } \
        lbarrier(); \
      } \
    } while (0)
    R64_COAL_PASS(0u, acc0, acc4);
    R64_COAL_PASS(1u, acc1, acc5);
    R64_COAL_PASS(2u, acc2, acc6);
    R64_COAL_PASS(3u, acc3, acc7);
#undef R64_COAL_PASS
  }
#undef R64_FETCH
#undef R64_STORE
#undef R64_WMMA
#undef R64_COMPUTE
}

/* Wave 63B (P3.2): 64-tok x 128-row Pure-INT32 WMMA Q4KW_G256_SB (13.3 KB LDS, <=148 VGPR -> 5-6 WGs/WGP!)
 * Eliminates the 416/96 = 4.33 wave-tail on wo (6656x4096 = 15.3 MB << 64 MB MALL!) with coalesced f32x4 epilogue! */
static LDS u8    g64r128_x[2][64u * K64_LS] __attribute__((aligned(16))); /* 10,240 B */
static LDS float g64r128_sw[2][128u]        __attribute__((aligned(32))); /*  1,024 B */
static LDS float g64r128_mn[2][128u]        __attribute__((aligned(32))); /*  1,024 B */
static LDS float g64r128_sx[2][64u]         __attribute__((aligned(16))); /*    512 B */
static LDS float g64r128_sa[2][64u]         __attribute__((aligned(16))); /*    512 B -> 13,312 B total */

KERNEL IE_FWGS(256, 256) IE_WPE(4, 8) ie_gemm_q4kw_g256_t64_r128_sb(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                                                     const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                                                     const G float *lora_h, const G float *lora_b, u32 lhs,
                                                                     G float *am_val, G u32 *am_idx) {
  (void)am_val; (void)am_idx;
  /* Wave 69 (W69-P3a): Zero-VGPR 4x16 2D MALL superblock swizzle (keeps 1x4 wave tile!) */
  const u32 n_rb = __builtin_amdgcn_readfirstlane((rows + 127u) >> 7);
  const u32 n_tt = __builtin_amdgcn_readfirstlane((T + 63u) >> 6);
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
  const u32 tbase = __builtin_amdgcn_readfirstlane(tt * 64u);
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 64u) ? (T - tbase) : 64u;
  const int y_bf16 = __builtin_amdgcn_readfirstlane((ys >> 31) != 0u);
  const u32 ys_v = __builtin_amdgcn_readfirstlane(ys & 0x7FFFFFFFu);
  xq += (unsigned long)tbase * xs;
  if (y) y = y_bf16 ? (G float *)((G u16 *)y + (unsigned long)tbase * ys_v) : (y + (unsigned long)tbase * ys_v);
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 nsb = nb >> 3, nstep = nsb << 2, nrg = (rows + 15u) >> 4;
  const u32 rbase = rb * 128u, t0 = tid(), w = t0 >> 5, l = lane(), h = l >> 4, t_lo = l & 15u;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  v8i ic0 = (v8i)(0x4B400000), ic1 = (v8i)(0x4B400000), ic2 = (v8i)(0x4B400000), ic3 = (v8i)(0x4B400000);

  const u32 rg16 = (rb * 8u + w < nrg) ? (rb * 8u + w) : (nrg - 1u);
  const G u32x4 *wp = qw + ((unsigned long)rg16 * nsb) * 128ul + l;

  const u32 tk = t0 >> 2, seg = t0 & 3u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (rb * 8u + srg_loc < nrg) ? (rb * 8u + srg_loc) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 wa, wn, rx0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4K64R_FETCH(st_, d_) \
  do { \
    const u32 sb_ = (st_) >> 2, ks_ = (st_) & 3u; \
    (d_) = wp[(unsigned long)sb_ * 128ul + (unsigned long)ks_ * 32ul]; \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(st_) * 64ul); \
    if (ks_ == 0u) { \
      if (t0 < 128u) rs1 = sp[(unsigned long)sb_ * 16ul]; \
      if (t0 < 64u) { rsx = sxp[sb_]; rsa = sap[sb_]; } \
    } \
  } while (0)
#define Q4K64R_STORE(bf_, st_) \
  do { \
    *(LDSP u32x4 *)(g64r128_x[bf_] + tk * K64_LS + seg * 16u) = rx0; \
    if (((st_) & 3u) == 0u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      if (t0 < 128u) { \
        g64r128_sw[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
        g64r128_mn[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
      } \
      if (t0 < 64u) { g64r128_sx[sbf_][t0] = rsx; g64r128_sa[sbf_][t0] = rsa; } \
    } \
  } while (0)
#define Q4K64R_WMMA_PAIR(u0_, u1_, icA_, icB_) \
  do { \
    { \
      const v2i a0_ = {(int)(wa.x & 0x0F0F0F0Fu), (int)(wa.y & 0x0F0F0F0Fu)}; \
      const v2i a1_ = {(int)((wa.x >> 4) & 0x0F0F0F0Fu), (int)((wa.y >> 4) & 0x0F0F0F0Fu)}; \
      const u32 o0_ = 16u * h; \
      const u32x4 b0_ = *(const LDSP u32x4 *)(lx_ + (u0_) * K64_LS + o0_); \
      const u32x4 b1_ = *(const LDSP u32x4 *)(lx_ + (u1_) * K64_LS + o0_); \
      (icA_) = IE_WMMA_IU8(1, a0_, 1, ((v2i){(int)b0_.x, (int)b0_.y}), (icA_), 0); \
      (icB_) = IE_WMMA_IU8(1, a0_, 1, ((v2i){(int)b1_.x, (int)b1_.y}), (icB_), 0); \
      (icA_) = IE_WMMA_IU8(1, a1_, 1, ((v2i){(int)b0_.z, (int)b0_.w}), (icA_), 0); \
      (icB_) = IE_WMMA_IU8(1, a1_, 1, ((v2i){(int)b1_.z, (int)b1_.w}), (icB_), 0); \
    } \
    { \
      const v2i a0_ = {(int)(wa.z & 0x0F0F0F0Fu), (int)(wa.w & 0x0F0F0F0Fu)}; \
      const v2i a1_ = {(int)((wa.z >> 4) & 0x0F0F0F0Fu), (int)((wa.w >> 4) & 0x0F0F0F0Fu)}; \
      const u32 o1_ = 32u + 16u * h; \
      const u32x4 b0_ = *(const LDSP u32x4 *)(lx_ + (u0_) * K64_LS + o1_); \
      const u32x4 b1_ = *(const LDSP u32x4 *)(lx_ + (u1_) * K64_LS + o1_); \
      (icA_) = IE_WMMA_IU8(1, a0_, 1, ((v2i){(int)b0_.x, (int)b0_.y}), (icA_), 0); \
      (icB_) = IE_WMMA_IU8(1, a0_, 1, ((v2i){(int)b1_.x, (int)b1_.y}), (icB_), 0); \
      (icA_) = IE_WMMA_IU8(1, a1_, 1, ((v2i){(int)b0_.z, (int)b0_.w}), (icA_), 0); \
      (icB_) = IE_WMMA_IU8(1, a1_, 1, ((v2i){(int)b1_.z, (int)b1_.w}), (icB_), 0); \
    } \
  } while (0)
#define Q4K64R_COMPUTE(bf_, st_) \
  do { \
    const LDSP u8 *lx_ = g64r128_x[bf_]; \
    Q4K64R_WMMA_PAIR(t_lo,        t_lo + 16u, ic0, ic1); \
    Q4K64R_WMMA_PAIR(t_lo + 32u,  t_lo + 48u, ic2, ic3); \
    if (((st_) & 3u) == 3u) { \
      const u32 sbf_ = ((st_) >> 2) & 1u; \
      { \
        const f8 sw_ = *(const LDSP f8 *)(g64r128_sw[sbf_] + 16u * w + 8u * h); \
        acc0 = __builtin_elementwise_fma(sw_ * (f8)(g64r128_sx[sbf_][t_lo]),        __builtin_bit_cast(f8, ic0) - 12582912.0f, acc0); \
        acc1 = __builtin_elementwise_fma(sw_ * (f8)(g64r128_sx[sbf_][t_lo + 16u]),  __builtin_bit_cast(f8, ic1) - 12582912.0f, acc1); \
        acc2 = __builtin_elementwise_fma(sw_ * (f8)(g64r128_sx[sbf_][t_lo + 32u]),  __builtin_bit_cast(f8, ic2) - 12582912.0f, acc2); \
        acc3 = __builtin_elementwise_fma(sw_ * (f8)(g64r128_sx[sbf_][t_lo + 48u]),  __builtin_bit_cast(f8, ic3) - 12582912.0f, acc3); \
        ic0 = (v8i)(0x4B400000); ic1 = (v8i)(0x4B400000); ic2 = (v8i)(0x4B400000); ic3 = (v8i)(0x4B400000); \
      } \
      { \
        const f8 mn_ = *(const LDSP f8 *)(g64r128_mn[sbf_] + 16u * w + 8u * h); \
        acc0 = __builtin_elementwise_fma(mn_, (f8)(g64r128_sa[sbf_][t_lo]),        acc0); \
        acc1 = __builtin_elementwise_fma(mn_, (f8)(g64r128_sa[sbf_][t_lo + 16u]),  acc1); \
        acc2 = __builtin_elementwise_fma(mn_, (f8)(g64r128_sa[sbf_][t_lo + 32u]),  acc2); \
        acc3 = __builtin_elementwise_fma(mn_, (f8)(g64r128_sa[sbf_][t_lo + 48u]),  acc3); \
      } \
    } \
  } while (0)

  Q4K64R_FETCH(0u, wa);
  Q4K64R_STORE(0u, 0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 st = 0u; st + 1u < nstep; st++) {
    Q4K64R_FETCH(st + 1u, wn);
    Q4K64R_COMPUTE(bf, st);
    Q4K64R_STORE(bf ^ 1u, st + 1u);
    lbarrier();
    bf ^= 1u;
    wa = wn;
  }
  Q4K64R_COMPUTE(bf, nstep - 1u);
  lbarrier();

  LDSP float *lh_buf = g64r128_sx[0];
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 8u; u++) {
      const u32 tti = 8u * w + u;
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
  if (y) {
    LDSP float *lt = (LDSP float *)g64r128_x[0]; /* 16 * 132 * 4 = 8,448 B <= 10,240 B */
    const int fast_f4 = (rbase + 128u <= rows) && ((ys_v & 3u) == 0u) && (!res || ((rs & 3u) == 0u));
#define Q4K64R_COALESCE_PASS(t_off_, acc_) \
    do { \
      if ((t_off_) < tn) { \
        LDSP float *p0_ = lt + t_lo * 132u + 16u * w + 8u * h; \
        _Pragma("unroll") \
        for (u32 v_ = 0u; v_ < 8u; v_++) p0_[v_] = (acc_)[v_]; \
        lbarrier(); \
        _Pragma("unroll") \
        for (u32 u_ = 0u; u_ < 2u; u_++) { \
          const u32 loc_t_ = 2u * w + u_; \
          const u32 tk_ = (t_off_) + loc_t_; \
          if (tk_ < tn) { \
            const float lh_ = lora_b ? ((lhs >> 31) ? lh_buf[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f; \
            if (fast_f4) { \
              const u32 r4_ = rbase + 4u * l; \
              f32x4 vv_ = *(const LDSP f32x4 *)(lt + loc_t_ * 132u + 4u * l); \
              if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_); \
              if (bias) vv_ += *(const G f32x4 *)(bias + r4_); \
              if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_); \
              if (y_bf16) { \
                typedef u32 r64_bf16_u2 __attribute__((ext_vector_type(2))); \
                const u32x4 uv_ = __builtin_bit_cast(u32x4, vv_); \
                const u32 b0_ = (uv_.x + 0x7FFFu + ((uv_.x >> 16) & 1u)) >> 16; \
                const u32 b1_ = (uv_.y + 0x7FFFu + ((uv_.y >> 16) & 1u)) >> 16; \
                const u32 b2_ = (uv_.z + 0x7FFFu + ((uv_.z >> 16) & 1u)) >> 16; \
                const u32 b3_ = (uv_.w + 0x7FFFu + ((uv_.w >> 16) & 1u)) >> 16; \
                *(G r64_bf16_u2 *)((G u16 *)y + (unsigned long)tk_ * ys_v + r4_) = (r64_bf16_u2){b0_ | (b1_ << 16), b2_ | (b3_ << 16)}; \
              } else { \
                *(G f32x4 *)(y + (unsigned long)tk_ * ys_v + r4_) = vv_; \
              } \
            } else { \
              const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res; \
              const f32x4 vv_ = *(const LDSP f32x4 *)(lt + loc_t_ * 132u + 4u * l); \
              const u32 r4_ = rbase + 4u * l; \
              if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys_v + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); } \
              if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys_v + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); } \
              if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys_v + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); } \
              if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys_v + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); } \
            } \
          } \
        } \
        lbarrier(); \
      } \
    } while (0)
    Q4K64R_COALESCE_PASS(0u,  acc0);
    Q4K64R_COALESCE_PASS(16u, acc1);
    Q4K64R_COALESCE_PASS(32u, acc2);
    Q4K64R_COALESCE_PASS(48u, acc3);
#undef Q4K64R_COALESCE_PASS
  }
#undef Q4K64R_FETCH
#undef Q4K64R_STORE
#undef Q4K64R_WMMA_PAIR
#undef Q4K64R_COMPUTE
}

/* Wave 61C: 32-row / 128-thread T=17..32 Q4KW_G256_SB (272 WGs on wqkv 8704x6656, eliminates 87.5% idle 3rd wave!) */
KERNEL IE_FWGS(128, 128) IE_WPE(8, 12) ie_gemm_q4kw_g256_t32_sb_r32(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, u32 rows, u32 nb,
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
  const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u; /* 128 threads = 8 tokens x 16 segs -> 4 loads for 32 tokens */
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 8u < tn ? tk + 8u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp3 = xq + (unsigned long)(tk + 24u < tn ? tk + 24u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 2u + (t0 >> 4) < nrg) ? (wgid() * 2u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1, rx2, rx3;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define Q4SB32R_FETCH(sb_, d0_, d1_) \
  do { \
    rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
    rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
    rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
    rx3 = *(const G u32x4 *)(xp3 + (unsigned long)(sb_) * 256ul); \
    if (t0 < 32u) { rs1 = sp[(unsigned long)(sb_) * 16ul]; rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    __builtin_amdgcn_sched_barrier(0); \
    const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
    (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
  } while (0)
#define Q4SB32R_STORE(bf_) \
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
#define Q4SB32R_COMPUTE(bf_) \
  do { \
    const LDSP u8 *lx_ = g32sb_x[bf_]; \
    const u32 tu0 = l & 15u, tu1 = tu0 + 16u; \
    const v8i zm = (v8i)(0x4B400000); \
    v8i c0 = zm, c1 = zm; \
    _Pragma("unroll") \
    for (u32 kl = 0u; kl < 4u; kl++) { \
      const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
      const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
      const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
      const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

  Q4SB32R_FETCH(0u, wa0, wa1);
  Q4SB32R_STORE(0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 sb = 0u; sb + 1u < nsb; sb++) {
    Q4SB32R_FETCH(sb + 1u, wn0, wn1);
    Q4SB32R_COMPUTE(bf);
    Q4SB32R_STORE(bf ^ 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4SB32R_COMPUTE(bf);
  lbarrier();
  LDSP f8 *red = (LDSP f8 *)g32sb_x[0];
  if (kh == 1u) { red[rg * 32u + l] = acc0; red[(2u + rg) * 32u + l] = acc1; }
  if (lora_b && (lhs >> 31)) {
    const u32 np = lhs & 0x7FFFFFFFu;
    for (u32 u = 0u; u < 8u; u++) {
      const u32 tt = 8u * w + u;
      if (tt < tn) {
        const G float *lp = lora_h + (unsigned long)tt * np;
        float s = 0.0f;
        for (u32 k = l; k < np; k += 32u) s += lp[k];
        s = wave_tree_f(s);
        if (l == 0u) g32sb_lh[tt] = s;
      }
    }
  }
  lbarrier();
  if (y) {
    if (kh == 0u) { acc0 += red[rg * 32u + l]; acc1 += red[(2u + rg) * 32u + l]; }
    lbarrier();
    LDSP float *lt = (LDSP float *)g32sb_x[0];
    if (kh == 0u) {
      LDSP float *p0 = lt + (l & 15u) * 36u + 16u * rg + 8u * h;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) { p0[v] = acc0[v]; p0[16u * 36u + v] = acc1[v]; }
    }
    lbarrier();
    const int fast_f4 = (rbase + 32u <= rows) && ((ys & 3u) == 0u) && (!res || ((rs & 3u) == 0u));
    const u32 c4_ = l & 7u, r4_ = rbase + 4u * c4_;
#pragma unroll
    for (u32 u = 0u; u < 2u; u++) {
      const u32 tk_ = 8u * w + 4u * u + (l >> 3);
      if (tk_ < tn) {
        const float lh_ = lora_b ? ((lhs >> 31) ? g32sb_lh[tk_] : lora_h[(unsigned long)tk_ * lhs]) : 0.0f;
        f32x4 vv_ = *(const LDSP f32x4 *)(lt + tk_ * 36u + 4u * c4_);
        if (fast_f4) {
          if (lora_b) vv_ = __builtin_elementwise_fma((f32x4)(lh_), *(const G f32x4 *)(lora_b + r4_), vv_);
          if (bias) vv_ += *(const G f32x4 *)(bias + r4_);
          if (res) vv_ += *(const G f32x4 *)(res + (unsigned long)tk_ * rs + r4_);
          *(G f32x4 *)(y + (unsigned long)tk_ * ys + r4_) = vv_;
        } else {
          const G float *rp_ = res ? (res + (unsigned long)tk_ * rs) : res;
          if (r4_ + 0u < rows) { const float v0 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 0u], vv_.x) : vv_.x; y[(unsigned long)tk_ * ys + r4_ + 0u] = epilogue(v0, r4_ + 0u, bias, rp_); }
          if (r4_ + 1u < rows) { const float v1 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 1u], vv_.y) : vv_.y; y[(unsigned long)tk_ * ys + r4_ + 1u] = epilogue(v1, r4_ + 1u, bias, rp_); }
          if (r4_ + 2u < rows) { const float v2 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 2u], vv_.z) : vv_.z; y[(unsigned long)tk_ * ys + r4_ + 2u] = epilogue(v2, r4_ + 2u, bias, rp_); }
          if (r4_ + 3u < rows) { const float v3 = lora_b ? __builtin_fmaf(lh_, lora_b[r4_ + 3u], vv_.w) : vv_.w; y[(unsigned long)tk_ * ys + r4_ + 3u] = epilogue(v3, r4_ + 3u, bias, rp_); }
        }
      }
    }
  }
#undef Q4SB32R_FETCH
#undef Q4SB32R_STORE
#undef Q4SB32R_COMPUTE
}

KERNEL IE_FWGS(256, 256) IE_WPE(4, 8) ie_gemm_q4kw_g256_t128_sb_swiglu(const G u32x4 *qw, const G u32 *qs4, const G u8 *xq, G float *y, G u8 *oq,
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
  const u32 nstep = __builtin_amdgcn_readfirstlane(nsb << 2);
  const u32 r0 = __builtin_amdgcn_readfirstlane(rb * 64u);
  const u32 t0 = tid(), w = __builtin_amdgcn_readfirstlane(t0 >> 5), l = lane(), h = l >> 4, t_lo = l & 15u;
  /* Wave 76B: 256-thread 4x2 Wave Grid (is_up=w>>2, rw=(w>>1)&1, wx=w&1 -> FULL 2x4 tiles/wave!) */
  const u32 is_up = __builtin_amdgcn_readfirstlane(w >> 2);
  const u32 rw = __builtin_amdgcn_readfirstlane((w >> 1) & 1u);
  const u32 wx = __builtin_amdgcn_readfirstlane(w & 1u);
  const u32 tx0 = 64u * wx + t_lo;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);
  v8i ic0 = (v8i)(0x4B400000), ic1 = (v8i)(0x4B400000), ic2 = (v8i)(0x4B400000), ic3 = (v8i)(0x4B400000);
  v8i ic4 = (v8i)(0x4B400000), ic5 = (v8i)(0x4B400000), ic6 = (v8i)(0x4B400000), ic7 = (v8i)(0x4B400000);

  const u32 rg0 = __builtin_amdgcn_readfirstlane((is_up ? ((ffn + r0) >> 4) : (r0 >> 4)) + 2u * rw);
  const G u32x4 *wp0 = qw + ((unsigned long)rg0 * nsb) * 128ul + l;
  const unsigned long wp_d1 = (unsigned long)nsb * 128ul;

  const u32 tk = t0 >> 2, seg = t0 & 3u;
  const u32 xp0_off = (tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const u32 xp1_off = (tk + 64u < tn ? tk + 64u : tn - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 4u) ? ((r0 >> 4) + srg_loc) : ((srg_loc < 8u) ? (((ffn + r0) >> 4) + (srg_loc - 4u)) : ((r0 >> 4)));
  const u32 sp_off = srg16 * nsb * 16u + (t0 & 15u);
  const u32 ts_off = (t0 < tn ? t0 : tn - 1u) * xs;

  u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;

  Q4K64P_FETCH(0u, wa0, wa1);
  Q4K64P_STORE(0u, 0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 st = 0u; st + 1u < nstep; st++) {
    Q4K64P_FETCH(st + 1u, wn0, wn1);
    Q4K64P_COMPUTE(bf, st, 64u * is_up + 32u * rw);
    Q4K64P_STORE(bf ^ 1u, st + 1u);
    lbarrier();
    bf ^= 1u;
    wa0 = wn0; wa1 = wn1;
  }
  Q4K64P_COMPUTE(bf, nstep - 1u, 64u * is_up + 32u * rw);
  lbarrier();
  Q4K64P_DEFER_MN(64u * is_up + 32u * rw);

#undef Q4K64P_FETCH
#undef Q4K64P_STORE
#undef Q4K64P_WMMA_2X4
#undef Q4K64P_FLUSH_SW
#undef Q4K64P_COMPUTE
#undef Q4K64P_DEFER_MN

  /* 4-pass SwiGLU epilogue in 16,384 B (reuses g128k_x[0] = 20,480 B, all 8 waves active!) */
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
  /* Wave 59B: 4th arriving sibling WG converts L2-hot Q8_32 (oq_tmp) -> Q8_SB256 (oq) */
  if (fuse_sb) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    barrier();
    const u32 sb = (ch_off >> 8) + (rb >> 2);
    const u32 nsb_out = nb_out >> 3;
    const u32 c_idx = tt * nsb_out + sb;
    LDSP u32 *last_f = (LDSP u32 *)g128k_x[0];
    if (t0 == 0u) {
      const u32 prev = __scoped_atomic_fetch_add(sb_done + c_idx, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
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

/* ============================================================================
 * Wave 72 (W72-D2): Persistent Register-Resident Stage-1 Top-K lm_head (T<=16 & T<=32)
 *                   + Stage-2 Merge (Exact (val desc, idx asc) tie-break, 0.0000 KLD!)
 * - Eliminates writing 12.93 MB (T=16) to 25.86 MB (T=32) FP32 g->logits + 81% MALL eviction
 *   and eliminates saluki_topk_r11 readback on ALL live T>0 sampling runs (K <= 64)!
 * - 0 extra static LDS (reuses g16sb_x[0] / g32sb_x[0]); only +8/+16 VGPRs -> sp=0, priv=0!
 * ============================================================================ */
static inline __attribute__((always_inline)) int lmtk_better(float va, u32 ia, float vb, u32 ib) {
  return (va > vb) || (va == vb && ia < ib);
}

static inline __attribute__((always_inline)) u32 lmtk_shfl_xor_u(u32 v, u32 m, u32 l) {
  return (u32)__builtin_amdgcn_ds_bpermute((int)((l ^ m) * 4u), (int)v);
}

static inline __attribute__((always_inline)) void lmtk_bm32(float *v, u32 *idx, int asc, u32 l) {
#pragma unroll
  for (u32 s = 16u; s >= 1u; s >>= 1) {
    const float va = *v, vb = shfl_xor_f(va, s);
    const u32 ia = *idx, ib = lmtk_shfl_xor_u(ia, s, l);
    const int lo = ((l & s) == 0u);
    const int want_better = (lo != asc);
    const int a_better = lmtk_better(va, ia, vb, ib);
    if (want_better) {
      if (!a_better) { *v = vb; *idx = ib; }
    } else {
      if (a_better) { *v = vb; *idx = ib; }
    }
  }
}

static inline __attribute__((always_inline)) void lmtk_sort32(float *v, u32 *idx, int asc, u32 l) {
#pragma unroll
  for (u32 k = 2u; k <= 32u; k <<= 1) {
#pragma unroll
    for (u32 s = k >> 1; s >= 1u; s >>= 1) {
      const float va = *v, vb = shfl_xor_f(va, s);
      const u32 ia = *idx, ib = lmtk_shfl_xor_u(ia, s, l);
      const int dir_asc = asc ? (((l & k) == 0u) ? 1 : 0) : (((l & k) != 0u) ? 1 : 0);
      const int lo = ((l & s) == 0u);
      const int want_better = (lo != dir_asc);
      const int a_better = lmtk_better(va, ia, vb, ib);
      if (want_better) {
        if (!a_better) { *v = vb; *idx = ib; }
      } else {
        if (a_better) { *v = vb; *idx = ib; }
      }
    }
  }
}

static inline __attribute__((always_inline)) void lmtk_sort64_asc(float *v0, u32 *i0, float *v1, u32 *i1, u32 l) {
  lmtk_sort32(v0, i0, 0, l);
  lmtk_sort32(v1, i1, 1, l);
  if (lmtk_better(*v0, *i0, *v1, *i1)) {
    const float tv = *v0; *v0 = *v1; *v1 = tv;
    const u32 ti = *i0; *i0 = *i1; *i1 = ti;
  }
  lmtk_bm32(v0, i0, 1, l);
  lmtk_bm32(v1, i1, 1, l);
}

static inline __attribute__((always_inline)) void lmtk_merge64_top_desc(
    float *tv0, u32 *ti0, float *tv1, u32 *ti1,
    float nv0, u32 ni0, float nv1, u32 ni1, u32 l) {
  if (!lmtk_better(*tv0, *ti0, nv0, ni0)) { *tv0 = nv0; *ti0 = ni0; }
  if (!lmtk_better(*tv1, *ti1, nv1, ni1)) { *tv1 = nv1; *ti1 = ni1; }
  if (!lmtk_better(*tv0, *ti0, *tv1, *ti1)) {
    const float tv = *tv0; *tv0 = *tv1; *tv1 = tv;
    const u32 ti = *ti0; *ti0 = *ti1; *ti1 = ti;
  }
  lmtk_bm32(tv0, ti0, 0, l);
  lmtk_bm32(tv1, ti1, 0, l);
}

static inline __attribute__((always_inline)) float lmtk_apply_cap(float v, float cap) {
  if (cap <= 0.0f) return v;
  const float x = v / cap;
  const float ax = __builtin_fabsf(x);
  const float e2 = (ax > 18.0f) ? 0.0f : __builtin_expf(-2.0f * ax);
  const float th = (1.0f - e2) / (1.0f + e2);
  return cap * ((x < 0.0f) ? -th : th);
}

KERNEL IE_FWGS(256, 256) IE_WPE(12, 12) ie_lm_head_q4kw_g256_t16_sb_topk(
    const G u32x4 *qw, const G u32 *qs4, const G u8 *xq,
    u32 rows, u32 nv_tok, u32 nb, u32 T, u32 xs, u32 K, u32 ng,
    G float *part_v, G u32 *part_i) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4, n_tiles = (rows + 63u) >> 6;
  const u32 t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  float tv0a = -__builtin_inff(), tv1a = -__builtin_inff();
  u32   ti0a = 0xFFFFFFFFu,       ti1a = 0xFFFFFFFFu;
  float tv0b = -__builtin_inff(), tv1b = -__builtin_inff();
  u32   ti0b = 0xFFFFFFFFu,       ti1b = 0xFFFFFFFFu;
  const u32 ta = 2u * w, tb = 2u * w + 1u;

  for (u32 rwg = wgid(); rwg < n_tiles; rwg += ng) {
    const u32 rbase = rwg * 64u;
    const u32 rg16 = (rwg * 4u + rg < nrg) ? (rwg * 4u + rg) : (nrg - 1u);
    const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
    const u32 srg16 = (rwg * 4u + (t0 >> 4) < nrg) ? (rwg * 4u + (t0 >> 4)) : (nrg - 1u);
    const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);

    f8 acc0 = (f8)(0.0f);
    u32x4 wa0, wa1, wn0, wn1, rx0;
    u32 rs1 = 0u;
    float rsx = 0.0f, rsa = 0.0f;

#define LMTK16_FETCH(sb_, d0_, d1_) \
    do { \
      const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
      (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
      rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
      if (t0 < 16u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    } while (0)
#define LMTK16_STORE(bf_) \
    do { \
      *(LDSP u32x4 *)(g16sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
      if (t0 < 64u) { \
        g16sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
        g16sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
      } \
      if (t0 < 16u) { g16sb_sx[bf_][t0] = rsx; g16sb_sa[bf_][t0] = rsa; } \
    } while (0)
#define LMTK16_COMPUTE(bf_) \
    do { \
      const LDSP u8 *lx_ = g16sb_x[bf_]; \
      const u32 tu0 = l & 15u; \
      v8i c0 = (v8i)(0x4B400000); \
      _Pragma("unroll") \
      for (u32 kl = 0u; kl < 4u; kl++) { \
        const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
        const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
        const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
        const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

    LMTK16_FETCH(0u, wa0, wa1);
    LMTK16_STORE(0u);
    lbarrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 sb = 0u; sb + 1u < nsb; sb++) {
      LMTK16_FETCH(sb + 1u, wn0, wn1);
      LMTK16_COMPUTE(bf);
      LMTK16_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      wa0 = wn0; wa1 = wn1;
    }
    LMTK16_COMPUTE(bf);
    lbarrier();
#undef LMTK16_FETCH
#undef LMTK16_STORE
#undef LMTK16_COMPUTE

    LDSP f8 *red = (LDSP f8 *)g16sb_x[0];
    if (kh == 1u) red[rg * 32u + l] = acc0;
    lbarrier();
    if (kh == 0u) acc0 += red[rg * 32u + l];
    lbarrier();
    LDSP float *lt = (LDSP float *)g16sb_x[0];
    if (kh == 0u) {
      LDSP float *p0 = lt + (l & 15u) * 64u + 16u * rg + 8u * h;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) p0[v] = acc0[v];
    }
    lbarrier();

    const u32 r0 = rbase + l, r1 = rbase + 32u + l;
    if (ta < T) {
      float nv0 = (r0 < nv_tok) ? lt[ta * 64u + l] : -__builtin_inff();
      u32   ni0 = (r0 < nv_tok) ? r0 : 0xFFFFFFFFu;
      float nv1 = (r1 < nv_tok) ? lt[ta * 64u + 32u + l] : -__builtin_inff();
      u32   ni1 = (r1 < nv_tok) ? r1 : 0xFFFFFFFFu;
      lmtk_sort64_asc(&nv0, &ni0, &nv1, &ni1, l);
      lmtk_merge64_top_desc(&tv0a, &ti0a, &tv1a, &ti1a, nv0, ni0, nv1, ni1, l);
    }
    if (tb < T) {
      float nv0 = (r0 < nv_tok) ? lt[tb * 64u + l] : -__builtin_inff();
      u32   ni0 = (r0 < nv_tok) ? r0 : 0xFFFFFFFFu;
      float nv1 = (r1 < nv_tok) ? lt[tb * 64u + 32u + l] : -__builtin_inff();
      u32   ni1 = (r1 < nv_tok) ? r1 : 0xFFFFFFFFu;
      lmtk_sort64_asc(&nv0, &ni0, &nv1, &ni1, l);
      lmtk_merge64_top_desc(&tv0b, &ti0b, &tv1b, &ti1b, nv0, ni0, nv1, ni1, l);
    }
    lbarrier();
  }

  const u32 wg = wgid();
  if (ta < T) {
    const unsigned long off = ((unsigned long)ta * ng + wg) * K;
    if (l < K) { part_v[off + l] = tv0a; part_i[off + l] = ti0a; }
    if (32u + l < K) { part_v[off + 32u + l] = tv1a; part_i[off + 32u + l] = ti1a; }
  }
  if (tb < T) {
    const unsigned long off = ((unsigned long)tb * ng + wg) * K;
    if (l < K) { part_v[off + l] = tv0b; part_i[off + l] = ti0b; }
    if (32u + l < K) { part_v[off + 32u + l] = tv1b; part_i[off + 32u + l] = ti1b; }
  }
}

KERNEL IE_FWGS(256, 256) IE_WPE(10, 10) ie_lm_head_q4kw_g256_t32_sb_topk(
    const G u32x4 *qw, const G u32 *qs4, const G u8 *xq,
    u32 rows, u32 nv_tok, u32 nb, u32 T, u32 xs, u32 K, u32 ng,
    G float *part_v, G u32 *part_i) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4, n_tiles = (rows + 63u) >> 6;
  const u32 t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < T ? tk + 16u : T - 1u) * xs + seg * 16u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  float tv0[4], tv1[4];
  u32   ti0[4], ti1[4];
#pragma unroll
  for (u32 u = 0u; u < 4u; u++) {
    tv0[u] = -__builtin_inff(); tv1[u] = -__builtin_inff();
    ti0[u] = 0xFFFFFFFFu;       ti1[u] = 0xFFFFFFFFu;
  }

  for (u32 rwg = wgid(); rwg < n_tiles; rwg += ng) {
    const u32 rbase = rwg * 64u;
    const u32 rg16 = (rwg * 4u + rg < nrg) ? (rwg * 4u + rg) : (nrg - 1u);
    const G u32x4 *wp = qw + (((unsigned long)rg16 * nsb) * 2ul + kh) * 64ul + l;
    const u32 srg16 = (rwg * 4u + (t0 >> 4) < nrg) ? (rwg * 4u + (t0 >> 4)) : (nrg - 1u);
    const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);

    f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
    u32x4 wa0, wa1, wn0, wn1, rx0, rx1;
    u32 rs1 = 0u;
    float rsx = 0.0f, rsa = 0.0f;

#define LMTK32_FETCH(sb_, d0_, d1_) \
    do { \
      const G u32x4 *wcur_ = wp + (unsigned long)(sb_) * 128ul; \
      (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
      rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
      rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
      if (t0 < 32u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    } while (0)
#define LMTK32_STORE(bf_) \
    do { \
      *(LDSP u32x4 *)(g32sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
      *(LDSP u32x4 *)(g32sb_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
      if (t0 < 64u) { \
        g32sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
        g32sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
      } \
      if (t0 < 32u) { g32sb_sx[bf_][t0] = rsx; g32sb_sa[bf_][t0] = rsa; } \
    } while (0)
#define LMTK32_COMPUTE(bf_) \
    do { \
      const LDSP u8 *lx_ = g32sb_x[bf_]; \
      const u32 tu0 = l & 15u, tu1 = tu0 + 16u; \
      const v8i zm = (v8i)(0x4B400000); \
      v8i c0 = zm, c1 = zm; \
      _Pragma("unroll") \
      for (u32 kl = 0u; kl < 4u; kl++) { \
        const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z; \
        const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w; \
        const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)}; \
        const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)}; \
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

    LMTK32_FETCH(0u, wa0, wa1);
    LMTK32_STORE(0u);
    lbarrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 sb = 0u; sb + 1u < nsb; sb++) {
      LMTK32_FETCH(sb + 1u, wn0, wn1);
      LMTK32_COMPUTE(bf);
      LMTK32_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      wa0 = wn0; wa1 = wn1;
    }
    LMTK32_COMPUTE(bf);
    lbarrier();
#undef LMTK32_FETCH
#undef LMTK32_STORE
#undef LMTK32_COMPUTE

    LDSP f8 *red = (LDSP f8 *)g32sb_x[0];
    if (kh == 1u) { red[rg * 32u + l] = acc0; red[(4u + rg) * 32u + l] = acc1; }
    lbarrier();
    if (kh == 0u) { acc0 += red[rg * 32u + l]; acc1 += red[(4u + rg) * 32u + l]; }
    lbarrier();
    LDSP float *lt = (LDSP float *)g32sb_x[0];
    if (kh == 0u) {
      LDSP float *p0 = lt + (l & 15u) * 64u + 16u * rg + 8u * h;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) { p0[v] = acc0[v]; p0[16u * 64u + v] = acc1[v]; }
    }
    lbarrier();

    const u32 r0 = rbase + l, r1 = rbase + 32u + l;
#pragma unroll
    for (u32 u = 0u; u < 4u; u++) {
      const u32 tu = 4u * w + u;
      if (tu < T) {
        float nv0 = (r0 < nv_tok) ? lt[tu * 64u + l] : -__builtin_inff();
        u32   ni0 = (r0 < nv_tok) ? r0 : 0xFFFFFFFFu;
        float nv1 = (r1 < nv_tok) ? lt[tu * 64u + 32u + l] : -__builtin_inff();
        u32   ni1 = (r1 < nv_tok) ? r1 : 0xFFFFFFFFu;
        lmtk_sort64_asc(&nv0, &ni0, &nv1, &ni1, l);
        lmtk_merge64_top_desc(&tv0[u], &ti0[u], &tv1[u], &ti1[u], nv0, ni0, nv1, ni1, l);
      }
    }
    lbarrier();
  }

  const u32 wg = wgid();
#pragma unroll
  for (u32 u = 0u; u < 4u; u++) {
    const u32 tu = 4u * w + u;
    if (tu < T) {
      const unsigned long off = ((unsigned long)tu * ng + wg) * K;
      if (l < K) { part_v[off + l] = tv0[u]; part_i[off + l] = ti0[u]; }
      if (32u + l < K) { part_v[off + 32u + l] = tv1[u]; part_i[off + 32u + l] = ti1[u]; }
    }
  }
}

static LDS float lmtk_mv[8][64] __attribute__((aligned(16)));
static LDS u32   lmtk_mi[8][64] __attribute__((aligned(16)));

KERNEL IE_FWGS(256, 256) ie_lm_head_topk_merge(
    const G float *part_v, const G u32 *part_i,
    u32 ng, u32 K, float cap, G float *ov, G u32 *oi) {
  const u32 tk = wgid(), w = tid() >> 5, l = lane();
  float tv0 = -__builtin_inff(), tv1 = -__builtin_inff();
  u32   ti0 = 0xFFFFFFFFu,       ti1 = 0xFFFFFFFFu;

  for (u32 g = w; g < ng; g += 8u) {
    const unsigned long off = ((unsigned long)tk * ng + g) * K;
    /* Read sorted-descending partial list in REVERSE order -> ascending 0..63! */
    const u32 j0 = 63u - l, j1 = 31u - l;
    const float nv0 = (j0 < K) ? part_v[off + j0] : -__builtin_inff();
    const u32   ni0 = (j0 < K) ? part_i[off + j0] : 0xFFFFFFFFu;
    const float nv1 = (j1 < K) ? part_v[off + j1] : -__builtin_inff();
    const u32   ni1 = (j1 < K) ? part_i[off + j1] : 0xFFFFFFFFu;
    lmtk_merge64_top_desc(&tv0, &ti0, &tv1, &ti1, nv0, ni0, nv1, ni1, l);
  }
  lmtk_mv[w][l] = tv0; lmtk_mi[w][l] = ti0;
  lmtk_mv[w][32u + l] = tv1; lmtk_mi[w][32u + l] = ti1;
  lbarrier();
  if (w == 0u) {
    for (u32 ww = 1u; ww < 8u; ww++) {
      const float nv0 = lmtk_mv[ww][63u - l], nv1 = lmtk_mv[ww][31u - l];
      const u32   ni0 = lmtk_mi[ww][63u - l], ni1 = lmtk_mi[ww][31u - l];
      lmtk_merge64_top_desc(&tv0, &ti0, &tv1, &ti1, nv0, ni0, nv1, ni1, l);
    }
    const unsigned long ooff = (unsigned long)tk * K;
    if (l < K) { ov[ooff + l] = lmtk_apply_cap(tv0, cap); oi[ooff + l] = ti0; }
    if (32u + l < K) { ov[ooff + 32u + l] = lmtk_apply_cap(tv1, cap); oi[ooff + 32u + l] = ti1; }
  }
}
