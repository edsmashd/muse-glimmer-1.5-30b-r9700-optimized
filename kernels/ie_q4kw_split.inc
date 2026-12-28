/* ======================================================================================================
 * Wave 30C: Zero-LUT, Zero-Spill Split-Precision Target FFN Kernels ([Bot S3 Q3KW_G256 | Top S4 Q4KW_G256])
 *   - Auto-detects leading exact Q3 superblocks/row-groups (all nibbles in 0..7 & Group-256) at GPU load time!
 *   - Preserves pre-quantized GPTQ/ALS 3-bit weights BIT-EXACTLY (q3 = nb4 & 7u, s_out = eff_s, m_out = -eff_m).
 *   - ffn_gate/up (SwiGLU): 2 zero-overhead launches reusing 0-spill Q3KW_G256 + Q4KW_G256 SwiGLU kernels
 *     with ch_off offset (ZERO VGPR union penalty: 120/122 VGPRs on T=16, 174/188 VGPRs on T=32!).
 *   - ffn_down: Single fused 2-phase double-buffered WMMA kernel (Loop 1: Q3KW_G256 sb=0..s3-1 -> Loop 2:
 *     Q4KW_G256 sb=s3..nsb-1 into the SAME accumulators, ZERO LDS LUT, ZERO extra passes!).
 * ====================================================================================================== */

/* 1. Auto-scan ffn_gate+ffn_up [2*ffn, nb]: marks out_bad_sb[row_sb256]=1 if any weight in that 256-row group
 *    (in either gate or up) has bit3==1 or non-G256 scales. Grid: ((2*ffn/16)*nsb + 3) / 4. */
KERNEL ie_q4k_split_scan_wgu(const G u32 *qw, const G u16 *qs, G u32 *out_bad_sb, u32 ffn, u32 nb) {
  const u32 nsb = nb >> 3, nrg = (2u * ffn) >> 4;
  const u32 w = tid() >> 5, l = lane();
  const u32 tile_id = wgid() * 4u + (w >> 1);
  if (tile_id >= nrg * nsb) return;
  const u32 kh = w & 1u, h = l >> 4, r16 = l & 15u;
  const u32 rg16 = tile_id / nsb, sb = tile_id - rg16 * nsb;
  const u32 r = rg16 * 16u + r16;
  const G u8 *wp = (const G u8 *)qw + ((unsigned long)r * nb + 8u * sb + 4u * kh) * 16ul;
  u32 bad = 0u;
#pragma unroll
  for (u32 kl = 0u; kl < 4u; kl++) {
    const u32x4 raw = *(const G u32x4 *)(wp + kl * 16u);
    bad |= (raw.x | raw.y | raw.z | raw.w) & 0x88888888u;
  }
  if (kh == 0u && h == 0u) {
    const G u16 *swp = qs + (unsigned long)r * nb + 8u * sb;
    const u16 v0 = swp[0];
    const u32 sc0 = (u32)(v0 & 63u), mn0 = (u32)((v0 >> 8) & 63u);
#pragma unroll
    for (u32 k = 1u; k < 8u; k++) {
      const u16 vk = swp[k];
      bad |= ((u32)(vk & 63u) ^ sc0) | (((u32)((vk >> 8) & 63u)) ^ mn0);
    }
  }
  if (bad) {
    const u32 r_mod = (r < ffn) ? r : (r - ffn);
    out_bad_sb[r_mod >> 8] = 1u;
  }
}

/* 2. Auto-scan ffn_down [rows, nb]: marks out_bad_sb[sb]=1 if any weight in column superblock sb has bit3==1 or non-G256. */
KERNEL ie_q4k_split_scan_wdown(const G u32 *qw, const G u16 *qs, G u32 *out_bad_sb, u32 rows, u32 nb) {
  const u32 nsb = nb >> 3, nrg = rows >> 4;
  const u32 w = tid() >> 5, l = lane();
  const u32 tile_id = wgid() * 4u + (w >> 1);
  if (tile_id >= nrg * nsb) return;
  const u32 kh = w & 1u, h = l >> 4, r16 = l & 15u;
  const u32 rg16 = tile_id / nsb, sb = tile_id - rg16 * nsb;
  const u32 r = rg16 * 16u + r16;
  const G u8 *wp = (const G u8 *)qw + ((unsigned long)r * nb + 8u * sb + 4u * kh) * 16ul;
  u32 bad = 0u;
#pragma unroll
  for (u32 kl = 0u; kl < 4u; kl++) {
    const u32x4 raw = *(const G u32x4 *)(wp + kl * 16u);
    bad |= (raw.x | raw.y | raw.z | raw.w) & 0x88888888u;
  }
  if (kh == 0u && h == 0u) {
    const G u16 *swp = qs + (unsigned long)r * nb + 8u * sb;
    const u16 v0 = swp[0];
    const u32 sc0 = (u32)(v0 & 63u), mn0 = (u32)((v0 >> 8) & 63u);
#pragma unroll
    for (u32 k = 1u; k < 8u; k++) {
      const u16 vk = swp[k];
      bad |= ((u32)(vk & 63u) ^ sc0) | (((u32)((vk >> 8) & 63u)) ^ mn0);
    }
  }
  if (bad) out_bad_sb[sb] = 1u;
}

/* 3. Exact GPU repack for split ffn_gate+ffn_up [2*ffn, nb] with split at n3 (multiple of 256):
 *    - Q3 sub-matrix (rows [0..n3) gate + [ffn..ffn+n3) up): exact 3-bit q3 = nb4 & 7u, s_out = eff_s, m_out = -eff_m
 *    - Q4 sub-matrix (rows [n3..ffn) gate + [ffn+n3..2*ffn) up): exact Q4KW_G256
 *    Grid: ((2*ffn/16)*nsb + 3) / 4. */
KERNEL ie_q4k_to_split_wgu(const G u32 *qw, const G u16 *qs,
                           G u32 *dst_w3, G u32 *dst_s3,
                           G u32x4 *dst_w4, G u32 *dst_s4,
                           G u32 *bad_flag, u32 ffn, u32 nb, u32 n3) {
  const u32 nsb = nb >> 3, nrg = (2u * ffn) >> 4;
  const u32 w = tid() >> 5, l = lane();
  const u32 tile_id = wgid() * 4u + (w >> 1);
  if (tile_id >= nrg * nsb) return;
  const u32 kh = w & 1u, h = l >> 4, r16 = l & 15u;
  const u32 rg16 = tile_id / nsb, sb = tile_id - rg16 * nsb;
  const u32 r = rg16 * 16u + r16;
  const u32 is_up = (r >= ffn) ? 1u : 0u;
  const u32 r_mod = is_up ? (r - ffn) : r;
  const G u8 *wp = (const G u8 *)qw + ((unsigned long)r * nb + 8u * sb + 4u * kh) * 16ul;

  if (r_mod < n3) {
    /* Exact 3-bit Q3KW_G256 repack (NO >> 1 shift; q3 = nb4 & 7u!) */
    const u32 drg16 = (is_up * (n3 >> 4)) + (r_mod >> 4);
    const unsigned long dtile = (unsigned long)drg16 * nsb + sb;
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
    if (ovf) *bad_flag = 1u;
    G u32 *dst = dst_w3 + (dtile * 2ul + kh) * 192ul;
    ((G u32x4 *)(dst))[l] = (u32x4){lo_w[0], lo_w[1], lo_w[2], lo_w[3]};
    ((G q3_u32x2 *)(dst + 128u))[l] = (q3_u32x2){hi_n[0] | (hi_n[1] << 4), hi_n[2] | (hi_n[3] << 4)};
    if (kh == 0u && h == 0u) {
      const G u16 *swp = qs + (unsigned long)r * nb + 8u * sb;
      const G u16 *ddp = qs + (unsigned long)(2u * ffn) * nb + ((unsigned long)r * nsb + sb) * 2ul;
      const u16 v0 = swp[0];
      const u32 sc0 = (u32)(v0 & 63u), mn0 = (u32)((v0 >> 8) & 63u);
      u32 diff = 0u;
#pragma unroll
      for (u32 k = 1u; k < 8u; k++) {
        const u16 vk = swp[k];
        diff |= ((u32)(vk & 63u) ^ sc0) | (((u32)((vk >> 8) & 63u)) ^ mn0);
      }
      if (diff) *bad_flag = 1u;
      const f16 s_out = (f16)((float)__builtin_bit_cast(f16, ddp[0]) * (float)sc0);
      const f16 m_out = (f16)(-(float)__builtin_bit_cast(f16, ddp[1]) * (float)mn0);
      dst_s3[dtile * 16ul + r16] =
          (u32)__builtin_bit_cast(u16, s_out) | ((u32)__builtin_bit_cast(u16, m_out) << 16);
    }
  } else {
    /* Exact 4-bit Q4KW_G256 repack */
    const u32 n4 = ffn - n3;
    const u32 drg16 = (is_up * (n4 >> 4)) + ((r_mod - n3) >> 4);
    const unsigned long dtile = (unsigned long)drg16 * nsb + sb;
    u32 px[4], py[4];
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32x4 raw = *(const G u32x4 *)(wp + kl * 16u);
      const u32x4 nb4 = h ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
      px[kl] = nb4.x | (nb4.z << 4);
      py[kl] = nb4.y | (nb4.w << 4);
    }
    const unsigned long wbase = (dtile * 2ul + kh) * 64ul + l;
    dst_w4[wbase]        = (u32x4){px[0], py[0], px[1], py[1]};
    dst_w4[wbase + 32ul] = (u32x4){px[2], py[2], px[3], py[3]};
    if (kh == 0u && h == 0u) {
      const G u16 *swp = qs + (unsigned long)r * nb + 8u * sb;
      const G u16 *ddp = qs + (unsigned long)(2u * ffn) * nb + ((unsigned long)r * nsb + sb) * 2ul;
      const u16 v0 = swp[0];
      const u32 sc0 = (u32)(v0 & 63u), mn0 = (u32)((v0 >> 8) & 63u);
      u32 diff = 0u;
#pragma unroll
      for (u32 k = 1u; k < 8u; k++) {
        const u16 vk = swp[k];
        diff |= ((u32)(vk & 63u) ^ sc0) | (((u32)((vk >> 8) & 63u)) ^ mn0);
      }
      if (diff) *bad_flag = 1u;
      const f16 s_out = (f16)((float)__builtin_bit_cast(f16, ddp[0]) * (float)sc0);
      const f16 m_out = (f16)(-(float)__builtin_bit_cast(f16, ddp[1]) * (float)mn0);
      dst_s4[dtile * 16ul + r16] =
          (u32)__builtin_bit_cast(u16, s_out) | ((u32)__builtin_bit_cast(u16, m_out) << 16);
    }
  }
}

/* 4. Exact GPU repack for split ffn_down [rows, nb] with column superblock split at s3 (0..nsb):
 *    - sb < s3  -> dst_w3 (Q3KW_G256, stride s3*384 u32 per rg16, exact q3 = nb4 & 7u!)
 *    - sb >= s3 -> dst_w4 (Q4KW_G256, stride (nsb-s3)*128 u32x4 per rg16)
 *    - all sb   -> dst_s4 (nrg * nsb * 16 u32, {f16 eff_s, f16(-eff_m)}) */
KERNEL ie_q4k_to_split_wdown(const G u32 *qw, const G u16 *qs,
                             G u32 *dst_w3, G u32x4 *dst_w4, G u32 *dst_s4,
                             G u32 *bad_flag, u32 rows, u32 nb, u32 s3) {
  const u32 nsb = nb >> 3, nrg = rows >> 4;
  const u32 w = tid() >> 5, l = lane();
  const u32 tile_id = wgid() * 4u + (w >> 1);
  if (tile_id >= nrg * nsb) return;
  const u32 kh = w & 1u, h = l >> 4, r16 = l & 15u;
  const u32 rg16 = tile_id / nsb, sb = tile_id - rg16 * nsb;
  const u32 r = rg16 * 16u + r16;
  const G u8 *wp = (const G u8 *)qw + ((unsigned long)r * nb + 8u * sb + 4u * kh) * 16ul;

  if (sb < s3) {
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
    if (ovf) *bad_flag = 1u;
    const unsigned long dtile = (unsigned long)rg16 * s3 + sb;
    G u32 *dst = dst_w3 + (dtile * 2ul + kh) * 192ul;
    ((G u32x4 *)(dst))[l] = (u32x4){lo_w[0], lo_w[1], lo_w[2], lo_w[3]};
    ((G q3_u32x2 *)(dst + 128u))[l] = (q3_u32x2){hi_n[0] | (hi_n[1] << 4), hi_n[2] | (hi_n[3] << 4)};
  } else {
    const u32 s4 = nsb - s3;
    u32 px[4], py[4];
#pragma unroll
    for (u32 kl = 0u; kl < 4u; kl++) {
      const u32x4 raw = *(const G u32x4 *)(wp + kl * 16u);
      const u32x4 nb4 = h ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
      px[kl] = nb4.x | (nb4.z << 4);
      py[kl] = nb4.y | (nb4.w << 4);
    }
    const unsigned long dtile = (unsigned long)rg16 * s4 + (sb - s3);
    const unsigned long wbase = (dtile * 2ul + kh) * 64ul + l;
    dst_w4[wbase]        = (u32x4){px[0], py[0], px[1], py[1]};
    dst_w4[wbase + 32ul] = (u32x4){px[2], py[2], px[3], py[3]};
  }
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
    if (diff) *bad_flag = 1u;
    const f16 s_out = (f16)((float)__builtin_bit_cast(f16, ddp[0]) * (float)sc0);
    const f16 m_out = (f16)(-(float)__builtin_bit_cast(f16, ddp[1]) * (float)mn0);
    dst_s4[(unsigned long)tile_id * 16ul + r16] =
        (u32)__builtin_bit_cast(u16, s_out) | ((u32)__builtin_bit_cast(u16, m_out) << 16);
  }
}

/* 5. T=1..16 Split-Precision ffn_down GEMM: Loop 1 (Q3KW_G256 sb=0..s3-1) + Loop 2 (Q4KW_G256 sb=s3..nsb-1).
 *    ZERO LDS LUT, ZERO extra passes, ZERO spills! */
KERNEL IE_WPE(12, 16) ie_gemm_split_q3q4_t16(const G u32 *pw3, const G u32x4 *pw4, const G u32 *qs4,
                                             const G u8 *xq, G float *y, u32 rows, u32 nb, u32 s3,
                                             const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                             const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 nsb = nb >> 3, nrg = rows >> 4, s4 = nsb - s3;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc = (f8)(0.0f);
  const u32 rg16 = (wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u);
  const G u32 *wp3   = pw3 + ((unsigned long)rg16 * s3 * 2ul + kh) * 192ul;
  const G u32x4 *wp4 = pw4 + (((unsigned long)rg16 * s4) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < T ? sxt : T - 1u) * xs + 36u * nb) + sxb;

  u32x4 rx;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define SP16_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16w_x[bf_] + tk * G16_LS + seg * 16u) = rx; \
    if (t0 < 64u) { \
      g16g_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16g_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 128u) { g16w_sx[bf_][t0] = rsx; g16w_sa[bf_][t0] = (float)rsa * rsx; } \
  } while (0)

  /* Phase 1: Q3KW_G256 superblocks [0 .. s3) */
  if (s3 > 0u) {
    u32x4 la0, ln0;
    q3_u32x2 ha0, hn0;
#define SP16_Q3_FETCH(sb_, d0_, d1_) \
    do { \
      const G u32 *wcur_ = wp3 + (unsigned long)(sb_) * 384ul; \
      (d0_) = ((const G u32x4 *)(wcur_))[l]; \
      (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
      rx = *(const G u32x4 *)(xp + (unsigned long)(sb_) * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
      if (t0 < 128u) { rsx = sxp[(sb_) * 8u]; rsa = sap[(sb_) * 8u]; } \
    } while (0)
    SP16_Q3_FETCH(0u, la0, ha0);
    SP16_STORE(0u);
    barrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 sb = 0u; sb < s3; sb++) {
      const int more = sb + 1u < s3;
      if (more) SP16_Q3_FETCH(sb + 1u, ln0, hn0);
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
      if (more) SP16_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      la0 = ln0; ha0 = hn0;
    }
#undef SP16_Q3_FETCH
  }

  /* Phase 2: Q4KW_G256 superblocks [s3 .. nsb) */
  if (s4 > 0u) {
    u32x4 wa0, wa1, wn0, wn1;
#define SP16_Q4_FETCH(j_, d0_, d1_) \
    do { \
      const u32 sb_ = s3 + (j_); \
      const G u32x4 *wcur_ = wp4 + (unsigned long)(j_) * 128ul; \
      (d0_) = wcur_[0]; \
      (d1_) = wcur_[32]; \
      rx = *(const G u32x4 *)(xp + (unsigned long)sb_ * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)sb_ * 16ul]; \
      if (t0 < 128u) { rsx = sxp[sb_ * 8u]; rsa = sap[sb_ * 8u]; } \
    } while (0)
    SP16_Q4_FETCH(0u, wa0, wa1);
    SP16_STORE(0u);
    barrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 j = 0u; j < s4; j++) {
      const int more = j + 1u < s4;
      if (more) SP16_Q4_FETCH(j + 1u, wn0, wn1);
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
        const u32 px = (kl == 0u) ? wa0.x : (kl == 1u) ? wa0.z : (kl == 2u) ? wa1.x : wa1.z;
        const u32 py = (kl == 0u) ? wa0.y : (kl == 1u) ? wa0.w : (kl == 2u) ? wa1.y : wa1.w;
        const v2i a0 = {(int)(px & 0x0F0F0F0Fu), (int)(py & 0x0F0F0F0Fu)};
        const v2i a1 = {(int)((px >> 4) & 0x0F0F0F0Fu), (int)((py >> 4) & 0x0F0F0F0Fu)};
        const v2i b0 = {(int)b.x, (int)b.y}, b1 = {(int)b.z, (int)b.w};
        v8i c = IE_WMMA_IU8(1, a0, 1, b0, zm, 0);
        c = IE_WMMA_IU8(1, a1, 1, b1, c, 0);
        s_acc += dx * (__builtin_bit_cast(f8, c) - 12582912.0f);
      }
      const f8 sw = *(const LDSP f8 *)(g16g_sw[bf] + 16u * rg + 8u * h);
      const f8 mn = *(const LDSP f8 *)(g16g_mn[bf] + 16u * rg + 8u * h);
      acc += sw * s_acc + mn * xa_sum;
      if (more) SP16_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      wa0 = wn0; wa1 = wn1;
    }
#undef SP16_Q4_FETCH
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
  if (y && kh == 0u) {
    acc += red[rg * 32u + l];
    const u32 t = l & 15u;
    if (t < T) {
      const float lh = lora_b ? ((lhs >> 31) ? g16w_lh[t] : lora_h[t * lhs]) : 0.0f;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r = rbase + 16u * rg + 8u * h + v;
        if (r < rows) {
          float val = acc[v];
          if (bias) val += bias[r];
          if (res) val += res[(unsigned long)t * rs + r];
          if (lora_b) val += lh * lora_b[r];
          y[(unsigned long)t * ys + r] = val;
        }
      }
    }
  }
#undef SP16_STORE
}

/* 6. T=17..32 & Prefill Split-Precision ffn_down Double-Buffered GEMM: Q3KW_G256 [0..s3) + Q4KW_G256 [s3..nsb). */
KERNEL IE_WPE(8, 12) ie_gemm_split_q3q4_t32_db(const G u32 *pw3, const G u32x4 *pw4, const G u32 *qs4,
                                               const G u8 *xq, G float *y, u32 rows, u32 nb, u32 s3,
                                               const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs,
                                               const G float *lora_h, const G float *lora_b, u32 lhs) {
  const u32 tbase = tokid() * 32u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 32u) ? (T - tbase) : 32u;
  xq += (unsigned long)tbase * xs;
  if (y) y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 nsb = nb >> 3, nrg = rows >> 4, s4 = nsb - s3;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
  const u32 rg16 = (wgid() * 4u + rg < nrg) ? (wgid() * 4u + rg) : (nrg - 1u);
  const G u32 *wp3   = pw3 + ((unsigned long)rg16 * s3 * 2ul + kh) * 192ul;
  const G u32x4 *wp4 = pw4 + (((unsigned long)rg16 * s4) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (wgid() * 4u + (t0 >> 4) < nrg) ? (wgid() * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const u32 sxt = t0 >> 3, sxb = t0 & 7u;
  const G float *sxp = (const G float *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 32u * nb) + sxb;
  const G int *sap = (const G int *)(xq + (unsigned long)(sxt < tn ? sxt : tn - 1u) * xs + 36u * nb) + sxb;

  u32x4 rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f;
  int rsa = 0;

#define SP32_STORE(bf_) \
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

  if (s3 > 0u) {
    u32x4 la0, ln0;
    q3_u32x2 ha0, hn0;
#define SP32_Q3_FETCH(sb_, d0_, d1_) \
    do { \
      const G u32 *wcur_ = wp3 + (unsigned long)(sb_) * 384ul; \
      (d0_) = ((const G u32x4 *)(wcur_))[l]; \
      (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
      rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
      rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
      rsx = sxp[(sb_) * 8u]; \
      rsa = sap[(sb_) * 8u]; \
    } while (0)
    SP32_Q3_FETCH(0u, la0, ha0);
    SP32_STORE(0u);
    barrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 sb = 0u; sb < s3; sb++) {
      const int more = sb + 1u < s3;
      if (more) SP32_Q3_FETCH(sb + 1u, ln0, hn0);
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
        q3_decode_kl(la0, ha0, kl, &a0, &a1);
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
      if (more) SP32_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      la0 = ln0; ha0 = hn0;
    }
#undef SP32_Q3_FETCH
  }

  if (s4 > 0u) {
    u32x4 wa0, wa1, wn0, wn1;
#define SP32_Q4_FETCH(j_, d0_, d1_) \
    do { \
      const u32 sb_ = s3 + (j_); \
      const G u32x4 *wcur_ = wp4 + (unsigned long)(j_) * 128ul; \
      (d0_) = wcur_[0]; \
      (d1_) = wcur_[32]; \
      rx0 = *(const G u32x4 *)(xp0 + (unsigned long)sb_ * 256ul); \
      rx1 = *(const G u32x4 *)(xp1 + (unsigned long)sb_ * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)sb_ * 16ul]; \
      rsx = sxp[sb_ * 8u]; \
      rsa = sap[sb_ * 8u]; \
    } while (0)
    SP32_Q4_FETCH(0u, wa0, wa1);
    SP32_STORE(0u);
    barrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 j = 0u; j < s4; j++) {
      const int more = j + 1u < s4;
      if (more) SP32_Q4_FETCH(j + 1u, wn0, wn1);
      const LDSP u8 *lx = g32w_x[bf];
      const LDSP float *lsx = g32w_sx[bf];
      const LDSP short *lsa = g32w_sa[bf];
      const v8i zm = (v8i)(0x4B400000);
      f8 s_acc0 = (f8)(0.0f), s_acc1 = (f8)(0.0f);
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
      if (more) SP32_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      wa0 = wn0; wa1 = wn1;
    }
#undef SP32_Q4_FETCH
  }

  LDSP f8 *red = (LDSP f8 *)g32w_x;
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
  if (y && kh == 0u) {
    acc0 += red[rg * 32u + l];
    acc1 += red[(4u + rg) * 32u + l];
    const u32 t0_loc = l & 15u, t1_loc = t0_loc + 16u;
    if (t0_loc < tn) {
      const float lh0 = lora_b ? ((lhs >> 31) ? g32w_lh[t0_loc] : lora_h[t0_loc * lhs]) : 0.0f;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r = rbase + 16u * rg + 8u * h + v;
        if (r < rows) {
          float val = acc0[v];
          if (bias) val += bias[r];
          if (res) val += res[(unsigned long)t0_loc * rs + r];
          if (lora_b) val += lh0 * lora_b[r];
          y[(unsigned long)t0_loc * ys + r] = val;
        }
      }
    }
    if (t1_loc < tn) {
      const float lh1 = lora_b ? ((lhs >> 31) ? g32w_lh[t1_loc] : lora_h[t1_loc * lhs]) : 0.0f;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r = rbase + 16u * rg + 8u * h + v;
        if (r < rows) {
          float val = acc1[v];
          if (bias) val += bias[r];
          if (res) val += res[(unsigned long)t1_loc * rs + r];
          if (lora_b) val += lh1 * lora_b[r];
          y[(unsigned long)t1_loc * ys + r] = val;
        }
      }
    }
  }
#undef SP32_STORE
}

/* ======================================================================================================
 * Wave 75: Full W72-Parity Pure-INT32 Q8_SB256 Split-Precision wdown Kernels (sp=0, priv=0)
 *   - 7. ie_gemm_split_q3q4_t16_sb_sk  (Uniform Split-K across any s3 in 1..77, 1.000x WG balance!)
 *   - 8. ie_gemm_split_q3q4_t32_sb_sk  (Uniform Split-K T=17..32)
 *   - 9. ie_gemm_split_q3q4_t48_sb_sk  (Uniform Split-K T=33..48 — kills the +6.93 ms T=32->40 cliff!)
 *   - 10. ie_gemm_split_q3q4_t128_sb   (1-launch 128x128 2x4 WMMA prefill — restores 3,350+ tok/s prefill!)
 * ====================================================================================================== */

KERNEL IE_FWGS(256, 256) IE_WPE(12, 12) ie_gemm_split_q3q4_t16_sb_sk(
    const G u32 *pw3, const G u32x4 *pw4, const G u32 *qs4, const G u8 *xq, G float *y,
    u32 rows, u32 nb, u32 s3, const G float *bias, const G float *res,
    u32 T, u32 xs, u32 ys, u32 rs,
    const G float *lora_h, const G float *lora_b, u32 lhs,
    u32 sk_n, u32 sk_f32) {
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4, nrg64 = (rows + 63u) >> 6, s4 = nsb - s3;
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
  const G u32 *wp3   = pw3 + ((unsigned long)rg16 * s3 * 2ul + kh) * 192ul;
  const G u32x4 *wp4 = pw4 + (((unsigned long)rg16 * s4) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < T ? tk : T - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 4u + (t0 >> 4) < nrg) ? (rwg * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < T ? t0 : T - 1u) * xs + 36u * nb);

  const u32 q3_0 = sb0, q3_1 = (sb1 < s3) ? sb1 : s3;
  const u32 q4_0 = (sb0 > s3) ? sb0 : s3, q4_1 = sb1;
  u32x4 rx0;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define SPSB16_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g16sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    if (t0 < 64u) { \
      g16sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g16sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 16u) { g16sb_sx[bf_][t0] = rsx; g16sb_sa[bf_][t0] = rsa; } \
  } while (0)

  if (q3_0 < q3_1) {
    u32x4 la0, ln0;
    q3_u32x2 ha0, hn0;
#define SPSB16_Q3_FETCH(sb_, d0_, d1_) \
    do { \
      const G u32 *wcur_ = wp3 + (unsigned long)(sb_) * 384ul; \
      (d0_) = ((const G u32x4 *)(wcur_))[l]; \
      (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
      rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
      if (t0 < 16u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    } while (0)
#define SPSB16_Q3_COMPUTE(bf_) \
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
    SPSB16_Q3_FETCH(q3_0, la0, ha0);
    SPSB16_STORE(0u);
    lbarrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 sb = q3_0; sb + 1u < q3_1; sb++) {
      SPSB16_Q3_FETCH(sb + 1u, ln0, hn0);
      SPSB16_Q3_COMPUTE(bf);
      SPSB16_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      la0 = ln0; ha0 = hn0;
    }
    SPSB16_Q3_COMPUTE(bf);
    lbarrier();
#undef SPSB16_Q3_FETCH
#undef SPSB16_Q3_COMPUTE
  }

  if (q4_0 < q4_1) {
    u32x4 wa0, wa1, wn0, wn1;
#define SPSB16_Q4_FETCH(sb_, d0_, d1_) \
    do { \
      const G u32x4 *wcur_ = wp4 + (unsigned long)((sb_) - s3) * 128ul; \
      (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
      rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
      if (t0 < 16u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    } while (0)
#define SPSB16_Q4_COMPUTE(bf_) \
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
    SPSB16_Q4_FETCH(q4_0, wa0, wa1);
    SPSB16_STORE(0u);
    lbarrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 sb = q4_0; sb + 1u < q4_1; sb++) {
      SPSB16_Q4_FETCH(sb + 1u, wn0, wn1);
      SPSB16_Q4_COMPUTE(bf);
      SPSB16_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      wa0 = wn0; wa1 = wn1;
    }
    SPSB16_Q4_COMPUTE(bf);
    lbarrier();
#undef SPSB16_Q4_FETCH
#undef SPSB16_Q4_COMPUTE
  }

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
  const int fast_f4 = (rbase + 64u <= rows) && ((ys & 3u) == 0u) && (sk_id != 0u || !res || ((rs & 3u) == 0u));
  const u32 tk_ = 2u * w + (l >> 4), c4_ = l & 15u, r4_ = rbase + 4u * c4_;
  if (tk_ < T) {
    f32x4 vv_ = *(const LDSP f32x4 *)(lt + tk_ * 68u + 4u * c4_);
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
#undef SPSB16_STORE
}

KERNEL IE_FWGS(256, 256) IE_WPE(10, 10) ie_gemm_split_q3q4_t32_sb_sk(
    const G u32 *pw3, const G u32x4 *pw4, const G u32 *qs4, const G u8 *xq, G float *y,
    u32 rows, u32 nb, u32 s3, const G float *bias, const G float *res,
    u32 T, u32 xs, u32 ys, u32 rs,
    const G float *lora_h, const G float *lora_b, u32 lhs,
    u32 sk_n, u32 sk_f32) {
  const u32 tbase = tokid() * 32u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 32u) ? (T - tbase) : 32u;
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4, nrg64 = (rows + 63u) >> 6, s4 = nsb - s3;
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
  const G u32 *wp3   = pw3 + ((unsigned long)rg16 * s3 * 2ul + kh) * 192ul;
  const G u32x4 *wp4 = pw4 + (((unsigned long)rg16 * s4) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 4u + (t0 >> 4) < nrg) ? (rwg * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  const u32 q3_0 = sb0, q3_1 = (sb1 < s3) ? sb1 : s3;
  const u32 q4_0 = (sb0 > s3) ? sb0 : s3, q4_1 = sb1;
  u32x4 rx0, rx1;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define SPSB32_STORE(bf_) \
  do { \
    *(LDSP u32x4 *)(g32sb_x[bf_] + tk * G16_LS + seg * 16u) = rx0; \
    *(LDSP u32x4 *)(g32sb_x[bf_] + (tk + 16u) * G16_LS + seg * 16u) = rx1; \
    if (t0 < 64u) { \
      g32sb_sw[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
      g32sb_mn[bf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
    } \
    if (t0 < 32u) { g32sb_sx[bf_][t0] = rsx; g32sb_sa[bf_][t0] = rsa; } \
  } while (0)

  if (q3_0 < q3_1) {
    u32x4 la0, ln0;
    q3_u32x2 ha0, hn0;
#define SPSB32_Q3_FETCH(sb_, d0_, d1_) \
    do { \
      const G u32 *wcur_ = wp3 + (unsigned long)(sb_) * 384ul; \
      (d0_) = ((const G u32x4 *)(wcur_))[l]; \
      (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
      rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
      rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
      if (t0 < 32u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    } while (0)
#define SPSB32_Q3_COMPUTE(bf_) \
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
    SPSB32_Q3_FETCH(q3_0, la0, ha0);
    SPSB32_STORE(0u);
    lbarrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 sb = q3_0; sb + 1u < q3_1; sb++) {
      SPSB32_Q3_FETCH(sb + 1u, ln0, hn0);
      SPSB32_Q3_COMPUTE(bf);
      SPSB32_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      la0 = ln0; ha0 = hn0;
    }
    SPSB32_Q3_COMPUTE(bf);
    lbarrier();
#undef SPSB32_Q3_FETCH
#undef SPSB32_Q3_COMPUTE
  }

  if (q4_0 < q4_1) {
    u32x4 wa0, wa1, wn0, wn1;
#define SPSB32_Q4_FETCH(sb_, d0_, d1_) \
    do { \
      const G u32x4 *wcur_ = wp4 + (unsigned long)((sb_) - s3) * 128ul; \
      (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
      rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
      rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
      if (t0 < 32u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    } while (0)
#define SPSB32_Q4_COMPUTE(bf_) \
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
    SPSB32_Q4_FETCH(q4_0, wa0, wa1);
    SPSB32_STORE(0u);
    lbarrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 sb = q4_0; sb + 1u < q4_1; sb++) {
      SPSB32_Q4_FETCH(sb + 1u, wn0, wn1);
      SPSB32_Q4_COMPUTE(bf);
      SPSB32_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      wa0 = wn0; wa1 = wn1;
    }
    SPSB32_Q4_COMPUTE(bf);
    lbarrier();
#undef SPSB32_Q4_FETCH
#undef SPSB32_Q4_COMPUTE
  }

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
#undef SPSB32_STORE
}

KERNEL IE_FWGS(256, 256) IE_WPE(8, 10) ie_gemm_split_q3q4_t48_sb_sk(
    const G u32 *pw3, const G u32x4 *pw4, const G u32 *qs4, const G u8 *xq, G float *y,
    u32 rows, u32 nb, u32 s3, const G float *bias, const G float *res,
    u32 T, u32 xs, u32 ys, u32 rs,
    const G float *lora_h, const G float *lora_b, u32 lhs,
    u32 sk_n, u32 sk_f32) {
  const u32 tbase = tokid() * 48u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 48u) ? (T - tbase) : 48u;
  const u32 nsb = nb >> 3, nrg = (rows + 15u) >> 4, nrg64 = (rows + 63u) >> 6, s4 = nsb - s3;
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
  const G u32 *wp3   = pw3 + ((unsigned long)rg16 * s3 * 2ul + kh) * 192ul;
  const G u32x4 *wp4 = pw4 + (((unsigned long)rg16 * s4) * 2ul + kh) * 64ul + l;
  const u32 tk = t0 >> 4, seg = t0 & 15u;
  const G u8 *xp0 = xq + (unsigned long)(tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const G u8 *xp1 = xq + (unsigned long)(tk + 16u < tn ? tk + 16u : tn - 1u) * xs + seg * 16u;
  const G u8 *xp2 = xq + (unsigned long)(tk + 32u < tn ? tk + 32u : tn - 1u) * xs + seg * 16u;
  const u32 srg16 = (rwg * 4u + (t0 >> 4) < nrg) ? (rwg * 4u + (t0 >> 4)) : (nrg - 1u);
  const G u32 *sp = qs4 + (unsigned long)srg16 * nsb * 16ul + (t0 & 15u);
  const G float *sxp = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 32u * nb);
  const G float *sap = (const G float *)(xq + (unsigned long)(t0 < tn ? t0 : tn - 1u) * xs + 36u * nb);

  const u32 q3_0 = sb0, q3_1 = (sb1 < s3) ? sb1 : s3;
  const u32 q4_0 = (sb0 > s3) ? sb0 : s3, q4_1 = sb1;
  u32x4 rx0, rx1, rx2;
  u32 rs1 = 0u;
  float rsx = 0.0f, rsa = 0.0f;

#define SPSB48_STORE(bf_) \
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

  if (q3_0 < q3_1) {
    u32x4 la0, ln0;
    q3_u32x2 ha0, hn0;
#define SPSB48_Q3_FETCH(sb_, d0_, d1_) \
    do { \
      const G u32 *wcur_ = wp3 + (unsigned long)(sb_) * 384ul; \
      (d0_) = ((const G u32x4 *)(wcur_))[l]; \
      (d1_) = ((const G q3_u32x2 *)(wcur_ + 128u))[l]; \
      rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
      rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
      rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
      if (t0 < 48u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    } while (0)
#define SPSB48_Q3_COMPUTE(bf_) \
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
    SPSB48_Q3_FETCH(q3_0, la0, ha0);
    SPSB48_STORE(0u);
    lbarrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 sb = q3_0; sb + 1u < q3_1; sb++) {
      SPSB48_Q3_FETCH(sb + 1u, ln0, hn0);
      SPSB48_Q3_COMPUTE(bf);
      SPSB48_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      la0 = ln0; ha0 = hn0;
    }
    SPSB48_Q3_COMPUTE(bf);
    lbarrier();
#undef SPSB48_Q3_FETCH
#undef SPSB48_Q3_COMPUTE
  }

  if (q4_0 < q4_1) {
    u32x4 wa0, wa1, wn0, wn1;
#define SPSB48_Q4_FETCH(sb_, d0_, d1_) \
    do { \
      const G u32x4 *wcur_ = wp4 + (unsigned long)((sb_) - s3) * 128ul; \
      (d0_) = wcur_[0]; (d1_) = wcur_[32]; \
      rx0 = *(const G u32x4 *)(xp0 + (unsigned long)(sb_) * 256ul); \
      rx1 = *(const G u32x4 *)(xp1 + (unsigned long)(sb_) * 256ul); \
      rx2 = *(const G u32x4 *)(xp2 + (unsigned long)(sb_) * 256ul); \
      if (t0 < 64u) rs1 = sp[(unsigned long)(sb_) * 16ul]; \
      if (t0 < 48u) { rsx = sxp[(sb_)]; rsa = sap[(sb_)]; } \
    } while (0)
#define SPSB48_Q4_COMPUTE(bf_) \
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
    SPSB48_Q4_FETCH(q4_0, wa0, wa1);
    SPSB48_STORE(0u);
    lbarrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 sb = q4_0; sb + 1u < q4_1; sb++) {
      SPSB48_Q4_FETCH(sb + 1u, wn0, wn1);
      SPSB48_Q4_COMPUTE(bf);
      SPSB48_STORE(bf ^ 1u);
      lbarrier();
      bf ^= 1u;
      wa0 = wn0; wa1 = wn1;
    }
    SPSB48_Q4_COMPUTE(bf);
    lbarrier();
#undef SPSB48_Q4_FETCH
#undef SPSB48_Q4_COMPUTE
  }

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
#undef SPSB48_STORE
}

/* Wave 76B: 256-thread 4x2 Wave Grid (FULL 2x4 tile reuse + single-b streaming),
 * FULL double-buffered FX-before-FW-before-WMMA prefetch in BOTH Q3 and Q4 phases (fixes B3 synchronous VMEM stall!),
 * + SWZ_T=8 MALL panel swizzle! */
KERNEL IE_FWGS(256, 256) IE_WPE(4, 8) ie_gemm_split_q3q4_t128_sb(
    const G u32 *pw3, const G u32x4 *pw4, const G u32 *qs4, const G u8 *xq, G float *y,
    u32 rows, u32 nb, u32 s3, const G float *bias, const G float *res,
    u32 T, u32 xs, u32 ys, u32 rs,
    const G float *lora_h, const G float *lora_b, u32 lhs) {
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
  xq += (unsigned long)tbase * xs;
  if (y) y += (unsigned long)tbase * ys;
  if (res) res += (unsigned long)tbase * rs;
  if (lora_h && lora_b) lora_h += (unsigned long)tbase * ((lhs >> 31) ? (lhs & 0x7FFFFFFFu) : lhs);

  const u32 nsb = __builtin_amdgcn_readfirstlane(nb >> 3);
  const u32 s4 = __builtin_amdgcn_readfirstlane(nsb - s3);
  const u32 nrg = __builtin_amdgcn_readfirstlane((rows + 15u) >> 4);
  const u32 rbase = __builtin_amdgcn_readfirstlane(rb * 128u);
  const u32 t0 = tid(), w = __builtin_amdgcn_readfirstlane(t0 >> 5), l = lane(), h = l >> 4, t_lo = l & 15u;
  const u32 wy = __builtin_amdgcn_readfirstlane(w >> 1), wx = __builtin_amdgcn_readfirstlane(w & 1u);
  const u32 tx0 = 64u * wx + t_lo;
  f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f), acc2 = (f8)(0.0f), acc3 = (f8)(0.0f);
  f8 acc4 = (f8)(0.0f), acc5 = (f8)(0.0f), acc6 = (f8)(0.0f), acc7 = (f8)(0.0f);

  const u32 rg0 = __builtin_amdgcn_readfirstlane((rb * 8u + 2u * wy < nrg) ? (rb * 8u + 2u * wy) : (nrg - 1u));
  const u32 rg1 = __builtin_amdgcn_readfirstlane((rb * 8u + 2u * wy + 1u < nrg) ? (rb * 8u + 2u * wy + 1u) : (nrg - 1u));
  const u32 tk = t0 >> 2, seg = t0 & 3u;
  const u32 xp0_off = (tk < tn ? tk : tn - 1u) * xs + seg * 16u;
  const u32 xp1_off = (tk + 64u < tn ? tk + 64u : tn - 1u) * xs + seg * 16u;
  const u32 srg_loc = t0 >> 4;
  const u32 srg16 = (srg_loc < 8u && rb * 8u + srg_loc < nrg) ? (rb * 8u + srg_loc) : (nrg - 1u);
  const u32 sp_off = srg16 * nsb * 16u + (t0 & 15u);
  const u32 ts_off = (t0 < tn ? t0 : tn - 1u) * xs;

#define SP128_FLUSH(sbf_) \
  do { \
    { \
      const f8 sw0_ = *(const LDSP f8 *)(g128k_sw[sbf_] + 32u * wy + 8u * h); \
      acc0 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0]),       __builtin_bit_cast(f8, ic0) - 12582912.0f, acc0); \
      acc1 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0 + 16u]), __builtin_bit_cast(f8, ic1) - 12582912.0f, acc1); \
      acc2 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0 + 32u]), __builtin_bit_cast(f8, ic2) - 12582912.0f, acc2); \
      acc3 = __builtin_elementwise_fma(sw0_ * (f8)(g128k_sx[sbf_][tx0 + 48u]), __builtin_bit_cast(f8, ic3) - 12582912.0f, acc3); \
      ic0 = (v8i)(0x4B400000); ic1 = (v8i)(0x4B400000); ic2 = (v8i)(0x4B400000); ic3 = (v8i)(0x4B400000); \
    } \
    { \
      const f8 sw1_ = *(const LDSP f8 *)(g128k_sw[sbf_] + 32u * wy + 16u + 8u * h); \
      acc4 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0]),       __builtin_bit_cast(f8, ic4) - 12582912.0f, acc4); \
      acc5 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0 + 16u]), __builtin_bit_cast(f8, ic5) - 12582912.0f, acc5); \
      acc6 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0 + 32u]), __builtin_bit_cast(f8, ic6) - 12582912.0f, acc6); \
      acc7 = __builtin_elementwise_fma(sw1_ * (f8)(g128k_sx[sbf_][tx0 + 48u]), __builtin_bit_cast(f8, ic7) - 12582912.0f, acc7); \
      ic4 = (v8i)(0x4B400000); ic5 = (v8i)(0x4B400000); ic6 = (v8i)(0x4B400000); ic7 = (v8i)(0x4B400000); \
    } \
    { \
      const f8 mn0_ = *(const LDSP f8 *)(g128k_mn[sbf_] + 32u * wy + 8u * h); \
      acc0 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0]),       acc0); \
      acc1 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0 + 16u]), acc1); \
      acc2 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0 + 32u]), acc2); \
      acc3 = __builtin_elementwise_fma(mn0_, (f8)(g128k_sa[sbf_][tx0 + 48u]), acc3); \
    } \
    { \
      const f8 mn1_ = *(const LDSP f8 *)(g128k_mn[sbf_] + 32u * wy + 16u + 8u * h); \
      acc4 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0]),       acc4); \
      acc5 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0 + 16u]), acc5); \
      acc6 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0 + 32u]), acc6); \
      acc7 = __builtin_elementwise_fma(mn1_, (f8)(g128k_sa[sbf_][tx0 + 48u]), acc7); \
    } \
  } while (0)

  /* Phase 1: Q3KW_G256 superblocks [0 .. s3) — FULL 2x4 tile reuse + overlapped FX-before-FW-before-WMMA prefetch! */
  if (s3 > 0u) {
    v8i ic0 = (v8i)(0x4B400000), ic1 = (v8i)(0x4B400000), ic2 = (v8i)(0x4B400000), ic3 = (v8i)(0x4B400000);
    v8i ic4 = (v8i)(0x4B400000), ic5 = (v8i)(0x4B400000), ic6 = (v8i)(0x4B400000), ic7 = (v8i)(0x4B400000);
    const u32 nkh3 = __builtin_amdgcn_readfirstlane(s3 << 1);
    const G u32 *wp3_0 = pw3 + (unsigned long)rg0 * s3 * 384ul;
    const unsigned long wp3_d1 = (unsigned long)(rg1 - rg0) * (unsigned long)s3 * 384ul;
    u32x4 la0, la1, ln0, ln1, rx0, rx1;
    q3_u32x2 ha0, ha1, hn0, hn1;
    u32 rs1 = 0u;
    float rsx = 0.0f, rsa = 0.0f;
#define SP128_Q3_FW(kh_idx_, d0_, h0_, d1_, h1_) \
    do { \
      const G u32 *w0_ = wp3_0 + (unsigned long)(kh_idx_) * 192ul; \
      const G u32 *w1_ = w0_ + wp3_d1; \
      (d0_) = ((const G u32x4 *)(w0_))[l]; (h0_) = ((const G q3_u32x2 *)(w0_ + 128u))[l]; \
      (d1_) = ((const G u32x4 *)(w1_))[l]; (h1_) = ((const G q3_u32x2 *)(w1_ + 128u))[l]; \
    } while (0)
#define SP128_Q3_FX(st_, do_sc_) \
    do { \
      const u32 xo_ = (st_) * 64u; \
      rx0 = *(const G u32x4 *)(xq + (unsigned long)(xp0_off + xo_)); \
      rx1 = *(const G u32x4 *)(xq + (unsigned long)(xp1_off + xo_)); \
      if ((do_sc_) && t0 < 128u) { \
        const u32 sb_ = (st_) >> 2; \
        rs1 = qs4[(unsigned long)sp_off + (unsigned long)sb_ * 16ul]; \
        rsx = ((const G float *)(xq + (unsigned long)ts_off + 32u * nb))[sb_]; \
        rsa = ((const G float *)(xq + (unsigned long)ts_off + 36u * nb))[sb_]; \
      } \
    } while (0)
#define SP128_Q3_SX(bf_, st_, do_sc_) \
    do { \
      *(LDSP u32x4 *)(g128k_x[bf_] + tk * K64_LS + seg * 16u) = rx0; \
      *(LDSP u32x4 *)(g128k_x[bf_] + (tk + 64u) * K64_LS + seg * 16u) = rx1; \
      if ((do_sc_) && t0 < 128u) { \
        const u32 sbf_ = ((st_) >> 2) & 1u; \
        g128k_sw[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
        g128k_mn[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
        g128k_sx[sbf_][t0] = rsx; g128k_sa[sbf_][t0] = rsa; \
      } \
    } while (0)
#define SP128_Q3_KL(lx_, o_off_, kl_) \
    do { \
      { v2i a00_, a01_; \
        q3_decode_kl(la0, ha0, (kl_), &a00_, &a01_); \
        { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0) * K64_LS + (o_off_)); \
          ic0 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic0, 0); \
          ic0 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic0, 0); } \
        { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 16u) * K64_LS + (o_off_)); \
          ic1 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic1, 0); \
          ic1 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic1, 0); } \
        { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 32u) * K64_LS + (o_off_)); \
          ic2 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic2, 0); \
          ic2 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic2, 0); } \
        { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 48u) * K64_LS + (o_off_)); \
          ic3 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic3, 0); \
          ic3 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic3, 0); } } \
      { v2i a10_, a11_; \
        q3_decode_kl(la1, ha1, (kl_), &a10_, &a11_); \
        { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0) * K64_LS + (o_off_)); \
          ic4 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic4, 0); \
          ic4 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic4, 0); } \
        { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 16u) * K64_LS + (o_off_)); \
          ic5 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic5, 0); \
          ic5 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic5, 0); } \
        { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 32u) * K64_LS + (o_off_)); \
          ic6 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic6, 0); \
          ic6 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic6, 0); } \
        { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 48u) * K64_LS + (o_off_)); \
          ic7 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic7, 0); \
          ic7 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic7, 0); } } \
    } while (0)
    SP128_Q3_FX(0u, 1);
    SP128_Q3_FW(0u, la0, ha0, la1, ha1);
    SP128_Q3_SX(0u, 0u, 1);
    lbarrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 kh_i = 0u; kh_i < nkh3; kh_i++) {
      const u32 st0 = kh_i << 1, st1 = st0 + 1u;
      SP128_Q3_FX(st1, 0);
      SP128_Q3_SX(bf ^ 1u, st1, 0);
      { const LDSP u8 *lx_ = g128k_x[bf]; SP128_Q3_KL(lx_, 16u * h, 0u); SP128_Q3_KL(lx_, 32u + 16u * h, 1u); }
      lbarrier();
      bf ^= 1u;
      const int has_nxt = (kh_i + 1u < nkh3);
      const int nxt_sb = ((kh_i & 1u) == 1u);
      if (has_nxt) {
        SP128_Q3_FX(st1 + 1u, nxt_sb);
        SP128_Q3_SX(bf ^ 1u, st1 + 1u, nxt_sb);
      }
      { const LDSP u8 *lx_ = g128k_x[bf];
        SP128_Q3_KL(lx_, 16u * h, 2u);
        if (has_nxt) SP128_Q3_FW(kh_i + 1u, ln0, hn0, ln1, hn1);
        SP128_Q3_KL(lx_, 32u + 16u * h, 3u); }
      if (nxt_sb) { const u32 sbf_ = (kh_i >> 1) & 1u; SP128_FLUSH(sbf_); }
      if (has_nxt) {
        lbarrier();
        bf ^= 1u;
        la0 = ln0; ha0 = hn0; la1 = ln1; ha1 = hn1;
      }
    }
    lbarrier();
#undef SP128_Q3_FW
#undef SP128_Q3_FX
#undef SP128_Q3_SX
#undef SP128_Q3_KL
  }

  /* Phase 2: Q4KW_G256 superblocks [s3 .. nsb) — FULL 2x4 tile reuse + overlapped FX-before-FW-before-WMMA prefetch! */
  if (s4 > 0u) {
    v8i ic0 = (v8i)(0x4B400000), ic1 = (v8i)(0x4B400000), ic2 = (v8i)(0x4B400000), ic3 = (v8i)(0x4B400000);
    v8i ic4 = (v8i)(0x4B400000), ic5 = (v8i)(0x4B400000), ic6 = (v8i)(0x4B400000), ic7 = (v8i)(0x4B400000);
    const u32 nstep4 = __builtin_amdgcn_readfirstlane(s4 << 2);
    const G u32x4 *wp4_0 = pw4 + ((unsigned long)rg0 * s4) * 128ul + l;
    const unsigned long wp4_d1 = (unsigned long)(rg1 - rg0) * (unsigned long)s4 * 128ul;
    u32x4 wa0, wa1, wn0, wn1, rx0;
    u32 rs1 = 0u;
    float rsx = 0.0f, rsa = 0.0f;
#define SP128_Q4_LOAD_STORE_X(bf_, st_) \
    do { \
      const u32 sb_loc_ = (st_) >> 2, ks_ = (st_) & 3u, sb_g_ = s3 + sb_loc_; \
      const u32 xo_ = ((s3 << 2) + (st_)) * 64u; \
      rx0 = *(const G u32x4 *)(xq + (unsigned long)(xp0_off + xo_)); \
      *(LDSP u32x4 *)(g128k_x[bf_] + tk * K64_LS + seg * 16u) = rx0; \
      rx0 = *(const G u32x4 *)(xq + (unsigned long)(xp1_off + xo_)); \
      *(LDSP u32x4 *)(g128k_x[bf_] + (tk + 64u) * K64_LS + seg * 16u) = rx0; \
      if (ks_ == 0u && t0 < 128u) { \
        rs1 = qs4[(unsigned long)sp_off + (unsigned long)sb_g_ * 16ul]; \
        rsx = ((const G float *)(xq + (unsigned long)ts_off + 32u * nb))[sb_g_]; \
        rsa = ((const G float *)(xq + (unsigned long)ts_off + 36u * nb))[sb_g_]; \
        const u32 sbf_ = sb_loc_ & 1u; \
        g128k_sw[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 & 0xFFFFu)); \
        g128k_mn[sbf_][t0] = (float)__builtin_bit_cast(f16, (u16)(rs1 >> 16)); \
        g128k_sx[sbf_][t0] = rsx; g128k_sa[sbf_][t0] = rsa; \
      } \
    } while (0)
#define SP128_Q4_FW0(st_, d0_) \
    do { \
      const u32 sb_loc_ = (st_) >> 2, ks_ = (st_) & 3u; \
      const unsigned long woff_ = (unsigned long)sb_loc_ * 128ul + (unsigned long)ks_ * 32ul; \
      (d0_) = wp4_0[woff_]; \
    } while (0)
#define SP128_Q4_FW1(st_, d1_) \
    do { \
      const u32 sb_loc_ = (st_) >> 2, ks_ = (st_) & 3u; \
      const unsigned long woff_ = (unsigned long)sb_loc_ * 128ul + (unsigned long)ks_ * 32ul; \
      (d1_) = wp4_0[wp4_d1 + woff_]; \
    } while (0)
#define SP128_Q4_WMMA_RG0(lx_, o_off_, wx0_, wy0_) \
    do { \
      const v2i a00_ = {(int)((wx0_) & 0x0F0F0F0Fu), (int)((wy0_) & 0x0F0F0F0Fu)}; \
      const v2i a01_ = {(int)(((wx0_) >> 4) & 0x0F0F0F0Fu), (int)(((wy0_) >> 4) & 0x0F0F0F0Fu)}; \
      { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0) * K64_LS + (o_off_)); \
        ic0 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic0, 0); \
        ic0 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic0, 0); } \
      { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 16u) * K64_LS + (o_off_)); \
        ic1 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic1, 0); \
        ic1 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic1, 0); } \
      { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 32u) * K64_LS + (o_off_)); \
        ic2 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic2, 0); \
        ic2 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic2, 0); } \
      { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 48u) * K64_LS + (o_off_)); \
        ic3 = IE_WMMA_IU8(1, a00_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic3, 0); \
        ic3 = IE_WMMA_IU8(1, a01_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic3, 0); } \
    } while (0)
#define SP128_Q4_WMMA_RG1(lx_, o_off_, wx1_, wy1_) \
    do { \
      const v2i a10_ = {(int)((wx1_) & 0x0F0F0F0Fu), (int)((wy1_) & 0x0F0F0F0Fu)}; \
      const v2i a11_ = {(int)(((wx1_) >> 4) & 0x0F0F0F0Fu), (int)(((wy1_) >> 4) & 0x0F0F0F0Fu)}; \
      { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0) * K64_LS + (o_off_)); \
        ic4 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic4, 0); \
        ic4 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic4, 0); } \
      { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 16u) * K64_LS + (o_off_)); \
        ic5 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic5, 0); \
        ic5 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic5, 0); } \
      { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 32u) * K64_LS + (o_off_)); \
        ic6 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic6, 0); \
        ic6 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic6, 0); } \
      { const u32x4 b_ = *(const LDSP u32x4 *)((lx_) + (tx0 + 48u) * K64_LS + (o_off_)); \
        ic7 = IE_WMMA_IU8(1, a10_, 1, ((v2i){(int)b_.x, (int)b_.y}), ic7, 0); \
        ic7 = IE_WMMA_IU8(1, a11_, 1, ((v2i){(int)b_.z, (int)b_.w}), ic7, 0); } \
    } while (0)
    SP128_Q4_LOAD_STORE_X(0u, 0u);
    SP128_Q4_FW0(0u, wa0);
    SP128_Q4_FW1(0u, wa1);
    lbarrier();
    u32 bf = 0u;
#pragma unroll 1
    for (u32 st = 0u; st + 1u < nstep4; st++) {
      SP128_Q4_LOAD_STORE_X(bf ^ 1u, st + 1u);
      {
        const LDSP u8 *lx_ = g128k_x[bf];
        SP128_Q4_WMMA_RG0(lx_, 16u * h,       wa0.x, wa0.y);
        SP128_Q4_WMMA_RG0(lx_, 32u + 16u * h, wa0.z, wa0.w);
        SP128_Q4_FW0(st + 1u, wn0);
        SP128_Q4_WMMA_RG1(lx_, 16u * h,       wa1.x, wa1.y);
        SP128_Q4_WMMA_RG1(lx_, 32u + 16u * h, wa1.z, wa1.w);
        SP128_Q4_FW1(st + 1u, wn1);
      }
      if ((st & 3u) == 3u) { const u32 sbf_ = (st >> 2) & 1u; SP128_FLUSH(sbf_); }
      lbarrier();
      bf ^= 1u;
      wa0 = wn0; wa1 = wn1;
    }
    {
      const LDSP u8 *lx_ = g128k_x[bf];
      SP128_Q4_WMMA_RG0(lx_, 16u * h,       wa0.x, wa0.y);
      SP128_Q4_WMMA_RG0(lx_, 32u + 16u * h, wa0.z, wa0.w);
      SP128_Q4_WMMA_RG1(lx_, 16u * h,       wa1.x, wa1.y);
      SP128_Q4_WMMA_RG1(lx_, 32u + 16u * h, wa1.z, wa1.w);
      const u32 sbf_ = ((nstep4 - 1u) >> 2) & 1u;
      SP128_FLUSH(sbf_);
    }
    lbarrier();
#undef SP128_Q4_LOAD_STORE_X
#undef SP128_Q4_FW0
#undef SP128_Q4_FW1
#undef SP128_Q4_WMMA_RG0
#undef SP128_Q4_WMMA_RG1
  }
#undef SP128_FLUSH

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
    const int fast_f4 = (rbase + 128u <= rows) && ((ys & 3u) == 0u) && (!res || ((rs & 3u) == 0u));
#define SPSB128_COAL_PASS(p_, a_r0_, a_r1_) \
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
    SPSB128_COAL_PASS(0u, acc0, acc4);
    SPSB128_COAL_PASS(1u, acc1, acc5);
    SPSB128_COAL_PASS(2u, acc2, acc6);
    SPSB128_COAL_PASS(3u, acc3, acc7);
#undef SPSB128_COAL_PASS
  }
}
