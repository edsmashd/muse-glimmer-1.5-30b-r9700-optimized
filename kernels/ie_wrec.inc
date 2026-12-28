/* Wave 39: CausalContextBridgeV2 (W_rec v2) GPU Kernels for Lossless Native BLK=16 Pass-2 DFlash-2.
 * Included by kernels/ie_kernels.c. Exact match to train_wrec_w39_v2.py (eps = 1e-5f). */

static LDS float wrec_red[8];

/* 1. RMSNorm over T rows of length cols (eps=1e-5).
 * If cn_mean != NULL (T==1 cn_prev path): first normalizes v = (x - cn_mean) / cn_std and stores c_n_out[j] = v. */
KERNEL ie_wrec_rmsnorm(const G float *x, const G float *w, G float *y,
                       const G float *cn_mean, const G float *cn_std, G float *c_n_out,
                       u32 cols, u32 T, u32 x_st_f, u32 y_st_f) {
  const u32 t = wgid();
  if (t >= T) return;
  const u32 l = tid(), wid = l >> 5, ln = l & 31u;
  const G float *xr = x + (unsigned long)t * x_st_f;
  G float *yr = y + (unsigned long)t * y_st_f;

  float ss = 0.0f;
  if (cn_mean) {
    for (u32 j = l; j < cols; j += 256u) {
      const float v = (xr[j] - cn_mean[j]) / cn_std[j];
      if (c_n_out) c_n_out[j] = v;
      ss = __builtin_fmaf(v, v, ss);
    }
  } else {
    for (u32 j = l; j < cols; j += 256u) {
      const float v = xr[j];
      ss = __builtin_fmaf(v, v, ss);
    }
  }
  ss = wave_tree_f(ss);
  if (ln == 0u) wrec_red[wid] = ss;
  lbarrier();
  float tot = (l < 8u) ? wrec_red[l] : 0.0f;
  if (wid == 0u) {
    tot = wave_tree_f(tot);
    if (l == 0u) wrec_red[0] = __builtin_amdgcn_rsqf(tot / (float)cols + 1e-5f);
  }
  lbarrier();
  const float inv = wrec_red[0];
  if (cn_mean && c_n_out) {
    for (u32 j = l; j < cols; j += 256u) yr[j] = c_n_out[j] * inv * w[j];
  } else if (cn_mean) {
    for (u32 j = l; j < cols; j += 256u) yr[j] = ((xr[j] - cn_mean[j]) / cn_std[j]) * inv * w[j];
  } else {
    for (u32 j = l; j < cols; j += 256u) yr[j] = xr[j] * inv * w[j];
  }
}

/* 2. Wave 48C: RDNA4 16x16x16 FP16 WMMA GEMM for W_rec (64 output rows/WG, 4 row-groups x 2 K-splits, T <= 16).
 * 128-bit coalesced weight loads, double-buffered K=64 FP16 X tile in LDS (4.6 KB), exact FP32 accumulation! */
typedef f16 wrec_h8 __attribute__((ext_vector_type(8)));
static LDS f16 wrec_x16[2][16u * 72u] __attribute__((aligned(16))); /* 2 x 16 x 72 x 2 = 4608 B */

KERNEL ie_wrec_gemm_f16(const G f16 *W, const G float *X, G float *Y,
                        const G float *bias, const G float *pos_emb,
                        u32 rows, u32 cols, u32 T, u32 x_st_f, u32 y_st_f, u32 add_y) {
  const u32 tbase = tokid() * 16u;
  if (tbase >= T) return;
  const u32 tn = (T - tbase < 16u) ? (T - tbase) : 16u;
  X += (unsigned long)tbase * x_st_f;
  Y += (unsigned long)tbase * y_st_f;
  if (pos_emb) pos_emb += (unsigned long)tbase * rows;
  const u32 rbase = wgid() * 64u, t0 = tid(), w = t0 >> 5, l = lane();
  const u32 rg = w >> 1, kh = w & 1u, h = l >> 4, rl = l & 15u;
  const u32 r_w = rbase + 16u * rg + rl;
  const G f16 *wr = W + (unsigned long)(r_w < rows ? r_w : (rows - 1u)) * cols;
  f8 acc = (f8)(0.0f);

  const u32 tx = t0 >> 4, kx = (t0 & 15u) * 4u; /* 16 rows x 16 groups of 4 floats = 256 threads = 64 elems/row */
  const G f32x4 *xp = (const G f32x4 *)(X + (unsigned long)(tx < tn ? tx : (tn - 1u)) * x_st_f + kx);

#define WREC_LOAD_X(bf_, k0_) \
  do { \
    const f32x4 v = *(const G f32x4 *)((const G float *)xp + (k0_)); \
    LDSP f16 *dp = wrec_x16[bf_] + tx * 72u + kx; \
    dp[0] = (f16)v.x; dp[1] = (f16)v.y; dp[2] = (f16)v.z; dp[3] = (f16)v.w; \
  } while (0)

  WREC_LOAD_X(0u, 0u);
  lbarrier();
  u32 bf = 0u;
#pragma unroll 1
  for (u32 k0 = 0u; k0 < cols; k0 += 64u) {
    const int more = (k0 + 64u < cols);
    const wrec_h8 wa0 = *(const G wrec_h8 *)(wr + k0 + 32u * kh + 8u * h);
    const wrec_h8 wa1 = *(const G wrec_h8 *)(wr + k0 + 32u * kh + 16u + 8u * h);
    const LDSP f16 *lx = wrec_x16[bf] + rl * 72u + 32u * kh + 8u * h;
    const wrec_h8 xb0 = *(const LDSP wrec_h8 *)(lx);
    const wrec_h8 xb1 = *(const LDSP wrec_h8 *)(lx + 16u);
    acc = IE_WMMA_F16(wa0, xb0, acc);
    acc = IE_WMMA_F16(wa1, xb1, acc);
    if (more) WREC_LOAD_X(bf ^ 1u, k0 + 64u);
    lbarrier();
    bf ^= 1u;
  }
  LDSP f8 *red = (LDSP f8 *)wrec_x16[0]; /* 4 * 32 * 32 = 4096 B <= 4608 B */
  if (kh == 1u) red[rg * 32u + l] = acc;
  lbarrier();
  if (kh == 0u && rl < tn) {
    acc += red[rg * 32u + l];
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 r = rbase + 16u * rg + 8u * h + v;
      if (r < rows) {
        float val = acc[v];
        if (bias) val += bias[r];
        if (pos_emb) val += pos_emb[(unsigned long)rl * rows + r];
        if (add_y) Y[(unsigned long)rl * y_st_f + r] += val;
        else Y[(unsigned long)rl * y_st_f + r] = val;
      }
    }
  }
#undef WREC_LOAD_X
}

/* 3. Wave 48E: Parallel 8-Wave Causal Self-Attention for S <= 48, n_head = 8, hd = 128 (1 WG per head, 256 threads).
 * Zero barriers inside the causal loop! Each of 8 waves owns query tokens t = wid, wid+8, ... in parallel;
 * each lane holds 4 dims of Q/O in registers (32 * 4 = 128). Supports both W_rec v2 (S<=16) and v4 (hist<=32, S<=48). */
static LDS f16 wrec_kh[48 * 128];   /* 12,288 B */
static LDS f16 wrec_vh[48 * 128];   /* 12,288 B */
static LDS float wrec_wsc[8 * 48];  /*  1,536 B -> 26,112 B total LDS */

KERNEL ie_wrec_causal_attn(const G float *qkv, G float *out, u32 S, u32 rank, u32 n_head) {
  const u32 h = wgid();
  if (h >= n_head || S == 0u || S > 48u) return;
  const u32 l = tid(), wid = l >> 5, ln = l & 31u;
  const u32 hd = rank / n_head; /* 128 */
  const u32 qkv_st = 3u * rank;

  for (u32 i = l; i < S * hd; i += 256u) {
    const u32 t = i / hd, d = i % hd;
    const G float *row = qkv + (unsigned long)t * qkv_st;
    wrec_kh[i] = (f16)row[rank + h * hd + d];
    wrec_vh[i] = (f16)row[2u * rank + h * hd + d];
  }
  lbarrier();

  const float scale = __builtin_amdgcn_rsqf((float)hd);
  LDSP float *sc = wrec_wsc + wid * 48u;
  for (u32 t = wid; t < S; t += 8u) {
    const G float *qr = qkv + (unsigned long)t * qkv_st + h * hd;
    const float q0 = qr[ln +  0u], q1 = qr[ln + 32u], q2 = qr[ln + 64u], q3 = qr[ln + 96u];
    float mx = -__builtin_inff();
    for (u32 s = 0u; s <= t; s++) {
      const LDSP f16 *kr = wrec_kh + s * hd;
      float p = q0 * (float)kr[ln +  0u] + q1 * (float)kr[ln + 32u]
              + q2 * (float)kr[ln + 64u] + q3 * (float)kr[ln + 96u];
      p = wave_tree_f(p) * scale;
      if (ln == 0u) sc[s] = p;
      if (p > mx) mx = p;
    }
    __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
    float z = 0.0f;
    for (u32 s = ln; s <= t; s += 32u) {
      const float e = __builtin_expf(sc[s] - mx);
      sc[s] = e;
      z += e;
    }
    __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
    z = wave_tree_f(z);
    const float iz = 1.0f / z;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (u32 s = 0u; s <= t; s++) {
      const float w_s = sc[s] * iz;
      const LDSP f16 *vr = wrec_vh + s * hd;
      o0 = __builtin_fmaf(w_s, (float)vr[ln +  0u], o0);
      o1 = __builtin_fmaf(w_s, (float)vr[ln + 32u], o1);
      o2 = __builtin_fmaf(w_s, (float)vr[ln + 64u], o2);
      o3 = __builtin_fmaf(w_s, (float)vr[ln + 96u], o3);
    }
    G float *orow = out + (unsigned long)t * rank + h * hd;
    orow[ln +  0u] = o0;
    orow[ln + 32u] = o1;
    orow[ln + 64u] = o2;
    orow[ln + 96u] = o3;
  }
}

/* 4. SwiGLU activation: gu[S, 2*ffn] -> act[S, ffn] (silu(g) * u). */
KERNEL ie_wrec_swiglu(const G float *gu, G float *act, u32 ffn, u32 S) {
  const u32 idx = wgid() * 256u + tid();
  if (idx >= S * ffn) return;
  const u32 t = idx / ffn, j = idx % ffn;
  const float g = gu[(unsigned long)t * (2u * ffn) + j];
  const float u = gu[(unsigned long)t * (2u * ffn) + ffn + j];
  act[idx] = (g / (1.0f + __builtin_expf(-g))) * u;
}

/* 5. Exact affine reconstruction: cn_hat[t, j] = cn_mean[j] + cn_std[j] * (c_n[j]*alpha_prev[j] + delta_n[t,j]*out_scale[j]). */
KERNEL ie_wrec_affine_out(const G float *delta_n, const G float *c_n,
                          const G float *cn_mean, const G float *cn_std,
                          const G float *alpha_prev, const G float *out_scale,
                          G float *cn_out, u32 dim, u32 k1, u32 out_st_f) {
  const u32 idx = wgid() * 256u + tid();
  if (idx >= k1 * dim) return;
  const u32 t = idx / dim, j = idx % dim;
  const float dn = delta_n[(unsigned long)t * dim + j];
  const float cn_n = __builtin_fmaf(dn, out_scale[j], c_n[j] * alpha_prev[j]);
  cn_out[(unsigned long)t * out_st_f + j] = __builtin_fmaf(cn_std[j], cn_n, cn_mean[j]);
}
