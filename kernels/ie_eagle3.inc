/* Wave 45B: 2-Layer Hybrid-Context Autoregressive EAGLE-3 Kernels (RDNA4 gfx1201).
 * 1. ie_eagle3_fuse_q8     : Fused embed(tok) + parent-gather g_prev + dual RMSNorm + Q8_0 [W, 2*dim]
 * 2. ie_eagle3_qkn_rope_kv : Fused QK-Norm + NeoX RoPE(P+d) + FP16 draft KV store [W, kvd]
 * 3. ie_eagle3_attn_f16    : Hybrid L2-resident context KV ring + ancestor-chain draft KV attention + Q8_0
 */

static LDS float e3_fuse_buf[6656u] __attribute__((aligned(16)));

/* Grid (1, W), Block 256. dim <= 6656 (multiple of 32).
 * Outputs Q8_0 [W, 2*dim] (first dim cols = rms_norm(emb(tok), e_norm); second dim cols = rms_norm(g_in[par], g_norm)). */
KERNEL ie_eagle3_fuse_q8(const G u32 *tok_qw, const G f16 *tok_qs, const G u32 *toks,
                         const G float *g_in, u32 g_stride, const G u32 *par_idx,
                         const G float *e_norm, const G float *g_norm,
                         G u8 *oq, u32 oqs, u32 dim, float eps, float emb_sc) {
  const u32 b = tokid(), nb = dim >> 5, nb2 = nb << 1;
  const u32 w = tid() >> 5, l = lane();
  const u32 tok = toks[b];
  const u32 pb = par_idx ? par_idx[b] : 0u;
  G u8 *oq_b = oq + (unsigned long)b * oqs;

  /* 1. Embedding lookup + RMSNorm -> Q8_0 blocks [0 .. nb-1] */
  float ss_e = 0.0f;
  for (u32 e = tid(); e < dim; e += NT) {
    const u32 blk = e >> 5, j = e & 31u;
    const u32 ww = tok_qw[ie_q8_dst_word(tok, blk, j >> 2, nb)];
    const float v = (float)tok_qs[ie_q8_dst_scale(tok, blk, nb)] * (float)(i8)ie_byte(ww, j & 3u) * emb_sc;
    e3_fuse_buf[e] = v;
    ss_e += v * v;
  }
  ss_e = wg_sum(ss_e);
  const float se = 1.0f / __builtin_sqrtf(ss_e / (float)dim + eps);
  lbarrier();
  for (u32 blk = w; blk < nb; blk += 8u) {
    const u32 ii = blk * 32u + l;
    const float v = e3_fuse_buf[ii] * se * e_norm[ii];
    quant_wave(v, blk, oq_b, nb2);
  }
  lbarrier();

  /* 2. Parent hidden-state gather + RMSNorm -> Q8_0 blocks [nb .. 2*nb-1] */
  const G float *gp = g_in + (unsigned long)pb * g_stride;
  float ss_g = 0.0f;
  for (u32 e = tid(); e < dim; e += NT) {
    const float v = gp[e];
    e3_fuse_buf[e] = v;
    ss_g += v * v;
  }
  ss_g = wg_sum(ss_g);
  const float sg = 1.0f / __builtin_sqrtf(ss_g / (float)dim + eps);
  lbarrier();
  for (u32 blk = w; blk < nb; blk += 8u) {
    const u32 ii = blk * 32u + l;
    const float v = e3_fuse_buf[ii] * sg * g_norm[ii];
    quant_wave(v, nb + blk, oq_b, nb2);
  }
}

/* Wave 45B Warm-Start (residual_gproj=1): Grid (1, W), Block 256.
 * Writes emb_out[b] = embed(toks[b]) (FP32) AND oq[b] = Q8_0(rms_norm(g_in[par[b]], g_norm)) in 1 launch! */
KERNEL ie_eagle3_g_fuse_q8(const G u32 *tok_qw, const G f16 *tok_qs, const G u32 *toks,
                           const G float *g_in, u32 g_stride, const G u32 *par_idx,
                           const G float *g_norm, G float *emb_out, u32 emb_s,
                           G u8 *oq, u32 oqs, u32 dim, float eps, float emb_sc) {
  const u32 b = tokid(), nb = dim >> 5, w = tid() >> 5, l = lane();
  const u32 tok = toks[b];
  const u32 pb = par_idx ? par_idx[b] : 0u;
  G float *eo = emb_out + (unsigned long)b * emb_s;
  for (u32 e = tid(); e < dim; e += NT) {
    const u32 blk = e >> 5, j = e & 31u;
    const u32 ww = tok_qw[ie_q8_dst_word(tok, blk, j >> 2, nb)];
    eo[e] = (float)tok_qs[ie_q8_dst_scale(tok, blk, nb)] * (float)(i8)ie_byte(ww, j & 3u) * emb_sc;
  }
  const G float *gp = g_in + (unsigned long)pb * g_stride;
  float ss_g = 0.0f;
  for (u32 e = tid(); e < dim; e += NT) {
    const float v = gp[e];
    e3_fuse_buf[e] = v;
    ss_g += v * v;
  }
  ss_g = wg_sum(ss_g);
  const float sg = 1.0f / __builtin_sqrtf(ss_g / (float)dim + eps);
  lbarrier();
  G u8 *oq_b = oq + (unsigned long)b * oqs;
  for (u32 blk = w; blk < nb; blk += 8u) {
    const u32 ii = blk * 32u + l;
    quant_wave(e3_fuse_buf[ii] * sg * g_norm[ii], blk, oq_b, nb);
  }
}

/* Grid ((nh + 2*nkv + 7)/8, W), Block 256 — 1 wave per head (8 heads/WG), ALL W beams at exact same pos = P + d! */
KERNEL ie_eagle3_qkn_rope_kv(G float *qkv, u32 xs, const G float *qw, const G float *kw,
                             G f16 *dr_k_step, G f16 *dr_v_step,
                             float log2_step, u32 nh, u32 nkv, u32 pos, float eps) {
  const u32 b = tokid(), w = tid() >> 5, l = lane();
  const u32 h = wgid() * 8u + w;
  if (h >= nh + 2u * nkv) return;
  const u32 kvd = nkv * 128u;
  G float *xt = qkv + (unsigned long)b * xs;
  if (h >= nh + nkv) {
    const u32 kh = h - nh - nkv;
    const G float *src = xt + (unsigned long)(nh * 128u + kvd + kh * 128u);
    const tp1_f2 v0 = *(const G tp1_f2 *)(src + 2u * l);
    const tp1_f2 v1 = *(const G tp1_f2 *)(src + 64u + 2u * l);
    G f16 *dst = dr_v_step + (unsigned long)b * kvd + (unsigned long)kh * 128u;
    *(G dfwf_h2 *)(dst + 2u * l) = (dfwf_h2){(f16)v0.x, (f16)v0.y};
    *(G dfwf_h2 *)(dst + 64u + 2u * l) = (dfwf_h2){(f16)v1.x, (f16)v1.y};
    return;
  }
  G float *v = xt + (unsigned long)h * 128u;
  const tp1_f2 xv0 = *(const G tp1_f2 *)(v + 2u * l);
  const tp1_f2 xv1 = *(const G tp1_f2 *)(v + 64u + 2u * l);
  const float x00 = xv0.x, x01 = xv0.y, x10 = xv1.x, x11 = xv1.y;
  float ss = x00 * x00 + x01 * x01 + x10 * x10 + x11 * x11;
  ss = tp3_wave_sum_all(ss);
  const float r = tp1_rsqf_nr(ss * (1.0f / 128.0f) + eps);
  const G float *wt = (h < nh) ? qw : kw;
  const tp1_f2 wv0 = *(const G tp1_f2 *)(wt + 2u * l);
  const tp1_f2 wv1 = *(const G tp1_f2 *)(wt + 64u + 2u * l);
  const float y00 = (x00 * r) * wv0.x, y01 = (x01 * r) * wv0.y;
  const float y10 = (x10 * r) * wv1.x, y11 = (x11 * r) * wv1.y;
  const float pf = (float)pos;
  const float inv0 = tp3_exp2f_hw((float)(2u * l) * log2_step);
  const float inv1 = tp3_exp2f_hw((float)(2u * l + 1u) * log2_step);
  const float th0 = pf * inv0;
  const float k0 = __builtin_rintf(th0 * 0.15915494309189535f);
  const float rev0 = (__builtin_fmaf(k0, -6.283203125f, th0) + k0 * 1.781782041366e-5f) * 0.15915494309189535f;
  const float th1 = pf * inv1;
  const float k1 = __builtin_rintf(th1 * 0.15915494309189535f);
  const float rev1 = (__builtin_fmaf(k1, -6.283203125f, th1) + k1 * 1.781782041366e-5f) * 0.15915494309189535f;
  float s0, c0, s1, c1;
  tp3_sincos_rev(rev0, &s0, &c0);
  tp3_sincos_rev(rev1, &s1, &c1);
  const tp1_f2 o0 = {y00 * c0 - y10 * s0, y01 * c1 - y11 * s1};
  const tp1_f2 o1 = {y10 * c0 + y00 * s0, y11 * c1 + y01 * s1};
  if (h < nh) {
    *(G tp1_f2 *)(v + 2u * l) = o0;
    *(G tp1_f2 *)(v + 64u + 2u * l) = o1;
  } else {
    G f16 *dst = dr_k_step + (unsigned long)b * kvd + (unsigned long)(h - nh) * 128u;
    *(G dfwf_h2 *)(dst + 2u * l) = (dfwf_h2){(f16)o0.x, (f16)o0.y};
    *(G dfwf_h2 *)(dst + 64u + 2u * l) = (dfwf_h2){(f16)o1.x, (f16)o1.y};
  }
}

/* Grid (nh / 4, W), Block 256. Attends to context ring [ctx_lo .. ctx_end - 1] + draft ancestors [0 .. depth_d],
 * then merges 8 waves in dfg_o/dfg_m/dfg_l and writes fused Q8_0 directly to oq! */
KERNEL ie_eagle3_attn_f16(const G float *q, u32 qs, G float *out, u32 os, G u8 *oq, u32 qstr,
                          const G f16 *kc_ctx, const G f16 *vc_ctx,
                          const G f16 *dr_k, const G f16 *dr_v, const G u8 *anc_tab,
                          u32 ctx_end, u32 depth_d, u32 W_stride, u32 nh, u32 nkv, u32 win, u32 ring) {
  const u32 sub = nh / (nkv * 4u), kh = wgid() / sub, h0 = wgid() * 4u;
  const u32 b = tokid(), w = tid() >> 5, l = lane(), kvd = nkv * 128u;
  const u32 lo = (ctx_end > win) ? (ctx_end - win) : 0u;
  const u32 nk = ctx_end - lo;
  const float scale = 0.12751748809725365f; /* 1 / (sqrt(128) * ln(2)) */
  f32x4 qv[4], o[4];
  float m[4], s[4];
#pragma unroll
  for (u32 g = 0u; g < 4u; g++) {
    qv[g] = *(const G f32x4 *)(q + (unsigned long)b * qs + (h0 + g) * 128u + 4u * l) * scale;
    o[g] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
    m[g] = -__builtin_inff();
    s[g] = 0.0f;
  }

  /* 1. Past context KV ring [lo .. ctx_end - 1] (L2-resident for nkv=2, win=1024 -> 1 MB/layer!) */
  const G f16 *kb = kc_ctx + kh * 128u + 4u * l;
  const G f16 *vb = vc_ctx + kh * 128u + 4u * l;
  u32 idx0 = (lo + w) % ring;
  u32 idx1 = idx0 + 8u;
  if (idx1 >= ring) idx1 -= ring;
  const int fast_wrap = (ring >= 16u);
  for (u32 j = w; j < nk; j += 16u) {
    const int two = (j + 8u < nk);
    const u32 row0 = fast_wrap ? idx0 : (lo + j) % ring;
    const u32 row1 = two ? (fast_wrap ? idx1 : (lo + j + 8u) % ring) : row0;
    const unsigned long r0 = (unsigned long)row0 * kvd;
    const unsigned long r1 = (unsigned long)row1 * kvd;
    const dfwf_h4 hk0 = *(const G dfwf_h4 *)(kb + r0);
    const dfwf_h4 hv0 = *(const G dfwf_h4 *)(vb + r0);
    const dfwf_h4 hk1 = *(const G dfwf_h4 *)(kb + r1);
    const dfwf_h4 hv1 = *(const G dfwf_h4 *)(vb + r1);
    const f32x4 k0 = {(float)hk0[0], (float)hk0[1], (float)hk0[2], (float)hk0[3]};
    const f32x4 v0 = {(float)hv0[0], (float)hv0[1], (float)hv0[2], (float)hv0[3]};
    const f32x4 k1 = {(float)hk1[0], (float)hk1[1], (float)hk1[2], (float)hk1[3]};
    const f32x4 v1 = {(float)hv1[0], (float)hv1[1], (float)hv1[2], (float)hv1[3]};
    if (fast_wrap) {
      idx0 += 16u; if (idx0 >= ring) idx0 -= ring;
      idx1 += 16u; if (idx1 >= ring) idx1 -= ring;
    }
#pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
      const f32x4 a = qv[g] * k0, bb = qv[g] * k1;
      const float d0 = wave_sum_all(a.x + a.y + a.z + a.w);
      const float d1 = two ? wave_sum_all(bb.x + bb.y + bb.z + bb.w) : -__builtin_inff();
      const float mn = __builtin_fmaxf(m[g], __builtin_fmaxf(d0, d1));
      const float c = __builtin_exp2f(m[g] - mn);
      const float e0 = __builtin_exp2f(d0 - mn);
      const float e1 = two ? __builtin_exp2f(d1 - mn) : 0.0f;
      s[g] = s[g] * c + e0 + e1;
      o[g] = o[g] * c + v0 * e0 + v1 * e1;
      m[g] = mn;
    }
  }

  /* 2. Causal draft ancestor chain j = 0 .. depth_d (self at j == depth_d) */
  const G f16 *dkb = dr_k + kh * 128u + 4u * l;
  const G f16 *dvb = dr_v + kh * 128u + 4u * l;
  for (u32 j = w; j <= depth_d; j += 8u) {
    const u32 slot = (j < depth_d) ? (u32)anc_tab[b * 16u + j] : b;
    const unsigned long dr = (unsigned long)(j * W_stride + slot) * kvd;
    const dfwf_h4 hk = *(const G dfwf_h4 *)(dkb + dr);
    const dfwf_h4 hv = *(const G dfwf_h4 *)(dvb + dr);
    const f32x4 k0 = {(float)hk[0], (float)hk[1], (float)hk[2], (float)hk[3]};
    const f32x4 v0 = {(float)hv[0], (float)hv[1], (float)hv[2], (float)hv[3]};
#pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
      const f32x4 a = qv[g] * k0;
      const float d0 = wave_sum_all(a.x + a.y + a.z + a.w);
      const float mn = __builtin_fmaxf(m[g], d0);
      const float c = __builtin_exp2f(m[g] - mn);
      const float e0 = __builtin_exp2f(d0 - mn);
      s[g] = s[g] * c + e0;
      o[g] = o[g] * c + v0 * e0;
      m[g] = mn;
    }
  }

  /* 3. Cross-wave online softmax reduction + fused Q8_0 output */
#pragma unroll
  for (u32 g = 0u; g < 4u; g++) {
    dfg_o[w][g][4u * l]      = o[g].x;
    dfg_o[w][g][4u * l + 1u] = o[g].y;
    dfg_o[w][g][4u * l + 2u] = o[g].z;
    dfg_o[w][g][4u * l + 3u] = o[g].w;
    if (l == 0u) dfg_m[w][g] = m[g], dfg_l[w][g] = s[g];
  }
  lbarrier();
  const u32 nb_q = nh * 4u;
  G u8 *qt = oq ? (oq + (unsigned long)b * qstr) : (G u8 *)0;
  G float *ot = out ? (out + (unsigned long)b * os) : (G float *)0;
  for (u32 blk = w; blk < 16u; blk += 8u) {
    const u32 g = blk >> 2, i = (blk & 3u) * 32u + l;
    float M = -__builtin_inff();
    for (u32 v = 0u; v < 8u; v++) M = __builtin_fmaxf(M, dfg_m[v][g]);
    float L = 0.0f, O = 0.0f;
    for (u32 v = 0u; v < 8u; v++) {
      const float f = (dfg_m[v][g] == -__builtin_inff()) ? 0.0f : __builtin_exp2f(dfg_m[v][g] - M);
      L += dfg_l[v][g] * f;
      O += dfg_o[v][g][i] * f;
    }
    const float y = O / L;
    if (ot) ot[(h0 + g) * 128u + i] = y;
    if (qt) quant_wave(y, (h0 + g) * 4u + (blk & 3u), qt, nb_q);
  }
}
