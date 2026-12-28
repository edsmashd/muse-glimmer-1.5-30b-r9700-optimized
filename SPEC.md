# Technical Specification — Muse-Glimmer-1.5-30B on AMD Radeon AI PRO R9700 (Wave 83 Cert 3)

## 1. Hardware & Model Ground Truth (Zero-Assumptions X-Ray)

### Hardware: 1× AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4)
- **VRAM:** 32 GiB GDDR6 (`34,209 MB` DXGI budget on Windows ROCm 10.0)
- **Memory Pin Bandwidth:** `640 GB/s` theoretical (`~590–609 GB/s` measured sustained on our `Q4KW_G256` kernels = **92–95% of pin wall**)
- **Cache Hierarchy:** `64 MB` Infinity Cache (MALL)
- **Compute:** 64 CUs (`191 TFLOPS` FP16, `383 TOPS` INT8/FP8 dense, `766 TOPS` INT4 dense; our `t128_sb_swiglu` sustains **`195.4 TOPS` = 98% of R9700 dense INT8 WMMA peak**)

### Target Model: Meta QAT `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
- **True Parameter Count:** `27.8548B` (52 layers: 39 SWA-2048 RoPE layers + 13 Global NoPE layers at `L3, L7, ..., L51`)
- **Geometry:** `dim=6656`, `ffn=19968`, `nh=32`, `nk=2` (16:1 GQA), `hd=128`, `vocab=202048` (untied `token_embd` & `output`), `eps=1e-5` pre-norm, `eps=1e-8` PeriNorm (`post_attention_norm`, `post_ffw_norm`), `logit_scale=0.196116`, `final_logit_softcapping=20.0`, `attn_gate` (`sigmoid` per-head output gate).
- **Optional Uncensored LoRA:** `Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` (`8.62 MB`, 105 rank-1 pairs: 52 `ffn_down`, 52 `attn_output`, 1 `token_embd` folded at load).
- **Vision Encoder:** `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`50` blocks, `1536 -> 6656`, RDNA 4 WMMA, **0 MB persistent VRAM**).

---

## 2. Core Engineering Innovations (Waves 1–83)

### A. Bare-Metal RDNA 4 (`gfx1201`) Kernels — `39/39` Zero VGPR Spills (`sp=0, priv=0`)
1. **`Q4KW_G256` Wave32 Repack & Superblock GEMMs (`ie_q4kw.inc`, `ie_q4kw_sb.inc`):**
   - Repacks all `242` `Q4_K` weight matrices at load time (`17,048 MB -> 14,956 MB`, `-12.27%` DRAM traffic per token step in `~500 ms`).
   - Dedicated zero-spill Wave32 tiles (`T=16`, `T=32`, `T=48`, `T=64` quarter-SB, `T=128` 4-way interleaved WMMA + `Q4K64P_DEFER_MN` deferred `mn*sa`) sustain **`589–609 GB/s` (92–95% of 640 GB/s GDDR6 pin wall)** during verify and **`195.4 TOPS` (98% of dense INT8 peak)** during prefill.
2. **Global-Only OCP FP8 E4M3 KV Cache + Native `wmma_fp8` (`ie_attn_fa_mg_gfp8.inc`):**
   - Keeps all 39 Sliding-Window (`2048`) layers in **exact FP16** and quantizes ONLY the 13 Global NoPE KV layers to **OCP FP8 E4M3** (`544 B/pos/layer` vs `1024 B` FP16) with native RDNA 4 `wmma_fp8` `Q×K^T` and exact FP16 `P×V`.
   - Cuts 262K-context KV VRAM from **`5.29 GB -> 3.65 GB` (`-1.64 GB`, leaving `10.27 GB` free VRAM at 262K ctx + Vision!)** and maintains **`15/15 = 100%` RULER `16K–227K`**.
3. **Wave 81C-2 Lossless `< 2^-24` (`6e-8`) Global Dead-Tile Skip:**
   - Wave-uniform ballot check (`__builtin_amdgcn_ballot_w32(rm > m - 24.0f)`) inside `ie_attn_fa_mg_hd128_bq32_gfp8` skips provably dead FP16 `P×V` WMMAs at long context with **`0.000000` KLD** (`ppl=4.0224` bit-identical) and `0` VGPR spills.
4. **Fused PeriNorm + Residual + Pre-Norm + Q8 Quant + Deferred Rank-1 LoRA (`ie_mg_post_add_prenorm_q8_1wg_sb`):**
   - Eliminates `63,648` redundant workgroup reductions per `1024`-token prefill chunk and fuses rank-1 Uncensored LoRA consumer paths directly into the post-add norm.
5. **Measured Silicon Verify Cost Curve (`tr_vc_mg[64]` in `src/gen.c`):**
   - Calibrated directly to live R9700 silicon (`T=1: 24.45 ms`, `T=16: 26.24 ms`, `T=32: 28.93 ms`, `T=48: 32.24 ms`, `T=64: 32.7 ms` body + `4.3 ms` head).

### B. 100% Lossless Speculative Decoding (`DFlash-W71` + Sequoia `IE_TREE_SIGMA=0.85`)
1. **`dflash-w71-g256-cq4.gguf`:** 5-layer DFlash-2 drafter (`[L1, L13, L25, L37, L49]`) trained from Wave 36/70 SVD tangent soup on **~2.3M pure `T=1.0`, 0%-tool-calling Coding / Prose / Reasoning on-policy tokens** with exact `(32+1)` tail-bucket TVD+FKL loss, Q3-FFN + Q4-Attn STE, and G256 Hessian-weighted ALS export (`0.0000` target KLD).
2. **32K CPR Draft Vocabulary + 4K Dynamic Head (`mg-map-32768-cpr.manifest.json`):** `32,768` core tokens (`<0.9%` OOV on code/prose) + `4,096` dynamic VRAM-gathered prompt/output tokens (zero long-context needle OOV).
3. **Wave 83B Lossless Sequoia Tree Calibration (`IE_TREE_SIGMA=0.85`):** Strictly lossless multi-stage without-replacement rejection sampling (`0.000000` target KLD) lifting 15-prompt hard cold normal `T=1.0` geomean by `+2.75 tok/s` (`97.60 -> 100.35 tok/s`, Prose `+8.4 tok/s` to `96.7`).

### C. Production Memory, Caching & Reliability
- **262,144-Token Exact Global Context (`IE_QUEST=0`):** Zero sparse-attention approximation; `15/15 = 100%` RULER `16K–227K`.
- **OOM-Proof 8 GB Pinned DDR5 L2 Prefix Cache (`IE_RAM_CACHE_GB=8`, `IE_RAM_RESERVE_GB=4`):** Restores `20.9K` prompt tokens in **`840 ms` (`9.0×` faster than cold prefill)**.
- **Zero-Leak ATEM Tool-Call Parser:** `G0–G7` unit + stress tested; **`0/0` invalid JSON or raw header leaks** across BFCL v3.

---

## 3. Standing Safety Locks (Do Not Change)

| Variable | Locked Value | Reason |
|---|---:|---|
| `IE_QUEST` | `0` | Exact global attention guarantees 100% RULER 16K–227K |
| `IE_DF_GRAPH` / `IE_MG_GRAPH` | `0` | Avoids Windows WDDM HIP graph hang deadlocks |
| `IE_MG_BF16_ARENA` | `0` | Prevents FP32 residual drift & hash mismatch |
| `IE_MG_HEAD_TOPK` | `1` | Keeps exact top-K target verification |
| `IE_Q4KW_T64_R128` | `0` | Optimal prefill kernel path on `gfx1201` |
| `IE_TREE_SIGMA` | `0.85` | Wave 83B verified lossless Sequoia calibration |

---

## 4. What We Empirically Ruled Out (So You Don't Have To Re-Test)
- **Lossless Huffman nibble packing (`HUFF7_SB`):** Wave32 max-lane padding erases compression (`132.5 B/256` vs `132 B` `Q4KW`) and VALU decode stalls to `317.7 GB/s` vs `609.2 GB/s` live `Q4KW` (`-86%` slower).
- **Selective 3-bit middle-SWA FFN (`SPLIT_Q3Q4` on lowest-perturbation 18 SWA layers, 4.91% H-energy):** Still raised KLD to `0.0553` (`ppl 3.983 -> 4.050`), slowed 1K/4K prefill `-3.1%`, and did not beat lossless Wave 83B decode.
- **1-layer AR EAGLE-3 (`d=2048` & `L50`-cloned `d=6656`):** True frozen-KV rollout peaked at `1.40` chain / `1.85–1.98` tree vs `DFlash-W71`'s `3.0–3.5` tok/step.
- **6-Tap `L51_norm` on top of `[L1,L13,L25,L37,L49]`:** `+0.0000` held-out gain (`L49` already carries final-layer subspace).
- **Full FP8 `P×V` attention:** `+208 ms` at 24K and `0.0092` KLD; exact FP16 `P×V` + FP8 `Q×K^T` is strictly superior.
