# First-Principles Bare-Metal Limits Audit (4-Way Adversarial Investigation)
**Model:** Muse Glimmer 1.5 30B (Uncensored LoRA) · **Silicon:** 1× AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, 32 GiB GDDR6, 256-bit @ 20 Gbps, 64 MB Infinity Cache / MALL, 300 W TDP)  
**Panel:** **Neon** (Antigravity), **Carbon High**, **Opus 5.6**, and **Astra 6.3**  
**Method:** Round 1 fully independent/blinded audits of 12 core priors -> Live GGUF/engine/ISA ground-truth verification -> Round 2 ruthless 4-way cross-interrogation where every analyst attacked the other three's math, ISA claims, and hidden conceits and explicitly retracted their own Round 1 errors.

> [!IMPORTANT]
> **Central Verdict:** Every previous "physics wall" we broke wasn't physics — we had smuggled software/architectural conceits (or outright 2× math bugs!) into our definition of physics. Conversely, **"every wall falls" had itself become a bias**: several proposed moonshots (naive FFN sparsity × wide-tree verify, 2-slice `iu4` on `W4A8`, and stacking 4× lossy tricks under a `1.0 pp` cap) fail hard math once interrogated properly.

---

## 1. Nine False Priors & Bugs Exposed and Settled by the 4-Way Interrogation

| # | Old Prior / Conceit | Who Caught / Proved It | Verified Ground Truth (Source / GGUF / ISA / Math) |
| :-: | :--- | :--- | :--- |
| **1** | **"44 SWA + 8 Global layers (`30.5 TFLOPs` @ 227K)"** | **Astra 6.3** & **Opus 5.6** (KV ledger mismatch), verified on live GGUF | Live GGUF `sliding_window_pattern = [1,1,1,0]×13` -> **39 SWA (`window=2048`, ring=`4096`) + 13 Global layers (`L3, L7, …, L51`)**. Closes VRAM KV to the byte (`13×262144 + 39×4096 = 3.653 GB`). 227K Global attention is **62.5% larger** (`51.93 TFLOP` terminal / `26.68 TFLOP` avg per 1K chunk). |
| **2** | **"`195.4 TOPS = 98%` of R9700 INT8 peak"** | **Carbon High** (`ie_q4kw_sb.inc:2183` forensics) + **Astra 6.3** (AMD spec) | **2× peak fallacy!** AMD official R9700 specs (`2,920 MHz` boost): **191 TFLOPS FP16, 383 TOPS INT8/FP8, 766 TOPS INT4 dense, 1,531 TOPS INT4 sparse**. Our prefill GEMMs (`147–207 TOPS`) sit at **~48–52% of `iu8` peak**, NOT 98%! |
| **3** | **"Target entropy `H(p_T)` caps exact decode at `1 + log₂(B)/H(p_T)`"** | **Opus 5.6** & **Astra 6.3** (falsified Neon & Carbon R1) | **False for coupled stochastic speculative sampling!** Acceptance is $\alpha = 1 - \text{TV}(p, q)$; when $q = p$, $\alpha = 1.0$ at *any* entropy (16-token chain commits 17 tokens even at $H = 8$ bits!). `log₂(B)/H` only bounds *deterministic token-matching trees* — or **1-pass parallel DFlash-2**, whose unconditioned marginals blow up $\text{TV}$ when $H$ rises! |
| **4** | **"Verify ridge is `T_ridge ≈ 258` tokens (so `T=48` is 18% of ridge)"** | **Opus 5.6** & **Astra 6.3** (caught Neon's 2× MAC error) | TOPS counts **2 ops (mul+add)** per weight: $B_{\text{ridge}} = \frac{b \cdot P}{16 \cdot BW}$. At today's `190 TOPS` & `4.125 bpw`, **$B_{\text{ridge}} \approx 88$** (`~129` at `300 TOPS`; drops to **`~57`** if weights shrink to `2.65 bpw` without faster compute!). |
| **5** | **"Per-token SwiGLU FFN sparsity (`50%`) stacks onto `T=48` tree verify"** | **Opus 5.6**, **Astra 6.3**, **Carbon High** | **Mathematically hostile!** Under independent masks across 48 tree nodes, batch union active fraction is $1 - 0.9^{48} = 99.4\%$ (even at 10% activity) or $1 - 0.5^{48} \approx 100\%$ (at 50% activity). Only helps if empirical branch correlation is extreme (`>85%` shared across tree nodes). |
| **6** | **"Unexplained `~50–140 ms/chunk` `ie-serve` prefill gap"** | **Opus 5.6** (recomputed w/ 13 global) + **Carbon High** (`hip.c:23691`) | With 13 Global layers, the server gap is a **flat `~48–53 ms/chunk`** at BOTH 32K and 227K! And `src/hip.c:23691` hardcodes `snap_async_launch` to **`m->arch == ARCH_INKLING2` ONLY**, forcing Muse Glimmer to `StreamSynchronize` + synchronously copy SWA/DFlash KV snapshots on checkpoints. |
| **7** | **"`T=48` verify (`+8.9 ms` over `T=1`) is physics, and WDDM costs 50 ms"** | **Opus 5.6** + **Carbon High** + live GGUF byte dump | Confirmed active bytes (incl. `Q4_K` `output.weight` = `0.756 GB`, NOT `1.43 GB Q8`!): **`13.669 GB`** total (`Q4KW_G256`). Thus `T=1: 24.45 ms` proves `>= 559 GB/s` effective AND upper-bounds all in-verify launch/WDDM tax to **`<= 3.1 ms`** — while `T=48` linear MACs (`2.54 TOPs / 190 TOPS = 13.4 ms`) fit inside the `24 ms` DRAM window (meaning `+8.9 ms` is largely **failed compute/DRAM overlap**, plus tile quantization and 2× blocking `StreamSynchronize` in `df_draft` at `gen.c:1227,1239`). |
| **8** | **"`iu4` doubles `W4A8`, and Huffman saves only `~3%`"** | **Carbon High** (`ie_q4kw_iu4.inc` & `ie_q4kw_huff.inc`) + **Astra 6.3** (RDNA4 ISA §7.12) | (a) `gfx1201` has **no mixed `iu4×iu8` WMMA**: splitting `A8` into 2 `iu4` slices nets only `383 TOPS`; true `766 TOPS` requires **4-bit activations (`W4A4`)**. (b) Live `ie_q4kw_huff.inc` ALREADY achieves **`~3.58–3.60 bpw`** on Q4 nibbles (`~12.28 GB` total = **exact same bytes as `S2B4` at literal `0.000000` KLD!**). |
| **9** | **"Global FP16 KV everywhere is mandatory & `chunk=2048` thrashes weights"** | **Carbon High**, **Opus 5.6**, **Astra 6.3** | (a) Wave 57b `mg_glob_kv_q8` failed because it disabled `MT2`/`SplitK` and used slow software INT8 unpack — whereas Meta's own config compresses Global KV, and `gfx1201` has **native `FP8` WMMA (`383 TFLOPS` = 2× FP16)** while keeping 39 SWA layers FP16! (b) Weights use only `8%` of DRAM BW during 1K prefill; `chunk=2048` fails due to FP32 activation MALL overflow (`71–164 MB > 64 MB`) and `BQ32_MT2` WG occupancy. (c) At 227K, RDNA4's quarter-rate SFU (`v_exp_f32`) imposes a hard **`21.2 ms` terminal / `10.6 ms` avg pure softmax SFU floor**. |

---

## 2. True Constraints Classified: Tier 1 Physics vs. Tier 2 Breakable Conceits vs. Tier 3 Unmeasured

- **Tier 1 (True Unbreakable Silicon Physics on 1× R9700):**
  - **GDDR6 Pin Wall:** `256-bit × 20 Gbps = 640.0 GB/s` decimal (`1.5625 ms/GB`). Every distinct byte missing the 64 MB MALL pays this floor.
  - **Matrix & SFU Datapaths:** 64 CUs (128 SIMD32s): `191 TFLOPS` FP16, `383 TOPS` INT8/FP8, `766 TOPS` dense `W4A4` INT4, `1,531 TOPS` 2:4 sparse INT4 (`v_swmmac`, operand A along K per RDNA4 ISA §7.12), plus quarter-rate SFU (`v_exp_f32`: `21.2 ms` floor at 227K terminal across 13 Global layers) — all scaled linearly by actual sustained 300 W TDP clock (`f_sust / 2.92 GHz`).
  - **Exact-Verification Accounting:** Under exact verification of a fixed 30B model, every emitted token passes through the target at least once, so `decode_tok_s <= prefill_compute_tok_s` (`<= 7,600` dense `iu8`, `<= 15,200` dense `W4A4`).
- **Tier 2 (Breakable Software/Contract Conceits — Where Our Real Headroom Lives):**
  - Serialized compute/DRAM overlap (`T=1 -> T=48` paying `+8.9 ms` inside the `24 ms` DRAM window) + `cond_tree` `n < 32` cap.
  - 1-pass unconditioned parallel DFlash-2 drafting (`1.50 GB` + 2× blocking `StreamSynchronize`) instead of parent-conditioned autoregressive tree drafting (`EAGLE-3` / hybrid expansion + pinned `ZSYNC`).
  - Running prefill GEMMs at `~50%` of `iu8` peak due to in-loop `mn·sa` flush (a tiny rank-26/78 dot product!), single-`b` stalls, FP32 activation scratch (`pn1_sb + requant + rope = 40+ ms`), and synchronous `gpu_snap` (`hip.c:23691`).
  - Leaving 13 Global layers in FP16 KV (`3.18 GB` & `468 ms` terminal @ 227K) instead of per-channel FP8 KV + native `v_wmma_fp8_fp8` (keeping 39 SWA layers exact FP16).
  - Uncompressed `4.125 bpw` scalar grids instead of lossless `HUFF7` (`3.70 bpw`, `0.0000` KLD) or `~3.0 bpw` fast-LUT Hadamard VQ.
- **Tier 3 (Unmeasured Hardware/Empirical Claims — MUST Measure on GPU 1, Zero More Guessing):**
  1. True sustained shader clock (`GHz`) & board power after 60 s thermal soak (`2.92` vs `2.4 GHz` rescales ALL compute ceilings by ~18%!).
  2. True sustained GDDR6 `STREAM` BW (`559–600 GB/s`) & 64 MB MALL bandwidth/cliff.
  3. True `gfx1201` cycle latency & VALU co-issue penalty for `iu8`, `fp8_fp8`, `iu4`, and `v_swmmac`.
  4. True phase-level decode overlap (`both` vs `max(load, compute)`) at `T = 1..192` + whether `HUFF7` fits inside the `~9` VALU ops/weight budget.
  5. Exact `ie-serve` vs `ie-run` 32K/227K checkpoint delta + live target `H(p_T)`, `KL(p||q)`, `TV(p,q)`, `UD-Q4_K_XL` vs `BF16` baseline KLD, and `T=48` FFN union sparsity.

---

## 3. Reconciled Bare-Metal Ceiling Table (39 SWA + 13 Global, `13.67 GB` Active Weights)

*All numbers are **textbook sustained tok/s** (real user tokens / wall time, `<= 1.0 pp` quality drop on paired official benchmarks, 1 active sequence). Decode rows report **normal Coding / Prose / Reasoning** (excluding tool-call inflation). Ranges span the reconciled post-interrogation positions of Astra 6.3 (conservative engineering floor), Opus 5.6, Neon, and Carbon High (post-destacking).*

| Metric (1× R9700 `gfx1201`) | Measured Today (W72 / W75B) | **(A) Current-Contract Ceiling** *(Q4/Q3 or lossless Huff, `0.0000` KLD, FP16 KV, `iu8`, overlap + wider tree)* | **(B) Conceit-Broken Ceiling (`<= 1.0 pp`)** *(Autoregressive tree B=64–96, `ZSYNC`, FP8 13-Global KV, BF16 scratch, `~3.0 bpw` VQ or mid-W4A4/2:4)* | **(C) Exact-Verify Silicon Physics Bound** *(640 GB/s pins, 383 `iu8` / 766 `W4A4` / 383 FP8 + SFU floor)* |
| :--- | :---: | :---: | :---: | :---: |
| **Decode @ 1K: Hard Cold 15** | `104–112` | **`130–175 tok/s`** | **`175–270 tok/s`** | `<= 7,600` (`iu8`) / `<= 15,200` (`W4A4`) *(1 dense pass/tok)* |
| **Decode @ 1K: Code** | `118–131` | **`142–225 tok/s`** | **`190–350 tok/s`** | *(same conditional bound; Astra notes unrestricted C is undetermined)* |
| **Decode @ 1K: Prose** | `104–139` | **`165–220 tok/s`** | **`225–350 tok/s`** | — |
| **Decode @ 1K: 5-Domain Geomean** | `152.4` *(139.3 eq-tok)* | **`185–245 tok/s`** | **`280–400 tok/s`** | — |
| **Decode @ 227K (Normal)** | `n/a` | **`115–155 tok/s`** *(13L FP16 KV)* | **`210–280 tok/s`** *(13L FP8 KV)* | — |
| **Prefill @ 1K** (`tok/s` \| `ms`) | `3,380` \| `303 ms` | **`4,200–5,300`** \| `193–245 ms` | **`5,200–8,000`** *(6.2K `iu8`+2:4 -> 8K mid-`W4A4`)* | **`7,607`** (`iu8`, `135 ms`) \| **`15,214`** (`W4A4`, `67 ms`) |
| **Prefill @ 24K Whole-Avg** | `~2,960` | **`3,720–4,700 tok/s`** | **`4,660–7,000 tok/s`** | **`6,691`** (`iu8`) \| **`13,388`** (`W4A4`+FP8) |
| **Prefill @ 227K Whole-Avg** | `~1,875` *(1,695 srv)* | **`2,370–2,700 tok/s`** | **`3,120–4,400 tok/s`** *(dense FP8)* | **`3,765`** (`iu8`+FP16) \| **`7,160`** (`W4A4`+FP8+SFU) |
| **Prefill @ 227K Terminal 1K** | `~1,320–1,550` | **`1,680–1,850 tok/s`** (`555–608 ms`) | **`2,270–3,150 tok/s`** (`325–451 ms`) | **`2,516`** (`iu8`+FP16) \| **`4,785`** (`W4A4`+FP8+SFU) |

> [!NOTE]
> **Why the ranges exist (and how a 14-minute run collapses them):** The spread between Astra's conservative floor (`4,184` A / `5,182` B prefill, `170–225` decode) and Opus/Carbon's upper range (`5,300` A / `7,400–8,000` B prefill, `290–355` decode) hinges almost entirely on **four unmeasured GPU 1 numbers**: (1) sustained 300 W WMMA clock (`2.4` vs `2.85 GHz`), (2) true load/compute overlap at `T=48..96`, (3) `TV(p, q)` vs `H(p)` of a parent-conditioned drafter, and (4) whether `W4A4` / `~3.0 bpw` VQ stays `<= 1.0 pp` on paired official benchmarks.

---

## 4. The Minimal Decisive GPU 1 Microbenchmark Suite (~14 Minutes Total)

Run hot after a 60 s thermal soak on GPU 1, logging board power (`W`), shader clock (`GHz` / `SHADER_CYCLES`), and temperature:

| # | Budget | Experiment | Exact Decision It Settles |
| :-: | :-: | :--- | :--- |
| **M1** | `90 s` | **GDDR6 & MALL Sweep (`16 MB -> 16 GB`) + `T=1` byte audit** | Exact sustained `GB/s`, MALL bandwidth & cliff (`chunk=1024` vs `2048`), compulsory bytes/pass. |
| **M2** | `120 s` | **All-Opcode `gfx1201` WMMA/SWMMAC & Thermal Clock Lab** (`f16, bf16, iu8, fp8_fp8, iu4, v_swmmac`, pure + 4:1 VALU) | Rescales **every** compute ceiling (`383` vs `250 TOPS`?), confirms `fp8_fp8 = 2× fp16`, `iu4`, and `swmmac` exact rates. |
| **M3** | `110 s` | **Decode Verify Overlap Ladder (`T = 1, 16, 32, 48, 64, 96, 128, 192`)** — load-only, LDS-compute-only, and combined + `SB256` Huffman decode | Proves whether `both ≈ max(load, compute)` (unlocking `B=64..96`), measures exact empirical $B_{\text{ridge}}$, and tests if lossless `HUFF7` (`12.28 GB`) hides inside DRAM latency! |
| **M4** | `90 s` | **`wgu` `T=1024` GEMM Ablation** (strip unpack, defer `mn·sa`, strip barriers/store) | Assigns exact milliseconds to the missing `~48%` of `iu8` peak. |
| **M5** | `120 s` | **WDDM / `ZSYNC` / `ie-serve` Attribution** (446 launches stream vs graph, `StreamSynchronize` vs pinned `ZSYNC`, identical 32K prompt on `ie-run` vs `ie-serve` toggling `hip.c:23691` snapshots) | Settles WDDM tax and kills the flat `~50 ms/chunk` server gap directly. |
| **M6** | `180 s` | **Live 5-Domain Model Probes** (target `H(p_T)`, `KL`, `TV` by depth, `B=16..128` coupled tree mass, `T=1/16/48` FFN union sparsity, 13-Global FP8 KV error, `Q4_K_XL` vs `BF16` baseline KLD) | Decides EAGLE-3 vs tree width, kills or confirms FFN skipping, and gates FP8 Global KV before writing kernels. |

---

## 5. Top 5 Highest-Leverage Constraint-Breaking Engineering Bets (Post-Wave 76)

*All four analysts converged on essentially the **exact same 5 bets** — ranked by **(Real Speedup) × (Feasibility) × (P[<= 1.0 pp])**:*

1. **Fix `T=48..96` Verify Compute/DRAM Overlap + Port Existing Lossless `HUFF7` (`ie_q4kw_huff.inc`, `~12.28 GB`, `0.0000` KLD!) + `ZSYNC` Drafter + `hip.c:23691` Async `gpu_snap`** — *Breaks Priors 1, 5, 8, 10 at **100% quality safety (`0.0000` KLD)**.* Unlocks wider trees (`B=64..96`), matches `S2B4`'s byte count with zero Q3 loss if `M3` clears VALU, and eliminates the flat `~50 ms/chunk` `ie-serve` stall.
2. **Rebuild Prefill `iu8` GEMM + Epilogue Pipeline (Deferred `mn·sa` Outside K-Loop, Double-Buffered `x/w` Overlap, BF16 Scratch Intermediates, Fused SwiGLU Requant)** — *Breaks Priors 2 & 6 at **~98% quality safety**.* Moves 1K prefill from `3,380` toward **`4,700–5,300 tok/s`** completely lossless!
3. **Parent-Conditioned Autoregressive Tree Drafter (`0.30–0.45 GB` 1–2L EAGLE-3 or Hybrid Conditional Fork Expansion, Coupled Sequoia `B=64..96`)** — *Breaks Prior 5 (DFlash-2's 1-pass unconditioned parallel-marginal wall) at **100% quality safety (`0.0000` KLD)**.* Highest single normal-text decode multiplier (`+40–75%` on Code/Prose/Reasoning!).
4. **13-Layer Global Per-Channel FP8 E4M3 KV + Native `v_wmma_f32_16x16x16_fp8_fp8` FA (`BK=64`, Keeping All 39 SWA Layers Exact FP16)** — *Breaks Prior 7 where 13 Global layers dominate (`468 ms` terminal @ 227K).* Delivers **`~1.5–1.8×` 227K prefill** and **`+40–70%` 227K decode** while matching Meta's own local-FP16/global-compressed KV architecture.
5. **Rate-Distortion `~3.0 bpw` Fast-LUT Hadamard VQ (Decode) + Middle-FFN `W4A4` `iu4` / Dynamic 2:4 `v_swmmac` `wdown` (Prefill) — Strictly Gated by `M2`/`M6` & Paired Official Benchmarks** — *Breaks Priors 2 & 9.* The high-risk/high-reward tier (`6,200–8,000` prefill, `290–355+` normal decode) — only pursued after Bets 1–4 lock in the lossless wins and `M2`/`M6` prove the silicon rates and `<= 1.0 pp` quality margin!

---

## Source Transcripts (All 8 Independent & Cross-Examination Papers)
- **Evidence & Ground Truth:** [EVIDENCE_DOSSIER.md](file:///E:/AI/muse-glimmer-hillclimb/w76_priors/EVIDENCE_DOSSIER.md) · [r2_ground_truth.md](file:///E:/AI/muse-glimmer-hillclimb/w76_priors/r2_ground_truth.md)
- **Round 1 (Independent):** [Neon](file:///E:/AI/muse-glimmer-hillclimb/w76_priors/r1_neon.md) · [Carbon High](file:///E:/AI/muse-glimmer-hillclimb/w76_priors/r1_carbon.md) · [Opus 5.6](file:///E:/AI/muse-glimmer-hillclimb/w76_priors/r1_opus56.md) · [Astra 6.3](file:///E:/AI/muse-glimmer-hillclimb/w76_priors/r1_astra63.md)
- **Round 2 (Adversarial Cross-Interrogation):** [Neon](file:///E:/AI/muse-glimmer-hillclimb/w76_priors/r2_neon.md) · [Carbon High](file:///E:/AI/muse-glimmer-hillclimb/w76_priors/r2_carbon.md) · [Opus 5.6](file:///E:/AI/muse-glimmer-hillclimb/w76_priors/r2_opus56.md) · [Astra 6.3](file:///E:/AI/muse-glimmer-hillclimb/w76_priors/r2_astra63.md)
