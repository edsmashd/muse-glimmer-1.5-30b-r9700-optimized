# Muse-Glimmer-1.5-30B Optimized for AMD Radeon AI PRO R9700 (gfx1201, RDNA 4)

![AMD Radeon AI PRO R9700 Wave 83 Cert 3 Benchmarks](assets/benchmark_r9700_wave83.png)

> [!TIP]
> **Try This Exact R9700 Stack Live — [Muse Narnia](https://musenarnia.pages.dev/):** Want to test this live (with our custom fiction/description Polish LoRA, 100+ tok/s, 128K context, uncensored, zero prompt logging, plus built-in Krea 2 inline scene art) in SillyTavern or any OpenAI-compatible client? Grab a **free 7-day trial (no card required — 500K output tokens + 25 scene images, code `MUSE-OPEN-7D`)** at **[https://musenarnia.pages.dev/](https://musenarnia.pages.dev/)**.

**100% lossless (`0.0000` KLD) bare-metal RDNA 4 inference stack for Meta's QAT `Muse-Glimmer-1.5-30B` (`27.85B` params) on a single 32 GB AMD Radeon AI PRO R9700 — with full 262,144-token context, Vision (`0 MB` persistent VRAM), 8 GB pinned DDR5 L2 prefix cache, and our custom `DFlash-W71` speculative drafter.**

- **2.94×–3.08× faster normal decode** than stock `llama.cpp` ROCm 10.0 / Vulkan on the exact same R9700 (`100.35 tok/s` hard cold 15-prompt geomean vs `34.1` ROCm / `32.6` Vulkan; up to `137.1 tok/s` coding, `141.0 tok/s` 32K QA, and **`361–397 tok/s` (`10.6×`)** tool calling).
- **2.4×–3.8× faster prefill:** **`3,434–3,485 tok/s`** at 1K, **`3,335 tok/s`** at 4K, **`3,085–3,161 tok/s`** at 24K, and **`1,931–1,955 tok/s`** at **227K tokens** (vs `1,429.5` ROCm / `916.1` Vulkan at 1K).
- **92–95% of physical GDDR6 pin bandwidth (`589–609 GB/s` of `640 GB/s`)** and **98% of dense INT8 WMMA peak (`195.4 TOPS`)**, verified with **`39/39` zero VGPR spills (`sp=0, priv=0`)**.
- **Zero hallucination / zero quality compromise:** **Full HumanEval `143/164 (87.2%)`**, **Full GSM8K `98/100 (98.0%)`**, **RULER 16K–227K `15/15 (100.0%)`**, **BFCL v3 `90.0%` (160) / `86.5%` (400) with `0/0` invalid JSON & `0/0` raw header leaks**, **`G0–G9 + Vision = 100%`**.
- **Companion Hugging Face Drafter & Shortlist:** [`Smashdowne/Muse-Glimmer-1.5-30B-R9700-DFlash-W71`](https://huggingface.co/Smashdowne/Muse-Glimmer-1.5-30B-R9700-DFlash-W71)
- **Hugging Face Stack Collection:** [`Fastest AMD R9700 (RDNA 4) Muse-Glimmer-1.5-30B Stack`](https://huggingface.co/collections/Smashdowne/fastest-amd-r9700-rdna-4-muse-glimmer-15-30b-stack-6b32fe627c7ce5bfe6260ff1)
- **Methodology Skill (`Inference Doctor w/X-Ray`):** [`edsmashd/inference-doctor-xray`](https://github.com/edsmashd/inference-doctor-xray) — open-source zero-priors bare-metal silicon + weight X-Ray skill distilled from these 83 waves
- **License:** Original kernels, patches, scripts, shortlists, configs, and benchmarks are licensed under **[`MIT + NO CLAUDE License (MITNC-1.0)`](LICENSE)**. Upstream GGUF weights remain **Apache-2.0**; see [`NOTICE.md`](NOTICE.md) for complete third-party attribution and clean upstream separation.

---

## Head-to-Head vs. Stock `llama.cpp` (Same AMD Radeon AI PRO R9700, Same `UD-Q4_K_XL` Model)

All rows measured directly on the **same single AMD Radeon AI PRO R9700 (32 GB, `gfx1201`)** using the exact same `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (`-fa on -ngl 99`). Textbook sustained throughput (`output_tokens / wall_seconds`). Normal Coding/Prose/Reasoning is reported strictly separately from Tool Calling. Raw JSON logs: [`benchmarks/results/llamacpp_comparison.json`](benchmarks/results/llamacpp_comparison.json) & [`benchmarks/results/w83b_confirm_15prompt.json`](benchmarks/results/w83b_confirm_15prompt.json).

| Benchmark (Exact Same R9700 GPU) | `llama.cpp b13507` Vulkan | `llama.cpp b13507` ROCm 10.0 | **This Stack (Wave 83 Cert 3)** | Speedup vs ROCm | Speedup vs Vulkan |
|---|---:|---:|---:|---:|---:|
| **1K Cold Prefill** (`p=1024`) | `916.1 tok/s` | `1,429.5 tok/s` | **`3,434–3,485 tok/s`** | **2.44×** | **3.80×** |
| **4K Cold Prefill** (`p=4096`) | `881.4 tok/s` | `1,397.0 tok/s` | **`3,335–3,352 tok/s`** | **2.40×** | **3.80×** |
| **16K–24K Cold Prefill** | `785.3 tok/s` (16K) | `1,202.0 tok/s` (16K) | **`3,085–3,161 tok/s` (24K)** | **2.63×** | **4.03×** |
| **227K 3-Needle RULER Prefill** | — | — | **`1,931–1,955 tok/s`** (`118 s`) | — | — |
| **Live 15-Prompt Hard Cold Normal (`T=1.0`, geomean)** | `32.6 tok/s` | `34.1 tok/s` | **`100.35 tok/s`** (2× repeat) | **2.94×** | **3.08×** |
| — Coding (5 cold prompts, `T=1.0`) | `32.6 tok/s` | `34.2 tok/s` | **`113.9 tok/s`** (pk `137.1`) | **3.33×** | **3.49×** |
| — Prose (5 cold prompts, `T=1.0`) | `32.7 tok/s` | `34.1 tok/s` | **`96.7 tok/s`** (pk `119.0`) | **2.84×** | **2.96×** |
| — Reasoning (5 cold prompts, `T=1.0`) | `32.6 tok/s` | `34.1 tok/s` | **`91.7 tok/s`** (`97.8` Cert 3) | **2.69×–2.87×** | **2.81×–3.00×** |
| **Live 15-Prompt DeepDive (`T=0.65`, geomean)** | — | — | **`101.6 tok/s`** (C `114.2` / P `96.5` / R `95.2`) | **2.98×** | **3.12×** |
| **32K Long-Context QA (`T=1.0`)** | `32.87 tok/s` (16K) | `34.05 tok/s` (16K) | **`120.9 tok/s`** (pk `141.0`) | **3.55×** | **3.68×** |
| **Tool Calling (`T=1.0`, BFCL / ATEM)** | — | `~34 tok/s` | **`361.0 tok/s`** (pk `397.0`) | **10.6×** | **11.1×** |
| **262K Context KV VRAM Footprint** | FP16 (OOM >65K) | FP16 (OOM >65K) | **`3.65 GB`** (`10.27 GB` free VRAM!) | Fits 262K + Vision | Fits 262K + Vision |

---

## Full Quality, Accuracy & Agentic Reliability Benchmarks (Zero-Compromise Verification)

Every score below was measured live through `ie-serve` on our exact Wave 83 Cert 3 stack (`0.000000` target KLD). Raw JSONs live in [`benchmarks/results/`](benchmarks/results/).

| Benchmark Suite | Scope / Mode | Result | Median Speed | Integrity / Notes |
|---|---|---:|---:|---|
| **Full HumanEval (`T=1.0`)** | **All `164/164`** problems (real Python unit tests) | **`143/164 (87.2%)`** | `219.4 tok/s` | [`w83_publication_quality.json`](benchmarks/results/w83_publication_quality.json) |
| **Full GSM8K (`T=1.0`)** | **All `100/100`** test problems | **`98/100 (98.0%)`** | `200.2 tok/s` | [`w83_publication_quality.json`](benchmarks/results/w83_publication_quality.json) |
| **BFCL v3 (Cert 3 Standard)** | `160` stratified tool-call tasks | **`90.0%`** | `291–336 tok/s` | **`0/0` invalid JSON, `0/0` raw leaks** |
| **BFCL v3 (Expanded 400)** | `400` tasks (`100` simple, `80` mult, `80` par, `80` par_mult, `60` irrel) | **`346/400 (86.5%)`** | `277–342 tok/s` | **`0/0` invalid JSON, `0/0` raw leaks** (`93.0%` simple, `93.8%` multiple, `88.8%` parallel) |
| **RULER `16K–227K` Needles** | `16K, 32K, 64K, 128K` + `227K` 3-Needle | **`15/15 (100.0%)`** | `205.0 tok/s` @ 227K | `NORTH_KEY`, `MID_KEY`, `SOUTH_KEY` 3/3 @ 227K |
| **Agentic Gates `G0–G7` + Vision** | ATEM parser, spec rejection, 30K/69K tools, vision multi-turn, overflow | **`100% PASS`** | `228–240 ms` / 512px img | `0 MB` persistent vision VRAM |
| **G8 Prefix Cache & G9 L2 DDR5 RAM** | `1.9K` turn reuse + `20.9K` L2 DDR5 restore | **`99.9%` hit / `9.0×` restore** | `220 ms` / `840 ms` | OOM-proof 8 GB pinned DDR5 RAM tier |
| **Multi-Concurrency Serving (`T=1.0`)** | `1 / 2 / 4` parallel requests (`384` tok each) | **`109.9 / 95.7 / 102.9 tok/s`** | Clean queue/serve | [`publication_summary.json`](benchmarks/results/publication_summary.json) |

---

## Quick Start (1-Click on AMD Radeon AI PRO R9700 — Windows 11 & Linux ROCm)

### Requirements
- **GPU:** AMD Radeon AI PRO R9700 (32 GB, `gfx1201`) — or any 32 GB+ RDNA 4 (`gfx1201`) GPU
- **RAM:** 32 GB+ DDR5 recommended (for 8 GB pinned L2 prefix cache; pass `-RamCacheGb 0` on 16 GB hosts)
- **Windows:** Standard AMD Adrenalin driver + ROCm 10 user-space LLVM/HIP wheel (no full Linux dual-boot needed!) + Git for Windows + LLVM-MinGW (`winget install MartinStorsjo.LLVM-MinGW.UCRT`)
- **Linux:** ROCm 6.4+ / 7.x with `gfx1201` support + `clang`/`gcc`

### Step 1 — Clone This Recipe Repo
```powershell
git clone https://github.com/edsmashd/muse-glimmer-1.5-30b-r9700-optimized.git
cd muse-glimmer-1.5-30b-r9700-optimized
```

### Step 2 — Download & SHA-256 Verify All Models (Base + Vision + LoRA + DFlash-W71)
Windows PowerShell:
```powershell
# Uncensored + Vision (default, ~18.2 GB total across Unsloth, AtomicChat, and Smashdowne HF repos):
powershell -ExecutionPolicy Bypass -File scripts\download-models.ps1

# Or stock aligned Muse-Glimmer (skips Uncensored LoRA):
powershell -ExecutionPolicy Bypass -File scripts\download-models.ps1 -Aligned
```
Linux:
```bash
bash scripts/download-models.sh
```

### Step 3 — Build Bare-Metal `gfx1201` Kernels & `ie-serve` Locally
> Per [`NOTICE.md`](NOTICE.md), this repo distributes only our clean `MITNC-1.0` unified diff (`patches/rdna4-muse-glimmer-w83.patch`) and original `gfx1201` kernels (`kernels/*.inc`) without redistributing upstream `hanw/amd.c` / `SaloQT/rdna4-amd-infer` binaries. The build script clones upstream at pinned commit `48cd5b2c`, applies our patch cleanly, verifies zero VGPR spills, and compiles locally in ~3 minutes.

Windows PowerShell:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-windows-rocm10.ps1 -LlvmBin "C:\path\to\_rocm_sdk_core\lib\llvm\bin"
```
Linux:
```bash
bash scripts/build-linux-rocm.sh
```

### Step 4 — Start the OpenAI-Compatible Server (`http://127.0.0.1:8080/v1`)
Windows PowerShell:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Gpu 0 -Port 8080
# Add -Aligned to run without the Uncensored LoRA, or -NoVision to skip mmproj.
```
Linux:
```bash
bash scripts/start.sh --gpu 0 --port 8080
```

Drop-in provider config for **DeepDive / DeepSeek Harness**, **Open WebUI**, **Cline**, **Roo Code**, or the **OpenAI SDK**: see [`configs/deepdive-provider.yml`](configs/deepdive-provider.yml) and [`configs/best-config.json`](configs/best-config.json). For 24/7 Windows auto-restart service deployment, see [`scripts/watchdog_muse_glimmer.ps1`](scripts/watchdog_muse_glimmer.ps1).

---

## Architecture & Forensic Dossiers

- Full engineering specification & Wave 1–83 ledger: [`SPEC.md`](SPEC.md)
- Bare-metal R9700 (`gfx1201`) silicon microbenchmark dossier (`589–609 GB/s` DRAM, `195.4 TOPS` WMMA): [`benchmarks/first_principles_bare_metal_audit.md`](benchmarks/first_principles_bare_metal_audit.md)
- Full 52-layer Muse-Glimmer-1.5-30B weight, quantization & signal-flow X-Ray: [`benchmarks/MODEL_XRAY_DOSSIER.md`](benchmarks/MODEL_XRAY_DOSSIER.md)
- Machine-readable Wave 83 Cert 3 environment & CLI recipe: [`configs/best-config.json`](configs/best-config.json)

---

## License & Attribution

- **Original Work (`MITNC-1.0`):** All original kernels (`kernels/`), patches (`patches/`), scripts (`scripts/`), shortlists (`shortlists/`), configs (`configs/`), benchmarks (`benchmarks/`), and documentation are © 2026 **Edward Ashdown** under the **[`MIT + NO CLAUDE License (MITNC-1.0)`](LICENSE)**.
- **Upstream Model Weights (`Apache-2.0`):** Base model & vision weights from `meta-models/Muse-Glimmer-1.5-30B` / `unsloth/Muse-Glimmer-1.5-30B-GGUF` and Uncensored LoRA from `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` remain under [`LICENSE-APACHE-2.0`](LICENSE-APACHE-2.0).
- **Upstream Engine Attribution:** Extends [`SaloQT/rdna4-amd-infer`](https://github.com/SaloQT/rdna4-amd-infer) (`48cd5b2c`) built on [`hanw/amd.c`](https://github.com/hanw/amd.c). See [`NOTICE.md`](NOTICE.md).
