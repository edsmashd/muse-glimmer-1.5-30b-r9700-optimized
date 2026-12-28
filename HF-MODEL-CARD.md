---
license: other
license_name: mitnc-1.0
license_link: LICENSE
base_model:
  - meta-models/Muse-Glimmer-1.5-30B
  - unsloth/Muse-Glimmer-1.5-30B-GGUF
tags:
  - muse-glimmer
  - dflash
  - speculative-decoding
  - gguf
  - amd
  - rocm
  - rdna4
  - gfx1201
  - r9700
language:
  - en
---

# Muse-Glimmer-1.5-30B-R9700-DFlash-W71 (Wave 83 Cert 3 Companion)

Custom **5-layer DFlash-2 speculative drafter (`dflash-w71-g256-cq4.gguf`)** and **32,768-token Code/Prose/Reasoning draft vocabulary shortlist (`mg-map-32768-cpr.*`)** trained specifically for Meta's QAT `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` on a single **AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB)** — delivering **100% lossless (`0.0000` KLD)** speculative decoding at **2.94×–10.6×** the speed of stock `llama.cpp` ROCm 10.0 on identical hardware.

**Full-Stack Engine Patch, 1-Click Downloader, Build Scripts, Configs & Raw Benchmarks:**  
👉 [`github.com/edsmashd/muse-glimmer-1.5-30b-r9700-optimized`](https://github.com/edsmashd/muse-glimmer-1.5-30b-r9700-optimized)

---

## Hosted Files (SHA-256 Verified in [`SHA256SUMS.txt`](SHA256SUMS.txt))

| File | Size | Purpose |
|---|---:|---|
| `dflash-w71-g256-cq4.gguf` | `1.626 GB` | Pure `T=1.0`, zero-tool 4-corpus (~2.3M on-policy tokens) Q3-FFN + Q4-Attn STE DFlash-2 drafter (`[L1,L13,L25,L37,L49]`, G256 H-ALS) |
| `mg-map-32768-cpr.manifest.json` | `334 B` | 32,768-token Code/Prose/Reasoning draft shortlist manifest (pairs with 4K dynamic head) |
| `mg-map-32768-cpr.ids.txt` | `196 KB` | LF-normalized token ID table (`sha256: c0fae438...`) |

*(Unchanged upstream Apache-2.0 target weights `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, and optional `Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` are automatically downloaded from `unsloth/Muse-Glimmer-1.5-30B-GGUF` and `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` by `scripts/download-models.ps1` / `.sh`.)*

---

## Verified R9700 Benchmarks (Wave 83 Cert 3, `0.0000` Target KLD)

| Metric (1× AMD Radeon AI PRO R9700 32 GB) | `llama.cpp` Vulkan | `llama.cpp` ROCm 10.0 | **Wave 83 Cert 3 (`DFlash-W71`)** |
|---|---:|---:|---:|
| **1K / 4K Cold Prefill** | `916 / 881 tok/s` | `1,430 / 1,397 tok/s` | **`3,485 / 3,352 tok/s` (`2.4×–3.8×`)** |
| **15-Prompt Hard Cold Normal (`T=1.0`)** | `32.6 tok/s` | `34.1 tok/s` | **`100.35 tok/s` (`2.94×–3.08×`)** |
| **Coding / Prose / Reasoning (`T=1.0`)** | `32.6 / 32.7 / 32.6` | `34.2 / 34.1 / 34.1` | **`113.9 / 96.7 / 91.7–97.8` (pk `137.1`)** |
| **32K Long QA / Tool Calling (`T=1.0`)** | `32.9` (16K) | `34.1` (16K) | **`120.9` (pk `141.0`) / `361.0` (pk `397.0`)** |
| **Full HumanEval (`164/164`, `T=1.0`)** | — | — | **`143/164 (87.2%)`** (`219.4 tok/s`) |
| **Full GSM8K (`100/100`, `T=1.0`)** | — | — | **`98/100 (98.0%)`** (`200.2 tok/s`) |
| **RULER `16K–227K` (15 needles)** | — | — | **`15/15 (100.0%)`** (`1,931 pf / 205.0 dec` @ 227K) |
| **BFCL v3 (Tool Calling)** | — | — | **`90.0%` (160) / `86.5%` (400), `0/0` JSON/leaks** |
| **262K Context KV VRAM + Vision** | OOM >65K | OOM >65K | **`3.65 GB` KV (`10.27 GB` free VRAM!)** |

---

## 1-Click Install & Run

```powershell
git clone https://github.com/edsmashd/muse-glimmer-1.5-30b-r9700-optimized.git
cd muse-glimmer-1.5-30b-r9700-optimized
powershell -ExecutionPolicy Bypass -File scripts\download-models.ps1
powershell -ExecutionPolicy Bypass -File scripts\build-windows-rocm10.ps1 -LlvmBin "C:\path\to\_rocm_sdk_core\lib\llvm\bin"
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Gpu 0 -Port 8080
```

## License & Legal Separation

- Original training recipe, shortlist, scripts, kernels, configs, and benchmarks: **[`MIT + NO CLAUDE License (MITNC-1.0)`](LICENSE)** (© 2026 Edward Ashdown).
- `dflash-w71-g256-cq4.gguf` is a fine-tuned derivative of Meta's Apache-2.0 DFlash-2 drafter (`meta-models/Muse-Glimmer-1.5-30B` / `unsloth/Muse-Glimmer-1.5-30B-GGUF`, [`LICENSE-APACHE-2.0`](LICENSE-APACHE-2.0)). See [`NOTICE.md`](NOTICE.md).
