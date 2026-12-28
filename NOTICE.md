# Third-Party Notices & Legal Separation

## 1. Original Code, Kernels, Benchmarks & Recipe Assets (`MITNC-1.0`)

Unless noted otherwise below, every original file in this repository (`kernels/`, `patches/`, `scripts/`, `configs/`, `shortlists/`, `benchmarks/`, `README.md`, `SPEC.md`, `HF-MODEL-CARD.md`) is authored by **Edward Ashdown** (2026) and released under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LICENSE`, `SPDX-License-Identifier: LicenseRef-MITNC-1.0`).

## 2. GGUF Model Weights (`Apache-2.0` Upstream + Modifications)

This stack uses three upstream Apache-2.0 GGUF artifacts downloaded directly from Hugging Face by `scripts/download-models.ps1` / `scripts/download-models.sh`:

- `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` & `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` from [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (derivative of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), **Apache License 2.0**, `LICENSE-APACHE-2.0`).
- `Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` (optional; omit via `-Aligned` / `--aligned`) from [`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) (**Apache License 2.0**).

The companion Hugging Face repository [`Smashdowne/Muse-Glimmer-1.5-30B-R9700-DFlash-W71`](https://huggingface.co/Smashdowne/Muse-Glimmer-1.5-30B-R9700-DFlash-W71) hosts:

- `dflash-w71-g256-cq4.gguf`: Fine-tuned 5-layer DFlash-2 speculative drafter trained on ~2.3M pure `T=1.0` zero-tool on-policy Coding/Prose/Reasoning tokens with Q3-FFN + Q4-Attn STE and G256 Hessian-weighted ALS export, derived from Meta's Apache-2.0 DFlash-2 drafter (`unsloth/Muse-Glimmer-1.5-30B-GGUF`, Apache License 2.0 per Section 4(b)). All original training scripts, configs, shortlists, and benchmarks are licensed under `MITNC-1.0`.
- `mg-map-32768-cpr.manifest.json` + `mg-map-32768-cpr.ids.txt`: Custom 32,768-token Code/Prose/Reasoning draft vocabulary shortlist (`MITNC-1.0`).

## 3. Upstream Engine Attribution (Not Redistributed)

The bare-metal C11 + AMDGPU `gfx1201` inference engine extended by `patches/rdna4-muse-glimmer-w83.patch` and `kernels/*.inc` builds on:

- **[`SaloQT/rdna4-amd-infer`](https://github.com/SaloQT/rdna4-amd-infer)** (pinned commit `48cd5b2c4e0cc53e7346201190dbc90d6caebe8d`) by **SaloQT**
- **[`hanw/amd.c`](https://github.com/hanw/amd.c)** by **Han Wang** (`hanw`)

Because upstream `hanw/amd.c` and `SaloQT/rdna4-amd-infer` do **not** declare an open-source license file at this time, **this repository intentionally does not copy, mirror, or redistribute upstream `amd.c` / `rdna4-amd-infer` source files or compiled binaries (`.exe`, `.hsaco`)** containing upstream object code. Instead, `patches/rdna4-muse-glimmer-w83.patch` distributes only our clean unified diff and `MITNC-1.0`-licensed RDNA 4 kernel additions; users run `scripts/build-windows-rocm10.ps1` or `scripts/build-linux-rocm.sh` to clone upstream directly from GitHub, apply our patch, verify `39/39` zero VGPR spills, and compile locally on their own machine.

## 4. Benchmark Datasets & Credits

- **BFCL v3** (Berkeley Function Calling Leaderboard), **RULER** (NVIDIA), **GSM8K** (OpenAI), **HumanEval** (OpenAI), and **`ggml-org/llama.cpp`** (`b13507-rocm-10.0` / `b13507-vulkan` head-to-head baselines; `iq3s_grid.h` carries ggml's MIT header).
