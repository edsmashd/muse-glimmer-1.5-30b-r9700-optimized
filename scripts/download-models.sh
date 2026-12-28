#!/usr/bin/env bash
# One-click Linux ROCm downloader & SHA-256 verifier for Muse-Glimmer-1.5-30B R9700 Wave 83 Cert 3.
set -euo pipefail

ALIGNED=0
NO_VISION=0
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="$REPO_ROOT/models"
DFLASH_REPO="Smashdowne/Muse-Glimmer-1.5-30B-R9700-DFlash-W71"
BASE_REPO="unsloth/Muse-Glimmer-1.5-30B-GGUF"
LORA_REPO="AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --aligned) ALIGNED=1; shift ;;
    --no-vision) NO_VISION=1; shift ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p "$MODEL_DIR"

dl() {
  local repo="$1" file="$2" dest="$MODEL_DIR/$file"
  if [[ ! -f "$dest" ]]; then
    echo "[HF] Downloading $file from $repo ..."
    curl -L --fail --retry 3 --retry-delay 3 -C - -o "${dest}.downloading" \
      "https://huggingface.co/${repo}/resolve/main/${file}"
    mv -f "${dest}.downloading" "$dest"
  else
    echo "[Skip] Exists: $file"
  fi
}

dl "$BASE_REPO" "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
dl "$DFLASH_REPO" "dflash-w71-g256-cq4.gguf"
[[ $NO_VISION -eq 0 ]] && dl "$BASE_REPO" "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
[[ $ALIGNED -eq 0 ]] && dl "$LORA_REPO" "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"

if [[ -f "$REPO_ROOT/checksums/SHA256SUMS.txt" ]]; then
  echo "[Verify] Checking SHA-256 checksums..."
  (cd "$MODEL_DIR" && sha256sum -c --ignore-missing "$REPO_ROOT/checksums/SHA256SUMS.txt")
  (cd "$REPO_ROOT/shortlists" && sha256sum -c --ignore-missing "$REPO_ROOT/checksums/SHA256SUMS.txt")
fi
echo "All Muse-Glimmer-1.5-30B Wave 83 models ready in $MODEL_DIR"
