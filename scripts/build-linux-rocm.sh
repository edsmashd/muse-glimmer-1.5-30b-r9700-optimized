#!/usr/bin/env bash
# One-click Linux ROCm build script for SaloQT/rdna4-amd-infer @ 48cd5b2c + Wave 83 MITNC-1.0 patch & kernels.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UPSTREAM_COMMIT="48cd5b2c4e0cc53e7346201190dbc90d6caebe8d"
UPSTREAM_DIR="${1:-$REPO_ROOT/build/rdna4-amd-infer-src}"
OUT_BIN_DIR="${2:-$REPO_ROOT/build/rdna4-bin}"

echo "[1/5] Preparing upstream SaloQT/rdna4-amd-infer @ $UPSTREAM_COMMIT..."
if [[ ! -d "$UPSTREAM_DIR/.git" ]]; then
  mkdir -p "$(dirname "$UPSTREAM_DIR")"
  git clone https://github.com/SaloQT/rdna4-amd-infer.git "$UPSTREAM_DIR"
fi
git -C "$UPSTREAM_DIR" fetch origin >/dev/null 2>&1 || true
git -C "$UPSTREAM_DIR" reset --hard "$UPSTREAM_COMMIT"
git -C "$UPSTREAM_DIR" clean -fd

echo "[2/5] Applying MITNC-1.0 Wave 83 patch + copying original gfx1201 kernels..."
git -C "$UPSTREAM_DIR" apply --whitespace=nowarn "$REPO_ROOT/patches/rdna4-muse-glimmer-w83.patch"
cp -f "$REPO_ROOT"/kernels/*.inc "$UPSTREAM_DIR/engine/kernels/"
[[ -d "$REPO_ROOT/kernels/src_add" ]] && cp -f "$REPO_ROOT"/kernels/src_add/* "$UPSTREAM_DIR/engine/src/"
[[ -d "$REPO_ROOT/kernels/tools_add" ]] && cp -f "$REPO_ROOT"/kernels/tools_add/* "$UPSTREAM_DIR/engine/tools/"

echo "[3/5] Building gfx1201 kernels + ie-serve + ie-run..."
cd "$UPSTREAM_DIR/engine"
sh build.sh

echo "[4/5] Staging compiled binaries -> $OUT_BIN_DIR..."
mkdir -p "$OUT_BIN_DIR"
cp -f build/ie-serve build/ie-run build/ie_kernels.hsaco build/ie_vision_kernels.hsaco "$OUT_BIN_DIR/"

echo "[5/5] Done! Binaries ready in $OUT_BIN_DIR"
