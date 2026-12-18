#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Turn-key single-node AMD Strix Halo (Ryzen AI MAX+ 395, 128 GB unified) runner:
#   1) ROCm (`gfx1151`) PyTorch ViT-S/B/L BF16 scorecard
#   2) Vulkan `WMMA` (`jepa360-cli`) ViT-S/B/L scorecard
#   3) XDNA2 (`aie2p` 6x8) NPU / `bfp16ebs8` ViT-S/B scorecard
#   4) `amdgpu` hwmon PPT Joules telemetry + OME seed & Markdown report
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VK_ROOT="${VK_ROOT:-${HOME}/dev/jepa360-vk}"
XDNA2_ROOT="${XDNA2_ROOT:-${HOME}/dev/xdna2-vit-cookbook}"
OUT_DIR="${OUT_DIR:-${BENCH_ROOT}/results/strix-halo}"
mkdir -p "${OUT_DIR}"

export PYTHONPATH="${BENCH_ROOT}:${PYTHONPATH:-}"

echo "[1/5] Checking unified128 environment & amdgpu PPT telemetry..."
python3 -m unified128.cli info

echo "[2/5] Running PyTorch ROCm (gfx1151) ViT-S/B/L scorecard..."
for arch in vit-s vit-b vit-l; do
  python3 -m unified128.cli run \
    --backend rocm-gfx1151 \
    --profile strix-halo-395-128gb \
    --arch "${arch}" \
    --precision bf16 \
    --measure-idle \
    --iters 20 \
    --warmup 5 \
    --out "${OUT_DIR}/${arch}_rocm_bf16.json" || echo "WARN: rocm ${arch} skipped/failed"
done

echo "[3/5] Running Vulkan WMMA (jepa360-vk) ViT-S/B/L scorecard..."
for arch in vit-s vit-b vit-l; do
  python3 -m unified128.cli run \
    --backend vulkan-wmma \
    --profile strix-halo-395-128gb \
    --arch "${arch}" \
    --repo-path "${VK_ROOT}" \
    --measure-idle \
    --iters 30 \
    --warmup 5 \
    --out "${OUT_DIR}/${arch}_vulkan_wmma.json" || echo "WARN: vulkan ${arch} skipped/failed"
done

echo "[4/5] Running XDNA2 AIE2P (xdna2-vit-cookbook) ViT-S/B scorecard..."
for arch in vit-s vit-b; do
  python3 -m unified128.cli run \
    --backend xdna2-aie2p \
    --profile strix-halo-395-128gb \
    --arch "${arch}" \
    --repo-path "${XDNA2_ROOT}" \
    --measure-idle \
    --iters 5 \
    --out "${OUT_DIR}/${arch}_xdna2_bfp16ebs8.json" || echo "WARN: xdna2 ${arch} skipped/failed"
done

echo "[5/5] Exporting OME seed & Markdown scorecard..."
shopt -s nullglob
JSONS=("${OUT_DIR}"/*.json)
if [[ ${#JSONS[@]} -gt 0 ]]; then
  python3 -m unified128.cli export-ome "${JSONS[@]}" \
    --json-out "${OUT_DIR}/ome_compat.json" \
    --sql-out "${OUT_DIR}/ome_compat.sql"
  python3 -m unified128.cli report "${JSONS[@]}" --out "${OUT_DIR}/SCORECARD.md"
  cat "${OUT_DIR}/SCORECARD.md"
else
  echo "No scorecard JSON files produced."
fi
