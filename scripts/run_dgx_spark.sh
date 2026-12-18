#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Turn-key single-node NVIDIA DGX Spark (GB10, sm_121a, 128 GB unified) runner:
#   1) 360-JEPA ViT-S / ViT-B / ViT-L BF16 + FP8 (+ torch.compile) scorecard
#   2) 6.7B -> ViT-S cross-capacity ray-aligned distillation (single-GPU 360-JEPA)
#   3) Open-Models-Ecosystem (OME) SQL/JSON export & Markdown report
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
JEPA_ROOT="${JEPA_ROOT:-${HOME}/dev/360-JEPA}"
OUT_DIR="${OUT_DIR:-${BENCH_ROOT}/results/dgx-spark}"
mkdir -p "${OUT_DIR}"

export PYTHONPATH="${BENCH_ROOT}:${PYTHONPATH:-}"

echo "[1/4] Checking unified128 environment & CUDA sm_121a device..."
python3 -m unified128.cli info

echo "[2/4] Running 360-JEPA ViT-S / ViT-B / ViT-L scorecard on GB10..."
for arch in vit-s vit-b vit-l; do
  python3 -m unified128.cli run \
    --backend cuda-sm121a \
    --profile dgx-spark-gb10-128gb \
    --arch "${arch}" \
    --precision bf16 \
    --compile \
    --measure-idle \
    --iters 30 \
    --warmup 5 \
    --out "${OUT_DIR}/${arch}_bf16_compile.json"

  python3 -m unified128.cli run \
    --backend cuda-sm121a \
    --profile dgx-spark-gb10-128gb \
    --arch "${arch}" \
    --precision fp8 \
    --iters 30 \
    --warmup 5 \
    --out "${OUT_DIR}/${arch}_fp8.json"
done

if [[ -d "${JEPA_ROOT}" && -f "${JEPA_ROOT}/configs/distill_dinov3_7b_to_vits.yaml" ]]; then
  echo "[3/4] Running single-GPU 6.7B -> ViT-S ray-aligned distillation in ${JEPA_ROOT}..."
  (
    cd "${JEPA_ROOT}"
    python3 train.py \
      --config configs/distill_dinov3_7b_to_vits.yaml \
      --microbatch "${MICROBATCH:-4}" \
      --grad-accum "${GRAD_ACCUM:-8}" \
      "${@}"
  )
else
  echo "[3/4] Skipping 6.7B -> ViT-S distillation (set JEPA_ROOT to 360-JEPA checkout to enable)."
fi

echo "[4/4] Exporting OME seed & Markdown scorecard..."
python3 -m unified128.cli export-ome "${OUT_DIR}"/*.json \
  --json-out "${OUT_DIR}/ome_compat.json" \
  --sql-out "${OUT_DIR}/ome_compat.sql"
python3 -m unified128.cli report "${OUT_DIR}"/*.json --out "${OUT_DIR}/SCORECARD.md"
cat "${OUT_DIR}/SCORECARD.md"
