#!/bin/bash
# Train RT-DETR on HRAD (build_output_v2)
#
# Usage:
#   bash baseline/scripts/train_rtdetr.sh                       # rtdetr-l, 8 GPUs
#   MODEL=rtdetr-x.pt bash baseline/scripts/train_rtdetr.sh
#   GPUS=0,1,2,3 bash baseline/scripts/train_rtdetr.sh          # 4 GPUs

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(dirname "$SCRIPT_DIR")"
TOOLKIT_DIR="$(dirname "$BASELINE_DIR")"

MODEL="${MODEL:-rtdetr-l.pt}"
GPUS="${GPUS:-0,1,2,3,4,5,6}"
NUM_GPUS=$(echo "$GPUS" | tr ',' '\n' | wc -l)
DATA_ROOT="${DATA_ROOT:-/path/to/dataset/build_output_v3}"
EPOCHS="${EPOCHS:-100}"
# RT-DETR 显存占用更大：3090 24G 上约 4/GPU，8 GPU → 32
BATCH="${BATCH:-$((NUM_GPUS * 4))}"

echo "Model    : $MODEL"
echo "GPUs     : $GPUS  ($NUM_GPUS cards)"
echo "Batch    : $BATCH  (total)"
echo "Epochs   : $EPOCHS"
echo "Data     : $DATA_ROOT"

CUDA_VISIBLE_DEVICES=$GPUS \
python "$TOOLKIT_DIR/train_rtdetr.py" \
    --model     "$MODEL" \
    --data-root "$DATA_ROOT" \
    --epochs    "$EPOCHS" \
    --batch     "$BATCH" \
    --device    "$GPUS" \
    --workers   8 \
    --project   "runs/baseline_v3" \
    2>&1 | tee "runs/baseline_v3/train_rtdetr_$(date +%Y%m%d_%H%M%S).log"

echo "Done."
