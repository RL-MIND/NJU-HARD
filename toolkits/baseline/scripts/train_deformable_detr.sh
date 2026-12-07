#!/bin/bash
# Train Deformable DETR R50 on HRAD
#
# Usage:
#   bash baseline/scripts/train_deformable_detr.sh
#   GPUS=1,2,3,4,5,6,7 bash baseline/scripts/train_deformable_detr.sh
#
# Requires mmdetection cloned at $MMDET_ROOT (default: baseline/mmdetection).
# COCO pretrained checkpoint must exist at:
#   baseline/checkpoints/deformable-detr_r50_16xb2-50e_coco_20221029_210934-6bc7d21b.pth
# See README Step 0 for setup instructions.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(dirname "$SCRIPT_DIR")"

GPUS="${GPUS:-0,1,2,3,4,5,6}"
NUM_GPUS=$(echo "$GPUS" | tr ',' '\n' | wc -l)
DATA_ROOT="${DATA_ROOT:-/path/to/dataset/build_output_v3}"
MMDET_ROOT="${MMDET_ROOT:-/path/to/project/HRAD-Dataset/toolkits/baseline/mmdetection}"
TRAIN_PY="$MMDET_ROOT/tools/train.py"

CFG="$BASELINE_DIR/configs/deformable_detr.py"
RUN_TS=$(date +%Y%m%d_%H%M%S)
WORK_DIR="runs/baseline_v3/deformable_detr/$RUN_TS"

if [ ! -f "$TRAIN_PY" ]; then
    echo "[ERROR] tools/train.py not found at $TRAIN_PY"
    echo "        Clone mmdetection first: git clone https://github.com/open-mmlab/mmdetection.git $MMDET_ROOT"
    exit 1
fi

echo "Model    : Deformable DETR R50"
echo "Config   : $CFG"
echo "GPUs     : $GPUS  ($NUM_GPUS cards)"
echo "Work dir : $WORK_DIR"
echo "Train py : $TRAIN_PY"

mkdir -p "$WORK_DIR"

if [ "$NUM_GPUS" -gt 1 ]; then
    CUDA_VISIBLE_DEVICES=$GPUS \
    MASTER_PORT="${MASTER_PORT:-$(shuf -i 20000-29999 -n 1)}"
    torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
        "$TRAIN_PY" "$CFG" \
        --work-dir "$WORK_DIR" \
        --cfg-options \
            "train_dataloader.dataset.data_root=$DATA_ROOT/" \
            "val_dataloader.dataset.data_root=$DATA_ROOT/" \
            "val_evaluator.ann_file=$DATA_ROOT/annotations/instances_val.json" \
            "test_evaluator.ann_file=$DATA_ROOT/annotations/instances_val.json" \
        --launcher pytorch \
        2>&1 | tee "$WORK_DIR/train.log"
else
    CUDA_VISIBLE_DEVICES=$GPUS \
    python "$TRAIN_PY" "$CFG" \
        --work-dir "$WORK_DIR" \
        --cfg-options \
            "train_dataloader.dataset.data_root=$DATA_ROOT/" \
            "val_dataloader.dataset.data_root=$DATA_ROOT/" \
            "val_evaluator.ann_file=$DATA_ROOT/annotations/instances_val.json" \
            "test_evaluator.ann_file=$DATA_ROOT/annotations/instances_val.json" \
        2>&1 | tee "$WORK_DIR/train.log"
fi

echo "Done -> $WORK_DIR"
