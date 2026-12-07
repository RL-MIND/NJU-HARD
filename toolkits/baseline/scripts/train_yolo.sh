#!/bin/bash
# Train YOLO on HRAD (build_output_v2)
#
# Usage:
#   bash baseline/scripts/train_yolo.sh                     # yolov10m, 8 GPUs
#   MODEL=yolov10l.pt bash baseline/scripts/train_yolo.sh
#   GPUS=0,1,2,3 bash baseline/scripts/train_yolo.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(dirname "$SCRIPT_DIR")"
TOOLKIT_DIR="$(dirname "$BASELINE_DIR")"

MODEL="${MODEL:-yolov8m.pt}"
GPUS="${GPUS:-0,1,2,3,4,5,6}"
NUM_GPUS=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# CUDA_VISIBLE_DEVICES=$GPUS 会把选中的物理卡重映射为逻辑 0..N-1，
# 所以 --device 必须用重映射后的 0-based 序号，否则传非 0 起始的物理卡号
# （如 GPUS=4,5,6）会 "invalid device ordinal"。
# 0 起始的连续列表（如 0,1,2,3）此值恰等于原 GPUS，对既有用法零影响。
DEVICE_IDS=$(seq -s, 0 $((NUM_GPUS - 1)))
DATA_ROOT="${DATA_ROOT:-/path/to/dataset/build_output_v3}"
EPOCHS="${EPOCHS:-100}"
# 总 batch：yolov8m 在 3090 上 640px 约 16/GPU，8 GPU → 128
BATCH="${BATCH:-$((NUM_GPUS * 16))}"

echo "Model    : $MODEL"
echo "GPUs     : $GPUS  ($NUM_GPUS cards)  →  逻辑 device: $DEVICE_IDS"
echo "Batch    : $BATCH  (total)"
echo "Epochs   : $EPOCHS"
echo "Data     : $DATA_ROOT"

# -u / PYTHONUNBUFFERED=1：stdout 经 `| tee` 管道时 python 默认整块缓冲，
# 会让启动阶段（下载权重 / 扫描标签 / DDP 初始化）长时间没输出，像卡住。
# 关掉缓冲后日志实时刷出；PYTHONUNBUFFERED 也会被 DDP 子进程继承。
CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 \
python -u "$TOOLKIT_DIR/train.py" \
    --model     "$MODEL" \
    --data-root "$DATA_ROOT" \
    --epochs    "$EPOCHS" \
    --batch     "$BATCH" \
    --device    "$DEVICE_IDS" \
    --workers   8 \
    --project   "runs/baseline_v3" \
    2>&1 | tee "runs/baseline_v3/train_yolo_$(date +%Y%m%d_%H%M%S).log"

echo "Done."
