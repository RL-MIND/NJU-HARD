#!/bin/bash
# 依次训练 yolov5s / yolov5m / yolov8n / yolov8m
# 任意模型失败不中止，结束后汇报结果。
#
# Usage:
#   bash baseline/scripts/train_all_yolo.sh
#   GPUS=0,1,2,3 bash baseline/scripts/train_all_yolo.sh
#   DATA_ROOT=/other/path EPOCHS=50 bash baseline/scripts/train_all_yolo.sh

set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(dirname "$SCRIPT_DIR")"
TOOLKIT_DIR="$(dirname "$BASELINE_DIR")"

GPUS="${GPUS:-0,1,2,3,4,5,6}"
NUM_GPUS=$(echo "$GPUS" | tr ',' '\n' | wc -l)
DATA_ROOT="${DATA_ROOT:-/path/to/dataset/build_output_v3}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-$((NUM_GPUS * 16))}"
PROJECT="runs/baseline_v3"

MODELS=(yolov5s.pt yolov5m.pt yolov8n.pt yolov8m.pt)

TOTAL=${#MODELS[@]}
START_TIME=$(date +%s)
declare -a SUCCEEDED=()
declare -a FAILED=()

mkdir -p "$PROJECT"

echo "=========================================="
echo " HRAD YOLO Sequential Train"
echo " Models : ${MODELS[*]}"
echo " GPUs   : $GPUS  ($NUM_GPUS cards)"
echo " Batch  : $BATCH  (total)"
echo " Epochs : $EPOCHS"
echo " Data   : $DATA_ROOT"
echo " Start  : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
echo ""

for i in "${!MODELS[@]}"; do
    MODEL="${MODELS[$i]}"
    STEP=$((i + 1))
    STEM="${MODEL%.pt}"
    LOG="$PROJECT/train_${STEM}_$(date +%Y%m%d_%H%M%S).log"

    echo "------------------------------------------"
    echo " [$STEP/$TOTAL] $MODEL"
    echo " Time   : $(date '+%Y-%m-%d %H:%M:%S')"
    echo " Log    : $LOG"
    echo "------------------------------------------"

    if CUDA_VISIBLE_DEVICES=$GPUS \
       python "$TOOLKIT_DIR/train.py" \
           --model     "$MODEL" \
           --data-root "$DATA_ROOT" \
           --epochs    "$EPOCHS" \
           --batch     "$BATCH" \
           --device    "$GPUS" \
           --workers   8 \
           --project   "$PROJECT" \
           2>&1 | tee "$LOG"; then
        echo " [$STEP/$TOTAL] $MODEL — DONE  ($(date '+%H:%M:%S'))"
        SUCCEEDED+=("$MODEL")
    else
        echo " [$STEP/$TOTAL] $MODEL — FAILED  ($(date '+%H:%M:%S'))"
        FAILED+=("$MODEL")
    fi
    echo ""
done

END_TIME=$(date +%s)
ELAPSED=$(( (END_TIME - START_TIME) / 60 ))

echo "=========================================="
echo " Summary"
echo " Total elapsed : ${ELAPSED} min"
echo " End           : $(date '+%Y-%m-%d %H:%M:%S')"
echo "------------------------------------------"
echo " Succeeded (${#SUCCEEDED[@]}/${TOTAL}):"
for m in "${SUCCEEDED[@]}"; do echo "   [OK]   $m"; done
echo " Failed    (${#FAILED[@]}/${TOTAL}):"
for m in "${FAILED[@]}"; do echo "   [FAIL] $m"; done
echo "=========================================="
