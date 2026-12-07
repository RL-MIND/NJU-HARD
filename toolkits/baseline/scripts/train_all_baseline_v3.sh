#!/bin/bash
# train_all_baseline_v3.sh
# ========================
# 依次运行所有 baseline 训练任务（cascade_rcnn / dino / faster_rcnn / retinanet）。
# 任意一个失败则中止，并打印失败信息。
#
# Usage:
#   bash baseline/scripts/train_all_baseline_v3.sh
#   GPUS=0,1,2,3 bash baseline/scripts/train_all_baseline_v3.sh
#   DATA_ROOT=/other/path GPUS=0 bash baseline/scripts/train_all_baseline_v3.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODELS=(
    "cascade_rcnn"
    "dino"
    "faster_rcnn"
    "retinanet"
)

TOTAL=${#MODELS[@]}
START_TIME=$(date +%s)

declare -a SUCCEEDED=()
declare -a FAILED=()

echo "=========================================="
echo " HRAD Baseline v3 — Sequential Train"
echo " Models : ${MODELS[*]}"
echo " GPUs   : ${GPUS:-0,1,2,3,4,5,6,7}"
echo " Start  : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
echo ""

for i in "${!MODELS[@]}"; do
    MODEL="${MODELS[$i]}"
    STEP=$((i + 1))
    SCRIPT="$SCRIPT_DIR/train_${MODEL}.sh"

    echo "------------------------------------------"
    echo " [$STEP/$TOTAL] $MODEL"
    echo " Script : $SCRIPT"
    echo " Time   : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "------------------------------------------"

    if [ ! -f "$SCRIPT" ]; then
        echo "[SKIP] Script not found: $SCRIPT"
        FAILED+=("$MODEL (script not found)")
        continue
    fi

    if bash "$SCRIPT"; then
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
echo " Total elapsed: ${ELAPSED} min"
echo " End   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "------------------------------------------"
echo " Succeeded (${#SUCCEEDED[@]}/${TOTAL}):"
for m in "${SUCCEEDED[@]}"; do echo "   [OK]   $m"; done
echo " Failed    (${#FAILED[@]}/${TOTAL}):"
for m in "${FAILED[@]}";    do echo "   [FAIL] $m"; done
echo "=========================================="
