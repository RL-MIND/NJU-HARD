#!/bin/bash
# eval_all_yolo_report.sh
# 依次评测 yolov5s / yolov5m / yolov8n / yolov8m / rtdetr-l，
# 全部完成后自动生成 Excel 报告。
#
# Usage:
#   bash baseline/scripts/eval_all_yolo_report.sh
#   DEVICE=cuda:1 bash baseline/scripts/eval_all_yolo_report.sh
#   DATASET_ROOT=/other/path bash baseline/scripts/eval_all_yolo_report.sh

set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(dirname "$SCRIPT_DIR")"

DATASET_ROOT="${DATASET_ROOT:-/path/to/dataset}"
RUNS_ROOT="${RUNS_ROOT:-/path/to/project/HRAD-Dataset/toolkits/runs/detect/runs/baseline_v3}"
EVAL_DIR="runs/baseline_v3/eval_results_yolo"
DEVICE="${DEVICE:-cuda:0}"
OVERLAP=100
SCORE_THR=0.25
NMS_IOU=0.45
BATCH=16

# 模型列表：runs_root 子目录名（去掉 hrad- 前缀即为模型标签）
MODELS=(
    hrad-yolov5s
    hrad-yolov5m
    hrad-yolov8n
    hrad-yolov8m
    hrad-rtdetr-l
)

TOTAL=${#MODELS[@]}
START_TIME=$(date +%s)
declare -a SUCCEEDED=()
declare -a FAILED=()

mkdir -p "$EVAL_DIR"

echo "=========================================="
echo " HRAD YOLO Batch Evaluation"
echo " Models  : ${MODELS[*]}"
echo " Device  : $DEVICE"
echo " Output  : $EVAL_DIR"
echo " Start   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
echo ""

for i in "${!MODELS[@]}"; do
    RUN_NAME="${MODELS[$i]}"
    STEP=$((i + 1))
    WEIGHTS="$RUNS_ROOT/$RUN_NAME/weights/best.pt"
    LOG="$EVAL_DIR/eval_${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log"

    echo "------------------------------------------"
    echo " [$STEP/$TOTAL] $RUN_NAME"
    echo " Weights: $WEIGHTS"
    echo " Time   : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "------------------------------------------"

    if [ ! -f "$WEIGHTS" ]; then
        echo "  [SKIP] Weights not found: $WEIGHTS"
        FAILED+=("$RUN_NAME (not found)")
        echo ""
        continue
    fi

    if python -u "$BASELINE_DIR/eval_tiled_yolo.py" \
            --model         "$WEIGHTS" \
            --dataset-root  "$DATASET_ROOT" \
            --output        "$EVAL_DIR" \
            --overlap       $OVERLAP \
            --score-thr     $SCORE_THR \
            --nms-iou       $NMS_IOU \
            --batch-size    $BATCH \
            --device        $DEVICE \
            2>&1 | tee "$LOG"; then
        echo " [$STEP/$TOTAL] $RUN_NAME — DONE  ($(date '+%H:%M:%S'))"
        SUCCEEDED+=("$RUN_NAME")
    else
        echo " [$STEP/$TOTAL] $RUN_NAME — FAILED  ($(date '+%H:%M:%S'))"
        FAILED+=("$RUN_NAME")
    fi
    echo ""
done

# ── 生成 Excel 报告 ──────────────────────────────────────────────────────────
XLSX="$EVAL_DIR/yolo_eval_report_$(date +%Y%m%d_%H%M%S).xlsx"
echo "Generating Excel report -> $XLSX"
python -u "$BASELINE_DIR/make_eval_excel.py" \
    --json-dir "$EVAL_DIR" \
    --output   "$XLSX"

# ── 汇总 ────────────────────────────────────────────────────────────────────
END_TIME=$(date +%s)
ELAPSED=$(( (END_TIME - START_TIME) / 60 ))

echo ""
echo "=========================================="
echo " Summary"
echo " Elapsed : ${ELAPSED} min"
echo " End     : $(date '+%Y-%m-%d %H:%M:%S')"
echo " Excel   : $XLSX"
echo "------------------------------------------"
echo " Succeeded (${#SUCCEEDED[@]}/${TOTAL}):"
for m in "${SUCCEEDED[@]}"; do echo "   [OK]   $m"; done
echo " Failed    (${#FAILED[@]}/${TOTAL}):"
for m in "${FAILED[@]}"; do echo "   [FAIL] $m"; done
echo "=========================================="
