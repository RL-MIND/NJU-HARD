#!/bin/bash
# eval_all_mmdet_report.sh
# 依次评测 runs/baseline_v3/test_weights/ 下的所有 mmdet 权重，
# 全部完成后自动生成 Excel 报告。
#
# 权重命名约定：{model_name}_best_coco_bbox_mAP_epoch_*.pth
# 对应配置文件：baseline/configs/{model_name}.py
#
# Usage:
#   bash baseline/scripts/eval_all_mmdet_report.sh
#   DEVICE=cuda:1 bash baseline/scripts/eval_all_mmdet_report.sh
#   DATASET_ROOT=/other/path bash baseline/scripts/eval_all_mmdet_report.sh

set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(dirname "$SCRIPT_DIR")"

DATASET_ROOT="${DATASET_ROOT:-/path/to/dataset}"
WEIGHTS_DIR="${WEIGHTS_DIR:-runs/baseline_v3/test_weights}"
EVAL_DIR="runs/baseline_v3/eval_results_mmdet"
DEVICE="${DEVICE:-cuda:0}"
SCORE_THR=0.25
NMS_IOU=0.45
OVERLAP=100
BATCH=16

# centernet 需要从 BASELINE_DIR 导入 centernet_utils.py
export PYTHONPATH="$BASELINE_DIR:$PYTHONPATH"

mkdir -p "$EVAL_DIR"

declare -a SUCCEEDED=()
declare -a FAILED=()
START_TIME=$(date +%s)

# 收集所有 pth 文件
WEIGHT_FILES=("$WEIGHTS_DIR"/*.pth)
TOTAL=${#WEIGHT_FILES[@]}

echo "=========================================="
echo " HRAD MMDet Batch Evaluation"
echo " Weights dir : $WEIGHTS_DIR"
echo " Device      : $DEVICE"
echo " Output      : $EVAL_DIR"
echo " Start       : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
echo ""

STEP=0
for WEIGHTS in "${WEIGHT_FILES[@]}"; do
    STEP=$((STEP + 1))
    BASENAME=$(basename "$WEIGHTS")

    # 从文件名提取模型名：cascade_rcnn_best_coco... → cascade_rcnn
    MODEL_NAME="${BASENAME%%_best_*}"
    CFG="$BASELINE_DIR/configs/${MODEL_NAME}.py"
    LOG="$EVAL_DIR/eval_${MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log"

    echo "------------------------------------------"
    echo " [$STEP/$TOTAL] $MODEL_NAME"
    echo " Weights : $WEIGHTS"
    echo " Config  : $CFG"
    echo " Time    : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "------------------------------------------"

    if [ ! -f "$CFG" ]; then
        echo "  [SKIP] Config not found: $CFG"
        FAILED+=("$MODEL_NAME (config not found)")
        echo ""
        continue
    fi

    if python -u "$BASELINE_DIR/eval_tiled.py" \
            --config        "$CFG" \
            --ckpt          "$WEIGHTS" \
            --dataset-root  "$DATASET_ROOT" \
            --output        "$EVAL_DIR" \
            --score-thr     $SCORE_THR \
            --nms-iou       $NMS_IOU \
            --overlap       $OVERLAP \
            --batch-size    $BATCH \
            --device        $DEVICE \
            2>&1 | tee "$LOG"; then
        echo " [$STEP/$TOTAL] $MODEL_NAME — DONE  ($(date '+%H:%M:%S'))"
        SUCCEEDED+=("$MODEL_NAME")
    else
        echo " [$STEP/$TOTAL] $MODEL_NAME — FAILED  ($(date '+%H:%M:%S'))"
        FAILED+=("$MODEL_NAME")
    fi
    echo ""
done

# ── 生成 Excel 报告 ──────────────────────────────────────────────────────────
XLSX="$EVAL_DIR/mmdet_eval_report_$(date +%Y%m%d_%H%M%S).xlsx"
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
