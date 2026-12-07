#!/bin/bash
# eval_all.sh — Tiled evaluation of all 4 baseline models + comparison
#
# Usage:
#   bash baseline/scripts/eval_all.sh
#   bash baseline/scripts/eval_all.sh --yolov8-result path/to/yolov8.json
#
# Outputs per-model JSON reports to runs/baseline/eval_results/,
# then calls compare.py to print a unified comparison table.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(dirname "$SCRIPT_DIR")"
# centernet_utils.py 需要从 BASELINE_DIR 导入（与 train_centernet.sh 一致）
export PYTHONPATH="$BASELINE_DIR:$PYTHONPATH"
DATASET_ROOT="${DATASET_ROOT:-/path/to/dataset}"
WORK_DIR_ROOT="runs/baseline_v3"
EVAL_DIR="$WORK_DIR_ROOT/eval_results"

mkdir -p "$EVAL_DIR"

DEVICE="cuda:0"
SCORE_THR=0.25
NMS_IOU=0.45
OVERLAP=100
BATCH=16

# test 集场景（v2 划分方案）
# UAV-Base-1.14-full: 场景 4, 6
# SceneC:        场景 2, 3, 4
SCENES=(
    UAV-Base-1.14-full/4
    UAV-Base-1.14-full/6
    SceneC/2
    SceneC/3
    SceneC/4
)

CONFIGS=(
    "faster_rcnn"
    "cascade_rcnn"
    "retinanet"
#    "centernet"
    "dino"
)

echo "============================================================"
echo "  HRAD Baseline Evaluation (tiled, full-res test set)"
echo "  Dataset root : $DATASET_ROOT"
echo "  Output dir   : $EVAL_DIR"
echo "============================================================"

RESULT_FILES=()

for MODEL in "${CONFIGS[@]}"; do
    CFG="$BASELINE_DIR/configs/${MODEL}.py"
    # Prefer best_coco_bbox_mAP checkpoint; search both root and timestamped subdirs
    CKPT_RESOLVED=$(find "$WORK_DIR_ROOT/$MODEL" -name "best_coco_bbox_mAP_*.pth" 2>/dev/null \
                    | xargs ls -t 2>/dev/null | head -1)
    # Fall back to any .pth if best not found
    if [ -z "$CKPT_RESOLVED" ]; then
        CKPT_RESOLVED=$(find "$WORK_DIR_ROOT/$MODEL" -name "*.pth" 2>/dev/null \
                        | xargs ls -t 2>/dev/null | head -1)
    fi

    if [ -z "$CKPT_RESOLVED" ]; then
        echo "  [SKIP] No checkpoint found for $MODEL in $WORK_DIR_ROOT/$MODEL/"
        continue
    fi

    echo ""
    echo "  Evaluating: $MODEL"
    echo "  Checkpoint: $CKPT_RESOLVED"

    python "$BASELINE_DIR/eval_tiled.py" \
        --config        "$CFG" \
        --ckpt          "$CKPT_RESOLVED" \
        --dataset-root  "$DATASET_ROOT" \
        --scenes        "${SCENES[@]}" \
        --output        "$EVAL_DIR" \
        --score-thr     $SCORE_THR \
        --nms-iou       $NMS_IOU \
        --overlap       $OVERLAP \
        --batch-size    $BATCH \
        --device        $DEVICE

    # Find the newest json in eval_dir matching this model
    LATEST=$(ls -t "$EVAL_DIR/${MODEL}_"*.json 2>/dev/null | head -1)
    if [ -n "$LATEST" ]; then
        RESULT_FILES+=("$LATEST")
    fi
done

# ── Comparison ───────────────────────────────────────────────────────────────
if [ ${#RESULT_FILES[@]} -gt 0 ]; then
    # Prepend YOLOv8 result if provided
    YOLOV8_JSON="${YOLOV8_RESULT:-}"
    if [ -n "$YOLOV8_JSON" ] && [ -f "$YOLOV8_JSON" ]; then
        ALL_RESULTS=("$YOLOV8_JSON" "${RESULT_FILES[@]}")
    else
        ALL_RESULTS=("${RESULT_FILES[@]}")
    fi

    echo ""
    echo "============================================================"
    python "$BASELINE_DIR/compare.py" "${ALL_RESULTS[@]}" \
        --csv "$EVAL_DIR/comparison.csv"
    echo "============================================================"
fi
