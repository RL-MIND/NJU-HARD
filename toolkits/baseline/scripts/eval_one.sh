#!/bin/bash
# eval_one.sh — Evaluate a single baseline model on the full-resolution test set
#
# ═══════════════════════════════════════════════════════════════
#  MODIFY THESE TWO LINES TO SWITCH MODEL / CHECKPOINT
# ═══════════════════════════════════════════════════════════════
MODEL="faster_rcnn"          # faster_rcnn | cascade_rcnn | retinanet | centernet
CKPT=""                      # leave empty to auto-detect best/last checkpoint
# ═══════════════════════════════════════════════════════════════
#
# Usage:
#   bash baseline/scripts/eval_one.sh
#   bash baseline/scripts/eval_one.sh --model retinanet
#   bash baseline/scripts/eval_one.sh --model cascade_rcnn --ckpt /path/to/epoch_12.pth
#   bash baseline/scripts/eval_one.sh --mmdet-large-image   # use mmdet large-image pipeline
#
# Outputs a JSON report to runs/baseline/eval_results/ (compatible with compare.py).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(dirname "$SCRIPT_DIR")"
# centernet_utils.py 需要从 BASELINE_DIR 导入（与 train_centernet.sh 一致）
export PYTHONPATH="$BASELINE_DIR:$PYTHONPATH"
DATASET_ROOT="${DATASET_ROOT:-/path/to/dataset}"
WORK_DIR_ROOT="runs/baseline"
EVAL_DIR="$WORK_DIR_ROOT/eval_results"

DEVICE="cuda:0"
SCORE_THR=0.25
OVERLAP=100              # pixels  (eval_tiled.py)
OVERLAP_RATIO=0.15       # ratio   (eval_mmdet_large_image.py)
NMS_IOU=0.45
BATCH=16
USE_MMDET_LARGE_IMAGE=0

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

# ── Parse CLI arguments ───────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)             MODEL="$2";  shift 2 ;;
        --ckpt)              CKPT="$2";   shift 2 ;;
        --dataset-root)      DATASET_ROOT="$2"; shift 2 ;;
        --device)            DEVICE="$2"; shift 2 ;;
        --score-thr)         SCORE_THR="$2"; shift 2 ;;
        --nms-iou)           NMS_IOU="$2";   shift 2 ;;
        --overlap)           OVERLAP="$2";   shift 2 ;;
        --overlap-ratio)     OVERLAP_RATIO="$2"; shift 2 ;;
        --batch-size)        BATCH="$2";  shift 2 ;;
        --mmdet-large-image) USE_MMDET_LARGE_IMAGE=1; shift ;;
        *) echo "[ERROR] Unknown argument: $1"; exit 1 ;;
    esac
done

# ── Resolve checkpoint ────────────────────────────────────────────────────────
if [ -z "$CKPT" ]; then
    CKPT=$(ls -t "$WORK_DIR_ROOT/$MODEL/best_coco_bbox_mAP_epoch_"*.pth 2>/dev/null | head -1 \
        || ls -t "$WORK_DIR_ROOT/$MODEL/"*.pth 2>/dev/null | head -1 || true)
fi

if [ -z "$CKPT" ]; then
    echo "[ERROR] No checkpoint found for '$MODEL' in $WORK_DIR_ROOT/$MODEL/"
    echo "        Pass one explicitly with --ckpt /path/to/epoch_N.pth"
    exit 1
fi

CFG="$BASELINE_DIR/configs/${MODEL}.py"
if [ ! -f "$CFG" ]; then
    echo "[ERROR] Config not found: $CFG"
    exit 1
fi

mkdir -p "$EVAL_DIR"

echo "============================================================"
if [ $USE_MMDET_LARGE_IMAGE -eq 1 ]; then
    echo "  Pipeline     : mmdet large-image (SAHI + merge_results_by_nms)"
else
    echo "  Pipeline     : tiled (custom sliding-window)"
fi
echo "  Model        : $MODEL"
echo "  Config       : $CFG"
echo "  Checkpoint   : $CKPT"
echo "  Dataset root : $DATASET_ROOT"
echo "  Output dir   : $EVAL_DIR"
echo "============================================================"

# ── Run evaluation ────────────────────────────────────────────────────────────
if [ $USE_MMDET_LARGE_IMAGE -eq 1 ]; then
    python "$BASELINE_DIR/eval_mmdet_large_image.py" \
        --config              "$CFG" \
        --ckpt                "$CKPT" \
        --dataset-root        "$DATASET_ROOT" \
        --scenes              "${SCENES[@]}" \
        --output              "$EVAL_DIR" \
        --score-thr           $SCORE_THR \
        --merge-iou-thr       $NMS_IOU \
        --patch-overlap-ratio $OVERLAP_RATIO \
        --batch-size          $BATCH \
        --device              $DEVICE
else
    python "$BASELINE_DIR/eval_tiled.py" \
        --config        "$CFG" \
        --ckpt          "$CKPT" \
        --dataset-root  "$DATASET_ROOT" \
        --scenes        "${SCENES[@]}" \
        --output        "$EVAL_DIR" \
        --score-thr     $SCORE_THR \
        --nms-iou       $NMS_IOU \
        --overlap       $OVERLAP \
        --batch-size    $BATCH \
        --device        $DEVICE
fi
