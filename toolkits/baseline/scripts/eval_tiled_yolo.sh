#!/bin/bash
# eval_tiled_yolo.sh — Evaluate YOLO model using the CPU tiled pipeline
#
# ═══════════════════════════════════════════════════════════════
#  MODIFY THIS LINE TO SWITCH MODEL
# ═══════════════════════════════════════════════════════════════
MODEL=""       # path to .pt weights, e.g. runs/yolo/best.pt
# ═══════════════════════════════════════════════════════════════
#
# Usage:
#   bash baseline/scripts/eval_tiled_yolo.sh
#   bash baseline/scripts/eval_tiled_yolo.sh --model runs/yolo/best.pt
#
# Outputs a JSON report to runs/baseline/eval_results/ (compatible with compare.py).
# Same frontend as eval_tiled.py — use for apples-to-apples comparison with mmdet.

set -e

# 指定使用的 GPU
export CUDA_VISIBLE_DEVICES=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(dirname "$SCRIPT_DIR")"
DATASET_ROOT="${DATASET_ROOT:-/path/to/dataset}"
EVAL_DIR="runs/baseline/eval_results"

OVERLAP=100
SCORE_THR=0.25
NMS_IOU=0.45
BATCH=16
DEVICE="cuda:0"

# ── Parse CLI arguments ───────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)        MODEL="$2";        shift 2 ;;
        --dataset-root) DATASET_ROOT="$2"; shift 2 ;;
        --overlap)      OVERLAP="$2";      shift 2 ;;
        --score-thr)    SCORE_THR="$2";    shift 2 ;;
        --nms-iou)      NMS_IOU="$2";      shift 2 ;;
        --batch-size)   BATCH="$2";        shift 2 ;;
        --device)       DEVICE="$2";       shift 2 ;;
        *) echo "[ERROR] Unknown argument: $1"; exit 1 ;;
    esac
done

if [ -z "$MODEL" ]; then
    echo "[ERROR] Specify --model <best.pt>"
    exit 1
fi

mkdir -p "$EVAL_DIR"

echo "============================================================"
echo "  Pipeline     : CPU tiled (cv2 + sliding-window + YOLO.predict)"
echo "  Model        : $MODEL"
echo "  Dataset root : $DATASET_ROOT"
echo "  Output dir   : $EVAL_DIR"
echo "============================================================"

python "$BASELINE_DIR/eval_tiled_yolo.py" \
    --model         "$MODEL" \
    --dataset-root  "$DATASET_ROOT" \
    --output        "$EVAL_DIR" \
    --overlap       $OVERLAP \
    --score-thr     $SCORE_THR \
    --nms-iou       $NMS_IOU \
    --batch-size    $BATCH \
    --device        $DEVICE
