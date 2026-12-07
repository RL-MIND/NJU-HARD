#!/bin/bash
# eval_yolo.sh — Evaluate YOLO model using the GPU pipeline (single_image_inference)
#
# ═══════════════════════════════════════════════════════════════
#  MODIFY THESE LINES TO SWITCH MODEL / WEIGHTS
# ═══════════════════════════════════════════════════════════════
MODEL=""       # path to .pt weights, e.g. runs/yolo/best.pt
ENGINE=""      # path to .engine (TRT), leave empty to use Torch mode
# ═══════════════════════════════════════════════════════════════
#
# Usage:
#   bash baseline/scripts/eval_yolo.sh
#   bash baseline/scripts/eval_yolo.sh --model runs/yolo/best.pt
#   bash baseline/scripts/eval_yolo.sh --engine runs/yolo/model.engine --fp16
#
# Outputs a JSON report to runs/baseline/eval_results/ (compatible with compare.py).

set -e

# 指定使用的 GPU，0 = 第一张，1 = 第二张，以此类推
export CUDA_VISIBLE_DEVICES=1

# Reduce CUDA allocator fragmentation (large reserved vs allocated gap → OOM)
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(dirname "$SCRIPT_DIR")"
DATASET_ROOT="${DATASET_ROOT:-/path/to/dataset}"
EVAL_DIR="runs/baseline/eval_results"

OVERLAP=100
CONF=0.25
NMS_IOU=0.45
BATCH=32
FP16=0

# ── Parse CLI arguments ───────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)        MODEL="$2";        shift 2 ;;
        --engine)       ENGINE="$2";       shift 2 ;;
        --dataset-root) DATASET_ROOT="$2"; shift 2 ;;
        --overlap)      OVERLAP="$2";      shift 2 ;;
        --conf)         CONF="$2";         shift 2 ;;
        --nms-iou)      NMS_IOU="$2";      shift 2 ;;
        --batch-size)   BATCH="$2";        shift 2 ;;
        --fp16)         FP16=1;            shift   ;;
        *) echo "[ERROR] Unknown argument: $1"; exit 1 ;;
    esac
done

# ── Validate ──────────────────────────────────────────────────────────────────
if [ -z "$MODEL" ] && [ -z "$ENGINE" ]; then
    echo "[ERROR] Specify --model <best.pt> or --engine <model.engine>"
    exit 1
fi

mkdir -p "$EVAL_DIR"

echo "============================================================"
echo "  Pipeline     : GPU pipeline (nvJPEG + CUDA tiling + GPU NMS)"
if [ -n "$ENGINE" ]; then
    echo "  Mode         : TensorRT"
    echo "  Engine       : $ENGINE"
else
    echo "  Mode         : Torch/Ultralytics"
    echo "  Model        : $MODEL"
fi
echo "  Dataset root : $DATASET_ROOT"
echo "  Output dir   : $EVAL_DIR"
echo "============================================================"

# ── Run evaluation ────────────────────────────────────────────────────────────
EXTRA_ARGS=""
[ $FP16 -eq 1 ] && EXTRA_ARGS="--fp16"

if [ -n "$ENGINE" ]; then
    python "$BASELINE_DIR/eval_gpu_pipeline.py" \
        --engine        "$ENGINE" \
        --dataset-root  "$DATASET_ROOT" \
        --output        "$EVAL_DIR" \
        --overlap       $OVERLAP \
        --conf          $CONF \
        --nms-iou       $NMS_IOU \
        --batch-size    $BATCH \
        $EXTRA_ARGS
else
    python "$BASELINE_DIR/eval_gpu_pipeline.py" \
        --model         "$MODEL" \
        --dataset-root  "$DATASET_ROOT" \
        --output        "$EVAL_DIR" \
        --overlap       $OVERLAP \
        --conf          $CONF \
        --nms-iou       $NMS_IOU \
        --batch-size    $BATCH \
        $EXTRA_ARGS
fi
