#!/bin/bash
# train_detector.sh — 训练一个新的 YOLO 系列检测器（只训练，不做实验）
# =============================================================================
# 训练完自动把 best.pt 复制到 run_new_detector.sh 约定的权重路径：
#   $TOOLKITS_ROOT/runs/baseline_v3/test_weights/<DETECTOR>.pt
# 之后直接：DETECTOR=<DETECTOR> bash pipeline/streaming_hota/run_new_detector.sh 跑实验。
#
# 用法（DATA 必填，指向你的数据集 yaml）：
#   DETECTOR=yolo11n DATA=/path/to/project/toolkits/build_output_v3/dataset.yaml \
#     GPU=5 bash pipeline/streaming_hota/train_detector.sh
#
#   # 可覆盖：MODEL（起始权重/架构）、EPOCHS、IMGSZ、BATCH、EXTRA（透传给 yolo）
#   DETECTOR=yolo11m MODEL=yolo11m.pt EPOCHS=150 IMGSZ=640 BATCH=16 DATA=... bash ...
#
# 注：本脚本用 Ultralytics `yolo detect train`。若你的训练是自定义 python 脚本，
# 只需把下面 “训练核心命令” 换成你的命令，并保证产物是
#   $PROJECT/$NAME/weights/best.pt。

set -euo pipefail

DETECTOR="${DETECTOR:?必须指定 DETECTOR，例如 DETECTOR=yolo11n}"
DATA="${DATA:?必须指定 DATA（数据集 yaml 路径），例如 DATA=.../build_output_v3/dataset.yaml}"

GPU="${GPU:-5}"
MODEL="${MODEL:-${DETECTOR}.pt}"       # 起始权重：默认用同名预训练（ultralytics 会自动下载）
EPOCHS="${EPOCHS:-100}"
IMGSZ="${IMGSZ:-640}"
BATCH="${BATCH:-16}"
EXTRA="${EXTRA:-}"                       # 额外透传参数，如 "patience=30 optimizer=AdamW"

BASELINE_ROOT="${BASELINE_ROOT:-/path/to/project/OT_track_baseline}"
TOOLKITS_ROOT="${TOOLKITS_ROOT:-/path/to/project/toolkits}"

PROJECT="$TOOLKITS_ROOT/runs/baseline_v3"       # 与 test_weights 同父目录
NAME="${DETECTOR}_train"
WEIGHTS_DST="$PROJECT/test_weights/${DETECTOR}.pt"
BEST="$PROJECT/$NAME/weights/best.pt"

mkdir -p "$PROJECT/test_weights"

echo "================================================================"
echo "  训练 YOLO 检测器"
echo "  DETECTOR : $DETECTOR"
echo "  起始权重 : $MODEL"
echo "  数据     : $DATA"
echo "  轮数/尺寸/批: $EPOCHS / $IMGSZ / $BATCH"
echo "  GPU      : $GPU"
echo "  输出     : $PROJECT/$NAME/  →  best.pt 复制到 $WEIGHTS_DST"
echo "  Start    : $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

# ── 训练核心命令（自定义流程就替换这一段）───────────────────────────────────────
CUDA_VISIBLE_DEVICES=$GPU yolo detect train \
    model="$MODEL" \
    data="$DATA" \
    epochs="$EPOCHS" \
    imgsz="$IMGSZ" \
    batch="$BATCH" \
    device=0 \
    project="$PROJECT" \
    name="$NAME" \
    exist_ok=True \
    $EXTRA

# ── 落地权重到实验约定路径 ─────────────────────────────────────────────────────
if [ ! -f "$BEST" ]; then
    echo "[ERROR] 训练结束但找不到 best.pt: $BEST"
    exit 1
fi
cp -f "$BEST" "$WEIGHTS_DST"

echo ""
echo "================================================================"
echo "  ✓ 训练完成"
echo "    best.pt : $BEST"
echo "    已复制到: $WEIGHTS_DST"
echo "  下一步："
echo "    DETECTOR=$DETECTOR bash pipeline/streaming_hota/run_new_detector.sh"
echo "  End : $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"
