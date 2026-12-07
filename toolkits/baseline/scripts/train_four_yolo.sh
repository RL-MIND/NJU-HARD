#!/bin/bash
# train_four_yolo.sh — 顺序训练 4 个 YOLO 模型（复用 train_yolo.sh），共用 GPU 4,5,6
# =============================================================================
# 一个接一个训练（不并行），每个模型用 GPUS 指定的 3 张卡做 DDP。训完自动把
#   runs/baseline_v3/hrad-<stem>/weights/best.pt
# 复制到实验流水线约定路径
#   runs/baseline_v3/test_weights/<stem>.pt
# 之后可直接：DETECTOR=<stem> bash <OT_track_baseline>/pipeline/streaming_hota/run_new_detector.sh
#
# ⚠️ 模型 id 命名（务必核对 MODELS 数组）：
#   · YOLO11 的 Ultralytics 官方 id 是 “yolo11n.pt / yolo11m.pt”（没有 v！），
#     不是 “yolov11n”。
#   · “yolov26” 这里按 “yolo26n.pt / yolo26m.pt” 猜；若 Ultralytics 无此内置权重，
#     请把对应项改成能被 YOLO() 加载的名字，或本地 .pt 的绝对路径。
#   MODELS 里既可以是可自动下载的官方 id，也可以是本地权重路径。
#
# 用法：
#   bash baseline/scripts/train_four_yolo.sh                 # GPU 4,5,6, 100 epoch
#   GPUS=4,5,6 EPOCHS=150 bash baseline/scripts/train_four_yolo.sh
#   MODELS_OVERRIDE="yolo11n.pt yolo11m.pt" bash ...          # 只训部分/自定义清单

set -uo pipefail   # 不用 -e：单个模型失败不中断后续模型

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"     # .../toolkits/baseline/scripts
TOOLKIT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"           # .../toolkits
TRAIN_YOLO="$SCRIPT_DIR/train_yolo.sh"

GPUS="${GPUS:-4,5,6}"
EPOCHS="${EPOCHS:-200}"
DATA_ROOT="${DATA_ROOT:-/path/to/dataset/build_output_v3}"
# 空 = 让 train_yolo.sh 用默认总 batch(NUM_GPUS*16)；大模型(l/x)显存吃紧时设小，如 BATCH=24
BATCH="${BATCH:-}"
PROJECT_DIR="$TOOLKIT_ROOT/runs/baseline_v3"
WEIGHTS_DST_DIR="$PROJECT_DIR/test_weights"

# 待训练模型（按顺序）；可用 MODELS_OVERRIDE="a.pt b.pt" 覆盖
if [ -n "${MODELS_OVERRIDE:-}" ]; then
    read -r -a MODELS <<< "$MODELS_OVERRIDE"
else
    MODELS=(
        "yolo11n.pt"
        "yolo11m.pt"
        "yolo26n.pt"
        "yolo26m.pt"
    )
fi

mkdir -p "$WEIGHTS_DST_DIR"
cd "$TOOLKIT_ROOT"   # 让 train_yolo.sh 的相对 --project runs/baseline_v3 落到 toolkits/ 下

START_ALL=$(date +%s)
echo "================================================================"
echo "  顺序训练 ${#MODELS[@]} 个 YOLO 模型"
echo "  模型顺序 : ${MODELS[*]}"
echo "  GPU      : $GPUS   Epochs: $EPOCHS"
echo "  数据     : $DATA_ROOT"
echo "  输出     : $PROJECT_DIR/hrad-<stem>/  →  best.pt 复制到 $WEIGHTS_DST_DIR/<stem>.pt"
echo "  Start    : $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

declare -a RESULTS
IDX=0
for MODEL in "${MODELS[@]}"; do
    IDX=$((IDX + 1))
    STEM="$(basename "$MODEL")"; STEM="${STEM%.*}"     # yolo11n.pt → yolo11n
    NAME="hrad-${STEM}"
    BEST="$PROJECT_DIR/$NAME/weights/best.pt"
    DST="$WEIGHTS_DST_DIR/${STEM}.pt"
    M_START=$(date +%s)

    echo ""
    echo "################################################################"
    echo "##  [$IDX/${#MODELS[@]}]  训练 $MODEL   (stem=$STEM)"
    echo "##  Start: $(date '+%H:%M:%S')"
    echo "################################################################"

    MODEL="$MODEL" GPUS="$GPUS" EPOCHS="$EPOCHS" DATA_ROOT="$DATA_ROOT" BATCH="$BATCH" \
        bash "$TRAIN_YOLO"
    RC=$?

    M_MIN=$(( ($(date +%s) - M_START) / 60 ))
    if [ "$RC" -eq 0 ] && [ -f "$BEST" ]; then
        cp -f "$BEST" "$DST"
        echo "##  [$IDX/${#MODELS[@]}] $MODEL 完成 (${M_MIN}min)  → $DST"
        RESULTS+=("$MODEL : OK   (${M_MIN}min)  best→ $DST")
    else
        echo "##  [$IDX/${#MODELS[@]}] $MODEL 失败 (rc=$RC, ${M_MIN}min)。"
        echo "##     若是 'model not found'，多半是模型 id 名字不对，改 MODELS 数组。"
        RESULTS+=("$MODEL : FAIL (rc=$RC, ${M_MIN}min)  best=$BEST 未生成")
    fi
done

ALL_MIN=$(( ($(date +%s) - START_ALL) / 60 ))
echo ""
echo "================================================================"
echo "  ✓ 四模型顺序训练结束  (总耗时 ${ALL_MIN} min)"
for line in "${RESULTS[@]}"; do echo "    $line"; done
echo "  End : $(date '+%Y-%m-%d %H:%M:%S')"
echo "  下一步（对每个训好的 stem 跑实验）："
echo "    DETECTOR=<stem> GPU=<n> bash <OT_track_baseline>/pipeline/streaming_hota/run_new_detector.sh"
echo "================================================================"
