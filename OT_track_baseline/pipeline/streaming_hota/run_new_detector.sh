#!/bin/bash
# run_new_detector.sh — 给"已训练好的一个检测器"一次性跑完全部【推理+实验】
# =============================================================================
# 只做推理与评估，不做训练。训练请先用 train_detector.sh（或你自己的流程）产出：
#   $TOOLKITS_ROOT/runs/baseline_v3/test_weights/<DETECTOR>.pt
# 本脚本会检查该权重是否存在，不存在直接报错退出。
#
# 覆盖 3 组实验（复用现有脚本，缓存自动命中）：
#   [1] 检测基线(Tab1) + Tile overlap(4表)  ← sweep_overlap.sh（检测→mAP→detector对比表）
#   [2] 流式跟踪(Tab2)                       ← run_streaming_hota.py @ ov100, 4 tracker
#   [3] P-sweep                              ← 多个 --P 循环，复用[2]的跟踪缓存，只重算评估
#
# 只针对 YOLO 系列：新模型只要把权重放到上面那个路径，
# 就会被 run_streaming_hota.py 的自动注册逻辑识别，无需改 DETECTORS_REGISTRY。
#
# 用法：
#   DETECTOR=yolo11n GPU=5 bash pipeline/streaming_hota/run_new_detector.sh
#
#   # 只跑其中某几步：SKIP_TILE=1 / SKIP_TRACK=1 / SKIP_PSWEEP=1
#   # 其它可覆盖：OVERLAPS_TILE / OVERLAP_TRACK / P_BASE / P_LIST / TRACKERS
#
# 断点续跑安全：所有子步骤都以缓存标记（_detect_timing.csv / _track_timing.csv）判断，
# 中断后重跑自动 CACHE-HIT 跳过已完成部分。

set -uo pipefail   # 不用 -e：单步失败不必整脚本中止

# ── 配置（带默认，可用环境变量覆盖）────────────────────────────────────────────
DETECTOR="${DETECTOR:?必须指定 DETECTOR，例如 DETECTOR=yolo11n}"
GPU="${GPU:-5}"
DEVICE="${DEVICE:-cuda:0}"

BASELINE_ROOT="${BASELINE_ROOT:-/path/to/project/OT_track_baseline}"
TOOLKITS_ROOT="${TOOLKITS_ROOT:-/path/to/project/toolkits}"
FRAMES_ROOT="${FRAMES_ROOT:-/path/to/dataset}"

OVERLAPS_TILE="${OVERLAPS_TILE:-0 50 100 150}"   # [1] 基线 + Tile overlap 的 4 个 overlap
OVERLAP_TRACK="${OVERLAP_TRACK:-100}"            # [2][3] 跟踪 + P-sweep 用的基线 overlap
P_BASE="${P_BASE:-2}"                            # [2] Tab2 主 P
P_LIST="${P_LIST:-1 1.5 2 2.5 3}"                # [3] P-sweep 全部 P
TRACKERS="${TRACKERS:-deepsort,bytetrack,deep_oc_sort,strong_sort}"

SWEEP_DIR="$BASELINE_ROOT/pipeline/streaming_hota"
OUT_DIR="$BASELINE_ROOT/runs/reports"
PSWEEP_DIR="$OUT_DIR/psweep_${DETECTOR}"
WEIGHTS="$TOOLKITS_ROOT/runs/baseline_v3/test_weights/${DETECTOR}.pt"

# ── 前提检查：权重必须已存在（训练与推理分开）──────────────────────────────────
if [ ! -f "$WEIGHTS" ]; then
    echo "[ERROR] 找不到权重: $WEIGHTS"
    echo "        请先训练：DETECTOR=$DETECTOR ... bash pipeline/streaming_hota/train_detector.sh"
    echo "        或用你自己的流程把 .pt 放到该路径。"
    exit 1
fi

mkdir -p "$OUT_DIR" "$PSWEEP_DIR"
cd "$BASELINE_ROOT"

START_ALL=$(date +%s)
echo "================================================================"
echo "  一次性跑完新检测器【推理+实验】"
echo "  DETECTOR      : $DETECTOR"
echo "  权重          : $WEIGHTS  ✓"
echo "  GPU           : $GPU (--device $DEVICE)"
echo "  Tile overlaps : $OVERLAPS_TILE"
echo "  跟踪 overlap  : $OVERLAP_TRACK   trackers: $TRACKERS"
echo "  P_base / P_sweep: $P_BASE / [$P_LIST]"
echo "  Start         : $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

# ── Step 1: 检测基线(Tab1) + Tile overlap(4表) ─────────────────────────────────
if [ -z "${SKIP_TILE:-}" ]; then
    echo ""
    echo ">>> [Step 1/3] 检测 + mAP + detector 对比表   (overlaps: $OVERLAPS_TILE)"
    OVERLAPS="$OVERLAPS_TILE" GPU="$GPU" DEVICE="$DEVICE" DETECTORS="$DETECTOR" \
        BASELINE_ROOT="$BASELINE_ROOT" TOOLKITS_ROOT="$TOOLKITS_ROOT" FRAMES_ROOT="$FRAMES_ROOT" \
        bash "$SWEEP_DIR/sweep_overlap.sh"
    echo "<<< [Step 1/3] done  → $OUT_DIR/detector_comparison_ov*.xlsx"
else
    echo ">>> [Step 1/3] 跳过 (SKIP_TILE)"
fi

# ── Step 2: 流式跟踪(Tab2) @ ov${OVERLAP_TRACK}, P=${P_BASE}, 4 tracker ─────────
TRACK_XLSX="$OUT_DIR/streaming_hota_${DETECTOR}_ov${OVERLAP_TRACK}_P${P_BASE}.xlsx"
if [ -z "${SKIP_TRACK:-}" ]; then
    echo ""
    echo ">>> [Step 2/3] 流式跟踪 (Tab2) @ ov${OVERLAP_TRACK} P=${P_BASE}"
    CUDA_VISIBLE_DEVICES=$GPU python -u pipeline/streaming_hota/run_streaming_hota.py \
        --frames_root "$FRAMES_ROOT" --toolkits_root "$TOOLKITS_ROOT" --baseline_root "$BASELINE_ROOT" \
        --overlap "$OVERLAP_TRACK" --P "$P_BASE" \
        --only_detectors "$DETECTOR" --only_trackers "$TRACKERS" \
        --device "$DEVICE" \
        --output_xlsx "$TRACK_XLSX"
    echo "<<< [Step 2/3] done  → $TRACK_XLSX"
else
    echo ">>> [Step 2/3] 跳过 (SKIP_TRACK)"
fi

# ── Step 3: P-sweep（复用 Step2 的检测+跟踪缓存，仅重算评估，≈0 GPU）──────────────
if [ -z "${SKIP_PSWEEP:-}" ]; then
    echo ""
    echo ">>> [Step 3/3] P-sweep: [$P_LIST]  (复用跟踪缓存，仅重算评估)"
    for P in $P_LIST; do
        echo "    --- P=$P ---"
        CUDA_VISIBLE_DEVICES=$GPU python -u pipeline/streaming_hota/run_streaming_hota.py \
            --frames_root "$FRAMES_ROOT" --toolkits_root "$TOOLKITS_ROOT" --baseline_root "$BASELINE_ROOT" \
            --overlap "$OVERLAP_TRACK" --P "$P" \
            --only_detectors "$DETECTOR" --only_trackers "$TRACKERS" \
            --device "$DEVICE" \
            --output_xlsx "$PSWEEP_DIR/streaming_hota_${DETECTOR}_ov${OVERLAP_TRACK}_P${P}.xlsx"
    done
    echo "<<< [Step 3/3] done  → $PSWEEP_DIR/*.xlsx"
else
    echo ">>> [Step 3/3] 跳过 (SKIP_PSWEEP)"
fi

ELAPSED=$(( ($(date +%s) - START_ALL) / 60 ))
echo ""
echo "================================================================"
echo "  ✓ $DETECTOR 推理+实验完成  (总耗时 ${ELAPSED} min)"
echo "  产物："
echo "    [1] 检测/overlap 对比 : $OUT_DIR/detector_comparison_ov{0,50,100,150}.xlsx"
echo "    [2] 流式跟踪 Tab2     : $TRACK_XLSX"
echo "    [3] P-sweep           : $PSWEEP_DIR/*.xlsx"
echo "  End : $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"
