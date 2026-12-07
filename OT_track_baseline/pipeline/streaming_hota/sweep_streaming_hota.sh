#!/bin/bash
# sweep_streaming_hota.sh — 跑不同 overlap 的【完整 streaming-HOTA】实验
# ============================================================
# 对每个 overlap 值依次跑 run_streaming_hota.py 全流程:
#   Phase 1 检测 → Phase 2 跟踪 → Phase 3 streaming/standard HOTA 评估
#   → 每个 overlap 产出一份 streaming_hota_ov{N}.xlsx (4 sheet: class_0/2/5/7)
#
# 与 sweep_overlap.sh 的区别:
#   sweep_overlap.sh       : 只跑检测(--skip_track) + 离线 mAP + 检测器对比 Excel
#   sweep_streaming_hota.sh: 跑完整跟踪 + streaming-HOTA 评估 (本脚本)
#
# 断点续跑: 安全。缓存以每个 (detector, seq) 的 _detect_timing.csv /
#   _track_timing.csv 为完成标记, 中断后重跑只补做中断那一刻在跑的单元,
#   已完成的自动 CACHE-HIT 跳过。不同 overlap 产物落到 ov{N}/ 子目录, 互不干扰。
#
# 用法:
#   bash pipeline/streaming_hota/sweep_streaming_hota.sh
#   OVERLAPS="0 50 100 150" GPU=7 bash pipeline/streaming_hota/sweep_streaming_hota.sh
#   OVERLAPS=100 GPU=5 DETECTORS=rtdetr-l bash pipeline/streaming_hota/sweep_streaming_hota.sh
#   P=2 OUT_DIR=/path/to/reports bash pipeline/streaming_hota/sweep_streaming_hota.sh

set -uo pipefail   # 不用 -e: 单个 overlap 失败不中断整轮 sweep

# ── 环境变量配置（带默认）───────────────────────────────────────────────────
OVERLAPS="${OVERLAPS:-0 50 100 150}"
GPU="${GPU:-7}"
DEVICE="${DEVICE:-cuda:0}"
P="${P:-2}"

BASELINE_ROOT="${BASELINE_ROOT:-/path/to/project/OT_track_baseline}"
TOOLKITS_ROOT="${TOOLKITS_ROOT:-/path/to/project/toolkits}"
FRAMES_ROOT="${FRAMES_ROOT:-/path/to/dataset}"

DETECTORS="${DETECTORS:-yolov8n,yolov8m,yolov5s,yolov5m,rtdetr-l,retinanet,faster_rcnn,cascade_rcnn,centernet,dino}"

# 输出目录 (结果 Excel, 非临时文件)
OUT_DIR="${OUT_DIR:-$BASELINE_ROOT/runs/reports}"

cd "$BASELINE_ROOT"
mkdir -p "$OUT_DIR"

N_OV=$(echo $OVERLAPS | wc -w)
START_OVERALL=$(date +%s)

echo "================================================================"
echo "  Streaming-HOTA overlap sweep (完整 detect+track+eval)"
echo "  Overlaps  : $OVERLAPS  (共 $N_OV 个)"
echo "  Detectors : $DETECTORS"
echo "  P         : ${P}s   (帧间隔)"
echo "  CONF_THRESH: 写死在 run_streaming_hota.py (当前 0.3), 改需编辑该文件"
echo "  GPU       : $GPU (CUDA_VISIBLE_DEVICES=$GPU, --device $DEVICE)"
echo "  Baseline  : $BASELINE_ROOT"
echo "  Frames    : $FRAMES_ROOT"
echo "  Out dir   : $OUT_DIR"
echo "  Start time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

# 记录每个 overlap 的结果状态, 收尾汇总
declare -a RESULTS

OV_IDX=0
for OV in $OVERLAPS; do
    OV_IDX=$((OV_IDX + 1))
    OV_START=$(date +%s)

    XLSX="$OUT_DIR/streaming_hota_ov${OV}.xlsx"
    LOG="$BASELINE_ROOT/log_streaming_ov${OV}_$(date +%Y%m%d_%H%M%S).log"

    echo ""
    echo "################################################################"
    echo "##  [OVERLAP $OV_IDX/$N_OV]  overlap = ${OV}px"
    echo "##  Output : $XLSX"
    echo "##  Log    : $LOG"
    echo "##  Start  : $(date '+%H:%M:%S')"
    echo "################################################################"

    CUDA_VISIBLE_DEVICES=$GPU python -u pipeline/streaming_hota/run_streaming_hota.py \
        --frames_root   "$FRAMES_ROOT" \
        --toolkits_root "$TOOLKITS_ROOT" \
        --baseline_root "$BASELINE_ROOT" \
        --P $P \
        --overlap $OV \
        --only_detectors "$DETECTORS" \
        --device $DEVICE \
        --output_xlsx "$XLSX" \
        2>&1 | tee "$LOG"
    RC=${PIPESTATUS[0]}

    OV_ELAPSED=$(( ($(date +%s) - OV_START) / 60 ))
    if [ "$RC" -eq 0 ] && [ -f "$XLSX" ]; then
        echo "##  [OVERLAP $OV_IDX/$N_OV] DONE in ${OV_ELAPSED} min → $XLSX"
        RESULTS+=("ov${OV}: OK   (${OV_ELAPSED}min)  $XLSX")
    else
        echo "##  [OVERLAP $OV_IDX/$N_OV] FAILED (rc=$RC) after ${OV_ELAPSED} min, 见 $LOG"
        RESULTS+=("ov${OV}: FAIL (rc=$RC, ${OV_ELAPSED}min)  见 $LOG")
    fi
done

OVERALL_ELAPSED=$(( ($(date +%s) - START_OVERALL) / 60 ))
echo ""
echo "================================================================"
echo "  ✓ Streaming-HOTA overlap sweep 完成"
echo "  Total : ${OVERALL_ELAPSED} min ($N_OV overlap value(s))"
echo "  End   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "  ---- 各 overlap 结果 ----"
for line in "${RESULTS[@]}"; do
    echo "    $line"
done
echo "================================================================"
