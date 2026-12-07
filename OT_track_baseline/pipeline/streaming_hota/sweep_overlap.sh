#!/bin/bash
# sweep_overlap.sh — overlap sweep 一键脚本
# ============================================================
# 对每个 overlap 值依次:
#   1. 跑全部 10 detector × 5 seq 的检测 (Phase 1)
#   2. 离线计算 mAP → JSON
#   3. 汇总成检测器对比 Excel
# 不跑跟踪和 streaming-HOTA 评估（用 --skip_track）。
#
# 用法:
#   bash pipeline/streaming_hota/sweep_overlap.sh
#   OVERLAPS="0 100" bash pipeline/streaming_hota/sweep_overlap.sh
#   DEVICE=cuda:0 GPU=2 bash pipeline/streaming_hota/sweep_overlap.sh

set -euo pipefail

# ── 环境变量配置（带默认） ───────────────────────────────────────────────────
OVERLAPS="${OVERLAPS:-0}"
GPU="${GPU:-7}"
DEVICE="${DEVICE:-cuda:0}"

BASELINE_ROOT="${BASELINE_ROOT:-/path/to/project/OT_track_baseline}"
TOOLKITS_ROOT="${TOOLKITS_ROOT:-/path/to/project/toolkits}"
FRAMES_ROOT="${FRAMES_ROOT:-/path/to/dataset}"

DETECTORS="${DETECTORS:-yolov8n,yolov8m,yolov5s,yolov5m,rtdetr-l,retinanet,faster_rcnn,cascade_rcnn,centernet,dino}"

cd "$BASELINE_ROOT"

N_OV=$(echo $OVERLAPS | wc -w)
START_OVERALL=$(date +%s)

echo "================================================================"
echo "  Overlap sweep"
echo "  Overlaps  : $OVERLAPS  (共 $N_OV 个)"
echo "  Detectors : $DETECTORS"
echo "  GPU       : $GPU (CUDA_VISIBLE_DEVICES=$GPU, --device $DEVICE)"
echo "  Baseline  : $BASELINE_ROOT"
echo "  Frames    : $FRAMES_ROOT"
echo "  Start time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

OV_IDX=0
for OV in $OVERLAPS; do
    OV_IDX=$((OV_IDX + 1))
    OV_START=$(date +%s)

    echo ""
    echo "################################################################"
    echo "##  [OVERLAP $OV_IDX/$N_OV]  overlap = ${OV}px"
    echo "##  Start: $(date '+%H:%M:%S')"
    echo "################################################################"

    EVAL_JSON_DIR="$BASELINE_ROOT/runs/eval_detect/ov${OV}"
    REPORT_DIR="$BASELINE_ROOT/runs/reports"
    LOG="$BASELINE_ROOT/log_sweep_ov${OV}_$(date +%Y%m%d_%H%M%S).log"

    mkdir -p "$EVAL_JSON_DIR" "$REPORT_DIR"

    # ── Step 1: 跑检测 (Phase 1)，--skip_track 跳过跟踪 ─────────────────────
    STEP_T0=$(date +%s)
    echo ""
    echo ">>> [ov${OV}][Step 1/3] Detection (run_streaming_hota.py --skip_track)"
    echo "    Log: $LOG"
    echo "    Start: $(date '+%H:%M:%S')"
    CUDA_VISIBLE_DEVICES=$GPU python -u pipeline/streaming_hota/run_streaming_hota.py \
        --frames_root   "$FRAMES_ROOT" \
        --toolkits_root "$TOOLKITS_ROOT" \
        --baseline_root "$BASELINE_ROOT" \
        --P 2 \
        --overlap $OV \
        --only_detectors "$DETECTORS" \
        --skip_track \
        --device $DEVICE \
        --output_xlsx /tmp/_sweep_ov${OV}_placeholder.xlsx \
        2>&1 | tee "$LOG"
    STEP_ELAPSED=$(( ($(date +%s) - STEP_T0) / 60 ))
    echo "<<< [ov${OV}][Step 1/3] Done in ${STEP_ELAPSED} min"

    # ── Step 2: 离线计算 mAP ───────────────────────────────────────────────
    STEP_T0=$(date +%s)
    echo ""
    echo ">>> [ov${OV}][Step 2/3] Offline mAP (eval_detect_offline.py)"
    echo "    Start: $(date '+%H:%M:%S')"
    python -u pipeline/eval_detect_offline.py \
        --detect_result_root "$BASELINE_ROOT/detect_result/ov${OV}" \
        --dataset_root       "$FRAMES_ROOT" \
        --output_dir         "$EVAL_JSON_DIR" \
        --overlap $OV \
        2>&1 | tee -a "$LOG"
    STEP_ELAPSED=$(( ($(date +%s) - STEP_T0) / 60 ))
    echo "<<< [ov${OV}][Step 2/3] Done in ${STEP_ELAPSED} min"

    # ── Step 3: 生成 Excel ─────────────────────────────────────────────────
    STEP_T0=$(date +%s)
    echo ""
    echo ">>> [ov${OV}][Step 3/3] Excel report (make_detector_excel.py)"
    echo "    Start: $(date '+%H:%M:%S')"
    XLSX="$REPORT_DIR/detector_comparison_ov${OV}.xlsx"
    python -u pipeline/make_detector_excel.py \
        --json_dir "$EVAL_JSON_DIR" \
        --sheet_title "overlap=${OV}px" \
        --output "$XLSX" \
        2>&1 | tee -a "$LOG"
    STEP_ELAPSED=$(( ($(date +%s) - STEP_T0) / 60 ))
    echo "<<< [ov${OV}][Step 3/3] Done in ${STEP_ELAPSED} min"

    OV_ELAPSED=$(( ($(date +%s) - OV_START) / 60 ))
    echo ""
    echo "################################################################"
    echo "##  [OVERLAP $OV_IDX/$N_OV] DONE in ${OV_ELAPSED} min"
    echo "##    JSONs : $EVAL_JSON_DIR/*.json"
    echo "##    Excel : $XLSX"
    echo "##    Log   : $LOG"
    echo "################################################################"
done

OVERALL_ELAPSED=$(( ($(date +%s) - START_OVERALL) / 60 ))
echo ""
echo "================================================================"
echo "  ✓ All overlap sweeps complete."
echo "  Total : ${OVERALL_ELAPSED} min ($N_OV overlap value(s))"
echo "  End   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

# 可选：把所有 overlap 的结果汇总到一份 Excel（一个 overlap 一个 sheet）
if [ $(echo "$OVERLAPS" | wc -w) -gt 1 ]; then
    JSON_DIRS=""
    for OV in $OVERLAPS; do
        JSON_DIRS="$JSON_DIRS $BASELINE_ROOT/runs/eval_detect/ov${OV}:overlap=${OV}px"
    done
    COMBINED="$BASELINE_ROOT/runs/reports/detector_comparison_combined.xlsx"
    echo "Combined Excel → $COMBINED"
    python pipeline/make_detector_excel.py \
        --json_dirs $JSON_DIRS \
        --output "$COMBINED"
fi
