#!/bin/bash
# sweep_cmc_detectors.sh — 多检测器 CMC 消融，多 GPU 并行
# =============================================================================
# 对给定的每个 detector 跑一次 CMC 消融（strong_sort/deep_oc_sort × {none,sof,ecc,orb}），
# 把 detector 分配到给定的多张 GPU 上并行：每批 = GPU 数量个，一卡一个，跑完一批再下一批。
#
# 安全性：
#   - 结果写独立目录 OT_result_cmc / streaming_hota_scores_cmc，不动主实验的
#     OT_result_streaming / streaming_hota_scores。
#   - 不同 detector 的产物按 <det> 分目录，互不冲突，可并行。
#   - 每个 detector 有 ov{overlap} 检测缓存则命中；没有则自动补跑检测。
#   - CMC 只对 strong_sort / deep_oc_sort 有意义（其余 tracker 不支持，已默认排除）。
#
# 用法：
#   # 默认：除 yolov8n(已跑)外的全部已注册 detector，GPU 3 4 5 6
#   bash pipeline/streaming_hota/sweep_cmc_detectors.sh
#
#   # 指定 detector 和 GPU：
#   DETECTORS="yolov8m rtdetr-l cascade_rcnn dino" GPUS="3 4 5 6" \
#     bash pipeline/streaming_hota/sweep_cmc_detectors.sh
#
#   # 新训练的模型（先确保 detect 能跑，即权重已在 test_weights/ 且能被自动注册）：
#   DETECTORS="yolo11n yolo11m yolo26n yolo26m" GPUS="3 4 5 6" bash ...
#
# 断点续跑安全：已完成的 (det,trk,cmc,seq) 会 CACHE-HIT 跳过。

set -uo pipefail

DETECTORS="${DETECTORS:-yolov8m yolov5s yolov5m rtdetr-l retinanet faster_rcnn cascade_rcnn centernet dino}"
GPUS="${GPUS:-3 4 5 6}"

OVERLAP="${OVERLAP:-100}"
P="${P:-2}"
CMCS="${CMCS:-none,sof,ecc,orb}"
TRACKERS="${TRACKERS:-strong_sort,deep_oc_sort}"

BASELINE_ROOT="${BASELINE_ROOT:-/path/to/project/OT_track_baseline}"
TOOLKITS_ROOT="${TOOLKITS_ROOT:-/path/to/project/toolkits}"
FRAMES_ROOT="${FRAMES_ROOT:-/path/to/dataset}"

OUT_DIR="$BASELINE_ROOT/runs/reports/cmc"
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"
cd "$BASELINE_ROOT"

read -r -a DET_ARR <<< "$DETECTORS"
read -r -a GPU_ARR <<< "$GPUS"
NGPU=${#GPU_ARR[@]}
TOTAL=${#DET_ARR[@]}

echo "================================================================"
echo "  多检测器 CMC 消融（多 GPU 并行）"
echo "  Detectors : ${DET_ARR[*]}   (共 $TOTAL)"
echo "  GPUs      : ${GPU_ARR[*]}   (每批 $NGPU 个)"
echo "  CMC       : $CMCS      Trackers: $TRACKERS"
echo "  overlap/P : $OVERLAP / $P"
echo "  输出目录  : $OUT_DIR"
echo "  Start     : $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"

declare -a STATUS

run_one() {
    local det="$1" gpu="$2"
    local xlsx="$OUT_DIR/streaming_hota_cmc_${det}_ov${OVERLAP}_P${P}.xlsx"
    local log="$LOG_DIR/cmc_${det}_$(date +%Y%m%d_%H%M%S).log"
    echo "  [GPU $gpu] 启动 $det  →  $xlsx"
    echo "            log: tail -f $log"
    CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 \
    python -u pipeline/streaming_hota/run_streaming_hota.py \
        --frames_root "$FRAMES_ROOT" --toolkits_root "$TOOLKITS_ROOT" --baseline_root "$BASELINE_ROOT" \
        --overlap "$OVERLAP" --P "$P" \
        --only_detectors "$det" --only_trackers "$TRACKERS" --only_cmc "$CMCS" \
        --ot_result_dirname OT_result_cmc --scores_dirname streaming_hota_scores_cmc \
        --device cuda:0 \
        --output_xlsx "$xlsx" > "$log" 2>&1
}

START_ALL=$(date +%s)
i=0
BATCH=1
while [ $i -lt $TOTAL ]; do
    echo ""
    echo ">>> 批次 $BATCH : ${DET_ARR[*]:$i:$NGPU}"
    pids=(); dets=()
    for ((j=0; j<NGPU && i+j<TOTAL; j++)); do
        det="${DET_ARR[$((i+j))]}"
        gpu="${GPU_ARR[$j]}"
        run_one "$det" "$gpu" &
        pids+=($!); dets+=("$det")
    done
    # 等这一批全部结束
    for ((k=0; k<${#pids[@]}; k++)); do
        if wait "${pids[$k]}"; then
            STATUS+=("OK   ${dets[$k]}")
            echo "    ✓ ${dets[$k]} 完成"
        else
            STATUS+=("FAIL ${dets[$k]}")
            echo "    ✗ ${dets[$k]} 失败，见 $LOG_DIR/cmc_${dets[$k]}_*.log"
        fi
    done
    i=$((i+NGPU)); BATCH=$((BATCH+1))
done

ELAPSED=$(( ($(date +%s) - START_ALL) / 60 ))
echo ""
echo "================================================================"
echo "  ✓ 多检测器 CMC 消融完成  (总耗时 ${ELAPSED} min)"
echo "  ---- 各 detector 状态 ----"
for line in "${STATUS[@]}"; do echo "    $line"; done
echo "  产物: $OUT_DIR/streaming_hota_cmc_*_ov${OVERLAP}_P${P}.xlsx"
echo "  End : $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"
