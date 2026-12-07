#!/bin/bash
# run_cmc_none_sweep.sh — Deep-OC-SORT / StrongSORT 在全部 20 个检测器上以 CMC=none 重跑
#
# 目的：CMC 关闭（IdentityCMC）下的跟踪基线，用于与 CMC=sof 对照。
# 只有 strong_sort / deep_oc_sort 支持 CMC，bytetrack/deepsort 无 CMC 分支，故不含。
#
# 复用现成入口 run_streaming_hota.py：
#   --skip_detect      → 只做 跟踪 + streaming-HOTA 评估，不重跑检测
#   --only_cmc none    → _install_cmc 走 IdentityCMC（恒等仿射，等价关闭 CMC）
#   --only_trackers    → 限定 deep_oc_sort,strong_sort
# 检测器不在 DETECTORS_REGISTRY 里也没关系：run_streaming_hota.py 有 auto-registration，
#   - runs/baseline_v3/test_weights/<name>.pt 存在        → 注册为 yolo
#   - detect_result/ov<OVERLAP>/<name>/ 存在（如 D-FINE） → 注册为 precomputed
#
# 用法（在 OT_Eval env 里，cd 到 OT_track_baseline）：
#   bash pipeline/run_cmc_none_sweep.sh                 # 全部 20 个，逐个跑（可断点续跑）
#   GPU=1 bash pipeline/run_cmc_none_sweep.sh           # 指定 GPU
#   DRY_RUN=1 bash pipeline/run_cmc_none_sweep.sh       # 只打印命令与预检，不执行
#   FORCE=1 bash pipeline/run_cmc_none_sweep.sh         # 忽略已有 xlsx，强制重跑
#   COMBINED=1 bash pipeline/run_cmc_none_sweep.sh      # 一次调用出单个合并 xlsx（不可续跑）
#   DETECTORS="yolov8n,dfine_l" bash pipeline/run_cmc_none_sweep.sh   # 只跑子集
#
# 可覆盖：GPU OVERLAP P DEVICE BASELINE_ROOT FRAMES_ROOT TOOLKITS_ROOT OUT_DIR DETECTORS
set -uo pipefail

GPU="${GPU:-7}"          # 物理卡号，走 CUDA_VISIBLE_DEVICES 掩码
OVERLAP="${OVERLAP:-100}"
P="${P:-2.0}"
# 注意：DEVICE 是**掩码之后**的逻辑索引。CUDA_VISIBLE_DEVICES=$GPU 已把物理 $GPU 号卡
# 映射成进程内的 cuda:0，所以这里恒为 cuda:0，不要写成 cuda:$GPU（会 invalid device ordinal）。
DEVICE="${DEVICE:-cuda:0}"
DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"
COMBINED="${COMBINED:-0}"

BASELINE_ROOT="${BASELINE_ROOT:-/path/to/project/OT_track_baseline}"
TOOLKITS_ROOT="${TOOLKITS_ROOT:-/path/to/project/toolkits}"
FRAMES_ROOT="${FRAMES_ROOT:-/path/to/dataset}"

# tracker / CMC 可覆盖：如 TRACKERS=deep_oc_sort CMC=ecc bash pipeline/run_cmc_none_sweep.sh
TRACKERS="${TRACKERS:-deep_oc_sort,strong_sort}"
CMC="${CMC:-none}"

OUT_DIR="${OUT_DIR:-$BASELINE_ROOT/runs/reports/cmc_${CMC}}"
LOG_DIR="$OUT_DIR/logs"

RUNNER="$BASELINE_ROOT/pipeline/streaming_hota/run_streaming_hota.py"
DETECT_ROOT="$BASELINE_ROOT/detect_result/ov${OVERLAP}"

# 20 个检测器（21 个减去 dfine_m）
DEFAULT_DETECTORS="\
yolov8n,yolov8m,yolov8l,\
yolov5s,yolov5m,yolov5l,\
yolo11n,yolo11m,yolo11l,\
yolo26n,yolo26m,yolo26l,\
rtdetr-l,dfine_n,dfine_l,\
retinanet,faster_rcnn,cascade_rcnn,centernet,dino"
DETECTORS="${DETECTORS:-$DEFAULT_DETECTORS}"

SEQS=(SceneC-2 SceneC-3 SceneC-4 UAV-base-4 UAV-base-6)

mkdir -p "$OUT_DIR" "$LOG_DIR"
IFS=',' read -r -a DET_ARR <<< "$DETECTORS"

# 防呆：CUDA_VISIBLE_DEVICES 掩码后进程内只有 cuda:0，DEVICE 写别的必然报错
if [[ "$DEVICE" != "cuda:0" && "$DEVICE" != "cpu" ]]; then
    echo "[ABORT] DEVICE='$DEVICE' 与 CUDA_VISIBLE_DEVICES=$GPU 掩码冲突。"
    echo "        掩码后物理 GPU $GPU 在进程内即为 cuda:0，DEVICE 必须是 cuda:0。"
    echo "        换卡请改 GPU=<物理卡号>，不要改 DEVICE。"
    exit 1
fi

echo "=============================================================="
echo " CMC=none sweep : ${TRACKERS//,/ + }"
echo " 检测器 : ${#DET_ARR[@]} 个"
echo " overlap: ov${OVERLAP}   P=${P}s   device=${DEVICE} (GPU ${GPU})"
echo " 检测源 : $DETECT_ROOT"
echo " 输出   : $OUT_DIR"
echo "=============================================================="

# ---------- 预检：检测结果是否齐备 ----------
READY=(); MISSING=()
for det in "${DET_ARR[@]}"; do
    miss=0
    for seq in "${SEQS[@]}"; do
        [[ -f "$DETECT_ROOT/$det/$seq/_detect_timing.csv" ]] || { miss=$((miss+1)); }
    done
    if [[ $miss -eq 0 ]]; then
        READY+=("$det")
    else
        MISSING+=("$det(缺${miss}/${#SEQS[@]}序列)")
    fi
done

echo ""
echo "[预检] 就绪 ${#READY[@]} 个: ${READY[*]}"
if [[ ${#MISSING[@]} -gt 0 ]]; then
    echo "[预检] !! 检测结果不全，将跳过 ${#MISSING[@]} 个:"
    for m in "${MISSING[@]}"; do echo "         - $m"; done
    echo "         (这些需要先跑对应的 detect 脚本，或确认 OVERLAP=${OVERLAP} 是否正确)"
fi
if [[ ${#READY[@]} -eq 0 ]]; then
    echo "[ABORT] 没有任何检测器就绪，退出。"
    exit 1
fi
echo ""

run_one() {   # $1=detector列表(逗号分隔)  $2=输出xlsx  $3=日志
    local dets="$1" xlsx="$2" log="$3"
    local cmd=(python -u "$RUNNER"
        --baseline_root "$BASELINE_ROOT"
        --frames_root   "$FRAMES_ROOT"
        --toolkits_root "$TOOLKITS_ROOT"
        --overlap "$OVERLAP" --P "$P" --device "$DEVICE"
        --only_detectors "$dets"
        --only_trackers  "$TRACKERS"
        --only_cmc       "$CMC"
        --skip_detect
        --output_xlsx    "$xlsx")
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "    [DRY] CUDA_VISIBLE_DEVICES=$GPU ${cmd[*]}"
        return 0
    fi
    CUDA_VISIBLE_DEVICES="$GPU" "${cmd[@]}" 2>&1 | tee "$log"
    return "${PIPESTATUS[0]}"
}

# ---------- 合并模式：一次调用出单个 xlsx ----------
if [[ "$COMBINED" == "1" ]]; then
    XLSX="$OUT_DIR/streaming_hota_cmc${CMC}_ALL_ov${OVERLAP}_P${P}.xlsx"
    LOG="$LOG_DIR/ALL.log"
    echo ">>> COMBINED 模式：${#READY[@]} 个检测器一次跑完 → $(basename "$XLSX")"
    joined=$(IFS=,; echo "${READY[*]}")
    run_one "$joined" "$XLSX" "$LOG"
    rc=$?
    echo ""
    [[ $rc -eq 0 ]] && echo "✓ 完成: $XLSX" || echo "✗ 失败 (rc=$rc)，见 $LOG"
    exit $rc
fi

# ---------- 默认模式：逐检测器，可断点续跑 ----------
OK=(); FAIL=(); SKIP=()
i=0
for det in "${READY[@]}"; do
    i=$((i+1))
    XLSX="$OUT_DIR/streaming_hota_cmc${CMC}_${det}_ov${OVERLAP}_P${P}.xlsx"
    LOG="$LOG_DIR/${det}.log"

    if [[ -f "$XLSX" && "$FORCE" != "1" ]]; then
        echo "[$i/${#READY[@]}] $det — 已存在，跳过（FORCE=1 可强制重跑）"
        SKIP+=("$det"); continue
    fi

    echo ""
    echo "[$i/${#READY[@]}] >>> $det  (${TRACKERS//,/ , } | cmc=$CMC)"
    t0=$(date +%s)
    run_one "$det" "$XLSX" "$LOG"
    rc=$?
    dt=$(( $(date +%s) - t0 ))

    if [[ $rc -eq 0 ]]; then
        echo "    ✓ $det 完成 (${dt}s) → $(basename "$XLSX")"
        OK+=("$det")
    else
        echo "    ✗ $det 失败 (rc=$rc, ${dt}s)，见 $LOG"
        FAIL+=("$det")
    fi
done

echo ""
echo "=============================================================="
echo " 汇总: 成功 ${#OK[@]} / 跳过 ${#SKIP[@]} / 失败 ${#FAIL[@]} / 未就绪 ${#MISSING[@]}"
[[ ${#OK[@]}      -gt 0 ]] && echo "  成功  : ${OK[*]}"
[[ ${#SKIP[@]}    -gt 0 ]] && echo "  跳过  : ${SKIP[*]}"
[[ ${#FAIL[@]}    -gt 0 ]] && echo "  失败  : ${FAIL[*]}"
[[ ${#MISSING[@]} -gt 0 ]] && echo "  未就绪: ${MISSING[*]}"
echo " 输出目录: $OUT_DIR"
echo "=============================================================="
[[ ${#FAIL[@]} -eq 0 ]] || exit 1
