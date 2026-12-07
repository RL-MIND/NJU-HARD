#!/bin/bash
# run_viz_paper_picks.sh — 论文用可视化取样：同一批帧上对比极值方法。
#
# 人选依据（本地表格，ov100 / P2 / cmc=sof / 排除 dfine_m）：
#   检测（detector_comparison_ov100.xlsx）:
#     最快   yolov8n       (推理 1448ms)
#     最慢   dino          (推理 22986ms)
#     AP最好 cascade_rcnn  (mAP@0.5 = 0.650)
#     AP最差 yolo26n       (mAP@0.5 = 0.254)
#   跟踪（streaming_hota_*_P2 汇总, 跨4类平均, retrack 版本优先）:
#     sHOTA最好  yolo11m × bytetrack     (sHOTA 16.0)
#     HOTA 最好  cascade_rcnn × strong_sort (HOTA 33.8)
#     双料最差   centernet × deep_oc_sort (sHOTA 1.3 / HOTA 3.6, 去重合一)
#
# 同一序列 SceneC-2（标注最密，car+bus+truck 齐全），采样帧固定 →
# 所有方法画的是完全相同的帧。检测 3 张/方法，跟踪 5 张/组合。
#
# 用法: bash pipeline/run_viz_paper_picks.sh            # 服务器 OT_Eval env
#   可覆盖: SEQS NUM_DET NUM_TRK SCALE OUT_DIR EXTRA(如 --no_label)
set -uo pipefail

SEQS="${SEQS:-SceneC-2}"
NUM_DET="${NUM_DET:-3}"
NUM_TRK="${NUM_TRK:-5}"
SCALE="${SCALE:-0.25}"
EXTRA="${EXTRA:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/../viz_samples/paper_picks}"

DET_PICKS="yolov8n,dino,cascade_rcnn,yolo26n"
TRK_PICKS="yolo11m:bytetrack_sof,cascade_rcnn:strong_sort_sof,centernet:deep_oc_sort_sof"

echo ">>> 检测: $DET_PICKS  (${NUM_DET}张/方法, seq=$SEQS)"
python "$SCRIPT_DIR/make_viz_samples.py" \
    --det "$DET_PICKS" --trk "" \
    --seqs "$SEQS" --num "$NUM_DET" --scale "$SCALE" \
    --out_dir "$OUT_DIR" $EXTRA

echo ""
echo ">>> 跟踪: $TRK_PICKS  (${NUM_TRK}张/组合, seq=$SEQS)"
python "$SCRIPT_DIR/make_viz_samples.py" \
    --det "" --trk "$TRK_PICKS" \
    --seqs "$SEQS" --num "$NUM_TRK" --scale "$SCALE" \
    --out_dir "$OUT_DIR" $EXTRA

echo ""
echo "完成 → $OUT_DIR"
echo "预期: detection/ 4方法×${NUM_DET}张(同帧) + tracking/ 3组合×${NUM_TRK}张(同帧)"
