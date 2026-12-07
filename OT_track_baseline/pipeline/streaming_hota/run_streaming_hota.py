"""
run_streaming_hota.py
=====================
streaming-HOTA 一键入口（Phase 1：默认模式，不补偿）。

流程：
  1. 对每个 (detector, sequence)：
       - 若 detect_result 不存在或缺 _detect_timing.csv → 调对应 detect 脚本生成
  2. 对每个 (detector, tracker, sequence)：
       - 若 OT_result_streaming 不存在或缺 _track_timing.csv → 调对应 tracker 脚本跑跟踪
  3. 合并 detect + track 延迟 → per-frame total_latency
  4. 对每个 (detector, tracker, sequence, class)：
       - 跑 streaming_eval（streaming + standard_full + standard_restricted）
  5. 类别内跨序列聚合（4 类各自聚合，不跨类）
  6. 写 Excel 汇总 streaming_hota_results.xlsx

目录约定：
    detect_result/<detector>/<seq>/<frame>.txt + _detect_timing.csv
    OT_result_streaming/<detector>/<tracker>_<cmc>/<seq>/<class>/result.txt
                                                          /_track_timing.csv
    streaming_hota_scores/<detector>_<tracker>_<cmc>_P<P>/<seq>/<class>/
        ├── schedule.csv
        ├── streaming_tracker.txt
        ├── streaming/    (TrackEval 输出)
        ├── standard_full/
        └── standard_restricted/
    streaming_hota_results.xlsx

参数：
    --baseline_root: OT_track_baseline 根目录（含 detect_result/ GT_OT/）
    --frames_root  : 数据集根目录 (e.g. /path/to/dataset)
    --toolkits_root: HRAD-Dataset/toolkits 根目录（含 runs/baseline_v3/test_weights/, baseline/configs/）
    --P            : 帧间隔（秒，默认 2）
    --skip_detect  : 跳过检测（detect_result/<detector>/<seq>/ 必须已存在）
    --skip_track   : 跳过跟踪
    --only_seqs    : 限定序列名（逗号分隔，例如 "SceneC-2,SceneC-3"）
    --only_detectors / --only_trackers / --only_cmc: 限定组合枚举
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "bool"):
    np.bool = bool

from streaming_eval import (  # type: ignore
    PerSeqPrep,
    StreamingMetrics,
    _load_latency_csv,
    prepare_one_seq,
    run_multi_seq_eval,
)


# =========================
# 配置
# =========================

PIPELINE_DIR = Path(__file__).resolve().parents[1]
OT_DIR = PIPELINE_DIR / "OT"
BASELINE_ROOT_DEFAULT = PIPELINE_DIR.parent  # OT_track_baseline/

CLASSES = [0, 2, 5, 7]
IMG_W = 12768
IMG_H = 9564

# Detector 注册：name → (kind, ckpt_relpath, config_relpath_or_None)
# kind ∈ {"yolo", "mmdet"}
# 路径相对 toolkits_root
DETECTORS_REGISTRY: Dict[str, Dict] = {
    # ----- Phase A: Ultralytics backend (yolo kind) -----
    "yolov8n": {
        "kind": "yolo",
        "ckpt_rel": "runs/baseline_v3/test_weights/yolov8n.pt",
        "config_rel": None,
        "extra_args": [],
    },
    "yolov8m": {
        "kind": "yolo",
        "ckpt_rel": "runs/baseline_v3/test_weights/yolov8m.pt",
        "config_rel": None,
        "extra_args": [],
    },
    "yolov5s": {
        "kind": "yolo",
        "ckpt_rel": "runs/baseline_v3/test_weights/yolov5s.pt",
        "config_rel": None,
        "extra_args": [],
    },
    "yolov5m": {
        "kind": "yolo",
        "ckpt_rel": "runs/baseline_v3/test_weights/yolov5m.pt",
        "config_rel": None,
        "extra_args": [],
    },
    "rtdetr-l": {
        "kind": "yolo",  # Ultralytics 也用 YOLO 类加载 rtdetr-l.pt
        "ckpt_rel": "runs/baseline_v3/test_weights/rtdetr-l.pt",
        "config_rel": None,
        "extra_args": [],
    },
    # ----- Phase B: MMDet backend (mmdet kind) — 等 Phase A 跑完再启用 -----
    "retinanet": {
        "kind": "mmdet",
        "ckpt_rel": "runs/baseline_v3/test_weights/retinanet_best_coco_bbox_mAP_epoch_1.pth",
        "config_rel": "baseline/configs/retinanet.py",
        "extra_args": [],
    },
    "faster_rcnn": {
        "kind": "mmdet",
        "ckpt_rel": "runs/baseline_v3/test_weights/faster_rcnn_best_coco_bbox_mAP_epoch_2.pth",
        "config_rel": "baseline/configs/faster_rcnn.py",
        "extra_args": [],
    },
    "cascade_rcnn": {
        "kind": "mmdet",
        "ckpt_rel": "runs/baseline_v3/test_weights/cascade_rcnn_best_coco_bbox_mAP_epoch_5.pth",
        "config_rel": "baseline/configs/cascade_rcnn.py",
        "extra_args": [],
    },
    "centernet": {
        "kind": "mmdet",
        "ckpt_rel": "runs/baseline_v3/test_weights/centernet_best_coco_bbox_mAP_epoch_2.pth",
        "config_rel": "baseline/configs/centernet.py",
        "extra_args": [],
    },
    "dino": {
        "kind": "mmdet",
        "ckpt_rel": "runs/baseline_v3/test_weights/dino_best_coco_bbox_mAP_epoch_1.pth",
        "config_rel": "baseline/configs/dino.py",
        "extra_args": [],
    },
}

# Tracker 注册：name → script
TRACKERS_REGISTRY: Dict[str, Dict] = {
    "deepsort":     {"script": str(OT_DIR / "deepsort.py")},
    "bytetrack":    {"script": str(OT_DIR / "bytetrack.py")},
    "deep_oc_sort": {"script": str(OT_DIR / "deep_oc_sort.py")},
    "strong_sort":  {"script": str(OT_DIR / "strong_sort.py")},
}

CMC_VARIANTS = ["sof"]  # 默认变体（不指定 --only_cmc 时用这个）
# 已知合法的 CMC 方法（仅做提示，--only_cmc 不强制校验，未知值会让 tracker subprocess 报错）
KNOWN_CMC_METHODS = {"none", "sof", "ecc", "orb", "sift"}

# Sequence 注册
SEQUENCES: List[Dict] = [
    {"name": "SceneC-2", "display": "SceneC-2", "frames_subdir": "SceneC/images/2",          "num_frames": 153, "camera": "定点"},
    {"name": "SceneC-3", "display": "SceneC-3", "frames_subdir": "SceneC/images/3",          "num_frames": 203, "camera": "推拍"},
    {"name": "SceneC-4", "display": "SceneC-4", "frames_subdir": "SceneC/images/4",          "num_frames": 201, "camera": "推拍"},
    {"name": "UAV-base-4",    "display": "UAV-base-4",    "frames_subdir": "UAV-Base-1.14-full/images/4",   "num_frames": 113, "camera": "推拍"},
    {"name": "UAV-base-6",    "display": "UAV-base-6",    "frames_subdir": "UAV-Base-1.14-full/images/6",   "num_frames": 273, "camera": "环绕"},
]

CONF_THRESH = 0.3


# =========================
# 子进程调用
# =========================

def run_subprocess(cmd: List[str], log_path: Optional[Path] = None) -> int:
    print("[CMD]", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        # tail 给个提示
        print("[ERROR] returncode =", proc.returncode)
        tail = proc.stdout.splitlines()[-30:]
        for ln in tail:
            print("  ", ln)
    return proc.returncode


def run_detect(
    detector_name: str,
    detector_cfg: Dict,
    toolkits_root: Path,
    frames_dir: Path,
    output_dir: Path,
    timing_csv: Path,
    python_exec: str,
    device: str,
    overlap: int = 100,
    patch_size: int = 640,
) -> bool:
    ckpt_path = toolkits_root / detector_cfg["ckpt_rel"]
    if not ckpt_path.is_file():
        print(f"[ERROR] detector ckpt 不存在: {ckpt_path}")
        return False

    output_dir.mkdir(parents=True, exist_ok=True)

    if detector_cfg["kind"] == "yolo":
        script = str(PIPELINE_DIR / "detect_script.py")
        cmd = [
            python_exec, script,
            "--model", str(ckpt_path),
            "--input_dir", str(frames_dir),
            "--output_dir", str(output_dir),
            "--timing_csv", str(timing_csv),
            "--crop_size", str(patch_size),
            "--overlap", str(overlap),
            "--device", device,
        ]
    elif detector_cfg["kind"] == "mmdet":
        config_path = toolkits_root / detector_cfg["config_rel"]
        if not config_path.is_file():
            print(f"[ERROR] mmdet config 不存在: {config_path}")
            return False
        script = str(PIPELINE_DIR / "detect_script_mmdet.py")
        cmd = [
            python_exec, script,
            "--config", str(config_path),
            "--ckpt", str(ckpt_path),
            "--input_dir", str(frames_dir),
            "--output_dir", str(output_dir),
            "--timing_csv", str(timing_csv),
            "--patch_size", str(patch_size),
            "--overlap", str(overlap),
            "--device", device,
        ]
    else:
        print(f"[ERROR] 未知 detector kind: {detector_cfg['kind']}")
        return False

    cmd.extend(detector_cfg.get("extra_args", []))
    log_path = output_dir / "_detect_log.txt"
    return run_subprocess(cmd, log_path=log_path) == 0


def run_tracker(
    tracker_name: str,
    tracker_cfg: Dict,
    cmc: str,
    frames_dir: Path,
    detect_dir: Path,
    output_dir: Path,
    timing_csv: Path,
    python_exec: str,
    device: str,
    reid_weights: str,
) -> bool:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_exec, tracker_cfg["script"],
        "--frames_dir", str(frames_dir),
        "--detect_result_dir", str(detect_dir),
        "--output_dir", str(output_dir),
        "--conf_thresh", str(CONF_THRESH),
        "--cmc_method", cmc,
        "--timing_csv", str(timing_csv),
    ]
    if tracker_name in {"deep_oc_sort", "strong_sort"}:
        cmd.extend(["--reid_weights", reid_weights, "--device", device])

    log_path = output_dir / "_track_log.txt"
    return run_subprocess(cmd, log_path=log_path) == 0


# =========================
# 延迟合并
# =========================

def merge_latencies(
    detect_csv: Path,
    track_csv: Path,
    out_csv: Path,
) -> Dict[int, float]:
    """
    合并 detect + track 延迟 → frame_idx, load_s, detect_latency_s, track_latency_s, total_latency_s
    返回 {frame_idx: total_latency_s}

    total_latency_s = load_s + detect_latency_s + track_latency_s，即每帧端到端耗时，
    **含读盘 load_s**（cv2.imread）——与 s-HOTA 的延迟 k 口径一致。
    其中 detect_latency_s 是检测算法耗时（tile+infer+nms，不含读盘）。
    旧版 _detect_timing.csv 若无 load_s 列，该项按 0 计（退化为不含读盘）。
    """
    load: Dict[int, float] = {}
    det: Dict[int, float] = {}
    trk: Dict[int, float] = {}

    if detect_csv.is_file():
        with open(detect_csv, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    t = int(row["frame_idx"])
                    det[t] = float(row["detect_latency_s"])
                except (KeyError, ValueError):
                    continue
                # 读盘时间：老 CSV 可能没有 load_s 列 → 记 0
                try:
                    load[t] = float(row.get("load_s") or 0.0)
                except (TypeError, ValueError):
                    load[t] = 0.0

    if track_csv.is_file():
        with open(track_csv, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    t = int(row["frame_idx"])
                    trk[t] = float(row["track_latency_s"])
                except (KeyError, ValueError):
                    continue

    all_frames = sorted(set(det.keys()) | set(trk.keys()))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    total_by_frame: Dict[int, float] = {}
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "load_s", "detect_latency_s",
                    "track_latency_s", "total_latency_s"])
        for t in all_frames:
            ld = load.get(t, 0.0)
            d = det.get(t, 0.0)
            tr = trk.get(t, 0.0)
            tot = ld + d + tr   # 端到端含读盘，与 s-HOTA 的 k 口径一致
            total_by_frame[t] = tot
            w.writerow([t, f"{ld:.6f}", f"{d:.6f}", f"{tr:.6f}", f"{tot:.6f}"])

    return total_by_frame


# =========================
# 输出聚合
# =========================

@dataclass
class CombinationResult:
    detector: str
    tracker: str
    cmc: str
    P: float
    # class_id → seq_name → 三组 metrics
    per_seq: Dict[int, Dict[str, "ResultRow"]]


@dataclass
class ResultRow:
    seq_name: str
    num_frames: int
    warmup_count: int
    discarded_tail_count: int
    budget_dropped_count: int
    avg_latency: Optional[float]
    streaming: StreamingMetrics
    standard_full: StreamingMetrics
    standard_restricted: StreamingMetrics


def write_excel(
    output_xlsx: Path,
    combo_results: List[CombinationResult],
) -> None:
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment
    except ImportError:
        raise ImportError("缺少 openpyxl，请先 `pip install openpyxl`")

    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    header_fill = PatternFill("solid", fgColor="DDEBF7")
    title_font = Font(bold=True)
    avg_fill = PatternFill("solid", fgColor="FFF2CC")

    class_titles = {0: "Pedestrian(0)", 2: "Car(2)", 5: "Bus(5)", 7: "Truck(7)"}

    for class_id in CLASSES:
        ws = wb.create_sheet(title=f"class_{class_id}")

        ws.cell(row=1, column=1, value=class_titles[class_id]).font = title_font

        headers = [
            "Detector", "Tracker", "CMC", "P(s)", "测试项目",
            "N", "warmup", "tail_disc", "budget_dropped", "avg_latency_s",
            "sHOTA", "sDetA", "sAssA", "sIDF1", "sMOTA", "sMOTP", "sIDSW", "sIDs",
            "stdHOTA(full)", "stdDetA(full)", "stdAssA(full)",
            "stdHOTA(restrict)", "stdDetA(restrict)", "stdAssA(restrict)",
            "Δ=std-sHOTA",
        ]
        for c, h in enumerate(headers, start=1):
            cell = ws.cell(row=2, column=c, value=h)
            cell.font = title_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")

        row = 3
        for combo in combo_results:
            per_seq = combo.per_seq.get(class_id, {})
            if not per_seq:
                continue

            # 每序列（按 SEQUENCES 固定顺序）
            for seq in SEQUENCES:
                if seq["name"] not in per_seq:
                    continue
                rr = per_seq[seq["name"]]
                _fill_row(ws, row, combo, seq["display"], rr, is_avg=False)
                row += 1

            # 跨序列 AVG = TrackEval COMBINED（严格聚合，不是算术平均）
            if "__AVG__" in per_seq:
                _fill_row(ws, row, combo, "COMBINED", per_seq["__AVG__"],
                          is_avg=True, fill=avg_fill)
                row += 1

        # 列宽
        widths = [12, 14, 6, 6, 16, 6, 8, 9, 13, 13,
                  8, 8, 8, 8, 8, 8, 8, 8,
                  13, 13, 13, 14, 14, 14, 12]
        for i, w in enumerate(widths, start=1):
            ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w

    wb.save(output_xlsx)


def _fill_row(ws, row: int, combo: "CombinationResult", item_name: str,
              rr: "ResultRow", is_avg: bool = False, fill=None) -> None:
    from openpyxl.styles import Font
    cells = [
        combo.detector, combo.tracker, combo.cmc, combo.P, item_name,
        rr.num_frames, rr.warmup_count, rr.discarded_tail_count, rr.budget_dropped_count,
        _round(rr.avg_latency),
        _round(rr.streaming.HOTA),    _round(rr.streaming.DetA),
        _round(rr.streaming.AssA),    _round(rr.streaming.IDF1),
        _round(rr.streaming.MOTA),    _round(rr.streaming.MOTP),
        rr.streaming.IDSW,            rr.streaming.IDs,
        _round(rr.standard_full.HOTA), _round(rr.standard_full.DetA),
        _round(rr.standard_full.AssA),
        _round(rr.standard_restricted.HOTA),
        _round(rr.standard_restricted.DetA),
        _round(rr.standard_restricted.AssA),
        _delta(rr.standard_full.HOTA, rr.streaming.HOTA),
    ]
    for c, v in enumerate(cells, start=1):
        cell = ws.cell(row=row, column=c, value=v)
        if fill is not None:
            cell.fill = fill
        if is_avg:
            cell.font = Font(bold=True)


# NOTE: 跨序列 AVG 改为 TrackEval COMBINED（严格 HOTA 聚合，非算术平均）
# 直接由 run_multi_seq_eval 返回的 combined_* 字段构造，写入 per_seq["__AVG__"]。


def _round(x, n: int = 3):
    if x is None:
        return None
    try:
        return round(float(x), n)
    except (TypeError, ValueError):
        return x


def _delta(a, b):
    if a is None or b is None:
        return None
    try:
        return round(float(a) - float(b), 3)
    except (TypeError, ValueError):
        return None


# =========================
# 主流程
# =========================

def main():
    parser = argparse.ArgumentParser(description="streaming-HOTA 一键评测入口（Phase 1: default 模式）")
    parser.add_argument("--baseline_root", type=str, default=str(BASELINE_ROOT_DEFAULT))
    parser.add_argument("--frames_root", type=str, required=True, help="数据集根目录，如 /path/to/dataset")
    parser.add_argument("--toolkits_root", type=str, required=True,
                        help="HRAD-Dataset/toolkits 根目录（含 runs/baseline_v3/test_weights/）")
    parser.add_argument("--P", type=float, default=2.0, help="帧间隔（秒）")
    parser.add_argument(
        "--overlap",
        type=int,
        default=100,
        help="切块重叠像素数。YOLO 直接传 --overlap，MMDet 内部换算成 ratio。"
             "所有产物自动落到 detect_result/ov{overlap}/、OT_result_streaming/ov{overlap}/、"
             "streaming_hota_scores/ov{overlap}/ 子目录，避免不同 overlap 串数据。",
    )
    parser.add_argument("--patch_size", type=int, default=640, help="切块大小（与 detect 脚本一致）")
    parser.add_argument("--tau_budget", type=float, default=None, help="可选延迟预算（秒），不填则不施加")
    parser.add_argument("--only_seqs", type=str, default=None,
                        help="逗号分隔的序列名子集 (默认全跑 5 条)")
    parser.add_argument("--only_detectors", type=str, default=None,
                        help="逗号分隔的 detector 子集")
    parser.add_argument("--only_trackers", type=str, default=None,
                        help="逗号分隔的 tracker 子集")
    parser.add_argument("--only_cmc", type=str, default=None,
                        help="逗号分隔的 cmc 变体子集")
    parser.add_argument("--skip_detect", action="store_true", help="跳过检测（要求 detect_result/<detector>/<seq>/ 已就绪）")
    parser.add_argument("--skip_track", action="store_true", help="跳过跟踪")
    parser.add_argument("--python", type=str, default=sys.executable, help="Python 解释器")
    parser.add_argument("--device", type=str, default="cuda:0", help="GPU 设备")
    parser.add_argument("--reid_weights", type=str, default="osnet_x0_25_msmt17.pt")
    parser.add_argument("--output_xlsx", type=str, default=None)
    parser.add_argument("--ot_result_dirname", type=str, default="OT_result_streaming",
                        help="跟踪结果输出的顶层目录名（默认 OT_result_streaming）。"
                             "做 CMC 等专项消融时改成独立目录（如 OT_result_cmc），"
                             "避免覆盖/命中主实验的跟踪缓存；检测缓存与 GT 仍走原目录。")
    parser.add_argument("--scores_dirname", type=str, default="streaming_hota_scores",
                        help="评分中间产物的顶层目录名（默认 streaming_hota_scores），"
                             "与 --ot_result_dirname 配套改。")
    args = parser.parse_args()

    baseline_root = Path(args.baseline_root).resolve()
    frames_root = Path(args.frames_root).resolve()
    toolkits_root = Path(args.toolkits_root).resolve()
    output_xlsx = (Path(args.output_xlsx) if args.output_xlsx
                   else baseline_root / "streaming_hota_results.xlsx")

    # P 标签：用 :g 格式，整数 P 保持 "P2"（向后兼容旧目录），小数保留 "P2.5"。
    # 不能用 int(args.P)，否则 P=2.5 会被截成 P2 与 P=2 的 scores 目录撞名。
    p_tag = f"P{args.P:g}"

    # 按 overlap 分层，不同 overlap 不串数据
    ov_tag = f"ov{args.overlap}"
    detect_root = baseline_root / "detect_result" / ov_tag
    ot_root = baseline_root / args.ot_result_dirname / ov_tag
    scores_root = baseline_root / args.scores_dirname / ov_tag
    gt_root = baseline_root / "GT_OT"
    # TrackEval 临时布局放项目内，避免污染系统 /tmp 也避免空间问题
    tmp_eval_root = baseline_root / "tmp" / "streaming_eval"
    tmp_eval_root.mkdir(parents=True, exist_ok=True)
    print(f"Overlap   : {args.overlap}px  →  路径前缀 {ov_tag}/")

    if not gt_root.is_dir():
        raise FileNotFoundError(f"GT_OT 目录不存在: {gt_root}")

    # ---- 过滤集合 ----
    only_seqs = set(args.only_seqs.split(",")) if args.only_seqs else None
    only_dets = set(args.only_detectors.split(",")) if args.only_detectors else None
    only_trks = set(args.only_trackers.split(",")) if args.only_trackers else None
    only_cmcs = set(args.only_cmc.split(",")) if args.only_cmc else None

    seqs = [s for s in SEQUENCES if only_seqs is None or s["name"] in only_seqs]
    detectors = {k: v for k, v in DETECTORS_REGISTRY.items()
                 if only_dets is None or k in only_dets}
    # 自动注册：--only_detectors 里若有不在注册表、但按约定存在
    # runs/baseline_v3/test_weights/<name>.pt 的 YOLO 权重，就当 yolo detector 现场注册。
    # 这样新增 YOLO 系列模型只需放好 .pt，无需改上面的 DETECTORS_REGISTRY。
    if only_dets is not None:
        for name in sorted(only_dets - set(DETECTORS_REGISTRY.keys())):
            ckpt_rel = f"runs/baseline_v3/test_weights/{name}.pt"
            if (toolkits_root / ckpt_rel).is_file():
                detectors[name] = {
                    "kind": "yolo",
                    "ckpt_rel": ckpt_rel,
                    "config_rel": None,
                    "extra_args": [],
                }
                print(f"[AUTO-REG] YOLO detector '{name}' → {ckpt_rel}")
            elif (detect_root / name).is_dir():
                # 检测结果已在别处（如 D-FINE / RF-DETR 在各自 env 里预先跑好）生成，
                # 只做跟踪+评估。kind='precomputed' 不会被 run_detect 调用：
                # Phase 1 对已有 _detect_timing.csv+*.txt 的会 CACHE-HIT，配 --skip_detect 更明确。
                detectors[name] = {
                    "kind": "precomputed",
                    "ckpt_rel": None,
                    "config_rel": None,
                    "extra_args": [],
                }
                print(f"[AUTO-REG] precomputed detector '{name}' → {detect_root / name}  "
                      f"(检测已就绪，建议配 --skip_detect)")
            else:
                print(f"[WARN] 未知 detector '{name}'：既无 YOLO 权重 "
                      f"{toolkits_root / ckpt_rel}，也无预生成检测结果 {detect_root / name}，已跳过")
    trackers = {k: v for k, v in TRACKERS_REGISTRY.items()
                if only_trks is None or k in only_trks}
    # --only_cmc 优先：指定时直接用列表里的，不受 CMC_VARIANTS 白名单约束。
    # 这样能跑 ecc/orb/sift 等不在默认 variant 里的 CMC 方法做消融。
    if only_cmcs is not None:
        cmcs = sorted(only_cmcs)
        unknown = only_cmcs - KNOWN_CMC_METHODS
        if unknown:
            print(f"[WARN] 未知 CMC 方法 {sorted(unknown)}；tracker subprocess 可能会报错，"
                  f"已知合法: {sorted(KNOWN_CMC_METHODS)}")
    else:
        cmcs = list(CMC_VARIANTS)

    print(f"Detectors: {list(detectors.keys())}")
    print(f"Trackers : {list(trackers.keys())}")
    print(f"CMC      : {cmcs}")
    print(f"Sequences: {[s['name'] for s in seqs]}")
    print(f"P        : {args.P} s")
    print(f"tau_budget: {args.tau_budget}")

    overall_start = time.time()

    # ---- 阶段 1: 检测 ----
    det_total = len(detectors) * len(seqs)
    det_idx = 0
    det_runs = 0
    det_cache = 0
    det_phase_start = time.time()
    print(f"\n{'='*72}")
    print(f"  Phase 1 · Detect  共 {det_total} 个组合 ({len(detectors)} det × {len(seqs)} seq)")
    print(f"{'='*72}")

    for det_name, det_cfg in detectors.items():
        for seq in seqs:
            det_idx += 1
            prefix = f"[P1 {det_idx}/{det_total}]"
            frames_dir = frames_root / seq["frames_subdir"]
            det_out = detect_root / det_name / seq["name"]
            timing_csv = det_out / "_detect_timing.csv"

            if args.skip_detect:
                if not timing_csv.is_file():
                    print(f"{prefix} [WARN] --skip_detect 但 {timing_csv} 不存在")
                else:
                    print(f"{prefix} [SKIP] {det_name} × {seq['name']}")
                continue
            if timing_csv.is_file() and any(det_out.glob("*.txt")):
                det_cache += 1
                print(f"{prefix} [CACHE-HIT] detect: {det_name} × {seq['name']}")
                continue
            if not frames_dir.is_dir():
                print(f"{prefix} [WARN] frames dir 不存在: {frames_dir}")
                continue

            # ETA: 用已完成 real-run 的平均时间外推剩余
            eta_str = ""
            if det_runs > 0:
                avg = (time.time() - det_phase_start - 0) / det_runs
                remaining = det_total - det_idx + 1
                eta_str = f"  ETA≈{avg * remaining / 60:.1f}min"

            print(f"\n{prefix} [RUN] detect: {det_name} × {seq['name']}{eta_str}")
            run_t0 = time.time()
            ok = run_detect(
                detector_name=det_name,
                detector_cfg=det_cfg,
                toolkits_root=toolkits_root,
                frames_dir=frames_dir,
                output_dir=det_out,
                timing_csv=timing_csv,
                python_exec=args.python,
                device=args.device,
                overlap=args.overlap,
                patch_size=args.patch_size,
            )
            run_elapsed = time.time() - run_t0
            det_runs += 1
            if not ok:
                print(f"{prefix} [ERROR] detect 失败 ({det_name}, {seq['name']})")
            else:
                print(f"{prefix} done in {run_elapsed:.1f}s")

    det_phase_elapsed = time.time() - det_phase_start
    print(f"\n  Phase 1 完成: 实跑 {det_runs} / 缓存命中 {det_cache} / 总 {det_total}, "
          f"耗时 {det_phase_elapsed/60:.1f} min")

    # ---- 阶段 2: 跟踪 ----
    trk_total = len(detectors) * len(trackers) * len(cmcs) * len(seqs)
    trk_idx = 0
    trk_runs = 0
    trk_cache = 0
    trk_phase_start = time.time()
    print(f"\n{'='*72}")
    print(f"  Phase 2 · Track  共 {trk_total} 个组合 "
          f"({len(detectors)} det × {len(trackers)} trk × {len(cmcs)} cmc × {len(seqs)} seq)")
    print(f"{'='*72}")

    for det_name in detectors:
        for trk_name, trk_cfg in trackers.items():
            for cmc in cmcs:
                for seq in seqs:
                    trk_idx += 1
                    prefix = f"[P2 {trk_idx}/{trk_total}]"
                    frames_dir = frames_root / seq["frames_subdir"]
                    det_dir = detect_root / det_name / seq["name"]
                    trk_out = ot_root / det_name / f"{trk_name}_{cmc}" / seq["name"]
                    timing_csv = trk_out / "_track_timing.csv"

                    if args.skip_track:
                        if not timing_csv.is_file():
                            print(f"{prefix} [WARN] --skip_track 但 {timing_csv} 不存在")
                        else:
                            print(f"{prefix} [SKIP] {det_name}/{trk_name}_{cmc} × {seq['name']}")
                        continue
                    if timing_csv.is_file() and any(trk_out.rglob("result.txt")):
                        trk_cache += 1
                        print(f"{prefix} [CACHE-HIT] track: {det_name}/{trk_name}_{cmc} × {seq['name']}")
                        continue
                    if not det_dir.is_dir():
                        print(f"{prefix} [WARN] detect dir 不存在: {det_dir}")
                        continue

                    eta_str = ""
                    if trk_runs > 0:
                        avg = (time.time() - trk_phase_start) / trk_runs
                        remaining = trk_total - trk_idx + 1
                        eta_str = f"  ETA≈{avg * remaining / 60:.1f}min"

                    print(f"\n{prefix} [RUN] track: {det_name}/{trk_name}_{cmc} × {seq['name']}{eta_str}")
                    run_t0 = time.time()
                    ok = run_tracker(
                        tracker_name=trk_name,
                        tracker_cfg=trk_cfg,
                        cmc=cmc,
                        frames_dir=frames_dir,
                        detect_dir=det_dir,
                        output_dir=trk_out,
                        timing_csv=timing_csv,
                        python_exec=args.python,
                        device=args.device,
                        reid_weights=args.reid_weights,
                    )
                    run_elapsed = time.time() - run_t0
                    trk_runs += 1
                    if not ok:
                        print(f"{prefix} [ERROR] track 失败 ({det_name}, {trk_name}, {cmc}, {seq['name']})")
                    else:
                        print(f"{prefix} done in {run_elapsed:.1f}s")

    trk_phase_elapsed = time.time() - trk_phase_start
    print(f"\n  Phase 2 完成: 实跑 {trk_runs} / 缓存命中 {trk_cache} / 总 {trk_total}, "
          f"耗时 {trk_phase_elapsed/60:.1f} min")

    # ---- 阶段 3: 评估（TrackEval COMBINED 模式）----
    # 对每个 (detector, tracker, cmc, class)：所有序列一起喂给 TrackEval 一次，
    # per-seq 指标走 pedestrian_detailed.csv，AVG 行走 pedestrian_summary.txt 的 COMBINED。
    eval_total = len(detectors) * len(trackers) * len(cmcs)
    eval_idx = 0
    eval_phase_start = time.time()
    print(f"\n{'='*72}")
    print(f"  Phase 3 · Eval  共 {eval_total} 个组合 × {len(CLASSES)} class")
    print(f"{'='*72}")

    combo_results: List[CombinationResult] = []
    for det_name in detectors:
        for trk_name in trackers:
            for cmc in cmcs:
                eval_idx += 1
                eta_str = ""
                if eval_idx > 1:
                    avg = (time.time() - eval_phase_start) / (eval_idx - 1)
                    remaining = eval_total - eval_idx + 1
                    eta_str = f"  ETA≈{avg * remaining / 60:.1f}min"
                print(f"\n[P3 {eval_idx}/{eval_total}] eval: {det_name}/{trk_name}_{cmc}{eta_str}")
                combo_t0 = time.time()
                combo = CombinationResult(
                    detector=det_name, tracker=trk_name, cmc=cmc, P=args.P,
                    per_seq={cid: {} for cid in CLASSES},
                )

                # 1) 先按 seq 合并延迟，缓存 total_by_frame / avg_lat
                seq_lat_total: Dict[str, Dict[int, float]] = {}
                seq_avg_lat: Dict[str, Optional[float]] = {}
                for seq in seqs:
                    detect_csv = detect_root / det_name / seq["name"] / "_detect_timing.csv"
                    track_csv = ot_root / det_name / f"{trk_name}_{cmc}" / seq["name"] / "_track_timing.csv"
                    merged_csv = scores_root / f"{det_name}_{trk_name}_{cmc}_{p_tag}" / seq["name"] / "_merged_latency.csv"

                    if not detect_csv.is_file():
                        print(f"[SKIP-LAT] 缺 detect_timing: {detect_csv}")
                        continue
                    if not track_csv.is_file():
                        print(f"[SKIP-LAT] 缺 track_timing: {track_csv}")
                        continue

                    total_by_frame = merge_latencies(detect_csv, track_csv, merged_csv)
                    seq_lat_total[seq["name"]] = total_by_frame
                    seq_avg_lat[seq["name"]] = (
                        float(np.mean(list(total_by_frame.values()))) if total_by_frame else None
                    )

                # 2) 按 class 一次性多序列评估
                for class_id in CLASSES:
                    preps: List[PerSeqPrep] = []
                    seq_meta: Dict[str, Dict] = {}   # seq_name -> 元数据

                    for seq in seqs:
                        if seq["name"] not in seq_lat_total:
                            continue

                        gt_txt = gt_root / seq["name"] / f"{class_id}.txt"
                        tr_txt = (ot_root / det_name / f"{trk_name}_{cmc}"
                                  / seq["name"] / str(class_id) / "result.txt")

                        if not gt_txt.is_file():
                            continue  # 该序列无此类 GT

                        if not tr_txt.is_file():
                            tr_txt = scores_root / "_empty_tracker.txt"
                            tr_txt.parent.mkdir(parents=True, exist_ok=True)
                            tr_txt.write_text("", encoding="utf-8")

                        prep_dir = (scores_root / f"{det_name}_{trk_name}_{cmc}_{p_tag}"
                                    / seq["name"] / f"class_{class_id}")
                        try:
                            prep = prepare_one_seq(
                                tracker_result_txt=tr_txt,
                                gt_txt=gt_txt,
                                latency_by_frame=seq_lat_total[seq["name"]],
                                P=args.P,
                                num_frames=seq["num_frames"],
                                seq_name=f"{seq['name'].lower()}-{class_id}",
                                tau_budget=args.tau_budget,
                                output_dir=prep_dir,
                            )
                        except Exception as e:
                            print(f"[PREP-ERROR] ({det_name},{trk_name},{cmc},{seq['name']},class={class_id}): {e!r}")
                            continue

                        preps.append(prep)
                        seq_meta[prep.seq_name] = {
                            "display": seq["display"],
                            "num_frames": seq["num_frames"],
                            "warmup_count": prep.sched.warmup_count,
                            "discarded_tail_count": prep.sched.discarded_tail_count,
                            "budget_dropped_count": prep.sched.budget_dropped_count,
                            "avg_latency": seq_avg_lat.get(seq["name"]),
                            "seq_key": seq["name"],
                        }

                    if not preps:
                        print(f"[SKIP-CLASS] ({det_name},{trk_name},{cmc},class={class_id}) 没有可评估序列")
                        continue

                    multi_out_dir = (scores_root
                                     / f"{det_name}_{trk_name}_{cmc}_{p_tag}"
                                     / f"_combined_class_{class_id}")
                    try:
                        mres = run_multi_seq_eval(
                            preps=preps,
                            img_w=IMG_W,
                            img_h=IMG_H,
                            output_dir=multi_out_dir,
                            tmp_parent_dir=tmp_eval_root,
                        )
                    except Exception as e:
                        print(f"[EVAL-ERROR] ({det_name},{trk_name},{cmc},class={class_id}): {e!r}")
                        continue

                    # 3) 填 per-seq ResultRow
                    for prep in preps:
                        sn = prep.seq_name
                        meta = seq_meta[sn]
                        rr = ResultRow(
                            seq_name=meta["display"],
                            num_frames=meta["num_frames"],
                            warmup_count=meta["warmup_count"],
                            discarded_tail_count=meta["discarded_tail_count"],
                            budget_dropped_count=meta["budget_dropped_count"],
                            avg_latency=meta["avg_latency"],
                            streaming=mres.per_seq_streaming.get(sn, StreamingMetrics()),
                            standard_full=mres.per_seq_standard_full.get(sn, StreamingMetrics()),
                            standard_restricted=mres.per_seq_standard_restricted.get(sn, StreamingMetrics()),
                        )
                        combo.per_seq[class_id][meta["seq_key"]] = rr

                    # 4) AVG 行 = TrackEval COMBINED（严格聚合，非算术平均）
                    avg_row = ResultRow(
                        seq_name="AVG (TrackEval COMBINED)",
                        num_frames=int(np.sum([m["num_frames"] for m in seq_meta.values()])),
                        warmup_count=int(np.sum([m["warmup_count"] for m in seq_meta.values()])),
                        discarded_tail_count=int(np.sum([m["discarded_tail_count"] for m in seq_meta.values()])),
                        budget_dropped_count=int(np.sum([m["budget_dropped_count"] for m in seq_meta.values()])),
                        avg_latency=float(np.mean([
                            m["avg_latency"] for m in seq_meta.values()
                            if m["avg_latency"] is not None
                        ])) if seq_meta else None,
                        streaming=mres.combined_streaming,
                        standard_full=mres.combined_standard_full,
                        standard_restricted=mres.combined_standard_restricted,
                    )
                    combo.per_seq[class_id]["__AVG__"] = avg_row

                combo_results.append(combo)
                combo_elapsed = time.time() - combo_t0
                print(f"  [P3 {eval_idx}/{eval_total}] done in {combo_elapsed:.1f}s")

    eval_phase_elapsed = time.time() - eval_phase_start
    print(f"\n  Phase 3 完成: {eval_total} 个组合, 耗时 {eval_phase_elapsed/60:.1f} min")

    # ---- 阶段 4: 写 Excel ----
    write_excel(output_xlsx, combo_results)
    overall_elapsed = time.time() - overall_start
    print(f"\n{'='*72}")
    print(f"  [DONE] streaming-HOTA 汇总写入: {output_xlsx}")
    print(f"  总耗时: {overall_elapsed/60:.1f} min")
    print(f"  Phase 1: {det_phase_elapsed/60:.1f} min "
          f"({det_runs} 实跑 + {det_cache} 缓存)")
    print(f"  Phase 2: {trk_phase_elapsed/60:.1f} min "
          f"({trk_runs} 实跑 + {trk_cache} 缓存)")
    print(f"  Phase 3: {eval_phase_elapsed/60:.1f} min ({eval_total} 组合)")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
