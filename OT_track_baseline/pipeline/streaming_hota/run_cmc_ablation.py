"""
run_cmc_ablation.py — CMC 消融实验入口（独立流程，与 streaming-HOTA 不共用目录）
================================================================================
专门做"跟踪算法 × CMC 方法"的消融对比：

  trackers: strong_sort, deep_oc_sort  (只有这两个支持 CMC)
  cmc     : none, sof, ecc, orb, sift  (5 个变体)
  detectors: 任意已有 detect_result/ov{overlap}/<detector>/<seq>/ 的检测器

目录布局 (cmc-first，方便按 CMC 维度比较)：

  detect_result/ov{overlap}/<detector>/<seq>/             ← 复用，不动
  OT_result_cmc/<cmc>/<detector>/<tracker>/<seq>/<class>/result.txt
                                          /_track_timing.csv
  cmc_ablation_scores/<cmc>/<detector>/<tracker>/
      <seq>/class_<cid>/   (per-seq 准备文件，可选)
      _combined_class_<cid>/  (TrackEval 输出, 多 seq COMBINED)

输出 Excel:
  cmc_ablation.xlsx  ── 4 个 sheet (class_0/2/5/7)
                       每行: (Detector, Tracker, CMC, 测试项目)
                       per-seq + 1 个 COMBINED (TrackEval 严格聚合)

用法
----
  python pipeline/streaming_hota/run_cmc_ablation.py \\
      --baseline_root /path/to/project/OT_track_baseline \\
      --frames_root   /path/to/dataset \\
      --toolkits_root /path/to/project/toolkits \\
      --overlap 100 \\
      --only_detectors cascade_rcnn,yolov8n,rtdetr-l \\
      --only_cmc none,sof,ecc,orb,sift \\
      --output_xlsx cmc_ablation.xlsx
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# numpy 兼容补丁（TrackEval 依赖）
import numpy as np

if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "bool"):
    np.bool = bool


# 复用 streaming_eval 里的 TrackEval 接口和数据规范化
from streaming_eval import (  # type: ignore
    PerSeqPrep,
    SeqSpec,
    StreamingMetrics,
    dedup_tracker_rows,
    evaluate_multi_seq_with_trackeval,
    normalize_gt_rows,
    normalize_tracker_rows,
    prepare_one_seq,
    read_csv_rows,
    run_multi_seq_eval,
)


# =========================
# 配置
# =========================

PIPELINE_DIR = Path(__file__).resolve().parents[1]
OT_DIR = PIPELINE_DIR / "OT"

CLASSES = [0, 2, 5, 7]
CLASS_TITLE = {0: "Pedestrian(0)", 2: "Car(2)", 5: "Bus(5)", 7: "Truck(7)"}

IMG_W = 12768
IMG_H = 9564

# 只考虑支持 CMC 的两个 tracker
TRACKERS_REGISTRY: Dict[str, Dict] = {
    "strong_sort":  {"script": str(OT_DIR / "strong_sort.py")},
    "deep_oc_sort": {"script": str(OT_DIR / "deep_oc_sort.py")},
}

# 默认的 CMC 集合（命令行 --only_cmc 可覆盖任意值）
DEFAULT_CMCS = ["none", "sof", "ecc", "orb", "sift"]

# Detector 注册（同 run_streaming_hota.py 但只列出常用）
DETECTORS_REGISTRY: Dict[str, Dict] = {
    "yolov8n":      {"kind": "yolo",  "ckpt_rel": "runs/baseline_v3/test_weights/yolov8n.pt"},
    "yolov8m":      {"kind": "yolo",  "ckpt_rel": "runs/baseline_v3/test_weights/yolov8m.pt"},
    "yolov5s":      {"kind": "yolo",  "ckpt_rel": "runs/baseline_v3/test_weights/yolov5s.pt"},
    "yolov5m":      {"kind": "yolo",  "ckpt_rel": "runs/baseline_v3/test_weights/yolov5m.pt"},
    "rtdetr-l":     {"kind": "yolo",  "ckpt_rel": "runs/baseline_v3/test_weights/rtdetr-l.pt"},
    "retinanet":    {"kind": "mmdet", "ckpt_rel": "runs/baseline_v3/test_weights/retinanet_best_coco_bbox_mAP_epoch_1.pth",   "config_rel": "baseline/configs/retinanet.py"},
    "faster_rcnn":  {"kind": "mmdet", "ckpt_rel": "runs/baseline_v3/test_weights/faster_rcnn_best_coco_bbox_mAP_epoch_2.pth", "config_rel": "baseline/configs/faster_rcnn.py"},
    "cascade_rcnn": {"kind": "mmdet", "ckpt_rel": "runs/baseline_v3/test_weights/cascade_rcnn_best_coco_bbox_mAP_epoch_5.pth","config_rel": "baseline/configs/cascade_rcnn.py"},
    "centernet":    {"kind": "mmdet", "ckpt_rel": "runs/baseline_v3/test_weights/centernet_best_coco_bbox_mAP_epoch_2.pth",   "config_rel": "baseline/configs/centernet.py"},
    "dino":         {"kind": "mmdet", "ckpt_rel": "runs/baseline_v3/test_weights/dino_best_coco_bbox_mAP_epoch_1.pth",         "config_rel": "baseline/configs/dino.py"},
}

# 序列
SEQUENCES: List[Dict] = [
    {"name": "SceneC-2", "display": "SceneC-2", "frames_subdir": "SceneC/images/2",        "num_frames": 153},
    {"name": "SceneC-3", "display": "SceneC-3", "frames_subdir": "SceneC/images/3",        "num_frames": 203},
    {"name": "SceneC-4", "display": "SceneC-4", "frames_subdir": "SceneC/images/4",        "num_frames": 201},
    {"name": "UAV-base-4",    "display": "UAV-base-4",    "frames_subdir": "UAV-Base-1.14-full/images/4", "num_frames": 113},
    {"name": "UAV-base-6",    "display": "UAV-base-6",    "frames_subdir": "UAV-Base-1.14-full/images/6", "num_frames": 273},
]

CONF_THRESH = 0.6


# =========================
# 数据类
# =========================

@dataclass
class ResultRow:
    seq_name: str
    num_frames: int
    # 标准 HOTA (offline, 不剔 warmup)
    standard: StreamingMetrics = field(default_factory=StreamingMetrics)
    # 流式 HOTA (按 schedule 选 s*，不补偿)
    streaming: StreamingMetrics = field(default_factory=StreamingMetrics)
    # 时间轴元数据 (streaming only)
    warmup_count: int = 0
    discarded_tail_count: int = 0
    avg_latency_s: Optional[float] = None


@dataclass
class ComboResult:
    detector: str
    tracker: str
    cmc: str
    # class_id → seq_key → ResultRow  (含 __COMBINED__)
    per_class: Dict[int, Dict[str, ResultRow]] = field(default_factory=dict)


# =========================
# 子进程调用 (复用 run_streaming_hota.py 同款逻辑，但精简)
# =========================

def run_subprocess(cmd: List[str], log_path: Optional[Path] = None) -> int:
    print("  [CMD]", " ".join(cmd))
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
        print("  [ERROR] returncode =", proc.returncode)
        for ln in proc.stdout.splitlines()[-30:]:
            print("    ", ln)
    return proc.returncode


def run_tracker(
    tracker_name: str,
    tracker_script: str,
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
        python_exec, tracker_script,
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
# 延迟合并 (供 streaming-HOTA 用)
# =========================

def merge_latencies(detect_csv: Path, track_csv: Path) -> Dict[int, float]:
    """
    {frame_idx: detect_latency + track_latency}
    缺哪个用 0；都缺则返回空字典。
    检测的 timing 字段可能是 detect_latency_s (新版本) 或者旧版 (没 load_s 拆分)。
    """
    det: Dict[int, float] = {}
    trk: Dict[int, float] = {}

    if detect_csv.is_file():
        with open(detect_csv, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    t = int(row["frame_idx"])
                except (KeyError, ValueError):
                    continue
                v = row.get("detect_latency_s") or row.get("infer_s") or 0
                try:
                    det[t] = float(v)
                except ValueError:
                    pass

    if track_csv.is_file():
        with open(track_csv, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    t = int(row["frame_idx"])
                    trk[t] = float(row["track_latency_s"])
                except (KeyError, ValueError):
                    continue

    all_frames = sorted(set(det.keys()) | set(trk.keys()))
    return {t: det.get(t, 0.0) + trk.get(t, 0.0) for t in all_frames}


# =========================
# 主流程
# =========================

def main():
    parser = argparse.ArgumentParser(
        description="CMC 消融实验：strong_sort/deep_oc_sort × {none,sof,ecc,orb,sift}"
    )
    parser.add_argument("--baseline_root", required=True,
                        help="OT_track_baseline 根目录 (含 GT_OT/ + detect_result/)")
    parser.add_argument("--frames_root", required=True, help="数据集帧根目录, e.g. /path/to/dataset")
    parser.add_argument("--toolkits_root", required=True, help="toolkits 根目录")
    parser.add_argument("--overlap", type=int, default=100,
                        help="使用 detect_result/ov{overlap}/<det>/<seq>/ 下的检测产物")
    parser.add_argument("--P", type=float, default=2.0,
                        help="帧间隔（秒）；streaming-HOTA 时间轴用")
    parser.add_argument("--tau_budget", type=float, default=None,
                        help="可选延迟预算（秒）；超预算的帧视为没产出")
    parser.add_argument("--only_detectors", type=str, required=True,
                        help="逗号分隔的 detector 列表，例如 cascade_rcnn,yolov8n,rtdetr-l")
    parser.add_argument("--only_trackers", type=str, default="strong_sort,deep_oc_sort",
                        help="逗号分隔的 tracker；默认 strong_sort,deep_oc_sort")
    parser.add_argument("--only_cmc", type=str, default=",".join(DEFAULT_CMCS),
                        help=f"逗号分隔的 CMC 方法；默认 {DEFAULT_CMCS}")
    parser.add_argument("--only_seqs", type=str, default=None,
                        help="逗号分隔的序列子集；默认全 5 条")
    parser.add_argument("--skip_track", action="store_true",
                        help="跳过跟踪，仅评估已有 OT_result_cmc 数据")
    parser.add_argument("--python", type=str, default=sys.executable, help="Python 解释器")
    parser.add_argument("--device", type=str, default="cuda:0", help="GPU 设备")
    parser.add_argument("--reid_weights", type=str, default="osnet_x0_25_msmt17.pt")
    parser.add_argument("--output_xlsx", type=str, default=None,
                        help="默认 baseline_root/cmc_ablation.xlsx")
    args = parser.parse_args()

    baseline_root = Path(args.baseline_root).resolve()
    frames_root = Path(args.frames_root).resolve()
    toolkits_root = Path(args.toolkits_root).resolve()

    detect_root = baseline_root / "detect_result" / f"ov{args.overlap}"
    ot_root = baseline_root / "OT_result_cmc"
    scores_root = baseline_root / "cmc_ablation_scores"
    gt_root = baseline_root / "GT_OT"
    tmp_eval_root = baseline_root / "tmp" / "cmc_ablation_eval"
    tmp_eval_root.mkdir(parents=True, exist_ok=True)

    if not gt_root.is_dir():
        raise FileNotFoundError(f"GT_OT 目录不存在: {gt_root}")
    if not detect_root.is_dir():
        raise FileNotFoundError(f"detect_result 目录不存在: {detect_root}  "
                                f"(先用 run_streaming_hota.py 跑 Phase 1 检测，或 sweep_overlap.sh)")

    output_xlsx = (Path(args.output_xlsx) if args.output_xlsx
                   else baseline_root / "cmc_ablation.xlsx")

    # 过滤集合
    only_dets = set(args.only_detectors.split(","))
    only_trks = set(args.only_trackers.split(","))
    only_cmcs = set(args.only_cmc.split(","))
    only_seqs = set(args.only_seqs.split(",")) if args.only_seqs else None

    detectors = {k: v for k, v in DETECTORS_REGISTRY.items() if k in only_dets}
    trackers = {k: v for k, v in TRACKERS_REGISTRY.items() if k in only_trks}
    cmcs = sorted(only_cmcs)
    seqs = [s for s in SEQUENCES if (only_seqs is None or s["name"] in only_seqs)]

    if not detectors:
        raise SystemExit(f"[ERROR] 没有有效 detector，--only_detectors 给的是 {only_dets}")
    if not trackers:
        raise SystemExit(f"[ERROR] 没有有效 tracker，--only_trackers 给的是 {only_trks}")

    print(f"{'='*72}")
    print(f"  CMC Ablation Experiment")
    print(f"  Detectors : {list(detectors.keys())}")
    print(f"  Trackers  : {list(trackers.keys())}")
    print(f"  CMC       : {cmcs}")
    print(f"  Sequences : {[s['name'] for s in seqs]}")
    print(f"  overlap   : {args.overlap}px  → detect_root={detect_root}")
    print(f"  OT root   : {ot_root}")
    print(f"  Scores    : {scores_root}")
    print(f"  Output    : {output_xlsx}")
    print(f"{'='*72}")

    overall_start = time.time()

    # ---- Phase 1: Tracking ----
    n_track_total = len(cmcs) * len(detectors) * len(trackers) * len(seqs)
    n_track_idx = 0
    n_track_run = 0
    n_track_cache = 0
    track_start = time.time()

    print(f"\n{'='*72}")
    print(f"  Phase 1 · Tracking  共 {n_track_total} 个组合 "
          f"({len(cmcs)} cmc × {len(detectors)} det × {len(trackers)} trk × {len(seqs)} seq)")
    print(f"{'='*72}")

    for cmc in cmcs:
        for det_name, det_cfg in detectors.items():
            for trk_name, trk_cfg in trackers.items():
                for seq in seqs:
                    n_track_idx += 1
                    prefix = f"[T1 {n_track_idx}/{n_track_total}]"

                    frames_dir = frames_root / seq["frames_subdir"]
                    det_dir = detect_root / det_name / seq["name"]
                    # cmc-first 路径
                    trk_out = ot_root / cmc / det_name / trk_name / seq["name"]
                    timing_csv = trk_out / "_track_timing.csv"

                    tag = f"{cmc}/{det_name}/{trk_name} × {seq['name']}"

                    if args.skip_track:
                        if not timing_csv.is_file():
                            print(f"{prefix} [WARN] --skip_track 但 {timing_csv} 不存在")
                        continue

                    if timing_csv.is_file() and any(trk_out.rglob("result.txt")):
                        n_track_cache += 1
                        print(f"{prefix} [CACHE-HIT] {tag}")
                        continue

                    if not det_dir.is_dir() or not any(det_dir.glob("*.txt")):
                        print(f"{prefix} [WARN] detect 缺失: {det_dir}")
                        continue

                    eta_str = ""
                    if n_track_run > 0:
                        avg = (time.time() - track_start) / n_track_run
                        remaining = n_track_total - n_track_idx + 1
                        eta_str = f"  ETA≈{avg * remaining / 60:.1f}min"

                    print(f"\n{prefix} [RUN] {tag}{eta_str}")
                    t0 = time.time()
                    ok = run_tracker(
                        tracker_name=trk_name,
                        tracker_script=trk_cfg["script"],
                        cmc=cmc,
                        frames_dir=frames_dir,
                        detect_dir=det_dir,
                        output_dir=trk_out,
                        timing_csv=timing_csv,
                        python_exec=args.python,
                        device=args.device,
                        reid_weights=args.reid_weights,
                    )
                    elapsed = time.time() - t0
                    n_track_run += 1
                    if not ok:
                        print(f"{prefix} [ERROR] track 失败: {tag}")
                    else:
                        print(f"{prefix} done in {elapsed:.1f}s")

    track_elapsed = time.time() - track_start
    print(f"\n  Phase 1 完成: 实跑 {n_track_run} / 缓存 {n_track_cache} / 总 {n_track_total}, "
          f"耗时 {track_elapsed/60:.1f} min")

    # ---- Phase 2: Evaluation ----
    n_combo_total = len(cmcs) * len(detectors) * len(trackers)
    n_combo_idx = 0
    eval_start = time.time()

    print(f"\n{'='*72}")
    print(f"  Phase 2 · Evaluation (TrackEval COMBINED)  共 {n_combo_total} 个 (cmc,det,trk) 组合")
    print(f"{'='*72}")

    combo_results: List[ComboResult] = []
    for cmc in cmcs:
        for det_name in detectors:
            for trk_name in trackers:
                n_combo_idx += 1
                eta_str = ""
                if n_combo_idx > 1:
                    avg = (time.time() - eval_start) / (n_combo_idx - 1)
                    remaining = n_combo_total - n_combo_idx + 1
                    eta_str = f"  ETA≈{avg * remaining / 60:.1f}min"

                print(f"\n[T2 {n_combo_idx}/{n_combo_total}] eval: {cmc}/{det_name}/{trk_name}{eta_str}")
                cr = ComboResult(detector=det_name, tracker=trk_name, cmc=cmc,
                                 per_class={cid: {} for cid in CLASSES})

                # 1) 按 seq 合并延迟（每个 seq 一次）
                seq_lat_total: Dict[str, Dict[int, float]] = {}
                seq_avg_lat: Dict[str, Optional[float]] = {}
                for seq in seqs:
                    detect_csv = detect_root / det_name / seq["name"] / "_detect_timing.csv"
                    track_csv = (ot_root / cmc / det_name / trk_name
                                 / seq["name"] / "_track_timing.csv")
                    lat = merge_latencies(detect_csv, track_csv)
                    if lat:
                        seq_lat_total[seq["name"]] = lat
                        seq_avg_lat[seq["name"]] = float(np.mean(list(lat.values())))

                # 2) 每个 class 单独喂 TrackEval (streaming + standard 一次性出)
                for class_id in CLASSES:
                    preps: List[PerSeqPrep] = []
                    seq_meta: Dict[str, Dict] = {}  # prep.seq_name → 元数据

                    for seq in seqs:
                        if seq["name"] not in seq_lat_total:
                            # 没有 timing 数据，沿用 standard-only 退化路径：
                            # 用零延迟，等价于 streaming = standard
                            seq_lat_total.setdefault(seq["name"], {})

                        gt_txt = gt_root / seq["name"] / f"{class_id}.txt"
                        tr_txt = (ot_root / cmc / det_name / trk_name
                                  / seq["name"] / str(class_id) / "result.txt")
                        if not gt_txt.is_file():
                            continue
                        # tracker 没产出该类 → 当作空 tracker
                        if not tr_txt.is_file():
                            tr_txt = scores_root / "_empty_tracker.txt"
                            tr_txt.parent.mkdir(parents=True, exist_ok=True)
                            tr_txt.write_text("", encoding="utf-8")

                        try:
                            prep = prepare_one_seq(
                                tracker_result_txt=tr_txt,
                                gt_txt=gt_txt,
                                latency_by_frame=seq_lat_total[seq["name"]],
                                P=args.P,
                                num_frames=seq["num_frames"],
                                seq_name=f"{seq['name'].lower()}-{class_id}",
                                tau_budget=args.tau_budget,
                                output_dir=None,
                            )
                        except Exception as e:
                            print(f"  [PREP-ERROR] {seq['name']} class={class_id}: {e!r}")
                            continue

                        preps.append(prep)
                        seq_meta[prep.seq_name] = {
                            "display": seq["display"],
                            "num_frames": seq["num_frames"],
                            "warmup_count": prep.sched.warmup_count,
                            "discarded_tail_count": prep.sched.discarded_tail_count,
                            "avg_latency_s": seq_avg_lat.get(seq["name"]),
                        }

                    if not preps:
                        continue

                    eval_out = (scores_root / cmc / det_name / trk_name
                                / f"_combined_class_{class_id}")
                    try:
                        mres = run_multi_seq_eval(
                            preps=preps,
                            img_w=IMG_W,
                            img_h=IMG_H,
                            output_dir=eval_out,
                            tmp_parent_dir=tmp_eval_root,
                        )
                    except Exception as e:
                        print(f"  [EVAL-ERROR] class={class_id}: {e!r}")
                        continue

                    # per-seq + COMBINED；同时填 standard 和 streaming
                    for prep in preps:
                        sn = prep.seq_name
                        meta = seq_meta[sn]
                        cr.per_class[class_id][meta["display"]] = ResultRow(
                            seq_name=meta["display"],
                            num_frames=meta["num_frames"],
                            standard=mres.per_seq_standard_full.get(sn, StreamingMetrics()),
                            streaming=mres.per_seq_streaming.get(sn, StreamingMetrics()),
                            warmup_count=meta["warmup_count"],
                            discarded_tail_count=meta["discarded_tail_count"],
                            avg_latency_s=meta["avg_latency_s"],
                        )
                    avg_lat_vals = [m["avg_latency_s"] for m in seq_meta.values()
                                    if m["avg_latency_s"] is not None]
                    cr.per_class[class_id]["__COMBINED__"] = ResultRow(
                        seq_name="COMBINED",
                        num_frames=sum(m["num_frames"] for m in seq_meta.values()),
                        standard=mres.combined_standard_full,
                        streaming=mres.combined_streaming,
                        warmup_count=sum(m["warmup_count"] for m in seq_meta.values()),
                        discarded_tail_count=sum(m["discarded_tail_count"]
                                                  for m in seq_meta.values()),
                        avg_latency_s=(float(np.mean(avg_lat_vals)) if avg_lat_vals else None),
                    )

                combo_results.append(cr)

    eval_elapsed = time.time() - eval_start
    print(f"\n  Phase 2 完成: {n_combo_total} 个组合, 耗时 {eval_elapsed/60:.1f} min")

    # ---- Phase 3: Excel ----
    write_excel(output_xlsx, combo_results, seqs, args)

    total_elapsed = time.time() - overall_start
    print(f"\n{'='*72}")
    print(f"  [DONE] CMC 消融结果写入: {output_xlsx}")
    print(f"  总耗时: {total_elapsed/60:.1f} min")
    print(f"    Phase 1 Tracking: {track_elapsed/60:.1f} min "
          f"({n_track_run} 实跑 + {n_track_cache} 缓存)")
    print(f"    Phase 2 Eval    : {eval_elapsed/60:.1f} min ({n_combo_total} 组合)")
    print(f"{'='*72}")


# =========================
# Excel
# =========================

def write_excel(output_xlsx: Path, combo_results: List[ComboResult],
                seqs: List[Dict], args) -> None:
    try:
        import openpyxl
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        raise ImportError("缺少 openpyxl，请 pip install openpyxl")

    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    header_fill = PatternFill("solid", fgColor="DDEBF7")
    combined_fill = PatternFill("solid", fgColor="FFF2CC")
    bold = Font(bold=True)
    center = Alignment(horizontal="center", vertical="center")

    # 排序优先级：CMC → Detector → Tracker
    combo_results = sorted(
        combo_results,
        key=lambda c: (c.cmc, c.detector, c.tracker),
    )

    # 18 列布局：左边 5 列元数据，中间 5 列 standard HOTA，右边 5 列 sHOTA，最后 IDSW/IDs/Δ
    headers = [
        "Detector", "Tracker", "CMC", "测试项目", "N",
        # 时间轴元数据 (streaming only)
        "warmup", "avg_lat_s",
        # 标准 HOTA (offline)
        "HOTA", "DetA", "AssA", "IDF1", "MOTA",
        # 流式 HOTA
        "sHOTA", "sDetA", "sAssA", "sIDF1", "sMOTA",
        # 计数 + Δ
        "IDSW", "IDs", "Δ=H-sH",
    ]

    for class_id in CLASSES:
        ws = wb.create_sheet(title=f"class_{class_id}")
        ws.cell(row=1, column=1, value=CLASS_TITLE[class_id]).font = bold
        for c, h in enumerate(headers, start=1):
            cell = ws.cell(row=2, column=c, value=h)
            cell.font = bold
            cell.fill = header_fill
            cell.alignment = center

        row = 3
        for combo in combo_results:
            per_seq = combo.per_class.get(class_id, {})
            if not per_seq:
                continue
            for seq in seqs:
                key = seq["display"]
                if key not in per_seq:
                    continue
                rr = per_seq[key]
                _fill_row(ws, row, combo, rr, is_combined=False)
                row += 1
            if "__COMBINED__" in per_seq:
                rr = per_seq["__COMBINED__"]
                _fill_row(ws, row, combo, rr,
                          is_combined=True, fill=combined_fill)
                row += 1

        widths = [12, 14, 6, 24, 6,
                  7, 9,
                  7, 7, 7, 7, 7,
                  7, 7, 7, 7, 7,
                  6, 6, 8]
        for i, w in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(i)].width = w

    wb.save(output_xlsx)


def _fill_row(ws, row: int, combo: ComboResult, rr: ResultRow,
              is_combined: bool = False, fill=None) -> None:
    from openpyxl.styles import Font
    std = rr.standard
    strm = rr.streaming
    delta = None
    if std.HOTA is not None and strm.HOTA is not None:
        try:
            delta = round(float(std.HOTA) - float(strm.HOTA), 3)
        except (TypeError, ValueError):
            delta = None

    cells = [
        combo.detector, combo.tracker, combo.cmc, rr.seq_name, rr.num_frames,
        rr.warmup_count, _r(rr.avg_latency_s, 3),
        _r(std.HOTA),  _r(std.DetA),  _r(std.AssA),  _r(std.IDF1),  _r(std.MOTA),
        _r(strm.HOTA), _r(strm.DetA), _r(strm.AssA), _r(strm.IDF1), _r(strm.MOTA),
        std.IDSW, std.IDs, delta,
    ]
    for c, v in enumerate(cells, start=1):
        cell = ws.cell(row=row, column=c, value=v)
        if fill is not None:
            cell.fill = fill
        if is_combined:
            cell.font = Font(bold=True)


def _r(x, n: int = 3):
    if x is None:
        return None
    if isinstance(x, int):
        return x
    try:
        return round(float(x), n)
    except (ValueError, TypeError):
        return x


if __name__ == "__main__":
    main()
