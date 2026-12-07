"""
evaluation/streaming_hota.py
============================
Phase 3 评测。**不重写** streaming-HOTA 核心算法 —— 直接 import 复用
OT_track_baseline/pipeline/streaming_hota/streaming_eval.py（干净、seq 无关）。

本模块只负责 config 驱动的编排：
  - 合并 detect+track 逐帧延迟
  - 每 (detector,tracker,cmc,class) 多序列 COMBINED 评测
  - 写 Excel 汇总

序列列表、类别、P、路径都来自调用方（YAML），不含任何硬编码实验矩阵。
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

if not hasattr(np, "float"):
    np.float = float  # type: ignore
if not hasattr(np, "int"):
    np.int = int  # type: ignore
if not hasattr(np, "bool"):
    np.bool = bool  # type: ignore

from ..core.types import IMG_H, IMG_W, TRACK_CLASS_IDS

# 复用现有 streaming_eval.py
_SH_DIR = (Path(__file__).resolve().parents[2]
           / "OT_track_baseline" / "pipeline" / "streaming_hota")
if str(_SH_DIR) not in sys.path:
    sys.path.insert(0, str(_SH_DIR))

from streaming_eval import (  # type: ignore  # noqa: E402
    PerSeqPrep, StreamingMetrics, prepare_one_seq, run_multi_seq_eval,
)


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


@dataclass
class CombinationResult:
    detector: str
    tracker: str
    cmc: str
    P: float
    per_seq: Dict[int, Dict[str, ResultRow]]  # class_id -> seq_key -> row


def merge_latencies(detect_csv: Path, track_csv: Path, out_csv: Path) -> Dict[int, float]:
    """合并 detect+track 逐帧延迟 → {frame_idx: total_latency_s}，并落 CSV。"""
    det: Dict[int, float] = {}
    trk: Dict[int, float] = {}
    if detect_csv.is_file():
        for row in csv.DictReader(open(detect_csv, encoding="utf-8")):
            try:
                det[int(row["frame_idx"])] = float(row["detect_latency_s"])
            except (KeyError, ValueError):
                pass
    if track_csv.is_file():
        for row in csv.DictReader(open(track_csv, encoding="utf-8")):
            try:
                trk[int(row["frame_idx"])] = float(row["track_latency_s"])
            except (KeyError, ValueError):
                pass
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    total: Dict[int, float] = {}
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "detect_latency_s", "track_latency_s", "total_latency_s"])
        for t in sorted(set(det) | set(trk)):
            d, tr = det.get(t, 0.0), trk.get(t, 0.0)
            total[t] = d + tr
            w.writerow([t, f"{d:.6f}", f"{tr:.6f}", f"{d + tr:.6f}"])
    return total


def evaluate_combination(
    det_name: str, trk_name: str, cmc: str,
    seqs: List[dict], classes: List[int],
    detect_root: Path, ot_root: Path, scores_root: Path, gt_root: Path,
    P: float, p_tag: str, tmp_eval_root: Path,
    tau_budget: Optional[float] = None,
) -> CombinationResult:
    combo = CombinationResult(det_name, trk_name, cmc, P, {c: {} for c in classes})

    # 1) 逐序列合并延迟
    seq_lat: Dict[str, Dict[int, float]] = {}
    seq_avg: Dict[str, Optional[float]] = {}
    for seq in seqs:
        d_csv = detect_root / det_name / seq["name"] / "_detect_timing.csv"
        t_csv = ot_root / det_name / f"{trk_name}_{cmc}" / seq["name"] / "_track_timing.csv"
        if not (d_csv.is_file() and t_csv.is_file()):
            continue
        m_csv = scores_root / f"{det_name}_{trk_name}_{cmc}_{p_tag}" / seq["name"] / "_merged_latency.csv"
        tot = merge_latencies(d_csv, t_csv, m_csv)
        seq_lat[seq["name"]] = tot
        seq_avg[seq["name"]] = float(np.mean(list(tot.values()))) if tot else None

    # 2) 每类多序列 COMBINED
    for class_id in classes:
        preps: List[PerSeqPrep] = []
        meta: Dict[str, dict] = {}
        for seq in seqs:
            if seq["name"] not in seq_lat:
                continue
            gt_txt = gt_root / seq["name"] / f"{class_id}.txt"
            if not gt_txt.is_file():
                continue
            tr_txt = ot_root / det_name / f"{trk_name}_{cmc}" / seq["name"] / str(class_id) / "result.txt"
            if not tr_txt.is_file():
                tr_txt = scores_root / "_empty_tracker.txt"
                tr_txt.parent.mkdir(parents=True, exist_ok=True)
                tr_txt.write_text("", encoding="utf-8")
            prep_dir = scores_root / f"{det_name}_{trk_name}_{cmc}_{p_tag}" / seq["name"] / f"class_{class_id}"
            try:
                prep = prepare_one_seq(
                    tracker_result_txt=tr_txt, gt_txt=gt_txt,
                    latency_by_frame=seq_lat[seq["name"]], P=P,
                    num_frames=seq["num_frames"],
                    seq_name=f"{seq['name'].lower()}-{class_id}",
                    tau_budget=tau_budget, output_dir=prep_dir,
                )
            except Exception as e:
                print(f"[PREP-ERR] {det_name}/{trk_name}_{cmc} {seq['name']} c{class_id}: {e!r}")
                continue
            preps.append(prep)
            meta[prep.seq_name] = {
                "display": seq.get("display", seq["name"]),
                "num_frames": seq["num_frames"],
                "warmup": prep.sched.warmup_count,
                "tail": prep.sched.discarded_tail_count,
                "budget": prep.sched.budget_dropped_count,
                "avg_lat": seq_avg.get(seq["name"]),
                "key": seq["name"],
            }
        if not preps:
            continue

        out_dir = scores_root / f"{det_name}_{trk_name}_{cmc}_{p_tag}" / f"_combined_class_{class_id}"
        try:
            mres = run_multi_seq_eval(preps=preps, img_w=IMG_W, img_h=IMG_H,
                                      output_dir=out_dir, tmp_parent_dir=tmp_eval_root)
        except Exception as e:
            print(f"[EVAL-ERR] {det_name}/{trk_name}_{cmc} c{class_id}: {e!r}")
            continue

        for prep in preps:
            mt = meta[prep.seq_name]
            combo.per_seq[class_id][mt["key"]] = ResultRow(
                seq_name=mt["display"], num_frames=mt["num_frames"],
                warmup_count=mt["warmup"], discarded_tail_count=mt["tail"],
                budget_dropped_count=mt["budget"], avg_latency=mt["avg_lat"],
                streaming=mres.per_seq_streaming.get(prep.seq_name, StreamingMetrics()),
                standard_full=mres.per_seq_standard_full.get(prep.seq_name, StreamingMetrics()),
                standard_restricted=mres.per_seq_standard_restricted.get(prep.seq_name, StreamingMetrics()),
            )
        combo.per_seq[class_id]["__AVG__"] = ResultRow(
            seq_name="AVG (COMBINED)",
            num_frames=int(np.sum([m["num_frames"] for m in meta.values()])),
            warmup_count=int(np.sum([m["warmup"] for m in meta.values()])),
            discarded_tail_count=int(np.sum([m["tail"] for m in meta.values()])),
            budget_dropped_count=int(np.sum([m["budget"] for m in meta.values()])),
            avg_latency=(float(np.mean([m["avg_lat"] for m in meta.values() if m["avg_lat"] is not None]))
                         if meta else None),
            streaming=mres.combined_streaming,
            standard_full=mres.combined_standard_full,
            standard_restricted=mres.combined_standard_restricted,
        )
    return combo


def write_excel(output_xlsx: Path, combos: List[CombinationResult],
                seqs: List[dict], classes: List[int]) -> None:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    header_fill = PatternFill("solid", fgColor="DDEBF7")
    avg_fill = PatternFill("solid", fgColor="FFF2CC")
    bold = Font(bold=True)
    titles = {0: "Pedestrian(0)", 2: "Car(2)", 5: "Bus(5)", 7: "Truck(7)"}
    headers = ["Detector", "Tracker", "CMC", "P(s)", "Item", "N", "warmup", "tail",
               "budget_drop", "avg_lat_s", "sHOTA", "sDetA", "sAssA", "sIDF1",
               "sMOTA", "sMOTP", "sIDSW", "sIDs", "stdHOTA(full)", "stdHOTA(restr)",
               "Δ=std-sHOTA"]

    def _r(x, n=3):
        try:
            return round(float(x), n)
        except (TypeError, ValueError):
            return x

    for class_id in classes:
        ws = wb.create_sheet(title=f"class_{class_id}")
        ws.cell(row=1, column=1, value=titles.get(class_id, f"class_{class_id}")).font = bold
        for c, h in enumerate(headers, 1):
            cell = ws.cell(row=2, column=c, value=h)
            cell.font = bold
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")
        row = 3
        for combo in combos:
            per = combo.per_seq.get(class_id, {})
            if not per:
                continue
            for seq in seqs:
                if seq["name"] not in per:
                    continue
                row = _fill(ws, row, combo, per[seq["name"]], _r, bold, None)
            if "__AVG__" in per:
                row = _fill(ws, row, combo, per["__AVG__"], _r, bold, avg_fill, is_avg=True)
        for i, wdt in enumerate([12, 13, 6, 6, 16, 6, 8, 7, 11, 10,
                                 8, 8, 8, 8, 8, 8, 8, 8, 13, 14, 12], 1):
            ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = wdt
    wb.save(output_xlsx)


def _fill(ws, row, combo, rr: ResultRow, _r, bold, fill, is_avg=False) -> int:
    delta = None
    if rr.standard_full.HOTA is not None and rr.streaming.HOTA is not None:
        delta = round(rr.standard_full.HOTA - rr.streaming.HOTA, 3)
    vals = [combo.detector, combo.tracker, combo.cmc, combo.P, rr.seq_name,
            rr.num_frames, rr.warmup_count, rr.discarded_tail_count,
            rr.budget_dropped_count, _r(rr.avg_latency),
            _r(rr.streaming.HOTA), _r(rr.streaming.DetA), _r(rr.streaming.AssA),
            _r(rr.streaming.IDF1), _r(rr.streaming.MOTA), _r(rr.streaming.MOTP),
            rr.streaming.IDSW, rr.streaming.IDs,
            _r(rr.standard_full.HOTA), _r(rr.standard_restricted.HOTA), delta]
    for c, v in enumerate(vals, 1):
        cell = ws.cell(row=row, column=c, value=v)
        if fill is not None:
            cell.fill = fill
        if is_avg:
            cell.font = bold
    return row + 1
