"""
streaming_eval.py
=================
streaming-HOTA 默认模式（无补偿）的核心评测逻辑。

输入：
  - 逐帧延迟 CSV（detect_latency_s + track_latency_s，按 frame_idx 对齐）
  - 单类 tracker 结果 result.txt（MOT 格式: frame,id,x,y,w,h,score,-1,-1,-1）
  - 单类 GT txt（同 MOT 格式）
  - P（帧间隔，秒）、N（序列总帧数）
  - 可选 τ_budget（超预算的 s 视为没产出，k_s = +∞）

输出：
  - 合成的 streaming MOT txt（喂 TrackEval 用）
  - 流式时间轴 schedule.csv（每帧的 s*、k_s、warmup 标记）
  - 评测指标（HOTA / DetA / AssA / IDF1 / MOTA / MOTP / IDSW / IDs / warmup_count / discarded_tail_count）

关键算法（与用户 spec 一致）：
  1. k_s = max(1, ⌈Δt_s / P⌉)
  2. τ_budget 启用时: Δt_s > τ_budget → k_s = +∞ (即 s 被丢弃)
  3. 对每个 τ ∈ [1, N]，候选集 = {s : 1 ≤ s ≤ τ, s + k_s ≤ τ}
     - 空 → warm-up，剔除评测
     - 否则 s* = max(候选集)
  4. 默认模式不做 s*→τ 坐标补偿，直接把 s* 帧的输出"挂"到 τ 帧
  5. 同一个 s* 可能服务多个连续的 τ → 系统在两次发布之间复用同一状态

注：模块独立可用，也被 run_streaming_hota.py 调用。
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# numpy 兼容补丁
import numpy as np

if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "bool"):
    np.bool = bool


# =========================
# 数据结构
# =========================

@dataclass
class StreamingSchedule:
    """流式时间轴：每个 τ 对应的 s*、k_s、warmup 标记。"""
    P: float
    N: int
    tau_budget: Optional[float]
    # 按 frame_idx 索引
    k_by_frame: Dict[int, float] = field(default_factory=dict)        # k_s（+inf 表示被预算砍掉）
    latency_by_frame: Dict[int, float] = field(default_factory=dict)  # Δt_s（秒）
    s_star_by_tau: Dict[int, Optional[int]] = field(default_factory=dict)
    # 统计
    warmup_count: int = 0
    discarded_tail_count: int = 0
    budget_dropped_count: int = 0


@dataclass
class StreamingMetrics:
    HOTA: Optional[float] = None
    DetA: Optional[float] = None
    AssA: Optional[float] = None
    IDF1: Optional[float] = None
    MOTA: Optional[float] = None
    MOTP: Optional[float] = None
    IDSW: Optional[int] = None
    IDs: Optional[int] = None


# =========================
# 工具
# =========================

def read_csv_rows(path: Path) -> List[List[str]]:
    rows: List[List[str]] = []
    if not path.is_file():
        return rows
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row:
                rows.append(row)
    return rows


def write_csv_rows(rows: List[List[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def normalize_gt_rows(rows: List[List[str]]) -> List[List[str]]:
    """
    把 MOT GT 行的 conf/class/visibility 列改成 1,1,1,-1。
    """
    out = []
    for row in rows:
        if len(row) < 10:
            continue
        new_row = row[:10]
        new_row[6] = "1"
        new_row[7] = "1"
        new_row[8] = "1"
        new_row[9] = "-1"
        out.append(new_row)
    return out


def normalize_tracker_rows(rows: List[List[str]]) -> List[List[str]]:
    out = []
    for row in rows:
        if len(row) < 10:
            continue
        new_row = row[:10]
        new_row[7] = "-1"
        new_row[8] = "-1"
        new_row[9] = "-1"
        out.append(new_row)
    return out


def dedup_tracker_rows(rows: List[List[str]]) -> List[List[str]]:
    """
    对同帧出现的重复 track id 做去重（保留 score 最高的一行），避免 TrackEval 报错。
    """
    best: Dict[Tuple[int, int], Tuple[float, List[str]]] = {}
    for row in rows:
        if len(row) < 7:
            continue
        try:
            frame_id = int(float(row[0]))
            track_id = int(float(row[1]))
            score = float(row[6])
        except ValueError:
            continue
        key = (frame_id, track_id)
        if key not in best or score >= best[key][0]:
            best[key] = (score, row)
    sorted_keys = sorted(best.keys(), key=lambda k: (k[0], k[1]))
    return [best[k][1] for k in sorted_keys]


def filter_rows_by_frames(rows: List[List[str]], allowed_frames: set[int]) -> List[List[str]]:
    out = []
    for row in rows:
        if len(row) < 1:
            continue
        try:
            f = int(float(row[0]))
        except ValueError:
            continue
        if f in allowed_frames:
            out.append(row)
    return out


# =========================
# 流式时间轴
# =========================

def build_schedule(
    latency_by_frame: Dict[int, float],
    P: float,
    N: int,
    tau_budget: Optional[float] = None,
) -> StreamingSchedule:
    """
    给逐帧延迟构造流式时间轴。

    latency_by_frame: {frame_idx (1-indexed): total_latency_s}
    P: 帧间隔秒
    N: 序列总帧数
    tau_budget: 可选，超预算的 s 视为没产出
    """
    sched = StreamingSchedule(P=P, N=N, tau_budget=tau_budget)

    INF = math.inf
    for t in range(1, N + 1):
        lat = latency_by_frame.get(t)
        if lat is None or not math.isfinite(lat) or lat < 0:
            # 缺失延迟数据 → 当作没产出
            k = INF
        else:
            k = max(1, math.ceil(lat / P))
            if tau_budget is not None and lat > tau_budget:
                k = INF
                sched.budget_dropped_count += 1
        sched.k_by_frame[t] = k
        sched.latency_by_frame[t] = lat if lat is not None else float("nan")

    # 对每个 τ 计算 s* = max{s ≤ τ : s + k_s ≤ τ}
    # 朴素 O(N^2)；N ≈ 120 完全够用
    for tau in range(1, N + 1):
        s_star: Optional[int] = None
        for s in range(tau, 0, -1):
            ks = sched.k_by_frame[s]
            if math.isfinite(ks) and (s + ks <= tau):
                s_star = s
                break
        sched.s_star_by_tau[tau] = s_star
        if s_star is None:
            sched.warmup_count += 1

    # 尾部废弃帧：s 处理完了但没有 τ ≤ N 能用到它
    for s in range(1, N + 1):
        ks = sched.k_by_frame[s]
        if math.isfinite(ks) and (s + ks > N):
            sched.discarded_tail_count += 1

    return sched


def save_schedule_csv(sched: StreamingSchedule, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "latency_s", "k", "is_dropped_by_budget", "tau", "s_star", "is_warmup"])
        for t in range(1, sched.N + 1):
            k = sched.k_by_frame[t]
            lat = sched.latency_by_frame.get(t, float("nan"))
            dropped = (sched.tau_budget is not None) and (lat is not None) and math.isfinite(lat) and (lat > sched.tau_budget)
            s_star = sched.s_star_by_tau.get(t)
            is_warmup = s_star is None
            w.writerow([
                t,
                f"{lat:.6f}" if math.isfinite(lat) else "",
                "inf" if math.isinf(k) else int(k),
                int(bool(dropped)),
                t,
                s_star if s_star is not None else "",
                int(bool(is_warmup)),
            ])


# =========================
# 合成 streaming MOT 输出
# =========================

def build_streaming_tracker_rows(
    tracker_rows: List[List[str]],
    sched: StreamingSchedule,
) -> Tuple[List[List[str]], set[int]]:
    """
    默认模式（无补偿）：对每个非 warm-up 的 τ，取 s* 帧的所有 tracker 行，
    把 frame 字段改成 τ，其它字段不变。

    返回:
        new_rows: 合成后的 MOT 行
        active_taus: 非 warm-up 的 τ 集合（用于过滤 GT）
    """
    # 按 frame 索引 tracker 输出
    by_frame: Dict[int, List[List[str]]] = {}
    for row in tracker_rows:
        if len(row) < 10:
            continue
        try:
            f = int(float(row[0]))
        except ValueError:
            continue
        by_frame.setdefault(f, []).append(row)

    new_rows: List[List[str]] = []
    active_taus: set[int] = set()
    for tau in range(1, sched.N + 1):
        s_star = sched.s_star_by_tau.get(tau)
        if s_star is None:
            continue  # warm-up
        active_taus.add(tau)
        for row in by_frame.get(s_star, []):
            new_row = list(row)
            new_row[0] = str(tau)  # 把 frame 字段改成 τ
            new_rows.append(new_row)

    return new_rows, active_taus


# =========================
# TrackEval 接口（多序列 COMBINED 模式）
# =========================

@dataclass
class SeqSpec:
    """一个 (序列 × 单类) 评测样本。"""
    seq_name: str           # 内部唯一标识（同一个 class 内不可重名）
    gt_rows: List[List[str]]
    tracker_rows: List[List[str]]
    num_frames: int


def evaluate_multi_seq_with_trackeval(
    seq_specs: List[SeqSpec],
    img_w: int,
    img_h: int,
    output_dir: Path,
    tracker_display: str = "MyTracker",
    benchmark: str = "STREAMING",
    split: str = "train",
    tmp_parent_dir: Optional[Path] = None,
) -> Tuple[Dict[str, "StreamingMetrics"], "StreamingMetrics"]:
    """
    一次性把多个 seq 喂给 TrackEval，返回:
        per_seq:   {seq_name: StreamingMetrics}   ← 来自 pedestrian_detailed.csv
        combined:  StreamingMetrics              ← 来自 pedestrian_summary.txt
                                                    （TrackEval 标准 HOTA 多序列聚合）

    多序列 COMBINED 是 TrackEval 在多个 seq 上一起算的严格聚合（不是算术平均）。

    tmp_parent_dir: 临时目录的父目录。默认 None → 用系统 /tmp。
                    传入路径后，所有临时 GT/tracker 布局都建在该目录下，
                    便于把磁盘占用约束在项目内（/tmp 可能空间不够）。
    """
    import trackeval

    # 过滤掉完全空的样本（防 TrackEval 报错）
    valid_specs = [s for s in seq_specs if len(s.gt_rows) > 0]
    per_seq_out: Dict[str, StreamingMetrics] = {}
    if not valid_specs:
        return per_seq_out, StreamingMetrics()

    mkdtemp_kwargs = {"prefix": "streaming_eval_multi_"}
    if tmp_parent_dir is not None:
        tmp_parent_dir = Path(tmp_parent_dir)
        tmp_parent_dir.mkdir(parents=True, exist_ok=True)
        mkdtemp_kwargs["dir"] = str(tmp_parent_dir)
    tmp_root = Path(tempfile.mkdtemp(**mkdtemp_kwargs))
    try:
        gt_root = tmp_root / "data" / "gt" / "mot_challenge"
        tr_root = tmp_root / "data" / "trackers" / "mot_challenge"
        gt_set = f"{benchmark}-{split}"
        gt_bench_dir = gt_root / gt_set
        tr_data_dir = tr_root / gt_set / tracker_display / "data"

        valid_seq_names: List[str] = []
        for spec in valid_specs:
            seq_gt_dir = gt_bench_dir / spec.seq_name / "gt"
            seq_gt_dir.mkdir(parents=True, exist_ok=True)
            write_csv_rows(spec.gt_rows, seq_gt_dir / "gt.txt")

            seqinfo_path = gt_bench_dir / spec.seq_name / "seqinfo.ini"
            seqinfo_path.write_text(
                f"[Sequence]\n"
                f"name={spec.seq_name}\n"
                f"imDir=img1\n"
                f"frameRate=30\n"
                f"seqLength={spec.num_frames}\n"
                f"imWidth={img_w}\n"
                f"imHeight={img_h}\n"
                f"imExt=.jpg\n",
                encoding="utf-8",
            )

            tr_data_dir.mkdir(parents=True, exist_ok=True)
            write_csv_rows(spec.tracker_rows, tr_data_dir / f"{spec.seq_name}.txt")

            valid_seq_names.append(spec.seq_name)

        seqmap_path = gt_root / "seqmaps" / f"{gt_set}.txt"
        seqmap_path.parent.mkdir(parents=True, exist_ok=True)
        with open(seqmap_path, "w", encoding="utf-8") as f:
            f.write("name\n")
            for n in valid_seq_names:
                f.write(f"{n}\n")

        output_dir.mkdir(parents=True, exist_ok=True)

        eval_config = trackeval.Evaluator.get_default_eval_config()
        eval_config["USE_PARALLEL"] = False
        eval_config["NUM_PARALLEL_CORES"] = 1
        eval_config["PRINT_RESULTS"] = False
        eval_config["PRINT_CONFIG"] = False
        eval_config["TIME_PROGRESS"] = False
        eval_config["DISPLAY_LESS_PROGRESS"] = True
        eval_config["OUTPUT_SUMMARY"] = True
        eval_config["OUTPUT_DETAILED"] = True
        eval_config["PLOT_CURVES"] = False
        eval_config["BREAK_ON_ERROR"] = True

        dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
        dataset_config["GT_FOLDER"] = str(gt_root)
        dataset_config["TRACKERS_FOLDER"] = str(tr_root)
        dataset_config["OUTPUT_FOLDER"] = str(output_dir)
        dataset_config["TRACKERS_TO_EVAL"] = [tracker_display]
        dataset_config["CLASSES_TO_EVAL"] = ["pedestrian"]
        dataset_config["BENCHMARK"] = benchmark
        dataset_config["SPLIT_TO_EVAL"] = split
        dataset_config["INPUT_AS_ZIP"] = False
        dataset_config["DO_PREPROC"] = False
        dataset_config["TRACKER_SUB_FOLDER"] = "data"
        dataset_config["OUTPUT_SUB_FOLDER"] = ""
        dataset_config["SEQMAP_FOLDER"] = str(gt_root / "seqmaps")
        dataset_config["SEQMAP_FILE"] = None
        dataset_config["SKIP_SPLIT_FOL"] = False

        evaluator = trackeval.Evaluator(eval_config)
        dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
        metrics_list = [
            trackeval.metrics.HOTA(),
            trackeval.metrics.CLEAR(),
            trackeval.metrics.Identity(),
        ]
        evaluator.evaluate([dataset], metrics_list)

        summary_path = output_dir / tracker_display / "pedestrian_summary.txt"
        detailed_path = output_dir / tracker_display / "pedestrian_detailed.csv"
        combined = parse_summary(summary_path)
        per_seq_out = parse_detailed(detailed_path)
        return per_seq_out, combined

    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def parse_summary(summary_path: Path) -> StreamingMetrics:
    """
    pedestrian_summary.txt 在多序列模式下为 TrackEval 的 COMBINED 行（严格聚合，非算术平均）。
    数值是已经 ×100 的百分比形式（HOTA=4.6762 等）。
    """
    m = StreamingMetrics()
    if not summary_path.is_file():
        return m
    lines = [ln.strip() for ln in summary_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < 2:
        return m
    headers = lines[0].split()
    values = lines[1].split()
    raw: Dict[str, float] = {}
    for k, v in zip(headers, values):
        try:
            raw[k] = float(v)
        except ValueError:
            pass
    m.HOTA = raw.get("HOTA")
    m.DetA = raw.get("DetA")
    m.AssA = raw.get("AssA")
    m.IDF1 = raw.get("IDF1")
    m.MOTA = raw.get("MOTA")
    m.MOTP = raw.get("MOTP")
    if "IDSW" in raw:
        m.IDSW = int(raw["IDSW"])
    if "IDs" in raw:
        m.IDs = int(raw["IDs"])
    return m


def parse_detailed(detailed_path: Path) -> Dict[str, StreamingMetrics]:
    """
    pedestrian_detailed.csv 第一列是 seq 名，其余列是 detailed metrics（多数为 [0,1] 比例）。
    返回 {seq_name: StreamingMetrics}（已 ×100 转回百分比，和 summary 保持口径一致）。

    取的列:
      HOTA = HOTA___AUC * 100
      DetA = DetA___AUC * 100
      AssA = AssA___AUC * 100
      MOTA = MOTA * 100
      MOTP = MOTP * 100
      IDF1 = IDF1 * 100
      IDSW = IDSW
      IDs  = IDs
    """
    out: Dict[str, StreamingMetrics] = {}
    if not detailed_path.is_file():
        return out
    with open(detailed_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = [r for r in reader if r]
    if not rows:
        return out
    headers = rows[0]
    idx = {h: i for i, h in enumerate(headers)}

    def _pct(row: List[str], col: str) -> Optional[float]:
        i = idx.get(col)
        if i is None or i >= len(row):
            return None
        try:
            return float(row[i]) * 100.0
        except ValueError:
            return None

    def _raw_int(row: List[str], col: str) -> Optional[int]:
        i = idx.get(col)
        if i is None or i >= len(row):
            return None
        try:
            return int(float(row[i]))
        except ValueError:
            return None

    for row in rows[1:]:
        if not row:
            continue
        seq = row[0]
        m = StreamingMetrics(
            HOTA=_pct(row, "HOTA___AUC"),
            DetA=_pct(row, "DetA___AUC"),
            AssA=_pct(row, "AssA___AUC"),
            IDF1=_pct(row, "IDF1"),
            MOTA=_pct(row, "MOTA"),
            MOTP=_pct(row, "MOTP"),
            IDSW=_raw_int(row, "IDSW"),
            IDs=_raw_int(row, "IDs"),
        )
        out[seq] = m
    return out


# =========================
# 单条序列：仅做"准备"步骤（不直接调 TrackEval）
# =========================

@dataclass
class PerSeqPrep:
    """单条 (序列, 单类) 准备好的喂 TrackEval 的素材。"""
    seq_name: str            # 内部唯一名（建议: <seq>-<class_id>）
    num_frames: int
    sched: StreamingSchedule
    raw_gt_rows: List[List[str]]
    raw_tracker_rows: List[List[str]]
    streaming_tracker_rows: List[List[str]]
    streaming_gt_rows: List[List[str]]
    restricted_gt_rows: List[List[str]]
    restricted_tracker_rows: List[List[str]]
    active_taus: set


def prepare_one_seq(
    tracker_result_txt: Path,
    gt_txt: Path,
    latency_by_frame: Dict[int, float],
    P: float,
    num_frames: int,
    seq_name: str,
    tau_budget: Optional[float] = None,
    output_dir: Optional[Path] = None,
) -> PerSeqPrep:
    """
    读取 GT + tracker 输出，构造 streaming schedule，并合成 streaming/restricted 两份 MOT 行。
    不调用 TrackEval。多条序列各自 prepare 完，再一起喂给 evaluate_multi_seq_with_trackeval。
    """
    sched = build_schedule(latency_by_frame, P=P, N=num_frames, tau_budget=tau_budget)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_schedule_csv(sched, output_dir / "schedule.csv")

    raw_gt = normalize_gt_rows(read_csv_rows(gt_txt))
    raw_tr = normalize_tracker_rows(read_csv_rows(tracker_result_txt))
    raw_tr = dedup_tracker_rows(raw_tr)

    streaming_tr, active_taus = build_streaming_tracker_rows(raw_tr, sched)
    streaming_tr = dedup_tracker_rows(streaming_tr)
    streaming_gt = filter_rows_by_frames(raw_gt, active_taus)

    restricted_gt = filter_rows_by_frames(raw_gt, active_taus)
    restricted_tr = filter_rows_by_frames(raw_tr, active_taus)

    if output_dir is not None:
        write_csv_rows(streaming_tr, output_dir / "streaming_tracker.txt")

    return PerSeqPrep(
        seq_name=seq_name,
        num_frames=num_frames,
        sched=sched,
        raw_gt_rows=raw_gt,
        raw_tracker_rows=raw_tr,
        streaming_tracker_rows=streaming_tr,
        streaming_gt_rows=streaming_gt,
        restricted_gt_rows=restricted_gt,
        restricted_tracker_rows=restricted_tr,
        active_taus=active_taus,
    )


# =========================
# 多序列端到端（COMBINED 模式）
# =========================

@dataclass
class MultiSeqEvalResult:
    """
    多序列的评测结果。
    """
    per_seq_streaming: Dict[str, StreamingMetrics]
    per_seq_standard_full: Dict[str, StreamingMetrics]
    per_seq_standard_restricted: Dict[str, StreamingMetrics]
    combined_streaming: StreamingMetrics
    combined_standard_full: StreamingMetrics
    combined_standard_restricted: StreamingMetrics
    preps: List[PerSeqPrep]


def run_multi_seq_eval(
    preps: List[PerSeqPrep],
    img_w: int,
    img_h: int,
    output_dir: Path,
    tmp_parent_dir: Optional[Path] = None,
) -> MultiSeqEvalResult:
    """
    把多条序列一起喂给 TrackEval 三次（streaming / standard_full / standard_restricted），
    每次得到 per-seq 指标和 COMBINED 指标。

    tmp_parent_dir: TrackEval 临时布局的父目录。默认 None → 系统 /tmp。
                    传入项目内路径可把磁盘占用约束在项目目录内。
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    streaming_specs = [
        SeqSpec(seq_name=p.seq_name, gt_rows=p.streaming_gt_rows,
                tracker_rows=p.streaming_tracker_rows, num_frames=p.num_frames)
        for p in preps
    ]
    standard_full_specs = [
        SeqSpec(seq_name=p.seq_name, gt_rows=p.raw_gt_rows,
                tracker_rows=p.raw_tracker_rows, num_frames=p.num_frames)
        for p in preps
    ]
    restricted_specs = [
        SeqSpec(seq_name=p.seq_name, gt_rows=p.restricted_gt_rows,
                tracker_rows=p.restricted_tracker_rows, num_frames=p.num_frames)
        for p in preps
    ]

    per_seq_s, comb_s = evaluate_multi_seq_with_trackeval(
        streaming_specs, img_w=img_w, img_h=img_h,
        output_dir=output_dir / "streaming",
        tmp_parent_dir=tmp_parent_dir,
    )
    per_seq_sf, comb_sf = evaluate_multi_seq_with_trackeval(
        standard_full_specs, img_w=img_w, img_h=img_h,
        output_dir=output_dir / "standard_full",
        tmp_parent_dir=tmp_parent_dir,
    )
    per_seq_sr, comb_sr = evaluate_multi_seq_with_trackeval(
        restricted_specs, img_w=img_w, img_h=img_h,
        output_dir=output_dir / "standard_restricted",
        tmp_parent_dir=tmp_parent_dir,
    )

    return MultiSeqEvalResult(
        per_seq_streaming=per_seq_s,
        per_seq_standard_full=per_seq_sf,
        per_seq_standard_restricted=per_seq_sr,
        combined_streaming=comb_s,
        combined_standard_full=comb_sf,
        combined_standard_restricted=comb_sr,
        preps=preps,
    )


# =========================
# 单序列对外接口（向后兼容；内部走多序列版本 N=1）
# =========================

@dataclass
class StreamingEvalResult:
    sched: StreamingSchedule
    streaming: StreamingMetrics
    standard_full: StreamingMetrics
    standard_restricted: StreamingMetrics


def run_streaming_eval(
    tracker_result_txt: Path,
    gt_txt: Path,
    latency_by_frame: Dict[int, float],
    P: float,
    num_frames: int,
    img_w: int,
    img_h: int,
    output_dir: Path,
    seq_name: str,
    tau_budget: Optional[float] = None,
) -> StreamingEvalResult:
    """
    单序列入口：内部走 multi-seq 的同一套代码，N=1 时 COMBINED == 单序列指标。
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    prep = prepare_one_seq(
        tracker_result_txt=tracker_result_txt,
        gt_txt=gt_txt,
        latency_by_frame=latency_by_frame,
        P=P,
        num_frames=num_frames,
        seq_name=seq_name,
        tau_budget=tau_budget,
        output_dir=output_dir,
    )

    res = run_multi_seq_eval([prep], img_w=img_w, img_h=img_h, output_dir=output_dir)
    return StreamingEvalResult(
        sched=prep.sched,
        streaming=res.combined_streaming,
        standard_full=res.combined_standard_full,
        standard_restricted=res.combined_standard_restricted,
    )


# =========================
# CLI
# =========================

def _load_latency_csv(path: Path, detect_col: str = "detect_latency_s",
                      track_col: str = "track_latency_s",
                      total_col: str = "total_latency_s") -> Dict[int, float]:
    """
    读 latency CSV，按 frame_idx (int) 索引。
    优先读 total_latency_s；若没有，自动从 detect + track 求和。
    """
    if not path.is_file():
        raise FileNotFoundError(f"latency csv not found: {path}")

    out: Dict[int, float] = {}
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                t = int(row["frame_idx"])
            except (KeyError, ValueError):
                continue
            if total_col in row and row[total_col]:
                try:
                    out[t] = float(row[total_col])
                    continue
                except ValueError:
                    pass
            d = float(row[detect_col]) if detect_col in row and row[detect_col] else 0.0
            tr = float(row[track_col]) if track_col in row and row[track_col] else 0.0
            out[t] = d + tr
    return out


def main():
    parser = argparse.ArgumentParser(description="streaming-HOTA 默认模式评测（单类、单序列）")
    parser.add_argument("--tracker_result_txt", required=True, help="单类 tracker 结果 result.txt")
    parser.add_argument("--gt_txt", required=True, help="单类 GT txt (MOT 格式)")
    parser.add_argument("--latency_csv", required=True, help="逐帧延迟 CSV (含 frame_idx + total_latency_s 或 detect_latency_s + track_latency_s)")
    parser.add_argument("--P", type=float, required=True, help="帧间隔（秒）")
    parser.add_argument("--num_frames", type=int, required=True, help="序列总帧数 N")
    parser.add_argument("--img_w", type=int, default=12768)
    parser.add_argument("--img_h", type=int, default=9564)
    parser.add_argument("--output_dir", required=True, help="评测输出根目录")
    parser.add_argument("--seq_name", required=True, help="序列名（用于 TrackEval 内部标识）")
    parser.add_argument("--tau_budget", type=float, default=None, help="可选延迟预算（秒），超预算的 s 视为没产出")
    args = parser.parse_args()

    lat = _load_latency_csv(Path(args.latency_csv))
    result = run_streaming_eval(
        tracker_result_txt=Path(args.tracker_result_txt),
        gt_txt=Path(args.gt_txt),
        latency_by_frame=lat,
        P=args.P,
        num_frames=args.num_frames,
        img_w=args.img_w,
        img_h=args.img_h,
        output_dir=Path(args.output_dir),
        seq_name=args.seq_name,
        tau_budget=args.tau_budget,
    )

    s = result.sched
    print("\n=== Schedule Summary ===")
    print(f"P={s.P}s, N={s.N}, tau_budget={s.tau_budget}")
    print(f"warmup_count={s.warmup_count}, discarded_tail_count={s.discarded_tail_count}, "
          f"budget_dropped_count={s.budget_dropped_count}")

    def _show(name: str, m: StreamingMetrics):
        print(f"\n=== {name} ===")
        print(f"  HOTA={m.HOTA}  DetA={m.DetA}  AssA={m.AssA}  IDF1={m.IDF1}")
        print(f"  MOTA={m.MOTA}  MOTP={m.MOTP}  IDSW={m.IDSW}  IDs={m.IDs}")

    _show("streaming-HOTA (default, no compensation)", result.streaming)
    _show("standard HOTA (full)", result.standard_full)
    _show("standard HOTA (restricted to non-warmup)", result.standard_restricted)


if __name__ == "__main__":
    main()
