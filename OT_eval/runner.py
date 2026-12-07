"""
runner.py
=========
config 驱动的评测编排：Phase1 检测 → Phase2 跟踪 → Phase3 评测。

- 磁盘产物布局与 OT_track_baseline/run_streaming_hota.py **完全一致**
  （detect_result/ov*/、OT_result_streaming/ov*/、streaming_hota_scores/ov*/、GT_OT/），
  因此与现有缓存、现有评测互通。
- 两种执行器：
    inprocess （默认）—— 用 OT_eval 的 ABC 组件，检测器/模型整轮只加载一次，最快。
    subprocess       —— 直接调用现有 detect_script*.py / OT/*.py（不改现有代码），
                        用于需要环境隔离时。
- 三个组件按名字从 YAML 组合，缓存命中即跳过。
"""

from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2

# 触发三层插件注册
from . import detectors as _d  # noqa: F401
from . import pipelines as _p  # noqa: F401
from . import trackers as _t   # noqa: F401
from .core.registry import build_detector, build_pipeline, build_tracker
from .core.types import Detections, TRACK_CLASS_IDS
from .evaluation.streaming_hota import evaluate_combination, write_excel

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_PIPELINE_DIR = Path(__file__).resolve().parents[0].parent / "OT_track_baseline" / "pipeline"


def _list_images(d: Path) -> List[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def _save_det_txt(path: Path, dets: Detections) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(len(dets)):
            x1, y1, x2, y2 = dets.boxes[i].tolist()
            f.write(f"{int(dets.classes[i])} {float(dets.scores[i]):.6f} "
                    f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n")


# =========================================================================
# Phase 1 · 检测
# =========================================================================
def detect_inproc(detector, pipeline, frames_dir: Path, out_dir: Path, timing_csv: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    images = _list_images(frames_dir)
    rows = []
    for idx, p in enumerate(images, 1):
        # 读图交给 pipeline.infer_path：流式 pipeline（vips_streaming）在内部把
        # I/O 与推理重叠、把纯解码耗时记进 tm.load_s；默认 pipeline 走 cv2。
        # load_s 仅记录（不计入 detect_latency_s），口径与现有 detect_script.py 一致。
        try:
            dets, tm = pipeline.infer_path(detector, p)
        except FileNotFoundError as e:
            print(f"[WARN] {e}")
            continue
        _save_det_txt(out_dir / f"{p.stem}.txt", dets)
        rows.append((idx, p.stem, tm.load_s, tm.tile_s, tm.infer_s, tm.nms_s))
        print(f"[{idx:>4}/{len(images)}] {p.name:<26} det={len(dets):<4} "
              f"load={tm.load_s*1000:.0f} tile={tm.tile_s*1000:.0f} "
              f"infer={tm.infer_s*1000:.0f} nms={tm.nms_s*1000:.0f}ms")
    _write_detect_timing(timing_csv, rows)


def _write_detect_timing(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "frame_stem", "load_s", "tile_s", "infer_s", "nms_s", "detect_latency_s"])
        for idx, stem, ls, ts, is_, ns in rows:
            w.writerow([idx, stem, f"{ls:.6f}", f"{ts:.6f}", f"{is_:.6f}", f"{ns:.6f}", f"{ts+is_+ns:.6f}"])


def detect_subprocess(det_cfg: dict, toolkits_root: Path, frames_dir: Path,
                      out_dir: Path, timing_csv: Path, run: dict) -> bool:
    """调用现有 detect_script.py / detect_script_mmdet.py（不改现有代码）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = toolkits_root / det_cfg["ckpt"]
    common = ["--input_dir", str(frames_dir), "--output_dir", str(out_dir),
              "--timing_csv", str(timing_csv), "--overlap", str(run["overlap"]),
              "--device", run["device"]]
    if det_cfg["type"] == "yolo":
        cmd = [sys.executable, str(_PIPELINE_DIR / "detect_script.py"),
               "--model", str(ckpt), "--crop_size", str(run["patch_size"])] + common
    else:
        cmd = [sys.executable, str(_PIPELINE_DIR / "detect_script_mmdet.py"),
               "--config", str(toolkits_root / det_cfg["config"]), "--ckpt", str(ckpt),
               "--patch_size", str(run["patch_size"])] + common
    return _run(cmd, out_dir / "_detect_log.txt") == 0


# =========================================================================
# Phase 2 · 跟踪
# =========================================================================
def track_inproc(tracker, frames_dir: Path, detect_dir: Path, out_dir: Path, timing_csv: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    images = _list_images(frames_dir)
    rows = []
    for idx, p in enumerate(images, 1):
        frame = cv2.imread(str(p))  # I/O 不计入 track_latency
        if frame is None:
            print(f"[WARN] 读图失败: {p}")
            continue
        t0 = time.perf_counter()
        tracker.process_frame(idx, frame, detect_dir / f"{p.stem}.txt")
        rows.append((idx, p.stem, time.perf_counter() - t0))
    tracker.save(out_dir)
    path = timing_csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "frame_stem", "track_latency_s"])
        for idx, stem, dt in rows:
            w.writerow([idx, stem, f"{dt:.6f}"])


def track_subprocess(trk_name: str, cmc: str, frames_dir: Path, detect_dir: Path,
                     out_dir: Path, timing_csv: Path, run: dict) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    script = _PIPELINE_DIR / "OT" / f"{trk_name}.py"
    cmd = [sys.executable, str(script), "--frames_dir", str(frames_dir),
           "--detect_result_dir", str(detect_dir), "--output_dir", str(out_dir),
           "--conf_thresh", str(run["conf_thresh"]), "--cmc_method", cmc,
           "--timing_csv", str(timing_csv)]
    if trk_name in {"deep_oc_sort", "strong_sort"}:
        cmd += ["--reid_weights", run["reid_weights"], "--device", run["device"]]
    return _run(cmd, out_dir / "_track_log.txt") == 0


def _run(cmd: List[str], log: Optional[Path]) -> int:
    print("[CMD]", " ".join(cmd))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace")
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        print("[ERROR] rc =", proc.returncode)
        for ln in proc.stdout.splitlines()[-20:]:
            print("  ", ln)
    return proc.returncode


# =========================================================================
# 主编排
# =========================================================================
def run(cfg: dict) -> Path:
    paths, run_cfg = cfg["paths"], cfg["run"]
    baseline_root = Path(paths["baseline_root"]).resolve()
    frames_root = Path(paths["frames_root"]).resolve()
    toolkits_root = Path(paths["toolkits_root"]).resolve()
    executor = run_cfg.get("executor", "inprocess")
    overlap = run_cfg["overlap"]
    ov_tag = f"ov{overlap}"
    p_tag = f"P{run_cfg['P']:g}"

    detect_root = baseline_root / "detect_result" / ov_tag
    ot_root = baseline_root / run_cfg.get("ot_result_dirname", "OT_result_streaming") / ov_tag
    scores_root = baseline_root / run_cfg.get("scores_dirname", "streaming_hota_scores") / ov_tag
    gt_root = baseline_root / "GT_OT"
    tmp_eval_root = baseline_root / "tmp" / "streaming_eval"
    tmp_eval_root.mkdir(parents=True, exist_ok=True)
    output_xlsx = Path(cfg.get("output_xlsx") or (baseline_root / "ot_eval_results.xlsx"))

    detectors = cfg["detectors"]
    trackers = cfg["trackers"]
    cmcs = cfg.get("cmc", ["sof"])
    classes = cfg.get("classes", list(TRACK_CLASS_IDS))
    seqs = cfg["sequences"]
    pdefaults = cfg.get("pipeline_defaults", {"yolo": "sliding_window", "mmdet": "sahi_merge"})

    print(f"Executor : {executor}   Overlap: {overlap}px → {ov_tag}/")
    print(f"Detectors: {list(detectors)}\nTrackers : {list(trackers)}  CMC: {cmcs}")
    print(f"Sequences: {[s['name'] for s in seqs]}  Classes: {classes}  P={run_cfg['P']}")

    pipe_kwargs = dict(patch_size=run_cfg["patch_size"], overlap=overlap,
                       batch_size=run_cfg.get("batch_size", 16),
                       score_thr=run_cfg.get("score_thr", 0.25),
                       nms_iou=run_cfg.get("nms_iou", 0.45),
                       merge_iou=run_cfg.get("nms_iou", 0.45),
                       merge_nms_type=run_cfg.get("merge_nms_type", "nms"))

    # ---- Phase 1: 检测（按 detector 分组，模型只 load 一次）----
    for det_name, det_cfg in detectors.items():
        det_obj = pipe_obj = None  # 延迟到真正需要跑时再 load
        for seq in seqs:
            det_out = detect_root / det_name / seq["name"]
            timing_csv = det_out / "_detect_timing.csv"
            if timing_csv.is_file() and any(det_out.glob("*.txt")):
                print(f"[P1 CACHE] {det_name} × {seq['name']}")
                continue
            frames_dir = frames_root / seq["frames_subdir"]
            if not frames_dir.is_dir():
                print(f"[P1 WARN] frames 不存在: {frames_dir}")
                continue
            print(f"[P1 RUN] {det_name} × {seq['name']}")
            if executor == "inprocess":
                if det_obj is None:
                    build_kw = {"ckpt": str(toolkits_root / det_cfg["ckpt"])}
                    if det_cfg["type"] == "mmdet":
                        build_kw["config"] = str(toolkits_root / det_cfg["config"])
                    det_obj = build_detector(det_cfg["type"], **build_kw).load(run_cfg["device"])
                    pipe_type = det_cfg.get("pipeline") or pdefaults.get(det_cfg["type"], "sliding_window")
                    pipe_obj = build_pipeline(pipe_type, **pipe_kwargs)
                detect_inproc(det_obj, pipe_obj, frames_dir, det_out, timing_csv)
            else:
                detect_subprocess(det_cfg, toolkits_root, frames_dir, det_out, timing_csv, run_cfg)
        del det_obj, pipe_obj  # 释放显存后再进入下一个 detector

    # ---- Phase 2: 跟踪 ----
    for det_name in detectors:
        for trk_name in trackers:
            for cmc in cmcs:
                for seq in seqs:
                    detect_dir = detect_root / det_name / seq["name"]
                    trk_out = ot_root / det_name / f"{trk_name}_{cmc}" / seq["name"]
                    timing_csv = trk_out / "_track_timing.csv"
                    if timing_csv.is_file() and any(trk_out.rglob("result.txt")):
                        print(f"[P2 CACHE] {det_name}/{trk_name}_{cmc} × {seq['name']}")
                        continue
                    if not detect_dir.is_dir():
                        print(f"[P2 WARN] detect 缺失: {detect_dir}")
                        continue
                    frames_dir = frames_root / seq["frames_subdir"]
                    print(f"[P2 RUN] {det_name}/{trk_name}_{cmc} × {seq['name']}")
                    if executor == "inprocess":
                        tracker = build_tracker(
                            "boxmot", name=trk_name, conf_thresh=run_cfg["conf_thresh"],
                            cmc_method=cmc, reid_weights=run_cfg["reid_weights"],
                            device=run_cfg["device"], allowed_class_ids=set(classes),
                        )
                        track_inproc(tracker, frames_dir, detect_dir, trk_out, timing_csv)
                    else:
                        track_subprocess(trk_name, cmc, frames_dir, detect_dir, trk_out, timing_csv, run_cfg)

    # ---- Phase 3: 评测 ----
    combos = []
    for det_name in detectors:
        for trk_name in trackers:
            for cmc in cmcs:
                print(f"[P3 EVAL] {det_name}/{trk_name}_{cmc}")
                combos.append(evaluate_combination(
                    det_name, trk_name, cmc, seqs, classes,
                    detect_root, ot_root, scores_root, gt_root,
                    P=run_cfg["P"], p_tag=p_tag, tmp_eval_root=tmp_eval_root,
                    tau_budget=run_cfg.get("tau_budget"),
                ))
    write_excel(output_xlsx, combos, seqs, classes)
    print(f"\n[DONE] 汇总写入: {output_xlsx}")
    return output_xlsx
