"""
eval_tiled_yolo.py — YOLO Tiled Inference on Full-Resolution Test Images
========================================================================
CPU-path evaluation that mirrors eval_tiled.py exactly, replacing the
MMDetection backend with Ultralytics YOLO.

Pipeline comparison
-------------------
  eval_tiled.py       : cv2.imread → CPU sliding-window → inference_detector → NMS
  eval_tiled_yolo.py  : cv2.imread → CPU sliding-window → YOLO.predict       → NMS

This is the apples-to-apples counterpart of eval_tiled.py for YOLO models.
Use eval_gpu_pipeline.py instead if you want the GPU-accelerated path
(nvJPEG + CUDA tiling).

Class IDs
---------
YOLO models trained on this dataset output sparse class IDs directly:
  0=pedestrian  1=bicycle  2=car  5=bus  7=truck
No remapping is needed (unlike the MMDet 0-indexed → sparse remapping).

Metric
------
  COCO-style 101-point AP at IoU [0.50, 0.55, ..., 0.95]

Output
------
  Same JSON schema as eval_tiled.py — readable by compare.py

Usage
-----
  python eval_tiled_yolo.py \\
      --model /path/to/best.pt \\
      --dataset-root /path/to/project/HRAD-Dataset

  # Override scenes / params
  python eval_tiled_yolo.py --model best.pt --dataset-root ... \\
      --overlap 100 --score-thr 0.25 --nms-iou 0.45 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torchvision.ops import nms as torchvision_nms


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

CLASS_NAMES: Dict[int, str] = {
    0: "pedestrian",
    1: "bicycle",
    2: "car",
    5: "bus",
    7: "truck",
}

DEFAULT_TEST_SCENES = [
    ("UAV-Base-1.14-full", 4),
    ("UAV-Base-1.14-full", 6),
    ("SceneC", 2),
    ("SceneC", 3),
    ("SceneC", 4),
]

IOU_THRESHOLDS = [round(t, 2) for t in np.arange(0.50, 1.00, 0.05).tolist()]


# ─────────────────────────────────────────────────────────────────────────────
# Tiling  (identical to eval_tiled.py)
# ─────────────────────────────────────────────────────────────────────────────

def tile_image(img: np.ndarray, crop_size: int = 640, overlap: int = 100
               ) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """Sliding-window tiling with boundary snap-to-edge."""
    H, W = img.shape[:2]
    step = crop_size - overlap
    crops, offsets = [], []
    x = 0
    while x < W:
        if x + crop_size > W:
            x = max(W - crop_size, 0)
        y = 0
        while y < H:
            if y + crop_size > H:
                y = max(H - crop_size, 0)
            crops.append(np.ascontiguousarray(img[y:y + crop_size, x:x + crop_size]))
            offsets.append((x, y))
            if y + crop_size >= H:
                break
            y += step
        if x + crop_size >= W:
            break
        x += step
    return crops, offsets


# ─────────────────────────────────────────────────────────────────────────────
# YOLO inference on one full-resolution image
# ─────────────────────────────────────────────────────────────────────────────

def infer_image(model, img_bgr: np.ndarray,
                crop_size: int, overlap: int, batch_size: int,
                score_thr: float, nms_iou: float
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Run tiled YOLO inference on a full-resolution BGR image.

    Returns
    -------
    boxes   : (K, 4) float32  x1y1x2y2  absolute pixels
    scores  : (K,)   float32
    classes : (K,)   int32    sparse class IDs (0,1,2,5,7)
    timing  : dict   {"tile_ms", "infer_ms", "nms_ms"}
    """
    t0 = time.perf_counter()
    crops, offsets = tile_image(img_bgr, crop_size, overlap)
    t1 = time.perf_counter()

    all_boxes, all_scores, all_classes = [], [], []

    for i in range(0, len(crops), batch_size):
        batch_crops   = crops[i:i + batch_size]
        batch_offsets = offsets[i:i + batch_size]

        # Ultralytics predict: accepts a list of BGR numpy arrays
        results = model.predict(batch_crops, conf=score_thr, iou=nms_iou,
                                verbose=False)

        for r, (ox, oy) in zip(results, batch_offsets):
            if len(r.boxes) == 0:
                continue
            boxes   = r.boxes.xyxy.cpu().float().numpy()   # (K, 4)
            scores  = r.boxes.conf.cpu().float().numpy()   # (K,)
            classes = r.boxes.cls.cpu().int().numpy()      # (K,) sparse IDs

            boxes[:, 0] += ox;  boxes[:, 2] += ox
            boxes[:, 1] += oy;  boxes[:, 3] += oy

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_classes.append(classes)

    t2 = time.perf_counter()

    if not all_boxes:
        empty_f = np.zeros((0,), dtype=np.float32)
        timing = {"tile_ms": (t1 - t0) * 1000,
                  "infer_ms": (t2 - t1) * 1000,
                  "nms_ms": 0.0}
        return np.zeros((0, 4), dtype=np.float32), empty_f, \
               np.zeros((0,), dtype=np.int32), timing

    boxes_cat   = np.concatenate(all_boxes)
    scores_cat  = np.concatenate(all_scores)
    classes_cat = np.concatenate(all_classes)

    # Global per-class NMS across all tiles
    keep_idx = []
    for cls_id in np.unique(classes_cat):
        mask = classes_cat == cls_id
        idx  = np.where(mask)[0]
        t_boxes  = torch.from_numpy(boxes_cat[idx]).float()
        t_scores = torch.from_numpy(scores_cat[idx]).float()
        kept = torchvision_nms(t_boxes, t_scores, nms_iou).numpy()
        keep_idx.extend(idx[kept])

    t3 = time.perf_counter()

    keep_idx = np.array(keep_idx)
    timing = {"tile_ms":  (t1 - t0) * 1000,
              "infer_ms": (t2 - t1) * 1000,
              "nms_ms":   (t3 - t2) * 1000}
    return boxes_cat[keep_idx], scores_cat[keep_idx], classes_cat[keep_idx], timing


# ─────────────────────────────────────────────────────────────────────────────
# GT loader  (identical to eval_tiled.py)
# ─────────────────────────────────────────────────────────────────────────────

def load_gt(label_path: Path, img_w: int, img_h: int
            ) -> List[Tuple[int, float, float, float, float]]:
    """Parse 6-field annotation → list of (class_id, x1, y1, x2, y2)."""
    boxes = []
    if not label_path.exists():
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            cls = int(float(parts[0]))
            cx  = float(parts[2]) * img_w
            cy  = float(parts[3]) * img_h
            bw  = float(parts[4]) * img_w
            bh  = float(parts[5]) * img_h
            boxes.append((cls, cx - bw / 2, cy - bh / 2,
                               cx + bw / 2, cy + bh / 2))
    return boxes


# ─────────────────────────────────────────────────────────────────────────────
# COCO-style AP  (identical to eval_tiled.py)
# ─────────────────────────────────────────────────────────────────────────────

def _iou(a, b) -> float:
    ix1 = max(a[0], b[0]);  iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]);  iy2 = min(a[3], b[3])
    iw  = max(0.0, ix2 - ix1);  ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _ap_at_iou(all_dets: list, gt_by_img: dict, iou_thresh: float) -> float:
    n_gt = sum(len(v) for v in gt_by_img.values())
    if n_gt == 0:
        return float("nan")
    if not all_dets:
        return 0.0

    matched = {img_id: [False] * len(gts) for img_id, gts in gt_by_img.items()}
    tp = np.zeros(len(all_dets))
    fp = np.zeros(len(all_dets))

    for i, (img_id, conf, dx1, dy1, dx2, dy2) in enumerate(all_dets):
        gts = gt_by_img.get(img_id, [])
        best_iou, best_j = 0.0, -1
        for j, (gx1, gy1, gx2, gy2) in enumerate(gts):
            if matched[img_id][j]:
                continue
            v = _iou((dx1, dy1, dx2, dy2), (gx1, gy1, gx2, gy2))
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= iou_thresh:
            matched[img_id][best_j] = True
            tp[i] = 1
        else:
            fp[i] = 1

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall    = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum + 1e-9)

    ap = 0.0
    for t in np.linspace(0.0, 1.0, 101):
        p = precision[recall >= t].max() if (recall >= t).any() else 0.0
        ap += p / 101.0
    return ap


def compute_metrics(det_by_cls: dict, gt_by_cls: dict) -> dict:
    all_classes = sorted(set(gt_by_cls) | set(det_by_cls))
    results = {}
    for cls in all_classes:
        dets = sorted(det_by_cls.get(cls, []), key=lambda x: -x[1])
        gts  = gt_by_cls.get(cls, {})
        n_gt = sum(len(v) for v in gts.values())

        aps = [_ap_at_iou(dets, gts, thr) for thr in IOU_THRESHOLDS]
        valid   = [a for a in aps if not np.isnan(a)]
        ap50    = aps[0] if not np.isnan(aps[0]) else float("nan")
        ap50_95 = float(np.mean(valid)) if valid else float("nan")

        results[cls] = {
            "AP50":    ap50,
            "AP50_95": ap50_95,
            "n_gt":    n_gt,
            "n_det":   len(dets),
        }
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, test_scenes, dataset_root: Path,
             crop_size: int, overlap: int, batch_size: int,
             score_thr: float, nms_iou: float):

    det_by_cls: Dict[int, list]            = defaultdict(list)
    gt_by_cls:  Dict[int, Dict[str, list]] = defaultdict(lambda: defaultdict(list))

    total_images = sum(
        len(list((dataset_root / ds / "images" / str(sc)).glob("*.jpg")))
        for ds, sc in test_scenes
        if (dataset_root / ds / "images" / str(sc)).exists()
    )

    print(f"\n{'='*70}")
    print(f"  Evaluating {total_images} images across {len(test_scenes)} scenes")
    print(f"  Inference backend : Ultralytics YOLO (cv2 load + CPU tiling)")
    print(f"{'='*70}")

    processed  = 0
    t_wall_all = 0.0
    acc = {"load_ms": 0.0, "tile_ms": 0.0, "infer_ms": 0.0, "nms_ms": 0.0}

    for ds_name, scene_id in test_scenes:
        img_dir = dataset_root / ds_name / "images" / str(scene_id)
        lbl_dir = dataset_root / ds_name / "labels" / str(scene_id)
        if not img_dir.exists():
            print(f"  [WARN] Not found: {img_dir}")
            continue

        img_paths = sorted(img_dir.glob("*.jpg"))
        print(f"\n  Scene: {ds_name}/scene {scene_id}  ({len(img_paths)} images)")

        for img_path in img_paths:
            img_id   = f"{ds_name}_s{scene_id}_{img_path.stem}"
            lbl_path = lbl_dir / (img_path.stem + ".txt")

            t_read0 = time.perf_counter()
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            read_ms = (time.perf_counter() - t_read0) * 1000
            img_h, img_w = img_bgr.shape[:2]

            boxes, scores, classes, timing = infer_image(
                model, img_bgr, crop_size, overlap, batch_size, score_thr, nms_iou)

            elapsed_ms = read_ms + timing["tile_ms"] + timing["infer_ms"] + timing["nms_ms"]
            t_wall_all += elapsed_ms
            acc["load_ms"]  += read_ms
            acc["tile_ms"]  += timing["tile_ms"]
            acc["infer_ms"] += timing["infer_ms"]
            acc["nms_ms"]   += timing["nms_ms"]

            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i].tolist()
                det_by_cls[int(classes[i])].append(
                    (img_id, float(scores[i]), x1, y1, x2, y2))

            for cls, x1, y1, x2, y2 in load_gt(lbl_path, img_w, img_h):
                gt_by_cls[cls][img_id].append((x1, y1, x2, y2))

            processed += 1
            if processed % 20 == 0 or processed == total_images:
                avg_ms = t_wall_all / processed
                eta_s  = avg_ms * (total_images - processed) / 1000
                print(f"    [{processed:>4}/{total_images}]  "
                      f"avg {avg_ms:.0f} ms/img  ETA {eta_s/60:.1f} min  "
                      f"(last: load={read_ms:.0f}ms  tile={timing['tile_ms']:.0f}ms  "
                      f"infer={timing['infer_ms']:.0f}ms  nms={timing['nms_ms']:.0f}ms)")

    print(f"\n  Total end-to-end time: {t_wall_all/1000:.1f} s  "
          f"({t_wall_all/max(processed,1):.0f} ms/img)")

    return det_by_cls, gt_by_cls, t_wall_all / 1000, processed, acc


def print_results(per_class: dict) -> Tuple[float, float]:
    ap50_list, ap50_95_list = [], []
    print(f"\n{'='*72}")
    print(f"  {'Class':<14} {'GT':>6} {'Det':>6} {'AP@0.5':>9} {'AP@0.5:0.95':>12}")
    print(f"  {'-'*14} {'-'*6} {'-'*6} {'-'*9} {'-'*12}")

    for cls in sorted(per_class):
        r    = per_class[cls]
        name = CLASS_NAMES.get(cls, f"class{cls}")
        ap50   = r["AP50"]
        ap5095 = r["AP50_95"]
        s50   = f"{ap50:.4f}"   if not np.isnan(ap50)   else "   N/A "
        s5095 = f"{ap5095:.4f}" if not np.isnan(ap5095) else "     N/A   "
        print(f"  {name:<14} {r['n_gt']:>6} {r['n_det']:>6} {s50:>9} {s5095:>12}")
        if not np.isnan(ap50):
            ap50_list.append(ap50)
        if not np.isnan(ap5095):
            ap50_95_list.append(ap5095)

    mAP50   = float(np.mean(ap50_list))   if ap50_list   else 0.0
    mAP5095 = float(np.mean(ap50_95_list)) if ap50_95_list else 0.0
    print(f"  {'-'*14} {'-'*6} {'-'*6} {'-'*9} {'-'*12}")
    print(f"  {'mAP':<14} {'':>6} {'':>6} {mAP50:>9.4f} {mAP5095:>12.4f}")
    print(f"{'='*72}")
    return mAP50, mAP5095


def print_timing_report(acc: dict, n_images: int):
    total_ms = sum(acc.values())
    n = max(n_images, 1)
    print(f"\n{'='*70}")
    print(f"  End-to-End Timing Report  ({n_images} images)")
    print(f"  {'Component':<18} {'Total (s)':>10} {'Mean (ms/img)':>14} {'% of total':>11}")
    print(f"  {'-'*18} {'-'*10} {'-'*14} {'-'*11}")
    components = [
        ("Image load",  "load_ms"),
        ("Tiling",      "tile_ms"),
        ("Inference",   "infer_ms"),
        ("NMS",         "nms_ms"),
    ]
    for label, key in components:
        ms  = acc[key]
        pct = ms / total_ms * 100 if total_ms > 0 else 0.0
        print(f"  {label:<18} {ms/1000:>10.2f} {ms/n:>14.1f} {pct:>10.1f}%")
    print(f"  {'-'*18} {'-'*10} {'-'*14} {'-'*11}")
    print(f"  {'TOTAL':<18} {total_ms/1000:>10.2f} {total_ms/n:>14.1f} {'100.0%':>11}")
    print(f"{'='*70}")


def save_results(output_dir: Path, args, per_class: dict,
                 mAP50: float, mAP5095: float,
                 test_scenes, total_time_s: float, n_images: int,
                 timing_acc: dict):
    output_dir.mkdir(parents=True, exist_ok=True)

    run_dir = Path(args.model).parent.parent.name   # hrad-yolov5m
    _prefix = "hrad-"
    model_label = run_dir[len(_prefix):] if run_dir.startswith(_prefix) else run_dir
    n = max(n_images, 1)

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model":     model_label,
        "eval_config": {
            "crop_size":           args.crop_size,
            "overlap":             args.overlap,
            "score_thr":           args.score_thr,
            "nms_iou":             args.nms_iou,
            "batch_size":          args.batch_size,
            "inference_backend":   "tiled_yolo",
            "device":              args.device,
        },
        "dataset": {
            "test_scenes": [f"{ds}/scene{sc}" for ds, sc in test_scenes],
            "n_images":    n_images,
        },
        "metrics": {
            "mAP_50":    round(mAP50,   4),
            "mAP_50_95": round(mAP5095, 4),
            "per_class": {
                CLASS_NAMES.get(cls, f"class{cls}"): {
                    "AP_50":    round(r["AP50"],    4) if not np.isnan(r["AP50"])    else None,
                    "AP_50_95": round(r["AP50_95"], 4) if not np.isnan(r["AP50_95"]) else None,
                    "n_gt":  r["n_gt"],
                    "n_det": r["n_det"],
                }
                for cls, r in sorted(per_class.items())
            },
        },
        "timing": {
            "total_s":      round(total_time_s, 2),
            "per_image_ms": round(total_time_s / n * 1000, 1),
            "breakdown_ms": {
                "load":  round(timing_acc["load_ms"]  / n, 1),
                "tile":  round(timing_acc["tile_ms"]  / n, 1),
                "infer": round(timing_acc["infer_ms"] / n, 1),
                "nms":   round(timing_acc["nms_ms"]   / n, 1),
            },
        },
    }

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"{model_label}_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved -> {out_path}\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="YOLO tiled inference on full-resolution test images")
    p.add_argument("--model",        required=True,
                   help="Ultralytics YOLO .pt weights")
    p.add_argument("--dataset-root", required=True,
                   help="HRAD-Dataset root directory")
    p.add_argument("--scenes",  nargs="+", default=None,
                   help="Override test scenes, e.g. SceneC/1 SceneC/2")
    p.add_argument("--output",  default="./eval_results",
                   help="Output directory for JSON report")
    p.add_argument("--crop-size",  type=int,   default=640)
    p.add_argument("--overlap",    type=int,   default=100)
    p.add_argument("--score-thr",  type=float, default=0.25)
    p.add_argument("--nms-iou",    type=float, default=0.45)
    p.add_argument("--batch-size", type=int,   default=16,
                   help="Tiles per inference batch (default 16)")
    p.add_argument("--device",     default="cuda:0",
                   help="Inference device, e.g. cuda:0, cuda:1, cpu")
    return p.parse_args()


def resolve_scenes(args, dataset_root: Path):
    if args.scenes:
        scenes = []
        for s in args.scenes:
            ds, sc = s.rsplit("/", 1)
            scenes.append((ds, int(sc)))
        return scenes
    return DEFAULT_TEST_SCENES


def main():
    args = parse_args()

    from ultralytics import YOLO

    model_path   = Path(args.model)
    dataset_root = Path(args.dataset_root)
    output_dir   = Path(args.output)

    if not model_path.exists():
        import sys; sys.exit(f"[ERROR] Model not found: {model_path}")
    if not dataset_root.exists():
        import sys; sys.exit(f"[ERROR] Dataset root not found: {dataset_root}")

    test_scenes = resolve_scenes(args, dataset_root)

    print(f"Model        : {model_path}")
    print(f"Dataset root : {dataset_root}")
    print(f"Test scenes  : {[f'{d}/scene{s}' for d, s in test_scenes]}")
    print(f"Tiling       : crop={args.crop_size}, overlap={args.overlap}")
    print(f"Score thr    : {args.score_thr}  NMS IoU: {args.nms_iou}")
    print(f"Device       : {args.device}")

    print("\nLoading model...")
    model = YOLO(str(model_path))
    model.to(args.device)
    print("Model loaded.")

    det_by_cls, gt_by_cls, total_time_s, n_images, timing_acc = evaluate(
        model, test_scenes, dataset_root,
        args.crop_size, args.overlap, args.batch_size,
        args.score_thr, args.nms_iou,
    )

    print("\nComputing metrics...")
    per_class      = compute_metrics(det_by_cls, gt_by_cls)
    mAP50, mAP5095 = print_results(per_class)

    print_timing_report(timing_acc, n_images)

    save_results(output_dir, args, per_class, mAP50, mAP5095,
                 test_scenes, total_time_s, n_images, timing_acc)


if __name__ == "__main__":
    main()
