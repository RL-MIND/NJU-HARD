"""
eval_mmdet_large_image.py — MMDetection Large-Image Inference on Full-Resolution Test Images
=============================================================================================
Uses MMDetection's built-in large-image pipeline (mmdet.utils.large_image) and SAHI slicing,
mirroring the approach in mmdetection/demo/large_image_demo.py, instead of the hand-written
tiling + torchvision NMS in eval_tiled.py.

Tiling   : SAHI slice_image() → patch_size × patch_size crops
Merge    : mmdet.utils.large_image.merge_results_by_nms (mmcv.ops.batched_nms)
Metric   : COCO-style 101-point AP at IoU [0.50, 0.55, …, 0.95]
Output   : Same JSON schema as eval_tiled.py — readable by compare.py

Usage
-----
  python eval_mmdet_large_image.py \\
      --config   configs/faster_rcnn.py \\
      --ckpt     /path/to/best.pth \\
      --dataset-root /path/to/project/HRAD-Dataset

  # Override patch size / overlap
  python eval_mmdet_large_image.py --config configs/retinanet.py --ckpt best.pth \\
      --dataset-root ... --patch-size 640 --patch-overlap-ratio 0.15 --merge-iou-thr 0.45

  # Specify scenes manually
  python eval_mmdet_large_image.py --config configs/faster_rcnn.py --ckpt best.pth \\
      --dataset-root ... --scenes SceneC/1 SceneC/2

Dependencies (on top of mmdet / mmengine / mmcv)
-------------------------------------------------
  pip install -U sahi          # required by mmdet.utils.large_image

Class mapping (MMDet 0-indexed → original sparse class_id)
-----------------------------------------------------------
  model label 0 (pedestrian) ↔ GT class_id 0
  model label 1 (bicycle)    ↔ GT class_id 1
  model label 2 (car)        ↔ GT class_id 2
  model label 3 (bus)        ↔ GT class_id 5
  model label 4 (truck)      ↔ GT class_id 7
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

try:
    from sahi.slicing import slice_image
except ImportError:
    raise ImportError('Please run "pip install -U sahi" for large image inference.')

# ─────────────────────────────────────────────────────────────────────────────
# Constants  (identical to eval_tiled.py)
# ─────────────────────────────────────────────────────────────────────────────

LABEL_TO_CLSID = {0: 0, 1: 1, 2: 2, 3: 5, 4: 7}
CLSID_TO_LABEL = {v: k for k, v in LABEL_TO_CLSID.items()}
CLASS_NAMES     = {0: "pedestrian", 1: "bicycle", 2: "car", 5: "bus", 7: "truck"}

DEFAULT_TEST_SCENES = [
    ("UAV-Base-1.14-full", 4),
    ("UAV-Base-1.14-full", 6),
    ("SceneC", 2),
    ("SceneC", 3),
    ("SceneC", 4),
]

IOU_THRESHOLDS = [round(t, 2) for t in np.arange(0.50, 1.00, 0.05).tolist()]


# ─────────────────────────────────────────────────────────────────────────────
# MMDet large-image inference (one full-resolution image)
# ─────────────────────────────────────────────────────────────────────────────

def infer_image_mmdet(model, img_bgr: np.ndarray,
                      patch_size: int, overlap_ratio: float, batch_size: int,
                      score_thr: float, merge_iou_thr: float,
                      merge_nms_type: str
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Run MMDet large-image inference on a full-resolution BGR image.

    Slicing  : SAHI slice_image (same API as large_image_demo.py)
    Merge    : mmdet.utils.large_image.merge_results_by_nms
               (mmcv.ops.batched_nms — per-class NMS via idxs parameter)

    Returns
    -------
    boxes   : (K, 4) float32  x1y1x2y2  absolute pixels
    scores  : (K,)   float32
    labels  : (K,)   int32   MMDet 0-indexed labels
    timing  : dict   {"slice_ms", "infer_ms", "merge_ms"}
    """
    from mmdet.apis import inference_detector
    from mmdet.utils.large_image import merge_results_by_nms

    height, width = img_bgr.shape[:2]

    # ── 1. Slice with SAHI ───────────────────────────────────────────────────
    t0 = time.perf_counter()
    sliced = slice_image(
        img_bgr,
        slice_height=patch_size,
        slice_width=patch_size,
        auto_slice_resolution=False,
        overlap_height_ratio=overlap_ratio,
        overlap_width_ratio=overlap_ratio,
    )
    t1 = time.perf_counter()

    # ── 2. Batch inference ───────────────────────────────────────────────────
    slice_results = []
    start = 0
    while start < len(sliced):
        end    = min(start + batch_size, len(sliced))
        images = sliced.images[start:end]
        slice_results.extend(inference_detector(model, images))
        start  = end

    t2 = time.perf_counter()

    if not slice_results:
        empty = np.zeros((0,), dtype=np.float32)
        timing = {"slice_ms": (t1 - t0) * 1000,
                  "infer_ms": (t2 - t1) * 1000,
                  "merge_ms": 0.0}
        return np.zeros((0, 4), dtype=np.float32), empty, \
               np.zeros((0,), dtype=np.int32), timing

    # ── 3. Merge via mmdet built-in NMS ──────────────────────────────────────
    # starting_pixels: list of [x, y] top-left corners (SAHI convention)
    merged = merge_results_by_nms(
        slice_results,
        sliced.starting_pixels,
        src_image_shape=(height, width),
        nms_cfg={
            "type":          merge_nms_type,
            "iou_threshold": merge_iou_thr,
        },
    )
    t3 = time.perf_counter()

    pred = merged.pred_instances
    if len(pred) == 0:
        empty = np.zeros((0,), dtype=np.float32)
        timing = {"slice_ms": (t1 - t0) * 1000,
                  "infer_ms": (t2 - t1) * 1000,
                  "merge_ms": (t3 - t2) * 1000}
        return np.zeros((0, 4), dtype=np.float32), empty, \
               np.zeros((0,), dtype=np.int32), timing

    boxes  = pred.bboxes.cpu().float().numpy()
    scores = pred.scores.cpu().float().numpy()
    labels = pred.labels.cpu().int().numpy()

    # ── 4. Score threshold (applied after merge, same as large_image_demo.py)
    mask = scores >= score_thr
    timing = {"slice_ms": (t1 - t0) * 1000,
              "infer_ms": (t2 - t1) * 1000,
              "merge_ms": (t3 - t2) * 1000}
    return boxes[mask], scores[mask], labels[mask], timing


# ─────────────────────────────────────────────────────────────────────────────
# GT loader  (identical to eval_tiled.py)
# ─────────────────────────────────────────────────────────────────────────────

def load_gt(label_path: Path, img_w: int, img_h: int
            ) -> List[Tuple[int, float, float, float, float]]:
    """Parse 6-field annotation → list of (original_class_id, x1, y1, x2, y2)."""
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
             patch_size: int, overlap_ratio: float, batch_size: int,
             score_thr: float, merge_iou_thr: float, merge_nms_type: str):

    det_by_cls: Dict[int, list]            = defaultdict(list)
    gt_by_cls:  Dict[int, Dict[str, list]] = defaultdict(lambda: defaultdict(list))

    total_images = sum(
        len(list((dataset_root / ds / "images" / str(sc)).glob("*.jpg")))
        for ds, sc in test_scenes
        if (dataset_root / ds / "images" / str(sc)).exists()
    )

    print(f"\n{'='*70}")
    print(f"  Evaluating {total_images} images across {len(test_scenes)} scenes")
    print(f"  Inference backend : mmdet large-image (SAHI + merge_results_by_nms)")
    print(f"{'='*70}")

    processed  = 0
    t_wall_all = 0.0
    acc = {"load_ms": 0.0, "slice_ms": 0.0, "infer_ms": 0.0, "merge_ms": 0.0}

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

            boxes, scores, labels, timing = infer_image_mmdet(
                model, img_bgr,
                patch_size, overlap_ratio, batch_size,
                score_thr, merge_iou_thr, merge_nms_type,
            )

            elapsed_ms = read_ms + timing["slice_ms"] + timing["infer_ms"] + timing["merge_ms"]
            t_wall_all += elapsed_ms
            acc["load_ms"]  += read_ms
            acc["slice_ms"] += timing["slice_ms"]
            acc["infer_ms"] += timing["infer_ms"]
            acc["merge_ms"] += timing["merge_ms"]

            # Accumulate detections (remap MMDet label → original class_id)
            for i in range(len(boxes)):
                orig_cls = LABEL_TO_CLSID.get(int(labels[i]), -1)
                if orig_cls < 0:
                    continue
                x1, y1, x2, y2 = boxes[i].tolist()
                det_by_cls[orig_cls].append(
                    (img_id, float(scores[i]), x1, y1, x2, y2))

            # Accumulate GT
            for cls, x1, y1, x2, y2 in load_gt(lbl_path, img_w, img_h):
                gt_by_cls[cls][img_id].append((x1, y1, x2, y2))

            processed += 1
            if processed % 20 == 0 or processed == total_images:
                avg_ms = t_wall_all / processed
                eta_s  = avg_ms * (total_images - processed) / 1000
                print(f"    [{processed:>4}/{total_images}]  "
                      f"avg {avg_ms:.0f} ms/img  ETA {eta_s/60:.1f} min  "
                      f"(last: load={read_ms:.0f}ms  slice={timing['slice_ms']:.0f}ms  "
                      f"infer={timing['infer_ms']:.0f}ms  merge={timing['merge_ms']:.0f}ms)")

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
    print(f"  {'Component':<22} {'Total (s)':>10} {'Mean (ms/img)':>14} {'% of total':>11}")
    print(f"  {'-'*22} {'-'*10} {'-'*14} {'-'*11}")
    components = [
        ("Image load",     "load_ms"),
        ("Slicing (SAHI)", "slice_ms"),
        ("Inference",      "infer_ms"),
        ("Merge NMS",      "merge_ms"),
    ]
    for label, key in components:
        ms  = acc[key]
        pct = ms / total_ms * 100 if total_ms > 0 else 0.0
        print(f"  {label:<22} {ms/1000:>10.2f} {ms/n:>14.1f} {pct:>10.1f}%")
    print(f"  {'-'*22} {'-'*10} {'-'*14} {'-'*11}")
    print(f"  {'TOTAL':<22} {total_ms/1000:>10.2f} {total_ms/n:>14.1f} {'100.0%':>11}")
    print(f"{'='*70}")


def save_results(output_dir: Path, args, per_class: dict,
                 mAP50: float, mAP5095: float,
                 test_scenes, total_time_s: float, n_images: int,
                 timing_acc: dict):
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = Path(args.config).stem
    n = max(n_images, 1)

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model":     model_name,
        "ckpt":      str(args.ckpt),
        "config":    str(args.config),
        "eval_config": {
            "patch_size":          args.patch_size,
            "patch_overlap_ratio": args.patch_overlap_ratio,
            "merge_iou_thr":       args.merge_iou_thr,
            "merge_nms_type":      args.merge_nms_type,
            "score_thr":           args.score_thr,
            "batch_size":          args.batch_size,
            "inference_backend":   "mmdet_large_image",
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
                "slice": round(timing_acc["slice_ms"] / n, 1),
                "infer": round(timing_acc["infer_ms"] / n, 1),
                "merge": round(timing_acc["merge_ms"] / n, 1),
            },
        },
    }

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"{model_name}_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved -> {out_path}\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="MMDet large-image inference evaluation on full-resolution test images")
    p.add_argument("--config",       required=True, help="MMDet config file")
    p.add_argument("--ckpt",         required=True, help="Checkpoint (.pth)")
    p.add_argument("--dataset-root", required=True,
                   help="HRAD-Dataset root (contains SceneC/...)")
    p.add_argument("--scenes", nargs="+", default=None,
                   help="Override test scenes, e.g. SceneC/1 SceneC/2")
    p.add_argument("--output", default="./eval_results",
                   help="Output directory for JSON report")
    # Tiling — matches large_image_demo.py argument names
    p.add_argument("--patch-size",          type=int,   default=640,
                   help="Patch (slice) size in pixels (default 640)")
    p.add_argument("--patch-overlap-ratio", type=float, default=0.15,
                   help="Overlap ratio between adjacent patches (default 0.15 ≈ 100px on 640)")
    p.add_argument("--merge-iou-thr",       type=float, default=0.45,
                   help="IoU threshold for merge NMS (default 0.45)")
    p.add_argument("--merge-nms-type",      type=str,   default="nms",
                   help="NMS type for merging: nms | soft_nms (default nms)")
    p.add_argument("--score-thr",           type=float, default=0.25,
                   help="Score threshold applied after merge (default 0.25)")
    p.add_argument("--batch-size",          type=int,   default=16,
                   help="Patches per inference batch (default 16)")
    p.add_argument("--device",              default="cuda:0")
    return p.parse_args()


def resolve_scenes(args):
    if args.scenes:
        scenes = []
        for s in args.scenes:
            parts = s.split("/")
            scenes.append((parts[0], int(parts[1])))
        return scenes
    return DEFAULT_TEST_SCENES


def main():
    args = parse_args()

    from mmdet.apis import init_detector

    dataset_root = Path(args.dataset_root)
    test_scenes  = resolve_scenes(args)

    print(f"Config              : {args.config}")
    print(f"Checkpoint          : {args.ckpt}")
    print(f"Dataset root        : {dataset_root}")
    print(f"Test scenes         : {[f'{d}/scene{s}' for d, s in test_scenes]}")
    print(f"Patch size          : {args.patch_size}  overlap ratio: {args.patch_overlap_ratio}")
    print(f"Merge NMS           : {args.merge_nms_type}  iou_thr: {args.merge_iou_thr}")
    print(f"Score thr           : {args.score_thr}")
    print(f"Inference backend   : mmdet.utils.large_image.merge_results_by_nms")

    print("\nLoading model...")
    model = init_detector(args.config, args.ckpt, device=args.device)
    model.eval()
    print("Model loaded.")

    det_by_cls, gt_by_cls, total_time_s, n_images, timing_acc = evaluate(
        model, test_scenes, dataset_root,
        args.patch_size, args.patch_overlap_ratio, args.batch_size,
        args.score_thr, args.merge_iou_thr, args.merge_nms_type,
    )

    print("\nComputing metrics...")
    per_class       = compute_metrics(det_by_cls, gt_by_cls)
    mAP50, mAP5095  = print_results(per_class)

    print_timing_report(timing_acc, n_images)

    save_results(Path(args.output), args, per_class, mAP50, mAP5095,
                 test_scenes, total_time_s, n_images, timing_acc)


if __name__ == "__main__":
    main()
