"""
detect_dfine.py
===============
Tiled D-FINE detection on full-resolution frames, producing the SAME output as
detect_script.py (YOLO) so the streaming-HOTA pipeline can consume it unchanged.

Output (identical to detect_script.py):
  <output_dir>/<frame_stem>.txt         one line per box:  class_id score x1 y1 x2 y2
  <timing_csv>                          frame_idx,frame_stem,load_s,tile_s,infer_s,nms_s,detect_latency_s

class_id in the txt is the ORIGINAL sparse id (0=ped 2=car 5=bus 7=truck), because
the trackers / GT / eval use CLASSES=[0,2,5,7]. D-FINE emits 0-indexed 0..3, which
this script maps back:  0->0, 1->2, 2->5, 3->7.

Runs in the D-FINE conda env (needs D-FINE's src on the path). Mirrors the tiling
and cross-tile NMS of detect_script.py exactly; only the per-tile inference call
is swapped for D-FINE.

Usage (single sequence):
  python detect_dfine.py \
      --dfine_root /path/to/project/toolkits/baseline/D-FINE \
      --config     /path/to/project/toolkits/baseline/D-FINE/configs/dfine/custom/dfine_hgnetv2_l_custom.yml \
      --resume     /path/to/project/output/dfine_hgnetv2_l_custom/best_stg1.pth \
      --input_dir  /path/to/dataset/SceneC/images/2 \
      --output_dir /path/to/project/OT_track_baseline/detect_result/ov100/dfine_l/SceneC-2 \
      --timing_csv /path/to/project/OT_track_baseline/detect_result/ov100/dfine_l/SceneC-2/_detect_timing.csv \
      --crop_size 640 --overlap 100 --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.ops import nms as torchvision_nms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# D-FINE 0-indexed label -> HRAD sparse class_id (matches convert/remap: ped/car/bus/truck)
DFINE_TO_SPARSE = {0: 0, 1: 2, 2: 5, 3: 7}


# ---------------------------------------------------------------------------
# Tiling — copied verbatim from detect_script.py so behaviour is identical.
# ---------------------------------------------------------------------------
def tile_image(img: np.ndarray, crop_size: int = 640, overlap: int = 100):
    h, w = img.shape[:2]
    step = crop_size - overlap
    if step <= 0:
        raise ValueError(f"overlap must be < crop_size, got crop={crop_size} overlap={overlap}")
    crops, offsets = [], []
    x = 0
    while x < w:
        if x + crop_size > w:
            x = max(w - crop_size, 0)
        y = 0
        while y < h:
            if y + crop_size > h:
                y = max(h - crop_size, 0)
            crops.append(np.ascontiguousarray(img[y:y + crop_size, x:x + crop_size]))
            offsets.append((x, y))
            if y + crop_size >= h:
                break
            y += step
        if x + crop_size >= w:
            break
        x += step
    return crops, offsets


# ---------------------------------------------------------------------------
# D-FINE model wrapper (per tools/inference/torch_inf.py)
# ---------------------------------------------------------------------------
def build_dfine(config: str, resume: str, device: str) -> nn.Module:
    from src.core import YAMLConfig  # requires --dfine_root on sys.path

    cfg = YAMLConfig(config, resume=resume)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False  # weights come from checkpoint

    ckpt = torch.load(resume, map_location="cpu")
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    cfg.model.load_state_dict(state)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            return self.postprocessor(self.model(images), orig_target_sizes)

    model = Model().to(device).eval()
    return model


@torch.no_grad()
def infer_tiles_dfine(
    model: nn.Module,
    crops: List[np.ndarray],
    offsets: List[Tuple[int, int]],
    device: str,
    batch_size: int,
    score_thr: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run D-FINE on all tiles of one frame, return global-coord boxes/scores/classes
    (classes already remapped to sparse 0/2/5/7). No cross-tile NMS here."""
    all_boxes, all_scores, all_classes = [], [], []

    for i in range(0, len(crops), batch_size):
        bc = crops[i:i + batch_size]
        bo = offsets[i:i + batch_size]

        # BGR uint8 HxWx3 -> RGB 640x640 float [0,1] CHW  (matches torch_inf: Resize+ToTensor, no ImageNet norm)
        batch, sizes = [], []
        for c in bc:
            ch, cw = c.shape[:2]
            rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
            if (cw, ch) != (640, 640):
                rgb = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_LINEAR)
            batch.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
            sizes.append([cw, ch])   # postprocessor rescales boxes back to tile pixel coords

        im = torch.stack(batch, 0).to(device)
        orig_sizes = torch.tensor(sizes, dtype=torch.float32, device=device)

        labels, boxes, scores = model(im, orig_sizes)  # each: (B, num_queries[, 4])

        labels = labels.cpu().numpy()
        boxes = boxes.cpu().numpy()
        scores = scores.cpu().numpy()

        for b in range(len(bc)):
            ox, oy = bo[b]
            lb, bx, sc = labels[b], boxes[b], scores[b]
            keep = sc > score_thr
            if not np.any(keep):
                continue
            bx = bx[keep].astype(np.float32).copy()
            sc = sc[keep].astype(np.float32)
            lb = lb[keep].astype(np.int64)
            # keep only the 4 known classes, remap to sparse ids
            sel = np.isin(lb, list(DFINE_TO_SPARSE.keys()))
            if not np.any(sel):
                continue
            bx, sc, lb = bx[sel], sc[sel], lb[sel]
            lb = np.array([DFINE_TO_SPARSE[int(x)] for x in lb], dtype=np.int32)
            bx[:, 0] += ox
            bx[:, 2] += ox
            bx[:, 1] += oy
            bx[:, 3] += oy
            all_boxes.append(bx)
            all_scores.append(sc)
            all_classes.append(lb)

    if not all_boxes:
        return (np.zeros((0, 4), np.float32),
                np.zeros((0,), np.float32),
                np.zeros((0,), np.int32))
    return (np.concatenate(all_boxes, 0),
            np.concatenate(all_scores, 0),
            np.concatenate(all_classes, 0))


def cross_tile_nms(boxes, scores, classes, nms_iou):
    """Per-class NMS across all tiles — same as detect_script.py."""
    if len(boxes) == 0:
        return boxes, scores, classes
    keep_all = []
    for cls_id in np.unique(classes):
        idx = np.where(classes == cls_id)[0]
        kb = torch.from_numpy(boxes[idx]).float()
        ks = torch.from_numpy(scores[idx]).float()
        kept = torchvision_nms(kb, ks, nms_iou).cpu().numpy()
        keep_all.extend(idx[kept].tolist())
    keep_all = np.array(sorted(keep_all), dtype=np.int64)
    return boxes[keep_all], scores[keep_all], classes[keep_all]


def save_txt(txt_path: Path, boxes, scores, classes):
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(txt_path, "w", encoding="utf-8") as f:
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i].tolist()
            f.write(f"{int(classes[i])} {float(scores[i]):.6f} "
                    f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n")


def process_folder(model, input_dir, output_dir, crop_size, overlap,
                   batch_size, score_thr, nms_iou, device, timing_csv):
    image_paths = sorted(p for p in input_dir.iterdir()
                         if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not image_paths:
        raise FileNotFoundError(f"No images in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(image_paths)
    print(f"Found {total} images in {input_dir}\nOutput: {output_dir}")
    rows = []

    for idx, img_path in enumerate(image_paths, start=1):
        t_load = time.perf_counter()
        img = cv2.imread(str(img_path))
        load_s = time.perf_counter() - t_load
        if img is None:
            print(f"[WARN] unreadable: {img_path}")
            continue

        t0 = time.perf_counter()
        crops, offsets = tile_image(img, crop_size, overlap)
        t1 = time.perf_counter()
        boxes, scores, classes = infer_tiles_dfine(
            model, crops, offsets, device, batch_size, score_thr)
        t2 = time.perf_counter()
        boxes, scores, classes = cross_tile_nms(boxes, scores, classes, nms_iou)
        t3 = time.perf_counter()

        tile_s, infer_s, nms_s = t1 - t0, t2 - t1, t3 - t2
        save_txt(output_dir / f"{img_path.stem}.txt", boxes, scores, classes)
        rows.append((idx, img_path.stem, load_s, tile_s, infer_s, nms_s))

        print(f"[{idx:>4}/{total}] {img_path.name:<32} det={len(boxes):<4} "
              f"load={load_s*1000:.0f} tile={tile_s*1000:.0f} "
              f"infer={infer_s*1000:.0f} nms={nms_s*1000:.0f} ms")

    if timing_csv is not None:
        timing_csv = Path(timing_csv)
        timing_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(timing_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame_idx", "frame_stem", "load_s", "tile_s",
                        "infer_s", "nms_s", "detect_latency_s"])
            for idx_, stem, ls, ts, is_, ns in rows:
                w.writerow([idx_, stem, f"{ls:.6f}", f"{ts:.6f}",
                            f"{is_:.6f}", f"{ns:.6f}", f"{ts + is_ + ns:.6f}"])
        print(f"Timing CSV: {timing_csv}")


def parse_args():
    ap = argparse.ArgumentParser(description="Tiled D-FINE detection (detect_script.py-compatible output)")
    ap.add_argument("--dfine_root", required=True, help="D-FINE repo root (added to sys.path for `src`)")
    ap.add_argument("--config", required=True, help="D-FINE custom yml (same used for training)")
    ap.add_argument("--resume", required=True, help="trained checkpoint (best_stg2.pth / best_stg1.pth)")
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--timing_csv", default=None)
    ap.add_argument("--crop_size", type=int, default=640)
    ap.add_argument("--overlap", type=int, default=100)
    ap.add_argument("--score_thr", type=float, default=0.25,
                    help="detection conf threshold (tracker later re-filters at 0.3)")
    ap.add_argument("--nms_iou", type=float, default=0.45)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, os.path.abspath(args.dfine_root))

    input_dir, output_dir = Path(args.input_dir), Path(args.output_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)

    print(f"Config : {args.config}\nResume : {args.resume}\nDevice : {args.device}\n"
          f"Tiling : crop={args.crop_size} overlap={args.overlap} "
          f"score_thr={args.score_thr} nms_iou={args.nms_iou}")

    model = build_dfine(args.config, args.resume, args.device)
    process_folder(
        model=model, input_dir=input_dir, output_dir=output_dir,
        crop_size=args.crop_size, overlap=args.overlap, batch_size=args.batch_size,
        score_thr=args.score_thr, nms_iou=args.nms_iou, device=args.device,
        timing_csv=Path(args.timing_csv) if args.timing_csv else None,
    )


if __name__ == "__main__":
    main()
