from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from torchvision.ops import nms as torchvision_nms


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def tile_image(
    img: np.ndarray,
    crop_size: int = 640,
    overlap: int = 100,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """Sliding-window tiling with boundary snap-to-edge."""
    h, w = img.shape[:2]
    step = crop_size - overlap
    if step <= 0:
        raise ValueError(f"overlap must be smaller than crop_size, got crop_size={crop_size}, overlap={overlap}")

    crops: List[np.ndarray] = []
    offsets: List[Tuple[int, int]] = []

    x = 0
    while x < w:
        if x + crop_size > w:
            x = max(w - crop_size, 0)

        y = 0
        while y < h:
            if y + crop_size > h:
                y = max(h - crop_size, 0)

            crop = np.ascontiguousarray(img[y:y + crop_size, x:x + crop_size])
            crops.append(crop)
            offsets.append((x, y))

            if y + crop_size >= h:
                break
            y += step

        if x + crop_size >= w:
            break
        x += step

    return crops, offsets



def infer_image(
    model,
    img_bgr: np.ndarray,
    crop_size: int,
    overlap: int,
    batch_size: int,
    score_thr: float,
    nms_iou: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Run tiled YOLO inference on a full-resolution BGR image.

    Returns
    -------
    boxes   : (K, 4) float32, absolute xyxy pixels in original image
    scores  : (K,)   float32
    classes : (K,)   int32
    timing  : dict   {"tile_s", "infer_s", "nms_s"}
    """
    t0 = time.perf_counter()
    crops, offsets = tile_image(img_bgr, crop_size, overlap)
    t1 = time.perf_counter()

    all_boxes = []
    all_scores = []
    all_classes = []

    for i in range(0, len(crops), batch_size):
        batch_crops = crops[i:i + batch_size]
        batch_offsets = offsets[i:i + batch_size]

        results = model.predict(
            batch_crops,
            conf=score_thr,
            iou=nms_iou,
            verbose=False,
        )

        for r, (ox, oy) in zip(results, batch_offsets):
            if len(r.boxes) == 0:
                continue

            boxes = r.boxes.xyxy.detach().cpu().float().numpy()
            scores = r.boxes.conf.detach().cpu().float().numpy()
            classes = r.boxes.cls.detach().cpu().int().numpy()

            boxes[:, 0] += ox
            boxes[:, 2] += ox
            boxes[:, 1] += oy
            boxes[:, 3] += oy

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_classes.append(classes)

    t2 = time.perf_counter()

    if not all_boxes:
        timing = {"tile_s": t1 - t0, "infer_s": t2 - t1, "nms_s": 0.0}
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            timing,
        )

    boxes_cat = np.concatenate(all_boxes, axis=0)
    scores_cat = np.concatenate(all_scores, axis=0)
    classes_cat = np.concatenate(all_classes, axis=0)

    keep_indices = []
    for cls_id in np.unique(classes_cat):
        cls_mask = classes_cat == cls_id
        cls_indices = np.where(cls_mask)[0]
        cls_boxes = torch.from_numpy(boxes_cat[cls_indices]).float()
        cls_scores = torch.from_numpy(scores_cat[cls_indices]).float()
        kept = torchvision_nms(cls_boxes, cls_scores, nms_iou).cpu().numpy()
        keep_indices.extend(cls_indices[kept].tolist())

    keep_indices = np.array(sorted(keep_indices), dtype=np.int64)
    t3 = time.perf_counter()
    timing = {"tile_s": t1 - t0, "infer_s": t2 - t1, "nms_s": t3 - t2}
    return boxes_cat[keep_indices], scores_cat[keep_indices], classes_cat[keep_indices], timing



def save_txt(
    txt_path: Path,
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
) -> None:
    """
    Save detection results for one image.

    Output format per line:
        class_id score x1 y1 x2 y2
    All coordinates are absolute pixel coordinates in the original image.
    """
    txt_path.parent.mkdir(parents=True, exist_ok=True)

    with open(txt_path, "w", encoding="utf-8") as f:
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i].tolist()
            cls_id = int(classes[i])
            score = float(scores[i])
            f.write(f"{cls_id} {score:.6f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n")



def process_folder(
    model,
    input_dir: Path,
    output_dir: Path,
    crop_size: int,
    overlap: int,
    batch_size: int,
    score_thr: float,
    nms_iou: float,
    timing_csv: Optional[Path] = None,
) -> None:
    image_paths = sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in: {input_dir}")

    total = len(image_paths)
    total_time = 0.0

    print(f"Found {total} images in: {input_dir}")
    print(f"Output txt dir: {output_dir}")

    # 每帧记录 (idx, stem, load_s, tile_s, infer_s, nms_s)
    timing_rows: List[Tuple[int, str, float, float, float, float]] = []

    for idx, img_path in enumerate(image_paths, start=1):
        # cv2.imread 计时单独统计为 load_s（仍不计入 streaming-HOTA 的 detect_latency_s）
        t_load_0 = time.perf_counter()
        img_bgr = cv2.imread(str(img_path))
        load_s = time.perf_counter() - t_load_0
        if img_bgr is None:
            print(f"[WARN] Failed to read image: {img_path}")
            continue

        boxes, scores, classes, sub_timing = infer_image(
            model=model,
            img_bgr=img_bgr,
            crop_size=crop_size,
            overlap=overlap,
            batch_size=batch_size,
            score_thr=score_thr,
            nms_iou=nms_iou,
        )
        elapsed = sub_timing["tile_s"] + sub_timing["infer_s"] + sub_timing["nms_s"]
        total_time += elapsed

        txt_path = output_dir / f"{img_path.stem}.txt"
        save_txt(txt_path, boxes, scores, classes)

        timing_rows.append((
            idx, img_path.stem,
            load_s,
            sub_timing["tile_s"],
            sub_timing["infer_s"],
            sub_timing["nms_s"],
        ))

        print(
            f"[{idx:>4}/{total}] {img_path.name:<30} "
            f"det={len(boxes):<4} "
            f"load={load_s*1000:.0f}ms tile={sub_timing['tile_s']*1000:.0f}ms "
            f"infer={sub_timing['infer_s']*1000:.0f}ms nms={sub_timing['nms_s']*1000:.0f}ms "
            f"-> {txt_path.name}"
        )

    avg_ms = (total_time / total) * 1000 if total else 0.0
    print(f"Done. Average algorithm time (tile+infer+nms): {avg_ms:.1f} ms/image")

    if timing_csv is not None:
        timing_csv = Path(timing_csv)
        timing_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(timing_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            # detect_latency_s = tile + infer + nms (保留供 streaming-HOTA 直接读)
            w.writerow([
                "frame_idx", "frame_stem",
                "load_s", "tile_s", "infer_s", "nms_s", "detect_latency_s",
            ])
            for row in timing_rows:
                idx_, stem, ls, ts, is_, ns = row
                algo = ts + is_ + ns
                w.writerow([
                    idx_, stem,
                    f"{ls:.6f}", f"{ts:.6f}", f"{is_:.6f}", f"{ns:.6f}", f"{algo:.6f}",
                ])
        print(f"Per-frame timing CSV: {timing_csv}")



def parse_args():
    parser = argparse.ArgumentParser(
        description="Run tiled YOLO detection on an image folder and save one txt per image."
    )
    parser.add_argument("--model", required=True, help="Path to Ultralytics YOLO .pt weights")
    parser.add_argument("--input_dir", required=True, help="Folder containing input images")
    parser.add_argument("--output_dir", required=True, help="Folder to save output txt files")
    parser.add_argument("--crop_size", type=int, default=640, help="Sliding window crop size")
    parser.add_argument("--overlap", type=int, default=100, help="Sliding window overlap")
    parser.add_argument("--score_thr", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--nms_iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--batch_size", type=int, default=16, help="Tiles per inference batch")
    parser.add_argument("--device", default="cuda:0", help="Inference device, e.g. cuda:0 or cpu")
    parser.add_argument(
        "--timing_csv",
        type=str,
        default=None,
        help="Optional. 写 per-frame detect 算法耗时 CSV，列: frame_idx, frame_stem, detect_latency_s（不含 cv2.imread）",
    )
    return parser.parse_args()



def _load_ultralytics_model(model_path: Path):
    """
    根据权重文件名选择 Ultralytics 的模型类：
      - rtdetr*.pt → RTDETR 类
      - 其余 .pt   → YOLO 类

    实测（同一 rtdetr-l.pt, nc=8, 同一张图）验证过：
      - YOLO 类加载 rtdetr 权重时 r.boxes.cls 是 query slot 索引
        (如 75/173/279)、r.boxes.xyxy 是未反归一化的 0~1 值 → 全是垃圾。
      - RTDETR 类加载同一权重 cls∈{0..7}、xyxy 是绝对像素 → 正确。
    所以 rtdetr 必须走 RTDETR 类，不能用 YOLO 类的 auto-detect。
    """
    stem_lower = model_path.stem.lower()
    if "rtdetr" in stem_lower:
        from ultralytics import RTDETR
        print(f"[INFO] 检测到 rtdetr 权重，使用 RTDETR 类加载: {model_path.name}")
        return RTDETR(str(model_path))
    else:
        from ultralytics import YOLO
        return YOLO(str(model_path))


def main():
    args = parse_args()

    model_path = Path(args.model)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    print(f"Model      : {model_path}")
    print(f"Input dir  : {input_dir}")
    print(f"Output dir : {output_dir}")
    print(f"Tiling     : crop={args.crop_size}, overlap={args.overlap}")
    print(f"Thresholds : score={args.score_thr}, nms_iou={args.nms_iou}")
    print(f"Device     : {args.device}")

    model = _load_ultralytics_model(model_path)
    model.to(args.device)

    process_folder(
        model=model,
        input_dir=input_dir,
        output_dir=output_dir,
        crop_size=args.crop_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        score_thr=args.score_thr,
        nms_iou=args.nms_iou,
        timing_csv=Path(args.timing_csv) if args.timing_csv else None,
    )


if __name__ == "__main__":
    main()
