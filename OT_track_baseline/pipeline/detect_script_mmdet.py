"""
detect_script_mmdet.py
======================
MMDetection 版的 tiled 大图检测脚本，输出格式与 detect_script.py（YOLO 版）完全一致：
    每张图一个 txt：
        class_id score x1 y1 x2 y2
    其中 class_id 已通过 LABEL_TO_CLSID 映射为 HRAD 稀疏编号（0/1/2/5/7）。

切块走 SAHI + mmdet.utils.large_image.merge_results_by_nms（与
toolkits/baseline/eval_mmdet_large_image.py 同一套实现）。

口径与 streaming-HOTA 对齐：
  - cv2.imread 不计入 per-frame elapsed
  - 仅 slice + inference + merge 算入 detect_latency
  - 写 --timing_csv 落 per-frame CSV

用法
----
    python detect_script_mmdet.py \\
        --config   ../toolkits/baseline/configs/retinanet.py \\
        --ckpt     ../toolkits/runs/baseline_v3/test_weights/retinanet_best_coco_bbox_mAP_epoch_1.pth \\
        --input_dir /path/to/dataset/SceneC/images/2 \\
        --output_dir ../OT_track_baseline/detect_result/retinanet/SceneC-2 \\
        --timing_csv ../OT_track_baseline/detect_result/retinanet/SceneC-2/_detect_timing.csv

类别映射（MMDet 0-indexed → HRAD 稀疏 class_id）
    baseline/configs/*.py 里所有 mmdet detector 都把 METAINFO 覆盖成
    4 类 ('pedestrian','car','bus','truck')，没有 bicycle，所以：
        model label 0 (pedestrian) ↔ class_id 0
        model label 1 (car)        ↔ class_id 2
        model label 2 (bus)        ↔ class_id 5
        model label 3 (truck)      ↔ class_id 7
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

LABEL_TO_CLSID = {0: 0, 1: 2, 2: 5, 3: 7}


def infer_image_mmdet(
    model,
    img_bgr: np.ndarray,
    patch_size: int,
    overlap_ratio: float,
    batch_size: int,
    score_thr: float,
    merge_iou_thr: float,
    merge_nms_type: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Tiled MMDet inference. 返回 (boxes, scores, labels, timing)：
        boxes: (K, 4) float32 xyxy 绝对像素
        scores: (K,)
        labels: (K,) int32 MMDet 0-indexed
        timing: {"tile_s", "infer_s", "nms_s"}
    """
    from mmdet.apis import inference_detector
    from mmdet.utils.large_image import merge_results_by_nms
    from sahi.slicing import slice_image

    height, width = img_bgr.shape[:2]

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

    slice_results = []
    start = 0
    while start < len(sliced):
        end = min(start + batch_size, len(sliced))
        images = sliced.images[start:end]
        slice_results.extend(inference_detector(model, images))
        start = end
    t2 = time.perf_counter()

    if not slice_results:
        timing = {"tile_s": t1 - t0, "infer_s": t2 - t1, "nms_s": 0.0}
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            timing,
        )

    # ─────────────────────────────────────────────────────────────────────
    # 坐标裁剪到 [0, patch_size]：
    #   CenterNet（以及部分 head）在 slice 边缘可能输出 x1<0 或 x2>slice_size，
    #   而 SAHI 的 merge_results_by_nms 内部用 BoundingBox 类校验,
    #   遇到负坐标会抛 "Box coords [minx,miny,maxx,maxy] cannot be negative".
    # 同时过滤掉裁剪后宽/高 <= 0 的退化 box。
    # ─────────────────────────────────────────────────────────────────────
    for i, r in enumerate(slice_results):
        if not hasattr(r, "pred_instances") or len(r.pred_instances) == 0:
            continue
        bboxes = r.pred_instances.bboxes
        if not hasattr(bboxes, "clamp_"):
            continue
        bboxes[:, 0::2].clamp_(min=0.0, max=float(patch_size))
        bboxes[:, 1::2].clamp_(min=0.0, max=float(patch_size))
        w = bboxes[:, 2] - bboxes[:, 0]
        h = bboxes[:, 3] - bboxes[:, 1]
        valid = (w > 1.0) & (h > 1.0)  # 至少 1 像素，更严过滤掉零面积
        if not bool(valid.all()):
            r.pred_instances = r.pred_instances[valid]
            slice_results[i] = r

    merged = merge_results_by_nms(
        slice_results,
        sliced.starting_pixels,
        src_image_shape=(height, width),
        nms_cfg={"type": merge_nms_type, "iou_threshold": merge_iou_thr},
    )
    t3 = time.perf_counter()
    timing = {"tile_s": t1 - t0, "infer_s": t2 - t1, "nms_s": t3 - t2}

    pred = merged.pred_instances
    if len(pred) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            timing,
        )

    boxes = pred.bboxes.cpu().float().numpy()
    scores = pred.scores.cpu().float().numpy()
    labels = pred.labels.cpu().int().numpy()

    mask = scores >= score_thr
    return boxes[mask], scores[mask], labels[mask], timing


def save_txt(txt_path: Path, boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray) -> None:
    """
    每行: class_id score x1 y1 x2 y2
    class_id 已经过 LABEL_TO_CLSID 映射。
    """
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(txt_path, "w", encoding="utf-8") as f:
        for i in range(len(boxes)):
            mmdet_label = int(labels[i])
            cls_id = LABEL_TO_CLSID.get(mmdet_label)
            if cls_id is None:
                continue
            x1, y1, x2, y2 = boxes[i].tolist()
            score = float(scores[i])
            f.write(f"{cls_id} {score:.6f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n")


def process_folder(
    model,
    input_dir: Path,
    output_dir: Path,
    patch_size: int,
    overlap_ratio: float,
    batch_size: int,
    score_thr: float,
    merge_iou_thr: float,
    merge_nms_type: str,
    timing_csv: Optional[Path] = None,
) -> None:
    image_paths = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    )
    if not image_paths:
        raise FileNotFoundError(f"No supported images in: {input_dir}")

    total = len(image_paths)
    total_time = 0.0
    print(f"Found {total} images in: {input_dir}")
    print(f"Output txt dir: {output_dir}")

    # 每帧记录 (idx, stem, load_s, tile_s, infer_s, nms_s)
    timing_rows: List[Tuple[int, str, float, float, float, float]] = []

    for idx, img_path in enumerate(image_paths, start=1):
        # cv2.imread 计时单独统计为 load_s
        t_load_0 = time.perf_counter()
        img_bgr = cv2.imread(str(img_path))
        load_s = time.perf_counter() - t_load_0
        if img_bgr is None:
            print(f"[WARN] Failed to read image: {img_path}")
            continue

        boxes, scores, labels, sub_timing = infer_image_mmdet(
            model=model,
            img_bgr=img_bgr,
            patch_size=patch_size,
            overlap_ratio=overlap_ratio,
            batch_size=batch_size,
            score_thr=score_thr,
            merge_iou_thr=merge_iou_thr,
            merge_nms_type=merge_nms_type,
        )
        elapsed = sub_timing["tile_s"] + sub_timing["infer_s"] + sub_timing["nms_s"]
        total_time += elapsed

        txt_path = output_dir / f"{img_path.stem}.txt"
        save_txt(txt_path, boxes, scores, labels)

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
    p = argparse.ArgumentParser(
        description="Tiled MMDet 大图检测，每张图输出 class_id score x1 y1 x2 y2"
    )
    p.add_argument("--config", required=True, help="MMDet 配置 .py 路径")
    p.add_argument("--ckpt", required=True, help="MMDet 权重 .pth 路径")
    p.add_argument("--input_dir", required=True, help="帧图片目录")
    p.add_argument("--output_dir", required=True, help="检测结果 txt 输出目录")
    p.add_argument("--patch_size", type=int, default=640, help="切块大小")
    p.add_argument("--overlap", type=int, default=100,
                   help="切块重叠像素数（与 YOLO detect_script.py 统一口径）。"
                        "内部会自动换算 ratio = overlap / patch_size 喂给 SAHI。")
    p.add_argument("--score_thr", type=float, default=0.25, help="置信度阈值")
    p.add_argument("--merge_iou_thr", type=float, default=0.45, help="块间 NMS IOU 阈值")
    p.add_argument(
        "--merge_nms_type",
        type=str,
        default="nms",
        choices=["nms", "soft_nms"],
        help="块间 NMS 类型",
    )
    p.add_argument("--batch_size", type=int, default=16, help="batch 内切块数")
    p.add_argument("--device", default="cuda:0", help="cuda:0 或 cpu")
    p.add_argument(
        "--timing_csv",
        type=str,
        default=None,
        help="Optional. 写 per-frame detect 算法耗时 CSV，列: frame_idx, frame_stem, detect_latency_s（不含 cv2.imread）",
    )
    return p.parse_args()


def main():
    args = parse_args()

    config_path = Path(args.config)
    ckpt_path = Path(args.ckpt)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # 某些 MMDet config（如 centernet.py）有 custom_imports = dict(imports=['centernet_utils'], ...)
    # 这些自定义模块文件直接放在 toolkits/baseline/ 下面，需要把那个目录加进 sys.path
    # 推断方式: config 在 .../baseline/configs/*.py，所以 .../baseline/ 是 config 的祖父目录
    import sys
    baseline_dir = config_path.resolve().parent.parent
    if baseline_dir.is_dir() and str(baseline_dir) not in sys.path:
        sys.path.insert(0, str(baseline_dir))
        print(f"[INFO] 注入 sys.path 以支持 custom_imports: {baseline_dir}")
    # config 同级目录也加上，覆盖 imports=['<同级文件>'] 的情况
    cfg_dir = config_path.resolve().parent
    if cfg_dir.is_dir() and str(cfg_dir) not in sys.path:
        sys.path.insert(0, str(cfg_dir))

    from mmdet.apis import init_detector
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input dir not found: {input_dir}")

    print(f"Config        : {config_path}")
    print(f"Checkpoint    : {ckpt_path}")
    print(f"Input dir     : {input_dir}")
    print(f"Output dir    : {output_dir}")
    # 内部换算: SAHI 的 slice_image 接 ratio (0~1)，统一对外的 --overlap (像素) ⇄ ratio
    if args.overlap < 0 or args.overlap >= args.patch_size:
        raise ValueError(
            f"overlap ({args.overlap}) 必须 ∈ [0, patch_size={args.patch_size})"
        )
    overlap_ratio = float(args.overlap) / float(args.patch_size)
    print(f"Tiling        : patch={args.patch_size}, overlap={args.overlap}px "
          f"(ratio={overlap_ratio:.4f})")
    print(f"Thresholds    : score={args.score_thr}, merge_iou={args.merge_iou_thr}")
    print(f"Merge NMS     : {args.merge_nms_type}")
    print(f"Device        : {args.device}")

    model = init_detector(str(config_path), str(ckpt_path), device=args.device)
    model.eval()

    process_folder(
        model=model,
        input_dir=input_dir,
        output_dir=output_dir,
        patch_size=args.patch_size,
        overlap_ratio=overlap_ratio,
        batch_size=args.batch_size,
        score_thr=args.score_thr,
        merge_iou_thr=args.merge_iou_thr,
        merge_nms_type=args.merge_nms_type,
        timing_csv=Path(args.timing_csv) if args.timing_csv else None,
    )


if __name__ == "__main__":
    main()
