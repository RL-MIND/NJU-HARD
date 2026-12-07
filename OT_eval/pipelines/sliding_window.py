"""
pipelines/sliding_window.py
===========================
通用滑窗全图推理：切块 → 批推理 → 跨块逐类 torchvision NMS。

对 **任何** 检测器都适用（只依赖 Detections 契约）。逻辑抽取自 detect_script.py
的 tile_image + infer_image，YOLO 路径与现有实现数值一致。

计时口径：tile_s（切块）/ infer_s（批推理）/ nms_s（跨块 NMS），
三者之和 = detect_latency_s，与现有 CSV 完全一致（cv2.imread 不在此计）。
"""

from __future__ import annotations

import time
from typing import List, Tuple

import numpy as np

from ..core.interfaces import BaseDetector, BasePipeline
from ..core.registry import register_pipeline
from ..core.types import Detections, FrameTiming


def grid_starts(total: int, patch: int, overlap: int) -> List[int]:
    """
    一维滑窗起点序列，边界 snap-to-edge。切块网格的**单一真相源**：
    tile_image（sliding_window）与 vips_streaming 都用它，保证 tile 集合逐框一致。
    """
    step = patch - overlap
    if step <= 0:
        raise ValueError(f"overlap({overlap}) 必须 < patch({patch})")
    starts: List[int] = []
    v = 0
    while v < total:
        if v + patch > total:
            v = max(total - patch, 0)
        starts.append(v)
        if v + patch >= total:
            break
        v += step
    return starts


def tile_image(img: np.ndarray, crop_size: int, overlap: int
               ) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """滑窗切块，边界 snap-to-edge。x 外 y 内，与 detect_script.py 同顺序同结果。"""
    h, w = img.shape[:2]
    xs = grid_starts(w, crop_size, overlap)
    ys = grid_starts(h, crop_size, overlap)
    crops: List[np.ndarray] = []
    offsets: List[Tuple[int, int]] = []
    for x in xs:
        for y in ys:
            crops.append(np.ascontiguousarray(img[y:y + crop_size, x:x + crop_size]))
            offsets.append((x, y))
    return crops, offsets


def per_class_nms(dets: Detections, iou_thr: float) -> Detections:
    """逐类 torchvision NMS。"""
    if len(dets) == 0:
        return dets
    import torch
    from torchvision.ops import nms as tv_nms

    keep_all: List[int] = []
    for cls_id in np.unique(dets.classes):
        idx = np.where(dets.classes == cls_id)[0]
        b = torch.from_numpy(dets.boxes[idx]).float()
        s = torch.from_numpy(dets.scores[idx]).float()
        kept = tv_nms(b, s, iou_thr).cpu().numpy()
        keep_all.extend(idx[kept].tolist())
    keep_all = np.array(sorted(keep_all), dtype=np.int64)
    return Detections(dets.boxes[keep_all], dets.scores[keep_all], dets.classes[keep_all])


@register_pipeline("sliding_window")
class SlidingWindowPipeline(BasePipeline):
    name = "sliding_window"

    def __init__(self, patch_size: int = 640, overlap: int = 100,
                 batch_size: int = 16, score_thr: float = 0.25,
                 nms_iou: float = 0.45, **_ignored):
        self.patch_size = patch_size
        self.overlap = overlap
        self.batch_size = batch_size
        self.score_thr = score_thr
        self.nms_iou = nms_iou

    def infer_image(self, detector: BaseDetector, img_bgr: np.ndarray
                    ) -> Tuple[Detections, FrameTiming]:
        t0 = time.perf_counter()
        crops, offsets = tile_image(img_bgr, self.patch_size, self.overlap)
        t1 = time.perf_counter()

        merged_parts: List[Detections] = []
        for i in range(0, len(crops), self.batch_size):
            batch = crops[i:i + self.batch_size]
            batch_off = offsets[i:i + self.batch_size]
            dets_list = detector.predict_batch(batch, self.score_thr, self.nms_iou)
            for d, (ox, oy) in zip(dets_list, batch_off):
                if len(d) > 0:
                    merged_parts.append(d.offset(ox, oy))
        t2 = time.perf_counter()

        full = Detections.concat(merged_parts)
        full = per_class_nms(full, self.nms_iou)
        t3 = time.perf_counter()

        return full, FrameTiming(tile_s=t1 - t0, infer_s=t2 - t1, nms_s=t3 - t2)
