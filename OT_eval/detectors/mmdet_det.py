"""
detectors/mmdet_det.py
======================
MMDetection 后端检测器（retinanet / faster_rcnn / cascade_rcnn / centernet / dino）。

逻辑抽取自 detect_script_mmdet.py，两条能力：

  1. predict_batch(crops)  —— 通用路径：每个 crop 推理 → 裁剪越界框 → 按分过滤
                              → LABEL_TO_CLSID 映射 → Detections（crop 内坐标）。
                              供 SlidingWindowPipeline 用（torchvision 跨块 NMS）。

  2. predict_slices / merge_slices —— 原生 SAHI 路径：保留 mmdet 的
                              merge_results_by_nms，与现有 mmdet 结果 **数值一致**，
                              供 SahiMergePipeline 用（默认，保证缓存互通）。

类别映射（mmdet 4 类 0-index → HRAD 稀疏 class_id）：
    0 pedestrian→0, 1 car→2, 2 bus→5, 3 truck→7
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

from ..core.interfaces import BaseDetector
from ..core.registry import register_detector
from ..core.types import Detections

LABEL_TO_CLSID = {0: 0, 1: 2, 2: 5, 3: 7}


def _clamp_and_filter(pred_instances, size_hw: Tuple[int, int]):
    """把越界框裁进 [0,W]/[0,H]，丢掉退化框（w/h<=1）。原地改，返回过滤后的实例。"""
    if not hasattr(pred_instances, "bboxes") or len(pred_instances) == 0:
        return pred_instances
    bboxes = pred_instances.bboxes
    if not hasattr(bboxes, "clamp_"):
        return pred_instances
    h, w = size_hw
    bboxes[:, 0::2].clamp_(min=0.0, max=float(w))
    bboxes[:, 1::2].clamp_(min=0.0, max=float(h))
    ww = bboxes[:, 2] - bboxes[:, 0]
    hh = bboxes[:, 3] - bboxes[:, 1]
    valid = (ww > 1.0) & (hh > 1.0)
    if not bool(valid.all()):
        pred_instances = pred_instances[valid]
    return pred_instances


@register_detector("mmdet")
class MMDetDetector(BaseDetector):
    kind = "mmdet"

    def __init__(self, ckpt: str, config: str, **_ignored):
        self.ckpt = Path(ckpt)
        self.config = Path(config)
        self.model = None

    def supports_native_merge(self) -> bool:
        return True

    def load(self, device: str = "cuda:0") -> "MMDetDetector":
        if not self.ckpt.exists():
            raise FileNotFoundError(f"mmdet 权重不存在: {self.ckpt}")
        if not self.config.exists():
            raise FileNotFoundError(f"mmdet config 不存在: {self.config}")
        # centernet 等 config 有 custom_imports，需要把 baseline/ 与 config 同级目录加进 sys.path
        cfg_dir = self.config.resolve().parent
        baseline_dir = cfg_dir.parent
        for d in (baseline_dir, cfg_dir):
            if d.is_dir() and str(d) not in sys.path:
                sys.path.insert(0, str(d))
        from mmdet.apis import init_detector
        self.model = init_detector(str(self.config), str(self.ckpt), device=device)
        self.model.eval()
        return self

    # --- 通用路径 --------------------------------------------------------
    def predict_batch(
        self,
        crops: List[np.ndarray],
        score_thr: float,
        nms_iou: float,
    ) -> List[Detections]:
        if self.model is None:
            raise RuntimeError("检测器未 load()")
        if not crops:
            return []
        from mmdet.apis import inference_detector

        results = inference_detector(self.model, crops)
        out: List[Detections] = []
        for crop, r in zip(crops, results):
            h, w = crop.shape[:2]
            pred = _clamp_and_filter(r.pred_instances, (h, w))
            if len(pred) == 0:
                out.append(Detections.empty())
                continue
            boxes = pred.bboxes.cpu().float().numpy()
            scores = pred.scores.cpu().float().numpy()
            labels = pred.labels.cpu().int().numpy()
            mask = scores >= score_thr
            out.append(_to_hrad_detections(boxes[mask], scores[mask], labels[mask]))
        return out

    # --- 原生 SAHI 路径（供 SahiMergePipeline）----------------------------
    def predict_slices(self, images: List[np.ndarray], patch_size: int, batch_size: int):
        """对 SAHI 切好的 slice 批量推理并 clamp，返回 mmdet 原始 result 列表。"""
        from mmdet.apis import inference_detector

        results = []
        start = 0
        while start < len(images):
            end = min(start + batch_size, len(images))
            results.extend(inference_detector(self.model, images[start:end]))
            start = end
        for i, r in enumerate(results):
            r.pred_instances = _clamp_and_filter(r.pred_instances, (patch_size, patch_size))
            results[i] = r
        return results

    def merge_slices(
        self,
        slice_results,
        starting_pixels,
        src_shape_hw: Tuple[int, int],
        merge_iou: float,
        merge_nms_type: str,
        score_thr: float,
    ) -> Detections:
        from mmdet.utils.large_image import merge_results_by_nms

        merged = merge_results_by_nms(
            slice_results, starting_pixels,
            src_image_shape=src_shape_hw,
            nms_cfg={"type": merge_nms_type, "iou_threshold": merge_iou},
        )
        pred = merged.pred_instances
        if len(pred) == 0:
            return Detections.empty()
        boxes = pred.bboxes.cpu().float().numpy()
        scores = pred.scores.cpu().float().numpy()
        labels = pred.labels.cpu().int().numpy()
        mask = scores >= score_thr
        return _to_hrad_detections(boxes[mask], scores[mask], labels[mask])


def _to_hrad_detections(boxes, scores, labels) -> Detections:
    """mmdet 0-index label → HRAD class_id，丢弃映射表外的类别。"""
    if len(boxes) == 0:
        return Detections.empty()
    keep, cls_out = [], []
    for i, lab in enumerate(labels.tolist()):
        cid = LABEL_TO_CLSID.get(int(lab))
        if cid is None:
            continue
        keep.append(i)
        cls_out.append(cid)
    if not keep:
        return Detections.empty()
    keep = np.asarray(keep, dtype=np.int64)
    return Detections(
        boxes[keep].astype(np.float32),
        scores[keep].astype(np.float32),
        np.asarray(cls_out, dtype=np.int32),
    )
