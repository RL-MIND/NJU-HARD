"""
pipelines/sahi_merge.py
=======================
SAHI 切块 + mmdet merge_results_by_nms 的全图推理策略。

仅兼容实现了原生合并钩子的检测器（detector.supports_native_merge()==True，
即 MMDetDetector）。逻辑抽取自 detect_script_mmdet.py，与现有 mmdet 结果
**数值一致**，从而与 detect_result/ov*/ 下已有缓存互通。

对外的 overlap 是像素数，内部换算成 SAHI 需要的 ratio = overlap / patch_size。
"""

from __future__ import annotations

import time
from typing import Tuple

import numpy as np

from ..core.interfaces import BaseDetector, BasePipeline
from ..core.registry import register_pipeline
from ..core.types import Detections, FrameTiming


@register_pipeline("sahi_merge")
class SahiMergePipeline(BasePipeline):
    name = "sahi_merge"

    def __init__(self, patch_size: int = 640, overlap: int = 100,
                 batch_size: int = 16, score_thr: float = 0.25,
                 merge_iou: float = 0.45, merge_nms_type: str = "nms",
                 **_ignored):
        self.patch_size = patch_size
        self.overlap = overlap
        self.batch_size = batch_size
        self.score_thr = score_thr
        self.merge_iou = merge_iou
        self.merge_nms_type = merge_nms_type
        if not 0 <= overlap < patch_size:
            raise ValueError(f"overlap({overlap}) 必须 ∈ [0, patch_size={patch_size})")
        self.overlap_ratio = float(overlap) / float(patch_size)

    def infer_image(self, detector: BaseDetector, img_bgr: np.ndarray
                    ) -> Tuple[Detections, FrameTiming]:
        if not detector.supports_native_merge():
            raise TypeError(
                f"sahi_merge pipeline 仅兼容支持原生合并的检测器（如 mmdet），"
                f"当前 detector kind={detector.kind}"
            )
        from sahi.slicing import slice_image

        h, w = img_bgr.shape[:2]

        t0 = time.perf_counter()
        sliced = slice_image(
            img_bgr,
            slice_height=self.patch_size, slice_width=self.patch_size,
            auto_slice_resolution=False,
            overlap_height_ratio=self.overlap_ratio,
            overlap_width_ratio=self.overlap_ratio,
        )
        t1 = time.perf_counter()

        slice_results = detector.predict_slices(
            list(sliced.images), self.patch_size, self.batch_size,
        )
        t2 = time.perf_counter()

        if not slice_results:
            return Detections.empty(), FrameTiming(t1 - t0, t2 - t1, 0.0)

        dets = detector.merge_slices(
            slice_results, sliced.starting_pixels,
            src_shape_hw=(h, w),
            merge_iou=self.merge_iou,
            merge_nms_type=self.merge_nms_type,
            score_thr=self.score_thr,
        )
        t3 = time.perf_counter()
        return dets, FrameTiming(tile_s=t1 - t0, infer_s=t2 - t1, nms_s=t3 - t2)
