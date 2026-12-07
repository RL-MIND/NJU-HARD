"""
detectors/ultralytics_det.py
============================
Ultralytics 后端检测器（YOLOv5/v8/RT-DETR）。

只负责 **一批 crop → Detections**；切块与跨块 NMS 由 SlidingWindowPipeline 负责。
逻辑抽取自 OT_track_baseline/pipeline/detect_script.py 的 infer_image 内层，
行为保持一致（含 rtdetr 必须用 RTDETR 类加载的特判）。

YOLO/RTDETR 权重在 HRAD 上训练，输出 cls 已经是 HRAD 稀疏 class_id，无需再映射。
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from ..core.interfaces import BaseDetector
from ..core.registry import register_detector
from ..core.types import Detections


@register_detector("yolo")
class UltralyticsDetector(BaseDetector):
    kind = "yolo"

    def __init__(self, ckpt: str, **_ignored):
        self.ckpt = Path(ckpt)
        self.model = None

    def load(self, device: str = "cuda:0") -> "UltralyticsDetector":
        if not self.ckpt.exists():
            raise FileNotFoundError(f"YOLO 权重不存在: {self.ckpt}")
        stem = self.ckpt.stem.lower()
        if "rtdetr" in stem:
            # 实测：用 YOLO 类加载 rtdetr 权重会得到 query-slot 索引与归一化坐标（垃圾），
            # 必须用 RTDETR 类。详见 detect_script.py 注释。
            from ultralytics import RTDETR
            print(f"[INFO] rtdetr 权重 → 使用 RTDETR 类加载: {self.ckpt.name}")
            self.model = RTDETR(str(self.ckpt))
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(self.ckpt))
        self.model.to(device)
        return self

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

        results = self.model.predict(
            crops, conf=score_thr, iou=nms_iou, verbose=False,
        )

        out: List[Detections] = []
        for r in results:
            if len(r.boxes) == 0:
                out.append(Detections.empty())
                continue
            boxes = r.boxes.xyxy.detach().cpu().float().numpy().astype(np.float32)
            scores = r.boxes.conf.detach().cpu().float().numpy().astype(np.float32)
            classes = r.boxes.cls.detach().cpu().int().numpy().astype(np.int32)
            out.append(Detections(boxes, scores, classes))
        return out
