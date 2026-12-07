"""
core/types.py
=============
框架内跨层传递的统一数据结构。

设计原则：
  - 检测器（Detector）→ 全图推理 pipeline（Pipeline）之间只传 `Detections`，
    坐标一律是原图/crop 内的绝对像素 xyxy，class_id 一律是 HRAD 稀疏编号（0/1/2/5/7）。
  - 计时口径与现有 detect_script.py 完全一致：tile_s + infer_s + nms_s = detect_latency_s
    （cv2.imread 的 load_s 单独统计，不计入延迟）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


# HRAD 稀疏类别编号（与数据集标注一致）
HRAD_CLASS_IDS: List[int] = [0, 1, 2, 5, 7]
# 跟踪/评测实际使用的 4 类（bicycle=1 不参与 OT 评测，与现有 pipeline 一致）
TRACK_CLASS_IDS: List[int] = [0, 2, 5, 7]

# 全图分辨率（所有数据集一致）
IMG_W = 12768
IMG_H = 9564


@dataclass
class Detections:
    """
    一批检测框。三个数组等长（K 个框）。

    boxes  : (K, 4) float32  绝对像素 xyxy
    scores : (K,)   float32
    classes: (K,)   int32    HRAD 稀疏 class_id（已由检测器完成 backend→HRAD 映射）
    """
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    classes: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int32))

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    @staticmethod
    def empty() -> "Detections":
        return Detections()

    def offset(self, ox: float, oy: float) -> "Detections":
        """把 crop 内坐标平移回原图（返回新对象，不改自身）。"""
        if len(self) == 0:
            return Detections.empty()
        b = self.boxes.copy()
        b[:, 0::2] += ox
        b[:, 1::2] += oy
        return Detections(b, self.scores.copy(), self.classes.copy())

    @staticmethod
    def concat(items: List["Detections"]) -> "Detections":
        items = [d for d in items if len(d) > 0]
        if not items:
            return Detections.empty()
        return Detections(
            np.concatenate([d.boxes for d in items], axis=0).astype(np.float32),
            np.concatenate([d.scores for d in items], axis=0).astype(np.float32),
            np.concatenate([d.classes for d in items], axis=0).astype(np.int32),
        )


@dataclass
class FrameTiming:
    """单帧的算法耗时（秒）。与现有 CSV 列口径一致。"""
    tile_s: float = 0.0
    infer_s: float = 0.0
    nms_s: float = 0.0
    load_s: float = 0.0   # 解码耗时（cv2/vips）。仅记录，**不**计入 detect_latency_s。
                          # 流式 pipeline 里它与 tile+infer+nms 在墙钟上重叠，故不宜做延迟对比。

    @property
    def detect_latency_s(self) -> float:
        return self.tile_s + self.infer_s + self.nms_s
