"""
pipelines/_template.py
======================
写一个新的「整图推理 pipeline」的模板。复制本文件 → 改类名/注册名 →
在 pipelines/__init__.py 里 `from . import your_file` → YAML 里 `pipeline: your_name`。

一个 pipeline 的唯一职责：把「一张大图 + 一个检测器」变成「整图的最终 Detections + 计时」。
它决定 **怎么切块、怎么把检测器跑在切块上、怎么把各块结果合并回整图**。

契约（backend 无关的关键）：
  - 只调用 detector.predict_batch(crops, score_thr, nms_iou) 这个统一原语，
    你的 pipeline 就能对 yolo / mmdet / 任何未来后端通用。
  - 输入 crops 是 BGR np.ndarray 列表；返回的每个 Detections 是 **crop 内** 坐标，
    class_id 已是 HRAD 稀疏编号（检测器负责映射）。pipeline 只管加偏移 + 合并。
  - 返回 FrameTiming(tile_s, infer_s, nms_s)，三者之和即 detect_latency_s，
    口径必须与现有一致（cv2.imread 不在此计）。

想改的通常就三处（下面用 # ★ 标出）：切块策略、批推理调度、合并策略。
"""

from __future__ import annotations

import time
from typing import List, Tuple

import numpy as np

from ..core.interfaces import BaseDetector, BasePipeline
from ..core.registry import register_pipeline
from ..core.types import Detections, FrameTiming

# 可直接复用现成的切块 / 合并工具，也可以完全自己写
from .sliding_window import per_class_nms, tile_image


@register_pipeline("template")  # ★ 改成你的 pipeline 名字，YAML 里就用这个名字引用
class TemplatePipeline(BasePipeline):
    name = "template"

    def __init__(self, patch_size: int = 640, overlap: int = 100,
                 batch_size: int = 16, score_thr: float = 0.25,
                 nms_iou: float = 0.45, **_ignored):
        # 构造参数来自 YAML 的 run:（patch_size/overlap/batch_size/score_thr/nms_iou 会自动透传）。
        # 想加自己的超参（比如多尺度的 scales 列表），在这里接一个 kwarg，YAML run: 下加同名键即可。
        self.patch_size = patch_size
        self.overlap = overlap
        self.batch_size = batch_size
        self.score_thr = score_thr
        self.nms_iou = nms_iou

    def infer_image(self, detector: BaseDetector, img_bgr: np.ndarray
                    ) -> Tuple[Detections, FrameTiming]:
        # ---- 1. 切块 --------------------------------------------------- ★
        t0 = time.perf_counter()
        crops, offsets = tile_image(img_bgr, self.patch_size, self.overlap)
        # 想换切块策略？（多尺度、按内容自适应密度、金字塔…）改这一步，
        # 只要产出 crops(List[np.ndarray]) 和对应 offsets(List[(ox,oy)]) 即可。
        t1 = time.perf_counter()

        # ---- 2. 批推理（调统一原语，backend 无关）---------------------- ★
        parts: List[Detections] = []
        for i in range(0, len(crops), self.batch_size):
            batch = crops[i:i + self.batch_size]
            batch_off = offsets[i:i + self.batch_size]
            dets_list = detector.predict_batch(batch, self.score_thr, self.nms_iou)
            for d, (ox, oy) in zip(dets_list, batch_off):
                if len(d) > 0:
                    parts.append(d.offset(ox, oy))  # crop 内坐标 → 整图坐标
        t2 = time.perf_counter()

        # ---- 3. 合并 --------------------------------------------------- ★
        full = Detections.concat(parts)
        full = per_class_nms(full, self.nms_iou)
        # 想换合并策略？把上面这行换成你的实现：
        #   - Soft-NMS / Weighted Box Fusion (WBF) / 置信度加权平均
        #   - 只需输入/输出都是 Detections 即可，其余框架不用动。
        t3 = time.perf_counter()

        return full, FrameTiming(tile_s=t1 - t0, infer_s=t2 - t1, nms_s=t3 - t2)
