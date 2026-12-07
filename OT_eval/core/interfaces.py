"""
core/interfaces.py
==================
三个即插即用抽象接口 —— 对应用户架构的三部分：

  1. BasePipeline —— 全图推理策略（切块 / 批调度 / 跨块合并 / 计时）
  2. BaseDetector —— 检测器后端（给一批 crop，返回统一 Detections）
  3. BaseTracker  —— 跟踪器（逐帧 det+frame → 每类 MOT 轨迹）

评测（streaming-HOTA）作为第 4 层放在 evaluation/，不在这里抽象成 ABC，
因为它已经有干净可复用的实现（复用 OT_track_baseline 的 streaming_eval.py）。

任何新后端只需继承对应 ABC 并用 registry 注册，即可在 YAML 里按名字组合。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from .types import Detections, FrameTiming


# =========================================================================
# 1. 检测器
# =========================================================================
class BaseDetector(ABC):
    """
    检测器后端。职责边界：**只做单张 crop / 一批 crop 的推理**，
    不负责切图、不负责跨块合并（那是 Pipeline 的事）。

    输出的 Detections：
      - 坐标是 **crop 内** 的绝对像素 xyxy（Pipeline 负责加偏移回原图）
      - class_id 已完成 backend→HRAD 稀疏编号映射（0/1/2/5/7）
    """

    #: "yolo" | "mmdet" | ...  供 Pipeline 判断兼容性（如 SAHI 只配 mmdet）
    kind: str = "base"

    @abstractmethod
    def load(self, device: str = "cuda:0") -> "BaseDetector":
        """加载权重到设备。返回 self，便于链式调用。整个评测只 load 一次。"""
        raise NotImplementedError

    @abstractmethod
    def predict_batch(
        self,
        crops: List[np.ndarray],
        score_thr: float,
        nms_iou: float,
    ) -> List[Detections]:
        """
        对一批 BGR crop 推理，返回与 crops 等长的 Detections 列表。
        score_thr/nms_iou 是 **单 crop 内** 的过滤/NMS 阈值。
        """
        raise NotImplementedError

    # --- 可选：SAHI 风格 pipeline 需要的原生分块合并钩子 ---------------------
    def supports_native_merge(self) -> bool:
        """True 表示该检测器提供 predict_slices/merge_slices（供 SahiMergePipeline）。"""
        return False


# =========================================================================
# 2. 全图推理 pipeline
# =========================================================================
class BasePipeline(ABC):
    """
    全图推理策略。把一张大图 + 一个检测器 → 一帧的最终 Detections + 计时。
    切块尺寸、重叠、batch、阈值等都由构造参数（来自 YAML）决定。
    """

    name: str = "base"

    @abstractmethod
    def infer_image(
        self,
        detector: BaseDetector,
        img_bgr: np.ndarray,
    ) -> Tuple[Detections, FrameTiming]:
        raise NotImplementedError

    def infer_path(
        self,
        detector: BaseDetector,
        img_path,
    ) -> Tuple[Detections, FrameTiming]:
        """
        从**文件路径**推理。默认实现 = cv2 解码后调 infer_image（向后兼容）。
        想做流式读取（边读边处理）的 pipeline 覆盖本方法即可，
        这样图像 I/O 就落进 pipeline 内部、可与推理重叠。
        """
        import time

        import cv2
        t0 = time.perf_counter()
        img = cv2.imread(str(img_path))
        load_s = time.perf_counter() - t0
        if img is None:
            raise FileNotFoundError(f"读图失败: {img_path}")
        dets, tm = self.infer_image(detector, img)
        tm.load_s = load_s   # 解码耗时，仅记录、不计入 detect_latency_s（口径同 detect_script.py）
        return dets, tm


# =========================================================================
# 3. 跟踪器
# =========================================================================
class BaseTracker(ABC):
    """
    跟踪器。逐帧接收 (frame_idx, frame, 单帧检测 txt 路径)，内部按类别维护独立轨迹，
    最后 save 出每类一个 result.txt（MOT 格式）。

    与现有 OT/*.py 的 Adapter 契约一致，boxmot_adapters.py 直接包装它们。
    """

    name: str = "base"

    @abstractmethod
    def process_frame(
        self,
        frame_idx: int,
        frame: np.ndarray,
        det_txt_path: str | Path,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def save(self, output_dir: str | Path) -> None:
        """按类别写出 <output_dir>/<class_id>/result.txt。"""
        raise NotImplementedError
