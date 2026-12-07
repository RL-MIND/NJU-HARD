"""
trackers/boxmot_adapters.py
===========================
把 OT_track_baseline/pipeline/OT/*.py 里现成的 Adapter 类包装成统一 BaseTracker。

不复制任何 boxmot 版本兼容 / CMC 安装逻辑 —— 直接 import 现有 Adapter，
只做一层薄封装（构造参数分发 + process_frame/save 名字对齐）。
现有 OT/*.py 完全不改动。

已注册：bytetrack / deepsort / strong_sort / deep_oc_sort
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Set

import numpy as np

from ..core.interfaces import BaseTracker
from ..core.registry import register_tracker
from ..core.types import TRACK_CLASS_IDS

# 现有 tracker 实现目录：OT_track_baseline/pipeline/OT/
_OT_DIR = (Path(__file__).resolve().parents[2]
           / "OT_track_baseline" / "pipeline" / "OT")


def _ensure_ot_on_path() -> None:
    d = str(_OT_DIR)
    if _OT_DIR.is_dir() and d not in sys.path:
        sys.path.insert(0, d)


@register_tracker("boxmot")
class BoxmotTracker(BaseTracker):
    """
    name ∈ {bytetrack, deepsort, strong_sort, deep_oc_sort}
    统一构造入口，内部按 name 实例化对应的现有 Adapter。
    """

    def __init__(
        self,
        name: str,
        conf_thresh: float = 0.3,
        cmc_method: str = "sof",
        reid_weights: str = "osnet_x0_25_msmt17.pt",
        device: str = "cuda:0",
        allowed_class_ids: Optional[Set[int]] = None,
        **_ignored,
    ):
        _ensure_ot_on_path()
        self.name = name
        allowed = set(allowed_class_ids) if allowed_class_ids else set(TRACK_CLASS_IDS)

        if name == "bytetrack":
            from bytetrack import ByteTrackTrackerAdapter  # type: ignore
            self._impl = ByteTrackTrackerAdapter(
                conf_thresh=conf_thresh, allowed_class_ids=allowed,
            )
        elif name == "deepsort":
            from deepsort import DeepSortTrackerAdapter  # type: ignore
            self._impl = DeepSortTrackerAdapter(
                conf_thresh=conf_thresh, allowed_class_ids=allowed,
            )
        elif name == "strong_sort":
            from strong_sort import StrongSORTTrackerAdapter  # type: ignore
            self._impl = StrongSORTTrackerAdapter(
                reid_weights=reid_weights, device=device,
                conf_thresh=conf_thresh, allowed_class_ids=allowed,
                cmc_method=cmc_method,
            )
        elif name == "deep_oc_sort":
            from deep_oc_sort import DeepOCSORTTrackerAdapter  # type: ignore
            self._impl = DeepOCSORTTrackerAdapter(
                reid_weights=reid_weights, device=device,
                conf_thresh=conf_thresh, allowed_class_ids=allowed,
                cmc_method=cmc_method,
            )
        else:
            raise KeyError(
                f"未知 tracker: {name}。支持 bytetrack/deepsort/strong_sort/deep_oc_sort"
            )

    def process_frame(self, frame_idx, frame: np.ndarray, det_txt_path) -> None:
        self._impl.process_one_frame(
            frame_idx=frame_idx, frame=frame, det_txt_path=det_txt_path,
        )

    def save(self, output_dir) -> None:
        self._impl.save_results(output_dir)
