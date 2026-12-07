"""
pipelines/vips_streaming.py
===========================
高效全图推理 pipeline：pyvips 按**水平条带顺序解码** + **后台预取线程**，
让磁盘 I/O / JPEG 解码 与 GPU 推理 **重叠**，加速端到端 wall-clock。

对比 sliding_window（cv2 一次性解码整张 366MB 大图 → numpy 切块 → 串行推理）：
  - 内存：只驻留一条 `patch` 高的条带（≈ 12768×640×3 ≈ 24MB），不是整图。
  - 解码：libvips + libjpeg-turbo 顺序解码，比 cv2.imread 快，且无 python 层大块 copy。
  - 并行：生产者线程（pyvips 解码+切 tile，C 层释放 GIL）与消费者（GPU 推理，
          torch 释放 GIL）真正重叠 → 隐藏 I/O 延迟。

**backend 无关**：只调 detector.predict_batch，yolo/mmdet/未来后端都能直接用。

**与 sliding_window 结果逐框一致**：复用 grid_starts 生成同一套 tile 网格 +
同一套 per_class_nms，只是解码/喂入顺序不同 → 检测框、评测分数不受影响，
detect_result 缓存可与 sliding_window 混用。

解码策略（关键，避免 JPEG 陷阱）：
  JPEG 是连续熵编码流、**不能随机访问**——想读第 y 行必须从头顺序解码到那里。
  所以按 tile 行去 crop 会踩两个坑：(a) sequential access 下相邻 tile 行重叠
  overlap，第二行会**回读**已消费的行 → libvips 报错；(b) random access 下每个
  band 都从头解码 → O(N²)，比 cv2 整图读还慢。
  本实现用 **单遍顺序解码 + Python 侧滑动行缓冲**：只从上到下解码一次，缓冲保留
  上一 tile 行尾部的 overlap 行，绝不回读 → sequential 成立、每行只解码一次。

计时语义（拆分后可与 sliding_window 对齐）：
  - load_s = 纯解码（write_to_memory）累计，**不**计入 detect_latency_s；它与推理
    在墙钟上重叠、被隐藏，正是端到端加速的来源。
  - tile_s / infer_s / nms_s = 纯切块 / 纯 GPU / 纯 NMS 累计（各段纯耗时，不含等待）。
    三者之和 = detect_latency_s，与 sliding_window **同口径**，可直接喂 streaming-HOTA。
  真实 wall-clock ≤ load_s + detect_latency_s（因 load 与算法并行）。

解码失败（pyvips 缺失除外）自动回退 cv2 + sliding_window，保证结果完整正确、绝不丢帧。

依赖：pip install pyvips（需系统装 libvips）。未装时给出清晰报错。
"""

from __future__ import annotations

import threading
import time
from queue import Queue
from typing import List, Tuple

import numpy as np

from ..core.interfaces import BaseDetector, BasePipeline
from ..core.registry import register_pipeline
from ..core.types import Detections, FrameTiming
from .sliding_window import grid_starts, per_class_nms

_SENTINEL = object()


def _strip_to_bgr(mem: bytes, h: int, w: int, bands: int) -> np.ndarray:
    """pyvips write_to_memory 的字节 → BGR uint8 (H,W,3)。libvips 出来是 RGB，需转 BGR。"""
    arr = np.frombuffer(mem, dtype=np.uint8).reshape(h, w, bands)
    if bands >= 3:
        rgb = arr[:, :, :3]
    else:  # 灰度 → 复制成 3 通道
        rgb = np.repeat(arr[:, :, :1], 3, axis=2)
    return np.ascontiguousarray(rgb[:, :, ::-1])  # RGB → BGR，与 cv2 口径一致


@register_pipeline("vips_streaming")
class VipsStreamingPipeline(BasePipeline):
    name = "vips_streaming"

    def __init__(self, patch_size: int = 640, overlap: int = 100,
                 batch_size: int = 16, score_thr: float = 0.25,
                 nms_iou: float = 0.45, prefetch: int = 2,
                 access: str = "sequential", **_ignored):
        self.patch_size = patch_size
        self.overlap = overlap
        self.batch_size = batch_size
        self.score_thr = score_thr
        self.nms_iou = nms_iou
        self.prefetch = prefetch          # queue 里最多缓存多少个 tile-batch（背压）
        self.access = access              # sequential（省内存）| random（无顺序约束）

    # 数组入口（非流式场景）：退化成普通滑窗，保证 abstract 契约齐全。
    def infer_image(self, detector: BaseDetector, img_bgr: np.ndarray
                    ) -> Tuple[Detections, FrameTiming]:
        from .sliding_window import SlidingWindowPipeline
        return SlidingWindowPipeline(
            patch_size=self.patch_size, overlap=self.overlap,
            batch_size=self.batch_size, score_thr=self.score_thr,
            nms_iou=self.nms_iou,
        ).infer_image(detector, img_bgr)

    # 流式入口：pyvips 条带解码 + 后台预取，与推理重叠。
    def infer_path(self, detector: BaseDetector, img_path
                   ) -> Tuple[Detections, FrameTiming]:
        try:
            import pyvips
        except ImportError as e:
            raise ImportError(
                "vips_streaming 需要 pyvips（且系统装了 libvips）。"
                "conda: `conda install -c conda-forge pyvips libvips`，"
                "或 pip: `pip install pyvips`。"
            ) from e

        image = self._open(pyvips, img_path)
        W, H = image.width, image.height
        ps = self.patch_size
        xs = grid_starts(W, ps, self.overlap)
        ys = grid_starts(H, ps, self.overlap)

        q: "Queue" = Queue(maxsize=max(1, self.prefetch))
        decode_acc = {"t": 0.0}   # 纯解码墙钟（后台，与 GPU 重叠）→ load_s
        cut_acc = {"t": 0.0}      # 纯切块墙钟 → tile_s
        err: dict = {"e": None}

        def producer():
            """
            单遍顺序解码 + 滑动行缓冲：从上到下每行只解码一次，缓冲保留上一 tile 行
            尾部的 overlap 行，绝不回读 → sequential access 成立。切出的 tile 网格
            与 grid_starts 完全一致（与 sliding_window 逐框相同）。
            """
            try:
                buf = None          # (rows, W, 3) BGR，对应全局行 [buf_top, buf_top+len)
                buf_top = 0
                next_read = 0       # 下一条待顺序解码的全局行
                batch_tiles: List[Tuple[np.ndarray, int, int]] = []
                for y in ys:
                    need = min(y + ps, H)
                    have = buf_top + (0 if buf is None else buf.shape[0])
                    if need > have:                      # 顺序补解码到 need（只读新行）
                        ch = need - have
                        td = time.perf_counter()
                        seg_mem = image.crop(0, next_read, W, ch).write_to_memory()
                        decode_acc["t"] += time.perf_counter() - td
                        tc = time.perf_counter()
                        seg = _strip_to_bgr(seg_mem, ch, W, image.bands)
                        buf = seg if buf is None else np.concatenate([buf, seg], axis=0)
                        cut_acc["t"] += time.perf_counter() - tc
                        next_read += ch
                    tc = time.perf_counter()
                    if buf_top < y:                      # 丢弃 <y 的行，保留 overlap
                        buf = buf[y - buf_top:]
                        buf_top = y
                    for x in xs:                         # 切该 tile 行的所有 tile
                        tile = np.ascontiguousarray(buf[:ps, x:x + ps, :])
                        batch_tiles.append((tile, x, y))
                        if len(batch_tiles) >= self.batch_size:
                            cut_acc["t"] += time.perf_counter() - tc
                            q.put(batch_tiles); batch_tiles = []
                            tc = time.perf_counter()
                    cut_acc["t"] += time.perf_counter() - tc
                if batch_tiles:
                    q.put(batch_tiles)
            except BaseException as e:                   # 传播给主线程，绝不静默丢帧
                err["e"] = e
            finally:
                q.put(_SENTINEL)

        th = threading.Thread(target=producer, daemon=True)
        th.start()

        # 消费者（主线程 / GPU）：从队列取 tile-batch 推理，收集偏移后的检测。
        parts: List[Detections] = []
        infer_s = 0.0
        while True:
            item = q.get()
            if item is _SENTINEL:
                break
            crops = [t for (t, _, _) in item]
            ti = time.perf_counter()
            dets_list = detector.predict_batch(crops, self.score_thr, self.nms_iou)
            infer_s += time.perf_counter() - ti
            for d, (_, ox, oy) in zip(dets_list, item):
                if len(d) > 0:
                    parts.append(d.offset(ox, oy))
        th.join()

        if err["e"] is not None:
            # 流式解码失败 → 回退 cv2 + sliding_window（super().infer_path），保证结果完整
            print(f"        [vips] 流式解码失败({err['e']!r})，回退 cv2/sliding_window")
            return super().infer_path(detector, img_path)

        tn = time.perf_counter()
        full = per_class_nms(Detections.concat(parts), self.nms_iou)
        nms_s = time.perf_counter() - tn
        return full, FrameTiming(
            tile_s=cut_acc["t"], infer_s=infer_s, nms_s=nms_s, load_s=decode_acc["t"],
        )

    def _open(self, pyvips, img_path):
        """按 access 打开；sequential 报顺序错误时自动回退 random。"""
        try:
            return pyvips.Image.new_from_file(str(img_path), access=self.access)
        except Exception:
            return pyvips.Image.new_from_file(str(img_path), access="random")
