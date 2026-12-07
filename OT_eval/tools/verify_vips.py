"""
tools/verify_vips.py
====================
对拍 vips_streaming vs sliding_window：**同一检测器、同一批帧**，两条 pipeline 的
检测框应逐框一致（切块网格已证明逐像素相同，唯一可能的差异来自 pyvips 与 cv2 的
JPEG 解码器实现细节，通常 ≤1 灰阶，极少数阈值边缘框可能增删/微移）。

顺带打印两条 pipeline 的 per-frame wall-clock，量化 vips 的端到端加速。

用法（服务器 OT_Eval env）：
    CUDA_VISIBLE_DEVICES=2 python -m OT_eval.tools.verify_vips \
        --ckpt /path/to/project/toolkits/runs/baseline_v3/test_weights/yolov8m.pt \
        --frames /path/to/dataset/SceneC/images/3 --n 5

若未装 pyvips，vips_streaming 会回退 cv2，脚本会告警（那样对拍无意义）。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..core.types import Detections
from ..detectors.ultralytics_det import UltralyticsDetector
from ..pipelines.sliding_window import SlidingWindowPipeline
from ..pipelines.vips_streaming import VipsStreamingPipeline

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _sorted_matrix(d: Detections) -> np.ndarray:
    """(N,6) = [cls, x1, y1, x2, y2, score]，按 (cls, y1, x1) 排序以对齐顺序。"""
    if len(d) == 0:
        return np.zeros((0, 6), np.float64)
    m = np.column_stack([d.classes.astype(np.float64), d.boxes.astype(np.float64),
                         d.scores.astype(np.float64)])
    idx = np.lexsort((m[:, 1], m[:, 2], m[:, 0]))  # 主键 cls，其次 y1，再 x1
    return m[idx]


def main() -> None:
    ap = argparse.ArgumentParser(description="对拍 vips_streaming 与 sliding_window")
    ap.add_argument("--ckpt", required=True, help="YOLO/RT-DETR 权重 .pt")
    ap.add_argument("--frames", required=True, help="帧目录")
    ap.add_argument("--n", type=int, default=5, help="对拍前 n 帧")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--patch_size", type=int, default=640)
    ap.add_argument("--overlap", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--score_thr", type=float, default=0.25)
    ap.add_argument("--nms_iou", type=float, default=0.45)
    args = ap.parse_args()

    try:
        import pyvips  # noqa: F401
    except ImportError:
        print("[WARN] 未装 pyvips → vips_streaming 会回退 cv2，对拍无意义。"
              "先 `pip install pyvips`（系统需 libvips）。")

    frames = sorted(p for p in Path(args.frames).iterdir()
                    if p.suffix.lower() in IMG_EXTS)[:args.n]
    if not frames:
        raise SystemExit(f"无图片: {args.frames}")

    kw = dict(patch_size=args.patch_size, overlap=args.overlap, batch_size=args.batch_size,
              score_thr=args.score_thr, nms_iou=args.nms_iou)
    det = UltralyticsDetector(ckpt=args.ckpt).load(args.device)
    sw = SlidingWindowPipeline(**kw)
    vp = VipsStreamingPipeline(**kw)

    n_exact = 0
    n_count_diff = 0
    max_coord_diff = 0.0
    t_sw = t_vp = 0.0
    print(f"对拍 {len(frames)} 帧  ckpt={Path(args.ckpt).name}\n")
    for p in frames:
        t0 = time.perf_counter(); da, _ = sw.infer_path(det, p); t_sw += time.perf_counter() - t0
        t0 = time.perf_counter(); db, _ = vp.infer_path(det, p); t_vp += time.perf_counter() - t0
        ma, mb = _sorted_matrix(da), _sorted_matrix(db)
        if ma.shape == mb.shape:
            diff = float(np.abs(ma[:, 1:5] - mb[:, 1:5]).max()) if len(ma) else 0.0
            max_coord_diff = max(max_coord_diff, diff)
            exact = len(ma) == len(mb) and np.allclose(ma, mb, atol=1e-2)
            n_exact += int(exact)
            tag = "IDENTICAL" if exact else f"same-count coord_diff≤{diff:.2f}px"
        else:
            n_count_diff += 1
            tag = f"COUNT DIFF sw={len(da)} vips={len(db)}"
        print(f"  {p.name:<28} sw={len(da):<4} vips={len(db):<4} {tag}")

    n = len(frames)
    print(f"\n结果: {n_exact}/{n} 帧完全一致, {n_count_diff}/{n} 帧框数不同, "
          f"同框数帧最大坐标差 {max_coord_diff:.2f}px")
    print(f"wall-clock: sliding_window {t_sw/n*1000:.0f}ms/帧  "
          f"vips_streaming {t_vp/n*1000:.0f}ms/帧  "
          f"加速 {(t_sw/t_vp if t_vp else 0):.2f}x")


if __name__ == "__main__":
    main()
