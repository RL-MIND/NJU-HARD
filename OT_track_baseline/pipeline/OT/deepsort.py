from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
import argparse


ALLOWED_CLASS_IDS = {0, 2, 5, 7}


@dataclass
class Detection:
    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def load_detection_txt_grouped_by_class(
    det_txt_path: str | Path,
    conf_thresh: float = 0.3,
    allowed_class_ids: set[int] | None = None,
) -> Dict[int, List[Tuple[List[float], float, str]]]:
    """
    读取单帧检测结果 txt 并按类别分组 转换为 deep-sort-realtime 所需格式：
    {
        class_id: [([left, top, w, h], confidence, detection_class), ...],
        ...
    }

    输入 txt 每行格式：
    class_id confidence x1 y1 x2 y2
    """
    det_txt_path = Path(det_txt_path)
    grouped_dets: Dict[int, List[Tuple[List[float], float, str]]] = {}

    if not det_txt_path.exists():
        # 空帧允许返回空字典
        return grouped_dets

    with open(det_txt_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 6:
                print(f"[WARN] {det_txt_path} 第 {line_no} 行字段不足，已跳过: {line}")
                continue

            try:
                class_id = int(float(parts[0]))
                confidence = float(parts[1])
                x1 = float(parts[2])
                y1 = float(parts[3])
                x2 = float(parts[4])
                y2 = float(parts[5])
            except ValueError:
                print(f"[WARN] {det_txt_path} 第 {line_no} 行无法解析，已跳过: {line}")
                continue

            if allowed_class_ids is not None and class_id not in allowed_class_ids:
                continue

            if confidence < conf_thresh:
                continue

            w = x2 - x1
            h = y2 - y1

            if w <= 0 or h <= 0:
                continue

            grouped_dets.setdefault(class_id, []).append((
                [x1, y1, w, h],
                confidence,
                str(class_id),
            ))

    return grouped_dets


def _clip_grouped_dets_to_frame(
    grouped_dets: Dict[int, List[Tuple[List[float], float, str]]],
    img_w: int,
    img_h: int,
    min_size: int = 2,
) -> Dict[int, List[Tuple[List[float], float, str]]]:
    """
    grouped_dets 元素结构: ([left, top, w, h], conf, class_str)
    把每个 bbox 裁剪到 [0, img_w) × [0, img_h) 内；
    裁剪后宽或高 < min_size 的 bbox 整条丢掉（防御 deep_sort_realtime embedder crop）。
    """
    out: Dict[int, List[Tuple[List[float], float, str]]] = {}
    for class_id, items in grouped_dets.items():
        kept = []
        for ltwh, conf, cls_str in items:
            l, t, w, h = ltwh
            x1 = max(0.0, float(l))
            y1 = max(0.0, float(t))
            x2 = min(float(img_w), float(l) + float(w))
            y2 = min(float(img_h), float(t) + float(h))
            cw = x2 - x1
            ch = y2 - y1
            if cw < min_size or ch < min_size:
                continue
            kept.append(([x1, y1, cw, ch], conf, cls_str))
        if kept:
            out[class_id] = kept
    return out


class DeepSortTrackerAdapter:
    """
    将 detect_result 中的单帧检测结果按类别分别送入 deep-sort-realtime，
    并分别导出 MOT 评估兼容格式：
    frame,id,x,y,w,h,score,-1,-1,-1
    """

    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 1,
        nms_max_overlap: float = 1.0,
        max_cosine_distance: float = 0.2,
        nn_budget: Optional[int] = None,
        embedder: str = "mobilenet",
        half: bool = True,
        bgr: bool = True,
        embedder_gpu: bool = True,
        conf_thresh: float = 0.3,
        allowed_class_ids: Optional[set[int]] = None,
    ) -> None:
        self.conf_thresh = conf_thresh
        self.allowed_class_ids = allowed_class_ids if allowed_class_ids is not None else set()

        # 每个类别一个独立 tracker，避免轨迹状态串类
        self.trackers: Dict[int, DeepSort] = {}
        for class_id in sorted(self.allowed_class_ids):
            self.trackers[class_id] = DeepSort(
                max_age=max_age,
                n_init=n_init,
                nms_max_overlap=nms_max_overlap,
                max_cosine_distance=max_cosine_distance,
                nn_budget=nn_budget,
                embedder=embedder,
                half=half,
                bgr=bgr,
                embedder_gpu=embedder_gpu,
            )

        # 每个类别各自保存 MOT 结果行
        self.results_mot: Dict[int, List[str]] = {class_id: [] for class_id in self.allowed_class_ids}

        # 记录哪些类别在整个序列里真的出现过检测
        self.seen_classes: set[int] = set()

    def process_one_frame(
        self,
        frame_idx: int,
        frame,
        det_txt_path: str | Path,
    ) -> None:
        if frame is None:
            print(f"[WARN] frame is None at idx={frame_idx}")
            return

        grouped_dets = load_detection_txt_grouped_by_class(
            det_txt_path=det_txt_path,
            conf_thresh=self.conf_thresh,
            allowed_class_ids=self.allowed_class_ids,
        )

        # 把 bbox 裁剪到 frame 边界内，并过滤掉过小或越界的 bbox
        # 必要：deep_sort_realtime 内部要 cv2.resize 裁剪 patch 喂 ReID embedder，
        # bbox 完全越界 → 裁出来是空数组 → cv2.resize 报 `!ssize.empty()`
        img_h, img_w = frame.shape[:2]
        MIN_PATCH = 2  # 至少 2x2，避免 embedder crop 退化
        grouped_dets = _clip_grouped_dets_to_frame(
            grouped_dets, img_w=img_w, img_h=img_h, min_size=MIN_PATCH
        )

        # 对允许的每个类别分别处理
        for class_id in sorted(self.allowed_class_ids):
            raw_dets = grouped_dets.get(class_id, [])

            if raw_dets:
                self.seen_classes.add(class_id)

            tracker = self.trackers[class_id]

            # 即使当前类这一帧为空，也继续 update_tracks([])，这样轨迹年龄会正常推进
            tracks = tracker.update_tracks(raw_dets, frame=frame)

            for track in tracks:
                # 已确认轨迹正常保留；
                # 对于刚出生的新轨迹，只要是当前帧刚更新到的，也允许输出
                if (not track.is_confirmed()) and track.time_since_update > 0:
                    continue

                x1, y1, x2, y2 = track.to_ltrb()
                w = x2 - x1
                h = y2 - y1

                if w <= 0 or h <= 0:
                    continue

                track_id = track.track_id
                score = 1.0

                self.results_mot[class_id].append(
                    f"{frame_idx},{track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{score:.4f},-1,-1,-1"
                )

    def save_results(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for class_id in sorted(self.seen_classes):
            class_dir = output_dir / str(class_id)
            class_dir.mkdir(parents=True, exist_ok=True)

            out_file = class_dir / "result.txt"
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("\n".join(self.results_mot[class_id]))

            print(f"[INFO] 类别 {class_id} 的跟踪结果已保存到: {out_file}")

import time
def main():
    parser = argparse.ArgumentParser(description="在一堆连续帧上运行 deepsort,并按类别分别输出结果")
    parser.add_argument("--frames_dir", type=str, required=True, help="帧图片目录")
    parser.add_argument("--detect_result_dir", type=str, required=True, help="检测结果 txt 目录")
    parser.add_argument("--output_dir", type=str, required=True, help="输出根目录，内部会按类别创建子文件夹")
    parser.add_argument("--conf_thresh", type=float, default=0.6, help="检测置信度阈值，小于该值的检测会被过滤")
    parser.add_argument(
        "--cmc_method",
        type=str,
        default="sof",
        help=(
            "CMC 方法（占位，仅为统一脚本接口）。可选: sof / none。"
            "注意: deep_sort_realtime 库不支持 CMC，此参数对结果无影响。"
        ),
    )
    parser.add_argument(
        "--timing_csv",
        type=str,
        default=None,
        help="Optional. 写 per-frame track 算法耗时 CSV (不含 cv2.imread)",
    )
    args = parser.parse_args()

    norm_cmc = (args.cmc_method or "").lower()
    if norm_cmc not in {"none", "off", "no", "false", "0", ""}:
        print(
            f"[INFO] 已接收 --cmc_method={args.cmc_method}，但 deep_sort_realtime 不支持 CMC，"
            "此参数将被忽略；结果与不开 CMC 相同。"
        )

    frames_dir = Path(args.frames_dir)
    detect_result_dir = Path(args.detect_result_dir)
    output_dir = Path(args.output_dir)

    if not frames_dir.is_dir():
        raise FileNotFoundError(f"帧图片目录不存在: {frames_dir}")

    if not detect_result_dir.is_dir():
        raise FileNotFoundError(f"检测结果目录不存在: {detect_result_dir}")

    frame_paths = sorted([
        p for p in frames_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ])

    if len(frame_paths) == 0:
        raise RuntimeError(f"在目录 {frames_dir} 下没有找到图片")

    tracker = DeepSortTrackerAdapter(
        conf_thresh=args.conf_thresh,
        allowed_class_ids=ALLOWED_CLASS_IDS,
    )

    total_tracking_time = 0.0
    processed_frames = 0
    timing_rows = []

    for frame_idx, frame_path in enumerate(frame_paths, start=1):
        det_txt_path = detect_result_dir / f"{frame_path.stem}.txt"
        print(f"[{frame_idx}/{len(frame_paths)}] tracking: {frame_path.name}")

        # cv2.imread 在 start_t 之前 → I/O 不计入 track_latency
        frame = cv2.imread(str(frame_path))
        if frame is None:
            print(f"[WARN] 读取图片失败: {frame_path}")
            continue

        start_t = time.perf_counter()
        tracker.process_one_frame(
            frame_idx=frame_idx,
            frame=frame,
            det_txt_path=det_txt_path,
        )
        frame_time = time.perf_counter() - start_t
        total_tracking_time += frame_time
        processed_frames += 1
        timing_rows.append((frame_idx, frame_path.stem, frame_time))

        inst_fps = 1.0 / frame_time if frame_time > 0 else 0.0
        print(f"    frame_time = {frame_time:.4f} s, FPS = {inst_fps:.2f}")

    tracker.save_results(output_dir)

    if args.timing_csv:
        import csv as _csv
        timing_csv = Path(args.timing_csv)
        timing_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(timing_csv, "w", newline="", encoding="utf-8") as f:
            w = _csv.writer(f)
            w.writerow(["frame_idx", "frame_stem", "track_latency_s"])
            for row in timing_rows:
                w.writerow([row[0], row[1], f"{row[2]:.6f}"])
        print(f"Per-frame timing CSV: {timing_csv}")


    if processed_frames > 0:
        avg_time = total_tracking_time / processed_frames
        avg_fps = 1.0 / avg_time if avg_time > 0 else 0.0

        print("\n========== Tracking Speed Summary ==========")
        print(f"Processed frames: {processed_frames}")
        print(f"Total tracking time: {total_tracking_time:.4f} s")
        print(f"Average time per frame: {avg_time:.4f} s")
        print(f"Average FPS: {avg_fps:.2f}")


if __name__ == "__main__":
    main()