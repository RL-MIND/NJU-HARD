from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import argparse
import cv2
import numpy as np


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
) -> Dict[int, List[Detection]]:
    """
    读取单帧检测结果 txt，并按类别分组。

    输入 txt 每行格式：
        class_id confidence x1 y1 x2 y2

    返回：
        {
            class_id: [Detection(...), Detection(...), ...],
            ...
        }
    """
    det_txt_path = Path(det_txt_path)
    grouped_dets: Dict[int, List[Detection]] = {}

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

            if x2 <= x1 or y2 <= y1:
                continue

            grouped_dets.setdefault(class_id, []).append(
                Detection(
                    class_id=class_id,
                    confidence=confidence,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )

    return grouped_dets


def build_boxmot_detection_array(dets: List[Detection]) -> np.ndarray:
    """
    转成 boxmot ByteTrack 所需 AABB 输入：
        (N, 6) = (x1, y1, x2, y2, conf, cls)
    """
    if not dets:
        return np.empty((0, 6), dtype=np.float32)

    arr = np.array(
        [
            [det.x1, det.y1, det.x2, det.y2, det.confidence, float(det.class_id)]
            for det in dets
        ],
        dtype=np.float32,
    )
    return arr


def resolve_bytetrack_class():
    """
    尽量兼容 boxmot 不同版本中 ByteTrack 的导入路径/命名差异。
    """
    import_errors = []

    candidates = [
        ("boxmot", "ByteTrack"),
        ("boxmot.trackers.bytetrack.bytetrack", "ByteTrack"),
        ("boxmot.trackers.bytetrack.bytetracker", "BYTETracker"),
    ]

    for module_name, class_name in candidates:
        try:
            module = __import__(module_name, fromlist=[class_name])
            return getattr(module, class_name)
        except Exception as e:
            import_errors.append(f"{module_name}.{class_name}: {repr(e)}")

    err_msg = "\n".join(import_errors)
    raise ImportError(
        "无法导入 boxmot 的 ByteTrack 类。请先确认 boxmot 安装成功，并检查版本兼容性。\n"
        f"尝试过的导入路径如下：\n{err_msg}"
    )


def create_bytetrack_instance(
    track_thresh: float,
    match_thresh: float,
    track_buffer: int,
    frame_rate: int,
):
    """
    尽量兼容不同版本构造参数命名。
    """
    ByteTrackClass = resolve_bytetrack_class()

    constructor_trials = [
        {
            "track_thresh": track_thresh,
            "match_thresh": match_thresh,
            "track_buffer": track_buffer,
            "frame_rate": frame_rate,
        },
        {
            "track_activation_threshold": track_thresh,
            "minimum_matching_threshold": match_thresh,
            "lost_track_buffer": track_buffer,
            "frame_rate": frame_rate,
        },
        {
            "frame_rate": frame_rate,
        },
        {},
    ]

    last_error = None
    for kwargs in constructor_trials:
        try:
            return ByteTrackClass(**kwargs)
        except TypeError as e:
            last_error = e
            continue

    raise TypeError(
        "ByteTrack 实例初始化失败，可能是 boxmot 当前版本的构造参数发生了变化。"
        f"\n最后一次报错: {repr(last_error)}"
    )


class ByteTrackTrackerAdapter:
    """
    将 detect_result 中的单帧检测结果按类别分别送入 boxmot ByteTrack，
    并分别导出 MOT 评估兼容格式：
        frame,id,x,y,w,h,score,-1,-1,-1
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        match_thresh: float = 0.8,
        track_buffer: int = 30,
        frame_rate: int = 30,
        conf_thresh: float = 0.3,
        allowed_class_ids: Optional[set[int]] = None,
    ) -> None:
        self.conf_thresh = conf_thresh
        self.allowed_class_ids = allowed_class_ids if allowed_class_ids is not None else set()

        # 每个类别一个独立 tracker，避免轨迹状态串类
        self.trackers = {}
        for class_id in sorted(self.allowed_class_ids):
            self.trackers[class_id] = create_bytetrack_instance(
                track_thresh=track_thresh,
                match_thresh=match_thresh,
                track_buffer=track_buffer,
                frame_rate=frame_rate,
            )

        # 每个类别各自保存 MOT 结果行
        self.results_mot: Dict[int, List[str]] = {
            class_id: [] for class_id in self.allowed_class_ids
        }

        # 记录哪些类别在整个序列里真的出现过检测
        self.seen_classes: set[int] = set()

    def process_one_frame(
        self,
        frame_idx: int,
        frame: np.ndarray,
        det_txt_path: str | Path,
    ) -> None:
        # frame 由调用方预读取，以便 cv2.imread 不计入 streaming-HOTA 的 track_latency
        if frame is None:
            print(f"[WARN] frame is None at idx={frame_idx}")
            return

        grouped_dets = load_detection_txt_grouped_by_class(
            det_txt_path=det_txt_path,
            conf_thresh=self.conf_thresh,
            allowed_class_ids=self.allowed_class_ids,
        )

        # 对允许的每个类别分别处理
        for class_id in sorted(self.allowed_class_ids):
            class_dets = grouped_dets.get(class_id, [])
            if class_dets:
                self.seen_classes.add(class_id)

            tracker = self.trackers[class_id]
            det_array = build_boxmot_detection_array(class_dets)

            # boxmot README 中统一 API 是 tracker.update(detections, frame)
            tracks = tracker.update(det_array, frame)

            if tracks is None:
                continue

            tracks = np.asarray(tracks)
            if tracks.size == 0:
                continue

            if tracks.ndim == 1:
                tracks = tracks.reshape(1, -1)

            for row in tracks:
                # README 说明 AABB 输出一般为：
                # (x1, y1, x2, y2, id, conf, cls, det_ind)
                # 按最常见格式解析；只取前 6~7 个关键信息。
                if len(row) < 6:
                    continue

                x1 = float(row[0])
                y1 = float(row[1])
                x2 = float(row[2])
                y2 = float(row[3])
                track_id = int(row[4])

                # 第 6 列通常是 conf
                score = float(row[5]) if len(row) > 5 else 1.0

                w = x2 - x1
                h = y2 - y1
                if w <= 0 or h <= 0:
                    continue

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
    parser = argparse.ArgumentParser(
        description="在一堆连续帧上运行 ByteTrack(boxmot),并按类别分别输出结果"
    )
    parser.add_argument("--frames_dir", type=str, required=True, help="帧图片目录")
    parser.add_argument("--detect_result_dir", type=str, required=True, help="检测结果 txt 目录")
    parser.add_argument("--output_dir", type=str, required=True, help="输出根目录，内部会按类别创建子文件夹")
    parser.add_argument("--conf_thresh", type=float, default=0.6, help="检测置信度阈值，小于该值的检测会被过滤")

    parser.add_argument("--track_thresh", type=float, default=0.5, help="ByteTrack 第一阶段关联阈值")
    parser.add_argument("--match_thresh", type=float, default=0.8, help="ByteTrack 匹配阈值")
    parser.add_argument("--track_buffer", type=int, default=30, help="轨迹保留帧数")
    parser.add_argument("--frame_rate", type=int, default=30, help="视频帧率参数，供 ByteTrack 使用")
    parser.add_argument(
        "--cmc_method",
        type=str,
        default="sof",
        help=(
            "CMC 方法（占位，仅为统一脚本接口）。可选: sof / none。"
            "注意: boxmot ByteTrack 本身不带 CMC，此参数对结果无影响。"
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
            f"[INFO] 已接收 --cmc_method={args.cmc_method}，但 boxmot ByteTrack 不支持 CMC，"
            "此参数将被忽略；结果与不开 CMC 相同。"
        )

    frames_dir = Path(args.frames_dir)
    detect_result_dir = Path(args.detect_result_dir)
    output_dir = Path(args.output_dir)

    if not frames_dir.is_dir():
        raise FileNotFoundError(f"帧图片目录不存在: {frames_dir}")

    if not detect_result_dir.is_dir():
        raise FileNotFoundError(f"检测结果目录不存在: {detect_result_dir}")

    frame_paths = sorted(
        [
            p for p in frames_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
    )

    if len(frame_paths) == 0:
        raise RuntimeError(f"在目录 {frames_dir} 下没有找到图片")

    tracker = ByteTrackTrackerAdapter(
        track_thresh=args.track_thresh,
        match_thresh=args.match_thresh,
        track_buffer=args.track_buffer,
        frame_rate=args.frame_rate,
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