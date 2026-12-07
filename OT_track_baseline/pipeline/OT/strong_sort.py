from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import math
import time
import argparse

import cv2
import numpy as np

from boxmot.trackers.strongsort.strongsort import StrongSort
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
    输入 txt 每行格式:
        class_id confidence x1 y1 x2 y2
    按类别分组后返回。
    """
    det_txt_path = Path(det_txt_path)
    grouped_dets: Dict[int, List[Detection]] = {}

    if not det_txt_path.exists():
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

            vals = [x1, y1, x2, y2, confidence]
            if not all(math.isfinite(v) for v in vals):
                continue

            w = x2 - x1
            h = y2 - y1
            if w < 2 or h < 2:
                continue

            area = w * h
            if area < 16:
                continue

            aspect_ratio = w / h
            if aspect_ratio < 0.05 or aspect_ratio > 20:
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
    boxmot 常用检测输入:
        (N, 6) = (x1, y1, x2, y2, conf, cls)
    """
    if not dets:
        return np.empty((0, 6), dtype=np.float32)

    return np.array(
        [
            [det.x1, det.y1, det.x2, det.y2, det.confidence, float(det.class_id)]
            for det in dets
        ],
        dtype=np.float32,
    )

def _install_cmc(tracker, cmc_method: Optional[str]) -> None:
    """
    构造之后强制安装指定的 CMC 方法，替换 tracker 内部由 boxmot 默认创建的 CMC 对象。

    为什么需要它：
      旧实现把 cmc_method 作为构造关键字传给 boxmot。一旦当前 boxmot 版本的构造签名不
      接受该关键字（或不接受同批命名参数），构造会 TypeError 并回退到不带 cmc_method 的
      兜底构造 —— 于是不管传 sof/ecc/orb/sift，tracker 都用 boxmot 默认 CMC（ecc），结果
      完全一样。这正是“不同 CMC 无差别”的根因。

    做法（不依赖构造签名，也不依赖属性名）：
      构造后按“类型”在 tracker 及其一层子对象上找到 BaseCMC 实例，整体替换为
      get_cmc_method(method)() 的新实例；none 时替换为恒返回 2x3 单位仿射的 IdentityCMC。
      打印实际安装的 CMC 类，便于肉眼确认 sof / ecc / orb / sift 确实不同。
    """
    import numpy as _np

    norm = (cmc_method or "").strip().lower()
    disable = norm in {"", "none", "off", "no", "false", "0"}

    if disable:
        class _IdentityCMC:
            # 与 boxmot BaseCMC.apply 同签名，恒返回 2x3 单位仿射（等价于关闭 CMC）
            def apply(self, img=None, dets=None, *a, **k):
                return _np.eye(2, 3, dtype=_np.float32)

            def __call__(self, img=None, dets=None, *a, **k):
                return _np.eye(2, 3, dtype=_np.float32)

        new_cmc = _IdentityCMC()
        label = "none(identity)"
    else:
        from boxmot.motion.cmc import get_cmc_method
        new_cmc = get_cmc_method(norm)()  # 'sof' | 'ecc' | 'orb' | 'sift'
        label = f"{norm}({type(new_cmc).__name__})"

    try:
        from boxmot.motion.cmc.base_cmc import BaseCMC
    except Exception:
        BaseCMC = None

    def _is_cmc(obj) -> bool:
        if BaseCMC is not None and isinstance(obj, BaseCMC):
            return True
        return type(obj).__module__.startswith("boxmot.motion.cmc")

    replaced: List[str] = []

    def _scan_and_replace(holder, depth: int) -> None:
        d = getattr(holder, "__dict__", None)
        if not isinstance(d, dict):
            return
        for name, val in list(d.items()):
            if _is_cmc(val):
                setattr(holder, name, new_cmc)
                replaced.append(f"{type(holder).__name__}.{name}")
            elif depth > 0 and hasattr(val, "__dict__") \
                    and type(val).__module__.startswith("boxmot"):
                _scan_and_replace(val, depth - 1)

    _scan_and_replace(tracker, depth=1)

    # 兜底：没按类型找到就直接写常见属性名
    if not replaced:
        for name in ("cmc", "gmc"):
            if hasattr(tracker, name):
                setattr(tracker, name, new_cmc)
                replaced.append(f"{type(tracker).__name__}.{name}")

    if replaced:
        print(f"[CMC] installed {label} -> {', '.join(replaced)}")
    else:
        print(f"[CMC][WARN] 未在 tracker 上找到 CMC 属性，{label} 可能未生效！"
              f" boxmot 版本属性名可能变化，请检查。")


def create_strongsort_instance(
    reid_weights: str | Path,
    device: str,
    half: bool,
    max_age: int,
    n_init: int,
    max_iou_dist: float,
    max_cos_dist: float,
    nn_budget: Optional[int],
    mc_lambda: float,
    ema_alpha: float,
    cmc_method: Optional[str] = "sof",
):
    """
    cmc_method:
        'sof' / 'ecc' / 'orb' / 'sift'  → 使用对应 CMC
        'none' / None                   → 关闭 CMC（安装 IdentityCMC）

    注意：cmc_method 不再作为构造关键字传给 boxmot，而是在构造完成后由 _install_cmc
    强制安装，避免 boxmot 构造签名不匹配时静默回退到默认 CMC（导致各 CMC 结果一致）。
    """
    reid_weights = Path(reid_weights)

    constructor_trials = [
        {
            "model_weights": reid_weights,
            "device": device,
            "half": half,
            "max_age": max_age,
            "n_init": n_init,
            "max_iou_dist": max_iou_dist,
            "max_cos_dist": max_cos_dist,
            "nn_budget": nn_budget,
            "mc_lambda": mc_lambda,
            "ema_alpha": ema_alpha,
        },
        {
            "model_weights": reid_weights,
            "device": device,
            "half": half,
        },
        {
            "reid_weights": reid_weights,
            "device": device,
            "half": half,
            "max_age": max_age,
            "n_init": n_init,
            "max_iou_dist": max_iou_dist,
            "max_cos_dist": max_cos_dist,
            "nn_budget": nn_budget,
            "mc_lambda": mc_lambda,
            "ema_alpha": ema_alpha,
        },
        {
            "reid_weights": reid_weights,
            "device": device,
            "half": half,
        },
        {},
    ]

    last_error = None
    for kwargs in constructor_trials:
        try:
            tracker = StrongSort(**kwargs)
        except TypeError as e:
            last_error = e
            continue
        _install_cmc(tracker, cmc_method)
        return tracker

    raise TypeError(
        "StrongSort 实例初始化失败，可能是 boxmot 当前版本构造参数发生变化。"
        f"\n最后一次报错: {repr(last_error)}"
    )

class StrongSORTTrackerAdapter:
    """
    将 detect_result 中的单帧检测结果按类别分别送入 boxmot StrongSORT,
    并分别导出 MOT 评估兼容格式:
        frame,id,x,y,w,h,score,-1,-1,-1
    """

    def __init__(
        self,
        reid_weights: str | Path = "osnet_x0_25_msmt17.pt",
        device: str = "cuda:0",
        half: bool = True,
        max_age: int = 30,
        n_init: int = 1,
        max_iou_dist: float = 0.7,
        max_cos_dist: float = 0.2,
        nn_budget: Optional[int] = None,
        mc_lambda: float = 0.995,
        ema_alpha: float = 0.9,
        conf_thresh: float = 0.3,
        allowed_class_ids: Optional[set[int]] = None,
        cmc_method: Optional[str] = "sof",
    ) -> None:
        self.reid_weights = reid_weights
        self.device = device
        self.half = half
        self.max_age = max_age
        self.n_init = n_init
        self.max_iou_dist = max_iou_dist
        self.max_cos_dist = max_cos_dist
        self.nn_budget = nn_budget
        self.mc_lambda = mc_lambda
        self.ema_alpha = ema_alpha
        self.cmc_method = cmc_method

        self.conf_thresh = conf_thresh
        self.allowed_class_ids = allowed_class_ids if allowed_class_ids is not None else set()

        self.trackers = {}
        for class_id in sorted(self.allowed_class_ids):
            self.trackers[class_id] = create_strongsort_instance(
                reid_weights=self.reid_weights,
                device=self.device,
                half=self.half,
                max_age=self.max_age,
                n_init=self.n_init,
                max_iou_dist=self.max_iou_dist,
                max_cos_dist=self.max_cos_dist,
                nn_budget=self.nn_budget,
                mc_lambda=self.mc_lambda,
                ema_alpha=self.ema_alpha,
                cmc_method=self.cmc_method,
            )

        self.results_mot: Dict[int, List[str]] = {
            class_id: [] for class_id in self.allowed_class_ids
        }
        self.seen_classes: set[int] = set()

    def _reset_one_tracker(self, class_id: int) -> None:
        self.trackers[class_id] = create_strongsort_instance(
            reid_weights=self.reid_weights,
            device=self.device,
            half=self.half,
            max_age=self.max_age,
            n_init=self.n_init,
            max_iou_dist=self.max_iou_dist,
            max_cos_dist=self.max_cos_dist,
            nn_budget=self.nn_budget,
            mc_lambda=self.mc_lambda,
            ema_alpha=self.ema_alpha,
            cmc_method=self.cmc_method,
        )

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

        for class_id in sorted(self.allowed_class_ids):
            class_dets = grouped_dets.get(class_id, [])
            if class_dets:
                self.seen_classes.add(class_id)

            tracker = self.trackers[class_id]
            det_array = build_boxmot_detection_array(class_dets)

            try:
                tracks = tracker.update(det_array, frame)
            except Exception as e:
                print(
                    f"[WARN] StrongSORT update failed at frame={frame_idx}, "
                    f"class_id={class_id}, num_dets={len(class_dets)}: {repr(e)}"
                )
                self._reset_one_tracker(class_id)
                continue

            if tracks is None:
                continue

            tracks = np.asarray(tracks)
            if tracks.size == 0:
                continue

            if tracks.ndim == 1:
                tracks = tracks.reshape(1, -1)

            for row in tracks:
                # boxmot 常见输出:
                # (x1, y1, x2, y2, id, conf, cls, det_ind)
                if len(row) < 6:
                    continue

                x1 = float(row[0])
                y1 = float(row[1])
                x2 = float(row[2])
                y2 = float(row[3])
                track_id = int(row[4])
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


def main():
    parser = argparse.ArgumentParser(
        description="在一堆连续帧上运行 StrongSORT(boxmot),并按类别分别输出结果"
    )
    parser.add_argument("--frames_dir", type=str, required=True, help="帧图片目录")
    parser.add_argument("--detect_result_dir", type=str, required=True, help="检测结果 txt 目录")
    parser.add_argument("--output_dir", type=str, required=True, help="输出根目录，内部会按类别创建子文件夹")
    parser.add_argument("--conf_thresh", type=float, default=0.6, help="检测置信度阈值，小于该值的检测会被过滤")

    parser.add_argument(
        "--reid_weights",
        type=str,
        default="osnet_x0_25_msmt17.pt",
        help="StrongSORT 使用的 ReID 权重名或本地路径；常用值为 osnet_x0_25_msmt17.pt",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="运行设备，如 cuda:0 或 cpu")
    parser.add_argument("--half", action="store_true", help="是否启用 half")
    parser.add_argument("--max_age", type=int, default=30, help="轨迹最大失配帧数")
    parser.add_argument("--n_init", type=int, default=1, help="轨迹确认前最少命中次数")
    parser.add_argument("--max_iou_dist", type=float, default=0.7, help="IOU 距离阈值")
    parser.add_argument("--max_cos_dist", type=float, default=0.2, help="外观余弦距离阈值")
    parser.add_argument("--nn_budget", type=int, default=None, help="外观特征缓存上限")
    parser.add_argument("--mc_lambda", type=float, default=0.995, help="运动补偿相关参数")
    parser.add_argument("--ema_alpha", type=float, default=0.9, help="外观特征 EMA 系数")
    parser.add_argument(
        "--cmc_method",
        type=str,
        default="sof",
        help="CMC 方法。可选: sof / ecc / orb / sift / none。none 表示关闭 CMC",
    )
    parser.add_argument(
        "--timing_csv",
        type=str,
        default=None,
        help="Optional. 写 per-frame track 算法耗时 CSV (不含 cv2.imread)",
    )

    args = parser.parse_args()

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

    tracker = StrongSORTTrackerAdapter(
        reid_weights=args.reid_weights,
        device=args.device,
        half=args.half,
        max_age=args.max_age,
        n_init=args.n_init,
        max_iou_dist=args.max_iou_dist,
        max_cos_dist=args.max_cos_dist,
        nn_budget=args.nn_budget,
        mc_lambda=args.mc_lambda,
        ema_alpha=args.ema_alpha,
        conf_thresh=args.conf_thresh,
        allowed_class_ids=ALLOWED_CLASS_IDS,
        cmc_method=args.cmc_method,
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