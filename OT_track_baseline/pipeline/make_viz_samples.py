#!/usr/bin/env python
"""
make_viz_samples.py — 论文可视化取样：检测 + 跟踪结果画框，存 JPG。

按 方法(detector) / pipeline(detector×tracker_cmc) 各取少量帧（默认 10 张/组合），
均匀采样，画框后降采样保存到一个新文件夹。VQA 不涉及。

数据来源（与现有产物布局一致，只读）：
  检测: <baseline_root>/detect_result/ov<OV>/<det>/<seq>/<frame>.txt
        每行: class_id conf x1 y1 x2 y2   (绝对像素)
  跟踪: <baseline_root>/OT_result_streaming[/ov<OV>]/<det>/<trk_cmc>/<seq>/<cls>/result.txt
        MOT: frame(1-based),id,x,y,w,h,score,-1,-1,-1
  帧图: <frames_root>/<SEQ_FRAMES[seq]>/00000000.jpg ...   (frame 1 = 00000000.jpg)
  GT  : <frames_root>/<ds>/labels/<scene>/<frame>.txt  6字段归一化 (--with_gt 时)

用法（服务器 OT_Eval env 或任何有 cv2/numpy 的环境）：
  python pipeline/make_viz_samples.py                          # 默认组合各 10 张
  python pipeline/make_viz_samples.py --num 6 --scale 0.5
  python pipeline/make_viz_samples.py --det yolov8n,dino \
      --trk yolov8n:bytetrack_sof,yolov8n:strong_sort_sof --seqs SceneC-2
  python pipeline/make_viz_samples.py --with_gt                # 顺带出 GT 标注图
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# ---------------- 数据集常量 ----------------
CLASS_NAMES = {0: "pedestrian", 1: "bicycle", 2: "car", 5: "bus", 7: "truck"}
CLASS_COLORS = {  # BGR
    0: (60, 60, 230),    # 行人 红
    1: (230, 200, 0),    # 自行车 青
    2: (80, 200, 60),    # 汽车 绿
    5: (230, 90, 200),   # 公交 紫
    7: (30, 160, 255),   # 卡车 橙
}
SEQ_FRAMES = {  # seq 名 → frames_root 下的帧目录
    "SceneC-2": "SceneC/images/2",
    "SceneC-3": "SceneC/images/3",
    "SceneC-4": "SceneC/images/4",
    "UAV-base-4":    "UAV-Base-1.14-full/images/4",
    "UAV-base-6":    "UAV-Base-1.14-full/images/6",
}
SEQ_LABELS = {s: p.replace("images", "labels") for s, p in SEQ_FRAMES.items()}

# --det all / --trk all 时使用的全量清单（20 检测器，不含 dfine_m）
ALL_DETECTORS = [
    "yolov8n", "yolov8m", "yolov8l", "yolov5s", "yolov5m", "yolov5l",
    "yolo11n", "yolo11m", "yolo11l", "yolo26n", "yolo26m", "yolo26l",
    "rtdetr-l", "dfine_n", "dfine_l",
    "retinanet", "faster_rcnn", "cascade_rcnn", "centernet", "dino",
]
ALL_TRACKERS = ["bytetrack_sof", "deepsort_sof", "deep_oc_sort_sof", "strong_sort_sof"]


def id_color(tid: int):
    """track id → 稳定伪随机颜色（黄金比例取色相）。"""
    h = (tid * 0.618033988749895) % 1.0
    hsv = np.uint8([[[int(h * 179), 230, 245]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].tolist()
    return (int(b), int(g), int(r))


NO_LABEL = False  # --no_label 时置 True：只画框不写字


def draw_box(img, x1, y1, x2, y2, color, label, thick, fscale):
    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
    if label and not NO_LABEL:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fscale, thick)
        ty = int(y1) - 4 if y1 > th + 8 else int(y2) + th + 4
        cv2.rectangle(img, (int(x1), ty - th - 3), (int(x1) + tw + 2, ty + 3), color, -1)
        cv2.putText(img, label, (int(x1) + 1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    fscale, (255, 255, 255), max(1, thick - 1), cv2.LINE_AA)


def pick_frames(n_total: int, num: int):
    """均匀取 num 个 0-based 帧下标（避开首帧，跟踪 ID 尚未建立）。"""
    if n_total <= num:
        return list(range(n_total))
    return sorted({int(round(i)) for i in np.linspace(max(1, n_total // 20), n_total - 1, num)})


def load_frame(frames_dir: Path, idx0: int, scale: float):
    p = frames_dir / f"{idx0:08d}.jpg"
    img = cv2.imread(str(p))
    if img is None:
        return None, p
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img, p


def save_jpg(img, out: Path, quality: int):
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, quality])


# ---------------- 三种任务的渲染 ----------------
def viz_detection(det_dir: Path, frames_dir: Path, out_dir: Path, seq: str,
                  num, scale, conf_thr, quality, thick, fscale):
    files = sorted(frames_dir.glob("*.jpg"))
    saved = 0
    for idx0 in pick_frames(len(files), num):
        img, src = load_frame(frames_dir, idx0, scale)
        if img is None:
            print(f"    [WARN] 读图失败 {src}")
            continue
        txt = det_dir / f"{idx0:08d}.txt"
        n = 0
        if txt.is_file():
            for line in txt.read_text().splitlines():
                p = line.split()
                if len(p) < 6:
                    continue
                c, cf = int(p[0]), float(p[1])
                if cf < conf_thr:
                    continue
                x1, y1, x2, y2 = (float(v) * scale for v in p[2:6])
                draw_box(img, x1, y1, x2, y2, CLASS_COLORS.get(c, (200, 200, 200)),
                         f"{CLASS_NAMES.get(c, c)} {cf:.2f}", thick, fscale)
                n += 1
        save_jpg(img, out_dir / f"{seq}_f{idx0:04d}_n{n}.jpg", quality)
        saved += 1
    return saved


def viz_tracking(trk_dir: Path, frames_dir: Path, out_dir: Path, seq: str,
                 num, scale, quality, thick, fscale):
    # 合并各类别 result.txt → {frame_1based: [(cls,tid,x,y,w,h)]}
    by_frame = defaultdict(list)
    for cls_dir in sorted(trk_dir.iterdir()) if trk_dir.is_dir() else []:
        if not (cls_dir.is_dir() and cls_dir.name.isdigit()):
            continue
        cls = int(cls_dir.name)
        rt = cls_dir / "result.txt"
        if not rt.is_file():
            continue
        for line in rt.read_text().splitlines():
            p = line.split(",")
            if len(p) < 6:
                continue
            fr, tid = int(float(p[0])), int(float(p[1]))
            x, y, w, h = (float(v) for v in p[2:6])
            by_frame[fr].append((cls, tid, x, y, w, h))
    if not by_frame:
        print(f"    [WARN] 无跟踪结果: {trk_dir}")
        return 0
    files = sorted(frames_dir.glob("*.jpg"))
    saved = 0
    for idx0 in pick_frames(len(files), num):
        img, src = load_frame(frames_dir, idx0, scale)
        if img is None:
            print(f"    [WARN] 读图失败 {src}")
            continue
        rows = by_frame.get(idx0 + 1, [])  # MOT 帧号 1-based
        for cls, tid, x, y, w, h in rows:
            draw_box(img, x * scale, y * scale, (x + w) * scale, (y + h) * scale,
                     id_color(tid), f"#{tid}", thick, fscale)
        save_jpg(img, out_dir / f"{seq}_f{idx0:04d}_n{len(rows)}.jpg", quality)
        saved += 1
    return saved


def viz_gt(labels_dir: Path, frames_dir: Path, out_dir: Path, seq: str,
           num, scale, quality, thick, fscale):
    files = sorted(frames_dir.glob("*.jpg"))
    saved = 0
    for idx0 in pick_frames(len(files), num):
        img, src = load_frame(frames_dir, idx0, scale)
        if img is None:
            continue
        H, W = img.shape[:2]  # 已缩放后的尺寸，GT 是归一化坐标，直接乘
        txt = labels_dir / f"{idx0:08d}.txt"
        n = 0
        if txt.is_file():
            for line in txt.read_text().splitlines():
                p = line.split()
                if len(p) < 6:
                    continue
                c, iid = int(p[0]), int(p[1])
                cx, cy, w, h = (float(v) for v in p[2:6])
                x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H
                x2, y2 = (cx + w / 2) * W, (cy + h / 2) * H
                draw_box(img, x1, y1, x2, y2, CLASS_COLORS.get(c, (200, 200, 200)),
                         f"{CLASS_NAMES.get(c, c)}#{iid}", thick, fscale)
                n += 1
        save_jpg(img, out_dir / f"{seq}_f{idx0:04d}_n{n}.jpg", quality)
        saved += 1
    return saved


def main():
    here = Path(__file__).resolve()
    baseline_default = here.parents[1]                 # .../OT_track_baseline
    frames_default = ("/path/to/dataset" if Path("/path/to/dataset").is_dir()
                      else str(baseline_default.parent))  # 本地 = HRAD-Dataset 根

    ap = argparse.ArgumentParser(description="检测/跟踪可视化取样 → JPG")
    ap.add_argument("--baseline_root", default=str(baseline_default))
    ap.add_argument("--frames_root", default=frames_default)
    ap.add_argument("--out_dir", default=None, help="默认 <baseline_root>/viz_samples")
    ap.add_argument("--ov", default="100", help="overlap tag，对应 detect_result/ov<OV>")
    ap.add_argument("--det", default="yolov8n,dino",
                    help="检测可视化的 detector 列表（逗号分隔）；'all' = 全部 20 个")
    ap.add_argument("--trk", default=("yolov8n:bytetrack_sof,"
                                      "yolov8n:deep_oc_sort_sof,"
                                      "yolov8n:strong_sort_sof"),
                    help="跟踪组合 det:trk_cmc 列表（逗号分隔）；"
                         "'all' = --det 解析结果 × 4 个 tracker(sof)")
    ap.add_argument("--seqs", default=",".join(SEQ_FRAMES.keys()))
    ap.add_argument("--num", type=int, default=10, help="每个 方法×序列组 的采样帧数上限；"
                    "多序列时按 num/序列数 均分")
    ap.add_argument("--scale", type=float, default=0.25, help="输出缩放（原图 12768px 太大）")
    ap.add_argument("--conf", type=float, default=0.3, help="检测可视化置信度阈值")
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--with_gt", action="store_true", help="同时输出 GT 标注可视化")
    ap.add_argument("--no_label", action="store_true", help="只画框不写字（密集场景更干净）")
    args = ap.parse_args()

    global NO_LABEL
    NO_LABEL = args.no_label

    # 'all' 快捷方式展开
    det_list = ALL_DETECTORS if args.det.strip() == "all" \
        else [d for d in args.det.split(",") if d]
    if args.trk.strip() == "all":
        trk_list = [f"{d}:{t}" for d in det_list for t in ALL_TRACKERS]
    else:
        trk_list = [c for c in args.trk.split(",") if c]

    baseline = Path(args.baseline_root)
    frames_root = Path(args.frames_root)
    out_root = Path(args.out_dir) if args.out_dir else baseline / "viz_samples"
    seqs = [s for s in args.seqs.split(",") if s in SEQ_FRAMES]
    per_seq = max(1, round(args.num / max(1, len(seqs))))
    thick = max(2, int(6 * args.scale + 1))            # 线宽随缩放
    fscale = max(0.5, 2.6 * args.scale)                # 字号随缩放

    # 跟踪结果目录：兼容 新布局(ov<OV>) 与 旧布局(无 ov)
    ot_root = baseline / "OT_result_streaming" / f"ov{args.ov}"
    if not ot_root.is_dir():
        ot_root = baseline / "OT_result_streaming"

    print(f"frames_root = {frames_root}\nout_root    = {out_root}\n"
          f"每组合采样 ≈ {per_seq}×{len(seqs)}seq, scale={args.scale}\n")
    total = 0

    # ---- 检测 ----
    for det in [d for d in args.det.split(",") if d]:
        for seq in seqs:
            det_dir = baseline / "detect_result" / f"ov{args.ov}" / det / seq
            fdir = frames_root / SEQ_FRAMES[seq]
            if not det_dir.is_dir():
                print(f"  [SKIP] detection {det} × {seq}: 无 {det_dir}")
                continue
            n = viz_detection(det_dir, fdir, out_root / "detection" / det, seq,
                              per_seq, args.scale, args.conf, args.quality, thick, fscale)
            total += n
            print(f"  [OK] detection/{det} × {seq}: {n} 张")

    # ---- 跟踪 ----
    for combo in [c for c in args.trk.split(",") if c]:
        det, _, trkcmc = combo.partition(":")
        for seq in seqs:
            trk_dir = ot_root / det / trkcmc / seq
            fdir = frames_root / SEQ_FRAMES[seq]
            if not trk_dir.is_dir():
                print(f"  [SKIP] tracking {combo} × {seq}: 无 {trk_dir}")
                continue
            n = viz_tracking(trk_dir, fdir, out_root / "tracking" / f"{det}__{trkcmc}",
                             seq, per_seq, args.scale, args.quality, thick, fscale)
            total += n
            print(f"  [OK] tracking/{det}__{trkcmc} × {seq}: {n} 张")

    # ---- GT（可选）----
    if args.with_gt:
        for seq in seqs:
            n = viz_gt(frames_root / SEQ_LABELS[seq], frames_root / SEQ_FRAMES[seq],
                       out_root / "gt", seq, per_seq, args.scale, args.quality,
                       thick, fscale)
            total += n
            print(f"  [OK] gt × {seq}: {n} 张")

    print(f"\n完成，共 {total} 张 → {out_root}")


if __name__ == "__main__":
    main()
