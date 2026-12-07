#!/usr/bin/env python3
"""
Validate and visualize classification questions stored in JSONL.

For each JSONL row, this script:
1) Parses the question bounding box from text.
2) Finds the corresponding image and label file.
3) Matches the question bbox to the best label bbox by IoU.
4) Creates a side-by-side visualization:
   - left: local crop with question/matched boxes
   - right: question/options/answer + validation info
5) Writes per-sample results to report.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# The dataset images are very large; disable the PIL protection warning.
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

BBOX_RE = re.compile(
    r"Bounding box:\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate classification JSONL and render per-row visualizations."
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path(
            "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/classification_questions.jsonl"
        ),
        help="Path to classification JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/check/output/classification_vis"),
        help="Directory to save visualizations and report.jsonl.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start processing from this row index (0-based).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=100,
        help="Maximum number of rows to process.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="Rows with best IoU below this threshold are marked as low_iou.",
    )
    parser.add_argument(
        "--only-issues",
        action="store_true",
        help="Only save visualization images for rows with issues.",
    )
    return parser.parse_args()


def parse_question_bbox(question: str) -> tuple[int, int, int, int] | None:
    match = BBOX_RE.search(question or "")
    if not match:
        return None
    x1, y1, x2, y2 = [int(v) for v in match.groups()]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)


def derive_label_path(image_path: str) -> str:
    p = image_path
    if "/images/" in p:
        p = p.replace("/images/", "/labels/", 1)
    return str(Path(p).with_suffix(".txt"))


def clamp_bbox_xyxy(
    bbox: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)
    return (x1, y1, x2, y2)


def yolo_to_xyxy(
    cx: float, cy: float, bw: float, bh: float, width: int, height: int
) -> tuple[float, float, float, float]:
    x1 = (cx - bw / 2.0) * width
    y1 = (cy - bh / 2.0) * height
    x2 = (cx + bw / 2.0) * width
    y2 = (cy + bh / 2.0) * height
    return (x1, y1, x2, y2)


def iou_xyxy(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    if denom <= 0.0:
        return 0.0
    return inter / denom


def parse_label_boxes(
    label_path: Path, width: int, height: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with label_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            parts = line.strip().split()
            if not parts:
                continue
            # Supports both:
            #  - cls cx cy w h
            #  - cls obj_id cx cy w h
            try:
                if len(parts) >= 6:
                    cls_id = int(float(parts[0]))
                    obj_id = int(float(parts[1]))
                    cx, cy, bw, bh = map(float, parts[2:6])
                elif len(parts) == 5:
                    cls_id = int(float(parts[0]))
                    obj_id = None
                    cx, cy, bw, bh = map(float, parts[1:5])
                else:
                    continue
            except ValueError:
                continue

            rows.append(
                {
                    "line_idx": line_idx,
                    "class_id": cls_id,
                    "obj_id": obj_id,
                    "box_xyxy": yolo_to_xyxy(cx, cy, bw, bh, width, height),
                    "raw": line.strip(),
                }
            )
    return rows


def wrap_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int
) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def draw_wrapped_line_block(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    fill: tuple[int, int, int],
) -> int:
    lines = wrap_text(draw, text, font, max_width=max_width)
    for line in lines:
        draw.text((x, y), line, fill=fill, font=font)
        y += 24
    return y


def build_focus_crop(
    image: Image.Image,
    qbox: tuple[int, int, int, int] | None,
    matched_box: tuple[float, float, float, float] | None,
) -> Image.Image:
    width, height = image.size
    if qbox is None:
        blank = Image.new("RGB", (512, 512), (242, 242, 242))
        d = ImageDraw.Draw(blank)
        d.text((16, 16), "No question bbox parsed", fill=(180, 0, 0), font=ImageFont.load_default())
        return blank

    qx1, qy1, qx2, qy2 = qbox
    if matched_box is None:
        mx1, my1, mx2, my2 = qbox
    else:
        mx1, my1, mx2, my2 = matched_box

    ux1 = min(qx1, int(math.floor(mx1)))
    uy1 = min(qy1, int(math.floor(my1)))
    ux2 = max(qx2, int(math.ceil(mx2)))
    uy2 = max(qy2, int(math.ceil(my2)))

    uw = max(1, ux2 - ux1)
    uh = max(1, uy2 - uy1)
    pad = int(max(20, 0.8 * max(uw, uh)))

    rx1 = max(0, ux1 - pad)
    ry1 = max(0, uy1 - pad)
    rx2 = min(width, ux2 + pad)
    ry2 = min(height, uy2 + pad)

    crop = image.crop((rx1, ry1, rx2, ry2)).convert("RGB")
    draw = ImageDraw.Draw(crop)
    font = ImageFont.load_default()

    q_rect = (qx1 - rx1, qy1 - ry1, qx2 - rx1, qy2 - ry1)
    draw.rectangle(q_rect, outline=(230, 25, 25), width=3)
    draw.text((q_rect[0] + 3, max(0, q_rect[1] - 12)), "Q", fill=(230, 25, 25), font=font)

    if matched_box is not None:
        m_rect = (
            int(round(mx1)) - rx1,
            int(round(my1)) - ry1,
            int(round(mx2)) - rx1,
            int(round(my2)) - ry1,
        )
        draw.rectangle(m_rect, outline=(20, 160, 60), width=2)
        draw.text((m_rect[0] + 3, max(0, m_rect[1] - 12)), "L", fill=(20, 160, 60), font=font)

    return crop


def make_panel(
    out_path: Path,
    crop: Image.Image,
    sample_idx: int,
    record: dict[str, Any],
    qbox: tuple[int, int, int, int] | None,
    label_path: str,
    best_match: dict[str, Any] | None,
    best_iou: float | None,
    issues: list[str],
) -> None:
    left_max = (760, 760)
    left = crop.copy()
    left.thumbnail(left_max, resample=Image.Resampling.BICUBIC)

    right_w = 900
    pad = 20
    title_h = 30
    canvas_h = max(left.height + 2 * pad, 760 + 2 * pad)
    canvas_w = left.width + right_w + pad * 3
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    canvas.paste(left, (pad, pad))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    x0 = left.width + 2 * pad
    y = pad
    max_text_w = right_w - 2 * pad

    status = "OK" if not issues else "ISSUE"
    status_color = (20, 140, 50) if not issues else (190, 40, 40)
    draw.text((x0, y), f"Sample #{sample_idx} [{status}]", fill=status_color, font=font)
    y += title_h

    image_path = str(record.get("image", ""))
    draw.text((x0, y), f"Image: {image_path}", fill=(0, 0, 0), font=font)
    y += 24
    draw.text((x0, y), f"Label: {label_path}", fill=(0, 0, 0), font=font)
    y += 30

    y = draw_wrapped_line_block(
        draw,
        x0,
        y,
        f"Question: {record.get('question', '')}",
        font,
        max_text_w,
        (0, 0, 0),
    )
    y += 8

    options = record.get("options", {})
    answer = str(record.get("answer", "")).strip()
    for key in ["A", "B", "C", "D"]:
        if key not in options:
            continue
        line = f"{key}. {options[key]}"
        color = (10, 120, 10) if key == answer else (30, 30, 30)
        y = draw_wrapped_line_block(draw, x0, y, line, font, max_text_w, color)

    y += 8
    if qbox is not None:
        draw.text((x0, y), f"Question bbox: {list(qbox)}", fill=(0, 0, 0), font=font)
    else:
        draw.text((x0, y), "Question bbox: <parse failed>", fill=(190, 40, 40), font=font)
    y += 24

    if best_match is not None:
        bx = [round(v, 2) for v in best_match["box_xyxy"]]
        draw.text(
            (x0, y),
            f"Matched label line={best_match['line_idx']} class={best_match['class_id']} obj={best_match['obj_id']}",
            fill=(0, 0, 0),
            font=font,
        )
        y += 24
        draw.text((x0, y), f"Matched bbox(xyxy): {bx}", fill=(0, 0, 0), font=font)
        y += 24
    else:
        draw.text((x0, y), "Matched label: <none>", fill=(190, 40, 40), font=font)
        y += 24

    if best_iou is None:
        draw.text((x0, y), "Best IoU: <n/a>", fill=(190, 40, 40), font=font)
        y += 24
    else:
        fill = (0, 0, 0) if best_iou >= 0.5 else (190, 40, 40)
        draw.text((x0, y), f"Best IoU: {best_iou:.4f}", fill=fill, font=font)
        y += 24

    if issues:
        draw.text((x0, y), f"Issues: {', '.join(issues)}", fill=(190, 40, 40), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def process_row(
    idx: int,
    row: dict[str, Any],
    output_dir: Path,
    iou_threshold: float,
    only_issues: bool,
) -> dict[str, Any]:
    image_path = Path(str(row.get("image", "")))
    label_path = Path(derive_label_path(str(image_path)))
    qbox_raw = parse_question_bbox(str(row.get("question", "")))

    result: dict[str, Any] = {
        "index": idx,
        "image": str(image_path),
        "label": str(label_path),
        "question_bbox": list(qbox_raw) if qbox_raw else None,
        "best_iou": None,
        "matched_label_line": None,
        "matched_class_id": None,
        "matched_obj_id": None,
        "matched_bbox_xyxy": None,
        "issues": [],
        "viz_path": None,
    }

    issues: list[str] = []
    if not image_path.exists():
        issues.append("missing_image")
    if not label_path.exists():
        issues.append("missing_label")
    if qbox_raw is None:
        issues.append("bbox_parse_failed")

    image = None
    width = height = 0
    if image_path.exists():
        try:
            image = Image.open(image_path)
            width, height = image.size
        except Exception:
            issues.append("image_open_failed")
            image = None

    best_match: dict[str, Any] | None = None
    best_iou: float | None = None
    qbox: tuple[int, int, int, int] | None = None

    if image is not None and qbox_raw is not None:
        qbox = clamp_bbox_xyxy(qbox_raw, width, height)

    if image is not None and qbox is not None and label_path.exists():
        labels = parse_label_boxes(label_path, width, height)
        if not labels:
            issues.append("empty_or_invalid_label")
        else:
            qbox_f = tuple(float(v) for v in qbox)
            for item in labels:
                cur_iou = iou_xyxy(qbox_f, item["box_xyxy"])
                if best_iou is None or cur_iou > best_iou:
                    best_iou = cur_iou
                    best_match = item
            if best_iou is not None and best_iou < iou_threshold:
                issues.append("low_iou")
    else:
        if label_path.exists() and qbox is None:
            issues.append("skip_match_no_bbox")

    result["best_iou"] = round(best_iou, 6) if best_iou is not None else None
    if best_match is not None:
        result["matched_label_line"] = best_match["line_idx"]
        result["matched_class_id"] = best_match["class_id"]
        result["matched_obj_id"] = best_match["obj_id"]
        result["matched_bbox_xyxy"] = [round(v, 4) for v in best_match["box_xyxy"]]

    result["issues"] = issues

    need_save = not only_issues or bool(issues)
    if need_save:
        if image is None:
            crop = Image.new("RGB", (512, 512), (245, 245, 245))
            d = ImageDraw.Draw(crop)
            d.text((16, 16), "Image missing or open failed", fill=(190, 40, 40), font=ImageFont.load_default())
        else:
            matched_box = best_match["box_xyxy"] if best_match else None
            crop = build_focus_crop(image, qbox, matched_box)

        out_img = output_dir / "viz" / f"{idx:06d}.png"
        make_panel(
            out_path=out_img,
            crop=crop,
            sample_idx=idx,
            record=row,
            qbox=qbox_raw,
            label_path=str(label_path),
            best_match=best_match,
            best_iou=best_iou,
            issues=issues,
        )
        result["viz_path"] = str(out_img)

    if image is not None:
        image.close()

    return result


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report_path = args.output_dir / "report.jsonl"
    processed = 0

    with args.input_jsonl.open("r", encoding="utf-8") as fin, report_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for idx, line in enumerate(fin):
            if idx < args.start_index:
                continue
            if processed >= args.max_samples:
                break
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                result = {
                    "index": idx,
                    "issues": ["json_decode_error"],
                    "raw_line": line.strip(),
                }
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                processed += 1
                continue

            result = process_row(
                idx=idx,
                row=row,
                output_dir=args.output_dir,
                iou_threshold=args.iou_threshold,
                only_issues=args.only_issues,
            )
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            processed += 1

    print(f"Done. Processed {processed} samples.")
    print(f"Report: {report_path}")
    print(f"Visualization dir: {args.output_dir / 'viz'}")


if __name__ == "__main__":
    main()
