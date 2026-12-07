#!/usr/bin/env python3
"""
Randomly sample counting-question rows and visualize:
1) image with ALL label bounding boxes
2) question/options/answer text panel on the right

Default target JSONL:
  /data1/yunkai/zhumeiyi/zhumeiyi_drone/output/counting_questions.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

PALETTE = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 190),
    (0, 128, 128),
    (230, 190, 255),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample counting questions and render bbox + question visualizations."
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path(
            "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/counting_questions.jsonl"
        ),
        help="Path to counting_questions.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/check/output/counting_vis"),
        help="Output directory (contains viz/, report.jsonl, sampled_indices.json).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10,
        help="Number of random samples to visualize.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260407,
        help="Random seed for reproducible sampling.",
    )
    parser.add_argument(
        "--max-image-width",
        type=int,
        default=1200,
        help="Max width for the left image panel.",
    )
    parser.add_argument(
        "--max-image-height",
        type=int,
        default=900,
        help="Max height for the left image panel.",
    )
    return parser.parse_args()


def derive_label_path(image_path: str) -> str:
    p = image_path
    if "/images/" in p:
        p = p.replace("/images/", "/labels/", 1)
    return str(Path(p).with_suffix(".txt"))


def parse_question_target(question: str) -> str | None:
    m = re.search(r"How many\s+(.+?)\s+are there", question, flags=re.IGNORECASE)
    if not m:
        return None
    return m.group(1).strip().lower()


def yolo_to_xyxy(
    cx: float, cy: float, bw: float, bh: float, width: int, height: int
) -> tuple[float, float, float, float]:
    x1 = (cx - bw / 2.0) * width
    y1 = (cy - bh / 2.0) * height
    x2 = (cx + bw / 2.0) * width
    y2 = (cy + bh / 2.0) * height
    return (x1, y1, x2, y2)


def parse_label_boxes(label_path: Path, width: int, height: int) -> list[dict[str, Any]]:
    boxes: list[dict[str, Any]] = []
    with label_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            parts = line.strip().split()
            if not parts:
                continue
            try:
                if len(parts) >= 6:
                    class_id = int(float(parts[0]))
                    obj_id = int(float(parts[1]))
                    cx, cy, bw, bh = map(float, parts[2:6])
                elif len(parts) == 5:
                    class_id = int(float(parts[0]))
                    obj_id = None
                    cx, cy, bw, bh = map(float, parts[1:5])
                else:
                    continue
            except ValueError:
                continue

            boxes.append(
                {
                    "line_idx": line_idx,
                    "class_id": class_id,
                    "obj_id": obj_id,
                    "box_xyxy": yolo_to_xyxy(cx, cy, bw, bh, width, height),
                }
            )
    return boxes


def wrap_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int
) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    out: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bb = draw.textbbox((0, 0), cand, font=font)
        if bb[2] - bb[0] <= max_width:
            cur = cand
        else:
            out.append(cur)
            cur = w
    out.append(cur)
    return out


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    fill: tuple[int, int, int],
    line_gap: int = 22,
) -> int:
    for line in wrap_text(draw, text, font, max_width):
        draw.text((x, y), line, fill=fill, font=font)
        y += line_gap
    return y


def render_box_image(
    image: Image.Image, boxes: list[dict[str, Any]], max_w: int, max_h: int
) -> tuple[Image.Image, float]:
    src_w, src_h = image.size
    scale = min(max_w / src_w, max_h / src_h, 1.0)
    out_w = max(1, int(round(src_w * scale)))
    out_h = max(1, int(round(src_h * scale)))

    shown = image.convert("RGB").resize((out_w, out_h), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(shown)
    line_w = 1 if scale < 0.2 else 2

    for item in boxes:
        x1, y1, x2, y2 = item["box_xyxy"]
        sx1 = int(round(x1 * scale))
        sy1 = int(round(y1 * scale))
        sx2 = int(round(x2 * scale))
        sy2 = int(round(y2 * scale))
        color = PALETTE[item["class_id"] % len(PALETTE)]
        draw.rectangle((sx1, sy1, sx2, sy2), outline=color, width=line_w)

    return shown, scale


def make_panel(
    out_path: Path,
    image_panel: Image.Image,
    sample_rank: int,
    row_index: int,
    row: dict[str, Any],
    image_path: Path,
    label_path: Path,
    boxes: list[dict[str, Any]],
    issues: list[str],
) -> None:
    right_w = 900
    pad = 20
    canvas_h = max(image_panel.height + 2 * pad, 880)
    canvas_w = image_panel.width + right_w + 3 * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    canvas.paste(image_panel, (pad, pad))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    x = image_panel.width + 2 * pad
    y = pad
    text_w = right_w - 2 * pad

    status = "OK" if not issues else "ISSUE"
    color_status = (20, 140, 60) if not issues else (190, 35, 35)
    draw.text(
        (x, y),
        f"Random Sample #{sample_rank} | Row index {row_index} | {status}",
        fill=color_status,
        font=font,
    )
    y += 26

    y = draw_wrapped(draw, x, y, f"Image: {image_path}", font, text_w, (0, 0, 0))
    y = draw_wrapped(draw, x, y, f"Label: {label_path}", font, text_w, (0, 0, 0))
    y += 6

    class_count = Counter(int(b["class_id"]) for b in boxes)
    hist_text = ", ".join(f"class {k}: {v}" for k, v in sorted(class_count.items()))
    if not hist_text:
        hist_text = "<none>"
    y = draw_wrapped(draw, x, y, f"Total boxes: {len(boxes)}", font, text_w, (0, 0, 0))
    y = draw_wrapped(draw, x, y, f"Class histogram: {hist_text}", font, text_w, (0, 0, 0))
    y += 6

    question = str(row.get("question", ""))
    y = draw_wrapped(draw, x, y, f"Question: {question}", font, text_w, (0, 0, 0))
    y += 6

    options = row.get("options", {})
    answer_key = str(row.get("answer", "")).strip()
    answer_val = str(options.get(answer_key, "")) if isinstance(options, dict) else ""
    for key in ["A", "B", "C", "D"]:
        if not isinstance(options, dict) or key not in options:
            continue
        fill = (10, 120, 10) if key == answer_key else (30, 30, 30)
        y = draw_wrapped(draw, x, y, f"{key}. {options[key]}", font, text_w, fill)
    y += 6
    draw.text((x, y), f"Answer: {answer_key} ({answer_val})", fill=(10, 120, 10), font=font)
    y += 24

    target = parse_question_target(question)
    if target:
        draw.text((x, y), f"Target in question: {target}", fill=(0, 0, 0), font=font)
        y += 24
    if issues:
        y = draw_wrapped(draw, x, y, f"Issues: {', '.join(issues)}", font, text_w, (190, 35, 35))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def process_one(
    rank: int,
    row_index: int,
    row: dict[str, Any],
    output_dir: Path,
    max_w: int,
    max_h: int,
) -> dict[str, Any]:
    image_path = Path(str(row.get("image", "")))
    label_path = Path(derive_label_path(str(image_path)))
    issues: list[str] = []

    boxes: list[dict[str, Any]] = []
    image_panel: Image.Image

    if not image_path.exists():
        issues.append("missing_image")
        image_panel = Image.new("RGB", (900, 700), (245, 245, 245))
    else:
        try:
            image = Image.open(image_path)
        except Exception:
            issues.append("image_open_failed")
            image_panel = Image.new("RGB", (900, 700), (245, 245, 245))
        else:
            if not label_path.exists():
                issues.append("missing_label")
            else:
                try:
                    boxes = parse_label_boxes(label_path, image.size[0], image.size[1])
                    if not boxes:
                        issues.append("empty_or_invalid_label")
                except Exception:
                    issues.append("label_parse_failed")
                    boxes = []

            image_panel, _ = render_box_image(image, boxes, max_w=max_w, max_h=max_h)
            image.close()

    out_img = output_dir / "viz" / f"{rank:02d}_idx_{row_index:03d}.png"
    make_panel(
        out_path=out_img,
        image_panel=image_panel,
        sample_rank=rank,
        row_index=row_index,
        row=row,
        image_path=image_path,
        label_path=label_path,
        boxes=boxes,
        issues=issues,
    )

    class_count = Counter(int(b["class_id"]) for b in boxes)
    answer_key = str(row.get("answer", "")).strip()
    options = row.get("options", {}) if isinstance(row.get("options", {}), dict) else {}
    answer_value = options.get(answer_key)
    answer_num = None
    try:
        answer_num = int(str(answer_value))
    except Exception:
        pass

    matching_cls_ids: list[int] = []
    if answer_num is not None:
        matching_cls_ids = [cid for cid, cnt in sorted(class_count.items()) if cnt == answer_num]

    return {
        "sample_rank": rank,
        "row_index": row_index,
        "image": str(image_path),
        "label": str(label_path),
        "question": row.get("question"),
        "answer_key": answer_key,
        "answer_value": answer_value,
        "num_boxes": len(boxes),
        "class_histogram": dict(sorted(class_count.items())),
        "matching_class_ids_for_answer_value": matching_cls_ids,
        "issues": issues,
        "viz_path": str(out_img),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "viz").mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with args.input_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if not rows:
        raise RuntimeError(f"No rows found in {args.input_jsonl}")

    k = min(args.sample_size, len(rows))
    rng = random.Random(args.seed)
    sampled_indices = sorted(rng.sample(range(len(rows)), k=k))

    with (args.output_dir / "sampled_indices.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": args.seed,
                "sample_size": k,
                "sampled_indices": sampled_indices,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    report_path = args.output_dir / "report.jsonl"
    with report_path.open("w", encoding="utf-8") as fout:
        for rank, row_idx in enumerate(sampled_indices, start=1):
            result = process_one(
                rank=rank,
                row_index=row_idx,
                row=rows[row_idx],
                output_dir=args.output_dir,
                max_w=args.max_image_width,
                max_h=args.max_image_height,
            )
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"Done. Sampled {k} rows from {len(rows)}.")
    print(f"Indices file: {args.output_dir / 'sampled_indices.json'}")
    print(f"Report: {report_path}")
    print(f"Visualizations: {args.output_dir / 'viz'}")


if __name__ == "__main__":
    main()
