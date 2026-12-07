#!/usr/bin/env python3
"""
Validate and visualize all rows in spatial_relation_questions.jsonl.

For each row:
1) Read the corresponding image.
2) Resize image to easier-to-open resolution.
3) Render a side-by-side panel:
   - left: resized image
   - right: question + options + answer + metadata
4) Write report.jsonl with per-row status.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize spatial relation questions with side text panel."
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path(
            "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/spatial_relation_questions.jsonl"
        ),
        help="Path to spatial relation JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/data1/yunkai/zhumeiyi/zhumeiyi_drone/check/output/spatial_relation_vis_all"
        ),
        help="Output directory containing viz/ and report.jsonl.",
    )
    parser.add_argument(
        "--max-image-width",
        type=int,
        default=1280,
        help="Max width of image panel.",
    )
    parser.add_argument(
        "--max-image-height",
        type=int,
        default=960,
        help="Max height of image panel.",
    )
    parser.add_argument(
        "--right-panel-width",
        type=int,
        default=900,
        help="Width of text panel.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=85,
        help="JPEG quality for visualization images.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start row index (0-based, inclusive).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=-1,
        help="Max rows to process from start-index. -1 means until file end.",
    )
    parser.add_argument(
        "--append-report",
        action="store_true",
        help="Append to existing report.jsonl instead of overwriting.",
    )
    parser.add_argument(
        "--skip-existing-viz",
        action="store_true",
        help="Skip rows whose viz image already exists.",
    )
    return parser.parse_args()


def wrap_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int
) -> list[str]:
    words = str(text).split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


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
    for line in wrap_text(draw, text, font, max_width=max_width):
        draw.text((x, y), line, fill=fill, font=font)
        y += line_gap
    return y


def resize_for_display(image: Image.Image, max_w: int, max_h: int) -> Image.Image:
    src_w, src_h = image.size
    scale = min(max_w / src_w, max_h / src_h, 1.0)
    dst_w = max(1, int(round(src_w * scale)))
    dst_h = max(1, int(round(src_h * scale)))
    return image.convert("RGB").resize((dst_w, dst_h), Image.Resampling.BICUBIC)


def render_panel(
    out_path: Path,
    left_image: Image.Image,
    row_idx: int,
    row: dict[str, Any],
    issues: list[str],
    right_panel_width: int,
    jpeg_quality: int,
) -> None:
    pad = 20
    min_h = 760
    canvas_h = max(min_h, left_image.height + 2 * pad)
    canvas_w = left_image.width + right_panel_width + 3 * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    canvas.paste(left_image, (pad, pad))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    x = left_image.width + 2 * pad
    y = pad
    max_text_w = right_panel_width - 2 * pad

    status = "OK" if not issues else "ISSUE"
    status_color = (20, 140, 50) if not issues else (190, 40, 40)
    draw.text((x, y), f"Row {row_idx} [{status}]", fill=status_color, font=font)
    y += 28

    image_path = str(row.get("image", ""))
    y = draw_wrapped(draw, x, y, f"Image: {image_path}", font, max_text_w, (0, 0, 0))
    y += 6

    question = str(row.get("question", ""))
    y = draw_wrapped(draw, x, y, f"Question: {question}", font, max_text_w, (0, 0, 0))
    y += 8

    options = row.get("options", {})
    answer_key = str(row.get("answer", "")).strip()
    for key in ["A", "B", "C", "D"]:
        if not isinstance(options, dict) or key not in options:
            continue
        fill = (10, 120, 10) if key == answer_key else (30, 30, 30)
        y = draw_wrapped(draw, x, y, f"{key}. {options[key]}", font, max_text_w, fill)

    answer_text = ""
    if isinstance(options, dict):
        answer_text = str(options.get(answer_key, ""))
    y += 6
    draw.text((x, y), f"Answer: {answer_key} ({answer_text})", fill=(10, 120, 10), font=font)
    y += 26

    if issues:
        draw_wrapped(
            draw,
            x,
            y,
            f"Issues: {', '.join(issues)}",
            font,
            max_text_w,
            (190, 40, 40),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)


def process_row(
    row_idx: int,
    row: dict[str, Any],
    output_dir: Path,
    max_image_w: int,
    max_image_h: int,
    right_panel_width: int,
    jpeg_quality: int,
) -> dict[str, Any]:
    image_path = Path(str(row.get("image", "")))
    issues: list[str] = []

    if not image_path.exists():
        issues.append("missing_image")
        left_image = Image.new("RGB", (max_image_w, max_image_h), (245, 245, 245))
    else:
        try:
            image = Image.open(image_path)
            left_image = resize_for_display(image, max_w=max_image_w, max_h=max_image_h)
            image.close()
        except Exception:
            issues.append("image_open_failed")
            left_image = Image.new("RGB", (max_image_w, max_image_h), (245, 245, 245))

    if "question" not in row:
        issues.append("missing_question")
    if "options" not in row:
        issues.append("missing_options")
    if "answer" not in row:
        issues.append("missing_answer")

    out_img = output_dir / "viz" / f"{row_idx:06d}.jpg"
    render_panel(
        out_path=out_img,
        left_image=left_image,
        row_idx=row_idx,
        row=row,
        issues=issues,
        right_panel_width=right_panel_width,
        jpeg_quality=jpeg_quality,
    )

    return {
        "row_index": row_idx,
        "image": str(image_path),
        "question": row.get("question"),
        "answer": row.get("answer"),
        "issues": issues,
        "viz_path": str(out_img),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "viz").mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0
    bad_json = 0
    issue_rows = 0
    report_path = args.output_dir / "report.jsonl"
    report_mode = "a" if args.append_report else "w"
    limit_rows = None if args.max_rows < 0 else args.max_rows

    with args.input_jsonl.open("r", encoding="utf-8") as fin, report_path.open(
        report_mode, encoding="utf-8"
    ) as fout:
        for row_idx, line in enumerate(fin):
            if row_idx < args.start_index:
                continue
            if limit_rows is not None and processed >= limit_rows:
                break
            line = line.strip()
            if not line:
                continue

            out_img = args.output_dir / "viz" / f"{row_idx:06d}.jpg"
            if args.skip_existing_viz and out_img.exists():
                skipped += 1
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                rec = {
                    "row_index": row_idx,
                    "issues": ["json_decode_error"],
                    "raw_line": line,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                processed += 1
                issue_rows += 1
                continue

            result = process_row(
                row_idx=row_idx,
                row=row,
                output_dir=args.output_dir,
                max_image_w=args.max_image_width,
                max_image_h=args.max_image_height,
                right_panel_width=args.right_panel_width,
                jpeg_quality=args.jpeg_quality,
            )
            if result["issues"]:
                issue_rows += 1
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            processed += 1

    summary = {
        "input_jsonl": str(args.input_jsonl),
        "output_dir": str(args.output_dir),
        "start_index": args.start_index,
        "max_rows": args.max_rows,
        "processed_rows": processed,
        "skipped_rows": skipped,
        "bad_json_rows": bad_json,
        "issue_rows": issue_rows,
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Done. Processed {processed} rows. Skipped {skipped} rows.")
    print(f"Issue rows: {issue_rows}, bad_json_rows: {bad_json}")
    print(f"Report: {report_path}")
    print(f"Visualizations: {args.output_dir / 'viz'}")


if __name__ == "__main__":
    main()
