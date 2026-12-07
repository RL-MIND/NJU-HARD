#!/usr/bin/env python3
"""
Visualize task4_findit_nearbox.jsonl with clear bbox overlays.

Rules:
- Draw `reference_bbox` on reference image (from question "Image X", default image_1).
- Draw option bboxes A/B/C/D on target image (from question "Image Y", default image_2).
- "not found" options are not drawn.
- Support full processing or random sampling (e.g. random 10 rows).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import warnings
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

IMAGE_KEY_RE = re.compile(r"^image_(\d+)$")
BBOX_TEXT_RE = re.compile(
    r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]"
)
NOT_FOUND_RE = re.compile(r"^\s*not[\s_-]*found\s*$", re.IGNORECASE)

OPTION_COLORS = {
    "A": (230, 25, 75),
    "B": (60, 180, 75),
    "C": (0, 130, 200),
    "D": (245, 130, 48),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize task4 nearbox rows with strong bbox overlays."
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path(
            "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/task4_findit_nearbox.jsonl"
        ),
        help="Path to task4_findit_nearbox.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/data1/yunkai/zhumeiyi/zhumeiyi_drone/check/output/task4_findit_vis"
        ),
        help="Output dir with viz/, report.jsonl, summary.json",
    )
    parser.add_argument(
        "--max-image-width",
        type=int,
        default=900,
        help="Max width for each image tile.",
    )
    parser.add_argument(
        "--max-image-height",
        type=int,
        default=650,
        help="Max height for each image tile.",
    )
    parser.add_argument(
        "--right-panel-width",
        type=int,
        default=980,
        help="Right text panel width.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=88,
        help="JPEG quality of output images.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start row index (for sequential mode).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=-1,
        help="Max rows from start index (for sequential mode). -1 means all.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=0,
        help="If >0, randomly sample this many rows from the selected range.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260407,
        help="Random seed for sampling.",
    )
    parser.add_argument(
        "--append-report",
        action="store_true",
        help="Append to report.jsonl instead of overwrite.",
    )
    parser.add_argument(
        "--skip-existing-viz",
        action="store_true",
        help="Skip rows whose output image already exists.",
    )
    return parser.parse_args()


def parse_bbox_list(value: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = [int(float(v)) for v in value]
    except Exception:
        return None
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)


def parse_bbox_text(value: Any) -> tuple[int, int, int, int] | None:
    if isinstance(value, (list, tuple)):
        return parse_bbox_list(value)
    if not isinstance(value, str):
        return None
    m = BBOX_TEXT_RE.search(value)
    if not m:
        return None
    x1, y1, x2, y2 = [int(v) for v in m.groups()]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)


def is_not_found_text(value: Any) -> bool:
    return isinstance(value, str) and NOT_FOUND_RE.match(value or "") is not None


def parse_option_bbox(value: Any) -> tuple[tuple[int, int, int, int] | None, str]:
    # status in {"bbox", "not_found", "invalid", "empty"}
    if value is None:
        return None, "empty"
    if is_not_found_text(value):
        return None, "not_found"
    bbox = parse_bbox_text(value)
    if bbox is not None:
        return bbox, "bbox"
    return None, "invalid"


def clamp_bbox(b: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = b
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return (x1, y1, x2, y2)


def find_image_paths(row: dict[str, Any]) -> list[tuple[int, str, Path]]:
    out: list[tuple[int, str, Path]] = []
    for k, v in row.items():
        m = IMAGE_KEY_RE.match(k)
        if m:
            out.append((int(m.group(1)), k, Path(str(v))))
    out.sort(key=lambda x: x[0])
    return out


def parse_question_image_indices(question: str) -> tuple[int | None, int | None]:
    nums = [int(x) for x in re.findall(r"Image\s+(\d+)", question or "", flags=re.IGNORECASE)]
    if len(nums) >= 2:
        return nums[0], nums[-1]
    if len(nums) == 1:
        return nums[0], None
    return None, None


def wrap_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int
) -> list[str]:
    words = str(text).split()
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


def fit_image(img: Image.Image, max_w: int, max_h: int) -> tuple[Image.Image, float]:
    w, h = img.size
    scale = min(max_w / w, max_h / h, 1.0)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return img.convert("RGB").resize((nw, nh), Image.Resampling.BICUBIC), scale


def draw_label_box(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int],
) -> None:
    f = ImageFont.load_default()
    bb = draw.textbbox((x, y), text, font=f)
    pad_x = 3
    pad_y = 2
    draw.rectangle(
        (bb[0] - pad_x, bb[1] - pad_y, bb[2] + pad_x, bb[3] + pad_y),
        fill=color,
    )
    draw.text((x, y), text, fill=(255, 255, 255), font=f)


def draw_bbox_scaled(
    image: Image.Image,
    bbox_orig: tuple[int, int, int, int],
    orig_size: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    label: str,
    strong: bool = False,
) -> None:
    ow, oh = orig_size
    x1, y1, x2, y2 = clamp_bbox(bbox_orig, ow, oh)
    sx1 = int(round(x1 * scale))
    sy1 = int(round(y1 * scale))
    sx2 = int(round(x2 * scale))
    sy2 = int(round(y2 * scale))

    sx1 = max(0, min(sx1, image.width - 1))
    sy1 = max(0, min(sy1, image.height - 1))
    sx2 = max(0, min(sx2, image.width - 1))
    sy2 = max(0, min(sy2, image.height - 1))

    d = ImageDraw.Draw(image)
    width = 6 if strong else 4
    for t in range(width):
        d.rectangle((sx1 - t, sy1 - t, sx2 + t, sy2 + t), outline=color, width=1)
    draw_label_box(d, sx1 + 2, max(0, sy1 - 14), label, color)


def draw_tile_title(image: Image.Image, title: str) -> None:
    d = ImageDraw.Draw(image)
    draw_label_box(d, 8, 8, title, (35, 35, 35))


def make_placeholder(msg: str, w: int, h: int = 360) -> Image.Image:
    im = Image.new("RGB", (w, h), (245, 245, 245))
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default()
    y = 12
    for line in msg.split("\n"):
        d.text((12, y), line, fill=(180, 35, 35), font=f)
        y += 22
    return im


def crop_bbox_tile(
    image_orig: Image.Image,
    bbox_orig: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
    max_side: int = 220,
) -> Image.Image:
    ow, oh = image_orig.size
    x1, y1, x2, y2 = clamp_bbox(bbox_orig, ow, oh)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad = int(max(20, 0.5 * max(bw, bh)))
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(ow, x2 + pad)
    cy2 = min(oh, y2 + pad)
    if cx2 <= cx1:
        cx2 = min(ow, cx1 + 1)
    if cy2 <= cy1:
        cy2 = min(oh, cy1 + 1)

    crop = image_orig.crop((cx1, cy1, cx2, cy2)).convert("RGB")
    crop.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)

    d = ImageDraw.Draw(crop)
    # colored frame around crop tile
    d.rectangle((0, 0, crop.width - 1, crop.height - 1), outline=color, width=3)
    draw_label_box(d, 6, 6, label, color)
    return crop


def render_row(
    row_idx: int,
    row: dict[str, Any],
    out_path: Path,
    max_image_w: int,
    max_image_h: int,
    right_panel_w: int,
    jpeg_quality: int,
) -> dict[str, Any]:
    issues: list[str] = []
    question = str(row.get("question", ""))
    options = row.get("options", {}) if isinstance(row.get("options", {}), dict) else {}
    answer = str(row.get("answer", "")).strip()

    ref_bbox = parse_bbox_list(row.get("reference_bbox"))
    if ref_bbox is None:
        issues.append("invalid_reference_bbox")

    ref_img_idx, target_img_idx = parse_question_image_indices(question)
    if ref_img_idx is None:
        ref_img_idx = 1
    if target_img_idx is None:
        target_img_idx = 2

    option_meta: dict[str, dict[str, Any]] = {}
    for k in ["A", "B", "C", "D"]:
        raw_val = options.get(k)
        bbox, status = parse_option_bbox(raw_val)
        option_meta[k] = {"raw": raw_val, "bbox": bbox, "status": status}
        if status == "invalid":
            issues.append(f"invalid_option_{k}_bbox_text")

    img_entries = find_image_paths(row)
    if not img_entries:
        issues.append("no_image_keys")

    tiles: list[tuple[int, str, Image.Image]] = []
    crop_tiles: list[Image.Image] = []
    ref_drawn = False
    opt_drawn: dict[str, bool | None] = {k: False for k in ["A", "B", "C", "D"]}

    for img_idx, img_key, img_path in img_entries:
        if not img_path.exists():
            issues.append(f"missing_{img_key}")
            tiles.append((img_idx, img_key, make_placeholder(f"{img_key}\nmissing image", max_image_w)))
            continue

        try:
            src = Image.open(img_path)
            src_rgb = src.convert("RGB")
            src.close()
            ow, oh = src_rgb.size
            fitted, scale = fit_image(src_rgb, max_w=max_image_w, max_h=max_image_h)
        except Exception:
            issues.append(f"open_failed_{img_key}")
            tiles.append((img_idx, img_key, make_placeholder(f"{img_key}\nopen failed", max_image_w)))
            continue

        if img_idx == ref_img_idx and ref_bbox is not None:
            draw_bbox_scaled(
                fitted,
                ref_bbox,
                orig_size=(ow, oh),
                scale=scale,
                color=(220, 20, 20),
                label="REF",
                strong=True,
            )
            ref_drawn = True
            crop_tiles.append(
                crop_bbox_tile(src_rgb, ref_bbox, label=f"REF (Image {img_idx})", color=(220, 20, 20))
            )

        if img_idx == target_img_idx:
            for opt_key in ["A", "B", "C", "D"]:
                status = option_meta[opt_key]["status"]
                b = option_meta[opt_key]["bbox"]
                if status == "not_found":
                    opt_drawn[opt_key] = None
                    continue
                if b is None:
                    continue
                draw_bbox_scaled(
                    fitted,
                    b,
                    orig_size=(ow, oh),
                    scale=scale,
                    color=OPTION_COLORS[opt_key],
                    label=f"{opt_key}" + ("*" if opt_key == answer else ""),
                    strong=(opt_key == answer),
                )
                opt_drawn[opt_key] = True
                crop_tiles.append(
                    crop_bbox_tile(
                        src_rgb,
                        b,
                        label=f"{opt_key}" + ("*" if opt_key == answer else ""),
                        color=OPTION_COLORS[opt_key],
                    )
                )

        draw_tile_title(fitted, f"{img_key} (Image {img_idx})")
        tiles.append((img_idx, img_key, fitted))

    if ref_bbox is not None and not ref_drawn:
        issues.append("reference_bbox_not_drawn")

    for k in ["A", "B", "C", "D"]:
        if option_meta[k]["status"] == "bbox" and not opt_drawn[k]:
            issues.append(f"option_bbox_{k}_not_drawn")

    if not tiles:
        tiles = [(0, "none", make_placeholder("no image entries", max_image_w))]

    tiles.sort(key=lambda x: x[0])
    n = len(tiles)
    cols = 2 if n > 1 else 1
    rows = math.ceil(n / cols)
    gap = 14
    pad = 18

    col_widths = [0] * cols
    row_heights = [0] * rows
    for i, (_, _, im) in enumerate(tiles):
        r = i // cols
        c = i % cols
        col_widths[c] = max(col_widths[c], im.width)
        row_heights[r] = max(row_heights[r], im.height)

    left_w = sum(col_widths) + (cols - 1) * gap
    left_h = sum(row_heights) + (rows - 1) * gap

    # pack crop tiles under the image grid
    crop_rows: list[list[Image.Image]] = []
    if crop_tiles:
        max_strip_w = max(left_w, 200)
        cur_row: list[Image.Image] = []
        cur_w = 0
        crop_gap = 10
        for tile in crop_tiles:
            need = tile.width if not cur_row else tile.width + crop_gap
            if cur_row and cur_w + need > max_strip_w:
                crop_rows.append(cur_row)
                cur_row = [tile]
                cur_w = tile.width
            else:
                cur_row.append(tile)
                cur_w += need
        if cur_row:
            crop_rows.append(cur_row)
    crop_gap = 10
    crop_strip_h = 0
    if crop_rows:
        crop_strip_h = sum(max(im.height for im in row) for row in crop_rows) + crop_gap * (len(crop_rows) - 1) + 14

    canvas_w = left_w + right_panel_w + pad * 3
    canvas_h = max(left_h + crop_strip_h + pad * 2, 900)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))

    for i, (_, _, im) in enumerate(tiles):
        r = i // cols
        c = i % cols
        x = pad + sum(col_widths[:c]) + c * gap
        y = pad + sum(row_heights[:r]) + r * gap
        canvas.paste(im, (x, y))

    # paste bbox crops below
    if crop_rows:
        base_y = pad + left_h + 14
        for crop_row in crop_rows:
            row_h = max(im.height for im in crop_row)
            x = pad
            for im in crop_row:
                canvas.paste(im, (x, base_y))
                x += im.width + crop_gap
            base_y += row_h + crop_gap

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    tx = left_w + pad * 2
    ty = pad
    max_text_w = right_panel_w - pad * 2

    status = "OK" if not issues else "ISSUE"
    status_color = (20, 140, 50) if not issues else (190, 40, 40)
    draw.text((tx, ty), f"Row {row_idx} [{status}]", fill=status_color, font=font)
    ty += 28

    for img_idx, img_key, img_path in img_entries:
        ty = draw_wrapped(
            draw,
            tx,
            ty,
            f"{img_key} (Image {img_idx}): {img_path}",
            font,
            max_text_w,
            (0, 0, 0),
        )
    ty += 6

    ty = draw_wrapped(draw, tx, ty, f"Question: {question}", font, max_text_w, (0, 0, 0))
    ty += 8

    draw.text(
        (tx, ty),
        f"REF on Image {ref_img_idx}: {row.get('reference_bbox')}",
        fill=(220, 20, 20),
        font=font,
    )
    ty += 24

    for k in ["A", "B", "C", "D"]:
        val = option_meta[k]["raw"]
        status = option_meta[k]["status"]
        label = f"{k}" + ("*" if k == answer else "")
        if status == "not_found":
            val = f"{val} (bbox ignored)"
        ty = draw_wrapped(
            draw,
            tx,
            ty,
            f"{label} on Image {target_img_idx}: {val}",
            font,
            max_text_w,
            OPTION_COLORS[k],
        )

    answer_text = options.get(answer, "")
    ty += 6
    draw.text((tx, ty), f"Answer: {answer} ({answer_text})", fill=(10, 120, 10), font=font)
    ty += 24

    if issues:
        draw_wrapped(
            draw,
            tx,
            ty,
            f"Issues: {', '.join(issues)}",
            font,
            max_text_w,
            (190, 40, 40),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)

    return {
        "row_index": row_idx,
        "images": {k: str(v) for _, k, v in img_entries},
        "ref_image_index": ref_img_idx,
        "target_image_index": target_img_idx,
        "question": question,
        "answer": answer,
        "drawn_reference_bbox": ref_drawn,
        "drawn_option_bbox": {k: opt_drawn[k] for k in ["A", "B", "C", "D"]},
        "crop_count": len(crop_tiles),
        "issues": issues,
        "viz_path": str(out_path),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "viz").mkdir(parents=True, exist_ok=True)

    all_rows: list[tuple[int, str]] = []
    with args.input_jsonl.open("r", encoding="utf-8") as fin:
        for i, line in enumerate(fin):
            if line.strip():
                all_rows.append((i, line.strip()))

    window = [x for x in all_rows if x[0] >= args.start_index]
    if args.max_rows >= 0:
        window = window[: args.max_rows]

    sampled_indices: list[int] | None = None
    if args.sample_size > 0:
        rng = random.Random(args.seed)
        k = min(args.sample_size, len(window))
        picked = rng.sample(window, k=k)
        selected = sorted(picked, key=lambda x: x[0])
        sampled_indices = [idx for idx, _ in selected]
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
    else:
        selected = window

    report_path = args.output_dir / "report.jsonl"
    report_mode = "a" if args.append_report else "w"
    processed = 0
    skipped = 0
    issue_rows = 0
    bad_json_rows = 0

    with report_path.open(report_mode, encoding="utf-8") as fout:
        for rank, (row_idx, raw) in enumerate(selected, start=1):
            if args.sample_size > 0:
                out_name = f"{rank:02d}_idx_{row_idx:06d}.jpg"
            else:
                out_name = f"{row_idx:06d}.jpg"
            out_path = args.output_dir / "viz" / out_name

            if args.skip_existing_viz and out_path.exists():
                skipped += 1
                continue

            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                bad_json_rows += 1
                rec = {"row_index": row_idx, "issues": ["json_decode_error"], "raw_line": raw}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                processed += 1
                issue_rows += 1
                continue

            rec = render_row(
                row_idx=row_idx,
                row=row,
                out_path=out_path,
                max_image_w=args.max_image_width,
                max_image_h=args.max_image_height,
                right_panel_w=args.right_panel_width,
                jpeg_quality=args.jpeg_quality,
            )
            if args.sample_size > 0:
                rec["sample_rank"] = rank
            if rec["issues"]:
                issue_rows += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            processed += 1

    summary = {
        "input_jsonl": str(args.input_jsonl),
        "output_dir": str(args.output_dir),
        "start_index": args.start_index,
        "max_rows": args.max_rows,
        "sample_size": args.sample_size,
        "seed": args.seed,
        "selected_rows": len(selected),
        "processed_rows": processed,
        "skipped_rows": skipped,
        "issue_rows": issue_rows,
        "bad_json_rows": bad_json_rows,
    }
    if sampled_indices is not None:
        summary["sampled_indices"] = sampled_indices

    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Done. Selected {len(selected)} rows, processed {processed}, skipped {skipped}.")
    print(f"Issue rows: {issue_rows}, bad_json_rows: {bad_json_rows}")
    if sampled_indices is not None:
        print(f"Sampled indices: {sampled_indices}")
    print(f"Report: {report_path}")
    print(f"Visualizations: {args.output_dir / 'viz'}")


if __name__ == "__main__":
    main()
