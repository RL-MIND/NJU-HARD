#!/usr/bin/env python3
"""
Visualize task_2_relocate.jsonl (random samples) with only useful bboxes:

- reference_bbox in image_1
- the same track bbox in image_2 and image_3 (if exists)

Track matching follows prompt_code/task_2_relocate.py data logic:
find the best matching (class_id, instance_id) in image_1 label using IoU with reference_bbox,
then query that same track in image_2/image_3 labels.
"""

from __future__ import annotations

import argparse
import json
import random
import warnings
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Randomly visualize task_2_relocate samples with key bboxes only."
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/task_2_relocate.jsonl"),
        help="Path to task_2_relocate.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/check/output/task2_relocate_vis_random10"),
        help="Output dir containing viz/, report.jsonl, sampled_indices.json",
    )
    parser.add_argument("--sample-size", type=int, default=10, help="Random sample size.")
    parser.add_argument("--seed", type=int, default=20260407, help="Random seed.")
    parser.add_argument("--max-image-width", type=int, default=760, help="Image tile max width.")
    parser.add_argument("--max-image-height", type=int, default=560, help="Image tile max height.")
    parser.add_argument("--right-panel-width", type=int, default=920, help="Text panel width.")
    parser.add_argument("--jpeg-quality", type=int, default=88, help="JPEG quality.")
    parser.add_argument(
        "--match-iou-warn-threshold",
        type=float,
        default=0.3,
        help="Warn if best IoU in image_1 is lower than this value.",
    )
    return parser.parse_args()


def derive_label_path(image_path: Path) -> Path:
    return Path(str(image_path).replace("/images/", "/labels/")).with_suffix(".txt")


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


def yolo_to_xyxy(
    cx: float, cy: float, bw: float, bh: float, width: int, height: int
) -> tuple[float, float, float, float]:
    x1 = (cx - bw / 2.0) * width
    y1 = (cy - bh / 2.0) * height
    x2 = (cx + bw / 2.0) * width
    y2 = (cy + bh / 2.0) * height
    return (x1, y1, x2, y2)


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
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
    d = area_a + area_b - inter
    return inter / d if d > 0 else 0.0


def parse_label_rows(label_path: Path, width: int, height: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not label_path.exists():
        return rows
    with label_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            parts = line.strip().split()
            try:
                if len(parts) >= 6:
                    class_id = str(int(float(parts[0])))
                    instance_id = str(int(float(parts[1])))
                    cx, cy, bw, bh = map(float, parts[2:6])
                elif len(parts) == 5:
                    class_id = str(int(float(parts[0])))
                    instance_id = ""
                    cx, cy, bw, bh = map(float, parts[1:5])
                else:
                    continue
            except Exception:
                continue
            box = yolo_to_xyxy(cx, cy, bw, bh, width, height)
            rows.append(
                {
                    "line_idx": line_idx,
                    "class_id": class_id,
                    "instance_id": instance_id,
                    "bbox_xyxy": box,
                }
            )
    return rows


def fit_image(img: Image.Image, max_w: int, max_h: int) -> tuple[Image.Image, float]:
    w, h = img.size
    scale = min(max_w / w, max_h / h, 1.0)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    out = img.convert("RGB").resize((nw, nh), Image.Resampling.BICUBIC)
    return out, scale


def draw_label_box(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, color: tuple[int, int, int]) -> None:
    f = ImageFont.load_default()
    bb = draw.textbbox((x, y), text, font=f)
    draw.rectangle((bb[0] - 3, bb[1] - 2, bb[2] + 3, bb[3] + 2), fill=color)
    draw.text((x, y), text, fill=(255, 255, 255), font=f)


def draw_bbox_scaled(
    image: Image.Image,
    bbox_orig: tuple[int, int, int, int],
    orig_wh: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    label: str,
    strong: bool = False,
) -> None:
    ow, oh = orig_wh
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


def crop_bbox_tile(
    src_rgb: Image.Image,
    bbox: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
    max_side: int = 220,
) -> Image.Image:
    ow, oh = src_rgb.size
    x1, y1, x2, y2 = clamp_bbox(bbox, ow, oh)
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

    crop = src_rgb.crop((cx1, cy1, cx2, cy2)).convert("RGB")
    crop.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
    d = ImageDraw.Draw(crop)
    d.rectangle((0, 0, crop.width - 1, crop.height - 1), outline=color, width=3)
    draw_label_box(d, 6, 6, label, color)
    return crop


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = str(text).split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bb = draw.textbbox((0, 0), cand, font=font)
        if bb[2] - bb[0] <= max_width:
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
) -> int:
    for line in wrap_text(draw, text, font, max_width):
        draw.text((x, y), line, fill=fill, font=font)
        y += 22
    return y


def analyze_row(row: dict[str, Any], iou_warn_th: float) -> dict[str, Any]:
    issues: list[str] = []
    image_paths = {k: Path(str(v)) for k, v in row.items() if k.startswith("image_")}
    image_1 = image_paths.get("image_1")
    image_2 = image_paths.get("image_2")
    image_3 = image_paths.get("image_3")
    ref_bbox_raw = row.get("reference_bbox")
    answer = str(row.get("answer", "")).strip().upper()

    if image_1 is None or image_2 is None or image_3 is None:
        issues.append("missing_image_key")
    if not isinstance(ref_bbox_raw, list) or len(ref_bbox_raw) != 4:
        issues.append("invalid_reference_bbox")

    ref_bbox: tuple[int, int, int, int] | None = None
    if not issues:
        try:
            rb = tuple(int(float(x)) for x in ref_bbox_raw)
            ref_bbox = (min(rb[0], rb[2]), min(rb[1], rb[3]), max(rb[0], rb[2]), max(rb[1], rb[3]))
        except Exception:
            issues.append("reference_bbox_parse_failed")

    track_key: tuple[str, str] | None = None
    best_iou: float | None = None
    match_in_2: tuple[int, int, int, int] | None = None
    match_in_3: tuple[int, int, int, int] | None = None
    match_meta: dict[str, Any] = {}

    if not issues and ref_bbox is not None:
        if not image_1.exists():
            issues.append("missing_image_1")
        else:
            with Image.open(image_1) as im1:
                w1, h1 = im1.size
            lb1 = derive_label_path(image_1)
            rows1 = parse_label_rows(lb1, w1, h1)
            if not rows1:
                issues.append("empty_or_missing_label_1")
            else:
                ref_f = tuple(float(v) for v in ref_bbox)
                best = (-1.0, None)
                for item in rows1:
                    v = iou_xyxy(ref_f, item["bbox_xyxy"])
                    if v > best[0]:
                        best = (v, item)
                best_iou = best[0]
                m = best[1]
                if m is None:
                    issues.append("no_match_in_label_1")
                else:
                    track_key = (m["class_id"], m["instance_id"])
                    match_meta["track_class_id"] = m["class_id"]
                    match_meta["track_instance_id"] = m["instance_id"]
                    match_meta["matched_bbox_in_image_1"] = [round(v, 2) for v in m["bbox_xyxy"]]
                    if best_iou < iou_warn_th:
                        issues.append("low_iou_match_image_1")

    def find_track_bbox(img_path: Path | None) -> tuple[int, int, int, int] | None:
        if img_path is None or track_key is None:
            return None
        if not img_path.exists():
            return None
        with Image.open(img_path) as im:
            w, h = im.size
        rows = parse_label_rows(derive_label_path(img_path), w, h)
        for item in rows:
            if item["class_id"] == track_key[0] and item["instance_id"] == track_key[1]:
                x1, y1, x2, y2 = item["bbox_xyxy"]
                return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
        return None

    if track_key is not None:
        match_in_2 = find_track_bbox(image_2)
        match_in_3 = find_track_bbox(image_3)

    actual_yes = (match_in_2 is None) and (match_in_3 is not None)
    answer_yes = answer == "A"
    consistency = answer_yes == actual_yes

    return {
        "issues": issues,
        "image_paths": image_paths,
        "reference_bbox": ref_bbox,
        "track_key": track_key,
        "best_iou": best_iou,
        "bbox_image_2": match_in_2,
        "bbox_image_3": match_in_3,
        "actual_yes": actual_yes,
        "answer_yes": answer_yes,
        "answer_consistent": consistency,
        "match_meta": match_meta,
    }


def render_row(
    row_idx: int,
    row: dict[str, Any],
    out_path: Path,
    max_image_w: int,
    max_image_h: int,
    right_panel_w: int,
    jpeg_quality: int,
    iou_warn_th: float,
) -> dict[str, Any]:
    analysis = analyze_row(row, iou_warn_th=iou_warn_th)
    issues = list(analysis["issues"])
    question = str(row.get("question", ""))
    options = row.get("options", {}) if isinstance(row.get("options", {}), dict) else {}
    answer = str(row.get("answer", "")).strip().upper()

    image_order = sorted(
        [(int(k.split("_")[1]), k, p) for k, p in analysis["image_paths"].items()],
        key=lambda x: x[0],
    )

    tiles: list[tuple[int, str, Image.Image]] = []
    crop_tiles: list[Image.Image] = []

    for idx_num, key, path in image_order:
        if not path.exists():
            im = Image.new("RGB", (max_image_w, 320), (245, 245, 245))
            d = ImageDraw.Draw(im)
            d.text((12, 12), f"{key} missing", fill=(180, 30, 30), font=ImageFont.load_default())
            tiles.append((idx_num, key, im))
            continue

        src = Image.open(path).convert("RGB")
        ow, oh = src.size
        fitted, scale = fit_image(src, max_w=max_image_w, max_h=max_image_h)

        # Draw only useful bboxes:
        # - reference bbox on image_1
        # - matched track bbox on image_2/image_3
        if key == "image_1" and analysis["reference_bbox"] is not None:
            draw_bbox_scaled(
                fitted,
                analysis["reference_bbox"],
                orig_wh=(ow, oh),
                scale=scale,
                color=(220, 20, 20),
                label="REF",
                strong=True,
            )
            crop_tiles.append(
                crop_bbox_tile(src, analysis["reference_bbox"], "REF (img1)", (220, 20, 20))
            )

        if key == "image_2" and analysis["bbox_image_2"] is not None:
            draw_bbox_scaled(
                fitted,
                analysis["bbox_image_2"],
                orig_wh=(ow, oh),
                scale=scale,
                color=(0, 130, 200),
                label="TRACK@2",
                strong=False,
            )
            crop_tiles.append(
                crop_bbox_tile(src, analysis["bbox_image_2"], "TRACK@2", (0, 130, 200))
            )

        if key == "image_3" and analysis["bbox_image_3"] is not None:
            draw_bbox_scaled(
                fitted,
                analysis["bbox_image_3"],
                orig_wh=(ow, oh),
                scale=scale,
                color=(60, 180, 75),
                label="TRACK@3",
                strong=False,
            )
            crop_tiles.append(
                crop_bbox_tile(src, analysis["bbox_image_3"], "TRACK@3", (60, 180, 75))
            )

        d = ImageDraw.Draw(fitted)
        draw_label_box(d, 8, 8, f"{key} (Image {idx_num})", (35, 35, 35))
        tiles.append((idx_num, key, fitted))
        src.close()

    if not tiles:
        ph = Image.new("RGB", (max_image_w, 320), (245, 245, 245))
        ImageDraw.Draw(ph).text((12, 12), "no image entries", fill=(180, 30, 30), font=ImageFont.load_default())
        tiles = [(0, "none", ph)]

    # layout top image grid
    n = len(tiles)
    cols = 2 if n > 1 else 1
    rows = (n + cols - 1) // cols
    pad = 18
    gap = 14
    col_w = [0] * cols
    row_h = [0] * rows
    for i, (_, _, im) in enumerate(tiles):
        r = i // cols
        c = i % cols
        col_w[c] = max(col_w[c], im.width)
        row_h[r] = max(row_h[r], im.height)
    left_w = sum(col_w) + (cols - 1) * gap
    left_h = sum(row_h) + (rows - 1) * gap

    # layout crop strip under images
    crop_rows: list[list[Image.Image]] = []
    if crop_tiles:
        max_strip_w = max(left_w, 300)
        cur: list[Image.Image] = []
        cur_w = 0
        cg = 10
        for t in crop_tiles:
            need = t.width if not cur else t.width + cg
            if cur and cur_w + need > max_strip_w:
                crop_rows.append(cur)
                cur = [t]
                cur_w = t.width
            else:
                cur.append(t)
                cur_w += need
        if cur:
            crop_rows.append(cur)
    cg = 10
    crop_h = 0
    if crop_rows:
        crop_h = sum(max(im.height for im in rr) for rr in crop_rows) + (len(crop_rows) - 1) * cg + 14

    canvas_w = left_w + right_panel_w + pad * 3
    canvas_h = max(900, left_h + crop_h + pad * 2)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))

    # paste top images
    for i, (_, _, im) in enumerate(tiles):
        r = i // cols
        c = i % cols
        x = pad + sum(col_w[:c]) + c * gap
        y = pad + sum(row_h[:r]) + r * gap
        canvas.paste(im, (x, y))

    # paste crops
    if crop_rows:
        y0 = pad + left_h + 14
        for rr in crop_rows:
            h = max(im.height for im in rr)
            x = pad
            for im in rr:
                canvas.paste(im, (x, y0))
                x += im.width + cg
            y0 += h + cg

    # right panel
    d = ImageDraw.Draw(canvas)
    f = ImageFont.load_default()
    tx = left_w + pad * 2
    ty = pad
    tw = right_panel_w - pad * 2

    status = "OK" if not issues else "ISSUE"
    status_color = (20, 140, 50) if not issues else (190, 40, 40)
    d.text((tx, ty), f"Row {row_idx} [{status}]", fill=status_color, font=f)
    ty += 28

    for _, key, p in image_order:
        ty = draw_wrapped(d, tx, ty, f"{key}: {p}", f, tw, (0, 0, 0))
    ty += 6

    ty = draw_wrapped(d, tx, ty, f"Question: {question}", f, tw, (0, 0, 0))
    ty += 6
    for k in ["A", "B"]:
        if k in options:
            color = (10, 120, 10) if k == answer else (30, 30, 30)
            ty = draw_wrapped(d, tx, ty, f"{k}. {options[k]}", f, tw, color)
    ty += 6

    d.text((tx, ty), f"Reference bbox (img1): {row.get('reference_bbox')}", fill=(220, 20, 20), font=f)
    ty += 24
    d.text((tx, ty), f"Matched track: {analysis['track_key']}", fill=(0, 0, 0), font=f)
    ty += 22
    d.text((tx, ty), f"Best IoU in image_1: {analysis['best_iou']}", fill=(0, 0, 0), font=f)
    ty += 22
    d.text((tx, ty), f"Track bbox in image_2: {analysis['bbox_image_2']}", fill=(0, 130, 200), font=f)
    ty += 22
    d.text((tx, ty), f"Track bbox in image_3: {analysis['bbox_image_3']}", fill=(60, 180, 75), font=f)
    ty += 26

    answer_text = options.get(answer, "")
    d.text((tx, ty), f"Answer: {answer} ({answer_text})", fill=(10, 120, 10), font=f)
    ty += 24
    d.text(
        (tx, ty),
        f"Derived condition (disappear@2 && reappear@3): {analysis['actual_yes']}",
        fill=(0, 0, 0),
        font=f,
    )
    ty += 22
    d.text(
        (tx, ty),
        f"Answer consistent with labels: {analysis['answer_consistent']}",
        fill=(10, 120, 10) if analysis["answer_consistent"] else (190, 40, 40),
        font=f,
    )
    ty += 24

    if issues:
        ty = draw_wrapped(d, tx, ty, f"Issues: {', '.join(issues)}", f, tw, (190, 40, 40))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)

    return {
        "row_index": row_idx,
        "images": {k: str(v) for k, v in analysis["image_paths"].items()},
        "reference_bbox": analysis["reference_bbox"],
        "track_key": analysis["track_key"],
        "best_iou_in_image_1": analysis["best_iou"],
        "bbox_image_2": analysis["bbox_image_2"],
        "bbox_image_3": analysis["bbox_image_3"],
        "actual_yes_from_labels": analysis["actual_yes"],
        "answer_yes": analysis["answer_yes"],
        "answer_consistent": analysis["answer_consistent"],
        "drawn_crop_count": len(crop_tiles),
        "issues": issues,
        "viz_path": str(out_path),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "viz").mkdir(parents=True, exist_ok=True)

    rows: list[tuple[int, str]] = []
    with args.input_jsonl.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                rows.append((i, line.strip()))

    rng = random.Random(args.seed)
    k = min(args.sample_size, len(rows))
    sampled = sorted(rng.sample(rows, k=k), key=lambda x: x[0])
    sampled_indices = [i for i, _ in sampled]

    with (args.output_dir / "sampled_indices.json").open("w", encoding="utf-8") as f:
        json.dump(
            {"seed": args.seed, "sample_size": k, "sampled_indices": sampled_indices},
            f,
            ensure_ascii=False,
            indent=2,
        )

    report_path = args.output_dir / "report.jsonl"
    issue_rows = 0
    with report_path.open("w", encoding="utf-8") as fout:
        for rank, (row_idx, raw) in enumerate(sampled, start=1):
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                rec = {"row_index": row_idx, "issues": ["json_decode_error"], "raw_line": raw}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                issue_rows += 1
                continue

            out_name = f"{rank:02d}_idx_{row_idx:06d}.jpg"
            rec = render_row(
                row_idx=row_idx,
                row=row,
                out_path=args.output_dir / "viz" / out_name,
                max_image_w=args.max_image_width,
                max_image_h=args.max_image_height,
                right_panel_w=args.right_panel_width,
                jpeg_quality=args.jpeg_quality,
                iou_warn_th=args.match_iou_warn_threshold,
            )
            rec["sample_rank"] = rank
            if rec["issues"]:
                issue_rows += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "input_jsonl": str(args.input_jsonl),
        "output_dir": str(args.output_dir),
        "sample_size": k,
        "seed": args.seed,
        "sampled_indices": sampled_indices,
        "issue_rows": issue_rows,
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Done. Sampled {k} rows.")
    print(f"Issue rows: {issue_rows}")
    print(f"Report: {report_path}")
    print(f"Visualizations: {args.output_dir / 'viz'}")


if __name__ == "__main__":
    main()
