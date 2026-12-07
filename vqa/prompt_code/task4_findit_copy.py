#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build two-image target re-discovery multiple-choice samples from tracked YOLO labels."""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jp2"}
CLASS_NAME_MAP = {
    "0": "pedestrian",
    "2": "car",
    "5": "bus",
    "7": "truck",
}
QUESTION_TEMPLATE = (
    "The reference {class_name} in Image 1 is the object within bounding box [{xmin}, {ymin}, {xmax}, {ymax}]. "
    "Where is the same target in Image 2?"
)
DEFAULT_OUTPUT = "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/task4_findit_nearbox.jsonl"


def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def reset_output_file(output_path: Path) -> None:
    ensure_dir(output_path)
    with open(output_path, "w", encoding="utf-8"):
        pass


def append_jsonl(records: List[Dict[str, Any]], output_path: Path) -> None:
    ensure_dir(output_path)
    with open(output_path, "a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def find_image_for_stem(image_dir: Path, stem: str) -> Path:
    for ext in sorted(IMAGE_EXTS):
        candidate = image_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No image found for stem {stem} in {image_dir}")


def bbox_from_yolo(cx: float, cy: float, box_w: float, box_h: float, width: int, height: int) -> Optional[List[int]]:
    xmin = max(0, int(round((cx - box_w / 2) * width)))
    ymin = max(0, int(round((cy - box_h / 2) * height)))
    xmax = min(width - 1, int(round((cx + box_w / 2) * width)))
    ymax = min(height - 1, int(round((cy + box_h / 2) * height)))
    if xmax <= xmin or ymax <= ymin:
        return None
    return [xmin, ymin, xmax, ymax]


def split_contiguous_segments(frame_indices: List[int]) -> List[Tuple[int, int]]:
    if not frame_indices:
        return []
    segments = []
    start = prev = frame_indices[0]
    for frame_idx in frame_indices[1:]:
        if frame_idx == prev + 1:
            prev = frame_idx
            continue
        segments.append((start, prev))
        start = prev = frame_idx
    segments.append((start, prev))
    return segments


def bbox_iou(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def bbox_top_left_distance(box_a: List[int], box_b: List[int]) -> float:
    return math.hypot(box_a[0] - box_b[0], box_a[1] - box_b[1])


def bbox_to_option_value(bbox: List[int]) -> str:
    return f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]"


def bbox_center_distance(box_a: List[int], box_b: List[int]) -> float:
    ax = (box_a[0] + box_a[2]) / 2.0
    ay = (box_a[1] + box_a[3]) / 2.0
    bx = (box_b[0] + box_b[2]) / 2.0
    by = (box_b[1] + box_b[3]) / 2.0
    return math.hypot(ax - bx, ay - by)


def pick_txt_distractors(
    reference_bbox: List[int],
    frame_box_list: List[List[int]],
    excluded_boxes: List[List[int]],
    count: int,
) -> List[List[int]]:
    if count <= 0:
        return []

    excluded = {tuple(box) for box in excluded_boxes}
    candidates: List[List[int]] = []
    seen = set()
    for box in frame_box_list:
        key = tuple(box)
        if key in seen or key in excluded:
            continue
        seen.add(key)
        candidates.append(box)

    if not candidates:
        return []

    ranked = sorted(
        ((bbox_center_distance(reference_bbox, box), box) for box in candidates),
        key=lambda item: item[0],
    )
    return [box for _, box in ranked[:count]]


def generate_distractor_boxes(
    reference_bbox: List[int],
    template_bbox: List[int],
    image_width: int,
    image_height: int,
    avoid_boxes: List[List[int]],
    count: int,
    rng: random.Random,
) -> List[List[int]]:
    ref_x1, ref_y1, _, _ = reference_bbox
    temp_x1, temp_y1, temp_x2, temp_y2 = template_bbox
    box_w = temp_x2 - temp_x1
    box_h = temp_y2 - temp_y1
    target_distance = bbox_top_left_distance(reference_bbox, template_bbox)

    if target_distance < 1:
        target_distance = max(box_w, box_h, 20)

    distractors: List[List[int]] = []
    attempts = 0
    max_attempts = 4000

    while len(distractors) < count and attempts < max_attempts:
        attempts += 1
        angle = rng.uniform(0, 2 * math.pi)
        dist_scale = rng.uniform(0.85, 1.15)
        distance = max(1.0, target_distance * dist_scale)

        cand_x1 = int(round(ref_x1 + math.cos(angle) * distance))
        cand_y1 = int(round(ref_y1 + math.sin(angle) * distance))
        cand_x2 = cand_x1 + box_w
        cand_y2 = cand_y1 + box_h

        if cand_x1 < 0 or cand_y1 < 0 or cand_x2 >= image_width or cand_y2 >= image_height:
            continue

        candidate = [cand_x1, cand_y1, cand_x2, cand_y2]
        if bbox_iou(candidate, template_bbox) > 0.2:
            continue
        if any(bbox_iou(candidate, box) > 0.2 for box in avoid_boxes):
            continue
        if any(bbox_iou(candidate, box) > 0.2 for box in distractors):
            continue
        distractors.append(candidate)

    if len(distractors) < count:
        raise ValueError("Failed to generate enough distractor boxes")
    return distractors


def choose_gap_midpoint(start_frame: int, end_frame: int) -> int:
    frame_idx = (start_frame + end_frame) // 2
    if frame_idx <= start_frame:
        frame_idx = start_frame + 1
    if frame_idx >= end_frame:
        frame_idx = end_frame - 1
    return frame_idx


def build_sequence_samples(image_dir: Path, label_dir: Path, rng: random.Random) -> List[Dict[str, Any]]:
    label_files = sorted(label_dir.glob("*.txt"))
    if not label_files:
        return []

    first_image = find_image_for_stem(image_dir, label_files[0].stem)
    with Image.open(first_image) as img:
        image_width, image_height = img.size

    frame_paths: Dict[int, Path] = {}
    frame_boxes: Dict[int, List[List[int]]] = defaultdict(list)
    tracks: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    for frame_idx, label_path in enumerate(label_files):
        image_path = find_image_for_stem(image_dir, label_path.stem)
        frame_paths[frame_idx] = image_path
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 6:
                continue
            class_id, instance_id, cx, cy, box_w, box_h = parts
            try:
                cx = float(cx)
                cy = float(cy)
                box_w = float(box_w)
                box_h = float(box_h)
            except ValueError:
                continue

            bbox = bbox_from_yolo(cx=cx, cy=cy, box_w=box_w, box_h=box_h, width=image_width, height=image_height)
            if bbox is None:
                continue
            frame_boxes[frame_idx].append(bbox)
            tracks[(class_id, instance_id)].append(
                {
                    "frame_idx": frame_idx,
                    "bbox": bbox,
                    "image_path": image_path,
                }
            )

    samples: List[Dict[str, Any]] = []

    for (class_id, instance_id), entries in tracks.items():
        if len(entries) < 3:
            continue

        gaps = []
        for idx in range(len(entries) - 1):
            before = entries[idx]
            after = entries[idx + 1]
            gap = after["frame_idx"] - before["frame_idx"]
            if gap > 1:
                gaps.append((gap, before, after))
        if not gaps:
            continue

        gaps.sort(key=lambda item: item[0], reverse=True)
        selected_gap = gaps[0]
        gap_size, before, after = selected_gap
        frame_1 = before["frame_idx"]
        frame_2_negative = choose_gap_midpoint(frame_1, after["frame_idx"])
        frame_2_positive = after["frame_idx"]

        class_name = CLASS_NAME_MAP.get(class_id, f"class-{class_id}")
        reference_bbox = before["bbox"]
        correct_positive_bbox = after["bbox"]

        positive_avoid_boxes = frame_boxes[frame_2_positive] + [reference_bbox]
        negative_avoid_boxes = frame_boxes[frame_2_negative] + [reference_bbox]

        positive_distractors = pick_txt_distractors(
            reference_bbox=reference_bbox,
            frame_box_list=frame_boxes[frame_2_positive],
            excluded_boxes=[correct_positive_bbox],
            count=2,
        )
        if len(positive_distractors) < 2:
            try:
                generated = generate_distractor_boxes(
                    reference_bbox=reference_bbox,
                    template_bbox=correct_positive_bbox,
                    image_width=image_width,
                    image_height=image_height,
                    avoid_boxes=positive_avoid_boxes + positive_distractors + [correct_positive_bbox],
                    count=2 - len(positive_distractors),
                    rng=random.Random(f"{rng.random()}:{image_dir}:{instance_id}:pos"),
                )
                positive_distractors.extend(generated)
            except ValueError:
                continue

        negative_distractors = pick_txt_distractors(
            reference_bbox=reference_bbox,
            frame_box_list=frame_boxes[frame_2_negative],
            excluded_boxes=[],
            count=3,
        )
        if len(negative_distractors) < 3:
            try:
                generated = generate_distractor_boxes(
                    reference_bbox=reference_bbox,
                    template_bbox=correct_positive_bbox,
                    image_width=image_width,
                    image_height=image_height,
                    avoid_boxes=negative_avoid_boxes + negative_distractors,
                    count=3 - len(negative_distractors),
                    rng=random.Random(f"{rng.random()}:{image_dir}:{instance_id}:neg"),
                )
                negative_distractors.extend(generated)
            except ValueError:
                continue

        positive_values = [
            bbox_to_option_value(correct_positive_bbox),
            bbox_to_option_value(positive_distractors[0]),
            bbox_to_option_value(positive_distractors[1]),
            "not found",
        ]
        positive_rng = random.Random(f"{image_dir}:{instance_id}:{frame_1}:{frame_2_positive}:pos-options")
        positive_rng.shuffle(positive_values)
        positive_options = {key: value for key, value in zip(("A", "B", "C", "D"), positive_values)}
        positive_answer = next(key for key, value in positive_options.items() if value == bbox_to_option_value(correct_positive_bbox))

        negative_values = [
            "not found",
            bbox_to_option_value(negative_distractors[0]),
            bbox_to_option_value(negative_distractors[1]),
            bbox_to_option_value(negative_distractors[2]),
        ]
        negative_rng = random.Random(f"{image_dir}:{instance_id}:{frame_1}:{frame_2_negative}:neg-options")
        negative_rng.shuffle(negative_values)
        negative_options = {key: value for key, value in zip(("A", "B", "C", "D"), negative_values)}
        negative_answer = next(key for key, value in negative_options.items() if value == "not found")

        question = QUESTION_TEMPLATE.format(
            class_name=class_name,
            xmin=reference_bbox[0],
            ymin=reference_bbox[1],
            xmax=reference_bbox[2],
            ymax=reference_bbox[3],
        )

        samples.extend(
            [
                {
                    "image_1": str(frame_paths[frame_1]),
                    "image_2": str(frame_paths[frame_2_positive]),
                    "reference_bbox": reference_bbox,
                    "question": question,
                    "options": positive_options,
                    "answer": positive_answer,
                },
                {
                    "image_1": str(frame_paths[frame_1]),
                    "image_2": str(frame_paths[frame_2_negative]),
                    "reference_bbox": reference_bbox,
                    "question": question,
                    "options": negative_options,
                    "answer": negative_answer,
                },
            ]
        )

    return samples


def collect_all_samples(dataset_root: Path, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    all_samples: List[Dict[str, Any]] = []

    for dataset_dir in sorted([x for x in dataset_root.iterdir() if x.is_dir()]):
        image_root = dataset_dir / "images"
        label_root = dataset_dir / "labels"
        if not image_root.exists() or not label_root.exists():
            continue

        subsets = sorted(
            [x.name for x in image_root.iterdir() if x.is_dir() and (label_root / x.name).exists()],
            key=lambda name: int(name),
        )

        for subset in subsets:
            image_dir = image_root / subset
            label_dir = label_root / subset
            subset_rng = random.Random(f"{seed}:{dataset_dir.name}:{subset}")
            subset_samples = build_sequence_samples(image_dir=image_dir, label_dir=label_dir, rng=subset_rng)
            all_samples.extend(subset_samples)

    rng.shuffle(all_samples)
    return all_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Build two-image target rediscovery multiple-choice samples.")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset",
        help="Dataset root containing dataset folders with images/labels subdirectories.",
    )
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output JSONL path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling and option shuffling.")
    parser.add_argument("--limit", type=int, default=0, help="Optionally limit the number of output records.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the output file before writing.")
    parser.add_argument("--dry_run", action="store_true", help="Only print sample records and exit.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    samples = collect_all_samples(dataset_root=dataset_root, seed=args.seed)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    print(f"[INFO] Built {len(samples)} find-it QA records.")
    if args.dry_run:
        for sample in samples[:5]:
            print(sample)
        print("[DONE] Dry run only. No file written.")
        return

    output_path = Path(args.output)
    if args.overwrite:
        reset_output_file(output_path)
    else:
        ensure_dir(output_path)

    append_jsonl(samples, output_path)
    print(f"[DONE] Wrote {len(samples)} records to {output_path}")


if __name__ == "__main__":
    main()
