#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build three-frame relocate/re-discovery VQA samples from tracked YOLO labels."""

import argparse
import json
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
    "Does this target disappear in Image 2 and reappear in Image 3?"
)
DEFAULT_OUTPUT = "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/task_2_relocate.jsonl"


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


def build_sequence_samples(image_dir: Path, label_dir: Path, rng: random.Random) -> List[Dict[str, Any]]:
    label_files = sorted(label_dir.glob("*.txt"))
    if not label_files:
        return []

    first_image = find_image_for_stem(image_dir, label_files[0].stem)
    with Image.open(first_image) as img:
        width, height = img.size

    frame_paths: Dict[int, Path] = {}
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
            bbox = bbox_from_yolo(cx=cx, cy=cy, box_w=box_w, box_h=box_h, width=width, height=height)
            if bbox is None:
                continue
            tracks[(class_id, instance_id)].append(
                {
                    "frame_idx": frame_idx,
                    "bbox": bbox,
                    "image_path": image_path,
                }
            )

    track_meta = {}
    for key, entries in tracks.items():
        frames = [entry["frame_idx"] for entry in entries]
        track_meta[key] = {
            "frames": frames,
            "frame_set": set(frames),
            "segments": split_contiguous_segments(frames),
        }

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
        chosen_gap = None
        chosen_negative = None

        for _, before, after in gaps:
            frame1 = before["frame_idx"]
            frame3 = after["frame_idx"]
            frame2 = (frame1 + frame3) // 2
            if frame2 <= frame1 or frame2 >= frame3:
                continue

            candidates_same_class = []
            candidates_any_class = []
            for other_key, other_entries in tracks.items():
                if other_key == (class_id, instance_id):
                    continue
                meta = track_meta[other_key]
                has_covering_segment = any(start <= frame1 and end >= frame3 for start, end in meta["segments"])
                if not has_covering_segment:
                    continue

                before_entry = next((item for item in other_entries if item["frame_idx"] == frame1), None)
                if before_entry is None:
                    continue
                candidate = {
                    "class_id": other_key[0],
                    "instance_id": other_key[1],
                    "entry": before_entry,
                }
                candidates_any_class.append(candidate)
                if other_key[0] == class_id:
                    candidates_same_class.append(candidate)

            negative_candidates = candidates_same_class or candidates_any_class
            if not negative_candidates:
                continue

            chosen_gap = (frame1, frame2, frame3, before, after)
            chosen_negative = rng.choice(negative_candidates)
            break

        if chosen_gap is None or chosen_negative is None:
            continue

        frame1, frame2, frame3, before, after = chosen_gap
        positive_class_name = CLASS_NAME_MAP.get(class_id, f"class-{class_id}")
        negative_class_name = CLASS_NAME_MAP.get(chosen_negative["class_id"], f"class-{chosen_negative['class_id']}")

        samples.extend(
            [
                {
                    "image_1": str(frame_paths[frame1]),
                    "image_2": str(frame_paths[frame2]),
                    "image_3": str(frame_paths[frame3]),
                    "reference_bbox": before["bbox"],
                    "question": QUESTION_TEMPLATE.format(
                        class_name=positive_class_name,
                        xmin=before["bbox"][0],
                        ymin=before["bbox"][1],
                        xmax=before["bbox"][2],
                        ymax=before["bbox"][3],
                    ),
                    "options": {"A": "yes", "B": "no"},
                    "answer": "A",
                },
                {
                    "image_1": str(frame_paths[frame1]),
                    "image_2": str(frame_paths[frame2]),
                    "image_3": str(frame_paths[frame3]),
                    "reference_bbox": chosen_negative["entry"]["bbox"],
                    "question": QUESTION_TEMPLATE.format(
                        class_name=negative_class_name,
                        xmin=chosen_negative["entry"]["bbox"][0],
                        ymin=chosen_negative["entry"]["bbox"][1],
                        xmax=chosen_negative["entry"]["bbox"][2],
                        ymax=chosen_negative["entry"]["bbox"][3],
                    ),
                    "options": {"A": "yes", "B": "no"},
                    "answer": "B",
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
    parser = argparse.ArgumentParser(description="Build three-frame relocate/re-discovery VQA samples.")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset",
        help="Dataset root containing dataset folders with images/labels subdirectories.",
    )
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output JSONL path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for selecting negative tracks and final shuffle.")
    parser.add_argument("--limit", type=int, default=0, help="Optionally limit the number of output records.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the output file before writing.")
    parser.add_argument("--dry_run", action="store_true", help="Only print summary statistics and exit.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    samples = collect_all_samples(dataset_root=dataset_root, seed=args.seed)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    print(f"[INFO] Built {len(samples)} relocate QA records.")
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
