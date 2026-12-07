#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate object classification questions from YOLO labels for selected drone images."""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    "Determine the category of the main object within the given reference bounding box in the image. "
    "Image resolution: {width} x {height}. Bounding box: [{xmin}, {ymin}, {xmax}, {ymax}]."
)
DEFAULT_OUTPUT = "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/classification_questions.jsonl"

DATASET_SPECS = [
    {
        "dataset": "NJU-xianlin",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/NJU-xianlin"),
        "subsets": ["1", "2", "3", "4", "5", "6"],
    },
    {
        "dataset": "UAV-BASE-13",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/UAV-BASE-13"),
        "subsets": ["3", "4", "5", "6"],
    },
    {
        "dataset": "UAV-BASE-14",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/UAV-BASE-14"),
        "subsets": ["2", "3", "4", "5", "6", "8"],
    },
]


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


def collect_target_images(seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []

    for spec in DATASET_SPECS:
        for subset in spec["subsets"]:
            image_dir = spec["root"] / "images" / subset
            label_dir = spec["root"] / "labels" / subset
            if not image_dir.exists() or not label_dir.exists():
                raise FileNotFoundError(f"Missing image/label directory: {image_dir} | {label_dir}")

            valid_images = []
            for path in sorted(image_dir.iterdir()):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                    continue
                label_path = label_dir / f"{path.stem}.txt"
                if label_path.exists():
                    valid_images.append(path)

            if not valid_images:
                raise FileNotFoundError(f"No paired image/label files found in {image_dir}")

            sample_count = min(5, len(valid_images))
            for image_path in sorted(rng.sample(valid_images, sample_count)):
                selected.append(
                    {
                        "dataset": spec["dataset"],
                        "subset": subset,
                        "image_path": image_path,
                        "label_path": label_dir / f"{image_path.stem}.txt",
                    }
                )

    return selected


def parse_yolo_label_line(line: str, width: int, height: int) -> Optional[Dict[str, Any]]:
    parts = line.strip().split()
    if len(parts) != 6:
        return None

    class_id, instance_id, cx, cy, box_w, box_h = parts
    if class_id not in CLASS_NAME_MAP:
        return None

    try:
        cx = float(cx)
        cy = float(cy)
        box_w = float(box_w)
        box_h = float(box_h)
    except ValueError:
        return None

    xmin = max(0, int(round((cx - box_w / 2) * width)))
    ymin = max(0, int(round((cy - box_h / 2) * height)))
    xmax = min(width - 1, int(round((cx + box_w / 2) * width)))
    ymax = min(height - 1, int(round((cy + box_h / 2) * height)))
    if xmax <= xmin or ymax <= ymin:
        return None

    abs_w = xmax - xmin
    abs_h = ymax - ymin

    return {
        "class_id": class_id,
        "instance_id": instance_id,
        "bbox": [xmin, ymin, xmax, ymax],
        "area": abs_w * abs_h,
    }


def load_labels(label_path: Path, width: int, height: int) -> List[Dict[str, Any]]:
    labels: List[Dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        item = parse_yolo_label_line(line, width=width, height=height)
        if item is not None:
            labels.append(item)
    labels.sort(key=lambda item: item["area"], reverse=True)
    return labels


def select_question_targets(labels: List[Dict[str, Any]], max_questions: int = 5) -> List[Dict[str, Any]]:
    if not labels:
        return []

    selected: List[Dict[str, Any]] = []
    used_class_ids = set()

    for item in labels:
        if item["class_id"] in used_class_ids:
            continue
        selected.append(item)
        used_class_ids.add(item["class_id"])
        if len(selected) >= max_questions:
            return selected

    for item in labels:
        if item in selected:
            continue
        selected.append(item)
        if len(selected) >= max_questions:
            break

    return selected


def build_question_record(image_path: Path, width: int, height: int, target: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    bbox = target["bbox"]
    question = QUESTION_TEMPLATE.format(
        width=width,
        height=height,
        xmin=bbox[0],
        ymin=bbox[1],
        xmax=bbox[2],
        ymax=bbox[3],
    )

    option_values = list(CLASS_NAME_MAP.values())
    rng.shuffle(option_values)
    options = {key: value for key, value in zip(("A", "B", "C", "D"), option_values)}
    correct_label = CLASS_NAME_MAP[target["class_id"]]
    answer = next(key for key, value in options.items() if value == correct_label)

    return {
        "image": str(image_path),
        "question": question,
        "options": options,
        "answer": answer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate classification questions from YOLO labels.")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output JSONL path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for image and option shuffling.")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N sampled images.")
    parser.add_argument("--append", action="store_true", help="Append to an existing output file instead of overwriting it.")
    parser.add_argument("--dry_run", action="store_true", help="Only print sampled images and exit.")
    args = parser.parse_args()

    selected_images = collect_target_images(seed=args.seed)
    if args.limit and args.limit > 0:
        selected_images = selected_images[: args.limit]

    print(f"[INFO] Selected {len(selected_images)} images.")
    for item in selected_images:
        print(f"[INFO] {item['dataset']}/{item['subset']}: {item['image_path'].name}")

    if args.dry_run:
        print("[DONE] Dry run only. No questions generated.")
        return

    output_path = Path(args.output)
    if not args.append:
        reset_output_file(output_path)
    else:
        ensure_dir(output_path)

    num_images_ok = 0
    num_images_fail = 0
    total_questions = 0

    for index, item in enumerate(selected_images, 1):
        image_path = item["image_path"]
        label_path = item["label_path"]
        print(f"[{index}/{len(selected_images)}] Processing {image_path}")

        try:
            with Image.open(image_path) as img:
                width, height = img.size
            labels = load_labels(label_path=label_path, width=width, height=height)
            targets = select_question_targets(labels, max_questions=5)
            if not targets:
                raise ValueError("No valid labels found for the supported classes")

            rng = random.Random(f"{args.seed}:{image_path}")
            records = [
                build_question_record(
                    image_path=image_path,
                    width=width,
                    height=height,
                    target=target,
                    rng=rng,
                )
                for target in targets
            ]
            append_jsonl(records, output_path)
            total_questions += len(records)
            num_images_ok += 1
        except Exception as exc:
            append_jsonl(
                [
                    {
                        "image": str(image_path),
                        "question": None,
                        "options": None,
                        "answer": None,
                        "error": str(exc),
                    }
                ],
                output_path,
            )
            num_images_fail += 1

    print(f"[DONE] Wrote {total_questions} questions to {output_path}")
    print(f"[DONE] Success images: {num_images_ok}, Failed images: {num_images_fail}")


if __name__ == "__main__":
    main()
