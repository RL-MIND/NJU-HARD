#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate counting questions from YOLO labels for selected drone images."""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jp2"}
CLASS_NAME_MAP = {
    "0": "pedestrians",
    "2": "cars",
    "5": "buses",
    "7": "trucks",
}
QUESTION_TEMPLATE = "How many {object_desc} are there in the entire image ?"
DEFAULT_OUTPUT = "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/counting_questions.jsonl"

DATASET_SPECS = [
    {
        "dataset": "NJU-xianlin",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/NJU-xianlin"),
        "subsets": ["1", "2", "3", "4", "5", "6"],
    },
    {
        "dataset": "UAV-BASE-13",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/UAV-BASE-13"),
        "subsets": ["1", "2", "3", "6"],
    },
    {
        "dataset": "UAV-BASE-14",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/UAV-BASE-14"),
        "subsets": ["2", "4", "6", "8"],
    },
]


def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def reset_output_file(output_path: Path) -> None:
    ensure_dir(output_path)
    with open(output_path, "w", encoding="utf-8"):
        pass


def append_jsonl(records: List[Dict], output_path: Path) -> None:
    ensure_dir(output_path)
    with open(output_path, "a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def collect_target_images(seed: int) -> List[Dict]:
    rng = random.Random(seed)
    selected: List[Dict] = []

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

            sample_count = min(10, len(valid_images))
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


def count_supported_classes(label_path: Path) -> Dict[str, int]:
    counts = {class_id: 0 for class_id in CLASS_NAME_MAP}
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 6:
            continue
        class_id = parts[0]
        if class_id in counts:
            counts[class_id] += 1
    return {class_id: count for class_id, count in counts.items() if count > 0}


def generate_distractors(correct_count: int, rng: random.Random) -> List[str]:
    digits = len(str(correct_count))
    if digits == 1:
        low, high = 1, 9
    else:
        low, high = 10 ** (digits - 1), (10 ** digits) - 1

    pool = [num for num in range(low, high + 1) if num != correct_count]
    if len(pool) < 3:
        raise ValueError(f"Not enough distractor numbers for count={correct_count}")

    distractors = rng.sample(pool, 3)
    return [str(num) for num in distractors]


def build_question_record(image_path: Path, class_id: str, correct_count: int, rng: random.Random) -> Dict:
    question = QUESTION_TEMPLATE.format(object_desc=CLASS_NAME_MAP[class_id])

    option_values = [str(correct_count)] + generate_distractors(correct_count, rng)
    rng.shuffle(option_values)
    options = {key: value for key, value in zip(("A", "B", "C", "D"), option_values)}
    answer = next(key for key, value in options.items() if value == str(correct_count))

    return {
        "image": str(image_path),
        "question": question,
        "options": options,
        "answer": answer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate counting questions from YOLO labels.")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output JSONL path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for image and option sampling.")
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
    num_images_skipped = 0
    total_questions = 0

    for index, item in enumerate(selected_images, 1):
        image_path = item["image_path"]
        label_path = item["label_path"]
        print(f"[{index}/{len(selected_images)}] Processing {image_path}")

        counts = count_supported_classes(label_path)
        if not counts:
            num_images_skipped += 1
            continue

        rng = random.Random(f"{args.seed}:{image_path}")
        records = [
            build_question_record(image_path=image_path, class_id=class_id, correct_count=counts[class_id], rng=rng)
            for class_id in sorted(counts.keys(), key=int)
        ]
        append_jsonl(records, output_path)
        total_questions += len(records)
        num_images_ok += 1

    print(f"[DONE] Wrote {total_questions} questions to {output_path}")
    print(f"[DONE] Success images: {num_images_ok}, Skipped images: {num_images_skipped}")


if __name__ == "__main__":
    main()
