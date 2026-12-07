#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build special target detection samples from tracked YOLO labels."""

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jp2"}
CLASS_NAME_MAP = {
    "0": ("pedestrian", "pedestrians"),
    "2": ("car", "cars"),
    "5": ("bus", "buses"),
    "7": ("truck", "trucks"),
}
QUESTION_TEMPLATE = (
    "Which candidate in Image 2 is the {singular} whose movement differs the most from the other "
    "{plural} between Image 1 and Image 2?"
)
DEFAULT_OUTPUT = "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/task1_specialdetect.jsonl"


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


def bbox_center(bbox: List[int]) -> Tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def bbox_area(bbox: List[int]) -> int:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def bbox_to_option_value(bbox: List[int]) -> str:
    return f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]"


def median(values: List[float]) -> float:
    if not values:
        return 0.0
    return statistics.median(values)


def angle_gap(angle_a: float, angle_b: float) -> float:
    return abs((angle_b - angle_a + math.pi) % (2 * math.pi) - math.pi)


def normalized_rank(metric_values: Dict[Tuple[str, str], float]) -> Dict[Tuple[str, str], float]:
    ordered = sorted(metric_values.items(), key=lambda item: item[1], reverse=True)
    count = len(ordered)
    if count <= 1:
        return {key: 1.0 for key, _ in ordered}
    return {
        key: (count - 1 - rank) / (count - 1)
        for rank, (key, _) in enumerate(ordered)
    }


def build_sequence_samples(image_dir: Path, label_dir: Path, window_size: int, step: int, rng: random.Random) -> List[Dict[str, Any]]:
    label_files = sorted(label_dir.glob("*.txt"))
    if not label_files:
        return []

    first_image = find_image_for_stem(image_dir, label_files[0].stem)
    with Image.open(first_image) as img:
        image_width, image_height = img.size

    frame_paths: Dict[int, Path] = {}
    tracks: Dict[Tuple[str, str], Dict[int, List[int]]] = defaultdict(dict)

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
            tracks[(class_id, instance_id)][frame_idx] = bbox

    segments = {}
    class_to_keys: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for key, frame_map in tracks.items():
        frames = sorted(frame_map.keys())
        segments[key] = split_contiguous_segments(frames)
        class_to_keys[key[0]].append(key)

    best_samples: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
    num_frames = len(label_files)

    for class_id, keys in class_to_keys.items():
        singular, plural = CLASS_NAME_MAP.get(class_id, (f"class-{class_id}", f"class-{class_id}s"))
        if num_frames < window_size or len(keys) < 4:
            continue

        for start in range(0, num_frames - window_size + 1, step):
            end = start + window_size - 1
            mid = start + window_size // 2
            candidate_keys = [
                key for key in keys
                if any(seg_start <= start and seg_end >= end for seg_start, seg_end in segments[key])
            ]
            if len(candidate_keys) < 4:
                continue

            first_segment = []
            second_segment = []
            for key in candidate_keys:
                bbox_start = tracks[key].get(start)
                bbox_mid = tracks[key].get(mid)
                bbox_end = tracks[key].get(end)
                if bbox_start is None or bbox_mid is None or bbox_end is None:
                    continue
                cx_start, cy_start = bbox_center(bbox_start)
                cx_mid, cy_mid = bbox_center(bbox_mid)
                cx_end, cy_end = bbox_center(bbox_end)
                first_segment.append((key, (cx_mid - cx_start) / image_width, (cy_mid - cy_start) / image_height))
                second_segment.append((key, (cx_end - cx_mid) / image_width, (cy_end - cy_mid) / image_height))

            if len(first_segment) < 4 or len(second_segment) < 4:
                continue

            global_dx_1 = median([item[1] for item in first_segment])
            global_dy_1 = median([item[2] for item in first_segment])
            global_dx_2 = median([item[1] for item in second_segment])
            global_dy_2 = median([item[2] for item in second_segment])

            metrics: Dict[Tuple[str, str], Dict[str, float]] = {}
            residual_vectors: Dict[Tuple[str, str], Tuple[float, float]] = {}
            for (key, dx_1, dy_1), (_, dx_2, dy_2) in zip(first_segment, second_segment):
                r1x = dx_1 - global_dx_1
                r1y = dy_1 - global_dy_1
                r2x = dx_2 - global_dx_2
                r2y = dy_2 - global_dy_2

                speed_1 = math.hypot(r1x, r1y)
                speed_2 = math.hypot(r2x, r2y)
                total_dx = r1x + r2x
                total_dy = r1y + r2y
                total_span = math.hypot(total_dx, total_dy)
                speed_change = abs(speed_2 - speed_1)
                turn_amount = 0.0
                if min(speed_1, speed_2) > 1e-4:
                    turn_amount = angle_gap(math.atan2(r1y, r1x), math.atan2(r2y, r2x))

                metrics[key] = {
                    "span": total_span,
                    "speed_change": speed_change,
                    "turn": turn_amount,
                }
                residual_vectors[key] = (total_dx, total_dy)

            if len(metrics) < 4:
                continue

            peer_flow_dx = median([vector[0] for vector in residual_vectors.values()])
            peer_flow_dy = median([vector[1] for vector in residual_vectors.values()])
            peer_flow_mag = math.hypot(peer_flow_dx, peer_flow_dy)

            flow_diff_values: Dict[Tuple[str, str], float] = {}
            for key, (total_dx, total_dy) in residual_vectors.items():
                total_mag = math.hypot(total_dx, total_dy)
                if total_mag <= 1e-4 or peer_flow_mag <= 1e-4:
                    flow_diff_values[key] = 0.0
                else:
                    flow_diff_values[key] = angle_gap(
                        math.atan2(total_dy, total_dx),
                        math.atan2(peer_flow_dy, peer_flow_dx),
                    )

            span_ranks = normalized_rank({key: values["span"] for key, values in metrics.items()})
            speed_change_ranks = normalized_rank({key: values["speed_change"] for key, values in metrics.items()})
            turn_ranks = normalized_rank({key: values["turn"] for key, values in metrics.items()})
            flow_diff_ranks = normalized_rank(flow_diff_values)

            composite_scores: Dict[Tuple[str, str], float] = {
                key: (
                    span_ranks[key] * 1.8
                    + flow_diff_ranks[key] * 1.4
                    + speed_change_ranks[key] * 1.0
                    + turn_ranks[key] * 0.8
                )
                for key in metrics
            }

            ranking = sorted(
                (
                    (
                        composite_scores[key],
                        metrics[key]["span"],
                        flow_diff_values[key],
                        key,
                    )
                    for key in metrics
                ),
                reverse=True,
            )
            if len(ranking) < 4:
                continue

            top_score, top_span, _, top_key = ranking[0]
            second_score = ranking[1][0]
            if top_span <= 0.0035 or top_score <= second_score + 0.35:
                continue

            distractor_keys = [key for _, _, _, key in ranking[1:]]
            end_bbox = tracks[top_key][end]
            end_area = bbox_area(end_bbox)
            distractor_keys.sort(key=lambda key: abs(bbox_area(tracks[key][end]) - end_area))
            distractor_keys = distractor_keys[:6]
            if len(distractor_keys) < 3:
                continue
            selected_distractors = rng.sample(distractor_keys, 3) if len(distractor_keys) > 3 else distractor_keys

            option_values = [bbox_to_option_value(end_bbox)] + [
                bbox_to_option_value(tracks[key][end]) for key in selected_distractors[:3]
            ]
            if len(option_values) != 4 or len(set(option_values)) != 4:
                continue

            option_rng = random.Random(f"{image_dir}:{class_id}:{top_key[1]}:{start}:{mid}:{end}")
            option_rng.shuffle(option_values)
            options = {label: value for label, value in zip(("A", "B", "C", "D"), option_values)}
            answer = next(label for label, value in options.items() if value == bbox_to_option_value(end_bbox))

            sample = {
                "image_1": str(frame_paths[start]),
                "image_2": str(frame_paths[end]),
                "question": QUESTION_TEMPLATE.format(singular=singular, plural=plural),
                "options": options,
                "answer": answer,
            }

            sample_key = (class_id, top_key[1])
            previous = best_samples.get(sample_key)
            if previous is None or top_score > previous[0]:
                best_samples[sample_key] = (top_score, sample)

    return [item[1] for item in sorted(best_samples.values(), key=lambda pair: pair[0], reverse=True)]


def collect_all_samples(dataset_root: Path, window_size: int, step: int, seed: int) -> List[Dict[str, Any]]:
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
            subset_samples = build_sequence_samples(
                image_dir=image_dir,
                label_dir=label_dir,
                window_size=window_size,
                step=step,
                rng=subset_rng,
            )
            all_samples.extend(subset_samples)

    rng.shuffle(all_samples)
    return all_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Build behavior-anomaly target detection samples.")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset",
        help="Dataset root containing dataset folders with images/labels subdirectories.",
    )
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output JSONL path.")
    parser.add_argument("--window_size", type=int, default=21, help="Temporal window length for anomaly mining.")
    parser.add_argument("--step", type=int, default=7, help="Sliding-window step size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for distractor and sample ordering.")
    parser.add_argument("--limit", type=int, default=0, help="Optionally limit the number of output records.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the output file before writing.")
    parser.add_argument("--dry_run", action="store_true", help="Only print sample records and exit.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    samples = collect_all_samples(
        dataset_root=dataset_root,
        window_size=args.window_size,
        step=args.step,
        seed=args.seed,
    )
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    print(f"[INFO] Built {len(samples)} special-detect QA records.")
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
