"""
convert_to_coco.py
==================
Convert YOLO-format patch dataset (build_output) to COCO JSON for MMDetection.

Input layout
------------
  build_output/
    images/train/  *.jpg
    images/val/    *.jpg
    labels/train/  *.txt   # 5-field: class_id cx cy w h (normalised, sparse IDs)
    labels/val/    *.txt

Output
------
  build_output/annotations/instances_train.json
  build_output/annotations/instances_val.json

Class remapping (YOLO sparse → COCO category_id, 1-indexed)
------------------------------------------------------------
  0  pedestrian → cat 1
  1  bicycle    → cat 2
  2  car        → cat 3
  5  bus        → cat 4
  7  truck      → cat 5

Usage
-----
  python convert_to_coco.py --data-root /path/to/project/build_output
"""

import argparse
import json
import sys
from pathlib import Path

# YOLO sparse class_id → (COCO category_id 1-indexed, name)
# bicycle (class_id=1) has been merged into pedestrian via remap_bicycle.py
YOLO_TO_COCO = {
    0: (1, "pedestrian"),
    2: (2, "car"),
    5: (3, "bus"),
    7: (4, "truck"),
}

CATEGORIES = [
    {"id": 1, "name": "pedestrian", "supercategory": "object"},
    {"id": 2, "name": "car",        "supercategory": "object"},
    {"id": 3, "name": "bus",        "supercategory": "object"},
    {"id": 4, "name": "truck",      "supercategory": "object"},
]

PATCH_W = 640
PATCH_H = 640


def convert_split(data_root: Path, split: str) -> dict:
    img_dir = data_root / "images" / split
    lbl_dir = data_root / "labels" / split

    images, annotations = [], []
    ann_id = 1
    skipped_imgs = 0
    skipped_anns = 0

    img_paths = sorted(img_dir.glob("*.jpg"))
    if not img_paths:
        img_paths = sorted(img_dir.glob("*.png"))

    print(f"  [{split}] Found {len(img_paths)} images in {img_dir}")

    for img_id, img_path in enumerate(img_paths, start=1):
        lbl_path = lbl_dir / (img_path.stem + ".txt")

        if not lbl_path.exists():
            # build_dataset.py skips empty patches — label must exist
            skipped_imgs += 1
            continue

        images.append({
            "id":        img_id,
            "file_name": img_path.name,
            "width":     PATCH_W,
            "height":    PATCH_H,
        })

        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                yolo_cls = int(float(parts[0]))
                if yolo_cls not in YOLO_TO_COCO:
                    skipped_anns += 1
                    continue

                cat_id, _ = YOLO_TO_COCO[yolo_cls]
                cx = float(parts[1]) * PATCH_W
                cy = float(parts[2]) * PATCH_H
                bw = float(parts[3]) * PATCH_W
                bh = float(parts[4]) * PATCH_H
                x1 = cx - bw / 2
                y1 = cy - bh / 2

                annotations.append({
                    "id":          ann_id,
                    "image_id":    img_id,
                    "category_id": cat_id,
                    "bbox":        [round(x1, 2), round(y1, 2),
                                    round(bw, 2), round(bh, 2)],
                    "area":        round(bw * bh, 2),
                    "iscrowd":     0,
                })
                ann_id += 1

    if skipped_imgs:
        print(f"  [WARN] {skipped_imgs} images skipped (no label file)")
    if skipped_anns:
        print(f"  [WARN] {skipped_anns} annotations skipped (unknown class)")

    print(f"  [{split}] {len(images)} images, {len(annotations)} annotations")
    return {"images": images, "annotations": annotations, "categories": CATEGORIES}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True,
                   help="Path to build_output directory")
    p.add_argument("--splits", nargs="+", default=["train", "val"],
                   choices=["train", "val"],
                   help="Splits to convert (default: train val)")
    args = p.parse_args()

    data_root = Path(args.data_root)
    ann_dir = data_root / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        print(f"\nConverting {split} split...")
        coco = convert_split(data_root, split)
        out = ann_dir / f"instances_{split}.json"
        with open(out, "w") as f:
            json.dump(coco, f)
        print(f"  -> {out}  ({out.stat().st_size // 1024} KB)")

    print("\nDone.")


if __name__ == "__main__":
    main()
