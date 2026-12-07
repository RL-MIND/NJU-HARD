"""
HRAD Build Dataset Tool
=============================
读取 split_config.yaml，将 train/val 场景直接切图输出，
test 场景只写入 dataset.yaml 路径，不做任何文件操作。

输出结构：
    <output>/
        images/train/   ← patch 碎片
        images/val/
        labels/train/
        labels/val/
        dataset.yaml    ← test 指向原始场景目录

使用方式：
    python build_dataset.py                          # 使用默认配置和输出路径
    python build_dataset.py -c split_config.yaml -o F:/output
    python build_dataset.py --dry-run                # 仅预览，不执行
    python build_dataset.py --splits train val       # 只处理指定 split
"""

import argparse
import codecs
from multiprocessing import Pool
from pathlib import Path

import yaml

# ──────────────────────────────────────────────
# 标注解析与坐标转换
# ──────────────────────────────────────────────

def parse_label(txt_path: Path):
    """
    解析6字段标注：class_id instance_id cx cy w h（归一化）
    返回 list of dict: {cls, xc, yc, w, h}
    """
    objs = []
    if not txt_path.exists():
        return objs
    with codecs.open(txt_path, 'r', 'utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            objs.append({
                'cls': int(float(parts[0])),
                'xc': float(parts[2]),
                'yc': float(parts[3]),
                'w':  float(parts[4]),
                'h':  float(parts[5]),
            })
    return objs


def to_abs(obj, W, H):
    xc, yc = obj['xc'] * W, obj['yc'] * H
    bw, bh = obj['w'] * W, obj['h'] * H
    return xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2


def to_norm(x1, y1, x2, y2, pw, ph):
    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    return (x1 + bw / 2) / pw, (y1 + bh / 2) / ph, bw / pw, bh / ph


def intersect(box, rect):
    ix1, iy1 = max(box[0], rect[0]), max(box[1], rect[1])
    ix2, iy2 = min(box[2], rect[2]), min(box[3], rect[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    return (ix1, iy1, ix2, iy2), iw * ih


# ──────────────────────────────────────────────
# 处理单个 split
# ──────────────────────────────────────────────

def build_split(split: str, scenes: list, dataset_root: Path,
                output_dir: Path, patch_cfg: dict, dry_run: bool):
    subsize  = patch_cfg['subsize']
    gap      = patch_cfg['gap']
    r        = patch_cfg.get('r', 70)      # 百分比，默认 70
    workers  = patch_cfg.get('workers', 4)
    slide    = subsize - gap

    out_img_dir = output_dir / 'images' / split
    out_lbl_dir = output_dir / 'labels' / split

    tasks = []
    for ds_name, scene_id in scenes:
        img_dir = dataset_root / ds_name / 'images' / str(scene_id)
        lbl_dir = dataset_root / ds_name / 'labels' / str(scene_id)

        if not img_dir.exists():
            print(f"  [WARN] 目录不存在，跳过: {img_dir}")
            continue

        images = sorted(img_dir.glob('*.jpg'))
        prefix = f"{ds_name}_s{scene_id}"
        print(f"  {split} ← {ds_name}/scene {scene_id}  ({len(images)} 张)")

        if dry_run:
            continue

        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in images:
            lbl_path = lbl_dir / (img_path.stem + '.txt')
            tasks.append((
                img_path, lbl_path,
                out_img_dir, out_lbl_dir,
                subsize, slide, r,
                prefix,  # 传给 _process_prefixed 用于拼前缀
            ))

    if dry_run or not tasks:
        return 0

    total_patches = 0
    errors = []

    print(f"  [{split}] 开始处理 {len(tasks)} 张原图...")
    if workers > 1:
        with Pool(processes=workers) as pool:
            for i, (count, err) in enumerate(
                pool.imap_unordered(_process_prefixed, tasks), 1
            ):
                total_patches += count
                if err:
                    errors.append(err)
                if i % 50 == 0 or i == len(tasks):
                    print(f"  [{split}] {i}/{len(tasks)} 张完成，已生成 {total_patches} 个 patch")
    else:
        for i, task in enumerate(tasks, 1):
            count, err = _process_prefixed(task)
            total_patches += count
            if err:
                errors.append(err)
            if i % 50 == 0 or i == len(tasks):
                print(f"  [{split}] {i}/{len(tasks)} 张完成，已生成 {total_patches} 个 patch")

    if errors:
        for e in errors:
            print(f"  [ERR] 读取失败: {e}")

    print(f"  [{split}] 完成: {len(tasks)} 张原图 → {total_patches} 个 patch")
    return total_patches


def _process_prefixed(task):
    """切图工作单元（多进程安全）"""
    img_path, lbl_path, out_img_dir, out_lbl_dir, subsize, slide, r, prefix = task
    ratio_thresh = r / 100.0   # 百分比 → 比例

    import cv2
    img = cv2.imread(str(img_path))
    if img is None:
        return 0, str(img_path)

    H, W = img.shape[:2]
    stem = f"{prefix}_{img_path.stem}"
    objects = parse_label(lbl_path)
    abs_objs = [{'cls': o['cls'], 'box': to_abs(o, W, H)} for o in objects]

    patch_count = 0
    left = 0
    while left < W:
        if left + subsize >= W:
            left = max(W - subsize, 0)
        up = 0
        while up < H:
            if up + subsize >= H:
                up = max(H - subsize, 0)

            pw = min(subsize, W - left)
            ph = min(subsize, H - up)
            rect = (float(left), float(up), float(left + pw), float(up + ph))

            kept = []
            for o in abs_objs:
                box = o['box']
                orig_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
                if orig_area <= 0:
                    continue
                inter_box, inter_area = intersect(box, rect)
                # 保留面积不足 r% 则丢弃
                if inter_area <= 0 or inter_area / orig_area < ratio_thresh:
                    continue
                px1 = min(max(inter_box[0] - left, 0.0), pw)
                py1 = min(max(inter_box[1] - up,   0.0), ph)
                px2 = min(max(inter_box[2] - left, 0.0), pw)
                py2 = min(max(inter_box[3] - up,   0.0), ph)
                xc, yc, bw, bh = to_norm(px1, py1, px2, py2, pw, ph)
                if bw > 0 and bh > 0:
                    kept.append(f"{o['cls']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            # 无合法标注框则跳过此 patch
            if not kept:
                if up + subsize >= H:
                    break
                up += slide
                continue

            patch_name = f"{stem}__{left}_{up}"
            with open(out_lbl_dir / f"{patch_name}.txt", 'w') as f:
                f.write('\n'.join(kept) + '\n')
            cv2.imwrite(str(out_img_dir / f"{patch_name}.jpg"),
                        img[up: up + ph, left: left + pw])
            patch_count += 1

            if up + subsize >= H:
                break
            up += slide

        if left + subsize >= W:
            break
        left += slide

    return patch_count, None


# ──────────────────────────────────────────────
# 生成 dataset.yaml
# ──────────────────────────────────────────────

def write_dataset_yaml(output_dir: Path, dataset_root: Path,
                       test_scenes: list, nc: int = 8):
    class_names = [
        'pedestrian', 'bicycle', 'car',
        'unknown3', 'unknown4',
        'bus', 'unknown6', 'truck'
    ]

    # test 指向原始场景目录列表
    test_paths = [
        str((dataset_root / ds / 'images' / str(scene)).resolve())
        for ds, scene in test_scenes
    ]

    cfg = {
        'path':  str(output_dir.resolve()),
        'train': 'images/train',
        'val':   'images/val',
        'test':  test_paths,
        'nc':    nc,
        'names': class_names,
    }

    yaml_path = output_dir / 'dataset.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(cfg, f, allow_unicode=True, sort_keys=False, default_flow_style=False)

    print(f"\n  dataset.yaml → {yaml_path}")
    print(f"  test 指向 {len(test_paths)} 个原始场景目录（不复制文件）")


# ──────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='HRAD Build Dataset Tool')
    parser.add_argument('--config', '-c',
                        default=str(Path(__file__).parent / 'split_config.yaml'),
                        help='配置文件路径（默认：同目录下 split_config.yaml）')
    parser.add_argument('--output', '-o',
                        default=None,
                        help='输出目录（默认：dataset_root/build_output）')
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'],
                        choices=['train', 'val', 'test'],
                        help='要处理的子集，默认全部')
    parser.add_argument('--dry-run', action='store_true',
                        help='仅预览划分计划，不执行任何文件操作')
    args = parser.parse_args()

    # 读取配置
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    dataset_root = Path(cfg['dataset_root'])
    patch_cfg    = cfg['patch']
    splits_cfg   = cfg['splits']

    output_dir = Path(args.output) if args.output else dataset_root / 'build_output'

    print(f"配置文件: {args.config}")
    print(f"数据集根: {dataset_root}")
    print(f"输出目录: {output_dir}")
    if args.dry_run:
        print("[ DRY RUN 模式，不执行文件操作 ]\n")

    # 预览
    for split in ('train', 'val', 'test'):
        scenes = splits_cfg.get(split, [])
        total_imgs = 0
        for ds, scene in scenes:
            img_dir = dataset_root / ds / 'images' / str(scene)
            n = len(list(img_dir.glob('*.jpg'))) if img_dir.exists() else 0
            total_imgs += n
        tag = '（切图）' if split != 'test' else '（原始路径，不切图）'
        print(f"  {split:5s} {tag}: {len(scenes)} 个场景，{total_imgs} 张图像")

    if args.dry_run:
        return

    print()
    output_dir.mkdir(parents=True, exist_ok=True)
    grand_total = 0

    for split in args.splits:
        scenes = splits_cfg.get(split, [])
        if not scenes:
            continue
        if split == 'test':
            print(f"  [test] 跳过文件操作，路径将写入 dataset.yaml")
            continue
        n = build_split(split, scenes, dataset_root, output_dir, patch_cfg,
                        dry_run=False)
        grand_total += n

    # 写 dataset.yaml（无论是否处理了 test split）
    write_dataset_yaml(output_dir, dataset_root,
                       splits_cfg.get('test', []))

    print(f"\n全部完成，共生成 {grand_total} 个 patch。")


if __name__ == '__main__':
    main()
