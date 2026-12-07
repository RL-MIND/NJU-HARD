"""
patch_centernet_head.py — 一次性修补已安装的 mmdet centernet_head.py

将 img_meta['border'] 改为 img_meta.get('border', [0, 0, 0, 0])，
使 eval_tiled.py / inference_detector 在不经过 RandomCenterCropPad
的 pipeline 下也能正常运行。

使用方法（只需运行一次）：
    python baseline/patch_centernet_head.py

可重复运行（已 patch 时给出提示，不重复写入）。
"""
import importlib.util
import re
import shutil
import sys
from pathlib import Path

OLD = "det_bboxes.new_tensor(img_meta['border'])"
NEW = "det_bboxes.new_tensor(img_meta.get('border', [0, 0, 0, 0]))"

def find_centernet_head() -> Path:
    spec = importlib.util.find_spec("mmdet.models.dense_heads.centernet_head")
    if spec is None or spec.origin is None:
        sys.exit("[ERROR] 找不到已安装的 mmdet centernet_head 模块，请确认 mmdet 已安装。")
    return Path(spec.origin)


def main():
    target = find_centernet_head()
    print(f"[INFO] 目标文件: {target}")

    text = target.read_text(encoding="utf-8")

    if NEW in text:
        print("[INFO] 已经 patch 过，无需重复操作。")
        return

    if OLD not in text:
        print(f"[WARN] 未找到预期的字符串：\n  {OLD}")
        print("       文件版本可能不同，请手动检查。")
        sys.exit(1)

    # 备份原文件
    backup = target.with_suffix(".py.bak")
    if not backup.exists():
        shutil.copy2(target, backup)
        print(f"[INFO] 已备份原文件到: {backup}")

    patched = text.replace(OLD, NEW, 1)
    target.write_text(patched, encoding="utf-8")
    print(f"[OK]  Patch 成功！修改内容：")
    print(f"      - {OLD}")
    print(f"      + {NEW}")


if __name__ == "__main__":
    main()
