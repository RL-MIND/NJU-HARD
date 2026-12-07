"""
run_eval.py
===========
OT_eval 唯一入口。读 YAML 配置，跑 检测→跟踪→评测 全流程。

用法：
    # 作为模块（推荐，包相对 import 才能生效）
    python -m OT_eval.run_eval --config OT_eval/configs/experiment.yaml

    # 覆盖若干字段
    python -m OT_eval.run_eval --config .../experiment.yaml \
        --set run.executor=subprocess --set run.overlap=100 \
        --only-detectors yolov8m --only-trackers bytetrack
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def _apply_override(cfg: dict, dotted: str) -> None:
    key, _, val = dotted.partition("=")
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    # 尝试解析为 int/float/bool/null
    v: object = val
    low = val.lower()
    if low in ("null", "none"):
        v = None
    elif low in ("true", "false"):
        v = low == "true"
    else:
        try:
            v = int(val)
        except ValueError:
            try:
                v = float(val)
            except ValueError:
                v = val
    node[parts[-1]] = v


def main() -> None:
    ap = argparse.ArgumentParser(description="OT_eval 全流程评测入口")
    ap.add_argument("--config", required=True, help="YAML 配置路径")
    ap.add_argument("--set", action="append", default=[], dest="overrides",
                    help="覆盖配置，如 run.executor=subprocess，可多次")
    ap.add_argument("--only-detectors", default=None, help="逗号分隔，只跑这些 detector")
    ap.add_argument("--only-trackers", default=None, help="逗号分隔，只跑这些 tracker")
    ap.add_argument("--only-seqs", default=None, help="逗号分隔，只跑这些序列")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for o in args.overrides:
        _apply_override(cfg, o)

    if args.only_detectors:
        keep = set(args.only_detectors.split(","))
        cfg["detectors"] = {k: v for k, v in cfg["detectors"].items() if k in keep}
    if args.only_trackers:
        keep = set(args.only_trackers.split(","))
        cfg["trackers"] = {k: v for k, v in cfg["trackers"].items() if k in keep}
    if args.only_seqs:
        keep = set(args.only_seqs.split(","))
        cfg["sequences"] = [s for s in cfg["sequences"] if s["name"] in keep]

    from OT_eval.runner import run
    run(cfg)


if __name__ == "__main__":
    main()
