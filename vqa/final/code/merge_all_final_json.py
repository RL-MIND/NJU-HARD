#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path

def derive_task_type(fp: Path) -> str:
    name = fp.stem
    return name[:-10] if name.endswith("_questions") else name  # 去掉 _questions

def load_records(fp: Path):
    sfx = fp.suffix.lower()
    if sfx == ".jsonl":
        out = []
        with fp.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"{fp}:{i} 不是JSON对象")
                out.append(obj)
        return out

    if sfx == ".json":
        data = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return [data]
        if isinstance(data, list):
            for i, x in enumerate(data, 1):
                if not isinstance(x, dict):
                    raise ValueError(f"{fp} 第{i}项不是JSON对象")
            return data
        raise ValueError(f"{fp} 根节点必须是对象或数组")

    return []

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="/data1/yunkai/zhumeiyi/zhumeiyi_drone/final/json")
    parser.add_argument("--output", default="/data1/yunkai/zhumeiyi/zhumeiyi_drone/final/json/all_questions_merged.jsonl")
    parser.add_argument("--start-id", type=int, default=1)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output = Path(args.output)
    files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".jsonl"}],
        key=lambda x: x.name
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    cur_id = args.start_id
    total = 0
    with output.open("w", encoding="utf-8") as fout:
        for fp in files:
            task_type = derive_task_type(fp)
            for rec in load_records(fp):
                item = {"id": cur_id}  # id 放最前
                for k, v in rec.items():
                    if k != "id":
                        item[k] = v
                item["task_type"] = task_type
                fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                cur_id += 1
                total += 1


    print(f"Merged files: {len(files)}")
    print(f"Total records: {total}")
    print(f"Output: {output}")

if __name__ == "__main__":
    main()
