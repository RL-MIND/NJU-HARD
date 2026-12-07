#!/usr/bin/env python3
"""
Update counting_questions.jsonl:
- If question asks "How many car/cars are there ...",
  replace car/cars in question with sedan/sedans.
- Keep all other fields unchanged.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ASK_CAR_PATTERN = re.compile(r"^\s*How many\s+cars?\s+are there\b", re.IGNORECASE)
HEAD_REWRITE_PATTERN = re.compile(
    r"^(\s*How many\s+)(cars?)(\s+are there\b)", re.IGNORECASE
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replace car/cars with sedan/sedans in counting question text."
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path(
            "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/counting_questions.jsonl"
        ),
        help="Input counting JSONL path.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help="Output JSONL path. If omitted, use --inplace to overwrite input.",
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Overwrite input file in place.",
    )
    parser.add_argument(
        "--backup-ext",
        type=str,
        default=".bak",
        help="Backup extension when using --inplace.",
    )
    return parser.parse_args()


def rewrite_question(question: str) -> tuple[str, bool]:
    if not ASK_CAR_PATTERN.search(question):
        return question, False

    def _repl(match: re.Match[str]) -> str:
        prefix, car_word, suffix = match.group(1), match.group(2), match.group(3)
        sedan_word = "sedans" if car_word.lower().endswith("s") else "sedan"
        return f"{prefix}{sedan_word}{suffix}"

    new_q, n = HEAD_REWRITE_PATTERN.subn(_repl, question, count=1)
    return new_q, n > 0


def main() -> None:
    args = parse_args()

    if args.inplace and args.output_jsonl is not None:
        raise ValueError("Use either --inplace or --output-jsonl, not both.")
    if not args.inplace and args.output_jsonl is None:
        raise ValueError("Please provide --output-jsonl, or use --inplace.")

    input_path: Path = args.input_jsonl
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    output_path: Path
    if args.inplace:
        output_path = input_path.with_suffix(input_path.suffix + ".tmp")
    else:
        output_path = args.output_jsonl

    total = 0
    changed = 0
    bad_json = 0

    with input_path.open("r", encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            raw = line.rstrip("\n")
            if not raw.strip():
                fout.write("\n")
                continue

            total += 1
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                bad_json += 1
                fout.write(raw + "\n")
                continue

            q = str(item.get("question", ""))
            new_q, did_change = rewrite_question(q)
            if did_change:
                item["question"] = new_q
                changed += 1

            fout.write(json.dumps(item, ensure_ascii=False) + "\n")

    if args.inplace:
        backup_path = input_path.with_suffix(input_path.suffix + args.backup_ext)
        input_path.replace(backup_path)
        output_path.replace(input_path)
        print(f"Backup created: {backup_path}")
        print(f"Overwritten: {input_path}")
    else:
        print(f"Written: {output_path}")

    print(f"Total rows: {total}")
    print(f"Changed rows: {changed}")
    print(f"Bad JSON rows (kept unchanged): {bad_json}")


if __name__ == "__main__":
    main()
