#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPT-based property question generator for selected drone images."""

import argparse
import base64
import json
import mimetypes
import os
import random
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import InternalServerError, OpenAI
from PIL import Image

try:
    from openai import APITimeoutError, RateLimitError
except Exception:
    APITimeoutError = RateLimitError = Exception

Image.MAX_IMAGE_PIXELS = None

DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "")
DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
DEFAULT_MODEL = "gpt-5-thinking-all"
DEFAULT_OUTPUT = "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/property_questions.jsonl"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jp2"}
COLOR_VOCAB = ["red", "blue", "white", "black", "gray", "yellow", "green", "brown"]
SHAPE_VOCAB = ["rectangular", "square-like", "circular", "oval", "elongated", "triangular", "cross-shaped", "irregular"]

DATASET_SPECS = [
    {
        "dataset": "NJU-xianlin",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/NJU-xianlin"),
        "subsets": ["1", "2", "3", "4", "5", "6"],
    },
    {
        "dataset": "UAV-BASE-13",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/UAV-BASE-13"),
        "subsets": ["1", "2", "5", "6"],
    },
    {
        "dataset": "UAV-BASE-14",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/UAV-BASE-14"),
        "subsets": ["1", "4", "6", "7", "9"],
    },
]

DEFAULT_PROMPT_TEMPLATE = """
You are a dataset constructor for Drone-view VQA.

You are given:
1. an image with resolution {width} x {height};
2. a TXT annotation file, where each line contains one object annotation in YOLO format:
   <category> <id> <x_center> <y_center> <width> <height>

Selected candidate annotations from the TXT file for this image:
{candidate_block}

Your task is to generate multiple-choice questions for fine-grained attribute recognition of objects in the image.

Selection rules:
- Generate up to {max_questions} questions for this image.
- If the annotation file contains fewer than {max_questions} usable labels, generate at most the same number of questions as the number of usable labels.
- If the annotation file contains many labels, prioritize selecting objects from different categories whenever possible; if there are not enough different categories, repeated categories are allowed.
- Convert each YOLO annotation into an absolute reference bounding box [xmin, ymin, xmax, ymax].
- For each selected label, inspect the object inside the reference bounding box and focus only on the main object.
- Skip unreliable samples, including objects that are too small, too blurry, too occluded, truncated, poorly centered, or otherwise too ambiguous for reliable attribute judgment.
- If fewer than {max_questions} reliable samples remain after filtering, output fewer than {max_questions} questions.
- Use each candidate annotation at most once.

Attribute rules:
- Each question asks about exactly one attribute type: either color or shape.
- Randomly choose whether a question asks about color or shape.
- Do not ask both in the same question.
- In the question text, always refer to the object as "the main object" to avoid language prior.
- If a shape cannot be judged clearly using the allowed shape vocabulary, prefer asking about color instead.
- If neither color nor shape can be judged reliably, skip that sample.

Allowed answer vocabularies:

Color vocabulary:
- red
- blue
- white
- black
- gray
- yellow
- green
- brown

Shape vocabulary:
- rectangular
- square-like
- circular
- oval
- elongated
- triangular
- cross-shaped
- irregular

Shape judgment rules:
- Judge shape based on the dominant visible overall outline of the main object inside the bounding box.
- Use a shape question only if the object can be reasonably and clearly assigned to one of the allowed shape labels.
- Do not use shape questions for objects whose outline is too ambiguous, heavily occluded, or not visually distinguishable.

Question wording rules:
- If the question is about color, use exactly:
  "Determine the color of the main object within the given reference bounding box in the image. Image resolution: {width} x {height}. Bounding box: [xmin, ymin, xmax, ymax]."
- If the question is about shape, use exactly:
  "Determine the shape of the main object within the given reference bounding box in the image. Image resolution: {width} x {height}. Bounding box: [xmin, ymin, xmax, ymax]."

Options rules:
- Each question must have exactly 4 options.
- Each question must have exactly 1 correct answer.
- Randomly shuffle the 4 options for every question.
- For a color question, all 4 options must be chosen from the allowed color vocabulary only.
- For a shape question, all 4 options must be chosen from the allowed shape vocabulary only.
- All options must match the attribute type asked in the question.
- All 4 options must be distinct.

Output rules:
- Output only valid JSON.
- Do not output explanations.
- Do not output markdown.
- Do not include category names or object IDs in the output.
- Return exactly this JSON structure:
{{
  "questions": [
    {{
      "question": "Determine the color or shape of the main object within the given reference bounding box in the image. Image resolution: {width} x {height}. Bounding box: [xmin, ymin, xmax, ymax].",
      "options": {{
        "A": "<attribute candidate>",
        "B": "<attribute candidate>",
        "C": "<attribute candidate>",
        "D": "<attribute candidate>"
      }},
      "answer": "A|B|C|D"
    }}
  ]
}}
""".strip()


def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def append_jsonl(records: List[Dict[str, Any]], output_path: Path) -> None:
    ensure_dir(output_path)
    with open(output_path, "a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def reset_output_file(output_path: Path) -> None:
    ensure_dir(output_path)
    with open(output_path, "w", encoding="utf-8"):
        pass


def parse_yolo_annotation(line: str, width: int, height: int) -> Optional[Dict[str, Any]]:
    parts = line.strip().split()
    if len(parts) != 6:
        return None

    category, object_id, x_center, y_center, box_w, box_h = parts
    try:
        x_center = float(x_center)
        y_center = float(y_center)
        box_w = float(box_w)
        box_h = float(box_h)
    except ValueError:
        return None

    abs_w = box_w * width
    abs_h = box_h * height
    xmin = max(0, int(round((x_center - box_w / 2) * width)))
    ymin = max(0, int(round((y_center - box_h / 2) * height)))
    xmax = min(width - 1, int(round((x_center + box_w / 2) * width)))
    ymax = min(height - 1, int(round((y_center + box_h / 2) * height)))

    if xmax <= xmin or ymax <= ymin:
        return None

    return {
        "category": category,
        "object_id": object_id,
        "raw_line": line.strip(),
        "bbox": [xmin, ymin, xmax, ymax],
        "bbox_width": abs_w,
        "bbox_height": abs_h,
        "area": abs_w * abs_h,
    }


def load_candidate_annotations(label_path: Path, width: int, height: int, max_questions: int = 5) -> List[Dict[str, Any]]:
    parsed: List[Dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        item = parse_yolo_annotation(line, width=width, height=height)
        if item is None:
            continue
        if item["bbox_width"] < 12 or item["bbox_height"] < 12:
            continue
        parsed.append(item)

    if not parsed:
        return []

    parsed.sort(key=lambda item: item["area"], reverse=True)
    selected: List[Dict[str, Any]] = []
    used_categories = set()

    for item in parsed:
        if item["category"] in used_categories:
            continue
        selected.append(item)
        used_categories.add(item["category"])
        if len(selected) >= max_questions:
            return selected

    for item in parsed:
        if item in selected:
            continue
        selected.append(item)
        if len(selected) >= max_questions:
            break

    return selected


def build_candidate_block(candidates: List[Dict[str, Any]]) -> str:
    lines = []
    for idx, item in enumerate(candidates, 1):
        bbox = item["bbox"]
        lines.append(
            f"{idx}. YOLO: {item['raw_line']} | absolute bounding box: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]"
        )
    return "\n".join(lines)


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

            sample_count = min(3, len(valid_images))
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


class ChatGPTPropertyGenerator:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout_sec: int = 120,
        max_image_edge: Optional[int] = 2048,
        image_quality: int = 85,
        image_detail: str = "low",
        allow_large_image: bool = False,
    ) -> None:
        self.model = model
        self.timeout = timeout_sec
        self.max_image_edge = max_image_edge
        self.image_quality = image_quality
        self.image_detail = image_detail
        self.allow_large_image = allow_large_image
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or DEFAULT_API_KEY

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=base_url,
            timeout=timeout_sec,
        )

    def _chat_with_retry(
        self,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: int,
        max_retries: int = 5,
    ):
        delay = 1.0
        for attempt in range(1, max_retries + 1):
            try:
                return self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except (InternalServerError, RateLimitError, APITimeoutError):
                if attempt == max_retries:
                    raise
                time.sleep(delay + random.random() * 0.5)
                delay = min(delay * 2, 16)
            except Exception:
                if attempt == max_retries:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 16)

    def _file_to_data_url(self, path: str) -> str:
        mime, _ = mimetypes.guess_type(path)
        compress = self.max_image_edge is not None and not self.allow_large_image

        if compress:
            with Image.open(path) as img:
                img = img.convert("RGB")
                if max(img.size) > self.max_image_edge:
                    img.thumbnail((self.max_image_edge, self.max_image_edge), Image.Resampling.LANCZOS)
                buffer = BytesIO()
                img.save(buffer, format="JPEG", quality=self.image_quality)
                data = buffer.getvalue()
            mime = "image/jpeg"
        else:
            if not mime:
                mime = "image/jpeg"
            with open(path, "rb") as handle:
                data = handle.read()

        encoded = base64.b64encode(data).decode("utf-8")
        return f"data:{mime};base64,{encoded}"

    def generate(self, image_path: Path, prompt: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
        data_url = self._file_to_data_url(str(image_path))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url, "detail": self.image_detail}},
                ],
            }
        ]

        response = self._chat_with_retry(messages=messages, temperature=temperature, max_tokens=max_tokens)
        choice = response.choices[0]
        raw_text = choice.message.content.strip() if getattr(choice, "message", None) else ""
        parsed = self._parse_response(raw_text)
        return {"raw_text": raw_text, "parsed": parsed}

    def _parse_response(self, raw_text: str) -> Dict[str, Any]:
        text = raw_text.strip()
        if not text:
            return {"raw_output": raw_text}

        if text.startswith("```"):
            text = text.removeprefix("```")
            if text.lower().startswith("json"):
                text = text[4:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

        decoder = json.JSONDecoder()
        objs = []
        seen_ranges = set()

        for idx, char in enumerate(text):
            if char not in "[{":
                continue
            try:
                obj, end = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                continue
            key = (idx, end)
            if key in seen_ranges:
                continue
            seen_ranges.add(key)
            objs.append(obj)

        for obj in objs:
            if isinstance(obj, dict) and "questions" in obj:
                return obj
            if isinstance(obj, list):
                return {"questions": obj}

        for obj in reversed(objs):
            if isinstance(obj, dict):
                return obj

        return {"raw_output": raw_text}


def build_prompt(
    image_path: Path,
    width: int,
    height: int,
    candidates: List[Dict[str, Any]],
    prompt_template: str,
) -> str:
    return prompt_template.format(
        image_path=str(image_path),
        width=width,
        height=height,
        max_questions=min(5, len(candidates)),
        candidate_block=build_candidate_block(candidates),
    )


def validate_result(payload: Dict[str, Any], width: int, height: int, candidates: List[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(payload, dict):
        return "Result is not a JSON object"

    questions = payload.get("questions")
    if not isinstance(questions, list):
        return "Result must contain a questions list"
    if len(questions) == 0:
        return "Result contains no questions"
    if len(questions) > len(candidates):
        return "Result contains more questions than candidate annotations"

    valid_bbox_strings = {
        f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]" for bbox in (item["bbox"] for item in candidates)
    }

    color_prefix = f"Determine the color of the main object within the given reference bounding box in the image. Image resolution: {width} x {height}. Bounding box: "
    shape_prefix = f"Determine the shape of the main object within the given reference bounding box in the image. Image resolution: {width} x {height}. Bounding box: "

    for idx, item in enumerate(questions, 1):
        if not isinstance(item, dict):
            return f"Question {idx} is not a JSON object"

        question = item.get("question")
        options = item.get("options")
        answer = item.get("answer")

        if not isinstance(question, str) or not question.strip():
            return f"Question {idx} missing question text"
        if not isinstance(options, dict) or set(options.keys()) != {"A", "B", "C", "D"}:
            return f"Question {idx} options must contain A/B/C/D"
        if answer not in {"A", "B", "C", "D"}:
            return f"Question {idx} answer must be one of A/B/C/D"

        if question.startswith(color_prefix):
            bbox_text = question[len(color_prefix):].strip().rstrip(".")
            vocab = set(COLOR_VOCAB)
        elif question.startswith(shape_prefix):
            bbox_text = question[len(shape_prefix):].strip().rstrip(".")
            vocab = set(SHAPE_VOCAB)
        else:
            return f"Question {idx} does not follow the required template"

        if bbox_text not in valid_bbox_strings:
            return f"Question {idx} bounding box is not one of the selected candidates"

        normalized_values = [str(options[key]).strip().lower() for key in ("A", "B", "C", "D")]
        if len(set(normalized_values)) != 4:
            return f"Question {idx} options must be unique"
        if any(value not in vocab for value in normalized_values):
            return f"Question {idx} options do not match the allowed vocabulary"

    return None


def build_output_records(image_path: Path, payload: Optional[Dict[str, Any]], raw_output: Optional[str], error: Optional[str]) -> List[Dict[str, Any]]:
    if payload and not error:
        records = []
        for item in payload.get("questions", []):
            records.append(
                {
                    "image": str(image_path),
                    "question": item.get("question"),
                    "options": item.get("options"),
                    "answer": item.get("answer"),
                }
            )
        return records

    return [
        {
            "image": str(image_path),
            "question": None,
            "options": None,
            "answer": None,
            "raw_output": raw_output,
            "error": error,
        }
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate property questions for selected drone images.")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output JSONL path.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--base_url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument("--timeout_sec", type=int, default=120)
    parser.add_argument("--max_image_edge", type=int, default=1600)
    parser.add_argument("--image_quality", type=int, default=85)
    parser.add_argument("--image_detail", type=str, default="low", choices=["low", "high", "auto"])
    parser.add_argument("--allow_large_image", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_tokens", type=int, default=1200)
    parser.add_argument("--prompt_file", type=str, default=None)
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N selected images.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for image sampling.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the output file before writing.")
    parser.add_argument("--dry_run", action="store_true", help="Only print selected images and exit.")
    args = parser.parse_args()

    prompt_template = DEFAULT_PROMPT_TEMPLATE
    if args.prompt_file:
        prompt_template = Path(args.prompt_file).read_text(encoding="utf-8").strip()

    selected_images = collect_target_images(seed=args.seed)
    if args.limit and args.limit > 0:
        selected_images = selected_images[: args.limit]

    print(f"[INFO] Selected {len(selected_images)} images.")
    for item in selected_images:
        print(f"[INFO] {item['dataset']}/{item['subset']}: {item['image_path'].name}")

    if args.dry_run:
        print("[DONE] Dry run only. No API request sent.")
        return

    output_path = Path(args.output)
    if args.overwrite:
        reset_output_file(output_path)
    else:
        ensure_dir(output_path)

    generator = ChatGPTPropertyGenerator(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        timeout_sec=args.timeout_sec,
        max_image_edge=args.max_image_edge,
        image_quality=args.image_quality,
        image_detail=args.image_detail,
        allow_large_image=args.allow_large_image,
    )

    num_ok = 0
    num_fail = 0

    for index, item in enumerate(selected_images, 1):
        image_path = item["image_path"]
        label_path = item["label_path"]
        print(f"[{index}/{len(selected_images)}] Processing {image_path}")

        try:
            with Image.open(image_path) as img:
                width, height = img.size
            candidates = load_candidate_annotations(label_path=label_path, width=width, height=height, max_questions=5)
            if not candidates:
                raise ValueError("No usable annotations found after filtering")

            prompt = build_prompt(
                image_path=image_path,
                width=width,
                height=height,
                candidates=candidates,
                prompt_template=prompt_template,
            )
            generation = generator.generate(
                image_path=image_path,
                prompt=prompt,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            parsed = generation["parsed"]
            raw_text = generation["raw_text"]
            error = validate_result(parsed, width=width, height=height, candidates=candidates)
            ok = error is None
        except Exception as exc:
            parsed = None
            raw_text = None
            error = str(exc)
            ok = False

        if ok:
            num_ok += 1
            records = build_output_records(image_path=image_path, payload=parsed, raw_output=None, error=None)
        else:
            num_fail += 1
            records = build_output_records(image_path=image_path, payload=None, raw_output=raw_text, error=error)

        append_jsonl(records, output_path)

    print(f"[DONE] Wrote records to {output_path}")
    print(f"[DONE] Success: {num_ok}, Failed: {num_fail}")


if __name__ == "__main__":
    main()
