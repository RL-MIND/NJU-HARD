#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPT-based spatial relation question generator for selected drone images."""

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
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jp2"}
ALLOWED_DIRECTIONS = [
    "left",
    "right",
    "above",
    "below",
    "upper-left",
    "upper-right",
    "lower-left",
    "lower-right",
]

DATASET_SPECS = [
    {
        "dataset": "NJU-xianlin",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/NJU-xianlin/images"),
        "subsets": ["1", "3", "5"],
    },
]

DEFAULT_PROMPT_TEMPLATE = """
You are a dataset constructor for Drone-view VQA.

Task:
Generate exactly 2 multiple-choice questions for the given image. Both questions must ask about the relative location of one object with respect to another object.

Image metadata:
- Image file: {image_path}
- Image resolution: {width} x {height}
- Output language: English

For each question:
1. Select two visible objects: Object A and Object B.
2. Both objects must truly exist in the image.
3. Both objects must be unambiguously identifiable:
  - each description must refer to exactly one specific object in the image;
  - do not use nonexistent objects;
  - do not use descriptions that could refer to multiple objects;
  - do not use objects that are too blurry, too occluded, or too difficult to distinguish.
  - do not use objects that are too small, too tiny, or too visually insignificant in the whole image.
  - avoid small repeated instances such as white car, red car, or other small vehicles/persons that may appear many times and are hard to describe uniquely.
  - prefer larger, visually salient, scene-structuring targets such as large buildings, warehouses, roads, parking areas, playgrounds, broad open grounds, large buses, large trucks, or other prominent objects with clear extent.
4. The question must ask where Object A is located relative to Object B.
5. The relative direction must be one of the following 8 categories only:
   left, right, above, below, upper-left, upper-right, lower-left, lower-right
6. The direction must be judged from the normal human viewing perspective of the image, based on how a person would naturally perceive left, right, above, and below when looking at the image.
7. If the relative position is ambiguous, nearly aligned, overlapping, or not clearly distinguishable by normal human judgment, do not use that object pair.

Object description rules:
- You may describe an object using its color, category, appearance, or a nearby reference object if needed.
- You may use combinations such as "the red car beside the white truck" or "the oval blue buildings".
- However, avoid relying on short color-only descriptions for small crowded targets such as "the white car" or "the red car" when multiple similar objects may exist.
- Prefer broader and more distinctive descriptions that refer to large or visually dominant objects whenever possible.
- Do not define Object A using Object B, and do not define Object B using Object A.
- You must NOT use absolute image-position descriptions such as:
  - "at the top-left of the image"
  - "in the bottom-right corner"
  - "on the left side of the image"
  - "near the center of the image"
- Keep descriptions concise but specific enough that a human can clearly identify the object.

Cross-question diversity rules:
- Generate exactly 2 questions per image.
- The two questions must use different objects.
- No object may appear in both questions.
- Therefore, the 2 questions must involve 4 distinct objects in total.

Question writing rules:
- Use this exact question pattern:
  "Where is <Object A> located relative to <Object B>?"
- Each question must provide exactly 4 answer options labeled A, B, C, D.
- Every option must be one of the 8 allowed direction categories only.
- All 4 options must be different.
- The correct answer must be exactly one option key among A/B/C/D.

Output format:
Return JSON only, with no markdown fences and no extra text.

{{
  "questions": [
    {{
      "question": "Where is <Object A> located relative to <Object B>?",
      "options": {{"A": "<direction>", "B": "<direction>", "C": "<direction>", "D": "<direction>"}},
      "answer": "A|B|C|D"
    }},
    {{
      "question": "Where is <Object A> located relative to <Object B>?",
      "options": {{"A": "<direction>", "B": "<direction>", "C": "<direction>", "D": "<direction>"}},
      "answer": "A|B|C|D"
    }}
  ]
}}

Constraints:
- Output only the JSON object.
- The two questions must refer to 4 distinct objects in total.
- Do not include explanations or chain-of-thought.
- Do not use any direction word outside the 8 allowed categories.
- Prefer broad, prominent, clearly distinguishable targets over tiny repeated objects.
""".strip()


def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def list_images_in_dir(folder: Path) -> List[Path]:
    return sorted(
        path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def collect_random_images_from_dir(folder: Path, sample_count: int, seed: int) -> List[Dict[str, Any]]:
    if not folder.exists():
        raise FileNotFoundError(f"Image directory not found: {folder}")

    images = list_images_in_dir(folder)
    if not images:
        raise FileNotFoundError(f"No images found in directory: {folder}")

    sample_count = min(sample_count, len(images))
    rng = random.Random(seed)
    sampled = sorted(rng.sample(images, sample_count))

    return [
        {
            "dataset": folder.parents[1].name if len(folder.parents) >= 2 else folder.parent.name,
            "subset": folder.name,
            "image_path": image_path,
            "sample_position": "random",
            "sample_index": index,
            "num_images_in_subset": len(images),
        }
        for index, image_path in enumerate(sampled)
    ]


def collect_target_images(image_dir: Optional[Path] = None, sample_count: int = 10, seed: int = 42) -> List[Dict[str, Any]]:
    if image_dir is not None:
        return collect_random_images_from_dir(image_dir, sample_count=sample_count, seed=seed)

    selected: List[Dict[str, Any]] = []
    for spec in DATASET_SPECS:
        for subset in spec["subsets"]:
            subset_dir = spec["root"] / subset
            if not subset_dir.exists():
                raise FileNotFoundError(f"Subset directory not found: {subset_dir}")

            images = list_images_in_dir(subset_dir)
            if not images:
                raise FileNotFoundError(f"No images found in subset directory: {subset_dir}")

            subset_sample_count = min(sample_count, len(images))
            subset_rng = random.Random(f"{seed}:{spec['dataset']}:{subset}")
            sampled = sorted(subset_rng.sample(images, subset_sample_count))
            for sample_index, image_path in enumerate(sampled):
                selected.append(
                    {
                        "dataset": spec["dataset"],
                        "subset": subset,
                        "image_path": image_path,
                        "sample_position": "random",
                        "sample_index": sample_index,
                        "num_images_in_subset": len(images),
                    }
                )
    return selected


def get_image_size(image_path: Path) -> Dict[str, int]:
    with Image.open(image_path) as img:
        width, height = img.size
    return {"width": width, "height": height}


def build_prompt(image_path: Path, width: int, height: int, prompt_template: str) -> str:
    return prompt_template.format(
        image_path=str(image_path),
        width=width,
        height=height,
    )


class ChatGPTSpatialRelation:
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

    def generate(
        self,
        image_path: Path,
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> Dict[str, Any]:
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

        response = self._chat_with_retry(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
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
            if char != "{":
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

        for obj in reversed(objs):
            if isinstance(obj, dict):
                return obj

        return {"raw_output": raw_text}


def _normalize_text(text: Any) -> str:
    if text is None:
        return ""
    return " ".join(str(text).strip().lower().split())


def validate_result(payload: Dict[str, Any]) -> Optional[str]:
    if not isinstance(payload, dict):
        return "Result is not a JSON object"

    questions = payload.get("questions")
    if not isinstance(questions, list) or len(questions) != 2:
        return "Result must contain exactly 2 questions"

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

        normalized_values = [_normalize_text(options[key]) for key in ("A", "B", "C", "D")]
        if len(set(normalized_values)) != 4:
            return f"Question {idx} options must be unique"
        if any(value not in ALLOWED_DIRECTIONS for value in normalized_values):
            return f"Question {idx} contains a direction outside the allowed set"
        if _normalize_text(options[answer]) not in ALLOWED_DIRECTIONS:
            return f"Question {idx} correct option is invalid"
    return None


def write_jsonl(records: List[Dict[str, Any]], output_path: Path) -> None:
    ensure_dir(output_path)
    with open(output_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_jsonl(records: List[Dict[str, Any]], output_path: Path) -> None:
    ensure_dir(output_path)
    with open(output_path, "a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_output_records(image_path: Path, payload: Optional[Dict[str, Any]], raw_output: Optional[str], error: Optional[str]) -> List[Dict[str, Any]]:
    if payload and not error:
        questions = payload.get("questions", [])
        records: List[Dict[str, Any]] = []
        for item in questions:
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
    parser = argparse.ArgumentParser(description="Generate spatial relation questions for selected drone images.")
    parser.add_argument(
        "--output",
        type=str,
        default="/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/spatial_relation_questions.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--base_url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument("--timeout_sec", type=int, default=120)
    parser.add_argument("--max_image_edge", type=int, default=1600)
    parser.add_argument("--image_quality", type=int, default=85)
    parser.add_argument("--image_detail", type=str, default="low", choices=["low", "high", "auto"])
    parser.add_argument("--allow_large_image", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_tokens", type=int, default=900)
    parser.add_argument("--prompt_file", type=str, default=None)
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N selected images.")
    parser.add_argument("--image_dir", type=str, default=None, help="Override image source with one directory and sample randomly from it.")
    parser.add_argument("--sample_count", type=int, default=10, help="Random sample count when --image_dir is used.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used when sampling from --image_dir.")
    parser.add_argument("--dry_run", action="store_true", help="Only print selected images and exit.")
    args = parser.parse_args()

    prompt_template = DEFAULT_PROMPT_TEMPLATE
    if args.prompt_file:
        prompt_template = Path(args.prompt_file).read_text(encoding="utf-8").strip()

    selected_images = collect_target_images(
        image_dir=Path(args.image_dir) if args.image_dir else None,
        sample_count=args.sample_count,
        seed=args.seed,
    )
    if args.limit and args.limit > 0:
        selected_images = selected_images[: args.limit]

    print(f"[INFO] Selected {len(selected_images)} images.")
    for item in selected_images:
        print(
            f"[INFO] {item['dataset']}/{item['subset']} "
            f"{item['sample_position']}: {item['image_path'].name}"
        )

    if args.dry_run:
        print("[DONE] Dry run only. No API request sent.")
        return

    generator = ChatGPTSpatialRelation(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        timeout_sec=args.timeout_sec,
        max_image_edge=args.max_image_edge,
        image_quality=args.image_quality,
        image_detail=args.image_detail,
        allow_large_image=args.allow_large_image,
    )

    output_path = Path(args.output)
    ensure_dir(output_path)

    num_ok = 0
    num_fail = 0

    for index, item in enumerate(selected_images, 1):
        image_path = item["image_path"]
        image_size = get_image_size(image_path)
        prompt = build_prompt(
            image_path=image_path,
            width=image_size["width"],
            height=image_size["height"],
            prompt_template=prompt_template,
        )

        print(f"[{index}/{len(selected_images)}] Processing {image_path}")

        try:
            generation = generator.generate(
                image_path=image_path,
                prompt=prompt,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            parsed = generation["parsed"]
            raw_text = generation["raw_text"]
            error = validate_result(parsed)
            ok = error is None
        except Exception as exc:
            parsed = None
            raw_text = None
            error = str(exc)
            ok = False

        if ok:
            num_ok += 1
            image_records = build_output_records(
                image_path=image_path,
                payload=parsed,
                raw_output=None,
                error=None,
            )
        else:
            num_fail += 1
            image_records = build_output_records(
                image_path=image_path,
                payload=None,
                raw_output=raw_text,
                error=error,
            )
        append_jsonl(image_records, output_path)

    print(f"[DONE] Wrote records to {output_path}")
    print(f"[DONE] Success: {num_ok}, Failed: {num_fail}")


if __name__ == "__main__":
    main()
