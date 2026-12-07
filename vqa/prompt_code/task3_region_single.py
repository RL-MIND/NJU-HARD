#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPT-based region-level single-question generator for selected drone images."""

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
DEFAULT_OUTPUT = "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/task3_region_single_questions.jsonl"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jp2"}
ALLOWED_CONDITIONS = [
    "has the highest traffic density",
    "is most likely congested",
    "has the densest crowd gathering",
    "is the most active region",
    "is the most sparsely occupied region",
    "is the most blocked or inaccessible region",
    "has the most concentrated parked vehicles",
    "is the most inactive or abandoned-looking region",
]

DATASET_SPECS = [
    {
        "dataset": "NJU-xianlin",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/NJU-xianlin/images"),
        "subsets": ["1", "2", "3", "4", "5", "6"],
    },
    {
        "dataset": "UAV-BASE-13",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/UAV-BASE-13/images"),
        "subsets": ["1", "2", "5", "6"],
    },
    {
        "dataset": "UAV-BASE-14",
        "root": Path("/data1/yunkai/zhumeiyi/zhumeiyi_drone/dataset/UAV-BASE-14/images"),
        "subsets": ["1", "3", "4", "5", "6", "7", "9"],
    },
]

DEFAULT_PROMPT_TEMPLATE = """
You are a dataset constructor for Drone-view VQA.

Image metadata:
- Image file: {image_path}
- Image resolution: {width} x {height}

Your task is to generate exactly 1 multiple-choice question for region-level situation understanding.

Goal:
1. Identify 4 candidate regions in the image that can each be uniquely described in natural language.
2. Create 1 multiple-choice question based on exactly one condition from the fixed closed set of region-state conditions.
3. Ask the user to choose which candidate region best matches that condition.

Fixed closed set of allowed region-state conditions:
- has the highest traffic density
- is most likely congested
- has the densest crowd gathering
- is the most active region
- is the most sparsely occupied region
- is the most blocked or inaccessible region
- has the most concentrated parked vehicles
- is the most inactive or abandoned-looking region

Core anti-bias principle:
- The options must only help locate the regions.
- The options must NOT describe the target state itself.
- A user should NOT be able to guess the correct answer from the option wording alone without looking at the image.

Region selection rules:
1. Each candidate region must truly exist in the image.
2. Each candidate region must be uniquely identifiable by its natural-language description.
3. Region descriptions may use image-position cues, such as top-left, top-right, bottom-left, bottom-right, center-left, or center-right, but must not rely only on position words.
4. Prefer combining position cues with stable visible scene context, such as buildings, roads, intersections, pathways, parking structures, open paved areas, vegetation boundaries, walls, or other fixed landmarks.
5. Region descriptions must be neutral and refer only to location, geometry, or stable scene context.
6. Do NOT include temporary state cues in the options, such as:
   - crowded, sparse, dense, busy, blocked, jammed, active, inactive, abandoned
   - parked vehicles, line of cars, scattered cars, heavy traffic, smooth traffic
   - crowd, gathering, dispersing, empty, inaccessible
7. Do NOT reveal the target condition in the option text.
8. Do NOT use candidate regions that overlap too heavily or are too similar to distinguish reliably.
9. The 4 candidate regions should be as comparable as possible in type and scale, especially with respect to the chosen condition.
10. All 4 options should be plausible candidates for the question. Do not include obviously irrelevant regions.

Question construction rules:
1. Generate exactly 1 question.
2. The question must use exactly one condition from the fixed closed set above.
3. The question must ask about region-level state, not about single-object properties.
4. The wording must be neutral and must not reveal the answer.
5. Exactly one option must be correct.
6. The answer must be determined only from visual evidence in the image.
7. Do not output explanations.

Leakage self-check:
Before finalizing the output, check the following:
1. If the correct answer can be guessed from the option wording alone, regenerate.
2. If one option contains stronger state-related words than the others, regenerate.
3. If one option is obviously irrelevant to the question, regenerate.
4. If the 4 regions are not comparable enough for a fair choice, regenerate.

Output format:
{{
  "question": "<question based on one fixed region-state condition>",
  "options": {{
    "A": "<region description>",
    "B": "<region description>",
    "C": "<region description>",
    "D": "<region description>"
  }},
  "answer": "A|B|C|D"
}}

Output only valid JSON.
Do not output any explanation.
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


def collect_target_images(seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []

    for spec in DATASET_SPECS:
        for subset in spec["subsets"]:
            subset_dir = spec["root"] / subset
            if not subset_dir.exists():
                raise FileNotFoundError(f"Missing image directory: {subset_dir}")

            images = sorted(
                path for path in subset_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTS
            )
            if not images:
                raise FileNotFoundError(f"No images found in {subset_dir}")

            sample_count = min(12, len(images))
            for image_path in sorted(rng.sample(images, sample_count)):
                selected.append(
                    {
                        "dataset": spec["dataset"],
                        "subset": subset,
                        "image_path": image_path,
                    }
                )
    return selected


class ChatGPTRegionSingle:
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
            if char not in "{[":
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
            if isinstance(obj, dict) and ("question" in obj or obj == {}):
                return obj

        for obj in reversed(objs):
            if isinstance(obj, dict):
                return obj

        return {"raw_output": raw_text}


def build_prompt(image_path: Path, width: int, height: int, prompt_template: str) -> str:
    return prompt_template.format(
        image_path=str(image_path),
        width=width,
        height=height,
    )


def validate_result(payload: Dict[str, Any]) -> Optional[str]:
    if not isinstance(payload, dict):
        return "Result is not a JSON object"
    if payload == {}:
        return "Model returned fallback empty object"

    question = payload.get("question")
    options = payload.get("options")
    answer = payload.get("answer")

    if not isinstance(question, str) or not question.strip():
        return "Question text is missing"
    if not isinstance(options, dict) or set(options.keys()) != {"A", "B", "C", "D"}:
        return "Options must contain exactly A/B/C/D"
    if answer not in {"A", "B", "C", "D"}:
        return "Answer must be one of A/B/C/D"
    if any(not isinstance(options[key], str) or not options[key].strip() for key in ("A", "B", "C", "D")):
        return "All options must be non-empty strings"

    normalized_options = [" ".join(options[key].strip().lower().split()) for key in ("A", "B", "C", "D")]
    if len(set(normalized_options)) != 4:
        return "All options must be unique"

    return None


def build_output_records(image_path: Path, payload: Optional[Dict[str, Any]], raw_output: Optional[str], error: Optional[str]) -> List[Dict[str, Any]]:
    if payload and not error and payload != {}:
        return [
            {
                "image": str(image_path),
                "question": payload.get("question"),
                "options": payload.get("options"),
                "answer": payload.get("answer"),
            }
        ]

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
    parser = argparse.ArgumentParser(description="Generate region-level single questions for selected drone images.")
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
    parser.add_argument("--max_tokens", type=int, default=700)
    parser.add_argument("--prompt_file", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for image sampling.")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N selected images.")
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

    generator = ChatGPTRegionSingle(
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
        print(f"[{index}/{len(selected_images)}] Processing {image_path}")

        try:
            with Image.open(image_path) as img:
                width, height = img.size
            prompt = build_prompt(
                image_path=image_path,
                width=width,
                height=height,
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
            error = validate_result(parsed)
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
