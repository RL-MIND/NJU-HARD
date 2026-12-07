#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Renew classification MCQ options with image-grounded distractors via API."""

import argparse
import base64
import json
import mimetypes
import os
import random
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
DEFAULT_INPUT = "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/classification_questions.jsonl"
DEFAULT_OUTPUT = "/data1/yunkai/zhumeiyi/zhumeiyi_drone/output/classification_questions_renewed.jsonl"
SUPPORTED_CLASSES = ("pedestrian", "car", "bus", "truck")
CLASS_ID_TO_NAME = {
    "0": "pedestrian",
    "2": "car",
    "5": "bus",
    "7": "truck",
}
BBOX_PATTERN = re.compile(r"Bounding box:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]")
WORD_PATTERN = re.compile(r"[A-Za-z-]+")
TOKEN_TO_CLASS = {
    "pedestrian": "pedestrian",
    "pedestrians": "pedestrian",
    "person": "pedestrian",
    "people": "pedestrian",
    "human": "pedestrian",
    "walker": "pedestrian",
    "walking": None,
    "car": "car",
    "cars": "car",
    "automobile": "car",
    "automobiles": "car",
    "bus": "bus",
    "buses": "bus",
    "coach": "bus",
    "coaches": "bus",
    "truck": "truck",
    "trucks": "truck",
    "lorry": "truck",
    "lorries": "truck",
}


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


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                item = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Line {line_no} is not a JSON object")
            records.append(item)
    return records


def load_done_keys(path: Path) -> Set[Tuple[str, str]]:
    if not path.exists():
        return set()

    done: Set[Tuple[str, str]] = set()
    for item in load_jsonl(path):
        image = item.get("image")
        question = item.get("question")
        if isinstance(image, str) and isinstance(question, str):
            done.add((image, question))
    return done


def parse_bbox_from_question(question: str) -> List[int]:
    match = BBOX_PATTERN.search(question)
    if match is None:
        raise ValueError("Failed to parse bounding box from question")
    return [int(match.group(i)) for i in range(1, 5)]


def extract_base_class(text: str) -> Optional[str]:
    tokens = [token.lower() for token in WORD_PATTERN.findall(text)]
    matches = []
    for token in tokens:
        mapped = TOKEN_TO_CLASS.get(token)
        if mapped is not None:
            matches.append(mapped)
    unique = list(dict.fromkeys(matches))
    if len(unique) != 1:
        return None
    return unique[0]


def normalize_option_text(text: str) -> str:
    return " ".join(text.strip().split())


def style_of_option(text: str, base_class: str) -> Optional[str]:
    tokens = WORD_PATTERN.findall(normalize_option_text(text))
    if len(tokens) == 1:
        return "single"
    if len(tokens) >= 2:
        return "phrase"
    return None


def validate_result(
    payload: Dict[str, Any],
    original_question: str,
    original_answer: str,
    correct_class: str,
) -> Optional[str]:
    if not isinstance(payload, dict):
        return "Result is not a JSON object"

    question = payload.get("question")
    options = payload.get("options")
    answer = payload.get("answer")

    if question != original_question:
        return "Question text changed"
    if answer != original_answer:
        return "Answer letter changed"
    if not isinstance(options, dict) or set(options.keys()) != {"A", "B", "C", "D"}:
        return "Options must contain exactly A/B/C/D"

    for key in ("A", "B", "C", "D"):
        value = options.get(key)
        if not isinstance(value, str) or not value.strip():
            return f"Option {key} is empty"

    return None


def build_prompt(
    original_question: str,
    original_options: Dict[str, str],
    original_answer: str,
    correct_class: str,
) -> str:
    original_options_block = json.dumps(original_options, ensure_ascii=False, indent=2)
    return f"""
You are revising an existing drone-view object classification multiple-choice question.

You are given:
1. the full image;
2. a crop of the target object from the reference bounding box;
3. the original question text;
4. the original answer options;
5. the fixed correct answer letter and the fixed true class.

Original question:
{original_question}

Original options:
{original_options_block}

Fixed correct answer letter: {original_answer}
Fixed true class for the correct answer: {correct_class}

Task:
Rewrite the three incorrect answer options so they are more image-grounded and more discriminative, while keeping the correct answer semantically correct.

Hard rules:
- Keep the question text exactly unchanged.
- Keep the answer letter exactly unchanged: {original_answer}.
- The option at letter {original_answer} must remain a correct {correct_class}.
- Use the 4 base classes exactly once each across the 4 options:
  pedestrian, car, bus, truck.
- Focus on revising the three incorrect options.
- For each incorrect option, you may use either of these two evidence sources:
  1. a real visible distractor object elsewhere in the image;
  2. a realistic visual confusion suggested by the target crop, meaning what category the target could plausibly be mistaken for.
- These two evidence sources have equal priority. Neither is preferred over the other.
- You may mix the two evidence sources across the three incorrect options if that produces more truthful and discriminative distractors.
- You may slightly refine the correct option with a short visual modifier only if that modifier is truly supported by the image or the reference crop.
- If you cannot ground short modifiers reliably for all four options, then use the simple single-word style for all four options.
- If you choose the modified-phrase style, every option must be a short natural phrase that clearly indicates one category among pedestrian, car, bus, and truck, such as "small white car", "dark-clothed pedestrian", or "person walking".
- All 4 options must use the same style and the same rough level of detail:
  either all single nouns, or all short modified noun phrases.
- Do not invent unsupported colors, sizes, or attributes.
- Do not mention coordinates, bounding boxes, or image positions in the options.
- Do not output explanations.

Output format:
{{
  "question": "{original_question}",
  "options": {{
    "A": "<option text>",
    "B": "<option text>",
    "C": "<option text>",
    "D": "<option text>"
  }},
  "answer": "{original_answer}"
}}

Output only valid JSON.
""".strip()


class ClassificationOptionRenewer:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout_sec: int = 120,
        max_image_edge: int = 2048,
        crop_max_edge: int = 1024,
        image_quality: int = 85,
        image_detail: str = "low",
        crop_detail: str = "high",
    ):
        self.model = model
        self.max_image_edge = max_image_edge
        self.crop_max_edge = crop_max_edge
        self.image_quality = image_quality
        self.image_detail = image_detail
        self.crop_detail = crop_detail
        self.client = OpenAI(
            api_key=api_key,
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

    def _image_to_data_url(self, image: Image.Image, max_edge: int) -> str:
        image = image.convert("RGB")
        if max(image.size) > max_edge:
            image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=self.image_quality)
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{encoded}"

    def _file_to_data_url(self, path: Path) -> str:
        mime, _ = mimetypes.guess_type(str(path))
        if not mime:
            mime = "image/jpeg"

        with Image.open(path) as img:
            return self._image_to_data_url(img, max_edge=self.max_image_edge)

    def _crop_to_data_url(self, image_path: Path, bbox: List[int]) -> str:
        with Image.open(image_path) as img:
            width, height = img.size
            box_w = bbox[2] - bbox[0]
            box_h = bbox[3] - bbox[1]
            pad_x = max(24, int(round(box_w * 0.8)))
            pad_y = max(24, int(round(box_h * 0.8)))
            left = max(0, bbox[0] - pad_x)
            top = max(0, bbox[1] - pad_y)
            right = min(width, bbox[2] + pad_x)
            bottom = min(height, bbox[3] + pad_y)
            crop = img.crop((left, top, right, bottom))
            return self._image_to_data_url(crop, max_edge=self.crop_max_edge)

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
        objects = []
        seen = set()

        for idx, char in enumerate(text):
            if char not in "[{":
                continue
            try:
                obj, end = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                continue
            marker = (idx, end)
            if marker in seen:
                continue
            seen.add(marker)
            objects.append(obj)

        for obj in objects:
            if isinstance(obj, dict) and {"question", "options", "answer"} <= set(obj.keys()):
                return obj

        for obj in reversed(objects):
            if isinstance(obj, dict):
                return obj

        return {"raw_output": raw_text}

    def renew(
        self,
        image_path: Path,
        bbox: List[int],
        original_question: str,
        original_options: Dict[str, str],
        original_answer: str,
        correct_class: str,
        temperature: float = 0.1,
        max_tokens: int = 320,
        max_rounds: int = 3,
    ) -> Dict[str, Any]:
        full_data_url = self._file_to_data_url(image_path)
        crop_data_url = self._crop_to_data_url(image_path, bbox)
        base_prompt = build_prompt(
            original_question=original_question,
            original_options=original_options,
            original_answer=original_answer,
            correct_class=correct_class,
        )

        messages: List[Dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": base_prompt},
                    {"type": "image_url", "image_url": {"url": full_data_url, "detail": self.image_detail}},
                    {"type": "image_url", "image_url": {"url": crop_data_url, "detail": self.crop_detail}},
                ],
            }
        ]

        last_error = "Unknown error"
        last_raw_text = ""

        for _ in range(max_rounds):
            response = self._chat_with_retry(messages=messages, temperature=temperature, max_tokens=max_tokens)
            choice = response.choices[0]
            raw_text = choice.message.content.strip() if getattr(choice, "message", None) else ""
            parsed = self._parse_response(raw_text)
            error = validate_result(
                payload=parsed,
                original_question=original_question,
                original_answer=original_answer,
                correct_class=correct_class,
            )
            if error is None:
                return {"raw_text": raw_text, "parsed": parsed}

            last_error = error
            last_raw_text = raw_text
            messages.append({"role": "assistant", "content": raw_text})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Your previous output was invalid: {error}. "
                                "Re-output only valid JSON that keeps the question unchanged and keeps the same correct answer letter."
                            ),
                        }
                    ],
                }
            )

        raise ValueError(f"{last_error}. Raw output: {last_raw_text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Renew classification options with image-grounded API revisions.")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="Input JSONL path.")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output JSONL path.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Model name.")
    parser.add_argument("--base_url", type=str, default=os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL), help="API base URL.")
    parser.add_argument("--api_key", type=str, default=os.getenv("OPENAI_API_KEY", DEFAULT_API_KEY), help="API key.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N input records.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the output file before writing.")
    parser.add_argument("--dry_run", action="store_true", help="Only inspect input records and exit.")
    args = parser.parse_args()

    random.seed(args.seed)

    input_path = Path(args.input)
    output_path = Path(args.output)
    records = load_jsonl(input_path)
    if args.limit and args.limit > 0:
        records = records[: args.limit]

    done_keys = set()
    if not args.overwrite:
        done_keys = load_done_keys(output_path)

    print(f"[INFO] Loaded {len(records)} input records from {input_path}")
    if done_keys:
        print(f"[INFO] Found {len(done_keys)} existing output records in {output_path}")

    prepared = []
    for item in records:
        image = item.get("image")
        question = item.get("question")
        options = item.get("options")
        answer = item.get("answer")

        if not isinstance(image, str) or not isinstance(question, str):
            continue
        if not isinstance(options, dict) or answer not in {"A", "B", "C", "D"}:
            continue
        if (image, question) in done_keys:
            continue

        correct_option = options.get(answer)
        if not isinstance(correct_option, str):
            continue
        correct_class = extract_base_class(correct_option)
        if correct_class is None:
            continue

        bbox = parse_bbox_from_question(question)
        image_path = Path(image)
        prepared.append(
            {
                "image_path": image_path,
                "question": question,
                "options": options,
                "answer": answer,
                "bbox": bbox,
                "correct_class": correct_class,
            }
        )

    print(f"[INFO] Prepared {len(prepared)} records for renewal.")
    for sample in prepared[:5]:
        print(f"[INFO] {sample['image_path']} | answer={sample['answer']} | class={sample['correct_class']}")

    if args.dry_run:
        print("[DONE] Dry run only. No API call made.")
        return

    if args.overwrite:
        reset_output_file(output_path)
    else:
        ensure_dir(output_path)

    renewer = ClassificationOptionRenewer(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
    )

    num_ok = 0
    num_fail = 0

    for index, item in enumerate(prepared, 1):
        image_path = item["image_path"]
        print(f"[{index}/{len(prepared)}] Renewing {image_path}")
        try:
            result = renewer.renew(
                image_path=image_path,
                bbox=item["bbox"],
                original_question=item["question"],
                original_options=item["options"],
                original_answer=item["answer"],
                correct_class=item["correct_class"],
            )
            parsed = result["parsed"]
            record = {
                "image": str(image_path),
                "question": parsed["question"],
                "options": parsed["options"],
                "answer": parsed["answer"],
            }
            append_jsonl([record], output_path)
            num_ok += 1
        except Exception as exc:
            num_fail += 1
            print(f"[WARN] Failed on {image_path}: {exc}")

    print(f"[DONE] ok={num_ok} fail={num_fail} output={output_path}")


if __name__ == "__main__":
    main()
