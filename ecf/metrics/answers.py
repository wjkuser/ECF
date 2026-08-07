"""One answer-normalization and scoring implementation for every evaluator."""

from __future__ import annotations

import ast
import re
import string
from typing import Optional, Sequence

_GOLD_SPLIT = re.compile(r"\s*(?:\||;|\n|\r\n)\s*")


def parse_gold_answers(value: object) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    if text.startswith("[") or text.startswith("("):
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            parsed = None
        if isinstance(parsed, (list, tuple, set)):
            return [str(item).strip() for item in parsed if str(item).strip()]
        if isinstance(parsed, str) and parsed.strip():
            return [parsed.strip()]
    labels = [part.strip() for part in _GOLD_SPLIT.split(text) if part.strip()]
    return labels or [text]


def extract_answer(value: object) -> str:
    text = str(value or "").strip()
    for marker in ("<|im_end|>", "<|endoftext|>", "</s>"):
        if marker in text:
            text = text.split(marker, 1)[0].strip()
    for marker in ("<|im_start|>", "<s>"):
        text = text.replace(marker, " ")
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    for pattern in (r"simple\s+answer\s*:", r"final\s+answer\s*:", r"answer\s*:"):
        matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
        if matches:
            text = text[matches[-1].end() :].strip()
            break
    return text.strip().strip(".。,:;；")


def normalize_text(value: object) -> str:
    text = re.sub(r"\s+", "", str(value or "").lower())
    return text.translate(str.maketrans("", "", string.punctuation)).strip()


def _substring_match(left: str, right: str) -> bool:
    if not left or not right or (left not in right and right not in left):
        return False
    return min(len(left), len(right)) * 2 >= max(len(left), len(right))


def _pure_number(value: object) -> bool:
    try:
        float(str(value or "").strip().replace(",", ""))
    except ValueError:
        return False
    return bool(str(value or "").strip())


def _digits(value: object) -> str:
    return re.sub(r"\D+", "", str(value or ""))


def _levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[j - 1] + 1, previous[j] + 1, previous[j - 1] + (left_char != right_char)
                )
            )
        previous = current
    return previous[-1]


def _digit_match(prediction: object, gold: object) -> bool:
    pred_digits, gold_digits = _digits(prediction), _digits(gold)
    if not pred_digits or not gold_digits:
        return False
    if pred_digits == gold_digits:
        return True
    distance = _levenshtein(pred_digits, gold_digits)
    return (len(gold_digits) >= 4 and distance <= 1) or (
        len(gold_digits) >= 7 and distance / len(gold_digits) <= 0.15
    )


def _yes_no(value: object) -> Optional[str]:
    normalized = normalize_text(value)
    return normalized if normalized in {"yes", "no"} else None


def is_correct(prediction: object, ground_truths: Sequence[str]) -> bool:
    answer = extract_answer(prediction)
    normalized = normalize_text(answer)
    if not normalized:
        return False
    lower = answer.lower()
    for gold in ground_truths:
        yes_no = _yes_no(gold)
        if yes_no is not None:
            has_yes, has_no = "yes" in lower, "no" in lower
            if has_yes and has_no:
                return False
            if (yes_no == "yes" and has_yes) or (yes_no == "no" and has_no):
                return True
            continue
        if _pure_number(gold):
            if _digit_match(answer, gold):
                return True
            continue
        normalized_gold = normalize_text(gold)
        if normalized_gold and (
            normalized == normalized_gold or _substring_match(normalized, normalized_gold)
        ):
            return True
    return False
