import json
import re
from typing import Any, Optional

from app.answer_norm import normalize_answer
from app.json_guard import (
    FALLBACK_REF_SAMPLES,
    FALLBACK_SOLUTION,
    normalize_solution,
    parse_model_json,
)


RISKY_PHRASES = (
    "不对",
    "重新计算",
    "重新检查",
    "重新审视",
    "可能是",
    "不确定",
    "说明我理解错",
)

STRONG_OPTION_CONCLUSION_PATTERNS = (
    r"(?:故选|因此(?:应)?选|所以(?:应)?选|应选|正确答案(?:是|为)?|答案(?:是|为)?)"
    r"\s*[:：]?\s*[“\"']?\s*([A-D])\s*(?:项|选项)?",
    r"只有\s*([A-D])\s*(?:项|选项)\s*(?:正确|错误|符合|不符合)",
)

ITEM_PREFIX_PATTERN = (
    r"(?:^|[\n；;])\s*(?:第\s*)?"
    r"([0-9一二三四五六七八九十]+)"
    r"\s*(?:[.、）)]|题|小题)"
)

CHINESE_DIGITS = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def parse_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    cleaned = re.sub(
        r"<think>.*?</think>", "", raw_text, flags=re.IGNORECASE | re.DOTALL
    )
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned).strip()
    candidates = []
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end >= start:
        candidates.append(cleaned[start : end + 1])
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            parsed, length = decoder.raw_decode(cleaned[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
        candidates.append(cleaned[match.start() : match.start() + length])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def has_repetition(text: str, min_chars: int = 12, repeats: int = 4) -> bool:
    compact = re.sub(r"\s+", "", str(text or ""))
    if len(compact) < min_chars * repeats:
        return False
    for size in range(min_chars, min(48, len(compact) // repeats) + 1):
        for start in range(0, len(compact) - size * repeats + 1):
            piece = compact[start : start + size]
            if piece and piece * repeats in compact:
                return True
    return False


def truncate_at_risky_loop(text: str) -> str:
    if not text:
        return text
    earliest = None
    for phrase in RISKY_PHRASES:
        index = text.find(phrase)
        if index != -1:
            earliest = index if earliest is None else min(earliest, index)
    if earliest is None:
        return text
    prefix = text[:earliest].rstrip(" ，,。；;\n")
    return prefix or text


def infer_single_option_from_solution(solution: str) -> str:
    if not solution:
        return ""
    matches: list[tuple[int, str]] = []
    for pattern in STRONG_OPTION_CONCLUSION_PATTERNS:
        for match in re.finditer(pattern, solution, flags=re.IGNORECASE):
            matches.append((match.start(), match.group(1).upper()))
    if not matches:
        return ""
    return sorted(matches, key=lambda item: item[0])[-1][1]


def _item_index(value: str) -> int:
    value = str(value or "").strip()
    if value.isdigit():
        return int(value)
    if value == "十":
        return 10
    if value.startswith("十") and len(value) == 2:
        return 10 + CHINESE_DIGITS.get(value[1], 0)
    if value.endswith("十") and len(value) == 2:
        return CHINESE_DIGITS.get(value[0], 0) * 10
    if "十" in value and len(value) == 3:
        return CHINESE_DIGITS.get(value[0], 0) * 10 + CHINESE_DIGITS.get(
            value[2], 0
        )
    return CHINESE_DIGITS.get(value, 0)


def infer_multi_options_from_solution(solution: str) -> str:
    if not solution:
        return ""
    matches = list(re.finditer(ITEM_PREFIX_PATTERN, solution))
    if len(matches) < 2:
        return ""

    inferred: list[tuple[int, str]] = []
    for index, match in enumerate(matches):
        item_number = _item_index(match.group(1))
        if item_number <= 0:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(solution)
        segment = solution[match.end() : end]
        option = infer_single_option_from_solution(segment)
        if not option:
            direct = re.findall(
                r"(?:[→⇒]|故选|选|答案(?:是|为)?|正确答案(?:是|为)?)"
                r"\s*[:：]?\s*([A-D])\s*(?:项|选项)?",
                segment,
                flags=re.IGNORECASE,
            )
            if direct:
                option = direct[-1].upper()
        if not option:
            judgement = re.findall(
                r"([A-D])\s*(?:项|选项)?\s*(?:正确|错误|符合|不符合)",
                segment,
                flags=re.IGNORECASE,
            )
            if len(set(judgement)) == 1:
                option = judgement[-1].upper()
        if option:
            inferred.append((item_number, option))

    if len(inferred) < 2:
        return ""
    deduped = {}
    for item_number, option in inferred:
        deduped[item_number] = option
    return " ".join(
        f"{item_number}.{option}" for item_number, option in sorted(deduped.items())
    )


def align_answer_with_solution(answer: str, solution: str) -> str:
    normalized = normalize_answer(answer)
    if not normalized:
        return infer_multi_options_from_solution(
            solution
        ) or infer_single_option_from_solution(solution)
    if not re.fullmatch(r"[A-D]", normalized):
        return normalized
    inferred = infer_single_option_from_solution(solution)
    if inferred and inferred != normalized:
        return inferred
    return normalized


def risk_reasons(result: dict[str, Any]) -> list[str]:
    reasons = []
    solution = str(result.get("solution") or "")
    if any(phrase in solution for phrase in RISKY_PHRASES):
        reasons.append("risky_self_correction")
    if has_repetition(solution):
        reasons.append("solution_repetition")
    if has_repetition(str(result.get("ref_samples") or "")):
        reasons.append("ref_repetition")
    if not str(result.get("answer") or "").strip():
        reasons.append("missing_answer")
    if not str(result.get("solution") or "").strip():
        reasons.append("missing_solution")
    if not str(result.get("ref_samples") or "").strip():
        reasons.append("missing_ref_samples")
    return reasons


def clean_guarded_result(result: dict[str, Any]) -> dict[str, str]:
    raw_solution = str(result.get("solution") or "")
    raw_refs = str(result.get("ref_samples") or "")

    if any(phrase in raw_solution for phrase in RISKY_PHRASES) or has_repetition(
        raw_solution
    ):
        raw_solution = truncate_at_risky_loop(raw_solution)
    if has_repetition(raw_refs):
        raw_refs = FALLBACK_REF_SAMPLES

    solution = normalize_solution(raw_solution or FALLBACK_SOLUTION)
    answer = align_answer_with_solution(str(result.get("answer") or ""), solution)
    ref_samples = raw_refs.strip() or FALLBACK_REF_SAMPLES
    return {
        "answer": answer,
        "solution": solution,
        "ref_samples": ref_samples,
    }


def parse_and_guard(raw_text: str) -> tuple[dict[str, str], list[str]]:
    parsed = parse_json_object(raw_text)
    if parsed is None:
        parsed = parse_model_json(raw_text)
    guarded = clean_guarded_result(parsed)
    return guarded, risk_reasons(guarded)

