import json
import re
from typing import Any, Optional


SOLUTION_CORE_HEADING = "## 考点总结/核心思路"
SOLUTION_STEPS_HEADING = "## 解题步骤"
FALLBACK_SOLUTION = (
    f"{SOLUTION_CORE_HEADING}\n未能完整识别题目内容。\n\n"
    f"{SOLUTION_STEPS_HEADING}\n请检查题目图片是否清晰、完整后重新提交。"
)
FALLBACK_REF_SAMPLES = (
    "同类题：请提供清晰、完整的题目图片。\n\n答案：暂无法生成。"
)


def _extract_answer(raw_text: str) -> str:
    option_patterns = (
        r'(?i)["\']?answer["\']?\s*[:：]\s*["\']?\s*([ABCD])(?:\s*项)?',
        r"(?:答案(?:是|为)?|故选|选择)\s*[:：]?\s*([ABCD])(?:\s*项)?",
    )
    for pattern in option_patterns:
        option = re.search(pattern, raw_text)
        if option:
            return option.group(1).upper()

    mark = re.search(
        r'(?:["\']?answer["\']?\s*[:：]|答案(?:是|为)?|判断)\s*["\']?\s*([√×])',
        raw_text,
        flags=re.IGNORECASE,
    )
    if mark:
        return mark.group(1)

    judgment = re.search(
        r"(?:答案(?:是|为)?|判断)\s*[:：]?\s*(正确|错误|对|错)", raw_text
    )
    if judgment:
        return "√" if judgment.group(1) in {"正确", "对"} else "×"
    return ""


def _strip_wrappers(raw_text: str) -> str:
    cleaned = re.sub(
        r"<think>.*?</think>", "", raw_text, flags=re.IGNORECASE | re.DOTALL
    )
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s*```\s*$", "", cleaned).strip()


def _json_candidates(cleaned: str) -> list[str]:
    candidates: list[str] = []
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end >= start:
        candidates.append(cleaned[start : end + 1])

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            _, length = decoder.raw_decode(cleaned[match.start() :])
        except json.JSONDecodeError:
            continue
        candidates.append(cleaned[match.start() : match.start() + length])
    return candidates


def _parse_candidate(candidate: str) -> Optional[dict]:
    variants = [candidate]
    escaped = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", candidate)
    if escaped != candidate:
        variants.append(escaped)

    for variant in variants:
        try:
            parsed = json.loads(variant)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _loose_fields(cleaned: str) -> Optional[dict]:
    pattern = re.compile(
        r'["\']answer["\']\s*:\s*(?P<qa>["\'])(?P<answer>.*?)(?P=qa)\s*,\s*'
        r'["\']solution["\']\s*:\s*(?P<qs>["\'])(?P<solution>.*?)(?P=qs)\s*,\s*'
        r'["\']ref_samples["\']\s*:\s*(?P<qr>["\'])(?P<refs>.*?)(?P=qr)\s*}',
        flags=re.IGNORECASE | re.DOTALL,
    )
    match = pattern.search(cleaned)
    if not match:
        return None

    def clean_value(value: str) -> str:
        return value.replace(r"\n", "\n").replace(r'\"', '"').strip()

    return {
        "answer": clean_value(match.group("answer")),
        "solution": clean_value(match.group("solution")),
        "ref_samples": clean_value(match.group("refs")),
    }


def _as_text(value: Any, default: str) -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip() or default
    return json.dumps(value, ensure_ascii=False)


def normalize_solution(value: object) -> str:
    """Return a solution with the two headings required by the evaluator."""
    text = str(value or "").strip()
    if not text:
        return FALLBACK_SOLUTION

    step_match = re.search(
        r"(?:^|\n)\s*#{0,6}\s*解题步骤\s*[:：]?\s*",
        text,
        flags=re.IGNORECASE,
    )
    if step_match:
        core = text[: step_match.start()].strip()
        steps = text[step_match.end() :].strip()
        core = re.sub(
            r"^\s*#{0,6}\s*(?:考点总结(?:\s*/\s*核心思路)?|核心思路)"
            r"\s*[:：]?\s*",
            "",
            core,
            flags=re.IGNORECASE,
        ).strip()
    else:
        core = "结合题干识别所考知识点，按题目条件选择合适方法。"
        steps = re.sub(
            r"^\s*#{0,6}\s*(?:考点总结(?:\s*/\s*核心思路)?|核心思路)"
            r"\s*[:：]?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()

    if not core:
        core = "结合题干识别所考知识点，按题目条件选择合适方法。"
    if not steps:
        steps = "按题目条件逐步推导，并核对最终答案。"
    return (
        f"{SOLUTION_CORE_HEADING}\n{core}\n\n"
        f"{SOLUTION_STEPS_HEADING}\n{steps}"
    )


def extract_complete_string_field(
    raw_text: str, field_name: str
) -> Optional[str]:
    """Return a JSON string field only after its closing quote has arrived.

    This is intentionally stricter than ``parse_model_json``.  It is used while
    vLLM is still streaming, so accepting an incomplete or loosely formatted
    value would make it impossible to correct data already sent to the client.
    """
    if not isinstance(raw_text, str) or not raw_text:
        return None

    decoder = json.JSONDecoder()
    pattern = re.compile(rf'"{re.escape(field_name)}"\s*:\s*')
    for match in pattern.finditer(raw_text):
        try:
            value, _ = decoder.raw_decode(raw_text[match.end() :])
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, str):
            return value
    return None


def _fallback(raw_text: str) -> dict:
    return {
        "answer": _extract_answer(raw_text),
        "solution": FALLBACK_SOLUTION,
        "ref_samples": FALLBACK_REF_SAMPLES,
    }


def parse_model_json(raw_text: str) -> dict:
    if not isinstance(raw_text, str):
        return _fallback("")

    cleaned = _strip_wrappers(raw_text)
    parsed = None
    for candidate in _json_candidates(cleaned):
        parsed = _parse_candidate(candidate)
        if parsed is not None:
            break
    if parsed is None:
        parsed = _loose_fields(cleaned)
    if parsed is None:
        return _fallback(raw_text)

    answer_value = parsed.get("answer")
    if answer_value is None:
        answer = _extract_answer(raw_text)
    elif isinstance(answer_value, str):
        answer = answer_value.strip()
    else:
        answer = json.dumps(answer_value, ensure_ascii=False)

    return {
        "answer": answer,
        "solution": normalize_solution(
            _as_text(parsed.get("solution"), FALLBACK_SOLUTION)
        ),
        "ref_samples": _as_text(
            parsed.get("ref_samples"), FALLBACK_REF_SAMPLES
        ),
    }
