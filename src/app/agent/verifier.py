import ast
import json
import re
from typing import Any

from app.agent.tools import match_option
from app.answer_norm import normalize_answer


OPTION_RE = re.compile(r"[A-D]", flags=re.IGNORECASE)
INDEXED_ANSWER_RE = re.compile(
    r"(?:^|[\s;；,，])(?:第)?(?P<idx>\d+)\s*[.、:：]\s*"
    r"(?P<ans>[A-D√×])|[（(](?P<pidx>\d+)[）)]\s*(?P<pans>[A-D√×])",
    flags=re.IGNORECASE,
)
INDEX_PREFIX_RE = re.compile(
    r"(?:^|[\s;；,，])(?:第)?(?P<idx>\d+)\s*[.、:：]|[（(](?P<pidx>\d+)[）)]"
)

SUBJECTIVE_FORMATS = {"proof", "open"}
OBJECTIVE_FORMATS = {
    "option",
    "judge",
    "fill",
    "number",
    "number_with_unit",
    "calculation",
    "reading",
}


def _option_labels(options: Any) -> set[str]:
    if not isinstance(options, dict):
        return set()
    return {
        str(label).strip().upper()
        for label in options
        if re.fullmatch(r"[A-D]", str(label).strip(), flags=re.IGNORECASE)
    }


def _single_option(answer: str) -> str:
    normalized = normalize_answer(answer)
    return normalized if re.fullmatch(r"[A-D]", normalized) else ""


def _indexed_answers(answer: str) -> dict[str, str]:
    normalized = normalize_answer(answer)
    answers: dict[str, str] = {}
    for match in INDEXED_ANSWER_RE.finditer(" " + normalized):
        idx = match.group("idx") or match.group("pidx")
        ans = match.group("ans") or match.group("pans")
        if idx and ans:
            answers[idx] = ans.upper()
    return answers


def _indexed_answer_count(answer: str) -> int:
    normalized = normalize_answer(answer)
    return len(
        {
            match.group("idx") or match.group("pidx")
            for match in INDEX_PREFIX_RE.finditer(" " + normalized)
            if match.group("idx") or match.group("pidx")
        }
    )


def _items_from_submit(submit_answer: dict[str, Any]) -> list[dict[str, Any]]:
    items = submit_answer.get("items")
    return items if isinstance(items, list) else []


def _has_answer_format(item: dict[str, Any]) -> bool:
    return bool(
        str(
            item.get("answer_format")
            or item.get("format")
            or item.get("type")
            or ""
        ).strip()
    )


def _visible_item_count(submit_answer: dict[str, Any], items: list[dict[str, Any]]) -> int:
    for key in ("visible_item_count", "item_count", "problem_count"):
        value = submit_answer.get(key)
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        if count > 0:
            return count
    if submit_answer.get("is_multi_problem") is True and len(items) > 1:
        return len(items)
    if len(items) > 1:
        return len(items)
    return 0


def _has_visible_item_count(submit_answer: dict[str, Any]) -> bool:
    for key in ("visible_item_count", "item_count", "problem_count"):
        value = submit_answer.get(key)
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        if count > 0:
            return True
    return False


def _answer_format(item: dict[str, Any]) -> str:
    option_map = item.get("options") or item.get("option_map")
    if _option_labels(option_map):
        return "option"

    value = str(
        item.get("answer_format")
        or item.get("format")
        or item.get("type")
        or ""
    ).strip().lower()
    if value in {"true_false", "判断", "judgement"}:
        return "judge"
    if value in {"choice", "选择", "multiple_choice", "single_choice"}:
        return "option"
    if value in {"blank", "填空"}:
        return "fill"
    if value in {"calc", "compute", "计算"}:
        return "calculation"
    if value in {"证明"}:
        return "proof"
    if value in {"开放", "主观"}:
        return "open"
    if value in {"阅读", "text"}:
        return "reading"
    return value


def _allows_empty_answer(item: dict[str, Any]) -> bool:
    return _answer_format(item) in SUBJECTIVE_FORMATS


def _all_items_allow_empty(items: list[dict[str, Any]]) -> bool:
    return bool(items) and all(
        isinstance(item, dict) and _allows_empty_answer(item) for item in items
    )


def _format_item_answer(item_id: str, answer: str) -> str:
    item_id = str(item_id or "").strip()
    if not item_id:
        return answer
    if re.fullmatch(r"\d+", item_id):
        return f"{item_id}.{answer}"
    if re.fullmatch(r"[（(]\s*\d+\s*[）)]", item_id):
        return f"{item_id}{answer}"
    if re.search(r"[.、:：）)]\s*$", item_id):
        return f"{item_id}{answer}"
    return f"{item_id}.{answer}"


def _answer_from_items(items: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        answer = normalize_answer(str(item.get("answer") or ""))
        if not answer:
            continue
        item_id = str(item.get("id") or index).strip()
        parts.append(_format_item_answer(item_id, answer) if len(items) > 1 else answer)
    return " ".join(parts)


def _items_have_usable_answers(items: list[dict[str, Any]]) -> bool:
    if not items:
        return False
    for item in items:
        if not isinstance(item, dict):
            return False
        answer = normalize_answer(str(item.get("answer") or ""))
        if answer or _allows_empty_answer(item):
            continue
        return False
    return True


def _looks_like_item_list(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        return [value]
    if not isinstance(value, str):
        return []

    text = value.strip()
    if not text or text[0] not in "[{":
        return []
    parsed: Any
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        try:
            parsed = json.loads(text)
        except Exception:
            return []
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    if isinstance(parsed, dict):
        return [parsed]
    return []


def _coerce_answer_and_items(
    submit_answer: dict[str, Any],
    items: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], list[str], bool]:
    corrections: list[str] = []
    raw_answer = submit_answer.get("answer")
    inferred_items = _looks_like_item_list(raw_answer)
    saw_container_answer = isinstance(raw_answer, (list, dict)) or bool(inferred_items)
    if inferred_items and not items:
        items = inferred_items
        corrections.append("moved_answer_items_to_items")

    if inferred_items:
        answer = _answer_from_items(inferred_items)
        if answer:
            corrections.append("filled_answer_from_answer_items")
            return answer, items, corrections, saw_container_answer

    if isinstance(raw_answer, str):
        return normalize_answer(raw_answer), items, corrections, saw_container_answer
    if raw_answer is None:
        return "", items, corrections, saw_container_answer
    return normalize_answer(str(raw_answer)), items, corrections, saw_container_answer


def _tool_matched_options(tool_results: list[dict[str, Any]]) -> list[str]:
    matches: list[str] = []
    for result in tool_results:
        if not isinstance(result, dict) or not result.get("ok"):
            continue
        payload = result.get("result")
        if not isinstance(payload, dict):
            continue
        option = str(payload.get("matched_option") or "").strip().upper()
        if re.fullmatch(r"[A-D]", option):
            matches.append(option)
    return matches


def _multi_answer_from_options(options: list[str]) -> str:
    return " ".join(
        f"{index}.{option}" for index, option in enumerate(options, start=1)
    )


def _local_option_match(item: dict[str, Any]) -> str:
    computed = item.get("computed_result")
    options = item.get("options") or item.get("option_map")
    if computed in (None, "") or not isinstance(options, dict):
        return ""
    try:
        result = match_option(computed, options)
    except Exception:
        return ""
    option = str(result.get("matched_option") or "").strip().upper()
    return option if re.fullmatch(r"[A-D]", option) else ""


def verify_submit_answer(
    submit_answer: Any,
    tool_results: list[dict[str, Any]],
) -> dict[str, Any]:
    reasons: list[str] = []
    corrections: list[str] = []
    retryable = False

    if not isinstance(submit_answer, dict) or not submit_answer:
        return {
            "ok": False,
            "answer": "",
            "corrected": False,
            "retryable": True,
            "reasons": ["missing_submit_answer"],
        }

    items = _items_from_submit(submit_answer)
    answer, items, coercion_corrections, saw_container_answer = _coerce_answer_and_items(
        submit_answer,
        items,
    )
    corrections.extend(coercion_corrections)
    items_answer = _answer_from_items(items)
    if not answer:
        answer = items_answer
        if answer:
            corrections.append("filled_answer_from_items")
    if not answer:
        if _all_items_allow_empty(items):
            return {
                "ok": True,
                "answer": "",
                "corrected": False,
                "corrections": corrections,
                "retryable": False,
                "reasons": ["subjective_empty_answer_allowed"],
            }
        return {
            "ok": False,
            "answer": "",
            "corrected": False,
            "retryable": True,
            "reasons": ["missing_answer"],
        }
    if saw_container_answer:
        reasons.append("answer_container_invalid")
        retryable = True

    indexed = _indexed_answers(answer)
    if not _has_visible_item_count(submit_answer):
        reasons.append("missing_visible_item_count")
        retryable = True
    visible_count = _visible_item_count(submit_answer, items)
    if visible_count > 1:
        if len(items) != visible_count:
            reasons.append("multi_item_count_mismatch")
            retryable = True

        items_answer = _answer_from_items(items)
        if len(items) == visible_count and _items_have_usable_answers(items):
            if items_answer != answer:
                answer = items_answer
                indexed = _indexed_answers(answer)
                corrections.append("fixed_multi_answer_from_items")

        indexed_count = len(indexed) or _indexed_answer_count(answer)
        if indexed_count != visible_count:
            reasons.append("multi_count_mismatch")
            retryable = True
    elif len(items) == 1:
        item_answer = normalize_answer(str(items[0].get("answer") or ""))
        if item_answer and item_answer != answer:
            answer = item_answer
            corrections.append("fixed_single_answer_from_item")

    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        if not _has_answer_format(item):
            reasons.append(f"item_{index}_missing_answer_format")
            retryable = True
        item_format = _answer_format(item)
        item_answer = normalize_answer(str(item.get("answer") or ""))
        if item_format == "option" and item_answer and not re.fullmatch(
            r"[A-D]",
            item_answer,
        ):
            reasons.append(f"item_{index}_option_answer_invalid")
            retryable = True
        if item_format == "judge" and item_answer and item_answer not in {"√", "×"}:
            reasons.append(f"item_{index}_judge_answer_invalid")
            retryable = True

    tool_matches = _tool_matched_options(tool_results)
    single = _single_option(answer)
    if len(tool_matches) == 1 and single and tool_matches[0] != single:
        answer = tool_matches[0]
        corrections.append("corrected_by_tool_match")
        single = answer
    elif len(tool_matches) > 1:
        tool_answer = _multi_answer_from_options(tool_matches)
        indexed_count = _indexed_answer_count(answer)
        if indexed_count == len(tool_matches) and answer != tool_answer:
            answer = tool_answer
            corrections.append("corrected_by_tool_matches")
        elif indexed_count not in {0, len(tool_matches)}:
            reasons.append("tool_answer_conflict_unresolved")
            retryable = True
        elif visible_count and visible_count != len(tool_matches):
            reasons.append("tool_answer_conflict_unresolved")
            retryable = True

    local_matches: list[str] = []
    for item in items:
        if isinstance(item, dict):
            option = _local_option_match(item)
            if option:
                local_matches.append(option)

    if len(local_matches) == 1 and single and local_matches[0] != single:
        answer = local_matches[0]
        corrections.append("corrected_by_option_match")
        single = answer

    if len(items) == 1:
        options = items[0].get("options") or items[0].get("option_map")
        labels = _option_labels(options)
        if labels:
            if not single or single not in labels:
                reasons.append("answer_not_in_options")
                retryable = True

    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        item_answer = normalize_answer(str(item.get("answer") or ""))
        options = item.get("options") or item.get("option_map")
        labels = _option_labels(options)
        if labels and item_answer and re.fullmatch(r"[A-D]", item_answer):
            if item_answer not in labels:
                reasons.append(f"item_{index}_answer_not_in_options")
                retryable = True

    if any(
        isinstance(result, dict) and result.get("ok") is False
        for result in tool_results
    ):
        reasons.append("tool_failed")

    ok = not any(
        reason
        in {
            "missing_submit_answer",
            "missing_answer",
            "answer_container_invalid",
            "missing_visible_item_count",
            "multi_item_count_mismatch",
            "multi_count_mismatch",
            "answer_not_in_options",
            "tool_answer_conflict_unresolved",
        }
        or reason.endswith("_answer_invalid")
        or reason.endswith("_answer_not_in_options")
        or reason.endswith("_missing_answer_format")
        for reason in reasons
    )
    return {
        "ok": ok,
        "answer": answer,
        "corrected": bool(corrections),
        "corrections": corrections,
        "retryable": retryable,
        "reasons": reasons,
    }
