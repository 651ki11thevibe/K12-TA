import json
import logging
import re
import time
from typing import Any, Optional

from app.agent.guard import parse_json_object
from app.agent.prompts import EXTRACTOR_PROMPT
from app.config import (
    AGENT_EXTRACTOR_MAX_TOKENS,
    EXTRACTOR_TEMPERATURE,
    EXTRACTOR_TOP_P,
)
from app.vllm_client import call_vllm_image_once


logger = logging.getLogger(__name__)


def _decode_json_object_at(raw_text: str, start: int) -> Optional[dict[str, Any]]:
    try:
        value, _ = json.JSONDecoder().raw_decode(raw_text[start:])
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _extract_object_field(raw_text: str, field_name: str) -> dict[str, Any]:
    match = re.search(rf'"{re.escape(field_name)}"\s*:\s*', raw_text)
    if not match:
        return {}
    start = raw_text.find("{", match.end())
    if start == -1:
        return {}
    return _decode_json_object_at(raw_text, start) or {}


def _extract_partial_items(raw_text: str) -> list[dict[str, Any]]:
    items_match = re.search(r'"items"\s*:\s*\[', raw_text)
    if not items_match:
        return []
    section = raw_text[items_match.end() :]
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for match in re.finditer(r"\{", section):
        item = _decode_json_object_at(section, match.start())
        if not item or not isinstance(item.get("stem"), str):
            continue
        item_id = str(item.get("id") or len(items) + 1)
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        items.append(item)
    return items


def parse_partial_extractor_result(raw_text: str) -> Optional[dict[str, Any]]:
    items = _extract_partial_items(raw_text)
    if not items:
        return None
    return {
        "layout": _extract_object_field(raw_text, "layout"),
        "capabilities": _extract_object_field(raw_text, "capabilities"),
        "problem": {"items": items},
        "tool_requests": [],
        "tool_plan": [],
    }


def _has_problem_items(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    problem = value.get("problem")
    if not isinstance(problem, dict):
        return False
    items = problem.get("items")
    return isinstance(items, list) and bool(items)


def _looks_like_extractor_result(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    return _has_problem_items(value) or (
        "layout" in value and "capabilities" in value and "problem" in value
    )


def normalize_extractor_result(raw: Any) -> dict[str, Any]:
    result = raw if isinstance(raw, dict) else {}
    layout = result.get("layout") if isinstance(result.get("layout"), dict) else {}
    capabilities = (
        result.get("capabilities")
        if isinstance(result.get("capabilities"), dict)
        else {}
    )
    problem = result.get("problem") if isinstance(result.get("problem"), dict) else {}
    tool_requests = result.get("tool_requests")

    normalized = {
        "layout": {
            "is_multi_problem": bool(layout.get("is_multi_problem")),
            "needs_segmentation": bool(layout.get("needs_segmentation")),
            "has_diagram": bool(layout.get("has_diagram")),
            "has_table": bool(layout.get("has_table")),
            "has_long_context": bool(layout.get("has_long_context")),
        },
        "capabilities": {
            "needs_calculation": bool(capabilities.get("needs_calculation")),
            "needs_unit_conversion": bool(capabilities.get("needs_unit_conversion")),
            "needs_equation_solving": bool(capabilities.get("needs_equation_solving")),
            "needs_geometry_reasoning": bool(
                capabilities.get("needs_geometry_reasoning")
            ),
            "needs_option_alignment": bool(capabilities.get("needs_option_alignment")),
            "needs_text_evidence": bool(capabilities.get("needs_text_evidence")),
            "needs_final_verification": bool(
                capabilities.get("needs_final_verification", True)
            ),
        },
        "tool_plan": result.get("tool_plan")
        if isinstance(result.get("tool_plan"), list)
        else [],
        "problem": {
            "items": problem.get("items") if isinstance(problem.get("items"), list) else []
        },
        "tool_requests": tool_requests if isinstance(tool_requests, list) else [],
    }
    return normalized


async def extract_problem_with_raw(
    image_bytes: bytes,
    case_id: Optional[str] = None,
    trace_start: Optional[float] = None,
) -> tuple[str, dict[str, Any]]:
    started = time.perf_counter()
    raw_text = await call_vllm_image_once(
        image_bytes,
        EXTRACTOR_PROMPT,
        case_id=case_id,
        trace_start=trace_start,
        max_tokens=AGENT_EXTRACTOR_MAX_TOKENS,
        temperature=EXTRACTOR_TEMPERATURE,
        top_p=EXTRACTOR_TOP_P,
    )
    if raw_text.count("{") > raw_text.count("}"):
        logger.warning(
            "case_id=%s extractor_raw_maybe_truncated chars=%d open_braces=%d "
            "close_braces=%d",
            case_id,
            len(raw_text),
            raw_text.count("{"),
            raw_text.count("}"),
        )
    parsed = parse_json_object(raw_text)
    if not _looks_like_extractor_result(parsed):
        partial = parse_partial_extractor_result(raw_text)
        if partial is not None:
            parsed = partial
            logger.warning(
                "case_id=%s extractor partial JSON recovered items=%d",
                case_id,
                len(parsed["problem"]["items"]),
            )
        else:
            if parsed is not None:
                logger.warning(
                    "case_id=%s extractor parsed nested/incomplete JSON; "
                    "falling back to empty result: %r",
                    case_id,
                    parsed,
                )
            parsed = None

    if parsed is None:
        logger.warning(
            "case_id=%s extractor did not return valid JSON: %r",
            case_id,
            raw_text[:2000],
        )
        parsed = {}
    result = normalize_extractor_result(parsed)
    logger.info(
        "case_id=%s agent_extractor_done elapsed_ms=%.3f tool_requests=%d "
        "items=%d",
        case_id or "-",
        (time.perf_counter() - started) * 1000,
        len(result["tool_requests"]),
        len(result["problem"]["items"]),
    )
    return raw_text, result


async def extract_problem(
    image_bytes: bytes,
    case_id: Optional[str] = None,
    trace_start: Optional[float] = None,
) -> dict[str, Any]:
    _, result = await extract_problem_with_raw(
        image_bytes,
        case_id=case_id,
        trace_start=trace_start,
    )
    return result
