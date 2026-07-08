import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Optional

from app.agent.guard import parse_json_object
from app.agent.harness import run_answer_harness
from app.agent.prompts import build_ref_prompt, build_solution_prompt
from app.answer_norm import normalize_answer
from app.config import (
    AGENT_FINAL_MAX_TOKENS,
    AGENT_REF_MAX_TOKENS,
    REF_TEMPERATURE,
    REF_TOP_P,
    SOLUTION_TEMPERATURE,
    SOLUTION_TOP_P,
)
from app.json_guard import (
    FALLBACK_REF_SAMPLES,
    FALLBACK_SOLUTION,
    extract_complete_string_field,
    normalize_solution,
)
from app.vllm_client import PreparedImageCache, call_vllm_image_once


logger = logging.getLogger(__name__)


def _parse_ref_samples(raw_text: str) -> str:
    direct = extract_complete_string_field(raw_text, "ref_samples")
    if direct is not None:
        return direct.strip() or FALLBACK_REF_SAMPLES
    parsed = parse_json_object(raw_text)
    if isinstance(parsed, dict):
        value = parsed.get("ref_samples")
        if isinstance(value, str):
            return value.strip() or FALLBACK_REF_SAMPLES
        if isinstance(value, list):
            lines = [str(item).strip() for item in value if str(item).strip()]
            return "\n".join(lines) or FALLBACK_REF_SAMPLES
        if value is not None:
            return json.dumps(value, ensure_ascii=False)
    return raw_text.strip() or FALLBACK_REF_SAMPLES


def _parse_solution(raw_text: str) -> str:
    direct = extract_complete_string_field(raw_text, "solution")
    if direct is not None:
        return normalize_solution(direct)
    parsed = parse_json_object(raw_text)
    if isinstance(parsed, dict):
        value = parsed.get("solution")
        if isinstance(value, str):
            return normalize_solution(value)
        if value is not None:
            return normalize_solution(json.dumps(value, ensure_ascii=False))
    return normalize_solution(raw_text or FALLBACK_SOLUTION)


async def _collect_image_generation(
    image_source: PreparedImageCache,
    prompt: str,
    *,
    case_id: Optional[str],
    trace_start: Optional[float],
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    return await call_vllm_image_once(
        image_source,
        prompt,
        case_id=case_id,
        trace_start=trace_start,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )


async def _generate_solution(
    image_source: PreparedImageCache,
    answer_context: dict[str, Any],
    tool_results: list[dict[str, Any]],
    case_id: Optional[str],
    trace_start: Optional[float],
) -> tuple[str, str]:
    prompt = build_solution_prompt(
        answer_context,
        tool_results,
    )
    raw_text = await _collect_image_generation(
        image_source,
        prompt,
        case_id=case_id,
        trace_start=trace_start,
        max_tokens=AGENT_FINAL_MAX_TOKENS,
        temperature=SOLUTION_TEMPERATURE,
        top_p=SOLUTION_TOP_P,
    )
    return raw_text, _parse_solution(raw_text)


async def _generate_ref_samples(
    image_source: PreparedImageCache,
    answer_context: dict[str, Any],
    tool_results: list[dict[str, Any]],
    case_id: Optional[str],
    trace_start: Optional[float],
) -> tuple[str, str]:
    prompt = build_ref_prompt(
        answer_context,
        tool_results,
    )
    raw_text = await _collect_image_generation(
        image_source,
        prompt,
        case_id=case_id,
        trace_start=trace_start,
        max_tokens=AGENT_REF_MAX_TOKENS,
        temperature=REF_TEMPERATURE,
        top_p=REF_TOP_P,
    )
    return raw_text, _parse_ref_samples(raw_text)


async def stream_harness_pipeline(
    image_bytes: bytes,
    case_id: Optional[str] = None,
    trace_start: Optional[float] = None,
) -> AsyncIterator[dict[str, str]]:
    started = time.perf_counter()
    image_source = PreparedImageCache(image_bytes)
    harness_result = await run_answer_harness(
        image_source,
        case_id=case_id,
        trace_start=trace_start,
    )
    answer_context = harness_result["answer_context"]
    verifier_result = harness_result["verifier_result"]
    answer = normalize_answer(str(harness_result.get("answer") or ""))
    logger.info(
        "case_id=%s harness_answer_ready elapsed_ms=%.3f answer_chars=%d",
        case_id or "-",
        (time.perf_counter() - started) * 1000,
        len(answer),
    )
    yield {"field": "answer", "value": answer}
    if not verifier_result.get("ok"):
        logger.warning(
            "case_id=%s harness_verifier_failed reasons=%s",
            case_id or "-",
            ",".join(verifier_result.get("reasons") or []) or "-",
        )
        yield {"field": "solution", "value": FALLBACK_SOLUTION}
        yield {"field": "ref_samples", "value": FALLBACK_REF_SAMPLES}
        return

    try:
        solution_raw_text, solution = await _generate_solution(
            image_source,
            answer_context,
            harness_result["tool_results"],
            case_id,
            trace_start,
        )
    except Exception:
        logger.exception("case_id=%s solution generation failed", case_id)
        solution_raw_text = ""
        solution = FALLBACK_SOLUTION

    logger.info(
        "case_id=%s solution_done elapsed_ms=%.3f raw_chars=%d chars=%d",
        case_id or "-",
        (time.perf_counter() - started) * 1000,
        len(solution_raw_text),
        len(solution),
    )
    yield {"field": "solution", "value": solution}

    try:
        ref_raw_text, ref_samples = await _generate_ref_samples(
            image_source,
            answer_context,
            harness_result["tool_results"],
            case_id,
            trace_start,
        )
    except Exception:
        logger.exception("case_id=%s ref generation failed", case_id)
        ref_raw_text = ""
        ref_samples = FALLBACK_REF_SAMPLES

    logger.info(
        "case_id=%s ref_done elapsed_ms=%.3f raw_chars=%d chars=%d",
        case_id or "-",
        (time.perf_counter() - started) * 1000,
        len(ref_raw_text),
        len(ref_samples),
    )
    yield {"field": "ref_samples", "value": ref_samples}


async def run_harness_debug_pipeline(
    image_bytes: bytes,
    case_id: Optional[str] = None,
    trace_start: Optional[float] = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    image_source = PreparedImageCache(image_bytes)
    harness_result = await run_answer_harness(
        image_source,
        case_id=case_id,
        trace_start=trace_start,
    )
    answer_context = harness_result["answer_context"]
    verifier_result = harness_result["verifier_result"]
    guard_reasons: list[str] = []

    if not verifier_result.get("ok"):
        solution_raw_text = ""
        solution = FALLBACK_SOLUTION
        ref_raw_text = ""
        ref_samples = FALLBACK_REF_SAMPLES
        guard_reasons.extend(verifier_result.get("reasons") or [])
    else:
        try:
            solution_raw_text, solution = await _generate_solution(
                image_source,
                answer_context,
                harness_result["tool_results"],
                case_id,
                trace_start,
            )
        except Exception as exc:
            solution_raw_text = ""
            solution = FALLBACK_SOLUTION
            guard_reasons.append(f"solution_error:{type(exc).__name__}")

        try:
            ref_raw_text, ref_samples = await _generate_ref_samples(
                image_source,
                answer_context,
                harness_result["tool_results"],
                case_id,
                trace_start,
            )
        except Exception as exc:
            ref_raw_text = ""
            ref_samples = FALLBACK_REF_SAMPLES
            guard_reasons.append(f"ref_error:{type(exc).__name__}")

    parsed_result = {
        "answer": normalize_answer(str(answer_context.get("answer") or "")),
        "solution": solution,
        "ref_samples": ref_samples,
    }
    return {
        "case_id": case_id,
        "pipeline_mode": "answer_harness",
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        "harness_rounds": harness_result["harness_rounds"],
        "tool_intent": harness_result["tool_intent"],
        "tool_calls": harness_result["tool_calls"],
        "tool_results": harness_result["tool_results"],
        "submit_answer": harness_result["submit_answer"],
        "verifier_result": harness_result["verifier_result"],
        "protocol_warnings": harness_result.get("protocol_warnings", []),
        "reanswer_raw_text": harness_result["reanswer_raw_text"],
        "reanswer_result": harness_result["reanswer_result"],
        "answer_context": answer_context,
        "solution_raw_text": solution_raw_text,
        "solution_raw_chars": len(solution_raw_text),
        "solution_result": {"solution": solution},
        "ref_raw_text": ref_raw_text,
        "ref_raw_chars": len(ref_raw_text),
        "parsed_result": parsed_result,
        "guard_reasons": guard_reasons,
    }
