import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Optional

from app.agent.extractor import extract_problem, extract_problem_with_raw
from app.agent.guard import parse_json_object
from app.agent.prompts import (
    build_ref_prompt,
    build_resolver_prompt,
    build_solution_prompt,
)
from app.agent.tools import execute_tool_requests
from app.answer_norm import normalize_answer
from app.config import (
    AGENT_FINAL_MAX_TOKENS,
    AGENT_MAX_TOOL_REQUESTS,
    AGENT_REF_MAX_TOKENS,
    REF_TEMPERATURE,
    REF_TOP_P,
    RESOLVER_TEMPERATURE,
    RESOLVER_TOP_P,
    SOLUTION_TEMPERATURE,
    SOLUTION_TOP_P,
)
from app.json_guard import (
    FALLBACK_REF_SAMPLES,
    FALLBACK_SOLUTION,
    extract_complete_string_field,
    normalize_solution,
    parse_model_json,
)
from app.vllm_client import call_vllm_text_stream


logger = logging.getLogger(__name__)


def _parse_ref_samples(raw_text: str) -> str:
    parsed = parse_json_object(raw_text)
    if isinstance(parsed, dict):
        value = parsed.get("ref_samples")
        if isinstance(value, str):
            return value.strip() or FALLBACK_REF_SAMPLES
        if value is not None:
            return json.dumps(value, ensure_ascii=False)
    return raw_text.strip() or FALLBACK_REF_SAMPLES


def _parse_answer(raw_text: str) -> str:
    parsed = parse_json_object(raw_text)
    if not isinstance(parsed, dict):
        parsed = parse_model_json(raw_text)
    return normalize_answer(str(parsed.get("answer") or ""))


def _parse_solution(raw_text: str) -> str:
    parsed = parse_json_object(raw_text)
    if isinstance(parsed, dict):
        value = parsed.get("solution")
        if isinstance(value, str):
            return normalize_solution(value)
        if value is not None:
            return normalize_solution(json.dumps(value, ensure_ascii=False))
    return normalize_solution(raw_text or FALLBACK_SOLUTION)


async def _collect_text_generation(
    prompt: str,
    *,
    case_id: Optional[str],
    trace_start: Optional[float],
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    chunks: list[str] = []
    async for delta in call_vllm_text_stream(
        prompt,
        case_id=case_id,
        trace_start=trace_start,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    ):
        chunks.append(delta)
    return "".join(chunks)


async def stream_decoupled_ref_pipeline(
    image_bytes: bytes,
    case_id: Optional[str] = None,
    trace_start: Optional[float] = None,
) -> AsyncIterator[dict[str, str]]:
    started = time.perf_counter()
    extractor_result = await extract_problem(
        image_bytes,
        case_id=case_id,
        trace_start=trace_start,
    )

    tool_results = execute_tool_requests(
        extractor_result.get("tool_requests") or [],
        AGENT_MAX_TOOL_REQUESTS,
    )
    logger.info(
        "case_id=%s decoupled_tools_done elapsed_ms=%.3f tools=%d",
        case_id or "-",
        (time.perf_counter() - started) * 1000,
        len(tool_results),
    )

    resolver_prompt = build_resolver_prompt(extractor_result, tool_results)
    resolver_parts: list[str] = []
    committed_answer = ""
    async for delta in call_vllm_text_stream(
        resolver_prompt,
        case_id=case_id,
        trace_start=trace_start,
        max_tokens=AGENT_FINAL_MAX_TOKENS,
        temperature=RESOLVER_TEMPERATURE,
        top_p=RESOLVER_TOP_P,
    ):
        resolver_parts.append(delta)
        raw_text = "".join(resolver_parts)
        if not committed_answer:
            answer = normalize_answer(
                extract_complete_string_field(raw_text, "answer") or ""
            )
            if answer:
                committed_answer = answer
                logger.info(
                    "case_id=%s resolver_answer_ready elapsed_ms=%.3f chars=%d",
                    case_id or "-",
                    (time.perf_counter() - started) * 1000,
                    len(answer),
                )
                yield {"field": "answer", "value": answer}

    resolver_raw_text = "".join(resolver_parts)
    resolved_answer = committed_answer or _parse_answer(resolver_raw_text)

    logger.info(
        "case_id=%s resolver_done elapsed_ms=%.3f output_chars=%d answer_chars=%d",
        case_id or "-",
        (time.perf_counter() - started) * 1000,
        len(resolver_raw_text),
        len(resolved_answer),
    )

    if not committed_answer and resolved_answer:
        yield {"field": "answer", "value": resolved_answer}

    resolved_result = {"answer": resolved_answer, "solution": ""}
    solution_prompt = build_solution_prompt(
        extractor_result,
        tool_results,
        resolved_answer,
    )
    try:
        solution_raw_text = await _collect_text_generation(
            solution_prompt,
            case_id=case_id,
            trace_start=trace_start,
            max_tokens=AGENT_FINAL_MAX_TOKENS,
            temperature=SOLUTION_TEMPERATURE,
            top_p=SOLUTION_TOP_P,
        )
        solution = _parse_solution(solution_raw_text)
    except Exception:
        logger.exception("case_id=%s solution generation failed", case_id)
        solution = FALLBACK_SOLUTION

    resolved_result["solution"] = solution
    logger.info(
        "case_id=%s solution_done elapsed_ms=%.3f chars=%d",
        case_id or "-",
        (time.perf_counter() - started) * 1000,
        len(solution),
    )
    yield {"field": "solution", "value": solution}

    ref_prompt = build_ref_prompt(extractor_result, resolved_result)
    try:
        ref_raw_text = await _collect_text_generation(
            ref_prompt,
            case_id=case_id,
            trace_start=trace_start,
            max_tokens=AGENT_REF_MAX_TOKENS,
            temperature=REF_TEMPERATURE,
            top_p=REF_TOP_P,
        )
        ref_samples = _parse_ref_samples(ref_raw_text)
    except Exception:
        logger.exception("case_id=%s ref generation failed", case_id)
        ref_samples = FALLBACK_REF_SAMPLES

    logger.info(
        "case_id=%s ref_done elapsed_ms=%.3f chars=%d",
        case_id or "-",
        (time.perf_counter() - started) * 1000,
        len(ref_samples),
    )
    yield {"field": "ref_samples", "value": ref_samples}


async def run_decoupled_ref_debug_pipeline(
    image_bytes: bytes,
    case_id: Optional[str] = None,
    trace_start: Optional[float] = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    extractor_raw_text, extractor_result = await extract_problem_with_raw(
        image_bytes,
        case_id=case_id,
        trace_start=trace_start,
    )
    tool_results = execute_tool_requests(
        extractor_result.get("tool_requests") or [],
        AGENT_MAX_TOOL_REQUESTS,
    )

    resolver_prompt = build_resolver_prompt(extractor_result, tool_results)
    resolver_raw_text = await _collect_text_generation(
        resolver_prompt,
        case_id=case_id,
        trace_start=trace_start,
        max_tokens=AGENT_FINAL_MAX_TOKENS,
        temperature=RESOLVER_TEMPERATURE,
        top_p=RESOLVER_TOP_P,
    )
    resolved_answer = _parse_answer(resolver_raw_text)

    solution_prompt = build_solution_prompt(
        extractor_result,
        tool_results,
        resolved_answer,
    )
    try:
        solution_raw_text = await _collect_text_generation(
            solution_prompt,
            case_id=case_id,
            trace_start=trace_start,
            max_tokens=AGENT_FINAL_MAX_TOKENS,
            temperature=SOLUTION_TEMPERATURE,
            top_p=SOLUTION_TOP_P,
        )
        solution = _parse_solution(solution_raw_text)
        guard_reasons: list[str] = []
    except Exception as exc:
        solution_raw_text = ""
        solution = FALLBACK_SOLUTION
        guard_reasons = [f"solution_error:{type(exc).__name__}"]

    resolver_result = {
        "answer": resolved_answer,
        "solution": solution,
        "ref_samples": FALLBACK_REF_SAMPLES,
    }
    ref_prompt = build_ref_prompt(extractor_result, resolver_result)
    try:
        ref_raw_text = await _collect_text_generation(
            ref_prompt,
            case_id=case_id,
            trace_start=trace_start,
            max_tokens=AGENT_REF_MAX_TOKENS,
            temperature=REF_TEMPERATURE,
            top_p=REF_TOP_P,
        )
        ref_samples = _parse_ref_samples(ref_raw_text)
    except Exception as exc:
        ref_raw_text = ""
        ref_samples = FALLBACK_REF_SAMPLES
        guard_reasons.append(f"ref_error:{type(exc).__name__}")

    parsed_result = dict(resolver_result)
    parsed_result["ref_samples"] = ref_samples
    return {
        "case_id": case_id,
        "pipeline_mode": "decoupled_ref",
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        "extractor_raw_text": extractor_raw_text,
        "extractor_result": extractor_result,
        "tool_results": tool_results,
        "resolver_prompt_chars": len(resolver_prompt),
        "resolver_raw_text": resolver_raw_text,
        "resolver_raw_chars": len(resolver_raw_text),
        "resolver_result": {"answer": resolved_answer},
        "solution_prompt_chars": len(solution_prompt),
        "solution_raw_text": solution_raw_text,
        "solution_raw_chars": len(solution_raw_text),
        "solution_result": {"solution": solution},
        "ref_prompt_chars": len(ref_prompt),
        "ref_raw_text": ref_raw_text,
        "ref_raw_chars": len(ref_raw_text),
        "parsed_result": parsed_result,
        "guard_reasons": guard_reasons,
    }
