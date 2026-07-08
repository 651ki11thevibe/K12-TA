import logging
import json
import re
import time
from typing import Any, Optional

from app.agent.prompts import (
    ANSWER_HARNESS_PROMPT,
    build_answer_followup_prompt,
    build_answer_retry_prompt,
)
from app.agent.tools import execute_tool_requests
from app.agent.verifier import verify_submit_answer
from app.answer_norm import normalize_answer
from app.config import (
    AGENT_MAX_TOOL_REQUESTS,
    ANSWER_HARNESS_MAX_TOKENS,
    ANSWER_HARNESS_MAX_TOOL_ROUNDS,
    ANSWER_HARNESS_REANSWER_MAX_TOKENS,
    ANSWER_HARNESS_TEMPERATURE,
    ANSWER_HARNESS_TOP_P,
)
from app.vllm_client import ImageSource, PreparedImageCache, call_vllm_image_once


logger = logging.getLogger(__name__)


async def _collect_image_generation(
    image_source: PreparedImageCache,
    prompt: str,
    *,
    case_id: Optional[str],
    trace_start: Optional[float],
    max_tokens: int,
) -> str:
    return await call_vllm_image_once(
        image_source,
        prompt,
        case_id=case_id,
        trace_start=trace_start,
        max_tokens=max_tokens,
        temperature=ANSWER_HARNESS_TEMPERATURE,
        top_p=ANSWER_HARNESS_TOP_P,
    )


def _strip_json_wrappers(raw_text: str) -> str:
    cleaned = re.sub(
        r"<think>.*?</think>",
        "",
        str(raw_text or ""),
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    return cleaned.strip()


def _parse_round(raw_text: str) -> dict[str, Any]:
    """Parse only the harness top-level object.

    Harness state must not be driven by a nested item object recovered from a
    malformed response. If the top-level contract is broken, force a retry.
    """
    cleaned = _strip_json_wrappers(raw_text)
    if not cleaned:
        return {}
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    if "tool_calls" not in parsed and "submit_answer" not in parsed:
        return {}
    return parsed


def _normalize_tool_calls(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    calls: list[dict[str, Any]] = []
    for index, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            continue
        name = str(
            item.get("name")
            or item.get("tool")
            or item.get("tool_name")
            or item.get("function_name")
            or ""
        ).strip()
        arguments = item.get("arguments")
        if not isinstance(arguments, dict):
            arguments = item.get("args")
        if not isinstance(arguments, dict):
            arguments = {}
        if not name:
            continue
        calls.append(
            {
                "id": str(item.get("id") or f"t{index}"),
                "name": name,
                "arguments": arguments,
            }
        )
    return calls


def _normalize_tool_intent(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"required": False, "reason": "unspecified", "item_ids": []}

    required_value = value.get("required", False)
    if isinstance(required_value, str):
        required = required_value.strip().lower() in {"1", "true", "yes", "y", "on"}
    else:
        required = bool(required_value)

    reason = str(value.get("reason") or "none").strip() or "none"
    item_ids_value = value.get("item_ids")
    if isinstance(item_ids_value, list):
        item_ids = [str(item).strip() for item in item_ids_value if str(item).strip()]
    elif item_ids_value in (None, ""):
        item_ids = []
    else:
        item_ids = [str(item_ids_value).strip()]

    signals_value = value.get("signals")
    signals = []
    if isinstance(signals_value, list):
        signals = [str(signal).strip() for signal in signals_value if str(signal).strip()]

    intent = {
        "required": required,
        "reason": reason,
        "item_ids": item_ids,
    }
    if signals:
        intent["signals"] = signals
    return intent


def _submit_from_round(round_data: dict[str, Any]) -> dict[str, Any]:
    submit = round_data.get("submit_answer")
    return submit if isinstance(submit, dict) else {}


def _tool_call_map(tool_calls: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(call.get("id") or ""): call for call in tool_calls if call.get("id")}


def _item_from_tool_result(
    answer: str,
    tool_result: dict[str, Any],
    tool_call: dict[str, Any],
    item_id: int,
) -> dict[str, Any]:
    payload = tool_result.get("result") if isinstance(tool_result, dict) else {}
    payload = payload if isinstance(payload, dict) else {}
    arguments = tool_call.get("arguments")
    arguments = arguments if isinstance(arguments, dict) else {}

    matched_option = str(payload.get("matched_option") or "").strip()
    computed_result = str(payload.get("result") or arguments.get("result") or "").strip()
    expression = str(payload.get("expression") or arguments.get("expr") or "").strip()
    evidence = ""
    if expression and computed_result:
        evidence = f"{expression} = {computed_result}"
    elif computed_result:
        evidence = f"计算结果为{computed_result}"

    item = {
        "id": str(item_id),
        "answer": matched_option or answer,
        "evidence": evidence,
    }
    options = arguments.get("options")
    if isinstance(options, dict) and options:
        item["options"] = options
    if computed_result:
        item["computed_result"] = computed_result
    if matched_option:
        item["matched_option"] = matched_option
    return item


def _tool_derived_items(
    answer: str,
    tool_calls: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = _tool_call_map(tool_calls)
    items: list[dict[str, Any]] = []
    for result in tool_results:
        if not isinstance(result, dict) or not result.get("ok"):
            continue
        tool = str(result.get("tool") or "")
        if tool not in {"calc_and_match", "match_option"}:
            continue
        call = by_id.get(str(result.get("id") or ""), {})
        items.append(_item_from_tool_result(answer, result, call, len(items) + 1))
    return items


def _clean_items(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    allowed = {
        "id",
        "stem_brief",
        "answer_format",
        "options",
        "answer",
        "computed_result",
        "matched_option",
        "evidence",
    }
    items: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        cleaned = {key: item[key] for key in allowed if key in item}
        if "answer" in cleaned:
            cleaned["answer"] = normalize_answer(str(cleaned.get("answer") or ""))
        items.append(cleaned)
    return items


def _indexed_answer_map(answer: str) -> dict[str, str]:
    normalized = normalize_answer(answer)
    pattern = re.compile(
        r"(?:^|[\s;；,，])(?:第)?(?P<idx>\d+)\s*[.、:：]\s*"
        r"(?P<ans>[A-D√×])|[（(](?P<pidx>\d+)[）)]\s*(?P<pans>[A-D√×])",
        flags=re.IGNORECASE,
    )
    answers: dict[str, str] = {}
    for match in pattern.finditer(" " + normalized):
        idx = match.group("idx") or match.group("pidx")
        ans = match.group("ans") or match.group("pans")
        if idx and ans:
            answers[idx] = ans.upper()
    return answers


def _item_id_number(item: dict[str, Any], index: int) -> str:
    raw_id = str(item.get("id") or index).strip()
    match = re.search(r"\d+", raw_id)
    return match.group(0) if match else str(index)


def _successful_tool_payloads(tool_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for result in tool_results:
        if not isinstance(result, dict) or not result.get("ok"):
            continue
        payload = result.get("result")
        if isinstance(payload, dict):
            payloads.append(payload)
    return payloads


def _apply_final_answer_to_items(
    items: list[dict[str, Any]],
    answer: str,
    tool_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    final_answer = normalize_answer(answer)
    indexed_answers = _indexed_answer_map(final_answer)
    payloads = _successful_tool_payloads(tool_results)
    updated: list[dict[str, Any]] = []

    for index, item in enumerate(items, start=1):
        copied = dict(item)
        copied["answer"] = ""

        if len(items) == 1:
            copied["answer"] = final_answer
        else:
            item_number = _item_id_number(copied, index)
            if item_number in indexed_answers:
                copied["answer"] = indexed_answers[item_number]

        payload = payloads[index - 1] if len(payloads) == len(items) else None
        if payload is None and len(items) == 1 and len(payloads) == 1:
            payload = payloads[0]
        if payload:
            computed_result = str(payload.get("result") or "").strip()
            matched_option = str(payload.get("matched_option") or "").strip().upper()
            expression = str(payload.get("expression") or "").strip()
            if computed_result:
                copied["computed_result"] = computed_result
            if matched_option:
                copied["matched_option"] = matched_option
                copied["answer"] = matched_option
            if expression and computed_result:
                copied["evidence"] = f"{expression} = {computed_result}"

        updated.append(copied)
    return updated


def _merge_submit_inventory(
    submit_answer: dict[str, Any],
    inventory_submit: dict[str, Any],
    tool_results: list[dict[str, Any]],
) -> dict[str, Any]:
    if not isinstance(inventory_submit, dict) or not inventory_submit:
        return submit_answer

    merged = dict(submit_answer) if isinstance(submit_answer, dict) else {}
    for key in (
        "visible_item_count",
        "is_multi_problem",
        "problem_brief",
        "risk_flags",
    ):
        if key not in merged and key in inventory_submit:
            merged[key] = inventory_submit[key]

    if not _clean_items(merged.get("items")):
        inventory_items = _clean_items(inventory_submit.get("items"))
        if inventory_items:
            merged["items"] = _apply_final_answer_to_items(
                inventory_items,
                str(merged.get("answer") or ""),
                tool_results,
            )
    return merged


def _answer_context(
    submit_answer: dict[str, Any],
    tool_calls: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
    verified_answer: str,
) -> dict[str, Any]:
    context: dict[str, Any] = {
        "answer": normalize_answer(verified_answer),
    }
    for key in (
        "visible_item_count",
        "is_multi_problem",
        "problem_brief",
        "risk_flags",
    ):
        if key in submit_answer:
            context[key] = submit_answer[key]

    items = _clean_items(submit_answer.get("items"))
    if not items:
        derived_items = _tool_derived_items(verified_answer, tool_calls, tool_results)
        if derived_items:
            items = _clean_items(derived_items)
    if items:
        context["items"] = items
    if not context.get("problem_brief") and items:
        context["problem_brief"] = "根据题目信息、工具计算结果和选项匹配确定答案。"
    return context


async def run_answer_harness(
    image_source: ImageSource,
    case_id: Optional[str] = None,
    trace_start: Optional[float] = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    rounds: list[dict[str, Any]] = []
    all_tool_calls: list[dict[str, Any]] = []
    all_tool_results: list[dict[str, Any]] = []
    protocol_errors: list[str] = []
    protocol_warnings: list[str] = []
    inventory_submit: dict[str, Any] = {}
    if not isinstance(image_source, PreparedImageCache):
        image_source = PreparedImageCache(image_source)

    raw_text = await call_vllm_image_once(
        image_source,
        ANSWER_HARNESS_PROMPT,
        case_id=case_id,
        trace_start=trace_start,
        max_tokens=ANSWER_HARNESS_MAX_TOKENS,
        temperature=ANSWER_HARNESS_TEMPERATURE,
        top_p=ANSWER_HARNESS_TOP_P,
    )
    current_round = _parse_round(raw_text)
    rounds.append(
        {
            "round": 1,
            "mode": "vision",
            "raw_text": raw_text,
            "parsed": current_round,
        }
    )

    final_submit = _submit_from_round(current_round)
    tool_intent = _normalize_tool_intent(current_round.get("tool_intent"))
    first_tool_intent = tool_intent
    tool_calls = _normalize_tool_calls(current_round.get("tool_calls"))
    if tool_calls and final_submit:
        protocol_warnings.append("dropped_submit_answer_with_tool_calls")
        inventory_submit = final_submit
        final_submit = {}
    elif tool_intent.get("required") and final_submit:
        protocol_errors.append("tool_intent_required_without_tool_calls")
        final_submit = {}
    tool_round = 0

    while tool_calls and tool_round < max(0, ANSWER_HARNESS_MAX_TOOL_ROUNDS):
        tool_round += 1
        all_tool_calls.extend(tool_calls)
        tool_results = execute_tool_requests(tool_calls, AGENT_MAX_TOOL_REQUESTS)
        all_tool_results.extend(tool_results)
        logger.info(
            "case_id=%s harness_tools_done elapsed_ms=%.3f round=%d tools=%d",
            case_id or "-",
            (time.perf_counter() - started) * 1000,
            tool_round,
            len(tool_results),
        )

        prompt = build_answer_followup_prompt(current_round, all_tool_results)
        raw_text = await _collect_image_generation(
            image_source,
            prompt,
            case_id=case_id,
            trace_start=trace_start,
            max_tokens=ANSWER_HARNESS_MAX_TOKENS,
        )
        current_round = _parse_round(raw_text)
        rounds.append(
            {
                "round": len(rounds) + 1,
                "mode": "tool_followup",
                "raw_text": raw_text,
                "parsed": current_round,
            }
        )
        final_submit = _submit_from_round(current_round)
        tool_calls = _normalize_tool_calls(current_round.get("tool_calls"))
        if tool_calls and final_submit:
            protocol_warnings.append("dropped_submit_answer_with_tool_calls")
            if not inventory_submit:
                inventory_submit = final_submit
            final_submit = {}

    if tool_calls:
        protocol_errors.append("tool_round_limit_reached")

    if inventory_submit:
        merged_submit = _merge_submit_inventory(
            final_submit,
            inventory_submit,
            all_tool_results,
        )
        if merged_submit != final_submit:
            protocol_warnings.append("merged_submit_inventory")
            final_submit = merged_submit

    verifier_result = verify_submit_answer(final_submit, all_tool_results)
    if protocol_errors:
        reasons = list(verifier_result.get("reasons") or [])
        reasons.extend(error for error in protocol_errors if error not in reasons)
        verifier_result["reasons"] = reasons
        verifier_result["ok"] = False
        verifier_result["retryable"] = True
    retry_raw_text = ""
    retry_round: dict[str, Any] = {}

    if not verifier_result.get("ok") and verifier_result.get("retryable"):
        prompt = build_answer_retry_prompt(
            final_submit,
            verifier_result,
            all_tool_results,
            current_round,
        )
        retry_raw_text = await _collect_image_generation(
            image_source,
            prompt,
            case_id=case_id,
            trace_start=trace_start,
            max_tokens=ANSWER_HARNESS_REANSWER_MAX_TOKENS,
        )
        retry_round = _parse_round(retry_raw_text)
        rounds.append(
            {
                "round": len(rounds) + 1,
                "mode": "reanswer",
                "raw_text": retry_raw_text,
                "parsed": retry_round,
            }
        )
        retry_submit = _submit_from_round(retry_round)
        retry_verifier = verify_submit_answer(retry_submit, all_tool_results)
        if retry_verifier.get("ok"):
            final_submit = retry_submit
            verifier_result = retry_verifier

    verified_answer = ""
    if verifier_result.get("ok"):
        verified_answer = normalize_answer(str(verifier_result.get("answer") or ""))

    answer_context = _answer_context(
        final_submit,
        all_tool_calls,
        all_tool_results,
        verified_answer,
    )
    logger.info(
        "case_id=%s harness_done elapsed_ms=%.3f answer=%r ok=%s "
        "tool_required=%s tool_reason=%s reasons=%s warnings=%s",
        case_id or "-",
        (time.perf_counter() - started) * 1000,
        answer_context.get("answer", ""),
        verifier_result.get("ok"),
        first_tool_intent.get("required"),
        first_tool_intent.get("reason"),
        ",".join(verifier_result.get("reasons") or []) or "-",
        ",".join(protocol_warnings) or "-",
    )
    return {
        "answer": answer_context.get("answer", ""),
        "answer_context": answer_context,
        "harness_rounds": rounds,
        "tool_intent": first_tool_intent,
        "tool_calls": all_tool_calls,
        "tool_results": all_tool_results,
        "submit_answer": final_submit,
        "verifier_result": verifier_result,
        "protocol_warnings": protocol_warnings,
        "reanswer_raw_text": retry_raw_text,
        "reanswer_result": retry_round,
    }
