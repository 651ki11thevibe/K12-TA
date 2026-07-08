#!/usr/bin/env python3
"""Run a local platform-like streaming evaluation against /exam_generate.

The script reads a Vision-Only dataset manifest, sends each image as
multipart/form-data, consumes application/x-ndjson line by line, and records
client-side protocol/product first-text latency, total latency, JSON parse
status, and objective answer match when the manifest contains an expected
answer.
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import mimetypes
import os
import random
import re
import ssl
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit


DEFAULT_DATASET = Path(
    "/mnt/data/i-huzhenyuan/projects/test_assist/data/eeval_vision_photo_test"
)
REQUIRED_FIELDS = ("answer", "solution", "ref_samples")


@dataclass
class DatasetCase:
    case_id: str
    sample_id: str
    mode: str
    image_path: Path
    image: str
    expected: Optional[str]
    items: list[dict[str, Any]]


class RunLogger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("w", encoding="utf-8")

    def close(self) -> None:
        self.handle.close()

    def info(self, message: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [INFO] {message}"
        print(line, flush=True)
        self.handle.write(line + "\n")
        self.handle.flush()

    def error(self, message: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [ERROR] {message}"
        print(line, file=sys.stderr, flush=True)
        self.handle.write(line + "\n")
        self.handle.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate the exam-assistant platform evaluation locally."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Defaults to DATASET/manifest.jsonl.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:6580")
    parser.add_argument("--endpoint", default="/exam_generate")
    parser.add_argument("--ready-path", default="/ready")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--mode", choices=("single", "multi"))
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=20260630)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--ready-timeout", type=float, default=3600.0)
    parser.add_argument("--ready-interval", type=float, default=2.0)
    parser.add_argument("--skip-ready", action="store_true")
    parser.add_argument("--first-token-threshold-ms", type=float, default=800.0)
    parser.add_argument(
        "--latency-mode",
        choices=("product", "protocol"),
        default="product",
        help=(
            "Metric used for threshold/failure statistics. 'product' ignores "
            "JSON scaffolding such as {\"answer\": and waits for real field "
            "content; 'protocol' counts the first NDJSON text chunk."
        ),
    )
    parser.add_argument(
        "--save-output-text",
        action="store_true",
        help="Store full model output in cases.jsonl and failures.jsonl.",
    )
    parser.add_argument(
        "--debug-failures",
        action="store_true",
        help=(
            "After normal evaluation, call /debug/raw_generate for failed cases "
            "and write failures_debug.jsonl with stage-level model outputs."
        ),
    )
    parser.add_argument("--debug-endpoint", default="/debug/raw_generate")
    parser.add_argument(
        "--debug-failure-limit",
        type=int,
        default=0,
        help="Limit debug calls for failed cases. 0 means all failures.",
    )
    parser.add_argument(
        "--debug-text-limit",
        type=int,
        default=12000,
        help="Max characters retained per raw model text field in failure debug output.",
    )
    parser.add_argument(
        "--container-name",
        help="Optional docker container name. If set, docker logs are copied after eval.",
    )
    return parser.parse_args()


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return float(ordered[index])


def jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} invalid JSONL: {exc}") from exc
    return records


def load_cases(args: argparse.Namespace) -> list[DatasetCase]:
    manifest = args.manifest or args.dataset / "manifest.jsonl"
    records = jsonl_records(manifest)
    cases: list[DatasetCase] = []
    for index, record in enumerate(records, start=1):
        mode = str(record.get("mode", ""))
        if args.mode and mode != args.mode:
            continue
        image = str(record.get("image", ""))
        sample_id = str(record.get("sample_id") or Path(image).stem or index)
        image_path = args.dataset / image
        cases.append(
            DatasetCase(
                case_id=sample_id,
                sample_id=sample_id,
                mode=mode,
                image_path=image_path,
                image=image,
                expected=record.get("expected"),
                items=record.get("items") or [],
            )
        )

    if args.shuffle:
        random.Random(args.seed).shuffle(cases)
    if args.offset:
        cases = cases[args.offset :]
    if args.limit is not None:
        cases = cases[: args.limit]
    return cases


def http_connection(parsed_url, timeout: float):
    port = parsed_url.port
    host = parsed_url.hostname
    if not host:
        raise ValueError(f"invalid base url: {parsed_url.geturl()}")
    if parsed_url.scheme == "https":
        context = ssl.create_default_context()
        return http.client.HTTPSConnection(host, port, timeout=timeout, context=context)
    return http.client.HTTPConnection(host, port, timeout=timeout)


def request_path(parsed_url, path: str) -> str:
    base_path = parsed_url.path.rstrip("/")
    target = path if path.startswith("/") else "/" + path
    return (base_path + target) or "/"


def wait_ready(args: argparse.Namespace, logger: RunLogger) -> bool:
    parsed = urlsplit(args.base_url)
    deadline = time.monotonic() + args.ready_timeout
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        conn = None
        try:
            conn = http_connection(parsed, timeout=min(args.ready_interval, 5.0))
            conn.request("GET", request_path(parsed, args.ready_path))
            response = conn.getresponse()
            body = response.read(4096).decode("utf-8", errors="replace")
            if response.status == 200:
                logger.info(
                    f"ready check passed attempt={attempt} status={response.status} body={body[:200]}"
                )
                return True
            logger.info(
                f"ready check waiting attempt={attempt} status={response.status} body={body[:200]}"
            )
        except Exception as exc:
            logger.info(f"ready check waiting attempt={attempt} error={exc}")
        finally:
            if conn is not None:
                conn.close()
        time.sleep(args.ready_interval)
    logger.error(f"ready check timeout after {args.ready_timeout:.0f}s")
    return False


def multipart_body(case_id: str, image_path: Path) -> tuple[bytes, str]:
    boundary = f"----exam-assistant-boundary-{time.time_ns()}"
    mime = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
    image_bytes = image_path.read_bytes()
    chunks = [
        f"--{boundary}\r\n".encode(),
        b'Content-Disposition: form-data; name="case_id"\r\n\r\n',
        case_id.encode("utf-8"),
        b"\r\n",
        f"--{boundary}\r\n".encode(),
        (
            f'Content-Disposition: form-data; name="question_image"; '
            f'filename="{image_path.name}"\r\n'
        ).encode("utf-8"),
        f"Content-Type: {mime}\r\n\r\n".encode("utf-8"),
        image_bytes,
        b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    return b"".join(chunks), boundary


def strip_wrappers(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    return cleaned.strip()


def parse_output_json(text: str) -> tuple[Optional[dict[str, Any]], str]:
    cleaned = strip_wrappers(text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, ""
        return None, f"top-level JSON is {type(parsed).__name__}, not object"
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            parsed, _ = decoder.raw_decode(cleaned[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed, ""
    return None, "could not parse accumulated text as JSON object"


FIELD_VALUE_RE = re.compile(
    r'"(?:answer|solution|ref_samples)"\s*:\s*"',
    flags=re.IGNORECASE,
)


def first_product_text_fragment(accumulated_text: str) -> Optional[str]:
    """Return the first real field-content fragment, ignoring JSON scaffolding."""
    cleaned = strip_wrappers(accumulated_text)
    for match in FIELD_VALUE_RE.finditer(cleaned):
        index = match.end()
        while index < len(cleaned):
            char = cleaned[index]
            if char in " \t\r\n":
                index += 1
                continue
            if char == '"':
                break
            if char == "\\" and index + 1 < len(cleaned):
                return cleaned[index : index + 2]
            return char

    # If the service ever streams non-JSON error text, count the first visible
    # character as product content, but do not count a partial JSON object key.
    stripped = cleaned.lstrip()
    if stripped and not re.match(
        r'^[{[]?\s*"?(?:answer|solution|ref_samples)"?\s*:?\s*$',
        stripped,
        flags=re.IGNORECASE,
    ):
        return stripped[0]
    return None


def normalize_answer(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    text = re.sub(r"^\s*(?:(?:答案是|答案|故选|选)\s*[:：]?\s*)+", "", text)
    text = re.sub(r"(?i)([ABCD])\s*项", r"\1", text)
    text = text.strip()
    single = re.fullmatch(r"(?i)[（(]?\s*([ABCD])\s*[）)]?[。.]?", text)
    if single:
        return single.group(1).upper()
    if re.fullmatch(r"(?:正确|对)[。.]?", text):
        return "√"
    if re.fullmatch(r"(?:错误|错)[。.]?", text):
        return "×"
    return re.sub(r"\s+", " ", text)


def parse_indexed_answers(value: Any) -> dict[str, str]:
    text = normalize_answer(value)
    answers: dict[str, str] = {}
    pattern = re.compile(
        r"(?:^|[\s;；,，])(?:第)?[（(]?(?P<idx>\d+)[）)]?\s*"
        r"[.、:：]?\s*(?P<ans>[ABCD√×])",
        flags=re.IGNORECASE,
    )
    for match in pattern.finditer(" " + text):
        answers[match.group("idx")] = match.group("ans").upper()
    return answers


def answer_score(expected: Optional[str], predicted: Any) -> Optional[float]:
    if expected is None:
        return None
    expected_text = normalize_answer(expected)
    predicted_text = normalize_answer(predicted)
    expected_multi = parse_indexed_answers(expected_text)
    if expected_multi:
        predicted_multi = parse_indexed_answers(predicted_text)
        correct = sum(
            1 for key, value in expected_multi.items() if predicted_multi.get(key) == value
        )
        return correct / len(expected_multi)
    return 1.0 if predicted_text == expected_text else 0.0


def answer_matches(expected: Optional[str], predicted: Any) -> Optional[bool]:
    score = answer_score(expected, predicted)
    if score is None:
        return None
    return score >= 1.0


def evaluate_case(
    args: argparse.Namespace,
    parsed_url,
    case: DatasetCase,
) -> dict[str, Any]:
    started = time.perf_counter()
    first_line_ms = None
    first_protocol_text_ms = None
    first_product_text_ms = None
    text_parts: list[str] = []
    ndjson_errors: list[str] = []
    meta: dict[str, Any] = {}
    error = ""
    status = 0

    if not case.image_path.is_file():
        error = f"image not found: {case.image_path}"
    else:
        conn = None
        try:
            body, boundary = multipart_body(case.case_id, case.image_path)
            headers = {
                "Accept": "application/x-ndjson",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            }
            conn = http_connection(parsed_url, timeout=args.request_timeout)
            conn.request("POST", request_path(parsed_url, args.endpoint), body=body, headers=headers)
            response = conn.getresponse()
            status = response.status
            while True:
                raw_line = response.readline()
                if not raw_line:
                    break
                now = time.perf_counter()
                if first_line_ms is None:
                    first_line_ms = (now - started) * 1000
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    ndjson_errors.append(f"{exc}: {line[:200]}")
                    continue
                if "text" in payload:
                    if first_protocol_text_ms is None:
                        first_protocol_text_ms = (now - started) * 1000
                    text_parts.append(str(payload["text"]))
                    if (
                        first_product_text_ms is None
                        and first_product_text_fragment("".join(text_parts)) is not None
                    ):
                        first_product_text_ms = (now - started) * 1000
                elif "_meta" in payload and isinstance(payload["_meta"], dict):
                    meta = payload["_meta"]
            response.read()
        except Exception as exc:
            error = str(exc)
        finally:
            if conn is not None:
                conn.close()

    total_ms = (time.perf_counter() - started) * 1000
    output_text = "".join(text_parts)
    parsed_output, parse_error = parse_output_json(output_text)
    parsed_ok = parsed_output is not None
    predicted_answer = parsed_output.get("answer") if parsed_output else None
    score = answer_score(case.expected, predicted_answer)
    answer_correct = answer_matches(case.expected, predicted_answer)
    first_text_ms = (
        first_product_text_ms
        if args.latency_mode == "product"
        else first_protocol_text_ms
    )

    missing_fields: list[str] = []
    if parsed_output is not None:
        for field in REQUIRED_FIELDS:
            if field == "answer" and case.expected is None:
                continue
            value = parsed_output.get(field)
            if value is None or str(value).strip() == "":
                missing_fields.append(field)

    failure_reasons: list[str] = []
    if error:
        failure_reasons.append("request_error")
    if status and status != 200:
        failure_reasons.append(f"http_{status}")
    if ndjson_errors:
        failure_reasons.append("ndjson_decode_error")
    if not parsed_ok:
        failure_reasons.append("parse_failed")
    if missing_fields:
        failure_reasons.append("missing_fields:" + ",".join(missing_fields))
    if answer_correct is False:
        failure_reasons.append("answer_mismatch")
    if first_text_ms is None:
        failure_reasons.append(f"no_{args.latency_mode}_text_chunk")
    elif first_text_ms >= args.first_token_threshold_ms:
        failure_reasons.append(
            f"first_{args.latency_mode}_text>={int(args.first_token_threshold_ms)}ms"
        )

    record = {
        "case_id": case.case_id,
        "sample_id": case.sample_id,
        "mode": case.mode,
        "image": case.image,
        "expected": case.expected,
        "predicted_answer": predicted_answer,
        "answer_score": round(score, 6) if score is not None else None,
        "answer_correct": answer_correct,
        "http_status": status,
        "first_line_ms": round(first_line_ms, 3) if first_line_ms is not None else None,
        "first_protocol_text_ms": (
            round(first_protocol_text_ms, 3)
            if first_protocol_text_ms is not None
            else None
        ),
        "first_product_text_ms": (
            round(first_product_text_ms, 3)
            if first_product_text_ms is not None
            else None
        ),
        "first_text_ms": round(first_text_ms, 3) if first_text_ms is not None else None,
        "total_ms": round(total_ms, 3),
        "service_first_token_ms": meta.get("first_token_ms"),
        "service_total_ms": meta.get("total_ms"),
        "parse_ok": parsed_ok,
        "parse_error": parse_error,
        "missing_fields": missing_fields,
        "ndjson_errors": ndjson_errors[:3],
        "failure_reasons": failure_reasons,
        "error": error,
        "output_chars": len(output_text),
        "output_preview": output_text[:500].replace("\n", "\\n"),
        "items": case.items,
    }
    if args.save_output_text:
        record["output_text"] = output_text
    return record


def truncate_text(value: Any, limit: int) -> Any:
    if not isinstance(value, str):
        return value
    if limit <= 0 or len(value) <= limit:
        return value
    return value[:limit] + f"...<truncated {len(value) - limit} chars>"


def compact_stage_text(value: Any, limit: int) -> Any:
    if isinstance(value, dict):
        return {key: compact_stage_text(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        return [compact_stage_text(item, limit) for item in value]
    return truncate_text(value, limit)


def post_json_multipart(
    args: argparse.Namespace,
    parsed_url,
    endpoint: str,
    case: DatasetCase,
) -> tuple[int, dict[str, Any] | None, str]:
    conn = None
    try:
        body, boundary = multipart_body(case.case_id, case.image_path)
        headers = {
            "Accept": "application/json",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        }
        conn = http_connection(parsed_url, timeout=args.request_timeout)
        conn.request(
            "POST",
            request_path(parsed_url, endpoint),
            body=body,
            headers=headers,
        )
        response = conn.getresponse()
        status = response.status
        raw_body = response.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError:
            return status, None, raw_body[:2000]
        if isinstance(payload, dict):
            return status, payload, ""
        return status, None, f"debug response JSON is {type(payload).__name__}"
    except Exception as exc:
        return 0, None, str(exc)
    finally:
        if conn is not None:
            conn.close()


def summarize_harness_round(round_data: dict[str, Any], text_limit: int) -> dict[str, Any]:
    parsed = round_data.get("parsed")
    parsed = parsed if isinstance(parsed, dict) else {}
    submit = parsed.get("submit_answer")
    submit = submit if isinstance(submit, dict) else {}
    tool_calls = parsed.get("tool_calls")
    if not isinstance(tool_calls, list):
        tool_calls = []
    tool_intent = parsed.get("tool_intent")
    tool_intent = tool_intent if isinstance(tool_intent, dict) else {}
    return {
        "round": round_data.get("round"),
        "mode": round_data.get("mode"),
        "raw_text": truncate_text(str(round_data.get("raw_text") or ""), text_limit),
        "raw_chars": len(str(round_data.get("raw_text") or "")),
        "parsed_keys": sorted(parsed.keys()),
        "tool_intent": compact_stage_text(tool_intent, text_limit),
        "tool_calls": compact_stage_text(tool_calls, text_limit),
        "submit_answer": compact_stage_text(submit, text_limit),
        "submitted_answer": submit.get("answer"),
        "visible_item_count": submit.get("visible_item_count"),
        "items_count": len(submit.get("items") or [])
        if isinstance(submit.get("items"), list)
        else None,
    }


def build_failure_debug_record(
    failure_record: dict[str, Any],
    case: DatasetCase,
    debug_status: int,
    debug_payload: dict[str, Any] | None,
    debug_error: str,
    text_limit: int,
) -> dict[str, Any]:
    base = {
        "case_id": failure_record.get("case_id"),
        "sample_id": failure_record.get("sample_id"),
        "mode": failure_record.get("mode"),
        "image": failure_record.get("image"),
        "expected": failure_record.get("expected"),
        "predicted_answer": failure_record.get("predicted_answer"),
        "answer_score": failure_record.get("answer_score"),
        "answer_correct": failure_record.get("answer_correct"),
        "failure_reasons": failure_record.get("failure_reasons") or [],
        "first_text_ms": failure_record.get("first_text_ms"),
        "total_ms": failure_record.get("total_ms"),
        "items": case.items,
        "normal_output_preview": failure_record.get("output_preview"),
    }
    if debug_payload is None:
        base["debug"] = {
            "http_status": debug_status,
            "error": debug_error,
        }
        return base

    rounds = debug_payload.get("harness_rounds")
    if not isinstance(rounds, list):
        rounds = []
    verifier_result = debug_payload.get("verifier_result")
    verifier_result = verifier_result if isinstance(verifier_result, dict) else {}
    answer_context = debug_payload.get("answer_context")
    answer_context = answer_context if isinstance(answer_context, dict) else {}
    parsed_result = debug_payload.get("parsed_result")
    parsed_result = parsed_result if isinstance(parsed_result, dict) else {}

    base["debug"] = {
        "http_status": debug_status,
        "pipeline_mode": debug_payload.get("pipeline_mode"),
        "elapsed_ms": debug_payload.get("elapsed_ms") or debug_payload.get("total_ms"),
        "stage_rounds": [
            summarize_harness_round(round_data, text_limit)
            for round_data in rounds
            if isinstance(round_data, dict)
        ],
        "tool_intent": compact_stage_text(
            debug_payload.get("tool_intent") or {},
            text_limit,
        ),
        "tool_calls": compact_stage_text(
            debug_payload.get("tool_calls") or [],
            text_limit,
        ),
        "tool_results": compact_stage_text(
            debug_payload.get("tool_results") or [],
            text_limit,
        ),
        "submit_answer": compact_stage_text(
            debug_payload.get("submit_answer") or {},
            text_limit,
        ),
        "verifier_result": compact_stage_text(verifier_result, text_limit),
        "reanswer_raw_text": truncate_text(
            str(debug_payload.get("reanswer_raw_text") or ""),
            text_limit,
        ),
        "reanswer_result": compact_stage_text(
            debug_payload.get("reanswer_result") or {},
            text_limit,
        ),
        "answer_context": compact_stage_text(answer_context, text_limit),
        "solution_raw_text": truncate_text(
            str(debug_payload.get("solution_raw_text") or ""),
            text_limit,
        ),
        "solution_raw_chars": debug_payload.get("solution_raw_chars"),
        "ref_raw_text": truncate_text(
            str(debug_payload.get("ref_raw_text") or ""),
            text_limit,
        ),
        "ref_raw_chars": debug_payload.get("ref_raw_chars"),
        "parsed_result": compact_stage_text(parsed_result, text_limit),
        "guard_reasons": debug_payload.get("guard_reasons") or [],
    }
    return base


def debug_failed_cases(
    args: argparse.Namespace,
    parsed_url,
    cases_by_id: dict[str, DatasetCase],
    failures: list[dict[str, Any]],
    logger: RunLogger,
) -> list[dict[str, Any]]:
    if not args.debug_failures or not failures:
        return []
    selected = failures
    if args.debug_failure_limit > 0:
        selected = failures[: args.debug_failure_limit]
    logger.info(
        f"开始采集失败样本分阶段 debug: count={len(selected)} endpoint={args.debug_endpoint}"
    )
    debug_records: list[dict[str, Any]] = []
    for index, failure in enumerate(selected, start=1):
        case_id = str(failure.get("case_id") or "")
        case = cases_by_id.get(case_id)
        if case is None:
            debug_records.append(
                {
                    "case_id": case_id,
                    "failure_reasons": failure.get("failure_reasons") or [],
                    "debug": {"http_status": 0, "error": "case not found in manifest"},
                }
            )
            continue
        logger.info(
            f"debug failure case_id={case.case_id} ({index}/{len(selected)})"
        )
        status, payload, error = post_json_multipart(
            args,
            parsed_url,
            args.debug_endpoint,
            case,
        )
        debug_records.append(
            build_failure_debug_record(
                failure,
                case,
                status,
                payload,
                error,
                args.debug_text_limit,
            )
        )
    return debug_records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_cases_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fields = [
        "case_id",
        "sample_id",
        "mode",
        "image",
        "expected",
        "predicted_answer",
        "answer_score",
        "answer_correct",
        "http_status",
        "first_line_ms",
        "first_protocol_text_ms",
        "first_product_text_ms",
        "first_text_ms",
        "total_ms",
        "service_first_token_ms",
        "service_total_ms",
        "parse_ok",
        "parse_error",
        "missing_fields",
        "failure_reasons",
        "error",
        "output_chars",
        "output_preview",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {field: record.get(field, "") for field in fields}
            row["missing_fields"] = ";".join(record.get("missing_fields") or [])
            row["failure_reasons"] = ";".join(record.get("failure_reasons") or [])
            writer.writerow(row)


def summarize(records: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    first_text = [
        float(record["first_text_ms"])
        for record in records
        if record.get("first_text_ms") is not None
    ]
    first_protocol_text = [
        float(record["first_protocol_text_ms"])
        for record in records
        if record.get("first_protocol_text_ms") is not None
    ]
    first_product_text = [
        float(record["first_product_text_ms"])
        for record in records
        if record.get("first_product_text_ms") is not None
    ]
    totals = [float(record["total_ms"]) for record in records if record.get("total_ms") is not None]
    scored = [record for record in records if record.get("answer_score") is not None]
    answer_scores = [float(record["answer_score"]) for record in scored]
    reasons = Counter()
    for record in records:
        reasons.update(record.get("failure_reasons") or [])
    return {
        "cases": len(records),
        "request_completed": sum(1 for record in records if not record.get("error")),
        "parse_ok": sum(1 for record in records if record.get("parse_ok")),
        "failures": sum(1 for record in records if record.get("failure_reasons")),
        "answer_scored": len(scored),
        "answer_correct": sum(1 for record in scored if record.get("answer_correct") is True),
        "answer_case_exact_accuracy": round(
            sum(1 for record in scored if record.get("answer_correct") is True)
            / len(scored),
            6,
        )
        if scored
        else None,
        "answer_accuracy": round(statistics.mean(answer_scores), 6)
        if answer_scores
        else None,
        "latency_mode": args.latency_mode,
        "first_text_threshold_ms": args.first_token_threshold_ms,
        "first_text_lt_threshold": sum(
            1 for value in first_text if value < args.first_token_threshold_ms
        ),
        "first_text_avg": round(statistics.mean(first_text), 3) if first_text else None,
        "first_text_min": round(min(first_text), 3) if first_text else None,
        "first_text_p50": round(percentile(first_text, 0.5), 3) if first_text else None,
        "first_text_p90": round(percentile(first_text, 0.9), 3) if first_text else None,
        "first_text_max": round(max(first_text), 3) if first_text else None,
        "first_protocol_text_avg": round(statistics.mean(first_protocol_text), 3)
        if first_protocol_text
        else None,
        "first_product_text_avg": round(statistics.mean(first_product_text), 3)
        if first_product_text
        else None,
        "total_avg": round(statistics.mean(totals), 3) if totals else None,
        "total_p50": round(percentile(totals, 0.5), 3) if totals else None,
        "total_p90": round(percentile(totals, 0.9), 3) if totals else None,
        "total_max": round(max(totals), 3) if totals else None,
        "failure_reasons": dict(reasons),
    }


def copy_docker_logs(container_name: str, output_dir: Path, since_epoch: int, logger: RunLogger) -> None:
    log_path = output_dir / "container.log"
    command = ["docker", "logs", "--since", str(since_epoch), container_name]
    try:
        result = subprocess.run(command, text=True, capture_output=True, check=False)
    except FileNotFoundError:
        logger.error("docker command not found; skip container log copy")
        return
    log_path.write_text((result.stdout or "") + (result.stderr or ""), encoding="utf-8")
    logger.info(f"container logs copied to {log_path}")


def has_entries(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        next(path.iterdir())
    except StopIteration:
        return False
    return True


def unique_output_dir(path: Path) -> Path:
    if not path.exists() or not has_entries(path):
        return path
    for index in range(1, 1000):
        candidate = path.with_name(f"{path.name}_{index:03d}")
        if not candidate.exists() or not has_entries(candidate):
            return candidate
    raise RuntimeError(f"cannot find a free output dir near {path}")


def main() -> int:
    args = parse_args()
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.output_dir = Path("mock_eval_runs") / stamp
    if os.getenv("MOCK_EVAL_OUTPUT_DIR_PREPARED") != "1":
        args.output_dir = unique_output_dir(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logger = RunLogger(args.output_dir / "evaluation.log")
    started_epoch = int(time.time())
    try:
        logger.info("===== 开始执行本地模拟测评 =====")
        logger.info(f"dataset={args.dataset}")
        logger.info(f"base_url={args.base_url}")
        logger.info(f"output_dir={args.output_dir}")

        cases = load_cases(args)
        if not cases:
            logger.error("no cases loaded from manifest")
            return 2
        missing = [case.image for case in cases if not case.image_path.is_file()]
        if missing:
            logger.error(f"{len(missing)} image files are missing; first={missing[0]}")

        if not args.skip_ready and not wait_ready(args, logger):
            return 3

        parsed_url = urlsplit(args.base_url)
        records: list[dict[str, Any]] = []
        total_cases = len(cases)
        for index, case in enumerate(cases, start=1):
            logger.info(
                f"开始处理 case_id={case.case_id} ({index}/{total_cases}) image={case.image}"
            )
            record = evaluate_case(args, parsed_url, case)
            records.append(record)
            reasons = ";".join(record["failure_reasons"]) or "-"
            logger.info(
                "case_id={case_id} 完成: first_token={first}ms, "
                "protocol_first={protocol_first}ms, product_first={product_first}ms, "
                "total={total}ms, "
                "parse_ok={parse_ok}, answer_correct={answer}, reasons={reasons}".format(
                    case_id=record["case_id"],
                    first=record["first_text_ms"],
                    protocol_first=record["first_protocol_text_ms"],
                    product_first=record["first_product_text_ms"],
                    total=record["total_ms"],
                    parse_ok=record["parse_ok"],
                    answer=record["answer_correct"],
                    reasons=reasons,
                )
            )

        summary = summarize(records, args)
        failures = [record for record in records if record.get("failure_reasons")]
        cases_by_id = {case.case_id: case for case in cases}
        failure_debug_records = debug_failed_cases(
            args,
            parsed_url,
            cases_by_id,
            failures,
            logger,
        )

        write_jsonl(args.output_dir / "cases.jsonl", records)
        write_cases_csv(args.output_dir / "cases.csv", records)
        write_jsonl(args.output_dir / "failures.jsonl", failures)
        if failure_debug_records:
            write_jsonl(args.output_dir / "failures_debug.jsonl", failure_debug_records)
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        logger.info("===== 本地模拟测评完成 =====")
        logger.info(json.dumps(summary, ensure_ascii=False))
        logger.info(f"cases_csv={args.output_dir / 'cases.csv'}")
        logger.info(f"failures_jsonl={args.output_dir / 'failures.jsonl'}")
        if failure_debug_records:
            logger.info(
                f"failures_debug_jsonl={args.output_dir / 'failures_debug.jsonl'}"
            )
        logger.info(f"summary_json={args.output_dir / 'summary.json'}")

        if args.container_name:
            copy_docker_logs(args.container_name, args.output_dir, started_epoch, logger)
        return 0
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
