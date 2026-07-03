import json
import logging
import os
import time
import asyncio
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from app.agent.guard import parse_and_guard
from app.agent.solver import (
    run_decoupled_ref_debug_pipeline,
    stream_decoupled_ref_pipeline,
)
from app.answer_norm import normalize_answer
from app.config import (
    ENABLE_RAW_DEBUG,
    VLLM_URL,
)
from app.json_guard import (
    FALLBACK_REF_SAMPLES,
    FALLBACK_SOLUTION,
    extract_complete_string_field,
    normalize_solution,
)
from app.stream_utils import pack_meta, pack_text


app = FastAPI()
logger = logging.getLogger(__name__)
_model_ready = asyncio.Event()
_readiness_task = None
_readiness_status = {
    "status": "starting",
    "last_error": None,
}


def _log_timing(case_id: str, event: str, started: float, **fields) -> None:
    parts = [
        f"case_id={case_id}",
        f"timing event={event}",
        f"elapsed_ms={(time.perf_counter() - started) * 1000:.3f}",
    ]
    for key, value in fields.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.3f}")
        else:
            parts.append(f"{key}={value}")
    logger.info(" ".join(parts))


def _vllm_health_url() -> str:
    parsed = urlsplit(VLLM_URL)
    return f"{parsed.scheme}://{parsed.netloc}/health"


async def _is_vllm_ready(timeout: float = 1.5) -> bool:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(_vllm_health_url())
        return response.status_code == 200
    except httpx.HTTPError:
        return False


async def _wait_for_vllm_ready() -> None:
    wait_seconds = float(os.getenv("VLLM_REQUEST_WAIT_SECONDS", "3600"))
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if _model_ready.is_set():
            return
        if await _is_vllm_ready(timeout=2.0):
            _model_ready.set()
            _readiness_status.update({"status": "ready", "last_error": None})
            return
        await asyncio.sleep(2.0)
    raise TimeoutError(f"vLLM was not ready after {wait_seconds:.0f} seconds")


async def _prepare_model_readiness() -> None:
    wait_seconds = float(os.getenv("VLLM_REQUEST_WAIT_SECONDS", "3600"))
    deadline = time.monotonic() + wait_seconds
    _readiness_status.update({"status": "waiting_for_vllm", "last_error": None})

    while time.monotonic() < deadline:
        if await _is_vllm_ready(timeout=2.0):
            _model_ready.set()
            _readiness_status.update({"status": "ready", "last_error": None})
            logger.info("vLLM health check passed; API is ready")
            return
        await asyncio.sleep(2.0)

    _readiness_status.update(
        {
            "status": "error",
            "last_error": f"vLLM health was not ready after {wait_seconds:.0f}s",
        }
    )
    logger.error(_readiness_status["last_error"])


@app.on_event("startup")
async def startup() -> None:
    global _readiness_task
    _readiness_task = asyncio.create_task(_prepare_model_readiness())


@app.on_event("shutdown")
async def shutdown() -> None:
    if _readiness_task and not _readiness_task.done():
        _readiness_task.cancel()


@app.get("/ready")
async def ready() -> JSONResponse:
    if _model_ready.is_set():
        return JSONResponse({"status": "ok", "model_ready": True}, status_code=200)

    vllm_health_ready = await _is_vllm_ready(timeout=0.5)
    if vllm_health_ready:
        _model_ready.set()
        _readiness_status.update({"status": "ready", "last_error": None})
        return JSONResponse({"status": "ok", "model_ready": True}, status_code=200)

    return JSONResponse(
        {
            "status": _readiness_status["status"],
            "model_ready": False,
            "vllm_health_ready": vllm_health_ready,
            "last_error": _readiness_status["last_error"],
        },
        status_code=503,
    )


@app.get("/model_ready")
async def model_ready() -> JSONResponse:
    return await ready()


@app.post("/exam_generate")
async def exam_generate(
    case_id: str = Form(...),
    question_image: UploadFile = File(...),
):
    async def stream():
        started = time.perf_counter()
        first_token_ms = None
        raw_parts: list[str] = []
        committed: dict[str, str] = {}
        _log_timing(case_id, "request_started", started)

        def mark_first_token() -> None:
            nonlocal first_token_ms
            if first_token_ms is None:
                first_token_ms = (time.perf_counter() - started) * 1000

        def field_value(field: str, value: object) -> str:
            if field == "answer":
                return normalize_answer(str(value or ""))
            if field == "solution":
                return normalize_solution(value or FALLBACK_SOLUTION)
            return str(value or FALLBACK_REF_SAMPLES)

        def field_chunk(field: str, value: str) -> str:
            encoded = json.dumps(value, ensure_ascii=False)
            if field == "answer":
                return '{"answer":' + encoded
            if field == "solution":
                return ',"solution":' + encoded
            return ',"ref_samples":' + encoded + "}"

        try:
            _log_timing(case_id, "ready_wait_start", started)
            await _wait_for_vllm_ready()
            _log_timing(case_id, "ready_wait_done", started)

            image_read_started = time.perf_counter()
            image_bytes = await question_image.read()
            _log_timing(
                case_id,
                "image_read_done",
                started,
                read_ms=(time.perf_counter() - image_read_started) * 1000,
                image_bytes=len(image_bytes),
            )
            if not image_bytes:
                raise ValueError("empty question image")

            async for event in stream_decoupled_ref_pipeline(
                image_bytes,
                case_id=case_id,
                trace_start=started,
            ):
                field = event.get("field", "")
                if field not in {"answer", "solution", "ref_samples"}:
                    continue
                if field in committed:
                    continue
                expected_fields = ("answer", "solution", "ref_samples")
                if any(
                    previous not in committed
                    for previous in expected_fields[: expected_fields.index(field)]
                ):
                    continue
                value = field_value(field, event.get("value", ""))
                if field == "answer" and not value.strip():
                    continue
                committed[field] = value
                chunk = field_chunk(field, value)
                raw_parts.append(chunk)
                _log_timing(
                    case_id,
                    "field_committed",
                    started,
                    field=field,
                    value_chars=len(value),
                    raw_chars=sum(len(part) for part in raw_parts),
                    mode="decoupled_ref",
                )
                mark_first_token()
                yield pack_text(case_id, chunk)
        except Exception:
            logger.exception("case_id=%s exam generation failed", case_id)
        finally:
            try:
                await question_image.close()
            except Exception:
                pass

        raw_text = "".join(raw_parts)
        result, reasons = parse_and_guard(raw_text)
        if (
            committed.get("answer")
            and result.get("answer")
            and committed["answer"] != result["answer"]
        ):
            logger.warning(
                "case_id=%s agent answer/solution conflict after commit: "
                "committed_answer=%r guarded_answer=%r",
                case_id,
                committed["answer"],
                result["answer"],
            )
        _log_timing(
            case_id,
            "agent_model_output_parsed",
            started,
            raw_chars=len(raw_text),
            committed_fields=",".join(committed.keys()) or "-",
            guard_reasons=",".join(reasons) or "-",
        )

        # Complete every field that was not safely committed during streaming.
        for field in ("answer", "solution", "ref_samples"):
            if field in committed:
                continue
            extracted = extract_complete_string_field(raw_text, field)
            if field == "answer" and not normalize_answer(str(extracted or "")):
                source_value = result.get(field)
            else:
                source_value = extracted if extracted is not None else result.get(field)
            value = field_value(field, source_value)
            committed[field] = value
            _log_timing(
                case_id,
                "field_completed_after_stream",
                started,
                field=field,
                value_chars=len(value),
            )
            mark_first_token()
            yield pack_text(case_id, field_chunk(field, value))

        total_ms = (time.perf_counter() - started) * 1000
        _log_timing(
            case_id,
            "response_completed",
            started,
            first_token_ms=first_token_ms if first_token_ms is not None else total_ms,
            total_ms=total_ms,
            output_chars=len(raw_text),
        )
        yield pack_meta(
            first_token_ms if first_token_ms is not None else total_ms,
            total_ms,
        )

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/debug/raw_generate")
async def debug_raw_generate(
    case_id: str = Form(...),
    question_image: UploadFile = File(...),
):
    if not ENABLE_RAW_DEBUG:
        return JSONResponse({"detail": "not found"}, status_code=404)

    started = time.perf_counter()
    try:
        await _wait_for_vllm_ready()
        image_bytes = await question_image.read()
        if not image_bytes:
            raise ValueError("empty question image")
        result = await run_decoupled_ref_debug_pipeline(
            image_bytes,
            case_id=case_id,
            trace_start=started,
        )
        result["total_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return JSONResponse(result)
    except Exception as exc:
        logger.exception("case_id=%s debug raw generation failed", case_id)
        return JSONResponse({"error": str(exc)}, status_code=500)
    finally:
        try:
            await question_image.close()
        except Exception:
            pass
