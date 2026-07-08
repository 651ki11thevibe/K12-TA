import base64
import json
import logging
import math
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Optional, Union

import httpx
from PIL import Image, ImageOps

from app.config import (
    ENABLE_THINKING,
    IMAGE_JPEG_OPTIMIZE,
    IMAGE_JPEG_QUALITY,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_TOKENS,
    MIN_P,
    MODEL_NAME,
    PRESENCE_PENALTY,
    REPETITION_PENALTY,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    VLLM_URL,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedImagePayload:
    image_url: str
    image_info: dict[str, Any]
    image_b64_chars: int


class PreparedImageCache:
    """Request-scoped cache for a preprocessed image and its base64 payload."""

    def __init__(self, image_bytes: bytes) -> None:
        self.image_bytes = image_bytes
        self._payloads: dict[float, PreparedImagePayload] = {}

    @property
    def input_bytes(self) -> int:
        return len(self.image_bytes)

    def get(
        self,
        *,
        scale: float,
        case_id: Optional[str] = None,
        trace_start: Optional[float] = None,
        attempt: int = 1,
    ) -> PreparedImagePayload:
        key = round(float(scale), 6)
        cached = self._payloads.get(key)
        if cached is not None:
            _log_timing(
                case_id,
                "vllm_image_cache_hit",
                trace_start,
                attempt=attempt,
                scale=scale,
                input_bytes=self.input_bytes,
                **cached.image_info,
            )
            return cached

        prepare_started = time.perf_counter()
        prepared_image, image_info = _prepare_image(
            self.image_bytes,
            max_pixels=max(1, int(MAX_IMAGE_PIXELS * scale)),
            max_side=max(1, int(MAX_IMAGE_SIDE * math.sqrt(scale))),
        )
        image_b64 = base64.b64encode(prepared_image).decode("ascii")
        payload = PreparedImagePayload(
            image_url=f"data:image/jpeg;base64,{image_b64}",
            image_info=image_info,
            image_b64_chars=len(image_b64),
        )
        self._payloads[key] = payload
        _log_timing(
            case_id,
            "vllm_image_prepared",
            trace_start,
            attempt=attempt,
            scale=scale,
            prepare_ms=(time.perf_counter() - prepare_started) * 1000,
            input_bytes=self.input_bytes,
            **image_info,
        )
        return payload


def _log_timing(
    case_id: Optional[str],
    event: str,
    trace_start: Optional[float] = None,
    **fields,
) -> None:
    parts = [f"case_id={case_id or '-'}", f"timing event={event}"]
    if trace_start is not None:
        parts.append(f"elapsed_ms={(time.perf_counter() - trace_start) * 1000:.3f}")
    for key, value in fields.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.3f}")
        else:
            parts.append(f"{key}={value}")
    logger.info(" ".join(parts))


def _prepare_image(
    image_bytes: bytes,
    max_pixels: int = MAX_IMAGE_PIXELS,
    max_side: int = MAX_IMAGE_SIDE,
    jpeg_quality: int = IMAGE_JPEG_QUALITY,
    jpeg_optimize: bool = IMAGE_JPEG_OPTIMIZE,
) -> tuple[bytes, dict]:
    with Image.open(BytesIO(image_bytes)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        scale = min(
            1.0,
            max_side / max(width, height),
            math.sqrt(max_pixels / (width * height)),
        )
        if scale < 1.0:
            image = image.resize(
                (max(1, round(width * scale)), max(1, round(height * scale))),
                Image.Resampling.LANCZOS,
            )

        output = BytesIO()
        quality = max(35, min(95, int(jpeg_quality)))
        image.save(output, format="JPEG", quality=quality, optimize=jpeg_optimize)
        prepared = output.getvalue()
        return prepared, {
            "input_width": width,
            "input_height": height,
            "output_width": image.size[0],
            "output_height": image.size[1],
            "output_bytes": len(prepared),
            "jpeg_quality": quality,
            "jpeg_optimize": jpeg_optimize,
        }


def _sampling_payload(
    *,
    max_tokens: Optional[int],
    temperature: Optional[float],
    top_p: Optional[float],
    repetition_penalty: Optional[float],
) -> dict:
    return {
        "max_tokens": max_tokens if max_tokens is not None else MAX_TOKENS,
        "temperature": temperature if temperature is not None else TEMPERATURE,
        "top_p": top_p if top_p is not None else TOP_P,
        "top_k": TOP_K,
        "min_p": MIN_P,
        "presence_penalty": PRESENCE_PENALTY,
        "repetition_penalty": (
            repetition_penalty
            if repetition_penalty is not None
            else REPETITION_PENALTY
        ),
        "chat_template_kwargs": {"enable_thinking": ENABLE_THINKING},
    }


ImageSource = Union[bytes, PreparedImageCache]


def _as_image_cache(image_source: ImageSource) -> PreparedImageCache:
    if isinstance(image_source, PreparedImageCache):
        return image_source
    return PreparedImageCache(image_source)


def _build_image_payload(
    image_source: PreparedImageCache,
    scale: float,
    stream: bool,
    prompt: str,
    case_id: Optional[str] = None,
    trace_start: Optional[float] = None,
    attempt: int = 1,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    repetition_penalty: Optional[float] = None,
) -> dict:
    build_started = time.perf_counter()
    prepared_payload = image_source.get(
        scale=scale,
        case_id=case_id,
        trace_start=trace_start,
        attempt=attempt,
    )
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": prepared_payload.image_url},
                    },
                ],
            }
        ],
        **_sampling_payload(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        ),
        "stream": stream,
    }
    _log_timing(
        case_id,
        "vllm_payload_built",
        trace_start,
        attempt=attempt,
        scale=scale,
        build_ms=(time.perf_counter() - build_started) * 1000,
        prompt_chars=len(prompt),
        image_b64_chars=prepared_payload.image_b64_chars,
    )
    return payload


def _build_text_payload(
    prompt: str,
    stream: bool,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    repetition_penalty: Optional[float] = None,
) -> dict:
    return {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        **_sampling_payload(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        ),
        "stream": stream,
    }


async def _call_vllm_image_stream(
    image_source: ImageSource,
    prompt: str,
    case_id: Optional[str] = None,
    trace_start: Optional[float] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    repetition_penalty: Optional[float] = None,
) -> AsyncIterator[str]:
    """Yield text deltas from vLLM's OpenAI-compatible SSE response."""
    prepared_source = _as_image_cache(image_source)
    async with httpx.AsyncClient(timeout=120.0) as client:
        retry_scales = (1.0, 0.6, 0.36)
        for attempt, scale in enumerate(retry_scales, start=1):
            payload = _build_image_payload(
                prepared_source,
                scale=scale,
                stream=True,
                prompt=prompt,
                case_id=case_id,
                trace_start=trace_start,
                attempt=attempt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            request_started = time.perf_counter()
            _log_timing(
                case_id,
                "vllm_request_start",
                trace_start,
                attempt=attempt,
                scale=scale,
            )
            async with client.stream("POST", VLLM_URL, json=payload) as response:
                _log_timing(
                    case_id,
                    "vllm_response_headers",
                    trace_start,
                    attempt=attempt,
                    scale=scale,
                    status_code=response.status_code,
                    request_ms=(time.perf_counter() - request_started) * 1000,
                )
                if response.status_code >= 400:
                    body = (await response.aread()).decode(
                        "utf-8", errors="replace"
                    )
                    if (
                        response.status_code == 400
                        and "maximum model length" in body.lower()
                        and attempt < len(retry_scales)
                    ):
                        logger.warning(
                            "vLLM input exceeded context; retrying with image "
                            "scale %.2f",
                            retry_scales[attempt],
                        )
                        _log_timing(
                            case_id,
                            "vllm_retry_resize",
                            trace_start,
                            attempt=attempt,
                            scale=scale,
                            status_code=response.status_code,
                        )
                        continue
                    raise RuntimeError(
                        f"vLLM HTTP {response.status_code}: {body[:2000]}"
                    )

                completed = False
                first_delta_seen = False
                delta_count = 0
                output_chars = 0
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = line[5:].strip()
                    if event == "[DONE]":
                        completed = True
                        break
                    if not event:
                        continue
                    data = json.loads(event)
                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        if not first_delta_seen:
                            first_delta_seen = True
                            _log_timing(
                                case_id,
                                "vllm_first_delta",
                                trace_start,
                                attempt=attempt,
                                scale=scale,
                                request_ms=(
                                    time.perf_counter() - request_started
                                )
                                * 1000,
                                delta_chars=len(content),
                            )
                        delta_count += 1
                        output_chars += len(content)
                        yield content
                    if choice.get("finish_reason") is not None:
                        completed = True

                if not completed:
                    raise RuntimeError("vLLM stream ended before completion")
                _log_timing(
                    case_id,
                    "vllm_stream_completed",
                    trace_start,
                    attempt=attempt,
                    scale=scale,
                    request_ms=(time.perf_counter() - request_started) * 1000,
                    delta_count=delta_count,
                    output_chars=output_chars,
                )
                return

        raise RuntimeError("vLLM request failed after image resize retries")


async def call_vllm_image_once(
    image_source: ImageSource,
    prompt: str,
    case_id: Optional[str] = None,
    trace_start: Optional[float] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    repetition_penalty: Optional[float] = None,
) -> str:
    chunks = []
    async for chunk in _call_vllm_image_stream(
        image_source,
        prompt=prompt,
        case_id=case_id,
        trace_start=trace_start,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    ):
        chunks.append(chunk)
    return "".join(chunks)


async def call_vllm_text_stream(
    prompt: str,
    case_id: Optional[str] = None,
    trace_start: Optional[float] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    repetition_penalty: Optional[float] = None,
) -> AsyncIterator[str]:
    """Yield text deltas from a text-only vLLM request."""
    request_started = time.perf_counter()
    payload = _build_text_payload(
        prompt,
        stream=True,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    _log_timing(
        case_id,
        "vllm_text_stream_start",
        trace_start,
        prompt_chars=len(prompt),
        max_tokens=payload["max_tokens"],
    )
    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", VLLM_URL, json=payload) as response:
            _log_timing(
                case_id,
                "vllm_text_stream_headers",
                trace_start,
                status_code=response.status_code,
                request_ms=(time.perf_counter() - request_started) * 1000,
            )
            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"vLLM HTTP {response.status_code}: {body[:2000]}"
                )

            completed = False
            first_delta_seen = False
            delta_count = 0
            output_chars = 0
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                event = line[5:].strip()
                if event == "[DONE]":
                    completed = True
                    break
                if not event:
                    continue
                data = json.loads(event)
                choices = data.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if isinstance(content, str) and content:
                    if not first_delta_seen:
                        first_delta_seen = True
                        _log_timing(
                            case_id,
                            "vllm_text_first_delta",
                            trace_start,
                            request_ms=(time.perf_counter() - request_started)
                            * 1000,
                            delta_chars=len(content),
                        )
                    delta_count += 1
                    output_chars += len(content)
                    yield content
                if choice.get("finish_reason") is not None:
                    completed = True

            if not completed:
                raise RuntimeError("vLLM text stream ended before completion")
            _log_timing(
                case_id,
                "vllm_text_stream_completed",
                trace_start,
                request_ms=(time.perf_counter() - request_started) * 1000,
                delta_count=delta_count,
                output_chars=output_chars,
            )
