import os


TRUE_VALUES = {"1", "true", "yes", "y", "on"}


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in TRUE_VALUES


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


# Model and vLLM endpoint.
MODEL_PATH = _env("MODEL_PATH", "/model")
MODEL_NAME = _env("MODEL_NAME", MODEL_PATH)
VLLM_URL = _env("VLLM_URL", "http://127.0.0.1:8000/v1/chat/completions")

# Default generation parameters for vLLM requests.
MAX_TOKENS = _env_int("MAX_TOKENS", 768)
TEMPERATURE = _env_float("TEMPERATURE", 0.1)
TOP_P = _env_float("TOP_P", 0.8)
TOP_K = _env_int("TOP_K", 20)
MIN_P = _env_float("MIN_P", 0.0)
PRESENCE_PENALTY = _env_float("PRESENCE_PENALTY", 1.5)
REPETITION_PENALTY = _env_float("REPETITION_PENALTY", 1.0)
ENABLE_THINKING = _env_bool("ENABLE_THINKING", False)

# Stage-specific generation parameters.
# extractor: structured vision parsing, keep deterministic.
# resolver: answer-first generation, prioritize correctness and format stability.
# solution/ref: downstream text generation, allow a little more diversity.
EXTRACTOR_TEMPERATURE = _env_float("EXTRACTOR_TEMPERATURE", 0.0)
EXTRACTOR_TOP_P = _env_float("EXTRACTOR_TOP_P", 0.8)
RESOLVER_TEMPERATURE = _env_float("RESOLVER_TEMPERATURE", 0.0)
RESOLVER_TOP_P = _env_float("RESOLVER_TOP_P", 0.8)
SOLUTION_TEMPERATURE = _env_float("SOLUTION_TEMPERATURE", 0.1)
SOLUTION_TOP_P = _env_float("SOLUTION_TOP_P", 0.85)
REF_TEMPERATURE = _env_float("REF_TEMPERATURE", 0.3)
REF_TOP_P = _env_float("REF_TOP_P", 0.9)

# Image preprocessing limits before sending images to vLLM.
MAX_IMAGE_PIXELS = _env_int("MAX_IMAGE_PIXELS", 600000)
MAX_IMAGE_SIDE = _env_int("MAX_IMAGE_SIDE", 1280)
IMAGE_JPEG_QUALITY = _env_int("IMAGE_JPEG_QUALITY", 85)
IMAGE_JPEG_OPTIMIZE = _env_bool("IMAGE_JPEG_OPTIMIZE", False)

# Agent path: extractor -> optional tools -> answer resolver -> solution writer
# -> ref generator.
AGENT_EXTRACTOR_MAX_TOKENS = _env_int("AGENT_EXTRACTOR_MAX_TOKENS", 768)
AGENT_FINAL_MAX_TOKENS = _env_int("AGENT_FINAL_MAX_TOKENS", 768)
AGENT_REF_MAX_TOKENS = _env_int("AGENT_REF_MAX_TOKENS", 256)
AGENT_MAX_TOOL_REQUESTS = _env_int("AGENT_MAX_TOOL_REQUESTS", 8)

# Local-only diagnostics. Keep disabled in leaderboard submissions.
ENABLE_RAW_DEBUG = _env_bool("ENABLE_RAW_DEBUG", False)
