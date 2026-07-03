import json


def pack_text(case_id: str, text: str) -> str:
    return json.dumps(
        {"case_id": case_id, "text": text}, ensure_ascii=False
    ) + "\n"


def pack_meta(first_token_ms: float, total_ms: float) -> str:
    return json.dumps(
        {
            "_meta": {
                "first_token_ms": round(first_token_ms, 3),
                "total_ms": round(total_ms, 3),
            }
        },
        ensure_ascii=False,
    ) + "\n"
