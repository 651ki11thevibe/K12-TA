import re


def normalize_answer(answer: str) -> str:
    if answer is None:
        return ""

    normalized = str(answer).strip()
    normalized = re.sub(
        r"^\s*(?:(?:答案是|答案|故选|选)\s*[:：]?\s*)+",
        "",
        normalized,
    )
    normalized = re.sub(r"(?i)([ABCD])\s*项", r"\1", normalized)
    normalized = normalized.strip()

    single_option = re.fullmatch(r"(?i)[（(]?\s*([ABCD])\s*[）)]?[。.]?", normalized)
    if single_option:
        return single_option.group(1).upper()

    if re.fullmatch(r"(?:正确|对)[。.]?", normalized):
        return "√"
    if re.fullmatch(r"(?:错误|错)[。.]?", normalized):
        return "×"
    return normalized
