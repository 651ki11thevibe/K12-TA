import ast
import math
import operator
import re
from fractions import Fraction
from typing import Any, Optional


ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

ALLOWED_FUNCTIONS = {"abs", "ceil", "floor", "round"}

UNIT_TO_BASE = {
    "mm": ("length", Fraction(1, 1000)),
    "cm": ("length", Fraction(1, 100)),
    "dm": ("length", Fraction(1, 10)),
    "m": ("length", Fraction(1, 1)),
    "km": ("length", Fraction(1000, 1)),
    "mm2": ("area", Fraction(1, 1000) ** 2),
    "cm2": ("area", Fraction(1, 100) ** 2),
    "dm2": ("area", Fraction(1, 10) ** 2),
    "m2": ("area", Fraction(1, 1)),
    "mm^2": ("area", Fraction(1, 1000) ** 2),
    "cm^2": ("area", Fraction(1, 100) ** 2),
    "dm^2": ("area", Fraction(1, 10) ** 2),
    "m^2": ("area", Fraction(1, 1)),
    "mm3": ("volume", Fraction(1, 1000) ** 3),
    "cm3": ("volume", Fraction(1, 100) ** 3),
    "dm3": ("volume", Fraction(1, 10) ** 3),
    "m3": ("volume", Fraction(1, 1)),
    "mm^3": ("volume", Fraction(1, 1000) ** 3),
    "cm^3": ("volume", Fraction(1, 100) ** 3),
    "dm^3": ("volume", Fraction(1, 10) ** 3),
    "m^3": ("volume", Fraction(1, 1)),
    "g": ("mass", Fraction(1, 1000)),
    "kg": ("mass", Fraction(1, 1)),
    "t": ("mass", Fraction(1000, 1)),
}


def _eval_fraction_node(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_fraction_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_OPERATORS:
        value = _eval_fraction_node(node.operand)
        return ALLOWED_OPERATORS[type(node.op)](value)
    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPERATORS:
        left = _eval_fraction_node(node.left)
        right = _eval_fraction_node(node.right)
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right.numerator) > 8:
                raise ValueError("unsupported exponent")
            return left ** right.numerator
        return ALLOWED_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name not in ALLOWED_FUNCTIONS:
            raise ValueError(f"unsupported function: {name}")
        if node.keywords:
            raise ValueError("keyword arguments are not supported")
        values = [_eval_fraction_node(argument) for argument in node.args]
        if name == "abs" and len(values) == 1:
            return abs(values[0])
        if name == "ceil" and len(values) == 1:
            return Fraction(math.ceil(values[0]))
        if name == "floor" and len(values) == 1:
            return Fraction(math.floor(values[0]))
        if name == "round" and len(values) in {1, 2}:
            if len(values) == 1:
                return Fraction(round(values[0]))
            digits = values[1]
            if digits.denominator != 1:
                raise ValueError("round digits must be an integer")
            return Fraction(str(round(float(values[0]), digits.numerator)))
        raise ValueError(f"invalid arguments for function: {name}")
    raise ValueError(f"unsupported expression node: {type(node).__name__}")


def safe_fraction_eval(expression: str) -> Fraction:
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("empty expression")
    expression = expression.replace("×", "*").replace("÷", "/").replace("^", "**")
    expression = re.sub(
        r"(?<![\w.])(\d+(?:\.\d+)?)%",
        r"(\1/100)",
        expression,
    )
    tree = ast.parse(expression, mode="eval")
    return _eval_fraction_node(tree)


def format_fraction(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    decimal = value.numerator / value.denominator
    if abs(decimal) >= 1e6 or (decimal != 0 and abs(decimal) < 1e-4):
        return f"{decimal:.8g}"
    text = f"{decimal:.10f}".rstrip("0").rstrip(".")
    return text or "0"


def _normalize_option_text(value: Any) -> str:
    text = str(value or "").strip()
    text = re.sub(r"^\s*[A-D]\s*[.、:：]\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", "", text)
    return text


def _extract_numeric_value(value: Any) -> Optional[Fraction]:
    text = str(value or "").strip()
    text = text.replace("，", ",")
    match = re.search(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?%?", text)
    if not match:
        return None
    token = match.group(0).replace(",", "")
    try:
        return safe_fraction_eval(token)
    except Exception:
        return None


def _is_same_value(left: Any, right: Any) -> bool:
    left_text = _normalize_option_text(left)
    right_text = _normalize_option_text(right)
    if left_text and right_text and left_text == right_text:
        return True
    left_number = _extract_numeric_value(left)
    right_number = _extract_numeric_value(right)
    return left_number is not None and right_number is not None and left_number == right_number


def calc_expr(expression: str) -> dict[str, Any]:
    value = safe_fraction_eval(expression)
    return {
        "expression": expression,
        "result": format_fraction(value),
        "fraction": f"{value.numerator}/{value.denominator}",
    }


def match_option(result: Any, options: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(options, dict) or not options:
        raise ValueError("options must be a non-empty object")

    matches: list[str] = []
    for label, value in options.items():
        option = str(label).strip().upper()
        if not re.fullmatch(r"[A-D]", option):
            continue
        if _is_same_value(result, value):
            matches.append(option)

    return {
        "result": str(result),
        "matched_option": matches[0] if len(matches) == 1 else "",
        "matched_options": matches,
    }


def calc_and_match(expression: str, options: dict[str, Any]) -> dict[str, Any]:
    calculated = calc_expr(expression)
    matched = match_option(calculated["result"], options)
    return {
        "expression": expression,
        "result": calculated["result"],
        "fraction": calculated["fraction"],
        "matched_option": matched["matched_option"],
        "matched_options": matched["matched_options"],
    }


def fraction_expr(expression: str) -> dict[str, Any]:
    value = safe_fraction_eval(expression)
    return {
        "expression": expression,
        "result": f"{value.numerator}/{value.denominator}",
        "decimal": format_fraction(value),
    }


def unit_convert(value: Any, from_unit: str, to_unit: str) -> dict[str, Any]:
    source = str(from_unit).strip().lower().replace("²", "2").replace("³", "3")
    target = str(to_unit).strip().lower().replace("²", "2").replace("³", "3")
    if source not in UNIT_TO_BASE or target not in UNIT_TO_BASE:
        raise ValueError(f"unsupported unit conversion: {from_unit} -> {to_unit}")
    source_kind, source_factor = UNIT_TO_BASE[source]
    target_kind, target_factor = UNIT_TO_BASE[target]
    if source_kind != target_kind:
        raise ValueError(f"incompatible units: {from_unit} -> {to_unit}")
    numeric = safe_fraction_eval(str(value))
    converted = numeric * source_factor / target_factor
    return {
        "value": str(value),
        "from_unit": from_unit,
        "to_unit": to_unit,
        "result": format_fraction(converted),
        "fraction": f"{converted.numerator}/{converted.denominator}",
    }


def execute_tool_request(request: dict[str, Any]) -> dict[str, Any]:
    tool = str(request.get("tool") or request.get("name") or "").strip()
    args = request.get("args")
    if not isinstance(args, dict):
        args = request.get("arguments")
    if not isinstance(args, dict):
        args = {}
    request_id = request.get("id")
    try:
        if tool == "calc_expr":
            result = calc_expr(str(args.get("expr", "")))
        elif tool == "fraction_expr":
            result = fraction_expr(str(args.get("expr", "")))
        elif tool == "match_option":
            result = match_option(args.get("result", ""), args.get("options") or {})
        elif tool == "calc_and_match":
            result = calc_and_match(
                str(args.get("expr", "")),
                args.get("options") or {},
            )
        elif tool == "unit_convert":
            result = unit_convert(
                args.get("value", ""),
                str(args.get("from_unit", "")),
                str(args.get("to_unit", "")),
            )
        else:
            raise ValueError(f"unsupported tool: {tool}")
        return {"id": request_id, "tool": tool, "ok": True, "result": result}
    except Exception as exc:
        return {"id": request_id, "tool": tool, "ok": False, "error": str(exc)}


def execute_tool_requests(
    requests: list[dict[str, Any]],
    max_requests: int,
) -> list[dict[str, Any]]:
    results = []
    for request in requests[: max(0, max_requests)]:
        results.append(execute_tool_request(request))
    return results
