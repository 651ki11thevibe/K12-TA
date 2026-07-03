import ast
import operator
import re
from fractions import Fraction
from typing import Any


ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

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


def calc_expr(expression: str) -> dict[str, Any]:
    value = safe_fraction_eval(expression)
    return {
        "expression": expression,
        "result": format_fraction(value),
        "fraction": f"{value.numerator}/{value.denominator}",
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
    tool = str(request.get("tool", "")).strip()
    args = request.get("args") if isinstance(request.get("args"), dict) else {}
    try:
        if tool == "calc_expr":
            result = calc_expr(str(args.get("expr", "")))
        elif tool == "fraction_expr":
            result = fraction_expr(str(args.get("expr", "")))
        elif tool == "unit_convert":
            result = unit_convert(
                args.get("value", ""),
                str(args.get("from_unit", "")),
                str(args.get("to_unit", "")),
            )
        else:
            raise ValueError(f"unsupported tool: {tool}")
        return {"tool": tool, "ok": True, "result": result}
    except Exception as exc:
        return {"tool": tool, "ok": False, "error": str(exc)}


def execute_tool_requests(
    requests: list[dict[str, Any]],
    max_requests: int,
) -> list[dict[str, Any]]:
    results = []
    for request in requests[: max(0, max_requests)]:
        results.append(execute_tool_request(request))
    return results
