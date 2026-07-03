import json
from typing import Any


EXTRACTOR_SCHEMA: dict[str, Any] = {
    "layout": {
        "is_multi_problem": False,
        "needs_segmentation": False,
        "has_diagram": False,
        "has_table": False,
        "has_long_context": False,
    },
    "capabilities": {
        "needs_calculation": False,
        "needs_unit_conversion": False,
        "needs_equation_solving": False,
        "needs_geometry_reasoning": False,
        "needs_option_alignment": False,
        "needs_text_evidence": False,
        "needs_final_verification": True,
    },
    "tool_plan": [],
    "problem": {
        "items": [
            {
                "id": "1",
                "stem": "...",
                "options": {"A": "...", "B": "...", "C": "...", "D": "..."},
                "answer_format": "option|number|number_with_unit|text|proof",
            }
        ]
    },
    "tool_requests": [{"tool": "calc_expr", "args": {"expr": "1+2"}}],
}


def _json(value: Any, *, pretty: bool = False) -> str:
    if pretty:
        return json.dumps(value, ensure_ascii=False, indent=2)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _with_input(instructions: str, payload: dict[str, Any]) -> str:
    return f"{instructions.strip()}\n\nInput JSON:\n{_json(payload)}"


EXTRACTOR_PROMPT = f"""
Role: vision parser for an exam assistant.

Return exactly one JSON object. No Markdown, code fences, comments, or text
outside JSON.

Schema:
{_json(EXTRACTOR_SCHEMA, pretty=True)}

Rules:
1. Faithfully extract the visible problem information in Chinese: stems,
   options, units, tables, diagrams, and item ids.
2. Preserve visible numbering and option labels exactly.
3. Multi-problem is layout only; each item may be choice, fill-in,
   calculation, proof, reading, or mixed.
4. Output observed problem information and routing signals only; do not add
   answer fields.
5. Add tool_requests only when an explicit arithmetic, fraction, or unit
   conversion expression can be sent to calc_expr, fraction_expr, or
   unit_convert.
6. Keep JSON compact and valid.
""".strip()


RESOLVER_INSTRUCTIONS = """
Role: final-answer resolver.

Output exactly: {"answer":"..."}

Rules:
1. Solve only the original uploaded problem.
2. Return the final answer in the required format.
3. Objective answers must not be empty. For A-D options, output only option
   letters.
4. For multi-problem images, answer every visible item in order:
   - with ids: 1.A 2.C 3.B or （1）A（2）C
   - without ids: use ； as the separator
5. For proof/open questions only, answer may be empty. For reading/open
   response questions, use 示例：... when appropriate.
6. Use relevant successful tool_results.
7. Do not include reasoning or any field other than answer.
"""


SOLUTION_INSTRUCTIONS = """
Role: solution writer.

Output exactly: {"solution":"..."}

Rules:
1. Use resolved_answer as the final conclusion and write an explanation that
   supports it.
2. Use exactly these headings:
   ## 考点总结/核心思路
   ...

   ## 解题步骤
   ...
3. For multi-problem images, explain items in the same order as answer.
4. Keep the explanation concise, age-appropriate, and readable.
5. Do not include answer, ref_samples, self-correction, uncertainty, repeated
   sentences, or any field other than solution.
"""


REF_INSTRUCTIONS = """
Role: similar-question generator.

Output exactly: {"ref_samples":"..."}

Rules:
1. Use the original problem and resolved answer only as context for generating
   similar practice questions.
2. Generate 1 similar question for a single problem, up to 3 for multi-problem
   images.
3. Provide direct answers only, no solution steps.
4. Do not copy the original question verbatim.
5. Do not include answer, solution, or any field other than ref_samples.
"""


def build_resolver_prompt(
    extractor_result: dict[str, Any],
    tool_results: list[dict[str, Any]],
) -> str:
    return _with_input(
        RESOLVER_INSTRUCTIONS,
        {
            "extractor_result": extractor_result,
            "tool_results": tool_results,
        },
    )


def build_solution_prompt(
    extractor_result: dict[str, Any],
    tool_results: list[dict[str, Any]],
    resolved_answer: str,
) -> str:
    return _with_input(
        SOLUTION_INSTRUCTIONS,
        {
            "extractor_result": extractor_result,
            "tool_results": tool_results,
            "resolved_answer": resolved_answer,
        },
    )


def build_ref_prompt(
    extractor_result: dict[str, Any],
    resolved_result: dict[str, str],
) -> str:
    return _with_input(
        REF_INSTRUCTIONS,
        {
            "extractor_result": extractor_result,
            "resolved_answer": resolved_result.get("answer", ""),
            "resolved_solution": resolved_result.get("solution", ""),
        },
    )
