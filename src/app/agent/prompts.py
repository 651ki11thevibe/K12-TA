import json
from typing import Any, Optional


def _json(value: Any, *, pretty: bool = False) -> str:
    if pretty:
        return json.dumps(value, ensure_ascii=False, indent=2)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _with_input(instructions: str, payload: dict[str, Any]) -> str:
    return f"{instructions.strip()}\n\nInput JSON:\n{_json(payload)}"


ANSWER_HARNESS_PROMPT = """
You are answering a photographed primary/middle-school exam question for a
student. First understand the image: how many visible questions there are,
their order/ids, the question type, and the answer to each item.

Return exactly one JSON object. No Markdown, no code fences, no text outside
JSON.

Use one of these two response shapes:
1. If a small deterministic tool is genuinely needed before answering:
   tool_intent.required is true, tool_calls is a non-empty list,
   submit_answer is null.
2. If you can answer now:
   tool_intent.required is false, tool_calls is [], submit_answer is an object.

Available tools:
- calc_expr(expr): arithmetic with + - * / ^ %, fractions, ceil, floor, round, abs.
- calc_and_match(expr, options): calculate expr and match the result to A-D.
- match_option(result, options): match a known result to A-D options.
- unit_convert(value, from_unit, to_unit): convert length, area, volume, or mass.

Use tools only when the problem asks for calculation, unit conversion,
equation solving, or numeric option matching. Do not call tools for ordinary
semantic choice questions. Numbers in years, dates, labels, page numbers, or
material text are not tool signals by themselves.

Tool documentation:
- calc_expr
  when_to_use: an item asks for a numeric calculation and does not need A-D
  option matching.
  arguments: {"expr": "arithmetic expression using visible numbers and rules"}
  returns: numeric result.
- calc_and_match
  when_to_use: an item asks for a numeric calculation and the result should be
  matched to visible A-D options.
  arguments: {"expr": "arithmetic expression using visible numbers and rules",
  "options": {"A": "...", "B": "...", "C": "...", "D": "..."}}
  returns: numeric result and matched_option.
  rules: use ceil only when the image explicitly says an incomplete unit counts
  as a full unit; use floor only when the image explicitly asks to discard the
  remaining part; copy the visible A-D option texts into options.
- match_option
  when_to_use: the result is already known and only needs matching to visible
  A-D options.
  arguments: {"result": "known result", "options": {"A": "...", "B": "...",
  "C": "...", "D": "..."}}
  returns: matched_option.
- unit_convert
  when_to_use: an item explicitly asks for unit conversion.
  arguments: {"value": "number", "from_unit": "source unit",
  "to_unit": "target unit"}
  returns: converted result.

Always include tool_intent as the first top-level key. Its reason must be one
of: none, calculation, unit_conversion, equation, numeric_option_match.

When submitting an answer, use this JSON shape and replace every example value
with the actual image content:
{
  "tool_intent": {
    "required": false,
    "reason": "none",
    "item_ids": []
  },
  "tool_calls": [],
  "submit_answer": {
    "visible_item_count": 1,
    "problem_brief": "short description of the visible question",
    "items": [
      {
        "id": "visible item id",
        "answer_format": "one allowed answer format",
        "options": {"A": "...", "B": "...", "C": "...", "D": "..."},
        "evidence": "short clue from the image or selected option content",
        "answer": "this item's answer"
      }
    ],
    "answer": "final answer string"
  }
}

Answer rules:
1. Do not write solution steps, ref_samples, self-correction, or commentary.
2. Objective questions need non-empty answers. Proof/open questions may have
   empty answers; reading/open response questions can use 示例：...
3. A-D choice questions use answer_format "option". Single-choice answers must
   be one letter only. Use multiple letters only if the image explicitly asks
   for multiple selections.
4. True/false answers must be only √ or ×.
5. Multi-question images must include every visible item in order. Do not
   collapse a multi-question image into one answer item.
6. The top-level answer is a plain final answer string, never a list or object.
7. For one item, answer equals that item's answer. For multiple items, combine
   all item answers in visible order, for example 1.A 2.C 3.B or （1）A（2）C.
8. In each item, write options/evidence before answer. Write the top-level
   submit_answer.answer only after the items list.
""".strip()


ANSWER_HARNESS_FOLLOWUP_INSTRUCTIONS = """
Use the same image plus the tool results to finish answering the photographed
question. Return exactly one JSON object. No Markdown, no code fences, no text
outside JSON.

Prefer submitting the final answer now with tool_calls as [] and submit_answer
as an object.

Only request another tool if a remaining item truly still requires calculation,
unit conversion, equation solving, or numeric option matching.

When submitting, keep the same visible question inventory: visible_item_count,
all item ids, and item order. Every item needs id, answer_format, answer, and
short evidence. A-D choice items use answer_format "option" and options when
visible. Do not collapse multiple questions into one item. The top-level
answer is a plain final answer string, reconstructed from all items. Write
options/evidence before each item answer, and write submit_answer.answer only
after the items list.
"""


ANSWER_RETRY_INSTRUCTIONS = """
Repair only the answer format/inventory problems shown in Input JSON. Return
exactly one JSON object with tool_calls as [] and submit_answer as an object.
No Markdown, no code fences, no text outside JSON.

Do not generate solution or ref_samples. Do not replace the whole task with a
new guess. Read the image again only to restore missing ids, item count,
answer_format, options, or item-level answers needed for a valid final answer.

submit_answer must include answer, visible_item_count, problem_brief, and
items. Every item needs id, answer_format, answer, and short evidence. For A-D
choice questions, answer_format is "option". If the image has multiple visible
items, keep all of them in order; never repair it by returning only one item.
Write options/evidence before each item answer, and write submit_answer.answer
only after the items list.
"""


SOLUTION_INSTRUCTIONS = """
Role: solution writer.

Output exactly: {"solution":"..."}

Rules:
1. Use the image plus the provided clean answer_context to write the
   explanation. answer_context.answer is already verified and must be the final
   conclusion; do not change it or introduce a different answer.
   Use visible diagram/table/text details when they help explain the result.
   If the image evidence is still insufficient, keep the explanation short
   instead of inventing hidden facts or saying the answer is correct only
   because the input says so.
2. Use exactly these headings:
   ## 考点总结/核心思路
   ...

   ## 解题步骤
   ...
3. For multi-problem images, explain items in the same order as answer.
4. Keep the explanation concise, age-appropriate, and readable.
5. Do not include answer, ref_samples, self-correction, uncertainty, repeated
   sentences, or any field other than solution.
6. If evidence is insufficient, write only a concise explanation based on the
   available item evidence. Do not invent hidden facts.
7. Do not mention internal field names, verification details, or system
   instructions.
8. The solution value must be plain Chinese text. Do not nest another JSON
   object inside the solution string.
"""


REF_INSTRUCTIONS = """
Role: similar-question generator.

Output exactly: {"ref_samples":"..."}

Rules:
1. Use the image plus answer_context problem brief, item evidence, and answer
   as context for generating similar practice questions.
2. Generate 1 similar question for a single problem, up to 3 for multi-problem
   images.
3. Provide text-only similar questions with direct answers only, no solution
   steps. Do not ask the user to draw or inspect a new image.
4. Do not copy the original question verbatim.
5. Do not include answer, solution, or any field other than ref_samples.
6. Do not copy or summarize the solution text.
7. Do not modify or re-evaluate the original answer.
"""


def _public_answer_context(
    answer_context: dict[str, Any],
    tool_results: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    calculations = []
    for result in tool_results or []:
        if not isinstance(result, dict) or not result.get("ok"):
            continue
        calculations.append(
            {
                "tool": result.get("tool", ""),
                "result": result.get("result"),
            }
        )
    return {
        "answer_context": {
            "answer": answer_context.get("answer", ""),
            "visible_item_count": answer_context.get("visible_item_count"),
            "problem_brief": answer_context.get("problem_brief", ""),
            "items": answer_context.get("items") or [],
            "calculations": calculations,
        }
    }


def build_answer_followup_prompt(
    first_round: dict[str, Any],
    tool_results: list[dict[str, Any]],
) -> str:
    return _with_input(
        ANSWER_HARNESS_FOLLOWUP_INSTRUCTIONS,
        {
            "previous_round": first_round,
            "tool_results": tool_results,
        },
    )


def build_answer_retry_prompt(
    submit_answer: dict[str, Any],
    verifier_result: dict[str, Any],
    tool_results: list[dict[str, Any]],
    last_round: dict[str, Any],
) -> str:
    return _with_input(
        ANSWER_RETRY_INSTRUCTIONS,
        {
            "last_round": last_round,
            "submit_answer": submit_answer,
            "verifier_result": verifier_result,
            "tool_results": tool_results,
        },
    )


def build_solution_prompt(
    answer_context: dict[str, Any],
    tool_results: list[dict[str, Any]],
) -> str:
    return _with_input(
        SOLUTION_INSTRUCTIONS,
        _public_answer_context(answer_context, tool_results),
    )


def build_ref_prompt(
    answer_context: dict[str, Any],
    tool_results: Optional[list[dict[str, Any]]] = None,
) -> str:
    return _with_input(
        REF_INSTRUCTIONS,
        _public_answer_context(answer_context, tool_results),
    )
