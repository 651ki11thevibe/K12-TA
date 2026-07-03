#!/usr/bin/env python3
"""Convert an MDK12 multimodal TSV split into one-image Vision-Only samples.

MDK12 stores the question/options as text and the associated JPEG as Base64.
This script renders both into a single PNG and writes labels to manifest.jsonl.
No answer or reference analysis is drawn into the generated image.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFont

from build_single_image_dataset import choose_font, fit_figure, safe_name, wrap_text


DEFAULT_INSTRUCTION = "请阅读图片中的题目并作答，只输出最终答案。"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an MDK12 TSV file to one PNG per question."
    )
    parser.add_argument("--input", type=Path, required=True, help="MDK12 TSV file")
    parser.add_argument("--output", type=Path, required=True, help="Output folder")
    parser.add_argument("--limit", type=int, help="Only render the first N records")
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N records")
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--font", type=Path, help="Chinese-capable TTF/TTC font")
    parser.add_argument("--font-size", type=int, default=40)
    parser.add_argument("--max-figure-height", type=int, default=760)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    return parser.parse_args()


def decode_base64_image(payload: str) -> Image.Image:
    value = (payload or "").strip()
    if not value:
        raise ValueError("The MDK12 image field is empty")
    if value.startswith("data:"):
        value = value.split(",", 1)[1]
    try:
        raw = base64.b64decode(value, validate=False)
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception as exc:
        raise ValueError("Unable to decode the Base64 image field") from exc
    return image


def split_question_options(text: str) -> tuple[str, list[str]]:
    """Split inline `A. ... B. ...` choices while preserving the stem."""
    normalized = str(text or "").replace("\r\n", "\n").strip().strip('"')
    matches = list(re.finditer(r"(?:^|\s)([A-H])\.\s+", normalized))
    start_index: Optional[int] = None
    for index, match in enumerate(matches):
        if match.group(1) != "A":
            continue
        following = [item.group(1) for item in matches[index : index + 2]]
        if following == ["A", "B"]:
            start_index = index
            break
    if start_index is None:
        return normalized, []

    choice_matches = matches[start_index:]
    stem_start = choice_matches[0].start(1)
    stem = normalized[:stem_start].strip()
    options: list[str] = []
    for index, match in enumerate(choice_matches):
        start = match.start(1)
        end = (
            choice_matches[index + 1].start(1)
            if index + 1 < len(choice_matches)
            else len(normalized)
        )
        options.append(normalized[start:end].strip())
    return stem, options


def block_height(lines: list[str], line_height: int, gap: int) -> int:
    return len(lines) * line_height + gap


def render_row(
    row: dict[str, Any],
    row_number: int,
    output_dir: Path,
    instruction: str,
    width: int,
    font_path: Path,
    font_size: int,
    max_figure_height: int,
) -> dict[str, Any]:
    sample_id = row.get("index") or f"row-{row_number:06d}"
    filename = safe_name(sample_id, f"row_{row_number:06d}") + ".png"
    stem, options = split_question_options(row.get("question", ""))
    figure = fit_figure(
        decode_base64_image(row.get("image", "")),
        width - 152,
        max_figure_height,
    )

    margin = 76
    content_width = width - margin * 2
    body_font = ImageFont.truetype(str(font_path), font_size)
    instruction_font = ImageFont.truetype(str(font_path), max(26, font_size - 8))
    scratch = Image.new("RGB", (width, 100), "white")
    measure = ImageDraw.Draw(scratch)
    body_line_height = int(font_size * 1.55)
    instruction_line_height = int((font_size - 8) * 1.55)

    instruction_lines = wrap_text(
        measure, instruction, instruction_font, content_width
    )
    stem_lines = wrap_text(measure, stem, body_font, content_width)
    option_lines = [
        wrap_text(measure, option, body_font, content_width - 28)
        for option in options
    ]

    height = margin
    height += block_height(instruction_lines, instruction_line_height, 34)
    height += 3 + 42
    height += block_height(stem_lines, body_line_height, 30)
    height += figure.height + 36
    height += sum(block_height(lines, body_line_height, 16) for lines in option_lines)
    height += margin
    height = max(height, 560)

    canvas = Image.new("RGB", (width, height), "#fffefb")
    draw = ImageDraw.Draw(canvas)
    y = margin

    for line in instruction_lines:
        draw.text((margin, y), line, font=instruction_font, fill="#444444")
        y += instruction_line_height
    y += 18
    draw.line((margin, y, width - margin, y), fill="#b8b8b8", width=3)
    y += 42

    for line in stem_lines:
        draw.text((margin, y), line, font=body_font, fill="#111111")
        y += body_line_height
    y += 30

    figure_x = (width - figure.width) // 2
    canvas.paste(figure, (figure_x, y))
    y += figure.height + 36

    for lines in option_lines:
        for line_index, line in enumerate(lines):
            x = margin if line_index == 0 else margin + 28
            draw.text((x, y), line, font=body_font, fill="#111111")
            y += body_line_height
        y += 16

    draw.rectangle(
        (24, 24, width - 24, height - 24),
        outline="#d0d0d0",
        width=3,
    )
    canvas.save(output_dir / filename, format="PNG", optimize=True)

    return {
        "id": sample_id,
        "image": filename,
        "answer": row.get("answer"),
        "reference_solution": row.get("analysis"),
        "metadata": {
            "category": row.get("category"),
            "knowledge": row.get("knowledge"),
            "year": row.get("year"),
            "grade_level": row.get("grade_level"),
            "difficulty_level": row.get("difficulty_level"),
            "source_file": row.get("_source_file"),
        },
    }


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    font_path = choose_font(args.font)
    rendered: list[dict[str, Any]] = []

    with args.input.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"index", "question", "answer", "image"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required TSV columns: {sorted(missing)}")

        for source_index, row in enumerate(reader):
            if source_index < args.offset:
                continue
            if args.limit is not None and len(rendered) >= args.limit:
                break
            row["_source_file"] = args.input.name
            rendered.append(
                render_row(
                    row=row,
                    row_number=source_index + 1,
                    output_dir=args.output,
                    instruction=args.instruction,
                    width=args.width,
                    font_path=font_path,
                    font_size=args.font_size,
                    max_figure_height=args.max_figure_height,
                )
            )

    manifest_path = args.output / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for item in rendered:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Rendered {len(rendered)} MDK12 samples to {args.output}")
    print(f"Labels: {manifest_path}")


if __name__ == "__main__":
    main()
