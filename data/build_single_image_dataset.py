#!/usr/bin/env python3
"""Render structured exam questions into one PNG per sample.

Input is JSONL. A minimal record looks like:

    {
      "id": "math-001",
      "question": "如图，选择正确答案。",
      "options": ["A. 1", "B. 2", "C. 3", "D. 4"],
      "images": ["figures/math-001.png"],
      "answer": "B",
      "metadata": {"subject": "math", "grade": 7}
    }

Only the instruction, question, source images, and options are rendered. Answers
and metadata are written to manifest.jsonl and are never drawn into the PNG.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

from PIL import Image, ImageDraw, ImageFont, ImageOps


DEFAULT_INSTRUCTION = "请阅读图片中的题目并作答，只输出最终答案。"
FONT_CANDIDATES = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/opentype/noto/NotoSerifCJKsc-Regular.otf",
    "/usr/share/fonts/opentype/source-han-sans/SourceHanSansSC-Regular.otf",
    "/usr/share/fonts/opentype/source-han-serif/SourceHanSerifSC-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/arphic/ukai.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)

FONT_SEARCH_ROOTS = (
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".local/share/fonts",
    Path.home() / ".fonts",
)

CHINESE_FONT_NAME_HINTS = (
    "notosanscjk",
    "notoserifcjk",
    "sourcehansans",
    "sourcehanserif",
    "wenquanyi",
    "wqy",
    "droidsansfallback",
    "unifont",
    "simhei",
    "simsun",
    "msyh",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a vision-only, one-image-per-question dataset."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Output folder")
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--font", type=Path, help="Chinese-capable TTF/TTC font")
    parser.add_argument("--font-size", type=int, default=40)
    parser.add_argument("--max-figure-height", type=int, default=720)
    return parser.parse_args()


def choose_font(explicit: Optional[Path]) -> Path:
    if explicit:
        if not explicit.exists():
            raise FileNotFoundError(f"Font not found: {explicit}")
        return explicit
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            return path

    # Linux distributions place the same CJK font packages in different
    # subdirectories, so use a conservative name-based fallback search.
    for root in FONT_SEARCH_ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in {".ttf", ".ttc", ".otf"}:
                continue
            normalized_name = path.name.lower().replace("-", "").replace("_", "")
            if any(hint in normalized_name for hint in CHINESE_FONT_NAME_HINTS):
                return path

    raise FileNotFoundError(
        "No Chinese font found. Install one on Debian/Ubuntu with "
        "`apt-get update && apt-get install -y fonts-noto-cjk`, then rerun; "
        "or pass an existing font explicitly with "
        "`--font /path/to/NotoSansCJK-Regular.ttc`."
    )


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object")
            yield record


def safe_name(value: Any, fallback: str) -> str:
    name = re.sub(r"[^0-9A-Za-z._-]+", "_", str(value)).strip("._")
    return name or fallback


def normalize_options(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        return [f"{key}. {value}" for key, value in raw.items()]
    if isinstance(raw, list):
        options: list[str] = []
        for index, value in enumerate(raw):
            text = str(value)
            if re.match(r"^\s*[A-Z][.、:]\s*", text):
                options.append(text)
            else:
                options.append(f"{chr(65 + index)}. {text}")
        return options
    raise ValueError("options/choices must be a list or object")


def normalize_image_paths(raw: Any, base_dir: Path) -> list[Path]:
    if raw is None or raw == "":
        return []
    values = raw if isinstance(raw, list) else [raw]
    paths: list[Path] = []
    for value in values:
        path = Path(str(value))
        if not path.is_absolute():
            path = base_dir / path
        if not path.exists():
            raise FileNotFoundError(f"Source image not found: {path}")
        paths.append(path)
    return paths


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    """Wrap Chinese or Latin text without dropping explicit newlines."""
    lines: list[str] = []
    for paragraph in str(text).splitlines() or [""]:
        if not paragraph:
            lines.append("")
            continue
        visible_chars = [char for char in paragraph if not char.isspace()]
        mostly_latin = bool(visible_chars) and (
            sum(char.isascii() for char in visible_chars) / len(visible_chars) >= 0.8
        )
        if mostly_latin:
            current = ""
            for token in re.findall(r"\S+\s*", paragraph):
                candidate = current + token
                if current and draw.textlength(candidate, font=font) > max_width:
                    lines.append(current.rstrip())
                    current = token.lstrip()
                else:
                    current = candidate
            if current:
                lines.append(current.rstrip())
            continue
        current = ""
        for char in paragraph:
            candidate = current + char
            if current and draw.textlength(candidate, font=font) > max_width:
                lines.append(current.rstrip())
                current = char.lstrip()
            else:
                current = candidate
        if current:
            lines.append(current.rstrip())
    return lines


def fit_figure(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    contained = ImageOps.contain(
        image,
        (max_width, max_height),
        method=Image.Resampling.LANCZOS,
    )
    return contained


def text_height(lines: list[str], line_height: int, paragraph_gap: int) -> int:
    return len(lines) * line_height + paragraph_gap


def render_record(
    record: dict[str, Any],
    index: int,
    input_dir: Path,
    output_dir: Path,
    width: int,
    font_path: Path,
    font_size: int,
    max_figure_height: int,
) -> dict[str, Any]:
    sample_id = record.get("id", record.get("problem_id", index))
    filename = safe_name(sample_id, f"sample_{index:06d}") + ".png"

    question = record.get("question", record.get("question_info", record.get("prompt", "")))
    instruction = record.get("instruction", DEFAULT_INSTRUCTION)
    options = normalize_options(record.get("options", record.get("choices")))
    image_paths = normalize_image_paths(
        record.get("images", record.get("image")), input_dir
    )

    margin = 76
    content_width = width - margin * 2
    body_font = ImageFont.truetype(str(font_path), font_size)
    instruction_font = ImageFont.truetype(str(font_path), max(26, font_size - 8))
    scratch = Image.new("RGB", (width, 100), "white")
    measure = ImageDraw.Draw(scratch)
    line_height = int(font_size * 1.55)
    instruction_line_height = int((font_size - 8) * 1.55)

    instruction_lines = wrap_text(measure, instruction, instruction_font, content_width)
    question_lines = wrap_text(measure, question, body_font, content_width)
    option_lines = [
        wrap_text(measure, option, body_font, content_width - 28)
        for option in options
    ]
    figures = [
        fit_figure(Image.open(path), content_width, max_figure_height)
        for path in image_paths
    ]

    height = margin
    height += text_height(instruction_lines, instruction_line_height, 34)
    height += 3 + 42
    height += text_height(question_lines, line_height, 28)
    height += sum(figure.height + 30 for figure in figures)
    height += sum(text_height(lines, line_height, 18) for lines in option_lines)
    height += margin
    height = max(height, 480)

    canvas = Image.new("RGB", (width, height), "#fffefb")
    draw = ImageDraw.Draw(canvas)
    y = margin

    for line in instruction_lines:
        draw.text((margin, y), line, font=instruction_font, fill="#444444")
        y += instruction_line_height
    y += 18
    draw.line((margin, y, width - margin, y), fill="#b8b8b8", width=3)
    y += 42

    for line in question_lines:
        draw.text((margin, y), line, font=body_font, fill="#111111")
        y += line_height
    y += 28

    for figure in figures:
        x = (width - figure.width) // 2
        canvas.paste(figure, (x, y))
        y += figure.height + 30

    for lines in option_lines:
        for line_index, line in enumerate(lines):
            x = margin if line_index == 0 else margin + 28
            draw.text((x, y), line, font=body_font, fill="#111111")
            y += line_height
        y += 18

    draw.rectangle(
        (24, 24, width - 24, height - 24),
        outline="#d0d0d0",
        width=3,
    )
    output_path = output_dir / filename
    canvas.save(output_path, format="PNG", optimize=True)

    return {
        "id": sample_id,
        "image": filename,
        "answer": record.get("answer"),
        "metadata": record.get("metadata", {}),
    }


def main() -> None:
    args = parse_args()
    font_path = choose_font(args.font)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.jsonl"

    rendered: list[dict[str, Any]] = []
    for index, record in enumerate(read_jsonl(args.input), start=1):
        rendered.append(
            render_record(
                record=record,
                index=index,
                input_dir=args.input.parent,
                output_dir=args.output,
                width=args.width,
                font_path=font_path,
                font_size=args.font_size,
                max_figure_height=args.max_figure_height,
            )
        )

    with manifest_path.open("w", encoding="utf-8") as handle:
        for item in rendered:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Rendered {len(rendered)} samples to {args.output}")
    print(f"Labels: {manifest_path}")


if __name__ == "__main__":
    main()
