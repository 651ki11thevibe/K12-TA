#!/usr/bin/env python3
"""Build Vision-Only images from the E-EVAL CSV release.

The builder supports two output modes:

1. single: one multiple-choice question per image;
2. multi: 3-5 questions from the same subject CSV in one image.

Question-specific content is entirely embedded in the PNG. Answers are only
written to manifest.jsonl and never rendered. E-EVAL test CSVs do not contain
answer labels, so records sourced from test CSVs have expected=null. By default
dev and val CSVs are merged into one labeled evaluation pool. The multi-question
mode intentionally avoids cross-subject mixing because it is less product-like
for the exam-assistant leaderboard workflow. All rendered PNGs are written
directly under the output directory with short subject-based names; manifest
records preserve mode, subject, and source split metadata.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from build_single_image_dataset import choose_font, safe_name, wrap_text


LEVEL_NAMES = {
    "Primary_School": "小学",
    "Middle_School": "初中",
    "High_School": "高中",
}

SUBJECT_NAMES = {
    "Biology": "生物",
    "Chemistry": "化学",
    "Chinese": "语文",
    "English": "英语",
    "Ethics": "道德与法治",
    "Geography": "地理",
    "History": "历史",
    "Mathematics": "数学",
    "Physics": "物理",
    "Politics": "政治",
    "Science": "科学",
}

SUBJECT_SLUGS = {
    "Biology": "bio",
    "Chemistry": "chem",
    "Chinese": "chinese",
    "English": "english",
    "Ethics": "ethics",
    "Geography": "geo",
    "History": "history",
    "Mathematics": "math",
    "Physics": "physics",
    "Politics": "politics",
    "Science": "science",
}

SPLIT_PRIORITY = {"dev": 0, "val": 1, "test": 2}
DEFAULT_INPUT_SPLITS = ("dev", "val")
OUTPUT_POOL = "test"
VALID_ANSWERS = {"A", "B", "C", "D"}


@dataclass(frozen=True)
class QuestionRecord:
    split: str
    source_file: str
    source_id: str
    subject_key: str
    level_key: str
    subject_name: str
    display_subject: str
    question: str
    options: tuple[str, str, str, str]
    answer: Optional[str]
    explanation: Optional[str]

    @property
    def uid(self) -> str:
        return f"{self.split}/{self.subject_key}/{self.source_id}"

    @property
    def content_length(self) -> int:
        return len(self.question) + sum(len(option) for option in self.options)

    @property
    def dedup_key(self) -> str:
        pieces = [self.question, *self.options]
        return "\u241f".join(normalize_for_key(piece) for piece in pieces)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render E-EVAL multiple-choice CSVs as Vision-Only PNGs."
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("single", "multi", "same_subject"),
        default=("single", "multi"),
        help=(
            "Output modes. 'same_subject' is accepted as a legacy alias for "
            "'multi'. Cross-subject generation is intentionally not supported."
        ),
    )
    parser.add_argument(
        "--input-splits",
        "--single-splits",
        dest="input_splits",
        nargs="+",
        choices=("dev", "val", "test"),
        default=DEFAULT_INPUT_SPLITS,
        help=(
            "Input CSV splits to merge into one labeled evaluation pool. "
            "Defaults to dev val; pass test explicitly only when answer labels "
            "are not needed."
        ),
    )
    parser.add_argument(
        "--multi-split",
        "--same-subject-split",
        dest="multi_split",
        choices=("dev", "val", "test"),
        default=None,
        help=(
            "Deprecated. If set, only this split is used for multi-question "
            "images. By default all input splits are merged."
        ),
    )
    parser.add_argument("--multi-min-questions", type=int, default=3)
    parser.add_argument("--multi-max-questions", type=int, default=5)
    parser.add_argument(
        "--multi-groups-per-file",
        "--same-subject-groups-per-file",
        dest="multi_groups_per_file",
        type=int,
        default=1,
        help=(
            "Number of multi-question images generated per final subject slug, "
            "e.g. math across all school levels."
        ),
    )
    parser.add_argument("--same-subject-group-size", type=int)
    parser.add_argument(
        "--single-limit-per-subject",
        "--single-limit-per-file",
        dest="single_limit_per_file",
        type=int,
        help=(
            "For smoke tests, cap single images generated from each final "
            "subject slug, e.g. math across all school levels. The old "
            "--single-limit-per-file name is kept as an alias."
        ),
    )
    parser.add_argument(
        "--max-multi-chars",
        type=int,
        default=360,
        help="Exclude overly long questions from multi-question images.",
    )
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--single-font-size", type=int, default=42)
    parser.add_argument("--multi-font-size", type=int, default=34)
    parser.add_argument("--max-multi-height", type=int, default=4096)
    parser.add_argument("--font", type=Path)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Apply deterministic photo-like degradation to rendered images.",
    )
    parser.add_argument(
        "--augment-prob",
        type=float,
        default=1.0,
        help="Probability of applying augmentation to each rendered image.",
    )
    parser.add_argument(
        "--darkness-range",
        nargs=2,
        type=float,
        default=(0.72, 0.95),
        metavar=("MIN", "MAX"),
        help="Brightness multiplier range for --augment.",
    )
    parser.add_argument(
        "--contrast-range",
        nargs=2,
        type=float,
        default=(0.88, 1.08),
        metavar=("MIN", "MAX"),
        help="Contrast multiplier range for --augment.",
    )
    parser.add_argument(
        "--rotate-degrees",
        type=float,
        default=1.6,
        help="Maximum absolute rotation angle for --augment.",
    )
    parser.add_argument(
        "--blur-radius",
        type=float,
        default=0.55,
        help="Maximum Gaussian blur radius for --augment.",
    )
    parser.add_argument(
        "--noise-level",
        type=int,
        default=8,
        help="Maximum per-channel uniform noise level for --augment.",
    )
    parser.add_argument(
        "--jpeg-quality-range",
        nargs=2,
        type=int,
        default=(72, 92),
        metavar=("MIN", "MAX"),
        help="JPEG quality range used before saving final PNG for --augment.",
    )
    parser.add_argument(
        "--resize-range",
        nargs=2,
        type=float,
        default=(1.0, 1.0),
        metavar=("MIN", "MAX"),
        help="Random image scale range for --augment.",
    )
    parser.add_argument(
        "--perspective-jitter-ratio",
        type=float,
        default=0.0,
        help="Maximum perspective corner jitter as a ratio of the shorter side.",
    )
    parser.add_argument(
        "--canvas-scale-range",
        nargs=2,
        type=float,
        default=(1.0, 1.0),
        metavar=("MIN", "MAX"),
        help="Paste the rendered question onto a larger camera-like canvas.",
    )
    parser.add_argument(
        "--crop-edge-ratio",
        type=float,
        default=0.0,
        help="Randomly crop each edge by up to this ratio after canvas padding.",
    )
    parser.add_argument(
        "--shadow-prob",
        type=float,
        default=0.0,
        help="Probability of adding a soft local shadow.",
    )
    parser.add_argument(
        "--shadow-opacity-range",
        nargs=2,
        type=float,
        default=(0.12, 0.32),
        metavar=("MIN", "MAX"),
        help="Soft shadow darkness range for --shadow-prob.",
    )
    parser.add_argument(
        "--shadow-blur-radius",
        type=float,
        default=80.0,
        help="Gaussian blur radius for the soft shadow mask.",
    )
    return parser.parse_args()


def decode_csv(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", raw, 0, len(raw), f"Cannot decode {path}")


def normalize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("\u00a0", " ").replace("\u3000", " ").strip()


def normalize_for_key(value: str) -> str:
    return re.sub(r"\s+", " ", normalize_text(value)).casefold()


def parse_subject_key(path: Path, split: str) -> tuple[str, str, str, str]:
    suffix = f"_{split}"
    stem = path.stem[:-len(suffix)] if path.stem.endswith(suffix) else path.stem
    level_key = ""
    subject_name = stem
    for candidate in LEVEL_NAMES:
        prefix = candidate + "_"
        if stem.startswith(prefix):
            level_key = candidate
            subject_name = stem[len(prefix) :]
            break
    level_display = LEVEL_NAMES.get(level_key, level_key.replace("_", " "))
    subject_display = SUBJECT_NAMES.get(subject_name, subject_name.replace("_", " "))
    display_subject = "·".join(part for part in (level_display, subject_display) if part)
    return stem, level_key, subject_name, display_subject


def read_split(
    root: Path,
    split: str,
    report: dict[str, Any],
) -> list[QuestionRecord]:
    split_dir = root / split
    files = sorted(split_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {split_dir}")

    records: list[QuestionRecord] = []
    report["source_files"][split] = len(files)
    report["source_rows"][split] = 0
    for path in files:
        text, encoding = decode_csv(path)
        report["encodings"][encoding] += 1
        reader = csv.DictReader(io.StringIO(text))
        required = {"id", "question", "A", "B", "C", "D"}
        missing_columns = required.difference(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"{path} is missing columns: {sorted(missing_columns)}")

        subject_key, level_key, subject_name, display_subject = parse_subject_key(
            path, split
        )
        for row in reader:
            report["source_rows"][split] += 1
            question = normalize_text(row.get("question"))
            options = tuple(normalize_text(row.get(label)) for label in "ABCD")
            raw_answer = normalize_text(row.get("answer")).upper()
            answer = raw_answer or None

            if not question:
                report["dropped"]["missing_question"] += 1
                report["dropped_records"].append(
                    {"reason": "missing_question", "file": path.name, "id": row.get("id")}
                )
                continue
            if any(not option for option in options):
                report["dropped"]["missing_option"] += 1
                report["dropped_records"].append(
                    {"reason": "missing_option", "file": path.name, "id": row.get("id")}
                )
                continue
            if answer is not None and answer not in VALID_ANSWERS:
                report["dropped"]["invalid_answer"] += 1
                report["dropped_records"].append(
                    {
                        "reason": "invalid_answer",
                        "file": path.name,
                        "id": row.get("id"),
                        "answer": raw_answer,
                    }
                )
                continue

            records.append(
                QuestionRecord(
                    split=split,
                    source_file=path.name,
                    source_id=normalize_text(row.get("id")),
                    subject_key=subject_key,
                    level_key=level_key,
                    subject_name=subject_name,
                    display_subject=display_subject,
                    question=question,
                    options=options,  # type: ignore[arg-type]
                    answer=answer,
                    explanation=normalize_text(row.get("explanation")) or None,
                )
            )
    report["clean_rows"][split] = len(records)
    return records


def deduplicate_records(
    records: Sequence[QuestionRecord], report: dict[str, Any]
) -> list[QuestionRecord]:
    ordered = sorted(
        records,
        key=lambda item: (
            SPLIT_PRIORITY[item.split],
            item.source_file,
            int(item.source_id) if item.source_id.isdigit() else item.source_id,
        ),
    )
    seen: dict[str, QuestionRecord] = {}
    kept: list[QuestionRecord] = []
    for item in ordered:
        previous = seen.get(item.dedup_key)
        if previous is None:
            seen[item.dedup_key] = item
            kept.append(item)
            continue
        report["dropped"]["duplicate"] += 1
        report["dropped_records"].append(
            {
                "reason": "duplicate",
                "kept": previous.uid,
                "dropped": item.uid,
            }
        )
    return kept


def item_manifest(item: QuestionRecord, position: int) -> dict[str, Any]:
    return {
        "position": position,
        "source_split": item.split,
        "source_file": item.source_file,
        "source_id": item.source_id,
        "subject_key": item.subject_key,
        "subject": item.display_subject,
        "answer": item.answer,
    }


def expected_output(items: Sequence[QuestionRecord]) -> Optional[str]:
    if any(item.answer is None for item in items):
        return None
    if len(items) == 1:
        return items[0].answer
    return " ".join(f"{index}.{item.answer}" for index, item in enumerate(items, 1))


def subject_slug(subject_key: str) -> str:
    for subject_name, slug in SUBJECT_SLUGS.items():
        if subject_key == subject_name or subject_key.endswith(f"_{subject_name}"):
            return slug
    return safe_name(subject_key.lower(), "subject")


def next_sample_id(
    counters: Counter[str],
    subject_key: str,
    mode: str,
) -> str:
    slug = subject_slug(subject_key)
    prefix = slug if mode == "single" else f"{slug}_multi"
    counters[prefix] += 1
    return f"{prefix}_{counters[prefix]:03d}"


def question_lines(
    draw: ImageDraw.ImageDraw,
    item: QuestionRecord,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> tuple[list[str], list[list[str]]]:
    stem = wrap_text(draw, item.question, font, max_width)
    options = [
        wrap_text(draw, f"{label}. {text}", font, max_width - 28)
        for label, text in zip("ABCD", item.options)
    ]
    return stem, options


def clamp_range(values: Sequence[float | int], minimum: float, maximum: float) -> tuple[float, float]:
    low, high = float(values[0]), float(values[1])
    low = max(minimum, min(maximum, low))
    high = max(minimum, min(maximum, high))
    return (low, high) if low <= high else (high, low)


def add_uniform_noise(
    image: Image.Image,
    randomizer: random.Random,
    level: int,
) -> Image.Image:
    if level <= 0:
        return image
    pixels = bytearray(image.convert("RGB").tobytes())
    for index, value in enumerate(pixels):
        pixels[index] = max(0, min(255, value + randomizer.randint(-level, level)))
    return Image.frombytes("RGB", image.size, bytes(pixels))


def solve_linear_system(
    matrix: list[list[float]],
    values: list[float],
) -> list[float]:
    size = len(values)
    rows = [matrix[index][:] + [values[index]] for index in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(rows[row][column]))
        if abs(rows[pivot][column]) < 1e-12:
            raise ValueError("singular perspective transform")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        rows[column] = [value / divisor for value in rows[column]]
        for row in range(size):
            if row == column:
                continue
            factor = rows[row][column]
            rows[row] = [
                current - factor * base
                for current, base in zip(rows[row], rows[column])
            ]
    return [row[-1] for row in rows]


def perspective_coefficients(
    destination: Sequence[tuple[float, float]],
    source: Sequence[tuple[float, float]],
) -> list[float]:
    matrix: list[list[float]] = []
    values: list[float] = []
    for (x, y), (u, v) in zip(destination, source):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        values.append(u)
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        values.append(v)
    return solve_linear_system(matrix, values)


def apply_perspective_jitter(
    image: Image.Image,
    randomizer: random.Random,
    ratio: float,
) -> Image.Image:
    ratio = max(0.0, min(0.18, float(ratio)))
    if ratio <= 0:
        return image
    width, height = image.size
    jitter = min(width, height) * ratio
    if jitter < 1:
        return image
    source = [(0, 0), (width, 0), (width, height), (0, height)]
    destination = [
        (randomizer.uniform(0, jitter), randomizer.uniform(0, jitter)),
        (width - randomizer.uniform(0, jitter), randomizer.uniform(0, jitter)),
        (
            width - randomizer.uniform(0, jitter),
            height - randomizer.uniform(0, jitter),
        ),
        (randomizer.uniform(0, jitter), height - randomizer.uniform(0, jitter)),
    ]
    try:
        coefficients = perspective_coefficients(destination, source)
    except ValueError:
        return image
    return image.transform(
        image.size,
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=Image.Resampling.BICUBIC,
        fillcolor="#eee7dc",
    )


def paste_on_camera_canvas(
    image: Image.Image,
    randomizer: random.Random,
    scale_range: Sequence[float],
) -> Image.Image:
    low, high = clamp_range(scale_range, 1.0, 2.5)
    scale = randomizer.uniform(low, high)
    if scale <= 1.01:
        return image
    width, height = image.size
    canvas_width = max(width + 2, int(width * scale))
    canvas_height = max(height + 2, int(height * scale))
    background_color = (
        randomizer.randint(224, 242),
        randomizer.randint(218, 238),
        randomizer.randint(206, 230),
    )
    canvas = Image.new("RGB", (canvas_width, canvas_height), background_color)
    spare_x = canvas_width - width
    spare_y = canvas_height - height
    left = randomizer.randint(0, max(0, spare_x))
    top = randomizer.randint(0, max(0, spare_y))
    canvas.paste(image, (left, top))
    return canvas


def random_crop_edges(
    image: Image.Image,
    randomizer: random.Random,
    ratio: float,
) -> Image.Image:
    ratio = max(0.0, min(0.16, float(ratio)))
    if ratio <= 0:
        return image
    width, height = image.size
    max_x = int(width * ratio)
    max_y = int(height * ratio)
    left = randomizer.randint(0, max_x)
    top = randomizer.randint(0, max_y)
    right = width - randomizer.randint(0, max_x)
    bottom = height - randomizer.randint(0, max_y)
    if right - left < 320 or bottom - top < 240:
        return image
    return image.crop((left, top, right, bottom))


def add_soft_shadow(
    image: Image.Image,
    randomizer: random.Random,
    probability: float,
    opacity_range: Sequence[float],
    blur_radius: float,
) -> Image.Image:
    probability = max(0.0, min(1.0, float(probability)))
    if probability <= 0 or randomizer.random() > probability:
        return image
    width, height = image.size
    opacity_low, opacity_high = clamp_range(opacity_range, 0.02, 0.75)
    opacity = randomizer.uniform(opacity_low, opacity_high)
    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    side = randomizer.choice(("left", "right", "top", "bottom", "corner"))
    if side == "left":
        points = [(0, 0), (int(width * randomizer.uniform(0.25, 0.55)), 0), (0, height)]
    elif side == "right":
        points = [
            (width, 0),
            (width, height),
            (int(width * randomizer.uniform(0.45, 0.75)), height),
        ]
    elif side == "top":
        points = [(0, 0), (width, 0), (0, int(height * randomizer.uniform(0.2, 0.5)))]
    elif side == "bottom":
        points = [
            (0, height),
            (width, height),
            (width, int(height * randomizer.uniform(0.5, 0.8))),
        ]
    else:
        corner_width = int(width * randomizer.uniform(0.25, 0.5))
        corner_height = int(height * randomizer.uniform(0.25, 0.5))
        points = [(0, 0), (corner_width, 0), (0, corner_height)]
    draw.polygon(points, fill=int(255 * opacity))
    radius = max(0.0, float(blur_radius))
    if radius > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=radius))
    darkened = ImageEnhance.Brightness(image).enhance(
        randomizer.uniform(0.55, 0.82)
    )
    return Image.composite(darkened, image, mask)


def random_resize(
    image: Image.Image,
    randomizer: random.Random,
    scale_range: Sequence[float],
) -> Image.Image:
    low, high = clamp_range(scale_range, 0.5, 2.0)
    scale = randomizer.uniform(low, high)
    if abs(scale - 1.0) <= 0.01:
        return image
    width, height = image.size
    new_size = (max(320, int(width * scale)), max(240, int(height * scale)))
    return image.resize(new_size, Image.Resampling.BICUBIC)


def apply_photo_augmentation(
    image: Image.Image,
    args: argparse.Namespace,
    randomizer: random.Random,
) -> Image.Image:
    if not args.augment or randomizer.random() > args.augment_prob:
        return image

    brightness_range = clamp_range(args.darkness_range, 0.35, 1.4)
    contrast_range = clamp_range(args.contrast_range, 0.5, 1.8)
    jpeg_range = clamp_range(args.jpeg_quality_range, 35, 100)

    image = image.convert("RGB")
    image = random_resize(image, randomizer, args.resize_range)
    image = ImageEnhance.Brightness(image).enhance(
        randomizer.uniform(*brightness_range)
    )
    image = ImageEnhance.Contrast(image).enhance(randomizer.uniform(*contrast_range))
    image = apply_perspective_jitter(
        image,
        randomizer,
        args.perspective_jitter_ratio,
    )

    angle = randomizer.uniform(-abs(args.rotate_degrees), abs(args.rotate_degrees))
    if abs(angle) > 0.01:
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="#f4f1ea")

    image = paste_on_camera_canvas(image, randomizer, args.canvas_scale_range)
    image = random_crop_edges(image, randomizer, args.crop_edge_ratio)
    image = add_soft_shadow(
        image,
        randomizer,
        args.shadow_prob,
        args.shadow_opacity_range,
        args.shadow_blur_radius,
    )

    if args.blur_radius > 0:
        radius = randomizer.uniform(0, args.blur_radius)
        if radius > 0.05:
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))

    image = add_uniform_noise(image, randomizer, max(0, int(args.noise_level)))

    quality = randomizer.randint(round(jpeg_range[0]), round(jpeg_range[1]))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def render_single(
    item: QuestionRecord,
    output_path: Path,
    width: int,
    font_path: Path,
    font_size: int,
    args: argparse.Namespace,
    randomizer: random.Random,
) -> None:
    margin = 78
    content_width = width - margin * 2
    body_font = ImageFont.truetype(str(font_path), font_size)
    scratch = Image.new("RGB", (width, 100), "white")
    measure = ImageDraw.Draw(scratch)

    stem_lines, option_lines = question_lines(measure, item, body_font, content_width)
    body_height = int(font_size * 1.55)

    height = margin
    height += len(stem_lines) * body_height + 26
    height += sum(len(lines) * body_height + 14 for lines in option_lines)
    height += margin
    height = max(height, 520)

    image = Image.new("RGB", (width, height), "#fffefb")
    draw = ImageDraw.Draw(image)
    y = margin

    for line in stem_lines:
        draw.text((margin, y), line, font=body_font, fill="#111111")
        y += body_height
    y += 26
    for lines in option_lines:
        for line_index, line in enumerate(lines):
            x = margin if line_index == 0 else margin + 28
            draw.text((x, y), line, font=body_font, fill="#111111")
            y += body_height
        y += 14

    draw.rectangle((24, 24, width - 24, height - 24), outline="#d0d0d0", width=3)
    image = apply_photo_augmentation(image, args, randomizer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG", optimize=True)


def measure_multi(
    items: Sequence[QuestionRecord],
    width: int,
    font_path: Path,
    font_size: int,
) -> tuple[int, list[dict[str, Any]]]:
    margin = 62
    padding = 30
    card_width = width - margin * 2
    text_width = card_width - padding * 2
    body_font = ImageFont.truetype(str(font_path), font_size)
    scratch = Image.new("RGB", (width, 100), "white")
    draw = ImageDraw.Draw(scratch)
    number_line_height = int(font_size * 1.35)
    body_line_height = int(font_size * 1.48)
    y = margin
    layouts: list[dict[str, Any]] = []

    for item in items:
        stem_lines, option_lines = question_lines(draw, item, body_font, text_width)
        card_height = padding
        card_height += number_line_height + 12
        card_height += len(stem_lines) * body_line_height + 18
        card_height += sum(len(lines) * body_line_height + 8 for lines in option_lines)
        card_height += padding
        layouts.append(
            {
                "stem_lines": stem_lines,
                "option_lines": option_lines,
                "card_height": card_height,
                "number_line_height": number_line_height,
                "body_line_height": body_line_height,
            }
        )
        y += card_height + 24
    return y + margin - 24, layouts


def render_multi(
    items: Sequence[QuestionRecord],
    mode: str,
    output_path: Path,
    width: int,
    font_path: Path,
    preferred_font_size: int,
    max_height: int,
    args: argparse.Namespace,
    randomizer: random.Random,
) -> None:
    chosen_font_size = preferred_font_size
    height = 0
    layouts: list[dict[str, Any]] = []
    for candidate in range(preferred_font_size, 21, -2):
        height, layouts = measure_multi(items, width, font_path, candidate)
        chosen_font_size = candidate
        if height <= max_height:
            break
    if height > max_height:
        raise ValueError(
            f"Multi-question image still exceeds {max_height}px at font size "
            f"{chosen_font_size}: {output_path.name} requires {height}px"
        )

    margin = 62
    padding = 30
    card_width = width - margin * 2
    number_font = ImageFont.truetype(str(font_path), max(28, chosen_font_size))
    body_font = ImageFont.truetype(str(font_path), chosen_font_size)
    image = Image.new("RGB", (width, height), "#f5f7f9")
    draw = ImageDraw.Draw(image)
    y = margin

    for index, (item, layout) in enumerate(zip(items, layouts), start=1):
        top = y
        bottom = y + layout["card_height"]
        draw.rounded_rectangle(
            (margin, top, margin + card_width, bottom),
            radius=18,
            fill="#fffefb",
            outline="#cbd3d9",
            width=2,
        )
        x = margin + padding
        y += padding
        draw.text((x, y), f"{index}.", font=number_font, fill="#1f4e6b")
        y += layout["number_line_height"] + 12

        for line in layout["stem_lines"]:
            draw.text((x, y), line, font=body_font, fill="#111111")
            y += layout["body_line_height"]
        y += 18
        for lines in layout["option_lines"]:
            for line_index, line in enumerate(lines):
                line_x = x if line_index == 0 else x + 24
                draw.text((line_x, y), line, font=body_font, fill="#111111")
                y += layout["body_line_height"]
            y += 8
        y = bottom + 24

    draw.rectangle((20, 20, width - 20, height - 20), outline="#bac4cb", width=3)
    image = apply_photo_augmentation(image, args, randomizer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG", optimize=True)


def eligible_multi(
    records: Iterable[QuestionRecord], max_chars: int
) -> list[QuestionRecord]:
    return [record for record in records if record.content_length <= max_chars]


def unique_records(records: Iterable[QuestionRecord]) -> list[QuestionRecord]:
    seen_keys: set[str] = set()
    seen_uids: set[str] = set()
    unique: list[QuestionRecord] = []
    for record in records:
        if record.uid in seen_uids or record.dedup_key in seen_keys:
            continue
        seen_uids.add(record.uid)
        seen_keys.add(record.dedup_key)
        unique.append(record)
    return unique


def write_manifest(path: Path, records: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    modes = tuple("multi" if mode == "same_subject" else mode for mode in args.modes)
    args.modes = modes
    if args.same_subject_group_size is not None:
        args.multi_min_questions = args.same_subject_group_size
        args.multi_max_questions = args.same_subject_group_size
    if (
        args.multi_min_questions < 3
        or args.multi_max_questions > 5
        or args.multi_min_questions > args.multi_max_questions
    ):
        raise ValueError("Multi-question images must contain 3 to 5 questions")
    if args.multi_groups_per_file < 1:
        raise ValueError("multi-groups-per-file must be at least 1")
    args.output.mkdir(parents=True, exist_ok=True)
    font_path = choose_font(args.font)
    randomizer = random.Random(args.seed)

    report: dict[str, Any] = {
        "config": vars(args).copy(),
        "source_files": {},
        "source_rows": {},
        "clean_rows": {},
        "encodings": Counter(),
        "dropped": Counter(),
        "dropped_records": [],
        "generated": Counter(),
    }
    report["config"]["input_root"] = str(args.input_root)
    report["config"]["output"] = str(args.output)
    report["config"]["font"] = str(font_path)

    input_splits = tuple(args.input_splits)
    if args.multi_split:
        multi_splits = (args.multi_split,)
    else:
        multi_splits = input_splits
    report["config"]["effective_input_splits"] = list(input_splits)
    report["config"]["effective_multi_splits"] = list(multi_splits)
    report["config"]["output_pool"] = OUTPUT_POOL

    all_records: list[QuestionRecord] = []
    for split in sorted(set(input_splits).union(multi_splits), key=SPLIT_PRIORITY.get):
        all_records.extend(read_split(args.input_root, split, report))
    all_records = deduplicate_records(all_records, report)
    by_split: dict[str, list[QuestionRecord]] = defaultdict(list)
    for item in all_records:
        by_split[item.split].append(item)
    single_pool = [
        item for split in input_splits for item in by_split.get(split, [])
    ]
    multi_pool = [
        item for split in multi_splits for item in by_split.get(split, [])
    ]

    manifest: list[dict[str, Any]] = []
    sample_counters: Counter[str] = Counter()

    if "single" in args.modes:
        buckets: dict[str, list[QuestionRecord]] = defaultdict(list)
        for item in single_pool:
            buckets[subject_slug(item.subject_key)].append(item)
        for bucket_key in sorted(buckets):
            items = sorted(
                buckets[bucket_key],
                key=lambda item: (
                    SPLIT_PRIORITY[item.split],
                    int(item.source_id) if item.source_id.isdigit() else item.source_id,
                    item.uid,
                ),
            )
            if args.single_limit_per_file is not None:
                items = items[: args.single_limit_per_file]
            for item in items:
                sample_id = next_sample_id(sample_counters, item.subject_key, "single")
                relative_path = Path(f"{sample_id}.png")
                render_single(
                    item,
                    args.output / relative_path,
                    args.width,
                    font_path,
                    args.single_font_size,
                    args,
                    randomizer,
                )
                manifest.append(
                    {
                        "sample_id": sample_id,
                        "mode": "single",
                        "image": relative_path.as_posix(),
                        "expected": expected_output([item]),
                        "items": [item_manifest(item, 1)],
                    }
                )
                report["generated"][f"single/{OUTPUT_POOL}"] += 1

    if "multi" in args.modes:
        buckets: dict[str, dict[str, list[QuestionRecord]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for item in eligible_multi(multi_pool, args.max_multi_chars):
            buckets[subject_slug(item.subject_key)][item.subject_key].append(item)
        for bucket_key in sorted(buckets):
            candidate_sets: dict[str, list[QuestionRecord]] = {}
            cursors: dict[str, int] = {}
            active_subject_keys: list[str] = []
            for subject_key in sorted(buckets[bucket_key]):
                candidates = unique_records(
                    sorted(buckets[bucket_key][subject_key], key=lambda item: item.uid)
                )
                randomizer.shuffle(candidates)
                if len(candidates) >= args.multi_min_questions:
                    candidate_sets[subject_key] = candidates
                    cursors[subject_key] = 0
                    active_subject_keys.append(subject_key)

            randomizer.shuffle(active_subject_keys)
            group_count = 0
            active_index = 0
            while group_count < args.multi_groups_per_file and active_subject_keys:
                subject_key = active_subject_keys[
                    active_index % len(active_subject_keys)
                ]
                candidates = candidate_sets[subject_key]
                cursor = cursors[subject_key]
                remaining = len(candidates) - cursor
                if remaining < args.multi_min_questions:
                    active_subject_keys.remove(subject_key)
                    continue
                group_size = randomizer.randint(
                    args.multi_min_questions, args.multi_max_questions
                )
                group_size = min(group_size, remaining)
                if group_size < args.multi_min_questions:
                    active_subject_keys.remove(subject_key)
                    continue
                items = candidates[cursor : cursor + group_size]
                cursors[subject_key] = cursor + group_size
                sample_id = next_sample_id(sample_counters, subject_key, "multi")
                relative_path = Path(f"{sample_id}.png")
                render_multi(
                    items,
                    "multi",
                    args.output / relative_path,
                    args.width,
                    font_path,
                    args.multi_font_size,
                    args.max_multi_height,
                    args,
                    randomizer,
                )
                manifest.append(
                    {
                        "sample_id": sample_id,
                        "mode": "multi",
                        "image": relative_path.as_posix(),
                        "expected": expected_output(items),
                        "items": [
                            item_manifest(item, index)
                            for index, item in enumerate(items, 1)
                        ],
                    }
                )
                report["generated"][f"multi/{OUTPUT_POOL}"] += 1
                group_count += 1
                active_index += 1

    write_manifest(args.output / "manifest.jsonl", manifest)
    report["manifest_records"] = len(manifest)
    report["encodings"] = dict(report["encodings"])
    report["dropped"] = dict(report["dropped"])
    report["generated"] = dict(report["generated"])
    (args.output / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print(f"Generated {len(manifest)} Vision-Only samples in {args.output}")
    print(f"Manifest: {args.output / 'manifest.jsonl'}")
    print(f"Build report: {args.output / 'build_report.json'}")


if __name__ == "__main__":
    main()
