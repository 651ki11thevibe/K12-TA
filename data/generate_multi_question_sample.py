from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "testdata" / "multi_question_history.jpg"
FONT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    font: ImageFont.FreeTypeFont,
    max_width: int,
    line_gap: int = 12,
) -> int:
    x, y = xy
    line = ""
    lines: list[str] = []
    for char in text:
        candidate = line + char
        if line and draw.textlength(candidate, font=font) > max_width:
            lines.append(line)
            line = char
        else:
            line = candidate
    if line:
        lines.append(line)

    line_height = font.size + line_gap
    for current in lines:
        draw.text((x, y), current, fill="#111111", font=font)
        y += line_height
    return y


def main() -> None:
    width, height = 1400, 1300
    image = Image.new("RGB", (width, height), "#fffefb")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(FONT_PATH, 54)
    subtitle_font = ImageFont.truetype(FONT_PATH, 32)
    body_font = ImageFont.truetype(FONT_PATH, 36)

    margin = 90
    y = 70
    title = "初中历史练习（共3题）"
    title_width = draw.textlength(title, font=title_font)
    draw.text(((width - title_width) / 2, y), title, fill="#111111", font=title_font)
    y += 92
    draw.text(
        (margin, y),
        "说明：每题只有一个正确选项，请按题号依次作答。",
        fill="#333333",
        font=subtitle_font,
    )
    y += 68
    draw.line((margin, y, width - margin, y), fill="#999999", width=2)
    y += 42

    questions = [
        (
            "1. 河姆渡和半坡原始居民能够过上定居生活，最主要的原因是（    ）。",
            [
                "A. 农业生产的出现",
                "B. 火的使用",
                "C. 房屋建造技术成熟",
                "D. 陶器制作技术出现",
            ],
        ),
        (
            "2. 秦朝完成统一六国的时间是（    ）。",
            [
                "A. 公元前221年",
                "B. 公元前207年",
                "C. 公元前202年",
                "D. 公元220年",
            ],
        ),
        (
            "3. 洋务运动前期和后期提出的主要口号分别是（    ）。",
            [
                "A. 民主、科学",
                "B. 自强、求富",
                "C. 实业救国、教育救国",
                "D. 扶清灭洋、变法图强",
            ],
        ),
    ]

    for stem, options in questions:
        y = draw_wrapped(
            draw, stem, (margin, y), body_font, width - margin * 2
        )
        y += 14
        for option in options:
            y = draw_wrapped(
                draw,
                option,
                (margin + 54, y),
                body_font,
                width - margin * 2 - 54,
                line_gap=8,
            )
        y += 28

    final_height = max(1080, min(height, y + 70))
    image = image.crop((0, 0, width, final_height))
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (25, 25, width - 25, final_height - 25), outline="#cccccc", width=3
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT, format="JPEG", quality=95, optimize=True)
    print(OUTPUT)


if __name__ == "__main__":
    main()
