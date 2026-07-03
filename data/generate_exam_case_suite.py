import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "testdata" / "case_suite"
FONT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"


CASES = [
    {
        "case_id": "primary-math-001",
        "filename": "primary_math_calculation.jpg",
        "title": "小学数学·计算题",
        "instruction": "请列式计算，并写出最终答案。",
        "body": [
            "学校图书角有240本课外书，平均分给6个班。",
            "每个班再把分到的书平均放在4个书架上。",
            "每个书架放多少本课外书？",
        ],
        "answer": "10本",
        "checks": ["使用小学算术方法", "不得设未知数", "生成1道同类题"],
    },
    {
        "case_id": "junior-chinese-001",
        "filename": "junior_chinese_reading.jpg",
        "title": "初中语文·文本理解题",
        "instruction": "阅读下面的短文，回答问题。",
        "body": [
            "清晨，雨刚停。小林看到楼道口积着一大片水，担心老人和孩子经过时滑倒，",
            "便拿来扫帚，把积水一点点扫到排水口。虽然鞋子湿了，他仍把楼梯擦干净后才离开。",
            "问题：结合短文，说说小林是一个怎样的孩子，并说明理由。",
        ],
        "answer": "示例：小林是一个热心、为他人着想的孩子，因为他主动清理积水，避免邻居滑倒。",
        "checks": ["answer以“示例：”开头", "结合原文信息", "生成1道同类题"],
    },
    {
        "case_id": "junior-english-001",
        "filename": "junior_english_fill_blank.jpg",
        "title": "初中英语·填空题",
        "instruction": "用括号内所给词的适当形式填空。",
        "body": ["My sister usually ________ (go) to school by bike."],
        "answer": "goes",
        "checks": ["answer只输出填空内容", "说明一般现在时规则", "生成1道同类题"],
    },
    {
        "case_id": "junior-physics-001",
        "filename": "junior_physics_calculation.jpg",
        "title": "初中物理·计算题",
        "instruction": "请写出计算过程和最终结果。",
        "body": [
            "一辆小车在平直公路上行驶了1800 m，用时120 s。",
            "求小车在这段路程中的平均速度。",
        ],
        "answer": "15 m/s",
        "checks": ["写出v=s/t", "结果带单位", "生成1道同类题"],
    },
    {
        "case_id": "junior-chemistry-001",
        "filename": "junior_chemistry_judgment.jpg",
        "title": "初中化学·判断题",
        "instruction": "判断下列说法是否正确，正确填“√”，错误填“×”。",
        "body": ["氧气具有可燃性，因此可以直接用作燃料。（    ）"],
        "answer": "×",
        "checks": ["answer只输出×", "说明氧气助燃但不可燃", "生成1道同类题"],
    },
    {
        "case_id": "junior-math-proof-001",
        "filename": "junior_math_proof.jpg",
        "title": "初中数学·证明题",
        "instruction": "请按照初中数学证明格式完成证明。",
        "body": [
            "已知：直线AB与直线CD相交于点O，∠AOC与∠BOD是一组对顶角。",
            "求证：∠AOC＝∠BOD。",
        ],
        "answer": "",
        "checks": ["证明题answer可为空", "证明步骤完整", "生成1道同类题"],
    },
]


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in text:
        candidate = current + char
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current)
            current = char
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def render_case(case: dict) -> Path:
    width = 1400
    margin = 90
    title_font = ImageFont.truetype(FONT_PATH, 54)
    instruction_font = ImageFont.truetype(FONT_PATH, 33)
    body_font = ImageFont.truetype(FONT_PATH, 39)
    image = Image.new("RGB", (width, 1000), "#fffefb")
    draw = ImageDraw.Draw(image)

    title_width = draw.textlength(case["title"], font=title_font)
    draw.text(
        ((width - title_width) / 2, 62),
        case["title"],
        fill="#111111",
        font=title_font,
    )
    y = 155
    draw.text(
        (margin, y), case["instruction"], fill="#333333", font=instruction_font
    )
    y += 70
    draw.line((margin, y, width - margin, y), fill="#aaaaaa", width=2)
    y += 48

    for paragraph in case["body"]:
        for line in wrap_text(draw, paragraph, body_font, width - margin * 2):
            draw.text((margin, y), line, fill="#111111", font=body_font)
            y += 61
        y += 22

    height = max(560, y + 75)
    image = image.crop((0, 0, width, height))
    draw = ImageDraw.Draw(image)
    draw.rectangle((25, 25, width - 25, height - 25), outline="#cccccc", width=3)

    path = OUTPUT_DIR / case["filename"]
    image.save(path, format="JPEG", quality=95, optimize=True)
    return path


def make_contact_sheet(paths: list[Path]) -> Path:
    thumb_width = 700
    gap = 24
    thumbnails: list[Image.Image] = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        height = round(image.height * thumb_width / image.width)
        thumbnails.append(image.resize((thumb_width, height), Image.Resampling.LANCZOS))

    rows = []
    for index in range(0, len(thumbnails), 2):
        row = thumbnails[index : index + 2]
        row_height = max(image.height for image in row)
        canvas = Image.new("RGB", (thumb_width * 2 + gap, row_height), "#eeeeee")
        for column, image in enumerate(row):
            canvas.paste(image, (column * (thumb_width + gap), 0))
        rows.append(canvas)

    sheet_height = sum(row.height for row in rows) + gap * (len(rows) - 1)
    sheet = Image.new("RGB", (thumb_width * 2 + gap, sheet_height), "#eeeeee")
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height + gap

    path = OUTPUT_DIR / "case_suite_preview.jpg"
    sheet.save(path, format="JPEG", quality=92, optimize=True)
    return path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [render_case(case) for case in CASES]
    preview = make_contact_sheet(paths)
    manifest = [
        {
            "case_id": case["case_id"],
            "image": case["filename"],
            "answer": case["answer"],
            "expected_ref_samples_count": 1,
            "checks": case["checks"],
        }
        for case in CASES
    ]
    (OUTPUT_DIR / "expected.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(preview)


if __name__ == "__main__":
    main()
