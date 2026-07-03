#!/usr/bin/env python3
import argparse
import ast
import json
import re
import sys
from pathlib import Path


MARKER = "could not fully parse model output:"
CASE_RE = re.compile(r"\bcase_id=(?P<case_id>\S+)\b")


def decode_logged_repr(value: str) -> str:
    value = value.strip()
    try:
        decoded = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value.strip("'\"")
    return decoded if isinstance(decoded, str) else str(decoded)


def iter_failures(log_path: Path):
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            if MARKER not in line:
                continue

            before, raw_output = line.split(MARKER, 1)
            case_match = CASE_RE.search(before)
            case_id = case_match.group("case_id") if case_match else ""
            output = decode_logged_repr(raw_output)
            yield {
                "line": line_number,
                "case_id": case_id,
                "output_chars": len(output),
                "output": output,
            }


def write_jsonl(records, stream) -> int:
    count = 0
    for record in records:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        count += 1
    return count


def write_text(records, stream) -> int:
    count = 0
    for record in records:
        if count:
            stream.write("\n" + "=" * 80 + "\n")
        stream.write(
            f"line={record['line']} case_id={record['case_id']} "
            f"output_chars={record['output_chars']}\n"
        )
        stream.write(record["output"])
        stream.write("\n")
        count += 1
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract model outputs from inference logs that failed JSON parsing."
    )
    parser.add_argument("log_file", type=Path)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output file. Defaults to stdout.",
    )
    parser.add_argument(
        "--format",
        choices=("jsonl", "text"),
        default="jsonl",
        help="Output format. Defaults to jsonl.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = iter_failures(args.log_file)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as stream:
            count = (
                write_text(records, stream)
                if args.format == "text"
                else write_jsonl(records, stream)
            )
    else:
        count = (
            write_text(records, sys.stdout)
            if args.format == "text"
            else write_jsonl(records, sys.stdout)
        )

    print(f"extracted {count} parse failure outputs", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
