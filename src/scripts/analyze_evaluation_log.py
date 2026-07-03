#!/usr/bin/env python3
import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Union


START_RE = re.compile(r"开始处理 case_id=(?P<case_id>[^,\s]+)")
STREAM_RE = re.compile(
    r"\[流式评估\] case_id=(?P<case_id>\S+) 完成: "
    r"first_token=(?P<first_token>\d+)ms, total=(?P<total>\d+)ms"
)
FIRST_TOKEN_FAIL_RE = re.compile(
    r"case_id=(?P<case_id>\S+) 首字响应时间 (?P<first_token>\d+)ms >= "
    r"(?P<threshold>\d+)ms"
)
REQUEST_ERROR_RE = re.compile(r"请求异常 case_id=(?P<case_id>\S+): (?P<error>.*)")
STREAM_FAIL_RE = re.compile(r"case_id=(?P<case_id>\S+) starting-kit 流式评估失败")
ZERO_SCORE_RE = re.compile(r"case_id=(?P<case_id>\S+) 客观题评分为0")
CASE_DONE_RE = re.compile(r"case_id=(?P<case_id>\S+) 完成 \(耗时 (?P<seconds>[\d.]+)秒\)")
SCORE_RE = re.compile(r"case_id=(?P<case_id>\S+) 总分: (?P<score>[\d.]+)/20")
MULTI_SCORE_RE = re.compile(
    r"case_id=(?P<case_id>\S+) 多题平均分: (?P<score>[\d.]+)/20"
)
SINGLE_SCORE_RE = re.compile(r"客观题 case_id=(?P<case_id>\S+): (?P<score>[\d.]+)/20")
SUMMARY_RE = re.compile(r"INFO\s+(?P<key>[^:：]+)[:：]\s*(?P<value>.+)$")


def case_record(cases: dict, case_id: str) -> dict:
    return cases.setdefault(
        case_id,
        {
            "case_id": case_id,
            "first_token_ms": "",
            "total_ms": "",
            "phase1_seconds": "",
            "score": "",
            "failure_reasons": [],
            "request_error": "",
        },
    )


def classify_error(message: str) -> str:
    lower = message.lower()
    if "read timed out" in lower or "timeout" in lower or "timed out" in lower:
        return "request_timeout"
    if "temporary failure in name resolution" in lower:
        return "dns_resolution"
    if "failed to establish a new connection" in lower:
        return "connection_failed"
    if "connection refused" in lower:
        return "connection_refused"
    return "request_error"


def parse_log(path: Path) -> tuple[list[dict], dict]:
    cases: dict[str, dict] = {}
    summary: dict[str, str] = {}

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if match := START_RE.search(line):
                case_record(cases, match.group("case_id"))

            if match := STREAM_RE.search(line):
                record = case_record(cases, match.group("case_id"))
                record["first_token_ms"] = int(match.group("first_token"))
                record["total_ms"] = int(match.group("total"))

            if match := FIRST_TOKEN_FAIL_RE.search(line):
                record = case_record(cases, match.group("case_id"))
                record["first_token_ms"] = int(match.group("first_token"))
                reason = f"first_token>={match.group('threshold')}ms"
                if reason not in record["failure_reasons"]:
                    record["failure_reasons"].append(reason)

            if match := REQUEST_ERROR_RE.search(line):
                record = case_record(cases, match.group("case_id"))
                error = match.group("error").strip()
                record["request_error"] = error
                reason = classify_error(error)
                if reason not in record["failure_reasons"]:
                    record["failure_reasons"].append(reason)

            if match := STREAM_FAIL_RE.search(line):
                record = case_record(cases, match.group("case_id"))
                if "stream_eval_failed" not in record["failure_reasons"]:
                    record["failure_reasons"].append("stream_eval_failed")

            if match := ZERO_SCORE_RE.search(line):
                record = case_record(cases, match.group("case_id"))
                if "objective_score_zero" not in record["failure_reasons"]:
                    record["failure_reasons"].append("objective_score_zero")

            for score_re in (SCORE_RE, MULTI_SCORE_RE, SINGLE_SCORE_RE):
                if match := score_re.search(line):
                    record = case_record(cases, match.group("case_id"))
                    record["score"] = float(match.group("score"))
                    break

            if match := CASE_DONE_RE.search(line):
                record = case_record(cases, match.group("case_id"))
                record["phase1_seconds"] = float(match.group("seconds"))

            if match := SUMMARY_RE.search(line):
                key = match.group("key").strip()
                value = match.group("value").strip()
                if key in {
                    "解答可用度",
                    "回答平均分",
                    "客观题答案平均分",
                    "内容评分平均分",
                    "平均首字返回时间",
                    "平均回答时间",
                    "失败率",
                    "总case数",
                    "成功case数",
                    "失败case数",
                    "客观题评分数",
                    "主观题评分数",
                    "评分参与数",
                    "_score",
                }:
                    summary[key] = value

    records = [cases[key] for key in sorted(cases, key=lambda item: int(item) if item.isdigit() else item)]
    for record in records:
        if (
            record["first_token_ms"] == ""
            and record["score"] == ""
            and record["request_error"] == ""
            and "stream_eval_failed" not in record["failure_reasons"]
        ):
            record["failure_reasons"].append("incomplete_case")
        record["failed"] = bool(record["failure_reasons"])
        record["failure_reasons"] = ";".join(record["failure_reasons"])
    return records, summary


def percentile(values: list[Union[int, float]], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return float(ordered[index])


def build_stats(records: list[dict], summary: dict) -> dict:
    first_tokens = [
        int(record["first_token_ms"])
        for record in records
        if record["first_token_ms"] != ""
    ]
    totals = [
        int(record["total_ms"])
        for record in records
        if record["total_ms"] != ""
    ]
    reasons: dict[str, int] = {}
    for record in records:
        for reason in filter(None, str(record["failure_reasons"]).split(";")):
            reasons[reason] = reasons.get(reason, 0) + 1

    return {
        "cases": len(records),
        "stream_completed": len(first_tokens),
        "failures": sum(1 for record in records if record["failed"]),
        "first_token_lt_800": sum(1 for value in first_tokens if value < 800),
        "first_token_lt_2000": sum(1 for value in first_tokens if value < 2000),
        "first_token_ge_2000": sum(1 for value in first_tokens if value >= 2000),
        "first_token_avg": round(statistics.mean(first_tokens), 2)
        if first_tokens
        else 0,
        "first_token_min": min(first_tokens) if first_tokens else 0,
        "first_token_p50": percentile(first_tokens, 0.5),
        "first_token_p90": percentile(first_tokens, 0.9),
        "first_token_max": max(first_tokens) if first_tokens else 0,
        "total_avg": round(statistics.mean(totals), 2) if totals else 0,
        "total_p90": percentile(totals, 0.9),
        "total_max": max(totals) if totals else 0,
        "failure_reasons": reasons,
        "summary": summary,
    }


def write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "case_id",
        "failed",
        "failure_reasons",
        "first_token_ms",
        "total_ms",
        "phase1_seconds",
        "score",
        "request_error",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field, "") for field in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze exam evaluation logs.")
    parser.add_argument("log_file", type=Path)
    parser.add_argument("--cases-csv", type=Path)
    parser.add_argument("--stats-json", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records, summary = parse_log(args.log_file)
    stats = build_stats(records, summary)

    if args.cases_csv:
        write_csv(args.cases_csv, records)
    if args.stats_json:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    json.dump(stats, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
