from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def percentile(values: list[float], q: float) -> float | None:
    values = sorted(v for v in values if v is not None and math.isfinite(v))
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def safe_avg(values: list[float]) -> float | None:
    values = [v for v in values if v is not None and math.isfinite(v)]
    return sum(values) / len(values) if values else None


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    success = [r for r in rows if r.get("success")]
    failed = [r for r in rows if not r.get("success")]
    ttft = [r.get("ttft") for r in success if r.get("ttft") is not None]
    e2e = [r.get("e2e_latency") for r in success if r.get("e2e_latency") is not None]
    itl = [r.get("itl_mean") for r in success if r.get("itl_mean") is not None]
    output_chunks = [r.get("output_chunks", 0) for r in success]
    output_chars = [r.get("output_chars", 0) for r in success]
    start = min((r.get("send_time") for r in rows if r.get("send_time")), default=None)
    end = max((r.get("end_time") for r in rows if r.get("end_time")), default=None)
    wall = (end - start) if start is not None and end is not None else None
    return {
        "count": len(rows),
        "success": len(success),
        "failed": len(failed),
        "success_rate": len(success) / len(rows) if rows else 0.0,
        "wall_time_sec": wall,
        "request_throughput_rps": len(success) / wall if wall and wall > 0 else None,
        "output_chunks_per_sec": sum(output_chunks) / wall if wall and wall > 0 else None,
        "output_chars_per_sec": sum(output_chars) / wall if wall and wall > 0 else None,
        "ttft": stats(ttft),
        "e2e_latency": stats(e2e),
        "itl_mean": stats(itl),
        "output_chunks_avg": safe_avg(output_chunks),
        "output_chars_avg": safe_avg(output_chars),
        "error_types": error_types(failed),
    }


def stats(values: list[float]) -> dict[str, float | None]:
    return {
        "avg": safe_avg(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def error_types(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        err = row.get("error") or "unknown"
        counts[str(err).split(":", 1)[0]] += 1
    return dict(sorted(counts.items()))


def join_server_metrics(
    client_rows: list[dict[str, Any]], server_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_id = {r.get("request_id"): r for r in server_rows}
    joined = []
    for row in client_rows:
        item = dict(row)
        server = by_id.get(row.get("request_id"))
        if server:
            item["server"] = server
            for key in [
                "queued_time",
                "prefill_time",
                "decode_time",
                "inference_time",
                "prompt_tokens",
                "completion_tokens",
            ]:
                item[key] = server.get(key)
        joined.append(item)
    return joined


def summarize_server(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(rows),
        "queued_time": stats([r.get("queued_time") for r in rows if r.get("queued_time") is not None]),
        "prefill_time": stats([r.get("prefill_time") for r in rows if r.get("prefill_time") is not None]),
        "decode_time": stats([r.get("decode_time") for r in rows if r.get("decode_time") is not None]),
        "inference_time": stats([r.get("inference_time") for r in rows if r.get("inference_time") is not None]),
        "prompt_tokens": stats([r.get("prompt_tokens") for r in rows if r.get("prompt_tokens") is not None]),
        "completion_tokens": stats([r.get("completion_tokens") for r in rows if r.get("completion_tokens") is not None]),
    }


def summarize_trace(client_trace: Path, server_trace: Path | None = None) -> dict[str, Any]:
    client_rows = read_jsonl(client_trace)
    raw_server_rows = read_jsonl(server_trace) if server_trace else []
    client_ids = {row.get("request_id") for row in client_rows}
    response_ids = {row.get("server_response_id") for row in client_rows}
    join_ids = client_ids | response_ids
    server_rows = [row for row in raw_server_rows if row.get("request_id") in join_ids]
    joined = join_server_metrics(client_rows, server_rows) if server_rows else client_rows
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in joined:
        by_type[row.get("request_type", "unknown")].append(row)
    server_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if server_rows:
        client_type = {}
        for row in client_rows:
            request_type = row.get("request_type")
            client_type[row.get("request_id")] = request_type
            client_type[row.get("server_response_id")] = request_type
        for row in server_rows:
            server_by_type[client_type.get(row.get("request_id"), "unknown")].append(row)
    return {
        "client_trace": str(client_trace),
        "server_trace": str(server_trace) if server_trace else None,
        "overall": summarize_group(joined),
        "by_request_type": {k: summarize_group(v) for k, v in sorted(by_type.items())},
        "server_overall": summarize_server(server_rows) if server_rows else None,
        "server_by_request_type": {
            k: summarize_server(v) for k, v in sorted(server_by_type.items())
        } if server_rows else None,
    }


def write_report(path: Path, title: str, summary: dict[str, Any]) -> None:
    lines = [f"# {title}", ""]
    overall = summary["overall"]
    lines += [
        "## Overall",
        "",
        f"- requests: {overall['count']}",
        f"- success_rate: {overall['success_rate']:.4f}",
        f"- throughput_rps: {fmt(overall['request_throughput_rps'])}",
        f"- TTFT p50/p95/p99: {fmt_path(overall, 'ttft')}",
        f"- E2E p50/p95/p99: {fmt_path(overall, 'e2e_latency')}",
        "",
        "## By Request Type",
        "",
    ]
    for request_type, data in summary["by_request_type"].items():
        lines += [
            f"### {request_type}",
            "",
            f"- requests: {data['count']}",
            f"- success_rate: {data['success_rate']:.4f}",
            f"- throughput_rps: {fmt(data['request_throughput_rps'])}",
            f"- TTFT p50/p95/p99: {fmt_path(data, 'ttft')}",
            f"- ITL p50/p95/p99: {fmt_path(data, 'itl_mean')}",
            f"- E2E p50/p95/p99: {fmt_path(data, 'e2e_latency')}",
            "",
        ]
    server = summary.get("server_by_request_type")
    if server:
        lines += ["## Server Timing", ""]
        for request_type, data in server.items():
            lines += [
                f"### {request_type}",
                "",
                f"- queue p50/p95/p99: {fmt_path(data, 'queued_time')}",
                f"- prefill p50/p95/p99: {fmt_path(data, 'prefill_time')}",
                f"- decode p50/p95/p99: {fmt_path(data, 'decode_time')}",
                "",
            ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(value: Any) -> str:
    return "null" if value is None else f"{float(value):.6f}"


def fmt_path(data: dict[str, Any], key: str) -> str:
    s = data.get(key) or {}
    return f"{fmt(s.get('p50'))} / {fmt(s.get('p95'))} / {fmt(s.get('p99'))}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-trace", type=Path, required=True)
    parser.add_argument("--server-trace", type=Path)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--title", default="MiniKV-VLM Benchmark")
    args = parser.parse_args()

    summary = summarize_trace(args.client_trace, args.server_trace)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        write_report(args.report, args.title, summary)


if __name__ == "__main__":
    main()
