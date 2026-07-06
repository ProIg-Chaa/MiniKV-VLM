from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import queue
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def image_to_data_url(path: str, mime_type: str | None = None) -> str:
    p = Path(path)
    guessed = mimetypes.guess_type(str(p))[0]
    media_type = mime_type or guessed or "image/png"
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{data}"


def build_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    messages = [dict(msg) for msg in record.get("messages", [])]
    if record.get("request_type") != "vlm":
        return messages

    images = record.get("images") or []
    if not images:
        return messages

    first_user = None
    for idx, msg in enumerate(messages):
        if msg.get("role") == "user":
            first_user = idx
            break
    if first_user is None:
        first_user = 0
        messages.insert(0, {"role": "user", "content": ""})

    original = messages[first_user].get("content", "")
    content: list[dict[str, Any]] = []
    for image in images:
        local_path = image.get("local_path")
        if not local_path:
            continue
        content.append({
            "type": "image_url",
            "image_url": {
                "url": image_to_data_url(local_path, image.get("mime_type")),
            },
        })
    placeholder = "<|vision_start|><|image_pad|><|vision_end|>"
    content.append({"type": "text", "text": f"{placeholder}\n{original}"})
    messages[first_user]["content"] = content
    return messages


def parse_sse_line(line: bytes) -> dict[str, Any] | None:
    text = line.decode("utf-8", errors="replace").strip()
    if not text.startswith("data:"):
        return None
    data = text[5:].strip()
    if not data or data == "[DONE]":
        return None
    return json.loads(data)


def request_stream(
    base_url: str,
    model: str,
    record: dict[str, Any],
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> dict[str, Any]:
    request_id = record["request_id"]
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": build_messages(record),
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "request_id": request_id,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    send_time = time.time()
    token_times: list[float] = []
    chunks: list[str] = []
    output_chars = 0
    error = None
    status = None
    response_id = None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw_line in resp:
                event = parse_sse_line(raw_line)
                if event is None:
                    continue
                response_id = response_id or event.get("id")
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if isinstance(content, str) and content:
                    now = time.time()
                    if not token_times:
                        token_times.append(now)
                    else:
                        token_times.append(now)
                    chunks.append(content)
                    output_chars += len(content)
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:2000]
        except Exception:
            detail = ""
        status = exc.code
        error = f"HTTPError: {exc}; body={detail}"
    except Exception as exc:
        error = f"{exc.__class__.__name__}: {exc}"

    end_time = time.time()
    inter_token_latencies = [
        token_times[i] - token_times[i - 1] for i in range(1, len(token_times))
    ]
    first_token_time = token_times[0] if token_times else None
    return {
        "request_id": request_id,
        "server_response_id": response_id,
        "request_type": record.get("request_type"),
        "source": record.get("source"),
        "source_id": record.get("source_id"),
        "success": error is None and first_token_time is not None,
        "error": error,
        "http_status": status,
        "send_time": send_time,
        "first_token_time": first_token_time,
        "end_time": end_time,
        "ttft": (first_token_time - send_time) if first_token_time else None,
        "e2e_latency": end_time - send_time,
        "output_chunks": len(token_times),
        "output_chars": output_chars,
        "itl_mean": statistics.mean(inter_token_latencies)
        if inter_token_latencies
        else None,
        "itl_values": inter_token_latencies,
        "prompt_length": record.get("prompt_length"),
        "image_count": record.get("image_count", 0),
        "expected_output_length": record.get("expected_output_length"),
    }


def gpu_sampler(out_path: Path, stop: threading.Event, interval: float = 1.0) -> None:
    import subprocess

    out_path.parent.mkdir(parents=True, exist_ok=True)
    query = "timestamp,index,name,memory.used,memory.total,utilization.gpu"
    cmd = [
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ]
    with out_path.open("a", encoding="utf-8") as f:
        while not stop.is_set():
            ts = time.time()
            try:
                output = subprocess.check_output(cmd, text=True, timeout=5)
                for line in output.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 6:
                        f.write(json.dumps({
                            "sample_time": ts,
                            "timestamp": parts[0],
                            "gpu_index": parts[1],
                            "name": parts[2],
                            "memory_used_mb": float(parts[3]),
                            "memory_total_mb": float(parts[4]),
                            "gpu_utilization_pct": float(parts[5]),
                        }) + "\n")
                f.flush()
            except Exception as exc:
                f.write(json.dumps({"sample_time": ts, "error": str(exc)}) + "\n")
                f.flush()
            stop.wait(interval)


def run_workload(
    workload: Path,
    output: Path,
    base_url: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    temperature: float,
    timeout: float,
    limit: int | None,
    gpu_metrics: Path | None,
) -> list[dict[str, Any]]:
    rows = read_jsonl(workload, limit)
    output.parent.mkdir(parents=True, exist_ok=True)

    stop = threading.Event()
    sampler_thread = None
    if gpu_metrics is not None:
        sampler_thread = threading.Thread(
            target=gpu_sampler, args=(gpu_metrics, stop), daemon=True
        )
        sampler_thread.start()

    results: list[dict[str, Any]] = []
    result_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(
                request_stream,
                base_url,
                model,
                row,
                max_tokens,
                temperature,
                timeout,
            )
            for row in rows
        ]
        with output.open("w", encoding="utf-8") as f:
            for fut in as_completed(futures):
                item = fut.result()
                result_queue.put(item)
                results.append(item)
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()

    stop.set()
    if sampler_thread is not None:
        sampler_thread.join(timeout=5)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8011")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gpu-metrics", type=Path)
    args = parser.parse_args()

    run_workload(
        workload=args.workload,
        output=args.output,
        base_url=args.base_url,
        model=args.model,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout=args.timeout,
        limit=args.limit,
        gpu_metrics=args.gpu_metrics,
    )


if __name__ == "__main__":
    main()
