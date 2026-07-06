#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import random
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


PROXY = "http://127.0.0.1:8886"


def configure_proxy(enabled: bool) -> None:
    if not enabled:
        return
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ[key] = PROXY


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_messages(messages: list[dict]) -> list[dict]:
    cleaned = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str) or not content.strip():
            continue
        cleaned.append({"role": role, "content": content.strip()})

    while cleaned and cleaned[-1]["role"] != "user":
        cleaned.pop()
    return cleaned


def flatten_vision_conversation(conversation: list) -> list[dict]:
    messages = []
    for group in conversation:
        if isinstance(group, dict):
            candidates = [group]
        elif isinstance(group, list):
            candidates = group
        else:
            continue
        for msg in candidates:
            role = msg.get("role")
            content = msg.get("content")
            if role in {"user", "assistant", "system"} and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content.strip()})
    return clean_messages(messages)


def prompt_length(messages: list[dict]) -> int:
    return sum(len(str(msg.get("content", ""))) for msg in messages)


def extension_from_url(url: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}:
        return suffix
    return ".png"


def download_file(url: str, path: Path, retries: int = 5) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "MiniKV-VLM workload converter"})
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                path.write_bytes(resp.read())
            return
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(2 ** attempt, 20))
    raise last_error


def make_text_records(rows: list[dict], limit: int, expected_output_length: int) -> list[dict]:
    records = []
    for row in rows:
        if len(records) >= limit:
            break
        messages = clean_messages(row.get("messages") or [])
        if not messages:
            continue
        request_id = f"text-{len(records):06d}"
        records.append({
            "request_id": request_id,
            "request_type": "text",
            "source": row.get("source", "unknown"),
            "source_id": row.get("id"),
            "arrival_time": 0.0,
            "prompt_length": prompt_length(messages),
            "image_count": 0,
            "expected_output_length": expected_output_length,
            "messages": messages,
            "images": [],
            "metadata": {
                "raw_turns": len(row.get("messages") or []),
            },
        })
    return records


def make_vlm_records(rows: list[dict], limit: int, image_dir: Path, expected_output_length: int, download_images: bool) -> list[dict]:
    records = []
    for row in rows:
        if len(records) >= limit:
            break
        raw_images = row.get("images") or []
        messages = flatten_vision_conversation(row.get("conversation") or [])
        if not raw_images or not messages:
            continue

        source_id = row.get("conversation_id") or f"vision-{len(records):06d}"
        image_records = []
        for idx, image in enumerate(raw_images[:1]):
            src = image.get("src") if isinstance(image, dict) else None
            if not src:
                continue
            ext = extension_from_url(src)
            local_path = image_dir / f"{source_id}_{idx}{ext}"
            if download_images:
                download_file(src, local_path)
            image_records.append({
                "source_url": src,
                "local_path": str(local_path),
                "width": image.get("width"),
                "height": image.get("height"),
                "mime_type": mimetypes.guess_type(str(local_path))[0] or "image/png",
            })

        if not image_records:
            continue

        request_id = f"vlm-{len(records):06d}"
        records.append({
            "request_id": request_id,
            "request_type": "vlm",
            "source": row.get("source", "unknown"),
            "source_id": source_id,
            "arrival_time": 0.0,
            "prompt_length": prompt_length(messages),
            "image_count": len(image_records),
            "expected_output_length": expected_output_length,
            "messages": messages,
            "images": image_records,
            "metadata": {
                "model": row.get("model"),
                "language": row.get("language"),
                "raw_turns": sum(len(g) if isinstance(g, list) else 1 for g in (row.get("conversation") or [])),
            },
        })
    return records


def make_mixed(text: list[dict], vlm: list[dict], text_ratio: float, total: int, seed: int, name: str) -> list[dict]:
    rng = random.Random(seed)
    text_pool = text[:]
    vlm_pool = vlm[:]
    rng.shuffle(text_pool)
    rng.shuffle(vlm_pool)

    text_count = min(len(text_pool), int(round(total * text_ratio)))
    vlm_count = min(len(vlm_pool), total - text_count)
    if text_count + vlm_count < total:
        text_count = min(len(text_pool), total - vlm_count)

    rows = text_pool[:text_count] + vlm_pool[:vlm_count]
    rng.shuffle(rows)
    mixed = []
    for idx, row in enumerate(rows):
        item = dict(row)
        item["request_id"] = f"{name}-{idx:06d}"
        item["arrival_time"] = 0.0
        mixed.append(item)
    return mixed


def summarize(rows: list[dict]) -> dict:
    text = sum(1 for row in rows if row["request_type"] == "text")
    vlm = sum(1 for row in rows if row["request_type"] == "vlm")
    prompt_lengths = [row["prompt_length"] for row in rows]
    return {
        "total": len(rows),
        "text": text,
        "vlm": vlm,
        "prompt_length_min": min(prompt_lengths) if prompt_lengths else 0,
        "prompt_length_max": max(prompt_lengths) if prompt_lengths else 0,
        "prompt_length_avg": round(sum(prompt_lengths) / len(prompt_lengths), 2) if prompt_lengths else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sharegpt", type=Path, default=Path("data/raw/sharegpt_sample.jsonl"))
    parser.add_argument("--visionarena", type=Path, default=Path("data/raw/visionarena_chat_sample.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/workloads"))
    parser.add_argument("--image-dir", type=Path, default=Path("data/workloads/images/visionarena"))
    parser.add_argument("--text-limit", type=int, default=1000)
    parser.add_argument("--vlm-limit", type=int, default=200)
    parser.add_argument("--expected-output-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument("--skip-image-download", action="store_true")
    args = parser.parse_args()

    configure_proxy(not args.no_proxy)

    text_rows = read_jsonl(args.sharegpt)
    vlm_rows = read_jsonl(args.visionarena)
    text_records = make_text_records(text_rows, args.text_limit, args.expected_output_length)
    vlm_records = make_vlm_records(
        vlm_rows,
        args.vlm_limit,
        args.image_dir,
        args.expected_output_length,
        not args.skip_image_download,
    )

    outputs = {
        "text_1000.jsonl": text_records,
        "vlm_200.jsonl": vlm_records,
        "mixed_1000t_200v.jsonl": make_mixed(text_records, vlm_records, 1000 / 1200, 1200, args.seed, "mixed-1000t-200v"),
        "mixed_80t_20v.jsonl": make_mixed(text_records, vlm_records, 0.8, min(1000, len(text_records) + len(vlm_records)), args.seed + 1, "mixed-80t-20v"),
        "mixed_50t_50v.jsonl": make_mixed(text_records, vlm_records, 0.5, min(400, len(text_records) + len(vlm_records)), args.seed + 2, "mixed-50t-50v"),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": args.seed,
        "expected_output_length": args.expected_output_length,
        "files": {},
    }
    for filename, rows in outputs.items():
        path = args.out_dir / filename
        write_jsonl(path, rows)
        manifest["files"][filename] = summarize(rows)

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
