#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path


PROXY = "http://127.0.0.1:8886"
VISION_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=lmarena-ai/VisionArena-Chat"
    "&config=default&split=train&offset={offset}&length={length}"
)


def configure_proxy() -> None:
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ[key] = PROXY


def parse_sharegpt_prefix(path: Path, limit: int) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    decoder = json.JSONDecoder()
    pos = text.find("[")
    if pos < 0:
        raise ValueError(f"{path} does not look like a JSON array")
    pos += 1

    rows = []
    while len(rows) < limit:
        match = re.search(r"\S", text[pos:])
        if not match:
            break
        pos += match.start()
        if text[pos] == "]":
            break
        if text[pos] == ",":
            pos += 1
            continue
        try:
            item, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        rows.append(item)
        pos = end
    return rows


def normalize_sharegpt(item: dict) -> dict:
    turns = []
    for turn in item.get("conversations", []):
        role = turn.get("from", "")
        if role == "human":
            role = "user"
        elif role in ("gpt", "assistant"):
            role = "assistant"
        turns.append({"role": role, "content": turn.get("value", "")})
    return {
        "source": "RyokoAI/ShareGPT52K",
        "request_type": "text",
        "id": item.get("id"),
        "messages": turns,
    }


def fetch_json(url: str, retries: int = 5) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "MiniKV-VLM dataset sampler"})
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_error = exc
            if attempt == retries:
                break
            time.sleep(min(2 ** attempt, 20))
    raise last_error


def normalize_vision_row(row: dict) -> dict:
    value = row.get("row", row)
    images = value.get("images") or []
    conversation = value.get("conversation") or []
    return {
        "source": "lmarena-ai/VisionArena-Chat",
        "request_type": "vlm",
        "conversation_id": value.get("conversation_id"),
        "model": value.get("model"),
        "language": value.get("language"),
        "images": images,
        "conversation": conversation,
    }


def download_vision(limit: int, page_size: int) -> list[dict]:
    rows = []
    offset = 0
    while len(rows) < limit:
        length = min(page_size, limit - len(rows))
        payload = fetch_json(VISION_ROWS_URL.format(offset=offset, length=length))
        page_rows = payload.get("rows") or []
        if not page_rows:
            break
        rows.extend(normalize_vision_row(row) for row in page_rows)
        offset += len(page_rows)
    return rows[:limit]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sharegpt-prefix", type=Path, default=Path("data/raw_sources/sharegpt52k_head_4mb.json.part"))
    parser.add_argument("--sharegpt-limit", type=int, default=32)
    parser.add_argument("--vision-limit", type=int, default=16)
    parser.add_argument("--vision-page-size", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    configure_proxy()
    sharegpt = [normalize_sharegpt(item) for item in parse_sharegpt_prefix(args.sharegpt_prefix, args.sharegpt_limit)]
    vision = download_vision(args.vision_limit, args.vision_page_size)

    write_jsonl(args.out_dir / "sharegpt_sample.jsonl", sharegpt)
    write_jsonl(args.out_dir / "visionarena_chat_sample.jsonl", vision)

    print(json.dumps({
        "sharegpt": len(sharegpt),
        "visionarena": len(vision),
        "sharegpt_out": str(args.out_dir / "sharegpt_sample.jsonl"),
        "visionarena_out": str(args.out_dir / "visionarena_chat_sample.jsonl"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
