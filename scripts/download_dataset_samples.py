#!/usr/bin/env python3
"""Download small ShareGPT and VisionArena-Chat samples for MiniKV-VLM.

This intentionally samples a small prefix from streaming datasets instead of
downloading full datasets. It also clears proxy-related environment variables
inside the process so local cluster proxy settings do not affect downloads.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
from typing import Any

# These must be set before importing datasets/huggingface_hub; otherwise the
# hub client may cache the default https://huggingface.co endpoint.
for _key in [
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "all_proxy",
]:
    os.environ.pop(_key, None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("NO_PROXY", "*")
os.environ.setdefault("no_proxy", "*")

from datasets import load_dataset  # noqa: E402
from PIL import Image  # noqa: E402


DEFAULT_SHAREGPT_DATASET = "RyokoAI/ShareGPT52K"
DEFAULT_VISION_DATASET = "lmarena-ai/VisionArena-Chat"


def disable_proxies(endpoint: str) -> None:
    for key in [
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "all_proxy",
    ]:
        os.environ.pop(key, None)
    os.environ["HF_ENDPOINT"] = endpoint
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def compact_value(value: Any, max_chars: int = 2000) -> Any:
    if isinstance(value, str):
        return value[:max_chars]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [compact_value(v, max_chars=max_chars) for v in value[:20]]
    if isinstance(value, dict):
        return {str(k): compact_value(v, max_chars=max_chars) for k, v in value.items()}
    return str(type(value).__name__)


def extract_sharegpt_messages(example: dict[str, Any]) -> list[dict[str, str]]:
    # Common ShareGPT schemas include either "conversations" with from/value or
    # messages-like lists. Keep this permissive so alternative ShareGPT datasets
    # can be swapped in later.
    raw = (
        example.get("conversations")
        or example.get("conversation")
        or example.get("messages")
        or example.get("chat")
        or []
    )
    messages: list[dict[str, str]] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            role = item.get("from") or item.get("role") or item.get("speaker") or ""
            text = item.get("value") or item.get("content") or item.get("text") or ""
            if text:
                role = str(role).lower()
                if role in {"human", "user"}:
                    norm_role = "user"
                elif role in {"gpt", "assistant", "bot"}:
                    norm_role = "assistant"
                else:
                    norm_role = role or "unknown"
                messages.append({"role": norm_role, "content": str(text)})
    return messages


def first_user_prompt(messages: list[dict[str, str]]) -> str:
    for message in messages:
        if message.get("role") == "user" and message.get("content"):
            return message["content"]
    return messages[0]["content"] if messages else ""


def sample_sharegpt(dataset_name: str, split: str, limit: int) -> list[dict[str, Any]]:
    ds = load_dataset(dataset_name, split=split, streaming=True)
    rows: list[dict[str, Any]] = []
    for idx, example in enumerate(ds):
        messages = extract_sharegpt_messages(example)
        prompt = first_user_prompt(messages)
        if not prompt:
            continue
        rows.append(
            {
                "sample_id": f"sharegpt-{len(rows):06d}",
                "source_dataset": dataset_name,
                "request_type": "text",
                "prompt": prompt,
                "messages": messages[:8],
                "num_messages": len(messages),
                "prompt_chars": len(prompt),
                "raw_keys": sorted(example.keys()),
            }
        )
        if len(rows) >= limit:
            break
    return rows


def save_image_obj(image_obj: Any, path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(image_obj, Image.Image):
        image_obj.save(path)
        return True

    if isinstance(image_obj, bytes):
        path.write_bytes(image_obj)
        return True

    if isinstance(image_obj, dict):
        if image_obj.get("bytes"):
            path.write_bytes(image_obj["bytes"])
            return True
        if image_obj.get("path"):
            src = Path(str(image_obj["path"]))
            if src.exists():
                path.write_bytes(src.read_bytes())
                return True
        if image_obj.get("base64"):
            path.write_bytes(base64.b64decode(image_obj["base64"]))
            return True

    return False


def image_size(path: Path) -> tuple[int | None, int | None]:
    try:
        with Image.open(path) as img:
            return img.size
    except Exception:
        return None, None


def extract_vision_prompt(conversation: Any) -> str:
    if isinstance(conversation, list):
        for turn_group in conversation:
            turns = turn_group if isinstance(turn_group, list) else [turn_group]
            for turn in turns:
                if not isinstance(turn, dict):
                    continue
                role = str(turn.get("role", "")).lower()
                content = turn.get("content")
                if role in {"user", "human"} and content:
                    return str(content)
    return ""


def sample_visionarena(
    dataset_name: str,
    split: str,
    limit: int,
    image_dir: Path,
) -> list[dict[str, Any]]:
    ds = load_dataset(dataset_name, split=split, streaming=True)
    rows: list[dict[str, Any]] = []
    seen = 0
    for example in ds:
        seen += 1
        images = example.get("images") or []
        if not isinstance(images, list):
            images = [images]
        if not images:
            continue

        sample_id = f"visionarena-{len(rows):06d}"
        saved_paths: list[str] = []
        sizes: list[list[int | None]] = []
        for image_idx, image_obj in enumerate(images[:4]):
            out = image_dir / f"{sample_id}_img{image_idx}.jpg"
            if save_image_obj(image_obj, out):
                w, h = image_size(out)
                saved_paths.append(str(out))
                sizes.append([w, h])

        if not saved_paths:
            # Keep a compact raw row for schema debugging, but skip it for
            # benchmark use because vLLM needs a local image file.
            continue

        conversation = example.get("conversation")
        prompt = extract_vision_prompt(conversation) or "Describe the image briefly."
        rows.append(
            {
                "sample_id": sample_id,
                "source_dataset": dataset_name,
                "request_type": "vlm",
                "prompt": prompt,
                "image_paths": saved_paths,
                "image_sizes": sizes,
                "image_count": len(saved_paths),
                "conversation_id": example.get("conversation_id"),
                "model": example.get("model"),
                "num_turns": example.get("num_turns"),
                "language": example.get("language"),
                "categories": compact_value(example.get("categories")),
                "raw_keys": sorted(example.keys()),
            }
        )
        if len(rows) >= limit:
            break

    if len(rows) < limit:
        print(
            f"warning: requested {limit} VisionArena rows, got {len(rows)} "
            f"after scanning {seen} examples",
            flush=True,
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    parser.add_argument("--sharegpt-dataset", default=DEFAULT_SHAREGPT_DATASET)
    parser.add_argument("--vision-dataset", default=DEFAULT_VISION_DATASET)
    parser.add_argument("--split", default="train")
    parser.add_argument("--sharegpt-limit", type=int, default=1000)
    parser.add_argument("--vision-limit", type=int, default=200)
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()

    disable_proxies(args.hf_endpoint)

    out_dir = Path(args.output_dir)
    image_dir = out_dir / "visionarena_images"

    print("Downloading ShareGPT sample...", flush=True)
    share_rows = sample_sharegpt(args.sharegpt_dataset, args.split, args.sharegpt_limit)
    share_path = out_dir / "sharegpt_sample.jsonl"
    write_jsonl(share_path, share_rows)
    print(f"Wrote {len(share_rows)} ShareGPT rows to {share_path}", flush=True)

    print("Downloading VisionArena-Chat sample...", flush=True)
    vision_rows = sample_visionarena(
        args.vision_dataset, args.split, args.vision_limit, image_dir
    )
    vision_path = out_dir / "visionarena_chat_sample.jsonl"
    write_jsonl(vision_path, vision_rows)
    print(f"Wrote {len(vision_rows)} VisionArena rows to {vision_path}", flush=True)

    manifest = {
        "hf_endpoint": args.hf_endpoint,
        "sharegpt_dataset": args.sharegpt_dataset,
        "vision_dataset": args.vision_dataset,
        "split": args.split,
        "sharegpt_rows": len(share_rows),
        "vision_rows": len(vision_rows),
        "sharegpt_path": str(share_path),
        "vision_path": str(vision_path),
        "vision_image_dir": str(image_dir),
    }
    manifest_path = out_dir / "sample_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
