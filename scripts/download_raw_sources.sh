#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p data/raw_sources logs

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export NO_PROXY="*"
export no_proxy="*"

download() {
  local url="$1"
  local out="$2"
  echo "== download =="
  echo "url=$url"
  echo "out=$out"
  curl -4 --noproxy "*" -L \
    --connect-timeout 30 \
    --retry 20 \
    --retry-delay 5 \
    -C - \
    -o "$out" \
    "$url"
  ls -lh "$out"
}

download \
  "https://hf-mirror.com/datasets/RyokoAI/ShareGPT52K/resolve/main/old/sg_52k.json" \
  "data/raw_sources/sharegpt52k_sg_52k.json"

download \
  "https://hf-mirror.com/datasets/lmarena-ai/VisionArena-Chat/resolve/main/data/train-00000-of-00043.parquet" \
  "data/raw_sources/visionarena_train_00000_of_00043.parquet"

echo "== done =="
du -sh data/raw_sources
