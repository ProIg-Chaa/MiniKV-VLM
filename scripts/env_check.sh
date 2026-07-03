#!/usr/bin/env bash
set -euo pipefail

echo "== Host =="
hostname
date

echo "== Python =="
which python || true
python --version || true

echo "== GPU =="
nvidia-smi || true

echo "== Packages =="
python - <<'PY' || true
import importlib.util
for name in ["torch", "vllm", "sglang", "transformers", "openai", "aiohttp", "fastapi"]:
    spec = importlib.util.find_spec(name)
    print(f"{name}: {'FOUND' if spec else 'missing'}")
PY
