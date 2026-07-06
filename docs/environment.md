# Environment Baseline

This document freezes the baseline used by MiniKV-VLM experiments.

## Frozen Source Baseline

The vLLM source repository under `proj/` is the baseline for future experiments:

- Repository: `/share/home/wangzixu/liudinghao/gushuo/proj/vllm`
- Remote: `https://github.com/vllm-project/vllm.git`
- Branch: `main`
- Commit: `17e787a7792bacb22c7cdbf49d884317c2e9d3b5`
- Describe: `v0.19.1rc0-216-g17e787a`
- Commit title: `fix(kimi_k25): resolve media_placeholder_token_id from tokenizer (#39344)`
- Status at freeze time: clean

All source-level modifications should start from this commit. If a new scheduler or
instrumentation patch is added, record the derived branch name and commit in the
experiment log.

## Runtime Environment

Use the existing conda environment on compute nodes:

- Environment path: `/share/home/wangzixu/miniconda3/envs/qwen-vl`
- Python: `3.10.16`
- vLLM package: `0.19.0`
- PyTorch: `2.10.0+cu128`
- Transformers: `4.57.6`
- Tokenizers: `0.22.2`
- NumPy: `2.1.2`
- Pillow: `11.0.0`
- qwen-vl-utils: installed, version metadata unavailable

GPU baseline checked on `gpu11`:

- GPU: `NVIDIA A800 80GB PCIe`
- Driver: `550.54.14`
- Memory: `81920 MiB` per GPU

Important: the current `qwen-vl` environment imports vLLM from:

```text
/share/home/wangzixu/miniconda3/envs/qwen-vl/lib/python3.10/site-packages/vllm/__init__.py
```

It does not currently import directly from `/share/home/wangzixu/liudinghao/gushuo/proj/vllm`.
Before modifying vLLM internals, switch the runtime to the frozen source tree, for example
with an editable install or an equivalent source-based launch method, and record the exact
command used.

## Model Baseline

Use Qwen2.5-VL-7B-Instruct as the baseline model:

```text
/share/home/wangzixu/liudinghao/gushuo/models/Qwen2.5-VL-7B-Instruct
```

This path is a symlink to the local ModelScope cache and has already been smoke-tested
with vLLM on `gpu11`.

## Cluster Entry

Do not directly SSH into compute nodes for experiments. Enter from `super-mu01` through
Slurm. Example for the currently allocated `gpu11` job:

```bash
ssh -tt super-mu01 "srun --jobid=26576 --overlap -w gpu11 --pty bash"
```

For local requests to a vLLM server, avoid broken proxy settings:

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
curl --noproxy '*' http://127.0.0.1:8011/v1/models
```

For dataset downloads on the login node, proxy `127.0.0.1:8886` may be used when it is
actually listening on `mu01`.

## Workload Baseline

Raw sampled data:

- `data/raw/sharegpt_sample.jsonl`: 1000 ShareGPT text conversations
- `data/raw/visionarena_chat_sample.jsonl`: 200 VisionArena-Chat VLM conversations

Converted workloads:

- `data/workloads/text_1000.jsonl`
- `data/workloads/vlm_200.jsonl`
- `data/workloads/mixed_1000t_200v.jsonl`
- `data/workloads/mixed_80t_20v.jsonl`
- `data/workloads/mixed_50t_50v.jsonl`

The original workload includes very long text prompts, with the maximum prompt length
near 930k characters. Do not use it for first-pass single-A800 benchmarking.

Use the capped workload for the first benchmark phase:

- `data/workloads_capped_8k/text_capped_8k.jsonl`
- `data/workloads_capped_8k/vlm_capped_8k.jsonl`
- `data/workloads_capped_8k/mixed_1000t_200v_capped_8k.jsonl`
- `data/workloads_capped_8k/mixed_80t_20v_capped_8k.jsonl`
- `data/workloads_capped_8k/mixed_50t_50v_capped_8k.jsonl`

The current `prompt_length` field is character count, not tokenizer token count.
Before reporting final numbers, add a Qwen2.5-VL tokenizer pass and record prompt tokens.

## Minimal Rebuild Spec

The repository includes `environment.yaml` as a lightweight dependency target. It is not
a byte-for-byte export of the existing cluster environment. For official experiment logs,
record:

- vLLM source commit
- Python environment path
- `python -m pip freeze`
- vLLM import path
- model path
- workload file
- vLLM server command
- GPU node and Slurm job id
