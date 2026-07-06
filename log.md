# MiniKV-VLM Local Work Log

Updated: 2026-07-06

This file keeps high-value project context so future work can resume without chat history.

## Environment And Paths

- Project root: `/share/home/wangzixu/liudinghao/gushuo/proj/MiniKV-VLM`
- Frozen vLLM source: `/share/home/wangzixu/liudinghao/gushuo/proj/vllm`
- Frozen vLLM commit: `17e787a7792bacb22c7cdbf49d884317c2e9d3b5`
- Runtime conda env: `/share/home/wangzixu/miniconda3/envs/qwen-vl`
- Baseline model: `/share/home/wangzixu/liudinghao/gushuo/models/Qwen2.5-VL-7B-Instruct`
- Default server port: `8011`
- Current compute-node entry pattern: `ssh -tt super-mu01 "srun --jobid=26576 --overlap -w gpu11 --pty bash"`

## Current Workloads

Raw sampled data:

- `data/raw/sharegpt_sample.jsonl`: 1000 text conversations
- `data/raw/visionarena_chat_sample.jsonl`: 200 VLM conversations

Converted first-pass workloads:

- `data/workloads_capped_8k/text_capped_8k.jsonl`
- `data/workloads_capped_8k/vlm_capped_8k.jsonl`
- `data/workloads_capped_8k/mixed_1000t_200v_capped_8k.jsonl`
- `data/workloads_capped_8k/mixed_80t_20v_capped_8k.jsonl`
- `data/workloads_capped_8k/mixed_50t_50v_capped_8k.jsonl`

The uncapped workload contains outlier prompts near 930k characters and should not be
used in the first single-A800 baseline.

## First Baseline Experiment

Goal:

- Compare text-only and VLM latency/throughput under matched conditions.
- Split slowdowns into TTFT, ITL, queueing, prefill, and decode.
- Check whether mixed workloads cause text or VLM starvation.

Default matrix:

- isolated text, isolated VLM
- mixed 1000:200, mixed 80:20, mixed 50:50
- concurrency: 1, 2, 4, 8
- max output tokens: 128
- temperature: 0.0

Output convention follows the LEAD repository style:

- `output/experiments/<timestamp>/text_vlm_baseline/experiment_config.json`
- `run_command.sh`
- `server.log`
- `traces/*.client.jsonl`
- `traces/server_requests.jsonl`
- `metrics/*.gpu.jsonl`
- `*.summary.json`
- `*.report.md`
- `summary.json`
- `report.md`

## Important Implementation Notes

- Client-side benchmark code lives under `minikv/benchmark/`.
- Experiment runner: `scripts/run_text_vlm_baseline.py`.
- vLLM server trace is enabled by `MINIKV_VLLM_SERVER_TRACE_PATH`.
- Server trace records per-request queueing, prefill, decode, prompt tokens, and completion tokens.
- The client sends `request_id` in the OpenAI chat request body so client and server traces can join.
- The runner prepares source mode by symlinking installed vLLM wheel runtime files that are missing from `/proj/vllm/vllm/`; existing source files are not overwritten.

## Current Caveats

- The runtime initially imported vLLM from site-packages. First baseline experiments should run from the frozen `/proj/vllm` source tree.
- `prompt_length` in workload files is character count. Add tokenizer-token counting before final paper-quality reporting.
- First experiments are measurement-only. Scheduler policy changes are intentionally out of scope.

## Next Steps

1. Install or activate frozen vLLM source mode in `qwen-vl`.
2. Run smoke benchmark with 8 text + 8 VLM requests.
3. Validate client/server trace join.
4. Run the full fixed-concurrency matrix.
5. Write the first result report under `result/<date>/`.
