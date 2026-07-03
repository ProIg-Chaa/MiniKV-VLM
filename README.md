# MiniKV-VLM

VLM-aware scheduling and Prefill/Decode disaggregation analysis for mixed LLM/VLM serving.

## Motivation

This project studies mixed LLM/VLM serving on a single A100 GPU. The main question is how image-heavy VLM requests interfere with text-only requests, especially on TTFT, TPOT, throughput, p95/p99 latency, and GPU/KV-cache pressure.

The core goal is not to build a full production serving stack from scratch. The goal is to build a reproducible experimental platform around vLLM/SGLang, collect trustworthy serving traces, implement simple and explainable scheduling policies, and analyze when Prefill/Decode disaggregation may help.

## Research Questions

1. How do VLM requests affect text-only TTFT and tail latency under mixed workloads?
2. Does the impact mainly come from prefill cost, KV-cache pressure, batching behavior, image preprocessing, or a combination of them?
3. Can VLM-aware scheduling reduce text-only tail latency without hiding the cost in VLM starvation?
4. Which workloads are likely to benefit from Prefill/Decode disaggregation, and when does KV-transfer overhead cancel the benefit?

## Planned System

```text
client / workload generator
  -> router / scheduler
  -> vLLM or SGLang backend
  -> prefill
  -> KV cache
  -> decode
  -> streamed tokens
```

## Initial Policies

- FIFO baseline
- Text/VLM separate queue
- Shortest-Prefill-First
- VLM-aware budget scheduling

## Metrics

- TTFT: time to first token
- TPOT: time per output token
- ITL: inter-token latency
- E2E latency
- p50 / p95 / p99 latency
- requests/s and tokens/s
- success/failure rate
- GPU memory and approximate KV-cache pressure
- starvation and per-request waiting time

## Hardware Scope

Primary environment: single A100 GPU on `gpu11`.

This setting is suitable for benchmark, scheduler, and trace generation. Real multi-GPU PD disaggregation is out of scope for the core project; the PD part starts from trace-based simulation and may include a single-GPU pseudo-PD demo only as an interface experiment.

## Repository Layout

```text
MiniKV-VLM/
  configs/          experiment and server configs
  docs/             project notes, design docs, reading notes
  examples/         sample requests and minimal demos
  figures/          generated plots for reports
  minikv/           Python package: workload, benchmark, scheduler, metrics
  results/          raw experiment outputs, JSONL/CSV traces
  scripts/          launch and utility scripts
  tests/            focused tests for local logic
```

## Current Status

Repository initialized. The first milestone is to verify the remote environment, choose a small VLM backend, and run text-only plus image requests with streaming timing.
