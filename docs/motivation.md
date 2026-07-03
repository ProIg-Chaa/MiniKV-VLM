# Motivation

MiniKV-VLM focuses on a concrete serving question:

> When text-only and image-heavy VLM requests share one serving backend, how do VLM requests affect latency, throughput, and memory behavior, and can scheduling reduce harmful interference?

The project should stay grounded in measured behavior. Each theoretical topic should answer a project question, and each experiment should expose a concrete system mechanism or uncertainty.

## Non-goals

- Do not claim a complete production PD disaggregation system on one GPU.
- Do not optimize CUDA kernels.
- Do not present average latency alone as evidence.
- Do not hide text/VLM trade-offs behind aggregate metrics.
