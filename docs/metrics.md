# Metrics

## Latency

- TTFT: time from client send to first streamed token.
- TPOT: decode-phase time per output token. Define the exact formula per experiment.
- ITL: inter-token latency for streaming responses.
- E2E latency: time from client send to request completion.
- p50 / p95 / p99: report separately for text-only and VLM requests.

## Throughput

- requests/s
- output tokens/s
- total tokens/s, when prompt token counts are reliable

## Reliability

- success rate
- failure rate
- timeout rate
- invalid response rate

## Resource Signals

- GPU memory snapshots
- approximate KV-cache pressure
- queue waiting time
- scheduler waiting time
- starvation indicators

Aggregate metrics are not enough. Always split text-only and VLM request metrics when evaluating scheduling policies.
