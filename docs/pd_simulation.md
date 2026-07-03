# PD Simulation Plan

The PD part starts as trace-based simulation.

Input trace fields:

- request_id
- arrival_time
- request_type
- prompt_len
- image_count
- output_len
- observed_ttft
- observed_tpot
- estimated_prefill_time
- estimated_decode_time

Simulated modes:

- unified serving
- 1P1D
- 2P1D
- 1P2D

The main question is when reduced prefill/decode interference is larger than KV-transfer and coordination overhead.
