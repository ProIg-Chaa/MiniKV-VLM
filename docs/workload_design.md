# Workload Design

Initial workload families:

- W1: text-only short prompt
- W2: text-only long prompt
- W3: single-image VLM request
- W4: multi-image VLM request
- W5: 80% text + 20% VLM
- W6: 50% text + 50% VLM
- W7: 20% text + 80% VLM

Each request record should include:

- request_id
- request_type: text or vlm
- arrival_time
- prompt_length
- image_count
- expected_output_length
- start_time
- first_token_time
- end_time
- success or failure

Controlled variables must be explicit for every experiment: model, backend, concurrency or arrival rate, output length, prompt length, image count, server config, warmup policy, and random seed if applicable.
