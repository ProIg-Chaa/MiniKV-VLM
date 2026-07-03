# System Design Notes

Initial architecture:

```text
workload generator
  -> async benchmark client
  -> scheduler/router
  -> vLLM or SGLang OpenAI-compatible endpoint
  -> JSONL/CSV traces
  -> plotting and reports
```

The scheduler should be implemented in front of the backend first. This keeps the first version framework-independent and makes policy comparison easier.

Internal backend instrumentation can be added later after the black-box benchmark is stable.
