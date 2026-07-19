# Engine face-off: qwen-infer vs vLLM vs SGLang on the same RTX 2080 Ti

Same host (region-42 S3), same model (Qwen2.5-0.5B-Instruct fp16), same
workload files as the scored suites, same chat template, greedy,
ignore-EOS, median of 3 timed repeats. torch 2.11.0+cu130 for both
engines (vLLM's install upgraded the env; ours runs unmodified on it).

| workload                | ours (ttft-final) | vLLM 0.25.1     | vLLM + prefix cache |
|-------------------------|-------------------|-----------------|---------------------|
| decode bs=4, 128 tok    | 735.9 tok/s       | **1223.9 tok/s**| 1218.2 tok/s        |
| ttft bs=1, 1 tok (avg)  | **22.7 ms**       | 25.8 ms         | 26.8 ms             |
| ttft bs=1, 1 tok (p95)  | **23.6 ms**       | 53.4 ms         | 53.9 ms             |
| serving 12 reqs, 96 tok | **1238.5 tok/s** (0.923s) | 1198.4 tok/s (0.954s) | 1181.3 tok/s (0.968s) |

SGLang 0.5.15: does not run on this GPU at all -- scheduler dies with
`KeyError: 'sm_75'` (its device-capability enum starts at Ampere,
matching flashinfer's sm_80+ requirement). Not a configuration issue.

Reading of the numbers:
- vLLM wins raw decode throughput by 1.66x: years of tuned kernels and
  fused ops beat our Triton kernel + CUDA-graph stack at batch GEMM-
  bound decode.
- Ours wins first-token latency (1.15x on avg, 2.3x on p95): at
  max_new=1 vLLM's per-request scheduling overhead dominates a 0.5B
  prefill, while our warm path is radix-cache hit + graph-lean
  pipeline. vLLM's own prefix caching does not close this (its
  overhead is host-side, not compute).
- Serving stream is a statistical tie with a slight edge to ours: at
  12 concurrent small requests, engine overhead matters as much as
  kernel quality.
- Context for the benchmark scores: the harness's recorded vLLM
  "teacher" baseline decodes ~5x slower than live vLLM 0.25.1 on the
  same card -- the reference was captured with an older vLLM/config,
  so scored "speedups vs reference" are not speedups vs today's vLLM.
