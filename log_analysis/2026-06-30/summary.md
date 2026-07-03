# 2026-06-30 log analysis

## Files

- evaluation-5efcbb54c97743cd9581bd8aca0efced-gp624.log
- evaluation-8ac141341d7318b73e52ee71e8a35c0e-h5bcr.log
- inference-5efcbb54c97743cd9581bd8aca0efced-7cf8666b58-zcbj8.log
- inference-a3fe7396f5941c7cabc4d9ffe210d312-65d99c779d-bgktq.log

## Evaluation 5efc

- Cases: 120
- Stream completed: 120
- Phase1 failures: 78
- First token <800ms: 2
- First token <2000ms: 47
- First token >=2000ms: 73
- First token avg/p50/p90/max: 3961.26 / 2237 / 7791 / 30040 ms
- Total avg/p90/max: 16296.56 / 30884 / 67110 ms
- Failure reasons: first_token>=2000ms 73, objective_score_zero 5
- Objective answer accuracy: 42/116 = 36.21%
- Zero-score cases: 7, 10, 29, 81, 107
- Slowest first-token cases: 57:30040, 54:23375, 51:22060, 98:20787, 73:16372, 104:13335, 27:12342, 35:10886, 55:9982, 52:9236
- One evaluator-side scoring timeout occurred at case 30: cloud.phanthy.com returned 504, then retry succeeded. This is not an /exam_generate timeout.

## Evaluation 8ac

- Cases present in this log: 20, case_id 121-140
- Stream completed: 17
- Phase1 failures: 20
- First token <800ms: 0
- First token <2000ms: 0
- First token >=2000ms: 17
- First token avg/p50/p90/max: 6296.82 / 5006 / 7332 / 20406 ms
- Total avg/p90/max: 11963.12 / 15273 / 24919 ms
- Failure reasons: first_token>=2000ms 17, dns_resolution 2, stream_eval_failed 2, incomplete_case 1
- Request error cases: 130, 131. Both failed with Temporary failure in name resolution for the inference service host.
- Incomplete case: 140. The evaluation log ends after starting this case.

## Inference

- inference-5efc parse failures: 3 entries, case_ids 59, 59, 92
- inference-a3fe parse failures: 24 entries, case_ids 124, 128, 129, 131, 135, 136, 141, 148, 151, 154, 158, 159, 160, 164, 165, 166, 166, 168, 172, 173, 179, 185, 186, 194
- No `timing event` instrumentation exists in these inference logs.
- Both inference logs show vLLM launched with enable_prefix_caching=True and gpu_memory_utilization=0.85.
- Prefix cache hit is high, but MM cache hit is near zero:
  - inference-5efc: prefix last/max 72.9%/75.0%, MM last/max 0.8%/1.7%
  - inference-a3fe: prefix last/max 75.4%/78.4%, MM last/max 0.0%/0.0%

## Interpretation

- The dominant evaluation failure in 5efc is first-token threshold failure, not request failure.
- 8ac is not a complete evaluation log and has platform/service DNS failures for case 130 and 131.
- The parse failures are mostly caused by repetitive self-correction text such as "不对", "重新检查", and repeated calculations, causing JSON truncation or unclosed fields.
- The high prefix-cache hit rate indicates fixed text prompt reuse already works. The low MM cache hit rate means each new image still pays the multimodal processing cost.
