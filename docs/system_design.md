# 考题助手系统设计文档

更新时间：2026-07-06

本文档说明 `src/` 目录下当前版本考题助手服务的系统设计、接口协议、推理链路、调试方式和已知问题。文档面向工程交接、实验复盘、平台沟通和后续迭代维护。

## 1. 系统目标

本服务实现考题助手榜单要求的 SUT 推理接口。输入是一张拍题图片，输出是流式 NDJSON。调用方累积所有 `text` 字段后，应得到一个 JSON 文本：

```json
{
  "answer": "B",
  "solution": "## 考点总结/核心思路\n...\n\n## 解题步骤\n...",
  "ref_samples": "同类题：...\n答案：..."
}
```

当前系统使用 Qwen3.5 视觉语言模型，底层由 vLLM 提供 OpenAI-compatible 服务。业务服务使用 FastAPI 实现。

当前主链路是 Answer Harness 架构：

1. 读取并预处理上传图片。
2. 让 VLM 直接读图，输出结构化 `submit_answer`，或请求确定性工具。
3. 如果模型请求工具，服务端执行本地工具。
4. 对最终答案做 verifier 校验和规范化。
5. 先流式返回 `answer`。
6. 后置携带同一张图片和清洗后的 `answer_context` 生成 `solution` 和 `ref_samples`。

当前设计优先保证答案稳定性和可诊断性，而不是极致首字延迟。因此真正的答案 chunk 会在 answer harness 完成后才返回。

## 2. 运行进程模型

容器入口：

- `src/start.sh`

容器启动后会同时拉起两个子进程：

- vLLM OpenAI-compatible server：`src/scripts/start_vllm.sh`
- FastAPI 服务：`src/scripts/start_api.sh`

进程结构：

```text
/app/start.sh
  ├─ scripts/start_vllm.sh  -> vllm serve /model on 0.0.0.0:8000
  └─ scripts/start_api.sh   -> uvicorn app.main:app on 0.0.0.0:80
```

如果 vLLM 或 API 任意一个子进程退出，`start.sh` 会清理另一个进程并退出。

### 2.1 vLLM 启动

`src/scripts/start_vllm.sh` 当前启动参数：

```bash
vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name "$MODEL_NAME" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}" \
  --max-model-len "${MAX_MODEL_LEN:-8192}" \
  --max-num-seqs "${MAX_NUM_SEQS:-1}" \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 1}'
```

关键点：

- `MODEL_PATH` 默认是 `/model`。
- `MODEL_NAME` 默认等于 `MODEL_PATH`。
- `MAX_NUM_SEQS=1` 用于降低并发带来的显存/内存压力。
- 已开启 vLLM prefix caching。
- 每个 prompt 限制 1 张图片。
- 不再使用 `--swap-space`，因为新版 vLLM 会报参数不兼容。
- `REASONING_PARSER` 只有在环境变量非空时才会追加。

### 2.2 API 启动

`src/scripts/start_api.sh` 启动命令：

```bash
uvicorn app.main:app \
  --app-dir "$PROJECT_ROOT" \
  --host 0.0.0.0 \
  --port 80
```

平台探活和业务访问都走容器 80 端口。

## 3. 镜像构建

Dockerfile：

- `src/Dockerfile`

当前镜像基于 vLLM base image：

```dockerfile
ARG BASE_IMAGE=vllm/vllm-openai:v0.11.2
FROM ${BASE_IMAGE}
```

镜像做的事情：

- 使用 root，保证可以绑定 80 端口并执行启动脚本。
- 设置 UTF-8、Python unbuffered 等环境变量。
- 创建 `/model`，用于平台模型挂载。
- 校验 base image 中已有依赖：`fastapi`、`httpx`、`multipart`、`PIL`、`uvicorn`。
- 复制项目代码到 `/app`。
- 给启动脚本授权。
- 暴露 80 端口。
- 默认执行 `/app/start.sh`。

典型构建命令：

```bash
docker build --network=host \
  --build-arg BASE_IMAGE=<your-vllm-base-image> \
  -t harbor-contest.4pd.io/i-huzhenyuan/darvin/exam-assistant:<tag> \
  -f src/Dockerfile src
```

## 4. 对外接口

### 4.1 探活接口

接口：

```http
GET /ready
```

实现文件：

- `src/app/main.py`

行为：

- 当 vLLM `/health` 可访问时，返回 `200`。
- 模型还没加载好时，返回 `503`。
- `/model_ready` 是 `/ready` 的别名。

成功响应示例：

```json
{"status":"ok","model_ready":true}
```

等待 vLLM 启动的最长时间由环境变量控制：

```bash
VLLM_REQUEST_WAIT_SECONDS=3600
```

### 4.2 考题生成接口

接口：

```http
POST /exam_generate
Content-Type: multipart/form-data
```

必填表单字段：

- `case_id`：题目 ID。
- `question_image`：题目图片。

响应：

- `Content-Type: application/x-ndjson`
- 每一行是一个 JSON 对象。
- 普通文本行为：`{"case_id": "...", "text": "..."}`
- 最后一行为元信息：`{"_meta": {...}}`

响应示例：

```text
{"case_id":"1","text":"{\"answer\":\"B\""}
{"case_id":"1","text":",\"solution\":\"## 考点总结/核心思路\n...\""}
{"case_id":"1","text":",\"ref_samples\":\"同类题：...\"}"}
{"_meta":{"first_token_ms":1234.567,"total_ms":4567.89}}
```

调用方累积所有 `text` 后解析最终 JSON。

### 4.3 Raw Debug 接口

接口：

```http
POST /debug/raw_generate
```

只有设置：

```bash
ENABLE_RAW_DEBUG=1
```

时才启用。否则返回 404。

该接口用于本地诊断，会返回每一步模型输出和系统中间状态：

- `harness_rounds`
- `tool_intent`
- `tool_calls`
- `tool_results`
- `submit_answer`
- `verifier_result`
- `protocol_warnings`
- `reanswer_raw_text`
- `answer_context`
- `solution_raw_text`
- `ref_raw_text`
- `parsed_result`
- `guard_reasons`

该接口仅用于本地实验，不建议在正式榜单提交中开启。

## 5. 主请求链路

主入口在：

- `src/app/main.py`

整体流程：

```text
/exam_generate
  ├─ 等待 vLLM ready
  ├─ 读取上传图片
  ├─ stream_harness_pipeline(image_bytes)
  │    ├─ run_answer_harness(image_bytes)
  │    │    ├─ 第一轮 VLM 读图答题
  │    │    ├─ 可选工具调用
  │    │    ├─ 可选工具 follow-up
  │    │    ├─ verifier 校验
  │    │    └─ 可选 reanswer 修复
  │    ├─ yield answer
  │    ├─ 读图 + answer_context 生成 solution
  │    └─ 读图 + answer_context 生成 ref_samples
  ├─ 将字段打包为 NDJSON text chunk
  ├─ parse_and_guard 检查累计 JSON
  ├─ 补齐未成功提交的字段
  └─ 输出 _meta 计时信息
```

流式输出字段顺序固定：

1. `answer`
2. `solution`
3. `ref_samples`

`main.py` 不允许后续字段越过前置字段提前输出。

## 6. Answer Harness

核心文件：

- `src/app/agent/harness.py`
- `src/app/agent/prompts.py`
- `src/app/agent/verifier.py`

Answer Harness 是当前主干答题系统，已经替代旧版 extractor/resolver 路径。

### 6.1 第一轮视觉答题

第一轮发送：

- 上传图片。
- `ANSWER_HARNESS_PROMPT`。
- answer harness 专用低随机采样参数。

模型应该返回一个顶层 JSON 对象：

```json
{
  "tool_intent": {
    "required": false,
    "reason": "none",
    "item_ids": []
  },
  "tool_calls": [],
  "submit_answer": {
    "visible_item_count": 1,
    "problem_brief": "...",
    "items": [
      {
        "id": "1",
        "answer_format": "option",
        "options": {"A": "...", "B": "...", "C": "...", "D": "..."},
        "evidence": "...",
        "answer": "B"
      }
    ],
    "answer": "B"
  }
}
```

当前 prompt 特意要求：

- 顶层必须包含 `tool_intent`，用于记录模型是否认为需要确定性工具。
- item 内部先输出 `options` 和 `evidence`，再输出 `answer`。
- 顶层 `submit_answer.answer` 放在 `items` 后面。

这样做是为了缓解模型先写错 answer，后面 evidence 推理出正确答案但无法回改的自回归问题。

`tool_intent` 与 `submit_answer` 的语义关系：

- `tool_intent.required=false`：模型应直接提交 `submit_answer`，且 `tool_calls=[]`。
- `tool_intent.required=true`：模型应请求工具，且 `submit_answer=null`。
- 运行时最终以 `tool_calls` 是否非空决定是否进入工具路径。

### 6.2 工具请求格式

如果模型认为必须使用确定性工具，应输出：

```json
{
  "tool_intent": {
    "required": true,
    "reason": "numeric_option_match",
    "item_ids": ["1"]
  },
  "tool_calls": [
    {
      "id": "t1",
      "name": "calc_and_match",
      "arguments": {
        "expr": "5 + ceil(7.5 - 3) * 1.4",
        "options": {"A": "11.3", "B": "12", "C": "13", "D": "14"}
      }
    }
  ],
  "submit_answer": null
}
```

系统不允许同一轮同时返回非空 `tool_calls` 和非空 `submit_answer`。如果模型出现这种混合状态，运行时处理规则是：

- 进入工具路径。
- 丢弃同轮 `submit_answer.answer`，因为答案必须等待工具结果。
- 保留同轮 `submit_answer` 中的非答案 inventory 信息，例如 `visible_item_count`、`problem_brief`、`items`、`options`、`answer_format`、`evidence`。
- 记录 `protocol_warnings=["dropped_submit_answer_with_tool_calls"]`，但不直接作为 fatal error。

这样可以避免模型第一轮错误答案污染最终结果，同时不浪费它已经从图像中读到的题目结构。

### 6.3 工具执行

工具实现：

- `src/app/agent/tools.py`

当前支持：

- `calc_expr(expr)`：安全四则运算。
- `fraction_expr(expr)`：分数表达式。
- `match_option(result, options)`：将计算结果匹配到 A-D 选项。
- `calc_and_match(expr, options)`：先计算，再匹配选项。
- `unit_convert(value, from_unit, to_unit)`：长度、面积、体积、质量单位换算。

安全计算器限制：

- 支持 `+ - * / ^` 和正负号。
- 支持 `abs`、`ceil`、`floor`、`round`。
- 支持百分号，如 `75%`。
- 内部尽量使用 `Fraction` 保持精度。
- 不执行任意 Python 代码。

工具结果示例：

```json
{
  "id": "t1",
  "tool": "calc_and_match",
  "ok": true,
  "result": {
    "expression": "...",
    "result": "12",
    "fraction": "12/1",
    "matched_option": "B",
    "matched_options": ["B"]
  }
}
```

### 6.4 工具 Follow-Up

如果模型请求工具，服务端会：

1. 本地执行工具。
2. 将 `previous_round` 和 `tool_results` 拼入 follow-up prompt。
3. 携带同一张图片再次请求模型。
4. 要求模型提交最终 `submit_answer`。

同一个请求内，第一轮、tool follow-up、reanswer 共用同一个图片预处理缓存。

工具 follow-up 后还会执行一次 inventory merge：

- 如果第二轮只返回最终答案，例如 `{"answer":"B"}`，但没有返回 `visible_item_count/items`，系统会从第一轮保留的 inventory 中补齐结构。
- 补齐时会把最终 answer 写回 item。
- 若工具结果包含 `computed_result`、`matched_option` 或表达式，会写入 item，用于 verifier 校验和后续 solution/ref 生成。
- 该过程会记录 `protocol_warnings=["merged_submit_inventory"]`。

示例：第一轮读图得到选项和题干，并请求 `calc_expr`；第二轮只提交 `B`。系统会保留第一轮选项和 evidence，并把工具算出的 `12` 写入 `computed_result`。

### 6.5 Verifier 校验

校验器实现：

- `src/app/agent/verifier.py`

职责：

- 检查 `submit_answer` 格式是否合法。
- 规范化最终 answer。
- 基于 `items` 聚合多题答案。
- 拦截明显不合规结果。
- 使用工具结果纠正局部选项冲突。

硬失败包括：

- 缺失 `submit_answer`。
- 客观题 answer 为空。
- 顶层 `answer` 是 list/dict/object-like 字符串。
- 缺失 `visible_item_count`。
- 多题 `items` 数量与可见题数不一致。
- 多题最终 answer 数量不一致。
- A-D 选项题答案非法。
- 判断题答案不是 `√/×`。
- answer 不在可见选项范围内。
- 工具结果与 answer 冲突且无法解决。

重要规范化逻辑：

- 单题时，`items[0].answer` 可以覆盖顶层 answer。
- 多题时，最终 answer 由 `items` 按顺序聚合。
- 示例：`1.A 2.C 3.B`、`（1）A（2）C`。
- 成功的 `calc_and_match` 或 `match_option` 可以纠正单题 answer。
- 如果 item 同时包含 `computed_result` 和 `options`，verifier 会本地执行选项匹配，可用于校验 `calc_expr` 后得到的数值答案。

verifier 输出示例：

```json
{
  "ok": true,
  "answer": "1.A 2.C 3.B",
  "corrected": true,
  "corrections": ["fixed_multi_answer_from_items"],
  "retryable": false,
  "reasons": []
}
```

### 6.6 Reanswer

如果 verifier 失败且 `retryable=true`，系统会进行一次 reanswer。

reanswer 的定位：

- 修复格式错误。
- 补齐 inventory。
- 恢复题号、题量、`answer_format`、选项、item answer。

reanswer 不应该承担完整语义二次求解，也不应该把多题修成单题。

只有当 reanswer 的 verifier 结果 `ok=true` 时，系统才采用 reanswer。

## 7. Solution 和 Ref 生成

核心文件：

- `src/app/agent/solver.py`
- `src/app/agent/prompts.py`

通过 verifier 后，系统进入两个后置文本生成阶段：

1. `solution` writer。
2. `ref_samples` generator。

这两步会携带同一张图片，并同时接收清洗后的 `answer_context`：

```json
{
  "answer_context": {
    "answer": "B",
    "visible_item_count": 1,
    "problem_brief": "...",
    "items": [...],
    "calculations": [...]
  }
}
```

同一个请求内会复用 `PreparedImageCache`：

- answer harness、tool follow-up、reanswer、solution、ref 共用同一份图片预处理和 base64 缓存。
- 后置阶段通常会看到 `vllm_image_cache_hit` 日志，而不是再次 `vllm_image_prepared`。
- 这能避免重复 PIL decode、resize、JPEG encode 和 base64 encode。

后置阶段不会接收：

- verifier 原始状态。
- raw tool calls。
- previous round。
- 原始模型输出。

这样做是为了减少 “根据 final_answer / 根据输入字段 / according to input” 这类系统状态污染。

后置阶段的约束：

- `answer_context.answer` 是已校验答案，后置阶段只能解释，不能修改 answer。
- `solution` 可以结合图片中的图形、表格、材料和 `answer_context` 写解题过程。
- `ref_samples` 可以结合图片和 `answer_context` 生成文字同类题，但不生成新图片。
- 如果后置阶段失败，不影响已经返回的 answer，只会 fallback solution/ref。

这不会影响首个有效文本 chunk 的时间，因为 `answer` 已经在 solution/ref 之前输出。但会增加：

- total latency。
- vLLM 请求次数。
- GPU/CPU 内存和吞吐压力。
- 平台总超时风险。

如果 verifier 没通过，服务直接返回 fallback solution 和 fallback ref。

fallback solution：

```text
## 考点总结/核心思路
未能完整识别题目内容。

## 解题步骤
请检查题目图片是否清晰、完整后重新提交。
```

## 8. 图片预处理

核心文件：

- `src/app/vllm_client.py`

图片处理步骤：

1. PIL 打开图片。
2. 应用 EXIF transpose。
3. 转 RGB。
4. 根据像素数和长边限制 resize。
5. JPEG 编码。
6. base64 编码为 `data:image/jpeg;base64,...`。

默认参数：

```bash
MAX_IMAGE_PIXELS=600000
MAX_IMAGE_SIDE=1280
IMAGE_JPEG_QUALITY=85
IMAGE_JPEG_OPTIMIZE=0
```

### 8.1 请求级图片缓存

`PreparedImageCache` 会在同一个请求内缓存预处理后的图片和 base64 payload。

避免重复执行：

- PIL decode。
- resize。
- JPEG encode。
- base64 encode。

收益主要体现在进入 tool follow-up 或 reanswer 的 case。单轮 case 帮助有限。

相关日志：

- `vllm_image_prepared`：首次处理某个 scale。
- `vllm_image_cache_hit`：同请求内复用已处理图片。
- `vllm_payload_built`：OpenAI-compatible payload 构建完成。

### 8.2 超长输入降尺度重试

如果 vLLM 返回 HTTP 400 且包含 `maximum model length`，视觉请求会按 scale 重试：

```text
1.0 -> 0.6 -> 0.36
```

## 9. vLLM Client

核心文件：

- `src/app/vllm_client.py`

服务调用 vLLM OpenAI-compatible `/v1/chat/completions`。

视觉请求 payload：

```json
{
  "model": "/model",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "..."},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
      ]
    }
  ],
  "stream": true
}
```

文本请求 payload：

```json
{
  "model": "/model",
  "messages": [{"role": "user", "content": "..."}],
  "stream": true
}
```

客户端消费 SSE，只读取：

```python
choices[0].delta.content
```

注意：如果模型把内容输出在 `delta.reasoning`，当前客户端会忽略。因此 `ENABLE_THINKING` 默认关闭。

## 10. 输出守卫

相关文件：

- `src/app/agent/guard.py`
- `src/app/json_guard.py`

职责：

- 解析最终累计 JSON 文本。
- 尽量从不严格 JSON 中恢复字段。
- 规范化 solution 标题。
- 提供 fallback solution/ref。
- 检测自我纠错、复读等风险。
- 在部分路径中从 solution 推断简单 A-D answer。

当前 harness 架构下，answer 正确性主要依赖 `verify_submit_answer`，最终 guard 只作为兜底。

## 11. 配置项

配置文件：

- `src/app/config.py`

### 11.1 模型与 endpoint

```bash
MODEL_PATH=/model
MODEL_NAME=/model
VLLM_URL=http://127.0.0.1:8000/v1/chat/completions
```

### 11.2 全局采样参数

```bash
MAX_TOKENS=768
TEMPERATURE=0.1
TOP_P=0.8
TOP_K=20
MIN_P=0.0
PRESENCE_PENALTY=1.5
REPETITION_PENALTY=1.0
ENABLE_THINKING=0
```

### 11.3 阶段采样参数

```bash
SOLUTION_TEMPERATURE=0.1
SOLUTION_TOP_P=0.85
REF_TEMPERATURE=1.0
REF_TOP_P=0.9
```

### 11.4 图片参数

```bash
MAX_IMAGE_PIXELS=600000
MAX_IMAGE_SIDE=1280
IMAGE_JPEG_QUALITY=85
IMAGE_JPEG_OPTIMIZE=0
```

### 11.5 Answer Harness 参数

```bash
ANSWER_HARNESS_MAX_TOKENS=1024
ANSWER_HARNESS_REANSWER_MAX_TOKENS=512
ANSWER_HARNESS_MAX_TOOL_ROUNDS=2
ANSWER_HARNESS_TEMPERATURE=0.1
ANSWER_HARNESS_TOP_P=0.8
AGENT_MAX_TOOL_REQUESTS=8
```

### 11.6 诊断参数

```bash
ENABLE_RAW_DEBUG=0
```

本地实验可设为 `1`，正式提交建议关闭。

## 12. 日志与可观测性

应用日志是普通文本，但字段结构稳定：

```text
case_id=... timing event=... elapsed_ms=...
```

关键事件：

- `request_started`
- `ready_wait_start`
- `ready_wait_done`
- `image_read_done`
- `vllm_image_prepared`
- `vllm_image_cache_hit`
- `vllm_payload_built`
- `vllm_request_start`
- `vllm_response_headers`
- `vllm_first_delta`
- `vllm_stream_completed`
- `harness_tools_done`
- `harness_done`
- `harness_answer_ready`
- `field_committed`
- `solution_done`
- `ref_done`
- `response_completed`

查看是否调用过工具：

```bash
docker logs "$CNAME" 2>&1 | grep "harness_tools_done"
```

查看工具路径是否发生过互斥修正或 inventory 合并：

```bash
docker logs "$CNAME" 2>&1 | grep "warnings="
```

查看图片缓存是否命中：

```bash
docker logs "$CNAME" 2>&1 | grep -E "vllm_image_prepared|vllm_image_cache_hit"
```

## 13. 本地测试

### 13.1 单图 curl

```bash
curl -N -X POST http://127.0.0.1:6580/exam_generate \
  -F case_id=1 \
  -F question_image=@/absolute/path/to/question.jpg
```

### 13.2 Raw Debug

需要：

```bash
ENABLE_RAW_DEBUG=1
```

命令：

```bash
curl -sS --max-time 300 -X POST http://127.0.0.1:6580/debug/raw_generate \
  -F case_id=debug_case \
  -F question_image=@/absolute/path/to/question.jpg \
| jq '{
  pipeline_mode,
  harness_rounds,
  tool_calls,
  tool_results,
  submit_answer,
  verifier_result,
  answer_context,
  parsed_result,
  guard_reasons
}'
```

### 13.3 模拟平台测评

包装脚本：

- `src/test/run_mock_eval_with_logs.sh`

示例：

```bash
DATASET=/mnt/data/i-huzhenyuan/projects/test_assist/data/eeval_vision_photo_hard \
BASE_URL=http://172.17.0.1:6580 \
CNAME=exam-assistant-qwen35 \
bash /mnt/data/i-huzhenyuan/projects/test_assist/test/run_mock_eval_with_logs.sh \
  --first-token-threshold-ms 20000 \
  --save-output-text \
  --debug-failures
```

输出文件：

- `evaluation.log`
- `eval.stdout.log`
- `container.follow.log`
- `cases.jsonl`
- `cases.csv`
- `failures.jsonl`
- `failures_debug.jsonl`
- `summary.json`

关键 summary 指标：

- `cases`
- `request_completed`
- `parse_ok`
- `failures`
- `answer_correct`
- `answer_case_exact_accuracy`
- `answer_accuracy`
- `first_text_avg`
- `first_text_p50`
- `first_text_p90`
- `total_avg`
- `failure_reasons`

## 14. 数据集假设

模拟测评脚本默认数据集目录包含：

```text
manifest.jsonl
图片文件
```

manifest 记录通常包含：

- `sample_id`
- `mode`：`single` 或 `multi`
- `image`
- `expected`
- `items`

当 `expected` 存在时，测评脚本会计算客观答案得分。

## 15. 当前已知限制

### 15.1 首字延迟

当前首个有效文本 chunk 在 answer harness 完成后才输出。若 case 进入 tool follow-up 或 reanswer，首字延迟会明显升高。

这是当前架构有意选择：避免在答案未校验前提前输出错误 answer。

后置 `solution/ref_samples` 现在会读图，但发生在 `answer` 已经流式返回之后。因此它们不影响首字延迟，只影响总耗时和资源占用。

### 15.2 工具意识不足

当前工具调用是 prompt JSON 形式，不是 vLLM native function calling。模型必须自己决定输出 `tool_calls`。

近期实验显示，许多计算类失败样本没有调用任何工具。

后续可能方向：

- 引入保守的本地 tool planner。
- 实验 vLLM native tool use。
- 对明确计算题动态加入极短工具提示。

### 15.3 工具路径状态机

当前工具路径采用互斥合同：

- 有 `tool_calls` 时，同轮 `submit_answer.answer` 不可信，会被丢弃。
- 同轮 `submit_answer` 中的题目 inventory 会被保留，用于工具 follow-up 后补齐结构。
- 如果模型第二轮只返回最终答案，系统会合并第一轮 inventory 并重新 verifier。

这能降低错误首答污染，但仍依赖第一轮 inventory 是否读对。

### 15.4 语义答案不稳定

模型可能出现 evidence 推导出 B，但 item answer 写成 C 的情况。当前 prompt 已将 evidence 放在 answer 前，顶层 answer 放在 items 后，以降低该类自回归错误，但这仍是实验性控制。

### 15.5 多题语义准确率

通过 `visible_item_count` 和 item 聚合，多题 inventory 稳定性已有改善。但每个子题的语义判断仍依赖模型能力。

### 15.6 图形题和几何题解释质量

几何题、图形题、图表题对视觉上下文要求更高。当前后置阶段已经改为读图，并同时保留 `answer_context`，因此比纯文本后置更适合解释图形关系。

仍然存在的边界：

- 后置阶段不能更改已返回 answer。
- 如果第一阶段 answer 本身错误，solution 仍会被约束围绕错误 answer 解释。
- 读图会增加总耗时和资源压力，平台资源紧张时需要用 `AGENT_FINAL_MAX_TOKENS`、`AGENT_REF_MAX_TOKENS` 和图像尺寸参数控制峰值。

### 15.7 Debug 是二次采样

`/debug/raw_generate` 会重新发起一次请求。如果它是在 `/exam_generate` 失败后调用，并不一定复现原始请求的模型输出。

如果需要精确诊断，应在原始 `/exam_generate` 请求中记录 raw trace。

### 15.8 平台内存

Qwen3.5-9B + vLLM 对 Pod 内存要求明显高于普通 FastAPI 服务。`exit code 137 / OOMKilled` 通常表示容器 cgroup 内存超限，不一定是 Python 代码异常。

## 16. 推荐排查清单

### 16.1 错题排查

1. 对同一图片调用 `/debug/raw_generate`。
2. 查看 `harness_rounds[0].raw_text`。
3. 查看 `tool_calls` 是否非空。
4. 查看 `tool_results` 是否成功。
5. 查看 `submit_answer.items`。
6. 查看 `verifier_result.ok / reasons / corrections`。
7. 检查 item evidence 是否与 item answer 冲突。
8. 检查 `answer_context.answer` 是否与 `submit_answer.answer` 不一致。
9. 查看 `solution_raw_text` 是否出现系统状态污染。
10. 与正常 `/exam_generate` 输出对比，但要记住 debug 是二次生成。

### 16.2 高延迟排查

1. 看 `ready_wait_done`。
2. 看 `image_read_done`。
3. 看 `vllm_image_prepared`。
4. 看 `vllm_first_delta`。
5. 看是否进入 `tool_followup` 或 `reanswer`。
6. 看 vLLM 日志中的 queue、throughput、KV cache、MM cache。

### 16.3 工具调用排查

1. 搜索应用日志 `harness_tools_done`。
2. 查看 debug 输出中的 `tool_calls`。
3. 查看 debug 输出中的 `tool_results`。
4. 查看 `verifier_result.corrections` 是否包含工具纠正。

## 17. 文件地图

核心服务：

- `src/app/main.py`：FastAPI endpoint 和 NDJSON 流式输出。
- `src/app/config.py`：环境变量配置。
- `src/app/vllm_client.py`：vLLM client、图片预处理、SSE 解析。
- `src/app/stream_utils.py`：NDJSON 打包。
- `src/app/answer_norm.py`：答案规范化。

Agent：

- `src/app/agent/harness.py`：answer harness 状态机。
- `src/app/agent/prompts.py`：answer/follow-up/retry/solution/ref prompts。
- `src/app/agent/verifier.py`：答案校验与确定性聚合。
- `src/app/agent/tools.py`：确定性计算、单位换算、选项匹配工具。
- `src/app/agent/solver.py`：answer/solution/ref 总流程。
- `src/app/agent/guard.py`：最终解析与风险守卫。
- `src/app/json_guard.py`：JSON 恢复与 fallback。

启动与镜像：

- `src/start.sh`：同时拉起 vLLM 和 API。
- `src/scripts/start_vllm.sh`：vLLM 启动脚本。
- `src/scripts/start_api.sh`：API 启动脚本。
- `src/Dockerfile`：运行镜像。

测试：

- `src/scripts/test_curl.sh`：单图 curl 测试。
- `src/test/run_mock_eval_with_logs.sh`：本地模拟测评包装脚本。
- `src/test/mock_platform_eval.py`：平台式流式测评脚本。

数据和日志工具：

- `src/scripts/extract_parse_failures.py`
- `src/scripts/analyze_evaluation_log.py`
- `data/build_eeval_vision_only.py`
- `data/build_mdk12_vision_only.py`
- `data/build_single_image_dataset.py`
