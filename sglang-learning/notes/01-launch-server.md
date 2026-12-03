# Day 01 — SGLang 服务启动

## 1. 今天要解决的问题

SGLang 如何从命令行启动推理服务？

## 2. 涉及的源码文件

- python/sglang/launch_server.py
- python/sglang/srt/server_args.py
- entrypoints/http_server.py
- entrypoints/openai/serving_chat.py
- managers/tokenizer_manager.py
- python/sglang/srt/entrypoints/http_server.py

## 3. 核心函数及其作用

### 3.1 输入命令:

```shell
curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [
      {"role": "user", "content": "用一句话介绍一下你自己。"}
    ],
    "max_tokens": 512
  }'
```

### 3.2 返回结果的参数:

| ---字段---              | ---实际结果--- | ---含义---             |
| ----------------------- | -------------- | ---------------------- |
| ---prompt_tokens---     | 13             | 输入 Token 数量        |
| ---completion_tokens--- | 255            | 模型生成的 Token 数量  |
| ---total_tokens---      | 268            | 输入与输出 Token 总和  |
| ---finish_reason---     | stop           | 模型触发停止条件       |
| ---reasoning_content--- | null           | 思考内容没有被单独解析 |
| ---matched_stop---      | 151645         | 匹配到的停止 Token ID  |

问题:
你可以带着几个问题去阅读源码：

- 为什么一句中文问题经过 Tokenizer 后变成了 13 个 Token？
- 为什么模型生成了 255 个 Token 就停止了，而不是 512 个？
- 为什么 <escape><think></escape> 内容出现在 content 中？
- SGLang 是在哪里统计 Token 数量的？
- 模型每生成一个 Token，Scheduler 都做了什么？

## 4. 源码调用链

client-curl->http_server->serving_chat->tokenizer_manager->scheduler->model runner->sampling->Detokenizer Manager->return json response

- http_server:(path: entrypoints/http_server.py)---解析 HTTP 请求
- serving_chat:(path: entrypoints/openai/serving_chat.py)---解析 messages、应用 Chat Template
- tokenizer_manager:(path: managers/tokenizer_manager.py)---将 messages 转换为 Token ID
- scheduler:(path: python/sglang/srt/scheduler.py)---调度模型推理
- model runner:(path: python/sglang/srt/model_runner.py)---调用模型进行推理
- sampling:(path: python/sglang/srt/sampling.py)---根据模型输出的 logits 采样生成 Token ID
- Detokenizer Manager:(path: managers/tokenizer_manager.py)---将生成的 Token
- json response:(path: entrypoints/http_server.py)---将生成的 Token 转换为文本，返回 HTTP 响应

### 5.1 Step 1: 请求入口

> python/sglang/srt/entrypoints/http_server.py

```shell
rg -n '/v1/chat/completions' python/sglang
```

```python
@app.post("/v1/chat/completions", dependencies=[Depends(validate_json_request)])
async def openai_v1_chat_completions(
    request: ChatCompletionRequest, # 解析后的请求体, 自动Pydantic校验，对应OpenAI ChatCompletion入参
    raw_request: Request # FastAPI原生原始Request对象，可以拿到header、ip、连接状态等底层信息
):
    """OpenAI-compatible chat completion endpoint."""
    return model_json_response(
        # 从app全局状态拿到openai_serving_chat实例，调用handle_request处理对话请求
        # await: 异步等待handle_request返回结果，返回结果是一个字典，包含OpenAI兼容的响应数据
        await raw_request.app.state.openai_serving_chat.handle_request(
            request, raw_request
        )
    ) # 将handle_request返回的结果包装成标准JSON响应返回给调用方
```

### 5.2 Step 2: 找到OpenAI Chat 请求的数据结构

> 重点阅读 ChatCompletionRequest

```shell
rg -n 'class ChatCompletionRequest' python/sglang
```

```python
class ChatCompletionRequest(PDRoutingFields):
    # 请求字段
    messages: List[ChatCompletionMessageParam]
    model: str = Field(
        default=DEFAULT_MODEL_NAME,
        description="Model name. Supports LoRA adapters via 'base-model:adapter-name' syntax.",
    )
    response_format: Optional[Union[ResponseFormat, StructuralTagResponseFormat]] = None
    tools: Optional[List[Tool]] = Field(default=None, examples=[None])
    reasoning_effort: ReasoningEffortType = Field(
        default=None,
        description="Constrains effort on reasoning for reasoning models. "
        "Accepts string levels ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'ultra', 'max') or a "
        "float in [0.0, 0.99] for fine-grained control. "
        "'none' disables reasoning entirely, 'low' is the least effort, 'high' is the most effort. "
        "Reducing reasoning effort can result in faster responses and fewer tokens used on reasoning "
        "in a response. 'none' defaults thinking and enable_thinking to false in "
        "chat_template_kwargs (unless explicitly overridden). Not supported in the harmony path."
        "'max' is an sglang extension to the OpenAI schema for "
        "models that expose a maximum-effort tier above 'high'; models that don't "
        "support it treat it the same as 'high'.",
    )
    thinking: Optional[Any] = Field(
        default=None,
        description="Thinking config such as {'type': 'adaptive'}. 'type' "
        "(enabled, disabled, adaptive) sets the thinking toggle and 'effort' takes "
        "precedence over reasoning_effort; templates that define a thinking mode "
        "also read the dict itself.",
    )
    # 有效输出长度
    max_completion_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        description="The maximum number of completion tokens for a chat completion request, "
        "including visible output tokens and reasoning tokens. Input tokens are not included. ",
    )
    # 核心出口，决定请求如何变成后端采样参数，以及工具调用约束与输出格式冲突时如何处理。
    to_sampling_params
```

### 5.3 Step 3: 找到Chat Template的处理过程

```shell
python/sglang/srt/entrypoints/openai/serving_chat.py

rg -n 'apply_chat_template|tokenizer_manager|GenerateReqInput' \
    python/sglang/srt/entrypoints/openai/
```

思考问题: 你传入的是 messages 列表，但 Qwen3 实际接收的是 Token IDs，那么中间发生了什么？

## 6. 实验(通过实验学习，而不只是看代码)

### 6.1 实验 1：限制生成长度

```bash
curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 10,
    "temperature": 0
  }'
```

- 观察completion_tokens 和 finish_reason，理解生成长度限制是如何生效的。

### 6.2 实验2: 流式输出

```bash
curl -N http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 64,
    "stream": true
  }'
```

观察模型如何逐步返回生成结果。

后续阅读源码时，你就可以带着这个问题：为什么设置 stream=true 后，不需要等待全部 Token 生成完毕才返回？

### 6.3 关闭Qwen3思考模式

```bash
curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "你好"}],
    "chat_template_kwargs": {
        "enable_thinking": false
    },
    "max_tokens": 128
  }'
```

对比开启和关闭思考模式后的输出 Token 数量。

该参数是否生效取决于你的 SGLang 版本和 Chat Template 实现，也正好可以作为源码阅读的问题。

### 6.4 创建一个 test_concurrent.py，放在你自己的学习目录中。

```python

import requests
import time
from concurrent.futures import ThreadPoolExecutor

URL = "http://localhost:30000/v1/chat/completions"

def send_request(i):
    start = time.perf_counter()

    response = requests.post(
        URL,
        json={
            "model": "Qwen/Qwen3-0.6B",
            "messages": [
                {"role": "user", "content": f"介绍一下数字 {i}"}
            ],
            "max_tokens": 64,
            "temperature": 0
        },
        timeout=120
    )

    response.raise_for_status()
    result = response.json()

    print(
        f"Request {i}: "
        f"{time.perf_counter() - start:.2f}s, "
        f"tokens={result['usage']['completion_tokens']}"
    )

for concurrency in [1, 2, 4, 8]:
    print(f"\nConcurrency: {concurrency}")

    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(send_request, range(concurrency)))

    print(f"Total time: {time.perf_counter() - start:.2f}s")

```

## 6. 涉及的基础知识

## 7. 目前还不理解的问题

## 8. 后续需要通过 GPU 验证的内容

引用:
https://zhuanlan.zhihu.com/p/17186885141
https://zhuanlan.zhihu.com/p/18285771025
https://zhuanlan.zhihu.com/p/1890082781461207006
