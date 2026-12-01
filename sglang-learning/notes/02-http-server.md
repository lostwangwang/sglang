## http_server.py

# 第一阶段：跟踪 HTTP 请求（20分钟）

> python/sglang/srt/entrypoints/http_server.py

```python
# 1. debug
SGLANG_USE_MLX=1 python -m sglang.launch_server \
    --model Qwen/Qwen3-0.6B \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph \
    --host 0.0.0.0
# 2. 发送请求
curl http://localhost:30000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen3-0.6B",
        "messages": [
            {"role": "user", "content": "你好"}
        ],
        "max_tokens": 8,
        "temperature": 0,
        "stream": false
    }'
```

### request 处理流程

1. `http_server.py.handle_request` 处理 HTTP 请求，解析 JSON 数据，构造 `Request` 对象。
2. `serving_chat.OpenAIServingChat`的`_convert_to_internal_request`和`_handle_non_streaming_request`方法将 OpenAI 风格的请求转换为内部请求。
