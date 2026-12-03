# Tokenizer Manager

tokenizer_manager.py是从server_chat.py中进入的。

```python
 async def _handle_non_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> ChatCompletionResponse | ErrorResponse | Response:
        """Handle non-streaming chat completion request"""
        wire = self.chat_wire.new_response(request, created=int(time.time()))
        # tokenizer_manager的入口
        response = await self._chat_completion_response(
            adapted_request, request, raw_request, wire=wire
        )
```

搜索代码

```shell
rg -F 'ret = await self.tokenizer_manager.generate_request('
```

> sglang/python/sglang/srt/managers/tokenizer_manager.py

| ---学习顺序-- | --函数或搜索关键词--          | --主要作用--            |
| ------------- | ----------------------------- | ----------------------- |
| 1             | generate_request              | 请求处理入口            |
| 2             | normalize_batch_and_arguments | 请求参数规范化          |
| 3             | \_tokenize_one_request        | 单个请求的 Tokenization |
| 4             | \_send_one_request            | 向 Scheduler 发送请求   |
| 5             | \_wait_one_response           | 等待推理结果            |
| 6             | handle_loop                   | 接收和处理返回结果      |

## 任务:

1.  输入预处理: Tokenization
2.  请求状态管理: Request State
3.  请求参数检查: Validation
4.  异步并发管理: Asyncio
5.  请求发送:ZeroMQ
6.  结果接收: Response Handing

初始化过程中我们知道 Engine 下有三个部分——TokenizerManger、Detokenizer、Scheduler。

## 问题:

1. GenerateReqInput 进入 Tokenizer Manager 后发生了什么？
2. 前面已经生成了 input_ids，这里还会重复分词吗？
3. 每个 Request 的唯一 ID 是如何生成和管理的？
4. SGLang 如何保存每个请求的运行状态？
5. Tokenizer Manager 如何通过 ZeroMQ 将请求发送给 Scheduler？
6. 发送请求后，如何异步等待模型生成结果？

## 初始化

1. TokenizerManager的位置是在`python/sglang/srt/managers/tokenizer_manager.py`。
2. 在`engine.py`中初始化TokenizerManager。

```python
def init_tokenizer_manager(
    server_args: ServerArgs,
    port_args: PortArgs,
    TokenizerManagerClass: Optional[TokenizerManager] = None,
) -> Tuple[TokenizerManager, TemplateManager]:
    # Launch tokenizer process
    TokenizerManagerClass = TokenizerManagerClass or TokenizerManager
    tokenizer_manager = TokenizerManagerClass(server_args, port_args)
```

### TokenizerManager处理推理请求的核心入口

- 负责从接收内部请求

```python
async def generate_request(self, obj, request=None):
    """
    初始化请求 → 处理请求 → 发送请求 → 等待结果 → 返回结果。
    """
    # 1. 初始化后台处理循环
    self.auto_create_handle_loop()

    # 2. 规范化请求参数
    obj.normalize_batch_and_arguments()

    # 3. 初始化请求状态
    self._init_req_state(obj, request)

    # 4. 对请求进行 Tokenization
    tokenized_obj = await self._tokenize_one_request(obj)

    # 5. 将请求发送给 Scheduler
    await self._send_one_request(tokenized_obj)

    # 6. 等待并返回推理结果
    async for response in self._wait_one_response(...):
        yield response
```

### \_init_req_state

### \_tokenizer_one_request
