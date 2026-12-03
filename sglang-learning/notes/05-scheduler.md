## Scheduler

Scheduler的结构位于`python/sglang/srt/managers/scheduler.py`, 是sglang调度的核心。

| 顺序 | 函数或搜索关键词        | 学习内容              |
| ---- | ----------------------- | --------------------- |
| 1    | event_loop_normal       | 调度器主循环          |
| 2    | recv_requests           | 如何接收请求          |
| 3    | process_input_requests  | 如何处理输入请求      |
| 4    | handle_generate_request | 如何构建内部 Req 对象 |
| 5    | waiting_queue           | 等待队列管理          |
| 6    | get_next_batch_to_run   | 如何选择下一个 Batch  |
| 7    | get_new_batch_prefill   | Prefill 调度          |
| 8    | update_running_batch    | Decode Batch 更新     |
| 9    | run_batch               | 执行推理              |
| 10   | process_batch_result    | 处理推理结果          |

### 源码解析

```python
def _dispatch_event_loop_once(scheduler: Scheduler):

    # 重置两个调度功能开关
    # 因为 PD 角色切换可能导致同一个 Scheduler 使用不同的循环
    scheduler.enable_continuous_input_polling = False
    scheduler.enable_skip_finishing_decode = False

    # 获取当前 PD 分离模式
    disaggregation_mode: DisaggregationMode = scheduler.disaggregation_mode

    # 1. 普通部署：Prefill 和 Decode 不分离
    if disaggregation_mode == DisaggregationMode.NULL:

        # 使用流水线并行（Pipeline Parallelism）
        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp()

        # MLX 后端的重叠调度
        elif scheduler.enable_overlap_mlx:
            scheduler.event_loop_overlap_mlx()

        # 通用重叠调度
        elif scheduler.enable_overlap:
            scheduler.event_loop_overlap()

        # 普通调度，不使用 Overlap
        else:
            scheduler.event_loop_normal()

    # 2. PD 分离：当前 Scheduler 专门负责 Prefill
    elif disaggregation_mode == DisaggregationMode.PREFILL:

        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp_disagg_prefill()
        elif scheduler.enable_overlap:
            scheduler.event_loop_overlap_disagg_prefill()
        else:
            scheduler.event_loop_normal_disagg_prefill()

    # 3. PD 分离：当前 Scheduler 专门负责 Decode
    elif disaggregation_mode == DisaggregationMode.DECODE:

        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp_disagg_decode()
        elif scheduler.enable_overlap:
            scheduler.event_loop_overlap_disagg_decode()
        else:
            scheduler.event_loop_normal_disagg_decode()
```
