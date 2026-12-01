## Scheduler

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
