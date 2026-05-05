# Cloud Message-Driven Agent Platform (MVP)
这是一个可运行的云端消息驱动 Agent 平台最小实现，覆盖如下链路：

用户/系统消息 → Webhook/API Gateway → Message Router → Task Queue → Agent Orchestrator → LLM Adapter（可替换自定义模型）→ Tool Executor → 状态存储/日志/回调通知

## 功能概览
- Webhook 接收消息并创建任务。
- Message Router 将消息转换为可执行步骤（LLM、工具、总结）。
- 异步队列 + 后台 Worker 执行任务。
- Orchestrator 负责任务状态流转与步骤编排。
- LLM Adapter 支持：
  - `echo`（默认，本地可运行 stub）
  - `http`（转发到自定义大模型 HTTP 端点）
- Tool Executor 内置工具：
  - `time.now`
  - `calculator.eval`
  - `memory.kv`（简易键值记忆）
- 内存状态存储记录任务和事件日志。
- 任务结束后可向已注册回调 URL 发送通知。

## 目录结构
- `app/main.py`: FastAPI 入口与 API
- `app/message_router.py`: 消息路由与任务拆解
- `app/task_queue.py`: 异步任务队列
- `app/orchestrator.py`: Agent 编排执行器
- `app/llm_adapter.py`: LLM 适配层
- `app/tool_executor.py`: 工具注册与执行
- `app/storage.py`: 状态存储与事件记录
- `app/callbacks.py`: 回调通知
- `tests/`: 核心流程测试

## 运行方式
1. 安装依赖：
   `pip install -r requirements.txt`
2. 启动服务：
   `uvicorn app.main:app --host 0.0.0.0 --port 8000`

## Docker 部署
1. 构建镜像：
   `docker build -t local-agent-platform:latest .`
2. 启动容器：
   `docker run --rm -p 8000:8000 local-agent-platform:latest`
3. 健康检查：
   `curl http://127.0.0.1:8000/health`

## 可选环境变量
- `LLM_ADAPTER=echo|http`（默认 `echo`）
- `CUSTOM_MODEL_URL=http://localhost:9000/infer`（当 `LLM_ADAPTER=http` 时使用）
- `WORKER_COUNT=1`
- `CALLBACK_TIMEOUT_SECONDS=5`

## API 示例
1) 发送消息（触发任务）

```bash
curl -X POST http://localhost:8000/webhook/messages \
  -H 'Content-Type: application/json' \
  -d '{"source":"user","content":"/calc 12 / 3 + 1"}'
```

2) 查询任务

```bash
curl http://localhost:8000/tasks/<task_id>
```

3) 注册回调

```bash
curl -X POST http://localhost:8000/callbacks/register \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://example.com/agent-callback"}'
```

## 指令路由规则（示例）
- `/calc <expression>`：走 `calculator.eval`
- `/mem-set <key> <value>`：写入 `memory.kv`
- `/mem-get <key>`：读取 `memory.kv`
- `/tool <tool_name> ...`：直接调用指定工具（参数原样传递在 `raw` 字段）
- 其他文本：走 LLM 推理步骤 + 总结步骤

## 测试
运行：

`pytest -q`
