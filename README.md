# production-agent-runtime

可嵌入生产后端、Electron / Tauri / 本地 Node 桌面端的 TypeScript Agent Runtime。  
核心运行时只依赖 Node.js 22+ 内置模块与 `zod`，输出纯 ESM `dist/agent-runtime/*.js` 与类型声明 `*.d.ts`，不包含源码路径与 source map。

主要能力：

- **检查点与恢复**：`MemoryCheckpointStore` / `FileCheckpointStore`（sha256 路径映射、原子写入、跨进程锁文件健康检查），外部 Redis/Postgres 实现 `CheckpointStore` 即可接入；所有写入走 `expectedVersion` 乐观锁，冲突抛出 `VersionConflictError`。
- **HITL 人工审批**：审批挂起快照冻结 `originalArgsHash`、风险等级 `riskLevel`/`riskReason` 与 `originalIdempotencyKey`；`editArgs` 强制重跑 zod 校验与 `requiresApproval` 二次门禁，记录 `actor/editedAt/reason/beforeDigest/afterDigest/newIdempotencyKey` 等审计字段；风险升级不会放行，必须重新审批。
- **安全工具执行**：`ToolRegistry` + `ToolExecutor` 实现 zod 入参校验、有界并发、超时/退避重试、`AbortSignal` 级联取消；工具输出与错误详情递归脱敏（`token`/`secret`/`password`/`authorization`/`apiKey`/`cookie` 等键及 Bearer、`sk-`、`key=value` 模式）。
- **幂等状态机**：`pending`（带 `leaseToken`/`leaseExpiresAt` 租约与执行前 `intentDigest`）/ `succeeded` / `failed`；瞬态可重试失败与中止不固化，永久业务失败固化；支持注入外部原子 `IdempotencyLeaseStore` 防跨进程击穿。`write_irreversible` 必须提供非空幂等键。
- **上下文压缩**：超长工具输出截断为头尾片段并保留 `reference` 引用句柄与长度元数据；压缩后严格校验 `assistant(tool_calls)` 与 `tool` 响应配对不变量（无孤儿/重复/错位）。
- **预算、墙钟与事件流**：Token/费用/步数/工具次数/墙钟预算；取消与墙钟计时器统一清理无悬挂句柄；LLM 流式或异常中断时记录保守 `usage` 兜底并发出 `usage_fallback_recorded`；每个事件带 run 内单调递增 `seq`，`events(runId, { afterSeq, maxQueueSize, signal })` 支持 SSE 断线游标重连与有界队列背压。

## 安装与引入

### 1. 本地路径（monorepo / 桌面端源码依赖）

```bash
# 在宿主项目中
npm install ../2
# 或 workspace / file: 协议
npm install file:../2
```

```ts
import { AgentRuntime, ToolRegistry, ToolExecutor } from 'production-agent-runtime';
```

### 2. 离线 `.tgz`（推荐用于桌面端打包与离线交付）

```bash
# 在本仓库构建并生成 tarball
npm run release:verify
npm pack --dry-run          # 先检查产物清单
npm pack                    # 生成 production-agent-runtime-1.0.0.tgz

# 在宿主项目安装离线包
npm install ./production-agent-runtime-1.0.0.tgz
```

宿主 `package.json` 会自动写入 `"production-agent-runtime": "file:.../production-agent-runtime-1.0.0.tgz"`，桌面端打包工具（electron-builder / tauri sidecar）只需保证 `zod` 依赖一并被打入，无需复制任何源码目录。子路径导入：

```ts
import type { LlmAdapter, LlmRequest, LlmResponse } from 'production-agent-runtime';
import { createHash } from 'node:crypto';
```

## 最小接入示例

```ts
import {
  AgentRuntime,
  FileCheckpointStore,
  ToolExecutor,
  ToolRegistry,
  RunStatus,
} from 'production-agent-runtime';
import { z } from 'zod';

const registry = new ToolRegistry();
registry.register({
  name: 'get_weather',
  description: '查询城市天气',
  effect: 'read',
  schema: z.object({ city: z.string().min(1) }),
  execute: async ({ city }) => ({ city, condition: '晴', temperature: 22 }),
});

const runtime = new AgentRuntime({
  llm: myLlmAdapter,                       // 见下文真实 LlmAdapter
  checkpointStore: new FileCheckpointStore({ directory: './data/checkpoints' }),
  toolExecutor: new ToolExecutor({ registry }),
  budget: { maxSteps: 8, maxTotalTokens: 20_000, maxCostUsd: 1, maxWallTimeMs: 60_000 },
});

const result = await runtime.run({
  runId: 'run-001',
  prompt: '查询上海天气并总结。',
});
if (result.status === RunStatus.WaitingApproval) {
  // 把 result.pendingApproval 返回给 UI，等待人工决策后调用 resumeAfterApproval
}
```

## 真实 `LlmAdapter` 接入

`LlmAdapter` 只有一个核心方法：

```ts
import type { LlmAdapter, LlmRequest, LlmResponse, Usage } from 'production-agent-runtime';

export class FetchLlmAdapter implements LlmAdapter {
  constructor(
    private readonly endpoint: string,       // 例如宿主代理后的 /v1/chat/completions
    private readonly apiKey: string,
    private readonly model: string,
  ) {}

  async complete(request: LlmRequest): Promise<LlmResponse> {
    // 1. 必须把 request.signal 透传给 fetch/HTTP 客户端，cancel()/墙钟到期时底层请求才会级联中止。
    const response = await fetch(this.endpoint, {
      method: 'POST',
      signal: request.signal,
      headers: {
        'content-type': 'application/json',
        authorization: `Bearer ${this.apiKey}`,
      },
      body: JSON.stringify({
        model: this.model,
        messages: request.messages,          // 直接映射为供应商消息格式
        tools: request.tools,                // JSON Schema
      }),
    });
    if (!response.ok) {
      throw new Error(`LLM HTTP ${response.status}`);
    }
    const data = (await response.json()) as {
      choices: Array<{
        finish_reason: string | null;
        message: {
          role: 'assistant';
          content?: string | null;
          tool_calls?: Array<{ id: string; function: { name: string; arguments: string } }>;
        };
      }>;
      usage?: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
    };
    const choice = data.choices[0];
    if (!choice) {
      throw new Error('LLM 响应缺少 choices');
    }
    const toolCalls = (choice.message.tool_calls ?? []).map((call) => ({
      id: call.id,
      name: call.function.name,
      args: JSON.parse(call.function.arguments) as Record<string, unknown>, // 也可用 zod 再做一层校验
    }));
    const usage: Usage = {
      promptTokens: data.usage?.prompt_tokens ?? 0,
      completionTokens: data.usage?.completion_tokens ?? 0,
      totalTokens: data.usage?.total_tokens ?? 0,
      costUsd: 0, // 若供应商返回费用或由宿主按价目表估算后填入
    };
    return {
      message: {
        role: 'assistant',
        content: choice.message.content ?? null,
        ...(toolCalls.length > 0 ? { toolCalls } : {}),
      },
      finishReason: choice.finish_reason === 'tool_calls' ? 'tool_calls' : 'stop',
      usage,
    };
  }
}
```

要点：

- **密钥只在宿主侧读取**（环境变量 / 系统钥匙串 / 桌面端 secure storage），不要写进检查点或日志；运行时不内置任何 API Key。
- `request.signal` 必须传给底层 HTTP/SDK 请求；适配器内部自建的超时定时器也要在 `finally` 中清理。
- 流式响应：如果使用 SSE 流式输出，请在流被中止、半截或上游异常时抛出错误（运行时会在 `usage_fallback_recorded` 事件与检查点 `usage.fallback=true` 中记录保守估算）；若上游返回了部分 usage，也可通过自定义 `usage` 字段返回，但要确保 `totalTokens >= promptTokens + completionTokens`。
- 若供应商不支持 `tool_calls` 或返回非法结构，适配器应抛出错误；运行时会规范化为 `LLM_ERROR` / `LLM_INVALID_RESPONSE` 并进入 `error` 检查点。

## SSE 事件流与游标重连

`runtime.events(runId, options)` 返回 `AsyncIterable<RuntimeEvent>`，每个事件带有 run 内从 1 开始严格单调递增的 `seq`：

```ts
// HTTP / SSE 端点示例（Express/Fastify/Node http 均可）
app.get('/runs/:runId/events', async (req, res) => {
  res.writeHead(200, {
    'content-type': 'text/event-stream',
    'cache-control': 'no-cache',
    connection: 'keep-alive',
  });
  const afterSeq = Number(req.query.afterSeq ?? req.header('last-event-id') ?? 0);
  const controller = new AbortController();
  req.on('close', () => controller.abort());

  const channel = runtime.events(req.params.runId, {
    afterSeq,              // 传 afterSeq 自动回放内存历史中 seq > afterSeq 的事件，再接着推实时事件
    maxQueueSize: 512,     // 慢消费时丢弃最旧事件，防止内存无限增长
    signal: controller.signal,
  });
  let lastSent = afterSeq;
  for await (const event of channel) {
    // 客户端重连时带上 Last-Event-ID / afterSeq = lastSent，即可从游标继续。
    res.write(`id: ${event.seq ?? ''}\n`);
    res.write(`event: ${event.type}\n`);
    res.write(`data: ${JSON.stringify(event)}\n\n`);
    lastSent = event.seq ?? lastSent;
  }
  res.end();
});
```

语义与边界：

- `eventHistoryLimit`（默认 200）决定内存中每个 run 保留的历史事件条数；超过后最旧事件被丢弃，此时超长断线需要宿主把事件同步写入自己的持久化事件表，或依赖检查点重新加载状态。
- 通道只在最终终态（`completed` / `max_steps` / `budget_exceeded` / `aborted` / `error`）关闭；`waiting_approval` 挂起时保持打开，适合跨越审批的长连接。
- 传入 `signal` 或客户端断开时立即关闭通道并移除监听；`maxQueueSize` 队列满时丢弃最旧事件，消费方可用最近确认的 `seq` 重连补齐。

## HITL 审批与并发语义

```ts
// 批准 / 修改参数后批准 / 拒绝
const next = await runtime.resumeAfterApproval('run-001', {
  toolCallId: 'call-1',
  action: 'editArgs',
  editedArgs: { id: 'rec-1', status: 'active' }, // 必须通过工具 zod schema
  reason: '人工核对后调整状态',
  actor: 'ops@example.com',
  expectedVersion: result.checkpointVersion,     // 可选乐观锁
});

// 并发冲突：
// - 同一实例中该 runId 正在执行 run/resume：run()/resume() 抛 RunAlreadyActiveError，
//   resumeAfterApproval() 抛 VersionConflictError（同实例并发冲突与乐观锁对齐）；
// - 传入 expectedVersion 且检查点版本已变化：抛 VersionConflictError，不修改任何状态；
// - cancel() 可中止活动调用或把无活动句柄的 waiting_approval 检查点落盘为 aborted。
```

`editArgs` 的安全规则：

1. 必须提供非空 `reason` 与对象 `editedArgs`；`actor` 可选（缺省沿用 `decidedBy`，`decidedBy` 缺省为 `user`）；
2. 重新执行工具 `schema` 校验，失败抛 `ApprovalDecisionError` 且检查点版本不变；
3. 用编辑后的参数重新评估 `requiresApproval` 与风险等级（`ToolDefinition.requiresApproval` 静态约束不可被降级，动态评估由 `assessApproval` 提供）；若风险等级高于挂起快照冻结的 `riskLevel`，本次编辑**不放行**，调用进入“需重新审批”状态（事件 `approval_resolved.requiresReapproval=true`，审计 `secondaryGate='requires_reapproval'` 写入 `pendingCall.auditTrail`），必须对同一 `toolCallId` 再次明确决策；
4. 审计对象写入 `tool` 消息 `meta.approval`，包含 `originalToolCallId`、`originalIdempotencyKey`、`newIdempotencyKey`、`beforeDigest`、`afterDigest`、`originalArgsHash`、`riskLevel`、`riskReason`、`revalidated` 与历史 `trail`。

## 外部 DB 契约

### `CheckpointStore`

宿主自行实现（Postgres / SQLite / Redis 均可），只需保证**乐观锁原子性**：

```ts
interface CheckpointStore {
  load(runId: string): Promise<AgentCheckpoint | undefined>;
  save(checkpoint: AgentCheckpoint, expectedVersion: number): Promise<AgentCheckpoint>;
  delete(runId: string, expectedVersion?: number): Promise<boolean>;
  list(): Promise<string[]>;
}
```

Postgres 参考（`checkpoints` 表：`run_id text primary key, version int not null, data jsonb not null, updated_at timestamptz`）：

```sql
-- save：expectedVersion=0 为创建，否则更新并校验版本
INSERT INTO checkpoints (run_id, version, data)
VALUES ($1, 1, $2)
ON CONFLICT (run_id) DO UPDATE
SET version = checkpoints.version + 1, data = $2
WHERE checkpoints.version = $3
RETURNING version, data;
-- 影响 0 行 => 查询当前 version（不存在为 null）并抛 VersionConflictError(runId, expectedVersion, actual)
```

- `save` 返回深拷贝的快照，`version = expectedVersion + 1`；版本不一致抛 `VersionConflictError`。
- 运行时会深拷贝检查点，外部存储不得保留调用方引用；`load` 返回 undefined 表示不存在。
- 所有状态变更（包括 `waiting_approval`、`pendingApproval` 与审计）都在同一检查点原子落盘。

### `IdempotencyLeaseStore`（跨进程防击穿）

如果工具可能被多个进程/Worker 同时调用，请实现并注入 `ToolExecutor({ idempotencyStore })`；只实现旧 `IdempotencyCache`（`get/set`）时，运行时自动用进程内租约适配，仅能防止单进程并发，**不能防跨进程击穿**。

```ts
interface IdempotencyLeaseStore {
  getRecord(key: string): Promise<IdempotencyRecord | undefined>;
  acquire(key: string, options: { token: string; leaseMs: number; intentDigest: string; now: number }): Promise<IdempotencyAcquireResult>;
  complete(key: string, token: string, result: ToolCallExecutionResult): Promise<boolean>;
  fail(key: string, token: string, result: ToolCallExecutionResult, kind: 'transient' | 'permanent'): Promise<boolean>;
  release(key: string, token: string): Promise<void>;
}
```

状态机：

- `acquire` 原子执行：
  - 无记录 -> 写入 `pending`（`leaseToken=token`、`leaseExpiresAt=now+leaseMs`、`intentDigest`），返回 `{ status: 'acquired', record }`；
  - `succeeded` -> 返回 `{ status: 'succeeded', record }`；
  - `failed` + `failureKind='permanent'` -> 返回 `{ status: 'failed_permanent', record }`；
  - `pending` 且 `leaseExpiresAt > now` -> 返回 `{ status: 'busy', record }`（执行器按 `idempotencyPollMs` 轮询等待，最长 `idempotencyWaitMs`）；
  - `pending` 且租约已过期，或 `failed` + `failureKind='transient'` -> 允许接管为新 `pending`。
- `complete` / `fail` / `release` 仅当 `token` 仍等于当前 `pending.leaseToken` 时生效；成功与永久失败保存 `result`，瞬态失败只保存错误摘要不固化 `result`。
- 执行前写入的 `intentDigest = sha256(canonicalJson({ runId, step, toolCallId, toolName, effect, idempotencyKey, argsHash }))` 可用于崩溃后对账：若业务系统已经产生副作用，可由宿主根据该摘要判断是否补记 `succeeded`。

Redis 原子实现提示：用单个 Lua 脚本完成 `acquire` 的读-判-写（`HMGET`/`HSET`/`PEXPIRE`），`complete/fail/release` 用 `WATCH` 或 Lua 校验 `leaseToken` 后写入；写 `succeeded` 时把 `leaseExpiresAt` 清除并设置业务可接受的 TTL。

## 宿主需要配置的项

| 类别 | 配置项 | 说明 |
| --- | --- | --- |
| LLM 密钥 | 供应商 API Key / Base URL / 模型名 | 由宿主从环境变量、系统钥匙串或桌面端安全存储读取后注入 `LlmAdapter`；运行时不保存、不打印密钥；工具输出/错误已做脱敏，但适配器自身日志仍需宿主避免打印 Authorization 头 |
| 数据库 | `CheckpointStore` 连接串与表结构 | 本地单进程可用 `FileCheckpointStore({ directory })`；多实例或服务端必须换 Postgres/Redis/SQLite 实现并保证 `save` 乐观锁原子性 |
| 幂等存储 | `IdempotencyLeaseStore` | 多进程/多 Worker 场景必须注入 Redis/Postgres 原子租约实现；单进程可用默认 `InMemoryIdempotencyCache` |
| 沙箱 | 工具 `execute` 运行环境 | 运行时只负责入参校验、超时、重试与审批门禁，不提供进程/文件系统隔离；文件写入、Shell、HTTP 等工具应在宿主侧沙箱（受限子进程、容器、白名单路径、出站代理）中执行 |
| 审批策略 | `requiresApproval` / `assessApproval` / `effect` | `write_irreversible` 默认强制审批且禁止自动重试；可在注册工具时提供动态风险评估函数 |
| 超时与预算 | `defaultTimeoutMs`、`idempotencyLeaseMs`、`budget.maxSteps/maxTotalTokens/softTotalTokens/maxCostUsd/maxWallTimeMs` | 桌面端建议设置合理墙钟上限与 `AbortSignal`，关闭窗口/取消任务时调用 `runtime.cancel(runId)` 或 `controller.abort()` |

## 脚本与验证

```bash
npx tsc --noEmit          # 类型检查
npm run build             # 清理并编译 ESM + d.ts 到 dist/agent-runtime
npm test                  # 构建并运行全部 node:test 用例
npm run demo              # 运行 5 个端到端 Demo
npm run pack:check        # 构建并执行 npm pack --dry-run 产物完整性校验
npm run release:verify    # typecheck + build + test + demo + pack 校验
npm pack --dry-run        # 查看即将发布的 tarball 文件清单
```

## 已知限制

- 不内置具体 LLM SDK / HTTP 客户端，也不实现独立 HTTP/SSE 服务器；`LlmAdapter` 与 SSE 端点由宿主提供。
- 事件历史保存在运行时进程内存（单 run 默认 200 条、最多 300 个 run）；重启后无法从内存回放，宿主需要把事件持久化到自己的事件表，或从 `checkpointStore` 重新加载检查点状态。
- `FileCheckpointStore` 的锁文件清理依赖本机文件系统时钟与 `process.kill(pid, 0)` 语义；跨主机共享目录（NFS/网盘）不保证锁的严格互斥，请改用集中式 `CheckpointStore`。
- `IdempotencyLeaseStore` 的原子性由宿主存储保证；租约过期后可能被其他执行者接管，若工具实际执行时间超过租约且业务无幂等约束，仍可能重复产生副作用，应把 `idempotencyLeaseMs` 配置得大于工具最长执行时间。
- 工具输出脱敏基于键名与常见文本模式（Bearer、`sk-`、`key=value` 等），不会识别任意格式的自由文本敏感信息；不要把密钥直接拼进非结构化文本返回。
- 上下文压缩使用启发式 Token 估算（可注入自定义 `TokenEstimator`），与具体模型分词器可能存在偏差；摘要压缩属于有损压缩，超长工具原文需通过 `meta.reference` 由宿主自行存储与回读。
- 运行时保证同一 `runId` 在单实例内的串行执行与跨实例的乐观锁冲突检测，但不提供分布式调度/队列；多实例并发恢复同一 `runId` 时仅一个成功，其余得到 `VersionConflictError` 或 `RunAlreadyActiveError`。
