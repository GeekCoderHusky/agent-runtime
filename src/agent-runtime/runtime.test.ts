/**
 * Agent Runtime 自动化测试。
 *
 * 运行方式：
 *   npm test
 * 即先编译 TypeScript，再执行 node --test dist/agent-runtime/runtime.test.js。
 *
 * 仅使用 node:test、node:assert/strict 与 Node 内置模块；不引入任何测试框架或 any。
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { mkdtemp, readdir, readFile, rm, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { z } from 'zod';
import {
  AgentRuntime,
  ApprovalDecisionError,
  BudgetGuard,
  CheckpointCorruptionError,
  CheckpointNotFoundError,
  ContextCompactor,
  FileCheckpointStore,
  InMemoryIdempotencyCache,
  InvalidRunInputError,
  InvalidRunStateError,
  LoopDetector,
  MemoryCheckpointStore,
  REDACTED_VALUE,
  RunAlreadyActiveError,
  RunStatus,
  ToolExecutionError,
  ToolExecutor,
  ToolRegistry,
  VersionConflictError,
  addUsage,
  attachApprovalAudit,
  canonicalHash,
  canonicalJson,
  deriveIdempotencyKey,
  deriveIntentDigest,
  isFinalRuntimeEvent,
  isTerminalRuntimeEvent,
  redactSensitive,
  redactSensitiveText,
  resolveBudgetPolicy,
  validateToolMessagePairing,
  zeroUsage,
} from './index.js';
import type {
  AgentCheckpoint,
  ApprovalAudit,
  CheckpointStore,
  LlmAdapter,
  LlmRequest,
  LlmResponse,
  LoopDetectionResult,
  LoopDetectorSnapshot,
  Message,
  RunResult,
  RuntimeEvent,
  ToolCall,
  ToolMessage,
  Usage,
} from './index.js';

// ───────────────────────────── 通用测试辅助 ─────────────────────────────

/** 判断未知值是否为普通记录对象。 */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** 构造用于断言的 Usage（默认费用为 0，避免意外触发费用预算）。 */
function usageOf(totalTokens: number, costUsd = 0): Usage {
  const promptTokens = Math.ceil(totalTokens * 0.6);
  return {
    promptTokens,
    completionTokens: totalTokens - promptTokens,
    totalTokens,
    costUsd,
  };
}

/** 构造纯文本 assistant 响应。 */
function finalResponse(content: string, totalTokens = 100, costUsd = 0): LlmResponse {
  return {
    finishReason: 'stop',
    usage: usageOf(totalTokens, costUsd),
    message: { role: 'assistant', content },
  };
}

/** 构造带工具调用的 assistant 响应。 */
function toolCallsResponse(toolCalls: ToolCall[], totalTokens = 100, costUsd = 0): LlmResponse {
  return {
    finishReason: 'tool_calls',
    usage: usageOf(totalTokens, costUsd),
    message: { role: 'assistant', content: null, toolCalls },
  };
}

/** 函数式 Mock LLM 适配器。 */
class MockLlmAdapter implements LlmAdapter {
  private readonly handler: (request: LlmRequest) => LlmResponse | Promise<LlmResponse>;

  constructor(handler: (request: LlmRequest) => LlmResponse | Promise<LlmResponse>) {
    this.handler = handler;
  }

  public async complete(request: LlmRequest): Promise<LlmResponse> {
    return this.handler(request);
  }
}

/** 按 toolCallId 查找 tool 消息。 */
function findToolMessage(messages: readonly Message[], toolCallId: string): ToolMessage | undefined {
  return messages.find(
    (message): message is ToolMessage =>
      message.role === 'tool' && message.toolCallId === toolCallId,
  );
}

/** 从 tool 消息 JSON 中读取 error.code。 */
function toolErrorCode(message: ToolMessage | undefined): string | undefined {
  if (message === undefined) {
    return undefined;
  }
  try {
    const parsed: unknown = JSON.parse(message.content) as unknown;
    if (isRecord(parsed) && isRecord(parsed.error) && typeof parsed.error.code === 'string') {
      return parsed.error.code;
    }
  } catch {
    return undefined;
  }
  return undefined;
}

/** 取最后一条 user 消息之后的所有 tool 消息。 */
function trailingToolMessages(messages: readonly Message[]): ToolMessage[] {
  let lastUserIndex = -1;
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index]?.role === 'user') {
      lastUserIndex = index;
      break;
    }
  }
  const result: ToolMessage[] = [];
  for (let index = lastUserIndex + 1; index < messages.length; index += 1) {
    const message = messages[index];
    if (message?.role === 'tool') {
      result.push(message);
    }
  }
  return result;
}

/** 断言循环检测结果未熔断并返回收窄类型。 */
function expectNotLooped(result: LoopDetectionResult): Extract<LoopDetectionResult, { looped: false }> {
  if (result.looped) {
    assert.fail(`预期未熔断，但得到：${result.kind} / ${result.message}`);
  }
  return result;
}

/** 断言循环检测结果已熔断并返回收窄类型。 */
function expectLooped(result: LoopDetectionResult): Extract<LoopDetectionResult, { looped: true }> {
  if (!result.looped) {
    assert.fail('预期已触发循环熔断，但结果未熔断');
  }
  return result;
}

/** 从事件数组中查找指定类型的事件（带类型收窄）。 */
function findEvent<T extends RuntimeEvent['type']>(
  events: readonly RuntimeEvent[],
  type: T,
): Extract<RuntimeEvent, { type: T }> | undefined {
  return events.find((event): event is Extract<RuntimeEvent, { type: T }> => event.type === type);
}

/** 过滤指定类型的事件（带类型收窄）。 */
function filterEvents<T extends RuntimeEvent['type']>(
  events: readonly RuntimeEvent[],
  type: T,
): Array<Extract<RuntimeEvent, { type: T }>> {
  return events.filter((event): event is Extract<RuntimeEvent, { type: T }> => event.type === type);
}

/**
 * 校验所有 RuntimeEvent 的公共字段，并强制工具相关事件必须携带 step 与 toolCallId。
 */
function assertEventEnvelope(event: RuntimeEvent, runId: string): void {
  assert.equal(event.runId, runId, `事件 ${event.type} 的 runId 必须匹配`);
  assert.equal(typeof event.timestamp, 'string', `事件 ${event.type} 必须带 timestamp`);
  assert.ok(!Number.isNaN(Date.parse(event.timestamp)), `事件 ${event.type} 的 timestamp 必须是合法时间`);
  switch (event.type) {
    case 'tool_call_started':
    case 'tool_retry_scheduled':
    case 'tool_call_completed':
    case 'tool_call_rejected':
    case 'loop_detected':
      assert.equal(typeof event.step, 'number', `工具事件 ${event.type} 必须带 step`);
      assert.ok((event.step ?? 0) >= 1, `工具事件 ${event.type} 的 step 必须 >= 1`);
      assert.equal(typeof event.toolCallId, 'string', `工具事件 ${event.type} 必须带 toolCallId`);
      assert.ok(event.toolCallId.length > 0, `工具事件 ${event.type} 的 toolCallId 不能为空`);
      break;
    default:
      break;
  }
}

/** 批量校验事件公共字段。 */
function assertAllEventEnvelopes(events: readonly RuntimeEvent[], runId: string): void {
  for (const event of events) {
    assertEventEnvelope(event, runId);
  }
}

/** 构造合法的初始检查点。 */
function makeCheckpoint(runId: string): AgentCheckpoint {
  const now = new Date().toISOString();
  return {
    runId,
    version: 0,
    status: RunStatus.Running,
    messages: [{ role: 'user', content: `任务：${runId}` }],
    steps: 0,
    toolCalls: 0,
    usage: zeroUsage(),
    elapsedMs: 0,
    startedAt: now,
    updatedAt: now,
    metadata: { runId },
  };
}

/** 在系统临时目录下创建一次性测试目录，并注册清理。 */
async function makeTempDir(t: test.TestContext): Promise<string> {
  const directory = await mkdtemp(join(tmpdir(), 'agent-runtime-test-'));
  t.after(async () => {
    await rm(directory, { recursive: true, force: true });
  });
  return directory;
}

// ───────────────────────────── 测试用工具集合 ─────────────────────────────

interface TestStats {
  weather: string[];
  updates: Array<{ id: string; status: 'active' | 'archived'; note?: string }>;
  deletes: string[];
}

function emptyStats(): TestStats {
  return { weather: [], updates: [], deletes: [] };
}

/** 构造运行时测试用工具：只读、幂等写入需审批、不可逆写入默认需审批。 */
function createTestRegistry(stats: TestStats): ToolRegistry {
  const registry = new ToolRegistry();
  registry.register({
    name: 'get_weather',
    description: '查询城市天气（只读）',
    effect: 'read',
    schema: z.object({ city: z.string().min(1, 'city 不能为空') }),
    async execute(input) {
      stats.weather.push(input.city);
      return { city: input.city, forecast: input.city === '北京' ? '多云' : '晴' };
    },
  });
  registry.register({
    name: 'update_record',
    description: '更新业务记录（幂等写入，需人工审批）',
    effect: 'write_idempotent',
    requiresApproval: true,
    schema: z.object({
      id: z.string().min(1),
      status: z.enum(['active', 'archived']),
      note: z.string().optional(),
    }),
    async execute(input) {
      stats.updates.push({
        id: input.id,
        status: input.status,
        ...(input.note === undefined ? {} : { note: input.note }),
      });
      return { updated: true, ...input };
    },
  });
  registry.register({
    name: 'delete_record',
    description: '永久删除记录（不可逆写入，默认强制审批且不重试）',
    effect: 'write_irreversible',
    schema: z.object({
      id: z.string().min(1),
      reason: z.string().min(2),
    }),
    async execute(input) {
      stats.deletes.push(input.id);
      return { deleted: true, id: input.id };
    },
  });
  return registry;
}

// ───────────────────────────── 检查点存储测试 ─────────────────────────────

test('MemoryCheckpointStore：乐观锁、深拷贝隔离、删除与列表', async () => {
  const store = new MemoryCheckpointStore();
  assert.equal(await store.load('missing'), undefined);
  assert.deepEqual(await store.list(), []);

  const original = makeCheckpoint('run-1');
  const saved = await store.save(original, 0);
  assert.equal(saved.version, 1);
  assert.equal(saved.status, RunStatus.Running);

  // 外部修改入参或返回值不得影响存储内部状态。
  original.messages.push({ role: 'user', content: '外部追加' });
  original.metadata.externalMutation = true;
  saved.metadata.returnedMutation = true;
  const loaded = await store.load('run-1');
  assert.ok(loaded);
  assert.equal(loaded.version, 1);
  assert.equal(loaded.messages.length, 1);
  assert.equal(loaded.metadata.externalMutation, undefined);
  assert.equal(loaded.metadata.returnedMutation, undefined);

  // 已存在记录时 expectedVersion=0 必须冲突（仅允许创建）。
  await assert.rejects(
    store.save(makeCheckpoint('run-1'), 0),
    (error: unknown): boolean => {
      assert.ok(error instanceof VersionConflictError);
      assert.equal(error.runId, 'run-1');
      assert.equal(error.expectedVersion, 0);
      assert.equal(error.actualVersion, 1);
      return true;
    },
  );

  const updated = await store.save({ ...loaded, status: RunStatus.Completed }, 1);
  assert.equal(updated.version, 2);
  assert.equal(updated.status, RunStatus.Completed);

  // 过期版本继续写入必须冲突，且不覆盖版本 2。
  await assert.rejects(
    store.save({ ...loaded, status: RunStatus.Error }, 1),
    (error: unknown): boolean => {
      assert.ok(error instanceof VersionConflictError);
      assert.equal(error.expectedVersion, 1);
      assert.equal(error.actualVersion, 2);
      return true;
    },
  );
  const stillCompleted = await store.load('run-1');
  assert.ok(stillCompleted);
  assert.equal(stillCompleted.version, 2);
  assert.equal(stillCompleted.status, RunStatus.Completed);

  await assert.rejects(store.delete('run-1', 1), VersionConflictError);
  assert.equal(await store.delete('run-1', 2), true);
  assert.equal(await store.load('run-1'), undefined);
  assert.equal(await store.delete('run-1'), false);

  await store.save(makeCheckpoint('run-b'), 0);
  await store.save(makeCheckpoint('run-a'), 0);
  assert.deepEqual(await store.list(), ['run-a', 'run-b']);
});

test('FileCheckpointStore：sha256 路径安全、原子写入、过期锁清理与损坏检测', async (t) => {
  const directory = await makeTempDir(t);
  const store = new FileCheckpointStore({
    directory,
    lockTimeoutMs: 2000,
    lockRetryMs: 5,
    staleLockMs: 5000,
  });

  assert.deepEqual(await store.list(), []);
  assert.equal(await store.load('missing-file-run'), undefined);

  // runId 包含 ../ 与路径分隔符：文件名必须是 sha256，不得在目录外创建文件。
  const runId = `../${randomUUID()}/escape.json`;
  const naiveEscapedPath = join(directory, `${runId}.json`);
  const original = makeCheckpoint(runId);
  const saved = await store.save(original, 0);
  assert.equal(saved.version, 1);
  const loaded = await store.load(runId);
  assert.ok(loaded);
  assert.equal(loaded.runId, runId);
  assert.equal(loaded.version, 1);
  assert.deepEqual(await store.list(), [runId]);

  const entriesAfterSave = await readdir(directory);
  assert.equal(entriesAfterSave.length, 1);
  assert.match(entriesAfterSave[0] ?? '', /^[0-9a-f]{64}\.json$/);
  await assert.rejects(readFile(naiveEscapedPath, 'utf8'), { code: 'ENOENT' });

  // 读取与保存均做深拷贝隔离。
  original.metadata.mutatedAfterSave = true;
  saved.metadata.mutatedReturned = true;
  const reloaded = await store.load(runId);
  assert.ok(reloaded);
  assert.equal(reloaded.metadata.mutatedAfterSave, undefined);
  assert.equal(reloaded.metadata.mutatedReturned, undefined);

  // 过期锁（mtime 超过 staleLockMs）应被隔离清理，保存正常完成且无残留文件。
  const staleRunId = 'stale-lock-run';
  const staleDigest = createHash('sha256').update(staleRunId, 'utf8').digest('hex');
  const staleLockPath = join(directory, `${staleDigest}.json.lock`);
  await writeFile(staleLockPath, 'stale-lock-content', 'utf8');
  const past = new Date(Date.now() - 60_000);
  await utimes(staleLockPath, past, past);
  const staleStore = new FileCheckpointStore({
    directory,
    lockTimeoutMs: 1000,
    lockRetryMs: 5,
    staleLockMs: 50,
  });
  const staleSaved = await staleStore.save(makeCheckpoint(staleRunId), 0);
  assert.equal(staleSaved.version, 1);
  const entriesAfterStale = await readdir(directory);
  assert.ok(
    !entriesAfterStale.some(
      (entry) => entry.endsWith('.lock') || entry.includes('.stale.') || entry.endsWith('.tmp'),
    ),
    '保存完成后不应残留锁文件、隔离文件或临时文件',
  );

  // 损坏的 JSON 必须显式报错，不能静默当作不存在。
  const corruptRunId = 'corrupt-run';
  const corruptDigest = createHash('sha256').update(corruptRunId, 'utf8').digest('hex');
  await writeFile(join(directory, `${corruptDigest}.json`), '{not-valid-json', 'utf8');
  await assert.rejects(store.load(corruptRunId), CheckpointCorruptionError);

  // 带版本校验的删除与普通删除。
  await assert.rejects(store.delete(runId, 99), VersionConflictError);
  assert.equal(await store.delete(runId, 1), true);
  assert.equal(await store.load(runId), undefined);
  assert.equal(await store.delete(runId), false);
});

test('FileCheckpointStore：同实例与跨实例并发创建/更新仅一个成功，其余 VersionConflictError', async (t) => {
  const directory = await makeTempDir(t);
  const storeA = new FileCheckpointStore({
    directory,
    lockTimeoutMs: 5000,
    lockRetryMs: 5,
    staleLockMs: 60_000,
  });
  const storeB = new FileCheckpointStore({
    directory,
    lockTimeoutMs: 5000,
    lockRetryMs: 5,
    staleLockMs: 60_000,
  });
  const runId = 'concurrent-file-run';

  // 并发创建：两个独立实例同时以 expectedVersion=0 创建同一 runId，只能有一个成功。
  const createSettled = await Promise.allSettled([
    storeA.save(makeCheckpoint(runId), 0),
    storeB.save(makeCheckpoint(runId), 0),
  ]);
  const createFulfilled = createSettled.filter(
    (entry): entry is PromiseFulfilledResult<AgentCheckpoint> => entry.status === 'fulfilled',
  );
  const createRejected = createSettled.filter(
    (entry): entry is PromiseRejectedResult => entry.status === 'rejected',
  );
  assert.equal(createFulfilled.length, 1);
  assert.equal(createRejected.length, 1);
  assert.ok(createRejected[0]?.reason instanceof VersionConflictError);
  assert.equal(createRejected[0].reason.expectedVersion, 0);
  assert.equal(createRejected[0].reason.actualVersion, 1);
  assert.equal(createFulfilled[0]?.value.version, 1);

  // 并发更新：四个调用（同实例排队 + 跨实例锁文件）同时以 expectedVersion=1 更新，只能一个成功。
  const updateSettled = await Promise.allSettled([
    storeA.save(makeCheckpoint(runId), 1),
    storeB.save(makeCheckpoint(runId), 1),
    storeA.save(makeCheckpoint(runId), 1),
    storeB.save(makeCheckpoint(runId), 1),
  ]);
  const updateFulfilled = updateSettled.filter(
    (entry): entry is PromiseFulfilledResult<AgentCheckpoint> => entry.status === 'fulfilled',
  );
  const updateRejected = updateSettled.filter(
    (entry): entry is PromiseRejectedResult => entry.status === 'rejected',
  );
  assert.equal(updateFulfilled.length, 1);
  assert.equal(updateRejected.length, 3);
  assert.equal(updateFulfilled[0]?.value.version, 2);
  for (const rejected of updateRejected) {
    assert.ok(rejected.reason instanceof VersionConflictError);
    assert.equal(rejected.reason.expectedVersion, 1);
    assert.equal(rejected.reason.actualVersion, 2);
  }

  const finalCheckpoint = await storeA.load(runId);
  assert.ok(finalCheckpoint);
  assert.equal(finalCheckpoint.version, 2);
  const entries = await readdir(directory);
  assert.equal(entries.length, 1);
  assert.match(entries[0] ?? '', /^[0-9a-f]{64}\.json$/);

  await assert.rejects(storeA.delete(runId, 1), VersionConflictError);
  assert.equal(await storeB.delete(runId, 2), true);
  assert.equal(await storeA.load(runId), undefined);
});

// ───────────────────────────── 预算与循环检测测试 ─────────────────────────────

test('BudgetGuard 与 resolveBudgetPolicy：默认软上限、钳制、软提醒与硬熔断', () => {
  const defaults = resolveBudgetPolicy();
  assert.equal(defaults.maxSteps, 20);
  assert.equal(defaults.maxTotalTokens, 100_000);
  assert.equal(defaults.softTotalTokens, 80_000);
  assert.equal(defaults.maxCostUsd, 5);
  assert.equal(defaults.softCostUsd, 4);
  assert.equal(defaults.maxToolCalls, 50);
  assert.equal(defaults.maxWallTimeMs, 300_000);

  // 显式软上限超过硬上限时必须被钳制到硬上限。
  const clamped = resolveBudgetPolicy({
    maxTotalTokens: 1000,
    maxCostUsd: 2,
    softTotalTokens: 1500,
    softCostUsd: 5,
  });
  assert.equal(clamped.softTotalTokens, 1000);
  assert.equal(clamped.softCostUsd, 2);

  assert.throws(() => resolveBudgetPolicy({ maxSteps: 0 }), RangeError);
  assert.throws(() => resolveBudgetPolicy({ maxTotalTokens: 1.5 }), RangeError);

  const guard = new BudgetGuard({
    maxSteps: 3,
    maxTotalTokens: 100,
    softTotalTokens: 80,
    maxCostUsd: 1,
    softCostUsd: 0.8,
    maxToolCalls: 2,
    maxWallTimeMs: 1000,
  });

  // 等于上限仍允许，只有严格超过或墙钟达限才硬熔断。
  const ok = guard.check({
    usage: { promptTokens: 30, completionTokens: 20, totalTokens: 50, costUsd: 0.2 },
    steps: 3,
    toolCalls: 2,
    elapsedMs: 999,
  });
  assert.equal(ok.verdict, 'ok');
  assert.equal(ok.violations.length, 0);

  const soft = guard.check({
    usage: { promptTokens: 50, completionTokens: 35, totalTokens: 85, costUsd: 0.9 },
    steps: 3,
    toolCalls: 2,
    elapsedMs: 999,
  });
  assert.equal(soft.verdict, 'soft_limit');
  assert.equal(soft.warnings.length, 2);
  assert.deepEqual(soft.warnings.map((item) => item.limit).sort(), ['cost_usd', 'total_tokens']);
  assert.ok(soft.violations.every((item) => item.severity === 'soft'));

  const hard = guard.check({
    usage: { promptTokens: 60, completionTokens: 41, totalTokens: 101, costUsd: 1.01 },
    steps: 4,
    toolCalls: 3,
    elapsedMs: 1000,
  });
  assert.equal(hard.verdict, 'hard_limit');
  assert.equal(hard.warnings.length, 0);
  assert.equal(hard.violations.length, 5);
  assert.ok(hard.violations.every((item) => item.severity === 'hard'));
  assert.deepEqual(
    hard.violations.map((item) => item.limit).sort(),
    ['cost_usd', 'steps', 'tool_calls', 'total_tokens', 'wall_time_ms'],
  );
  // 同一维度越过硬上限时不同时报软上限。
  assert.equal(hard.violations.find((item) => item.limit === 'total_tokens')?.limitValue, 100);

  const added = addUsage(
    { promptTokens: 1, completionTokens: 2, totalTokens: 3, costUsd: 0.1, cachedTokens: 1 },
    { promptTokens: 4, completionTokens: 5, totalTokens: 9, costUsd: 0.2 },
  );
  assert.deepEqual(added, {
    promptTokens: 5,
    completionTokens: 7,
    totalTokens: 12,
    costUsd: 0.30000000000000004,
    cachedTokens: 1,
  });

  assert.equal(canonicalJson({ b: 1, a: { y: 2, x: 1 } }), '{"a":{"x":1,"y":2},"b":1}');
  assert.equal(canonicalHash({ a: 1, b: 2 }), canonicalHash({ b: 2, a: 1 }));
  assert.notEqual(canonicalHash({ a: 1, b: 2 }), canonicalHash({ a: 2, b: 1 }));
});

test('LoopDetector：重复调用、重复错误、成功清零与快照恢复', () => {
  const detector = new LoopDetector({ maxRepeatedCalls: 3, maxRepeatedErrors: 2 });

  assert.equal(expectNotLooped(detector.recordToolCall('search', { q: 'a', limit: 2 })).repeatCount, 1);
  // 参数键顺序不同但规范化后相同，应视为同一调用签名。
  assert.equal(expectNotLooped(detector.recordToolCall('search', { limit: 2, q: 'a' })).repeatCount, 2);
  assert.equal(expectNotLooped(detector.recordToolCall('search', { q: 'b', limit: 2 })).repeatCount, 1);
  assert.equal(expectNotLooped(detector.recordToolCall('search', { q: 'b', limit: 2 })).repeatCount, 2);
  const callLoop = expectLooped(detector.recordToolCall('search', { q: 'b', limit: 2 }));
  assert.equal(callLoop.kind, 'repeated_tool_call');
  assert.equal(callLoop.count, 3);
  assert.equal(callLoop.threshold, 3);
  assert.ok(callLoop.message.includes('search'));
  assert.ok(callLoop.suggestion.includes('停止再次调用'));

  // 快照/恢复后连续计数保持，再来一次相同调用应立即熔断。
  const snapshot: LoopDetectorSnapshot = detector.snapshot();
  assert.equal(snapshot.consecutiveToolCount, 3);
  const restored = new LoopDetector({ maxRepeatedCalls: 3, maxRepeatedErrors: 2 }, snapshot);
  const continued = expectLooped(restored.recordToolCall('search', { q: 'b', limit: 2 }));
  assert.equal(continued.count, 4);
  restored.reset();
  assert.deepEqual(restored.snapshot(), {
    lastToolSignature: null,
    consecutiveToolCount: 0,
    lastErrorSignature: null,
    consecutiveErrorCount: 0,
  });

  // 重复错误：不同参数（调用签名不同）但错误码与规范化文本相同，连续两次触发熔断。
  const errorDetector = new LoopDetector({ maxRepeatedCalls: 5, maxRepeatedErrors: 2 });
  const firstError = expectNotLooped(
    errorDetector.recordToolResult('fetch', { id: 1 }, true, {
      code: 'UPSTREAM_500',
      message: 'request 123 failed at 2026-01-01',
    }),
  );
  assert.equal(firstError.errorRepeatCount, 1);
  const errorLoop = expectLooped(
    errorDetector.recordToolResult('fetch', { id: 2 }, true, {
      code: 'UPSTREAM_500',
      message: 'request 456 failed at 2026-02-02',
    }),
  );
  assert.equal(errorLoop.kind, 'repeated_error');
  assert.equal(errorLoop.count, 2);
  assert.equal(errorLoop.threshold, 2);
  assert.ok(errorLoop.errorSignature !== null);
  assert.ok(errorLoop.message.includes('UPSTREAM_500'));
  assert.ok(errorLoop.suggestion.includes('停止以相同方式重试'));

  // 成功结果清零连续错误计数。
  const resetDetector = new LoopDetector({ maxRepeatedErrors: 2 });
  expectNotLooped(resetDetector.recordToolResult('fetch', {}, true, { code: 'E', message: 'boom' }));
  const success = expectNotLooped(resetDetector.recordToolResult('fetch', {}, false));
  assert.equal(success.errorRepeatCount, 0);
  expectNotLooped(resetDetector.recordToolResult('fetch', {}, true, { code: 'E', message: 'boom' }));
  const afterReset = expectLooped(
    resetDetector.recordToolResult('fetch', {}, true, { code: 'E', message: 'boom' }),
  );
  assert.equal(afterReset.count, 2);

  assert.throws(() => new LoopDetector({ maxRepeatedCalls: 1 }), RangeError);
});

// ───────────────────────────── 工具执行器测试 ─────────────────────────────

test('deriveIdempotencyKey：由 runId、step、toolCallId 与规范化参数共同派生', () => {
  const base = deriveIdempotencyKey('run-1', 2, 'call-1', { b: 2, a: { y: 1, x: 2 } });
  const reordered = deriveIdempotencyKey('run-1', 2, 'call-1', { a: { x: 2, y: 1 }, b: 2 });
  assert.match(base, /^[0-9a-f]{64}$/);
  assert.equal(base, reordered, '规范化 JSON 应消除对象键顺序差异');

  const variants = new Set([
    base,
    deriveIdempotencyKey('run-2', 2, 'call-1', { a: { x: 2, y: 1 }, b: 2 }),
    deriveIdempotencyKey('run-1', 3, 'call-1', { a: { x: 2, y: 1 }, b: 2 }),
    deriveIdempotencyKey('run-1', 2, 'call-2', { a: { x: 2, y: 1 }, b: 2 }),
    deriveIdempotencyKey('run-1', 2, 'call-1', { a: { x: 3, y: 1 }, b: 2 }),
  ]);
  assert.equal(variants.size, 5, '任一组成部分变化都必须产生不同幂等键');
});

test('ToolRegistry：注册校验、审批默认策略与 JSON Schema 描述', () => {
  const registry = new ToolRegistry();
  registry.register({
    name: 'echo',
    description: '回显文本',
    effect: 'read',
    schema: z.object({
      text: z.string().min(1),
      times: z.number().int().min(1).default(1),
    }),
    async execute(input) {
      return { text: input.text.repeat(input.times) };
    },
  });
  registry.register({
    name: 'danger',
    description: '不可逆操作',
    effect: 'write_irreversible',
    retry: { maxRetries: 3 },
    schema: z.object({ id: z.string().min(1) }),
    async execute(input) {
      return { ok: true, id: input.id };
    },
  });

  assert.equal(registry.size(), 2);
  assert.deepEqual(registry.names(), ['danger', 'echo']);
  assert.equal(registry.has('echo'), true);
  assert.equal(registry.has('missing'), false);
  assert.equal(registry.requiresApproval('danger'), true, 'write_irreversible 默认强制审批');
  assert.equal(registry.requiresApproval('echo'), false);
  assert.equal(registry.requiresApproval('missing'), false, '未知工具不进入审批，由 UNKNOWN_TOOL 交模型自愈');

  const danger = registry.get('danger');
  assert.ok(danger);
  assert.equal(danger.requiresApproval, true);
  assert.equal(danger.effect, 'write_irreversible');

  const descriptors = registry.getDescriptors();
  assert.equal(descriptors.length, 2);
  const echoDescriptor = descriptors.find((item) => item.name === 'echo');
  assert.ok(echoDescriptor);
  assert.equal(echoDescriptor.requiresApproval, false);
  assert.equal(echoDescriptor.parameters.type, 'object');
  const properties = echoDescriptor.parameters.properties;
  assert.ok(isRecord(properties));
  assert.ok('text' in properties);
  assert.ok('times' in properties);
  const dangerDescriptor = descriptors.find((item) => item.name === 'danger');
  assert.ok(dangerDescriptor);
  assert.equal(dangerDescriptor.requiresApproval, true);
  assert.equal(dangerDescriptor.effect, 'write_irreversible');

  assert.throws(
    () =>
      registry.register({
        name: 'echo',
        description: '重复注册',
        effect: 'read',
        schema: z.object({}),
        async execute() {
          return null;
        },
      }),
    /已注册/,
  );
  assert.equal(registry.unregister('echo'), true);
  assert.equal(registry.unregister('echo'), false);
});

test('ToolExecutor：参数校验失败、未知工具与钩子异常均返回结构化结果', async () => {
  const handlerCalls: number[] = [];
  const registry = new ToolRegistry();
  registry.register({
    name: 'add',
    description: '加法',
    effect: 'read',
    schema: z.object({ a: z.number(), b: z.number() }),
    async execute(input) {
      handlerCalls.push(input.a);
      return { sum: input.a + input.b };
    },
  });
  const executor = new ToolExecutor({ registry });
  const hookLog: string[] = [];
  const results = await executor.executeBatch(
    [
      { id: 'ok', name: 'add', args: { a: 1, b: 2 } },
      { id: 'bad-type', name: 'add', args: { a: 'x', b: 2 } },
      { id: 'missing-tool', name: 'not_registered', args: {} },
    ],
    {
      runId: 'run-tool-validate',
      step: 1,
      signal: new AbortController().signal,
      hooks: {
        onStart: (info) => {
          hookLog.push(`start:${info.call.id}`);
        },
        onComplete: (info) => {
          hookLog.push(`complete:${info.call.id}:${String(info.ok)}`);
        },
      },
    },
  );

  assert.equal(results.length, 3);
  assert.deepEqual(handlerCalls, [1], '校验失败与未知工具不得进入业务 handler');
  const [ok, bad, missing] = results;
  assert.ok(ok);
  assert.equal(ok.ok, true);
  assert.equal(ok.attempts, 1);
  assert.equal(ok.cached, false);
  assert.equal(ok.message.isError, false);
  assert.equal(ok.message.toolCallId, 'ok');
  assert.deepEqual(JSON.parse(ok.message.content) as unknown, {
    ok: true,
    tool: 'add',
    output: { sum: 3 },
  });

  assert.ok(bad);
  assert.equal(bad.ok, false);
  assert.equal(bad.attempts, 0);
  assert.equal(bad.error?.code, 'INVALID_ARGUMENTS');
  assert.equal(bad.error?.retryable, false);
  assert.equal(bad.message.isError, true);
  assert.equal(bad.message.meta?.errorCode, 'INVALID_ARGUMENTS');
  assert.equal(toolErrorCode(bad.message), 'INVALID_ARGUMENTS');
  assert.ok(bad.message.content.includes('参数校验失败'));

  assert.ok(missing);
  assert.equal(missing.ok, false);
  assert.equal(missing.attempts, 0);
  assert.equal(missing.effect, null);
  assert.equal(missing.error?.code, 'UNKNOWN_TOOL');
  assert.equal(missing.message.meta?.effect, 'unknown');
  assert.equal(toolErrorCode(missing.message), 'UNKNOWN_TOOL');

  assert.deepEqual(
    hookLog.filter((entry) => entry.startsWith('start:')).sort(),
    ['start:bad-type', 'start:missing-tool', 'start:ok'],
  );
  assert.ok(hookLog.includes('complete:ok:true'));
  assert.ok(hookLog.includes('complete:bad-type:false'));
  assert.ok(hookLog.includes('complete:missing-tool:false'));

  // 抛错钩子必须被隔离，不影响工具成功结果。
  const withThrowingHooks = await executor.execute(
    { id: 'hook-throw', name: 'add', args: { a: 2, b: 3 } },
    {
      runId: 'run-tool-validate',
      step: 2,
      signal: new AbortController().signal,
      hooks: {
        onStart() {
          throw new Error('onStart hook failure');
        },
        onComplete() {
          throw new Error('onComplete hook failure');
        },
      },
    },
  );
  assert.equal(withThrowingHooks.ok, true);
  assert.deepEqual(handlerCalls, [1, 2]);

  // 第二次以相同键执行应直接命中缓存。
  const cached = await executor.execute(
    { id: 'ok', name: 'add', args: { a: 1, b: 2 } },
    { runId: 'run-tool-validate', step: 1, signal: new AbortController().signal },
  );
  assert.equal(cached.ok, true);
  assert.equal(cached.cached, true);
  assert.equal(cached.attempts, 1);
  assert.deepEqual(handlerCalls, [1, 2], '缓存命中不得再次调用 handler');
});

test('ToolExecutor：有界并发执行并严格保持输入顺序', async () => {
  let active = 0;
  let maxActive = 0;
  const registry = new ToolRegistry();
  registry.register({
    name: 'work',
    description: '模拟异步工作',
    effect: 'read',
    schema: z.object({ id: z.number(), ms: z.number() }),
    async execute(input) {
      active += 1;
      maxActive = Math.max(maxActive, active);
      try {
        await delay(input.ms);
        return { id: input.id };
      } finally {
        active -= 1;
      }
    },
  });
  const executor = new ToolExecutor({ registry, maxConcurrency: 2 });
  const durations = [40, 10, 30, 5, 20];
  const calls: ToolCall[] = durations.map((ms, index) => ({
    id: `work-${index + 1}`,
    name: 'work',
    args: { id: index + 1, ms },
  }));
  const results = await executor.executeBatch(calls, {
    runId: 'run-concurrency',
    step: 1,
    signal: new AbortController().signal,
  });

  assert.equal(results.length, calls.length);
  assert.equal(maxActive, 2, '并发数应恰好达到且不超过 maxConcurrency=2');
  for (let index = 0; index < results.length; index += 1) {
    const result = results[index];
    const call = calls[index];
    assert.ok(result);
    assert.ok(call);
    assert.equal(result.ok, true);
    assert.equal(result.message.toolCallId, call.id, '结果顺序必须与输入一致');
    const parsed = JSON.parse(result.message.content) as { output?: { id?: number } };
    assert.equal(parsed.output?.id, index + 1);
    assert.equal(result.idempotencyKey, deriveIdempotencyKey('run-concurrency', 1, call.id, call.args));
  }
});

test('ToolExecutor：超时重试、可重试错误恢复与不可逆写入禁止重试', async () => {
  const registry = new ToolRegistry();
  let flakyCalls = 0;
  registry.register({
    name: 'flaky',
    description: '第一次失败第二次成功',
    effect: 'read',
    retry: { maxRetries: 2, baseDelayMs: 1, maxDelayMs: 5, backoffFactor: 2, jitterRatio: 0 },
    schema: z.object({ value: z.number() }),
    async execute(input) {
      flakyCalls += 1;
      if (flakyCalls === 1) {
        throw new ToolExecutionError('瞬时网络错误', { code: 'TEMP_NETWORK', retryable: true });
      }
      return { doubled: input.value * 2 };
    },
  });

  let slowCalls = 0;
  registry.register({
    name: 'slow',
    description: '总是超时',
    effect: 'read',
    timeoutMs: 15,
    retry: { maxRetries: 1, baseDelayMs: 2, maxDelayMs: 2, backoffFactor: 2, jitterRatio: 0 },
    schema: z.object({}),
    async execute(_input, context) {
      slowCalls += 1;
      return new Promise<never>((_resolve, reject) => {
        context.signal.addEventListener(
          'abort',
          () => {
            reject(new Error('handler 感知到超时中止'));
          },
          { once: true },
        );
      });
    },
  });

  let irreversibleCalls = 0;
  registry.register({
    name: 'irreversible',
    description: '不可逆但抛可重试错误',
    effect: 'write_irreversible',
    retry: { maxRetries: 3, baseDelayMs: 1, maxDelayMs: 2, jitterRatio: 0 },
    schema: z.object({ id: z.string() }),
    async execute() {
      irreversibleCalls += 1;
      throw new ToolExecutionError('不可逆操作失败', { code: 'IRREVERSIBLE_FAIL', retryable: true });
    },
  });

  const executor = new ToolExecutor({ registry, random: () => 0.5 });
  const signal = new AbortController().signal;

  // 1) 可重试瞬时失败：1 次重试后成功，钩子记录重试调度。
  const flakyRetries: Array<{ attempt: number; nextAttempt: number; delayMs: number; code: string }> = [];
  let flakyStarts = 0;
  const flakyResult = await executor.execute(
    { id: 'flaky-1', name: 'flaky', args: { value: 21 } },
    {
      runId: 'run-retry',
      step: 1,
      signal,
      hooks: {
        onStart: () => {
          flakyStarts += 1;
        },
        onRetry: (info) => {
          flakyRetries.push({
            attempt: info.attempt,
            nextAttempt: info.nextAttempt,
            delayMs: info.delayMs,
            code: info.error.code,
          });
        },
      },
    },
  );
  assert.equal(flakyResult.ok, true);
  assert.equal(flakyResult.attempts, 2);
  assert.equal(flakyCalls, 2);
  assert.equal(flakyStarts, 1, 'onStart 按调用触发一次，而不是按尝试次数');
  assert.deepEqual(flakyRetries, [{ attempt: 1, nextAttempt: 2, delayMs: 1, code: 'TEMP_NETWORK' }]);
  assert.equal(flakyResult.message.meta?.attempts, 2);
  assert.equal(flakyResult.message.meta?.errorCode, undefined);
  assert.deepEqual(JSON.parse(flakyResult.message.content) as unknown, {
    ok: true,
    tool: 'flaky',
    output: { doubled: 42 },
  });

  // 2) 单次尝试超时（TOOL_TIMEOUT 可重试）：按策略重试一次后仍超时，返回结构化错误。
  const timeoutRetries: Array<{ attempt: number; code: string }> = [];
  const timeoutResult = await executor.execute(
    { id: 'slow-1', name: 'slow', args: {} },
    {
      runId: 'run-timeout',
      step: 1,
      signal,
      hooks: {
        onRetry: (info) => {
          timeoutRetries.push({ attempt: info.attempt, code: info.error.code });
        },
      },
    },
  );
  assert.equal(timeoutResult.ok, false);
  assert.equal(timeoutResult.error?.code, 'TOOL_TIMEOUT');
  assert.equal(timeoutResult.error?.retryable, true);
  assert.equal(timeoutResult.attempts, 2);
  assert.equal(slowCalls, 2);
  assert.deepEqual(timeoutRetries, [{ attempt: 1, code: 'TOOL_TIMEOUT' }]);
  assert.equal(timeoutResult.message.isError, true);
  assert.equal(toolErrorCode(timeoutResult.message), 'TOOL_TIMEOUT');

  // 3) write_irreversible 即使抛可重试错误且配置 maxRetries=3，也被强制为 0 次重试。
  const irreversibleRetries: string[] = [];
  const irreversibleResult = await executor.execute(
    { id: 'irr-1', name: 'irreversible', args: { id: 'rec-1' } },
    {
      runId: 'run-irreversible',
      step: 1,
      signal,
      hooks: {
        onRetry: (info) => {
          irreversibleRetries.push(info.error.code);
        },
      },
    },
  );
  assert.equal(irreversibleResult.ok, false);
  assert.equal(irreversibleResult.attempts, 1);
  assert.equal(irreversibleCalls, 1);
  assert.equal(irreversibleRetries.length, 0);
  assert.equal(irreversibleResult.error?.code, 'IRREVERSIBLE_FAIL');
  assert.equal(irreversibleResult.error?.retryable, true);
});

test('ToolExecutor：幂等缓存与同键并发 in-flight 去重', async () => {
  let calls = 0;
  const registry = new ToolRegistry();
  registry.register({
    name: 'count',
    description: '计数副作用',
    effect: 'read',
    schema: z.object({ value: z.number() }),
    async execute(input) {
      calls += 1;
      await delay(20);
      return { value: input.value, calls };
    },
  });
  const executor = new ToolExecutor({ registry, maxConcurrency: 2 });
  const signal = new AbortController().signal;
  const call: ToolCall = { id: 'same-id', name: 'count', args: { value: 7 } };
  const expectedKey = deriveIdempotencyKey('run-idem', 3, 'same-id', { value: 7 });

  // 同一批内两个完全相同的 toolCallId + args（相同幂等键）并发执行：handler 只运行一次。
  const batch = await executor.executeBatch([call, { ...call, args: { value: 7 } }], {
    runId: 'run-idem',
    step: 3,
    signal,
  });
  assert.equal(calls, 1, '同键并发调用必须共享一次执行');
  const [first, second] = batch;
  assert.ok(first);
  assert.ok(second);
  assert.equal(first.ok, true);
  assert.equal(second.ok, true);
  assert.equal(first.idempotencyKey, expectedKey);
  assert.equal(second.idempotencyKey, expectedKey);
  assert.equal(first.message.meta?.idempotencyKey, expectedKey);
  assert.equal(second.message.meta?.idempotencyKey, expectedKey);
  assert.equal(batch.filter((item) => item.deduplicated).length, 1, '一个执行，一个并发去重');
  assert.equal(batch.filter((item) => !item.cached).length, 1, '原始执行不算缓存命中');
  assert.equal(batch.filter((item) => item.attempts === 1).length, 2);

  // 完成后再次用同一幂等键调用：命中缓存，不再触发 handler。
  const cached = await executor.execute(call, { runId: 'run-idem', step: 3, signal });
  assert.equal(calls, 1);
  assert.equal(cached.ok, true);
  assert.equal(cached.cached, true);
  assert.equal(cached.deduplicated, false);
  assert.equal(cached.attempts, 1);
  assert.equal(cached.durationMs, 0);
  assert.equal(cached.message.meta?.originalDurationMs !== undefined, true);

  // 参数变化 -> 幂等键变化 -> 作为新的调用执行。
  const different = await executor.execute(
    { id: 'same-id', name: 'count', args: { value: 8 } },
    { runId: 'run-idem', step: 3, signal },
  );
  assert.equal(calls, 2);
  assert.equal(different.cached, false);
  assert.equal(different.deduplicated, false);
  assert.notEqual(different.idempotencyKey, expectedKey);
});

test('ToolExecutor：预中止与批次中途取消均返回 ABORTED，且不再调度后续调用', async () => {
  const started: string[] = [];
  let abortedCount = 0;
  const registry = new ToolRegistry();
  registry.register({
    name: 'wait_abort',
    description: '等待取消信号',
    effect: 'read',
    retry: { maxRetries: 2, baseDelayMs: 1, maxDelayMs: 2, jitterRatio: 0 },
    schema: z.object({ id: z.string() }),
    async execute(input, context) {
      started.push(input.id);
      return new Promise<never>((_resolve, reject) => {
        const onAbort = (): void => {
          abortedCount += 1;
          reject(new Error('handler 收到取消'));
        };
        if (context.signal.aborted) {
          onAbort();
          return;
        }
        context.signal.addEventListener('abort', onAbort, { once: true });
      });
    },
  });
  const executor = new ToolExecutor({ registry, maxConcurrency: 1 });

  // 1) 调用前已中止：不领取任何调用、不触发 onStart、不进入 handler。
  const preController = new AbortController();
  preController.abort(new Error('预取消'));
  let preStartHooks = 0;
  const preResults = await executor.executeBatch(
    [
      { id: 'pre-1', name: 'wait_abort', args: { id: 'pre-1' } },
      { id: 'pre-2', name: 'wait_abort', args: { id: 'pre-2' } },
    ],
    {
      runId: 'run-pre-abort',
      step: 1,
      signal: preController.signal,
      hooks: {
        onStart: () => {
          preStartHooks += 1;
        },
      },
    },
  );
  assert.equal(preStartHooks, 0);
  assert.equal(started.length, 0);
  assert.equal(abortedCount, 0);
  assert.equal(preResults.length, 2);
  for (const [index, result] of preResults.entries()) {
    const expectedId = `pre-${index + 1}`;
    assert.equal(result.ok, false);
    assert.equal(result.aborted, true);
    assert.equal(result.attempts, 0);
    assert.equal(result.error?.code, 'ABORTED');
    assert.equal(result.message.meta?.aborted, true);
    assert.equal(toolErrorCode(result.message), 'ABORTED');
    assert.equal(
      result.idempotencyKey,
      deriveIdempotencyKey('run-pre-abort', 1, expectedId, { id: expectedId }),
    );
    assert.ok(result.message.content.includes('预取消'));
  }

  // 2) 中途取消：maxConcurrency=1 下第一个调用执行中，第二个调用永远不会进入 handler/onStart。
  const controller = new AbortController();
  let midStartHooks = 0;
  const batchPromise = executor.executeBatch(
    [
      { id: 'mid-1', name: 'wait_abort', args: { id: 'mid-1' } },
      { id: 'mid-2', name: 'wait_abort', args: { id: 'mid-2' } },
    ],
    {
      runId: 'run-mid-abort',
      step: 1,
      signal: controller.signal,
      hooks: {
        onStart: () => {
          midStartHooks += 1;
        },
      },
    },
  );
  await delay(10);
  controller.abort(new Error('批次取消'));
  const midResults = await batchPromise;
  assert.deepEqual(started, ['mid-1']);
  assert.equal(midStartHooks, 1, '被取消后尚未调度的调用不得触发 onStart');
  assert.equal(abortedCount, 1);
  const [midFirst, midSecond] = midResults;
  assert.ok(midFirst);
  assert.ok(midSecond);
  assert.equal(midFirst.aborted, true);
  assert.equal(midFirst.error?.code, 'ABORTED');
  assert.equal(midFirst.attempts, 1, '已开始的尝试被中止，不触发重试');
  assert.equal(midSecond.aborted, true);
  assert.equal(midSecond.error?.code, 'ABORTED');
  assert.equal(midSecond.attempts, 0);
  assert.ok(midSecond.message.content.includes('批次取消'));

  // attachApprovalAudit 保留原消息字段并深拷贝审计对象。
  const baseMessage: ToolMessage = {
    role: 'tool',
    toolCallId: 'mid-1',
    toolName: 'wait_abort',
    content: '{}',
    meta: { runId: 'run-mid-abort' },
  };
  const audit: ApprovalAudit = {
    action: 'editArgs',
    decidedAt: new Date().toISOString(),
    decidedBy: 'reviewer',
    reason: '调整参数',
    originalArgs: { id: 'old' },
    editedArgs: { id: 'new' },
  };
  const withAudit = attachApprovalAudit(baseMessage, audit);
  assert.equal(withAudit.meta?.approved, true);
  assert.equal(withAudit.meta?.runId, 'run-mid-abort');
  assert.notEqual(withAudit.meta?.approval, audit);
  assert.deepEqual(withAudit.meta?.approval, audit);
  assert.equal(baseMessage.meta?.approval, undefined);
});

// ───────────────────────────── 上下文压缩器测试 ─────────────────────────────

test('ContextCompactor：超长工具输出引用化截断、meta.truncated 与重复压缩幂等', () => {
  const compactor = new ContextCompactor({ maxContextTokens: 100_000, maxToolOutputTokens: 128 });
  const originalContent = `BEGIN-${'x'.repeat(3000)}-END`;
  const messages: Message[] = [
    { role: 'user', content: '请读取大输出' },
    {
      role: 'tool',
      toolCallId: 'call-long',
      toolName: 'noisy_tool',
      content: originalContent,
      meta: { runId: 'run-trunc', step: 1, toolCallId: 'call-long' },
    },
  ];
  const result = compactor.compact(messages);

  assert.equal(result.compacted, true);
  assert.equal(result.truncatedToolOutputs, 1);
  assert.equal(result.summarizedTurns, 0);
  assert.equal(result.summarizedMessages, 0);
  assert.ok(result.beforeTokens > result.afterTokens);
  assert.equal(result.withinBudget, true);

  const truncated = result.messages[1];
  assert.ok(truncated);
  assert.equal(truncated.role, 'tool');
  if (truncated.role === 'tool') {
    assert.equal(truncated.meta?.truncated, true);
    assert.equal(truncated.meta?.reference, 'tool://run-trunc/call-long/output');
    assert.equal(typeof truncated.meta?.originalTokens, 'number');
    assert.equal(truncated.meta?.originalChars, Array.from(originalContent).length);
    assert.ok(truncated.content.includes('tool://run-trunc/call-long/output'));
    assert.ok(truncated.content.includes('[工具输出已截断并引用化]'));
    assert.ok(truncated.content.includes('摘要:'));
    assert.ok(truncated.content.includes('--- 头部 ---'));
    assert.ok(truncated.content.includes('--- 尾部 ---'));
    assert.ok(truncated.content.includes('BEGIN-'));
    assert.ok(truncated.content.includes('-END'));
    assert.ok(truncated.content.length < originalContent.length);
    assert.equal(truncated.toolCallId, 'call-long');
    assert.equal(truncated.meta?.runId, 'run-trunc');
  }
  // 原始输入不得被修改。
  const originalTool = messages[1];
  assert.ok(originalTool?.role === 'tool');
  assert.equal(originalTool.content, originalContent);
  assert.equal(originalTool.meta?.truncated, undefined);

  // 再次压缩：已截断消息直接跳过，结果幂等。
  const second = compactor.compact(result.messages);
  assert.equal(second.truncatedToolOutputs, 0);
  assert.equal(second.compacted, false);
  const secondTool = second.messages[1];
  assert.ok(secondTool?.role === 'tool');
  if (secondTool.role === 'tool' && truncated.role === 'tool') {
    assert.equal(secondTool.content, truncated.content);
    assert.equal(secondTool.meta?.truncated, true);
    assert.equal(secondTool.meta?.reference, truncated.meta?.reference);
  }
});

test('ContextCompactor：摘要压缩保留 system、最近 K 轮与完整已审批工具交换组', () => {
  const compactor = new ContextCompactor({
    maxContextTokens: 500,
    recentTurns: 2,
    maxToolOutputTokens: 1000,
    summaryMaxTokens: 140,
  });
  const now = new Date().toISOString();
  const approvedAudit: ApprovalAudit = {
    action: 'editArgs',
    decidedAt: now,
    decidedBy: 'reviewer',
    reason: '改为 active',
    originalArgs: { id: 'rec-1', status: 'archived' },
    editedArgs: { id: 'rec-1', status: 'active' },
  };
  const messages: Message[] = [
    { role: 'system', content: 'SYS-KEEP 系统指令' },
    { role: 'user', content: `旧轮1：请更新记录-${'甲'.repeat(120)}` },
    {
      role: 'assistant',
      content: null,
      toolCalls: [{ id: 'old-approved', name: 'update_record', args: { id: 'rec-1', status: 'archived' } }],
    },
    {
      role: 'tool',
      toolCallId: 'old-approved',
      toolName: 'update_record',
      content: JSON.stringify({ ok: true, output: { updated: true, id: 'rec-1' } }),
      isError: false,
      meta: {
        runId: 'run-compact',
        step: 1,
        toolCallId: 'old-approved',
        toolName: 'update_record',
        idempotencyKey: 'key-approved',
        approved: true,
        approval: approvedAudit,
      },
    },
    { role: 'assistant', content: `旧轮1完成-${'乙'.repeat(80)}` },
    { role: 'user', content: `旧轮2：查询天气-${'丙'.repeat(120)}` },
    {
      role: 'assistant',
      content: null,
      toolCalls: [{ id: 'old-unapproved', name: 'get_weather', args: { city: '北京' } }],
    },
    {
      role: 'tool',
      toolCallId: 'old-unapproved',
      toolName: 'get_weather',
      content: JSON.stringify({ ok: true, output: { city: '北京', condition: '多云' } }),
      isError: false,
      meta: {
        runId: 'run-compact',
        step: 2,
        toolCallId: 'old-unapproved',
        toolName: 'get_weather',
        idempotencyKey: 'key-unapproved',
      },
    },
    { role: 'assistant', content: '旧轮2完成' },
    { role: 'user', content: '最近轮3：继续' },
    { role: 'assistant', content: '最近回答3' },
    { role: 'user', content: '最近轮4：总结' },
    { role: 'assistant', content: '最近回答4' },
  ];
  const originalLength = messages.length;
  const result = compactor.compact(messages);

  assert.equal(messages.length, originalLength, '不得修改调用方传入的消息数组');
  assert.equal(result.compacted, true);
  assert.equal(result.summarizedTurns, 2);
  assert.equal(result.summarizedMessages, 6);
  assert.equal(result.preservedApprovedToolCalls, 1);
  assert.equal(result.truncatedToolOutputs, 0);
  assert.ok(result.beforeTokens > 500, '测试数据应确实超过上下文阈值');
  assert.ok(result.afterTokens < result.beforeTokens);
  assert.equal(result.withinBudget, true);

  assert.deepEqual(
    result.messages.map((message) => message.role),
    ['system', 'user', 'assistant', 'tool', 'user', 'assistant', 'user', 'assistant'],
  );
  assert.deepEqual(result.messages[0], { role: 'system', content: 'SYS-KEEP 系统指令' });

  const summaryMessage = result.messages[1];
  assert.ok(summaryMessage?.role === 'user');
  if (summaryMessage.role === 'user') {
    assert.equal(summaryMessage.meta?.compacted, true);
    assert.equal(summaryMessage.meta?.kind, 'context_summary');
    assert.ok(summaryMessage.content.includes('<context_summary>'));
    assert.ok(summaryMessage.content.includes('</context_summary>'));
  }
  assert.ok(result.summary);
  assert.equal(result.summary.type, 'context_compaction_summary');
  assert.equal(result.summary.summarizedTurns, 2);
  assert.equal(result.summary.preservedApprovedToolCalls, 1);
  assert.ok(result.summary.previousSummaries.length === 0);

  // 已审批的旧交换组必须成对完整保留：assistant(tool_calls) 紧跟对应 tool 响应。
  const keptAssistant = result.messages[2];
  const keptTool = result.messages[3];
  assert.ok(keptAssistant?.role === 'assistant');
  assert.ok(keptTool?.role === 'tool');
  if (keptAssistant.role === 'assistant' && keptTool.role === 'tool') {
    assert.equal(keptAssistant.toolCalls?.[0]?.id, 'old-approved');
    assert.equal(keptTool.toolCallId, 'old-approved');
    assert.equal(keptTool.meta?.approved, true);
    assert.deepEqual(keptTool.meta?.approval, approvedAudit);
  }

  // 未审批的旧工具消息不得以孤立形式残留；最近两轮完整保留。
  const toolCallIds = result.messages
    .filter((message): message is ToolMessage => message.role === 'tool')
    .map((message) => message.toolCallId);
  assert.deepEqual(toolCallIds, ['old-approved']);
  const recentUserContents = result.messages
    .filter((message): message is Extract<Message, { role: 'user' }> => message.role === 'user' && message.meta?.compacted !== true)
    .map((message) => message.content);
  assert.deepEqual(recentUserContents, ['最近轮3：继续', '最近轮4：总结']);
  // 组装结果不得出现孤立 tool 消息。
  for (let index = 0; index < result.messages.length; index += 1) {
    const message = result.messages[index];
    if (message?.role === 'tool') {
      let previous = index - 1;
      while (previous >= 0 && result.messages[previous]?.role === 'tool') {
        previous -= 1;
      }
      const previousMessage = previous >= 0 ? result.messages[previous] : undefined;
      assert.ok(previousMessage?.role === 'assistant');
      if (previousMessage.role === 'assistant') {
        assert.ok(previousMessage.toolCalls?.some((call) => call.id === message.toolCallId) === true);
      }
    }
  }
});

test('ContextCompactor：历史摘要不占用最近 K 轮名额，并合并进新的摘要消息', () => {
  const compactor = new ContextCompactor({
    maxContextTokens: 400,
    recentTurns: 2,
    maxToolOutputTokens: 1000,
    summaryMaxTokens: 220,
  });
  const messages: Message[] = [
    { role: 'system', content: 'SYS' },
    {
      role: 'user',
      content: `<context_summary>${'x'.repeat(2000)}</context_summary>`,
      meta: { compacted: true, kind: 'context_summary' },
    },
    { role: 'user', content: 'A-QUESTION' },
    { role: 'assistant', content: 'A-ANSWER' },
    { role: 'user', content: 'B-QUESTION' },
    { role: 'assistant', content: 'B-ANSWER' },
  ];
  const result = compactor.compact(messages);

  assert.equal(result.compacted, true);
  assert.equal(result.summarizedTurns, 0, '历史摘要不应被当成一轮普通 user 对话');
  assert.equal(result.summarizedMessages, 1, '仅合并历史摘要本身');
  assert.equal(result.withinBudget, true);

  const compactedMessages = result.messages.filter(
    (message) => message.role === 'user' && message.meta?.compacted === true,
  );
  assert.equal(compactedMessages.length, 1, '新的摘要消息应替代旧摘要，而不是同时保留两条');
  assert.deepEqual(
    result.messages.map((message) => message.role),
    ['system', 'user', 'user', 'assistant', 'user', 'assistant'],
  );
  const recentUserContents = result.messages
    .filter((message): message is Extract<Message, { role: 'user' }> => message.role === 'user' && message.meta?.compacted !== true)
    .map((message) => message.content);
  assert.deepEqual(recentUserContents, ['A-QUESTION', 'B-QUESTION'], '最近两轮都必须保留');
  assert.ok(result.summary);
  assert.equal(result.summary.previousSummaries.length, 1);
  assert.ok(result.summary.previousSummaries[0]?.includes('x'));
});

// ───────────────────────────── AgentRuntime 核心路径测试 ─────────────────────────────

test('AgentRuntime：多轮工具调用、Usage 累加、事件字段与检查点完成态', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const llm = new MockLlmAdapter((request) => {
    if (request.step === 1) {
      return toolCallsResponse(
        [
          { id: 'c-weather-sh', name: 'get_weather', args: { city: '上海' } },
          { id: 'c-weather-bj', name: 'get_weather', args: { city: '北京' } },
        ],
        120,
        0.01,
      );
    }
    return finalResponse('上海晴，北京多云。', 80, 0.02);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createTestRegistry(stats),
    systemPrompt: '你是一个严谨的助手。',
    budget: { maxSteps: 6, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5, softCostUsd: 4 },
  });
  const runId = 'run-multi-step';
  const events: RuntimeEvent[] = [];
  const result = await runtime.run({
    runId,
    prompt: '查询上海和北京的天气。',
    onEvent: (event) => {
      events.push(event);
    },
  });

  assert.equal(result.status, RunStatus.Completed);
  assert.equal(result.finalMessage, '上海晴，北京多云。');
  assert.equal(result.steps, 2);
  assert.equal(result.toolCalls, 2);
  assert.equal(result.usage.totalTokens, 200);
  assert.ok(Math.abs((result.usage.costUsd ?? 0) - 0.03) < 1e-9);
  assert.equal(result.error, undefined);
  assert.equal(result.pendingApproval, undefined);
  assert.deepEqual(stats.weather, ['上海', '北京']);
  // 初始 v1 -> 工具批次落盘 v2 -> 工具结算 v3 -> 完成态 v4
  assert.equal(result.checkpointVersion, 4);

  assert.deepEqual(
    result.messages.map((message) => message.role),
    ['system', 'user', 'assistant', 'tool', 'tool', 'assistant'],
  );
  const assistantWithCalls = result.messages[2];
  assert.ok(assistantWithCalls?.role === 'assistant');
  if (assistantWithCalls.role === 'assistant') {
    assert.deepEqual(assistantWithCalls.toolCalls?.map((call) => call.id), ['c-weather-sh', 'c-weather-bj']);
  }
  const toolSh = findToolMessage(result.messages, 'c-weather-sh');
  const toolBj = findToolMessage(result.messages, 'c-weather-bj');
  assert.ok(toolSh);
  assert.ok(toolBj);
  assert.equal(toolSh.isError, false);
  assert.equal(
    toolSh.meta?.idempotencyKey,
    deriveIdempotencyKey(runId, 1, 'c-weather-sh', { city: '上海' }),
  );
  assert.equal(
    toolBj.meta?.idempotencyKey,
    deriveIdempotencyKey(runId, 1, 'c-weather-bj', { city: '北京' }),
  );
  assert.equal(result.messages[5]?.role, 'assistant');
  if (result.messages[5]?.role === 'assistant') {
    assert.equal(result.messages[5].content, '上海晴，北京多云。');
  }

  assertAllEventEnvelopes(events, runId);
  assert.equal(events[0]?.type, 'run_started');
  assert.equal(events[events.length - 1]?.type, 'run_completed');
  assert.deepEqual(
    filterEvents(events, 'checkpoint_saved').map((event) => event.version),
    [2, 3, 4],
  );
  assert.equal(filterEvents(events, 'step_started').length, 2);
  assert.equal(filterEvents(events, 'llm_completed').length, 2);
  assert.deepEqual(
    filterEvents(events, 'tool_call_started').map((event) => event.toolCallId).sort(),
    ['c-weather-bj', 'c-weather-sh'],
  );
  assert.deepEqual(
    filterEvents(events, 'tool_call_completed').map((event) => event.toolCallId).sort(),
    ['c-weather-bj', 'c-weather-sh'],
  );
  const completedEvent = findEvent(events, 'run_completed');
  assert.ok(completedEvent);
  assert.equal(completedEvent.status, RunStatus.Completed);
  assert.equal(completedEvent.finalMessage, '上海晴，北京多云。');
  assert.equal(completedEvent.step, 2);

  const checkpoint = await store.load(runId);
  assert.ok(checkpoint);
  assert.equal(checkpoint.status, RunStatus.Completed);
  assert.equal(checkpoint.version, result.checkpointVersion);
  assert.equal(checkpoint.finalMessage, '上海晴，北京多云。');
  assert.equal(checkpoint.pendingApproval, undefined);
});

test('AgentRuntime：工具参数校验失败后由模型根据结构化错误自愈', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const llmCalls: number[] = [];
  let sawInvalid = false;
  const llm = new MockLlmAdapter((request) => {
    llmCalls.push(request.step);
    if (request.step === 1) {
      return toolCallsResponse([{ id: 'bad-weather', name: 'get_weather', args: { city: '' } }], 30);
    }
    if (request.step === 2) {
      const badResult = findToolMessage(request.messages, 'bad-weather');
      assert.ok(badResult);
      assert.equal(badResult.isError, true);
      assert.equal(toolErrorCode(badResult), 'INVALID_ARGUMENTS');
      assert.equal(badResult.meta?.errorCode, 'INVALID_ARGUMENTS');
      assert.deepEqual(stats.weather, [], '参数非法时业务 handler 不得执行');
      sawInvalid = true;
      return toolCallsResponse([{ id: 'good-weather', name: 'get_weather', args: { city: '北京' } }], 30);
    }
    const goodResult = findToolMessage(request.messages, 'good-weather');
    assert.ok(goodResult);
    assert.equal(goodResult.isError, false);
    assert.deepEqual(stats.weather, ['北京']);
    return finalResponse('北京当前多云。', 20);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 6, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const runId = 'run-self-heal';
  const events: RuntimeEvent[] = [];
  const result = await runtime.run({
    runId,
    prompt: '查询北京天气。',
    onEvent: (event) => {
      events.push(event);
    },
  });

  assert.equal(sawInvalid, true);
  assert.equal(result.status, RunStatus.Completed);
  assert.equal(result.finalMessage, '北京当前多云。');
  assert.equal(result.steps, 3);
  assert.equal(result.toolCalls, 2);
  assert.deepEqual(llmCalls, [1, 2, 3]);
  assert.deepEqual(stats.weather, ['北京']);
  const badTool = findToolMessage(result.messages, 'bad-weather');
  const goodTool = findToolMessage(result.messages, 'good-weather');
  assert.ok(badTool);
  assert.ok(goodTool);
  assert.equal(badTool.meta?.attempts, 0);
  assert.equal(badTool.meta?.errorCode, 'INVALID_ARGUMENTS');
  assert.equal(goodTool.meta?.errorCode, undefined);
  assert.equal(
    goodTool.meta?.idempotencyKey,
    deriveIdempotencyKey(runId, 2, 'good-weather', { city: '北京' }),
  );
  assertAllEventEnvelopes(events, runId);
  const completedTools = filterEvents(events, 'tool_call_completed');
  const badCompleted = completedTools.find((event) => event.toolCallId === 'bad-weather');
  assert.ok(badCompleted);
  assert.equal(badCompleted.ok, false);
  assert.equal(badCompleted.errorCode, 'INVALID_ARGUMENTS');
  assert.equal(badCompleted.attempts, 0);
  assert.equal(filterEvents(events, 'tool_retry_scheduled').length, 0);
});

test('AgentRuntime：HITL 挂起、editArgs 审计、reject 补齐 tool 消息、approve 后整批恢复', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  let llmCalls = 0;
  const llm = new MockLlmAdapter((request) => {
    llmCalls += 1;
    if (request.step === 1) {
      return toolCallsResponse(
        [
          { id: 'call-update', name: 'update_record', args: { id: 'rec-1', status: 'archived' } },
          { id: 'call-delete-1', name: 'delete_record', args: { id: 'rec-2', reason: '疑似重复' } },
          { id: 'call-delete-2', name: 'delete_record', args: { id: 'rec-3', reason: '确认废弃' } },
        ],
        100,
      );
    }
    const tools = trailingToolMessages(request.messages);
    assert.equal(tools.length, 3, '恢复后模型必须看到整批 3 条 tool 响应');
    assert.deepEqual(tools.map((message) => message.toolCallId), [
      'call-update',
      'call-delete-1',
      'call-delete-2',
    ]);
    const rejected = findToolMessage(request.messages, 'call-delete-1');
    assert.equal(toolErrorCode(rejected), 'TOOL_REJECTED');
    return finalResponse('审批结算完成。', 50);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 6, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const runId = 'run-hitl';
  const events: RuntimeEvent[] = [];
  const record = (event: RuntimeEvent): void => {
    events.push(event);
  };

  const waiting = await runtime.run({ runId, prompt: '归档 rec-1 并清理 rec-2、rec-3。', onEvent: record });
  assert.equal(waiting.status, RunStatus.WaitingApproval);
  assert.equal(waiting.steps, 1);
  assert.equal(waiting.toolCalls, 0, '等待审批期间不得结算工具调用');
  assert.equal(waiting.pendingApproval?.calls.length, 3);
  assert.deepEqual(
    waiting.pendingApproval?.calls.map((call) => ({
      id: call.toolCallId,
      effect: call.effect,
      requiresApproval: call.requiresApproval,
      approval: call.approval,
    })),
    [
      { id: 'call-update', effect: 'write_idempotent', requiresApproval: true, approval: undefined },
      { id: 'call-delete-1', effect: 'write_irreversible', requiresApproval: true, approval: undefined },
      { id: 'call-delete-2', effect: 'write_irreversible', requiresApproval: true, approval: undefined },
    ],
  );
  assert.deepEqual(stats, emptyStats(), '审批全部完成前不得执行任何工具（包括只读）');
  assert.equal(llmCalls, 1);
  const requested = findEvent(events, 'approval_requested');
  assert.ok(requested);
  assert.equal(requested.step, 1);
  assert.equal(requested.approvals.length, 3);
  assert.equal(requested.pendingApproval.calls.length, 3);
  const suspended = findEvent(events, 'run_suspended');
  assert.ok(suspended);
  assert.equal(suspended.status, RunStatus.WaitingApproval);
  assert.equal(suspended.pendingApproval.calls.length, 3);

  // 决策 1：editArgs——记录审计、更新待执行参数；仍有 2 个未决审批，不执行整批工具。
  const editEvents: RuntimeEvent[] = [];
  const afterEdit = await runtime.resumeAfterApproval(
    runId,
    {
      toolCallId: 'call-update',
      action: 'editArgs',
      editedArgs: { id: 'rec-1', status: 'active', note: '人工核对：记录仍在使用' },
      reason: '记录仍在使用，不能归档',
      decidedBy: 'ops-reviewer',
    },
    {
      onEvent: (event) => {
        editEvents.push(event);
      },
    },
  );
  assert.equal(afterEdit.status, RunStatus.WaitingApproval);
  assert.deepEqual(stats, emptyStats());
  const editedCall = afterEdit.pendingApproval?.calls.find((call) => call.toolCallId === 'call-update');
  assert.ok(editedCall);
  assert.deepEqual(editedCall.args, { id: 'rec-1', status: 'active', note: '人工核对：记录仍在使用' });
  assert.equal(editedCall.approval?.action, 'editArgs');
  assert.deepEqual(editedCall.approval?.originalArgs, { id: 'rec-1', status: 'archived' });
  assert.deepEqual(editedCall.approval?.editedArgs, editedCall.args);
  assert.equal(editedCall.approval?.reason, '记录仍在使用，不能归档');
  assert.equal(editedCall.approval?.decidedBy, 'ops-reviewer');
  assert.equal(typeof editedCall.approval?.decidedAt, 'string');
  const editResolved = findEvent(editEvents, 'approval_resolved');
  assert.ok(editResolved);
  assert.equal(editResolved.action, 'editArgs');
  assert.equal(editResolved.remainingApprovals, 2);
  assert.deepEqual(editResolved.originalArgs, { id: 'rec-1', status: 'archived' });
  assert.deepEqual(editResolved.editedArgs, { id: 'rec-1', status: 'active', note: '人工核对：记录仍在使用' });
  assert.equal(findEvent(editEvents, 'run_suspended')?.type, 'run_suspended');
  assert.equal(findEvent(editEvents, 'approval_requested'), undefined, '部分决策不重复发起审批请求');
  assertAllEventEnvelopes(editEvents, runId);

  // 决策 2：reject 缺少 reason 是非法的，且不得修改检查点版本。
  const beforeInvalidReject = await store.load(runId);
  assert.ok(beforeInvalidReject);
  await assert.rejects(
    runtime.resumeAfterApproval(runId, {
      toolCallId: 'call-delete-1',
      action: 'reject',
      reason: '   ',
    }),
    ApprovalDecisionError,
  );
  const afterInvalidReject = await store.load(runId);
  assert.ok(afterInvalidReject);
  assert.equal(afterInvalidReject.version, beforeInvalidReject.version);
  assert.equal(afterInvalidReject.status, RunStatus.WaitingApproval);

  // 合法的 reject：仍剩 1 个未决审批，继续挂起。
  const rejectEvents: RuntimeEvent[] = [];
  const afterReject = await runtime.resumeAfterApproval(
    runId,
    { toolCallId: 'call-delete-1', action: 'reject', reason: '证据不足，暂不删除', decidedBy: 'ops-reviewer' },
    {
      onEvent: (event) => {
        rejectEvents.push(event);
      },
    },
  );
  assert.equal(afterReject.status, RunStatus.WaitingApproval);
  assert.deepEqual(stats, emptyStats(), '仍有未决审批时整批工具都不得提前执行');
  const rejectedCall = afterReject.pendingApproval?.calls.find((call) => call.toolCallId === 'call-delete-1');
  assert.ok(rejectedCall);
  assert.equal(rejectedCall.approval?.action, 'reject');
  assert.equal(rejectedCall.args.id, 'rec-2', 'reject 不得清空或替换原参数');
  assert.equal(findEvent(rejectEvents, 'approval_resolved')?.remainingApprovals, 1);

  // 决策 3：approve 最后一项——全部审批完成，先落盘决策，再整批执行并继续 LLM。
  const finalEvents: RuntimeEvent[] = [];
  const completed = await runtime.resumeAfterApproval(
    runId,
    { toolCallId: 'call-delete-2', action: 'approve', reason: '确认可删除', decidedBy: 'ops-approver' },
    {
      onEvent: (event) => {
        finalEvents.push(event);
      },
    },
  );
  assert.equal(completed.status, RunStatus.Completed);
  assert.equal(completed.finalMessage, '审批结算完成。');
  assert.equal(completed.pendingApproval, undefined);
  assert.equal(completed.toolCalls, 3);
  assert.equal(completed.steps, 2);
  assert.equal(llmCalls, 2);

  // 真实副作用：editArgs 后仅执行一次 update_record(active+note)，reject 的 rec-2 未删除。
  assert.deepEqual(stats.updates, [
    { id: 'rec-1', status: 'active', note: '人工核对：记录仍在使用' },
  ]);
  assert.deepEqual(stats.deletes, ['rec-3']);
  assert.deepEqual(stats.weather, []);

  // 消息顺序：从未执行的 read 调用也与原 tool_calls 顺序一一对应。
  const assistantCalls = completed.messages.find(
    (message): message is Extract<Message, { role: 'assistant' }> =>
      message.role === 'assistant' && message.toolCalls !== undefined && message.toolCalls.length === 3,
  );
  assert.ok(assistantCalls);
  const toolResponses = completed.messages.filter(
    (message): message is ToolMessage => message.role === 'tool',
  );
  assert.deepEqual(
    toolResponses.map((message) => message.toolCallId),
    ['call-update', 'call-delete-1', 'call-delete-2'],
  );

  const updateTool = findToolMessage(completed.messages, 'call-update');
  const rejectedTool = findToolMessage(completed.messages, 'call-delete-1');
  const deleteTool = findToolMessage(completed.messages, 'call-delete-2');
  assert.ok(updateTool);
  assert.ok(rejectedTool);
  assert.ok(deleteTool);

  // editArgs 后使用编辑后的参数派生幂等键，并在 tool 消息中保留完整审计。
  const editedArgs = { id: 'rec-1', status: 'active', note: '人工核对：记录仍在使用' };
  assert.equal(updateTool.isError, false);
  assert.equal(updateTool.meta?.approved, true);
  assert.equal(updateTool.meta?.approval?.action, 'editArgs');
  assert.equal(updateTool.meta?.approval?.decidedBy, 'ops-reviewer');
  assert.deepEqual(updateTool.meta?.approval?.originalArgs, { id: 'rec-1', status: 'archived' });
  assert.deepEqual(updateTool.meta?.approval?.editedArgs, editedArgs);
  assert.equal(updateTool.meta?.idempotencyKey, deriveIdempotencyKey(runId, 1, 'call-update', editedArgs));
  assert.notEqual(
    updateTool.meta?.idempotencyKey,
    deriveIdempotencyKey(runId, 1, 'call-update', { id: 'rec-1', status: 'archived' }),
    'editArgs 后必须用编辑后的参数派生新幂等键，而不是原始参数',
  );

  // reject 必须补齐 role="tool" 的结构化错误消息与审计，且 handler 未执行。
  assert.equal(rejectedTool.isError, true);
  assert.equal(rejectedTool.meta?.errorCode, 'TOOL_REJECTED');
  assert.equal(rejectedTool.meta?.rejected, true);
  assert.equal(rejectedTool.meta?.approved, false);
  assert.equal(rejectedTool.meta?.attempts, 0);
  assert.equal(rejectedTool.meta?.approval?.action, 'reject');
  assert.equal(rejectedTool.meta?.approval?.reason, '证据不足，暂不删除');
  assert.equal(toolErrorCode(rejectedTool), 'TOOL_REJECTED');
  assert.ok(rejectedTool.content.includes('证据不足，暂不删除'));
  assert.equal(
    rejectedTool.meta?.idempotencyKey,
    deriveIdempotencyKey(runId, 1, 'call-delete-1', { id: 'rec-2', reason: '疑似重复' }),
  );

  assert.equal(deleteTool.isError, false);
  assert.equal(deleteTool.meta?.approved, true);
  assert.equal(deleteTool.meta?.approval?.action, 'approve');
  assert.equal(deleteTool.meta?.approval?.decidedBy, 'ops-approver');
  assert.equal(
    deleteTool.meta?.idempotencyKey,
    deriveIdempotencyKey(runId, 1, 'call-delete-2', { id: 'rec-3', reason: '确认废弃' }),
  );

  // 恢复阶段事件：approval_resolved(remaining=0) -> run_resumed -> 工具事件 -> 完成。
  assertAllEventEnvelopes(finalEvents, runId);
  const finalResolved = findEvent(finalEvents, 'approval_resolved');
  assert.ok(finalResolved);
  assert.equal(finalResolved.action, 'approve');
  assert.equal(finalResolved.remainingApprovals, 0);
  const resumedEvent = findEvent(finalEvents, 'run_resumed');
  assert.ok(resumedEvent);
  assert.equal(resumedEvent.mode, 'approval');
  const rejectedEvent = findEvent(finalEvents, 'tool_call_rejected');
  assert.ok(rejectedEvent);
  assert.equal(rejectedEvent.toolCallId, 'call-delete-1');
  assert.equal(rejectedEvent.step, 1);
  assert.equal(rejectedEvent.reason, '证据不足，暂不删除');
  assert.equal(rejectedEvent.approval.action, 'reject');
  assert.deepEqual(
    filterEvents(finalEvents, 'tool_call_started').map((event) => event.toolCallId).sort(),
    ['call-delete-2', 'call-update'],
  );
  assert.equal(findEvent(finalEvents, 'run_completed')?.type, 'run_completed');
  // 被拒绝的调用不触发 tool_call_started / tool_call_completed。
  assert.equal(
    filterEvents(finalEvents, 'tool_call_completed').some((event) => event.toolCallId === 'call-delete-1'),
    false,
  );

  assertAllEventEnvelopes(events, runId);
  const persisted = await store.load(runId);
  assert.ok(persisted);
  assert.equal(persisted.status, RunStatus.Completed);
  assert.equal(persisted.version, completed.checkpointVersion);
  assert.equal(persisted.pendingApproval, undefined);
});

test('AgentRuntime：审批决策与状态约束（状态错误、重复决策、非法 editArgs/approve）', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const llm = new MockLlmAdapter((request) => {
    if (request.step === 1) {
      return toolCallsResponse(
        [
          { id: 'upd-1', name: 'update_record', args: { id: 'rec-a', status: 'active' } },
          { id: 'upd-2', name: 'update_record', args: { id: 'rec-b', status: 'archived' } },
        ],
        40,
      );
    }
    return finalResponse('两个记录已更新。', 20);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const runId = 'run-approval-validation';
  const waiting = await runtime.run({ runId, prompt: '更新两条记录。' });
  assert.equal(waiting.status, RunStatus.WaitingApproval);
  const waitingVersion = waiting.checkpointVersion;

  // waiting_approval 状态不能走普通 resume()。
  await assert.rejects(
    runtime.resume(runId),
    (error: unknown): boolean => {
      assert.ok(error instanceof InvalidRunStateError);
      assert.equal(error.status, RunStatus.WaitingApproval);
      return true;
    },
  );

  // 未知 toolCallId、对无需审批调用提交决策、editArgs 缺 reason/editedArgs、approve 携带 editedArgs。
  await assert.rejects(
    runtime.resumeAfterApproval(runId, { toolCallId: 'not-exist', action: 'approve' }),
    ApprovalDecisionError,
  );
  await assert.rejects(
    runtime.resumeAfterApproval(runId, { toolCallId: 'upd-1', action: 'editArgs', reason: '缺少参数' }),
    ApprovalDecisionError,
  );
  await assert.rejects(
    runtime.resumeAfterApproval(runId, {
      toolCallId: 'upd-1',
      action: 'editArgs',
      editedArgs: { id: 'rec-a', status: 'active' },
    }),
    ApprovalDecisionError,
  );
  await assert.rejects(
    runtime.resumeAfterApproval(runId, {
      toolCallId: 'upd-1',
      action: 'approve',
      editedArgs: { id: 'rec-a', status: 'active' },
    }),
    ApprovalDecisionError,
  );
  const stillWaiting = await store.load(runId);
  assert.ok(stillWaiting);
  assert.equal(stillWaiting.version, waitingVersion, '非法决策不得修改检查点');
  assert.deepEqual(stats, emptyStats());

  // 批准第一条后仍挂起；重复决策同一条必须报错且不落盘。
  const afterFirst = await runtime.resumeAfterApproval(runId, {
    toolCallId: 'upd-1',
    action: 'approve',
    decidedBy: 'lead',
  });
  assert.equal(afterFirst.status, RunStatus.WaitingApproval);
  const versionAfterFirst = afterFirst.checkpointVersion;
  await assert.rejects(
    runtime.resumeAfterApproval(runId, { toolCallId: 'upd-1', action: 'reject', reason: '重复决策' }),
    ApprovalDecisionError,
  );
  const unchanged = await store.load(runId);
  assert.ok(unchanged);
  assert.equal(unchanged.version, versionAfterFirst);
  assert.deepEqual(stats, emptyStats());

  // 第二条用 editArgs 修改并批准后全部完成。
  const completed = await runtime.resumeAfterApproval(runId, {
    toolCallId: 'upd-2',
    action: 'editArgs',
    editedArgs: { id: 'rec-b', status: 'active', note: '保留使用' },
    reason: '不要归档',
    decidedBy: 'lead',
  });
  assert.equal(completed.status, RunStatus.Completed);
  assert.equal(completed.finalMessage, '两个记录已更新。');
  assert.deepEqual(stats.updates, [
    { id: 'rec-a', status: 'active' },
    { id: 'rec-b', status: 'active', note: '保留使用' },
  ]);
  // 已完成的 run 上再次提交审批会因状态不符被拒绝。
  await assert.rejects(
    runtime.resumeAfterApproval(runId, { toolCallId: 'upd-2', action: 'approve' }),
    InvalidRunStateError,
  );
});

test('AgentRuntime：连续相同工具调用触发死循环熔断，补齐 TOOL 消息并带 step/toolCallId 事件', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  let llmCalls = 0;
  const llm = new MockLlmAdapter((request) => {
    llmCalls += 1;
    return toolCallsResponse([{ id: `loop-${request.step}`, name: 'get_weather', args: { city: '深圳' } }], 20);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 10, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
    loopDetector: { maxRepeatedCalls: 2, maxRepeatedErrors: 3 },
  });
  const runId = 'run-loop-call';
  const events: RuntimeEvent[] = [];
  const result = await runtime.run({
    runId,
    prompt: '一直查询深圳天气。',
    onEvent: (event) => {
      events.push(event);
    },
  });

  assert.equal(result.status, RunStatus.Error);
  assert.equal(result.error?.code, 'loop_detected');
  assert.equal(result.error?.details?.kind, 'repeated_tool_call');
  assert.equal(result.error?.details?.count, 2);
  assert.equal(result.error?.details?.threshold, 2);
  assert.equal(result.error?.details?.toolName, 'get_weather');
  assert.equal(result.error?.details?.toolCallId, 'loop-2');
  assert.ok(result.error?.message.includes('get_weather'));
  assert.ok(result.error?.suggestion?.includes('停止再次调用'));
  assert.equal(result.finalMessage, undefined);
  assert.equal(result.steps, 2);
  assert.equal(llmCalls, 2);
  assert.deepEqual(stats.weather, ['深圳'], '第二次相同调用必须在执行前被熔断');
  assert.equal(result.toolCalls, 2, '被熔断的调用也算已结算（补齐了 tool 消息）');

  const firstCall = findToolMessage(result.messages, 'loop-1');
  const trippedCall = findToolMessage(result.messages, 'loop-2');
  assert.ok(firstCall);
  assert.ok(trippedCall);
  assert.equal(firstCall.isError, false);
  assert.equal(trippedCall.isError, true);
  assert.equal(trippedCall.meta?.errorCode, 'LOOP_DETECTED');
  assert.equal(trippedCall.meta?.circuitBroken, true);
  assert.equal(trippedCall.meta?.attempts, 0);
  assert.equal(toolErrorCode(trippedCall), 'LOOP_DETECTED');
  assert.ok(trippedCall.content.includes('停止再次调用'));

  assertAllEventEnvelopes(events, runId);
  const loopEvent = findEvent(events, 'loop_detected');
  assert.ok(loopEvent);
  assert.equal(loopEvent.step, 2);
  assert.equal(loopEvent.toolCallId, 'loop-2');
  assert.equal(loopEvent.toolName, 'get_weather');
  assert.equal(loopEvent.kind, 'repeated_tool_call');
  assert.equal(loopEvent.count, 2);
  assert.equal(loopEvent.threshold, 2);
  assert.match(loopEvent.signature, /^[0-9a-f]{64}$/);
  assert.equal(loopEvent.message, result.error?.message);
  assert.equal(loopEvent.suggestion, result.error?.suggestion);
  const loopCompleted = filterEvents(events, 'tool_call_completed').find((event) => event.toolCallId === 'loop-2');
  assert.ok(loopCompleted);
  assert.equal(loopCompleted.ok, false);
  assert.equal(loopCompleted.errorCode, 'LOOP_DETECTED');
  const runError = findEvent(events, 'run_error');
  assert.ok(runError);
  assert.equal(runError.status, RunStatus.Error);
  assert.equal(runError.error.code, 'loop_detected');
  assert.equal(events[events.length - 1]?.type, 'run_error');

  const checkpoint = await store.load(runId);
  assert.ok(checkpoint);
  assert.equal(checkpoint.status, RunStatus.Error);
  assert.equal(checkpoint.version, result.checkpointVersion);
  assert.equal(checkpoint.error?.code, 'loop_detected');
  assert.equal(checkpoint.pendingApproval, undefined);
});

test('AgentRuntime：连续相同错误签名触发重复错误熔断', async () => {
  const store = new MemoryCheckpointStore();
  let failingCalls = 0;
  const registry = new ToolRegistry();
  registry.register({
    name: 'flaky_dependency',
    description: '总是抛出同一错误码',
    effect: 'read',
    schema: z.object({ id: z.number() }),
    async execute(input) {
      failingCalls += 1;
      throw new ToolExecutionError(`依赖服务不可用，请求序号 ${input.id}`, {
        code: 'UPSTREAM_DOWN',
        retryable: false,
      });
    },
  });
  const llm = new MockLlmAdapter((request) =>
    toolCallsResponse([{ id: `err-${request.step}`, name: 'flaky_dependency', args: { id: request.step } }], 20),
  );
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: registry,
    budget: { maxSteps: 6, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
    loopDetector: { maxRepeatedCalls: 5, maxRepeatedErrors: 2 },
  });
  const runId = 'run-loop-error';
  const events: RuntimeEvent[] = [];
  const result = await runtime.run({
    runId,
    prompt: '反复调用有问题的依赖。',
    onEvent: (event) => {
      events.push(event);
    },
  });

  assert.equal(result.status, RunStatus.Error);
  assert.equal(result.error?.code, 'loop_detected');
  assert.equal(result.error?.details?.kind, 'repeated_error');
  assert.equal(result.error?.details?.count, 2);
  assert.equal(result.error?.details?.threshold, 2);
  assert.equal(result.error?.details?.toolCallId, 'err-2');
  assert.ok(result.error?.message.includes('UPSTREAM_DOWN'));
  assert.equal(result.steps, 2);
  assert.equal(failingCalls, 2);
  assert.deepEqual(statsOfMessages(result.messages), [
    { toolCallId: 'err-1', isError: true, code: 'UPSTREAM_DOWN' },
    { toolCallId: 'err-2', isError: true, code: 'UPSTREAM_DOWN' },
  ]);
  const loopEvent = findEvent(events, 'loop_detected');
  assert.ok(loopEvent);
  assert.equal(loopEvent.kind, 'repeated_error');
  assert.equal(loopEvent.step, 2);
  assert.equal(loopEvent.toolCallId, 'err-2');
  assert.equal(loopEvent.count, 2);
  assert.equal(loopEvent.threshold, 2);
  assertAllEventEnvelopes(events, runId);
});

/** 提取结果中所有 tool 消息的简要错误信息，便于断言消息顺序和错误码。 */
function statsOfMessages(messages: readonly Message[]): Array<{
  toolCallId: string;
  isError: boolean;
  code: string | undefined;
}> {
  return messages
    .filter((message): message is ToolMessage => message.role === 'tool')
    .map((message) => ({
      toolCallId: message.toolCallId,
      isError: message.isError === true,
      code: toolErrorCode(message),
    }));
}

// ───────────────────────────── AgentRuntime 预算测试 ─────────────────────────────

test('AgentRuntime 预算：软上限只提醒一次，Token 硬上限终止并落盘 budget_exceeded', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const softRuntime = new AgentRuntime({
    llm: new MockLlmAdapter(() => finalResponse('软上限内完成', 60, 0)),
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 5, maxTotalTokens: 100, softTotalTokens: 50, maxCostUsd: 5, softCostUsd: 4 },
  });
  const softRunId = 'run-budget-soft';
  const softEvents: RuntimeEvent[] = [];
  const softResult = await softRuntime.run({
    runId: softRunId,
    prompt: '软上限测试',
    onEvent: (event) => {
      softEvents.push(event);
    },
  });
  assert.equal(softResult.status, RunStatus.Completed);
  assert.equal(softResult.usage.totalTokens, 60);
  assertAllEventEnvelopes(softEvents, softRunId);
  const warnings = filterEvents(softEvents, 'budget_warning');
  assert.equal(warnings.length, 1);
  assert.equal(warnings[0]?.violations.length, 1);
  assert.equal(warnings[0]?.violations[0]?.limit, 'total_tokens');
  assert.equal(warnings[0]?.violations[0]?.severity, 'soft');
  assert.equal(warnings[0]?.violations[0]?.actual, 60);
  assert.equal(warnings[0]?.violations[0]?.limitValue, 50);

  // 同一 run 内跨多步到达软上限也只提醒一次。
  const statsMulti = emptyStats();
  let multiCalls = 0;
  const multiSoftRuntime = new AgentRuntime({
    llm: new MockLlmAdapter((request) => {
      multiCalls += 1;
      if (request.step === 1) {
        return toolCallsResponse([{ id: 'soft-1', name: 'get_weather', args: { city: '上海' } }], 55, 0);
      }
      assert.equal(multiCalls, 2);
      return finalResponse('软上限多步完成', 30, 0);
    }),
    checkpointStore: new MemoryCheckpointStore(),
    tools: createTestRegistry(statsMulti),
    budget: { maxSteps: 5, maxTotalTokens: 100, softTotalTokens: 50, maxCostUsd: 5, softCostUsd: 4 },
  });
  const multiEvents: RuntimeEvent[] = [];
  const multiResult = await multiSoftRuntime.run({
    runId: 'run-budget-soft-multi',
    prompt: '多步软上限测试',
    onEvent: (event) => {
      multiEvents.push(event);
    },
  });
  assert.equal(multiResult.status, RunStatus.Completed);
  assert.equal(filterEvents(multiEvents, 'budget_warning').length, 1, '同一调用上下文中同一维度只提醒一次');

  // Token 硬上限：postCheck 触发 budget_exceeded，不产生 finalMessage。
  const hardRuntime = new AgentRuntime({
    llm: new MockLlmAdapter(() => finalResponse('超出硬上限的回答', 150, 0)),
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 5, maxTotalTokens: 100, softTotalTokens: 50, maxCostUsd: 5, softCostUsd: 4 },
  });
  const hardRunId = 'run-budget-hard-token';
  const hardEvents: RuntimeEvent[] = [];
  const hardResult = await hardRuntime.run({
    runId: hardRunId,
    prompt: '硬上限测试',
    onEvent: (event) => {
      hardEvents.push(event);
    },
  });
  assert.equal(hardResult.status, RunStatus.BudgetExceeded);
  assert.equal(hardResult.steps, 1);
  assert.equal(hardResult.finalMessage, undefined);
  assert.equal(hardResult.usage.totalTokens, 150);
  assert.equal(hardResult.error?.code, 'BUDGET_EXCEEDED');
  const violations = hardResult.error?.details?.violations;
  assert.ok(Array.isArray(violations));
  assert.equal(violations.length, 1);
  assert.deepEqual(violations[0], {
    limit: 'total_tokens',
    severity: 'hard',
    message: '累计 Token 150 超过硬上限 100',
    actual: 150,
    limitValue: 100,
  });
  assertAllEventEnvelopes(hardEvents, hardRunId);
  assert.equal(filterEvents(hardEvents, 'budget_warning').length, 0, '越过硬上限时不再发软提醒');
  const budgetEvent = findEvent(hardEvents, 'run_budget_exceeded');
  assert.ok(budgetEvent);
  assert.equal(budgetEvent.status, RunStatus.BudgetExceeded);
  assert.equal(budgetEvent.violations.length, 1);
  assert.equal(budgetEvent.violations[0]?.limit, 'total_tokens');
  assert.equal(budgetEvent.violations[0]?.limitValue, 100);
  assert.equal(hardEvents[hardEvents.length - 1]?.type, 'run_budget_exceeded');
  const hardCheckpoint = await store.load(hardRunId);
  assert.ok(hardCheckpoint);
  assert.equal(hardCheckpoint.status, RunStatus.BudgetExceeded);
  assert.equal(hardCheckpoint.version, hardResult.checkpointVersion);
  assert.equal(hardCheckpoint.error?.code, 'BUDGET_EXCEEDED');
  assert.equal(hardCheckpoint.finalMessage, undefined);
});

test('AgentRuntime 预算：工具次数硬上限不执行整批工具、保留 pendingApproval，resume 提高预算后可继续', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const llmCalls: number[] = [];
  const llm = new MockLlmAdapter((request) => {
    llmCalls.push(request.step);
    if (request.step === 1) {
      return toolCallsResponse(
        [
          { id: 'budget-weather-1', name: 'get_weather', args: { city: '上海' } },
          { id: 'budget-weather-2', name: 'get_weather', args: { city: '北京' } },
        ],
        30,
      );
    }
    return finalResponse('预算提高后完成。', 20);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: {
      maxSteps: 5,
      maxTotalTokens: 5000,
      softTotalTokens: 4000,
      maxCostUsd: 5,
      softCostUsd: 4,
      maxToolCalls: 1,
    },
  });
  const runId = 'run-budget-tools';
  const events: RuntimeEvent[] = [];
  const stopped = await runtime.run({
    runId,
    prompt: '查询两地天气。',
    onEvent: (event) => {
      events.push(event);
    },
  });

  assert.equal(stopped.status, RunStatus.BudgetExceeded);
  assert.equal(stopped.toolCalls, 0, '整批被预算拦截时不得结算任何工具调用');
  assert.deepEqual(stats.weather, [], '预算不足时一个工具都不能执行');
  assert.equal(stopped.pendingApproval?.calls.length, 2, '待执行批次必须保留在检查点中');
  assert.equal(stopped.steps, 1);
  assert.deepEqual(llmCalls, [1]);
  assert.equal(stopped.error?.code, 'BUDGET_EXCEEDED');
  const violations = stopped.error?.details?.violations;
  assert.ok(Array.isArray(violations));
  assert.equal(violations[0]?.limit, 'tool_calls');
  assert.equal(violations[0]?.limitValue, 1);
  assert.equal(violations[0]?.actual, 2);
  const budgetEvent = findEvent(events, 'run_budget_exceeded');
  assert.ok(budgetEvent);
  assert.equal(budgetEvent.violations[0]?.limit, 'tool_calls');
  assert.equal(findEvent(events, 'tool_call_started'), undefined, '被预算拦截的批次不得触发工具开始事件');
  assertAllEventEnvelopes(events, runId);

  const persistedBeforeResume = await store.load(runId);
  assert.ok(persistedBeforeResume);
  assert.equal(persistedBeforeResume.status, RunStatus.BudgetExceeded);
  assert.equal(persistedBeforeResume.pendingApproval?.calls.length, 2);

  // 提高工具次数预算后续跑：使用同一 step/toolCallId/args 重放待执行批次，完成后继续 LLM。
  const resumedEvents: RuntimeEvent[] = [];
  const resumed = await runtime.resume(runId, {
    budget: { maxToolCalls: 5 },
    onEvent: (event) => {
      resumedEvents.push(event);
    },
  });
  assert.equal(resumed.status, RunStatus.Completed);
  assert.equal(resumed.finalMessage, '预算提高后完成。');
  assert.equal(resumed.toolCalls, 2);
  assert.equal(resumed.steps, 2);
  assert.equal(resumed.pendingApproval, undefined);
  assert.deepEqual(stats.weather, ['上海', '北京']);
  assert.deepEqual(llmCalls, [1, 2]);
  assert.equal(findEvent(resumedEvents, 'run_resumed')?.mode, 'checkpoint');
  assertAllEventEnvelopes(resumedEvents, runId);
  const tool1 = findToolMessage(resumed.messages, 'budget-weather-1');
  const tool2 = findToolMessage(resumed.messages, 'budget-weather-2');
  assert.ok(tool1);
  assert.ok(tool2);
  assert.equal(
    tool1.meta?.idempotencyKey,
    deriveIdempotencyKey(runId, 1, 'budget-weather-1', { city: '上海' }),
  );
  assert.equal(
    tool2.meta?.idempotencyKey,
    deriveIdempotencyKey(runId, 1, 'budget-weather-2', { city: '北京' }),
  );
});

test('AgentRuntime 预算：墙钟定时器中止 LLM 并落盘 budget_exceeded（wall_time_ms）', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const observedSignals: AbortSignal[] = [];
  let llmInvoked = 0;
  const llm = new MockLlmAdapter((request) => {
    llmInvoked += 1;
    observedSignals.push(request.signal);
    return new Promise<LlmResponse>((_resolve, reject) => {
      request.signal.addEventListener(
        'abort',
        () => {
          reject(new Error('LLM 请求被墙钟预算中止'));
        },
        { once: true },
      );
    });
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: {
      maxSteps: 5,
      maxTotalTokens: 5000,
      softTotalTokens: 4000,
      maxCostUsd: 5,
      softCostUsd: 4,
      maxWallTimeMs: 30,
    },
  });
  const runId = 'run-budget-wall';
  const events: RuntimeEvent[] = [];
  const startedAt = Date.now();
  const result = await runtime.run({
    runId,
    prompt: '等待一个不会返回的 LLM。',
    onEvent: (event) => {
      events.push(event);
    },
  });
  const wallElapsed = Date.now() - startedAt;

  assert.equal(result.status, RunStatus.BudgetExceeded);
  assert.equal(result.error?.code, 'BUDGET_EXCEEDED');
  assert.ok(wallElapsed >= 20, `墙钟定时器应至少等待约 30ms，实际 ${wallElapsed}ms`);
  assert.ok(wallElapsed < 3000, `墙钟定时器应迅速触发，实际 ${wallElapsed}ms`);
  assert.ok(result.elapsedMs >= 20);
  assert.equal(llmInvoked, 1);
  assert.equal(observedSignals.length, 1);
  assert.equal(observedSignals[0]?.aborted, true, '传给 LLM 的 AbortSignal 必须被中止');
  assert.equal(result.finalMessage, undefined);
  assert.equal(result.toolCalls, 0);
  assert.deepEqual(stats, emptyStats());
  assert.equal(result.pendingApproval, undefined);

  const violations = result.error?.details?.violations;
  assert.ok(Array.isArray(violations));
  assert.equal(violations.length, 1);
  assert.equal(violations[0]?.limit, 'wall_time_ms');
  assert.equal(violations[0]?.severity, 'hard');
  assert.equal(violations[0]?.limitValue, 30);

  assertAllEventEnvelopes(events, runId);
  const budgetEvent = findEvent(events, 'run_budget_exceeded');
  assert.ok(budgetEvent);
  assert.equal(budgetEvent.violations[0]?.limit, 'wall_time_ms');
  assert.equal(findEvent(events, 'run_aborted'), undefined, '墙钟预算应映射为 budget_exceeded 而非 aborted');
  assert.equal(events[events.length - 1]?.type, 'run_budget_exceeded');
  const checkpoint = await store.load(runId);
  assert.ok(checkpoint);
  assert.equal(checkpoint.status, RunStatus.BudgetExceeded);
  assert.equal(checkpoint.version, result.checkpointVersion);
  assert.equal(checkpoint.error?.code, 'BUDGET_EXCEEDED');
});

// ───────────────────────────── AgentRuntime 续跑与恢复测试 ─────────────────────────────

test('AgentRuntime：max_steps 落盘后由新实例从 FileCheckpointStore 续跑，且不重复副作用、completed 幂等', async (t) => {
  const directory = await makeTempDir(t);
  const store = new FileCheckpointStore({ directory, lockTimeoutMs: 5000, lockRetryMs: 5 });
  const stats = emptyStats();
  const llmCalls: number[] = [];
  const handler = (request: LlmRequest): LlmResponse => {
    llmCalls.push(request.step);
    if (request.step === 1) {
      return toolCallsResponse([{ id: 'resume-weather-1', name: 'get_weather', args: { city: '上海' } }], 30);
    }
    if (request.step === 2) {
      return toolCallsResponse([{ id: 'resume-weather-2', name: 'get_weather', args: { city: '北京' } }], 30);
    }
    const tools = trailingToolMessages(request.messages);
    assert.equal(tools.length, 2, '续跑进入第 3 步时应看到前两步的 2 条 tool 结果');
    return finalResponse('两座城市天气：上海晴，北京多云。', 20);
  };
  const runId = 'run-resume-max-steps';
  const runtime1 = new AgentRuntime({
    llm: new MockLlmAdapter(handler),
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 2, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const events1: RuntimeEvent[] = [];
  const paused = await runtime1.run({
    runId,
    prompt: '查询上海和北京的天气并总结。',
    onEvent: (event) => {
      events1.push(event);
    },
  });

  assert.equal(paused.status, RunStatus.MaxSteps);
  assert.equal(paused.steps, 2);
  assert.equal(paused.toolCalls, 2);
  assert.equal(paused.finalMessage, undefined);
  assert.equal(paused.error?.code, 'MAX_STEPS');
  assert.deepEqual(stats.weather, ['上海', '北京']);
  assert.deepEqual(llmCalls, [1, 2]);
  assertAllEventEnvelopes(events1, runId);
  const maxStepsEvent = findEvent(events1, 'run_max_steps');
  assert.ok(maxStepsEvent);
  assert.equal(maxStepsEvent.limit, 2);
  assert.equal(maxStepsEvent.step, 2);
  assert.equal(events1[events1.length - 1]?.type, 'run_max_steps');
  const pausedCheckpoint = await store.load(runId);
  assert.ok(pausedCheckpoint);
  assert.equal(pausedCheckpoint.status, RunStatus.MaxSteps);
  assert.equal(pausedCheckpoint.version, paused.checkpointVersion);
  assert.deepEqual(await store.list(), [runId]);

  // 模拟进程重启：创建全新 AgentRuntime，只共享 FileCheckpointStore 目录与业务统计。
  const runtime2 = new AgentRuntime({
    llm: new MockLlmAdapter(handler),
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 2, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const events2: RuntimeEvent[] = [];
  const resumed = await runtime2.resume(runId, {
    budget: { maxSteps: 5 },
    onEvent: (event) => {
      events2.push(event);
    },
  });

  assert.equal(resumed.status, RunStatus.Completed);
  assert.equal(resumed.finalMessage, '两座城市天气：上海晴，北京多云。');
  assert.equal(resumed.steps, 3);
  assert.equal(resumed.toolCalls, 2);
  assert.deepEqual(stats.weather, ['上海', '北京'], '续跑不得重复执行已结算的工具调用');
  assert.deepEqual(llmCalls, [1, 2, 3], '续跑只调用第 3 步 LLM');
  assert.equal(resumed.checkpointVersion, paused.checkpointVersion + 2);
  assertAllEventEnvelopes(events2, runId);
  assert.equal(events2[0]?.type, 'run_resumed');
  assert.equal(events2[events2.length - 1]?.type, 'run_completed');
  const resumedEvent = findEvent(events2, 'run_resumed');
  assert.ok(resumedEvent);
  assert.equal(resumedEvent.mode, 'checkpoint');
  assert.equal(filterEvents(events2, 'tool_call_started').length, 0);

  const finalCheckpoint = await store.load(runId);
  assert.ok(finalCheckpoint);
  assert.equal(finalCheckpoint.status, RunStatus.Completed);
  assert.equal(finalCheckpoint.version, resumed.checkpointVersion);
  assert.equal(finalCheckpoint.finalMessage, resumed.finalMessage);

  // 已完成的 run 再次 resume 应幂等返回，不调用 LLM、不提升版本。
  const beforeIdempotentResume = llmCalls.length;
  const again = await runtime2.resume(runId);
  assert.equal(again.status, RunStatus.Completed);
  assert.equal(again.finalMessage, resumed.finalMessage);
  assert.equal(again.checkpointVersion, resumed.checkpointVersion);
  assert.equal(llmCalls.length, beforeIdempotentResume);
  assert.deepEqual(stats.weather, ['上海', '北京']);
});

test('AgentRuntime：崩溃恢复从未响应的尾部 tool_calls 继续，保持相同 step/toolCallId/args 幂等键', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const runId = 'run-crash-recovery';
  const crashCallArgs = { city: '广州' };
  const seeded = makeCheckpoint(runId);
  seeded.status = RunStatus.Running;
  seeded.steps = 1;
  seeded.usage = usageOf(20, 0);
  seeded.messages = [
    { role: 'system', content: '系统提示' },
    { role: 'user', content: '查询广州天气。' },
    {
      role: 'assistant',
      content: null,
      toolCalls: [{ id: 'crash-call-1', name: 'get_weather', args: crashCallArgs }],
    },
  ];
  seeded.pendingApproval = {
    step: 1,
    requestedAt: new Date().toISOString(),
    calls: [
      {
        toolCallId: 'crash-call-1',
        toolName: 'get_weather',
        args: crashCallArgs,
        effect: 'read',
        requiresApproval: false,
      },
    ],
  };
  const savedSeed = await store.save(seeded, 0);
  assert.equal(savedSeed.version, 1);

  let seenToolInLlm: ToolMessage | undefined;
  let seenMessagesAtLlm: readonly Message[] = [];
  const llm = new MockLlmAdapter((request) => {
    assert.equal(request.step, 2, '恢复执行完第 1 步工具后应进入第 2 步 LLM');
    seenMessagesAtLlm = request.messages;
    seenToolInLlm = findToolMessage(request.messages, 'crash-call-1');
    assert.ok(seenToolInLlm);
    return finalResponse('广州当前晴朗。', 30);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const events: RuntimeEvent[] = [];
  const result = await runtime.resume(runId, {
    onEvent: (event) => {
      events.push(event);
    },
  });

  const expectedKey = deriveIdempotencyKey(runId, 1, 'crash-call-1', crashCallArgs);
  assert.equal(result.status, RunStatus.Completed);
  assert.equal(result.finalMessage, '广州当前晴朗。');
  assert.equal(result.steps, 2);
  assert.equal(result.toolCalls, 1);
  assert.equal(result.pendingApproval, undefined);
  assert.equal(result.checkpointVersion, 4, 'seed v1 -> running v2 -> 工具批次结算 v3 -> completed v4');
  assert.deepEqual(stats.weather, ['广州'], '尾部未响应调用必须且只能执行一次');
  assert.ok(seenToolInLlm);
  assert.equal(seenToolInLlm.isError, false);
  assert.equal(seenToolInLlm.meta?.idempotencyKey, expectedKey, '恢复执行必须派生与崩溃前完全一致的幂等键');
  assert.equal(seenToolInLlm.meta?.step, 1);
  assert.equal(seenToolInLlm.meta?.toolCallId, 'crash-call-1');
  assert.equal(seenToolInLlm.meta?.attempts, 1);

  assert.deepEqual(
    result.messages.map((message) => message.role),
    ['system', 'user', 'assistant', 'tool', 'assistant'],
  );
  const persistedTool = findToolMessage(result.messages, 'crash-call-1');
  assert.ok(persistedTool);
  assert.equal(persistedTool.meta?.idempotencyKey, expectedKey);
  assert.deepEqual(seenMessagesAtLlm.map((message) => message.role), [
    'system',
    'user',
    'assistant',
    'tool',
  ]);
  assertAllEventEnvelopes(events, runId);
  assert.equal(events[0]?.type, 'run_resumed');
  assert.equal(events[0]?.mode, 'checkpoint');
  assert.equal(events[events.length - 1]?.type, 'run_completed');
  const started = findEvent(events, 'tool_call_started');
  assert.ok(started);
  assert.equal(started.step, 1);
  assert.equal(started.toolCallId, 'crash-call-1');
  assert.equal(started.idempotencyKey, expectedKey);
  const checkpoint = await store.load(runId);
  assert.ok(checkpoint);
  assert.equal(checkpoint.status, RunStatus.Completed);
  assert.equal(checkpoint.version, 4);
  assert.equal(checkpoint.pendingApproval, undefined);
});

// ───────────────────────────── AgentRuntime 取消与中止测试 ─────────────────────────────

test('AgentRuntime：外部 AbortSignal 中止等待中的 LLM，落盘 aborted 且不再调度任何工具', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const controller = new AbortController();
  let llmCalls = 0;
  let sawSignalAbort = false;
  const llm = new MockLlmAdapter((request) => {
    llmCalls += 1;
    return new Promise<LlmResponse>((_resolve, reject) => {
      request.signal.addEventListener(
        'abort',
        () => {
          sawSignalAbort = true;
          reject(new Error('LLM 请求收到中止信号'));
        },
        { once: true },
      );
      setTimeout(() => {
        controller.abort(new Error('用户关闭页面'));
      }, 15);
    });
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5, maxWallTimeMs: 60_000 },
  });
  const runId = 'run-external-abort';
  const events: RuntimeEvent[] = [];
  const startedAt = Date.now();
  const result = await runtime.run({
    runId,
    prompt: '调用一个很慢的 LLM。',
    signal: controller.signal,
    onEvent: (event) => {
      events.push(event);
    },
  });
  const elapsed = Date.now() - startedAt;

  assert.ok(elapsed < 5000, '中止应立即打断等待，而不是等 LLM 或长定时器自然结束');
  assert.equal(result.status, RunStatus.Aborted);
  assert.equal(result.error?.code, 'RUN_ABORTED');
  assert.ok(result.error?.message.includes('用户关闭页面'));
  assert.equal(result.finalMessage, undefined);
  assert.equal(result.steps, 0);
  assert.equal(result.toolCalls, 0);
  assert.equal(llmCalls, 1);
  assert.equal(sawSignalAbort, true, '传给 LLM 的 AbortSignal 必须联动触发');
  assert.deepEqual(stats, emptyStats());
  assert.deepEqual(result.messages, [{ role: 'user', content: '调用一个很慢的 LLM。' }]);

  assertAllEventEnvelopes(events, runId);
  assert.equal(findEvent(events, 'tool_call_started'), undefined);
  assert.equal(findEvent(events, 'run_completed'), undefined);
  const abortedEvent = findEvent(events, 'run_aborted');
  assert.ok(abortedEvent);
  assert.equal(abortedEvent.status, RunStatus.Aborted);
  assert.equal(abortedEvent.step, 0);
  assert.ok(abortedEvent.reason.includes('用户关闭页面'));
  assert.equal(events[events.length - 1]?.type, 'run_aborted');

  const checkpoint = await store.load(runId);
  assert.ok(checkpoint);
  assert.equal(checkpoint.status, RunStatus.Aborted);
  assert.equal(checkpoint.error?.code, 'RUN_ABORTED');
  assert.equal(checkpoint.version, result.checkpointVersion);
  assert.equal(checkpoint.pendingApproval, undefined);

  // 已进入终态后再次 cancel 幂等返回，不重复落盘。
  const again = await runtime.cancel(runId, '重复取消');
  assert.equal(again.status, RunStatus.Aborted);
  assert.equal(again.checkpointVersion, result.checkpointVersion);
});

test('AgentRuntime：cancel() 中止正在执行的工具、停止调度后续工具并落盘 aborted', async () => {
  const store = new MemoryCheckpointStore();
  const started: number[] = [];
  let abortObserved = 0;
  const registry = new ToolRegistry();
  registry.register({
    name: 'slow_read',
    description: '执行到被取消为止',
    effect: 'read',
    schema: z.object({ id: z.number() }),
    async execute(input, context) {
      started.push(input.id);
      return new Promise<never>((_resolve, reject) => {
        const onAbort = (): void => {
          abortObserved += 1;
          reject(new Error('slow_read 收到取消'));
        };
        if (context.signal.aborted) {
          onAbort();
          return;
        }
        context.signal.addEventListener('abort', onAbort, { once: true });
      });
    },
  });
  let llmCalls = 0;
  const llm = new MockLlmAdapter((request) => {
    llmCalls += 1;
    if (request.step === 1) {
      return toolCallsResponse(
        [
          { id: 'slow-1', name: 'slow_read', args: { id: 1 } },
          { id: 'slow-2', name: 'slow_read', args: { id: 2 } },
        ],
        20,
      );
    }
    return finalResponse('取消后不应到达这里', 20);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: registry,
    maxToolConcurrency: 1,
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5, maxWallTimeMs: 60_000 },
  });
  const runId = 'run-cancel-tool';
  const events: RuntimeEvent[] = [];
  const runPromise = runtime.run({
    runId,
    prompt: '执行两个慢工具。',
    onEvent: (event) => {
      events.push(event);
    },
  });

  // 等待第一个工具真正进入 handler。
  for (let attempt = 0; attempt < 200 && started.length === 0; attempt += 1) {
    await delay(5);
  }
  assert.deepEqual(started, [1], 'maxToolConcurrency=1 时同一时刻只能启动第一个工具');

  const cancelPromise = runtime.cancel(runId, '业务主动取消');
  const [runResult, cancelResult] = await Promise.all([runPromise, cancelPromise]);
  assert.equal(runResult, cancelResult, 'cancel() 应返回与 run() 同一个最终结果');
  assert.equal(runResult.status, RunStatus.Aborted);
  assert.equal(runResult.error?.code, 'RUN_ABORTED');
  assert.ok(runResult.error?.message.includes('业务主动取消'));
  assert.equal(runResult.finalMessage, undefined);
  assert.deepEqual(started, [1], '取消后第二个工具不得进入 handler');
  assert.equal(abortObserved, 1);
  assert.equal(llmCalls, 1, '取消后不得再调用 LLM');

  // 消息协议仍完整：两个 tool_call 都有对应 tool 消息，但只有第一个真正执行/启动。
  const slow1 = findToolMessage(runResult.messages, 'slow-1');
  const slow2 = findToolMessage(runResult.messages, 'slow-2');
  assert.ok(slow1);
  assert.ok(slow2);
  assert.equal(slow1.isError, true);
  assert.equal(toolErrorCode(slow1), 'ABORTED');
  assert.equal(slow1.meta?.aborted, true);
  assert.equal(slow1.meta?.attempts, 1);
  assert.equal(slow2.isError, true);
  assert.equal(toolErrorCode(slow2), 'ABORTED');
  assert.equal(slow2.meta?.aborted, true);
  assert.equal(slow2.meta?.attempts, 0, '未调度的第二个调用不得产生任何尝试');
  assert.equal(
    slow2.meta?.idempotencyKey,
    deriveIdempotencyKey(runId, 1, 'slow-2', { id: 2 }),
  );

  assertAllEventEnvelopes(events, runId);
  const startedEvents = filterEvents(events, 'tool_call_started');
  assert.deepEqual(startedEvents.map((event) => event.toolCallId), ['slow-1'], '取消后不得再发新工具的 started 事件');
  const completedEvents = filterEvents(events, 'tool_call_completed');
  assert.deepEqual(completedEvents.map((event) => event.toolCallId), ['slow-1']);
  assert.equal(completedEvents[0]?.ok, false);
  assert.equal(completedEvents[0]?.errorCode, 'ABORTED');
  assert.equal(findEvent(events, 'run_completed'), undefined);
  const abortedEvent = findEvent(events, 'run_aborted');
  assert.ok(abortedEvent);
  assert.equal(abortedEvent.status, RunStatus.Aborted);
  assert.ok(abortedEvent.reason.includes('业务主动取消'));
  assert.equal(events[events.length - 1]?.type, 'run_aborted');

  const checkpoint = await store.load(runId);
  assert.ok(checkpoint);
  assert.equal(checkpoint.status, RunStatus.Aborted);
  assert.equal(checkpoint.version, runResult.checkpointVersion);
  assert.equal(checkpoint.pendingApproval, undefined);
  assert.equal(checkpoint.error?.code, 'RUN_ABORTED');
});

test('AgentRuntime：cancel() 可直接取消等待审批（无活动句柄）的检查点，且重复取消幂等', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const llm = new MockLlmAdapter((request) => {
    if (request.step === 1) {
      return toolCallsResponse([{ id: 'cancel-update', name: 'update_record', args: { id: 'rec-1', status: 'archived' } }], 30);
    }
    return finalResponse('不应恢复', 20);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const runId = 'run-cancel-waiting';
  const waiting = await runtime.run({ runId, prompt: '归档记录。' });
  assert.equal(waiting.status, RunStatus.WaitingApproval);
  assert.equal(waiting.pendingApproval?.calls.length, 1);
  assert.deepEqual(stats, emptyStats());

  const events: RuntimeEvent[] = [];
  const unsubscribe = runtime.onEvent((event) => {
    events.push(event);
  });
  const cancelled = await runtime.cancel(runId, '审批超时取消');
  unsubscribe();

  assert.equal(cancelled.status, RunStatus.Aborted);
  assert.equal(cancelled.error?.code, 'RUN_CANCELLED');
  assert.ok(cancelled.error?.message.includes('审批超时取消'));
  assert.equal(cancelled.pendingApproval, undefined);
  assert.equal(cancelled.checkpointVersion, waiting.checkpointVersion + 1);
  assert.deepEqual(stats, emptyStats(), '取消后待审批工具不得执行');
  assertAllEventEnvelopes(events, runId);
  assert.equal(findEvent(events, 'checkpoint_saved')?.status, RunStatus.Aborted);
  const abortedEvent = findEvent(events, 'run_aborted');
  assert.ok(abortedEvent);
  assert.equal(abortedEvent.status, RunStatus.Aborted);
  assert.equal(abortedEvent.reason, '审批超时取消');
  const checkpoint = await store.load(runId);
  assert.ok(checkpoint);
  assert.equal(checkpoint.status, RunStatus.Aborted);
  assert.equal(checkpoint.error?.code, 'RUN_CANCELLED');
  assert.equal(checkpoint.pendingApproval, undefined);
  assert.equal(checkpoint.version, cancelled.checkpointVersion);

  // 第二次取消命中终态：幂等返回，不再写检查点或重复发 run_aborted。
  const eventsAfterSecondCancel: RuntimeEvent[] = [];
  const off = runtime.onEvent((event) => {
    eventsAfterSecondCancel.push(event);
  });
  const again = await runtime.cancel(runId, '再次取消');
  off();
  assert.equal(again.status, RunStatus.Aborted);
  assert.equal(again.checkpointVersion, cancelled.checkpointVersion);
  assert.equal(again.error?.code, 'RUN_CANCELLED');
  assert.equal(eventsAfterSecondCancel.length, 0);

  // waiting_approval 被取消后，不能再提交审批或普通 resume。
  await assert.rejects(
    runtime.resumeAfterApproval(runId, { toolCallId: 'cancel-update', action: 'approve' }),
    InvalidRunStateError,
  );
});

// ───────────────────────────── AgentRuntime 事件与并发测试 ─────────────────────────────

test('AgentRuntime：events() 异步通道跨越审批挂起持续接收，replay 回放历史并关闭', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const llm = new MockLlmAdapter((request) => {
    if (request.step === 1) {
      return toolCallsResponse([{ id: 'evt-update', name: 'update_record', args: { id: 'rec-1', status: 'archived' } }], 30);
    }
    assert.equal(findToolMessage(request.messages, 'evt-update')?.isError, false);
    return finalResponse('事件流完成。', 20);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const runId = 'run-events-stream';

  // 先注册监听再调用 run()，确保不会漏掉 run_started。
  const channel = runtime.events(runId);
  const collected: RuntimeEvent[] = [];
  const consuming = (async (): Promise<void> => {
    for await (const event of channel) {
      collected.push(event);
    }
  })();

  const waiting = await runtime.run({ runId, prompt: '更新记录。' });
  assert.equal(waiting.status, RunStatus.WaitingApproval);
  await delay(0);
  assert.ok(collected.some((event) => event.type === 'run_suspended'), '挂起后通道应保持打开并已推送 run_suspended');
  assert.equal(collected.some((event) => event.type === 'run_completed'), false);

  const completed = await runtime.resumeAfterApproval(runId, {
    toolCallId: 'evt-update',
    action: 'approve',
    decidedBy: 'reviewer',
  });
  assert.equal(completed.status, RunStatus.Completed);
  await consuming;

  assert.ok(collected.length > 0);
  assertAllEventEnvelopes(collected, runId);
  assert.equal(collected[0]?.type, 'run_started');
  assert.equal(collected[collected.length - 1]?.type, 'run_completed');
  assert.ok(collected.some((event) => event.type === 'approval_requested'));
  assert.ok(collected.some((event) => event.type === 'run_suspended'));
  assert.ok(collected.some((event) => event.type === 'approval_resolved'));
  assert.ok(collected.some((event) => event.type === 'run_resumed'));
  assert.ok(isFinalRuntimeEvent(collected[collected.length - 1] as RuntimeEvent));
  assert.equal(isTerminalRuntimeEvent(collected[collected.length - 1] as RuntimeEvent), true);
  // 历史条数应远小于默认上限 200，replay 应完整回放并自动关闭。
  assert.ok(collected.length < 200);
  const replayed: RuntimeEvent[] = [];
  for await (const event of runtime.events(runId, { replay: true })) {
    replayed.push(event);
  }
  assert.deepEqual(
    replayed.map((event) => event.type),
    collected.map((event) => event.type),
  );
  assert.equal(replayed[0]?.runId, runId);
  assert.equal(replayed[0]?.type, 'run_started');
  assert.equal(replayed[replayed.length - 1]?.type, 'run_completed');
  assertAllEventEnvelopes(replayed, runId);
});

test('AgentRuntime：onEvent 监听器同步抛错或异步拒绝均被隔离，不影响主循环', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const runtime = new AgentRuntime({
    llm: new MockLlmAdapter(() => finalResponse('监听器异常不影响完成', 20)),
    checkpointStore: store,
    tools: createTestRegistry(stats),
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const offSync = runtime.onEvent(() => {
    throw new Error('同步监听器异常');
  });
  const offAsync = runtime.onEvent(async () => {
    throw new Error('异步监听器拒绝');
  });
  const runId = 'run-listener-isolation';
  const result = await runtime.run({
    runId,
    prompt: '测试监听器隔离。',
    onEvent: (event) => {
      // 逐调用回调同样可以抛同步异常。
      if (event.type === 'step_started') {
        throw new Error('逐调用监听器异常');
      }
    },
  });
  offSync();
  offAsync();
  await delay(0);

  assert.equal(result.status, RunStatus.Completed);
  assert.equal(result.finalMessage, '监听器异常不影响完成');
  const checkpoint = await store.load(runId);
  assert.ok(checkpoint);
  assert.equal(checkpoint.status, RunStatus.Completed);
});

test('AgentRuntime：同一 runId 并发启动被拒绝，并发 resume 仅一个成功、另一个 VersionConflictError 且不覆盖状态', async () => {
  const store = new MemoryCheckpointStore();
  const runId = 'run-concurrent-resume';
  const seeded = makeCheckpoint(runId);
  seeded.messages = [{ role: 'user', content: '请继续。' }];
  seeded.status = RunStatus.Running;
  seeded.usage = zeroUsage();
  await store.save(seeded, 0);

  let llmCalls = 0;
  let releaseLlm: () => void = () => undefined;
  const llm = new MockLlmAdapter(async () => {
    llmCalls += 1;
    await new Promise<void>((resolve) => {
      releaseLlm = resolve;
    });
    return finalResponse('并发续跑完成', 30);
  });
  const runtimeA = new AgentRuntime({
    llm,
    checkpointStore: store,
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const runtimeB = new AgentRuntime({
    llm,
    checkpointStore: store,
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });

  const promiseA = runtimeA.resume(runId);
  const promiseB = runtimeB.resume(runId);
  // 立即挂上 allSettled，确保败者的 VersionConflictError 在被 await 之前已被处理，
  // 不会作为未处理拒绝泄漏到进程级。
  const settledPromise = Promise.allSettled([promiseA, promiseB]);

  // 同一个运行时实例内，对同一 runId 的活动调用期间再次 resume 会被同步拒绝。
  await assert.rejects(runtimeA.resume(runId), RunAlreadyActiveError);

  // 胜者会停在等待 releaseLlm 的 LLM 调用中，败者此时已因版本冲突 reject；
  // 先等到胜者确实进入 LLM，再释放它，最后统一收集两边的结果。
  for (let attempt = 0; attempt < 200 && llmCalls === 0; attempt += 1) {
    await delay(2);
  }
  assert.equal(llmCalls, 1, '只允许获胜的 resume 进入 LLM');
  releaseLlm();
  const settled = await settledPromise;
  const fulfilled = settled.filter(
    (entry): entry is PromiseFulfilledResult<RunResult> => entry.status === 'fulfilled',
  );
  const rejected = settled.filter(
    (entry): entry is PromiseRejectedResult => entry.status === 'rejected',
  );
  assert.equal(fulfilled.length, 1, '并发 resume 只能有一个成功');
  assert.equal(rejected.length, 1, '另一个必须因乐观锁冲突失败');
  assert.ok(rejected[0]?.reason instanceof VersionConflictError);
  assert.equal(rejected[0].reason.runId, runId);
  assert.equal(rejected[0].reason.expectedVersion, 1);
  assert.equal(rejected[0].reason.actualVersion, 2);
  const winner = fulfilled[0]?.value;
  assert.ok(winner);
  assert.equal(winner.status, RunStatus.Completed);
  assert.equal(winner.finalMessage, '并发续跑完成');
  assert.equal(llmCalls, 1);
  assert.equal(winner.checkpointVersion, 3, 'seed v1 -> running v2 -> completed v3');

  const finalCheckpoint = await store.load(runId);
  assert.ok(finalCheckpoint);
  assert.equal(finalCheckpoint.status, RunStatus.Completed);
  assert.equal(finalCheckpoint.version, 3);
});

/** 第二次 save 时先注入一次“外部写入者”更新，用于测试运行时的版本冲突边界。 */
class ConflictInjectingStore implements CheckpointStore {
  private readonly inner: MemoryCheckpointStore;
  public saveAttempts = 0;

  constructor(inner: MemoryCheckpointStore) {
    this.inner = inner;
  }

  public load(runId: string): Promise<AgentCheckpoint | undefined> {
    return this.inner.load(runId);
  }

  public async save(checkpoint: AgentCheckpoint, expectedVersion: number): Promise<AgentCheckpoint> {
    this.saveAttempts += 1;
    if (this.saveAttempts === 2) {
      // 模拟另一个执行者在本次 save 之前成功写入 version+1。
      const current = await this.inner.load(checkpoint.runId);
      if (current === undefined) {
        throw new Error('测试存储内部错误：当前检查点不存在');
      }
      const external = structuredClone(current);
      external.metadata = { ...external.metadata, externalWriter: true };
      await this.inner.save(external, expectedVersion);
    }
    return this.inner.save(checkpoint, expectedVersion);
  }

  public delete(runId: string, expectedVersion?: number): Promise<boolean> {
    return this.inner.delete(runId, expectedVersion);
  }

  public list(): Promise<string[]> {
    return this.inner.list();
  }
}

test('AgentRuntime：检查点版本冲突向上抛出 VersionConflictError，不覆盖外部写入的新版本', async () => {
  const inner = new MemoryCheckpointStore();
  const injectingStore = new ConflictInjectingStore(inner);
  let llmCalls = 0;
  const llm = new MockLlmAdapter(() => {
    llmCalls += 1;
    return finalResponse('本次完成结果不应覆盖冲突版本', 30);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: injectingStore,
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const runId = 'run-version-conflict';
  const events: RuntimeEvent[] = [];
  await assert.rejects(
    runtime.run({
      runId,
      prompt: '触发版本冲突。',
      onEvent: (event) => {
        events.push(event);
      },
    }),
    (error: unknown): boolean => {
      assert.ok(error instanceof VersionConflictError);
      assert.equal(error.runId, runId);
      assert.equal(error.expectedVersion, 1);
      assert.equal(error.actualVersion, 2);
      return true;
    },
  );

  assert.equal(llmCalls, 1);
  assert.equal(injectingStore.saveAttempts, 2);
  // 外部写入者的 version=2 快照保持原样：运行时没有覆盖它。
  const persisted = await inner.load(runId);
  assert.ok(persisted);
  assert.equal(persisted.version, 2);
  assert.equal(persisted.metadata.externalWriter, true);
  assert.equal(persisted.status, RunStatus.Running);
  assert.equal(persisted.finalMessage, undefined);

  assertAllEventEnvelopes(events, runId);
  const conflictEvent = findEvent(events, 'run_error');
  assert.ok(conflictEvent);
  assert.equal(conflictEvent.status, RunStatus.Error);
  assert.equal(conflictEvent.error.code, 'VERSION_CONFLICT');
  assert.ok(conflictEvent.error.message.includes('检查点版本冲突'));
  assert.equal(events[events.length - 1]?.type, 'run_error');
  assert.equal(events[events.length - 1]?.runId, runId);
});

test('AgentRuntime：LLM 非法响应映射为 error 状态与 run_error 事件，resume 的未知 runId 抛 CheckpointNotFoundError', async () => {
  const store = new MemoryCheckpointStore();
  const badLlm = new MockLlmAdapter(
    () =>
      ({
        finishReason: 'stop',
        usage: { promptTokens: -1, completionTokens: 0, totalTokens: 0 },
        message: { role: 'assistant', content: '非法 usage' },
      }) as unknown as LlmResponse,
  );
  const runtime = new AgentRuntime({
    llm: badLlm,
    checkpointStore: store,
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const runId = 'run-invalid-llm';
  const events: RuntimeEvent[] = [];
  const result = await runtime.run({
    runId,
    prompt: '触发非法响应。',
    onEvent: (event) => {
      events.push(event);
    },
  });
  assert.equal(result.status, RunStatus.Error);
  assert.equal(result.error?.code, 'LLM_INVALID_RESPONSE');
  assert.equal(result.steps, 0);
  assert.equal(result.finalMessage, undefined);
  assertAllEventEnvelopes(events, runId);
  const errorEvent = findEvent(events, 'run_error');
  assert.ok(errorEvent);
  assert.equal(errorEvent.status, RunStatus.Error);
  assert.equal(errorEvent.error.code, 'LLM_INVALID_RESPONSE');
  assert.ok(errorEvent.error.suggestion?.includes('resume'));
  assert.equal(events[events.length - 1]?.type, 'run_error');

  const checkpoint = await store.load(runId);
  assert.ok(checkpoint);
  assert.equal(checkpoint.status, RunStatus.Error);
  assert.equal(checkpoint.error?.code, 'LLM_INVALID_RESPONSE');
  assert.equal(checkpoint.version, result.checkpointVersion);

  await assert.rejects(runtime.resume('run-that-does-not-exist'), CheckpointNotFoundError);
  await assert.rejects(
    runtime.run({ prompt: '   ' }),
    InvalidRunInputError,
  );
  await assert.rejects(
    runtime.run({
      messages: [{ role: 'tool', toolCallId: 'orphan', toolName: 'x', content: '{}' }],
      prompt: '孤立 tool 消息历史',
    }),
    InvalidRunInputError,
  );
});

// ───────────────────────────── 加固能力测试（幂等/HITL/压缩/事件/取消/发布） ─────────────────────────────

test('ToolExecutor：幂等状态机 pending 租约等待与过期接管、瞬态失败不固化、永久失败固化、不可逆写入幂等键门禁', async () => {
  const store = new InMemoryIdempotencyCache();
  const registry = new ToolRegistry();

  let leaseCalls = 0;
  registry.register({
    name: 'lease_op',
    description: '租约测试用幂等写入',
    effect: 'write_idempotent',
    retry: { maxRetries: 0, baseDelayMs: 0, maxDelayMs: 0, backoffFactor: 1, jitterRatio: 0 },
    schema: z.object({ id: z.string() }),
    async execute(input) {
      leaseCalls += 1;
      return { written: input.id };
    },
  });

  let transientCalls = 0;
  registry.register({
    name: 'transient_op',
    description: '第一次抛可重试错误，第二次成功',
    effect: 'write_idempotent',
    retry: { maxRetries: 0, baseDelayMs: 0, maxDelayMs: 0, backoffFactor: 1, jitterRatio: 0 },
    schema: z.object({ id: z.string() }),
    async execute(input) {
      transientCalls += 1;
      if (transientCalls === 1) {
        throw new ToolExecutionError('temporary failure token=abc123', {
          code: 'TEMP_FAIL',
          retryable: true,
          details: {
            authorization: 'Bearer secret-token-value',
            nested: { password: 'p@ssw0rd' },
          },
        });
      }
      return { ok: input.id };
    },
  });

  let permanentCalls = 0;
  registry.register({
    name: 'permanent_op',
    description: '不可重试业务失败',
    effect: 'write_idempotent',
    schema: z.object({ id: z.string() }),
    async execute() {
      permanentCalls += 1;
      throw new ToolExecutionError('业务规则拒绝', { code: 'BIZ_REJECT', retryable: false });
    },
  });

  let irreversibleCalls = 0;
  registry.register({
    name: 'irr_op',
    description: '不可逆写入',
    effect: 'write_irreversible',
    schema: z.object({ id: z.string() }),
    async execute(input) {
      irreversibleCalls += 1;
      return { deleted: input.id };
    },
  });

  const executor = new ToolExecutor({
    registry,
    idempotencyStore: store,
    idempotencyLeaseMs: 500,
    idempotencyWaitMs: 2000,
    idempotencyPollMs: 5,
    random: () => 0.5,
  });
  const makeContext = () => ({ runId: 'run-idem', step: 1, signal: new AbortController().signal });

  // 1) pending 租约：种入一个短租约 pending 记录，执行器必须尊重租约等待其过期后接管，而不是并发击穿。
  const leaseKey = deriveIdempotencyKey('run-idem', 1, 'lease-call', { id: 'rec-lease' });
  const seeded = store.acquire(leaseKey, {
    token: 'seed-token-0001',
    leaseMs: 70,
    intentDigest: 'seed-intent-digest',
    now: Date.now(),
  });
  assert.equal(seeded.status, 'acquired');
  const pending = store.getRecord(leaseKey);
  assert.equal(pending?.state, 'pending');
  assert.equal(pending?.leaseToken, 'seed-token-0001');
  assert.equal(pending?.intentDigest, 'seed-intent-digest');
  assert.ok((pending?.leaseExpiresAt ?? 0) > Date.now());

  const leaseStartedAt = Date.now();
  const leaseResult = await executor.execute(
    { id: 'lease-call', name: 'lease_op', args: { id: 'rec-lease' } },
    makeContext(),
  );
  const leaseElapsed = Date.now() - leaseStartedAt;
  assert.equal(leaseResult.ok, true);
  assert.equal(leaseResult.cached, false);
  assert.equal(leaseResult.deduplicated, false);
  assert.equal(leaseCalls, 1, '持有过期租约后只应真正执行一次');
  assert.ok(leaseElapsed >= 40, `应等待原 pending 租约过期后再接管，实际等待 ${leaseElapsed}ms`);
  const succeededRecord = store.getRecord(leaseKey);
  assert.equal(succeededRecord?.state, 'succeeded');
  assert.equal(succeededRecord?.leaseToken, undefined);
  assert.equal(succeededRecord?.result?.ok, true);
  assert.equal(
    succeededRecord?.intentDigest,
    deriveIntentDigest({
      runId: 'run-idem',
      step: 1,
      toolCallId: 'lease-call',
      toolName: 'lease_op',
      effect: 'write_idempotent',
      idempotencyKey: leaseKey,
      args: { id: 'rec-lease' },
    }),
    '执行前必须把意图摘要写入 pending 记录并在 succeeded 后保留',
  );
  const leaseAgain = await executor.execute(
    { id: 'lease-call', name: 'lease_op', args: { id: 'rec-lease' } },
    makeContext(),
  );
  assert.equal(leaseAgain.ok, true);
  assert.equal(leaseAgain.cached, true);
  assert.equal(leaseAgain.deduplicated, false);
  assert.equal(leaseAgain.durationMs, 0);
  assert.equal(leaseCalls, 1);

  // 2) 瞬态可重试失败不固化：记录 failed/transient 但不保存 result，旧 get 接口也不命中，同键再次调用可重新执行。
  const transientCall: ToolCall = { id: 'transient-call', name: 'transient_op', args: { id: 'rec-t' } };
  const transientFirst = await executor.execute(transientCall, makeContext());
  assert.equal(transientFirst.ok, false);
  assert.equal(transientFirst.error?.code, 'TEMP_FAIL');
  assert.equal(transientFirst.error?.retryable, true);
  assert.equal(transientCalls, 1);
  const transientRecord = store.getRecord(transientFirst.idempotencyKey);
  assert.equal(transientRecord?.state, 'failed');
  assert.equal(transientRecord?.failureKind, 'transient');
  assert.equal(transientRecord?.result, undefined, '瞬态失败不得固化 result');
  assert.equal(store.get(transientFirst.idempotencyKey), undefined);
  // 敏感信息脱敏：错误消息中的 token=、details 中的 authorization/password 均被遮蔽且不出现在 tool 消息中。
  assert.ok(!transientFirst.message.content.includes('abc123'));
  assert.ok(!transientFirst.message.content.includes('secret-token-value'));
  assert.ok(!transientFirst.message.content.includes('p@ssw0rd'));
  assert.ok(transientFirst.message.content.includes(REDACTED_VALUE));
  assert.equal(transientFirst.error?.message.includes('abc123'), false);
  assert.equal(transientFirst.error?.details?.authorization, REDACTED_VALUE);
  const nestedDetails = transientFirst.error?.details?.nested;
  assert.ok(isRecord(nestedDetails));
  assert.equal(nestedDetails.password, REDACTED_VALUE);

  const transientSecond = await executor.execute(transientCall, makeContext());
  assert.equal(transientSecond.ok, true);
  assert.equal(transientSecond.cached, false);
  assert.equal(transientCalls, 2, '瞬态失败后同键调用必须重新执行');
  assert.equal(store.getRecord(transientFirst.idempotencyKey)?.state, 'succeeded');

  // 3) 永久业务失败固化：同键后续调用直接复用失败结果，不再进入 handler。
  const permanentCall: ToolCall = { id: 'permanent-call', name: 'permanent_op', args: { id: 'rec-p' } };
  const permanentFirst = await executor.execute(permanentCall, makeContext());
  assert.equal(permanentFirst.ok, false);
  assert.equal(permanentFirst.error?.code, 'BIZ_REJECT');
  assert.equal(permanentCalls, 1);
  const permanentRecord = store.getRecord(permanentFirst.idempotencyKey);
  assert.equal(permanentRecord?.state, 'failed');
  assert.equal(permanentRecord?.failureKind, 'permanent');
  assert.equal(permanentRecord?.result?.ok, false);
  const permanentSecond = await executor.execute(permanentCall, makeContext());
  assert.equal(permanentSecond.ok, false);
  assert.equal(permanentSecond.cached, true);
  assert.equal(permanentSecond.deduplicated, false);
  assert.equal(permanentSecond.error?.code, 'BIZ_REJECT');
  assert.equal(permanentCalls, 1, '永久失败固化后不得再次调用 handler');

  // 4) write_irreversible 幂等键硬性门禁：显式空键直接拒绝且不触发 handler；非空显式键成功并记录意图摘要。
  const missingKeyResult = await executor.execute(
    { id: 'irr-bad', name: 'irr_op', args: { id: 'rec-x' }, idempotencyKey: '   ' },
    makeContext(),
  );
  assert.equal(missingKeyResult.ok, false);
  assert.equal(missingKeyResult.attempts, 0);
  assert.equal(missingKeyResult.error?.code, 'MISSING_IDEMPOTENCY_KEY');
  assert.equal(irreversibleCalls, 0);

  const explicitKey = 'business-key-0001';
  const irrResult = await executor.execute(
    { id: 'irr-ok', name: 'irr_op', args: { id: 'rec-x' }, idempotencyKey: explicitKey },
    makeContext(),
  );
  assert.equal(irrResult.ok, true);
  assert.equal(irrResult.idempotencyKey, explicitKey);
  assert.equal(irreversibleCalls, 1);
  const irrRecord = store.getRecord(explicitKey);
  assert.equal(irrRecord?.state, 'succeeded');
  assert.equal(
    irrRecord?.intentDigest,
    deriveIntentDigest({
      runId: 'run-idem',
      step: 1,
      toolCallId: 'irr-ok',
      toolName: 'irr_op',
      effect: 'write_irreversible',
      idempotencyKey: explicitKey,
      args: { id: 'rec-x' },
    }),
  );
});

test('ToolExecutor：工具输出与日志文本的敏感字段递归脱敏', async () => {
  const registry = new ToolRegistry();
  registry.register({
    name: 'echo_secret',
    description: '返回含敏感字段的对象',
    effect: 'read',
    schema: z.object({}),
    async execute() {
      return {
        access_token: 'tok-raw-123',
        nested: {
          apiKey: 'sk-raw-abcdef123456',
          password: 'hunter2',
          cookie: 'session=raw-cookie',
          safe: 'visible-value',
          note: 'Authorization: Bearer raw.bearer.token',
        },
        list: [{ clientSecret: 'client-secret-raw' }],
      };
    },
  });
  const executor = new ToolExecutor({ registry });
  const result = await executor.execute(
    { id: 'redact-1', name: 'echo_secret', args: {} },
    { runId: 'run-redact', step: 1, signal: new AbortController().signal },
  );
  assert.equal(result.ok, true);
  const raw = result.message.content;
  for (const leaked of ['tok-raw-123', 'sk-raw-abcdef123456', 'hunter2', 'session=raw-cookie', 'raw.bearer.token', 'client-secret-raw']) {
    assert.equal(raw.includes(leaked), false, `tool 消息不得包含敏感原文 ${leaked}`);
  }
  assert.ok(raw.includes('visible-value'));
  assert.ok(raw.includes(REDACTED_VALUE));
  const parsed = JSON.parse(raw) as unknown;
  assert.ok(isRecord(parsed));
  const output = parsed.output;
  assert.ok(isRecord(output));
  assert.equal(output.access_token, REDACTED_VALUE);
  const nested = output.nested;
  assert.ok(isRecord(nested));
  assert.equal(nested.apiKey, REDACTED_VALUE);
  assert.equal(nested.password, REDACTED_VALUE);
  assert.equal(nested.cookie, REDACTED_VALUE);
  assert.equal(nested.safe, 'visible-value');
  assert.ok(typeof nested.note === 'string' && nested.note.includes(REDACTED_VALUE));

  assert.equal(redactSensitiveText('token=abc&next=1'), `token=${REDACTED_VALUE}&next=1`);
  assert.ok(redactSensitiveText('sk-1234567890abcdef').includes(REDACTED_VALUE));
  const redacted = redactSensitive({ password: 'x', child: { nestedSecret: 'y' }, plain: 42 });
  assert.ok(isRecord(redacted));
  assert.equal(redacted.password, REDACTED_VALUE);
  const child = redacted.child;
  assert.ok(isRecord(child));
  assert.equal(child.nestedSecret, REDACTED_VALUE);
  assert.equal(redacted.plain, 42);
});

test('AgentRuntime HITL：editArgs 强制 schema 校验、风险升级二次审批门禁、审计记录与新旧幂等键关联', async () => {
  const store = new MemoryCheckpointStore();
  const toolCalls: Array<{ id: string; mode: 'single' | 'all' }> = [];
  let llmCalls = 0;
  const registry = new ToolRegistry();
  registry.register({
    name: 'bulk_update',
    description: '批量更新（mode=all 风险升级）',
    effect: 'write_idempotent',
    requiresApproval: true,
    schema: z.object({
      id: z.string().min(1),
      mode: z.enum(['single', 'all']),
      note: z.string().optional(),
    }),
    assessApproval: (args) => {
      const mode = args.mode;
      return {
        requiresApproval: true,
        riskLevel: mode === 'all' ? 'high' : 'medium',
        reason: mode === 'all' ? '批量范围风险高' : '单条更新风险中等',
      };
    },
    async execute(input) {
      toolCalls.push({ id: input.id, mode: input.mode });
      return { updated: true, ...input };
    },
  });
  const llm = new MockLlmAdapter((request) => {
    llmCalls += 1;
    if (request.step === 1) {
      return toolCallsResponse(
        [{ id: 'call-bulk', name: 'bulk_update', args: { id: 'rec-1', mode: 'single' } }],
        50,
      );
    }
    return finalResponse('已按审批后的参数执行完成。', 20);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: registry,
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const runId = 'run-hitl-reapproval';
  const initialArgs = { id: 'rec-1', mode: 'single' };
  const waiting = await runtime.run({ runId, prompt: '请更新记录 rec-1。' });
  assert.equal(waiting.status, RunStatus.WaitingApproval);
  const pendingCall = waiting.pendingApproval?.calls.find((call) => call.toolCallId === 'call-bulk');
  assert.ok(pendingCall);
  assert.equal(pendingCall.riskLevel, 'medium');
  assert.equal(pendingCall.riskReason, '单条更新风险中等');
  assert.equal(pendingCall.originalArgsHash, canonicalHash(initialArgs));
  const originalKey = deriveIdempotencyKey(runId, 1, 'call-bulk', initialArgs);
  assert.equal(pendingCall.originalIdempotencyKey, originalKey);
  const versionBeforeInvalid = waiting.checkpointVersion;

  // 1) editArgs 未通过 zod schema：必须拒绝且不修改检查点版本/参数。
  await assert.rejects(
    runtime.resumeAfterApproval(runId, {
      toolCallId: 'call-bulk',
      action: 'editArgs',
      editedArgs: { id: '', mode: 'all' },
      reason: '参数非法',
      actor: 'auditor-1',
    }),
    ApprovalDecisionError,
  );
  const afterInvalid = await store.load(runId);
  assert.ok(afterInvalid);
  assert.equal(afterInvalid.version, versionBeforeInvalid);
  assert.equal(afterInvalid.status, RunStatus.WaitingApproval);
  const callAfterInvalid = afterInvalid.pendingApproval?.calls.find((call) => call.toolCallId === 'call-bulk');
  assert.ok(callAfterInvalid);
  assert.equal(callAfterInvalid.approval, undefined);
  assert.deepEqual(callAfterInvalid.args, initialArgs);

  // 2) expectedVersion 乐观锁不匹配：抛出 VersionConflictError 且不修改状态。
  await assert.rejects(
    runtime.resumeAfterApproval(runId, {
      toolCallId: 'call-bulk',
      action: 'approve',
      expectedVersion: versionBeforeInvalid + 3,
    }),
    VersionConflictError,
  );
  const afterStale = await store.load(runId);
  assert.ok(afterStale);
  assert.equal(afterStale.version, versionBeforeInvalid);
  assert.equal(afterStale.status, RunStatus.WaitingApproval);

  // 3) editArgs 抬高风险等级（medium -> high）：本次修改不放行，调用进入“需重新审批”，审计记录写入 auditTrail。
  const editedArgs = { id: 'rec-1', mode: 'all' as const };
  const events: RuntimeEvent[] = [];
  const escalated = await runtime.resumeAfterApproval(
    runId,
    {
      toolCallId: 'call-bulk',
      action: 'editArgs',
      editedArgs,
      reason: '改为全量更新',
      actor: 'auditor-1',
      expectedVersion: versionBeforeInvalid,
    },
    {
      onEvent: (event) => {
        events.push(event);
      },
    },
  );
  assert.equal(escalated.status, RunStatus.WaitingApproval, '风险升级的 editArgs 不得直接放行执行');
  const callAfterEscalation = escalated.pendingApproval?.calls.find((call) => call.toolCallId === 'call-bulk');
  assert.ok(callAfterEscalation);
  assert.equal(callAfterEscalation.requiresApproval, true);
  assert.equal(callAfterEscalation.approval, undefined, '风险升级后仍处于未决状态，必须重新决策');
  assert.deepEqual(callAfterEscalation.args, editedArgs);
  assert.equal(callAfterEscalation.riskLevel, 'medium', '挂起快照冻结的原始风险等级不得被 editArgs 改写');
  assert.equal(callAfterEscalation.originalArgsHash, canonicalHash(initialArgs));
  assert.equal(callAfterEscalation.originalIdempotencyKey, originalKey);
  assert.equal(callAfterEscalation.auditTrail?.length, 1);
  const escalationAudit = callAfterEscalation.auditTrail?.[0];
  assert.ok(escalationAudit);
  assert.equal(escalationAudit.action, 'editArgs');
  assert.equal(escalationAudit.secondaryGate, 'requires_reapproval');
  assert.equal(escalationAudit.revalidated, true);
  assert.equal(escalationAudit.actor, 'auditor-1');
  assert.equal(escalationAudit.decidedBy, 'user');
  assert.equal(escalationAudit.reason, '改为全量更新');
  assert.ok(typeof escalationAudit.editedAt === 'string' && !Number.isNaN(Date.parse(escalationAudit.editedAt)));
  assert.equal(escalationAudit.riskLevel, 'high');
  assert.equal(escalationAudit.riskReason, '批量范围风险高');
  assert.equal(escalationAudit.beforeDigest, canonicalHash(initialArgs));
  assert.equal(escalationAudit.afterDigest, canonicalHash(editedArgs));
  assert.equal(escalationAudit.originalArgsHash, canonicalHash(initialArgs));
  assert.equal(escalationAudit.originalToolCallId, 'call-bulk');
  assert.equal(escalationAudit.originalIdempotencyKey, originalKey);
  const editedKey = deriveIdempotencyKey(runId, 1, 'call-bulk', editedArgs);
  assert.equal(escalationAudit.newIdempotencyKey, editedKey);
  assert.notEqual(editedKey, originalKey, 'editArgs 后新幂等键必须与原始幂等键不同');
  assert.equal(toolCalls.length, 0, '二次审批通过前不得执行工具');
  assert.equal(llmCalls, 1);

  const escalatedEvent = filterEvents(events, 'approval_resolved').at(-1);
  assert.ok(escalatedEvent);
  assert.equal(escalatedEvent.requiresReapproval, true);
  assert.equal(escalatedEvent.riskLevel, 'high');
  assert.equal(escalatedEvent.actor, 'auditor-1');
  assert.equal(escalatedEvent.beforeDigest, canonicalHash(initialArgs));
  assert.equal(escalatedEvent.afterDigest, canonicalHash(editedArgs));
  assert.equal(escalatedEvent.remainingApprovals, 1);

  // 4) 对同一 toolCallId 重新审批通过：按当前（升级风险后的）参数执行，审计 trail 保留且新旧幂等键关联完整。
  const completed = await runtime.resumeAfterApproval(runId, {
    toolCallId: 'call-bulk',
    action: 'approve',
    decidedBy: 'auditor-2',
    reason: '确认全量更新',
    expectedVersion: escalated.checkpointVersion,
  });
  assert.equal(completed.status, RunStatus.Completed);
  assert.equal(completed.finalMessage, '已按审批后的参数执行完成。');
  assert.deepEqual(toolCalls, [{ id: 'rec-1', mode: 'all' }]);
  assert.equal(llmCalls, 2);
  const toolMessage = findToolMessage(completed.messages, 'call-bulk');
  assert.ok(toolMessage);
  assert.equal(toolMessage.meta?.approved, true);
  const approvalAudit = toolMessage.meta?.approval;
  assert.ok(approvalAudit);
  assert.equal(approvalAudit.action, 'approve');
  assert.equal(approvalAudit.actor, 'auditor-2');
  assert.equal(approvalAudit.riskLevel, 'high');
  assert.equal(approvalAudit.originalIdempotencyKey, originalKey);
  assert.equal(approvalAudit.originalArgsHash, canonicalHash(initialArgs));
  assert.equal(approvalAudit.newIdempotencyKey, editedKey);
  assert.equal(approvalAudit.trail?.length, 1);
  assert.equal(approvalAudit.trail?.[0]?.secondaryGate, 'requires_reapproval');
});

test('AgentRuntime HITL：非升级 editArgs 放行并写入完整审计字段（actor/editedAt/前后摘要/新旧幂等键）', async () => {
  const store = new MemoryCheckpointStore();
  const updates: Array<{ id: string; status: 'active' | 'archived'; note?: string }> = [];
  let llmCalls = 0;
  const registry = new ToolRegistry();
  registry.register({
    name: 'update_record',
    description: '更新记录',
    effect: 'write_idempotent',
    requiresApproval: true,
    schema: z.object({
      id: z.string().min(1),
      status: z.enum(['active', 'archived']),
      note: z.string().optional(),
    }),
    async execute(input) {
      updates.push({ ...input });
      return { updated: true, ...input };
    },
  });
  const llm = new MockLlmAdapter((request) => {
    llmCalls += 1;
    if (request.step === 1) {
      return toolCallsResponse([
        { id: 'call-update', name: 'update_record', args: { id: 'rec-1', status: 'archived' } },
      ]);
    }
    return finalResponse('更新完成。');
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: registry,
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const runId = 'run-hitl-edit-pass';
  const originalArgs = { id: 'rec-1', status: 'archived' as const };
  const editedArgs = { id: 'rec-1', status: 'active' as const, note: '人工核对后调整' };
  const waiting = await runtime.run({ runId, prompt: '归档记录 rec-1。' });
  assert.equal(waiting.status, RunStatus.WaitingApproval);

  const completed = await runtime.resumeAfterApproval(runId, {
    toolCallId: 'call-update',
    action: 'editArgs',
    editedArgs,
    reason: '改为 active',
    actor: 'reviewer-9',
  });
  assert.equal(completed.status, RunStatus.Completed);
  assert.deepEqual(updates, [editedArgs]);
  assert.equal(llmCalls, 2);
  const toolMessage = findToolMessage(completed.messages, 'call-update');
  assert.ok(toolMessage);
  const audit = toolMessage.meta?.approval;
  assert.ok(audit);
  assert.equal(audit.action, 'editArgs');
  assert.equal(audit.actor, 'reviewer-9');
  assert.equal(audit.decidedBy, 'user');
  assert.equal(audit.reason, '改为 active');
  assert.ok(typeof audit.editedAt === 'string' && !Number.isNaN(Date.parse(audit.editedAt)));
  assert.deepEqual(audit.originalArgs, originalArgs);
  assert.deepEqual(audit.editedArgs, editedArgs);
  assert.equal(audit.beforeDigest, canonicalHash(originalArgs));
  assert.equal(audit.afterDigest, canonicalHash(editedArgs));
  assert.equal(audit.originalArgsHash, canonicalHash(originalArgs));
  assert.equal(audit.originalToolCallId, 'call-update');
  assert.equal(audit.originalIdempotencyKey, deriveIdempotencyKey(runId, 1, 'call-update', originalArgs));
  assert.equal(audit.newIdempotencyKey, deriveIdempotencyKey(runId, 1, 'call-update', editedArgs));
  assert.notEqual(audit.newIdempotencyKey, audit.originalIdempotencyKey);
  assert.equal(audit.riskLevel, 'medium');
  assert.equal(audit.revalidated, true);
  assert.equal(audit.secondaryGate, 'passed');
});

test('AgentRuntime HITL：同 runId 并发 resumeAfterApproval 返回 VersionConflictError，resumeAfterApproval 与 cancel 并发时级联中止', async () => {
  async function setupWaitingRun(runId: string, slow: boolean): Promise<{
    runtime: AgentRuntime;
    store: MemoryCheckpointStore;
    state: { calls: number; aborted: boolean; started: () => Promise<void>; activeTimers: number };
  }> {
    const store = new MemoryCheckpointStore();
    let startedResolve: (() => void) | undefined;
    const startedPromise = new Promise<void>((resolve) => {
      startedResolve = resolve;
    });
    const state = {
      calls: 0,
      aborted: false,
      activeTimers: 0,
      started: () => startedPromise,
    };
    const registry = new ToolRegistry();
    registry.register({
      name: 'slow_delete',
      description: '慢速删除（测试并发取消）',
      effect: 'write_irreversible',
      schema: z.object({ id: z.string() }),
      async execute(input, context) {
        state.calls += 1;
        startedResolve?.();
        if (!slow) {
          return { deleted: input.id };
        }
        state.activeTimers += 1;
        return new Promise<never>((_resolve, reject) => {
          const timer = setTimeout(() => {
            state.activeTimers -= 1;
            reject(new Error('不应等待到定时器完成'));
          }, 10_000);
          context.signal.addEventListener(
            'abort',
            () => {
              clearTimeout(timer);
              state.activeTimers -= 1;
              state.aborted = true;
              reject(new Error('工具收到中止信号'));
            },
            { once: true },
          );
        });
      },
    });
    const llm = new MockLlmAdapter((request) => {
      if (request.step === 1) {
        return toolCallsResponse([{ id: 'call-slow', name: 'slow_delete', args: { id: 'rec-1' } }]);
      }
      return finalResponse('完成。');
    });
    const runtime = new AgentRuntime({
      llm,
      checkpointStore: store,
      tools: registry,
      budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5, maxWallTimeMs: 60_000 },
    });
    const waiting = await runtime.run({ runId, prompt: '删除 rec-1。' });
    assert.equal(waiting.status, RunStatus.WaitingApproval);
    return { runtime, store, state };
  }

  // 1) 同一 runId 并发 resumeAfterApproval：仅一个成功，另一个得到 VersionConflictError 且不覆盖状态。
  const fast = await setupWaitingRun('run-hitl-concurrent-resume', false);
  const [first, second] = await Promise.allSettled([
    fast.runtime.resumeAfterApproval('run-hitl-concurrent-resume', { toolCallId: 'call-slow', action: 'approve' }),
    fast.runtime.resumeAfterApproval('run-hitl-concurrent-resume', { toolCallId: 'call-slow', action: 'approve' }),
  ]);
  assert.equal(first.status, 'fulfilled');
  assert.equal(second.status, 'rejected');
  if (second.status === 'rejected') {
    assert.ok(second.reason instanceof VersionConflictError, '并发 resumeAfterApproval 必须以 VersionConflictError 拒绝');
  }
  assert.equal(fast.state.calls, 1, '并发审批只能触发一次工具执行');
  const fastCheckpoint = await fast.store.load('run-hitl-concurrent-resume');
  assert.ok(fastCheckpoint);
  assert.equal(fastCheckpoint.status, RunStatus.Completed);

  // 2) resumeAfterApproval 正在执行慢工具时并发 cancel：同一活动句柄被中止，工具收到 AbortSignal，无定时器悬挂。
  const slow = await setupWaitingRun('run-hitl-resume-cancel', true);
  const resumePromise = slow.runtime.resumeAfterApproval('run-hitl-resume-cancel', {
    toolCallId: 'call-slow',
    action: 'approve',
  });
  await slow.state.started();
  const cancelPromise = slow.runtime.cancel('run-hitl-resume-cancel', '用户中途取消');
  const [resumeSettled, cancelSettled] = await Promise.allSettled([resumePromise, cancelPromise]);
  assert.equal(resumeSettled.status, 'fulfilled');
  assert.equal(cancelSettled.status, 'fulfilled');
  if (resumeSettled.status === 'fulfilled' && cancelSettled.status === 'fulfilled') {
    assert.equal(resumeSettled.value.status, RunStatus.Aborted);
    assert.equal(cancelSettled.value.status, RunStatus.Aborted);
    assert.equal(resumeSettled.value.checkpointVersion, cancelSettled.value.checkpointVersion);
  }
  assert.equal(slow.state.calls, 1);
  assert.equal(slow.state.aborted, true, '取消必须级联中止底层工具请求');
  await delay(20);
  assert.equal(slow.state.activeTimers, 0, '取消后不得残留活动定时器');
  const slowCheckpoint = await slow.store.load('run-hitl-resume-cancel');
  assert.ok(slowCheckpoint);
  assert.equal(slowCheckpoint.status, RunStatus.Aborted);
});

test('ContextCompactor：压缩后 tool_call_id 严格配对校验、孤儿清理、非法序列检测与截断引用元数据', () => {
  // 1) 纯校验函数：合法组通过，孤儿/失配/重复/缺失分别报错。
  const validMessages: Message[] = [
    { role: 'user', content: 'q' },
    {
      role: 'assistant',
      content: null,
      toolCalls: [
        { id: 'a', name: 't', args: {} },
        { id: 'b', name: 't', args: {} },
      ],
    },
    { role: 'tool', toolCallId: 'a', toolName: 't', content: '1' },
    { role: 'tool', toolCallId: 'b', toolName: 't', content: '2' },
    { role: 'assistant', content: 'done' },
  ];
  assert.deepEqual(validateToolMessagePairing(validMessages), []);

  const orphanIssues = validateToolMessagePairing([
    { role: 'user', content: 'q' },
    { role: 'tool', toolCallId: 'ghost', toolName: 't', content: 'x' },
  ]);
  assert.equal(orphanIssues[0]?.code, 'orphan_tool');
  assert.equal(orphanIssues[0]?.toolCallId, 'ghost');

  const mismatchIssues = validateToolMessagePairing([
    {
      role: 'assistant',
      content: null,
      toolCalls: [{ id: 'a', name: 't', args: {} }],
    },
    { role: 'tool', toolCallId: 'other', toolName: 't', content: 'x' },
  ]);
  assert.ok(mismatchIssues.some((issue) => issue.code === 'mismatched_tool'));
  assert.ok(mismatchIssues.some((issue) => issue.code === 'missing_tool_response' && issue.toolCallId === 'a'));

  const duplicateIssues = validateToolMessagePairing([
    {
      role: 'assistant',
      content: null,
      toolCalls: [{ id: 'a', name: 't', args: {} }],
    },
    { role: 'tool', toolCallId: 'a', toolName: 't', content: '1' },
    { role: 'tool', toolCallId: 'a', toolName: 't', content: '2' },
  ]);
  assert.ok(duplicateIssues.some((issue) => issue.code === 'duplicate_tool'));

  const splitGroupIssues = validateToolMessagePairing([
    {
      role: 'assistant',
      content: null,
      toolCalls: [
        { id: 'a', name: 't', args: {} },
        { id: 'b', name: 't', args: {} },
      ],
    },
    { role: 'tool', toolCallId: 'a', toolName: 't', content: '1' },
    { role: 'user', content: '插队消息' },
    { role: 'tool', toolCallId: 'b', toolName: 't', content: '2' },
  ]);
  assert.ok(splitGroupIssues.some((issue) => issue.code === 'missing_tool_response' && issue.toolCallId === 'b'));
  assert.ok(splitGroupIssues.some((issue) => issue.code === 'orphan_tool' && issue.toolCallId === 'b'));

  // 2) 超长输出截断：保留引用句柄说明与长度元数据，且序列配对仍然合法。
  const truncating = new ContextCompactor({ maxContextTokens: 100_000, maxToolOutputTokens: 128 });
  const longOutput = `HEAD-${'z'.repeat(3000)}-TAIL`;
  const truncResult = truncating.compact([
    { role: 'user', content: '读取大输出' },
    {
      role: 'assistant',
      content: null,
      toolCalls: [{ id: 'call-long', name: 'noisy', args: {} }],
    },
    {
      role: 'tool',
      toolCallId: 'call-long',
      toolName: 'noisy',
      content: longOutput,
      meta: { runId: 'run-trunc', step: 1, toolCallId: 'call-long' },
    },
  ]);
  assert.deepEqual(validateToolMessagePairing(truncResult.messages), []);
  const truncatedTool = truncResult.messages[2];
  assert.ok(truncatedTool?.role === 'tool');
  if (truncatedTool.role === 'tool') {
    assert.equal(truncatedTool.meta?.truncated, true);
    assert.equal(truncatedTool.meta?.reference, 'tool://run-trunc/call-long/output');
    const note = truncatedTool.meta?.referenceNote;
    assert.equal(typeof note, 'string');
    assert.ok(typeof note === 'string' && note.includes('tool://run-trunc/call-long/output'));
    assert.ok(typeof note === 'string' && note.includes('省略'));
    const handle = truncatedTool.meta?.referenceHandle;
    assert.ok(isRecord(handle));
    assert.equal(handle.scheme, 'tool');
    assert.equal(handle.reference, 'tool://run-trunc/call-long/output');
    assert.equal(handle.runId, 'run-trunc');
    assert.equal(handle.toolCallId, 'call-long');
    assert.equal(truncatedTool.meta?.originalChars, Array.from(longOutput).length);
    assert.equal(truncatedTool.meta?.omittedChars, Array.from(longOutput).length - (Array.from(longOutput).length > 0 ? Number(truncatedTool.meta?.retainedChars ?? 0) : 0));
    assert.ok(Number(truncatedTool.meta?.retainedChars) > 0);
    assert.ok(Number(truncatedTool.meta?.originalChars) > Number(truncatedTool.meta?.omittedChars));
    assert.ok(truncatedTool.content.includes('[工具输出已截断并引用化]'));
    assert.ok(truncatedTool.content.includes('--- 头部 ---'));
    assert.ok(truncatedTool.content.includes('--- 尾部 ---'));
  }

  // 3) 超预算压缩：旧轮次中的孤儿/失配 tool 消息被丢弃，输出严格合法；已审批交换组完整保留。
  const compacting = new ContextCompactor({
    maxContextTokens: 220,
    recentTurns: 1,
    maxToolOutputTokens: 60,
    summaryMaxTokens: 180,
  });
  const approvedAudit: ApprovalAudit = {
    action: 'approve',
    decidedAt: new Date().toISOString(),
    decidedBy: 'reviewer',
  };
  const messyMessages: Message[] = [
    { role: 'system', content: 'SYS' },
    { role: 'user', content: `旧轮：${'甲'.repeat(100)}` },
    {
      role: 'assistant',
      content: null,
      toolCalls: [{ id: 'keep-approved', name: 'update', args: { id: 'r1' } }],
    },
    {
      role: 'tool',
      toolCallId: 'keep-approved',
      toolName: 'update',
      content: JSON.stringify({ ok: true }),
      meta: { approved: true, approval: approvedAudit, runId: 'run-messy' },
    },
    {
      role: 'assistant',
      content: null,
      toolCalls: [{ id: 'drop-unapproved', name: 'fetch', args: { url: 'https://example.test' } }],
    },
    {
      role: 'tool',
      toolCallId: 'drop-unapproved',
      toolName: 'fetch',
      content: `LONG-${'x'.repeat(600)}`,
      meta: { runId: 'run-messy' },
    },
    { role: 'tool', toolCallId: 'ghost-orphan', toolName: 'fetch', content: '孤儿输出' },
    { role: 'assistant', content: '旧轮完成' },
    { role: 'user', content: `最近轮：${'乙'.repeat(80)}` },
    { role: 'assistant', content: '最近回答' },
  ];
  const compacted = compacting.compact(messyMessages);
  assert.equal(compacted.compacted, true);
  assert.equal(compacted.truncatedToolOutputs, 1, '超长未审批输出在预截断阶段被计数');
  assert.equal(compacted.preservedApprovedToolCalls, 1);
  assert.deepEqual(validateToolMessagePairing(compacted.messages), [], '压缩后的消息序列必须严格合法');
  const keptToolIds = compacted.messages
    .filter((message): message is ToolMessage => message.role === 'tool')
    .map((message) => message.toolCallId);
  assert.deepEqual(keptToolIds, ['keep-approved']);
  assert.equal(keptToolIds.includes('ghost-orphan'), false);
  for (let index = 0; index < compacted.messages.length; index += 1) {
    const message = compacted.messages[index];
    if (message?.role !== 'tool') {
      continue;
    }
    let previousIndex = index - 1;
    while (previousIndex >= 0 && compacted.messages[previousIndex]?.role === 'tool') {
      previousIndex -= 1;
    }
    const owner = previousIndex >= 0 ? compacted.messages[previousIndex] : undefined;
    assert.ok(owner?.role === 'assistant');
    if (owner.role === 'assistant') {
      assert.ok(owner.toolCalls?.some((call) => call.id === message.toolCallId) === true);
    }
  }
  // 原始输入不得被就地修改。
  assert.equal(messyMessages.length, 10);
  assert.ok(messyMessages.some((message) => message.role === 'tool' && message.toolCallId === 'ghost-orphan'));
});

test('AgentRuntime：RuntimeEvent seq 单调递增、afterSeq 游标重连回放、有界队列丢弃最旧事件与 AbortSignal 关闭通道', async () => {
  const store = new MemoryCheckpointStore();
  const stats = emptyStats();
  const registry = createTestRegistry(stats);
  const llm = new MockLlmAdapter((request) => {
    if (request.step === 1) {
      return toolCallsResponse([{ id: 'cursor-weather', name: 'get_weather', args: { city: '上海' } }], 30);
    }
    return finalResponse('事件流完成。', 20);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: registry,
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const runId = 'run-event-cursor';
  const events: RuntimeEvent[] = [];
  const result = await runtime.run({
    runId,
    prompt: '查询上海天气。',
    onEvent: (event) => {
      events.push(event);
    },
  });
  assert.equal(result.status, RunStatus.Completed);
  assert.ok(events.length >= 8, '应有足够事件验证游标');
  const seqs = events.map((event) => event.seq);
  for (let index = 0; index < seqs.length; index += 1) {
    assert.equal(seqs[index], index + 1, `seq 必须从 1 开始严格单调递增，下标 ${index}`);
  }
  assertAllEventEnvelopes(events, runId);

  // afterSeq 重连：自动回放 seq > afterSeq 的历史事件，并在历史末尾为终态时关闭通道。
  const replayAfter = 3;
  const replayed: RuntimeEvent[] = [];
  for await (const event of runtime.events(runId, { afterSeq: replayAfter })) {
    replayed.push(event);
  }
  assert.deepEqual(
    replayed.map((event) => event.seq),
    events.filter((event) => (event.seq ?? 0) > replayAfter).map((event) => event.seq),
  );
  assert.ok(replayed.every((event) => (event.seq ?? 0) > replayAfter));
  assert.equal(replayed.at(-1)?.type, 'run_completed');
  const replayedViaReplayFlag: RuntimeEvent[] = [];
  for await (const event of runtime.events(runId, { replay: true, afterSeq: 5 })) {
    replayedViaReplayFlag.push(event);
  }
  assert.deepEqual(
    replayedViaReplayFlag.map((event) => event.seq),
    events.filter((event) => (event.seq ?? 0) > 5).map((event) => event.seq),
  );

  // 有界队列：订阅后不消费，慢消费导致队列只保留最后 maxQueueSize 条，且终态会关闭通道。
  const runId2 = 'run-event-bounded';
  const boundedChannel = runtime.events(runId2, { maxQueueSize: 2 });
  const fullEvents2: RuntimeEvent[] = [];
  const result2 = await runtime.run({
    runId: runId2,
    prompt: '再次查询上海天气。',
    onEvent: (event) => {
      fullEvents2.push(event);
    },
  });
  assert.equal(result2.status, RunStatus.Completed);
  assert.ok(fullEvents2.length > 2);
  const bounded: RuntimeEvent[] = [];
  for await (const event of boundedChannel) {
    bounded.push(event);
  }
  assert.deepEqual(
    bounded.map((event) => event.seq),
    fullEvents2.slice(-2).map((event) => event.seq),
    '慢消费时队列应丢弃最旧事件，仅保留最后 maxQueueSize 条',
  );

  // AbortSignal 可关闭尚无任何事件的等待通道，避免悬挂迭代。
  const controller = new AbortController();
  const waitingChannel = runtime.events('run-never-started', { signal: controller.signal });
  const iterator = waitingChannel[Symbol.asyncIterator]();
  const pendingNext = iterator.next();
  controller.abort();
  const doneResult = await pendingNext;
  assert.equal(doneResult.done, true);
});

test('AgentRuntime：取消后无悬挂定时器/外部监听，且 LLM 异常与取消记录保守 usage 兜底', async () => {
  // 1) 工具长时间挂起 + 外部 AbortSignal 监听计数：cancel 后工具中止、定时器清理、外部监听移除、无后续调度。
  const store = new MemoryCheckpointStore();
  let toolStartedResolve: (() => void) | undefined;
  const toolStarted = new Promise<void>((resolve) => {
    toolStartedResolve = resolve;
  });
  let activeToolTimers = 0;
  let toolAborted = false;
  let toolCalls = 0;
  const registry = new ToolRegistry();
  registry.register({
    name: 'hang_tool',
    description: '挂起直到取消',
    effect: 'read',
    schema: z.object({}),
    async execute(_input, context) {
      toolCalls += 1;
      toolStartedResolve?.();
      activeToolTimers += 1;
      return new Promise<never>((_resolve, reject) => {
        const timer = setTimeout(() => {
          activeToolTimers -= 1;
          reject(new Error('不应等待到超时'));
        }, 30_000);
        context.signal.addEventListener(
          'abort',
          () => {
            clearTimeout(timer);
            activeToolTimers -= 1;
            toolAborted = true;
            reject(new Error('工具收到取消信号'));
          },
          { once: true },
        );
      });
    },
  });
  const llm = new MockLlmAdapter((request) => {
    if (request.step === 1) {
      return toolCallsResponse([{ id: 'hang-call', name: 'hang_tool', args: {} }], 40);
    }
    return finalResponse('不应到达。', 10);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: registry,
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5, maxWallTimeMs: 60_000 },
  });
  const runId = 'run-cancel-cleanup';
  const external = new AbortController();
  const signal = external.signal;
  const originalAdd = signal.addEventListener.bind(signal);
  const originalRemove = signal.removeEventListener.bind(signal);
  let runtimeExternalListeners = 0;
  Object.defineProperty(signal, 'addEventListener', {
    configurable: true,
    value: (...args: Parameters<AbortSignal['addEventListener']>): void => {
      const [type, listener] = args;
      if (type === 'abort' && listener !== null) {
        runtimeExternalListeners += 1;
      }
      originalAdd(...args);
    },
  });
  Object.defineProperty(signal, 'removeEventListener', {
    configurable: true,
    value: (...args: Parameters<AbortSignal['removeEventListener']>): void => {
      const [type, listener] = args;
      if (type === 'abort' && listener !== null) {
        runtimeExternalListeners -= 1;
      }
      originalRemove(...args);
    },
  });
  const events: RuntimeEvent[] = [];
  const running = runtime.run({
    runId,
    prompt: '调用挂起工具。',
    signal,
  });
  await toolStarted;
  const cancelled = await runtime.cancel(runId, '关闭窗口');
  const runResult = await running;
  assert.equal(cancelled.status, RunStatus.Aborted);
  assert.equal(runResult.status, RunStatus.Aborted);
  assert.equal(toolCalls, 1);
  assert.equal(toolAborted, true, 'cancel 必须级联中止工具上下文信号');
  assert.equal(activeToolTimers, 0, '工具定时器必须被清理');
  assert.equal(runtimeExternalListeners, 0, '运行结束后必须移除外部 AbortSignal 监听，避免泄漏');
  await delay(20);
  assert.equal(toolCalls, 1, '取消后不得再调度任何工具调用');
  // 取消发生在工具阶段之后；为覆盖 LLM 中断的 usage 兜底，另起一个等待 LLM 的 run 并取消。
  const llmWaitStore = new MemoryCheckpointStore();
  const llmWaitEvents: RuntimeEvent[] = [];
  let llmSignalAborted = false;
  const hangingLlm = new MockLlmAdapter((request) => {
    return new Promise<LlmResponse>((_resolve, reject) => {
      request.signal.addEventListener(
        'abort',
        () => {
          llmSignalAborted = true;
          reject(new Error('LLM 请求被取消'));
        },
        { once: true },
      );
    });
  });
  const runtime2 = new AgentRuntime({
    llm: hangingLlm,
    checkpointStore: llmWaitStore,
    tools: new ToolRegistry(),
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5, maxWallTimeMs: 60_000 },
  });
  const llmRunId = 'run-cancel-llm-usage';
  const llmRunning = runtime2.run({
    runId: llmRunId,
    prompt: '等待不会返回的 LLM。',
    onEvent: (event) => {
      llmWaitEvents.push(event);
    },
  });
  await delay(10);
  const llmCancelled = await runtime2.cancel(llmRunId, '用户取消');
  const llmRunResult = await llmRunning;
  assert.equal(llmCancelled.status, RunStatus.Aborted);
  assert.equal(llmRunResult.status, RunStatus.Aborted);
  assert.equal(llmSignalAborted, true, '取消必须级联中止底层 LLM 请求');
  assert.equal(llmRunResult.usage.fallback, true, 'LLM 中断时必须标记 usage 为保守兜底');
  assert.equal(llmRunResult.usage.fallbackReason, 'aborted');
  assert.ok(llmRunResult.usage.promptTokens > 0, '兜底估算至少应记录输入侧 token');
  assert.equal(llmRunResult.usage.completionTokens, 0);
  const fallbackEvent = findEvent(llmWaitEvents, 'usage_fallback_recorded');
  assert.ok(fallbackEvent);
  assert.equal(fallbackEvent.reason, 'aborted');
  assert.equal(fallbackEvent.totalUsage.fallback, true);
  const llmCheckpoint = await llmWaitStore.load(llmRunId);
  assert.ok(llmCheckpoint);
  assert.equal(llmCheckpoint.usage.fallback, true);
  assert.equal(llmCheckpoint.usage.fallbackReason, 'aborted');

  // 2) LLM 异常中断（非取消）：映射为 error 状态，同时记录 llm_error usage 兜底。
  const errorStore = new MemoryCheckpointStore();
  const errorEvents: RuntimeEvent[] = [];
  const failingLlm = new MockLlmAdapter(() => {
    throw new Error('流式连接被上游重置');
  });
  const runtime3 = new AgentRuntime({
    llm: failingLlm,
    checkpointStore: errorStore,
    tools: new ToolRegistry(),
    budget: { maxSteps: 5, maxTotalTokens: 5000, softTotalTokens: 4000, maxCostUsd: 5 },
  });
  const errorRunId = 'run-llm-error-usage';
  const errorResult = await runtime3.run({
    runId: errorRunId,
    prompt: '触发 LLM 异常。',
    onEvent: (event) => {
      errorEvents.push(event);
    },
  });
  assert.equal(errorResult.status, RunStatus.Error);
  assert.equal(errorResult.error?.code, 'LLM_ERROR');
  assert.equal(errorResult.usage.fallback, true);
  assert.equal(errorResult.usage.fallbackReason, 'llm_error');
  assert.ok(errorResult.usage.promptTokens > 0);
  assert.equal(errorResult.usage.completionTokens, 0);
  const errorFallbackEvent = findEvent(errorEvents, 'usage_fallback_recorded');
  assert.ok(errorFallbackEvent);
  assert.equal(errorFallbackEvent.reason, 'llm_error');
});

test('发布产物：npm pack --dry-run 清单完整包含 dist 入口且无源码目录泄漏', () => {
  const packageRoot = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
  // Windows 下 npm 为 .cmd 脚本，使用常量命令字符串配合 shell，避免 DEP0190 警告。
  const pack = process.platform === 'win32'
    ? spawnSync('npm pack --dry-run --json --ignore-scripts', {
        cwd: packageRoot,
        encoding: 'utf8',
        shell: true,
        timeout: 30_000,
      })
    : spawnSync('npm', ['pack', '--dry-run', '--json', '--ignore-scripts'], {
        cwd: packageRoot,
        encoding: 'utf8',
        timeout: 30_000,
      });
  assert.equal(pack.status, 0, `npm pack --dry-run 失败：${pack.stderr || pack.stdout}`);
  const output = pack.stdout;
  const jsonStart = output.indexOf('[');
  assert.ok(jsonStart >= 0, 'npm pack --json 输出应包含 JSON 数组');
  const parsed: unknown = JSON.parse(output.slice(jsonStart));
  assert.ok(Array.isArray(parsed) && parsed.length > 0);
  const entry: unknown = parsed[0];
  assert.ok(isRecord(entry));
  assert.ok(typeof entry.filename === 'string' && entry.filename.endsWith('.tgz'));
  const filesField = entry.files;
  assert.ok(Array.isArray(filesField));
  const packedPaths = new Set<string>();
  for (const file of filesField) {
    if (isRecord(file) && typeof file.path === 'string') {
      packedPaths.add(file.path.replace(/\\/g, '/'));
    }
  }
  const requiredPaths = [
    'package.json',
    'README.md',
    'dist/agent-runtime/index.js',
    'dist/agent-runtime/index.d.ts',
    'dist/agent-runtime/runtime.js',
    'dist/agent-runtime/runtime.d.ts',
    'dist/agent-runtime/tool-executor.js',
    'dist/agent-runtime/tool-executor.d.ts',
    'dist/agent-runtime/checkpoint.js',
    'dist/agent-runtime/checkpoint.d.ts',
    'dist/agent-runtime/compactor.js',
    'dist/agent-runtime/compactor.d.ts',
    'dist/agent-runtime/guards.js',
    'dist/agent-runtime/guards.d.ts',
    'dist/agent-runtime/types.js',
    'dist/agent-runtime/types.d.ts',
  ];
  for (const requiredPath of requiredPaths) {
    assert.equal(packedPaths.has(requiredPath), true, `tarball 缺少 ${requiredPath}`);
  }
  for (const packedPath of packedPaths) {
    assert.equal(packedPath.startsWith('src/'), false, `tarball 不应包含源码目录：${packedPath}`);
    assert.equal(packedPath.startsWith('node_modules/'), false, `tarball 不应包含 node_modules：${packedPath}`);
    assert.equal(packedPath.endsWith('.map'), false, `tarball 不应包含 source map：${packedPath}`);
  }
});
