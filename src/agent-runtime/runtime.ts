/**
 * AgentRuntime：生产级 Agent 主循环。
 *
 * 状态机：
 *   running ──最终回答──▶ completed
 *      │ ├─预算硬上限──▶ budget_exceeded
 *      │ ├─步数耗尽────▶ max_steps
 *      │ ├─需要审批────▶ waiting_approval ──resumeAfterApproval──▶ running
 *      │ ├─取消/中止────▶ aborted
 *      │ └─异常/熔断────▶ error
 *
 * 关键不变量：
 * 1. 任何 LLM 响应只要包含 tool_calls，运行时都会先把 assistant 消息与完整工具批次
 *    （PendingApproval，包含自动执行的调用）落盘，再执行副作用。这样即使执行中崩溃，
 *    恢复时也会使用完全相同的 step/toolCallId/args 派生幂等键，不会重复副作用。
 * 2. 每个 assistant tool_call 最终一定有对应的 role="tool" 消息；用户 reject 时补齐
 *    TOOL_REJECTED 错误响应，循环熔断时补齐 LOOP_DETECTED / TOOL_CALL_SKIPPED 响应。
 * 3. 每次写检查点都必须携带旧版本做乐观锁校验；冲突会中止本次调用并抛出
 *    VersionConflictError，绝不覆盖其他执行者的新状态。
 * 4. 取消/中止时：AbortSignal 链接到 LLM 与工具执行；不再调度新工具；定时器与监听器
 *    在 finally 中清理；最终状态 aborted（或预算墙钟超时的 budget_exceeded）落盘。
 */

import { randomUUID } from 'node:crypto';
import type { CheckpointStore } from './checkpoint.js';
import { ContextCompactor, estimateMessageTokens, estimateTokens } from './compactor.js';
import {
  BudgetGuard,
  LoopDetector,
  addUsage,
  canonicalHash,
  resolveBudgetPolicy,
  zeroUsage,
} from './guards.js';
import type { LoopDetectionResult, LoopDetectorOptions } from './guards.js';
import {
  ToolExecutor,
  ToolRegistry,
  attachApprovalAudit,
  defaultRiskLevel,
  deriveIdempotencyKey,
  riskRank,
} from './tool-executor.js';
import type { ApprovalAssessment, ToolBatchContext, ToolExecutionHooks } from './tool-executor.js';
import {
  RunStatus,
  VersionConflictError,
  isFinalRuntimeEvent,
} from './types.js';
import type {
  AgentCheckpoint,
  ApprovalAction,
  ApprovalAudit,
  ApprovalDecision,
  ApprovalResolvedEvent,
  ApprovalRequestedEvent,
  AssistantMessage,
  BudgetCheckResult,
  BudgetPolicy,
  BudgetViolation,
  CheckpointSavedEvent,
  ContextCompactedEvent,
  LlmAdapter,
  LlmFinishReason,
  LlmRequest,
  LlmResponse,
  Message,
  PendingApproval,
  PendingToolCall,
  RunAbortedEvent,
  RunBudgetExceededEvent,
  RunCompletedEvent,
  RunControlOptions,
  RunError,
  RunErrorEvent,
  RunInput,
  RunMaxStepsEvent,
  RunResult,
  RunSuspendedEvent,
  RuntimeEvent,
  RuntimeEventBase,
  RuntimeEventListener,
  RuntimeEventsOptions,
  StepStartedEvent,
  ToolCall,
  ToolCallCompletedEvent,
  ToolCallRejectedEvent,
  ToolCallStartedEvent,
  ToolEffect,
  ToolMessage,
  ToolRetryScheduledEvent,
  Usage,
  UsageFallbackRecordedEvent,
} from './types.js';

/** 循环检测命中后的收窄类型。 */
type LoopedDetection = Extract<LoopDetectionResult, { looped: true }>;

/** 捕获的主动中止来源；budget_wall 会映射为 budget_exceeded 而非 aborted。 */
type AbortSource = 'external' | 'cancel' | 'budget_wall';

/** 单个运行中的活动句柄；done 是包含清理逻辑的最终 Promise。 */
interface ActiveRunHandle {
  runId: string;
  controller: AbortController;
  abortSource: AbortSource | null;
  /**
   * 该活动调用最近一次加载或落盘的检查点版本。
   * 并发 resumeAfterApproval 被拒绝时用于构造与 CheckpointStore 一致的 VersionConflictError。
   */
  currentVersion: number;
  done?: Promise<RunResult>;
  cleanup?: () => void;
}

/** 单个 run 的事件流状态：事件游标与有界历史（用于重连回放）。 */
interface RunEventStreamState {
  /** 已分配的最大 seq；同一 run 内严格单调递增。 */
  lastSeq: number;
  /** 最近的若干事件（深拷贝），最多 eventHistoryLimit 条。 */
  history: RuntimeEvent[];
}

/** 一次 run/resume/resumeAfterApproval 调用期间的上下文。 */
interface InvocationContext {
  runId: string;
  handle: ActiveRunHandle;
  options: RunControlOptions;
  state: AgentCheckpoint;
  detector: LoopDetector;
  guard: BudgetGuard;
  policy: BudgetPolicy;
  /** 进入本次调用前检查点中已累计的活跃耗时。 */
  baseElapsedMs: number;
  /** 本次调用的起始时间（Date.now()）。 */
  invocationStartedAt: number;
  /** 本次调用已经发出过软上限提醒的维度，避免重复刷屏。 */
  emittedWarnings: Set<string>;
}

/** 工具批次调度后的结果：terminal 存在表示必须立刻结束，否则回到 LLM 主循环。 */
interface ToolBatchOutcome {
  terminal?: RunResult;
}

/** AgentRuntime 构造参数。 */
export interface AgentRuntimeOptions {
  /** LLM 适配器（必填）。 */
  llm: LlmAdapter;
  /** 检查点存储（必填）；可替换为 Redis/Postgres 实现。 */
  checkpointStore: CheckpointStore;
  /** 工具注册表；未提供且未提供 toolExecutor 时使用空注册表。 */
  tools?: ToolRegistry;
  /** 工具执行器；与 tools 同时提供时必须使用同一个注册表。 */
  toolExecutor?: ToolExecutor;
  /** 上下文压缩器；默认 new ContextCompactor()。 */
  compactor?: ContextCompactor;
  /** 默认预算（与 DEFAULT_BUDGET_POLICY 合并）。 */
  budget?: Partial<BudgetPolicy>;
  /** 循环检测阈值。 */
  loopDetector?: LoopDetectorOptions;
  /** 未提供 toolExecutor 时，透传的默认最大工具并发数（默认 4）。 */
  maxToolConcurrency?: number;
  /** 未提供 toolExecutor 时，透传的单次工具尝试默认超时（毫秒，默认 30000）。 */
  toolTimeoutMs?: number;
  /** 可选系统提示词；每次新 run 作为第一条 system 消息加入。 */
  systemPrompt?: string;
  /** 每个 run 在内存中保留的事件历史条数（用于 events({replay:true})），默认 200。 */
  eventHistoryLimit?: number;
}

/** 指定 runId 不存在时抛出。 */
export class CheckpointNotFoundError extends Error {
  public readonly runId: string;

  constructor(runId: string) {
    super(`未找到 runId=${runId} 的检查点`);
    this.name = 'CheckpointNotFoundError';
    this.runId = runId;
  }
}

/** 同一运行时实例中，同一 runId 已存在活动调用时抛出。 */
export class RunAlreadyActiveError extends Error {
  public readonly runId: string;

  constructor(runId: string) {
    super(`runId=${runId} 正在执行中，不能并发启动同一 run`);
    this.name = 'RunAlreadyActiveError';
    this.runId = runId;
  }
}

/** 当前检查点状态不允许执行请求的操作（例如对 waiting_approval 调用 resume()）。 */
export class InvalidRunStateError extends Error {
  public readonly runId: string;
  public readonly status: RunStatus;

  constructor(runId: string, status: RunStatus, message: string) {
    super(`runId=${runId} 当前状态为 ${status}：${message}`);
    this.name = 'InvalidRunStateError';
    this.runId = runId;
    this.status = status;
  }
}

/** 审批决策本身不合法（未知 toolCallId、重复决策、reject/editArgs 缺少必填字段等）。 */
export class ApprovalDecisionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ApprovalDecisionError';
  }
}

/** 新 run 输入不合法（缺少 prompt、空 prompt、消息顺序不合规等）。 */
export class InvalidRunInputError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'InvalidRunInputError';
  }
}

/** 内部取消原因对象。 */
export class RunCancelledError extends Error {
  constructor(message = '运行已被取消') {
    super(message);
    this.name = 'RunCancelledError';
  }
}

/** LLM 调用抛错或返回非法响应时由适配器边界抛出，最终映射为 error 状态。 */
export class LlmCallError extends Error {
  public readonly code: 'LLM_ERROR' | 'LLM_INVALID_RESPONSE';

  constructor(code: 'LLM_ERROR' | 'LLM_INVALID_RESPONSE', message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = 'LlmCallError';
    this.code = code;
  }
}

// ───────────────────────────── 基础工具函数 ─────────────────────────────

/** 判断未知值是否为普通记录对象。 */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** 判断值是否为有限非负数字。 */
function isNonNegativeFinite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

/** 构造携带 runId 与 ISO 时间戳的事件公共字段。 */
function eventBase(runId: string, step?: number): RuntimeEventBase {
  const base: RuntimeEventBase = { runId, timestamp: new Date().toISOString() };
  if (step !== undefined) {
    base.step = step;
  }
  return base;
}

/** 把 Promise 包装为可被 AbortSignal 立即打断的等待；原 Promise 后续结果会被吸收。 */
function raceWithSignal<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) {
    promise.catch(() => undefined);
    const reason: unknown = signal.reason;
    return Promise.reject(reason instanceof Error ? reason : new Error(String(reason ?? '操作已中止')));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => {
      const reason: unknown = signal.reason;
      reject(reason instanceof Error ? reason : new Error(String(reason ?? '操作已中止')));
    };
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener('abort', onAbort);
        resolve(value);
      },
      (error: unknown) => {
        signal.removeEventListener('abort', onAbort);
        reject(error instanceof Error ? error : new Error(String(error)));
      },
    );
  });
}

/** 将中止原因转为可读文本。 */
function abortReasonText(reason: unknown): string {
  if (reason instanceof Error) {
    return reason.message;
  }
  if (typeof reason === 'string' && reason.length > 0) {
    return reason;
  }
  return '运行已中止';
}

/** 计数 pending 中仍需人工决策的调用。 */
function countRemainingApprovals(pending: PendingApproval): number {
  let remaining = 0;
  for (const call of pending.calls) {
    if (call.requiresApproval && call.approval === undefined) {
      remaining += 1;
    }
  }
  return remaining;
}

/** 审批审计是否为“批准/修改参数后批准”。 */
function isApprovedAudit(audit: ApprovalAudit | undefined): boolean {
  return audit !== undefined && (audit.action === 'approve' || audit.action === 'editArgs');
}

/** 判断字符串是否为合法审批动作。 */
function isApprovalAction(value: unknown): value is ApprovalAction {
  return value === 'approve' || value === 'reject' || value === 'editArgs';
}

/** 判断字符串是否为合法 LLM finishReason。 */
function isLlmFinishReason(value: unknown): value is LlmFinishReason {
  return value === 'stop' || value === 'tool_calls' || value === 'length' || value === 'content_filter';
}

/**
 * 找到消息尾部尚未得到 tool 响应的工具调用。
 * 仅当消息末尾是 assistant(tool_calls) 或紧随其后的 tool 消息时才会返回缺失项；
 * 正常完成的历史不会被误判。
 */
function findUnresolvedToolCalls(messages: readonly Message[]): ToolCall[] {
  let index = messages.length - 1;
  while (index >= 0) {
    const message = messages[index];
    if (message === undefined || message.role !== 'tool') {
      break;
    }
    index -= 1;
  }
  const lastAssistant = index >= 0 ? messages[index] : undefined;
  if (
    lastAssistant === undefined ||
    lastAssistant.role !== 'assistant' ||
    lastAssistant.toolCalls === undefined ||
    lastAssistant.toolCalls.length === 0
  ) {
    return [];
  }
  const responded = new Set<string>();
  for (let i = index + 1; i < messages.length; i += 1) {
    const message = messages[i];
    if (message !== undefined && message.role === 'tool') {
      responded.add(message.toolCallId);
    }
  }
  return lastAssistant.toolCalls.filter((call) => !responded.has(call.id));
}

/**
 * 校验新 run 的历史消息顺序：assistant(tool_calls) 必须立刻跟随其全部 tool 响应。
 * 运行时自己生成的检查点不会重复走此校验；此处只防用户传入非法历史。
 */
function validateMessageHistory(messages: readonly Message[]): void {
  let pendingIds: Set<string> | null = null;
  for (let index = 0; index < messages.length; index += 1) {
    const message = messages[index];
    if (message === undefined) {
      continue;
    }
    if (pendingIds !== null) {
      if (message.role !== 'tool') {
        throw new InvalidRunInputError(
          `第 ${index + 1} 条消息应为 role="tool"：上一条 assistant tool_calls 存在未响应的调用`,
        );
      }
      if (!pendingIds.delete(message.toolCallId)) {
        throw new InvalidRunInputError(
          `第 ${index + 1} 条 tool 消息的 toolCallId="${message.toolCallId}" 不对应任何未响应的 tool_call`,
        );
      }
      if (pendingIds.size === 0) {
        pendingIds = null;
      }
      continue;
    }
    if (message.role === 'tool') {
      throw new InvalidRunInputError(`第 ${index + 1} 条 tool 消息是孤立的，前面没有待响应的 tool_calls`);
    }
    if (message.role === 'assistant' && message.toolCalls !== undefined && message.toolCalls.length > 0) {
      const ids = new Set<string>();
      for (const call of message.toolCalls) {
        if (typeof call.id !== 'string' || call.id.length === 0) {
          throw new InvalidRunInputError('assistant tool_call 的 id 必须是非空字符串');
        }
        if (ids.has(call.id)) {
          throw new InvalidRunInputError(`assistant 消息内存在重复 toolCallId="${call.id}"`);
        }
        ids.add(call.id);
      }
      pendingIds = ids;
    }
  }
  if (pendingIds !== null) {
    throw new InvalidRunInputError('历史消息末尾存在未响应的 tool_calls；如需续跑请使用 resume()');
  }
}

/** 校验并规范化 Usage，拒绝负数、NaN、Infinity 等异常计量。 */
function normalizeUsage(raw: unknown): Usage {
  if (!isRecord(raw)) {
    throw new LlmCallError('LLM_INVALID_RESPONSE', 'LLM 响应的 usage 必须是对象');
  }
  const promptTokens = raw.promptTokens;
  const completionTokens = raw.completionTokens;
  if (!isNonNegativeFinite(promptTokens) || !isNonNegativeFinite(completionTokens)) {
    throw new LlmCallError('LLM_INVALID_RESPONSE', 'usage.promptTokens 与 completionTokens 必须是非负有限数字');
  }
  let totalTokens: number;
  if (raw.totalTokens === undefined) {
    totalTokens = promptTokens + completionTokens;
  } else if (isNonNegativeFinite(raw.totalTokens)) {
    totalTokens = raw.totalTokens;
  } else {
    throw new LlmCallError('LLM_INVALID_RESPONSE', 'usage.totalTokens 必须是非负有限数字');
  }
  const usage: Usage = { promptTokens, completionTokens, totalTokens };
  if (raw.cachedTokens !== undefined) {
    if (!isNonNegativeFinite(raw.cachedTokens)) {
      throw new LlmCallError('LLM_INVALID_RESPONSE', 'usage.cachedTokens 必须是非负有限数字');
    }
    usage.cachedTokens = raw.cachedTokens;
  }
  if (raw.costUsd !== undefined) {
    if (!isNonNegativeFinite(raw.costUsd)) {
      throw new LlmCallError('LLM_INVALID_RESPONSE', 'usage.costUsd 必须是非负有限数字');
    }
    usage.costUsd = raw.costUsd;
  }
  return usage;
}

/**
 * 在适配器边界校验 LLMResponse：外部 JSON/网络返回值一律按 unknown 处理，
 * 只有通过结构守卫后才构造干净的 AssistantMessage 进入状态。
 */
function normalizeLlmResponse(raw: unknown): LlmResponse {
  if (!isRecord(raw)) {
    throw new LlmCallError('LLM_INVALID_RESPONSE', 'LLM 响应必须是对象');
  }
  if (!isLlmFinishReason(raw.finishReason)) {
    throw new LlmCallError('LLM_INVALID_RESPONSE', `LLM 响应的 finishReason 非法：${String(raw.finishReason)}`);
  }
  const usage = normalizeUsage(raw.usage);
  if (!isRecord(raw.message)) {
    throw new LlmCallError('LLM_INVALID_RESPONSE', 'LLM 响应的 message 必须是对象');
  }
  const rawMessage = raw.message;
  if (rawMessage.role !== 'assistant') {
    throw new LlmCallError('LLM_INVALID_RESPONSE', 'LLM 响应的 message.role 必须为 "assistant"');
  }
  const content = rawMessage.content;
  if (content !== null && typeof content !== 'string') {
    throw new LlmCallError('LLM_INVALID_RESPONSE', 'assistant.content 必须是字符串或 null');
  }

  let toolCalls: ToolCall[] | undefined;
  const rawToolCalls = rawMessage.toolCalls;
  if (rawToolCalls !== undefined) {
    if (!Array.isArray(rawToolCalls)) {
      throw new LlmCallError('LLM_INVALID_RESPONSE', 'assistant.toolCalls 必须是数组');
    }
    // Array.isArray 会将元素推断为 any[]；显式收窄为 unknown[]，后续逐项使用类型守卫。
    const rawCallList: readonly unknown[] = rawToolCalls;
    if (rawCallList.length > 0) {
      const ids = new Set<string>();
      toolCalls = rawCallList.map((rawCall: unknown, index: number): ToolCall => {
        if (!isRecord(rawCall)) {
          throw new LlmCallError('LLM_INVALID_RESPONSE', `toolCalls[${index}] 必须是对象`);
        }
        if (typeof rawCall.id !== 'string' || rawCall.id.trim().length === 0) {
          throw new LlmCallError('LLM_INVALID_RESPONSE', `toolCalls[${index}].id 必须是非空字符串`);
        }
        if (typeof rawCall.name !== 'string' || rawCall.name.trim().length === 0) {
          throw new LlmCallError('LLM_INVALID_RESPONSE', `toolCalls[${index}].name 必须是非空字符串`);
        }
        if (!isRecord(rawCall.args)) {
          throw new LlmCallError('LLM_INVALID_RESPONSE', `toolCalls[${index}].args 必须是对象`);
        }
        if (ids.has(rawCall.id)) {
          throw new LlmCallError('LLM_INVALID_RESPONSE', `toolCalls 中存在重复 id="${rawCall.id}"`);
        }
        ids.add(rawCall.id);
        let clonedArgs: Record<string, unknown>;
        try {
          clonedArgs = structuredClone(rawCall.args);
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          throw new LlmCallError('LLM_INVALID_RESPONSE', `toolCalls[${index}].args 无法深拷贝：${message}`);
        }
        return { id: rawCall.id, name: rawCall.name, args: clonedArgs };
      });
    }
  }
  if (raw.finishReason === 'tool_calls' && (toolCalls === undefined || toolCalls.length === 0)) {
    throw new LlmCallError('LLM_INVALID_RESPONSE', 'finishReason="tool_calls" 但响应未包含任何 toolCalls');
  }

  const message: AssistantMessage = {
    role: 'assistant',
    content,
    ...(toolCalls === undefined ? {} : { toolCalls }),
  };
  return { message, usage, finishReason: raw.finishReason };
}

// ───────────────────────────── 异步事件通道 ─────────────────────────────

/**
 * 单个订阅者的异步事件队列。
 * - 支持先注册监听再开始迭代，避免错过早期事件；
 * - 队列有界（maxQueueSize）：慢消费时丢弃最旧事件并计数，防止内存无限堆积，
 *   消费方可用最近确认的 seq 作为 afterSeq 重连，从有界历史中补齐；
 * - 支持 afterSeq 游标过滤（只交付 seq > afterSeq 的事件）；
 * - 关闭时取消底层监听、外部 AbortSignal 监听与所有等待者。
 */
class RuntimeEventChannel implements AsyncIterable<RuntimeEvent>, AsyncIterator<RuntimeEvent> {
  private queue: RuntimeEvent[] = [];
  private waiters: Array<(result: IteratorResult<RuntimeEvent>) => void> = [];
  private closed = false;
  private unsubscribe: (() => void) | null = null;
  private readonly closeCallbacks: Array<() => void> = [];
  private readonly maxQueueSize: number;
  private readonly afterSeq: number | undefined;
  private droppedCount = 0;

  constructor(options: { maxQueueSize: number; afterSeq?: number }) {
    this.maxQueueSize = options.maxQueueSize;
    this.afterSeq = options.afterSeq;
  }

  public [Symbol.asyncIterator](): AsyncIterator<RuntimeEvent> {
    return this;
  }

  /** 已因慢消费被丢弃的最旧事件数量（仅供诊断，不进入事件流）。 */
  public get dropped(): number {
    return this.droppedCount;
  }

  /** 通道是否已关闭。 */
  public get isClosed(): boolean {
    return this.closed;
  }

  /** 注册底层取消订阅函数；若通道已关闭则立即取消。 */
  public setUnsubscribe(unsubscribe: () => void): void {
    if (this.closed) {
      unsubscribe();
      return;
    }
    this.unsubscribe = unsubscribe;
  }

  /** 注册关闭回调（如移除 AbortSignal 监听）；已关闭时立即执行。 */
  public onClose(callback: () => void): void {
    if (this.closed) {
      callback();
      return;
    }
    this.closeCallbacks.push(callback);
  }

  /** 推入事件：游标过滤 -> 有等待者直接交付，否则进入有界队列缓冲。 */
  public push(event: RuntimeEvent): void {
    if (this.closed) {
      return;
    }
    if (
      this.afterSeq !== undefined &&
      typeof event.seq === 'number' &&
      event.seq <= this.afterSeq
    ) {
      return;
    }
    const waiter = this.waiters.shift();
    if (waiter !== undefined) {
      waiter({ value: event, done: false });
    } else {
      if (this.queue.length >= this.maxQueueSize) {
        // 慢消费背压策略：丢弃最旧事件，保证内存不会无限增长；调用方可通过 afterSeq 重连补齐。
        this.queue.shift();
        this.droppedCount += 1;
      }
      this.queue.push(event);
    }
  }

  /** 关闭通道：取消底层订阅、执行清理回调、唤醒所有等待者并让后续 next() 返回 done。 */
  public close(): void {
    if (this.closed) {
      return;
    }
    this.closed = true;
    const unsubscribe = this.unsubscribe;
    this.unsubscribe = null;
    if (unsubscribe !== null) {
      unsubscribe();
    }
    for (const callback of this.closeCallbacks.splice(0)) {
      callback();
    }
    const waiters = this.waiters.splice(0);
    for (const waiter of waiters) {
      waiter({ value: undefined, done: true });
    }
  }

  public next(): Promise<IteratorResult<RuntimeEvent>> {
    const value = this.queue.shift();
    if (value !== undefined) {
      return Promise.resolve({ value, done: false });
    }
    if (this.closed) {
      return Promise.resolve({ value: undefined, done: true });
    }
    return new Promise<IteratorResult<RuntimeEvent>>((resolve) => {
      this.waiters.push(resolve);
    });
  }

  public return(): Promise<IteratorResult<RuntimeEvent>> {
    this.close();
    return Promise.resolve({ value: undefined, done: true });
  }
}

/** 校验 events() 选项；非法参数在订阅前同步抛出 RangeError。 */
function assertValidEventsOptions(options: RuntimeEventsOptions): { maxQueueSize: number } {
  const maxQueueSize = options.maxQueueSize ?? 1024;
  if (!Number.isInteger(maxQueueSize) || maxQueueSize < 1) {
    throw new RangeError('events() 的 maxQueueSize 必须是不小于 1 的整数');
  }
  if (
    options.afterSeq !== undefined &&
    (!Number.isInteger(options.afterSeq) || options.afterSeq < 0)
  ) {
    throw new RangeError('events() 的 afterSeq 必须是非负整数');
  }
  return { maxQueueSize };
}

/**
 * 估算 LLM 调用被中止/异常中断时的保守 usage 兜底：
 * - 输入侧：按请求消息与工具描述估算 promptTokens（已经发送给模型的上下文必然消耗）；
 * - 输出侧：流式/异常中断时无法获得完整响应，completionTokens 按 0 计，不虚增无法证实的消耗；
 * - 标记 fallback=true 与 fallbackReason，便于计量审计与后续对账。
 */
function estimateFallbackUsage(
  request: LlmRequest,
  reason: 'aborted' | 'budget_wall' | 'llm_error',
): Usage {
  let promptTokens = 0;
  for (const message of request.messages) {
    promptTokens += estimateMessageTokens(message);
  }
  try {
    promptTokens += estimateTokens(JSON.stringify(request.tools));
  } catch {
    // 工具描述序列化失败时忽略该部分，不影响基本消息估算。
  }
  return {
    promptTokens,
    completionTokens: 0,
    totalTokens: promptTokens,
    costUsd: 0,
    fallback: true,
    fallbackReason: reason,
  };
}

// ───────────────────────────── AgentRuntime ─────────────────────────────

/**
 * Agent 运行时。
 * 同一个实例可以并发运行多个不同 runId；同一 runId 在实例内互斥。
 */
export class AgentRuntime {
  private readonly llm: LlmAdapter;
  private readonly checkpointStore: CheckpointStore;
  private readonly registry: ToolRegistry;
  private readonly executor: ToolExecutor;
  private readonly compactor: ContextCompactor;
  private readonly defaultBudget: BudgetPolicy;
  private readonly loopOptions: LoopDetectorOptions;
  private readonly systemPrompt: string | undefined;
  private readonly eventHistoryLimit: number;

  /** 全局事件监听器（包括事件通道内部注册的监听器）。 */
  private readonly listeners = new Set<RuntimeEventListener>();
  /** 活动运行表：runId -> 句柄。 */
  private readonly activeRuns = new Map<string, ActiveRunHandle>();
  /**
   * 每个 run 的游标与最近事件历史，用于 seq 分配与 events(runId, {replay/afterSeq})。
   * 历史条数受 eventHistoryLimit 限制，run 数量上限 300，防止长期进程内存无限增长。
   */
  private readonly eventStreams = new Map<string, RunEventStreamState>();

  constructor(options: AgentRuntimeOptions) {
    if (options === null || typeof options !== 'object') {
      throw new TypeError('AgentRuntimeOptions 必须是对象');
    }
    if (options.llm === undefined || typeof options.llm.complete !== 'function') {
      throw new TypeError('AgentRuntimeOptions.llm 必须实现 complete(request)');
    }
    if (options.checkpointStore === undefined) {
      throw new TypeError('AgentRuntimeOptions.checkpointStore 不能为空');
    }
    this.llm = options.llm;
    this.checkpointStore = options.checkpointStore;
    if (options.toolExecutor !== undefined) {
      if (options.tools !== undefined && options.tools !== options.toolExecutor.getRegistry()) {
        throw new TypeError('同时提供 tools 与 toolExecutor 时，二者必须使用同一个 ToolRegistry');
      }
      this.executor = options.toolExecutor;
      this.registry = options.toolExecutor.getRegistry();
    } else {
      this.registry = options.tools ?? new ToolRegistry();
      this.executor = new ToolExecutor({
        registry: this.registry,
        maxConcurrency: options.maxToolConcurrency ?? 4,
        defaultTimeoutMs: options.toolTimeoutMs ?? 30_000,
      });
    }
    this.compactor = options.compactor ?? new ContextCompactor();
    this.defaultBudget = resolveBudgetPolicy(options.budget ?? {});
    this.loopOptions = { ...(options.loopDetector ?? {}) };
    this.systemPrompt = options.systemPrompt;
    const historyLimit = options.eventHistoryLimit ?? 200;
    if (!Number.isInteger(historyLimit) || historyLimit < 1) {
      throw new RangeError('eventHistoryLimit 必须是不小于 1 的整数');
    }
    this.eventHistoryLimit = historyLimit;
  }

  // ───────────────────────────── 公共可观测性 API ─────────────────────────────

  /**
   * 注册全局事件回调，返回取消订阅函数。
   * 回调可以是同步或异步；其抛错/拒绝会被隔离，不会中断 Agent 主循环。
   */
  public onEvent(listener: RuntimeEventListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  /**
   * 创建某个 runId 的异步事件流（AsyncIterable<RuntimeEvent>）。
   * - 默认只接收订阅之后的事件；{ replay: true } 会先回放历史再继续接收实时事件；
   * - { afterSeq } 表示断线重连游标：只投递 seq > afterSeq 的事件（历史与实时均过滤），
   *   未显式传 replay 时也会自动回放游标之后仍保留在内存历史中的事件；
   * - { maxQueueSize } 限制单订阅者队列长度，慢消费时丢弃最旧事件而不是无限占用内存；
   * - { signal } 可外部取消订阅并关闭事件流；
   * - 通道只在最终终态（completed/max_steps/budget_exceeded/aborted/error）关闭；
   *   waiting_approval 挂起时通道保持打开，便于 SSE 等长连接跨越审批继续接收事件。
   * 监听器在 events() 返回前同步注册，先订阅再调用 run() 不会漏掉 run_started。
   */
  public events(runId: string, options: RuntimeEventsOptions = {}): AsyncIterable<RuntimeEvent> {
    if (runId.trim().length === 0) {
      throw new TypeError('events() 的 runId 不能为空字符串');
    }
    const { maxQueueSize } = assertValidEventsOptions(options);
    const channel = new RuntimeEventChannel({
      maxQueueSize,
      ...(options.afterSeq === undefined ? {} : { afterSeq: options.afterSeq }),
    });
    // 先注册再回放：两步同步执行，事件循环不会在中间插入新事件。
    const unsubscribe = this.onEvent((event) => {
      if (event.runId !== runId) {
        return;
      }
      channel.push(event);
      if (isFinalRuntimeEvent(event)) {
        channel.close();
      }
    });
    channel.setUnsubscribe(unsubscribe);

    // 外部 AbortSignal：触发后立即关闭通道并移除监听，避免悬挂。
    if (options.signal !== undefined) {
      const signal = options.signal;
      const onAbort = (): void => {
        channel.close();
      };
      if (signal.aborted) {
        channel.close();
      } else {
        signal.addEventListener('abort', onAbort, { once: true });
        channel.onClose(() => {
          signal.removeEventListener('abort', onAbort);
        });
      }
    }

    const shouldReplay = options.replay === true || options.afterSeq !== undefined;
    if (shouldReplay && !channel.isClosed) {
      const stream = this.eventStreams.get(runId);
      const history = stream?.history ?? [];
      for (const event of history) {
        channel.push(structuredClone(event));
      }
      // 判定通道是否应关闭必须看完整历史的最后一条，而不是过滤后的结果：
      // 即使客户端游标已等于最终事件 seq，也要立即收到 done 而不是永久等待。
      const last = history[history.length - 1];
      if (last !== undefined && isFinalRuntimeEvent(last)) {
        channel.close();
      }
    }
    return channel;
  }

  // ───────────────────────────── 公共运行 API ─────────────────────────────

  /**
   * 启动一次新的运行。返回的 Promise 在运行完成、挂起、预算终止或中止时 resolve；
   * 仅基础设施错误（例如乐观锁冲突 VersionConflictError）会 reject。
   */
  public run(input: RunInput): Promise<RunResult> {
    if (input === null || typeof input !== 'object') {
      return Promise.reject(new InvalidRunInputError('run() 的 input 必须是对象'));
    }
    if (input.runId !== undefined && input.runId.trim().length === 0) {
      return Promise.reject(new InvalidRunInputError('runId 不能为空字符串'));
    }
    const runId = input.runId ?? randomUUID();
    let handle: ActiveRunHandle;
    try {
      handle = this.reserveRun(runId);
    } catch (error) {
      return Promise.reject(error instanceof Error ? error : new Error(String(error)));
    }
    const control = this.extractControlOptions(input);
    const execution = this.startNewRun(handle, runId, input, control).finally(() => {
      this.releaseHandle(handle);
    });
    handle.done = execution;
    return execution;
  }

  /**
   * 从检查点续跑（非审批场景）：适用于进程崩溃遗留的 running、已中止 aborted、
   * 错误 error、max_steps、budget_exceeded 状态。waiting_approval 必须走 resumeAfterApproval。
   * 对已 completed 的 run 幂等返回当前结果，不重新调用 LLM。
   */
  public resume(runId: string, options: RunControlOptions = {}): Promise<RunResult> {
    if (runId.trim().length === 0) {
      return Promise.reject(new InvalidRunInputError('runId 不能为空字符串'));
    }
    let handle: ActiveRunHandle;
    try {
      handle = this.reserveRun(runId);
    } catch (error) {
      return Promise.reject(error instanceof Error ? error : new Error(String(error)));
    }
    const execution = this.startResume(handle, runId, options).finally(() => {
      this.releaseHandle(handle);
    });
    handle.done = execution;
    return execution;
  }

  /**
   * 提交一条人工审批决策并恢复执行。
   * - 同一批次仍有未决审批时：持久化决策、发出 approval_resolved 与 run_suspended 后返回 waiting_approval；
   * - 全部审批完成时：先把“决策 + running”落盘，再执行整批工具并继续主循环。
   */
  public resumeAfterApproval(
    runId: string,
    decision: ApprovalDecision,
    options: RunControlOptions = {},
  ): Promise<RunResult> {
    if (runId.trim().length === 0) {
      return Promise.reject(new InvalidRunInputError('runId 不能为空字符串'));
    }
    let handle: ActiveRunHandle;
    try {
      // resumeAfterApproval 的并发冲突与乐观锁对齐：同实例已有活动调用时返回 VersionConflictError
      // （而不是 RunAlreadyActiveError），并携带决策中声明的 expectedVersion 或活动调用已知版本。
      const expectedVersion =
        decision !== null && typeof decision === 'object' && typeof decision.expectedVersion === 'number'
          ? decision.expectedVersion
          : undefined;
      handle = this.reserveRun(runId, 'version_conflict', expectedVersion);
    } catch (error) {
      return Promise.reject(error instanceof Error ? error : new Error(String(error)));
    }
    const execution = this.startApproval(handle, runId, decision, options).finally(() => {
      this.releaseHandle(handle);
    });
    handle.done = execution;
    return execution;
  }

  /**
   * 取消运行并返回最终状态：
   * - 本实例存在活动调用：触发内部 AbortController（来源 cancel），等待其完成优雅中止并落盘；
   * - 检查点处于 waiting_approval 或 running（可能由崩溃/其他进程遗留）：直接用乐观锁落盘 aborted；
   * - 已处于 completed/aborted/error/max_steps/budget_exceeded：幂等返回当前结果。
   */
  public async cancel(runId: string, reason = '用户取消运行'): Promise<RunResult> {
    if (runId.trim().length === 0) {
      throw new InvalidRunInputError('runId 不能为空字符串');
    }
    const active = this.activeRuns.get(runId);
    if (active !== undefined) {
      this.abortHandle(active, 'cancel', new RunCancelledError(reason));
      if (active.done === undefined) {
        // run/resume 在返回前一定同步赋值 done；此分支仅防御非公开路径构造的句柄。
        throw new RunAlreadyActiveError(runId);
      }
      return active.done;
    }

    const state = await this.checkpointStore.load(runId);
    if (state === undefined) {
      throw new CheckpointNotFoundError(runId);
    }
    if (state.status === RunStatus.Completed || state.status === RunStatus.Error ||
        state.status === RunStatus.MaxSteps || state.status === RunStatus.BudgetExceeded ||
        state.status === RunStatus.Aborted) {
      // 已到终态：取消是幂等操作，不覆盖已有结果。
      return this.toResult(state);
    }

    // 只有 waiting_approval 或无活动句柄的 running 会走到这里：直接落盘 aborted。
    const now = new Date().toISOString();
    state.status = RunStatus.Aborted;
    state.error = { code: 'RUN_CANCELLED', message: `运行已取消：${reason}` };
    delete state.pendingApproval;
    delete state.finalMessage;
    state.updatedAt = now;
    const saved = await this.checkpointStore.save(state, state.version);
    this.emit(undefined, {
      ...eventBase(runId, saved.steps),
      type: 'checkpoint_saved',
      step: saved.steps,
      version: saved.version,
      status: saved.status,
    } satisfies CheckpointSavedEvent);
    this.emit(undefined, {
      ...eventBase(runId, saved.steps),
      type: 'run_aborted',
      step: saved.steps,
      status: RunStatus.Aborted,
      reason,
    } satisfies RunAbortedEvent);
    return this.toResult(saved);
  }

  // ───────────────────────────── 句柄与上下文管理 ─────────────────────────────

  /** 从 RunInput 中抽取控制选项，避免把 prompt/messages 等业务字段带入上下文。 */
  private extractControlOptions(input: RunInput): RunControlOptions {
    return {
      ...(input.signal === undefined ? {} : { signal: input.signal }),
      ...(input.onEvent === undefined ? {} : { onEvent: input.onEvent }),
      ...(input.budget === undefined ? {} : { budget: input.budget }),
    };
  }

  /**
   * 同步预占 runId；在第一个 await 之前完成，封堵并发启动同一 run 的竞争窗口。
   * @param conflictMode 同实例同 runId 已有活动调用时的拒绝语义：
   *   - 'active_error'（run/resume）：抛出 RunAlreadyActiveError；
   *   - 'version_conflict'（resumeAfterApproval）：抛出 VersionConflictError，
   *     期望版本优先取调用方声明的 expectedVersion，否则取活动调用已知版本；
   *     实际版本取活动调用“已知版本 + 1”（即正在进行的调用将写入的新版本），与 CheckpointStore 乐观锁一致。
   */
  private reserveRun(
    runId: string,
    conflictMode: 'active_error' | 'version_conflict' = 'active_error',
    expectedVersion?: number,
  ): ActiveRunHandle {
    const existing = this.activeRuns.get(runId);
    if (existing !== undefined) {
      if (conflictMode === 'version_conflict') {
        const expected = expectedVersion ?? existing.currentVersion;
        const actual =
          expected === existing.currentVersion ? existing.currentVersion + 1 : existing.currentVersion;
        throw new VersionConflictError(runId, expected, actual);
      }
      throw new RunAlreadyActiveError(runId);
    }
    const handle: ActiveRunHandle = {
      runId,
      controller: new AbortController(),
      abortSource: null,
      currentVersion: 0,
    };
    this.activeRuns.set(runId, handle);
    return handle;
  }

  /** 触发中止；已中止时保留最先发生的原因（例如预算墙钟优先于稍后的 cancel）。 */
  private abortHandle(handle: ActiveRunHandle, source: AbortSource, reason: unknown): void {
    if (handle.controller.signal.aborted) {
      return;
    }
    handle.abortSource = source;
    handle.controller.abort(reason instanceof Error ? reason : new Error(String(reason ?? '运行已中止')));
  }

  /** 释放活动句柄：清理定时器与外部信号监听，并仅移除自己写入的活动表项。 */
  private releaseHandle(handle: ActiveRunHandle): void {
    const cleanup = handle.cleanup;
    handle.cleanup = undefined;
    if (cleanup !== undefined) {
      cleanup();
    }
    if (this.activeRuns.get(handle.runId) === handle) {
      this.activeRuns.delete(handle.runId);
    }
  }

  /**
   * 激活句柄：把外部 AbortSignal 链接到内部 controller，并按剩余墙钟预算设置定时器。
   * 所有资源（事件监听、定时器）都登记到 handle.cleanup，由 releaseHandle 在 finally 中释放。
   */
  private activateHandle(ctx: InvocationContext): void {
    const handle = ctx.handle;
    const external = ctx.options.signal;
    let removeExternal: (() => void) | undefined;
    if (external !== undefined) {
      const onExternalAbort = (): void => {
        this.abortHandle(handle, 'external', external.reason ?? new RunCancelledError('外部 AbortSignal 已触发'));
      };
      if (external.aborted) {
        onExternalAbort();
      } else {
        external.addEventListener('abort', onExternalAbort, { once: true });
        removeExternal = (): void => {
          external.removeEventListener('abort', onExternalAbort);
        };
      }
    }

    let timer: ReturnType<typeof setTimeout> | undefined;
    if (ctx.policy.maxWallTimeMs !== undefined) {
      const remaining = ctx.policy.maxWallTimeMs - ctx.baseElapsedMs;
      if (remaining <= 0) {
        this.abortHandle(handle, 'budget_wall', new Error('墙钟时间预算已耗尽'));
      } else {
        timer = setTimeout(() => {
          this.abortHandle(handle, 'budget_wall', new Error('墙钟时间预算已耗尽'));
        }, remaining);
      }
    }

    const previousCleanup = handle.cleanup;
    handle.cleanup = (): void => {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
      if (removeExternal !== undefined) {
        removeExternal();
        removeExternal = undefined;
      }
      if (previousCleanup !== undefined) {
        previousCleanup();
      }
    };
  }

  /** 合并默认预算与本次调用覆盖项，构造检查器与不可变策略副本。 */
  private resolvePolicy(override?: Partial<BudgetPolicy>): BudgetPolicy {
    if (override === undefined) {
      return { ...this.defaultBudget };
    }
    return resolveBudgetPolicy({ ...this.defaultBudget, ...override });
  }

  /** 创建一次调用上下文；循环检测器从检查点快照恢复，保证续跑后仍能识别重复模式。 */
  private createContext(
    handle: ActiveRunHandle,
    state: AgentCheckpoint,
    options: RunControlOptions,
    policy: BudgetPolicy,
  ): InvocationContext {
    return {
      runId: state.runId,
      handle,
      options: { ...options },
      state,
      detector: new LoopDetector(this.loopOptions, state.loopState),
      guard: new BudgetGuard(policy),
      policy,
      baseElapsedMs: state.elapsedMs,
      invocationStartedAt: Date.now(),
      emittedWarnings: new Set<string>(),
    };
  }

  /** 计算当前累计活跃耗时（不包含等待审批的停顿时间）。 */
  private elapsedNow(ctx: InvocationContext): number {
    return ctx.baseElapsedMs + Math.max(0, Date.now() - ctx.invocationStartedAt);
  }

  /** 把检查点转换为对外结果深拷贝，避免调用方修改内部状态。 */
  private toResult(state: AgentCheckpoint): RunResult {
    const result: RunResult = {
      runId: state.runId,
      status: state.status,
      messages: structuredClone(state.messages),
      usage: { ...state.usage },
      steps: state.steps,
      toolCalls: state.toolCalls,
      checkpointVersion: state.version,
      elapsedMs: state.elapsedMs,
    };
    if (state.pendingApproval !== undefined) {
      result.pendingApproval = structuredClone(state.pendingApproval);
    }
    if (state.error !== undefined) {
      result.error = structuredClone(state.error);
    }
    if (state.finalMessage !== undefined) {
      result.finalMessage = state.finalMessage;
    }
    return result;
  }

  // ───────────────────────────── 三种调用入口 ─────────────────────────────

  /** 新 run 的准备工作与执行包装。输入校验/预算配置错误会在创建检查点前抛出。 */
  private async startNewRun(
    handle: ActiveRunHandle,
    runId: string,
    input: RunInput,
    control: RunControlOptions,
  ): Promise<RunResult> {
    const providedMessages = input.messages === undefined ? [] : structuredClone(input.messages);
    if (input.prompt !== undefined && input.prompt.trim().length === 0) {
      throw new InvalidRunInputError('prompt 不能为空字符串');
    }
    if (input.prompt === undefined && providedMessages.length === 0) {
      throw new InvalidRunInputError('run() 至少需要提供 prompt 或非空 messages');
    }
    const messages: Message[] = [];
    if (this.systemPrompt !== undefined && this.systemPrompt.trim().length > 0) {
      messages.push({ role: 'system', content: this.systemPrompt });
    }
    messages.push(...providedMessages);
    if (input.prompt !== undefined) {
      messages.push({ role: 'user', content: input.prompt });
    }
    // 新 run 必须从用户消息开始主循环：最后一条必须是 user，且历史 tool_call 全部配对。
    const lastMessage = messages[messages.length - 1];
    if (lastMessage === undefined || lastMessage.role !== 'user') {
      throw new InvalidRunInputError('新 run 的消息末尾必须是 user 消息；从检查点继续请使用 resume()');
    }
    validateMessageHistory(messages);

    const policy = this.resolvePolicy(control.budget);
    const now = new Date().toISOString();
    const state: AgentCheckpoint = {
      runId,
      version: 0,
      status: RunStatus.Running,
      messages,
      steps: 0,
      toolCalls: 0,
      usage: zeroUsage(),
      elapsedMs: 0,
      startedAt: now,
      updatedAt: now,
      metadata: input.metadata === undefined ? {} : structuredClone(input.metadata),
    };
    const ctx = this.createContext(handle, state, control, policy);
    this.activateHandle(ctx);
    return this.executeGuarded(ctx, async () => {
      // 初始落盘同时充当 runId 的分布式占锁：已存在则 expectedVersion=0 冲突。
      await this.persist(ctx, { silent: true });
      this.emit(ctx, {
        ...eventBase(runId, state.steps),
        type: 'run_started',
        resumed: false,
      } satisfies RuntimeEvent);
      return this.drive(ctx);
    });
  }

  /** 检查点续跑准备：加载 -> 状态校验 -> 标记 running 并落盘 -> 进入主循环。 */
  private async startResume(
    handle: ActiveRunHandle,
    runId: string,
    options: RunControlOptions,
  ): Promise<RunResult> {
    const state = await this.checkpointStore.load(runId);
    if (state === undefined) {
      throw new CheckpointNotFoundError(runId);
    }
    if (state.status === RunStatus.WaitingApproval) {
      throw new InvalidRunStateError(
        runId,
        state.status,
        '等待人工审批的运行必须使用 resumeAfterApproval() 提交决策',
      );
    }
    handle.currentVersion = state.version;
    if (state.status === RunStatus.Completed) {
      // 幂等语义：已完成的 run 不重复调用 LLM，直接返回当前检查点结果。
      return this.toResult(state);
    }
    const policy = this.resolvePolicy(options.budget);
    const ctx = this.createContext(handle, state, options, policy);
    this.activateHandle(ctx);
    return this.executeGuarded(ctx, async () => {
      state.status = RunStatus.Running;
      delete state.error;
      delete state.finalMessage;
      await this.persist(ctx, { silent: true });
      this.emit(ctx, {
        ...eventBase(runId, state.steps),
        type: 'run_resumed',
        mode: 'checkpoint',
      } satisfies RuntimeEvent);
      return this.drive(ctx);
    });
  }

  /**
   * 审批决策处理：校验 -> 记录审计/更新参数 -> 落盘 -> 未决则继续挂起，全部完成则恢复执行。
   * 关键约束：
   * - 传入 expectedVersion 时先做乐观锁比对，冲突抛 VersionConflictError 且不修改状态；
   * - editArgs 强制重跑 zod schema 校验与 requiresApproval 风险评估二次门禁；
   *   若编辑后风险等级高于挂起快照冻结的等级，本次编辑不放行，调用进入“需重新审批”状态；
   * - editArgs 审计记录 actor/editedAt/reason/修改前后摘要、原始 toolCallId、原幂等键与新幂等键；
   * - 任何校验失败都在修改检查点之前抛出，保证失败决策不影响版本与状态。
   */
  private async startApproval(
    handle: ActiveRunHandle,
    runId: string,
    decision: ApprovalDecision,
    options: RunControlOptions,
  ): Promise<RunResult> {
    const state = await this.checkpointStore.load(runId);
    if (state === undefined) {
      throw new CheckpointNotFoundError(runId);
    }
    handle.currentVersion = state.version;
    if (decision === null || typeof decision !== 'object') {
      throw new ApprovalDecisionError('审批决策必须是对象');
    }
    // 可选乐观锁：调用方声明 expectedVersion 时先比对版本，再检查状态，明确给出冲突语义。
    if (decision.expectedVersion !== undefined) {
      if (!Number.isInteger(decision.expectedVersion) || decision.expectedVersion < 0) {
        throw new ApprovalDecisionError('expectedVersion 必须是非负整数');
      }
      if (state.version !== decision.expectedVersion) {
        throw new VersionConflictError(runId, decision.expectedVersion, state.version);
      }
    }
    if (state.status !== RunStatus.WaitingApproval) {
      throw new InvalidRunStateError(
        runId,
        state.status,
        '只有 waiting_approval 状态可以提交人工审批决策',
      );
    }
    const pending = state.pendingApproval;
    if (pending === undefined) {
      throw new InvalidRunStateError(runId, state.status, '检查点缺少 pendingApproval 上下文');
    }
    const target = pending.calls.find((call) => call.toolCallId === decision.toolCallId);
    if (target === undefined) {
      throw new ApprovalDecisionError(`待审批批次中不存在 toolCallId="${String(decision.toolCallId)}"`);
    }
    if (!target.requiresApproval) {
      throw new ApprovalDecisionError(`工具 "${target.toolName}" 无需人工审批，不能对它提交审批决策`);
    }
    if (target.approval !== undefined) {
      throw new ApprovalDecisionError(
        `工具调用 "${target.toolCallId}" 已处理（${target.approval.action}），不能重复决策`,
      );
    }
    if (!isApprovalAction(decision.action)) {
      throw new ApprovalDecisionError(`未知审批动作：${String(decision.action)}`);
    }
    const reason = typeof decision.reason === 'string' ? decision.reason.trim() : '';
    const decidedBy =
      typeof decision.decidedBy === 'string' && decision.decidedBy.trim().length > 0
        ? decision.decidedBy.trim()
        : 'user';
    const actor =
      typeof decision.actor === 'string' && decision.actor.trim().length > 0
        ? decision.actor.trim()
        : decidedBy;

    if (decision.action === 'reject') {
      if (reason.length === 0) {
        throw new ApprovalDecisionError('reject 决策必须提供非空 reason，用于补齐 tool 错误响应与审计');
      }
      if (decision.editedArgs !== undefined) {
        throw new ApprovalDecisionError('reject 决策不能同时提供 editedArgs');
      }
    }
    if (decision.action === 'editArgs') {
      if (reason.length === 0) {
        throw new ApprovalDecisionError('editArgs 决策必须提供非空 reason，说明修改参数的依据');
      }
      if (!isRecord(decision.editedArgs)) {
        throw new ApprovalDecisionError('editArgs 决策必须提供对象类型的 editedArgs');
      }
    }
    if (decision.action === 'approve' && decision.editedArgs !== undefined) {
      throw new ApprovalDecisionError('approve 决策不接受 editedArgs；如需修改参数请使用 editArgs');
    }

    // 预算策略先解析：配置非法时在修改任何持久状态前失败。
    const policy = this.resolvePolicy(options.budget);

    const step = pending.step;
    const now = new Date().toISOString();
    const originalArgs = structuredClone(target.args);
    // 旧检查点可能缺少冻结字段：恢复时就地补齐；新检查点在挂起快照时已写入，跨多次 editArgs 保持不变。
    const snapshotArgsHash = target.originalArgsHash ?? canonicalHash(originalArgs);
    const snapshotIdempotencyKey =
      target.originalIdempotencyKey ??
      deriveIdempotencyKey(runId, step, target.toolCallId, originalArgs);
    const snapshotAssessment = this.assessPendingCall(target, originalArgs);
    const snapshotRiskLevel = target.riskLevel ?? snapshotAssessment.riskLevel;
    const snapshotRiskReason = target.riskReason ?? snapshotAssessment.reason ?? '按工具副作用等级推导';
    target.originalArgsHash = snapshotArgsHash;
    target.originalIdempotencyKey = snapshotIdempotencyKey;
    target.riskLevel = snapshotRiskLevel;
    target.riskReason = snapshotRiskReason;

    const priorTrail: ApprovalAudit[] =
      target.auditTrail === undefined ? [] : structuredClone(target.auditTrail);
    const trailField = (): { trail?: ApprovalAudit[] } =>
      priorTrail.length === 0 ? {} : { trail: structuredClone(priorTrail) };

    let audit: ApprovalAudit;
    let requiresReapproval = false;

    if (decision.action === 'editArgs') {
      const rawEdited = decision.editedArgs;
      if (!isRecord(rawEdited)) {
        // 前面已校验，这里仅用于类型收窄。
        throw new ApprovalDecisionError('editArgs 决策必须提供对象类型的 editedArgs');
      }
      let edited: Record<string, unknown>;
      try {
        edited = structuredClone(rawEdited);
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        throw new ApprovalDecisionError(`editedArgs 无法深拷贝：${message}`);
      }

      const definition = this.registry.get(target.toolName);
      if (definition === undefined) {
        throw new ApprovalDecisionError(
          `工具 "${target.toolName}" 已不在注册表中，无法对 editArgs 重新执行 schema 校验`,
        );
      }
      // 强制重跑 zod 校验：即使审批人修改了参数，也必须满足与模型调用相同的参数契约。
      const parsed = definition.schema.safeParse(edited);
      if (!parsed.success) {
        const detail = parsed.error.issues
          .map((issue) => {
            const path = issue.path.length === 0 ? '(root)' : issue.path.map((segment) => String(segment)).join('.');
            return `${path}: ${issue.message}`;
          })
          .join('; ');
        throw new ApprovalDecisionError(
          `editArgs 未通过工具 "${target.toolName}" 的参数校验：${detail.length > 0 ? detail : '参数不符合 schema'}`,
        );
      }

      // requiresApproval 二次门禁：以编辑后的参数重新评估风险等级；高于挂起快照冻结等级即视为风险升级。
      const assessment = this.assessPendingCall(target, edited);
      const escalated = riskRank(assessment.riskLevel) > riskRank(snapshotRiskLevel);
      const newIdempotencyKey = deriveIdempotencyKey(runId, step, target.toolCallId, edited);
      const editAudit: ApprovalAudit = {
        action: 'editArgs',
        decidedAt: now,
        editedAt: now,
        decidedBy,
        actor,
        reason,
        originalArgs,
        editedArgs: structuredClone(edited),
        beforeDigest: canonicalHash(originalArgs),
        afterDigest: canonicalHash(edited),
        originalArgsHash: snapshotArgsHash,
        originalToolCallId: target.toolCallId,
        originalIdempotencyKey: snapshotIdempotencyKey,
        newIdempotencyKey,
        riskLevel: assessment.riskLevel,
        riskReason: assessment.reason ?? snapshotRiskReason,
        revalidated: true,
        secondaryGate: escalated ? 'requires_reapproval' : 'passed',
        ...trailField(),
      };

      if (escalated) {
        // 风险升级：本次 editArgs 不放行（不写 target.approval，仍计入未决审批），
        // 编辑后的参数成为新的待审批对象；调用方必须对同一 toolCallId 再次明确决策。
        // 挂起快照冻结的 riskLevel / originalArgsHash / originalIdempotencyKey 保持不变，防止通过多次编辑洗白风险。
        target.args = structuredClone(edited);
        target.requiresApproval = true;
        target.auditTrail = [...priorTrail, editAudit].map((entry) => structuredClone(entry));
        requiresReapproval = true;
      } else {
        target.args = structuredClone(edited);
        target.approval = editAudit;
      }
      audit = editAudit;
    } else {
      // approve/reject 面向“当前生效参数”（可能经历过一次风险升级的 editArgs 后再次审批）：
      // 风险等级与幂等键按当前参数重新计算，但 originalArgsHash/originalIdempotencyKey 仍保留首次挂起基准。
      const currentAssessment = this.assessPendingCall(target, target.args);
      const currentIdempotencyKey = deriveIdempotencyKey(
        runId,
        step,
        target.toolCallId,
        target.args,
      );
      const decisionAudit: ApprovalAudit = {
        action: decision.action,
        decidedAt: now,
        decidedBy,
        actor,
        ...(reason.length === 0 ? {} : { reason }),
        originalToolCallId: target.toolCallId,
        originalArgsHash: snapshotArgsHash,
        originalIdempotencyKey: snapshotIdempotencyKey,
        // approve 的新幂等键按当前生效参数派生（未修改参数时与原始幂等键一致）；reject 不执行，无需新键。
        ...(decision.action === 'approve' ? { newIdempotencyKey: currentIdempotencyKey } : {}),
        riskLevel: currentAssessment.riskLevel,
        riskReason: currentAssessment.reason ?? snapshotRiskReason,
        revalidated: false,
        ...trailField(),
      };
      target.approval = decisionAudit;
      audit = decisionAudit;
    }

    const remaining = countRemainingApprovals(pending);
    const ctx = this.createContext(handle, state, options, policy);
    this.activateHandle(ctx);

    return this.executeGuarded(ctx, async () => {
      if (remaining > 0) {
        // 尚有未决审批（含 editArgs 风险升级导致的“需重新审批”）：只落盘并继续挂起，不执行任何工具。
        state.pendingApproval = pending;
        state.status = RunStatus.WaitingApproval;
        await this.persist(ctx);
        this.emitApprovalResolved(ctx, pending.step, target, audit, remaining);
        // 若在本实例落盘期间收到 cancel()/外部中止，决策已持久化但运行应以 aborted 收尾。
        if (this.isAborted(ctx)) {
          return this.finalizeAbortOrBudget(ctx);
        }
        this.emit(ctx, {
          ...eventBase(runId, pending.step),
          type: 'run_suspended',
          step: pending.step,
          status: RunStatus.WaitingApproval,
          pendingApproval: structuredClone(pending),
        } satisfies RunSuspendedEvent);
        return this.toResult(state);
      }

      // 全部审批完成：先持久化决策与 running 状态（崩溃后 resume 可沿用决策），再执行工具。
      state.pendingApproval = pending;
      state.status = RunStatus.Running;
      delete state.error;
      delete state.finalMessage;
      await this.persist(ctx);
      this.emitApprovalResolved(ctx, pending.step, target, audit, 0);
      this.emit(ctx, {
        ...eventBase(runId, pending.step),
        type: 'run_resumed',
        mode: 'approval',
      } satisfies RuntimeEvent);
      return this.drive(ctx);
    });
  }

  /**
   * 所有调用入口的统一异常边界：
   * - VersionConflictError：不覆盖存储，发 run_error(VERSION_CONFLICT) 后向调用方抛出；
   * - 其他异常：转换为 RunStatus.Error，带错误描述落盘并发 run_error，返回结果而非抛出。
   */
  private async executeGuarded(
    ctx: InvocationContext,
    task: () => Promise<RunResult>,
  ): Promise<RunResult> {
    try {
      return await task();
    } catch (error) {
      if (error instanceof VersionConflictError) {
        this.emit(ctx, {
          ...eventBase(ctx.runId, ctx.state.steps),
          type: 'run_error',
          step: ctx.state.steps,
          status: RunStatus.Error,
          error: {
            code: 'VERSION_CONFLICT',
            message: error.message,
            suggestion: '请重新加载最新检查点后再继续；本次执行未覆盖其他写入者的状态。',
          },
        } satisfies RunErrorEvent);
        throw error;
      }
      const runError: RunError =
        error instanceof LlmCallError
          ? {
              code: error.code,
              message: error.message,
              suggestion:
                error.code === 'LLM_INVALID_RESPONSE'
                  ? '请修复 LlmAdapter 的响应格式后调用 resume(runId) 继续。'
                  : '请检查 LLM 服务可用性后调用 resume(runId) 从检查点继续。',
            }
          : {
              code: 'RUNTIME_ERROR',
              message: error instanceof Error ? error.message : String(error),
              suggestion: '检查运行时日志与检查点后，可调用 resume(runId) 继续执行。',
            };
      // 若落盘本身再次冲突，让 VersionConflictError 继续向上抛出，绝不覆盖新版本。
      return this.finalizeError(ctx, runError);
    }
  }

  // ───────────────────────────── 主循环 ─────────────────────────────

  /**
   * 主循环。进入时可能处于：
   * - 新 run：消息末尾为 user；
   * - 恢复现场：消息末尾仍是 assistant(tool_calls) 或部分 tool 响应（崩溃/中止在工具批次中途）。
   */
  private async drive(ctx: InvocationContext): Promise<RunResult> {
    const state = ctx.state;

    // 阶段 0：恢复现场时先处理尾部未响应的工具调用，保证消息顺序合规且不重复副作用。
    const unresolved = findUnresolvedToolCalls(state.messages);
    if (unresolved.length > 0) {
      const pending = this.reconcilePendingApproval(ctx, unresolved);
      state.pendingApproval = pending;
      if (countRemainingApprovals(pending) > 0) {
        if (this.isAborted(ctx)) {
          return this.finalizeAbortOrBudget(ctx);
        }
        return this.suspendForApproval(ctx, pending, true);
      }
      state.status = RunStatus.Running;
      const outcome = await this.processToolBatch(ctx, pending);
      if (outcome.terminal !== undefined) {
        return outcome.terminal;
      }
    } else if (state.pendingApproval !== undefined) {
      // 防御式修复：所有 tool_call 已有响应但 pending 残留，清理后继续正常推理。
      delete state.pendingApproval;
    }

    // 阶段 1：LLM 推理 -> 工具批次 -> 再推理，直到终态。
    for (;;) {
      if (this.isAborted(ctx)) {
        return this.finalizeAbortOrBudget(ctx);
      }

      // 预算预检（软上限提醒 + 硬上限强停）。steps+1 表示“申请下一步 LLM”。
      const preCheck = ctx.guard.check({
        usage: state.usage,
        steps: state.steps + 1,
        toolCalls: state.toolCalls,
        elapsedMs: this.elapsedNow(ctx),
      });
      this.emitBudgetWarnings(ctx, preCheck);
      if (preCheck.verdict === 'hard_limit') {
        const hard = preCheck.violations.filter((item) => item.severity === 'hard');
        if (hard.length === 1 && hard[0]?.limit === 'steps') {
          return this.finalizeMaxSteps(ctx);
        }
        return this.finalizeBudgetExceeded(ctx, hard);
      }

      const step = state.steps + 1;

      // 上下文压缩：若发生截断/摘要，先落盘再通知；事件中的 step 表示即将进入的步号。
      const compaction = this.compactor.compact(state.messages);
      if (compaction.compacted) {
        state.messages = compaction.messages;
        await this.persist(ctx);
        this.emit(ctx, {
          ...eventBase(ctx.runId, step),
          type: 'context_compacted',
          step,
          beforeTokens: compaction.beforeTokens,
          afterTokens: compaction.afterTokens,
          summarizedMessages: compaction.summarizedMessages,
          summarizedTurns: compaction.summarizedTurns,
          truncatedToolOutputs: compaction.truncatedToolOutputs,
          preservedApprovedToolCalls: compaction.preservedApprovedToolCalls,
          withinBudget: compaction.withinBudget,
        } satisfies ContextCompactedEvent);
      }

      this.emit(ctx, {
        ...eventBase(ctx.runId, step),
        type: 'step_started',
        step,
        messageCount: state.messages.length,
        estimatedInputTokens: this.compactor.estimate(state.messages),
      } satisfies StepStartedEvent);

      // 调用的 messages 使用深拷贝：适配器即使修改入参也不会污染运行时状态。
      const request: LlmRequest = {
        runId: ctx.runId,
        step,
        messages: structuredClone(state.messages),
        tools: this.registry.getDescriptors(),
        signal: ctx.handle.controller.signal,
      };

      // 压缩落盘或事件回调期间可能已被取消；必须在真正调用适配器前再次检查，
      // 否则 Promise.resolve().then(...) 仍会调度 LLM 请求。
      if (this.isAborted(ctx)) {
        return this.finalizeAbortOrBudget(ctx);
      }

      let rawResponse: LlmResponse;
      try {
        const invocation = Promise.resolve().then(() => this.llm.complete(request));
        rawResponse = await raceWithSignal(invocation, ctx.handle.controller.signal);
      } catch (error) {
        // 先判断是否由取消/中止/墙钟预算触发；是则记录保守 usage 兜底后走优雅终态而不是 error。
        if (this.isAborted(ctx)) {
          this.recordUsageFallback(
            ctx,
            step,
            request,
            ctx.handle.abortSource === 'budget_wall' ? 'budget_wall' : 'aborted',
          );
          return this.finalizeAbortOrBudget(ctx);
        }
        // 异常中断（网络错误、适配器抛错等）：请求已发出但无法确认消耗，按输入侧估算保守兜底。
        this.recordUsageFallback(ctx, step, request, 'llm_error');
        const message = error instanceof Error ? error.message : String(error);
        throw new LlmCallError('LLM_ERROR', `LLM 调用失败：${message}`, error);
      }
      if (this.isAborted(ctx)) {
        // 响应到达的同时收到中止：无法确认该响应是否计费，按中止原因记录保守兜底。
        this.recordUsageFallback(
          ctx,
          step,
          request,
          ctx.handle.abortSource === 'budget_wall' ? 'budget_wall' : 'aborted',
        );
        return this.finalizeAbortOrBudget(ctx);
      }

      // 外部响应校验失败会抛 LlmCallError，由 executeGuarded 转为 error 状态并落盘。
      let response: LlmResponse;
      try {
        response = normalizeLlmResponse(rawResponse);
      } catch (error) {
        // 适配器返回非法载荷（流式半截/协议损坏等）：同样记录保守 usage 兜底再进入 error 终态。
        this.recordUsageFallback(ctx, step, request, 'llm_error');
        throw error;
      }
      state.usage = addUsage(state.usage, response.usage);
      state.steps = step;
      state.messages.push(response.message);
      const toolCalls = response.message.toolCalls ?? [];

      this.emit(ctx, {
        ...eventBase(ctx.runId, step),
        type: 'llm_completed',
        step,
        finishReason: response.finishReason,
        toolCallCount: toolCalls.length,
        usage: { ...response.usage },
        totalUsage: { ...state.usage },
      } satisfies RuntimeEvent);

      // 关键崩溃一致性：在检查任何终态/执行任何工具之前，先构造完整工具批次放进内存状态。
      // 下面每个分支的 persist 都会把 assistant(tool_calls) 与 pendingApproval 一起落盘。
      if (toolCalls.length > 0) {
        state.pendingApproval = this.createPendingApproval(ctx.runId, toolCalls, step);
      } else {
        delete state.pendingApproval;
      }

      // 响应后预算检查（用量可能刚刚突破 Token/费用硬上限）。
      const postCheck = ctx.guard.check({
        usage: state.usage,
        steps: state.steps,
        toolCalls: state.toolCalls,
        elapsedMs: this.elapsedNow(ctx),
      });
      this.emitBudgetWarnings(ctx, postCheck);
      if (postCheck.verdict === 'hard_limit') {
        // pendingApproval 保留在 budget_exceeded 检查点中；resume 后继续处理这些调用。
        return this.finalizeBudgetExceeded(
          ctx,
          postCheck.violations.filter((item) => item.severity === 'hard'),
        );
      }

      if (toolCalls.length === 0) {
        return this.finalizeCompleted(ctx, response.message.content ?? '');
      }

      const pending = state.pendingApproval;
      if (pending === undefined) {
        // 理论上不可达：上面 toolCalls.length>0 时必然已赋值。
        throw new Error('内部错误：工具批次未构造 pendingApproval');
      }

      if (countRemainingApprovals(pending) > 0) {
        // 挂起路径：save(waiting_approval + pending) -> approval_requested -> run_suspended。
        return this.suspendForApproval(ctx, pending, true);
      }

      // 无需审批：先把 assistant 消息 + pending 批次持久化，再真正执行工具。
      // 若执行中崩溃，resume 会用同一 step/toolCallId/args 重放，幂等键完全一致。
      state.status = RunStatus.Running;
      await this.persist(ctx);
      const outcome = await this.processToolBatch(ctx, pending);
      if (outcome.terminal !== undefined) {
        return outcome.terminal;
      }
    }
  }

  /**
   * 调度并结算一个完整工具批次。
   * 前置条件：pending 中所有 requiresApproval 调用都已有 approval 决策。
   */
  private async processToolBatch(
    ctx: InvocationContext,
    pending: PendingApproval,
  ): Promise<ToolBatchOutcome> {
    const state = ctx.state;
    if (countRemainingApprovals(pending) > 0) {
      return { terminal: await this.suspendForApproval(ctx, pending, true) };
    }
    if (this.isAborted(ctx)) {
      return { terminal: await this.finalizeAbortOrBudget(ctx) };
    }
    state.pendingApproval = pending;

    // 工具预算预检：按“已结算数 + 本批数量”检查，避免一批并发调用越过 maxToolCalls。
    const toolCheck = ctx.guard.check({
      usage: state.usage,
      steps: state.steps,
      toolCalls: state.toolCalls + pending.calls.length,
      elapsedMs: this.elapsedNow(ctx),
    });
    this.emitBudgetWarnings(ctx, toolCheck);
    const hard = toolCheck.violations.filter(
      (item) => item.severity === 'hard' && item.limit !== 'steps',
    );
    if (hard.length > 0) {
      // 本批工具一个都不执行；pending 保留，提高预算后 resume 可继续。
      return { terminal: await this.finalizeBudgetExceeded(ctx, hard) };
    }
    state.toolCalls += pending.calls.length;

    // 1) 循环检测（重复调用）：在真正调度前按顺序登记签名，找到第一个触发熔断的下标。
    let callTripIndex = -1;
    let callTrip: LoopedDetection | null = null;
    for (let index = 0; index < pending.calls.length; index += 1) {
      const pendingCall = pending.calls[index];
      if (pendingCall === undefined) {
        continue;
      }
      const detection = ctx.detector.recordToolCall(pendingCall.toolName, pendingCall.args);
      if (detection.looped) {
        callTripIndex = index;
        callTrip = detection;
        break;
      }
    }

    // 2) 执行熔断点之前的前缀调用；熔断点及其后的调用不再调度，直接补齐错误 tool 消息。
    const prefixEnd = callTripIndex === -1 ? pending.calls.length : callTripIndex;
    const messagesByIndex = new Map<number, ToolMessage>();
    if (prefixEnd > 0) {
      const prefixIndices = Array.from({ length: prefixEnd }, (_, index) => index);
      const executed = await this.executePendingSubset(ctx, pending, prefixIndices);
      for (const [index, message] of executed) {
        messagesByIndex.set(index, message);
      }
    }

    if (callTrip !== null) {
      for (let index = callTripIndex; index < pending.calls.length; index += 1) {
        const pendingCall = pending.calls[index];
        if (pendingCall === undefined) {
          continue;
        }
        const isTripCall = index === callTripIndex;
        const code = isTripCall ? 'LOOP_DETECTED' : 'TOOL_CALL_SKIPPED';
        const messageText = isTripCall
          ? callTrip.message
          : `前序工具调用 "${pending.calls[callTripIndex]?.toolName ?? 'unknown'}" 触发循环熔断，本调用未执行。`;
        const suggestion = isTripCall
          ? callTrip.suggestion
          : '不要原样重发整批调用；请根据熔断提示调整计划后再试。';
        const synthetic = this.buildCircuitBreakerMessage({
          ctx,
          step: pending.step,
          pendingCall,
          code,
          message: messageText,
          suggestion,
          detection: isTripCall ? callTrip : null,
        });
        messagesByIndex.set(index, synthetic);
        this.emit(ctx, {
          ...eventBase(ctx.runId, pending.step),
          type: 'tool_call_completed',
          step: pending.step,
          toolCallId: pendingCall.toolCallId,
          toolName: pendingCall.toolName,
          ok: false,
          cached: false,
          deduplicated: false,
          attempts: 0,
          durationMs: 0,
          errorCode: code,
        } satisfies ToolCallCompletedEvent);
      }
    }

    // 3) 按原始顺序追加全部 tool 消息，并对真实执行的前缀结果登记错误循环签名。
    let errorTrip: { index: number; detection: LoopedDetection } | null = null;
    for (let index = 0; index < pending.calls.length; index += 1) {
      const pendingCall = pending.calls[index];
      const message = messagesByIndex.get(index);
      if (pendingCall === undefined || message === undefined) {
        // 防御：每个 pending call 都必须得到 tool 响应，否则抛内部错误由统一边界处理。
        throw new Error(`内部错误：工具调用 ${index} 未生成 tool 消息`);
      }
      state.messages.push(message);
      // 合成错误（熔断/跳过）不代表工具真实返回，不登记错误循环计数。
      if (index < prefixEnd) {
        let errorInfo: { code: string; message: string } | undefined;
        if (message.isError === true) {
          errorInfo = this.extractToolErrorInfo(message);
        }
        const resultDetection = ctx.detector.recordToolResult(
          pendingCall.toolName,
          pendingCall.args,
          message.isError === true,
          errorInfo,
        );
        if (errorTrip === null && resultDetection.looped) {
          errorTrip = { index, detection: resultDetection };
        }
      }
    }

    // 消息已全部响应，pending 上下文完成使命。
    delete state.pendingApproval;

    // 4a) 优雅中止优先于熔断终态：工具执行期间收到 cancel()/外部中止/墙钟超时，
    //     即使同时命中循环条件，也必须以 aborted 或 budget_exceeded 收尾。
    if (this.isAborted(ctx)) {
      return { terminal: await this.finalizeAbortOrBudget(ctx) };
    }

    // 4b) 判定循环熔断终态：重复调用熔断优先于重复错误熔断。
    let terminalLoop: { index: number; detection: LoopedDetection } | null = null;
    if (callTrip !== null) {
      terminalLoop = { index: callTripIndex, detection: callTrip };
    } else if (errorTrip !== null) {
      terminalLoop = errorTrip;
    }

    if (terminalLoop !== null) {
      const offending = pending.calls[terminalLoop.index];
      const toolName = offending?.toolName ?? 'unknown';
      const toolCallId = offending?.toolCallId ?? '';
      const detection = terminalLoop.detection;
      const runError: RunError = {
        code: 'loop_detected',
        message: detection.message,
        suggestion: detection.suggestion,
        details: {
          kind: detection.kind,
          count: detection.count,
          threshold: detection.threshold,
          toolName,
          toolCallId,
        },
      };
      state.status = RunStatus.Error;
      state.error = runError;
      await this.persist(ctx);
      if (offending !== undefined) {
        this.emitLoopDetected(ctx, pending.step, offending, detection);
      }
      this.emit(ctx, {
        ...eventBase(ctx.runId, pending.step),
        type: 'run_error',
        step: pending.step,
        status: RunStatus.Error,
        error: runError,
      } satisfies RunErrorEvent);
      return { terminal: this.toResult(state) };
    }

    // 5) 正常结算落盘后回到 LLM 主循环。
    await this.persist(ctx);
    return {};
  }

  /**
   * 执行 pending 中指定下标的工具调用子集（保持原始顺序）。
   * - reject 的调用：不进入执行器，直接生成 TOOL_REJECTED tool 消息并发出 tool_call_rejected；
   * - 其余调用：交给 ToolExecutor.executeBatch 有界并发执行，并通过 hooks 转发工具事件；
   * - 审批审计（approve/editArgs）合并进对应 tool 消息 meta。
   */
  private async executePendingSubset(
    ctx: InvocationContext,
    pending: PendingApproval,
    indices: readonly number[],
  ): Promise<Map<number, ToolMessage>> {
    const result = new Map<number, ToolMessage>();
    const executable: Array<{ index: number; pendingCall: PendingToolCall; call: ToolCall }> = [];

    for (const index of indices) {
      const pendingCall = pending.calls[index];
      if (pendingCall === undefined) {
        continue;
      }
      const approval = pendingCall.approval;
      if (approval !== undefined && approval.action === 'reject') {
        const message = this.buildRejectedToolMessage(ctx, pending.step, pendingCall, approval);
        result.set(index, message);
        this.emit(ctx, {
          ...eventBase(ctx.runId, pending.step),
          type: 'tool_call_rejected',
          step: pending.step,
          toolCallId: pendingCall.toolCallId,
          toolName: pendingCall.toolName,
          reason: approval.reason ?? '用户拒绝执行',
          approval: structuredClone(approval),
        } satisfies ToolCallRejectedEvent);
        continue;
      }
      // 传给执行器的是当前生效参数（editArgs 后即编辑后的参数）。
      executable.push({
        index,
        pendingCall,
        call: {
          id: pendingCall.toolCallId,
          name: pendingCall.toolName,
          args: structuredClone(pendingCall.args),
        },
      });
    }

    if (executable.length === 0) {
      return result;
    }

    const hooks: ToolExecutionHooks = {
      onStart: (info) => {
        this.emit(ctx, {
          ...eventBase(ctx.runId, pending.step),
          type: 'tool_call_started',
          step: pending.step,
          toolCallId: info.call.id,
          toolName: info.call.name,
          effect: info.effect,
          idempotencyKey: info.idempotencyKey,
          requiresApproval: info.requiresApproval,
        } satisfies ToolCallStartedEvent);
      },
      onRetry: (info) => {
        this.emit(ctx, {
          ...eventBase(ctx.runId, pending.step),
          type: 'tool_retry_scheduled',
          step: pending.step,
          toolCallId: info.call.id,
          toolName: info.call.name,
          attempt: info.attempt,
          nextAttempt: info.nextAttempt,
          maxAttempts: info.maxAttempts,
          delayMs: info.delayMs,
          errorCode: info.error.code,
          errorMessage: info.error.message,
        } satisfies ToolRetryScheduledEvent);
      },
      onComplete: (info) => {
        this.emit(ctx, {
          ...eventBase(ctx.runId, pending.step),
          type: 'tool_call_completed',
          step: pending.step,
          toolCallId: info.call.id,
          toolName: info.call.name,
          ok: info.ok,
          cached: info.cached,
          deduplicated: info.deduplicated,
          attempts: info.attempts,
          durationMs: info.durationMs,
          ...(info.error === undefined ? {} : { errorCode: info.error.code }),
        } satisfies ToolCallCompletedEvent);
      },
    };

    const batchContext: ToolBatchContext = {
      runId: ctx.runId,
      step: pending.step,
      signal: ctx.handle.controller.signal,
      hooks,
    };
    const executions = await this.executor.executeBatch(
      executable.map((entry) => entry.call),
      batchContext,
    );
    for (let i = 0; i < executable.length; i += 1) {
      const entry = executable[i];
      const execution = executions[i];
      if (entry === undefined || execution === undefined) {
        continue;
      }
      let message = execution.message;
      if (entry.pendingCall.approval !== undefined) {
        // 批准或 editArgs 的审计随 tool 消息落盘，压缩器据此识别并保留“已审批工具记录”。
        message = attachApprovalAudit(message, entry.pendingCall.approval);
      }
      result.set(entry.index, message);
    }
    return result;
  }

  /** 从结构化 tool 消息中提取 error.code / error.message，供循环检测错误签名使用。 */
  private extractToolErrorInfo(message: ToolMessage): { code: string; message: string } {
    const metaCode = typeof message.meta?.errorCode === 'string' ? message.meta.errorCode : undefined;
    try {
      const parsed: unknown = JSON.parse(message.content) as unknown;
      if (isRecord(parsed) && isRecord(parsed.error)) {
        const code = typeof parsed.error.code === 'string' ? parsed.error.code : metaCode ?? 'TOOL_ERROR';
        const text = typeof parsed.error.message === 'string' ? parsed.error.message : message.content;
        return { code, message: text };
      }
    } catch {
      // 非 JSON 内容（理论上执行器不会产生）：退化为原始文本与 meta.errorCode。
    }
    return { code: metaCode ?? 'TOOL_ERROR', message: message.content };
  }

  /**
   * 构造被用户 reject 的 tool 错误消息。
   * 这是保证消息顺序合规的关键：每个 assistant tool_call 都必须有 role="tool" 响应。
   */
  private buildRejectedToolMessage(
    ctx: InvocationContext,
    step: number,
    pendingCall: PendingToolCall,
    audit: ApprovalAudit,
  ): ToolMessage {
    const idempotencyKey = deriveIdempotencyKey(ctx.runId, step, pendingCall.toolCallId, pendingCall.args);
    const reason = audit.reason ?? '用户拒绝执行';
    const payload = {
      ok: false,
      tool: pendingCall.toolName,
      error: {
        code: 'TOOL_REJECTED',
        message: `用户拒绝执行工具 "${pendingCall.toolName}"：${reason}`,
        retryable: false,
        details: {
          reason,
          decidedBy: audit.decidedBy,
          suggestion: '该调用已被人工拒绝，不要原样重复调用；请调整方案或向用户确认后续操作。',
        },
      },
    };
    const nowIso = new Date().toISOString();
    const meta = {
      runId: ctx.runId,
      step,
      toolCallId: pendingCall.toolCallId,
      toolName: pendingCall.toolName,
      effect: pendingCall.effect ?? 'unknown',
      idempotencyKey,
      attempts: 0,
      cached: false,
      deduplicated: false,
      durationMs: 0,
      aborted: false,
      errorCode: 'TOOL_REJECTED',
      approval: structuredClone(audit),
      approved: false,
      rejected: true,
      rejectedAt: nowIso,
    };
    return {
      role: 'tool',
      toolCallId: pendingCall.toolCallId,
      toolName: pendingCall.toolName,
      content: JSON.stringify(payload),
      isError: true,
      meta,
    };
  }

  /**
   * 构造循环熔断产生的合成 tool 错误消息（熔断点本身 LOOP_DETECTED，
   * 或同批后续未调度调用的 TOOL_CALL_SKIPPED）。
   */
  private buildCircuitBreakerMessage(params: {
    ctx: InvocationContext;
    step: number;
    pendingCall: PendingToolCall;
    code: 'LOOP_DETECTED' | 'TOOL_CALL_SKIPPED';
    message: string;
    suggestion: string;
    detection: LoopedDetection | null;
  }): ToolMessage {
    const { ctx, step, pendingCall, code, message, suggestion, detection } = params;
    const idempotencyKey = deriveIdempotencyKey(ctx.runId, step, pendingCall.toolCallId, pendingCall.args);
    const audit = pendingCall.approval;
    const payload = {
      ok: false,
      tool: pendingCall.toolName,
      error: {
        code,
        message,
        retryable: false,
        details: {
          suggestion,
          ...(detection === null
            ? {}
            : {
                loop: {
                  kind: detection.kind,
                  count: detection.count,
                  threshold: detection.threshold,
                  signature: detection.errorSignature ?? detection.toolSignature,
                },
              }),
        },
      },
    };
    const meta = {
      runId: ctx.runId,
      step,
      toolCallId: pendingCall.toolCallId,
      toolName: pendingCall.toolName,
      effect: pendingCall.effect ?? 'unknown',
      idempotencyKey,
      attempts: 0,
      cached: false,
      deduplicated: false,
      durationMs: 0,
      aborted: false,
      errorCode: code,
      circuitBroken: true,
      ...(audit === undefined
        ? {}
        : { approval: structuredClone(audit), approved: isApprovedAudit(audit) }),
      ...(detection === null
        ? {}
        : { loopKind: detection.kind, loopCount: detection.count }),
    };
    return {
      role: 'tool',
      toolCallId: pendingCall.toolCallId,
      toolName: pendingCall.toolName,
      content: JSON.stringify(payload),
      isError: true,
      meta,
    };
  }

  /**
   * 将检查点中已有的 pending 与当前未响应调用对齐：
   * 已有 pendingCall 保留其审批决策/编辑后的参数；缺失项按注册表重新构造。
   * 这样崩溃恢复既不会丢失 editArgs，也不会对同一调用重复发起审批。
   */
  private reconcilePendingApproval(
    ctx: InvocationContext,
    unresolved: readonly ToolCall[],
  ): PendingApproval {
    const existing = ctx.state.pendingApproval;
    const step = existing?.step ?? ctx.state.steps;
    const byId = new Map<string, PendingToolCall>();
    if (existing !== undefined) {
      for (const call of existing.calls) {
        byId.set(call.toolCallId, call);
      }
    }
    const calls = unresolved.map((call) => {
      const previous = byId.get(call.id);
      if (previous === undefined) {
        return this.createPendingToolCall(ctx.runId, step, call);
      }
      const restored = structuredClone(previous);
      // 旧版本检查点缺少冻结字段时就地补齐；已有值（尤其是首次挂起冻结的原始哈希与风险等级）保持不变。
      this.ensureFrozenPendingFields(restored, ctx.runId, step);
      return restored;
    });
    return {
      step,
      requestedAt: existing?.requestedAt ?? new Date().toISOString(),
      calls,
    };
  }

  /**
   * 为待审批条目补齐冻结字段（幂等操作）：
   * originalArgsHash 冻结首次挂起时的参数哈希，originalIdempotencyKey 冻结首次挂起时的幂等键，
   * riskLevel/riskReason 冻结首次评估的风险等级与原因，供 editArgs 二次门禁对比。
   */
  private ensureFrozenPendingFields(pendingCall: PendingToolCall, runId: string, step: number): void {
    if (pendingCall.originalArgsHash === undefined) {
      pendingCall.originalArgsHash = canonicalHash(pendingCall.args);
    }
    if (pendingCall.originalIdempotencyKey === undefined) {
      pendingCall.originalIdempotencyKey = deriveIdempotencyKey(
        runId,
        step,
        pendingCall.toolCallId,
        pendingCall.args,
      );
    }
    if (pendingCall.riskLevel === undefined || pendingCall.riskReason === undefined) {
      const assessment = this.assessPendingCall(pendingCall, pendingCall.args);
      if (pendingCall.riskLevel === undefined) {
        pendingCall.riskLevel = assessment.riskLevel;
      }
      if (pendingCall.riskReason === undefined) {
        pendingCall.riskReason = assessment.reason ?? '按工具副作用等级推导';
      }
    }
  }

  /**
   * 评估某个待审批调用的审批要求与风险等级。
   * 注册表中存在该工具时走 ToolRegistry.assessApproval（含动态评估与保守回退）；
   * 工具已不在注册表（如恢复后注册表变化）时按旧快照的 effect/requiresApproval 静态推导。
   */
  private assessPendingCall(pendingCall: PendingToolCall, args: Record<string, unknown>): ApprovalAssessment {
    const assessment = this.registry.assessApproval(pendingCall.toolName, args);
    if (assessment !== undefined) {
      return assessment;
    }
    const riskLevel = defaultRiskLevel(pendingCall.effect, pendingCall.requiresApproval);
    return {
      requiresApproval: pendingCall.requiresApproval,
      riskLevel,
      reason: `工具 "${pendingCall.toolName}" 未在注册表中，按挂起快照的 effect=${pendingCall.effect ?? 'unknown'} 保守推导风险=${riskLevel}`,
    };
  }

  /**
   * 由 assistant toolCall 构造待审批条目，并冻结首次挂起时的审计基准：
   * 原始参数哈希、风险等级与原因、原始幂等键；未知工具按无需审批处理，由执行器返回 UNKNOWN_TOOL 供模型自愈。
   */
  private createPendingToolCall(runId: string, step: number, call: ToolCall): PendingToolCall {
    const definition = this.registry.get(call.name);
    const args = structuredClone(call.args);
    const assessment = this.registry.assessApproval(call.name, args);
    const requiresApproval = assessment?.requiresApproval ?? false;
    const riskLevel = assessment?.riskLevel ?? defaultRiskLevel(definition?.effect ?? null, requiresApproval);
    const riskReason = assessment?.reason ?? '按工具副作用等级推导';
    return {
      toolCallId: call.id,
      toolName: call.name,
      args,
      effect: definition?.effect ?? null,
      requiresApproval,
      originalArgsHash: canonicalHash(args),
      riskLevel,
      riskReason,
      originalIdempotencyKey: deriveIdempotencyKey(runId, step, call.id, args),
    };
  }

  /** 由一轮 assistant toolCalls 构造完整 PendingApproval（包含无需审批的调用，整批统一恢复）。 */
  private createPendingApproval(runId: string, toolCalls: readonly ToolCall[], step: number): PendingApproval {
    return {
      step,
      requestedAt: new Date().toISOString(),
      calls: toolCalls.map((call) => this.createPendingToolCall(runId, step, call)),
    };
  }

  // ───────────────────────────── 落盘、事件与终态 ─────────────────────────────

  /**
   * 持久化当前状态：
   * 1. 更新 updatedAt / elapsedMs / loopState；
   * 2. 以 state.version 作为 expectedVersion 做乐观锁保存；
   * 3. 成功后更新内存版本并（默认）发出 checkpoint_saved。
   * 保存失败（含 VersionConflictError）时不会修改内存版本。
   */
  private async persist(ctx: InvocationContext, options: { silent?: boolean } = {}): Promise<void> {
    const state = ctx.state;
    state.updatedAt = new Date().toISOString();
    state.elapsedMs = this.elapsedNow(ctx);
    state.loopState = ctx.detector.snapshot();
    const saved = await this.checkpointStore.save(state, state.version);
    state.version = saved.version;
    // 同步活动调用的已知版本：并发 resumeAfterApproval 被拒绝时据此构造 VersionConflictError。
    ctx.handle.currentVersion = saved.version;
    state.updatedAt = saved.updatedAt;
    state.elapsedMs = saved.elapsedMs;
    state.loopState = saved.loopState ?? state.loopState;
    if (options.silent !== true) {
      this.emit(ctx, {
        ...eventBase(ctx.runId, state.steps),
        type: 'checkpoint_saved',
        step: state.steps,
        version: state.version,
        status: state.status,
      } satisfies CheckpointSavedEvent);
    }
  }

  /**
   * 发出事件：先为事件分配该 run 内严格单调递增的 seq 游标，写入有界历史快照，
   * 再依次通知本次回调与全局监听器；回调异常完全隔离。
   * 所有对外的 onEvent、listeners 与 events() 通道收到的都是同一个已带 seq 的对象（各自深拷贝）。
   */
  private emit(ctx: InvocationContext | undefined, event: RuntimeEvent): void {
    const sequenced = this.assignSeqAndRecord(event);
    if (ctx?.options.onEvent !== undefined) {
      this.notifyListener(ctx.options.onEvent, structuredClone(sequenced));
    }
    // 拷贝监听器集合：回调内部取消订阅不会影响本轮遍历。
    for (const listener of [...this.listeners]) {
      this.notifyListener(listener, structuredClone(sequenced));
    }
  }

  /**
   * 为事件分配 seq 并写入该 run 的有界历史：
   * - 单 run 历史最多 eventHistoryLimit 条，超出丢弃最旧；
   * - run 总数上限 300，超出淘汰最早记录历史的 runId，防止长期进程内存无限增长。
   */
  private assignSeqAndRecord(event: RuntimeEvent): RuntimeEvent {
    let stream = this.eventStreams.get(event.runId);
    if (stream === undefined) {
      if (this.eventStreams.size >= 300) {
        // Map 保持插入顺序：淘汰最早记录历史的 runId。
        const oldest = this.eventStreams.keys().next();
        if (!oldest.done) {
          this.eventStreams.delete(oldest.value);
        }
      }
      stream = { lastSeq: 0, history: [] };
      this.eventStreams.set(event.runId, stream);
    }
    stream.lastSeq += 1;
    // seq 由运行时统一分配：覆盖调用方可能误传的 seq，保证单调且唯一。
    const sequenced = { ...event, seq: stream.lastSeq } as RuntimeEvent;
    stream.history.push(structuredClone(sequenced));
    if (stream.history.length > this.eventHistoryLimit) {
      stream.history.splice(0, stream.history.length - this.eventHistoryLimit);
    }
    return sequenced;
  }

  /** 调用单个监听器：同步异常吞掉，异步拒绝挂载处理器避免 unhandledRejection。 */
  private notifyListener(listener: RuntimeEventListener, event: RuntimeEvent): void {
    try {
      const maybePromise = listener(event);
      if (maybePromise !== undefined) {
        void maybePromise.then(undefined, () => undefined);
      }
    } catch {
      // 可观测性回调不得中断 Agent 主循环或影响检查点一致性。
    }
  }

  /** 发出预算软上限提醒；同一维度在一次调用上下文中只提醒一次。 */
  private emitBudgetWarnings(ctx: InvocationContext, check: BudgetCheckResult): void {
    for (const violation of check.violations) {
      if (violation.severity !== 'soft' || ctx.emittedWarnings.has(violation.limit)) {
        continue;
      }
      ctx.emittedWarnings.add(violation.limit);
      this.emit(ctx, {
        ...eventBase(ctx.runId, ctx.state.steps),
        type: 'budget_warning',
        step: ctx.state.steps,
        message: violation.message,
        violations: [violation],
      } satisfies RuntimeEvent);
    }
  }

  /** 发出 approval_requested；approvals 仅列出仍需决策的调用。 */
  private emitApprovalRequested(ctx: InvocationContext, pending: PendingApproval): void {
    const approvals = pending.calls
      .filter((call) => call.requiresApproval && call.approval === undefined)
      .map((call) => structuredClone(call));
    this.emit(ctx, {
      ...eventBase(ctx.runId, pending.step),
      type: 'approval_requested',
      step: pending.step,
      pendingApproval: structuredClone(pending),
      approvals,
    } satisfies ApprovalRequestedEvent);
  }

  /** 发出 approval_resolved；editArgs 同时携带原始参数与编辑后参数作为审计。 */
  private emitApprovalResolved(
    ctx: InvocationContext,
    step: number,
    pendingCall: PendingToolCall,
    audit: ApprovalAudit,
    remainingApprovals: number,
  ): void {
    this.emit(ctx, {
      ...eventBase(ctx.runId, step),
      type: 'approval_resolved',
      step,
      toolCallId: pendingCall.toolCallId,
      toolName: pendingCall.toolName,
      action: audit.action,
      ...(audit.reason === undefined ? {} : { reason: audit.reason }),
      decidedBy: audit.decidedBy ?? 'user',
      ...(audit.actor === undefined ? {} : { actor: audit.actor }),
      ...(audit.originalArgs === undefined ? {} : { originalArgs: structuredClone(audit.originalArgs) }),
      ...(audit.editedArgs === undefined ? {} : { editedArgs: structuredClone(audit.editedArgs) }),
      ...(audit.secondaryGate === 'requires_reapproval' ? { requiresReapproval: true } : {}),
      ...(audit.beforeDigest === undefined ? {} : { beforeDigest: audit.beforeDigest }),
      ...(audit.afterDigest === undefined ? {} : { afterDigest: audit.afterDigest }),
      ...(audit.riskLevel === undefined ? {} : { riskLevel: audit.riskLevel }),
      remainingApprovals,
    } satisfies ApprovalResolvedEvent);
  }

  /** 发出 loop_detected 工具相关事件（必带 step 与 toolCallId）。 */
  private emitLoopDetected(
    ctx: InvocationContext,
    step: number,
    pendingCall: PendingToolCall,
    detection: LoopedDetection,
  ): void {
    this.emit(ctx, {
      ...eventBase(ctx.runId, step),
      type: 'loop_detected',
      step,
      toolCallId: pendingCall.toolCallId,
      toolName: pendingCall.toolName,
      kind: detection.kind,
      count: detection.count,
      threshold: detection.threshold,
      signature: detection.errorSignature ?? detection.toolSignature,
      message: detection.message,
      suggestion: detection.suggestion,
    } satisfies RuntimeEvent);
  }

  /** 挂起等待审批：先落盘 waiting_approval，再发 approval_requested（可选）与 run_suspended。 */
  private async suspendForApproval(
    ctx: InvocationContext,
    pending: PendingApproval,
    emitRequest: boolean,
  ): Promise<RunResult> {
    ctx.state.pendingApproval = pending;
    ctx.state.status = RunStatus.WaitingApproval;
    await this.persist(ctx);
    // 落盘期间若收到中止请求，仍以 aborted 覆盖 waiting_approval（取消尚未返回前应生效）。
    if (this.isAborted(ctx)) {
      return this.finalizeAbortOrBudget(ctx);
    }
    if (emitRequest) {
      this.emitApprovalRequested(ctx, pending);
    }
    this.emit(ctx, {
      ...eventBase(ctx.runId, pending.step),
      type: 'run_suspended',
      step: pending.step,
      status: RunStatus.WaitingApproval,
      pendingApproval: structuredClone(pending),
    } satisfies RunSuspendedEvent);
    return this.toResult(ctx.state);
  }

  /** 正常完成：保存 finalMessage 与 completed 状态，然后发 run_completed。 */
  private async finalizeCompleted(ctx: InvocationContext, finalMessage: string): Promise<RunResult> {
    const state = ctx.state;
    state.status = RunStatus.Completed;
    state.finalMessage = finalMessage;
    delete state.error;
    await this.persist(ctx);
    // 落盘期间若收到中止请求，仍以 aborted 覆盖 completed（取消尚未返回前应生效）。
    if (this.isAborted(ctx)) {
      return this.finalizeAbortOrBudget(ctx);
    }
    this.emit(ctx, {
      ...eventBase(ctx.runId, state.steps),
      type: 'run_completed',
      step: state.steps,
      status: RunStatus.Completed,
      finalMessage,
    } satisfies RunCompletedEvent);
    return this.toResult(state);
  }

  /** 达到最大步数：保存 max_steps 状态与可恢复提示。 */
  private async finalizeMaxSteps(ctx: InvocationContext): Promise<RunResult> {
    const state = ctx.state;
    const limit = ctx.policy.maxSteps;
    const message = `已达到最大 LLM 步数上限 ${limit}，运行在生成最终回答前停止。`;
    state.status = RunStatus.MaxSteps;
    state.error = {
      code: 'MAX_STEPS',
      message,
      suggestion: `可调用 resume("${ctx.runId}", { budget: { maxSteps: ${limit + 5} } }) 提高步数上限后继续。`,
    };
    delete state.finalMessage;
    await this.persist(ctx);
    this.emit(ctx, {
      ...eventBase(ctx.runId, state.steps),
      type: 'run_max_steps',
      step: state.steps,
      status: RunStatus.MaxSteps,
      limit,
      message,
    } satisfies RunMaxStepsEvent);
    return this.toResult(state);
  }

  /** 预算硬上限终止：保存 hard violations 与 budget_exceeded 状态。 */
  private async finalizeBudgetExceeded(
    ctx: InvocationContext,
    violations: readonly BudgetViolation[],
  ): Promise<RunResult> {
    const state = ctx.state;
    const hard = violations.filter((item) => item.severity === 'hard');
    const message = hard.length > 0 ? hard.map((item) => item.message).join('；') : '预算硬上限已触发';
    state.status = RunStatus.BudgetExceeded;
    state.error = {
      code: 'BUDGET_EXCEEDED',
      message,
      suggestion: '可提高对应预算后调用 resume(runId, { budget: ... }) 继续执行。',
      details: {
        violations: structuredClone(hard),
      },
    };
    delete state.finalMessage;
    await this.persist(ctx);
    this.emit(ctx, {
      ...eventBase(ctx.runId, state.steps),
      type: 'run_budget_exceeded',
      step: state.steps,
      status: RunStatus.BudgetExceeded,
      violations: structuredClone(hard),
      message,
    } satisfies RunBudgetExceededEvent);
    return this.toResult(state);
  }

  /** 错误终态：保存 error 状态（保留 pendingApproval 以便恢复）并发 run_error。 */
  private async finalizeError(ctx: InvocationContext, error: RunError): Promise<RunResult> {
    const state = ctx.state;
    state.status = RunStatus.Error;
    state.error = error;
    await this.persist(ctx);
    this.emit(ctx, {
      ...eventBase(ctx.runId, state.steps),
      type: 'run_error',
      step: state.steps,
      status: RunStatus.Error,
      error,
    } satisfies RunErrorEvent);
    return this.toResult(state);
  }

  /**
   * 取消/墙钟预算触发后的统一收尾：
   * - abortSource === 'budget_wall'：落盘 budget_exceeded 并发出 run_budget_exceeded；
   * - 其余（external / cancel / 未知）：落盘 aborted 并发出 run_aborted。
   */
  private async finalizeAbortOrBudget(ctx: InvocationContext): Promise<RunResult> {
    const state = ctx.state;
    if (ctx.handle.abortSource === 'budget_wall') {
      const limit = ctx.policy.maxWallTimeMs ?? 0;
      const violation: BudgetViolation = {
        limit: 'wall_time_ms',
        severity: 'hard',
        message: `累计执行时间 ${this.elapsedNow(ctx)}ms 已达到墙钟上限 ${limit}ms`,
        actual: this.elapsedNow(ctx),
        limitValue: limit,
      };
      return this.finalizeBudgetExceeded(ctx, [violation]);
    }
    const reason = abortReasonText(ctx.handle.controller.signal.reason);
    state.status = RunStatus.Aborted;
    state.error = {
      code: 'RUN_ABORTED',
      message: `运行已中止：${reason}`,
    };
    delete state.finalMessage;
    await this.persist(ctx);
    this.emit(ctx, {
      ...eventBase(ctx.runId, state.steps),
      type: 'run_aborted',
      step: state.steps,
      status: RunStatus.Aborted,
      reason,
    } satisfies RunAbortedEvent);
    return this.toResult(state);
  }

  /**
   * 记录保守 usage 兜底并发出 usage_fallback_recorded 事件。
   * 仅用于 LLM 请求已发出但被中止/预算强停/异常中断，无法取得适配器完整 usage 的场景；
   * 估算只覆盖输入侧（promptTokens），completionTokens 记 0，避免虚增无法证实的费用。
   */
  private recordUsageFallback(
    ctx: InvocationContext,
    step: number,
    request: LlmRequest,
    reason: 'aborted' | 'budget_wall' | 'llm_error',
  ): void {
    const estimated = estimateFallbackUsage(request, reason);
    ctx.state.usage = addUsage(ctx.state.usage, estimated);
    const event: UsageFallbackRecordedEvent = {
      ...eventBase(ctx.runId, step),
      type: 'usage_fallback_recorded',
      step,
      reason,
      estimatedUsage: structuredClone(estimated),
      totalUsage: structuredClone(ctx.state.usage),
    };
    this.emit(ctx, event);
  }

  /** 是否已触发取消/中止/墙钟预算信号。 */
  private isAborted(ctx: InvocationContext): boolean {
    return ctx.handle.controller.signal.aborted;
  }
}
