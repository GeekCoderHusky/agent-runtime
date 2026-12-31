/**
 * 工具注册表与安全执行器。
 *
 * 设计目标：
 * 1. 所有参数在进入业务 handler 前都由 zod 校验；校验失败/未知工具/执行失败
 *    一律转换为结构化 tool 消息，绝不向 Agent 主循环抛出未捕获异常。
 * 2. 副作用分级：
 *    - read：可自动重试；
 *    - write_idempotent：依赖幂等键可自动重试；
 *    - write_irreversible：默认强制人工审批，且永不自动重试。
 * 3. 并发：executeBatch 使用固定数量 worker 实现有界并发，结果严格保持输入顺序。
 * 4. 超时与中止：每次尝试使用独立 AbortController，同时链接批次级 AbortSignal；
 *    定时器与事件监听在 finally 中清理。
 * 5. 幂等：idempotencyKey = sha256(canonicalJson({runId, step, toolCallId, args}))；
 *    成功或已结算的执行结果写入缓存，相同 key 再次调用（含并发重复调用）不会重复执行副作用。
 */

import { randomUUID } from 'node:crypto';
import { z } from 'zod';
import { canonicalJson, sha256Hex } from './guards.js';
import type {
  ApprovalAudit,
  ApprovalRiskLevel,
  IdempotencyFailureKind,
  IdempotencyState,
  MessageMeta,
  ToolCall,
  ToolDescriptor,
  ToolEffect,
  ToolMessage,
} from './types.js';

// ───────────────────────────── 敏感信息脱敏 ─────────────────────────────

/** 脱敏占位符：工具输出、错误详情与日志中统一使用。 */
export const REDACTED_VALUE = '[REDACTED]';

/** 敏感键名关键字（归一化后小写、去分隔符）：命中即整值遮蔽。 */
const SENSITIVE_KEY_TERMS: readonly string[] = [
  'token',
  'secret',
  'password',
  'passwd',
  'authorization',
  'apikey',
  'cookie',
  'credential',
  'privatekey',
  'accesskey',
  'sessionid',
];

/**
 * 判断对象键是否敏感。
 * 归一化规则：去掉 _ - 空格等分隔符并转小写，再按整词/前缀/后缀匹配，
 * 例如 token、access_token、apiKey、Authorization、set-cookie、clientSecret 都会命中；
 * promptTokens 等复数计数键（归一化后以 tokens 结尾）不会误伤。
 */
export function isSensitiveKey(key: string): boolean {
  const normalized = key.replace(/[^A-Za-z0-9]/g, '').toLowerCase();
  if (normalized.length === 0) {
    return false;
  }
  return SENSITIVE_KEY_TERMS.some(
    (term) => normalized === term || normalized.startsWith(term) || normalized.endsWith(term),
  );
}

/**
 * 对任意文本做敏感模式脱敏：
 * - Authorization Bearer / Basic 凭据；
 * - sk- 开头的 API Key（如 OpenAI/Anthropic 风格）与 sk_live_/rk_live_ 风格密钥；
 * - key=value / key: value 形式的 token/secret/password/apiKey/cookie 等。
 */
export function redactSensitiveText(text: string): string {
  if (text.length === 0) {
    return text;
  }
  let output = text;
  output = output.replace(/(Bearer\s+)[A-Za-z0-9._~+/-]+=*/gi, `$1${REDACTED_VALUE}`);
  output = output.replace(/\bsk-[A-Za-z0-9_-]{6,}\b/g, REDACTED_VALUE);
  output = output.replace(/\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{6,}\b/g, REDACTED_VALUE);
  output = output.replace(/(Basic\s+)[A-Za-z0-9+/=]{8,}/gi, `$1${REDACTED_VALUE}`);
  output = output.replace(
    /((?:api[_-]?key|access[_-]?token|refresh[_-]?token|id[_-]?token|token|secret|password|passwd|authorization|cookie)\s*[:=]\s*)(["']?)([^\s"',;&]+)\2/gi,
    (_match: string, prefix: string, quote: string): string => `${prefix}${quote}${REDACTED_VALUE}${quote}`,
  );
  return output;
}

/**
 * 递归脱敏任意 JSON 兼容值：敏感键整值替换为 [REDACTED]，字符串值按常见密钥模式替换，
 * 数组逐项处理，循环引用替换为 '[Circular]' 以保证日志序列化安全。
 */
export function redactSensitive(value: unknown): unknown {
  const seen = new WeakSet<object>();
  const walk = (input: unknown): unknown => {
    if (typeof input === 'string') {
      return redactSensitiveText(input);
    }
    if (input === null || typeof input !== 'object') {
      return input;
    }
    if (input instanceof Date) {
      return new Date(input.getTime());
    }
    if (seen.has(input)) {
      return '[Circular]';
    }
    seen.add(input);
    try {
      if (Array.isArray(input)) {
        return input.map((item: unknown) => walk(item));
      }
      const result: Record<string, unknown> = {};
      for (const [key, item] of Object.entries(input as Record<string, unknown>)) {
        result[key] = isSensitiveKey(key) ? REDACTED_VALUE : walk(item);
      }
      return result;
    } finally {
      seen.delete(input);
    }
  };
  return walk(value);
}

/** 默认重试策略：最多重试 2 次（总尝试 3 次），指数退避 + 抖动。 */
export const DEFAULT_RETRY_POLICY: Readonly<ToolRetryPolicy> = Object.freeze({
  maxRetries: 2,
  baseDelayMs: 200,
  maxDelayMs: 5000,
  backoffFactor: 2,
  jitterRatio: 0.2,
});

/** 工具级重试配置。maxRetries 表示首次尝试之外的重试次数。 */
export interface ToolRetryPolicy {
  maxRetries: number;
  baseDelayMs: number;
  maxDelayMs: number;
  backoffFactor: number;
  /** 抖动比例 0~1：delay * (1 + random(-1,1) * jitterRatio)。 */
  jitterRatio: number;
}

/** 传给工具 handler 的执行上下文。 */
export interface ToolContext {
  runId: string;
  step: number;
  toolCallId: string;
  idempotencyKey: string;
  effect: ToolEffect;
  /** 当前是第几次尝试，从 1 开始。 */
  attempt: number;
  maxAttempts: number;
  /** 单次尝试的超时信号，同时链接外部批次 AbortSignal。 */
  signal: AbortSignal;
  timeoutMs: number;
}

/** 单次工具调用的审批评估结果（风险等级与是否需要人工审批）。 */
export interface ApprovalAssessment {
  /** 本次调用是否需要人工审批。 */
  requiresApproval: boolean;
  /** 本次调用的风险等级：low / medium / high。 */
  riskLevel: ApprovalRiskLevel;
  /** 风险判定原因，随挂起快照与审计持久化。 */
  reason?: string;
}

/**
 * 按副作用等级推导默认风险等级：
 * write_irreversible -> high；write_idempotent 或静态要求审批 -> medium；其余 read -> low。
 */
export function defaultRiskLevel(effect: ToolEffect | null, requiresApproval: boolean): ApprovalRiskLevel {
  if (effect === 'write_irreversible') {
    return 'high';
  }
  if (effect === 'write_idempotent' || requiresApproval) {
    return 'medium';
  }
  return 'low';
}

/** 风险等级全序：low(0) < medium(1) < high(2)，用于 editArgs 二次门禁判断风险是否升级。 */
export function riskRank(level: ApprovalRiskLevel): number {
  switch (level) {
    case 'low':
      return 0;
    case 'medium':
      return 1;
    case 'high':
      return 2;
    default: {
      // 可辨识联合穷尽检查：若未来新增风险等级，此处编译期报错。
      const exhaustive: never = level;
      void exhaustive;
      return 0;
    }
  }
}

/** 工具定义（注册时提供）。TInput 为 zod schema 解析后的输出类型。 */
export interface ToolDefinition<TInput = unknown> {
  name: string;
  description: string;
  effect: ToolEffect;
  /** 参数 schema；解析后的数据会传给 execute。 */
  schema: z.ZodType<TInput>;
  /** 是否要求人工审批；未设置时 write_irreversible 默认为 true，其余为 false。 */
  requiresApproval?: boolean;
  /**
   * 可选：动态审批评估。参数通过 zod 校验后调用，可基于参数内容提升风险等级或要求额外审批。
   * 安全约束：静态 requiresApproval=true 的工具不会被动态评估降级为“无需审批”；
   * editArgs 会重新执行本评估，若风险等级高于挂起快照冻结的等级，则触发二次审批门禁。
   */
  assessApproval?: (args: Record<string, unknown>) => ApprovalAssessment;
  /** 覆盖默认重试策略；write_irreversible 的 maxRetries 会被强制归零。 */
  retry?: Partial<ToolRetryPolicy>;
  /** 单次尝试超时（毫秒）；未设置时使用执行器默认超时。 */
  timeoutMs?: number;
  /**
   * 业务实现。抛出的 ToolExecutionError 会被保留 code/retryable/details；
   * 其他异常会被归一化为 TOOL_EXECUTION_FAILED（识别常见瞬时网络错误为可重试）。
   */
  execute(input: TInput, context: ToolContext): Promise<unknown>;
}

/** 注册表中类型擦除后的工具条目；execute 的入参在 safeParse 后才断言为 TInput。 */
export interface RegisteredTool {
  readonly name: string;
  readonly description: string;
  readonly effect: ToolEffect;
  readonly requiresApproval: boolean;
  readonly schema: z.ZodType<unknown>;
  readonly assessApproval?: (args: Record<string, unknown>) => ApprovalAssessment;
  readonly retry?: Partial<ToolRetryPolicy>;
  readonly timeoutMs?: number;
  execute(input: unknown, context: ToolContext): Promise<unknown>;
}

/** 工具注册/配置错误。 */
export class ToolRegistrationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ToolRegistrationError';
  }
}

/** 业务工具可抛出的结构化错误；retryable=true 时执行器会按策略重试。 */
export class ToolExecutionError extends Error {
  public readonly code: string;
  public readonly retryable: boolean;
  public readonly details?: Record<string, unknown>;

  constructor(
    message: string,
    options: {
      code?: string;
      retryable?: boolean;
      details?: Record<string, unknown>;
      cause?: unknown;
    } = {},
  ) {
    super(message, options.cause === undefined ? undefined : { cause: options.cause });
    this.name = 'ToolExecutionError';
    this.code = options.code ?? 'TOOL_EXECUTION_FAILED';
    this.retryable = options.retryable ?? false;
    if (options.details !== undefined) {
      this.details = options.details;
    }
  }
}

/** 结构化工具错误，写入 tool 消息 JSON 的 error 字段并随结果返回。 */
export interface ToolErrorInfo {
  code: string;
  message: string;
  retryable: boolean;
  details?: Record<string, unknown>;
}

/** 单次工具调用的完整执行结果（含已构造好的 tool 消息）。 */
export interface ToolCallExecutionResult {
  message: ToolMessage;
  ok: boolean;
  cached: boolean;
  /** 是否复用了同一幂等键的并发 in-flight 执行（与缓存命中区分）。 */
  deduplicated: boolean;
  attempts: number;
  idempotencyKey: string;
  effect: ToolEffect | null;
  durationMs: number;
  error?: ToolErrorInfo;
  aborted?: boolean;
}

/** 工具开始事件载荷。 */
export interface ToolCallStartInfo {
  call: ToolCall;
  index: number;
  effect: ToolEffect | null;
  idempotencyKey: string;
  requiresApproval: boolean;
}

/** 工具重试事件载荷。 */
export interface ToolCallRetryInfo {
  call: ToolCall;
  index: number;
  effect: ToolEffect;
  idempotencyKey: string;
  attempt: number;
  nextAttempt: number;
  maxAttempts: number;
  delayMs: number;
  error: ToolErrorInfo;
}

/** 工具完成事件载荷。 */
export interface ToolCallCompleteInfo {
  call: ToolCall;
  index: number;
  effect: ToolEffect | null;
  idempotencyKey: string;
  ok: boolean;
  cached: boolean;
  deduplicated: boolean;
  attempts: number;
  durationMs: number;
  error?: ToolErrorInfo;
  aborted?: boolean;
}

/** 执行器向运行时暴露的生命周期钩子；抛出的异常会被隔离，不影响工具结果。 */
export interface ToolExecutionHooks {
  onStart?: (info: ToolCallStartInfo) => void;
  onRetry?: (info: ToolCallRetryInfo) => void;
  onComplete?: (info: ToolCallCompleteInfo) => void;
}

/** executeBatch 的批次级上下文。 */
export interface ToolBatchContext {
  runId: string;
  step: number;
  /** 批次级取消信号；取消后不再开始新的尝试，等待中的退避立即结束。 */
  signal: AbortSignal;
  hooks?: ToolExecutionHooks;
}

/**
 * 旧版幂等结果缓存接口（仅 get/set 终态结果）。
 * 保持向后兼容：外部仍可注入只实现本接口的缓存，执行器会用进程内租约表适配。
 * 需要跨进程防并发击穿时请改用 IdempotencyLeaseStore。
 */
export interface IdempotencyCache {
  get(key: string): ToolCallExecutionResult | undefined | Promise<ToolCallExecutionResult | undefined>;
  set(key: string, result: ToolCallExecutionResult): void | Promise<void>;
}

/**
 * 幂等记录（状态机载体）：
 * - pending：已被某个执行者占用，持有 leaseToken，leaseExpiresAt 之前其他执行者必须等待；
 *   执行前写入 intentDigest（意图摘要），崩溃后可在租约到期时被安全接管。
 * - succeeded：执行成功，result 为最终结果，后续同键调用直接复用。
 * - failed：执行失败；failureKind='transient' 表示可重试的瞬时失败（默认不固化，下次可重新执行），
 *   failureKind='permanent' 表示不可重试的业务失败（固化 result，后续同键调用直接返回同样失败）。
 */
export interface IdempotencyRecord {
  key: string;
  state: IdempotencyState;
  /** 最近一次状态变更的毫秒时间戳。 */
  updatedAt: number;
  /** pending：当前租约持有者令牌。 */
  leaseToken?: string;
  /** pending：租约到期时间（毫秒时间戳）；过期后允许其他执行者接管。 */
  leaseExpiresAt?: number;
  /** 执行前记录的意图摘要：sha256(canonicalJson({runId, step, toolCallId, toolName, effect, idempotencyKey, argsHash}))。 */
  intentDigest?: string;
  /** succeeded 或 failed(permanent) 时保存的最终结果深拷贝。 */
  result?: ToolCallExecutionResult;
  /** failed 时的错误摘要（已脱敏）。 */
  error?: ToolErrorInfo;
  /** failed 时的失败类型：transient 可重试且不固化；permanent 不可重试业务失败。 */
  failureKind?: IdempotencyFailureKind;
}

/** acquire 的返回：acquired 表示拿到了租约；其余为已存在终态/租约被占用。 */
export type IdempotencyAcquireResult =
  | { status: 'acquired'; record: IdempotencyRecord }
  | { status: 'succeeded'; record: IdempotencyRecord }
  | { status: 'failed_permanent'; record: IdempotencyRecord }
  | { status: 'busy'; record: IdempotencyRecord };

/** acquire 参数：租约令牌、时长、意图摘要与当前时间。 */
export interface IdempotencyAcquireOptions {
  token: string;
  leaseMs: number;
  intentDigest: string;
  /** 毫秒时间戳；由调用方传入便于测试与外部存储统一时钟。 */
  now: number;
}

/**
 * 幂等租约存储接口（外部 Redis/Postgres 幂等表实现本接口即可获得跨进程防击穿）。
 * 约定：acquire / complete / fail / release 必须是原子操作（例如 Redis Lua 或数据库行锁）。
 * - acquire：不存在则创建 pending；pending 未过期返回 busy；pending 已过期允许接管；
 *   succeeded / failed(permanent) 返回对应终态；failed(transient) 视为可重试，重新创建 pending。
 * - complete / fail / release：仅当 token 仍匹配当前 pending 持有者时才生效，返回是否生效。
 */
export interface IdempotencyLeaseStore {
  getRecord(key: string): IdempotencyRecord | undefined | Promise<IdempotencyRecord | undefined>;
  acquire(key: string, options: IdempotencyAcquireOptions): IdempotencyAcquireResult | Promise<IdempotencyAcquireResult>;
  complete(key: string, token: string, result: ToolCallExecutionResult): boolean | Promise<boolean>;
  fail(
    key: string,
    token: string,
    result: ToolCallExecutionResult,
    kind: IdempotencyFailureKind,
  ): boolean | Promise<boolean>;
  release(key: string, token: string): void | Promise<void>;
}

/** 判断注入的缓存是否原生实现了租约状态机。 */
function isLeaseStore(cache: IdempotencyCache | IdempotencyLeaseStore): cache is IdempotencyLeaseStore {
  const candidate = cache as Partial<IdempotencyLeaseStore>;
  return (
    typeof candidate.getRecord === 'function' &&
    typeof candidate.acquire === 'function' &&
    typeof candidate.complete === 'function' &&
    typeof candidate.fail === 'function' &&
    typeof candidate.release === 'function'
  );
}

/** 深拷贝幂等记录，隔离存储内部状态。 */
function cloneIdempotencyRecord(record: IdempotencyRecord): IdempotencyRecord {
  return structuredClone(record);
}

/**
 * 默认进程内幂等缓存：同时实现旧版 IdempotencyCache（get/set）与租约状态机接口。
 * 所有读写均做深拷贝，避免外部修改已缓存结果。
 */
export class InMemoryIdempotencyCache implements IdempotencyCache, IdempotencyLeaseStore {
  private readonly records = new Map<string, IdempotencyRecord>();

  // ── 旧版 IdempotencyCache 兼容方法 ──

  public get(key: string): ToolCallExecutionResult | undefined {
    const record = this.records.get(key);
    if (record === undefined || record.result === undefined) {
      return undefined;
    }
    // 仅终态（成功或永久失败）可被旧接口读取；pending/瞬态失败不视为缓存命中。
    const terminal = record.state === 'succeeded' || (record.state === 'failed' && record.failureKind === 'permanent');
    return terminal ? structuredClone(record.result) : undefined;
  }

  public set(key: string, result: ToolCallExecutionResult): void {
    const now = Date.now();
    const permanentFailure = !result.ok && result.error?.retryable !== true;
    if (result.ok) {
      this.records.set(key, { key, state: 'succeeded', updatedAt: now, result: structuredClone(result) });
    } else if (permanentFailure) {
      this.records.set(key, {
        key,
        state: 'failed',
        updatedAt: now,
        failureKind: 'permanent',
        ...(result.error === undefined ? {} : { error: structuredClone(result.error) }),
        result: structuredClone(result),
      });
    } else {
      // 瞬态失败默认不固化：保留 failed(transient) 状态供观测，但 get 不会命中。
      this.records.set(key, {
        key,
        state: 'failed',
        updatedAt: now,
        failureKind: 'transient',
        ...(result.error === undefined ? {} : { error: structuredClone(result.error) }),
      });
    }
  }

  // ── 租约状态机实现 ──

  public getRecord(key: string): IdempotencyRecord | undefined {
    const record = this.records.get(key);
    return record === undefined ? undefined : cloneIdempotencyRecord(record);
  }

  public acquire(key: string, options: IdempotencyAcquireOptions): IdempotencyAcquireResult {
    const existing = this.records.get(key);
    if (existing !== undefined) {
      if (existing.state === 'succeeded') {
        return { status: 'succeeded', record: cloneIdempotencyRecord(existing) };
      }
      if (existing.state === 'failed' && existing.failureKind === 'permanent') {
        return { status: 'failed_permanent', record: cloneIdempotencyRecord(existing) };
      }
      if (existing.state === 'pending' && (existing.leaseExpiresAt ?? 0) > options.now) {
        // 租约仍有效：其他执行者不得击穿执行副作用。
        return { status: 'busy', record: cloneIdempotencyRecord(existing) };
      }
      // failed(transient) 或租约已过期的 pending：允许重新占用并覆盖为新租约。
    }
    const pending: IdempotencyRecord = {
      key,
      state: 'pending',
      updatedAt: options.now,
      leaseToken: options.token,
      leaseExpiresAt: options.now + options.leaseMs,
      intentDigest: options.intentDigest,
    };
    this.records.set(key, pending);
    return { status: 'acquired', record: cloneIdempotencyRecord(pending) };
  }

  public complete(key: string, token: string, result: ToolCallExecutionResult): boolean {
    const current = this.records.get(key);
    if (current === undefined || current.state !== 'pending' || current.leaseToken !== token) {
      return false;
    }
    this.records.set(key, {
      key,
      state: 'succeeded',
      updatedAt: Date.now(),
      ...(current.intentDigest === undefined ? {} : { intentDigest: current.intentDigest }),
      result: structuredClone(result),
    });
    return true;
  }

  public fail(
    key: string,
    token: string,
    result: ToolCallExecutionResult,
    kind: IdempotencyFailureKind,
  ): boolean {
    const current = this.records.get(key);
    if (current === undefined || current.state !== 'pending' || current.leaseToken !== token) {
      return false;
    }
    this.records.set(key, {
      key,
      state: 'failed',
      updatedAt: Date.now(),
      failureKind: kind,
      ...(current.intentDigest === undefined ? {} : { intentDigest: current.intentDigest }),
      ...(result.error === undefined ? {} : { error: structuredClone(result.error) }),
      // 仅不可重试的业务失败固化结果；瞬态失败不保存 result，下次同键调用会重新执行。
      ...(kind === 'permanent' ? { result: structuredClone(result) } : {}),
    });
    return true;
  }

  public release(key: string, token: string): void {
    const current = this.records.get(key);
    if (current !== undefined && current.state === 'pending' && current.leaseToken === token) {
      this.records.delete(key);
    }
  }

  public size(): number {
    return this.records.size;
  }

  public clear(): void {
    this.records.clear();
  }
}

/**
 * 旧版 IdempotencyCache 适配器：租约在进程内维护，终态结果同步到外部旧缓存。
 * 仅提供单进程防击穿；跨进程请直接注入 IdempotencyLeaseStore。
 */
class LegacyIdempotencyCacheAdapter implements IdempotencyLeaseStore {
  private readonly leases = new InMemoryIdempotencyCache();
  private readonly legacy: IdempotencyCache;

  constructor(legacy: IdempotencyCache) {
    this.legacy = legacy;
  }

  public async getRecord(key: string): Promise<IdempotencyRecord | undefined> {
    const local = this.leases.getRecord(key);
    if (local !== undefined) {
      return local;
    }
    let cached: ToolCallExecutionResult | undefined;
    try {
      cached = await this.legacy.get(key);
    } catch {
      cached = undefined;
    }
    if (cached === undefined) {
      return undefined;
    }
    return {
      key,
      state: cached.ok ? 'succeeded' : 'failed',
      updatedAt: Date.now(),
      result: structuredClone(cached),
      ...(cached.ok ? {} : { failureKind: 'permanent' as const }),
      ...(cached.error === undefined ? {} : { error: structuredClone(cached.error) }),
    };
  }

  public async acquire(key: string, options: IdempotencyAcquireOptions): Promise<IdempotencyAcquireResult> {
    const local = this.leases.getRecord(key);
    if (local === undefined) {
      // 进程内没有记录时先查旧缓存，避免重复执行已缓存结果。
      let cached: ToolCallExecutionResult | undefined;
      try {
        cached = await this.legacy.get(key);
      } catch {
        cached = undefined;
      }
      if (cached !== undefined) {
        // 旧接口只有终态结果：成功视为 succeeded，失败一律按永久失败复用（旧行为即固化失败）。
        return {
          status: cached.ok ? 'succeeded' : 'failed_permanent',
          record: {
            key,
            state: cached.ok ? 'succeeded' : 'failed',
            updatedAt: options.now,
            result: structuredClone(cached),
            ...(cached.error === undefined ? {} : { error: structuredClone(cached.error) }),
            ...(cached.ok ? {} : { failureKind: 'permanent' as const }),
          },
        };
      }
    }
    return this.leases.acquire(key, options);
  }

  public async complete(key: string, token: string, result: ToolCallExecutionResult): Promise<boolean> {
    const changed = this.leases.complete(key, token, result);
    if (changed) {
      try {
        await this.legacy.set(key, structuredClone(result));
      } catch {
        // 旧缓存写失败不影响租约终态；本次结果已返回给调用方。
      }
    }
    return changed;
  }

  public async fail(
    key: string,
    token: string,
    result: ToolCallExecutionResult,
    kind: IdempotencyFailureKind,
  ): Promise<boolean> {
    const changed = this.leases.fail(key, token, result, kind);
    if (changed && kind === 'permanent') {
      try {
        await this.legacy.set(key, structuredClone(result));
      } catch {
        // 同上：写失败仅放弃外部缓存固化。
      }
    }
    return changed;
  }

  public release(key: string, token: string): void {
    this.leases.release(key, token);
  }
}

/** 由调用上下文与参数派生“执行意图摘要”，在执行前写入 pending 记录。 */
export function deriveIntentDigest(params: {
  runId: string;
  step: number;
  toolCallId: string;
  toolName: string;
  effect: ToolEffect | null;
  idempotencyKey: string;
  args: Record<string, unknown>;
}): string {
  return sha256Hex(
    canonicalJson({
      runId: params.runId,
      step: params.step,
      toolCallId: params.toolCallId,
      toolName: params.toolName,
      effect: params.effect,
      idempotencyKey: params.idempotencyKey,
      argsHash: sha256Hex(canonicalJson(params.args)),
    }),
  );
}

/** 判断未知值是否为普通记录对象。 */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** 安全 JSON 序列化；失败时返回调用方提供的兜底字符串。 */
function safeStringify(value: unknown, fallback: string): string {
  try {
    const text = JSON.stringify(value);
    return text ?? fallback;
  } catch {
    return fallback;
  }
}

/** 安全调用上层钩子，隔离其异常，保证可观测性代码不影响工具结果。 */
function safeHook(invoke: (() => void) | undefined): void {
  if (invoke === undefined) {
    return;
  }
  try {
    invoke();
  } catch {
    // 钩子异常仅被忽略：工具执行结果与检查点一致性优先。
  }
}

/** 把 AbortSignal.reason 归一化为 Error。 */
function toAbortError(reason: unknown): Error {
  if (reason instanceof Error) {
    return reason;
  }
  return new Error(reason === undefined ? '操作已中止' : String(reason));
}

/** 等待一个 Promise，但若 signal 先中止则立即 reject；原 Promise 的后续结果会被吸收。 */
function raceWithSignal<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) {
    // 已经中止时也要挂载 catch，避免原 Promise 后续 reject 触发 unhandledRejection。
    promise.catch(() => undefined);
    return Promise.reject(toAbortError(signal.reason));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => {
      reject(toAbortError(signal.reason));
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

/** 可被 AbortSignal 立即打断的睡眠；返回 true 表示正常睡完，false 表示被中止。 */
function sleepWithAbort(ms: number, signal: AbortSignal): Promise<boolean> {
  if (signal.aborted) {
    return Promise.resolve(false);
  }
  return new Promise<boolean>((resolve) => {
    const finish = (completed: boolean): void => {
      clearTimeout(timer);
      signal.removeEventListener('abort', onAbort);
      resolve(completed);
    };
    const onAbort = (): void => {
      finish(false);
    };
    const timer = setTimeout(() => {
      finish(true);
    }, Math.max(0, ms));
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * 由 runId、step、toolCallId 与规范化参数共同派生幂等键。
 * 任何一项变化都会产生不同 key；相同输入在重试、续跑、审批恢复时得到相同 key。
 */
export function deriveIdempotencyKey(
  runId: string,
  step: number,
  toolCallId: string,
  args: Record<string, unknown>,
): string {
  return sha256Hex(canonicalJson({ runId, step, toolCallId, args }));
}

/** 对错误详情做递归脱敏；非对象结果安全降级为空对象，避免泄露原始异常载荷。 */
function redactErrorDetails(details: Record<string, unknown> | undefined): Record<string, unknown> | undefined {
  if (details === undefined) {
    return undefined;
  }
  const redacted = redactSensitive(details);
  return isRecord(redacted) ? redacted : {};
}

/** 识别瞬时错误并归一化为 ToolErrorInfo；错误消息与详情在进入结果/事件前统一脱敏。 */
function classifyThrownError(error: unknown): ToolErrorInfo {
  if (error instanceof ToolExecutionError) {
    const details = redactErrorDetails(error.details);
    return {
      code: error.code,
      message: redactSensitiveText(error.message),
      retryable: error.retryable,
      ...(details === undefined ? {} : { details }),
    };
  }
  const transientCodes = new Set([
    'ECONNRESET',
    'ETIMEDOUT',
    'ECONNREFUSED',
    'EPIPE',
    'EAI_AGAIN',
    'UND_ERR_CONNECT_TIMEOUT',
    'UND_ERR_HEADERS_TIMEOUT',
    'UND_ERR_BODY_TIMEOUT',
  ]);
  if (isRecord(error)) {
    const rawCode = typeof error.code === 'string' ? error.code : undefined;
    const rawName = typeof error.name === 'string' ? error.name : undefined;
    const rawMessage = error.message;
    const message = redactSensitiveText(
      typeof rawMessage === 'string'
        ? rawMessage
        : error instanceof Error
          ? error.message
          : safeStringify(error, '未知工具执行错误'),
    );
    const status =
      typeof error.status === 'number'
        ? error.status
        : typeof error.statusCode === 'number'
          ? error.statusCode
          : undefined;
    const code = rawCode ?? (rawName !== undefined && rawName !== 'Error' ? rawName : 'TOOL_EXECUTION_FAILED');
    const retryable =
      error.retryable === true ||
      transientCodes.has(code) ||
      (status !== undefined && (status === 408 || status === 429 || status >= 500));
    return { code, message, retryable };
  }
  return {
    code: 'TOOL_EXECUTION_FAILED',
    message: redactSensitiveText(typeof error === 'string' ? error : '未知工具执行错误'),
    retryable: false,
  };
}

/** 将 zod 校验问题转换为可 JSON 序列化的详情。 */
function formatZodIssues(error: z.ZodError): Array<{ path: string; code: string; message: string }> {
  return error.issues.map((issue) => ({
    path: issue.path.map((segment) => String(segment)).join('.'),
    code: issue.code,
    message: issue.message,
  }));
}

/** 工具注册表：负责注册、查找、审批策略判定与 LLM 工具描述生成。 */
export class ToolRegistry {
  private readonly tools = new Map<string, RegisteredTool>();

  /** 注册工具；名称重复、为空或 effect 非法时立即抛错，避免运行期才发现配置问题。 */
  public register<TInput>(definition: ToolDefinition<TInput>): this {
    const name = definition.name.trim();
    if (name.length === 0) {
      throw new ToolRegistrationError('工具名称不能为空');
    }
    if (this.tools.has(name)) {
      throw new ToolRegistrationError(`工具 "${name}" 已注册，禁止重复注册`);
    }
    if (!['read', 'write_idempotent', 'write_irreversible'].includes(definition.effect)) {
      throw new ToolRegistrationError(`工具 "${name}" 的 effect 非法：${String(definition.effect)}`);
    }
    if (definition.timeoutMs !== undefined && (!Number.isFinite(definition.timeoutMs) || definition.timeoutMs <= 0)) {
      throw new ToolRegistrationError(`工具 "${name}" 的 timeoutMs 必须是正数`);
    }
    // 关键类型擦除：schema.safeParse 已保证 input 符合 TInput，才允许在 execute 中断言。
    const erased: RegisteredTool = {
      name,
      description: definition.description,
      effect: definition.effect,
      requiresApproval:
        definition.requiresApproval ?? definition.effect === 'write_irreversible',
      schema: definition.schema,
      ...(definition.assessApproval === undefined ? {} : { assessApproval: definition.assessApproval }),
      ...(definition.retry === undefined ? {} : { retry: { ...definition.retry } }),
      ...(definition.timeoutMs === undefined ? {} : { timeoutMs: definition.timeoutMs }),
      execute: (input: unknown, context: ToolContext): Promise<unknown> =>
        definition.execute(input as TInput, context),
    };
    this.tools.set(name, erased);
    return this;
  }

  public unregister(name: string): boolean {
    return this.tools.delete(name);
  }

  public has(name: string): boolean {
    return this.tools.has(name);
  }

  public get(name: string): RegisteredTool | undefined {
    return this.tools.get(name);
  }

  public size(): number {
    return this.tools.size;
  }

  public names(): string[] {
    return [...this.tools.keys()].sort();
  }

  public list(): RegisteredTool[] {
    return this.names()
      .map((name) => this.tools.get(name))
      .filter((tool): tool is RegisteredTool => tool !== undefined);
  }

  /** 未知工具不要求审批：它会直接得到结构化 UNKNOWN_TOOL 错误供模型自愈。 */
  public requiresApproval(name: string): boolean {
    return this.tools.get(name)?.requiresApproval ?? false;
  }

  /**
   * 评估某次具体调用的审批要求与风险等级。
   * - 未知工具返回 undefined（由执行器给出 UNKNOWN_TOOL，不需要审批）；
   * - 静态 requiresApproval=true 的结果不可被动态评估降级；
   * - 动态评估抛错时保守回退到静态策略（默认高一级风险），绝不因评估失败而放行。
   */
  public assessApproval(name: string, args: Record<string, unknown>): ApprovalAssessment | undefined {
    const tool = this.tools.get(name);
    if (tool === undefined) {
      return undefined;
    }
    const fallbackRisk = defaultRiskLevel(tool.effect, tool.requiresApproval);
    const fallbackReason = tool.requiresApproval
      ? `工具 "${name}" 声明需要人工审批（effect=${tool.effect}，默认风险=${fallbackRisk}）`
      : `工具 "${name}" 无需人工审批（effect=${tool.effect}，默认风险=${fallbackRisk}）`;
    if (tool.assessApproval === undefined) {
      return {
        requiresApproval: tool.requiresApproval,
        riskLevel: fallbackRisk,
        reason: fallbackReason,
      };
    }
    try {
      const custom = tool.assessApproval(args);
      const requiresApproval = tool.requiresApproval || custom.requiresApproval;
      const riskLevel =
        riskRank(custom.riskLevel) >= riskRank(fallbackRisk) ? custom.riskLevel : fallbackRisk;
      return {
        requiresApproval,
        riskLevel,
        reason: custom.reason ?? fallbackReason,
      };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      return {
        requiresApproval: true,
        riskLevel: 'high',
        reason: `动态审批评估失败，按最高风险保守处理：${message}`,
      };
    }
  }

  public getSchema(name: string): z.ZodType<unknown> | undefined {
    return this.tools.get(name)?.schema;
  }

  /** 生成传给 LlmAdapter 的工具描述，parameters 为输入方向的 JSON Schema。 */
  public getDescriptors(): ToolDescriptor[] {
    return this.list().map((tool) => ({
      name: tool.name,
      description: tool.description,
      effect: tool.effect,
      requiresApproval: tool.requiresApproval,
      parameters: this.toJsonSchema(tool.schema),
    }));
  }

  /** zod v4 原生 JSON Schema 转换；对转换失败的特殊 schema 退化为宽松对象描述。 */
  private toJsonSchema(schema: z.ZodType<unknown>): Record<string, unknown> {
    try {
      const converted: unknown = z.toJSONSchema(schema, { io: 'input' });
      if (isRecord(converted)) {
        return structuredClone(converted);
      }
    } catch {
      // 含自定义 transform 的 schema 可能无法转换为 JSON Schema，使用宽松兜底。
    }
    return { type: 'object', additionalProperties: true };
  }
}

/** ToolExecutor 构造参数。 */
export interface ToolExecutorOptions {
  registry: ToolRegistry;
  /** executeBatch 的最大并发 worker 数，默认 4。 */
  maxConcurrency?: number;
  /** 单次尝试默认超时（毫秒），默认 30000。 */
  defaultTimeoutMs?: number;
  /** 覆盖 DEFAULT_RETRY_POLICY 的默认字段。 */
  defaultRetryPolicy?: Partial<ToolRetryPolicy>;
  /**
   * 旧版幂等结果缓存；未提供 idempotencyStore 时用于适配租约状态机。
   * 默认使用进程内 InMemoryIdempotencyCache。
   */
  idempotencyCache?: IdempotencyCache;
  /**
   * 可选外部幂等租约存储（Redis/Postgres 等），用于跨进程防并发击穿。
   * 提供时优先于 idempotencyCache。
   */
  idempotencyStore?: IdempotencyLeaseStore;
  /** pending 租约的最短有效期（毫秒），默认 60000；实际按工具超时与重试次数自动放大。 */
  idempotencyLeaseMs?: number;
  /** 遇到其他执行者持有有效租约时最长等待时间（毫秒），默认 30000。 */
  idempotencyWaitMs?: number;
  /** 等待租约时的轮询间隔（毫秒），默认 20。 */
  idempotencyPollMs?: number;
  /** 随机源，用于抖动；默认 Math.random，可在测试中注入确定性函数。 */
  random?: () => number;
}

/** 校验并合并重试策略。 */
function resolveRetryPolicy(
  defaults: Partial<ToolRetryPolicy>,
  toolOverrides: Partial<ToolRetryPolicy> | undefined,
  effect: ToolEffect,
): ToolRetryPolicy {
  const merged: ToolRetryPolicy = {
    maxRetries: toolOverrides?.maxRetries ?? defaults.maxRetries ?? DEFAULT_RETRY_POLICY.maxRetries,
    baseDelayMs: toolOverrides?.baseDelayMs ?? defaults.baseDelayMs ?? DEFAULT_RETRY_POLICY.baseDelayMs,
    maxDelayMs: toolOverrides?.maxDelayMs ?? defaults.maxDelayMs ?? DEFAULT_RETRY_POLICY.maxDelayMs,
    backoffFactor:
      toolOverrides?.backoffFactor ?? defaults.backoffFactor ?? DEFAULT_RETRY_POLICY.backoffFactor,
    jitterRatio: toolOverrides?.jitterRatio ?? defaults.jitterRatio ?? DEFAULT_RETRY_POLICY.jitterRatio,
  };
  const valid =
    Number.isInteger(merged.maxRetries) &&
    merged.maxRetries >= 0 &&
    Number.isFinite(merged.baseDelayMs) &&
    merged.baseDelayMs >= 0 &&
    Number.isFinite(merged.maxDelayMs) &&
    merged.maxDelayMs >= 0 &&
    Number.isFinite(merged.backoffFactor) &&
    merged.backoffFactor >= 1 &&
    Number.isFinite(merged.jitterRatio) &&
    merged.jitterRatio >= 0 &&
    merged.jitterRatio <= 1;
  if (!valid) {
    throw new ToolRegistrationError('重试策略配置非法：请检查 maxRetries/baseDelayMs/maxDelayMs/backoffFactor/jitterRatio');
  }
  // 不可逆写入永远只尝试一次：响应丢失时无法判断副作用是否已发生，自动重试可能造成重复副作用。
  if (effect === 'write_irreversible') {
    merged.maxRetries = 0;
  }
  return merged;
}

/** 计算第 retryNumber 次重试（从 1 开始）的退避毫秒数：指数退避 + 对称抖动。 */
function computeBackoffMs(
  retryNumber: number,
  policy: ToolRetryPolicy,
  random: () => number,
): number {
  const exponential = Math.min(
    policy.maxDelayMs,
    policy.baseDelayMs * Math.pow(policy.backoffFactor, Math.max(0, retryNumber - 1)),
  );
  const sample = Math.min(1, Math.max(0, random()));
  const jittered = exponential * (1 + (sample * 2 - 1) * policy.jitterRatio);
  return Math.max(0, Math.round(jittered));
}

/**
 * 工具安全执行器。
 * 所有公开入口都不会因工具业务失败而 reject；只有编程错误才会以结构化 INTERNAL_TOOL_ERROR 返回。
 */
export class ToolExecutor {
  private readonly registry: ToolRegistry;
  private readonly maxConcurrency: number;
  private readonly defaultTimeoutMs: number;
  private readonly defaultRetryPolicy: Partial<ToolRetryPolicy>;
  /** 幂等租约状态机存储：默认进程内实现，可注入外部原子存储。 */
  private readonly store: IdempotencyLeaseStore;
  private readonly leaseMinMs: number;
  private readonly leaseWaitMs: number;
  private readonly leasePollMs: number;
  private readonly random: () => number;
  /** 同一幂等键的并发执行共享同一个 Promise，避免两个 worker 同时触发副作用。 */
  private readonly inFlight = new Map<string, Promise<ToolCallExecutionResult>>();

  constructor(options: ToolExecutorOptions) {
    this.registry = options.registry;
    const concurrency = options.maxConcurrency ?? 4;
    if (!Number.isInteger(concurrency) || concurrency < 1) {
      throw new RangeError('maxConcurrency 必须是不小于 1 的整数');
    }
    this.maxConcurrency = concurrency;
    const timeout = options.defaultTimeoutMs ?? 30_000;
    if (!Number.isFinite(timeout) || timeout <= 0) {
      throw new RangeError('defaultTimeoutMs 必须是正数');
    }
    this.defaultTimeoutMs = timeout;
    this.defaultRetryPolicy = { ...(options.defaultRetryPolicy ?? {}) };
    if (options.idempotencyStore !== undefined) {
      this.store = options.idempotencyStore;
    } else if (options.idempotencyCache !== undefined) {
      const cache = options.idempotencyCache;
      this.store = isLeaseStore(cache) ? cache : new LegacyIdempotencyCacheAdapter(cache);
    } else {
      this.store = new InMemoryIdempotencyCache();
    }
    const leaseMinMs = options.idempotencyLeaseMs ?? 60_000;
    if (!Number.isFinite(leaseMinMs) || leaseMinMs <= 0) {
      throw new RangeError('idempotencyLeaseMs 必须是正数');
    }
    this.leaseMinMs = leaseMinMs;
    const leaseWaitMs = options.idempotencyWaitMs ?? 30_000;
    if (!Number.isFinite(leaseWaitMs) || leaseWaitMs < 0) {
      throw new RangeError('idempotencyWaitMs 必须是非负数');
    }
    this.leaseWaitMs = leaseWaitMs;
    const leasePollMs = options.idempotencyPollMs ?? 20;
    if (!Number.isFinite(leasePollMs) || leasePollMs <= 0) {
      throw new RangeError('idempotencyPollMs 必须是正数');
    }
    this.leasePollMs = leasePollMs;
    this.random = options.random ?? Math.random;
  }

  /** 注册表只读引用，供运行时查询审批策略。 */
  public getRegistry(): ToolRegistry {
    return this.registry;
  }

  /** 单次调用便捷入口；内部复用 executeBatch，同样遵守并发上限（单个调用即 1）。 */
  public async execute(
    call: ToolCall,
    context: ToolBatchContext,
  ): Promise<ToolCallExecutionResult> {
    const results = await this.executeBatch([call], context);
    const first = results[0];
    if (first === undefined) {
      // executeBatch 对非空输入必然返回等长结果；此分支只用于满足类型收窄。
      throw new Error('工具执行器内部错误：空批次结果');
    }
    return first;
  }

  /**
   * 有界并发执行一批工具调用，返回顺序与输入严格一致。
   * worker 数 = min(maxConcurrency, calls.length)；某个调用失败不会中断其他调用。
   */
  public async executeBatch(
    calls: readonly ToolCall[],
    context: ToolBatchContext,
  ): Promise<ToolCallExecutionResult[]> {
    if (calls.length === 0) {
      return [];
    }
    const results = new Array<ToolCallExecutionResult | undefined>(calls.length);
    let nextIndex = 0;
    const worker = async (): Promise<void> => {
      for (;;) {
        // 关键取消语义：批次级信号一旦中止，立即停止领取新调用。
        // 已领取的调用会由内部重试循环返回 ABORTED；尚未领取的下标在下方统一补齐，
        // 不进入 executeWithHooks，因此不会触发 onStart 或业务 handler。
        if (context.signal.aborted) {
          return;
        }
        // 同步领取下标，Node 单线程事件循环保证不会重复领取。
        const index = nextIndex;
        nextIndex += 1;
        if (index >= calls.length) {
          return;
        }
        const call = calls[index];
        if (call === undefined) {
          return;
        }
        results[index] = await this.executeWithHooks(call, index, context);
      }
    };
    const workerCount = Math.min(this.maxConcurrency, calls.length);
    await Promise.all(Array.from({ length: workerCount }, () => worker()));
    // 使用 Array.from 按下标显式构造结果：results 初始为空槽数组，
    // 直接 results.map 会跳过未被任何 worker 写入的空槽导致返回稀疏数组。
    return Array.from({ length: calls.length }, (_unused, index) => {
      const result = results[index];
      if (result === undefined) {
        // 因取消而未被任何 worker 领取的调用（或理论上不可达的空缺）：
        // 补齐为结构化 ABORTED，保证每个 tool_call 都有对应 tool 消息。
        const call = calls[index] ?? { id: `missing-${index}`, name: 'unknown', args: {} };
        const definition = this.registry.get(call.name);
        let idempotencyKey = '';
        try {
          idempotencyKey = deriveIdempotencyKey(context.runId, context.step, call.id, call.args);
        } catch {
          idempotencyKey = '';
        }
        return this.buildFailureResult({
          call,
          runId: context.runId,
          step: context.step,
          effect: definition?.effect ?? null,
          idempotencyKey,
          error: context.signal.aborted
            ? this.abortedError(context.signal.reason)
            : {
                code: 'INTERNAL_TOOL_ERROR',
                message: '工具执行器未产出结果',
                retryable: false,
              },
          attempts: 0,
          cached: false,
          deduplicated: false,
          durationMs: 0,
          aborted: context.signal.aborted,
        });
      }
      return result;
    });
  }

  /**
   * 单个调用的完整生命周期：派生幂等键 -> 参数校验 -> 幂等缓存/并发去重 -> 重试执行
   * -> 触发 onStart/onRetry/onComplete 钩子。任何分支都返回结构化结果。
   */
  private async executeWithHooks(
    call: ToolCall,
    index: number,
    context: ToolBatchContext,
  ): Promise<ToolCallExecutionResult> {
    const hooks = context.hooks;
    const definition = this.registry.get(call.name);
    const effect = definition?.effect ?? null;
    const requiresApproval = definition?.requiresApproval ?? false;
    const startedAt = Date.now();
    let idempotencyKey = '';
    let result: ToolCallExecutionResult;

    try {
      // 幂等键在参数校验之前确定：即使参数非法，键仍稳定，便于日志关联；
      // 校验失败不会触发副作用，因此不会写入幂等状态机。
      // 调用方可显式传入 idempotencyKey（必须非空）；未提供时由 runId/step/toolCallId/args 自动派生。
      if (call.idempotencyKey !== undefined) {
        idempotencyKey = call.idempotencyKey.trim();
      } else {
        idempotencyKey = deriveIdempotencyKey(context.runId, context.step, call.id, call.args);
      }
      safeHook(() =>
        hooks?.onStart?.({
          call,
          index,
          effect,
          idempotencyKey,
          requiresApproval,
        }),
      );

      if (definition === undefined) {
        result = this.buildFailureResult({
          call,
          runId: context.runId,
          step: context.step,
          effect: null,
          idempotencyKey,
          error: {
            code: 'UNKNOWN_TOOL',
            message: `工具 "${call.name}" 未注册`,
            retryable: false,
            details: {
              availableTools: this.registry.names(),
              suggestion: '请仅调用已注册的工具；检查工具名称拼写后重试。',
            },
          },
          attempts: 0,
          cached: false,
          deduplicated: false,
          durationMs: Date.now() - startedAt,
          aborted: false,
        });
      } else if (definition.effect === 'write_irreversible' && idempotencyKey.length === 0) {
        // 不可逆写入的硬性门禁：没有非空幂等键就无法保证“至多一次”，必须在执行前拒绝。
        result = this.buildFailureResult({
          call,
          runId: context.runId,
          step: context.step,
          effect,
          idempotencyKey,
          error: {
            code: 'MISSING_IDEMPOTENCY_KEY',
            message: `工具 "${call.name}" 是不可逆写入（write_irreversible），必须提供非空幂等键才能执行`,
            retryable: false,
            details: {
              suggestion: '请提供调用方生成的幂等键，或使用默认的 runId/step/toolCallId/args 派生键。',
            },
          },
          attempts: 0,
          cached: false,
          deduplicated: false,
          durationMs: Date.now() - startedAt,
          aborted: false,
        });
      } else {
        const parsed = definition.schema.safeParse(call.args);
        if (!parsed.success) {
          const issues = formatZodIssues(parsed.error);
          const firstMessage = issues[0]?.message ?? '参数不符合 schema';
          result = this.buildFailureResult({
            call,
            runId: context.runId,
            step: context.step,
            effect,
            idempotencyKey,
            error: {
              code: 'INVALID_ARGUMENTS',
              message: `工具 "${call.name}" 参数校验失败：${firstMessage}`,
              retryable: false,
              details: {
                issues,
                suggestion: '请严格按工具参数 schema 修正参数后重新调用。',
              },
            },
            attempts: 0,
            cached: false,
            deduplicated: false,
            durationMs: Date.now() - startedAt,
            aborted: false,
          });
        } else {
          result = await this.executeValidated(
            call,
            definition,
            parsed.data,
            idempotencyKey,
            context,
            index,
            startedAt,
          );
        }
      }
    } catch (error) {
      // 兜底：任何未预期异常（如极端参数导致 canonicalJson 失败）也转换为 tool 消息。
      const info = classifyThrownError(error);
      result = this.buildFailureResult({
        call,
        runId: context.runId,
        step: context.step,
        effect,
        idempotencyKey,
        error: {
          code: info.code === 'TOOL_EXECUTION_FAILED' ? 'INTERNAL_TOOL_ERROR' : info.code,
          message: info.message,
          retryable: false,
          ...(info.details === undefined ? {} : { details: info.details }),
        },
        attempts: 0,
        cached: false,
        deduplicated: false,
        durationMs: Date.now() - startedAt,
        aborted: false,
      });
    }

    safeHook(() =>
      hooks?.onComplete?.({
        call,
        index,
        effect,
        idempotencyKey: result.idempotencyKey,
        ok: result.ok,
        cached: result.cached,
        deduplicated: result.deduplicated,
        attempts: result.attempts,
        durationMs: result.durationMs,
        ...(result.error === undefined ? {} : { error: result.error }),
        ...(result.aborted === undefined ? {} : { aborted: result.aborted }),
      }),
    );
    return result;
  }

  /**
   * 已通过 zod 校验的调用：进程内 in-flight 去重 -> 幂等租约状态机 -> 真正执行。
   * 无论是新执行、终态缓存命中还是并发去重，都不会重复触发业务 handler。
   */
  private async executeValidated(
    call: ToolCall,
    definition: RegisteredTool,
    parsedInput: unknown,
    idempotencyKey: string,
    context: ToolBatchContext,
    index: number,
    startedAt: number,
  ): Promise<ToolCallExecutionResult> {
    // 进程内并发去重：同步检查并登记，先于任何 await，避免两个 worker 同时穿透到外部租约。
    const existing = this.inFlight.get(idempotencyKey);
    if (existing !== undefined) {
      const original = await existing;
      return this.asCachedResult(original, true);
    }

    const execution = this.runIdempotentExecution(
      call,
      definition,
      parsedInput,
      idempotencyKey,
      context,
      index,
      startedAt,
    );
    this.inFlight.set(idempotencyKey, execution);
    try {
      return await execution;
    } finally {
      if (this.inFlight.get(idempotencyKey) === execution) {
        this.inFlight.delete(idempotencyKey);
      }
    }
  }

  /**
   * 幂等状态机驱动的执行流程：
   * 1. 计算意图摘要与租约时长，循环 acquire 直到拿到租约、命中终态或等待超时/中止；
   * 2. 命中 succeeded / failed(permanent) 时直接返回缓存结果（cached=true, durationMs=0）；
   * 3. 持租约执行（含重试循环），随后按结果原子结算：
   *    - ok -> complete（succeeded）
   *    - aborted -> release（释放租约，不固化，恢复后可重试）
   *    - 失败且 error.retryable=true -> fail(transient)（不固化）
   *    - 失败且 error.retryable=false -> fail(permanent)（固化，后续同键直接复用失败）
   */
  private async runIdempotentExecution(
    call: ToolCall,
    definition: RegisteredTool,
    parsedInput: unknown,
    idempotencyKey: string,
    context: ToolBatchContext,
    index: number,
    startedAt: number,
  ): Promise<ToolCallExecutionResult> {
    const policy = resolveRetryPolicy(this.defaultRetryPolicy, definition.retry, definition.effect);
    const maxAttempts = policy.maxRetries + 1;
    const configuredTimeout = definition.timeoutMs ?? this.defaultTimeoutMs;
    const timeoutMs = Math.max(1, Math.floor(configuredTimeout));
    // 租约至少覆盖“所有尝试的超时 + 退避 + 余量”，避免正常长任务被其他执行者误接管；
    // 余量取 min(5000, leaseMinMs)，使测试可配置很短的租约验证过期接管，而默认配置仍有至少 5 秒安全余量。
    const backoffReserve = Math.max(0, maxAttempts - 1) * (policy.maxDelayMs + policy.baseDelayMs);
    const safetyMarginMs = Math.min(5_000, this.leaseMinMs);
    const leaseMs = Math.max(this.leaseMinMs, timeoutMs * maxAttempts + backoffReserve + safetyMarginMs);
    const token = randomUUID();
    const intentDigest = deriveIntentDigest({
      runId: context.runId,
      step: context.step,
      toolCallId: call.id,
      toolName: call.name,
      effect: definition.effect,
      idempotencyKey,
      args: call.args,
    });

    const waitDeadline = Date.now() + this.leaseWaitMs;
    let owned = false;
    let skipLease = false;
    for (;;) {
      let outcome: IdempotencyAcquireResult;
      try {
        outcome = await this.store.acquire(idempotencyKey, {
          token,
          leaseMs,
          intentDigest,
          now: Date.now(),
        });
      } catch (error) {
        // 幂等存储故障：只读工具可降级为无租约执行（重复执行无副作用）；
        // 写入类工具保守拒绝，宁可失败也不冒重复副作用的风险。
        if (definition.effect === 'read') {
          skipLease = true;
          break;
        }
        const reason = error instanceof Error ? error.message : String(error);
        return this.buildFailureResult({
          call,
          runId: context.runId,
          step: context.step,
          effect: definition.effect,
          idempotencyKey,
          error: {
            code: 'IDEMPOTENCY_STORE_UNAVAILABLE',
            message: `无法获取幂等租约，已拒绝执行写入类工具 "${call.name}"：${reason}`,
            retryable: true,
          },
          attempts: 0,
          cached: false,
          deduplicated: false,
          durationMs: Date.now() - startedAt,
          aborted: false,
        });
      }

      if (outcome.status === 'acquired') {
        owned = true;
        break;
      }
      if (outcome.status === 'succeeded' || outcome.status === 'failed_permanent') {
        const cachedResult = outcome.record.result;
        if (cachedResult !== undefined) {
          return this.asCachedResult(cachedResult, false);
        }
        // 终态记录缺少结果（外部存储残缺）：保守拒绝重放，避免重复副作用。
        return this.buildFailureResult({
          call,
          runId: context.runId,
          step: context.step,
          effect: definition.effect,
          idempotencyKey,
          error: {
            code: 'IDEMPOTENCY_RECORD_CORRUPT',
            message: `幂等记录状态为 ${outcome.record.state} 但缺少结果，已拒绝重复执行工具 "${call.name}"`,
            retryable: false,
          },
          attempts: 0,
          cached: false,
          deduplicated: false,
          durationMs: Date.now() - startedAt,
          aborted: false,
        });
      }

      // busy：其他执行者持有未过期租约。尊重取消信号，最多等待 leaseWaitMs。
      if (context.signal.aborted) {
        return this.buildFailureResult({
          call,
          runId: context.runId,
          step: context.step,
          effect: definition.effect,
          idempotencyKey,
          error: this.abortedError(context.signal.reason),
          attempts: 0,
          cached: false,
          deduplicated: false,
          durationMs: Date.now() - startedAt,
          aborted: true,
        });
      }
      if (Date.now() >= waitDeadline) {
        const holder = outcome.record.leaseToken === undefined ? '未知持有者' : '其他执行者';
        return this.buildFailureResult({
          call,
          runId: context.runId,
          step: context.step,
          effect: definition.effect,
          idempotencyKey,
          error: {
            code: 'IDEMPOTENCY_LEASE_TIMEOUT',
            message:
              `等待幂等租约超时（${this.leaseWaitMs}ms）：键 ${idempotencyKey.slice(0, 12)}… 正被${holder}执行，` +
              `租约到期时间 ${String(outcome.record.leaseExpiresAt ?? '未知')}`,
            retryable: true,
          },
          attempts: 0,
          cached: false,
          deduplicated: false,
          durationMs: Date.now() - startedAt,
          aborted: false,
        });
      }
      const slept = await sleepWithAbort(this.leasePollMs, context.signal);
      if (!slept) {
        return this.buildFailureResult({
          call,
          runId: context.runId,
          step: context.step,
          effect: definition.effect,
          idempotencyKey,
          error: this.abortedError(context.signal.reason),
          attempts: 0,
          cached: false,
          deduplicated: false,
          durationMs: Date.now() - startedAt,
          aborted: true,
        });
      }
    }

    let result: ToolCallExecutionResult;
    try {
      result = await this.performWithRetries(
        call,
        definition,
        parsedInput,
        idempotencyKey,
        context,
        index,
        startedAt,
      );
    } catch (error) {
      // performWithRetries 设计上不抛错；若出现极端异常仍转换为结构化结果并释放租约。
      const info = classifyThrownError(error);
      result = this.buildFailureResult({
        call,
        runId: context.runId,
        step: context.step,
        effect: definition.effect,
        idempotencyKey,
        error: { ...info, retryable: false },
        attempts: 0,
        cached: false,
        deduplicated: false,
        durationMs: Date.now() - startedAt,
        aborted: false,
      });
      if (owned) {
        await this.safeReleaseLease(idempotencyKey, token);
      }
      return result;
    }

    if (!owned || skipLease) {
      // 只读工具在幂等存储故障时的降级执行：不写状态机。
      return result;
    }

    if (result.ok) {
      try {
        await this.store.complete(idempotencyKey, token, structuredClone(result));
      } catch {
        // 结算写失败不影响本次结果；最坏情况是租约到期后同键调用重新执行并依赖业务幂等。
      }
      return result;
    }
    if (result.aborted === true) {
      // 中止不是业务失败：释放租约（删除 pending），恢复后同一幂等键可重新执行。
      await this.safeReleaseLease(idempotencyKey, token);
      return result;
    }
    const kind: IdempotencyFailureKind = result.error?.retryable === true ? 'transient' : 'permanent';
    try {
      await this.store.fail(idempotencyKey, token, structuredClone(result), kind);
    } catch {
      // 结算写失败不影响本次结果；瞬态失败本就不固化，永久失败的最坏影响是重复业务拒绝。
    }
    return result;
  }

  /** 释放租约并吞掉存储异常，保证中止路径不额外抛错。 */
  private async safeReleaseLease(idempotencyKey: string, token: string): Promise<void> {
    try {
      await this.store.release(idempotencyKey, token);
    } catch {
      // 释放失败时租约会在 leaseExpiresAt 后自然过期，不影响调用方拿到 ABORTED 结果。
    }
  }

  /** 将原始结果转换为缓存命中/并发去重结果：不改变业务内容，只标记来源与零耗时。 */
  private asCachedResult(
    original: ToolCallExecutionResult,
    deduplicated: boolean,
  ): ToolCallExecutionResult {
    const copy = structuredClone(original);
    const originalDuration = original.durationMs;
    copy.cached = true;
    copy.deduplicated = deduplicated;
    copy.durationMs = 0;
    copy.message.meta = {
      ...(copy.message.meta ?? {}),
      cached: true,
      deduplicated,
      durationMs: 0,
      originalDurationMs: originalDuration,
    };
    return copy;
  }

  /** 带指数退避 + 抖动重试的实际执行循环。 */
  private async performWithRetries(
    call: ToolCall,
    definition: RegisteredTool,
    parsedInput: unknown,
    idempotencyKey: string,
    context: ToolBatchContext,
    index: number,
    startedAt: number,
  ): Promise<ToolCallExecutionResult> {
    const effect = definition.effect;
    const policy = resolveRetryPolicy(this.defaultRetryPolicy, definition.retry, effect);
    const maxAttempts = policy.maxRetries + 1;
    const configuredTimeout = definition.timeoutMs ?? this.defaultTimeoutMs;
    const timeoutMs = Math.max(1, Math.floor(configuredTimeout));
    const parentSignal = context.signal;

    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      // 外部已中止：不再发起新尝试，返回结构化 ABORTED。
      if (parentSignal.aborted) {
        return this.buildFailureResult({
          call,
          runId: context.runId,
          step: context.step,
          effect,
          idempotencyKey,
          error: this.abortedError(parentSignal.reason),
          attempts: attempt - 1,
          cached: false,
          deduplicated: false,
          durationMs: Date.now() - startedAt,
          aborted: true,
        });
      }

      const outcome = await this.runAttempt(
        call,
        definition,
        parsedInput,
        idempotencyKey,
        context,
        attempt,
        maxAttempts,
        timeoutMs,
      );

      if (outcome.ok) {
        return this.buildSuccessResult({
          call,
          runId: context.runId,
          step: context.step,
          effect,
          idempotencyKey,
          output: outcome.value,
          attempts: attempt,
          cached: false,
          deduplicated: false,
          durationMs: Date.now() - startedAt,
          aborted: false,
        });
      }

      // 批次级中止：不重试，直接返回 ABORTED；超时不是批次中止，仍可按策略重试。
      if (outcome.aborted) {
        return this.buildFailureResult({
          call,
          runId: context.runId,
          step: context.step,
          effect,
          idempotencyKey,
          error: this.abortedError(parentSignal.reason),
          attempts: attempt,
          cached: false,
          deduplicated: false,
          durationMs: Date.now() - startedAt,
          aborted: true,
        });
      }

      const error = outcome.error;
      if (attempt < maxAttempts && error.retryable) {
        const delayMs = computeBackoffMs(attempt, policy, this.random);
        safeHook(() =>
          context.hooks?.onRetry?.({
            call,
            index,
            effect,
            idempotencyKey,
            attempt,
            nextAttempt: attempt + 1,
            maxAttempts,
            delayMs,
            error,
          }),
        );
        const slept = await sleepWithAbort(delayMs, parentSignal);
        if (!slept) {
          return this.buildFailureResult({
            call,
            runId: context.runId,
            step: context.step,
            effect,
            idempotencyKey,
            error: this.abortedError(parentSignal.reason),
            attempts: attempt,
            cached: false,
            deduplicated: false,
            durationMs: Date.now() - startedAt,
            aborted: true,
          });
        }
        continue;
      }

      return this.buildFailureResult({
        call,
        runId: context.runId,
        step: context.step,
        effect,
        idempotencyKey,
        error,
        attempts: attempt,
        cached: false,
        deduplicated: false,
        durationMs: Date.now() - startedAt,
        aborted: false,
      });
    }

    // for 循环最多执行 maxAttempts 次且最后一次必然 return；此处仅为类型完整性兜底。
    return this.buildFailureResult({
      call,
      runId: context.runId,
      step: context.step,
      effect,
      idempotencyKey,
      error: { code: 'TOOL_EXECUTION_FAILED', message: '工具重试循环异常结束', retryable: false },
      attempts: maxAttempts,
      cached: false,
      deduplicated: false,
      durationMs: Date.now() - startedAt,
      aborted: false,
    });
  }

  /** 单次尝试：独立 AbortController 同时承载单次超时与父级取消。 */
  private async runAttempt(
    call: ToolCall,
    definition: RegisteredTool,
    parsedInput: unknown,
    idempotencyKey: string,
    context: ToolBatchContext,
    attempt: number,
    maxAttempts: number,
    timeoutMs: number,
  ): Promise<
    | { ok: true; value: unknown }
    | { ok: false; error: ToolErrorInfo; aborted: false }
    | { ok: false; aborted: true }
  > {
    const parentSignal = context.signal;
    const attemptController = new AbortController();
    let timedOut = false;
    const onParentAbort = (): void => {
      attemptController.abort(parentSignal.reason);
    };
    if (parentSignal.aborted) {
      return { ok: false, aborted: true };
    }
    parentSignal.addEventListener('abort', onParentAbort, { once: true });
    const timer = setTimeout(() => {
      timedOut = true;
      attemptController.abort(new Error(`工具 "${call.name}" 执行超时（${timeoutMs}ms）`));
    }, timeoutMs);

    const toolContext: ToolContext = {
      runId: context.runId,
      step: context.step,
      toolCallId: call.id,
      idempotencyKey,
      effect: definition.effect,
      attempt,
      maxAttempts,
      signal: attemptController.signal,
      timeoutMs,
    };

    try {
      // 使用 Promise.resolve().then 把同步 throw 也转为 rejected Promise，统一处理。
      const execution = Promise.resolve().then(() => definition.execute(parsedInput, toolContext));
      const value = await raceWithSignal(execution, attemptController.signal);
      return { ok: true, value };
    } catch (error) {
      if (parentSignal.aborted) {
        return { ok: false, aborted: true };
      }
      if (timedOut) {
        return {
          ok: false,
          aborted: false,
          error: {
            code: 'TOOL_TIMEOUT',
            message: `工具 "${call.name}" 第 ${attempt}/${maxAttempts} 次尝试超时（${timeoutMs}ms）`,
            retryable: true,
          },
        };
      }
      return { ok: false, aborted: false, error: classifyThrownError(error) };
    } finally {
      clearTimeout(timer);
      parentSignal.removeEventListener('abort', onParentAbort);
    }
  }

  /** 构造结构化中止错误。 */
  private abortedError(reason: unknown): ToolErrorInfo {
    const error = toAbortError(reason);
    return {
      code: 'ABORTED',
      message: `工具调用已中止：${error.message}`,
      retryable: false,
    };
  }

  /** 构造失败结果与对应 tool 消息。 */
  private buildFailureResult(params: {
    call: ToolCall;
    runId: string;
    step: number;
    effect: ToolEffect | null;
    idempotencyKey: string;
    error: ToolErrorInfo;
    attempts: number;
    cached: boolean;
    deduplicated: boolean;
    durationMs: number;
    aborted: boolean;
  }): ToolCallExecutionResult {
    // 统一脱敏：错误消息按 Bearer/sk-/key=value 模式替换，details 递归按键名与模式脱敏。
    const safeDetails = redactErrorDetails(params.error.details);
    const safeError: ToolErrorInfo = {
      code: params.error.code,
      message: redactSensitiveText(params.error.message),
      retryable: params.error.retryable,
      ...(safeDetails === undefined ? {} : { details: safeDetails }),
    };
    const errorPayload: Record<string, unknown> = {
      ok: false,
      tool: params.call.name,
      error: {
        code: safeError.code,
        message: safeError.message,
        retryable: safeError.retryable,
        ...(safeError.details === undefined ? {} : { details: safeError.details }),
      },
    };
    const content = safeStringify(
      errorPayload,
      JSON.stringify({
        ok: false,
        tool: params.call.name,
        error: { code: safeError.code, message: safeError.message, retryable: safeError.retryable },
      }),
    );
    const message = this.buildToolMessage({
      ...params,
      content,
      isError: true,
      error: safeError,
    });
    return {
      message,
      ok: false,
      cached: params.cached,
      deduplicated: params.deduplicated,
      attempts: params.attempts,
      idempotencyKey: params.idempotencyKey,
      effect: params.effect,
      durationMs: params.durationMs,
      error: safeError,
      ...(params.aborted ? { aborted: true } : {}),
    };
  }

  /** 构造成功结果；输出不可 JSON 序列化时降级为结构化失败。 */
  private buildSuccessResult(params: {
    call: ToolCall;
    runId: string;
    step: number;
    effect: ToolEffect;
    idempotencyKey: string;
    output: unknown;
    attempts: number;
    cached: boolean;
    deduplicated: boolean;
    durationMs: number;
    aborted: boolean;
  }): ToolCallExecutionResult {
    let content: string;
    try {
      // 工具输出在写入 tool 消息/幂等缓存前递归脱敏：敏感键整值遮蔽，字符串值按密钥模式替换。
      // 幂等键早在参数校验前由原始入参派生，因此脱敏不会影响幂等键稳定性。
      const payload = {
        ok: true,
        tool: params.call.name,
        output: params.output === undefined ? null : redactSensitive(params.output),
      };
      const serialized = JSON.stringify(payload);
      if (serialized === undefined) {
        throw new TypeError('JSON.stringify 返回 undefined');
      }
      content = serialized;
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      return this.buildFailureResult({
        call: params.call,
        runId: params.runId,
        step: params.step,
        effect: params.effect,
        idempotencyKey: params.idempotencyKey,
        error: {
          code: 'RESULT_NOT_SERIALIZABLE',
          message: `工具 "${params.call.name}" 的返回值无法序列化为 JSON：${reason}`,
          retryable: false,
        },
        attempts: params.attempts,
        cached: params.cached,
        deduplicated: params.deduplicated,
        durationMs: params.durationMs,
        aborted: params.aborted,
      });
    }
    const message = this.buildToolMessage({
      ...params,
      content,
      isError: false,
    });
    return {
      message,
      ok: true,
      cached: params.cached,
      deduplicated: params.deduplicated,
      attempts: params.attempts,
      idempotencyKey: params.idempotencyKey,
      effect: params.effect,
      durationMs: params.durationMs,
    };
  }

  /** 构造 tool 消息及统一 meta（runId、step、toolCallId、幂等键、尝试次数等）。 */
  private buildToolMessage(params: {
    call: ToolCall;
    runId: string;
    step: number;
    effect: ToolEffect | null;
    idempotencyKey: string;
    content: string;
    isError: boolean;
    attempts: number;
    cached: boolean;
    deduplicated: boolean;
    durationMs: number;
    aborted: boolean;
    error?: ToolErrorInfo;
  }): ToolMessage {
    const meta: MessageMeta = {
      runId: params.runId,
      step: params.step,
      toolCallId: params.call.id,
      toolName: params.call.name,
      effect: params.effect ?? 'unknown',
      idempotencyKey: params.idempotencyKey,
      attempts: params.attempts,
      cached: params.cached,
      deduplicated: params.deduplicated,
      durationMs: params.durationMs,
      aborted: params.aborted,
      ...(params.error === undefined
        ? {}
        : { errorCode: params.error.code, retryable: params.error.retryable }),
    };
    return {
      role: 'tool',
      toolCallId: params.call.id,
      toolName: params.call.name,
      content: params.content,
      isError: params.isError,
      meta,
    };
  }
}

/** 工具消息可附加审批审计的辅助函数（供运行时在合并审批信息时复用类型）。 */
export function attachApprovalAudit(message: ToolMessage, audit: ApprovalAudit): ToolMessage {
  return {
    ...message,
    meta: {
      ...(message.meta ?? {}),
      approval: structuredClone(audit),
      approved: audit.action === 'approve' || audit.action === 'editArgs',
    },
  };
}
