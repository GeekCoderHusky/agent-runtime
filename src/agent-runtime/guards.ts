/**
 * 预算守卫与循环检测器。
 *
 * - BudgetGuard 是无状态检查器：软上限返回提醒，硬上限返回强制终止信号。
 * - LoopDetector 是有状态检测器：同时检测“连续相同工具调用签名”与
 *   “连续相同错误签名”，达到阈值时返回熔断结论与给模型的纠错建议。
 */

import { createHash } from 'node:crypto';
import type {
  BudgetCheckResult,
  BudgetLimit,
  BudgetPolicy,
  BudgetSnapshot,
  BudgetViolation,
  LoopDetectorSnapshot,
  Usage,
} from './types.js';

/** 默认预算策略：适合演示与中等规模任务，生产可按业务覆盖任意字段。 */
export const DEFAULT_BUDGET_POLICY: Readonly<BudgetPolicy> = Object.freeze({
  maxSteps: 20,
  maxTotalTokens: 100_000,
  softTotalTokens: 80_000,
  maxCostUsd: 5,
  softCostUsd: 4,
  maxToolCalls: 50,
  maxWallTimeMs: 300_000,
});

/** 生成全零 Usage 的新对象（避免共享可变引用）。 */
export function zeroUsage(): Usage {
  return { promptTokens: 0, completionTokens: 0, totalTokens: 0, costUsd: 0, cachedTokens: 0 };
}

/** 不可变累加两份 Usage；费用与缓存 Token 仅在任一侧有定义时累加。 */
export function addUsage(left: Usage, right: Usage): Usage {
  const result: Usage = {
    promptTokens: left.promptTokens + right.promptTokens,
    completionTokens: left.completionTokens + right.completionTokens,
    totalTokens: left.totalTokens + right.totalTokens,
  };
  if (left.costUsd !== undefined || right.costUsd !== undefined) {
    result.costUsd = (left.costUsd ?? 0) + (right.costUsd ?? 0);
  }
  if (left.cachedTokens !== undefined || right.cachedTokens !== undefined) {
    result.cachedTokens = (left.cachedTokens ?? 0) + (right.cachedTokens ?? 0);
  }
  // 只要任一侧包含异常/流式中断时的保守兜底估算，累计结果即标记为 fallback，便于上层审计。
  if (left.fallback === true || right.fallback === true) {
    result.fallback = true;
    const reason = right.fallbackReason ?? left.fallbackReason;
    if (reason !== undefined) {
      result.fallbackReason = reason;
    }
  }
  return result;
}

/** 校验并规范化正数下界；用于预算解析，错误在启动前尽早暴露。 */
function normalizeInteger(
  value: number | undefined,
  fallback: number,
  name: string,
  minimum: number,
): number {
  const resolved = value ?? fallback;
  if (!Number.isFinite(resolved) || !Number.isInteger(resolved) || resolved < minimum) {
    throw new RangeError(`${name} 必须是不小于 ${minimum} 的整数，实际为 ${String(resolved)}`);
  }
  return resolved;
}

/** 校验可选的非负有限数值（费用预算）。 */
function normalizeOptionalNumber(
  value: number | undefined,
  name: string,
  minimum: number,
): number | undefined {
  if (value === undefined) {
    return undefined;
  }
  if (!Number.isFinite(value) || value < minimum) {
    throw new RangeError(`${name} 必须是不小于 ${minimum} 的有限数值，实际为 ${String(value)}`);
  }
  return value;
}

/**
 * 将部分预算与默认策略合并为完整可执行策略。
 * 软上限缺省为硬上限的 80%，并被钳制到不超过硬上限；
 * 费用硬上限缺省取默认策略值（5 USD）。
 */
export function resolveBudgetPolicy(partial: Partial<BudgetPolicy> = {}): BudgetPolicy {
  const maxSteps = normalizeInteger(
    partial.maxSteps,
    DEFAULT_BUDGET_POLICY.maxSteps,
    'maxSteps',
    1,
  );
  const maxTotalTokens = normalizeInteger(
    partial.maxTotalTokens,
    DEFAULT_BUDGET_POLICY.maxTotalTokens,
    'maxTotalTokens',
    1,
  );
  const defaultSoftTokens = Math.floor(maxTotalTokens * 0.8);
  const rawSoftTokens = normalizeInteger(
    partial.softTotalTokens,
    defaultSoftTokens,
    'softTotalTokens',
    0,
  );
  const softTotalTokens = Math.min(rawSoftTokens, maxTotalTokens);

  const maxCostUsd = normalizeOptionalNumber(
    partial.maxCostUsd ?? DEFAULT_BUDGET_POLICY.maxCostUsd,
    'maxCostUsd',
    0,
  );
  let softCostUsd: number | undefined;
  if (maxCostUsd !== undefined) {
    const defaultSoftCost = maxCostUsd * 0.8;
    const rawSoftCost = normalizeOptionalNumber(partial.softCostUsd, 'softCostUsd', 0);
    softCostUsd = Math.min(rawSoftCost ?? defaultSoftCost, maxCostUsd);
  }

  const maxToolCalls =
    partial.maxToolCalls === undefined
      ? DEFAULT_BUDGET_POLICY.maxToolCalls
      : normalizeInteger(partial.maxToolCalls, 0, 'maxToolCalls', 0);
  const maxWallTimeMs =
    partial.maxWallTimeMs === undefined
      ? DEFAULT_BUDGET_POLICY.maxWallTimeMs
      : normalizeInteger(partial.maxWallTimeMs, 0, 'maxWallTimeMs', 0);

  const resolved: BudgetPolicy = {
    maxSteps,
    maxTotalTokens,
    softTotalTokens,
    ...(maxToolCalls === undefined ? {} : { maxToolCalls }),
    ...(maxWallTimeMs === undefined ? {} : { maxWallTimeMs }),
  };
  if (maxCostUsd !== undefined) {
    resolved.maxCostUsd = maxCostUsd;
    if (softCostUsd !== undefined) {
      resolved.softCostUsd = softCostUsd;
    }
  }
  return resolved;
}

/** 已知预算限制维度集合；用于在构造命中记录时做防御性校验。 */
const BUDGET_LIMIT_NAMES: ReadonlySet<string> = new Set([
  'steps',
  'total_tokens',
  'cost_usd',
  'tool_calls',
  'wall_time_ms',
]);

/** 防御性校验预算维度，返回原值。 */
function toBudgetLimit(limit: BudgetLimit): BudgetLimit {
  if (!BUDGET_LIMIT_NAMES.has(limit)) {
    throw new TypeError(`未知预算限制维度：${String(limit)}`);
  }
  return limit;
}

/**
 * 预算守卫。
 * 调用方负责传入正确的口径：检查“是否允许再调用一次 LLM”时 steps 应传 steps+1；
 * 检查“是否允许调度本批工具”时 toolCalls 应传已结算数 + 本批数量。
 */
export class BudgetGuard {
  public readonly policy: BudgetPolicy;

  constructor(policy: BudgetPolicy) {
    // 复制一份，避免调用方后续修改策略对象影响正在进行的检查。
    this.policy = { ...policy };
  }

  public check(snapshot: BudgetSnapshot): BudgetCheckResult {
    const violations: BudgetViolation[] = [];
    const policy = this.policy;
    const usage = snapshot.usage;

    /** 注册一条硬上限命中记录。 */
    const addHard = (limit: BudgetLimit, actual: number, limitValue: number, message: string): void => {
      violations.push({ limit: toBudgetLimit(limit), severity: 'hard', message, actual, limitValue });
    };
    /** 注册一条软上限命中记录。 */
    const addSoft = (limit: BudgetLimit, actual: number, limitValue: number, message: string): void => {
      violations.push({ limit: toBudgetLimit(limit), severity: 'soft', message, actual, limitValue });
    };

    // 1. 步数硬上限：允许等于上限，只有超过才熔断。
    if (snapshot.steps > policy.maxSteps) {
      addHard(
        'steps',
        snapshot.steps,
        policy.maxSteps,
        `LLM 步数 ${snapshot.steps} 将超过上限 ${policy.maxSteps}`,
      );
    }

    // 2. 工具调用次数硬上限。
    if (policy.maxToolCalls !== undefined && snapshot.toolCalls > policy.maxToolCalls) {
      addHard(
        'tool_calls',
        snapshot.toolCalls,
        policy.maxToolCalls,
        `工具调用数 ${snapshot.toolCalls} 将超过上限 ${policy.maxToolCalls}`,
      );
    }

    // 3. 墙钟时间硬上限：达到上限即视为耗尽，避免剩余 0ms 仍发起新请求。
    if (policy.maxWallTimeMs !== undefined && snapshot.elapsedMs >= policy.maxWallTimeMs) {
      addHard(
        'wall_time_ms',
        snapshot.elapsedMs,
        policy.maxWallTimeMs,
        `累计执行时间 ${snapshot.elapsedMs}ms 已达到上限 ${policy.maxWallTimeMs}ms`,
      );
    }

    // 4. Token：先判硬上限；未越过硬上限才检查软上限，避免同一维度同时报软硬两条。
    if (usage.totalTokens > policy.maxTotalTokens) {
      addHard(
        'total_tokens',
        usage.totalTokens,
        policy.maxTotalTokens,
        `累计 Token ${usage.totalTokens} 超过硬上限 ${policy.maxTotalTokens}`,
      );
    } else if (
      policy.softTotalTokens !== undefined &&
      usage.totalTokens >= policy.softTotalTokens
    ) {
      addSoft(
        'total_tokens',
        usage.totalTokens,
        policy.softTotalTokens,
        `累计 Token ${usage.totalTokens} 已达到软上限 ${policy.softTotalTokens}（硬上限 ${policy.maxTotalTokens}）`,
      );
    }

    // 5. 费用：仅当调用方提供了 costUsd 且策略设置了 maxCostUsd 时生效。
    if (policy.maxCostUsd !== undefined && usage.costUsd !== undefined) {
      if (usage.costUsd > policy.maxCostUsd) {
        addHard(
          'cost_usd',
          usage.costUsd,
          policy.maxCostUsd,
          `累计费用 $${usage.costUsd.toFixed(4)} 超过硬上限 $${policy.maxCostUsd.toFixed(4)}`,
        );
      } else if (policy.softCostUsd !== undefined && usage.costUsd >= policy.softCostUsd) {
        addSoft(
          'cost_usd',
          usage.costUsd,
          policy.softCostUsd,
          `累计费用 $${usage.costUsd.toFixed(4)} 已达到软上限 $${policy.softCostUsd.toFixed(4)}（硬上限 $${policy.maxCostUsd.toFixed(4)}）`,
        );
      }
    }

    const warnings = violations.filter((item) => item.severity === 'soft');
    const hasHard = violations.some((item) => item.severity === 'hard');
    return {
      verdict: hasHard ? 'hard_limit' : warnings.length > 0 ? 'soft_limit' : 'ok',
      warnings,
      violations,
    };
  }
}

/** 计算字符串的 sha256 十六进制摘要（小写）。 */
export function sha256Hex(input: string): string {
  return createHash('sha256').update(input, 'utf8').digest('hex');
}

/**
 * 将未知值稳定序列化为规范化 JSON：
 * - 对象键按字典序排序，保证 {a:1,b:2} 与 {b:2,a:1} 得到相同结果；
 * - 数组保持顺序；undefined/函数/Symbol 在对象中按 JSON 语义省略，在数组中转为 null；
 * - 非有限数字转为 null；bigint 抛错，避免隐式精度丢失；
 * - 循环引用抛 TypeError，防止无限递归。
 */
export function canonicalJson(value: unknown): string {
  const stack = new WeakSet<object>();

  const normalize = (input: unknown): string | undefined => {
    if (input === null) {
      return 'null';
    }
    if (typeof input === 'string') {
      return JSON.stringify(input);
    }
    if (typeof input === 'number') {
      return Number.isFinite(input) ? JSON.stringify(input) : 'null';
    }
    if (typeof input === 'boolean') {
      return input ? 'true' : 'false';
    }
    if (typeof input === 'bigint') {
      throw new TypeError('canonicalJson 不支持 bigint，请先显式转换为字符串');
    }
    if (typeof input === 'undefined' || typeof input === 'function' || typeof input === 'symbol') {
      return undefined;
    }
    if (input instanceof Date) {
      return JSON.stringify(input.toISOString());
    }
    if (Array.isArray(input)) {
      if (stack.has(input)) {
        throw new TypeError('canonicalJson 检测到循环引用');
      }
      stack.add(input);
      try {
        const parts = input.map((item) => normalize(item) ?? 'null');
        return `[${parts.join(',')}]`;
      } finally {
        stack.delete(input);
      }
    }
    if (typeof input === 'object') {
      if (stack.has(input)) {
        throw new TypeError('canonicalJson 检测到循环引用');
      }
      stack.add(input);
      try {
        const record = input as Record<string, unknown>;
        const keys = Object.keys(record).sort();
        const parts: string[] = [];
        for (const key of keys) {
          const normalized = normalize(record[key]);
          if (normalized !== undefined) {
            parts.push(`${JSON.stringify(key)}:${normalized}`);
          }
        }
        return `{${parts.join(',')}}`;
      } finally {
        stack.delete(input);
      }
    }
    throw new TypeError(`canonicalJson 不支持的类型：${typeof input}`);
  };

  return normalize(value) ?? 'null';
}

/** 计算任意 JSON 兼容值的规范化 sha256 哈希。 */
export function canonicalHash(value: unknown): string {
  return sha256Hex(canonicalJson(value));
}

/** 循环检测阈值配置。 */
export interface LoopDetectorOptions {
  /** 连续相同 (toolName, canonicalArgsHash) 的熔断阈值，默认 3。 */
  maxRepeatedCalls?: number;
  /** 连续相同错误签名的熔断阈值，默认 3。 */
  maxRepeatedErrors?: number;
}

/** 循环检测结果：未熔断时返回当前连续计数，熔断时附带纠错建议。 */
export type LoopDetectionResult =
  | {
      looped: false;
      toolSignature: string;
      repeatCount: number;
      errorRepeatCount: number;
    }
  | {
      looped: true;
      kind: 'repeated_tool_call' | 'repeated_error';
      toolSignature: string;
      errorSignature: string | null;
      count: number;
      threshold: number;
      /** 面向日志/调用方的中文说明。 */
      message: string;
      /** 面向模型或上层的纠错建议。 */
      suggestion: string;
    };

/** 工具错误的结构化签名输入。 */
export interface LoopErrorInfo {
  code: string;
  message: string;
}

/** 规范化工具报错文本：压缩空白、替换 UUID 与数字，保留稳定的错误模式。 */
function normalizeErrorText(text: string): string {
  return text
    .trim()
    .toLowerCase()
    .replace(/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/gi, '<uuid>')
    .replace(/\b\d+(?:\.\d+)?\b/g, '<n>')
    .replace(/\s+/g, ' ')
    .slice(0, 500);
}

/** 由工具名、错误码与规范化错误文本派生稳定错误签名。 */
export function deriveErrorSignature(toolName: string, error: LoopErrorInfo): string {
  const material = `${toolName}|${error.code.trim().toLowerCase()}|${normalizeErrorText(error.message)}`;
  return sha256Hex(material).slice(0, 24);
}

/** 从快照读取阈值，保证是 >=2 的整数。 */
function resolveThreshold(value: number | undefined, fallback: number, name: string): number {
  const resolved = value ?? fallback;
  if (!Number.isInteger(resolved) || resolved < 2) {
    throw new RangeError(`${name} 必须是不小于 2 的整数，实际为 ${String(resolved)}`);
  }
  return resolved;
}

/**
 * 循环检测器。
 *
 * 工具签名 = hash(toolName, canonical(args))。
 * 错误签名 = hash(toolName, error.code, normalized(error.message))。
 * 两种计数相互独立：一次成功结果会清零连续错误计数，但不会影响连续调用计数；
 * 连续调用计数只在出现不同工具签名时清零。
 */
export class LoopDetector {
  private readonly maxRepeatedCalls: number;
  private readonly maxRepeatedErrors: number;
  private lastToolSignature: string | null = null;
  private consecutiveToolCount = 0;
  private lastErrorSignature: string | null = null;
  private consecutiveErrorCount = 0;

  constructor(options: LoopDetectorOptions = {}, snapshot?: LoopDetectorSnapshot) {
    this.maxRepeatedCalls = resolveThreshold(options.maxRepeatedCalls, 3, 'maxRepeatedCalls');
    this.maxRepeatedErrors = resolveThreshold(options.maxRepeatedErrors, 3, 'maxRepeatedErrors');
    if (snapshot !== undefined) {
      this.restore(snapshot);
    }
  }

  /** 导出可序列化快照，运行时在每次落盘前写入检查点。 */
  public snapshot(): LoopDetectorSnapshot {
    return {
      lastToolSignature: this.lastToolSignature,
      consecutiveToolCount: this.consecutiveToolCount,
      lastErrorSignature: this.lastErrorSignature,
      consecutiveErrorCount: this.consecutiveErrorCount,
    };
  }

  /** 从检查点快照恢复；对损坏计数做保守归一化，避免负值导致漏检。 */
  public restore(snapshot: LoopDetectorSnapshot): void {
    this.lastToolSignature = snapshot.lastToolSignature;
    this.consecutiveToolCount =
      Number.isInteger(snapshot.consecutiveToolCount) && snapshot.consecutiveToolCount >= 0
        ? snapshot.consecutiveToolCount
        : 0;
    if (this.lastToolSignature === null) {
      this.consecutiveToolCount = 0;
    }
    this.lastErrorSignature = snapshot.lastErrorSignature;
    this.consecutiveErrorCount =
      Number.isInteger(snapshot.consecutiveErrorCount) && snapshot.consecutiveErrorCount >= 0
        ? snapshot.consecutiveErrorCount
        : 0;
    if (this.lastErrorSignature === null) {
      this.consecutiveErrorCount = 0;
    }
  }

  /** 清空全部连续计数。 */
  public reset(): void {
    this.lastToolSignature = null;
    this.consecutiveToolCount = 0;
    this.lastErrorSignature = null;
    this.consecutiveErrorCount = 0;
  }

  /**
   * 在工具真正执行前登记一次调用签名。
   * 连续相同签名达到 maxRepeatedCalls 时返回熔断结论，调用方不得再调度该调用。
   */
  public recordToolCall(toolName: string, args: Record<string, unknown>): LoopDetectionResult {
    // 将工具名与规范化参数一起哈希，避免不同工具碰巧同参被误判。
    const signature = canonicalHash({ toolName, args });
    if (signature === this.lastToolSignature) {
      this.consecutiveToolCount += 1;
    } else {
      this.lastToolSignature = signature;
      this.consecutiveToolCount = 1;
    }
    if (this.consecutiveToolCount >= this.maxRepeatedCalls) {
      const canonicalArgsDigest = canonicalHash(args).slice(0, 12);
      return {
        looped: true,
        kind: 'repeated_tool_call',
        toolSignature: signature,
        errorSignature: null,
        count: this.consecutiveToolCount,
        threshold: this.maxRepeatedCalls,
        message:
          `检测到重复工具调用：工具 "${toolName}"（参数摘要 ${canonicalArgsDigest}）` +
          `已连续以完全相同的参数被调用 ${this.consecutiveToolCount} 次。`,
        suggestion:
          `停止再次调用 "${toolName}" 且参数不变。请检查上一次工具结果，修改参数、改用其他工具，` +
          '或直接基于已获得的信息给出最终回答。',
      };
    }
    return {
      looped: false,
      toolSignature: signature,
      repeatCount: this.consecutiveToolCount,
      errorRepeatCount: this.consecutiveErrorCount,
    };
  }

  /**
   * 在工具结果产生后登记成功/失败。
   * - 成功：清零连续错误计数；
   * - 失败：按 (toolName, error.code, 规范化 message) 累计连续错误，达到阈值即熔断。
   */
  public recordToolResult(
    toolName: string,
    args: Record<string, unknown>,
    isError: boolean,
    error?: LoopErrorInfo,
  ): LoopDetectionResult {
    const toolSignature = canonicalHash({ toolName, args });
    if (!isError) {
      this.lastErrorSignature = null;
      this.consecutiveErrorCount = 0;
      return {
        looped: false,
        toolSignature,
        repeatCount: this.consecutiveToolCount,
        errorRepeatCount: 0,
      };
    }
    const errorInfo: LoopErrorInfo = error ?? { code: 'TOOL_ERROR', message: 'unknown error' };
    const signature = deriveErrorSignature(toolName, errorInfo);
    if (signature === this.lastErrorSignature) {
      this.consecutiveErrorCount += 1;
    } else {
      this.lastErrorSignature = signature;
      this.consecutiveErrorCount = 1;
    }
    if (this.consecutiveErrorCount >= this.maxRepeatedErrors) {
      return {
        looped: true,
        kind: 'repeated_error',
        toolSignature,
        errorSignature: signature,
        count: this.consecutiveErrorCount,
        threshold: this.maxRepeatedErrors,
        message:
          `检测到重复报错：工具 "${toolName}" 连续 ${this.consecutiveErrorCount} 次返回相同错误` +
          `（${errorInfo.code}: ${errorInfo.message.slice(0, 160)}）。`,
        suggestion:
          '停止以相同方式重试该工具。请根据错误信息修正参数、改用其他工具，' +
          '或在无法继续时向用户说明阻塞原因。',
      };
    }
    return {
      looped: false,
      toolSignature,
      repeatCount: this.consecutiveToolCount,
      errorRepeatCount: this.consecutiveErrorCount,
    };
  }
}
