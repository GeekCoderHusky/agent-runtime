/**
 * Token 估算与上下文压缩器。
 *
 * 压缩策略（按顺序执行）：
 * 1. 超长 tool 输出引用化截断：保留头部与尾部片段、写入摘要占位与 tool:// 引用，
 *    并标记 meta.truncated = true；重复压缩同一消息是幂等的。
 * 2. 估算总 Token 未超过 maxContextTokens 时，仅返回截断后的消息，不生成摘要。
 * 3. 超过上限时：
 *    - 始终保留全部 system 消息；
 *    - 始终保留最近 K 个对话轮次（以 user 消息为轮次边界）；
 *    - 从较旧轮次中抽取包含“已审批工具记录”的完整 assistant(tool_calls)+tool 交换组，
 *      保证 tool_call 与 tool 响应配对不被破坏；
 *    - 其余旧消息压缩为一条结构化摘要 user 消息，并标记 meta.compacted = true。
 *
 * 说明：若“system + 最近 K 轮 + 已审批记录”本身就超过 maxContextTokens，
 * 本压缩器不会违反上述保留规则强行丢弃它们，而是返回 withinBudget=false 交由上层决策。
 */

import { canonicalJson } from './guards.js';
import type {
  AssistantMessage,
  Message,
  SystemMessage,
  ToolMessage,
  UserMessage,
} from './types.js';

/** Token 估算器接口，可注入业务专用 tokenizer（如 tiktoken）替换启发式实现。 */
export interface TokenEstimator {
  estimateText(text: string): number;
  estimateMessage(message: Message): number;
  estimateMessages(messages: readonly Message[]): number;
}

/** 判断码点是否属于 CJK 表意文字、假名、韩文或全角标点（通常约 1 字符 = 1 Token）。 */
function isCjkCodePoint(codePoint: number): boolean {
  return (
    (codePoint >= 0x2e80 && codePoint <= 0x9fff) || // 部首扩展、CJK 统一表意文字、假名等
    (codePoint >= 0xac00 && codePoint <= 0xd7af) || // 韩文音节
    (codePoint >= 0xf900 && codePoint <= 0xfaff) || // CJK 兼容表意文字
    (codePoint >= 0xfe30 && codePoint <= 0xfe4f) || // CJK 兼容形式
    (codePoint >= 0xff00 && codePoint <= 0xffef) || // 全角字符
    (codePoint >= 0x20000 && codePoint <= 0x3ffff) // CJK 扩展平面
  );
}

/**
 * 启发式 Token 估算器：不依赖外部 tokenizer，适合预算守卫与压缩阈值估算。
 * 规则：CJK/全角字符按 1 Token/字符，其余字符（英文、数字、空白、符号）按 4 字符/Token 向上取整。
 */
export class HeuristicTokenEstimator implements TokenEstimator {
  public estimateText(text: string): number {
    if (text.length === 0) {
      return 0;
    }
    let cjkCount = 0;
    let otherCount = 0;
    for (const char of text) {
      const codePoint = char.codePointAt(0) ?? 0;
      if (isCjkCodePoint(codePoint)) {
        cjkCount += 1;
      } else {
        otherCount += 1;
      }
    }
    return Math.max(1, Math.ceil(cjkCount + otherCount / 4));
  }

  public estimateMessage(message: Message): number {
    // 每条消息固定 4 Token 开销，近似角色标记、分隔符与消息边界。
    let tokens = 4;
    switch (message.role) {
      case 'system':
      case 'user':
        tokens += this.estimateText(message.content);
        break;
      case 'assistant':
        tokens += this.estimateText(message.content ?? '');
        if (message.toolCalls !== undefined && message.toolCalls.length > 0) {
          let serialized = '[]';
          try {
            serialized = JSON.stringify(message.toolCalls);
          } catch {
            serialized = String(message.toolCalls.length);
          }
          tokens += this.estimateText(serialized) + 4;
        }
        break;
      case 'tool':
        tokens += this.estimateText(message.toolName) + this.estimateText(message.content) + 2;
        break;
      default: {
        // 可辨识联合穷尽检查：若未来新增角色，此处编译期报错。
        const exhaustive: never = message;
        void exhaustive;
      }
    }
    return tokens;
  }

  public estimateMessages(messages: readonly Message[]): number {
    let total = 0;
    for (const message of messages) {
      total += this.estimateMessage(message);
    }
    return total;
  }
}

const defaultEstimator = new HeuristicTokenEstimator();

/** 便捷函数：使用默认启发式估算器估算文本 Token 数。 */
export function estimateTokens(text: string): number {
  return defaultEstimator.estimateText(text);
}

/** 便捷函数：使用默认启发式估算器估算单条消息 Token 数。 */
export function estimateMessageTokens(message: Message): number {
  return defaultEstimator.estimateMessage(message);
}

/** 消息序列配对校验发现的问题类型。 */
export type ToolPairingIssueCode =
  | 'orphan_tool'
  | 'mismatched_tool'
  | 'duplicate_tool'
  | 'missing_tool_response';

/** 单条消息配对问题（含定位信息，便于日志与测试断言）。 */
export interface ToolPairingIssue {
  code: ToolPairingIssueCode;
  /** 问题消息（或未闭合 assistant 所在）在序列中的下标。 */
  index: number;
  toolCallId?: string;
  message: string;
}

/**
 * 严格校验消息序列中 assistant(tool_calls) 与 tool 响应的配对不变量：
 * 1. 每个 tool 消息必须紧跟在包含其 toolCallId 的 assistant(tool_calls) 分组之后（允许同组多个 tool 连续出现）；
 * 2. 不允许孤儿 tool_call_id、重复响应、非本组 tool_call_id；
 * 3. 分组内每个 tool_call 都必须有且仅有一条 tool 响应，分组之间不得错位/交错，也不得被非 tool 消息截断。
 * 返回空数组表示序列合法；校验不修改输入。
 */
export function validateToolMessagePairing(messages: readonly Message[]): ToolPairingIssue[] {
  const issues: ToolPairingIssue[] = [];
  let active:
    | { ids: string[]; responded: Set<string>; startIndex: number }
    | undefined;

  const closeActive = (index: number): void => {
    if (active === undefined) {
      return;
    }
    for (const id of active.ids) {
      if (!active.responded.has(id)) {
        issues.push({
          code: 'missing_tool_response',
          index,
          toolCallId: id,
          message: `assistant(tool_calls)（下标 ${active.startIndex}）中的 tool_call_id=${id} 缺少对应的 tool 响应`,
        });
      }
    }
    active = undefined;
  };

  for (let index = 0; index < messages.length; index += 1) {
    const message = messages[index];
    if (message === undefined) {
      continue;
    }
    if (message.role === 'assistant') {
      // 新的 assistant 消息出现前，上一组 tool_calls 必须已经全部闭合；否则视为缺失响应/错位交换组。
      closeActive(index);
      const calls = message.toolCalls;
      if (calls !== undefined && calls.length > 0) {
        active = {
          ids: calls.map((call) => call.id),
          responded: new Set<string>(),
          startIndex: index,
        };
      }
      continue;
    }
    if (message.role === 'tool') {
      if (active === undefined) {
        issues.push({
          code: 'orphan_tool',
          index,
          toolCallId: message.toolCallId,
          message: `下标 ${index} 的 tool 消息（tool_call_id=${message.toolCallId}）没有匹配的前序 assistant(tool_calls)，属于孤儿工具响应`,
        });
        continue;
      }
      if (!active.ids.includes(message.toolCallId)) {
        issues.push({
          code: 'mismatched_tool',
          index,
          toolCallId: message.toolCallId,
          message: `下标 ${index} 的 tool 消息（tool_call_id=${message.toolCallId}）与前序 assistant(tool_calls)（下标 ${active.startIndex}）不匹配`,
        });
        continue;
      }
      if (active.responded.has(message.toolCallId)) {
        issues.push({
          code: 'duplicate_tool',
          index,
          toolCallId: message.toolCallId,
          message: `下标 ${index} 的 tool 消息重复响应了 tool_call_id=${message.toolCallId}`,
        });
        continue;
      }
      active.responded.add(message.toolCallId);
      continue;
    }
    // system/user（含压缩摘要）消息不能插入到 assistant(tool_calls) 与 tool 响应之间。
    closeActive(index);
  }
  closeActive(messages.length);
  return issues;
}

/** 将配对问题序列化为稳定键，便于比较“输入已有问题”与“输出新增问题”。 */
function pairingIssueKey(issue: ToolPairingIssue): string {
  return `${issue.code}|${issue.toolCallId ?? ''}|${String(issue.index)}`;
}

/**
 * 清理孤儿/失配 tool 消息（仅用于压缩重组路径）：保留合法分组，丢弃无法归属到当前
 * assistant(tool_calls) 分组的 tool 响应，避免压缩生成非法序列。
 */
function dropUnpairedToolMessages(messages: readonly Message[]): Message[] {
  const result: Message[] = [];
  let activeIds: Set<string> | undefined;
  let responded: Set<string> | undefined;
  for (const message of messages) {
    if (message.role === 'assistant') {
      const calls = message.toolCalls;
      activeIds =
        calls !== undefined && calls.length > 0 ? new Set(calls.map((call) => call.id)) : undefined;
      responded = activeIds === undefined ? undefined : new Set<string>();
      result.push(structuredClone(message));
      continue;
    }
    if (message.role === 'tool') {
      if (
        activeIds === undefined ||
        responded === undefined ||
        !activeIds.has(message.toolCallId) ||
        responded.has(message.toolCallId)
      ) {
        // 孤儿/重复/失配 tool 消息直接丢弃，不进入压缩后的消息序列。
        continue;
      }
      responded.add(message.toolCallId);
      result.push(structuredClone(message));
      continue;
    }
    activeIds = undefined;
    responded = undefined;
    result.push(structuredClone(message));
  }
  return result;
}

/** 上下文压缩器配置。 */
export interface ContextCompactorOptions {
  /** 触发摘要压缩的上下文 Token 上限，默认 12000。 */
  maxContextTokens?: number;
  /** 保留最近 K 个对话轮次，默认 4；最小为 1。 */
  recentTurns?: number;
  /** 单条 tool 输出允许的最大 Token 数（超出即引用化截断），默认 400；最小按 128 生效。 */
  maxToolOutputTokens?: number;
  /** 生成的结构化摘要消息最大 Token 数，默认 800。 */
  summaryMaxTokens?: number;
  /** 自定义 Token 估算器；默认 HeuristicTokenEstimator。 */
  estimator?: TokenEstimator;
}

/** 结构化上下文摘要（写入 meta.compacted=true 的 user 消息内容中）。 */
export interface CompactionSummary {
  type: 'context_compaction_summary';
  version: 1;
  summarizedTurns: number;
  summarizedMessages: number;
  preservedApprovedToolCalls: number;
  truncatedToolOutputs: number;
  userGoals: string[];
  assistantActions: string[];
  toolOutcomes: string[];
  previousSummaries: string[];
  notes: string;
}

/** 单次 compact() 的结果与统计信息。 */
export interface CompactionResult {
  messages: Message[];
  /** 是否发生了截断或摘要压缩。 */
  compacted: boolean;
  beforeTokens: number;
  afterTokens: number;
  /** 压缩后是否落在 maxContextTokens 内；false 表示保留规则优先于硬上限，需要上层处理。 */
  withinBudget: boolean;
  truncatedToolOutputs: number;
  /** 被摘要替代的旧消息数（不含保留下来的已审批工具交换组）。 */
  summarizedMessages: number;
  summarizedTurns: number;
  preservedApprovedToolCalls: number;
  /** 生成摘要时对应的结构化摘要载荷；未生成摘要时不存在。 */
  summary?: CompactionSummary;
}

/** 判断消息是否为压缩器生成的历史摘要消息。 */
function isCompactionSummary(message: Message): message is UserMessage {
  return message.role === 'user' && message.meta?.compacted === true;
}

/** 判断 tool 消息是否属于“已审批工具记录”（批准或修改参数后批准）。 */
function isApprovedToolMessage(message: ToolMessage): boolean {
  const meta = message.meta;
  if (meta === undefined) {
    return false;
  }
  if (meta.approved === true) {
    return true;
  }
  const approval = meta.approval;
  if (typeof approval === 'object' && approval !== null && !Array.isArray(approval)) {
    const action = (approval as { action?: unknown }).action;
    return action === 'approve' || action === 'editArgs';
  }
  return false;
}

/** 压缩空白，便于摘要条目单行展示。 */
function tidyText(text: string): string {
  return text.replace(/\s+/g, ' ').trim();
}

/** 按 Unicode 码点安全截断文本并追加省略号。 */
function shortenText(text: string, maxChars: number): string {
  const chars = Array.from(text);
  if (chars.length <= maxChars) {
    return text;
  }
  if (maxChars <= 1) {
    return chars.slice(0, Math.max(0, maxChars)).join('');
  }
  return `${chars.slice(0, maxChars - 1).join('')}…`;
}

/** 在码点数组上二分查找满足 Token 预算的最大前缀长度。 */
function prefixByTokenBudget(chars: readonly string[], budget: number, estimator: TokenEstimator): string {
  if (budget <= 0 || chars.length === 0) {
    return '';
  }
  if (estimator.estimateText(chars.join('')) <= budget) {
    return chars.join('');
  }
  let low = 0;
  let high = chars.length;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (estimator.estimateText(chars.slice(0, mid).join('')) <= budget) {
      low = mid;
    } else {
      high = mid - 1;
    }
  }
  return chars.slice(0, low).join('');
}

/** 在码点数组上二分查找满足 Token 预算的最大后缀长度。 */
function suffixByTokenBudget(chars: readonly string[], budget: number, estimator: TokenEstimator): string {
  if (budget <= 0 || chars.length === 0) {
    return '';
  }
  if (estimator.estimateText(chars.join('')) <= budget) {
    return chars.join('');
  }
  let low = 0;
  let high = chars.length;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (estimator.estimateText(chars.slice(chars.length - mid).join('')) <= budget) {
      low = mid;
    } else {
      high = mid - 1;
    }
  }
  return chars.slice(chars.length - low).join('');
}

/** 将非 system 消息按 user 消息切分为轮次；首个 user 之前的消息归入一个“前导轮次”。 */
function splitIntoTurns(messages: readonly Message[]): Message[][] {
  const turns: Message[][] = [];
  let current: Message[] | undefined;
  for (const message of messages) {
    if (message.role === 'user') {
      if (current !== undefined && current.length > 0) {
        turns.push(current);
      }
      current = [message];
    } else {
      if (current === undefined) {
        current = [];
      }
      current.push(message);
    }
  }
  if (current !== undefined && current.length > 0) {
    turns.push(current);
  }
  return turns;
}

/**
 * 从单个旧轮次中抽取“已审批工具交换组”：
 * assistant(tool_calls) 与其后连续 tool 响应视为不可拆分的协议组。
 * 只要组内任一 tool 响应带有批准/修改后批准审计，整组保留；否则整组进入摘要。
 */
function extractApprovedExchanges(turn: readonly Message[]): {
  kept: Message[];
  summarized: Message[];
  approvedCount: number;
} {
  const kept: Message[] = [];
  const summarized: Message[] = [];
  let approvedCount = 0;
  let index = 0;
  while (index < turn.length) {
    const message = turn[index];
    if (message === undefined) {
      break;
    }
    if (message.role === 'assistant' && message.toolCalls !== undefined && message.toolCalls.length > 0) {
      let end = index + 1;
      const toolResponses: ToolMessage[] = [];
      while (end < turn.length) {
        const candidate = turn[end];
        if (candidate === undefined || candidate.role !== 'tool') {
          break;
        }
        toolResponses.push(candidate);
        end += 1;
      }
      const groupApproved = toolResponses.filter((toolMessage) => isApprovedToolMessage(toolMessage)).length;
      const group = turn.slice(index, end);
      if (groupApproved > 0) {
        kept.push(...group);
        approvedCount += groupApproved;
      } else {
        summarized.push(...group);
      }
      index = end;
    } else {
      summarized.push(message);
      index += 1;
    }
  }
  return { kept, summarized, approvedCount };
}

/** 安全序列化工具参数用于摘要；失败时返回占位文本。 */
function safeArgsExcerpt(args: Record<string, unknown>, maxChars: number): string {
  try {
    return shortenText(tidyText(canonicalJson(args)), maxChars);
  } catch {
    return '[参数无法序列化]';
  }
}

/** 从旧轮次与历史摘要中抽取结构化摘要候选内容。 */
function collectSummaryCandidates(
  oldTurns: readonly Message[][],
  previousSummaries: readonly UserMessage[],
): Pick<CompactionSummary, 'userGoals' | 'assistantActions' | 'toolOutcomes' | 'previousSummaries'> {
  const userGoals: string[] = [];
  const assistantActions: string[] = [];
  const toolOutcomes: string[] = [];
  const previous: string[] = [];

  for (const turn of oldTurns) {
    for (const message of turn) {
      switch (message.role) {
        case 'user':
          userGoals.push(shortenText(tidyText(message.content), 240));
          break;
        case 'assistant': {
          const content = message.content === null ? '' : tidyText(message.content);
          if (content.length > 0) {
            assistantActions.push(`回复: ${shortenText(content, 200)}`);
          }
          if (message.toolCalls !== undefined) {
            for (const toolCall of message.toolCalls) {
              assistantActions.push(
                `调用 ${toolCall.name}(${safeArgsExcerpt(toolCall.args, 140)})`,
              );
            }
          }
          break;
        }
        case 'tool': {
          const reference =
            typeof message.meta?.reference === 'string' ? ` [引用 ${message.meta.reference}]` : '';
          toolOutcomes.push(
            `${message.toolName}${message.isError === true ? ' 失败' : ' 成功'}: ` +
              `${shortenText(tidyText(message.content), 200)}${reference}`,
          );
          break;
        }
        default:
          break;
      }
    }
  }
  for (const summary of previousSummaries) {
    previous.push(shortenText(tidyText(summary.content), 300));
  }
  // 仅保留最近的若干条，避免摘要本身随运行时长无限膨胀。
  return {
    userGoals: userGoals.slice(-8),
    assistantActions: assistantActions.slice(-10),
    toolOutcomes: toolOutcomes.slice(-10),
    previousSummaries: previous.slice(-4),
  };
}

/**
 * 将结构化摘要收缩到 summaryMaxTokens 以内：
 * 先同时折半各数组长度，再逐步缩短条目文本，直到能放入预算。
 */
function fitSummaryToBudget(
  payload: CompactionSummary,
  maxTokens: number,
  estimator: TokenEstimator,
): { summary: CompactionSummary; content: string } {
  const arrays: Array<keyof Pick<CompactionSummary, 'userGoals' | 'assistantActions' | 'toolOutcomes' | 'previousSummaries'>> = [
    'userGoals',
    'assistantActions',
    'toolOutcomes',
    'previousSummaries',
  ];
  const render = (value: CompactionSummary, pretty: boolean): string =>
    `<context_summary>\n${JSON.stringify(value, null, pretty ? 2 : undefined)}\n</context_summary>`;

  let content = render(payload, true);
  let guard = 0;
  while (estimator.estimateText(content) > maxTokens && guard < 24) {
    guard += 1;
    let changed = false;
    // 第一优先级：保留最近条目，数组长度折半。
    for (const key of arrays) {
      const list = payload[key];
      if (list.length > 1) {
        payload[key] = list.slice(-Math.max(1, Math.ceil(list.length / 2)));
        changed = true;
      }
    }
    if (!changed) {
      // 第二优先级：数组均只剩 0/1 条，缩短 notes 与条目文本。
      const newNotes = shortenText(payload.notes, Math.max(0, Math.floor(payload.notes.length / 2) - 1));
      if (newNotes !== payload.notes) {
        payload.notes = newNotes;
        changed = true;
      }
      for (const key of arrays) {
        const list = payload[key];
        if (list.length === 0) {
          continue;
        }
        const current = list[0] ?? '';
        const target = Math.max(0, Math.floor(current.length / 2) - 1);
        const next = shortenText(current, target);
        if (next !== current) {
          payload[key] = [next];
          changed = true;
        }
      }
    }
    if (!changed) {
      break;
    }
    content = render(payload, true);
  }
  if (estimator.estimateText(content) > maxTokens) {
    // 最终兜底：移除可变条目、压缩 notes，并使用紧凑 JSON；基础结构仍保持合法 JSON。
    payload.userGoals = [];
    payload.assistantActions = [];
    payload.toolOutcomes = [];
    payload.previousSummaries = [];
    payload.notes = shortenText(payload.notes, 24);
    content = render(payload, false);
  }
  return { summary: payload, content };
}

/**
 * 上下文压缩器。
 * 无内部可变状态，可被多个 run 共享；每次 compact() 都返回全新的消息深拷贝。
 */
export class ContextCompactor {
  private readonly estimator: TokenEstimator;
  private readonly maxContextTokens: number;
  private readonly recentTurns: number;
  private readonly maxToolOutputTokens: number;
  private readonly summaryMaxTokens: number;

  constructor(options: ContextCompactorOptions = {}) {
    this.estimator = options.estimator ?? new HeuristicTokenEstimator();
    const maxContextTokens = options.maxContextTokens ?? 12_000;
    if (!Number.isFinite(maxContextTokens) || maxContextTokens <= 0) {
      throw new RangeError('maxContextTokens 必须是正数');
    }
    this.maxContextTokens = Math.floor(maxContextTokens);
    const recentTurns = options.recentTurns ?? 4;
    if (!Number.isInteger(recentTurns) || recentTurns < 1) {
      throw new RangeError('recentTurns 必须是不小于 1 的整数');
    }
    this.recentTurns = recentTurns;
    const maxToolTokens = options.maxToolOutputTokens ?? 400;
    if (!Number.isFinite(maxToolTokens) || maxToolTokens <= 0) {
      throw new RangeError('maxToolOutputTokens 必须是正数');
    }
    // 低于 128 时包装文本本身就会超限，因此下限钳制为 128。
    this.maxToolOutputTokens = Math.max(128, Math.floor(maxToolTokens));
    const summaryMaxTokens = options.summaryMaxTokens ?? 800;
    if (!Number.isFinite(summaryMaxTokens) || summaryMaxTokens < 64) {
      throw new RangeError('summaryMaxTokens 必须是不小于 64 的数值');
    }
    this.summaryMaxTokens = Math.floor(summaryMaxTokens);
  }

  /** 仅估算消息列表 Token，不修改消息；供运行时/测试复用。 */
  public estimate(messages: readonly Message[]): number {
    return this.estimator.estimateMessages(messages);
  }

  /**
   * 执行截断与压缩。输入不会被修改；返回值中的消息均为独立深拷贝。
   */
  public compact(messages: readonly Message[]): CompactionResult {
    const beforeTokens = this.estimator.estimateMessages(messages);
    let truncatedToolOutputs = 0;

    // 第 1 步：深拷贝并按需截断超长 tool 输出（无论最终是否超过上下文上限都会执行）。
    const working: Message[] = messages.map((message) => {
      if (message.role !== 'tool') {
        return structuredClone(message);
      }
      const truncated = this.truncateToolMessage(message);
      if (truncated.changed) {
        truncatedToolOutputs += 1;
      }
      return truncated.message;
    });

    let workingTokens = this.estimator.estimateMessages(working);
    if (workingTokens <= this.maxContextTokens) {
      // 仅截断路径不重排消息：严格校验不得引入新的配对问题；输入本身已有的历史配对问题
      // （例如调用方显式传入的孤立 tool 消息）原样保留但不算作本次压缩引入。
      const inputIssues = new Set(validateToolMessagePairing(messages).map(pairingIssueKey));
      const newIssues = validateToolMessagePairing(working).filter(
        (issue) => !inputIssues.has(pairingIssueKey(issue)),
      );
      if (newIssues.length > 0) {
        throw new Error(
          `上下文截断后消息序列配对校验失败：${newIssues.map((issue) => issue.message).join('；')}`,
        );
      }
      return {
        messages: working,
        compacted: truncatedToolOutputs > 0,
        beforeTokens,
        afterTokens: workingTokens,
        withinBudget: true,
        truncatedToolOutputs,
        summarizedMessages: 0,
        summarizedTurns: 0,
        preservedApprovedToolCalls: 0,
      };
    }

    // 第 2 步：先清理无法归属到 assistant(tool_calls) 的孤儿 tool 消息，再拆分
    // system / 历史摘要 / 普通对话消息，保证压缩重组后的序列严格满足配对不变量。
    const pairedWorking = dropUnpairedToolMessages(working);
    const systems: SystemMessage[] = [];
    const priorSummaries: UserMessage[] = [];
    const conversation: Message[] = [];
    for (const message of pairedWorking) {
      if (message.role === 'system') {
        systems.push(structuredClone(message));
      } else if (isCompactionSummary(message)) {
        // 历史摘要不算作一轮 user 对话，否则它会挤占最近 K 轮名额。
        priorSummaries.push(structuredClone(message));
      } else {
        conversation.push(message);
      }
    }

    // 第 3 步：按 user 边界切分轮次，最后 K 轮完整保留，其余进入旧轮次处理。
    const turns = splitIntoTurns(conversation);
    const oldTurnCount = Math.max(0, turns.length - this.recentTurns);
    const oldTurns = turns.slice(0, oldTurnCount);
    const recentTurns = turns.slice(oldTurnCount).flat();

    // 第 4 步：从旧轮次中保留已审批工具交换组，其余消息参与摘要。
    const keptApproved: Message[] = [];
    const summarizedOld: Message[] = [];
    let preservedApprovedToolCalls = 0;
    for (const turn of oldTurns) {
      const extracted = extractApprovedExchanges(turn);
      keptApproved.push(...extracted.kept);
      summarizedOld.push(...extracted.summarized);
      preservedApprovedToolCalls += extracted.approvedCount;
    }

    // 第 5 步：若存在旧轮次或历史摘要，则生成一条新的结构化摘要消息替换它们。
    const summarizedMessages = summarizedOld.length + priorSummaries.length;
    const needSummary = oldTurnCount > 0 || priorSummaries.length > 0;
    let summaryMessage: UserMessage | undefined;
    let summaryPayload: CompactionSummary | undefined;

    if (needSummary) {
      const candidates = collectSummaryCandidates(oldTurns, priorSummaries);
      const payload: CompactionSummary = {
        type: 'context_compaction_summary',
        version: 1,
        summarizedTurns: oldTurnCount,
        summarizedMessages,
        preservedApprovedToolCalls,
        truncatedToolOutputs,
        userGoals: candidates.userGoals,
        assistantActions: candidates.assistantActions,
        toolOutcomes: candidates.toolOutcomes,
        previousSummaries: candidates.previousSummaries,
        notes:
          `已压缩 ${oldTurnCount} 个较早轮次（${summarizedMessages} 条消息）；` +
          `保留了最近 ${this.recentTurns} 轮对话、全部 system 消息与 ${preservedApprovedToolCalls} 条已审批工具记录。` +
          '被截断的工具输出可通过 meta.reference 中的引用读取原文。',
      };
      const fitted = fitSummaryToBudget(payload, this.summaryMaxTokens, this.estimator);
      summaryPayload = fitted.summary;
      summaryMessage = {
        role: 'user',
        content: fitted.content,
        meta: {
          compacted: true,
          kind: 'context_summary',
          summarizedTurns: oldTurnCount,
          summarizedMessages,
          preservedApprovedToolCalls,
          truncatedToolOutputs,
        },
      };
    }

    // 第 6 步：组装顺序：system -> 新摘要 -> 保留下来的已审批旧交换组 -> 最近 K 轮。
    // 摘要用 user 角色承载，与保留下来的 assistant/tool 组之间不会出现孤立的 tool 消息。
    const assembled: Message[] = [
      ...systems,
      ...(summaryMessage === undefined ? [] : [summaryMessage]),
      ...keptApproved,
      ...recentTurns,
    ];
    // 压缩后严格校验：每个保留/生成的 tool 消息必须与 assistant.toolCalls 完整配对，
    // 不允许孤儿 tool_call_id、重复响应或错位交换组；一旦发现立即失败而不是写出损坏上下文。
    const pairingIssues = validateToolMessagePairing(assembled);
    if (pairingIssues.length > 0) {
      throw new Error(
        `上下文压缩后消息序列配对校验失败：${pairingIssues.map((issue) => issue.message).join('；')}`,
      );
    }
    workingTokens = this.estimator.estimateMessages(assembled);
    const compacted =
      truncatedToolOutputs > 0 || needSummary || assembled.length !== working.length;

    return {
      messages: assembled,
      compacted,
      beforeTokens,
      afterTokens: workingTokens,
      withinBudget: workingTokens <= this.maxContextTokens,
      truncatedToolOutputs,
      summarizedMessages,
      summarizedTurns: oldTurnCount,
      preservedApprovedToolCalls,
      ...(summaryPayload === undefined ? {} : { summary: summaryPayload }),
    };
  }

  /**
   * 对单条超长 tool 消息做引用化截断：保留头尾片段，中间以摘要占位替代。
   * 已带 meta.truncated=true 的消息直接跳过，保证重复压缩幂等。
   */
  private truncateToolMessage(message: ToolMessage): { message: ToolMessage; changed: boolean } {
    const cloned = structuredClone(message);
    if (message.meta?.truncated === true) {
      return { message: cloned, changed: false };
    }
    const originalTokens = this.estimator.estimateText(message.content);
    if (originalTokens <= this.maxToolOutputTokens) {
      return { message: cloned, changed: false };
    }

    const originalChars = Array.from(message.content);
    const runId =
      typeof message.meta?.runId === 'string' && message.meta.runId.length > 0
        ? message.meta.runId
        : 'current';
    const reference = `tool://${encodeURIComponent(runId)}/${encodeURIComponent(message.toolCallId)}/output`;
    const limit = this.maxToolOutputTokens;

    const buildContent = (head: string, tail: string, omittedChars: number): string =>
      '[工具输出已截断并引用化]\n' +
      `引用: ${reference}\n` +
      `摘要: 原始输出约 ${originalTokens} tokens / ${originalChars.length} 字符，` +
      `仅保留头尾片段，已省略约 ${omittedChars} 字符；完整内容请按引用读取。\n` +
      '--- 头部 ---\n' +
      `${head}\n` +
      '--- 尾部 ---\n' +
      `${tail}\n` +
      '[截断结束]';

    // 先计算包装文本本身的 Token 开销，剩余预算按约 60% 头部 / 40% 尾部切分。
    const emptyWrapper = buildContent('', '', originalChars.length);
    const wrapperTokens = this.estimator.estimateText(emptyWrapper);
    let bodyBudget = Math.max(0, limit - wrapperTokens - 2);

    let head = '';
    let tail = '';
    let omittedChars = originalChars.length;
    let content = emptyWrapper;
    let guard = 0;

    while (guard < 20) {
      guard += 1;
      const headBudget = Math.floor(bodyBudget * 0.6);
      const tailBudget = Math.max(0, bodyBudget - headBudget);
      head = prefixByTokenBudget(originalChars, headBudget, this.estimator);
      tail = suffixByTokenBudget(originalChars, tailBudget, this.estimator);
      const headLength = Array.from(head).length;
      const tailLength = Array.from(tail).length;
      // 头尾理论不重叠；用 max(0, ...) 防御极短文本或预算边界下的重复计数。
      omittedChars = Math.max(0, originalChars.length - headLength - tailLength);
      content = buildContent(head, tail, omittedChars);
      const contentTokens = this.estimator.estimateText(content);
      if (contentTokens <= limit || bodyBudget === 0) {
        break;
      }
      bodyBudget = Math.max(0, bodyBudget - Math.max(1, contentTokens - limit));
    }

    const headChars = Array.from(head).length;
    const tailChars = Array.from(tail).length;
    const retainedChars = headChars + tailChars;
    cloned.content = content;
    // 截断元数据：保留引用句柄（reference）与说明，以及原始/保留/省略长度，便于审计与按引用回读原文。
    cloned.meta = {
      ...(cloned.meta ?? {}),
      truncated: true,
      reference,
      referenceNote:
        `完整原始输出未写入上下文；请通过引用句柄 ${reference} 回读。` +
        `原文 ${originalChars.length} 字符 / 约 ${originalTokens} tokens，` +
        `当前仅保留头部 ${headChars} 字符与尾部 ${tailChars} 字符，省略 ${omittedChars} 字符。`,
      referenceHandle: { scheme: 'tool', reference, runId, toolCallId: message.toolCallId },
      originalTokens,
      originalChars: originalChars.length,
      retainedChars,
      headChars,
      tailChars,
      omittedChars,
      truncatedAt: new Date().toISOString(),
    };
    return { message: cloned, changed: true };
  }
}
