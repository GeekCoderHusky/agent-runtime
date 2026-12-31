/**
 * Agent Runtime 领域模型与公共协议。
 *
 * 本文件只包含类型、枚举、纯数据协议与错误类型，不依赖任何具体存储或执行器实现。
 * 核心运行时除 Node 内置模块外仅依赖 zod，所有外部 I/O 均通过接口注入。
 */

/** 运行状态机的全部合法状态。 */
export enum RunStatus {
  /** 正在执行：允许调度 LLM 与工具。 */
  Running = 'running',
  /** 正常完成：LLM 给出了不带工具调用的最终回答。 */
  Completed = 'completed',
  /** 达到最大步数：仍需继续推理但预算步数已经耗尽。 */
  MaxSteps = 'max_steps',
  /** 预算硬上限被突破：Token、费用、工具次数或墙钟时间超限。 */
  BudgetExceeded = 'budget_exceeded',
  /** 被外部 AbortSignal 或 cancel() 优雅中止。 */
  Aborted = 'aborted',
  /** 等待人工审批（HITL）：本轮工具批次已落盘，尚未执行。 */
  WaitingApproval = 'waiting_approval',
  /** 不可自动恢复的运行时错误，例如循环熔断或 LLM 非法响应。 */
  Error = 'error',
}

/** 消息角色，顺序需满足 assistant(tool_calls) 后紧跟对应 tool 响应。 */
export type MessageRole = 'system' | 'user' | 'assistant' | 'tool';

/** 工具副作用等级，用于决定审批与自动重试策略。 */
export type ToolEffect =
  /** 只读、无副作用，可安全重试。 */
  | 'read'
  /** 幂等写入：同一幂等键重复执行结果一致，可自动重试。 */
  | 'write_idempotent'
  /** 不可逆写入：默认强制人工审批，且永远不会自动重试。 */
  | 'write_irreversible';

/** 幂等记录状态机：执行中（持租约）/ 已成功 / 已失败。 */
export type IdempotencyState = 'pending' | 'succeeded' | 'failed';

/**
 * 失败类型：
 * - transient：可重试的瞬态错误（网络抖动、超时等），默认不固化，后续同键调用可重新执行；
 * - permanent：不可重试的业务错误，结果固化，后续同键调用直接复用同一失败结果。
 */
export type IdempotencyFailureKind = 'transient' | 'permanent';

/** 审批动作：批准、拒绝或修改参数后批准。 */
export type ApprovalAction = 'approve' | 'reject' | 'editArgs';

/**
 * 审批风险等级。由工具注册声明或运行时按 effect 推导，用于 editArgs 二次门禁：
 * 编辑后的参数若把风险等级抬高，必须重新提交一次明确审批，不能借 editArgs 直接放行高危变更。
 */
export type ApprovalRiskLevel = 'low' | 'medium' | 'high';

/** 工具调用请求，参数保持为普通对象，由执行器使用 zod 校验。 */
export interface ToolCall {
  /** LLM 生成的调用 ID，在同一条 assistant 消息内唯一。 */
  id: string;
  /** 工具名称。 */
  name: string;
  /** 未校验的原始参数。 */
  args: Record<string, unknown>;
  /**
   * 可选：调用方显式指定的幂等键。未提供时执行器使用
   * deriveIdempotencyKey(runId, step, toolCallId, args) 自动派生。
   * write_irreversible 工具要求幂等键必须非空，显式传入空串会被拒绝执行。
   */
  idempotencyKey?: string;
}

/**
 * 审批审计记录，随 tool 消息与检查点持久化。
 * 所有新增字段均为可选，旧检查点缺失时保持可读；新流程会尽量填充完整审计链。
 */
export interface ApprovalAudit {
  /** 用户采取的动作。 */
  action: ApprovalAction;
  /** 批准/拒绝/修改的原因；reject 与 editArgs 时必须提供。 */
  reason?: string;
  /** 决策人标识，默认 "user"（兼容旧字段）。 */
  decidedBy?: string;
  /** 审计操作者标识；未显式提供时与 decidedBy 一致。 */
  actor?: string;
  /** ISO 8601 决策时间。 */
  decidedAt: string;
  /** editArgs 生效时间（ISO 8601）；仅 editArgs/escalation 记录填写。 */
  editedAt?: string;
  /** editArgs 场景下的原始参数快照（深拷贝）。 */
  originalArgs?: Record<string, unknown>;
  /** editArgs 场景下最终生效的参数（深拷贝）。 */
  editedArgs?: Record<string, unknown>;
  /** 修改前规范化参数摘要（sha256(canonicalJson(originalArgs))）。 */
  beforeDigest?: string;
  /** 修改后规范化参数摘要（sha256(canonicalJson(editedArgs))）。 */
  afterDigest?: string;
  /** 该调用挂起快照冻结时的原始参数摘要；跨多次 editArgs 保持不变。 */
  originalArgsHash?: string;
  /** 原始 toolCallId（与挂起快照一致）。 */
  originalToolCallId?: string;
  /** 使用原始参数派生的幂等键，用于与 editArgs 后的新键关联。 */
  originalIdempotencyKey?: string;
  /** editArgs 后使用新参数派生的新幂等键。 */
  newIdempotencyKey?: string;
  /** 决策时冻结/重新评估的风险等级。 */
  riskLevel?: ApprovalRiskLevel;
  /** 风险等级对应的原因说明。 */
  riskReason?: string;
  /** 是否已强制执行 zod 参数校验。 */
  revalidated?: boolean;
  /**
   * requiresApproval 二次门禁结果：
   * - passed：校验通过且风险未升级，editArgs 作为明确审批生效；
   * - requires_reapproval：编辑引入更高风险，必须重新审批，尚未放行。
   */
  secondaryGate?: 'passed' | 'requires_reapproval';
  /** 若本次决策之前已有被拒绝/升级的审计记录，按时间顺序附带，便于完整追溯。 */
  trail?: ApprovalAudit[];
}

/**
 * 消息元数据。已知字段提供类型提示，索引签名允许上层附加可观测性信息；
 * 所有值都视为 unknown，读取时必须使用类型守卫。
 */
export interface MessageMeta {
  /** 上下文压缩摘要消息标记；压缩器据此识别历史摘要而不是普通用户消息。 */
  compacted?: boolean;
  /** 超长工具输出已被引用化截断。 */
  truncated?: boolean;
  /** 该工具调用已被人工批准或修改参数后批准。 */
  approved?: boolean;
  /** 审批审计详情。 */
  approval?: ApprovalAudit;
  [key: string]: unknown;
}

/** 系统消息：始终被上下文压缩器保留。 */
export interface SystemMessage {
  role: 'system';
  content: string;
  meta?: MessageMeta;
}

/** 用户消息：也是“轮次”的边界。 */
export interface UserMessage {
  role: 'user';
  content: string;
  meta?: MessageMeta;
}

/** 助手消息：content 可为空，工具调用时 toolCalls 非空。 */
export interface AssistantMessage {
  role: 'assistant';
  content: string | null;
  toolCalls?: ToolCall[];
  meta?: MessageMeta;
}

/** 工具结果消息：必须通过 toolCallId 对应某个 assistant tool call。 */
export interface ToolMessage {
  role: 'tool';
  toolCallId: string;
  toolName: string;
  content: string;
  isError?: boolean;
  meta?: MessageMeta;
}

/** 运行时使用的统一消息联合类型。 */
export type Message = SystemMessage | UserMessage | AssistantMessage | ToolMessage;

/** 提供给 LlmAdapter 的工具描述（parameters 为 JSON Schema）。 */
export interface ToolDescriptor {
  name: string;
  description: string;
  effect: ToolEffect;
  requiresApproval: boolean;
  parameters: Record<string, unknown>;
}

/** 单次 LLM 调用返回的 Token / 费用计量。 */
export interface Usage {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  /** 可选：命中提示缓存的 Token 数，用于可观测性。 */
  cachedTokens?: number;
  /** 可选：本次调用折算的美元费用。 */
  costUsd?: number;
  /** 可选：本次计量是否包含异常/流式中断时的保守兜底估算值。 */
  fallback?: boolean;
  /** 可选：兜底估算原因，仅在 fallback=true 时由运行时写入。 */
  fallbackReason?: 'aborted' | 'budget_wall' | 'llm_error';
}

/** 预算策略。软上限只提醒，硬上限会强制终止当前运行。 */
export interface BudgetPolicy {
  /** 最大 LLM 步数（硬上限）。 */
  maxSteps: number;
  /** 最大累计 Token 数（硬上限）。 */
  maxTotalTokens: number;
  /** Token 软上限；未设置时默认为 maxTotalTokens 的 80%。 */
  softTotalTokens?: number;
  /** 最大累计费用（美元，硬上限）；未设置表示不限制费用。 */
  maxCostUsd?: number;
  /** 费用软上限；设置 maxCostUsd 但未设置本项时默认为其 80%。 */
  softCostUsd?: number;
  /** 单次 run 最多处理的工具调用数（硬上限）；未设置表示不限制。 */
  maxToolCalls?: number;
  /** 单次 run 累计活跃墙钟时间上限（毫秒，硬上限）；未设置表示不限制。 */
  maxWallTimeMs?: number;
}

/** 预算限制维度。 */
export type BudgetLimit =
  | 'steps'
  | 'total_tokens'
  | 'cost_usd'
  | 'tool_calls'
  | 'wall_time_ms';

/** 单条预算命中记录；severity 区分软提醒与硬熔断。 */
export interface BudgetViolation {
  limit: BudgetLimit;
  severity: 'soft' | 'hard';
  message: string;
  actual: number;
  /** 被突破的阈值数值（与 limit 维度名区分）。 */
  limitValue: number;
}

/** 预算守卫一次检查的完整结果。 */
export interface BudgetCheckResult {
  verdict: 'ok' | 'soft_limit' | 'hard_limit';
  /** 仅包含软上限命中项。 */
  warnings: BudgetViolation[];
  /** 包含软上限与硬上限全部命中项。 */
  violations: BudgetViolation[];
}

/** 预算守卫检查所需的运行快照。 */
export interface BudgetSnapshot {
  usage: Usage;
  /** 已完成或即将进入的 LLM 步数（由调用方决定口径）。 */
  steps: number;
  /** 已发生或即将发生的工具调用数。 */
  toolCalls: number;
  /** 当前 run 的累计活跃墙钟时间（毫秒）。 */
  elapsedMs: number;
}

/** 循环检测器的可序列化快照，用于检查点续跑时保持熔断状态。 */
export interface LoopDetectorSnapshot {
  /** 上一次工具调用的规范化签名，null 表示尚无记录。 */
  lastToolSignature: string | null;
  /** 连续相同工具签名的次数。 */
  consecutiveToolCount: number;
  /** 上一次错误签名，null 表示当前没有连续错误。 */
  lastErrorSignature: string | null;
  /** 连续相同错误签名的次数。 */
  consecutiveErrorCount: number;
}

/** 待人工审批的单个工具调用。 */
export interface PendingToolCall {
  toolCallId: string;
  toolName: string;
  /** 当前待执行参数；editArgs 后这里会被替换为编辑后的深拷贝。 */
  args: Record<string, unknown>;
  /** 未知工具为 null；已知工具为其副作用等级。 */
  effect: ToolEffect | null;
  /** 是否必须等待人工决策；未知工具与只读工具为 false。 */
  requiresApproval: boolean;
  /** 已产生的审批审计；未决策时不存在。 */
  approval?: ApprovalAudit;
  /** 挂起快照冻结的原始参数规范化哈希；缺失时为旧检查点，运行时恢复时补齐。 */
  originalArgsHash?: string;
  /** 挂起快照冻结的风险等级；缺失时按工具 effect/requiresApproval 推导补齐。 */
  riskLevel?: ApprovalRiskLevel;
  /** 风险等级/需审批原因说明，挂起后不可被静默篡改。 */
  riskReason?: string;
  /** 使用原始参数派生的幂等键；editArgs 后仍保留以关联原调用。 */
  originalIdempotencyKey?: string;
  /** editArgs 被二次门禁升级为待重新审批时，保存历次未生效的审计条目。 */
  auditTrail?: ApprovalAudit[];
}

/** 挂起在某个工具批次上的审批上下文，整批持久化到检查点。 */
export interface PendingApproval {
  /** 产生该工具批次的 LLM 步号。 */
  step: number;
  /** 首次发起审批的 ISO 8601 时间。 */
  requestedAt: string;
  /** 按 assistant 消息中的原始顺序保存的全部工具调用。 */
  calls: PendingToolCall[];
}

/**
 * 人工审批决策。resumeAfterApproval 每次处理一个 toolCallId；
 * 同一批次存在多个需审批调用时，全部决策完成才会恢复执行。
 */
export interface ApprovalDecision {
  toolCallId: string;
  action: ApprovalAction;
  /** reject 必填；editArgs 必填；approve 可选作为备注。 */
  reason?: string;
  /** 仅 action === "editArgs" 时生效，作为新的工具参数。 */
  editedArgs?: Record<string, unknown>;
  /** 决策人标识，默认 "user"。 */
  decidedBy?: string;
  /** 可选审计操作者标识；未提供时回退到 decidedBy。 */
  actor?: string;
  /**
   * 可选乐观锁期望版本：提交决策时要求检查点版本必须等于该值，否则抛出 VersionConflictError。
   * 用于并发 resumeAfterApproval / cancel 时显式声明“基于哪个版本的审批界面”，避免覆盖他人决策。
   */
  expectedVersion?: number;
}

/** 结构性运行错误描述，随检查点和最终结果持久化。 */
export interface RunError {
  code: string;
  message: string;
  /** 给模型或调用方的纠错建议。 */
  suggestion?: string;
  /** 可选的机器可读详情。 */
  details?: Record<string, unknown>;
}

/**
 * 检查点快照。version 由存储层做乐观锁校验：
 * 新 run 期望 version=0，保存成功后存储返回 version+1 的快照。
 */
export interface AgentCheckpoint {
  runId: string;
  version: number;
  status: RunStatus;
  messages: Message[];
  /** 已处理的 LLM 步数（包含产生挂起工具批次的那一步）。 */
  steps: number;
  /** 已结算的工具调用数（执行、拒绝或熔断跳过）。 */
  toolCalls: number;
  usage: Usage;
  /** 跨多次 resume 累计的活跃执行时间（毫秒），不包含等待审批的停顿时长。 */
  elapsedMs: number;
  startedAt: string;
  updatedAt: string;
  pendingApproval?: PendingApproval;
  error?: RunError;
  finalMessage?: string;
  metadata: Record<string, unknown>;
  loopState?: LoopDetectorSnapshot;
}

/** 乐观锁版本冲突：expectedVersion 与存储中的实际版本不一致。 */
export class VersionConflictError extends Error {
  public readonly runId: string;
  public readonly expectedVersion: number;
  public readonly actualVersion: number | null;

  constructor(runId: string, expectedVersion: number, actualVersion: number | null) {
    super(
      `检查点版本冲突：runId=${runId}，期望版本=${expectedVersion}，` +
        `实际版本=${actualVersion === null ? '不存在' : actualVersion}`,
    );
    this.name = 'VersionConflictError';
    this.runId = runId;
    this.expectedVersion = expectedVersion;
    this.actualVersion = actualVersion;
  }
}

/** 异步事件回调；允许返回 Promise，但运行时不会让回调异常中断主循环。 */
export type RuntimeEventListener = (event: RuntimeEvent) => void | Promise<void>;

/** 所有运行时事件共享的关联字段。 */
export interface RuntimeEventBase {
  runId: string;
  /** ISO 8601 时间戳，用于日志与链路追踪关联。 */
  timestamp: string;
  /** 事件所属的 LLM 步号；工具相关事件中该字段为必填。 */
  step?: number;
  /**
   * 单调递增事件游标（运行时分配的全局递增整数，从 1 开始）。
   * 同一 run 内严格递增；声明为可选仅为兼容旧事件对象，运行时产生的事件始终携带。
   */
  seq?: number;
}

/** run() 开始事件；resumed=true 表示从检查点恢复。 */
export interface RunStartedEvent extends RuntimeEventBase {
  type: 'run_started';
  resumed: boolean;
}

/** 审批恢复或检查点续跑真正进入执行阶段。 */
export interface RunResumedEvent extends RuntimeEventBase {
  type: 'run_resumed';
  mode: 'checkpoint' | 'approval';
}

/** 即将发起一次 LLM 请求。 */
export interface StepStartedEvent extends RuntimeEventBase {
  type: 'step_started';
  step: number;
  messageCount: number;
  estimatedInputTokens: number;
}

/** LLM 成功返回并已计入 usage。 */
export interface LlmCompletedEvent extends RuntimeEventBase {
  type: 'llm_completed';
  step: number;
  finishReason: LlmFinishReason;
  toolCallCount: number;
  usage: Usage;
  totalUsage: Usage;
}

/** 工具调用开始（实际执行、缓存命中或校验失败的入口）。 */
export interface ToolCallStartedEvent extends RuntimeEventBase {
  type: 'tool_call_started';
  step: number;
  toolCallId: string;
  toolName: string;
  effect: ToolEffect | null;
  idempotencyKey: string;
  requiresApproval: boolean;
}

/** 一次可重试失败后已安排指数退避重试。 */
export interface ToolRetryScheduledEvent extends RuntimeEventBase {
  type: 'tool_retry_scheduled';
  step: number;
  toolCallId: string;
  toolName: string;
  attempt: number;
  nextAttempt: number;
  maxAttempts: number;
  delayMs: number;
  errorCode: string;
  errorMessage: string;
}

/** 工具调用结束（成功、失败、超时、中止或幂等缓存命中）。 */
export interface ToolCallCompletedEvent extends RuntimeEventBase {
  type: 'tool_call_completed';
  step: number;
  toolCallId: string;
  toolName: string;
  ok: boolean;
  cached: boolean;
  deduplicated: boolean;
  attempts: number;
  durationMs: number;
  errorCode?: string;
}

/** 人工拒绝了某次工具调用，运行时将补齐 tool 错误响应。 */
export interface ToolCallRejectedEvent extends RuntimeEventBase {
  type: 'tool_call_rejected';
  step: number;
  toolCallId: string;
  toolName: string;
  reason: string;
  approval: ApprovalAudit;
}

/** 预算软上限提醒（同一 limits 在一次执行上下文中只提醒一次）。 */
export interface BudgetWarningEvent extends RuntimeEventBase {
  type: 'budget_warning';
  step?: number;
  message: string;
  violations: BudgetViolation[];
}

/** 循环检测器触发熔断。 */
export interface LoopDetectedEvent extends RuntimeEventBase {
  type: 'loop_detected';
  step: number;
  toolCallId: string;
  toolName: string;
  kind: 'repeated_tool_call' | 'repeated_error';
  count: number;
  threshold: number;
  signature: string;
  message: string;
  suggestion: string;
}

/** 工具批次已落盘并挂起等待人工审批。 */
export interface ApprovalRequestedEvent extends RuntimeEventBase {
  type: 'approval_requested';
  step: number;
  pendingApproval: PendingApproval;
  /** 仅包含尚待决策的、requiresApproval=true 的调用。 */
  approvals: PendingToolCall[];
}

/** 单条审批决策已持久化。 */
export interface ApprovalResolvedEvent extends RuntimeEventBase {
  type: 'approval_resolved';
  step: number;
  toolCallId: string;
  toolName: string;
  action: ApprovalAction;
  reason?: string;
  decidedBy: string;
  actor?: string;
  originalArgs?: Record<string, unknown>;
  editedArgs?: Record<string, unknown>;
  /** editArgs 风险升级触发二次门禁时为 true：本次编辑未放行，调用方需重新审批。 */
  requiresReapproval?: boolean;
  /** 审计中记录的编辑前后参数摘要。 */
  beforeDigest?: string;
  afterDigest?: string;
  /** 决策时冻结/重新评估的风险等级。 */
  riskLevel?: ApprovalRiskLevel;
  remainingApprovals: number;
}

/** 上下文压缩器修改了消息列表。 */
export interface ContextCompactedEvent extends RuntimeEventBase {
  type: 'context_compacted';
  step?: number;
  beforeTokens: number;
  afterTokens: number;
  summarizedMessages: number;
  summarizedTurns: number;
  truncatedToolOutputs: number;
  preservedApprovedToolCalls: number;
  withinBudget: boolean;
}

/** LLM 流式/异常中断时记录了保守 usage 兜底估算。 */
export interface UsageFallbackRecordedEvent extends RuntimeEventBase {
  type: 'usage_fallback_recorded';
  step: number;
  reason: 'aborted' | 'budget_wall' | 'llm_error';
  estimatedUsage: Usage;
  totalUsage: Usage;
}

/** 检查点成功落盘。 */
export interface CheckpointSavedEvent extends RuntimeEventBase {
  type: 'checkpoint_saved';
  step?: number;
  version: number;
  status: RunStatus;
}

/** 运行因等待人工审批而挂起；恢复请调用 resumeAfterApproval。 */
export interface RunSuspendedEvent extends RuntimeEventBase {
  type: 'run_suspended';
  step: number;
  status: RunStatus.WaitingApproval;
  pendingApproval: PendingApproval;
}

/** 正常完成。 */
export interface RunCompletedEvent extends RuntimeEventBase {
  type: 'run_completed';
  step: number;
  status: RunStatus.Completed;
  finalMessage: string;
}

/** 达到最大 LLM 步数。 */
export interface RunMaxStepsEvent extends RuntimeEventBase {
  type: 'run_max_steps';
  step: number;
  status: RunStatus.MaxSteps;
  limit: number;
  message: string;
}

/** 预算硬上限终止。 */
export interface RunBudgetExceededEvent extends RuntimeEventBase {
  type: 'run_budget_exceeded';
  step: number;
  status: RunStatus.BudgetExceeded;
  violations: BudgetViolation[];
  message: string;
}

/** 优雅中止终止事件。 */
export interface RunAbortedEvent extends RuntimeEventBase {
  type: 'run_aborted';
  step: number;
  status: RunStatus.Aborted;
  reason: string;
}

/** 错误终止事件（循环熔断、LLM 非法响应、版本冲突等）。 */
export interface RunErrorEvent extends RuntimeEventBase {
  type: 'run_error';
  step: number;
  status: RunStatus.Error;
  error: RunError;
}

/** 所有可观测事件的可辨识联合。 */
export type RuntimeEvent =
  | RunStartedEvent
  | RunResumedEvent
  | StepStartedEvent
  | LlmCompletedEvent
  | ToolCallStartedEvent
  | ToolRetryScheduledEvent
  | ToolCallCompletedEvent
  | ToolCallRejectedEvent
  | UsageFallbackRecordedEvent
  | BudgetWarningEvent
  | LoopDetectedEvent
  | ApprovalRequestedEvent
  | ApprovalResolvedEvent
  | ContextCompactedEvent
  | CheckpointSavedEvent
  | RunSuspendedEvent
  | RunCompletedEvent
  | RunMaxStepsEvent
  | RunBudgetExceededEvent
  | RunAbortedEvent
  | RunErrorEvent;

/**
 * 判断事件是否结束“单次调用”的事件流（包含 run_suspended：本次 run/resume 调用已返回）。
 * 注意：整条 run 生命周期尚未结束，run_suspended 之后仍可通过审批恢复产生事件。
 */
export function isTerminalRuntimeEvent(event: RuntimeEvent): boolean {
  return event.type === 'run_suspended' || isFinalRuntimeEvent(event);
}

/**
 * 判断事件是否结束整条 run 的生命周期（最终终态）。
 * 异步事件流 channels 只在最终终态关闭，因此可以跨 waiting_approval 持续接收审批恢复、
 * 取消或完成事件，适合直接桥接 SSE 长连接。
 */
export function isFinalRuntimeEvent(event: RuntimeEvent): boolean {
  switch (event.type) {
    case 'run_completed':
    case 'run_max_steps':
    case 'run_budget_exceeded':
    case 'run_aborted':
    case 'run_error':
      return true;
    default:
      return false;
  }
}

/** LLM 响应结束原因。 */
export type LlmFinishReason = 'stop' | 'tool_calls' | 'length' | 'content_filter';

/** 传给 LlmAdapter 的一次补全请求。 */
export interface LlmRequest {
  runId: string;
  step: number;
  /** 深拷贝后的消息快照，适配器修改它不会影响运行时状态。 */
  messages: readonly Message[];
  tools: readonly ToolDescriptor[];
  signal: AbortSignal;
}

/** LlmAdapter 必须返回的响应结构。 */
export interface LlmResponse {
  /** 必须是 role="assistant" 的合法消息。 */
  message: AssistantMessage;
  usage: Usage;
  finishReason: LlmFinishReason;
}

/**
 * LLM 适配器接口。真实接入时在此把 Message[] 转换为厂商协议，
 * 并把流式增量聚合为一条 AssistantMessage 后返回。
 */
export interface LlmAdapter {
  complete(request: LlmRequest): Promise<LlmResponse>;
}

/** events() 订阅选项：支持断线重连游标、有界队列与外部取消。 */
export interface RuntimeEventsOptions {
  /** 是否回放内存中保留的历史事件；设置 afterSeq 时总是按游标回放历史。 */
  replay?: boolean;
  /** 仅投递 seq 大于该游标的事件（断线重连游标；历史与实时事件都按此过滤）。 */
  afterSeq?: number;
  /** 单订阅者队列上限，超出时丢弃队列中最旧的事件（默认 1024），防止慢消费内存无限增长。 */
  maxQueueSize?: number;
  /** 可选取消信号；触发后立即取消底层订阅并关闭事件流。 */
  signal?: AbortSignal;
}

/** run / resume / resumeAfterApproval 共用的控制选项。 */
export interface RunControlOptions {
  /** 外部取消信号；触发后停止调度新工具、清理定时器并落盘 aborted。 */
  signal?: AbortSignal;
  /** 本次调用的逐事件回调；异常会被隔离，不影响主循环。 */
  onEvent?: RuntimeEventListener;
  /** 仅覆盖本次调用的预算字段（与运行时默认策略合并）。 */
  budget?: Partial<BudgetPolicy>;
}

/** 启动一次新运行的输入。 */
export interface RunInput extends RunControlOptions {
  /** 指定 runId 可用于业务侧幂等与追踪；未指定时由运行时生成 UUID。 */
  runId?: string;
  /** 追加到消息末尾的用户提示词。 */
  prompt?: string;
  /** 可选的已有消息历史（深拷贝后使用）；通常只需要传 prompt。 */
  messages?: Message[];
  /** 业务元数据，随检查点保存。 */
  metadata?: Record<string, unknown>;
}

/** run / resume / resumeAfterApproval / cancel 的统一返回结果。 */
export interface RunResult {
  runId: string;
  status: RunStatus;
  messages: Message[];
  usage: Usage;
  /** 已处理的 LLM 步数。 */
  steps: number;
  toolCalls: number;
  /** 返回结果时对应的检查点版本。 */
  checkpointVersion: number;
  pendingApproval?: PendingApproval;
  error?: RunError;
  finalMessage?: string;
  elapsedMs: number;
}
