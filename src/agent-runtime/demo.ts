/**
 * 可直接运行的 CLI 演示：
 *   npm run demo
 *
 * 覆盖场景：
 * 1. 多轮工具调用（只读工具并发执行）；
 * 2. 参数校验失败 -> 结构化 tool 错误 -> 模型自愈重试；
 * 3. HITL 审批挂起，以及 editArgs / reject / approve 三种决策后恢复执行；
 * 4. 连续相同工具调用触发循环熔断；
 * 5. 达到 max_steps 后落盘，由新的 AgentRuntime 实例从 FileCheckpointStore 续跑完成。
 */

import { randomUUID } from 'node:crypto';
import { rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { z } from 'zod';
import {
  AgentRuntime,
  FileCheckpointStore,
  RunStatus,
  ToolExecutionError,
  ToolRegistry,
} from './index.js';
import type {
  ApprovalAudit,
  AssistantMessage,
  LlmAdapter,
  LlmRequest,
  LlmResponse,
  Message,
  RunResult,
  RuntimeEvent,
  ToolCall,
  ToolMessage,
  Usage,
} from './index.js';

/** 演示断言：失败时抛错并以非零退出码结束。 */
function ensure(condition: unknown, message: string): asserts condition {
  if (!condition) {
    throw new Error(`演示断言失败：${message}`);
  }
}

/** 构造演示用 Usage（costUsd 取极小值，避免触发默认费用预算）。 */
function makeUsage(totalTokens: number, costUsd = 0.0002): Usage {
  const promptTokens = Math.ceil(totalTokens * 0.7);
  return {
    promptTokens,
    completionTokens: totalTokens - promptTokens,
    totalTokens,
    costUsd,
  };
}

/** 构造纯文本 assistant 响应。 */
function textResponse(content: string, totalTokens = 120): LlmResponse {
  return {
    finishReason: 'stop',
    usage: makeUsage(totalTokens),
    message: { role: 'assistant', content },
  };
}

/** 构造带工具调用的 assistant 响应。 */
function toolResponse(toolCalls: ToolCall[], totalTokens = 160): LlmResponse {
  return {
    finishReason: 'tool_calls',
    usage: makeUsage(totalTokens),
    message: { role: 'assistant', content: null, toolCalls },
  };
}

/** 函数式 Mock LLM 适配器；每次 complete 记录请求，便于演示脚本按 step/消息内容编排响应。 */
class MockLlmAdapter implements LlmAdapter {
  private readonly handler: (request: LlmRequest) => LlmResponse | Promise<LlmResponse>;

  constructor(handler: (request: LlmRequest) => LlmResponse | Promise<LlmResponse>) {
    this.handler = handler;
  }

  public async complete(request: LlmRequest): Promise<LlmResponse> {
    return this.handler(request);
  }
}

/** 取最后一条 user 消息之后的所有 tool 消息。 */
function trailingToolMessages(messages: readonly Message[]): ToolMessage[] {
  let lastUserIndex = -1;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i]?.role === 'user') {
      lastUserIndex = i;
      break;
    }
  }
  const result: ToolMessage[] = [];
  for (let i = lastUserIndex + 1; i < messages.length; i += 1) {
    const message = messages[i];
    if (message?.role === 'tool') {
      result.push(message);
    }
  }
  return result;
}

/** 读取 tool 消息 JSON 中的 error.code；非错误或无法解析时返回 undefined。 */
function toolErrorCode(message: ToolMessage | undefined): string | undefined {
  if (message === undefined) {
    return undefined;
  }
  try {
    const parsed: unknown = JSON.parse(message.content) as unknown;
    if (typeof parsed === 'object' && parsed !== null && 'error' in parsed) {
      const error = (parsed as { error?: unknown }).error;
      if (typeof error === 'object' && error !== null && 'code' in error) {
        const code = (error as { code?: unknown }).code;
        return typeof code === 'string' ? code : undefined;
      }
    }
  } catch {
    return undefined;
  }
  return undefined;
}

/** 按 toolCallId 查找 tool 消息。 */
function findToolMessage(messages: readonly Message[], toolCallId: string): ToolMessage | undefined {
  return messages.find(
    (message): message is ToolMessage =>
      message.role === 'tool' && message.toolCallId === toolCallId,
  );
}

/** 记录事件并按“事件类型×次数”输出紧凑摘要，避免演示刷屏。 */
class EventDigest {
  private readonly events: RuntimeEvent[] = [];

  public readonly listener = (event: RuntimeEvent): void => {
    this.events.push(event);
  };

  public format(): string {
    const counts = new Map<string, number>();
    for (const event of this.events) {
      counts.set(event.type, (counts.get(event.type) ?? 0) + 1);
    }
    return [...counts.entries()].map(([type, count]) => `${type}×${count}`).join(', ');
  }

  public list(): readonly RuntimeEvent[] {
    return this.events;
  }
}

/** 演示用工具统计，用于验证“副作用是否真的发生/没有发生”。 */
interface DemoStats {
  weatherCities: string[];
  searchQueries: string[];
  updateCalls: Array<{ id: string; status: 'active' | 'archived'; note?: string }>;
  deleteIds: string[];
}

/** 创建演示工具注册表；每次调用都写入 stats，便于断言幂等、审批与熔断效果。 */
function createRegistry(stats: DemoStats): ToolRegistry {
  const registry = new ToolRegistry();

  registry.register({
    name: 'get_weather',
    description: '查询指定城市的当前天气（只读）',
    effect: 'read',
    schema: z.object({
      city: z.string().min(1, 'city 不能为空'),
    }),
    async execute(input) {
      const city = input.city.trim();
      if (city.length === 0) {
        throw new ToolExecutionError('城市名称不能全为空白', { code: 'INVALID_CITY', retryable: false });
      }
      stats.weatherCities.push(city);
      const conditions: Record<string, string> = { 上海: '晴', 北京: '多云', 深圳: '阵雨' };
      return {
        city,
        condition: conditions[city] ?? '晴间多云',
        temperatureC: city === '北京' ? 26 : 23,
        summary: `${city}当前${conditions[city] ?? '晴间多云'}，体感舒适。`,
      };
    },
  });

  registry.register({
    name: 'search_docs',
    description: '检索内部知识库文档（只读）',
    effect: 'read',
    schema: z.object({
      query: z.string().min(1, 'query 不能为空'),
      limit: z.number().int().min(1).max(5).default(2),
    }),
    async execute(input) {
      stats.searchQueries.push(input.query);
      return {
        query: input.query,
        results: [
          { title: `《${input.query}》概览`, score: 0.93 },
          { title: `《${input.query}》最佳实践`, score: 0.88 },
        ].slice(0, input.limit),
      };
    },
  });

  registry.register({
    name: 'update_record',
    description: '更新业务记录状态（幂等写入，但本演示要求人工审批）',
    effect: 'write_idempotent',
    requiresApproval: true,
    schema: z.object({
      id: z.string().min(1),
      status: z.enum(['active', 'archived']),
      note: z.string().optional(),
    }),
    async execute(input) {
      stats.updateCalls.push({
        id: input.id,
        status: input.status,
        ...(input.note === undefined ? {} : { note: input.note }),
      });
      return { updated: true, ...input };
    },
  });

  registry.register({
    name: 'delete_record',
    description: '永久删除业务记录（不可逆写入，默认强制人工审批且不自动重试）',
    effect: 'write_irreversible',
    schema: z.object({
      id: z.string().min(1),
      reason: z.string().min(3, 'reason 至少 3 个字符'),
    }),
    async execute(input) {
      stats.deleteIds.push(input.id);
      return { deleted: true, id: input.id };
    },
  });

  return registry;
}

function printHeader(index: number, title: string): void {
  console.log(`\n════════ ${index}. ${title} ════════`);
}

// ───────────────────────────── 场景 1：多轮工具调用 ─────────────────────────────
async function scenarioMultiStepTools(store: FileCheckpointStore): Promise<void> {
  printHeader(1, '多轮工具调用');
  const stats: DemoStats = { weatherCities: [], searchQueries: [], updateCalls: [], deleteIds: [] };
  const llm = new MockLlmAdapter((request) => {
    if (request.step === 1) {
      // 第一轮同时发出两个只读工具调用，由执行器有界并发执行。
      return toolResponse([
        { id: 'weather-sh', name: 'get_weather', args: { city: '上海' } },
        { id: 'search-weekend', name: 'search_docs', args: { query: '周末展览', limit: 2 } },
      ]);
    }
    const tools = trailingToolMessages(request.messages);
    ensure(tools.length === 2, '第二轮 LLM 应看到两条 tool 结果');
    return textResponse('上海周末晴朗（约 23°C），已为你找到 2 条展览资料，适合户外活动。', 150);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createRegistry(stats),
    systemPrompt: '你是一个严谨的中文助手；需要实时信息时调用工具。',
    budget: { maxSteps: 6, maxTotalTokens: 5000 },
  });
  const digest = new EventDigest();
  const result = await runtime.run({
    runId: 'demo-multi-step',
    prompt: '上海周末天气如何？顺便找两篇周末展览资料。',
    onEvent: digest.listener,
  });
  ensure(result.status === RunStatus.Completed, '多轮工具调用应正常完成');
  ensure(result.finalMessage?.includes('上海') === true, '最终回答应包含天气结论');
  ensure(result.toolCalls === 2 && result.steps === 2, '应执行 2 次工具调用、经过 2 步 LLM');
  console.log(`状态: ${result.status} | steps=${result.steps} | toolCalls=${result.toolCalls}`);
  console.log(`最终回答: ${result.finalMessage}`);
  console.log(`事件摘要: ${digest.format()}`);
}

// ───────────────────────────── 场景 2：参数校验失败自愈 ─────────────────────────────
async function scenarioValidationSelfHeal(store: FileCheckpointStore): Promise<void> {
  printHeader(2, '参数校验失败自愈');
  const stats: DemoStats = { weatherCities: [], searchQueries: [], updateCalls: [], deleteIds: [] };
  let observedInvalid = false;
  const llm = new MockLlmAdapter((request) => {
    if (request.step === 1) {
      // 故意发送空 city，触发 zod 校验失败；执行器不会进入 handler。
      return toolResponse([{ id: 'bad-weather', name: 'get_weather', args: { city: '' } }]);
    }
    const tools = trailingToolMessages(request.messages);
    const badResult = findToolMessage(request.messages, 'bad-weather');
    if (!observedInvalid) {
      ensure(toolErrorCode(badResult) === 'INVALID_ARGUMENTS', '错误 tool 消息应包含 INVALID_ARGUMENTS');
      ensure(badResult?.isError === true, '校验失败应标记 isError=true');
      observedInvalid = true;
      // 模拟模型阅读结构化错误后修正参数并重试。
      return toolResponse([{ id: 'good-weather', name: 'get_weather', args: { city: '北京' } }]);
    }
    ensure(tools.some((message) => message.toolCallId === 'good-weather' && message.isError !== true), '修正后的调用应成功');
    return textResponse('北京当前多云，气温约 26°C。', 110);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createRegistry(stats),
    budget: { maxSteps: 6, maxTotalTokens: 5000 },
  });
  const result = await runtime.run({
    runId: 'demo-validation-heal',
    prompt: '查询北京天气。',
  });
  ensure(result.status === RunStatus.Completed, '参数自愈后应正常完成');
  ensure(observedInvalid, '模型应观察到 INVALID_ARGUMENTS 错误');
  ensure(stats.weatherCities.length === 1 && stats.weatherCities[0] === '北京', '只有修正后的调用应进入业务 handler');
  const bad = findToolMessage(result.messages, 'bad-weather');
  ensure(bad?.meta?.errorCode === 'INVALID_ARGUMENTS', 'tool 消息 meta 应记录错误码');
  console.log(`状态: ${result.status} | 业务 handler 实际调用次数=${stats.weatherCities.length}`);
  console.log(`错误 tool 响应(节选): ${bad?.content.slice(0, 150)}...`);
  console.log(`最终回答: ${result.finalMessage}`);
}

// ───────────────────────────── 场景 3：HITL 审批 ─────────────────────────────
async function scenarioHitl(store: FileCheckpointStore): Promise<void> {
  printHeader(3, 'HITL 审批：editArgs / reject / approve');
  const stats: DemoStats = { weatherCities: [], searchQueries: [], updateCalls: [], deleteIds: [] };
  const llm = new MockLlmAdapter((request) => {
    if (request.step === 1) {
      return toolResponse([
        { id: 'call-update', name: 'update_record', args: { id: 'rec-1', status: 'archived' } },
        { id: 'call-delete-1', name: 'delete_record', args: { id: 'rec-2', reason: '疑似重复记录' } },
        { id: 'call-delete-2', name: 'delete_record', args: { id: 'rec-3', reason: '已确认废弃' } },
      ]);
    }
    const tools = trailingToolMessages(request.messages);
    ensure(tools.length === 3, '审批恢复后模型应看到全部 3 条 tool 响应');
    const rejected = findToolMessage(request.messages, 'call-delete-1');
    ensure(toolErrorCode(rejected) === 'TOOL_REJECTED', 'reject 的调用必须得到 TOOL_REJECTED tool 响应');
    return textResponse('审批结算完成：rec-1 保留为 active，rec-2 未删除，rec-3 已删除。', 140);
  });
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createRegistry(stats),
    budget: { maxSteps: 6, maxTotalTokens: 5000 },
  });
  const waiting = await runtime.run({
    runId: 'demo-hitl',
    prompt: '归档 rec-1，并清理 rec-2、rec-3。',
  });
  ensure(waiting.status === RunStatus.WaitingApproval, '含 write_irreversible / requiresApproval 工具时应挂起');
  ensure(waiting.pendingApproval?.calls.length === 3, 'pendingApproval 应保存整批 3 个调用');
  ensure(stats.updateCalls.length === 0 && stats.deleteIds.length === 0, '等待审批期间不得执行任何工具');
  const remainingAtStart = waiting.pendingApproval.calls.filter(
    (call) => call.requiresApproval && call.approval === undefined,
  ).length;
  ensure(remainingAtStart === 3, '应有 3 个待审批调用');
  console.log(`挂起状态: ${waiting.status} | 待审批调用数=${remainingAtStart} | 业务副作用=0`);

  // 决策 1：editArgs——记录审计、替换待执行参数；仍有 2 个未决审批，所以继续挂起。
  const afterEdit = await runtime.resumeAfterApproval('demo-hitl', {
    toolCallId: 'call-update',
    action: 'editArgs',
    editedArgs: { id: 'rec-1', status: 'active', note: '人工核对：记录仍在使用' },
    reason: '记录仍在使用，不能归档，改为保留并补充备注',
    decidedBy: 'ops-reviewer',
  });
  ensure(afterEdit.status === RunStatus.WaitingApproval, '仍有未决审批时应保持挂起');
  ensure(stats.updateCalls.length === 0, '审批未全部完成时不得提前执行 editArgs 工具');
  console.log(`editArgs 已记录，剩余审批=${afterEdit.pendingApproval?.calls.filter((c) => c.requiresApproval && c.approval === undefined).length ?? 0}`);

  // 决策 2：reject——模型之后必须看到结构化 TOOL_REJECTED 响应。
  const afterReject = await runtime.resumeAfterApproval('demo-hitl', {
    toolCallId: 'call-delete-1',
    action: 'reject',
    reason: '证据不足，暂不删除',
    decidedBy: 'ops-reviewer',
  });
  ensure(afterReject.status === RunStatus.WaitingApproval, '剩余 1 个审批时应保持挂起');
  ensure(stats.deleteIds.length === 0, 'reject 后仍不得执行任何删除');

  // 决策 3：approve——全部审批完成，整批工具按原始顺序结算，随后恢复 LLM。
  const digest = new EventDigest();
  const resumed = await runtime.resumeAfterApproval(
    'demo-hitl',
    { toolCallId: 'call-delete-2', action: 'approve', decidedBy: 'ops-approver' },
    { onEvent: digest.listener },
  );
  ensure(resumed.status === RunStatus.Completed, '审批全部完成后应继续执行并完成');
  // 前面的 ensure 断言会把属性 length 收窄为字面量 0；通过函数调用取回宽泛 number，
  // 避免异步回调中的真实变更被 TypeScript 误判为不可能。
  const updateCount = Number(stats.updateCalls.length);
  const deleteCount = Number(stats.deleteIds.length);
  ensure(
    updateCount === 1 &&
      stats.updateCalls[0]?.status === 'active' &&
      stats.updateCalls[0]?.note === '人工核对：记录仍在使用',
    'update_record 应仅执行一次，且使用 editArgs 后的参数',
  );
  ensure(
    deleteCount === 1 && stats.deleteIds[0] === 'rec-3',
    '仅被 approve 的 rec-3 应被删除；被 reject 的 rec-2 不得删除',
  );
  const updateTool = findToolMessage(resumed.messages, 'call-update');
  const rejectedTool = findToolMessage(resumed.messages, 'call-delete-1');
  const audit: ApprovalAudit | undefined = updateTool?.meta?.approval;
  ensure(updateTool?.meta?.approved === true && audit?.action === 'editArgs', 'tool 消息应携带 editArgs 审批审计');
  ensure(
    audit?.originalArgs?.status === 'archived' && audit?.editedArgs?.status === 'active',
    '审计应同时保留原始参数与编辑后参数',
  );
  ensure(
    rejectedTool?.isError === true && rejectedTool.meta?.errorCode === 'TOOL_REJECTED',
    'reject 调用应补齐 TOOL_REJECTED 的 tool 消息',
  );
  console.log(`状态: ${resumed.status} | update_record=${JSON.stringify(stats.updateCalls)}`);
  console.log(`delete_record 实际删除: ${JSON.stringify(stats.deleteIds)}（rec-2 被拒绝，因此未删除）`);
  console.log(`审计: action=${audit?.action ?? 'n/a'} reason="${audit?.reason ?? ''}"`);
  console.log(`恢复阶段事件摘要: ${digest.format()}`);
  console.log(`最终回答: ${resumed.finalMessage}`);
}

// ───────────────────────────── 场景 4：死循环熔断 ─────────────────────────────
async function scenarioLoopBreaker(store: FileCheckpointStore): Promise<void> {
  printHeader(4, '死循环熔断');
  const stats: DemoStats = { weatherCities: [], searchQueries: [], updateCalls: [], deleteIds: [] };
  const llm = new MockLlmAdapter((request) =>
    // 模型陷入死循环：每一步都用完全相同的参数调用同一个工具，仅 call id 改变。
    toolResponse([{ id: `loop-weather-${request.step}`, name: 'get_weather', args: { city: '深圳' } }]),
  );
  const runtime = new AgentRuntime({
    llm,
    checkpointStore: store,
    tools: createRegistry(stats),
    budget: { maxSteps: 10, maxTotalTokens: 5000 },
    loopDetector: { maxRepeatedCalls: 2, maxRepeatedErrors: 3 },
  });
  const digest = new EventDigest();
  const result = await runtime.run({
    runId: 'demo-loop',
    prompt: '一直查询深圳天气，直到得到答案。',
    onEvent: digest.listener,
  });
  ensure(result.status === RunStatus.Error, '连续重复工具调用达到阈值应熔断为 error');
  ensure(result.error?.code === 'loop_detected' && result.error.suggestion !== undefined, '应返回 loop_detected 与纠错建议');
  ensure(stats.weatherCities.length === 1, '第二次相同调用必须在执行前被熔断，handler 只能执行 1 次');
  const loopEvent = digest.list().find((event) => event.type === 'loop_detected');
  ensure(loopEvent !== undefined && loopEvent.type === 'loop_detected', '应发出 loop_detected 事件');
  ensure(loopEvent.toolCallId === 'loop-weather-2' && loopEvent.step === 2, 'loop_detected 应关联 step 与 toolCallId');
  const tripped = findToolMessage(result.messages, 'loop-weather-2');
  ensure(toolErrorCode(tripped) === 'LOOP_DETECTED', '熔断调用应得到 LOOP_DETECTED 的 tool 消息');
  console.log(`状态: ${result.status} | error.code=${result.error.code} | handler 实际调用=${stats.weatherCities.length}`);
  console.log(`熔断事件: step=${loopEvent.step} toolCallId=${loopEvent.toolCallId}`);
  console.log(`说明: ${result.error.message}`);
  console.log(`纠错建议: ${result.error.suggestion}`);
  console.log(`事件摘要: ${digest.format()}`);
}

// ───────────────────────────── 场景 5：检查点续跑 ─────────────────────────────
async function scenarioCheckpointResume(store: FileCheckpointStore): Promise<void> {
  printHeader(5, '检查点续跑（max_steps -> 新运行时实例 resume）');
  const stats: DemoStats = { weatherCities: [], searchQueries: [], updateCalls: [], deleteIds: [] };
  const tools = createRegistry(stats);
  const handler = (request: LlmRequest): LlmResponse => {
    const toolsSoFar = trailingToolMessages(request.messages);
    if (toolsSoFar.length === 0) {
      return toolResponse([{ id: 'resume-search-1', name: 'search_docs', args: { query: 'Agent Runtime 设计' } }]);
    }
    if (toolsSoFar.length === 1) {
      return toolResponse([{ id: 'resume-search-2', name: 'search_docs', args: { query: 'Checkpoint 续跑' } }]);
    }
    return textResponse('资料整理完成：已检索 Agent Runtime 设计与 Checkpoint 续跑两份资料。', 130);
  };
  const runId = 'demo-checkpoint-resume';
  const runtime1 = new AgentRuntime({
    llm: new MockLlmAdapter(handler),
    checkpointStore: store,
    tools,
    // 故意只允许 2 步：第 2 步工具执行完后，模型还需要第 3 步才能给出最终回答。
    budget: { maxSteps: 2, maxTotalTokens: 5000 },
  });
  const paused = await runtime1.run({
    runId,
    prompt: '请整理 Agent Runtime 设计与 Checkpoint 续跑资料。',
  });
  ensure(paused.status === RunStatus.MaxSteps, '达到 maxSteps 应以 max_steps 结束');
  ensure(paused.steps === 2 && paused.toolCalls === 2, '暂停前应完成 2 步 LLM 与 2 次工具调用');
  ensure(paused.finalMessage === undefined, '暂停时不应有最终回答');
  ensure(stats.searchQueries.length === 2, '两次检索应在暂停前完成');
  console.log(`第一次运行: status=${paused.status} | steps=${paused.steps} | 检查点版本=${paused.checkpointVersion}`);
  console.log(`错误提示: ${paused.error?.message ?? ''}`);

  // 模拟进程重启：创建全新的 AgentRuntime 实例，仅共享持久化目录与工具注册表。
  const digest = new EventDigest();
  const runtime2 = new AgentRuntime({
    llm: new MockLlmAdapter(handler),
    checkpointStore: store,
    tools,
    budget: { maxSteps: 2, maxTotalTokens: 5000 },
  });
  const resumed = await runtime2.resume(runId, {
    budget: { maxSteps: 5 },
    onEvent: digest.listener,
  });
  ensure(resumed.status === RunStatus.Completed, '提高 maxSteps 后续跑应完成');
  ensure(resumed.steps === 3, '续跑后应进入第 3 步并完成');
  ensure(stats.searchQueries.length === 2, '续跑不应重复执行前两步已结算的工具调用');
  const listed = await store.list();
  ensure(listed.includes(runId), 'FileCheckpointStore.list() 应包含该 runId');
  console.log(`续跑运行: status=${resumed.status} | steps=${resumed.steps} | 检查点版本=${resumed.checkpointVersion}`);
  console.log(`续跑事件摘要: ${digest.format()}`);
  console.log(`最终回答: ${resumed.finalMessage}`);
}

async function main(): Promise<void> {
  const directory = join(tmpdir(), `agent-runtime-demo-${randomUUID()}`);
  const store = new FileCheckpointStore({ directory });
  console.log('Agent Runtime 演示开始');
  console.log(`检查点目录: ${directory}`);
  try {
    await scenarioMultiStepTools(store);
    await scenarioValidationSelfHeal(store);
    await scenarioHitl(store);
    await scenarioLoopBreaker(store);
    await scenarioCheckpointResume(store);
    console.log('\n✅ 全部 5 个演示场景通过。');
  } finally {
    // 清理演示产生的临时检查点目录；即使场景失败也执行。
    await rm(directory, { recursive: true, force: true }).catch(() => undefined);
  }
}

main().catch((error: unknown) => {
  console.error('\n❌ 演示失败：', error);
  process.exitCode = 1;
});
