/**
 * 检查点存储层。
 *
 * 并发模型：
 * 1. 所有写入都必须携带 expectedVersion。存储层在锁内比较当前版本，
 *    不一致时抛出 VersionConflictError（乐观锁）。
 * 2. MemoryCheckpointStore 通过同步的“比较后写入”保证单进程内的原子性。
 * 3. FileCheckpointStore 同时使用进程内按 runId 排队的互斥队列与跨进程锁文件，
 *    并通过“同目录临时文件 + fsync + rename”实现原子替换，避免读到半截 JSON。
 *
 * 外部存储（Redis / Postgres）只需实现 CheckpointStore 接口即可替换本层。
 */

import { createHash, randomUUID } from 'node:crypto';
import { mkdir, open, readFile, readdir, rename, stat, unlink } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { RunStatus, VersionConflictError } from './types.js';
import type { AgentCheckpoint } from './types.js';

/** 检查点存储接口：按 runId 读取、带版本校验保存、按 runId 清理。 */
export interface CheckpointStore {
  /** 读取检查点深拷贝；不存在时返回 undefined。 */
  load(runId: string): Promise<AgentCheckpoint | undefined>;
  /**
   * 带乐观锁保存检查点。
   * @param checkpoint 待保存快照（会深拷贝，不会保留调用方引用）
   * @param expectedVersion 期望的旧版本；0 表示仅允许创建新记录
   * @returns 实际落盘的快照深拷贝，version = expectedVersion + 1
   * @throws VersionConflictError 版本不一致或创建时已存在同 runId 记录
   */
  save(checkpoint: AgentCheckpoint, expectedVersion: number): Promise<AgentCheckpoint>;
  /**
   * 删除检查点。未传 expectedVersion 时强制删除；传入时做版本校验。
   * @returns 是否存在并被删除；不存在返回 false
   * @throws VersionConflictError 传入的 expectedVersion 与实际版本不一致
   */
  delete(runId: string, expectedVersion?: number): Promise<boolean>;
  /** 列出当前存储中的全部 runId（排序后返回）。 */
  list(): Promise<string[]>;
}

/** 锁文件等待超时；表示另一个进程长时间占用同一 runId 的写锁。 */
export class CheckpointLockTimeoutError extends Error {
  public readonly runId: string;
  public readonly lockPath: string;

  constructor(runId: string, lockPath: string, timeoutMs: number) {
    super(`获取检查点写锁超时：runId=${runId}，已等待 ${timeoutMs}ms（lock=${lockPath}）`);
    this.name = 'CheckpointLockTimeoutError';
    this.runId = runId;
    this.lockPath = lockPath;
  }
}

/** 检查点文件内容损坏或结构不合法。 */
export class CheckpointCorruptionError extends Error {
  public readonly filePath: string;

  constructor(filePath: string, reason: string) {
    super(`检查点文件损坏：${filePath}（${reason}）`);
    this.name = 'CheckpointCorruptionError';
    this.filePath = filePath;
  }
}

/** 判断未知值是否为普通记录对象（非 null、非数组）。 */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** 从 unknown 异常中安全读取 errno 风格的字符串 code。 */
function getErrorCode(error: unknown): string | undefined {
  if (!isRecord(error)) {
    return undefined;
  }
  return typeof error.code === 'string' ? error.code : undefined;
}

/** 校验 expectedVersion 必须是非负整数。 */
function assertExpectedVersion(expectedVersion: number): void {
  if (!Number.isInteger(expectedVersion) || expectedVersion < 0) {
    throw new RangeError(`expectedVersion 必须是非负整数，实际为 ${String(expectedVersion)}`);
  }
}

/** 校验 runId 必须是非空字符串。 */
function assertRunId(runId: string): void {
  if (typeof runId !== 'string' || runId.trim().length === 0) {
    throw new TypeError('runId 必须是非空字符串');
  }
}

/**
 * 乐观锁核心校验：
 * - actualVersion 为 null 表示记录不存在，此时只有 expectedVersion=0 才允许创建；
 * - 记录存在时 expectedVersion 必须与实际版本完全相等。
 */
function assertVersionMatch(
  runId: string,
  expectedVersion: number,
  actualVersion: number | null,
): void {
  const matched = actualVersion === null ? expectedVersion === 0 : actualVersion === expectedVersion;
  if (!matched) {
    throw new VersionConflictError(runId, expectedVersion, actualVersion);
  }
}

/** 可 await 的定时器；仅用于锁重试等待。 */
function delay(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

/** 判断字符串是否为合法 RunStatus 枚举值。 */
function isRunStatus(value: unknown): value is RunStatus {
  return (
    typeof value === 'string' &&
    (Object.values(RunStatus) as string[]).includes(value)
  );
}

/**
 * 对 JSON.parse 的 unknown 结果做基础结构校验。
 * 这里只验证运行时依赖的顶层字段；消息与审批结构由运行时自身维护。
 */
function decodeCheckpoint(raw: string, filePath: string): AgentCheckpoint {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw) as unknown;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new CheckpointCorruptionError(filePath, `JSON 解析失败：${message}`);
  }
  if (!isRecord(parsed)) {
    throw new CheckpointCorruptionError(filePath, '顶层必须是对象');
  }
  const valid =
    typeof parsed.runId === 'string' &&
    parsed.runId.length > 0 &&
    typeof parsed.version === 'number' &&
    Number.isInteger(parsed.version) &&
    parsed.version >= 1 &&
    isRunStatus(parsed.status) &&
    Array.isArray(parsed.messages) &&
    typeof parsed.steps === 'number' &&
    typeof parsed.toolCalls === 'number' &&
    isRecord(parsed.usage) &&
    typeof parsed.elapsedMs === 'number' &&
    typeof parsed.startedAt === 'string' &&
    typeof parsed.updatedAt === 'string' &&
    isRecord(parsed.metadata);
  if (!valid) {
    throw new CheckpointCorruptionError(filePath, '缺少必要字段或字段类型不合法');
  }
  // 通过顶层结构守卫后，才允许断言为 AgentCheckpoint；内部不引入 any。
  return parsed as unknown as AgentCheckpoint;
}

/**
 * 内存检查点存储。
 * 所有读写均做 structuredClone，防止调用方绕过 save 直接修改存储内部状态。
 */
export class MemoryCheckpointStore implements CheckpointStore {
  private readonly records = new Map<string, AgentCheckpoint>();

  public async load(runId: string): Promise<AgentCheckpoint | undefined> {
    assertRunId(runId);
    const current = this.records.get(runId);
    return current === undefined ? undefined : structuredClone(current);
  }

  public async save(
    checkpoint: AgentCheckpoint,
    expectedVersion: number,
  ): Promise<AgentCheckpoint> {
    assertRunId(checkpoint.runId);
    assertExpectedVersion(expectedVersion);
    // 关键并发区：从读取当前版本到写入新版本之间没有任何 await，
    // 因此在 Node.js 单线程事件循环中形成天然的原子“比较并交换”。
    const existing = this.records.get(checkpoint.runId);
    assertVersionMatch(checkpoint.runId, expectedVersion, existing?.version ?? null);
    const stored = structuredClone(checkpoint);
    stored.version = expectedVersion + 1;
    this.records.set(stored.runId, stored);
    return structuredClone(stored);
  }

  public async delete(runId: string, expectedVersion?: number): Promise<boolean> {
    assertRunId(runId);
    if (expectedVersion !== undefined) {
      assertExpectedVersion(expectedVersion);
    }
    const existing = this.records.get(runId);
    if (existing === undefined) {
      return false;
    }
    if (expectedVersion !== undefined && existing.version !== expectedVersion) {
      throw new VersionConflictError(runId, expectedVersion, existing.version);
    }
    this.records.delete(runId);
    return true;
  }

  public async list(): Promise<string[]> {
    return [...this.records.keys()].sort();
  }
}

/** FileCheckpointStore 的可选参数。 */
export interface FileCheckpointStoreOptions {
  /** 检查点目录；不存在时自动递归创建。 */
  directory: string;
  /** 获取跨进程写锁的最长等待时间（毫秒），默认 5000。 */
  lockTimeoutMs?: number;
  /** 跨进程锁重试间隔（毫秒），默认 20。 */
  lockRetryMs?: number;
  /** 锁文件超过该时长视为崩溃遗留，可被清理，默认 30000。 */
  staleLockMs?: number;
}

/** 跨进程锁文件中记录的内容。 */
interface LockFileContent {
  pid: number;
  token: string;
  createdAt: number;
}

/** 锁内容健康检查结果：valid 可解析且字段合法；corrupt 空/半截/字段非法。 */
export type LockHealth = 'valid' | 'corrupt';

/**
 * 解析并校验锁文件内容。
 * 合法条件：pid 为正整数、token 为非空且长度 8..256 的字符串（无空白）、
 * createdAt 为有限正数且不超过当前时间 + 允许时钟偏差（默认 5 分钟）。
 * 空文件、半截 JSON、字段缺失/类型错误一律返回 null（corrupt），由锁健康策略决定等待或清理。
 */
export function parseLockContent(raw: string, now: number = Date.now()): LockFileContent | null {
  if (raw.trim().length === 0) {
    return null;
  }
  try {
    const parsed: unknown = JSON.parse(raw) as unknown;
    if (!isRecord(parsed)) {
      return null;
    }
    const { pid, token, createdAt } = parsed;
    if (typeof pid !== 'number' || !Number.isInteger(pid) || pid <= 0) {
      return null;
    }
    if (
      typeof token !== 'string' ||
      token.length < 8 ||
      token.length > 256 ||
      /\s/.test(token)
    ) {
      return null;
    }
    if (
      typeof createdAt !== 'number' ||
      !Number.isFinite(createdAt) ||
      createdAt <= 0 ||
      createdAt > now + 5 * 60_000
    ) {
      return null;
    }
    return { pid, token, createdAt };
  } catch {
    // 空内容/半截 JSON：可能刚创建尚未写完，也可能写入进程已崩溃。
    return null;
  }
}

/** 判断指定 pid 的进程是否仍存活（仅用于辅助判断过期锁；权限错误保守视为存活）。 */
function isProcessAlive(pid: number): boolean {
  if (pid === process.pid) {
    return true;
  }
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    const code = getErrorCode(error);
    // ESRCH：进程不存在；EPERM/EACCES：进程存在但无权发信号，保守视为存活。
    return code !== 'ESRCH';
  }
}

/** 锁健康判定结果。 */
interface LockInspection {
  raw: string;
  mtimeMs: number;
  parsed: LockFileContent | null;
  stale: boolean;
  reason: string;
}

/**
 * 文件检查点存储。
 *
 * 文件名使用 sha256(runId) 映射，避免 runId 中的路径分隔符或特殊字符造成路径穿越。
 * 实际 runId 保存在 JSON 内容中，list() 通过读取内容恢复。
 */
export class FileCheckpointStore implements CheckpointStore {
  private readonly directory: string;
  private readonly lockTimeoutMs: number;
  private readonly lockRetryMs: number;
  private readonly staleLockMs: number;
  /** 进程内按 runId 串行化的队尾 Promise；避免同进程并发写互相争抢锁文件。 */
  private readonly queues = new Map<string, Promise<void>>();

  constructor(options: FileCheckpointStoreOptions) {
    if (options.directory.trim().length === 0) {
      throw new TypeError('FileCheckpointStore.directory 不能为空');
    }
    this.directory = options.directory;
    this.lockTimeoutMs = Math.max(1, options.lockTimeoutMs ?? 5000);
    this.lockRetryMs = Math.max(1, options.lockRetryMs ?? 20);
    this.staleLockMs = Math.max(1, options.staleLockMs ?? 30_000);
  }

  public async load(runId: string): Promise<AgentCheckpoint | undefined> {
    assertRunId(runId);
    const filePath = this.filePathFor(runId);
    try {
      const raw = await readFile(filePath, 'utf8');
      return decodeCheckpoint(raw, filePath);
    } catch (error) {
      // 只有文件不存在才视为“无检查点”；锁竞争、权限、损坏均向上抛出。
      if (getErrorCode(error) === 'ENOENT') {
        return undefined;
      }
      throw error;
    }
  }

  public async save(
    checkpoint: AgentCheckpoint,
    expectedVersion: number,
  ): Promise<AgentCheckpoint> {
    assertRunId(checkpoint.runId);
    assertExpectedVersion(expectedVersion);
    const runId = checkpoint.runId;
    return this.withRunLock(runId, async () => {
      // 关键并发区：进程内互斥 + 跨进程锁文件双重保护下完成版本比较与原子写入。
      const existing = await this.load(runId);
      assertVersionMatch(runId, expectedVersion, existing?.version ?? null);
      const stored = structuredClone(checkpoint);
      stored.version = expectedVersion + 1;
      const filePath = this.filePathFor(runId);
      await this.atomicWrite(filePath, `${JSON.stringify(stored)}\n`);
      return structuredClone(stored);
    });
  }

  public async delete(runId: string, expectedVersion?: number): Promise<boolean> {
    assertRunId(runId);
    if (expectedVersion !== undefined) {
      assertExpectedVersion(expectedVersion);
    }
    return this.withRunLock(runId, async () => {
      const existing = await this.load(runId);
      if (existing === undefined) {
        return false;
      }
      if (expectedVersion !== undefined && existing.version !== expectedVersion) {
        throw new VersionConflictError(runId, expectedVersion, existing.version);
      }
      const filePath = this.filePathFor(runId);
      try {
        await unlink(filePath);
        return true;
      } catch (error) {
        if (getErrorCode(error) === 'ENOENT') {
          return false;
        }
        throw error;
      }
    });
  }

  public async list(): Promise<string[]> {
    let entries: string[];
    try {
      entries = await readdir(this.directory);
    } catch (error) {
      if (getErrorCode(error) === 'ENOENT') {
        return [];
      }
      throw error;
    }
    const runIds: string[] = [];
    for (const entry of entries) {
      // 仅读取最终检查点文件；.lock、.tmp、.stale.* 均被忽略。
      if (!entry.endsWith('.json')) {
        continue;
      }
      const filePath = join(this.directory, entry);
      const raw = await readFile(filePath, 'utf8');
      const checkpoint = decodeCheckpoint(raw, filePath);
      runIds.push(checkpoint.runId);
    }
    return runIds.sort();
  }

  /** runId -> 目录内固定 JSON 文件路径（sha256 防止路径穿越）。 */
  private filePathFor(runId: string): string {
    const digest = createHash('sha256').update(runId, 'utf8').digest('hex');
    return join(this.directory, `${digest}.json`);
  }

  /**
   * 进程内按 runId 排队的互斥队列。
   * 队列中的 Promise 永不 reject，避免一次失败污染后续等待者。
   */
  private async withProcessMutex<T>(runId: string, task: () => Promise<T>): Promise<T> {
    const previous = this.queues.get(runId) ?? Promise.resolve();
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const tail = previous.then(() => gate);
    this.queues.set(runId, tail);
    await previous;
    try {
      return await task();
    } finally {
      release();
      // 只有自己仍是队尾时才清理，避免误删后续排队者写入的队尾。
      if (this.queues.get(runId) === tail) {
        this.queues.delete(runId);
      }
    }
  }

  /** 进程内互斥 + 跨进程锁文件 + 目录创建。 */
  private async withRunLock<T>(runId: string, task: () => Promise<T>): Promise<T> {
    return this.withProcessMutex(runId, async () => {
      await mkdir(this.directory, { recursive: true });
      const lockPath = `${this.filePathFor(runId)}.lock`;
      const token = randomUUID();
      await this.acquireFileLock(runId, lockPath, token);
      try {
        return await task();
      } finally {
        await this.releaseFileLock(lockPath, token);
      }
    });
  }

  /**
   * 使用 O_EXCL（'wx'）原子创建锁文件，实现跨进程互斥。
   * 若锁文件已存在：未超时则等待；超过 staleLockMs 则隔离清理后重试。
   */
  private async acquireFileLock(runId: string, lockPath: string, token: string): Promise<void> {
    const deadline = Date.now() + this.lockTimeoutMs;
    const content: LockFileContent = { pid: process.pid, token, createdAt: Date.now() };
    for (;;) {
      let acquired = false;
      let handle: Awaited<ReturnType<typeof open>> | undefined;
      try {
        handle = await open(lockPath, 'wx');
        acquired = true;
      } catch (error) {
        const code = getErrorCode(error);
        if (code !== 'EEXIST') {
          throw error;
        }
      }
      if (acquired && handle !== undefined) {
        try {
          await handle.writeFile(JSON.stringify(content), 'utf8');
          await handle.sync();
          await handle.close();
          return;
        } catch (error) {
          // 写入/同步失败：关闭句柄并清理本次创建的半截锁文件，避免留下无法识别的残留锁。
          await handle.close().catch(() => undefined);
          await unlink(lockPath).catch(() => undefined);
          throw error;
        }
      }
      // 锁已存在：先做健康检查，判断是否是崩溃进程遗留的过期/损坏锁。
      await this.tryRemoveStaleLock(lockPath);
      if (Date.now() >= deadline) {
        throw new CheckpointLockTimeoutError(runId, lockPath, this.lockTimeoutMs);
      }
      await delay(this.lockRetryMs);
    }
  }

  /**
   * 检查锁文件健康状态并判断是否可安全清理：
   * - 读取内容与 mtime（ENOENT 表示锁已释放，直接返回 undefined）；
   * - 无法解析/空/半截/字段非法视为 corrupt；新鲜 corrupt 文件给予写锁宽限，超过 corruptGraceMs 才视为过期；
   * - mtime 过旧（> staleLockMs）或处于异常未来时间（> 5 秒偏差）视为过期；
   * - 内容合法但 createdAt 来自异常未来时间视为损坏锁；
   * - 同 pid 的锁：同一进程内可能另有活动实例持有，只有超过 staleLockMs 或进程已不存在时才判定过期；
   * - 进程已不存在（ESRCH）且锁已存在一小段时间，视为崩溃遗留。
   */
  private async inspectLock(lockPath: string): Promise<LockInspection | undefined> {
    let raw: string;
    let mtimeMs: number;
    try {
      raw = await readFile(lockPath, 'utf8');
      mtimeMs = (await stat(lockPath)).mtimeMs;
    } catch (error) {
      if (getErrorCode(error) === 'ENOENT') {
        return undefined;
      }
      throw error;
    }
    const now = Date.now();
    const parsed = parseLockContent(raw, now);
    const ageMs = now - mtimeMs;
    const corruptGraceMs = Math.min(1000, this.staleLockMs);
    const futureSkewMs = 5_000;

    let stale = false;
    let reason = 'active';

    if (ageMs > this.staleLockMs) {
      stale = true;
      reason = `锁文件超过 staleLockMs=${this.staleLockMs}ms 未更新`;
    } else if (ageMs < -futureSkewMs) {
      // mtime 位于异常未来时间：正常写入不会产生，按损坏锁清理，避免锁永久无法过期。
      stale = true;
      reason = `锁文件 mtime 位于未来（偏差 ${Math.round(-ageMs)}ms），视为异常锁`;
    } else if (parsed === null) {
      if (ageMs > corruptGraceMs) {
        stale = true;
        reason = `锁文件内容为空/损坏且已持续 ${Math.max(0, Math.round(ageMs))}ms`;
      } else {
        reason = '锁文件可能正在写入，暂不清理';
      }
    } else if (parsed.createdAt > now + 5 * 60_000) {
      stale = true;
      reason = '锁文件 createdAt 位于异常未来时间，视为损坏锁';
    } else if (parsed.pid !== process.pid && !isProcessAlive(parsed.pid)) {
      // 持有进程已不存在：给予极短宽限避免误判刚退出/正在交接的锁。
      if (ageMs > Math.max(this.lockRetryMs * 2, 50)) {
        stale = true;
        reason = `持锁进程 pid=${parsed.pid} 已不存在`;
      }
    } else if (parsed.pid === process.pid) {
      // 同 pid 健康检查：同进程可能并发运行多个 FileCheckpointStore 实例，
      // 因此仅当锁文件已超过 staleLockMs（上面已判断）才清理，活跃锁保持不动。
      reason = '同进程活动锁';
    }
    return { raw, mtimeMs, parsed, stale, reason };
  }

  /**
   * 尝试移除过期/损坏锁：先 rename 到唯一隔离名，再比较内容是否与判定时一致。
   * 若内容已变化（说明我们误判了刚创建的新锁），立即恢复原锁，避免破坏互斥；
   * 无论成功失败都清理隔离副本，确保目录不残留 .stale.* 文件。
   */
  private async tryRemoveStaleLock(lockPath: string): Promise<void> {
    const inspection = await this.inspectLock(lockPath);
    if (inspection === undefined || !inspection.stale) {
      return;
    }
    const quarantinePath = `${lockPath}.stale.${randomUUID()}`;
    try {
      await rename(lockPath, quarantinePath);
    } catch (error) {
      const code = getErrorCode(error);
      // 其他竞争者已先移除或锁已释放：直接返回，由外层重试创建。
      if (code === 'ENOENT' || code === 'EPERM' || code === 'EACCES') {
        return;
      }
      throw error;
    }
    let restored = false;
    try {
      const movedContent = await readFile(quarantinePath, 'utf8');
      if (movedContent === inspection.raw) {
        // 确认是同一份过期锁，安全删除隔离文件。
        return;
      }
      // 内容不一致：尝试把误隔离的新锁恢复回原路径。
      try {
        await rename(quarantinePath, lockPath);
        restored = true;
      } catch {
        // 恢复失败说明已有新的锁持有者；清理隔离副本即可。
      }
    } catch (error) {
      if (getErrorCode(error) !== 'ENOENT') {
        throw error;
      }
    } finally {
      // 只要隔离文件仍存在（内容一致待删 / 恢复失败 / 读取异常），都尝试清理，避免残留。
      if (!restored) {
        await unlink(quarantinePath).catch(() => undefined);
      }
    }
  }

  /** 仅当锁文件中的 token 属于自己时才删除，避免误解锁他人。 */
  private async releaseFileLock(lockPath: string, token: string): Promise<void> {
    try {
      const raw = await readFile(lockPath, 'utf8');
      const parsed = parseLockContent(raw);
      if (parsed !== null) {
        // 锁内容可解析且 token 不属于自己：说明锁已被他人重新持有，不能删除。
        if (parsed.token !== token) {
          return;
        }
      } else {
        // 空文件/半截内容：可能是自己写入失败，也可能是他人正在写入新锁。
        // 短暂等待后重读，若内容变化或变为合法锁则放弃删除，避免误解锁。
        await delay(Math.min(this.lockRetryMs, 10));
        const reread = await readFile(lockPath, 'utf8').catch(() => undefined);
        if (reread === undefined) {
          return;
        }
        if (reread !== raw || parseLockContent(reread) !== null) {
          return;
        }
      }
      await unlink(lockPath);
    } catch (error) {
      if (getErrorCode(error) !== 'ENOENT') {
        throw error;
      }
    }
  }

  /**
   * 原子落盘：写入同目录唯一临时文件 -> fsync -> rename 覆盖目标。
   * rename 在同一文件系统内是原子的，读者只会看到旧文件或完整的新文件。
   */
  private async atomicWrite(targetPath: string, data: string): Promise<void> {
    await mkdir(dirname(targetPath), { recursive: true });
    const tempPath = `${targetPath}.${process.pid}.${randomUUID()}.tmp`;
    let tempCreated = false;
    try {
      const handle = await open(tempPath, 'wx');
      tempCreated = true;
      try {
        await handle.writeFile(data, 'utf8');
        // 确保数据进入磁盘后再 rename，降低断电导致空文件的概率。
        await handle.sync();
      } finally {
        await handle.close();
      }
      await this.renameWithRetry(tempPath, targetPath);
      tempCreated = false;
    } finally {
      // rename 成功后 tempCreated=false；失败时清理残留临时文件。
      if (tempCreated) {
        await unlink(tempPath).catch(() => undefined);
      }
    }
  }

  /** Windows 上目标文件被短暂占用时 rename 可能返回 EPERM/EBUSY，做有限重试。 */
  private async renameWithRetry(source: string, target: string): Promise<void> {
    const retryableCodes = new Set(['EPERM', 'EACCES', 'EBUSY']);
    let lastError: unknown;
    for (let attempt = 0; attempt < 4; attempt += 1) {
      try {
        await rename(source, target);
        return;
      } catch (error) {
        lastError = error;
        const code = getErrorCode(error);
        if (code === undefined || !retryableCodes.has(code) || attempt === 3) {
          throw error;
        }
        await delay(10 * (attempt + 1));
      }
    }
    throw lastError instanceof Error ? lastError : new Error('检查点原子重命名失败');
  }
}
