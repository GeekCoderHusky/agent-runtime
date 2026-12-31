#!/usr/bin/env node
/**
 * 发布产物完整性校验：
 * 1. 读取 package.json，校验 ESM/类型入口、exports、files、sideEffects 配置；
 * 2. 校验 dist 下核心模块的 .js / .d.ts 均存在，且不包含源码绝对路径或 sourceMappingURL；
 * 3. 执行 `npm pack --dry-run --json --ignore-scripts`，解析 tarball 清单并校验必需文件；
 * 4. 确认 tarball 内不包含 src/、node_modules/、*.map 等不应发布的内容。
 *
 * 仅使用 Node 内置模块，退出码非 0 表示发布产物不合格。
 */

import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptDir = dirname(fileURLToPath(import.meta.url));
const root = resolve(scriptDir, '..');
const failures = [];
const fail = (message) => failures.push(message);

function readJson(filePath) {
  return JSON.parse(readFileSync(filePath, 'utf8'));
}

const pkgPath = join(root, 'package.json');
const pkg = readJson(pkgPath);

// ── 1. package.json 元数据 ──
if (pkg.type !== 'module') {
  fail('package.json 必须声明 "type": "module"');
}
if (pkg.private === true) {
  fail('package.json 仍为 private=true，无法发布或作为独立包安装');
}
if (pkg.sideEffects !== false) {
  fail('package.json 必须声明 "sideEffects": false');
}
if (!Array.isArray(pkg.files) || !pkg.files.includes('dist') || !pkg.files.includes('README.md')) {
  fail('package.json files 必须包含 "dist" 与 "README.md"');
}
const expectedMain = './dist/agent-runtime/index.js';
const expectedTypes = './dist/agent-runtime/index.d.ts';
if (pkg.main !== expectedMain) {
  fail(`package.json main 应为 ${expectedMain}，实际为 ${String(pkg.main)}`);
}
if (pkg.types !== expectedTypes) {
  fail(`package.json types 应为 ${expectedTypes}，实际为 ${String(pkg.types)}`);
}
const rootExport = pkg.exports?.['.'];
if (
  rootExport === null ||
  typeof rootExport !== 'object' ||
  rootExport.import !== expectedMain ||
  rootExport.types !== expectedTypes
) {
  fail(`package.json exports["."] 必须同时提供 import=${expectedMain} 与 types=${expectedTypes}`);
}
if (pkg.exports?.['./package.json'] !== './package.json') {
  fail('package.json exports 应暴露 "./package.json"');
}
if (pkg.dependencies === undefined || typeof pkg.dependencies.zod !== 'string') {
  fail('运行时依赖必须且只能依赖 zod（当前缺少 zod）');
}
const runtimeDeps = Object.keys(pkg.dependencies ?? {});
const unexpectedDeps = runtimeDeps.filter((name) => name !== 'zod');
if (unexpectedDeps.length > 0) {
  fail(`运行时依赖仅允许 Node 内置模块与 zod，发现多余依赖：${unexpectedDeps.join(', ')}`);
}
for (const scriptName of ['typecheck', 'build', 'test', 'demo', 'pack:check', 'release:verify']) {
  if (typeof pkg.scripts?.[scriptName] !== 'string') {
    fail(`package.json 缺少脚本 ${scriptName}`);
  }
}

// ── 2. dist 产物完整性 ──
const coreModules = ['index', 'types', 'checkpoint', 'compactor', 'guards', 'tool-executor', 'runtime'];
const distDir = join(root, 'dist', 'agent-runtime');
for (const name of coreModules) {
  for (const ext of ['.js', '.d.ts']) {
    const filePath = join(distDir, `${name}${ext}`);
    if (!existsSync(filePath)) {
      fail(`缺少编译产物：dist/agent-runtime/${name}${ext}`);
    }
  }
}
if (!existsSync(join(root, 'dist', 'agent-runtime', 'runtime.test.js'))) {
  fail('缺少测试编译产物 dist/agent-runtime/runtime.test.js（请先 npm run build）');
}

function walk(dir) {
  const entries = [];
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) {
      entries.push(...walk(full));
    } else {
      entries.push(full);
    }
  }
  return entries;
}

if (existsSync(distDir)) {
  const distFiles = walk(distDir);
  const absolutePathPattern = /(?:[A-Za-z]:[\\/]|\\\\|\/Users\/|\/home\/|file:\/\/)/;
  for (const filePath of distFiles) {
    const rel = relative(root, filePath).replace(/\\/g, '/');
    if (filePath.endsWith('.map')) {
      fail(`dist 中不应包含 source map（可能泄漏源码路径）：${rel}`);
      continue;
    }
    const content = readFileSync(filePath, 'utf8');
    if (/sourceMappingURL=/.test(content)) {
      fail(`编译产物包含 sourceMappingURL：${rel}`);
    }
    // 检查明显泄漏的构建机绝对路径（忽略普通字符串中的单盘符冒号误判：仅匹配项目根目录）。
    const normalizedRoot = root.replace(/\\/g, '/');
    const normalizedContent = content.replace(/\\/g, '/');
    if (normalizedContent.includes(normalizedRoot)) {
      fail(`编译产物包含本机绝对源码路径 ${normalizedRoot}：${rel}`);
    }
    if (filePath.endsWith('.d.ts') && absolutePathPattern.test(content)) {
      // .d.ts 中除 JSDoc 示例外不应出现绝对路径；仅对 imports/declarations 行做严格检查。
      const suspicious = content
        .split(/\r?\n/)
        .filter((line) => /^\s*(?:import|export|declare|reference)/.test(line))
        .some((line) => absolutePathPattern.test(line));
      if (suspicious) {
        fail(`类型声明 import/export 中出现本机绝对路径：${rel}`);
      }
    }
  }
} else {
  fail('缺少 dist 目录，请先执行 npm run build');
}

// ── 3. npm pack --dry-run 产物清单 ──
// Windows 下 npm 是 .cmd 脚本，需要 shell 执行；直接传完整命令字符串（常量，无外部输入），
// 避免在 shell:true 时同时传 args 数组触发 Node DEP0190 警告。
const pack = process.platform === 'win32'
  ? spawnSync('npm pack --dry-run --json --ignore-scripts', {
      cwd: root,
      encoding: 'utf8',
      shell: true,
    })
  : spawnSync('npm', ['pack', '--dry-run', '--json', '--ignore-scripts'], {
      cwd: root,
      encoding: 'utf8',
    });
if (pack.status !== 0) {
  fail(`npm pack --dry-run 失败（exit=${String(pack.status)}）：${pack.stderr || pack.stdout}`);
} else {
  let parsed;
  try {
    // npm 可能在前方打印少量提示；取第一个 JSON 数组起始位置解析。
    const text = pack.stdout;
    const start = text.indexOf('[');
    parsed = JSON.parse(start >= 0 ? text.slice(start) : text);
  } catch (error) {
    fail(`无法解析 npm pack --json 输出：${error instanceof Error ? error.message : String(error)}`);
  }
  if (Array.isArray(parsed)) {
    const entry = parsed[0];
    if (entry === undefined || !Array.isArray(entry.files)) {
      fail('npm pack --json 输出缺少 files 清单');
    } else {
      const packedPaths = new Set(entry.files.map((file) => String(file.path).replace(/\\/g, '/')));
      const required = [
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
      for (const requiredPath of required) {
        if (!packedPaths.has(requiredPath)) {
          fail(`tarball 缺少必需文件：${requiredPath}`);
        }
      }
      for (const packedPath of packedPaths) {
        if (packedPath.startsWith('src/') || packedPath.startsWith('node_modules/') || packedPath.startsWith('scripts/')) {
          fail(`tarball 不应包含开发目录文件：${packedPath}`);
        }
        if (packedPath.endsWith('.map')) {
          fail(`tarball 不应包含 source map：${packedPath}`);
        }
      }
      if (entry.filename === undefined || typeof entry.filename !== 'string') {
        fail('npm pack --json 输出缺少 tarball filename');
      }
    }
  } else {
    fail('npm pack --json 输出不是数组');
  }
}

if (failures.length > 0) {
  console.error('✗ 发布产物校验失败：');
  for (const message of failures) {
    console.error(`  - ${message}`);
  }
  process.exit(1);
}
console.log('✓ 发布产物校验通过：exports/main/types/files/sideEffects、dist 产物与 npm pack 清单均完整，无源码路径泄漏。');
