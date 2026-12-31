#!/usr/bin/env node
/** 构建前清理 dist，避免删除 sourceMap 后仍残留旧 .js.map / .d.ts.map 或已删除模块的产物。 */
import { rmSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
rmSync(resolve(root, 'dist'), { recursive: true, force: true });
