// Executed examples. Every ```python run fence runs on each build, standalone in a fresh directory, under the
// active python; its stdout and any image it saves there go under the block. warm() runs them all in a pool before
// the build; a failing example fails it with page:line. Nothing is cached: a qlay change reruns every block.
import { execFile, execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { cpus, tmpdir } from 'node:os';
import { extname, join } from 'node:path';
import { promisify } from 'node:util';
import { createMarkdownRenderer, disposeMdItInstance } from 'vitepress';

export const PY = process.env.PYTHON || 'python';
const RUN = /^python\b.*\brun\b/;
const SKIP = ['contract.md', 'superpowers']; // not part of the site
const MIME = { '.png': 'image/png', '.svg': 'image/svg+xml', '.jpg': 'image/jpeg', '.gif': 'image/gif' };
const pexec = promisify(execFile);

// the fence's line in the file: VitePress parses the page with its frontmatter cut off
const line = (t, src, env) => t.map[0] + 1 + src.split('\n').length - (env.content ?? src).split('\n').length;

const pages = (dir, sub = '') => readdirSync(join(dir, sub), { withFileTypes: true }).flatMap((d) =>
  d.name.startsWith('.') || d.name === 'node_modules' || (!sub && SKIP.includes(d.name)) ? []
    : d.isDirectory() ? pages(dir, join(sub, d.name))
      : d.name.endsWith('.md') ? [join(sub, d.name)] : []);

export function examples(docs, root) {
  const done = new Map(); // code -> { out, images }
  const env = {
    ...process.env, MPLBACKEND: 'Agg',
    PYTHONPATH: [root, process.env.PYTHONPATH].filter(Boolean).join(':'),
  };

  // sync for a block warm() did not see (an edit under `vitepress dev`), async for the pool
  function run(code, where, sync) {
    const dir = mkdtempSync(join(tmpdir(), 'qlay-docs-'));
    const opts = { cwd: dir, env: { ...env, MPLCONFIGDIR: dir }, encoding: 'utf8', maxBuffer: 1 << 26 };
    const ok = (out) => {
      // images inline as data URIs
      const images = readdirSync(dir).filter((f) => MIME[extname(f)]).sort()
        .map((f) => `data:${MIME[extname(f)]};base64,${readFileSync(join(dir, f)).toString('base64')}`);
      done.set(code, { out, images });
      return done.get(code);
    };
    const fail = (e) => {
      const n = [...String(e.stderr).matchAll(/File "<string>", line (\d+)/g)].pop();
      return new Error(`${where.page}:${where.line + (n ? +n[1] : 0)}: example failed\n${e.stderr || e.message}`);
    };
    const clean = () => rmSync(dir, { recursive: true, force: true });
    if (sync) {
      try { return ok(execFileSync(PY, ['-c', code], opts)); } catch (e) { throw fail(e); } finally { clean(); }
    }
    return pexec(PY, ['-c', code], opts).then((r) => ok(r.stdout), (e) => { throw fail(e); }).finally(clean);
  }

  async function warm() {
    const todo = new Map();
    const md = await createMarkdownRenderer(docs);
    for (const page of pages(docs)) {
      const src = readFileSync(join(docs, page), 'utf8'), env = {};
      for (const t of md.parse(src, env)) {
        if (t.type === 'fence' && RUN.test(t.info)) todo.set(t.content, { page, line: line(t, src, env) });
      }
    }
    disposeMdItInstance(); // VitePress keeps one renderer: let the build make its own, with plugin()
    const queue = [...todo], errors = [];
    const jobs = Number(process.env.DOCS_JOBS) || Math.max(1, cpus().length >> 1);
    await Promise.all(Array.from({ length: Math.min(jobs, queue.length) }, async () => {
      for (let job; (job = queue.shift());) await run(job[0], job[1]).catch((e) => errors.push(e.message));
    }));
    if (errors.length) throw new Error(`${errors.length} example(s) failed\n\n${errors.join('\n\n')}`);
    return todo.size;
  }

  function plugin(md) {
    const fence = md.renderer.rules.fence;
    md.renderer.rules.fence = (tokens, idx, options, env, self) => {
      const t = tokens[idx], code = t.content;
      if (RUN.test(t.info)) t.content = code.replace(/^# prints\n[^]*/m, ''); // the output goes below, once
      let html = fence(tokens, idx, options, env, self);
      t.content = code;
      if (RUN.test(t.info)) {
        const r = done.get(t.content) ?? run(t.content, { page: env.relativePath, line: line(t, readFileSync(join(docs, env.relativePath), 'utf8'), env) }, true);
        if (r.out) html += `<div class="language-output"><span class="lang">output</span><pre v-pre><code>${md.utils.escapeHtml(r.out)}</code></pre></div>`;
        html += r.images.map((src) => `<p><img src="${src}" alt="output of the example above"></p>`).join('');
      }
      return html;
    };
  }

  return { warm, plugin };
}
