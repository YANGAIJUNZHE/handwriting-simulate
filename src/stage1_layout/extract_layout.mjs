import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import katex from 'katex';
import { chromium } from 'playwright-core';
import { measurePages } from './measure.mjs';

const request = JSON.parse(readFileSync(0, 'utf8'));
const { blocks, equations, layout, size } = request;
const inlineMathTail = /^[。，、；：）】》”’！？.,;)]+/u;
const symbols = {
  ...request.symbols, '\\ldots': '…', '\\@cdots': '…', '\\cdots': '…',
  '\\leq': '≤', '\\geq': '≥', '\\lbrace': '{', '\\rbrace': '}',
  '\\lbrack': '[', '\\rbrack': ']', '--': '–', '−': '-',
};

// KaTeX builds vertical lists bottom-up. Emit a matching stream with links
// to semantic children, even when a fraction or script contains another one.
function semantics(tex, displayMode) {
  const events = [];
  const unaryPrevs = new Set(['=', '≤', '≥', '≈', '≠', '<', '>', '≫', '∈', '+', '-', '×', '(', '[', '{', ',', ';']);
  function walk(node, role = 'base', font = '', groupStart = 0) {
    if (!node) return;
    if (Array.isArray(node)) {
      const start = events.length;
      for (const child of node) walk(child, role, font, start);
      return;
    }
    const emit = (type, text, extra = {}) => events.push({type, text, role, ...extra});
    const children = (child, childRole) => {
      const start = events.length;
      walk(child, childRole, font, start);
      return [start, events.length];
    };
    switch (node.type) {
      case 'phantom': case 'hphantom': case 'vphantom': case 'spacing': case 'kern':
        return;
      case 'genfrac': {
        const den = children(node.denom, 'denominator');
        const bar = {type: 'frac_bar', den};
        events.push(bar);
        bar.num = children(node.numer, 'numerator');
        return;
      }
      case 'supsub': {
        const op = node.base?.type === 'op' && node.base.symbol;
        const limits = op && displayMode && node.base.limits;
        const limitMode = op ? (limits ? 'stacked' : 'side') : null;
        const lowerStart = events.length;
        if (limits) walk(node.sub, 'limit_lower', font, events.length);
        const lowerEnd = events.length;
        const start = events.length;
        walk(node.base, role, font, start);
        const base = events.length - 1;
        const postStart = events.length;
        if (!limits) walk(node.sub, op ? 'limit_lower' : 'subscript', font, events.length);
        walk(node.sup, op ? 'limit_upper' : 'superscript', font, events.length);
        if (op && base >= start) {
          events[base].limitMode = limitMode;
          for (let i = lowerStart; i < lowerEnd; i++) {
            events[i].limitOwner ??= base;
            events[i].limitMode ??= limitMode;
          }
          for (let i = postStart; i < events.length; i++) {
            events[i].limitOwner ??= base;
            events[i].limitMode ??= limitMode;
          }
        }
        // A closing delimiter is a structure, so successive exponents can
        // look adjacent in the glyph stream even when their bases differ.
        if (!op && base >= start) {
          for (let i = base + 1; i < events.length; i++) {
            if (['subscript', 'superscript'].includes(events[i].role)) events[i].scriptBase ??= base;
          }
        }
        return;
      }
      case 'op':
        if (node.symbol) {
          if (node.name === '\\int') emit('big_int', '∫');
          else if (node.name === '\\sum') emit('big_sum', '∑');
          else throw Error(`Unsupported operator ${node.name}`);
        } else {
          for (const ch of node.name.slice(1)) emit('glyph', ch);
        }
        return;
      case 'leftright':
        if (node.left !== '.') emit('delim', symbols[node.left] ?? node.left, {side: 'left'});
        walk(node.body, role, font, events.length);
        if (node.right !== '.') emit('delim', symbols[node.right] ?? node.right, {side: 'right'});
        return;
      case 'accent':
        emit('accent_hat', '^', {target: children(node.base, 'hat_target')});
        return;
      case 'sqrt':
        walk(node.index, 'superscript', font, events.length);
        emit('sqrt', '√', {target: children(node.body, role)});
        return;
      case 'htmlmathml':
        // \neq is a zero-width slash over '=' in HTML, a single AST atom here.
        walk(node.mathml, role, font, groupStart);
        return;
      default:
        if (node.body) walk(node.body, role, node.font ?? font, events.length);
        else if (node.text) {
          const ch = font === 'mathbb' && node.text === 'R' ? 'ℝ' : symbols[node.text] ?? node.text;
          if (!/^\s+$/.test(ch)) {
            const extra = {};
            if (ch === '-') {
              const prev = events.length > groupStart ? events[events.length - 1] : null;
              extra.opRole = (!prev || prev.type === 'frac_bar' || unaryPrevs.has(prev.text))
                ? 'unary_minus' : 'binary_minus';
            }
            emit('glyph', ch, extra);
          }
        } else throw Error(`Unknown KaTeX node ${node.type} in ${tex}`);
    }
  }
  walk(katex.__parse(tex, {displayMode}));
  return events;
}

function browserPath() {
  const paths = [request.edgePath, process.env.EDGE_PATH,
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    ...['PROGRAMFILES', 'LOCALAPPDATA'].map(k => join(process.env[k] ?? '', 'Microsoft/Edge/Application/msedge.exe')),
    '/usr/bin/microsoft-edge', '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
    process.env.CHROME_PATH, '/usr/bin/chromium', '/usr/bin/google-chrome', chromium.executablePath()];
  const path = paths.find(p => p && existsSync(p));
  if (!path) throw Error('Set EDGE_PATH to the local Edge executable');
  return path;
}

const dist = dirname(createRequire(import.meta.url).resolve('katex'));
// Embed fonts to keep about:blank completely local, including under file URL restrictions.
const css = readFileSync(join(dist, 'katex.css'), 'utf8')
  .replace(/src: url\((fonts\/[^)]+\.woff2)\)[^;]+;/g, (_, font) =>
    `src:url(data:font/woff2;base64,${readFileSync(join(dist, font)).toString('base64')}) format("woff2");`);
const style = readFileSync(new URL('./layout.css', import.meta.url), 'utf8');
for (const eq of equations) {
  eq.events = semantics(eq.tex, eq.display);
  eq.html = katex.renderToString(eq.tex, {displayMode: eq.display, output: 'html', throwOnError: true});
}

const browser = await chromium.launch({executablePath: browserPath(), headless: true});
try {
  const page = await browser.newPage({offline: true});
  await page.setContent(`<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>${css}\n${style}</style><body></body></html>`);
  const pages = await page.evaluate(measurePages, {blocks, equations, layout, size, inlineMathTail});
  process.stdout.write(JSON.stringify(pages));
} finally {
  await browser.close();
}
