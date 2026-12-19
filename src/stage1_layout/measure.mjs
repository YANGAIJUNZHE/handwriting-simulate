// Runs entirely in the browser. Range supplies each advance's origin, and
// TextMetrics supplies the ink bounds (a dot must not get a full em box).
export async function measurePages({blocks, equations, layout, size, inlineMathTail}) {
  const width = layout.width_mm * 10, height = layout.height_mm * 10;
  const sx = size[0] / width, sy = size[1] / height;
  const spacing = layout.rule_spacing_mm * 10;
  const grid = layout.top_mm != null;
  const leading = layout.ruled_paper ? spacing : 90;
  const contentWidth = width - (grid ? 10*(layout.left_mm + layout.right_mm) : 440);
  for (const [key, value] of Object.entries({w: width, h: height, leading})) {
    document.body.style.setProperty('--' + key, value + 'px');
  }
  const nodes = blocks.map(({kind, html, rows}, index) => {
    const el = document.createElement(kind === 'table' ? 'table' : 'div');
    el.className = 'block ' + kind;
    el.dataset.index = index;
    if (rows) {
      rows.forEach((row, r) => {
        const tr = el.insertRow();
        for (const cell of row) {
          const td = document.createElement(r ? 'td' : 'th');
          td.innerHTML = (r || layout.single_row_table_header) ? cell : cell.replace('（', '<br>（');
          tr.append(td);
        }
      });
    } else el.innerHTML = html ?? '';
    for (const span of el.querySelectorAll('[data-eq]')) {
      const eq = equations[span.dataset.eq];
      span.innerHTML = '<i class="anchor"></i>' + eq.html;
      // Even strict line breaking permits a break after an inline-block.
      // Keep the punctuation outside KaTeX but in the same line box.
      const next = span.nextSibling;
      if (!eq.display && next?.nodeType === Node.TEXT_NODE) {
        const tail = next.data.match(inlineMathTail)?.[0];
        if (tail) {
          const group = document.createElement('span');
          group.className = 'math-tail';
          span.before(group);
          group.append(span, tail);
          next.deleteData(0, tail.length);
        }
      }
    }
    document.body.append(el);
    return el;
  });
  document.body.offsetHeight;
  await document.fonts.ready;
  for (const font of document.fonts) {
    if (font.status === 'error') throw Error('Failed to load ' + font.family);
  }

  const pages = [];
  function newPage() {
    const el = document.createElement('section');
    el.className = 'page';
    if (grid) {
      el.classList.add('stationery');
      if (layout.single_row_table_header) el.classList.add('single-row-header');
      el.style.padding = ['top', 'right', 'bottom', 'left']
        .map(side => layout[side + '_mm']*10 + 'px').join(' ');
    }
    document.body.append(el);
    pages.push(el);
    return el;
  }
  let sheet = newPage();
  sheet.append(...nodes);
  // Shrink only exceptionally wide formulae, after all local fonts have loaded.
  for (const eq of sheet.querySelectorAll('[data-eq]')) {
    const cell = eq.closest('td,th');
    const tail = eq.parentElement.matches('.math-tail') ? eq.parentElement.offsetWidth - eq.offsetWidth : 0;
    const limit = (cell ? cell.clientWidth - 10 : contentWidth) - tail;
    if (eq.offsetWidth > limit) {
      eq.style.fontSize = (parseFloat(getComputedStyle(eq).fontSize) * (limit - 2) / eq.offsetWidth) + 'px';
    }
  }
  const heights = nodes.map(el => el.getBoundingClientRect().height);
  // For printed rules, measure one continuous flow. The grid paginator
  // uses actual ink extents and indivisible equation/table/figure boxes.
  const capacity = grid ? Infinity : height - 480;
  let remaining = capacity;
  for (let i = 0; i < nodes.length;) {
    let end = i;
    while (end + 1 < nodes.length && (['title', 'h2', 'h3', 'figure'].includes(blocks[end].kind)
        || (blocks[end].kind === 'caption' && blocks[end+1].kind === 'table'))) end++;
    const needed = heights.slice(i, end+1).reduce((a, b) => a + b, 0);
    if (needed > capacity) throw Error('Oversized page group at block ' + i);
    if (needed > remaining) {
      sheet = newPage();
      remaining = capacity;
    }
    if (pages.length > 1) sheet.append(...nodes.slice(i, end+1));
    remaining -= needed;
    i = end + 1;
  }

  const ctx = document.createElement('canvas').getContext('2d');
  const range = document.createRange();
  const round = n => Math.round(n * 1000) / 1000;
  const normalize = {'∗': '*', '−': '-', '⋅': '·', '∥': '‖', '⋯': '…'};
  let nextId = 0, nextLine = 0;
  return pages.map((el, page_index) => {
    const page = el.getBoundingClientRect();
    const px = x => round((x - page.left) * sx);
    const py = y => round((y - page.top) * sy);
    const box = ({x,y,width,height}) => ({x: px(x), y: py(y), w: round(width*sx), h: round(height*sy)});
    const glyphs = [], structures = [], formulas = [], rule_lines_y = [];
    if (layout.ruled_paper && !grid) {
      for (let y = 240 + spacing * .76; y <= height - 215; y += spacing) rule_lines_y.push(round(y*sy));
    }
    for (const block of el.children) {
      const index = Number(block.dataset.index);
      const {kind, alt, series} = blocks[index];
      const block_id = 'b' + index;
      const lines = [];
      function line(y, cell) {
        let match = lines.find(item => item.cell === cell && Math.abs(y - item.y) < 4);
        if (!match) lines.push(match = {y, cell, id: 'l' + nextLine++});
        return match.id;
      }
      function structure(type, bounds, meta = {}) {
        const item = {id: 's' + nextId++, type, block_id, eq_id: null, line_id: null, ...box(bounds), ...meta};
        structures.push(item);
        return item;
      }
      if (kind === 'figure') {
        structure('figure_box', block.getBoundingClientRect(), {alt, series});
        continue;
      }
      if (kind === 'table') {
        const rect = block.getBoundingClientRect();
        const rows = Array.from(block.rows, tr => tr.getBoundingClientRect());
        const thickness = parseFloat(getComputedStyle(block.rows[0].cells[0]).borderTopWidth);
        // A three-rule table lets the stationery supply the row guides.
        for (const [edge, y] of [['top', rows[0].top], ['header', rows[0].bottom],
                                 ['bottom', rows.at(-1).bottom]]) {
          structure('table_line', {x: rect.left, y: y-thickness/2, width: rect.width, height: thickness},
                    {orientation: 'horizontal', edge});
        }
      }

      function readEquation(span) {
        const eq_id = 'e' + span.dataset.eq;
        const {tex, display, events} = equations[span.dataset.eq];
        const line_id = line(span.querySelector('.anchor').getBoundingClientRect().top, span.closest('td,th'));
        const meta = {eq_id, line_id};
        formulas.push({...meta, block_id, tex, display, ...box(span.getBoundingClientRect())});
        const items = [];
        const mismatch = actual => Error(`${tex} [${items.length}] expected ${JSON.stringify(events[items.length])}, got ${actual}`);
        function take(type, text, bounds) {
          const event = events[items.length];
          if (!event || event.type !== type || (text && event.text !== text)) throw mismatch(type + ' ' + text);
          if (bounds) {
            const obj = structure(type, bounds, meta);
            if (type === 'delim') Object.assign(obj, {symbol_id: event.text, side: event.side});
            items.push(obj);
          }
          return event;
        }
        visit(span.querySelector('.katex-html'), {take, items, meta});
        if (items.length !== events.length) throw mismatch('end');
        // Restore numerator-first reading order, innermost fractions first.
        const ordered = items.slice();
        const fractions = events.filter(e => e.type === 'frac_bar');
        const spanLength = e => e.num[1] - e.den[0];
        for (const e of fractions.sort((a,b) => spanLength(a)-spanLength(b))) {
          const [a, b] = e.den, [c, d] = e.num;
          ordered.splice(a, d-a, ...ordered.slice(c, d), items[b], ...ordered.slice(a, b));
        }
        const visible = ordered.filter(item => item.kind);
        glyphs.push(...visible);
        const ids = ([start, end]) => {
          const members = new Set(items.slice(start, end));
          return visible.filter(obj => members.has(obj)).map(obj => obj.id);
        };
        events.forEach((event, i) => {
          if (event.scriptBase != null) items[i].script_base_id = items[event.scriptBase].id;
          if (event.limitOwner != null) items[i].limit_owner_id = items[event.limitOwner].id;
          if (event.limitMode) items[i].limit_mode = event.limitMode;
          if (event.opRole) items[i].op_role = event.opRole;
          if (event.type === 'frac_bar') {
            Object.assign(items[i], {num_glyph_ids: ids(event.num), den_glyph_ids: ids(event.den)});
          } else if (event.target) {
            items[i].target_glyph_ids = ids(event.target);
            items[i].target_glyph_id = items[i].target_glyph_ids[0];
          }
        });
      }

      function visit(node, eq = null) {
        if (node.nodeType === Node.TEXT_NODE) {
          readText(node, eq);
          return;
        }
        if (node.nodeType !== Node.ELEMENT_NODE ||
            node.matches('.katex-mathml,.katex-strut,.strut,.pstrut,.vlist-s,.rlap,.anchor,svg')) return;
        const style = getComputedStyle(node);
        // The vlist row wrappers themselves have height zero, their children do not.
        if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0 ||
            style.color === 'rgba(0, 0, 0, 0)') return;
        if (node.matches('[data-eq]')) return readEquation(node);
        if (eq) {
          if (node.matches('.frac-line')) return eq.take('frac_bar', null, node.getBoundingClientRect());
          if (node.matches('.sqrt .hide-tail')) return eq.take('sqrt', null, node.getBoundingClientRect());
          if (node.matches('.delimsizing.mult')) {
            const list = node.querySelector('.vlist-t');
            return eq.take('delim', null, (list ?? node).getBoundingClientRect());
          }
        }
        for (const child of node.childNodes) visit(child, eq);
      }

      function readText(node, eq) {
        const parent = node.parentElement;
        const style = getComputedStyle(parent);
        const em = parseFloat(style.fontSize);
        if (!em) return;
        ctx.font = `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
        let offset = 0;
        for (const char of node.data) {
          const start = offset;
          offset += char.length;
          if (/[\s\u200b\u2061\ufeff]/u.test(char)) continue;
          range.setStart(node, start);
          range.setEnd(node, offset);
          const r = range.getBoundingClientRect();
          if (!r.width || !r.height) continue;
          const m = ctx.measureText(char);
          const baseline = r.top + m.fontBoundingBoxAscent;
          const bounds = {x: r.left - m.actualBoundingBoxLeft, y: baseline - m.actualBoundingBoxAscent,
                          width: m.actualBoundingBoxLeft + m.actualBoundingBoxRight,
                          height: m.actualBoundingBoxAscent + m.actualBoundingBoxDescent};
          if (bounds.width <= 0 || bounds.height <= 0) continue;
          let symbol = char, role = 'none';
          if (eq) {
            if (parent.closest('.accent-body')) { eq.take('accent_hat', '^', bounds); continue; }
            if (parent.closest('.delimcenter')) { eq.take('delim', normalize[char] ?? char, bounds); continue; }
            if (char === '∫' || char === '∑') {
              eq.take(char === '∫' ? 'big_int' : 'big_sum', char, bounds);
              continue;
            }
            symbol = normalize[char] ?? char;
            if (char === 'R' && parent.closest('.mathbb')) symbol = 'ℝ';
            if (char === '=') {
              const slash = parent.parentElement.querySelector(':scope > .mrel .rlap .mrel');
              if (slash) {
                // Include the overlay's ascent and descent, but emit one glyph.
                const overlay = ctx.measureText(slash.textContent);
                bounds.y = baseline - overlay.actualBoundingBoxAscent;
                bounds.height = overlay.actualBoundingBoxAscent + overlay.actualBoundingBoxDescent;
                symbol = '≠';
              }
            }
            role = eq.take('glyph', symbol).role;
          }
          const hanzi = /\p{Unified_Ideograph}/u.test(symbol);
          const cell = parent.closest('td,th');
          const glyph = {
            id: 'g' + nextId++, symbol_id: symbol, text: char === '−' ? char : symbol,
            kind: hanzi ? 'hanzi' : /[A-Za-z]/.test(symbol) ? 'latin' : /\d/.test(symbol) ? 'digit'
              : eq ? 'math_symbol' : 'punctuation',
            block_kind: kind === 'table' ? 'table_cell' : parent.closest('code') ? 'code' : kind,
            ...box(bounds), baseline_y: py(baseline), font_size_px: round(em*sy),
            line_id: eq ? eq.meta.line_id : line(baseline, cell), block_id,
            eq_id: eq?.meta.eq_id ?? null, ast_role: role,
            bold: Number(style.fontWeight) >= 600 || !!parent.closest('strong,th'),
            italic: style.fontStyle === 'italic' || !!parent.closest('.mathnormal,.mathit')
          };
          if (cell) {
            const rect = cell.getBoundingClientRect();
            glyph.cell = {left: px(rect.left), right: px(rect.right), row: cell.parentElement.rowIndex};
          } else if (!eq) {
            // Keep logical advance separate from the glyph's optical ink box.
            glyph.advance = round(r.width*sx);
            glyph.origin_x = px(r.left);
          }
          if (eq) eq.items.push(glyph);
          else glyphs.push(glyph);
        }
      }
      visit(block);
    }
    return {page_index, width_px: size[0], height_px: size[1], rule_lines_y, glyphs, structures, equations: formulas};
  });
}
