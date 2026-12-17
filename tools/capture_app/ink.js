// Append just the newest quadratic arc. Redraws and thumbnails use the same
// midpoint interpolation as the pen, without replaying a long stroke per event.
function segment(ctx, points, index, width, end = false) {
  const [x, y, pressure] = points[index];
  const size = width * (0.38 + pressure);
  ctx.fillStyle = ctx.strokeStyle = "#17292e";
  ctx.lineJoin = ctx.lineCap = "round";
  ctx.beginPath();
  if (!index) {
    ctx.arc(x, y, size / 2, 0, 2 * Math.PI);
    ctx.fill();
    return;
  }
  const [px, py, p] = points[index - 1];
  const [ax, ay] = points[Math.max(0, index - 2)];
  const mx = (x + px) / 2, my = (y + py) / 2;
  if (end) {
    ctx.moveTo(mx, my);
    ctx.lineTo(x, y);
  } else {
    ctx.moveTo((ax + px) / 2, (ay + py) / 2);
    ctx.quadraticCurveTo(px, py, mx, my);
  }
  ctx.lineWidth = end ? size : width * (0.38 + (pressure + p) / 2);
  ctx.stroke();
}

function replay(ctx, strokes, width) {
  for (const stroke of strokes) {
    stroke.forEach((_, i) => segment(ctx, stroke, i, width));
    if (stroke.length > 1) segment(ctx, stroke, stroke.length - 1, width, true);
  }
}

export function thumbnail(strokes) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 160;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(124, 0, 0, 124, 18, 18);
  replay(ctx, strokes, 0.044);
  return canvas;
}

export class InkPad {
  constructor(canvas, onChange, notify) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onChange = onChange;
    this.notify = notify;
    this.pressure = document.querySelector("meter");
    this.pointer = null;
    this.enabled = false;
    this.draft = {strokes: []};
    new ResizeObserver(() => this.redraw()).observe(canvas);
    canvas.addEventListener("contextmenu", e => e.preventDefault());
    canvas.addEventListener("pointerdown", e => this.start(e));
    canvas.addEventListener("pointermove", e => {
      if (e.pointerId !== this.pointer) return;
      const events = e.getCoalescedEvents?.();
      for (const point of events?.length ? events : [e]) this.append(point);
    });
    canvas.addEventListener("pointerup", e => this.finish(e, false));
    canvas.addEventListener("pointercancel", e => this.finish(e, true));
    canvas.addEventListener("lostpointercapture", e => this.finish(e, true));
  }

  get strokes() { return this.draft.strokes; }

  redraw() {
    const {width, height} = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(width * ratio);
    this.canvas.height = Math.round(height * ratio);
    // Keep the original CSS-pixel coordinate space through rotation and resize.
    if (!this.strokes.length) Object.assign(this.draft, {width, height});
    this.scale = Math.min(width / this.draft.width, height / this.draft.height);
    this.dx = (width - this.draft.width * this.scale) / 2;
    this.dy = (height - this.draft.height * this.scale) / 2;
    this.width = Math.max(3.5, Math.min(this.draft.width, this.draft.height) / 80);
    const zoom = this.scale * ratio;
    this.ctx.setTransform(zoom, 0, 0, zoom, this.dx * ratio, this.dy * ratio);
    replay(this.ctx, this.strokes, this.width);
  }

  start(e) {
    if (!this.enabled || this.pointer !== null || e.button !== 0) return;
    if (this.penOnly && e.pointerType !== "pen") {
      if (e.pointerType === "mouse") this.notify("关闭「仅手写笔」后可用鼠标书写");
      return;
    }
    e.preventDefault();
    this.canvas.setPointerCapture(e.pointerId);
    this.pointer = e.pointerId;
    if (!this.strokes.length) this.draft.start = e.timeStamp;
    this.strokes.push([]);
    this.append(e);
    this.onChange();
  }

  append(e) {
    const rect = this.canvas.getBoundingClientRect();
    const x = (e.clientX - rect.left - this.dx) / this.scale;
    const y = (e.clientY - rect.top - this.dy) / this.scale;
    const stroke = this.strokes.at(-1);
    const last = stroke.at(-1);
    if (last && x === last[0] && y === last[1]) return;
    const p = e.type === "pointerup" ? last[2] : e.pressure;
    this.pressure.value = p;
    stroke.push([x, y, p, Math.max(0, e.timeStamp - this.draft.start)]);
    segment(this.ctx, stroke, stroke.length - 1, this.width);
  }

  finish(e, cancelled) {
    if (e.pointerId !== this.pointer) return;
    this.pointer = null;
    if (cancelled) {
      this.strokes.pop();
      this.redraw();
    } else {
      this.append(e);
      const stroke = this.strokes.at(-1);
      if (stroke.length > 1) segment(this.ctx, stroke, stroke.length - 1, this.width, true);
    }
    this.pressure.value = 0;
    this.onChange();
  }

  undo(all = false) {
    if (this.pointer !== null) return;
    if (all) this.strokes.length = 0;
    else this.strokes.pop();
    this.redraw();
    this.onChange();
  }
}
