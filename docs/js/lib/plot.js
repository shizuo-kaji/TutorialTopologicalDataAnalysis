// Drawing on canvases: axes, persistence diagrams, barcodes and line charts.
// Every view takes `groups`, a list of { name, colour, marker, classes }, where a
// class is any object with `birth` and `death` (death may be Infinity).

import { colour, format, onRedraw, t } from "./common.js";

const FONT = '12px system-ui, -apple-system, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif';

/** Size the canvas for the screen's pixel density and return a cleared context. */
export function prepare(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  // A context keeps its settings between drawings; start each one from the same state.
  ctx.font = FONT;
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.globalAlpha = 1;
  ctx.lineCap = "butt";
  ctx.lineJoin = "miter";
  ctx.setLineDash([]);
  return { ctx, width, height };
}

/** Round tick positions that cover [min, max]. */
export function ticks(min, max, target = 5, whole = false) {
  const span = max - min;
  if (!(span > 0)) return [min];
  const raw = span / target;
  const power = 10 ** Math.floor(Math.log10(raw));
  let step = [1, 2, 5, 10].map((m) => m * power).find((s) => span / s <= target + 1);
  if (whole) step = Math.max(1, Math.round(step));
  const result = [];
  for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + 1e-9 * span; v += step) {
    result.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  }
  return result;
}

function tickLabel(value, step) {
  const decimals = Math.max(0, Math.min(4, -Math.floor(Math.log10(step) + 1e-9)));
  return value.toFixed(decimals);
}

/** A rectangular plot area that maps data coordinates to pixels. */
export class Frame {
  constructor(width, height, box, margin = {}) {
    this.margin = { left: 46, right: 14, top: 22, bottom: 40, ...margin };
    this.width = width;
    this.left = this.margin.left;
    this.right = width - this.margin.right;
    this.top = this.margin.top;
    this.bottom = height - this.margin.bottom;
    this.box = box;
  }

  x(value) {
    const { x0, x1 } = this.box;
    return this.left + ((value - x0) / (x1 - x0)) * (this.right - this.left);
  }

  y(value) {
    const { y0, y1 } = this.box;
    return this.bottom - ((value - y0) / (y1 - y0)) * (this.bottom - this.top);
  }

  /** Grid, tick labels and axis titles. Pass yTicks: false for a plot without a value axis. */
  axes(ctx, { xLabel = "", yLabel = "", yTicks = true, yWhole = false } = {}) {
    const { x0, x1, y0, y1 } = this.box;
    ctx.save();
    ctx.lineWidth = 1;
    ctx.font = FONT;
    ctx.fillStyle = colour("--ink-2");
    ctx.strokeStyle = colour("--grid");
    ctx.textBaseline = "top";
    ctx.textAlign = "center";
    const xs = ticks(x0, x1);
    const xStep = xs.length > 1 ? xs[1] - xs[0] : 1;
    for (const v of xs) {
      const px = Math.round(this.x(v)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(px, this.top);
      ctx.lineTo(px, this.bottom);
      ctx.stroke();
      ctx.fillText(tickLabel(v, xStep), px, this.bottom + 5);
    }
    if (yTicks) {
      ctx.textBaseline = "middle";
      ctx.textAlign = "right";
      const ys = ticks(y0, y1, 5, yWhole);
      const yStep = ys.length > 1 ? ys[1] - ys[0] : 1;
      for (const v of ys) {
        const py = Math.round(this.y(v)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(this.left, py);
        ctx.lineTo(this.right, py);
        ctx.stroke();
        ctx.fillText(tickLabel(v, yStep), this.left - 6, py);
      }
    }
    ctx.strokeStyle = colour("--axis");
    ctx.beginPath();
    ctx.moveTo(this.left + 0.5, this.top);
    ctx.lineTo(this.left + 0.5, this.bottom + 0.5);
    ctx.lineTo(this.right, this.bottom + 0.5);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(xLabel, (this.left + this.right) / 2, this.bottom + this.margin.bottom - 4);
    if (yLabel) {
      ctx.save();
      ctx.translate(Math.max(12, this.left - 34), (this.top + this.bottom) / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textBaseline = "middle";
      ctx.fillText(yLabel, 0, 0);
      ctx.restore();
    }
    ctx.restore();
  }
}

/**
 * A dashed reference line with its name: above the upper end of a vertical line,
 * or above the right end of a horizontal one. `width` is the width of the canvas.
 */
export function referenceLine(ctx, x0, y0, x1, y1, label = "", width = Infinity) {
  ctx.save();
  ctx.strokeStyle = colour("--ink-2");
  ctx.fillStyle = colour("--ink-2");
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
  if (label) {
    ctx.font = FONT;
    ctx.textBaseline = "bottom";
    if (Math.abs(x1 - x0) < Math.abs(y1 - y0)) {
      const half = ctx.measureText(label).width / 2;
      ctx.textAlign = "center";
      ctx.fillText(label, Math.min(Math.max(x0, half + 2), width - half - 2), Math.min(y0, y1) - 3);
    } else {
      ctx.textAlign = "right";
      ctx.fillText(label, Math.max(x0, x1) - 2, Math.min(y0, y1) - 3);
    }
  }
  ctx.restore();
}

/** One marker of a diagram: a disc for H0, a triangle for H1; hollow for a second data set. */
export function drawMarker(ctx, x, y, { marker = "circle", fill, hollow = false, radius = 4 }) {
  ctx.beginPath();
  if (marker === "triangle") {
    const r = radius * 1.35;
    ctx.moveTo(x, y - r);
    ctx.lineTo(x + r * 0.95, y + r * 0.7);
    ctx.lineTo(x - r * 0.95, y + r * 0.7);
    ctx.closePath();
  } else {
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
  }
  const surface = colour("--surface");
  if (hollow) {
    ctx.fillStyle = surface;
    ctx.fill();
    ctx.lineWidth = 1.75;
    ctx.strokeStyle = fill;
    ctx.stroke();
  } else {
    ctx.lineWidth = 3;
    ctx.strokeStyle = surface;
    ctx.stroke();
    ctx.fillStyle = fill;
    ctx.fill();
  }
}

/** Fill a small box next to the pointer with rows of text. */
function showTip(tip, canvas, px, py, rows) {
  if (!tip) return;
  if (!rows) {
    tip.hidden = true;
    return;
  }
  tip.replaceChildren();
  rows.forEach((row, i) => {
    const line = document.createElement(i === 0 ? "strong" : "span");
    line.textContent = row;
    tip.append(line);
  });
  tip.hidden = false;
  const toRight = px < canvas.clientWidth / 2;
  tip.style.left = toRight ? `${px + 14}px` : "";
  tip.style.right = toRight ? "" : `${canvas.clientWidth - px + 14}px`;
  const maxTop = Math.max(0, canvas.clientHeight - tip.offsetHeight - 4);
  tip.style.top = `${Math.max(0, Math.min(py - 10, maxTop))}px`;
}

function tipRows(group, cls) {
  const rows = [group.name, `${t("birth", "発生")} ${format(cls.birth)}`, `${t("death", "消滅")} ${format(cls.death)}`];
  if (Number.isFinite(cls.death)) rows.push(`${t("lifetime", "寿命")} ${format(cls.death - cls.birth)}`);
  return rows;
}

/** Shared behaviour of the diagram and the barcode: data, hovering, picking, redrawing. */
class ClassView {
  constructor(canvas, { onHover = () => {}, onPick = () => {}, xLabel = () => "", yLabel = () => "" } = {}) {
    this.canvas = canvas;
    this.tip = canvas.parentElement.querySelector(".tip");
    this.onHover = onHover;
    this.onPick = onPick;
    this.xLabel = xLabel;
    this.yLabel = yLabel;
    this.groups = [];
    this.min = 0;
    this.max = 1;
    this.level = null;
    this.levelName = "";
    this.hovered = null;
    this.targets = [];
    canvas.addEventListener("pointermove", (event) => this.pointer(event));
    canvas.addEventListener("pointerleave", () => this.setHover(null));
    canvas.addEventListener("click", (event) => {
      this.pointer(event);
      if (this.hovered) this.onPick(this.hovered.cls, this.hovered.group);
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
    onRedraw(() => this.draw());
  }

  /** Change any of: groups, min, max, level, levelName, overlay. Then redraw. */
  update(changes) {
    Object.assign(this, changes);
    if (changes.groups) this.hovered = null;
    this.draw();
  }

  /** Highlight a class from outside (for example from the other view). */
  highlight(cls) {
    this.external = cls;
    this.draw();
  }

  pointer(event) {
    const rect = this.canvas.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const py = event.clientY - rect.top;
    let best = null;
    let bestDistance = Infinity;
    for (const target of this.targets) {
      const distance = target.distance(px, py);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = target;
      }
    }
    this.pointerAt = [px, py];
    this.setHover(best && bestDistance <= 18 ? best : null);
  }

  setHover(target) {
    const changed = (target && target.cls) !== (this.hovered && this.hovered.cls);
    this.hovered = target;
    if (target) showTip(this.tip, this.canvas, this.pointerAt[0], this.pointerAt[1], tipRows(target.group, target.cls));
    else showTip(this.tip, this.canvas, 0, 0, null);
    this.canvas.style.cursor = target ? "pointer" : "";
    if (changed) {
      this.onHover(target ? target.cls : null, target ? target.group : null);
      this.draw();
    }
  }

  isHighlighted(cls) {
    return (this.hovered && this.hovered.cls === cls) || this.external === cls;
  }
}

/** Persistence diagram: one marker per class at (birth, death). */
export class DiagramView extends ClassView {
  draw() {
    const { ctx, width, height } = prepare(this.canvas);
    if (width === 0) return;
    const infinityBand = this.groups.some((g) => g.classes.some((c) => !Number.isFinite(c.death))) ? 22 : 0;
    const frame = new Frame(width, height, { x0: this.min, x1: this.max, y0: this.min, y1: this.max }, { top: 22 + infinityBand });
    const yInfinity = frame.top - infinityBand + 8;
    const yOf = (death) => (Number.isFinite(death) ? frame.y(death) : yInfinity);

    // Classes alive at the current level have birth <= level < death: the region above and to the left.
    if (this.level !== null) {
      const lx = frame.x(Math.min(Math.max(this.level, this.min), this.max));
      const ly = frame.y(Math.min(Math.max(this.level, this.min), this.max));
      ctx.fillStyle = colour("--alive");
      ctx.fillRect(frame.left, yInfinity - 8, lx - frame.left, ly - (yInfinity - 8));
    }
    frame.axes(ctx, { xLabel: this.xLabel(), yLabel: this.yLabel() });

    ctx.save();
    ctx.strokeStyle = colour("--axis");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(frame.x(this.min), frame.y(this.min));
    ctx.lineTo(frame.x(this.max), frame.y(this.max));
    ctx.stroke();
    if (infinityBand) {
      ctx.beginPath();
      ctx.moveTo(frame.left, yInfinity + 0.5);
      ctx.lineTo(frame.right, yInfinity + 0.5);
      ctx.stroke();
      ctx.fillStyle = colour("--ink-2");
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("∞", frame.left - 6, yInfinity);
    }
    ctx.restore();

    if (this.level !== null && this.level >= this.min && this.level <= this.max) {
      const lx = frame.x(this.level);
      const ly = frame.y(this.level);
      referenceLine(ctx, lx, frame.bottom, lx, yInfinity - 8, `${this.levelName} = ${format(this.level)}`, width);
      referenceLine(ctx, frame.left, ly, frame.right, ly);
    }
    if (this.overlay) this.overlay(ctx, frame);

    this.targets = [];
    let highlighted = null;
    for (const group of this.groups) {
      const fill = colour(group.colour);
      for (const cls of group.classes) {
        const x = frame.x(cls.birth);
        const y = yOf(cls.death);
        if (cls.birth < this.min || cls.birth > this.max || (Number.isFinite(cls.death) && cls.death > this.max * (1 + 1e-9))) continue;
        if (this.faded && this.faded(cls)) {
          ctx.globalAlpha = 0.22;
          drawMarker(ctx, x, y, { marker: group.marker, fill, hollow: group.hollow, radius: 3 });
          ctx.globalAlpha = 1;
          continue;
        }
        this.targets.push({ group, cls, distance: (px, py) => Math.hypot(px - x, py - y) });
        if (this.isHighlighted(cls)) highlighted = { group, x, y, fill };
        else drawMarker(ctx, x, y, { marker: group.marker, fill, hollow: group.hollow });
      }
    }
    if (highlighted) {
      const { group, x, y, fill } = highlighted;
      drawMarker(ctx, x, y, { marker: group.marker, fill, hollow: group.hollow, radius: 6.5 });
      ctx.beginPath();
      ctx.arc(x, y, 12, 0, 2 * Math.PI);
      ctx.strokeStyle = colour("--ink");
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
}

/** Barcode: one horizontal bar per class from birth to death. */
export class BarcodeView extends ClassView {
  draw() {
    const { ctx, width, height } = prepare(this.canvas);
    if (width === 0) return;
    const frame = new Frame(width, height, { x0: this.min, x1: this.max, y0: 0, y1: 1 }, { left: 34 });
    frame.axes(ctx, { xLabel: this.xLabel(), yTicks: false });

    // Each group has its own row height, so that a few bars stay readable next to a hundred.
    const shown = this.groups.filter((g) => g.classes.length);
    const available = frame.bottom - frame.top - 8 - Math.max(0, shown.length - 1) * 10;
    const rows = shown.reduce((sum, g) => sum + g.classes.length, 0);
    const uniform = available / Math.max(rows, 1);
    const pitches = new Map(shown.map((g) => [g, Math.min(12, Math.max(uniform, 5))]));
    const needed = shown.reduce((sum, g) => sum + g.classes.length * pitches.get(g), 0);
    if (needed > available) {
      const largest = shown.reduce((a, b) => (b.classes.length > a.classes.length ? b : a));
      const others = needed - largest.classes.length * pitches.get(largest);
      pitches.set(largest, Math.max(0.5, (available - others) / largest.classes.length));
    }
    this.targets = [];
    let y = frame.top + 4;
    for (const group of this.groups) {
      if (!group.classes.length) continue;
      const fill = colour(group.colour);
      const pitch = pitches.get(group);
      const thickness = Math.max(1, Math.min(7, pitch - 1.5));
      const sorted = [...group.classes].sort((a, b) => a.birth - b.birth || a.death - b.death);
      ctx.fillStyle = colour("--ink-2");
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(group.name, frame.left - 6, y + (sorted.length * pitch) / 2);
      for (const cls of sorted) {
        const x0 = frame.x(Math.max(cls.birth, this.min));
        const x1 = Number.isFinite(cls.death) ? frame.x(Math.min(cls.death, this.max)) : frame.right;
        const centre = y + pitch / 2;
        const alive = this.level === null || (cls.birth <= this.level && this.level < cls.death);
        ctx.globalAlpha = alive ? 1 : 0.35;
        ctx.fillStyle = fill;
        ctx.fillRect(x0, centre - thickness / 2, Math.max(x1 - x0, 1), thickness);
        ctx.globalAlpha = 1;
        if (this.isHighlighted(cls)) {
          ctx.strokeStyle = colour("--ink");
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x0 - 2, centre - thickness / 2 - 2, Math.max(x1 - x0, 1) + 4, thickness + 4);
        }
        if (!Number.isFinite(cls.death)) {
          ctx.fillStyle = colour("--ink-2");
          ctx.textAlign = "left";
          ctx.fillText("∞", frame.right + 2, centre);
        }
        this.targets.push({
          group,
          cls,
          distance: (px, py) => (px >= x0 - 4 && px <= x1 + 4 ? Math.abs(py - centre) : Infinity),
        });
        y += pitch;
      }
      y += 10;
    }
    if (this.level !== null && this.level >= this.min && this.level <= this.max) {
      const lx = frame.x(this.level);
      referenceLine(ctx, lx, frame.bottom, lx, frame.top, `${this.levelName} = ${format(this.level)}`, width);
    }
  }
}

/** Fill a table with the classes of longest lifetime, so that the numbers can be read without hovering. */
export function fillTable(table, groups, limit = 12) {
  const rows = [];
  for (const group of groups) for (const cls of group.classes) rows.push([group.name, cls.birth, cls.death, cls.death - cls.birth]);
  rows.sort((a, b) => b[3] - a[3]);
  const head = document.createElement("tr");
  for (const title of ["", t("birth", "発生"), t("death", "消滅"), t("lifetime", "寿命")]) {
    const cell = document.createElement("th");
    cell.textContent = title;
    head.append(cell);
  }
  const body = rows.slice(0, limit).map((row) => {
    const line = document.createElement("tr");
    row.forEach((value, i) => {
      const cell = document.createElement("td");
      cell.textContent = i === 0 ? value : format(value);
      line.append(cell);
    });
    return line;
  });
  table.replaceChildren(head, ...body);
}

/**
 * Line chart with a crosshair. `series` is a list of { name, colour, points, dashed, step },
 * where `points` are [x, y] pairs sharing the same x values and `colour` is a CSS variable.
 */
export class LineChart {
  constructor(canvas, { xLabel = () => "", yLabel = () => "", onPick = () => {}, yWhole = false } = {}) {
    this.canvas = canvas;
    this.tip = canvas.parentElement.querySelector(".tip");
    this.xLabel = xLabel;
    this.yLabel = yLabel;
    this.onPick = onPick;
    this.yWhole = yWhole;
    this.series = [];
    this.level = null;
    this.levelName = "";
    this.cursor = null;
    canvas.addEventListener("pointermove", (event) => this.pointer(event));
    canvas.addEventListener("pointerleave", () => {
      this.cursor = null;
      showTip(this.tip, canvas, 0, 0, null);
      this.draw();
    });
    canvas.addEventListener("click", (event) => {
      this.pointer(event);
      if (this.cursor !== null && this.series[0]?.points[this.cursor]) this.onPick(this.series[0].points[this.cursor][0]);
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
    onRedraw(() => this.draw());
  }

  /** Change any of: series, xRange, yRange, level, levelName. Then redraw. */
  update(changes) {
    Object.assign(this, changes);
    this.draw();
  }

  pointer(event) {
    if (!this.frame || !this.series.length || !this.series[0].points.length) return;
    const rect = this.canvas.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const points = this.series[0].points;
    let best = 0;
    for (let i = 1; i < points.length; i++) {
      if (Math.abs(this.frame.x(points[i][0]) - px) < Math.abs(this.frame.x(points[best][0]) - px)) best = i;
    }
    this.cursor = best;
    const rows = [`${this.xLabel()} ${format(points[best][0])}`];
    for (const line of this.series) if (line.points[best]) rows.push(`${line.name} ${format(line.points[best][1])}`);
    showTip(this.tip, this.canvas, this.frame.x(points[best][0]), event.clientY - rect.top, rows);
    this.draw();
  }

  draw() {
    const { ctx, width, height } = prepare(this.canvas);
    if (width === 0) return;
    const all = this.series.flatMap((line) => line.points);
    const xRange = this.xRange || [Math.min(...all.map((p) => p[0]), 0), Math.max(...all.map((p) => p[0]), 1)];
    let yRange = this.yRange;
    if (!yRange) {
      const top = Math.max(...all.map((p) => p[1]), 0);
      const bottom = Math.min(...all.map((p) => p[1]), 0);
      yRange = [bottom, top > bottom ? bottom + (top - bottom) * 1.08 : bottom + 1];
    }
    const frame = new Frame(width, height, { x0: xRange[0], x1: xRange[1], y0: yRange[0], y1: yRange[1] });
    this.frame = frame;
    frame.axes(ctx, { xLabel: this.xLabel(), yLabel: this.yLabel(), yWhole: this.yWhole });

    ctx.save();
    ctx.beginPath();
    ctx.rect(frame.left, frame.top - 2, frame.right - frame.left + 2, frame.bottom - frame.top + 3);
    ctx.clip();
    for (const line of this.series) {
      if (!line.points.length) continue;
      ctx.strokeStyle = colour(line.colour);
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.setLineDash(line.dashed ? [6, 4] : []);
      ctx.beginPath();
      line.points.forEach(([x, y], i) => {
        if (i === 0) ctx.moveTo(frame.x(x), frame.y(y));
        else {
          if (line.step) ctx.lineTo(frame.x(x), frame.y(line.points[i - 1][1]));
          ctx.lineTo(frame.x(x), frame.y(y));
        }
      });
      ctx.stroke();
    }
    ctx.restore();

    if (this.level !== null && this.level >= xRange[0] && this.level <= xRange[1]) {
      const lx = frame.x(this.level);
      referenceLine(ctx, lx, frame.bottom, lx, frame.top, `${this.levelName} = ${format(this.level)}`, width);
    }
    if (this.cursor !== null && this.series[0]?.points[this.cursor]) {
      const cx = Math.round(frame.x(this.series[0].points[this.cursor][0])) + 0.5;
      ctx.strokeStyle = colour("--ink-2");
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, frame.top);
      ctx.lineTo(cx, frame.bottom);
      ctx.stroke();
      for (const line of this.series) {
        const point = line.points[this.cursor];
        if (point) drawMarker(ctx, cx, frame.y(point[1]), { fill: colour(line.colour), radius: 4 });
      }
    }
  }
}
