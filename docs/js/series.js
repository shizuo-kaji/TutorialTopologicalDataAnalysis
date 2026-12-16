// Page 3: a signal, its sublevel persistence, and the persistence of its delay embedding.

import { bindRange, colour, format, initPage, normal, onRedraw, randomSource, t } from "./lib/common.js";
import { DiagramView, Frame, fillTable, prepare, referenceLine } from "./lib/plot.js";
import { cubicalPersistence } from "./ph/cubical.js";
import { distanceMatrix, ripsPersistence } from "./ph/rips.js";

initPage();

const SAMPLES = 200;
const MAX_EMBEDDED = 120;

const signalCanvas = document.getElementById("signal");
const embeddingCanvas = document.getElementById("embedding");

const state = {
  seed: 1,
  noiseShape: [],
  values: new Float64Array(SAMPLES),
  level: 0,
  delay: 17,
  sublevel: { h0: [] },
  embedded: [],
  rips: { h1: [] },
  hovered0: null,
  hovered1: null,
};

const diagram0 = new DiagramView(document.getElementById("diagram0"), {
  xLabel: () => t("birth (value of the signal)", "発生（信号の値）"),
  yLabel: () => t("death", "消滅"),
  onHover: (cls) => {
    state.hovered0 = cls;
    drawSignal();
  },
  onPick: (cls) => setLevel(Number.isFinite(cls.death) ? (cls.birth + cls.death) / 2 : cls.birth + 0.1),
});
const diagram1 = new DiagramView(document.getElementById("diagram1"), {
  xLabel: () => t("birth (distance)", "発生（距離）"),
  yLabel: () => t("death", "消滅"),
  onHover: (cls) => {
    state.hovered1 = cls;
    drawEmbedding();
  },
});

const first = bindRange("first", refresh, String);
const amplitude = bindRange("amplitude", refresh, (v) => v.toFixed(2));
const second = bindRange("second", refresh, String);
const noise = bindRange("noise", refresh, (v) => v.toFixed(2));
const levelRange = bindRange("level", (value) => {
  state.level = value;
  drawLevel();
}, (v) => v.toFixed(2));
bindRange("delay", (value) => {
  state.delay = value;
  embed();
  drawEmbeddingPanels();
}, String);

function range() {
  let low = Infinity;
  let high = -Infinity;
  for (const v of state.values) {
    low = Math.min(low, v);
    high = Math.max(high, v);
  }
  const pad = 0.08 * (high - low || 1);
  return [Math.floor((low - pad) * 10) / 10, Math.ceil((high + pad) * 10) / 10];
}

function makeSignal() {
  for (let i = 0; i < SAMPLES; i++) {
    const time = i / SAMPLES;
    state.values[i] =
      Math.sin(2 * Math.PI * first.value * time) +
      amplitude.value * Math.sin(2 * Math.PI * second.value * time) +
      noise.value * state.noiseShape[i];
  }
  state.sublevel = cubicalPersistence(state.values, SAMPLES, 1);
  state.hovered0 = null;
}

function embed() {
  const count = SAMPLES - state.delay;
  const stride = Math.ceil(count / MAX_EMBEDDED);
  state.embedded = [];
  for (let i = 0; i < count; i += stride) state.embedded.push([state.values[i], state.values[i + state.delay]]);
  state.rips = ripsPersistence(distanceMatrix(state.embedded), state.embedded.length);
  state.hovered1 = null;
}

function drawSignal() {
  const { ctx, width, height } = prepare(signalCanvas);
  if (width === 0) return;
  const [low, high] = range();
  const frame = new Frame(width, height, { x0: 0, x1: SAMPLES - 1, y0: low, y1: high });
  frame.axes(ctx, { xLabel: t("time (sample)", "時刻（標本番号）"), yLabel: t("value", "値") });
  const X = (i) => frame.x(i);
  const Y = (i) => frame.y(state.values[i]);

  ctx.lineJoin = "round";
  ctx.strokeStyle = colour("--ink-2");
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i < SAMPLES; i++) ctx[i ? "lineTo" : "moveTo"](X(i), Y(i));
  ctx.stroke();

  // The sublevel set: samples at or below the level.
  ctx.fillStyle = colour("--h0");
  for (let i = 0; i < SAMPLES; i++) {
    if (state.values[i] > state.level) continue;
    ctx.beginPath();
    ctx.arc(X(i), Y(i), 2.4, 0, 2 * Math.PI);
    ctx.fill();
  }
  if (state.level >= low && state.level <= high) {
    referenceLine(ctx, frame.left, frame.y(state.level), frame.right, frame.y(state.level), `${t("level", "しきい値")} = ${format(state.level)}`);
  }

  const cls = state.hovered0;
  if (cls) {
    // The valley that belongs to the class, with the minimum where it is born and the maximum where it dies.
    ctx.strokeStyle = colour("--h0");
    ctx.lineWidth = 4;
    ctx.lineCap = "round";
    const valley = cls.pixels().sort((a, b) => a - b);
    ctx.beginPath();
    valley.forEach((i, k) => ctx[k && valley[k - 1] === i - 1 ? "lineTo" : "moveTo"](X(i), Y(i)));
    ctx.stroke();
    const mark = (index, text, above) => {
      if (index < 0) return;
      ctx.beginPath();
      ctx.arc(X(index), Y(index), 6, 0, 2 * Math.PI);
      ctx.strokeStyle = colour("--ink");
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = colour("--ink");
      ctx.textAlign = "center";
      ctx.textBaseline = above ? "bottom" : "top";
      ctx.fillText(text, X(index), Y(index) + (above ? -9 : 9));
    };
    mark(cls.birthIndex, t("birth", "発生"), false);
    mark(cls.deathIndex, t("death", "消滅"), true);
  }
}

function drawEmbedding() {
  const { ctx, width, height } = prepare(embeddingCanvas);
  if (width === 0) return;
  const [low, high] = range();
  // The same scale on both axes, so that a circle looks like a circle.
  const plotWidth = width - 60;
  const plotHeight = height - 62;
  const side = Math.min(plotWidth, plotHeight);
  const left = 46 + (plotWidth - side) / 2;
  const frame = new Frame(width, height, { x0: low, x1: high, y0: low, y1: high }, { left, right: width - left - side, top: 22, bottom: height - 22 - side });
  frame.axes(ctx, { xLabel: "x(t)", yLabel: "x(t + τ)" });
  const points = state.embedded;

  ctx.strokeStyle = colour("--axis");
  ctx.lineWidth = 1;
  ctx.beginPath();
  points.forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](frame.x(x), frame.y(y)));
  ctx.stroke();

  const cls = state.hovered1;
  if (cls) {
    ctx.strokeStyle = colour("--h1");
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.beginPath();
    for (const [u, v] of cls.cycle) {
      ctx.moveTo(frame.x(points[u][0]), frame.y(points[u][1]));
      ctx.lineTo(frame.x(points[v][0]), frame.y(points[v][1]));
    }
    ctx.stroke();
  }

  ctx.fillStyle = colour("--point");
  for (const [x, y] of points) {
    ctx.beginPath();
    ctx.arc(frame.x(x), frame.y(y), 2.6, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function drawLevel() {
  diagram0.update({ level: state.level });
  drawSignal();
  const pieces = state.sublevel.h0.filter((cls) => cls.birth <= state.level && state.level < cls.death).length;
  document.getElementById("valleys").textContent = t(
    `Below the level ${format(state.level)} the signal has ${pieces} piece${pieces === 1 ? "" : "s"} (β0 = ${pieces}).`,
    `しきい値 ${format(state.level)} より下の部分は ${pieces} 個に分かれています（β0 = ${pieces}）．`,
  );
}

function setLevel(value) {
  state.level = value;
  levelRange.set(value);
  drawLevel();
}

function drawEmbeddingPanels() {
  const classes = state.rips.h1;
  let limit = 0.5;
  for (const cls of classes) limit = Math.max(limit, cls.death);
  const group = [{ name: "H1", colour: "--h1", marker: "triangle", classes }];
  diagram1.update({ groups: group, min: 0, max: Math.ceil(limit * 1.1 * 10) / 10 });
  fillTable(document.getElementById("values1"), group, 6);
  drawEmbedding();
  const best = classes.reduce((a, b) => (!a || b.death - b.birth > a.death - a.birth ? b : a), null);
  document.getElementById("loop").textContent = best
    ? t(
        `${state.embedded.length} points. Longest-lived loop: born at ${format(best.birth)}, dies at ${format(best.death)}, lifetime ${format(best.death - best.birth)}.`,
        `${state.embedded.length} 点．最も寿命の長い輪: 発生 ${format(best.birth)}，消滅 ${format(best.death)}，寿命 ${format(best.death - best.birth)}．`,
      )
    : t(`${state.embedded.length} points. No loop.`, `${state.embedded.length} 点．輪はありません．`);
}

function refresh() {
  makeSignal();
  const [low, high] = range();
  levelRange.input.min = String(low);
  levelRange.input.max = String(high);
  state.level = Math.min(high, Math.max(low, state.level));
  levelRange.set(state.level);
  const group = [{ name: "H0", colour: "--h0", marker: "circle", classes: state.sublevel.h0 }];
  diagram0.update({ groups: group, min: low, max: high, levelName: t("level", "しきい値") });
  fillTable(document.getElementById("values0"), group, 6);
  drawLevel();
  embed();
  drawEmbeddingPanels();
}

function newNoise() {
  const random = randomSource(state.seed);
  state.noiseShape = Array.from({ length: SAMPLES }, () => normal(random));
}

document.getElementById("resample").addEventListener("click", () => {
  state.seed += 1;
  newNoise();
  refresh();
});

new ResizeObserver(drawSignal).observe(signalCanvas);
new ResizeObserver(drawEmbedding).observe(embeddingCanvas);
onRedraw(refresh);
newNoise();
refresh();
