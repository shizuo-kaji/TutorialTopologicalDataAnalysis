// Page 5: gradient descent on a function of the Vietoris–Rips persistence diagram.

import { bindRange, colour, format, initPage, onRedraw, randomSource, t } from "./lib/common.js";
import { DiagramView, LineChart, prepare } from "./lib/plot.js";
import { SHAPES, clampToSquare } from "./lib/shapes.js";
import { distanceMatrix, ripsPersistence } from "./ph/rips.js";

initPage();

const STEPS_PER_SECOND = 100;
const HISTORY = 4000;
const GRAB_RADIUS = 14;

// Each objective is a quantity read off the diagram and the direction in which to push it.
const OBJECTIVES = {
  one: { sign: +1, name: () => t("lifetime of the longest-lived loop", "最も寿命の長い輪の寿命") },
  all: { sign: +1, name: () => t("sum of the lifetimes of H1", "H1 の寿命の和") },
  none: { sign: -1, name: () => t("sum of the lifetimes of H1", "H1 の寿命の和") },
  spread: { sign: +1, name: () => t("sum of the lifetimes of H0", "H0 の寿命の和") },
};

const canvas = document.getElementById("cloud");
const shapeSelect = document.getElementById("shape");
const objectiveSelect = document.getElementById("objective");
const runButton = document.getElementById("run");

const state = {
  seed: 1,
  start: [],
  points: [],
  ph: { h0: [], h1: [] },
  terms: [],
  gradient: [],
  value: 0,
  steps: 0,
  history: [],
  running: false,
};

const diagram = new DiagramView(document.getElementById("diagram"), {
  xLabel: () => t("birth", "発生"),
  yLabel: () => t("death", "消滅"),
});
const history = new LineChart(document.getElementById("history"), {
  xLabel: () => t("step", "ステップ"),
  yLabel: () => t("value", "値"),
});

const countRange = bindRange("count", resample, String);
const rateRange = bindRange("rate", () => {}, (v) => v.toFixed(3));

/**
 * Evaluate the objective at the current positions.
 * `terms` lists the edges whose lengths enter it, with the sign of their contribution,
 * and `gradient` is the derivative of the quantity with respect to every point.
 */
function evaluate() {
  const points = state.points;
  state.ph = ripsPersistence(distanceMatrix(points), points.length);
  const loops = [...state.ph.h1].sort((a, b) => b.death - b.birth - (a.death - a.birth));
  const terms = [];
  let value = 0;
  if (objectiveSelect.value === "spread") {
    for (const cls of state.ph.h0) {
      if (!cls.edge) continue;
      value += cls.death;
      terms.push({ edge: cls.edge, weight: 1, death: true, degree: 0 });
    }
  } else {
    for (const cls of objectiveSelect.value === "one" ? loops.slice(0, 1) : loops) {
      value += cls.death - cls.birth;
      terms.push({ edge: cls.deathEdge, weight: 1, death: true, degree: 1 });
      terms.push({ edge: cls.birthEdge, weight: -1, death: false, degree: 1 });
    }
  }
  const gradient = points.map(() => [0, 0]);
  for (const { edge: [u, v], weight } of terms) {
    const dx = points[u][0] - points[v][0];
    const dy = points[u][1] - points[v][1];
    const length = Math.hypot(dx, dy) || 1;
    gradient[u][0] += (weight * dx) / length;
    gradient[u][1] += (weight * dy) / length;
    gradient[v][0] -= (weight * dx) / length;
    gradient[v][1] -= (weight * dy) / length;
  }
  Object.assign(state, { terms, gradient, value });
}

/** One step of gradient ascent or descent, keeping the points inside the square. */
function advance() {
  const { sign } = OBJECTIVES[objectiveSelect.value];
  const rate = rateRange.value;
  state.points.forEach((p, i) => {
    p[0] += sign * rate * state.gradient[i][0];
    p[1] += sign * rate * state.gradient[i][1];
  });
  clampToSquare(state.points, 0.03);
  state.steps += 1;
  evaluate();
  state.history.push([state.steps, state.value]);
  if (state.history.length > HISTORY) state.history.shift();
}

function drawCloud() {
  const { ctx, width, height } = prepare(canvas);
  if (width === 0) return;
  const points = state.points;
  const X = (i) => points[i][0] * width;
  const Y = (i) => points[i][1] * height;
  const { sign } = OBJECTIVES[objectiveSelect.value];

  ctx.lineCap = "round";
  for (const term of state.terms) {
    const [u, v] = term.edge;
    ctx.strokeStyle = colour(term.degree === 0 ? "--h0" : "--h1");
    ctx.lineWidth = term.degree === 0 ? 1.25 : 2;
    ctx.setLineDash(term.death && term.degree === 1 ? [6, 5] : []);
    ctx.beginPath();
    ctx.moveTo(X(u), Y(u));
    ctx.lineTo(X(v), Y(v));
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // Arrows in the direction of the next move, with lengths relative to the largest one.
  let largest = 0;
  for (const g of state.gradient) largest = Math.max(largest, Math.hypot(g[0], g[1]));
  ctx.strokeStyle = colour("--ink");
  ctx.fillStyle = colour("--ink");
  ctx.lineWidth = 1.5;
  state.gradient.forEach((g, i) => {
    const size = Math.hypot(g[0], g[1]);
    if (size < 1e-9) return;
    const length = 10 + 16 * (size / largest);
    const ux = (sign * g[0]) / size;
    const uy = (sign * g[1]) / size;
    const x0 = X(i) + 5 * ux;
    const y0 = Y(i) + 5 * uy;
    const x1 = X(i) + (5 + length) * ux;
    const y1 = Y(i) + (5 + length) * uy;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x1 + 4 * ux, y1 + 4 * uy);
    ctx.lineTo(x1 - 3.5 * uy, y1 + 3.5 * ux);
    ctx.lineTo(x1 + 3.5 * uy, y1 - 3.5 * ux);
    ctx.closePath();
    ctx.fill();
  });

  ctx.fillStyle = colour("--point");
  ctx.strokeStyle = colour("--surface");
  ctx.lineWidth = 1.5;
  for (let i = 0; i < points.length; i++) {
    ctx.beginPath();
    ctx.arc(X(i), Y(i), 4, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
}

function draw() {
  let limit = 0.2;
  for (const cls of [...state.ph.h0, ...state.ph.h1]) if (Number.isFinite(cls.death)) limit = Math.max(limit, cls.death);
  diagram.update({
    groups: [
      { name: "H0", colour: "--h0", marker: "circle", classes: state.ph.h0 },
      { name: "H1", colour: "--h1", marker: "triangle", classes: state.ph.h1 },
    ],
    min: 0,
    max: Math.ceil(limit * 1.1 * 10) / 10,
  });
  const objective = OBJECTIVES[objectiveSelect.value];
  const dimension = objectiveSelect.value === "spread" ? "--h0" : "--h1";
  history.update({
    series: [{ name: t("value", "値"), colour: dimension, points: state.history }],
    xRange: [Math.max(0, state.steps - HISTORY), Math.max(state.steps, 50)],
  });
  drawCloud();
  const moving = state.gradient.filter((g) => Math.hypot(g[0], g[1]) > 1e-9).length;
  document.getElementById("quantity").textContent = t(
    `Plotted: the ${objective.name()}, which is being ${objective.sign > 0 ? "increased" : "decreased"}.`,
    `縦軸は${objective.name()}で，これを${objective.sign > 0 ? "大きく" : "小さく"}しています．`,
  );
  document.getElementById("status").textContent = t(
    `Step ${state.steps}: value ${format(state.value)}; ${moving} of ${state.points.length} points receive a gradient.`,
    `ステップ ${state.steps}: 値 ${format(state.value)}．${state.points.length} 点のうち ${moving} 点に勾配が届いています．`,
  );
}

/** Start a new curve from the current positions. */
function restartHistory() {
  state.steps = 0;
  evaluate();
  state.history = [[0, state.value]];
  draw();
}

function resample() {
  const make = SHAPES[shapeSelect.value];
  const noise = shapeSelect.value === "uniform" ? 0 : 0.03;
  // The uniform sample starts in the middle of the square, to leave room for the loops to grow.
  state.start = clampToSquare(make(countRange.value, noise, randomSource(state.seed))).map(([x, y]) =>
    shapeSelect.value === "uniform" ? [0.5 + 0.6 * (x - 0.5), 0.5 + 0.6 * (y - 0.5)] : [x, y],
  );
  reset();
}

function reset() {
  state.points = state.start.map((p) => [...p]);
  restartHistory();
}

function setRunning(running) {
  state.running = running;
  const [en, ja] = runButton.querySelectorAll("span");
  en.textContent = running ? "Pause" : "Run";
  ja.textContent = running ? "停止" : "実行";
  if (running) {
    lastFrame = performance.now();
    requestAnimationFrame(frame);
  }
}

// The number of steps per frame follows the clock, so that the speed does not depend on the display.
let lastFrame = 0;
function frame(now) {
  if (!state.running) return;
  const due = Math.round(((now - lastFrame) * STEPS_PER_SECOND) / 1000);
  if (due >= 1) {
    lastFrame = now;
    for (let i = 0; i < Math.min(due, 12); i++) advance();
    draw();
  }
  requestAnimationFrame(frame);
}

runButton.addEventListener("click", () => setRunning(!state.running));
document.getElementById("step").addEventListener("click", () => {
  setRunning(false);
  advance();
  draw();
});
document.getElementById("reset").addEventListener("click", () => {
  setRunning(false);
  reset();
});
document.getElementById("resample").addEventListener("click", () => {
  state.seed += 1;
  resample();
});
shapeSelect.addEventListener("change", resample);
// A new objective measures a different quantity, so the curve starts again; the points stay where they are.
objectiveSelect.addEventListener("change", restartHistory);

// Dragging a point by hand.
function position(event) {
  const rect = canvas.getBoundingClientRect();
  return [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height];
}
let dragged = -1;
canvas.addEventListener("pointerdown", (event) => {
  const [x, y] = position(event);
  let bestDistance = GRAB_RADIUS / canvas.clientWidth;
  state.points.forEach((p, i) => {
    const distance = Math.hypot(p[0] - x, p[1] - y);
    if (distance < bestDistance) {
      bestDistance = distance;
      dragged = i;
    }
  });
  if (dragged >= 0) canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", (event) => {
  if (dragged < 0) return;
  state.points[dragged] = position(event);
  clampToSquare(state.points, 0.03);
  evaluate();
  if (!state.running) draw();
});
for (const type of ["pointerup", "pointercancel"]) {
  canvas.addEventListener(type, () => {
    dragged = -1;
  });
}

new ResizeObserver(drawCloud).observe(canvas);
onRedraw(draw);
resample();
