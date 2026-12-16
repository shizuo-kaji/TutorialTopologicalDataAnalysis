// Page 4: two point clouds, the matching between their diagrams, and the stability bound.

import { bindRange, colour, format, initPage, onRedraw, randomSource, t } from "./lib/common.js";
import { DiagramView, LineChart, prepare } from "./lib/plot.js";
import { SHAPES, clampToSquare } from "./lib/shapes.js";
import { bottleneck, wasserstein } from "./ph/matching.js";
import { distanceMatrix, ripsPersistence } from "./ph/rips.js";

initPage();

const BASE_NOISE = 0.015;
const cloudCanvas = document.getElementById("clouds");
const shapeSelect = document.getElementById("shape");
const degreeSelect = document.getElementById("degree");
const kindSelect = document.getElementById("kind");

const state = {
  seed: 1,
  a: [],
  directions: [],
  extra: [],
  b: [],
  classesA: [],
  classesB: [],
  matching: { distance: 0, pairs: [] },
};

const diagram = new DiagramView(document.getElementById("diagram"), {
  xLabel: () => t("birth", "発生"),
  yLabel: () => t("death", "消滅"),
});
const chart = new LineChart(document.getElementById("chart"), {
  xLabel: () => "δ",
  yLabel: () => t("distance", "距離"),
  onPick: (delta) => {
    deltaRange.set(delta);
    update();
  },
});

const countRange = bindRange("count", resample, String);
const deltaRange = bindRange("delta", update);
const outlierRange = bindRange("outliers", () => {
  update();
  scheduleChart();
}, String);

const degree = () => Number(degreeSelect.value);
const diagramOf = (classes) => classes.map((cls) => [cls.birth, cls.death]);

/** The cloud B: every point of A moved by delta times its direction, plus the added points. */
function perturbed(delta) {
  const moved = state.a.map((p, i) => [p[0] + delta * state.directions[i][0], p[1] + delta * state.directions[i][1]]);
  return [...clampToSquare(moved), ...state.extra.slice(0, outlierRange.value)];
}

/** Classes of the chosen degree with finite death. */
function classes(points) {
  const ph = ripsPersistence(distanceMatrix(points), points.length);
  return (degree() === 0 ? ph.h0 : ph.h1).filter((cls) => Number.isFinite(cls.death));
}

function hausdorff(a, b) {
  const oneSided = (from, to) => {
    let worst = 0;
    for (const p of from) {
      let nearest = Infinity;
      for (const q of to) nearest = Math.min(nearest, Math.hypot(p[0] - q[0], p[1] - q[1]));
      worst = Math.max(worst, nearest);
    }
    return worst;
  };
  return Math.max(oneSided(a, b), oneSided(b, a));
}

function drawClouds() {
  const { ctx, width, height } = prepare(cloudCanvas);
  if (width === 0) return;
  const X = (p) => p[0] * width;
  const Y = (p) => p[1] * height;
  ctx.strokeStyle = colour("--axis");
  ctx.lineWidth = 1;
  ctx.beginPath();
  state.a.forEach((p, i) => {
    ctx.moveTo(X(p), Y(p));
    ctx.lineTo(X(state.b[i]), Y(state.b[i]));
  });
  ctx.stroke();
  ctx.strokeStyle = colour("--ink-2");
  ctx.lineWidth = 1.5;
  for (const p of state.b) {
    ctx.beginPath();
    ctx.arc(X(p), Y(p), 5, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.fillStyle = colour("--point");
  for (const p of state.a) {
    ctx.beginPath();
    ctx.arc(X(p), Y(p), 3, 0, 2 * Math.PI);
    ctx.fill();
  }
}

/** Lines of the matching, drawn under the markers. */
function drawMatching(ctx, frame) {
  const a = state.classesA;
  const b = state.classesB;
  const longest = state.matching.pairs.reduce((best, pair) => (pair.cost > best ? pair.cost : best), 0);
  for (const pair of state.matching.pairs) {
    const from = pair.a >= 0 ? [a[pair.a].birth, a[pair.a].death] : null;
    const to = pair.b >= 0 ? [b[pair.b].birth, b[pair.b].death] : null;
    const onDiagonal = (point) => [(point[0] + point[1]) / 2, (point[0] + point[1]) / 2];
    const start = from || onDiagonal(to);
    const end = to || onDiagonal(from);
    const thick = kindSelect.value === "bottleneck" && pair.cost === longest && longest > 0;
    ctx.strokeStyle = colour(thick ? "--ink" : "--ink-2");
    ctx.lineWidth = thick ? 3 : 1;
    ctx.beginPath();
    ctx.moveTo(frame.x(start[0]), frame.y(start[1]));
    ctx.lineTo(frame.x(end[0]), frame.y(end[1]));
    ctx.stroke();
  }
}
diagram.overlay = drawMatching;

function update() {
  const delta = deltaRange.value;
  state.b = perturbed(delta);
  state.classesB = classes(state.b);
  const a = diagramOf(state.classesA);
  const b = diagramOf(state.classesB);
  const results = { bottleneck: bottleneck(a, b), w1: wasserstein(a, b, 1), w2: wasserstein(a, b, 2) };
  state.matching = results[kindSelect.value];

  const dimension = degree();
  const style = { colour: dimension === 0 ? "--h0" : "--h1", marker: dimension === 0 ? "circle" : "triangle" };
  let limit = 0.2;
  for (const cls of [...state.classesA, ...state.classesB]) limit = Math.max(limit, cls.death);
  diagram.update({
    groups: [
      { name: `A, H${dimension}`, ...style, classes: state.classesA },
      { name: `B, H${dimension}`, ...style, hollow: true, classes: state.classesB },
    ],
    min: 0,
    max: Math.ceil(limit * 1.1 * 20) / 20,
  });
  chart.update({ level: delta, levelName: "δ" });
  drawClouds();

  const distance = hausdorff(state.a, state.b);
  document.getElementById("hausdorff").textContent = t(
    `Hausdorff distance between A and B: ${format(distance)}.`,
    `A と B の Hausdorff 距離: ${format(distance)}．`,
  );
  document.getElementById("distances").textContent = t(
    `Bottleneck ${format(results.bottleneck.distance)} (bound ${format(2 * distance)}), 1-Wasserstein ${format(results.w1.distance)}, 2-Wasserstein ${format(results.w2.distance)}.`,
    `ボトルネック ${format(results.bottleneck.distance)}（上界 ${format(2 * distance)}），1-Wasserstein ${format(results.w1.distance)}，2-Wasserstein ${format(results.w2.distance)}．`,
  );
}

/** Bottleneck distance and its bound for every position of the slider. */
function drawChart() {
  const a = diagramOf(state.classesA);
  const measured = [];
  const bound = [];
  for (let k = 0; k <= 25; k++) {
    const delta = (0.1 * k) / 25;
    const b = perturbed(delta);
    measured.push([delta, bottleneck(a, diagramOf(classes(b)), false).distance]);
    bound.push([delta, 2 * hausdorff(state.a, b)]);
  }
  document.getElementById("key").setAttribute("class", degree() === 0 ? "h0" : "h1");
  chart.update({
    series: [
      { name: t("bottleneck", "ボトルネック"), colour: degree() === 0 ? "--h0" : "--h1", points: measured },
      { name: t("2 × Hausdorff", "Hausdorff の 2 倍"), colour: "--ink-2", dashed: true, points: bound },
    ],
    xRange: [0, 0.1],
  });
}

let chartTimer = 0;
function scheduleChart() {
  clearTimeout(chartTimer);
  chartTimer = setTimeout(drawChart, 30);
}

function resample() {
  const random = randomSource(state.seed);
  state.a = clampToSquare(SHAPES[shapeSelect.value](countRange.value, BASE_NOISE, random));
  state.directions = state.a.map(() => {
    const radius = Math.sqrt(random());
    const angle = 2 * Math.PI * random();
    return [radius * Math.cos(angle), radius * Math.sin(angle)];
  });
  state.extra = [[0.5, 0.5], ...Array.from({ length: 4 }, () => [0.08 + 0.84 * random(), 0.08 + 0.84 * random()])];
  state.classesA = classes(state.a);
  update();
  scheduleChart();
}

function changeDegree() {
  state.classesA = classes(state.a);
  update();
  scheduleChart();
}

shapeSelect.addEventListener("change", resample);
degreeSelect.addEventListener("change", changeDegree);
kindSelect.addEventListener("change", update);
document.getElementById("resample").addEventListener("click", () => {
  state.seed += 1;
  resample();
});

new ResizeObserver(drawClouds).observe(cloudCanvas);
onRedraw(() => {
  update();
  drawChart();
});
resample();
