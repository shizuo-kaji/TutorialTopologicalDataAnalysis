// Page 1: the Vietoris–Rips complex of a point cloud in the plane and its persistent homology.

import { bindRange, colour, format, initPage, onRedraw, oncePerFrame, randomSource, t } from "./lib/common.js";
import { TriangleLayer, trianglesByDiameter } from "./lib/faces.js";
import { BarcodeView, DiagramView, fillTable, prepare } from "./lib/plot.js";
import { SHAPES, clampToSquare } from "./lib/shapes.js";
import { bettiNumber, distanceMatrix, ripsPersistence } from "./ph/rips.js";

initPage();

const MAX_POINTS = 150;
const GRAB_RADIUS = 14;

const canvas = document.getElementById("cloud");
const shapeSelect = document.getElementById("shape");
const discsBox = document.getElementById("discs");
const playButton = document.getElementById("play");
const faces = new TriangleLayer();

const state = {
  points: [],
  seed: 1,
  epsilon: 0.2,
  limit: 1,
  ph: { h0: [], h1: [] },
  edges: [],
  triangles: { indices: new Uint16Array(0), ends: new Int32Array(1) },
  hovered: null,
  playing: false,
};

const pick = (cls) => {
  if (!Number.isFinite(cls.death)) return;
  setEpsilon((cls.birth + cls.death) / 2);
};
const hover = (cls) => {
  state.hovered = cls;
  diagram.highlight(cls);
  barcode.highlight(cls);
  drawCloud();
};
const axis = { xLabel: () => t("birth", "発生"), yLabel: () => t("death", "消滅") };
const diagram = new DiagramView(document.getElementById("diagram"), { ...axis, onHover: hover, onPick: pick });
const barcode = new BarcodeView(document.getElementById("barcode"), { xLabel: () => t("scale ε", "スケール ε"), onHover: hover, onPick: pick });

const countRange = bindRange("count", resample, (v) => String(v));
const noiseRange = bindRange("noise", resample);
const epsilonRange = bindRange("epsilon", (value) => {
  state.epsilon = value;
  drawLevel();
});

function groups() {
  return [
    { name: "H0", colour: "--h0", marker: "circle", classes: state.ph.h0 },
    { name: "H1", colour: "--h1", marker: "triangle", classes: state.ph.h1 },
  ];
}

function compute() {
  const points = state.points;
  const n = points.length;
  const dist = distanceMatrix(points);
  state.ph = ripsPersistence(dist, n);

  let longest = 0;
  for (const cls of [...state.ph.h0, ...state.ph.h1]) if (Number.isFinite(cls.death)) longest = Math.max(longest, cls.death);
  state.limit = Math.max(0.2, Math.ceil(longest * 1.1 * 20) / 20);

  state.edges = [];
  for (let u = 0; u < n; u++) {
    for (let v = u + 1; v < n; v++) if (dist[u * n + v] <= state.limit) state.edges.push([dist[u * n + v], u, v]);
  }
  state.edges.sort((a, b) => a[0] - b[0]);
  state.triangles = trianglesByDiameter(n, state.edges);
  faces.setData(points, state.triangles.indices);
}

/** Number of edges of length at most epsilon. */
function edgeCount(epsilon) {
  let low = 0;
  let high = state.edges.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (state.edges[middle][0] <= epsilon) low = middle + 1;
    else high = middle;
  }
  return low;
}

function drawCloud() {
  const { ctx, width, height } = prepare(canvas);
  if (width === 0) return;
  const points = state.points;
  const X = (i) => points[i][0] * width;
  const Y = (i) => points[i][1] * height;
  const epsilon = state.epsilon;

  if (discsBox.checked) {
    ctx.fillStyle = colour("--disc");
    ctx.beginPath();
    const radius = (epsilon / 2) * width;
    for (let i = 0; i < points.length; i++) {
      ctx.moveTo(X(i) + radius, Y(i));
      ctx.arc(X(i), Y(i), radius, 0, 2 * Math.PI);
    }
    ctx.fill();
  }

  const shown = edgeCount(epsilon);
  const triangleCount = state.triangles.ends[shown];
  if (faces.available) {
    faces.drawInto(ctx, triangleCount, width, height, colour("--face"));
  } else if (triangleCount <= 20000) {
    // Without WebGL: one path, every triangle counter-clockwise so that overlaps fill as one region.
    const { indices } = state.triangles;
    ctx.fillStyle = colour("--face");
    ctx.beginPath();
    for (let i = 0; i < 3 * triangleCount; i += 3) {
      const [u, v, w] = [indices[i], indices[i + 1], indices[i + 2]];
      const area = (X(v) - X(u)) * (Y(w) - Y(u)) - (Y(v) - Y(u)) * (X(w) - X(u));
      ctx.moveTo(X(u), Y(u));
      ctx.lineTo(area >= 0 ? X(v) : X(w), area >= 0 ? Y(v) : Y(w));
      ctx.lineTo(area >= 0 ? X(w) : X(v), area >= 0 ? Y(w) : Y(v));
      ctx.closePath();
    }
    ctx.fill("nonzero");
  }

  ctx.strokeStyle = colour("--ink-2");
  ctx.lineWidth = 1;
  ctx.globalAlpha = Math.max(0.07, Math.min(0.55, 150 / Math.max(shown, 1)));
  ctx.beginPath();
  for (let i = 0; i < shown; i++) {
    const [, u, v] = state.edges[i];
    ctx.moveTo(X(u), Y(u));
    ctx.lineTo(X(v), Y(v));
  }
  ctx.stroke();
  ctx.globalAlpha = 1;

  const cls = state.hovered;
  if (cls && cls.cycle) {
    // A loop that represents the class, and the triangle that fills it in.
    const [a, b, c] = cls.deathTriangle;
    ctx.fillStyle = colour("--h1");
    ctx.globalAlpha = 0.55;
    ctx.beginPath();
    ctx.moveTo(X(a), Y(a));
    ctx.lineTo(X(b), Y(b));
    ctx.lineTo(X(c), Y(c));
    ctx.closePath();
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = colour("--h1");
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.beginPath();
    for (const [u, v] of cls.cycle) {
      ctx.moveTo(X(u), Y(u));
      ctx.lineTo(X(v), Y(v));
    }
    ctx.stroke();
  } else if (cls && cls.edge) {
    // The edge that joins two components and so ends this class.
    const [u, v] = cls.edge;
    ctx.strokeStyle = colour("--h0");
    ctx.lineWidth = 4;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(X(u), Y(u));
    ctx.lineTo(X(v), Y(v));
    ctx.stroke();
  }

  ctx.fillStyle = colour("--point");
  ctx.strokeStyle = colour("--surface");
  ctx.lineWidth = 1.5;
  const size = points.length > 80 ? 3 : 4;
  for (let i = 0; i < points.length; i++) {
    ctx.beginPath();
    ctx.arc(X(i), Y(i), size, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }

  // Scale bar of length ε.
  const bar = epsilon * width;
  ctx.strokeStyle = colour("--ink");
  ctx.fillStyle = colour("--ink");
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(10, height - 12);
  ctx.lineTo(10 + bar, height - 12);
  ctx.moveTo(10, height - 16);
  ctx.lineTo(10, height - 8);
  ctx.moveTo(10 + bar, height - 16);
  ctx.lineTo(10 + bar, height - 8);
  ctx.stroke();
  ctx.textBaseline = "bottom";
  ctx.fillText(`ε = ${format(epsilon)}`, 10, height - 19);

  if (points.length === 0) {
    ctx.fillStyle = colour("--ink-2");
    ctx.textAlign = "center";
    ctx.fillText(t("Click here to place points.", "ここをクリックして点を置いてください．"), width / 2, height / 2);
  }
}

function drawLevel() {
  const epsilon = state.epsilon;
  diagram.update({ level: epsilon });
  barcode.update({ level: epsilon });
  drawCloud();
  const b0 = bettiNumber(state.ph.h0, epsilon);
  const b1 = bettiNumber(state.ph.h1, epsilon);
  document.getElementById("betti").textContent = t(
    `At ε = ${format(epsilon)}: ${b0} component${b0 === 1 ? "" : "s"} (β0 = ${b0}), ${b1} loop${b1 === 1 ? "" : "s"} (β1 = ${b1}).`,
    `ε = ${format(epsilon)} のとき: 連結成分 ${b0} 個（β0 = ${b0}），輪 ${b1} 個（β1 = ${b1}）．`,
  );
}

function setEpsilon(value) {
  state.epsilon = Math.min(Math.max(value, 0), state.limit);
  epsilonRange.set(state.epsilon);
  drawLevel();
}

function refresh() {
  compute();
  state.hovered = null;
  epsilonRange.setMax(state.limit, state.limit / 400);
  state.epsilon = Math.min(state.epsilon, state.limit);
  epsilonRange.set(state.epsilon);
  const shared = { groups: groups(), min: 0, max: state.limit, levelName: "ε" };
  diagram.update(shared);
  barcode.update(shared);
  fillTable(document.getElementById("values"), groups());
  drawLevel();
}

const refreshSoon = oncePerFrame(refresh);

function resample() {
  const make = SHAPES[shapeSelect.value];
  state.points = clampToSquare(make(countRange.value, noiseRange.value, randomSource(state.seed)));
  refresh();
}

// Editing the cloud with the pointer.
function position(event) {
  const rect = canvas.getBoundingClientRect();
  return [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height];
}

function nearest(x, y) {
  const width = canvas.clientWidth;
  let best = -1;
  let bestDistance = GRAB_RADIUS / width;
  state.points.forEach((p, i) => {
    const distance = Math.hypot(p[0] - x, p[1] - y);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = i;
    }
  });
  return best;
}

let dragged = -1;
canvas.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  const [x, y] = position(event);
  let index = nearest(x, y);
  if (index < 0) {
    if (state.points.length >= MAX_POINTS) return;
    state.points.push([x, y]);
    index = state.points.length - 1;
    refreshSoon();
  }
  dragged = index;
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", (event) => {
  if (dragged < 0) return;
  state.points[dragged] = position(event);
  clampToSquare(state.points);
  refreshSoon();
});
for (const type of ["pointerup", "pointercancel"]) {
  canvas.addEventListener(type, () => {
    dragged = -1;
  });
}
function removeAt(event) {
  const index = nearest(...position(event));
  if (index < 0) return;
  state.points.splice(index, 1);
  dragged = -1;
  refreshSoon();
}
canvas.addEventListener("dblclick", removeAt);
canvas.addEventListener("contextmenu", (event) => {
  event.preventDefault();
  removeAt(event);
});

shapeSelect.addEventListener("change", resample);
document.getElementById("resample").addEventListener("click", () => {
  state.seed += 1;
  resample();
});
discsBox.addEventListener("change", drawCloud);

// Sweep ε from zero to the end of the axis.
function setPlaying(playing) {
  state.playing = playing;
  const [en, ja] = playButton.querySelectorAll("span");
  en.textContent = playing ? "Pause" : "Play";
  ja.textContent = playing ? "停止" : "再生";
}
function step(previous) {
  requestAnimationFrame((now) => {
    if (!state.playing) return;
    const next = state.epsilon + ((now - previous) / 9000) * state.limit;
    if (next >= state.limit) {
      setEpsilon(state.limit);
      setPlaying(false);
      return;
    }
    setEpsilon(next);
    step(now);
  });
}
playButton.addEventListener("click", () => {
  setPlaying(!state.playing);
  if (!state.playing) return;
  if (state.epsilon >= state.limit) setEpsilon(0);
  step(performance.now());
});

new ResizeObserver(drawCloud).observe(canvas);
onRedraw(() => {
  fillTable(document.getElementById("values"), groups());
  drawLevel();
});
resample();
