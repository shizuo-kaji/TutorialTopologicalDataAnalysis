// Page 2: sublevel persistence of a greyscale image (cubical complex).

import { bindRange, colour, initPage, onRedraw, oncePerFrame, randomSource, rgba, t } from "./lib/common.js";
import { PICTURES, SIZE, pictureFromFile } from "./lib/pictures.js";
import { DiagramView, LineChart, drawMarker, fillTable, prepare } from "./lib/plot.js";
import { cubicalPersistence } from "./ph/cubical.js";

initPage();

const MAX_MARKS = 80;

const canvas = document.getElementById("image");
const pictureSelect = document.getElementById("picture");
const constructionSelect = document.getElementById("construction");
const brushSelect = document.getElementById("brush");
const marksBox = document.getElementById("marks");
const playButton = document.getElementById("play");
const buffer = document.createElement("canvas");
buffer.width = buffer.height = SIZE;

const state = {
  values: new Float32Array(SIZE * SIZE),
  seed: 1,
  level: 120,
  minimum: 20,
  ph: { h0: [], h1: [] },
  hovered: null,
  region: null,
  playing: false,
};

const lifetime = (cls) => cls.death - cls.birth;
const kept = (cls) => lifetime(cls) >= state.minimum;

const diagram = new DiagramView(document.getElementById("diagram"), {
  xLabel: () => t("birth (grey level)", "発生（濃度）"),
  yLabel: () => t("death (grey level)", "消滅（濃度）"),
  onHover: (cls) => {
    state.hovered = cls;
    state.region = cls ? new Set(cls.pixels()) : null;
    drawImage();
  },
  onPick: (cls) => setLevel(Number.isFinite(cls.death) ? Math.floor((cls.birth + cls.death) / 2) : cls.birth),
});
diagram.faded = (cls) => !kept(cls);
// The band next to the diagonal that the minimum lifetime removes.
diagram.overlay = (ctx, frame) => {
  if (state.minimum <= 0) return;
  ctx.save();
  ctx.fillStyle = colour("--alive");
  ctx.beginPath();
  ctx.moveTo(frame.x(0), frame.y(0));
  ctx.lineTo(frame.x(255), frame.y(255));
  ctx.lineTo(frame.x(255 - state.minimum), frame.y(255));
  ctx.lineTo(frame.x(0), frame.y(state.minimum));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
};

const curves = new LineChart(document.getElementById("curves"), {
  xLabel: () => t("level t", "しきい値 t"),
  yLabel: () => t("number of classes", "クラスの数"),
  yWhole: true,
  onPick: (level) => setLevel(level),
});

const levelRange = bindRange("level", (value) => {
  state.level = value;
  drawLevel();
}, String);
bindRange("lifetime", (value) => {
  state.minimum = value;
  drawAll();
}, String);
const sizeRange = bindRange("size", () => {}, String);

function groups() {
  return [
    { name: "H0", colour: "--h0", marker: "circle", classes: state.ph.h0 },
    { name: "H1", colour: "--h1", marker: "triangle", classes: state.ph.h1 },
  ];
}

/** Number of kept classes alive at each grey level from 0 to 255. */
function bettiCurve(classes) {
  const change = new Int32Array(257);
  for (const cls of classes) {
    if (!kept(cls)) continue;
    change[cls.birth]++;
    if (Number.isFinite(cls.death)) change[cls.death]--;
  }
  const points = [];
  let count = 0;
  for (let level = 0; level < 256; level++) {
    count += change[level];
    points.push([level, count]);
  }
  return points;
}

function compute() {
  state.ph = cubicalPersistence(state.values, SIZE, SIZE, constructionSelect.value);
  state.hovered = null;
  state.region = null;
}

function drawImage() {
  const { ctx, width, height } = prepare(canvas);
  if (width === 0) return;
  const image = buffer.getContext("2d").createImageData(SIZE, SIZE);
  const tint = rgba(colour("--h0"));
  const highlight = state.hovered ? rgba(colour(state.ph.h1.includes(state.hovered) ? "--h1" : "--h0")) : null;
  for (let i = 0; i < SIZE * SIZE; i++) {
    const grey = state.values[i];
    let rgb = [grey, grey, grey];
    if (grey <= state.level) rgb = rgb.map((c, k) => 0.5 * c + 0.5 * 255 * tint[k]);
    if (state.region && state.region.has(i)) rgb = rgb.map((c, k) => 0.2 * c + 0.8 * 255 * highlight[k]);
    image.data.set([rgb[0], rgb[1], rgb[2], 255], 4 * i);
  }
  buffer.getContext("2d").putImageData(image, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(buffer, 0, 0, width, height);

  const cell = width / SIZE;
  const centre = (index) => [((index % SIZE) + 0.5) * cell, (Math.floor(index / SIZE) + 0.5) * (height / SIZE)];
  if (marksBox.checked) {
    // H0 is marked at its darkest pixel, H1 at the brightest pixel inside the hole.
    const marks = [
      ...state.ph.h0.filter(kept).map((cls) => ({ cls, index: cls.birthIndex, marker: "circle", fill: "--h0" })),
      ...state.ph.h1.filter(kept).map((cls) => ({ cls, index: cls.deathIndex, marker: "triangle", fill: "--h1" })),
    ];
    marks.sort((a, b) => lifetime(b.cls) - lifetime(a.cls));
    for (const mark of marks.slice(0, MAX_MARKS)) {
      const [x, y] = centre(mark.index);
      drawMarker(ctx, x, y, { marker: mark.marker, fill: colour(mark.fill), radius: 4 });
    }
  }
  const cls = state.hovered;
  if (cls) {
    const label = (index, text) => {
      if (index < 0) return;
      const [x, y] = centre(index);
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#fff";
      ctx.strokeRect(x - cell / 2 - 1, y - cell / 2 - 1, cell + 2, cell + 2);
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#000";
      ctx.strokeRect(x - cell / 2 - 2.5, y - cell / 2 - 2.5, cell + 5, cell + 5);
      ctx.font = '12px system-ui, -apple-system, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif';
      ctx.textBaseline = "middle";
      const toLeft = x > width * 0.7;
      ctx.textAlign = toLeft ? "right" : "left";
      const tx = x + (toLeft ? -cell - 4 : cell + 4);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#fff";
      ctx.strokeText(text, tx, y);
      ctx.fillStyle = "#000";
      ctx.fillText(text, tx, y);
    };
    label(cls.birthIndex, t("birth", "発生"));
    label(cls.deathIndex, t("death", "消滅"));
  }
}

function drawLevel() {
  const level = state.level;
  diagram.update({ level });
  curves.update({ level });
  drawImage();
  const alive = (classes) => classes.filter((cls) => kept(cls) && cls.birth <= level && level < cls.death).length;
  const b0 = alive(state.ph.h0);
  const b1 = alive(state.ph.h1);
  const n0 = state.ph.h0.filter(kept).length;
  const n1 = state.ph.h1.filter(kept).length;
  document.getElementById("betti").textContent = t(
    `Lifetime at least ${state.minimum}: ${n0} of H0, ${n1} of H1. At t = ${level}: β0 = ${b0}, β1 = ${b1}.`,
    `寿命が ${state.minimum} 以上のクラス: H0 が ${n0} 個，H1 が ${n1} 個．t = ${level} のとき: β0 = ${b0}，β1 = ${b1}．`,
  );
}

function drawAll() {
  diagram.update({ groups: groups(), min: 0, max: 255, levelName: "t" });
  curves.update({
    series: [
      { name: "β0", colour: "--h0", points: bettiCurve(state.ph.h0), step: true },
      { name: "β1", colour: "--h1", points: bettiCurve(state.ph.h1), step: true },
    ],
    xRange: [0, 255],
    levelName: "t",
  });
  fillTable(document.getElementById("values"), groups());
  drawLevel();
}

function setLevel(value) {
  state.level = Math.min(255, Math.max(0, Math.round(value)));
  levelRange.set(state.level);
  drawLevel();
}

function refresh() {
  compute();
  drawAll();
}
const refreshSoon = oncePerFrame(refresh);

function generate() {
  state.values = PICTURES[pictureSelect.value](randomSource(state.seed));
  refresh();
}

pictureSelect.addEventListener("change", generate);
document.getElementById("resample").addEventListener("click", () => {
  state.seed += 1;
  generate();
});
document.getElementById("invert").addEventListener("click", () => {
  state.values = state.values.map((v) => 255 - v);
  refresh();
});
document.getElementById("file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    state.values = await pictureFromFile(file);
    refresh();
  } catch (error) {
    document.getElementById("betti").textContent = t("This file could not be read as an image.", "このファイルは画像として読み込めませんでした．");
  }
});
constructionSelect.addEventListener("change", refresh);
brushSelect.addEventListener("change", () => canvas.classList.toggle("touch", brushSelect.value !== "off"));
marksBox.addEventListener("change", drawImage);

// Drawing on the image with the brush.
function stamp(cx, cy) {
  const radius = sizeRange.value;
  const sign = brushSelect.value === "darken" ? -1 : 1;
  for (let y = Math.max(0, Math.floor(cy - radius)); y <= Math.min(SIZE - 1, Math.ceil(cy + radius)); y++) {
    for (let x = Math.max(0, Math.floor(cx - radius)); x <= Math.min(SIZE - 1, Math.ceil(cx + radius)); x++) {
      const distance = Math.hypot(x - cx, y - cy);
      if (distance > radius) continue;
      const i = y * SIZE + x;
      const amount = radius <= 1 ? 255 : 90 * (1 - (distance / radius) ** 2);
      state.values[i] = Math.min(255, Math.max(0, Math.round(state.values[i] + sign * amount)));
    }
  }
}
// Stamps are placed at even spacing along the stroke: a fast stroke leaves no gaps and a slow one does not pile up.
let stroke = null;
function paint(event) {
  const rect = canvas.getBoundingClientRect();
  const x = ((event.clientX - rect.left) / rect.width) * SIZE - 0.5;
  const y = ((event.clientY - rect.top) / rect.height) * SIZE - 0.5;
  const spacing = Math.max(0.5, sizeRange.value / 2);
  if (!stroke) {
    stroke = [x, y];
    stamp(x, y);
  } else {
    let distance = Math.hypot(x - stroke[0], y - stroke[1]);
    while (distance >= spacing) {
      stroke = [stroke[0] + ((x - stroke[0]) * spacing) / distance, stroke[1] + ((y - stroke[1]) * spacing) / distance];
      stamp(stroke[0], stroke[1]);
      distance -= spacing;
    }
  }
  refreshSoon();
}
canvas.addEventListener("pointerdown", (event) => {
  if (brushSelect.value === "off" || event.button !== 0) return;
  stroke = null;
  canvas.setPointerCapture(event.pointerId);
  paint(event);
});
canvas.addEventListener("pointermove", (event) => {
  if (stroke && canvas.hasPointerCapture(event.pointerId)) paint(event);
});
for (const type of ["pointerup", "pointercancel"]) {
  canvas.addEventListener(type, () => {
    stroke = null;
  });
}

// Sweep the level from black to white.
function setPlaying(playing) {
  state.playing = playing;
  const [en, ja] = playButton.querySelectorAll("span");
  en.textContent = playing ? "Pause" : "Play";
  ja.textContent = playing ? "停止" : "再生";
}
function step(start, from) {
  requestAnimationFrame((now) => {
    if (!state.playing) return;
    const next = from + ((now - start) / 10000) * 255;
    if (next >= 255) {
      setLevel(255);
      setPlaying(false);
      return;
    }
    setLevel(next);
    step(start, from);
  });
}
playButton.addEventListener("click", () => {
  setPlaying(!state.playing);
  if (!state.playing) return;
  if (state.level >= 255) setLevel(0);
  step(performance.now(), state.level);
});

new ResizeObserver(drawImage).observe(canvas);
onRedraw(() => {
  fillTable(document.getElementById("values"), groups());
  drawLevel();
});
generate();
