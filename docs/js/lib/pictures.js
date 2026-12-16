// Small greyscale test images, as flat arrays of SIZE × SIZE values between 0 and 255.

import { normal } from "./common.js";

export const SIZE = 96;

/** Box blur, applied a few times so that it is close to a Gaussian blur. */
function blur(values, radius, passes = 3) {
  let source = Float32Array.from(values);
  for (let pass = 0; pass < 2 * passes; pass++) {
    const horizontal = pass % 2 === 0;
    const target = new Float32Array(SIZE * SIZE);
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        let sum = 0;
        let count = 0;
        for (let d = -radius; d <= radius; d++) {
          const xx = horizontal ? x + d : x;
          const yy = horizontal ? y : y + d;
          if (xx < 0 || yy < 0 || xx >= SIZE || yy >= SIZE) continue;
          sum += source[yy * SIZE + xx];
          count++;
        }
        target[y * SIZE + x] = sum / count;
      }
    }
    source = target;
  }
  return source;
}

/** Stretch to the range [low, high] and round to whole grey levels. */
function finish(values, low = 0, high = 255) {
  let min = Infinity;
  let max = -Infinity;
  for (const v of values) {
    min = Math.min(min, v);
    max = Math.max(max, v);
  }
  const scale = max > min ? (high - low) / (max - min) : 0;
  return Float32Array.from(values, (v) => Math.round(low + (v - min) * scale));
}

function field(value) {
  const values = new Float32Array(SIZE * SIZE);
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) values[y * SIZE + x] = value(x, y);
  return values;
}

/** Random centres that keep a distance from each other and from the border. */
function centres(count, separation, margin, random) {
  const result = [];
  for (let attempt = 0; attempt < 4000 && result.length < count; attempt++) {
    const candidate = [margin + (SIZE - 2 * margin) * random(), margin + (SIZE - 2 * margin) * random()];
    if (result.every(([x, y]) => Math.hypot(x - candidate[0], y - candidate[1]) >= separation)) result.push(candidate);
  }
  return result;
}

export const PICTURES = {
  /** Dark blobs of different depth on a bright background: one class of H0 each. */
  blobs(random) {
    const blobs = centres(9, 20, 12, random).map(([x, y]) => ({ x, y, width: 4 + 4 * random(), depth: 70 + 140 * random() }));
    return finish(
      field((x, y) => {
        let v = 228 + 2.5 * normal(random);
        for (const b of blobs) v -= b.depth * Math.exp(-((x - b.x) ** 2 + (y - b.y) ** 2) / (2 * b.width ** 2));
        return v;
      }),
      10,
      240,
    );
  },

  /** Dark rings, each a little brighter on one side: one class of H1 each. */
  rings(random) {
    const rings = centres(5, 36, 20, random).map(([x, y]) => ({
      x,
      y,
      radius: 9 + 8 * random(),
      depth: 120 + 80 * random(),
      weak: 2 * Math.PI * random(),
    }));
    return finish(
      field((x, y) => {
        let v = 225 + 4 * normal(random);
        for (const r of rings) {
          const dx = x - r.x;
          const dy = y - r.y;
          const along = 0.75 + 0.25 * Math.cos(Math.atan2(dy, dx) - r.weak);
          v -= r.depth * along * Math.exp(-((Math.hypot(dx, dy) - r.radius) ** 2) / (2 * 2.2 ** 2));
        }
        return v;
      }),
      15,
      240,
    );
  },

  /** Cells with dark walls. Brightness grows with the distance from the wall, so large cells have bright centres. */
  cells(random) {
    const sites = centres(13, 17, 4, random);
    return finish(
      field((x, y) => {
        let first = Infinity;
        let second = Infinity;
        for (const [sx, sy] of sites) {
          const d = Math.hypot(x - sx, y - sy);
          if (d < first) [first, second] = [d, first];
          else if (d < second) second = d;
        }
        return (second - first) / 2 + 0.12 * normal(random);
      }),
      25,
      245,
    );
  },

  /** A smooth random field with no particular structure. */
  noise(random) {
    return finish(blur(field(() => random()), 4), 15, 240);
  },

  /** The letters T, D and A: three components, and a hole in each of D and A. */
  letters(random) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = SIZE;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.fillStyle = "#000";
    ctx.font = "bold 40px Arial, Helvetica, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("TDA", SIZE / 2, SIZE / 2 + 2);
    const pixels = ctx.getImageData(0, 0, SIZE, SIZE).data;
    const sharp = field((x, y) => pixels[4 * (y * SIZE + x)]);
    const soft = blur(sharp, 1, 1);
    return finish(Float32Array.from(soft, (v) => v + 6 * normal(random)), 15, 240);
  },
};

/** Read an image file, crop it to a square, and reduce it to SIZE × SIZE grey levels. */
export async function pictureFromFile(file) {
  const bitmap = await createImageBitmap(file);
  const side = Math.min(bitmap.width, bitmap.height);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = SIZE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, (bitmap.width - side) / 2, (bitmap.height - side) / 2, side, side, 0, 0, SIZE, SIZE);
  const pixels = ctx.getImageData(0, 0, SIZE, SIZE).data;
  return field((x, y) => {
    const i = 4 * (y * SIZE + x);
    return Math.round(0.299 * pixels[i] + 0.587 * pixels[i + 1] + 0.114 * pixels[i + 2]);
  });
}
