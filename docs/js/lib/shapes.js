// Sample point clouds in the unit square. Each takes the number of points, the noise
// level (standard deviation) and a source of uniform random numbers.

import { normal } from "./common.js";

function ring(n, cx, cy, radius, noise, random) {
  return Array.from({ length: n }, () => {
    const angle = 2 * Math.PI * random();
    const r = radius + noise * normal(random);
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
  });
}

function blob(n, cx, cy, spread, random) {
  return Array.from({ length: n }, () => [cx + spread * normal(random), cy + spread * normal(random)]);
}

export const SHAPES = {
  circle: (n, noise, random) => ring(n, 0.5, 0.5, 0.32, noise, random),
  two: (n, noise, random) => {
    const large = Math.round(0.62 * n);
    return [...ring(large, 0.33, 0.5, 0.21, noise, random), ...ring(n - large, 0.76, 0.5, 0.12, noise, random)];
  },
  eight: (n, noise, random) => {
    const half = Math.round(n / 2);
    return [...ring(half, 0.3, 0.5, 0.19, noise, random), ...ring(n - half, 0.68, 0.5, 0.19, noise, random)];
  },
  clusters: (n, noise, random) => {
    const third = Math.round(n / 3);
    const spread = 0.035 + noise;
    return [
      ...blob(third, 0.27, 0.32, spread, random),
      ...blob(third, 0.72, 0.36, spread, random),
      ...blob(n - 2 * third, 0.48, 0.74, spread, random),
    ];
  },
  uniform: (n, noise, random) => Array.from({ length: n }, () => [0.1 + 0.8 * random(), 0.1 + 0.8 * random()]),
  empty: () => [],
};

/** Keep every point inside the unit square, a little away from the border. */
export function clampToSquare(points, margin = 0.02) {
  for (const p of points) {
    p[0] = Math.min(1 - margin, Math.max(margin, p[0]));
    p[1] = Math.min(1 - margin, Math.max(margin, p[1]));
  }
  return points;
}
