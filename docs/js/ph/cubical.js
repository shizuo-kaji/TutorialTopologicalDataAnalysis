// Persistent homology (H0 and H1) of the sublevel filtration of a greyscale image.
//
// construction "V": pixels are vertices, joined to their 4 neighbours (cripser.computePH).
// construction "T": pixels are squares, which also meet at corners (8 neighbours).
//
// H0 is computed by a union–find sweep from the darkest pixel upwards. H1 uses
// Alexander duality in the plane: a hole of the sublevel set is a bounded component
// of its complement. So a second sweep runs from the brightest pixel downwards, with
// the other connectivity and with one extra node standing for the outside of the image.

const FOUR = [[1, 0], [-1, 0], [0, 1], [0, -1]];
const EIGHT = [...FOUR, [1, 1], [1, -1], [-1, 1], [-1, -1]];

/**
 * Union–find sweep over the pixels in the given order.
 * Whenever two components meet, the younger one ends; it is reported with the pixel
 * where it started (`from`), the pixel where it ended (`at`) and its pixels (`head`, `tail`).
 */
function sweep(values, width, height, order, neighbours, withOutside) {
  const size = width * height;
  const outside = size;
  const parent = new Int32Array(size + 1).fill(-1);
  const age = new Int32Array(size + 1);
  const head = new Int32Array(size + 1).fill(-1);
  const tail = new Int32Array(size + 1).fill(-1);
  const next = new Int32Array(size).fill(-1);
  const merges = [];

  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };

  const merge = (p, q) => {
    let older = find(p);
    let younger = find(q);
    if (older === younger) return;
    if (age[older] > age[younger]) [older, younger] = [younger, older];
    const from = order[age[younger]];
    if (values[from] !== values[p]) {
      merges.push({ from, at: p, head: head[younger], tail: tail[younger] });
    }
    parent[younger] = older;
    if (older !== outside) {
      next[tail[older]] = head[younger];
      tail[older] = tail[younger];
    }
  };

  if (withOutside) {
    parent[outside] = outside;
    age[outside] = -1;
  }
  for (let k = 0; k < size; k++) {
    const p = order[k];
    const x = p % width;
    const y = (p - x) / width;
    parent[p] = p;
    age[p] = k;
    head[p] = tail[p] = p;
    for (const [dx, dy] of neighbours) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
      const q = ny * width + nx;
      if (parent[q] >= 0) merge(p, q);
    }
    if (withOutside && (x === 0 || y === 0 || x === width - 1 || y === height - 1)) merge(p, outside);
  }
  return { merges, next };
}

/** Pixels of the component (H0) or of the hole (H1) that belongs to a class. */
function pixelsOf(next, head, tail) {
  const pixels = [];
  for (let p = head; p >= 0; p = next[p]) {
    pixels.push(p);
    if (p === tail) break;
  }
  return pixels;
}

/**
 * Sublevel persistence of an image given as a flat array of width × height values.
 * Returns { h0, h1 }. Every class has `birth`, `death`, the pixels `birthIndex` and
 * `deathIndex` where it appears and disappears, and `pixels()`, which lists the
 * component (H0) or the inside of the hole (H1) just before the class dies.
 * A one-row image is a signal, and then only H0 is non-trivial.
 */
export function cubicalPersistence(values, width, height, construction = "V") {
  const size = width * height;
  const ascending = Array.from({ length: size }, (_, i) => i).sort((a, b) => values[a] - values[b] || a - b);
  const descending = Array.from({ length: size }, (_, i) => i).sort((a, b) => values[b] - values[a] || a - b);
  const [forComponents, forHoles] = construction === "T" ? [EIGHT, FOUR] : [FOUR, EIGHT];

  const up = sweep(values, width, height, ascending, forComponents, false);
  const h0 = up.merges.map((m) => ({
    birth: values[m.from],
    death: values[m.at],
    birthIndex: m.from,
    deathIndex: m.at,
    pixels: () => pixelsOf(up.next, m.head, m.tail),
  }));
  if (size > 0) {
    h0.push({
      birth: values[ascending[0]],
      death: Infinity,
      birthIndex: ascending[0],
      deathIndex: -1,
      pixels: () => ascending.slice(),
    });
  }

  const down = sweep(values, width, height, descending, forHoles, true);
  const h1 = down.merges.map((m) => ({
    birth: values[m.at],
    death: values[m.from],
    birthIndex: m.at,
    deathIndex: m.from,
    pixels: () => pixelsOf(down.next, m.head, m.tail),
  }));

  const byBirth = (a, b) => a.birth - b.birth || a.death - b.death;
  return { h0: h0.sort(byBirth), h1: h1.sort(byBirth) };
}
