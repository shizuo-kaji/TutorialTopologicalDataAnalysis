// Persistent homology (H0 and H1, coefficients Z/2) of the Vietoris–Rips filtration
// of a finite metric space. Filtration values are distances, as in Ripser.
//
// H0 comes from Kruskal's algorithm. For H1, look at an edge uv when it enters:
//   - if uv joins two components, it kills a class of H0;
//   - if some vertex w is closer to both u and v than they are to each other, the
//     triangle uvw enters together with uv and cancels the loop that uv creates;
//   - otherwise uv creates a loop that can live for a while.
// Only loops of the last kind are tracked, and the columns of the boundary matrix
// are reduced only while at least one of them is alive.

/** Max-heap of integers; equal entries cancel in pairs when the pivot is popped. */
class Column {
  constructor() {
    this.data = new Int32Array(1024);
    this.size = 0;
  }

  clear() {
    this.size = 0;
  }

  push(value) {
    if (this.size === this.data.length) {
      const grown = new Int32Array(2 * this.size);
      grown.set(this.data);
      this.data = grown;
    }
    const data = this.data;
    let i = this.size++;
    while (i > 0) {
      const up = (i - 1) >> 1;
      if (data[up] >= value) break;
      data[i] = data[up];
      i = up;
    }
    data[i] = value;
  }

  pop() {
    const data = this.data;
    const top = data[0];
    const last = data[--this.size];
    const size = this.size;
    let i = 0;
    for (;;) {
      let child = 2 * i + 1;
      if (child >= size) break;
      if (child + 1 < size && data[child + 1] > data[child]) child++;
      if (data[child] <= last) break;
      data[i] = data[child];
      i = child;
    }
    data[i] = last;
    return top;
  }

  /** Largest entry that occurs an odd number of times, or -1 if there is none. */
  popPivot() {
    while (this.size > 0) {
      const top = this.pop();
      if (this.size > 0 && this.data[0] === top) {
        this.pop();
        continue;
      }
      return top;
    }
    return -1;
  }
}

/** Euclidean distance matrix of a list of points, stored row by row. */
export function distanceMatrix(points) {
  const n = points.length;
  const dist = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let sum = 0;
      for (let k = 0; k < points[i].length; k++) {
        const diff = points[i][k] - points[j][k];
        sum += diff * diff;
      }
      dist[i * n + j] = dist[j * n + i] = Math.sqrt(sum);
    }
  }
  return dist;
}

/**
 * Vietoris–Rips persistence of an n-point metric space given by its distance matrix.
 * Returns { h0, h1 }. Every class has `birth` and `death`. A class of H0 records the
 * edge that kills it. A class of H1 records the edge that creates it (`birthEdge`),
 * the longest edge of the triangle that kills it (`deathEdge`), that triangle, and a
 * representative loop (`cycle`, a list of edges no longer than the birth edge).
 */
export function ripsPersistence(dist, n) {
  const h0 = [{ birth: 0, death: Infinity, edge: null }];
  const h1 = [];
  if (n < 2) return { h0: n === 1 ? h0 : [], h1 };

  // Edges in the order in which they enter the filtration.
  const m = (n * (n - 1)) / 2;
  const edgeU = new Int32Array(m);
  const edgeV = new Int32Array(m);
  const length = new Float64Array(m);
  const byLength = [];
  for (let u = 0, e = 0; u < n; u++) {
    for (let v = u + 1; v < n; v++, e++) byLength.push([dist[u * n + v], u, v]);
  }
  byLength.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const rank = new Int32Array(n * n).fill(-1);
  byLength.forEach(([d, u, v], r) => {
    edgeU[r] = u;
    edgeV[r] = v;
    length[r] = d;
    rank[u * n + v] = rank[v * n + u] = r;
  });

  const parent = Int32Array.from({ length: n }, (_, i) => i);
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };

  // apex[r] >= 0: the edge r was cancelled at once by the triangle with this third vertex.
  // reduced[r]: the reduced column whose largest entry is r, for a loop that persisted.
  const apex = new Int32Array(m).fill(-1);
  const reduced = new Array(m);
  const column = new Column();
  let alive = 0;

  for (let r = 0; r < m; r++) {
    const u = edgeU[r];
    const v = edgeV[r];
    const rootU = find(u);
    const rootV = find(v);
    if (rootU !== rootV) {
      parent[rootU] = rootV;
      h0.push({ birth: 0, death: length[r], edge: [u, v] });
      continue;
    }

    let cancelled = false;
    for (let w = 0; w < n; w++) {
      if (w === u || w === v || rank[u * n + w] > r || rank[v * n + w] > r) continue;
      if (!cancelled) {
        apex[r] = w;
        cancelled = true;
        if (alive === 0) break;
        continue;
      }

      // Boundary of the triangle uvw, plus the boundary of the triangle that cancelled uv.
      const a = apex[r];
      column.clear();
      column.push(rank[u * n + w]);
      column.push(rank[v * n + w]);
      column.push(rank[u * n + a]);
      column.push(rank[v * n + a]);
      for (;;) {
        const pivot = column.popPivot();
        if (pivot < 0) break;
        if (apex[pivot] >= 0) {
          const b = apex[pivot];
          column.push(rank[edgeU[pivot] * n + b]);
          column.push(rank[edgeV[pivot] * n + b]);
        } else if (reduced[pivot]) {
          const other = reduced[pivot];
          for (let i = 1; i < other.length; i++) column.push(other[i]);
        } else {
          // The loop created by the edge `pivot` is filled in by the triangle uvw.
          const cycle = [pivot];
          for (let rest = column.popPivot(); rest >= 0; rest = column.popPivot()) cycle.push(rest);
          reduced[pivot] = cycle;
          alive--;
          if (length[r] > length[pivot]) {
            h1.push({
              birth: length[pivot],
              death: length[r],
              birthEdge: [edgeU[pivot], edgeV[pivot]],
              deathEdge: [u, v],
              deathTriangle: [u, v, w],
              cycle: cycle.map((e) => [edgeU[e], edgeV[e]]),
            });
          }
          break;
        }
      }
      if (alive === 0) break;
    }
    if (!cancelled) alive++;
  }

  h1.sort((a, b) => a.birth - b.birth || a.death - b.death);
  return { h0, h1 };
}

/** Number of classes alive at the scale `epsilon` (birth <= epsilon < death). */
export function bettiNumber(classes, epsilon) {
  let count = 0;
  for (const c of classes) if (c.birth <= epsilon && epsilon < c.death) count++;
  return count;
}
