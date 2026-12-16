// Bottleneck and Wasserstein distances between two persistence diagrams.
// A diagram is a list of [birth, death] pairs with finite death. The cost of moving
// a point is measured in the maximum norm, and a point may be sent to the diagonal.

/** Square cost matrix: points of A and diagonal slots against points of B and diagonal slots. */
function costMatrix(a, b) {
  const m = a.length;
  const k = b.length;
  const size = m + k;
  const cost = new Float64Array(size * size);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < k; j++) {
      cost[i * size + j] = Math.max(Math.abs(a[i][0] - b[j][0]), Math.abs(a[i][1] - b[j][1]));
    }
    for (let j = k; j < size; j++) cost[i * size + j] = (a[i][1] - a[i][0]) / 2;
  }
  for (let i = m; i < size; i++) {
    for (let j = 0; j < k; j++) cost[i * size + j] = (b[j][1] - b[j][0]) / 2;
  }
  return { cost, size };
}

/** Hungarian algorithm: the assignment of rows to columns with the least total cost. */
function assignment(cost, size) {
  const u = new Float64Array(size + 1);
  const v = new Float64Array(size + 1);
  const rowOf = new Int32Array(size + 1);
  const way = new Int32Array(size + 1);
  for (let i = 1; i <= size; i++) {
    rowOf[0] = i;
    let j0 = 0;
    const slack = new Float64Array(size + 1).fill(Infinity);
    const used = new Uint8Array(size + 1);
    do {
      used[j0] = 1;
      const i0 = rowOf[j0];
      let delta = Infinity;
      let j1 = 0;
      for (let j = 1; j <= size; j++) {
        if (used[j]) continue;
        const current = cost[(i0 - 1) * size + (j - 1)] - u[i0] - v[j];
        if (current < slack[j]) {
          slack[j] = current;
          way[j] = j0;
        }
        if (slack[j] < delta) {
          delta = slack[j];
          j1 = j;
        }
      }
      for (let j = 0; j <= size; j++) {
        if (used[j]) {
          u[rowOf[j]] += delta;
          v[j] -= delta;
        } else {
          slack[j] -= delta;
        }
      }
      j0 = j1;
    } while (rowOf[j0] !== 0);
    do {
      const j1 = way[j0];
      rowOf[j0] = rowOf[j1];
      j0 = j1;
    } while (j0 !== 0);
  }
  const columnOf = new Int32Array(size);
  for (let j = 1; j <= size; j++) columnOf[rowOf[j] - 1] = j - 1;
  return columnOf;
}

/** Is there a perfect matching that uses only pairs of cost at most `threshold`? */
function hasPerfectMatching(cost, size, threshold) {
  const rowOf = new Int32Array(size).fill(-1);
  const visited = new Int32Array(size).fill(-1);
  const augment = (i, stamp) => {
    for (let j = 0; j < size; j++) {
      if (visited[j] === stamp || cost[i * size + j] > threshold) continue;
      visited[j] = stamp;
      if (rowOf[j] < 0 || augment(rowOf[j], stamp)) {
        rowOf[j] = i;
        return true;
      }
    }
    return false;
  };
  for (let i = 0; i < size; i++) if (!augment(i, i)) return false;
  return true;
}

/** Turn an assignment into pairs [i, j]; -1 stands for the diagonal. */
function toPairs(columnOf, cost, size, m, k) {
  const pairs = [];
  for (let i = 0; i < size; i++) {
    const j = columnOf[i];
    if (i >= m && j >= k) continue;
    pairs.push({ a: i < m ? i : -1, b: j < k ? j : -1, cost: cost[i * size + j] });
  }
  return pairs;
}

/**
 * q-Wasserstein distance with its optimal matching.
 * Returns { distance, pairs }, where each pair is { a, b, cost } and an index -1 means the diagonal.
 */
export function wasserstein(a, b, q = 1) {
  const { cost, size } = costMatrix(a, b);
  if (size === 0) return { distance: 0, pairs: [] };
  const powered = q === 1 ? cost : cost.map((c) => c ** q);
  const pairs = toPairs(assignment(powered, size), cost, size, a.length, b.length);
  const total = pairs.reduce((sum, pair) => sum + pair.cost ** q, 0);
  return { distance: total ** (1 / q), pairs };
}

/**
 * Bottleneck distance with a matching that attains it.
 * Among all such matchings, the one with the least total cost is returned.
 * Pass `withMatching = false` when only the number is needed.
 */
export function bottleneck(a, b, withMatching = true) {
  const { cost, size } = costMatrix(a, b);
  if (size === 0) return { distance: 0, pairs: [] };
  const candidates = Array.from(new Set(cost)).sort((x, y) => x - y);
  let low = 0;
  let high = candidates.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (hasPerfectMatching(cost, size, candidates[middle])) high = middle;
    else low = middle + 1;
  }
  const distance = candidates[low];
  if (!withMatching) return { distance, pairs: [] };
  const forbidden = 1 + size * candidates[candidates.length - 1];
  const capped = cost.map((c) => (c > distance ? forbidden : c));
  const pairs = toPairs(assignment(capped, size), cost, size, a.length, b.length);
  return { distance, pairs };
}
