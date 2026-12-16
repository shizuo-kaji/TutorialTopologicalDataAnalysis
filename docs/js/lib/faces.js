// Filling the triangles of a Vietoris–Rips complex. A hundred points can span more
// than a hundred thousand triangles, which is too many for the 2D canvas, so they are
// drawn with WebGL into a hidden canvas that is then copied into the figure.

import { rgba } from "./common.js";

const VERTEX_SHADER = `
attribute vec2 position;
void main() {
  gl_Position = vec4(2.0 * position.x - 1.0, 1.0 - 2.0 * position.y, 0.0, 1.0);
}`;

const FRAGMENT_SHADER = `
precision mediump float;
uniform vec4 colour;
void main() {
  gl_FragColor = colour;
}`;

/**
 * All triangles of the complex in the order in which they enter the filtration.
 * `edges` lists [length, u, v] by increasing length. Returns the vertex indices,
 * three per triangle, and `ends[k]`, the number of triangles spanned by the first k edges.
 */
export function trianglesByDiameter(n, edges) {
  const missing = 2 ** 30;
  const rank = new Int32Array(n * n).fill(missing);
  edges.forEach(([, u, v], r) => {
    rank[u * n + v] = rank[v * n + u] = r;
  });
  const indices = new Uint16Array(Math.max(0, (n * (n - 1) * (n - 2)) / 2));
  const ends = new Int32Array(edges.length + 1);
  let count = 0;
  edges.forEach(([, u, v], r) => {
    for (let w = 0; w < n; w++) {
      if (w === u || w === v || rank[u * n + w] > r || rank[v * n + w] > r) continue;
      indices[count++] = u;
      indices[count++] = v;
      indices[count++] = w;
    }
    ends[r + 1] = count / 3;
  });
  return { indices: indices.subarray(0, count), ends };
}

export class TriangleLayer {
  constructor() {
    this.canvas = document.createElement("canvas");
    const gl = this.canvas.getContext("webgl", { antialias: true, premultipliedAlpha: true });
    this.gl = gl;
    if (!gl) return;
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX_SHADER], [gl.FRAGMENT_SHADER, FRAGMENT_SHADER]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    gl.useProgram(program);
    this.colour = gl.getUniformLocation(program, "colour");
    this.vertices = gl.createBuffer();
    this.elements = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vertices);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.elements);
    const position = gl.getAttribLocation(program, "position");
    gl.enableVertexAttribArray(position);
    gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
    gl.disable(gl.BLEND);
  }

  get available() {
    return Boolean(this.gl);
  }

  /** Points in the unit square and the triangles from `trianglesByDiameter`. */
  setData(points, indices) {
    const gl = this.gl;
    if (!gl) return;
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(points.flat()), gl.DYNAMIC_DRAW);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.DYNAMIC_DRAW);
  }

  /**
   * Draw the first `count` triangles in one flat colour and copy the result into `ctx`.
   * Blending is off, so a pixel covered by many triangles gets the same colour as one covered once.
   */
  drawInto(ctx, count, width, height, cssColour) {
    const gl = this.gl;
    if (!gl || count === 0) return;
    const ratio = window.devicePixelRatio || 1;
    const w = Math.round(width * ratio);
    const h = Math.round(height * ratio);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    const [r, g, b, a] = rgba(cssColour);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform4f(this.colour, r * a, g * a, b * a, a);
    gl.drawElements(gl.TRIANGLES, 3 * count, gl.UNSIGNED_SHORT, 0);
    ctx.drawImage(this.canvas, 0, 0, width, height);
  }
}
