import type { FalloffCurve, PinEdge, Vec2 } from '../types/scene';

export interface MeshRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface MeshOptions {
  gridX: number;
  gridY: number;
  trim: boolean;
  alphaThreshold: number;
}

/**
 * Alpha-trimmed adaptive grid mesh.
 *  - The grid is fitted to the alpha bounding box (adaptive resolution).
 *  - Quads whose whole cell area is transparent (< alphaThreshold) are dropped.
 *  - Per-vertex flex weight (root pinning) is a static attribute; the vertex
 *    shader applies the wind displacement scaled by it.
 * Vertex layout (interleaved, 6 floats): x y u v flexWeight flexDist
 */
export class ArtMesh {
  vao: WebGLVertexArray;
  lineVao: WebGLVertexArray;
  private vbo: WebGLBuffer;
  private ibo: WebGLBuffer;
  private lbo: WebGLBuffer;
  data: Float32Array;
  indexCount = 0;
  lineCount = 0;
  usedVertices = 0;
  /** alpha-bbox in scene px */
  bbox: MeshRect = { x: 0, y: 0, width: 1, height: 1 };
  private used: Uint8Array;
  private nVerts: number;

  constructor(
    private gl: WebGL2RenderingContext,
    alpha: Uint8ClampedArray | null,
    imgW: number,
    imgH: number,
    rect: MeshRect,
    opts: MeshOptions,
  ) {
    const nx = Math.max(1, Math.round(opts.gridX));
    const ny = Math.max(1, Math.round(opts.gridY));
    const sx = rect.width / imgW;
    const sy = rect.height / imgH;

    // 1. alpha bounding box in image px
    let bx0 = 0, by0 = 0, bx1 = imgW, by1 = imgH;
    if (alpha && opts.trim) {
      let minX = imgW, minY = imgH, maxX = -1, maxY = -1;
      for (let y = 0; y < imgH; y++) {
        const row = y * imgW;
        for (let x = 0; x < imgW; x++) {
          if (alpha[row + x] >= opts.alphaThreshold) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      if (maxX >= 0) {
        bx0 = Math.max(0, minX - 1);
        by0 = Math.max(0, minY - 1);
        bx1 = Math.min(imgW, maxX + 2);
        by1 = Math.min(imgH, maxY + 2);
      }
    }
    const bw = bx1 - bx0;
    const bh = by1 - by0;
    const cw = bw / nx;
    const ch = bh / ny;

    // 2. cell occupancy
    const keep = new Uint8Array(nx * ny);
    if (alpha && opts.trim) {
      for (let y = by0; y < by1; y++) {
        const row = y * imgW;
        for (let x = bx0; x < bx1; x++) {
          if (alpha[row + x] < opts.alphaThreshold) continue;
          const cx0 = Math.max(0, Math.min(nx - 1, Math.floor((x - 1 - bx0) / cw)));
          const cx1 = Math.max(0, Math.min(nx - 1, Math.floor((x + 1 - bx0) / cw)));
          const cy0 = Math.max(0, Math.min(ny - 1, Math.floor((y - 1 - by0) / ch)));
          const cy1 = Math.max(0, Math.min(ny - 1, Math.floor((y + 1 - by0) / ch)));
          for (let cy = cy0; cy <= cy1; cy++) for (let cx = cx0; cx <= cx1; cx++) keep[cy * nx + cx] = 1;
        }
      }
    } else keep.fill(1);

    // 3. vertices
    const vx = nx + 1;
    this.nVerts = vx * (ny + 1);
    this.data = new Float32Array(this.nVerts * 6);
    for (let j = 0; j <= ny; j++)
      for (let i = 0; i <= nx; i++) {
        const ix = bx0 + i * cw;
        const iy = by0 + j * ch;
        const o = (j * vx + i) * 6;
        this.data[o] = rect.x + ix * sx;
        this.data[o + 1] = rect.y + iy * sy;
        this.data[o + 2] = ix / imgW;
        this.data[o + 3] = iy / imgH;
      }
    this.bbox = { x: rect.x + bx0 * sx, y: rect.y + by0 * sy, width: bw * sx, height: bh * sy };

    // 4. indices (+ wireframe lines)
    const tris: number[] = [];
    const lines: number[] = [];
    this.used = new Uint8Array(this.nVerts);
    const k = (i: number, j: number) => keep[j * nx + i] === 1;
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        if (!k(i, j)) continue;
        const a = j * vx + i, b = a + 1, c = a + vx, d = c + 1;
        tris.push(a, b, d, a, d, c);
        this.used[a] = this.used[b] = this.used[c] = this.used[d] = 1;
        lines.push(a, b, a, c, a, d);
        if (i === nx - 1 || !k(i + 1, j)) lines.push(b, d);
        if (j === ny - 1 || !k(i, j + 1)) lines.push(c, d);
      }
    this.indexCount = tris.length;
    this.lineCount = lines.length;
    for (let i = 0; i < this.used.length; i++) this.usedVertices += this.used[i];

    // 5. GPU buffers
    this.vbo = gl.createBuffer()!;
    this.ibo = gl.createBuffer()!;
    this.lbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.data, gl.DYNAMIC_DRAW);
    this.vao = this.makeVao(this.ibo, new Uint16Array(tris));
    this.lineVao = this.makeVao(this.lbo, new Uint16Array(lines));
  }

  private makeVao(ibo: WebGLBuffer, idx: Uint16Array): WebGLVertexArray {
    const gl = this.gl;
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 24, 8);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 24, 16);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return vao;
  }

  /** Pin line for an edge of the alpha bbox (scene px). */
  edgePin(edge: PinEdge): [Vec2, Vec2] {
    const { x, y, width: w, height: h } = this.bbox;
    switch (edge) {
      case 'top': return [[x, y], [x + w, y]];
      case 'bottom': return [[x, y + h], [x + w, y + h]];
      case 'left': return [[x, y], [x, y + h]];
      default: return [[x + w, y], [x + w, y + h]];
    }
  }

  /**
   * Root-pinned flex weights. Distance to the pin SEGMENT is normalised by the
   * farthest used vertex ("reach"), then shaped by the falloff curve, so roots
   * stay at weight 0 and tips reach 1 (no uniform jelly wobble).
   */
  setFlex(a: Vec2 | null, b: Vec2 | null, curve: FalloffCurve) {
    const d = this.data;
    const n = this.nVerts;
    if (!a || !b) {
      for (let i = 0; i < n; i++) { d[i * 6 + 4] = 0; d[i * 6 + 5] = 0; }
    } else {
      const abx = b[0] - a[0], aby = b[1] - a[1];
      const l2 = abx * abx + aby * aby;
      const dist = new Float32Array(n);
      let reach = 1;
      for (let i = 0; i < n; i++) {
        const px = d[i * 6], py = d[i * 6 + 1];
        const t = l2 > 1e-6 ? Math.max(0, Math.min(1, ((px - a[0]) * abx + (py - a[1]) * aby) / l2)) : 0;
        const dist_ = Math.hypot(px - (a[0] + abx * t), py - (a[1] + aby * t));
        dist[i] = dist_;
        if (this.used[i] && dist_ > reach) reach = dist_;
      }
      const e = curve === 'cubic' ? 3 : curve === 'quadratic' ? 2 : 1;
      for (let i = 0; i < n; i++) {
        const q = Math.min(1, dist[i] / reach);
        d[i * 6 + 4] = Math.pow(q, e);
        d[i * 6 + 5] = q;
      }
    }
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, d);
  }

  dispose() {
    const gl = this.gl;
    gl.deleteVertexArray(this.vao);
    gl.deleteVertexArray(this.lineVao);
    gl.deleteBuffer(this.vbo);
    gl.deleteBuffer(this.ibo);
    gl.deleteBuffer(this.lbo);
  }
}

type WebGLVertexArray = WebGLVertexArrayObject;
