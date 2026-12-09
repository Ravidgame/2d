// Pure-JS (zero native deps) procedural anime-sunset layer generator.
// Used by scripts/generate-demo-scene.mjs (Node, writes PNGs) and by the
// browser as an automatic fallback when /scenes/demo-rooftop/ is not served.

export const W = 1280;
export const H = 720;

/* ---------------------------- primitives ---------------------------- */
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const ss = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const hexRGB = (h) => {
  const n = parseInt(h.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
};
function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Layer {
  constructor(w = W, h = H) {
    this.w = w;
    this.h = h;
    this.d = new Float32Array(w * h * 4); // premultiplied
  }
  toRGBA() {
    const out = new Uint8Array(this.w * this.h * 4);
    const d = this.d;
    for (let i = 0; i < d.length; i += 4) {
      const a = d[i + 3];
      if (a <= 0.0005) continue;
      out[i] = clamp(Math.round((d[i] / a) * 255), 0, 255);
      out[i + 1] = clamp(Math.round((d[i + 1] / a) * 255), 0, 255);
      out[i + 2] = clamp(Math.round((d[i + 2] / a) * 255), 0, 255);
      out[i + 3] = clamp(Math.round(a * 255), 0, 255);
    }
    return out;
  }
}

function put(L, x, y, o, cov, mode) {
  const a = o[3] * cov;
  if (a <= 0.001) return;
  const d = L.d;
  const i = (y * L.w + x) * 4;
  if (mode === 'atop') {
    const da = d[i + 3];
    if (da <= 0) return;
    d[i] = o[0] * a * da + d[i] * (1 - a);
    d[i + 1] = o[1] * a * da + d[i + 1] * (1 - a);
    d[i + 2] = o[2] * a * da + d[i + 2] * (1 - a);
  } else if (mode === 'out') {
    const k = 1 - a;
    d[i] *= k;
    d[i + 1] *= k;
    d[i + 2] *= k;
    d[i + 3] *= k;
  } else {
    d[i] = o[0] * a + d[i] * (1 - a);
    d[i + 1] = o[1] * a + d[i + 1] * (1 - a);
    d[i + 2] = o[2] * a + d[i + 2] * (1 - a);
    d[i + 3] = a + d[i + 3] * (1 - a);
  }
}

function coverage(polys, w, h) {
  let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
  const edges = [];
  for (const p of polys) {
    const n = p.length;
    for (let i = 0; i < n; i++) {
      const a = p[i], b = p[(i + 1) % n];
      if (a[0] < minX) minX = a[0];
      if (a[0] > maxX) maxX = a[0];
      if (a[1] < minY) minY = a[1];
      if (a[1] > maxY) maxY = a[1];
      if (a[1] !== b[1]) edges.push(a[0], a[1], b[0], b[1]);
    }
  }
  const x0 = Math.max(0, Math.floor(minX)), y0 = Math.max(0, Math.floor(minY));
  const x1 = Math.min(w, Math.ceil(maxX)), y1 = Math.min(h, Math.ceil(maxY));
  if (x1 <= x0 || y1 <= y0) return null;
  const bw = x1 - x0;
  const cov = new Float32Array(bw * (y1 - y0));
  const SS = 4;
  const xs = [];
  for (let y = y0; y < y1; y++) {
    const row = (y - y0) * bw;
    for (let s = 0; s < SS; s++) {
      const sy = y + (s + 0.5) / SS;
      xs.length = 0;
      for (let e = 0; e < edges.length; e += 4) {
        const ay = edges[e + 1], by = edges[e + 3];
        if ((ay <= sy && by > sy) || (by <= sy && ay > sy)) {
          const ax = edges[e], bx = edges[e + 2];
          xs.push([ax + ((sy - ay) * (bx - ax)) / (by - ay), by > ay ? 1 : -1]);
        }
      }
      if (xs.length < 2) continue;
      xs.sort((p, q) => p[0] - q[0]);
      let wind = 0;
      for (let i = 0; i < xs.length - 1; i++) {
        wind += xs[i][1];
        if (wind === 0) continue;
        const xa = Math.max(xs[i][0], x0), xb = Math.min(xs[i + 1][0], x1);
        if (xb <= xa) continue;
        const ia = Math.floor(xa), ib = Math.floor(xb);
        if (ia === ib) cov[row + ia - x0] += (xb - xa) / SS;
        else {
          cov[row + ia - x0] += (ia + 1 - xa) / SS;
          for (let px = ia + 1; px < ib; px++) cov[row + px - x0] += 1 / SS;
          if (ib < x1) cov[row + ib - x0] += (xb - ib) / SS;
        }
      }
    }
  }
  return { x0, y0, x1, y1, bw, cov };
}

const OUT = [0, 0, 0, 1];
function fill(L, polys, paint, opt = {}) {
  const list = typeof polys[0][0] === 'number' ? [polys] : polys;
  const c = coverage(list, L.w, L.h);
  if (!c) return;
  const mode = opt.mode || 'over';
  const am = opt.alpha ?? 1;
  for (let y = c.y0; y < c.y1; y++) {
    const row = (y - c.y0) * c.bw;
    for (let x = c.x0; x < c.x1; x++) {
      const cv = c.cov[row + x - c.x0];
      if (cv <= 0.002) continue;
      paint(x + 0.5, y + 0.5, OUT);
      put(L, x, y, OUT, Math.min(1, cv) * am, mode);
    }
  }
}
function rectPx(L, x, y, w, h, rgb, a) {
  const o = [rgb[0], rgb[1], rgb[2], a];
  for (let j = Math.max(0, y); j < Math.min(L.h, y + h); j++)
    for (let i = Math.max(0, x); i < Math.min(L.w, x + w); i++) put(L, i, j, o, 1, 'over');
}

const solid = (hex, a = 1) => {
  const c = hexRGB(hex);
  return (x, y, o) => {
    o[0] = c[0]; o[1] = c[1]; o[2] = c[2]; o[3] = a;
  };
};
function ramp(stops) {
  const S = stops.map((s) => [s[0], ...hexRGB(s[1]), s[2] ?? 1]);
  return (t, o) => {
    let i = 0;
    if (t <= S[0][0]) i = -1;
    else if (t >= S[S.length - 1][0]) i = S.length;
    else while (t > S[i + 1][0]) i++;
    if (i < 0) { const s = S[0]; o[0] = s[1]; o[1] = s[2]; o[2] = s[3]; o[3] = s[4]; return; }
    if (i >= S.length - 1) { const s = S[S.length - 1]; o[0] = s[1]; o[1] = s[2]; o[2] = s[3]; o[3] = s[4]; return; }
    const a = S[i], b = S[i + 1];
    const k = (t - a[0]) / (b[0] - a[0]);
    o[0] = a[1] + (b[1] - a[1]) * k;
    o[1] = a[2] + (b[2] - a[2]) * k;
    o[2] = a[3] + (b[3] - a[3]) * k;
    o[3] = a[4] + (b[4] - a[4]) * k;
  };
}
const linear = (x0, y0, x1, y1, stops) => {
  const R = ramp(stops);
  const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy || 1;
  return (x, y, o) => R(((x - x0) * dx + (y - y0) * dy) / l2, o);
};
const radial = (cx, cy, r, stops, sx = 1, sy = 1) => {
  const R = ramp(stops);
  return (x, y, o) => R(Math.hypot((x - cx) / sx, (y - cy) / sy) / r, o);
};

/* ----------------------------- geometry ----------------------------- */
const rectP = (x, y, w, h) => [[x, y], [x + w, y], [x + w, y + h], [x, y + h]];
const ell = (cx, cy, rx, ry, rot = 0, n = 56) => {
  const pts = [];
  const c = Math.cos(rot), s = Math.sin(rot);
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    const x = Math.cos(a) * rx, y = Math.sin(a) * ry;
    pts.push([cx + x * c - y * s, cy + x * s + y * c]);
  }
  return pts;
};
function spline(pts, closed = false, seg = 10) {
  const n = pts.length;
  const out = [];
  const count = closed ? n : n - 1;
  const P = (i) => (closed ? pts[((i % n) + n) % n] : pts[clamp(i, 0, n - 1)]);
  for (let i = 0; i < count; i++) {
    const p0 = P(i - 1), p1 = P(i), p2 = P(i + 1), p3 = P(i + 2);
    for (let s = 0; s < seg; s++) {
      const t = s / seg, t2 = t * t, t3 = t2 * t;
      out.push([
        0.5 * (2 * p1[0] + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
        0.5 * (2 * p1[1] + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
      ]);
    }
  }
  if (!closed) out.push(pts[n - 1].slice());
  return out;
}
function strand(pts, wfn, opt = {}) {
  const c = spline(pts, false, opt.seg || 10);
  const n = c.length;
  const t0 = opt.t0 ?? 0, t1 = opt.t1 ?? 1;
  const Lp = [], Rp = [];
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    if (t < t0 - 1e-6 || t > t1 + 1e-6) continue;
    const a = c[Math.max(i - 1, 0)], b = c[Math.min(i + 1, n - 1)];
    let tx = b[0] - a[0], ty = b[1] - a[1];
    const l = Math.hypot(tx, ty) || 1;
    tx /= l; ty /= l;
    const w = wfn(t) / 2;
    Lp.push([c[i][0] - ty * w, c[i][1] + tx * w]);
    Rp.push([c[i][0] + ty * w, c[i][1] - tx * w]);
  }
  return [...Lp, ...Rp.reverse()];
}
const lockW = (w0, wmax, p = 0.75) => (t) => (w0 + (wmax - w0) * Math.sin(Math.min(1, t * 3.2) * Math.PI / 2)) * Math.pow(Math.max(0, 1 - t), p);
const shift = (pts, dx, dy) => pts.map((p) => [p[0] + dx, p[1] + dy]);
const mirror = (pts, cx) => pts.map((p) => [2 * cx - p[0], p[1]]);

function drawLock(L, pts, w0, wmax, c1, c2, p = 0.75) {
  const wf = lockW(w0, wmax, p);
  const a = pts[0], b = pts[pts.length - 1];
  fill(L, strand(pts, (t) => wf(t) + 3.2 * (1 - t)), solid('#0a0922'));
  fill(L, strand(pts, wf), linear(a[0], a[1], b[0], b[1], [[0, c1], [1, c2]]));
  // dark strand separations + sheen, clipped inside the lock via atop
  fill(L, strand(shift(pts, -wmax * 0.22, 0), (t) => 1.8 * (1 - t)), solid('#07061c', 0.55), { mode: 'atop' });
  fill(L, strand(shift(pts, wmax * 0.2, 0), (t) => 1.4 * (1 - t)), solid('#07061c', 0.4), { mode: 'atop' });
  fill(L, strand(shift(pts, wmax * 0.1, 0), (t) => wf(t) * 0.3 * Math.sin(Math.PI * clamp((t - 0.08) / 0.55, 0, 1)), { t0: 0.08, t1: 0.63 }), solid('#8d98ff', 0.5), { mode: 'atop' });
}

/* ------------------------------ layers ------------------------------ */
function fillAll(L, paint) { fill(L, rectP(0, 0, L.w, L.h), paint); }

function mkSky() {
  const L = new Layer();
  fillAll(L, linear(0, 0, 0, H, [[0, '#141d49'], [0.3, '#413c7a'], [0.5, '#c4628a'], [0.66, '#f39a62'], [0.82, '#ffc874'], [1, '#ffe3a0']]));
  fillAll(L, radial(930, 452, 430, [[0, '#fff3c8', 0.95], [0.12, '#ffd88a', 0.6], [0.4, '#ff9d5c', 0.22], [1, '#ff9d5c', 0]]));
  fill(L, ell(930, 452, 62, 62, 0, 72), radial(930, 452, 62, [[0, '#fffbe8'], [0.8, '#fff0b8'], [1, '#ffe39a']]));
  const r = rng(5);
  for (let i = 0; i < 110; i++) {
    const x = r() * W, y = r() * 240;
    fill(L, ell(x, y, 0.9 + r() * 0.5, 0.9, 0, 8), solid('#ffffff', 0.5 * (1 - y / 260)));
  }
  return L;
}

function mkClouds() {
  const L = new Layer();
  const r = rng(11);
  for (let i = 0; i < 64; i++) {
    const cx = r() * W, cy = 120 + Math.pow(r(), 1.25) * 300;
    const rx = 90 + r() * 200, ry = 9 + r() * 26;
    const warm = ss(0, 1, 1 - Math.abs(cx - 930) / 700);
    const lit = [1, 0.78 + 0.1 * warm, 0.6 + 0.1 * warm];
    const shade = [0.72, 0.32, 0.55];
    for (const ox of [-W, 0, W]) {
      const X = cx + ox;
      if (X + rx < 0 || X - rx > W) continue;
      fill(L, ell(X, cy, rx, ry, 0, 48), (x, y, o) => {
        const dx = (x - X) / rx, dy = (y - cy) / ry;
        const a = ss(1, 0.12, Math.hypot(dx, dy)) * 0.6;
        const k = clamp((dy + 0.5) / 1.4, 0, 1);
        o[0] = lit[0] + (shade[0] - lit[0]) * k;
        o[1] = lit[1] + (shade[1] - lit[1]) * k;
        o[2] = lit[2] + (shade[2] - lit[2]) * k;
        o[3] = a;
      });
    }
  }
  return L;
}

function mkCity() {
  const L = new Layer();
  const r = rng(21);
  const hazeFar = linear(0, 300, 0, H, [[0, '#a2638a'], [1, '#6a4a84']]);
  let x = -10;
  while (x < W) {
    const bw = 28 + r() * 54, top = 430 - r() * 130;
    fill(L, rectP(x, top, bw + 1, H - top), hazeFar, { alpha: 0.92 });
    if (r() < 0.3) fill(L, rectP(x + bw * 0.45, top - 22, 3, 22), solid('#7a527f'), { alpha: 0.9 });
    x += bw;
  }
  // Tokyo-tower style lattice
  const tx = 230;
  fill(L, [[tx - 46, 560], [tx - 11, 400], [tx - 4, 330], [tx, 255], [tx + 4, 330], [tx + 11, 400], [tx + 46, 560]], solid('#d8624f'), { alpha: 0.85 });
  fill(L, rectP(tx - 15, 398, 30, 7), solid('#f2ddd0'), { alpha: 0.85 });
  fill(L, rectP(tx - 8, 332, 16, 5), solid('#f2ddd0'), { alpha: 0.85 });
  for (let k = 0; k < 6; k++) fill(L, rectP(tx - 30 + k * 3, 440 + k * 18, 60 - k * 6, 2), solid('#f7e8dc'), { alpha: 0.5 });
  // near row with lit windows
  const near = linear(0, 480, 0, H, [[0, '#33284f'], [1, '#17142e']]);
  x = -20;
  while (x < W) {
    const bw = 38 + r() * 60, top = 520 - r() * 120;
    fill(L, rectP(x, top, bw + 1, H - top), near);
    if (r() < 0.4) fill(L, rectP(x + 6, top - 10, bw - 12, 10), near);
    for (let wy = top + 10; wy < H - 20; wy += 14)
      for (let wx = x + 6; wx < x + bw - 8; wx += 10) {
        const q = r();
        if (q < 0.3) rectPx(L, Math.round(wx), wy, 4, 6, q < 0.12 ? hexRGB('#ffb15a') : hexRGB('#ffd98a'), 0.95);
      }
    x += bw;
  }
  return L;
}

const HAIR_A = '#25215a';
const HAIR_B = '#14123a';

function mkHairBack() {
  const L = new Layer();
  fill(L, ell(600, 290, 150, 132, 0, 72), linear(0, 160, 0, 420, [[0, '#2b2766'], [1, HAIR_B]]));
  const left = [
    [[525, 240], [468, 330], [425, 430], [392, 530], [366, 625], [356, 690]],
    [[505, 290], [478, 390], [472, 490], [446, 585], [440, 676]],
    [[548, 320], [520, 420], [530, 510], [506, 600]],
  ];
  const right = [
    [[675, 240], [738, 330], [790, 430], [828, 530], [860, 620], [872, 688]],
    [[695, 290], [730, 390], [748, 490], [776, 585], [782, 676]],
    [[652, 320], [684, 420], [680, 510], [708, 600]],
  ];
  const widths = [[18, 78], [14, 60], [10, 42]];
  [...left, ...right].forEach((pts, i) => drawLock(L, pts, widths[i % 3][0], widths[i % 3][1], HAIR_A, HAIR_B, 0.6));
  return L;
}

function mkTorso() {
  const L = new Layer();
  // neck
  fill(L, [[570, 392], [630, 392], [638, 480], [562, 480]], solid('#eebda7'));
  fill(L, [[570, 392], [630, 392], [638, 480], [562, 480]], linear(0, 392, 0, 440, [[0, '#c98474', 0.8], [1, '#c98474', 0]]), { mode: 'atop' });
  // coat body
  const outline = spline([[300, 720], [326, 640], [368, 572], [436, 526], [516, 496], [566, 478], [634, 478], [684, 496], [764, 526], [832, 572], [874, 640], [900, 720]], false, 12);
  fill(L, outline, linear(0, 480, 0, H, [[0, '#2b3358'], [1, '#161a32']]));
  fill(L, outline, linear(560, 0, 340, 0, [[0, '#0b0e20', 0], [1, '#0b0e20', 0.45]]), { mode: 'atop' });
  fill(L, outline, linear(640, 0, 900, 0, [[0, '#ff9a5c', 0], [1, '#ff9a5c', 0.22]]), { mode: 'atop' });
  // shirt V
  fill(L, [[566, 478], [634, 478], [600, 596]], solid('#eceff9'));
  fill(L, [[566, 478], [634, 478], [600, 596]], linear(0, 478, 0, 560, [[0, '#9aa2c8', 0.6], [1, '#9aa2c8', 0]]), { mode: 'atop' });
  // collar flaps
  fill(L, [[566, 470], [514, 498], [556, 568], [592, 548]], solid('#363f69'));
  fill(L, [[634, 470], [686, 498], [644, 568], [608, 548]], solid('#363f69'));
  fill(L, strand([[566, 472], [520, 498], [558, 566]], () => 2.4), solid('#8fd8ff', 0.8));
  fill(L, strand([[634, 472], [680, 498], [642, 566]], () => 2.4), solid('#8fd8ff', 0.8));
  // tech seams
  const cy = solid('#38bdf8', 0.85);
  fill(L, strand([[404, 566], [432, 630], [446, 720]], () => 3), cy);
  fill(L, strand([[796, 566], [768, 630], [754, 720]], () => 3), cy);
  fill(L, strand([[600, 596], [600, 720]], () => 3), solid('#0e1226'));
  for (let y = 612; y < 720; y += 22) fill(L, ell(600, y, 3, 3, 0, 10), solid('#38bdf8', 0.9));
  fill(L, rectP(470, 640, 70, 34), solid('#202748'));
  fill(L, rectP(470, 640, 70, 3), solid('#38bdf8', 0.6));
  fill(L, rectP(660, 640, 70, 34), solid('#202748'));
  fill(L, rectP(660, 640, 70, 3), solid('#38bdf8', 0.6));
  return L;
}

function mkScarf() {
  const L = new Layer();
  const tail1 = [[640, 492], [720, 510], [800, 492], [880, 522], [960, 550], [1040, 534]];
  const tail2 = [[618, 508], [650, 560], [716, 600], [766, 652], [790, 702]];
  const wf1 = (t) => 46 * (0.45 + 0.55 * Math.sin(Math.min(1, t * 2.2) * Math.PI / 2)) * (1 - 0.85 * ss(0.78, 1, t));
  const wf2 = (t) => 38 * (0.5 + 0.5 * Math.sin(Math.min(1, t * 2.2) * Math.PI / 2)) * (1 - 0.8 * ss(0.8, 1, t));
  const crimson = (x0, x1) => linear(x0, 0, x1, 0, [[0, '#dc2d4f'], [1, '#8a1030']]);
  fill(L, strand(tail1, (t) => wf1(t) + 3), solid('#5b0a22'));
  fill(L, strand(tail1, wf1), crimson(640, 1040));
  fill(L, strand(shift(tail1, 0, -9), (t) => wf1(t) * 0.22 * Math.sin(Math.PI * clamp(t * 1.1, 0, 1)), { t0: 0.1, t1: 0.9 }), solid('#ff7a90', 0.5), { mode: 'atop' });
  fill(L, strand(shift(tail1, 0, 10), (t) => 2 * (1 - t)), solid('#5b0a22', 0.5), { mode: 'atop' });
  fill(L, strand(tail2, (t) => wf2(t) + 3), solid('#5b0a22'));
  fill(L, strand(tail2, wf2), linear(0, 508, 0, 702, [[0, '#d02a4a'], [1, '#7c0e2a']]));
  fill(L, strand(shift(tail2, -7, 0), (t) => wf2(t) * 0.2 * Math.sin(Math.PI * clamp(t * 1.1, 0, 1)), { t0: 0.1, t1: 0.9 }), solid('#ff7a90', 0.45), { mode: 'atop' });
  // neck band
  const band = spline([[548, 454], [600, 446], [652, 454], [670, 478], [652, 506], [600, 522], [548, 506], [530, 478]], true, 10);
  fill(L, shift(band, 0, 3), solid('#5b0a22'));
  fill(L, band, linear(0, 446, 0, 522, [[0, '#e8385a'], [1, '#a01436']]));
  fill(L, strand([[540, 470], [600, 488], [662, 468]], () => 3), solid('#7c0e2a', 0.7), { mode: 'atop' });
  fill(L, strand([[546, 458], [600, 450], [654, 458]], () => 4), solid('#ff8aa0', 0.5), { mode: 'atop' });
  fill(L, ell(650, 492, 22, 18, 0.3, 30), linear(0, 474, 0, 510, [[0, '#d02a4a'], [1, '#860f2d']]));
  fill(L, ell(650, 492, 22, 18, 0.3, 30), solid('#5b0a22', 0.0));
  return L;
}

const SKIN = '#f9d9c8';
function eyeShape(cx, cy, m) {
  return spline([[-m * 26, 3], [-m * 13, -11], [m * 4, -17], [m * 19, -12], [m * 29, -3], [m * 20, 9], [m * 3, 15], [-m * 14, 12]].map((p) => [cx + p[0], cy + p[1]]), true, 12);
}
const EYES = [{ cx: 556, cy: 322, m: -1 }, { cx: 644, cy: 322, m: 1 }];

function mkFace() {
  const L = new Layer();
  fill(L, ell(513, 318, 12, 20, 0, 24), solid('#ecbba5'));
  fill(L, ell(687, 318, 12, 20, 0, 24), solid('#ecbba5'));
  const face = spline([[600, 198], [648, 204], [676, 240], [686, 290], [680, 335], [662, 375], [634, 406], [600, 419], [566, 406], [538, 375], [520, 335], [514, 290], [524, 240], [552, 204]], true, 10);
  fill(L, face, solid(SKIN));
  fill(L, face, linear(0, 350, 0, 420, [[0, '#e8a592', 0], [1, '#e8a592', 0.55]]), { mode: 'atop' });
  fill(L, face, linear(0, 198, 0, 270, [[0, '#d99886', 0.65], [1, '#d99886', 0]]), { mode: 'atop' });
  for (const sx of [-1, 1]) {
    fill(L, ell(600 + sx * 56, 352, 26, 12, 0, 32), radial(600 + sx * 56, 352, 1, [[0, '#ff8f9a', 0.5], [1, '#ff8f9a', 0]], 26, 12), { mode: 'atop' });
    // brows
    const bx = 600 + sx * 44;
    fill(L, strand([[bx - sx * 22, 286], [bx, 279], [bx + sx * 24, 284]], (t) => 3.8 * Math.sin(Math.PI * clamp(t, 0.05, 0.95)) + 0.6), solid('#2a2150', 0.9));
    // eyelid crease
    const E = EYES[sx < 0 ? 0 : 1];
    fill(L, strand([[E.cx - E.m * 28, E.cy - 12], [E.cx, E.cy - 25], [E.cx + E.m * 30, E.cy - 14]], (t) => 1.8 * Math.sin(Math.PI * t) + 0.3), solid('#c58a86', 0.55));
  }
  fill(L, strand([[599, 350], [602, 354]], () => 2), solid('#d9937f', 0.75));
  fill(L, strand([[585, 378], [593, 385], [607, 385], [615, 378]], (t) => 2.4 * Math.sin(Math.PI * t) + 0.4), solid('#b24a5c', 0.95));
  fill(L, strand([[598, 386], [604, 389]], () => 2.2), solid('#f08a96', 0.7));
  return L;
}

function mkSclera() {
  const L = new Layer();
  for (const e of EYES) {
    const shape = eyeShape(e.cx, e.cy, e.m);
    fill(L, shape, solid('#f8f9ff'));
    fill(L, shape, linear(0, e.cy - 17, 0, e.cy + 2, [[0, '#a9afd6', 0.9], [1, '#a9afd6', 0]]), { mode: 'atop' });
  }
  return L;
}

function mkIris() {
  const L = new Layer();
  for (const e of EYES) {
    const cx = e.cx + e.m, cy = e.cy - 1, R = 15.5;
    fill(L, ell(cx, cy, R, R, 0, 48), radial(cx, cy, R, [[0, '#24100a'], [0.3, '#24100a'], [0.34, '#d86f0e'], [0.62, '#f6b02e'], [0.86, '#ffd96a'], [0.96, '#9a4a0c'], [1, '#5e280a']]));
    fill(L, ell(cx, cy, R, R, 0, 48), linear(0, cy - R, 0, cy + 2, [[0, '#2a0f06', 0.7], [1, '#2a0f06', 0]]), { mode: 'atop' });
    fill(L, ell(cx, cy + 7, 9, 5, 0, 24), radial(cx, cy + 7, 1, [[0, '#fff0a0', 0.6], [1, '#fff0a0', 0]], 9, 5), { mode: 'atop' });
  }
  return L;
}

function mkHighlight() {
  const L = new Layer();
  for (const e of EYES) {
    const cx = e.cx + e.m, cy = e.cy - 1;
    fill(L, ell(cx - 5.5, cy - 6.5, 4.6, 5.4, -0.3, 24), solid('#ffffff'));
    fill(L, ell(cx + 5.5, cy + 6, 2.3, 2.3, 0, 16), solid('#ffffff', 0.92));
    fill(L, ell(cx + 8.5, cy - 3.5, 1.1, 1.1, 0, 10), solid('#ffffff', 0.8));
  }
  return L;
}

function mkLash() {
  const L = new Layer();
  const wf = (t) => (1.2 + 5.0 * Math.pow(Math.sin(Math.PI * clamp(t * 1.12, 0, 1)), 0.8)) * (1 - 0.85 * ss(0.82, 1, t));
  for (const e of EYES) {
    const { cx, cy, m } = e;
    const P = (a) => a.map((p) => [cx + p[0], cy + p[1]]);
    fill(L, strand(P([[-m * 28, 4], [-m * 14, -12.5], [m * 4, -19.5], [m * 20, -14.5], [m * 31, -4.5], [m * 39, -11]]), wf, { seg: 14 }), solid('#1a1030'));
    fill(L, strand(P([[m * 24, -9], [m * 33, -15], [m * 40, -23]]), (t) => 2.4 * (1 - t) + 0.2), solid('#1a1030'));
    fill(L, strand(P([[-m * 24, 4], [-m * 13, 12], [m * 3, 15.5], [m * 19, 10], [m * 28, 0]]), () => 1.3), solid('#6b4458', 0.65));
  }
  return L;
}

function mkBangs(side) {
  const L = new Layer();
  const left = [
    [[590, 188], [535, 205], [505, 255], [492, 320], [488, 376]],
    [[598, 192], [562, 214], [544, 250], [539, 288]],
    [[603, 195], [588, 230], [578, 262], [574, 298]],
  ];
  const right = [
    [[610, 188], [665, 205], [695, 255], [708, 322], [714, 380]],
    [[602, 192], [640, 214], [659, 250], [665, 290]],
    [[597, 195], [612, 232], [626, 258], [635, 294]],
  ];
  const widths = [[22, 38], [18, 32], [12, 22]];
  const set = side === 'left' ? left : right;
  // crown cap hides the roots
  fill(L, spline(side === 'left'
    ? [[600, 176], [548, 182], [506, 214], [488, 268], [520, 238], [560, 224], [600, 232]]
    : [[600, 176], [652, 182], [694, 214], [712, 268], [680, 238], [640, 224], [600, 232]], true, 8), linear(0, 176, 0, 270, [[0, '#2c2868'], [1, HAIR_A]]));
  for (let i = set.length - 1; i >= 0; i--) drawLock(L, set[i], widths[i][0], widths[i][1], HAIR_A, HAIR_B, 0.7);
  return L;
}

function mkRailing() {
  const L = new Layer();
  const metal = linear(0, 0, 0, 1, [[0, '#2a2a46'], [1, '#14131f']]);
  void metal;
  fill(L, rectP(0, 618, W, 14), linear(0, 618, 0, 632, [[0, '#585a7e'], [0.25, '#2a2a45'], [1, '#12111c']]));
  fill(L, rectP(0, 618, W, 2), solid('#ffb27a', 0.75));
  fill(L, rectP(0, 676, W, 8), linear(0, 676, 0, 684, [[0, '#3a3a58'], [1, '#12111c']]));
  fill(L, rectP(0, 676, W, 1.5), solid('#ffb27a', 0.45));
  for (let x = 40; x < W + 100; x += 200) {
    fill(L, rectP(x - 8, 600, 16, 120), linear(x - 8, 0, x + 8, 0, [[0, '#4a4b6e'], [0.35, '#23223a'], [1, '#0f0e18']]));
    fill(L, ell(x, 600, 10, 6, 0, 20), linear(x - 10, 0, x + 10, 0, [[0, '#7a7ca0'], [1, '#1a1930']]));
    fill(L, rectP(x - 8, 600, 2, 120), solid('#ffb27a', 0.45));
  }
  return L;
}

function mkNormalMap(layers) {
  const n = W * H;
  let h = new Float32Array(n);
  for (const L of layers) for (let i = 0; i < n; i++) h[i] = Math.max(h[i], L.d[i * 4 + 3]);
  const blur = (src, r) => {
    const tmp = new Float32Array(n), out = new Float32Array(n);
    const win = r * 2 + 1;
    for (let y = 0; y < H; y++) {
      let s = 0;
      for (let k = -r; k <= r; k++) s += src[y * W + clamp(k, 0, W - 1)];
      for (let x = 0; x < W; x++) {
        tmp[y * W + x] = s / win;
        s += src[y * W + clamp(x + r + 1, 0, W - 1)] - src[y * W + clamp(x - r, 0, W - 1)];
      }
    }
    for (let x = 0; x < W; x++) {
      let s = 0;
      for (let k = -r; k <= r; k++) s += tmp[clamp(k, 0, H - 1) * W + x];
      for (let y = 0; y < H; y++) {
        out[y * W + x] = s / win;
        s += tmp[clamp(y + r + 1, 0, H - 1) * W + x] - tmp[clamp(y - r, 0, H - 1) * W + x];
      }
    }
    return out;
  };
  for (let i = 0; i < 3; i++) h = blur(h, 5);
  const out = new Uint8Array(n * 4);
  const k = 55;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const gx = (h[y * W + Math.min(W - 1, x + 1)] - h[y * W + Math.max(0, x - 1)]) * 0.5;
      const gy = (h[Math.min(H - 1, y + 1) * W + x] - h[Math.max(0, y - 1) * W + x]) * 0.5;
      let nx = -gx * k, ny = gy * k, nz = 1;
      const l = Math.hypot(nx, ny, nz);
      nx /= l; ny /= l; nz /= l;
      const i = (y * W + x) * 4;
      out[i] = Math.round((nx * 0.5 + 0.5) * 255);
      out[i + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      out[i + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      out[i + 3] = 255;
    }
  return out;
}

/* ------------------------------ scene.json ------------------------------ */
function buildSceneJson() {
  const wind = (o) => ({ type: 'wind_sway', falloff: 'quadratic', directionDeg: 0, stiffness: 46, damping: 3.4, waveLength: 0.9, gustFrequency: 0.125, gustSharpness: 3, ...o });
  const eye = (role, o = {}) => ({ type: 'eye_rig', role, blink: true, blinkAmount: 1, lidCloseY: 0.4625, blinkIntervalMin: 2.6, blinkIntervalMax: 5.2, doubleBlinkChance: 0.22, gazeRadius: [5.5, 3.5], gazeFollow: 1, saccade: 0.5, jiggle: 0, ...o });
  return {
    version: 1,
    name: 'Demo Rooftop — Golden Hour',
    width: W,
    height: H,
    seamlessLoop: true,
    loopDuration: 24,
    background: [0.04, 0.04, 0.07],
    camera: { fit: 'cover', zoom: 1.05, parallaxPx: 26, driftAmount: 0.35, driftPeriodSec: 14 },
    breathing: { periodSec: 4.8 },
    wind: { gustStrength: 1, gustFrequency: 0.125, gustSharpness: 3, gustDelay: 0, particlePush: 150 },
    lighting: { enabled: true, lightAngleDeg: 18, rimColor: [1, 0.6, 0.3], rimIntensity: 1.0, rimPower: 1.6, keyIntensity: 0.3 },
    post: { bloom: { enabled: true, threshold: 0.88, intensity: 0.55, radius: 1.3 }, vignette: 0.35, grain: 0.03 },
    maps: { normal: 'maps/normal_map.png' },
    particles: [
      { id: 'dust_back', type: 'dust', count: 70, zIndex: 2.5, color: [1, 0.82, 0.5], opacity: 0.55, size: [3, 9], speed: 10, directionDeg: 72, life: 12, blend: 'additive', softness: 1, windInfluence: 1, wobble: 12, wobbleFreq: 0.2, twinkle: 0.25, depth: 0.1, stretch: 1 },
      { id: 'dust_front', type: 'dust', count: 34, zIndex: 100, color: [1, 0.86, 0.58], opacity: 0.42, size: [7, 18], speed: 16, directionDeg: 66, life: 12, blend: 'additive', softness: 1.4, windInfluence: 1.6, wobble: 22, wobbleFreq: 0.15, twinkle: 0.2, depth: 0.9, stretch: 1 },
    ],
    layers: [
      { id: 'sky', name: 'Sky Sunset', src: '01_sky_sunset.png', behaviors: [{ type: 'parallax', depth: -0.5, strength: 1 }, { type: 'glow_pulse', intensity: 0.05, frequency: 0.0833, phaseOffset: 0 }] },
      { id: 'clouds', name: 'Clouds Far', src: '02_clouds_far.png', behaviors: [{ type: 'parallax', depth: -0.38, strength: 1 }, { type: 'uv_scroll', speedX: 0.04, speedY: 0, tileMode: 'repeat', feather: 0.12, featherAxis: 'y' }, { type: 'shimmer_wave', amplitude: 0.0018, frequency: 0.0833, density: 5 }] },
      { id: 'city', name: 'City Silhouette', src: '03_city_silhouette.png', behaviors: [{ type: 'parallax', depth: -0.2, strength: 1 }, { type: 'glow_pulse', intensity: 0.1, frequency: 0.0833, phaseOffset: 1.2 }] },
      { id: 'hair_back', name: 'Hair Back', src: '04_hair_back.png', parentId: 'face', lit: true, behaviors: [wind({ strength: 20, frequency: 0.21, phaseOffset: 0.6, gustStrength: 2.6, gustDelay: 0.35, pinStart: [0.4, 0.37], pinEnd: [0.6, 0.37] })] },
      { id: 'torso', name: 'Torso Coat', src: '05_torso_coat.png', lit: true, behaviors: [{ type: 'parallax', depth: 0.08, strength: 1 }, { type: 'breathing', amplitudePx: 3.5, scaleAmount: 0.008, pivot: [0.47, 1.0] }] },
      { id: 'scarf', name: 'Scarf Tail', src: '06_scarf_tail.png', parentId: 'torso', lit: true, behaviors: [wind({ strength: 52, frequency: 0.3, phaseOffset: 2.4, stiffness: 36, damping: 2.6, directionDeg: 8, waveLength: 0.7, gustStrength: 3.2, gustDelay: 0.7, pinStart: [0.485, 0.665], pinEnd: [0.525, 0.7] })] },
      { id: 'face', name: 'Face Base', src: '07_face_base.png', parentId: 'torso', lit: true, behaviors: [{ type: 'head_micro_tilt', maxAngleDeg: 1.6, phaseLagSec: 0.45, pivot: [0.4688, 0.62] }] },
      { id: 'sclera', name: 'Eye Sclera', src: '08_eye_sclera.png', parentId: 'face', behaviors: [eye('sclera')] },
      { id: 'iris', name: 'Eye Iris', src: '09_eye_iris.png', parentId: 'face', behaviors: [eye('iris', { clipMaskLayerId: 'sclera' }), { type: 'glow_pulse', intensity: 0.22, frequency: 0.1667, phaseOffset: 0, color: [1, 0.7, 0.2] }] },
      { id: 'highlight', name: 'Eye Highlight', src: '10_eye_highlight.png', parentId: 'face', behaviors: [eye('highlight', { clipMaskLayerId: 'sclera', jiggle: 0.6, gazeFollow: 1, gazeRadius: [3.2, 2.2] })] },
      { id: 'lash', name: 'Eye Lash Upper', src: '11_eye_lash_upper.png', parentId: 'face', behaviors: [eye('lid', { blinkAmount: 0.8, gazeRadius: [0, 0] })] },
      { id: 'bangs_left', name: 'Hair Bangs Left', src: '12_hair_bangs_left.png', parentId: 'face', lit: true, behaviors: [wind({ strength: 8, frequency: 0.31, phaseOffset: 1.9, gustStrength: 2.2, gustDelay: 0.0, pinStart: [0.4, 0.27], pinEnd: [0.48, 0.27] })] },
      { id: 'bangs_right', name: 'Hair Bangs Right', src: '13_hair_bangs_right.png', parentId: 'face', lit: true, behaviors: [wind({ strength: 9, frequency: 0.27, phaseOffset: 3.4, gustStrength: 2.4, gustDelay: 0.18, pinStart: [0.46, 0.27], pinEnd: [0.55, 0.27] })] },
      { id: 'railing', name: 'Railing Foreground', src: '14_railing_fg.png', behaviors: [{ type: 'parallax', depth: 0.9, strength: 1 }] },
    ],
  };
}

/**
 * Generate every asset. Returns { sceneJson, files:[{path,width,height,rgba}] }.
 * `onProgress(name)` is called after each layer for logging.
 */
export function generateDemo(onProgress = () => {}) {
  const files = [];
  const add = (path, L) => {
    files.push({ path, width: L.w, height: L.h, rgba: L.toRGBA() });
    onProgress(path);
  };
  const keep = {};
  const defs = [
    ['01_sky_sunset.png', mkSky],
    ['02_clouds_far.png', mkClouds],
    ['03_city_silhouette.png', mkCity],
    ['04_hair_back.png', mkHairBack, 'hair'],
    ['05_torso_coat.png', mkTorso, 'torso'],
    ['06_scarf_tail.png', mkScarf, 'scarf'],
    ['07_face_base.png', mkFace, 'face'],
    ['08_eye_sclera.png', mkSclera],
    ['09_eye_iris.png', mkIris],
    ['10_eye_highlight.png', mkHighlight],
    ['11_eye_lash_upper.png', mkLash],
    ['12_hair_bangs_left.png', () => mkBangs('left'), 'bl'],
    ['13_hair_bangs_right.png', () => mkBangs('right'), 'br'],
    ['14_railing_fg.png', mkRailing],
  ];
  for (const [name, fn, k] of defs) {
    const L = fn();
    if (k) keep[k] = L;
    add(name, L);
  }
  files.push({ path: 'maps/normal_map.png', width: W, height: H, rgba: mkNormalMap(Object.values(keep)) });
  onProgress('maps/normal_map.png');
  return { sceneJson: buildSceneJson(), files };
}
