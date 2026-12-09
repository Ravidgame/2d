/**
 * Spring-damper solver, wind / gust forcing, One-Euro smoothing and the
 * loop-quantisation helpers that keep every time-driven system seamless.
 */
export const TAU = Math.PI * 2;
export const DEG = Math.PI / 180;

export const fract = (x: number) => x - Math.floor(x);
export const clamp = (x: number, a: number, b: number) => (x < a ? a : x > b ? b : x);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const smooth01 = (x: number) => {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
};
export const hash1 = (n: number) => fract(Math.sin(n * 127.1 + 311.7) * 43758.5453123);
export const posMod = (a: number, n: number) => ((a % n) + n) % n;

/** Number of whole cycles a frequency completes inside a loop (>= 1). */
export function loopCycles(freq: number, loop: number): number {
  return Math.max(1, Math.round(freq * loop));
}

/** Snap a frequency to an integer multiple of 1/loop (no-op when loop <= 0). */
export function quantizeFreq(freq: number, loop: number): number {
  if (loop <= 0 || freq <= 0) return freq;
  return loopCycles(freq, loop) / loop;
}

/** Quantise a period (seconds) so an integer number of periods fits the loop. */
export function quantizePeriod(period: number, loop: number): number {
  if (loop <= 0) return period;
  return loop / Math.max(1, Math.round(loop / Math.max(0.01, period)));
}

/* -------------------------- One-Euro filter -------------------------- */
export class OneEuro {
  private prev = 0;
  private dPrev = 0;
  private init = false;
  constructor(
    private minCutoff = 1.4,
    private beta = 0.03,
    private dCutoff = 1.0,
  ) {}
  private alpha(cutoff: number, dt: number) {
    const r = TAU * cutoff * dt;
    return r / (r + 1);
  }
  reset(v = 0) {
    this.prev = v;
    this.dPrev = 0;
    this.init = true;
  }
  filter(x: number, dt: number): number {
    if (!this.init) {
      this.reset(x);
      return x;
    }
    if (dt <= 0) return this.prev;
    const dx = (x - this.prev) / dt;
    const ad = this.alpha(this.dCutoff, dt);
    this.dPrev = this.dPrev + ad * (dx - this.dPrev);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dPrev);
    const a = this.alpha(cutoff, dt);
    this.prev = this.prev + a * (x - this.prev);
    return this.prev;
  }
}

/* ------------------------------ Springs ------------------------------ */
export class Spring {
  x = 0;
  v = 0;
  /** Semi-implicit Euler: a = k (target - x) - c v */
  step(target: number, dt: number, k: number, c: number) {
    const a = k * (target - this.x) - c * this.v;
    this.v += a * dt;
    this.x += this.v * dt;
  }
}

export class Spring2 {
  x = 0;
  y = 0;
  vx = 0;
  vy = 0;
  step(tx: number, ty: number, dt: number, k: number, c: number) {
    this.vx += (k * (tx - this.x) - c * this.vx) * dt;
    this.vy += (k * (ty - this.y) - c * this.vy) * dt;
    this.x += this.vx * dt;
    this.y += this.vy * dt;
  }
}

/* --------------------------- Wind & gusts ---------------------------- */

/** Raised-cosine pulse over one period: smooth, zero at u=0/1, peak at u=.5. */
export function gustPulse(u: number, sharpness: number): number {
  const c = 0.5 - 0.5 * Math.cos(TAU * u);
  return Math.pow(c, Math.max(0.1, sharpness));
}

/**
 * Periodic gust envelope. In loop mode the gust frequency is locked to an
 * integer number of cycles per loop and per-cycle strength variation is
 * indexed modulo that cycle count, so frame 0 and frame N are identical.
 */
export function gustEnvelope(t: number, freq: number, sharpness: number, delay: number, loop: number): number {
  if (freq <= 0) return 0;
  const k = loop > 0 ? loopCycles(freq, loop) : 0;
  const f = loop > 0 ? k / loop : freq;
  const x = (t - delay) * f;
  const cyc = Math.floor(x);
  const idx = loop > 0 ? posMod(cyc, k) : cyc;
  const variation = 0.72 + 0.5 * hash1(idx * 1.37 + 4.2);
  return gustPulse(x - cyc, sharpness) * variation;
}

export interface WindParams {
  frequency: number;
  phaseOffset: number;
  gustStrength: number;
  gustFrequency: number;
  gustSharpness: number;
  gustDelay: number;
}

/** Ambient breeze (3 harmonics on distinct integer cycles) + gust pulse. */
export function windForce(t: number, p: WindParams, loop: number, windScale: number, gustScale: number): number {
  const f1 = quantizeFreq(p.frequency, loop);
  const f2 = quantizeFreq(p.frequency * 1.73, loop);
  const f3 = quantizeFreq(p.frequency * 2.91, loop);
  const ph = p.phaseOffset;
  const breeze =
    0.55 * Math.sin(TAU * f1 * t + ph) +
    0.3 * Math.sin(TAU * f2 * t + 1.3 * ph + 0.7) +
    0.15 * Math.sin(TAU * f3 * t + 2.1 * ph + 1.9);
  const gust = gustEnvelope(t, p.gustFrequency, p.gustSharpness, p.gustDelay, loop) * p.gustStrength * gustScale;
  return breeze * windScale * 0.6 + gust * windScale;
}

/**
 * Breathing waveform in [0..1]. Inhale takes ~38% of the cycle (faster),
 * exhale ~62% (slower, relaxed); both eased with cosine S-curves.
 */
export function breathWave(t: number, period: number, loop: number): number {
  const p = quantizePeriod(period, loop);
  const u = fract(t / p);
  const inhale = 0.38;
  const s = (x: number) => 0.5 - 0.5 * Math.cos(Math.PI * clamp(x, 0, 1));
  return u < inhale ? s(u / inhale) : 1 - s((u - inhale) / (1 - inhale));
}
