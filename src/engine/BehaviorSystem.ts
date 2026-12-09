import type { Behavior, EyeRigBehavior, LayerDef, SceneDef, WindSwayBehavior } from '../types/scene';
import {
  DEG, OneEuro, Spring, Spring2, TAU, breathWave, clamp, fract, gustEnvelope, hash1, lerp, posMod,
  quantizeFreq, smooth01, windForce,
} from './PhysicsSolver';

export interface Op { tx: number; ty: number; rot: number; sx: number; sy: number; px: number; py: number }

export class LayerState {
  ops: Op[] = [];
  opCount = 0;
  swayAmp = 0; swaySec = 0; swayDirX = 0; swayDirY = 0; wavePhase = 0; waveK = 0;
  blinkY = 0; blinkAmt = 0;
  offX = 0; offY = 0;
  scrollU = 0; scrollV = 0;
  bright = 1;
  emit: [number, number, number, number] = [0, 0, 0, 0];
  shimmer: [number, number, number] = [0, 0, 0];
  featherX = 0; featherY = 0;
  parallaxDepth = 0; hasParallax = false;

  reset() {
    this.opCount = 0;
    this.swayAmp = this.swaySec = this.waveK = this.wavePhase = 0;
    this.swayDirX = this.swayDirY = 0;
    this.blinkAmt = 0; this.blinkY = 0;
    this.offX = this.offY = 0;
    this.scrollU = this.scrollV = 0;
    this.bright = 1;
    this.emit[3] = 0;
    this.shimmer[0] = 0;
    this.featherX = this.featherY = 0;
    this.hasParallax = false; this.parallaxDepth = 0;
  }
  addOp(tx: number, ty: number, rot: number, sx: number, sy: number, px: number, py: number) {
    let o = this.ops[this.opCount];
    if (!o) { o = { tx: 0, ty: 0, rot: 0, sx: 1, sy: 1, px: 0, py: 0 }; this.ops[this.opCount] = o; }
    o.tx = tx; o.ty = ty; o.rot = rot; o.sx = sx; o.sy = sy; o.px = px; o.py = py;
    this.opCount++;
  }
}

export interface UpdateCtx {
  scene: SceneDef;
  t: number;
  dt: number;
  input: { x: number; y: number };
  parallaxScale: number;
  windScale: number;
  gustScale: number;
}

const blinkCurve = (tau: number) => {
  // fast close (~70 ms), soft open (~140 ms)
  if (tau < 0 || tau > 0.21) return 0;
  return tau < 0.07 ? smooth01(tau / 0.07) : 1 - smooth01((tau - 0.07) / 0.14);
};

export class BehaviorSystem {
  states = new Map<string, LayerState>();
  private sway = new Map<string, Spring>();
  private jiggle = new Map<string, Spring2>();
  private fx = new OneEuro(1.3, 0.03);
  private fy = new OneEuro(1.3, 0.03);
  gust = 0;
  breath = 0;
  /** Smoothed cursor + camera drift, in [-1..1] — drives parallax for layers and particles. */
  px = 0;
  py = 0;

  reset() {
    this.sway.clear();
    this.jiggle.clear();
    this.fx.reset(0);
    this.fy.reset(0);
  }

  state(id: string): LayerState {
    let s = this.states.get(id);
    if (!s) { s = new LayerState(); this.states.set(id, s); }
    return s;
  }

  private blinkValue(t: number, eb: EyeRigBehavior, loop: number): number {
    const avg = Math.max(0.5, (eb.blinkIntervalMin + eb.blinkIntervalMax) / 2);
    const slots = loop > 0 ? Math.max(1, Math.round(loop / avg)) : 0;
    const slotLen = loop > 0 ? loop / slots : avg;
    const s = Math.floor(t / slotLen);
    let v = 0;
    for (let k = s - 1; k <= s; k++) {
      const idx = loop > 0 ? posMod(k, slots) : k;
      const t0 = k * slotLen + slotLen * (0.1 + 0.8 * hash1(idx * 1.7 + 3.1));
      v = Math.max(v, blinkCurve(t - t0));
      if (hash1(idx * 3.1 + 9.4) < eb.doubleBlinkChance) v = Math.max(v, blinkCurve(t - t0 - 0.3));
    }
    return v;
  }

  private saccade(t: number, loop: number): [number, number] {
    const base = 1.1;
    const slots = loop > 0 ? Math.max(1, Math.round(loop / base)) : 0;
    const slotLen = loop > 0 ? loop / slots : base;
    const s = Math.floor(t / slotLen);
    const f = t / slotLen - s;
    const pos = (k: number) => {
      const i = loop > 0 ? posMod(k, slots) : k;
      return [hash1(i * 3.1 + 1) * 2 - 1, hash1(i * 5.7 + 2) * 2 - 1];
    };
    const a = pos(s - 1), b = pos(s);
    const m = smooth01(f / 0.09);
    return [lerp(a[0], b[0], m), lerp(a[1], b[1], m)];
  }

  update(c: UpdateCtx) {
    const { scene, t, dt } = c;
    const W = scene.width, H = scene.height;
    const loop = scene.seamlessLoop ? scene.loopDuration : 0;
    const cam = scene.camera;

    // smoothed cursor + idle camera drift
    const cx = this.fx.filter(c.input.x, dt);
    const cy = this.fy.filter(c.input.y, dt);
    const dfx = quantizeFreq(1 / Math.max(2, cam.driftPeriodSec), loop);
    const dfy = quantizeFreq(1.37 / Math.max(2, cam.driftPeriodSec), loop);
    this.px = cx + cam.driftAmount * Math.sin(TAU * dfx * t);
    this.py = cy * 0.8 + cam.driftAmount * 0.6 * Math.sin(TAU * dfy * t + 1.3);

    this.breath = breathWave(t, scene.breathing.periodSec, loop);
    const w = scene.wind;
    this.gust = gustEnvelope(t, w.gustFrequency, w.gustSharpness, w.gustDelay, loop) * w.gustStrength * c.gustScale * c.windScale;

    // shared eye state
    let eyeRef: EyeRigBehavior | null = null;
    for (const l of scene.layers) {
      for (const b of l.behaviors) if (b.type === 'eye_rig' && b.enabled !== false && b.blink) { eyeRef = b; break; }
      if (eyeRef) break;
    }
    const blink = eyeRef ? this.blinkValue(t, eyeRef, loop) : 0;
    const sac = this.saccade(t, loop);

    const nSub = dt > 0 ? Math.min(32, Math.ceil(dt * 240)) : 0;
    const h = nSub > 0 ? dt / nSub : 0;

    for (const layer of scene.layers) {
      const st = this.state(layer.id);
      st.reset();
      for (const b of layer.behaviors) {
        if (b.enabled === false) continue;
        this.apply(b, layer, st, c, { W, H, loop, blink, sac, cx, cy, nSub, h });
      }
    }
  }

  private pivotOf(b: { pivot?: [number, number] }, layer: LayerDef, W: number, H: number, fallback: [number, number]): [number, number] {
    const p = b.pivot ?? layer.pivot ?? fallback;
    return [p[0] * W, p[1] * H];
  }

  private apply(
    b: Behavior, layer: LayerDef, st: LayerState, c: UpdateCtx,
    e: { W: number; H: number; loop: number; blink: number; sac: [number, number]; cx: number; cy: number; nSub: number; h: number },
  ) {
    const { scene, t } = c;
    const { W, H, loop } = e;
    switch (b.type) {
      case 'parallax': {
        const k = b.depth * b.strength * scene.camera.parallaxPx * c.parallaxScale;
        st.hasParallax = true;
        st.parallaxDepth = b.depth;
        st.addOp(this.px * k, this.py * k * 0.6, 0, 1, 1, 0, 0);
        if (b.tiltDeg > 0) st.addOp(0, 0, b.tiltDeg * DEG * this.px * b.depth * c.parallaxScale, 1, 1, W / 2, H / 2);
        break;
      }
      case 'breathing': {
        const v = this.breath;
        const [px, py] = this.pivotOf(b, layer, W, H, [0.5, 1]);
        const s = 1 + b.scaleAmount * v;
        st.addOp(0, -b.amplitudePx * v, 0, s, s, px, py);
        break;
      }
      case 'head_micro_tilt': {
        const v = breathWave(t - b.phaseLagSec, scene.breathing.periodSec, loop);
        const [px, py] = this.pivotOf(b, layer, W, H, [0.5, 0.5]);
        st.addOp(0, 0, b.maxAngleDeg * DEG * (v * 2 - 1), 1, 1, px, py);
        break;
      }
      case 'wind_sway': {
        if (st.swayDirX !== 0 || st.swayDirY !== 0) break; // first wind_sway only
        let sp = this.sway.get(layer.id);
        if (!sp) { sp = new Spring(); this.sway.set(layer.id, sp); }
        for (let i = 1; i <= e.nSub; i++) {
          const tt = t - c.dt + i * e.h;
          sp.step(windForce(tt, b as WindSwayBehavior, loop, c.windScale, c.gustScale), e.h, b.stiffness, b.damping);
        }
        const th = b.directionDeg * DEG;
        st.swayDirX = Math.cos(th);
        st.swayDirY = -Math.sin(th);
        st.swayAmp = b.strength * sp.x;
        st.swaySec = b.strength * 0.18 * (0.35 + Math.min(1, Math.abs(sp.x)));
        st.wavePhase = TAU * quantizeFreq(b.frequency * 2.3, loop) * t + b.phaseOffset * 1.7;
        st.waveK = TAU / Math.max(0.15, b.waveLength);
        break;
      }
      case 'eye_rig': {
        if (b.blink && e.blink > 0) {
          st.blinkAmt = clamp(e.blink * b.blinkAmount, 0, 1);
          st.blinkY = b.lidCloseY * H;
        }
        if (b.role === 'iris' || b.role === 'highlight') {
          let gx = e.cx * b.gazeFollow + e.sac[0] * 0.3 * b.saccade;
          let gy = e.cy * b.gazeFollow + e.sac[1] * 0.3 * b.saccade;
          const len = Math.hypot(gx, gy);
          if (len > 1) { gx /= len; gy /= len; }
          const tx = gx * b.gazeRadius[0], ty = gy * b.gazeRadius[1];
          if (b.role === 'highlight' && b.jiggle > 0) {
            let sp = this.jiggle.get(layer.id);
            if (!sp) { sp = new Spring2(); this.jiggle.set(layer.id, sp); }
            const k = 520;
            const zeta = clamp(0.95 - 0.7 * b.jiggle, 0.15, 1);
            const cc = 2 * Math.sqrt(k) * zeta;
            for (let i = 0; i < e.nSub; i++) sp.step(tx, ty, e.h, k, cc);
            st.offX = sp.x; st.offY = sp.y;
          } else { st.offX = tx; st.offY = ty; }
        }
        break;
      }
      case 'uv_scroll': {
        const m = b.tileMode === 'mirrored' ? 2 : 1;
        const q = (s: number) => {
          if (s === 0) return 0;
          if (loop > 0) {
            const wraps = Math.max(m, Math.round((Math.abs(s) * loop) / m) * m);
            return (Math.sign(s) * wraps) / loop;
          }
          return s;
        };
        const wrap = (v: number) => v - m * Math.floor(v / m);
        st.scrollU = wrap(q(b.speedX) * t);
        st.scrollV = wrap(q(b.speedY) * t);
        if (b.feather > 0) {
          if (b.featherAxis !== 'y') st.featherX = b.feather;
          if (b.featherAxis !== 'x') st.featherY = b.feather;
        }
        break;
      }
      case 'glow_pulse': {
        const v = 0.5 + 0.5 * Math.sin(TAU * quantizeFreq(b.frequency, loop) * t + b.phaseOffset);
        st.bright *= 1 + b.intensity * (2 * v - 1) * 0.5;
        if (b.color) { st.emit[0] = b.color[0]; st.emit[1] = b.color[1]; st.emit[2] = b.color[2]; st.emit[3] = b.intensity * v * 0.5; }
        break;
      }
      case 'shimmer_wave': {
        st.shimmer[0] = b.amplitude;
        st.shimmer[1] = b.density;
        st.shimmer[2] = TAU * quantizeFreq(b.frequency, loop) * t;
        break;
      }
    }
  }
}

export { fract };
