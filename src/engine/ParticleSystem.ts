import type { EmitterDef, ParticleType } from '../types/scene';
import { TAU, quantizeFreq, quantizePeriod } from './PhysicsSolver';
import { GLContext, Program } from './WebGLContext';
import { PARTICLE_FS, PARTICLE_VS } from './Shaders';

interface GPUEmitter {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  count: number;
  sig: string;
}

const TYPE_ID: Record<ParticleType, number> = { dust: 0, rain: 1, snow: 2, petal: 3, ember: 4 };

function mulberry32(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function hashStr(s: string) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

export interface ParticleDrawParams {
  view: Float32Array;
  W: number;
  H: number;
  time: number;
  loop: number;
  gust: number;
  push: number;
  shiftX: number;
  shiftY: number;
}

/**
 * GPU-instanced particles. All motion is evaluated in the vertex shader from
 * a static per-instance random seed and `age = fract(phase + t / life)`,
 * which makes the system deterministic and trivially loop-seamless.
 */
export class ParticleSystem {
  private prog: Program;
  private quad: WebGLBuffer;
  private quadVao: WebGLVertexArrayObject;
  private emitters = new Map<string, GPUEmitter>();

  constructor(private ctx: GLContext) {
    const gl = ctx.gl;
    this.prog = ctx.createProgram(PARTICLE_VS, PARTICLE_FS, 'particles');
    this.quad = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    this.quadVao = gl.createVertexArray()!; // only used to hold the shared corner buffer
  }

  private sig(e: EmitterDef) {
    return `${e.type}|${e.count}|${e.speed}|${e.directionDeg}|${e.life}|${e.id}`;
  }

  sync(list: EmitterDef[], W: number, H: number) {
    const gl = this.ctx.gl;
    const alive = new Set(list.map((e) => e.id));
    for (const [id, g] of this.emitters) {
      if (!alive.has(id)) { this.free(g); this.emitters.delete(id); }
    }
    for (const e of list) {
      const sig = this.sig(e) + `|${W}x${H}`;
      const old = this.emitters.get(e.id);
      if (old && old.sig === sig) continue;
      if (old) this.free(old);
      const count = Math.max(0, Math.min(5000, Math.floor(e.count)));
      const rnd = mulberry32(hashStr(e.id));
      const data = new Float32Array(count * 8);
      const th = (e.directionDeg * Math.PI) / 180;
      const vx = Math.cos(th) * e.speed, vy = -Math.sin(th) * e.speed;
      const spanX = Math.min(1.2, (Math.abs(vx) * e.life) / W);
      const spanY = Math.min(1.2, (Math.abs(vy) * e.life) / H);
      for (let i = 0; i < count; i++) {
        const o = i * 8;
        // spawn upstream of the velocity so the whole trajectory crosses the scene
        data[o] = vx >= 0 ? -spanX * rnd() + rnd() * 1.1 : 1 + spanX * rnd() - rnd() * 1.1;
        data[o + 1] = vy >= 0 ? -spanY * rnd() + rnd() * 1.05 : 1 + spanY * rnd() - rnd() * 1.05;
        data[o + 2] = rnd();
        data[o + 3] = 0.6 + rnd() * 0.8;
        data[o + 4] = rnd();
        data[o + 5] = rnd();
        data[o + 6] = rnd();
        data[o + 7] = rnd();
      }
      const vbo = gl.createBuffer()!;
      const vao = gl.createVertexArray()!;
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      for (const [loc, off] of [[1, 0], [2, 16]]) {
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, 32, off);
        gl.vertexAttribDivisor(loc, 1);
      }
      gl.bindVertexArray(null);
      this.emitters.set(e.id, { vao, vbo, count, sig });
    }
  }

  private free(g: GPUEmitter) {
    this.ctx.gl.deleteVertexArray(g.vao);
    this.ctx.gl.deleteBuffer(g.vbo);
  }

  /** Returns number of draw calls issued (0/1). Blend state is set by the caller. */
  draw(e: EmitterDef, p: ParticleDrawParams): number {
    const g = this.emitters.get(e.id);
    if (!g || g.count === 0) return 0;
    const gl = this.ctx.gl;
    const pr = this.prog;
    gl.useProgram(pr.program);
    gl.uniformMatrix3fv(pr.u('uView'), false, p.view);
    gl.uniform2f(pr.u('uScene'), p.W, p.H);
    gl.uniform1f(pr.u('uTime'), p.time);
    gl.uniform1f(pr.u('uLife'), quantizePeriod(e.life, p.loop));
    const th = (e.directionDeg * Math.PI) / 180;
    gl.uniform2f(pr.u('uVel'), Math.cos(th) * e.speed, -Math.sin(th) * e.speed);
    gl.uniform2f(pr.u('uSize'), e.size[0], e.size[1]);
    gl.uniform1f(pr.u('uGust'), p.gust * p.push * e.windInfluence);
    gl.uniform1f(pr.u('uWobFreq'), TAU * quantizeFreq(e.wobbleFreq, p.loop));
    gl.uniform1f(pr.u('uWobAmp'), e.wobble);
    gl.uniform1f(pr.u('uTwFreq'), e.twinkle > 0 ? TAU * quantizeFreq(e.twinkle, p.loop) : 0);
    gl.uniform1f(pr.u('uStretch'), e.stretch);
    gl.uniform1i(pr.u('uType'), TYPE_ID[e.type]);
    gl.uniform2f(pr.u('uShift'), p.shiftX * e.depth, p.shiftY * e.depth);
    gl.uniform3f(pr.u('uColor'), e.color[0], e.color[1], e.color[2]);
    gl.uniform1f(pr.u('uOpacity'), e.opacity);
    gl.uniform1f(pr.u('uSoft'), e.softness);
    gl.bindVertexArray(g.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, g.count);
    return 1;
  }

  dispose() {
    const gl = this.ctx.gl;
    for (const g of this.emitters.values()) this.free(g);
    this.emitters.clear();
    gl.deleteBuffer(this.quad);
    gl.deleteVertexArray(this.quadVao);
    this.prog.dispose();
  }
}
