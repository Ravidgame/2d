import type { BlendMode, EmitterDef, LayerDef, SceneDef, Vec3 } from '../types/scene';
import { ArtMesh } from './ArtMesh';
import { BehaviorSystem, LayerState } from './BehaviorSystem';
import { DEG, posMod } from './PhysicsSolver';
import { ParticleSystem } from './ParticleSystem';
import type { LayerImage, LoadedScene } from './SceneLoader';
import { BLUR_FS, BRIGHT_FS, COMPOSITE_FS, FULLSCREEN_VS, LAYER_FS, LAYER_VS } from './Shaders';
import { FBO, GLContext, Program, setBlend } from './WebGLContext';
import { Mat3, mat3, mat3Copy, mat3Identity, mat3Mul, mat3Pivot } from './math';

export type DebugView = 'none' | 'wireframe' | 'normal' | 'depth';

export interface EngineSettings {
  playing: boolean;
  debugView: DebugView;
  parallaxScale: number;
  windScale: number;
  gustScale: number;
  rimScale: number;
  fpsCap: number; // 0 = vsync
  soloId: string | null;
  /** layer whose wireframe is drawn at full strength (others are dimmed) */
  wireFocusId: string | null;
  player: boolean;
}

export interface EngineStats {
  fps: number;
  frameMs: number;
  layers: number;
  verts: number;
  drawCalls: number;
  time: number;
}

interface RuntimeLayer {
  def: LayerDef;
  mesh: ArtMesh;
  tex: WebGLTexture;
  normalTex: WebGLTexture | null;
  wrap: number;
  world: Mat3;
  stamp: number;
  pinSig: string;
}

interface DrawItem {
  z: number;
  order: number;
  layer?: RuntimeLayer;
  emitter?: EmitterDef;
}

const MODE_COLOR = 0;
const MODE_MASK = 1;
const MODE_WIRE = 2;
const MODE_DEPTH = 3;

interface WallpaperWindow {
  wallpaperPropertyListener?: {
    applyUserProperties?: (p: Record<string, { value?: unknown }>) => void;
    applyGeneralProperties?: (p: { fps?: number }) => void;
  };
  livelyPropertyListener?: (name: string, value: unknown) => void;
}

export class KazeEngine {
  readonly ctx: GLContext;
  readonly gl: WebGL2RenderingContext;
  scene: SceneDef | null = null;
  settings: EngineSettings = {
    playing: true,
    debugView: 'none',
    parallaxScale: 1,
    windScale: 1,
    gustScale: 1,
    rimScale: 1,
    fpsCap: 0,
    soloId: null,
    wireFocusId: null,
    player: false,
  };
  time = 0;
  onStats: ((s: EngineStats) => void) | null = null;
  onViewChange: (() => void) | null = null;
  onSettings: ((s: EngineSettings) => void) | null = null;
  readonly behaviors = new BehaviorSystem();

  private layers: RuntimeLayer[] = [];
  private byId = new Map<string, RuntimeLayer>();
  private drawList: DrawItem[] = [];
  private particles: ParticleSystem;
  private loaded: LoadedScene | null = null;
  private layerProg: Program;
  private brightProg: Program;
  private blurProg: Program;
  private compProg: Program;
  private emptyVao: WebGLVertexArrayObject;
  private dummyTex: WebGLTexture;
  private sceneNormalTex: WebGLTexture | null = null;
  private depthTex: WebGLTexture | null = null;
  private mapQuad: ArtMesh | null = null;
  private sceneFbo: FBO | null = null;
  private bloomA: FBO | null = null;
  private bloomB: FBO | null = null;

  private viewMat = mat3();
  private viewScale = 1;
  private fitRect = { x: 0, y: 0, w: 1, h: 1 };
  private forced: { w: number; h: number } | null = null;
  private deterministic = false;
  private needsSync = true;
  private frame = 0;
  private tmpA = mat3();
  private tmpB = mat3();
  private tmpOp = mat3();
  private identity = mat3();
  private zeroState = new LayerState();

  private input = { x: 0, y: 0, lastMove: 0 };
  private raf = 0;
  private running = false;
  private lastFrame = 0;
  private statAcc = { frames: 0, t0: 0, cpu: 0, drawCalls: 0 };
  private ro: ResizeObserver;
  private disposed = false;

  constructor(public canvas: HTMLCanvasElement) {
    this.ctx = new GLContext(canvas);
    this.gl = this.ctx.gl;
    const gl = this.gl;
    this.layerProg = this.ctx.createProgram(LAYER_VS, LAYER_FS, 'layer');
    this.brightProg = this.ctx.createProgram(FULLSCREEN_VS, BRIGHT_FS, 'bright');
    this.blurProg = this.ctx.createProgram(FULLSCREEN_VS, BLUR_FS, 'blur');
    this.compProg = this.ctx.createProgram(FULLSCREEN_VS, COMPOSITE_FS, 'composite');
    this.particles = new ParticleSystem(this.ctx);
    this.emptyVao = gl.createVertexArray()!;
    this.dummyTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([128, 128, 255, 255]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(canvas);
    window.addEventListener('pointermove', this.onPointer, { passive: true });
    document.addEventListener('visibilitychange', this.onVisibility);
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.stop(); });
    this.installWallpaperHooks();
    this.resize();
  }

  /* ----------------------------- scene lifecycle ----------------------------- */
  private createTexture(img: LayerImage, premultiply: boolean, wrap: number): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    // Pre-multiplied alpha discipline: the GPU premultiplies on upload.
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, premultiply);
    const s = img.source;
    if ('data' in s) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, s.width, s.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, s.data);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, s);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
    return tex;
  }

  private wrapFor(def: LayerDef): number {
    const gl = this.gl;
    for (const b of def.behaviors) {
      if (b.type === 'uv_scroll' && b.enabled !== false) return b.tileMode === 'mirrored' ? gl.MIRRORED_REPEAT : gl.REPEAT;
    }
    return gl.CLAMP_TO_EDGE;
  }

  loadScene(ls: LoadedScene) {
    this.disposeScene();
    const gl = this.gl;
    const scene = ls.scene;
    this.scene = scene;
    this.loaded = ls;
    for (const def of scene.layers) {
      const img = ls.images.get(def.id);
      if (!img) continue;
      const rect = def.rect ?? { x: 0, y: 0, width: img.width, height: img.height };
      const hasScroll = def.behaviors.some((b) => b.type === 'uv_scroll');
      const mesh = new ArtMesh(gl, img.alpha, img.width, img.height, rect, {
        gridX: def.gridX ?? 24,
        gridY: def.gridY ?? 24,
        trim: !hasScroll,
        alphaThreshold: 3,
      });
      const wrap = this.wrapFor(def);
      const ln = ls.layerNormals.get(def.id);
      const rl: RuntimeLayer = {
        def, mesh, wrap,
        tex: this.createTexture(img, true, wrap),
        normalTex: ln ? this.createTexture(ln, false, gl.CLAMP_TO_EDGE) : null,
        world: mat3(), stamp: -1, pinSig: '',
      };
      this.layers.push(rl);
      this.byId.set(def.id, rl);
    }
    if (ls.normal) this.sceneNormalTex = this.createTexture(ls.normal, false, gl.CLAMP_TO_EDGE);
    if (ls.depth) this.depthTex = this.createTexture(ls.depth, false, gl.CLAMP_TO_EDGE);
    this.mapQuad = new ArtMesh(gl, null, 1, 1, { x: 0, y: 0, width: scene.width, height: scene.height }, { gridX: 1, gridY: 1, trim: false, alphaThreshold: 3 });
    this.behaviors.reset();
    this.behaviors.states.clear();
    this.time = 0;
    this.needsSync = true;
    this.syncDerived();
    this.onViewChange?.();
  }

  private disposeScene() {
    const gl = this.gl;
    for (const rl of this.layers) {
      rl.mesh.dispose();
      gl.deleteTexture(rl.tex);
      if (rl.normalTex) gl.deleteTexture(rl.normalTex);
    }
    this.layers = [];
    this.byId.clear();
    this.drawList = [];
    if (this.sceneNormalTex) gl.deleteTexture(this.sceneNormalTex);
    if (this.depthTex) gl.deleteTexture(this.depthTex);
    this.sceneNormalTex = this.depthTex = null;
    this.mapQuad?.dispose();
    this.mapQuad = null;
    this.particles.sync([], 1, 1);
    this.loaded?.dispose();
    this.loaded = null;
    this.scene = null;
  }

  /** Call after any scene edit that affects derived GPU data (pins, order, emitters). */
  invalidate() {
    this.needsSync = true;
  }

  private syncDerived() {
    const sc = this.scene;
    if (!sc) return;
    // follow the (possibly reordered) layer array
    const ordered: RuntimeLayer[] = [];
    for (const d of sc.layers) {
      const rl = this.byId.get(d.id);
      if (rl) { rl.def = d; ordered.push(rl); }
    }
    this.layers = ordered;
    for (const rl of this.layers) {
      const sw = rl.def.behaviors.find((b) => b.type === 'wind_sway' && b.enabled !== false);
      let sig = 'none';
      if (sw && sw.type === 'wind_sway') sig = JSON.stringify([sw.pinStart, sw.pinEnd, sw.pinEdge, sw.falloff]);
      if (sig !== rl.pinSig) {
        rl.pinSig = sig;
        if (sw && sw.type === 'wind_sway') {
          let a = sw.pinStart, b = sw.pinEnd;
          if (sw.pinEdge) [a, b] = rl.mesh.edgePin(sw.pinEdge);
          else { a = [a[0] * sc.width, a[1] * sc.height]; b = [b[0] * sc.width, b[1] * sc.height]; }
          rl.mesh.setFlex(a, b, sw.falloff);
        } else rl.mesh.setFlex(null, null, 'linear');
      }
    }
    const items: DrawItem[] = [];
    this.layers.forEach((rl, i) => items.push({ z: rl.def.zIndex ?? i, order: i, layer: rl }));
    sc.particles.forEach((e, i) => items.push({ z: e.zIndex - 0.001, order: 1000 + i, emitter: e }));
    items.sort((a, b) => a.z - b.z || a.order - b.order);
    this.drawList = items;
    this.particles.sync(sc.particles, sc.width, sc.height);
    this.needsSync = false;
  }

  /* ---------------------------------- loop ---------------------------------- */
  start() {
    if (this.running || this.disposed) return;
    this.running = true;
    this.lastFrame = performance.now();
    this.statAcc = { frames: 0, t0: this.lastFrame, cpu: 0, drawCalls: 0 };
    this.raf = requestAnimationFrame(this.loop);
  }

  stop() {
    this.running = false;
    cancelAnimationFrame(this.raf);
  }

  private onVisibility = () => {
    if (document.hidden) cancelAnimationFrame(this.raf);
    else if (this.running) {
      this.lastFrame = performance.now();
      this.raf = requestAnimationFrame(this.loop);
    }
  };

  private onPointer = (e: PointerEvent) => {
    const r = this.canvas.getBoundingClientRect();
    if (r.width < 1) return;
    this.input.x = Math.max(-1, Math.min(1, ((e.clientX - r.left) / r.width) * 2 - 1));
    this.input.y = Math.max(-1, Math.min(1, ((e.clientY - r.top) / r.height) * 2 - 1));
    this.input.lastMove = performance.now();
  };

  private loop = (now: number) => {
    if (!this.running || document.hidden) return;
    this.raf = requestAnimationFrame(this.loop);
    const cap = this.settings.fpsCap;
    const elapsed = now - this.lastFrame;
    if (cap > 0 && elapsed < 1000 / cap - 1.5) return;
    const dt = Math.min(0.05, Math.max(0, elapsed / 1000));
    this.lastFrame = now;
    if (!this.scene) return;
    const c0 = performance.now();
    this.tick(this.settings.playing ? dt : 0, now);
    this.render();
    this.recordStats(performance.now() - c0, now);
  };

  private tick(dt: number, now: number) {
    const sc = this.scene!;
    if (this.needsSync) this.syncDerived();
    if (now - this.input.lastMove > 4000) {
      const k = Math.exp(-dt * 0.8);
      this.input.x *= k;
      this.input.y *= k;
    }
    this.time += dt;
    const loop = sc.seamlessLoop ? sc.loopDuration : 0;
    if (loop > 0) this.time = posMod(this.time, loop);
    this.stepBehaviors(dt);
  }

  private stepBehaviors(dt: number) {
    const sc = this.scene!;
    const inp = this.deterministic ? { x: 0, y: 0 } : this.input;
    this.behaviors.update({
      scene: sc,
      t: this.time,
      dt,
      input: inp,
      parallaxScale: this.settings.parallaxScale,
      windScale: this.settings.windScale,
      gustScale: this.settings.gustScale,
    });
    this.frame++;
    for (const rl of this.layers) this.computeWorld(rl, 0);
  }

  private computeWorld(rl: RuntimeLayer, depth: number): Mat3 {
    if (rl.stamp === this.frame) return rl.world;
    rl.stamp = this.frame;
    const sc = this.scene!;
    const st = this.behaviors.state(rl.def.id);
    let a = this.tmpA;
    let b = this.tmpB;
    mat3Identity(a);
    for (let i = 0; i < st.opCount; i++) {
      const o = st.ops[i];
      mat3Pivot(this.tmpOp, o.tx, o.ty, o.rot, o.sx, o.sy, o.px, o.py);
      mat3Mul(b, a, this.tmpOp);
      const t = a; a = b; b = t;
    }
    const pid = rl.def.parentId;
    const parent = pid && pid !== rl.def.id && depth < 32 ? this.byId.get(pid) : undefined;
    if (parent) {
      const pw = this.computeWorld(parent, depth + 1);
      mat3Mul(rl.world, pw, a);
    } else mat3Copy(rl.world, a);
    void sc;
    return rl.world;
  }

  /* --------------------------- deterministic stepping --------------------------- */
  /** Pre-roll stateful systems (springs) so state is the periodic steady state at `endTime`. */
  preroll(endTime: number, seconds = 6, fps = 60) {
    if (!this.scene) return;
    const n = Math.ceil(seconds * fps);
    for (let i = n; i >= 1; i--) {
      this.time = endTime - i / fps;
      this.stepBehaviors(1 / fps);
    }
    this.time = endTime;
  }

  renderAt(t: number, dt: number) {
    if (!this.scene) return;
    if (this.needsSync) this.syncDerived();
    this.time = t;
    this.stepBehaviors(dt);
    this.render();
  }

  /** Scrub (timeline): rebuilds the spring state leading up to `t`. */
  seek(t: number) {
    if (!this.scene) return;
    this.behaviors.reset();
    this.preroll(t, 4);
    this.stepBehaviors(1 / 60);
  }

  async withDeterministic<T>(size: { w: number; h: number }, fn: () => Promise<T>): Promise<T> {
    const wasRunning = this.running;
    this.stop();
    this.deterministic = true;
    this.forced = size;
    this.resize();
    this.behaviors.reset();
    try {
      return await fn();
    } finally {
      this.deterministic = false;
      this.forced = null;
      this.behaviors.reset();
      this.resize();
      if (wasRunning) this.start();
    }
  }

  /* ---------------------------------- view ---------------------------------- */
  resize() {
    if (this.disposed) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    let w: number, h: number;
    if (this.forced) { w = this.forced.w; h = this.forced.h; }
    else {
      w = this.canvas.clientWidth * dpr;
      h = this.canvas.clientHeight * dpr;
      const maxPx = 4.2e6;
      if (w * h > maxPx) { const k = Math.sqrt(maxPx / (w * h)); w *= k; h *= k; }
    }
    if (w < 2 || h < 2) return;
    this.ctx.setSize(w, h);
    const cw = this.ctx.width, ch = this.ctx.height;
    if (!this.sceneFbo || this.sceneFbo.w !== cw || this.sceneFbo.h !== ch) {
      this.ctx.deleteFBO(this.sceneFbo);
      this.ctx.deleteFBO(this.bloomA);
      this.ctx.deleteFBO(this.bloomB);
      const bw = Math.max(2, Math.ceil(cw / 2)), bh = Math.max(2, Math.ceil(ch / 2));
      this.sceneFbo = this.ctx.createFBO(cw, ch, true);
      this.bloomA = this.ctx.createFBO(bw, bh, false);
      this.bloomB = this.ctx.createFBO(bw, bh, false);
    }
    this.onViewChange?.();
  }

  private updateView() {
    const sc = this.scene!;
    const cw = this.ctx.width, ch = this.ctx.height;
    const W = sc.width, H = sc.height;
    const fit = this.forced ? 'cover' : this.settings.player ? sc.camera.fit : 'contain';
    const base = fit === 'cover' ? Math.max(cw / W, ch / H) : Math.min(cw / W, ch / H);
    const s = base * sc.camera.zoom;
    this.viewScale = s;
    const m = this.viewMat;
    m.fill(0);
    m[0] = (2 * s) / cw;
    m[4] = (-2 * s) / ch;
    m[6] = (-W / 2) * m[0];
    m[7] = (-H / 2) * m[4];
    m[8] = 1;
    const fw = Math.min(cw, W * base), fh = Math.min(ch, H * base);
    this.fitRect = { x: Math.floor((cw - fw) / 2), y: Math.floor((ch - fh) / 2), w: Math.ceil(fw), h: Math.ceil(fh) };
  }

  clientToScene(cx: number, cy: number): [number, number] {
    const sc = this.scene;
    if (!sc) return [0, 0];
    const r = this.canvas.getBoundingClientRect();
    const dx = (cx - r.left) * (this.ctx.width / r.width);
    const dy = (cy - r.top) * (this.ctx.height / r.height);
    return [(dx - this.ctx.width / 2) / this.viewScale + sc.width / 2, (dy - this.ctx.height / 2) / this.viewScale + sc.height / 2];
  }

  /** Scene px -> CSS px relative to the canvas element's top-left. */
  sceneToCss(x: number, y: number): [number, number] {
    const sc = this.scene;
    if (!sc) return [0, 0];
    const r = this.canvas.getBoundingClientRect();
    const kx = r.width / this.ctx.width, ky = r.height / this.ctx.height;
    return [(this.ctx.width / 2 + (x - sc.width / 2) * this.viewScale) * kx, (this.ctx.height / 2 + (y - sc.height / 2) * this.viewScale) * ky];
  }

  layerBounds(id: string) {
    return this.byId.get(id)?.mesh.bbox ?? null;
  }

  /* --------------------------------- drawing --------------------------------- */
  private drawMesh(
    mesh: ArtMesh, tex: WebGLTexture, world: Mat3, st: LayerState,
    o: { mode: number; opacity: number; tint: Vec3; normalTex: WebGLTexture | null; layerSpace: boolean; depth: number; lines: boolean },
  ) {
    const gl = this.gl;
    const sc = this.scene!;
    const p = this.layerProg;
    gl.useProgram(p.program);
    gl.uniformMatrix3fv(p.u('uWorld'), false, world);
    gl.uniformMatrix3fv(p.u('uView'), false, this.viewMat);
    gl.uniform2f(p.u('uScene'), sc.width, sc.height);
    gl.uniform4f(p.u('uSway'), st.swayAmp, st.swayDirX, st.swayDirY, st.swaySec);
    gl.uniform2f(p.u('uWave'), st.wavePhase, st.waveK);
    gl.uniform2f(p.u('uBlink'), st.blinkY, st.blinkAmt);
    gl.uniform2f(p.u('uOffset'), st.offX, st.offY);
    gl.uniform1i(p.u('uMode'), o.mode);
    gl.uniform1f(p.u('uOpacity'), o.opacity);
    gl.uniform3f(p.u('uTint'), o.tint[0], o.tint[1], o.tint[2]);
    gl.uniform2f(p.u('uScroll'), st.scrollU, st.scrollV);
    gl.uniform3f(p.u('uShimmer'), st.shimmer[0], st.shimmer[1], st.shimmer[2]);
    gl.uniform2f(p.u('uFeather'), st.featherX, st.featherY);
    gl.uniform1f(p.u('uBright'), st.bright);
    gl.uniform4f(p.u('uEmit'), st.emit[0], st.emit[1], st.emit[2], st.emit[3]);
    const L = sc.lighting;
    const lit = o.normalTex !== null && L.enabled && o.mode === MODE_COLOR;
    gl.uniform4f(p.u('uLight'), lit ? 1 : 0, L.lightAngleDeg * DEG, L.rimIntensity * this.settings.rimScale, L.rimPower);
    gl.uniform3f(p.u('uRimColor'), L.rimColor[0], L.rimColor[1], L.rimColor[2]);
    gl.uniform2f(p.u('uKey'), L.keyIntensity, o.layerSpace ? 1 : 0);
    gl.uniform1f(p.u('uDepth'), o.depth);
    gl.uniform1i(p.u('uTex'), 0);
    gl.uniform1i(p.u('uNormal'), 1);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, o.normalTex ?? this.dummyTex);
    gl.activeTexture(gl.TEXTURE0);
    if (o.lines) {
      gl.bindVertexArray(mesh.lineVao);
      gl.drawElements(gl.LINES, mesh.lineCount, gl.UNSIGNED_SHORT, 0);
    } else {
      gl.bindVertexArray(mesh.vao);
      gl.drawElements(gl.TRIANGLES, mesh.indexCount, gl.UNSIGNED_SHORT, 0);
    }
    this.statAcc.drawCalls++;
  }

  private drawLayer(rl: RuntimeLayer, mode: number, opacityMul: number, lines = false) {
    const def = rl.def;
    const want = this.wrapFor(def);
    if (want !== rl.wrap) {
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D, rl.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, want);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, want);
      rl.wrap = want;
    }
    const st = this.behaviors.state(def.id);
    const ntex = def.lit ? rl.normalTex ?? this.sceneNormalTex : null;
    this.drawMesh(rl.mesh, rl.tex, rl.world, st, {
      mode,
      opacity: (def.opacity ?? 1) * opacityMul,
      tint: def.tint ?? [1, 1, 1],
      normalTex: ntex,
      layerSpace: !!rl.normalTex,
      depth: st.hasParallax ? Math.max(0, Math.min(1, st.parallaxDepth * 0.5 + 0.5)) : 0.5,
      lines,
    });
  }

  private clipMaskFor(def: LayerDef): RuntimeLayer | null {
    for (const b of def.behaviors) {
      if (b.type === 'eye_rig' && b.enabled !== false && b.clipMaskLayerId) {
        const m = this.byId.get(b.clipMaskLayerId);
        if (m && m !== this.byId.get(def.id)) return m;
      }
    }
    return null;
  }

  private drawColorLayer(rl: RuntimeLayer, opacityMul: number) {
    const gl = this.gl;
    const mask = this.clipMaskFor(rl.def);
    if (mask) {
      // Stencil clipping: write the mask layer's alpha into the stencil, then draw clipped.
      gl.enable(gl.STENCIL_TEST);
      gl.clear(gl.STENCIL_BUFFER_BIT);
      gl.colorMask(false, false, false, false);
      gl.stencilFunc(gl.ALWAYS, 1, 0xff);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
      this.drawLayer(mask, MODE_MASK, 1);
      gl.colorMask(true, true, true, true);
      gl.stencilFunc(gl.EQUAL, 1, 0xff);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
    }
    setBlend(gl, rl.def.blendMode ?? 'normal');
    this.drawLayer(rl, MODE_COLOR, opacityMul);
    if (mask) gl.disable(gl.STENCIL_TEST);
  }

  private visible(rl: RuntimeLayer) {
    const s = this.settings.soloId;
    return rl.def.visible !== false && (s === null || s === rl.def.id) && (rl.def.opacity ?? 1) > 0.001;
  }

  render() {
    const sc = this.scene;
    if (!sc || !this.sceneFbo || !this.bloomA || !this.bloomB) return;
    const gl = this.gl;
    const cw = this.ctx.width, ch = this.ctx.height;
    this.updateView();
    this.statAcc.drawCalls = 0;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneFbo.fbo);
    gl.viewport(0, 0, cw, ch);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(sc.background[0], sc.background[1], sc.background[2], 1);
    gl.clearStencil(0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(this.fitRect.x, this.fitRect.y, this.fitRect.w, this.fitRect.h);
    gl.enable(gl.BLEND);

    const view = this.settings.debugView;
    if (view === 'normal' || (view === 'depth' && this.depthTex)) {
      const tex = view === 'normal' ? this.sceneNormalTex : this.depthTex;
      if (tex && this.mapQuad) {
        setBlend(gl, 'normal');
        this.zeroState.reset();
        this.drawMesh(this.mapQuad, tex, this.identity, this.zeroState, { mode: MODE_COLOR, opacity: 1, tint: [1, 1, 1], normalTex: null, layerSpace: false, depth: 0.5, lines: false });
      }
    } else if (view === 'depth') {
      setBlend(gl, 'normal');
      for (const it of this.drawList) if (it.layer && this.visible(it.layer)) this.drawLayer(it.layer, MODE_DEPTH, 1);
    } else {
      const wire = view === 'wireframe';
      const solo = this.settings.soloId !== null;
      const pw = this.particleParams();
      for (const it of this.drawList) {
        if (it.layer) {
          if (this.visible(it.layer)) this.drawColorLayer(it.layer, wire ? 0.3 : 1);
        } else if (it.emitter && !solo && it.emitter.enabled !== false) {
          setBlend(gl, it.emitter.blend as BlendMode);
          this.statAcc.drawCalls += this.particles.draw(it.emitter, pw);
        }
      }
      if (wire) {
        setBlend(gl, 'normal');
        for (const it of this.drawList) if (it.layer && this.visible(it.layer)) {
            const focus = this.settings.wireFocusId;
            this.drawLayer(it.layer, MODE_WIRE, focus === null || focus === it.layer.def.id ? 1 : 0.12, true);
          }
      }
    }
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
    this.postprocess();
  }

  private particleParams() {
    const sc = this.scene!;
    const k = sc.camera.parallaxPx * this.settings.parallaxScale;
    return {
      view: this.viewMat,
      W: sc.width,
      H: sc.height,
      time: this.time,
      loop: sc.seamlessLoop ? sc.loopDuration : 0,
      gust: this.behaviors.gust,
      push: sc.wind.particlePush,
      shiftX: this.behaviors.px * k,
      shiftY: this.behaviors.py * k * 0.6,
    };
  }

  private postprocess() {
    const sc = this.scene!;
    const gl = this.gl;
    const f = this.sceneFbo!, A = this.bloomA!, B = this.bloomB!;
    const bloom = sc.post.bloom;
    gl.bindVertexArray(this.emptyVao);
    gl.activeTexture(gl.TEXTURE0);
    if (bloom.enabled && bloom.intensity > 0) {
      gl.viewport(0, 0, A.w, A.h);
      let p = this.brightProg;
      gl.useProgram(p.program);
      gl.bindFramebuffer(gl.FRAMEBUFFER, A.fbo);
      gl.bindTexture(gl.TEXTURE_2D, f.tex);
      gl.uniform1i(p.u('uTex'), 0);
      gl.uniform2f(p.u('uTexel'), 1 / f.w, 1 / f.h);
      gl.uniform1f(p.u('uThreshold'), bloom.threshold);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      p = this.blurProg;
      gl.useProgram(p.program);
      gl.uniform1i(p.u('uTex'), 0);
      for (let i = 0; i < 2; i++) {
        const r = bloom.radius * (i === 0 ? 1 : 2);
        gl.bindFramebuffer(gl.FRAMEBUFFER, B.fbo);
        gl.bindTexture(gl.TEXTURE_2D, A.tex);
        gl.uniform2f(p.u('uDir'), r / A.w, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.bindFramebuffer(gl.FRAMEBUFFER, A.fbo);
        gl.bindTexture(gl.TEXTURE_2D, B.tex);
        gl.uniform2f(p.u('uDir'), 0, r / A.h);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.ctx.width, this.ctx.height);
    const c = this.compProg;
    gl.useProgram(c.program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, f.tex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, A.tex);
    gl.uniform1i(c.u('uScene'), 0);
    gl.uniform1i(c.u('uBloom'), 1);
    gl.uniform1f(c.u('uBloomI'), bloom.enabled ? bloom.intensity : 0);
    gl.uniform1f(c.u('uVig'), sc.post.vignette);
    gl.uniform1f(c.u('uGrain'), sc.post.grain);
    const loop = sc.seamlessLoop ? sc.loopDuration : 0;
    const gf = Math.floor(this.time * 24);
    gl.uniform1f(c.u('uSeed'), loop > 0 ? posMod(gf, Math.round(loop * 24)) : gf % 4096);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindVertexArray(null);
    this.statAcc.drawCalls++;
  }

  /* ----------------------------------- stats ----------------------------------- */
  private recordStats(cpuMs: number, now: number) {
    const a = this.statAcc;
    a.frames++;
    a.cpu += cpuMs;
    if (now - a.t0 >= 400) {
      const verts = this.layers.reduce((n, l) => n + l.mesh.usedVertices, 0);
      this.onStats?.({
        fps: (a.frames * 1000) / (now - a.t0),
        frameMs: a.cpu / a.frames,
        layers: this.layers.length,
        verts,
        drawCalls: a.drawCalls,
        time: this.time,
      });
      a.frames = 0;
      a.cpu = 0;
      a.t0 = now;
    }
  }

  /* --------------------------- wallpaper integrations --------------------------- */
  private emitSettings() {
    this.onSettings?.({ ...this.settings });
  }

  applyProperty(name: string, value: unknown) {
    const key = name.toLowerCase().replace(/[^a-z]/g, '');
    const num = (v: unknown) => {
      const n = Number(v);
      return Number.isFinite(n) ? n : 1;
    };
    const scale = (v: unknown) => {
      const n = num(v);
      return n > 4 ? n / 100 : n;
    };
    if (key.includes('rim') && key.includes('color')) {
      const parts = String(value).split(/[\s,]+/).map(Number);
      if (parts.length >= 3 && this.scene && parts.every(Number.isFinite)) this.scene.lighting.rimColor = [parts[0], parts[1], parts[2]];
    } else if (key.includes('parallax')) this.settings.parallaxScale = scale(value);
    else if (key.includes('gust')) this.settings.gustScale = scale(value);
    else if (key.includes('wind')) this.settings.windScale = scale(value);
    else if (key.includes('rim')) this.settings.rimScale = scale(value);
    else if (key.includes('fps')) this.settings.fpsCap = Math.max(0, Math.round(num(value)));
    this.emitSettings();
  }

  private installWallpaperHooks() {
    const w = window as unknown as WallpaperWindow;
    w.wallpaperPropertyListener = {
      applyUserProperties: (props) => {
        for (const k of Object.keys(props)) this.applyProperty(k, props[k]?.value);
      },
      applyGeneralProperties: (p) => {
        if (typeof p.fps === 'number') { this.settings.fpsCap = p.fps; this.emitSettings(); }
      },
    };
    w.livelyPropertyListener = (name, value) => this.applyProperty(name, value);
  }

  dispose() {
    this.disposed = true;
    this.stop();
    this.ro.disconnect();
    window.removeEventListener('pointermove', this.onPointer);
    document.removeEventListener('visibilitychange', this.onVisibility);
    this.disposeScene();
    this.particles.dispose();
    this.ctx.deleteFBO(this.sceneFbo);
    this.ctx.deleteFBO(this.bloomA);
    this.ctx.deleteFBO(this.bloomB);
    this.layerProg.dispose();
    this.brightProg.dispose();
    this.blurProg.dispose();
    this.compProg.dispose();
  }
}
