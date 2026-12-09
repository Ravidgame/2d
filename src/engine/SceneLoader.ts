import { makeBehavior, normalizeScene } from '../types/scene';
import type { LayerDef, SceneDef } from '../types/scene';

export interface RawImage {
  width: number;
  height: number;
  data: Uint8Array;
}

export interface LayerImage {
  width: number;
  height: number;
  source: HTMLImageElement | RawImage;
  alpha: Uint8ClampedArray | null;
}

export interface LoadedScene {
  scene: SceneDef;
  images: Map<string, LayerImage>;
  layerNormals: Map<string, LayerImage>;
  normal: LayerImage | null;
  depth: LayerImage | null;
  label: string;
  dispose: () => void;
}

export interface PathFile {
  path: string;
  file: File;
}

/* ------------------------------ asset sources ------------------------------ */
interface AssetSource {
  list(): string[];
  url(path: string): string | null;
  text(path: string): Promise<string | null>;
  dispose(): void;
}

const norm = (p: string) => p.replace(/\\/g, '/').replace(/^\.\//, '').replace(/^\/+/, '').toLowerCase();
const base = (p: string) => norm(p).split('/').pop() ?? '';

class UrlSource implements AssetSource {
  constructor(private root: string, private names: string[] = []) {}
  list() { return this.names; }
  url(path: string) { return `${this.root}/${path}`; }
  async text(path: string) {
    const r = await fetch(`${this.root}/${path}`);
    return r.ok ? r.text() : null;
  }
  dispose() {}
}

class FileSource implements AssetSource {
  private map = new Map<string, File>();
  private byBase = new Map<string, File>();
  private urls = new Map<File, string>();
  private paths: string[] = [];
  constructor(files: PathFile[]) {
    const cleaned = files.map((f) => ({ ...f, path: f.path.replace(/\\/g, '/').replace(/^\/+/, '') }));
    // strip a single shared root folder
    const first = cleaned.map((f) => f.path.split('/')[0]);
    const shared = cleaned.length > 0 && cleaned.every((f) => f.path.includes('/')) && first.every((s) => s === first[0]);
    for (const f of cleaned) {
      const p = shared ? f.path.slice(first[0].length + 1) : f.path;
      this.map.set(norm(p), f.file);
      this.byBase.set(base(p), f.file);
      this.paths.push(p);
    }
  }
  list() { return this.paths; }
  private find(path: string) { return this.map.get(norm(path)) ?? this.byBase.get(base(path)) ?? null; }
  url(path: string) {
    const f = this.find(path);
    if (!f) return null;
    let u = this.urls.get(f);
    if (!u) { u = URL.createObjectURL(f); this.urls.set(f, u); }
    return u;
  }
  async text(path: string) {
    const f = this.find(path);
    return f ? f.text() : null;
  }
  dispose() {
    for (const u of this.urls.values()) URL.revokeObjectURL(u);
    this.urls.clear();
  }
}

/* --------------------------------- images --------------------------------- */
function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image: ${url.slice(0, 120)}`));
    img.src = url;
  });
}

function extractAlpha(img: HTMLImageElement): Uint8ClampedArray {
  const c = document.createElement('canvas');
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const g = c.getContext('2d', { willReadFrequently: true })!;
  g.drawImage(img, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height).data;
  const a = new Uint8ClampedArray(c.width * c.height);
  for (let i = 0; i < a.length; i++) a[i] = d[i * 4 + 3];
  return a;
}

async function toLayerImage(url: string, needAlpha: boolean): Promise<LayerImage> {
  const img = await loadImage(url);
  return { width: img.naturalWidth, height: img.naturalHeight, source: img, alpha: needAlpha ? extractAlpha(img) : null };
}

/* ------------------------------ scene building ------------------------------ */
const IMG_RE = /\.(png|webp|jpe?g)$/i;
const isNormalName = (p: string) => /^normal_map\./i.test(base(p));
const isDepthName = (p: string) => /^depth_map\./i.test(base(p));

async function autoScene(source: AssetSource, name: string): Promise<SceneDef> {
  const imgs = source.list().filter((p) => IMG_RE.test(p) && !isNormalName(p) && !isDepthName(p));
  imgs.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  const layers: LayerDef[] = imgs.map((p, i) => {
    const id = (base(p).replace(/\.[^.]+$/, '').replace(/[^a-z0-9_]+/g, '_') || `layer_${i}`) + (imgs.length > 0 ? '' : '');
    const depth = imgs.length > 1 ? -0.4 + (i / (imgs.length - 1)) : 0;
    return { id, name: base(p).replace(/\.[^.]+$/, ''), src: p, behaviors: [{ ...makeBehavior('parallax'), depth } as never] };
  });
  const n = source.list().find(isNormalName);
  const d = source.list().find(isDepthName);
  return normalizeScene({ name, layers, maps: { normal: n, depth: d } });
}

async function buildLoaded(raw: unknown | null, source: AssetSource, label: string): Promise<LoadedScene> {
  const scene = raw ? normalizeScene(raw) : await autoScene(source, label);
  if (raw && !scene.maps.normal) scene.maps.normal = source.list().find(isNormalName);
  if (raw && !scene.maps.depth) scene.maps.depth = source.list().find(isDepthName);
  const images = new Map<string, LayerImage>();
  const layerNormals = new Map<string, LayerImage>();
  const kept: LayerDef[] = [];
  await Promise.all(
    scene.layers.map(async (l) => {
      const url = source.url(l.src);
      if (!url) { console.warn(`[Kaze2D] missing layer image: ${l.src}`); return; }
      images.set(l.id, await toLayerImage(url, true));
      if (l.normalMap) {
        const nu = source.url(l.normalMap);
        if (nu) layerNormals.set(l.id, await toLayerImage(nu, false));
      }
    }),
  );
  for (const l of scene.layers) if (images.has(l.id)) kept.push(l);
  scene.layers = kept;
  if (kept.length === 0) throw new Error('No layer images could be loaded from this scene.');
  const raw0 = (raw ?? {}) as Record<string, unknown>;
  const first = images.get(kept[0].id)!;
  if (!raw0.width || !raw0.height) { scene.width = first.width; scene.height = first.height; }
  if (!raw0.name) scene.name = label;
  let normal: LayerImage | null = null;
  let depth: LayerImage | null = null;
  if (scene.maps.normal) { const u = source.url(scene.maps.normal); if (u) normal = await toLayerImage(u, false).catch(() => null); }
  if (scene.maps.depth) { const u = source.url(scene.maps.depth); if (u) depth = await toLayerImage(u, false).catch(() => null); }
  return { scene, images, layerNormals, normal, depth, label, dispose: () => source.dispose() };
}

/* --------------------------------- public API --------------------------------- */
export async function loadFromUrl(root: string, label: string): Promise<LoadedScene> {
  const res = await fetch(`${root}/scene.json`);
  if (!res.ok) throw new Error(`scene.json not found at ${root} (${res.status})`);
  const raw = JSON.parse(await res.text());
  return buildLoaded(raw, new UrlSource(root), label);
}

export async function loadFromFiles(files: PathFile[], label = 'Imported scene'): Promise<LoadedScene> {
  if (files.length === 0) throw new Error('No files found.');
  const src = new FileSource(files);
  const jsonPath = src.list().find((p) => base(p) === 'scene.json');
  let raw: unknown | null = null;
  if (jsonPath) {
    try { raw = JSON.parse((await src.text(jsonPath)) ?? 'null'); } catch { throw new Error('scene.json is not valid JSON.'); }
  }
  const hasImages = src.list().some((p) => IMG_RE.test(p));
  if (!hasImages) throw new Error('The dropped folder contains no PNG layers.');
  const first = files[0].path.split('/')[0];
  const label2 = files[0].path.includes('/') ? first : label;
  return buildLoaded(raw, src, label2);
}

/** Browser-side procedural copy of the demo (used when /scenes is not served). */
export async function loadProceduralDemo(): Promise<LoadedScene> {
  const lib = await import('../../scripts/demo-scene-lib.mjs');
  const { sceneJson, files } = lib.generateDemo();
  const scene = normalizeScene(sceneJson);
  const images = new Map<string, LayerImage>();
  const toImg = (f: { width: number; height: number; rgba: Uint8Array }, alpha: boolean): LayerImage => {
    let a: Uint8ClampedArray | null = null;
    if (alpha) {
      a = new Uint8ClampedArray(f.width * f.height);
      for (let i = 0; i < a.length; i++) a[i] = f.rgba[i * 4 + 3];
    }
    return { width: f.width, height: f.height, source: { width: f.width, height: f.height, data: f.rgba }, alpha: a };
  };
  for (const l of scene.layers) {
    const f = files.find((x) => x.path === l.src);
    if (f) images.set(l.id, toImg(f, true));
  }
  const nf = files.find((x) => x.path === scene.maps.normal);
  return { scene, images, layerNormals: new Map(), normal: nf ? toImg(nf, false) : null, depth: null, label: 'demo-rooftop (procedural)', dispose: () => {} };
}

export async function loadDemoScene(): Promise<LoadedScene> {
  try {
    return await loadFromUrl('scenes/demo-rooftop', 'demo-rooftop');
  } catch (e) {
    console.info('[Kaze2D] /scenes/demo-rooftop not available, generating procedurally:', (e as Error).message);
    return loadProceduralDemo();
  }
}

/* -------------------------- drag & drop / folder pickers -------------------------- */
function readAllEntries(reader: FileSystemDirectoryReader): Promise<FileSystemEntry[]> {
  return new Promise((resolve, reject) => {
    const out: FileSystemEntry[] = [];
    const next = () =>
      reader.readEntries((batch) => {
        if (batch.length === 0) resolve(out);
        else { out.push(...batch); next(); }
      }, reject);
    next();
  });
}

async function walkEntry(entry: FileSystemEntry, out: PathFile[]): Promise<void> {
  if (entry.isFile) {
    const file = await new Promise<File>((res, rej) => (entry as FileSystemFileEntry).file(res, rej));
    out.push({ path: entry.fullPath.replace(/^\//, ''), file });
  } else if (entry.isDirectory) {
    const children = await readAllEntries((entry as FileSystemDirectoryEntry).createReader());
    for (const c of children) await walkEntry(c, out);
  }
}

export async function readDataTransfer(dt: DataTransfer): Promise<PathFile[]> {
  const entries: FileSystemEntry[] = [];
  for (const item of Array.from(dt.items)) {
    const e = item.webkitGetAsEntry?.();
    if (e) entries.push(e);
  }
  const out: PathFile[] = [];
  if (entries.length > 0) {
    for (const e of entries) await walkEntry(e, out);
    return out;
  }
  for (const f of Array.from(dt.files)) out.push({ path: (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name, file: f });
  return out;
}

export function filesFromInput(list: FileList): PathFile[] {
  return Array.from(list).map((f) => ({ path: (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name, file: f }));
}

interface DirHandle {
  name: string;
  entries(): AsyncIterable<[string, { kind: 'file' | 'directory'; getFile?: () => Promise<File> } & DirHandle]>;
}

export async function readDirectoryHandle(handle: DirHandle, prefix = ''): Promise<PathFile[]> {
  const out: PathFile[] = [];
  for await (const [name, h] of handle.entries()) {
    if (h.kind === 'file') out.push({ path: `${prefix}${handle.name}/${name}`, file: await h.getFile!() });
    else out.push(...(await readDirectoryHandle(h, `${prefix}${handle.name}/`)));
  }
  return out;
}

export async function pickDirectory(): Promise<PathFile[] | null> {
  const w = window as unknown as { showDirectoryPicker?: () => Promise<DirHandle> };
  if (!w.showDirectoryPicker) return null;
  try {
    return await readDirectoryHandle(await w.showDirectoryPicker());
  } catch (e) {
    return (e as Error).name === 'AbortError' ? [] : null; // null => caller falls back to <input webkitdirectory>
  }
}
