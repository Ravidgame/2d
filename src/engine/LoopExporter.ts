import type { KazeEngine } from './KazeEngine';

export interface RecordOptions {
  fps?: number;
  onProgress?: (p: number) => void;
  signal?: AbortSignal;
}

function pickMime(): string {
  const cands = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
  return cands.find((m) => typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(m)) ?? 'video/webm';
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/**
 * Deterministic frame-stepped seamless loop recorder.
 * Frame i is rendered at exactly t = i / fps for N = loopDuration * fps frames,
 * after pre-rolling the springs into their periodic steady state, so frame N
 * would be identical to frame 0. Frames are pushed to MediaRecorder with
 * requestFrame() and paced at wall-clock fps so the WebM timeline is exact.
 */
export async function recordSeamlessLoop(engine: KazeEngine, opts: RecordOptions = {}): Promise<Blob> {
  const scene = engine.scene;
  if (!scene) throw new Error('No scene loaded.');
  if (typeof MediaRecorder === 'undefined') throw new Error('MediaRecorder is not supported in this browser.');
  const fps = opts.fps ?? 60;
  const duration = scene.loopDuration;
  const frames = Math.round(duration * fps);
  const canvas = engine.canvas;
  const prevFit = canvas.style.objectFit;
  const size = { w: scene.width, h: scene.height };

  return engine.withDeterministic(size, async () => {
    canvas.style.objectFit = 'contain';
    const stream = canvas.captureStream(0);
    const track = stream.getVideoTracks()[0] as MediaStreamTrack & { requestFrame?: () => void };
    const recorder = new MediaRecorder(stream, {
      mimeType: pickMime(),
      videoBitsPerSecond: Math.round(Math.min(40e6, size.w * size.h * fps * 0.18)),
    });
    const chunks: Blob[] = [];
    recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    const done = new Promise<Blob>((resolve) => {
      recorder.onstop = () => resolve(new Blob(chunks, { type: 'video/webm' }));
    });

    engine.preroll(0, 6, fps);
    recorder.start(250);
    const t0 = performance.now();
    try {
      for (let i = 0; i < frames; i++) {
        if (opts.signal?.aborted) throw new DOMException('Recording cancelled', 'AbortError');
        const wait = t0 + (i * 1000) / fps - performance.now();
        if (wait > 1) await new Promise((r) => setTimeout(r, wait));
        engine.renderAt(i / fps, 1 / fps);
        track.requestFrame?.();
        if (i % 15 === 0) opts.onProgress?.(i / frames);
      }
      await new Promise((r) => setTimeout(r, 1000 / fps + 30));
      opts.onProgress?.(1);
    } finally {
      if (recorder.state !== 'inactive') recorder.stop();
      stream.getTracks().forEach((t) => t.stop());
      canvas.style.objectFit = prevFit;
    }
    return done;
  });
}
