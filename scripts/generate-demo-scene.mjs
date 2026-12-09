// Generates public/scenes/demo-rooftop/ (14 RGBA layers + normal map + scene.json).
// Zero native dependencies: PNGs are encoded with node:zlib.
//   node scripts/generate-demo-scene.mjs
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { generateDemo } from './demo-scene-lib.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const outDir = path.resolve(here, '../public/scenes/demo-rooftop');

const crcTable = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
const crc32 = (buf) => {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = crcTable[(c ^ buf[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
};
const chunk = (type, data) => {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(td));
  return Buffer.concat([len, td, crc]);
};

function encodePNG(w, h, rgba) {
  const stride = w * 4;
  const raw = Buffer.alloc((stride + 1) * h);
  for (let y = 0; y < h; y++) {
    raw[y * (stride + 1)] = 2; // filter: Up
    for (let x = 0; x < stride; x++) {
      const cur = rgba[y * stride + x];
      const up = y > 0 ? rgba[(y - 1) * stride + x] : 0;
      raw[y * (stride + 1) + 1 + x] = (cur - up) & 255;
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw, { level: 9 })),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

const t0 = Date.now();
const { sceneJson, files } = generateDemo((n) => console.log('  rendered', n));
fs.mkdirSync(path.join(outDir, 'maps'), { recursive: true });
for (const f of files) {
  const buf = encodePNG(f.width, f.height, f.rgba);
  fs.writeFileSync(path.join(outDir, f.path), buf);
  console.log(`  wrote ${f.path} (${(buf.length / 1024).toFixed(0)} KB)`);
}
fs.writeFileSync(path.join(outDir, 'scene.json'), JSON.stringify(sceneJson, null, 2));
console.log(`demo-rooftop ready in ${((Date.now() - t0) / 1000).toFixed(1)}s -> ${outDir}`);
