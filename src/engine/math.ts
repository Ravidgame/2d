/** Column-major 3x3 matrices for 2D affine transforms. */
export type Mat3 = Float32Array;

export const mat3 = (): Mat3 => {
  const m = new Float32Array(9);
  m[0] = m[4] = m[8] = 1;
  return m;
};

export function mat3Identity(o: Mat3): Mat3 {
  o.fill(0);
  o[0] = o[4] = o[8] = 1;
  return o;
}

/** out = a * b (b applied first). `out` may alias neither a nor b. */
export function mat3Mul(out: Mat3, a: Mat3, b: Mat3): Mat3 {
  for (let c = 0; c < 3; c++) {
    for (let r = 0; r < 3; r++) {
      out[c * 3 + r] = a[r] * b[c * 3] + a[3 + r] * b[c * 3 + 1] + a[6 + r] * b[c * 3 + 2];
    }
  }
  return out;
}

/** T(p + t) · R(rot) · S(sx, sy) · T(-p) */
export function mat3Pivot(o: Mat3, tx: number, ty: number, rot: number, sx: number, sy: number, px: number, py: number): Mat3 {
  const c = Math.cos(rot);
  const s = Math.sin(rot);
  const a = c * sx;
  const b = s * sx;
  const cc = -s * sy;
  const d = c * sy;
  o[0] = a;
  o[1] = b;
  o[2] = 0;
  o[3] = cc;
  o[4] = d;
  o[5] = 0;
  o[6] = px + tx - (a * px + cc * py);
  o[7] = py + ty - (b * px + d * py);
  o[8] = 1;
  return o;
}

export function mat3Copy(o: Mat3, a: Mat3): Mat3 {
  o.set(a);
  return o;
}
