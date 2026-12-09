/** GLSL ES 3.00 shader sources. */

/* ----------------------------- ArtMesh layers ----------------------------- */
export const LAYER_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
layout(location=0) in vec2 aPos;
layout(location=1) in vec2 aUV;
layout(location=2) in vec2 aFlex; // x: root-pinned flex weight, y: normalised distance from pin line

uniform mat3 uWorld;
uniform mat3 uView;
uniform vec2 uScene;
uniform vec4 uSway;   // amp px, dirX, dirY, secondary amp px
uniform vec2 uWave;   // travelling wave phase, wave number
uniform vec2 uBlink;  // lid close Y (px), amount
uniform vec2 uOffset; // gaze / jelly offset (px)

out vec2 vUV;
out vec2 vScene;
out vec2 vFlex;

void main() {
  vec2 p = aPos;
  float w = aFlex.x;
  float wv = sin(uWave.x - aFlex.y * uWave.y);
  p += uSway.yz * (uSway.x * w + uSway.w * wv * w);
  p.y += (uBlink.x - p.y) * uBlink.y;
  p += uOffset;
  vec3 wp = uWorld * vec3(p, 1.0);
  vec3 cp = uView * vec3(wp.xy, 1.0);
  gl_Position = vec4(cp.xy, 0.0, 1.0);
  vUV = aUV;
  vScene = aPos / uScene;
  vFlex = aFlex;
}
`;

export const LAYER_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUV;
in vec2 vScene;
in vec2 vFlex;

uniform sampler2D uTex;
uniform sampler2D uNormal;
uniform int uMode;       // 0 colour, 1 stencil mask, 2 wireframe, 3 depth tint
uniform float uOpacity;
uniform vec3 uTint;
uniform vec2 uScroll;
uniform vec3 uShimmer;   // amp, density, phase
uniform vec2 uFeather;
uniform float uBright;
uniform vec4 uEmit;      // rgb, amount
uniform vec4 uLight;     // enabled, angle rad, rim intensity, rim power
uniform vec3 uRimColor;
uniform vec2 uKey;       // key intensity, normal map in layer-uv space
uniform float uDepth;

out vec4 outColor;

void main() {
  if (uMode == 2) {
    vec3 c = mix(vec3(0.22, 0.74, 0.97), vec3(1.0, 0.55, 0.18), vFlex.x);
    outColor = vec4(c * 0.9, 0.9) * uOpacity;
    return;
  }
  vec2 uv = vUV + uScroll;
  uv += uShimmer.x * vec2(sin(uv.y * uShimmer.y * 6.2831853 + uShimmer.z),
                          0.6 * cos(uv.x * uShimmer.y * 4.3982297 + uShimmer.z * 2.0));
  vec4 c = texture(uTex, uv); // premultiplied
  float f = 1.0;
  if (uFeather.x > 0.0) f *= smoothstep(0.0, uFeather.x, vUV.x) * smoothstep(0.0, uFeather.x, 1.0 - vUV.x);
  if (uFeather.y > 0.0) f *= smoothstep(0.0, uFeather.y, vUV.y) * smoothstep(0.0, uFeather.y, 1.0 - vUV.y);
  c *= f;
  if (uMode == 1) {
    if (c.a < 0.5) discard;
    outColor = vec4(0.0);
    return;
  }
  if (uMode == 3) {
    outColor = vec4(vec3(uDepth) * c.a, c.a);
    return;
  }
  if (uLight.x > 0.5) {
    vec2 nuv = uKey.y > 0.5 ? vUV : vScene;
    vec3 n = texture(uNormal, nuv).xyz * 2.0 - 1.0;
    n.z = sqrt(max(0.0, 1.0 - dot(n.xy, n.xy)));
    vec2 L = vec2(cos(uLight.y), sin(uLight.y));
    float edge = clamp(1.0 - n.z, 0.0, 1.0);
    float facing = dot(normalize(n.xy + vec2(1e-5)), L);
    float rim = pow(edge, uLight.w) * smoothstep(-0.2, 0.7, facing) * uLight.z;
    vec3 L3 = normalize(vec3(L * 0.8, 0.6));
    float lam = dot(n, L3) - L3.z;
    c.rgb *= max(0.3, 1.0 + uKey.x * lam);
    c.rgb += uRimColor * rim * c.a; // masked by premultiplied alpha
  }
  c.rgb *= uTint * uBright;
  c.rgb += uEmit.rgb * uEmit.a * c.a;
  outColor = c * uOpacity;
}
`;

/* -------------------------------- particles -------------------------------- */
export const PARTICLE_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
layout(location=0) in vec2 aCorner;
layout(location=1) in vec4 aA; // x, y, size, speedVar
layout(location=2) in vec4 aB; // phase, wobble, rot, twinkle

uniform mat3 uView;
uniform vec2 uScene;
uniform float uTime;
uniform float uLife;
uniform vec2 uVel;
uniform vec2 uSize;
uniform float uGust;
uniform float uWobFreq;
uniform float uWobAmp;
uniform float uTwFreq;
uniform float uStretch;
uniform int uType;
uniform vec2 uShift;

out vec2 vC;
out float vAlpha;

void main() {
  float age = fract(aB.x + uTime / uLife);
  float travel = age * uLife * aA.w;
  vec2 p = aA.xy * uScene + uVel * travel;
  p.x += uGust * (0.35 + 0.65 * aA.w) * (0.25 + age);
  p += uShift;
  float wa = uWobFreq * uTime + aB.y * 6.2831853;
  p += uWobAmp * vec2(sin(wa), cos(wa)) * (0.4 + 0.6 * aB.y);

  float tw = uTwFreq > 0.0 ? 0.65 + 0.35 * sin(uTwFreq * uTime + aB.w * 6.2831853) : 1.0;
  vAlpha = smoothstep(0.0, 0.12, age) * (1.0 - smoothstep(0.75, 1.0, age)) * tw;

  float s = mix(uSize.x, uSize.y, aA.z);
  vec2 ax = vec2(1.0, 0.0);
  vec2 sz = vec2(s);
  if (uType == 1) {
    ax = normalize(uVel + vec2(uGust * 0.04, 0.0));
    sz = vec2(s * uStretch, s);
  } else {
    float r = aB.z * 6.2831853 + (uType == 3 ? 1.4 * sin(wa) : 0.0);
    ax = vec2(cos(r), sin(r));
    if (uType == 3) sz = vec2(s, s * 0.55);
  }
  vec2 ay = vec2(-ax.y, ax.x);
  vec2 q = p + ax * aCorner.x * sz.x + ay * aCorner.y * sz.y;
  gl_Position = vec4((uView * vec3(q, 1.0)).xy, 0.0, 1.0);
  vC = aCorner;
}
`;

export const PARTICLE_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vC;
in float vAlpha;
uniform int uType;
uniform vec3 uColor;
uniform float uOpacity;
uniform float uSoft;
out vec4 outColor;

void main() {
  float d = length(vC);
  float a;
  if (uType == 0) a = pow(clamp(1.0 - d, 0.0, 1.0), 1.0 + uSoft * 1.5);
  else if (uType == 1) a = smoothstep(1.0, 0.0, abs(vC.y)) * smoothstep(1.0, 0.6, abs(vC.x)) * (0.3 + 0.7 * (vC.x * 0.5 + 0.5));
  else if (uType == 2) a = smoothstep(1.0, 0.55, d);
  else if (uType == 3) a = smoothstep(1.0, 0.8, d) * (0.75 + 0.25 * vC.x);
  else a = pow(clamp(1.0 - d, 0.0, 1.0), 1.5) + 0.8 * smoothstep(0.3, 0.0, d);
  a = clamp(a, 0.0, 1.0) * vAlpha * uOpacity;
  vec3 col = uColor;
  if (uType == 3) col *= 0.85 + 0.3 * vC.x;
  outColor = vec4(col * a, a);
}
`;

/* -------------------------------- post-fx -------------------------------- */
export const FULLSCREEN_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
out vec2 vUV;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUV = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

export const BRIGHT_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUV;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uThreshold;
out vec4 outColor;
void main() {
  vec3 s = texture(uTex, vUV + uTexel * vec2(-1.0, -1.0)).rgb
         + texture(uTex, vUV + uTexel * vec2( 1.0, -1.0)).rgb
         + texture(uTex, vUV + uTexel * vec2(-1.0,  1.0)).rgb
         + texture(uTex, vUV + uTexel * vec2( 1.0,  1.0)).rgb;
  s *= 0.25;
  float l = dot(s, vec3(0.2126, 0.7152, 0.0722));
  float k = clamp((l - uThreshold) / max(1.0 - uThreshold, 0.001), 0.0, 1.0);
  outColor = vec4(s * k, 1.0);
}
`;

export const BLUR_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUV;
uniform sampler2D uTex;
uniform vec2 uDir;
out vec4 outColor;
void main() {
  float w[5] = float[5](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
  vec3 r = texture(uTex, vUV).rgb * w[0];
  for (int i = 1; i < 5; i++) {
    r += texture(uTex, vUV + uDir * float(i)).rgb * w[i];
    r += texture(uTex, vUV - uDir * float(i)).rgb * w[i];
  }
  outColor = vec4(r, 1.0);
}
`;

export const COMPOSITE_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUV;
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform float uBloomI;
uniform float uVig;
uniform float uGrain;
uniform float uSeed;
out vec4 outColor;
float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
void main() {
  vec3 c = texture(uScene, vUV).rgb;
  c += texture(uBloom, vUV).rgb * uBloomI;
  vec2 q = vUV - 0.5;
  float v = 1.0 - uVig * smoothstep(0.3, 0.85, length(q * vec2(1.25, 1.0)) * 1.25);
  c *= v;
  float g = hash12(gl_FragCoord.xy + vec2(uSeed * 17.0, uSeed * 31.0)) - 0.5;
  c += g * uGrain;
  outColor = vec4(c, 1.0);
}
`;
