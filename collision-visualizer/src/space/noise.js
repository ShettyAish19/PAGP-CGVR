/* Value noise. The JS version shapes the asteroid meshes; the GLSL version paints nebula and planets. */
const h3 = (x, y, z) => {
  let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(z, 1440662683)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
const sm = (t) => t * t * (3 - 2 * t), mix = (a, b, t) => a + (b - a) * t;

export function noise3(x, y, z) {
  const X = Math.floor(x), Y = Math.floor(y), Z = Math.floor(z), u = sm(x - X), v = sm(y - Y);
  const layer = (k) => mix(mix(h3(X, Y, k), h3(X + 1, Y, k), u), mix(h3(X, Y + 1, k), h3(X + 1, Y + 1, k), u), v);
  return mix(layer(Z), layer(Z + 1), sm(z - Z));
}
export function fbm3(x, y, z, oct = 4) {
  let s = 0, a = 0.5;
  for (let i = 0; i < oct; i++) { s += a * noise3(x, y, z); x *= 2; y *= 2; z *= 2; a *= 0.5; }
  return s;
}
/** 2-D noise that repeats every `p` lattice cells, so the texture tiles without seams. */
export function tileNoise(x, y, p, seed) {
  const X = Math.floor(x), Y = Math.floor(y), u = sm(x - X), v = sm(y - Y), m = (a) => ((a % p) + p) % p;
  return mix(mix(h3(m(X), m(Y), seed), h3(m(X + 1), m(Y), seed), u),
    mix(h3(m(X), m(Y + 1), seed), h3(m(X + 1), m(Y + 1), seed), u), v);
}
/** Seeded random generator, so every run builds the same rocks. */
export function mulberry(a) {
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const GLSL_NOISE = /* glsl */ `
float nhash(vec3 p){ p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x){ vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(nhash(i), nhash(i + vec3(1,0,0)), f.x), mix(nhash(i + vec3(0,1,0)), nhash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(nhash(i + vec3(0,0,1)), nhash(i + vec3(1,0,1)), f.x), mix(nhash(i + vec3(0,1,1)), nhash(i + vec3(1,1,1)), f.x), f.y), f.z); }
float fbm(vec3 p){ float s = 0.0, a = 0.5; for (int i = 0; i < 5; i++) { s += a * noise(p); p = p * 2.03 + 7.1; a *= 0.5; } return s; }`;
