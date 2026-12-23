import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { LIGHTING } from '../sphereShader.js';
import { SHADOW_GLSL } from './shadow.js';
import { noise3, fbm3, tileNoise, mulberry } from './noise.js';

/* =====================================================================
   ASTEROIDS: procedural meshes, GLSL material, view culling and LOD
   - 5 shapes x 4 levels of detail = 20 instanced meshes (max 20 draw calls)
   - Grid culling: the same 16-unit cells as the collision grid are tested
     against the view frustum, so a whole cell is rejected in one test.
   - Occlusion: rocks inside the cone hidden by the planet are skipped.
   - LOD: the mesh is chosen from the projected radius in pixels.
   Culling only affects DRAWING. Every rock is still simulated.
   ===================================================================== */
const LOD_DETAIL = [7, 4, 2, 1], LOD_PX = [42, 16, 6], SHAPES = 5;
export const OUTSIDE = 4, HIDDEN = 5;                       // state[] values above the LOD numbers 0..3

function rockGeometry(seed, detail) {
  let g = new THREE.IcosahedronGeometry(1, detail);
  g.deleteAttribute('normal'); g.deleteAttribute('uv');
  g = mergeVertices(g, 1e-4);
  const rnd = mulberry(seed * 977 + 5), p = g.attributes.position, v = new THREE.Vector3(), s = seed * 13.7;
  const stretch = new THREE.Vector3(0.75 + rnd() * 0.3, 0.7 + rnd() * 0.3, 0.8 + rnd() * 0.3);
  const craters = Array.from({ length: 9 }, () => ({
    d: new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize(), r: 0.22 + rnd() * 0.42 }));
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).normalize();
    let r = 0.78 + 0.5 * fbm3(v.x * 1.7 + s, v.y * 1.7, v.z * 1.7) + 0.1 * noise3(v.x * 6 + s, v.y * 6, v.z * 6);
    for (const c of craters) {
      const t = Math.acos(THREE.MathUtils.clamp(v.dot(c.d), -1, 1)) / c.r;   // 0 centre .. 1 rim
      if (t < 1) r -= c.r * 0.34 * (1 - t * t);
      else if (t < 1.35) r += c.r * 0.12 * (1 - (t - 1) / 0.35);
    }
    v.multiplyScalar(r).multiply(stretch);
    p.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeBoundingBox(); g.boundingBox.getCenter(v); g.translate(-v.x, -v.y, -v.z);
  let far = 0;
  for (let i = 0; i < p.count; i++) far = Math.max(far, v.fromBufferAttribute(p, i).length());
  g.scale(1.05 / far, 1.05 / far, 1.05 / far);              // fits the bounding-sphere collider
  g.computeVertexNormals();
  return g;
}
export const casterGeometry = () => rockGeometry(2, 1).scale(0.88, 0.88, 0.88);

/** Tiling surface texture: RG = height slope (bump mapping), B = height, A = cracks. */
function rockTexture(size = 512) {
  const H = new Float32Array(size * size), crack = new Float32Array(size * size);
  const data = new Uint8Array(size * size * 4), rnd = mulberry(42);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    let h = 0, a = 0.5;
    for (let o = 0, p = 6; o < 6; o++, p *= 2) { h += a * tileNoise(x / size * p, y / size * p, p, o); a *= 0.55; }
    const n = tileNoise(x / size * 7, y / size * 7, 7, 91) * 0.65 + tileNoise(x / size * 21, y / size * 21, 21, 92) * 0.35;
    crack[y * size + x] = (1 - Math.min(1, Math.abs(n - 0.5) * 2)) ** 10;
    H[y * size + x] = h;
  }
  for (let c = 0; c < 70; c++) {                            // small craters
    const cx = rnd() * size, cy = rnd() * size, r = 5 + 26 * rnd() ** 3, R = Math.ceil(r * 1.4);
    for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
      const t = Math.hypot(dx, dy) / r;
      if (t > 1.4) continue;
      const i = ((Math.floor(cy + dy) + size) % size) * size + (Math.floor(cx + dx) + size) % size;
      H[i] += t < 1 ? -0.16 * (1 - t * t) : 0.06 * (1 - (t - 1) / 0.4);
    }
  }
  const at = (x, y) => H[((y + size) % size) * size + (x + size) % size];
  const b = (v) => Math.max(0, Math.min(255, v * 255));
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const k = (y * size + x) * 4;
    data[k] = b(0.5 + 3 * (at(x + 1, y) - at(x - 1, y)));
    data[k + 1] = b(0.5 + 3 * (at(x, y + 1) - at(x, y - 1)));
    data[k + 2] = b(at(x, y)); data[k + 3] = b(crack[y * size + x]);
  }
  const t = new THREE.DataTexture(data, size, size);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true; t.anisotropy = 4; t.needsUpdate = true;
  return t;
}

const VERT = /* glsl */ `
uniform int uModel;
attribute vec4 aData;                    // x = impact heat, y = texture offset, z = LOD
varying vec3 vPosW, vNormalW, vObj, vNObj, vColor, vGouraud;
varying vec4 vData;
varying mat3 vRot;
${LIGHTING}
void main() {
  vec4 world = modelMatrix * instanceMatrix * vec4(position, 1.0);
  mat3 R = mat3(instanceMatrix);
  R = mat3(normalize(R[0]), normalize(R[1]), normalize(R[2]));      // rotation without the scale
  vRot = R; vObj = position; vNObj = normal; vData = aData; vPosW = world.xyz;
  vNormalW = normalize(R * normal);
  vColor = vec3(1.0);
#ifdef USE_INSTANCING_COLOR
  vColor = instanceColor;
#endif
  vGouraud = vec3(0.0);
  if (uModel == 1) vGouraud = illuminate(vNormalW, normalize(cameraPosition - world.xyz), vColor, false);
  gl_Position = projectionMatrix * viewMatrix * world;              // P * V * M * vertex
}`;

const FRAG = /* glsl */ `
precision highp float;
uniform int uModel; uniform float uOpacity, uLodView; uniform sampler2D uRock;
varying vec3 vPosW, vNormalW, vObj, vNObj, vColor, vGouraud;
varying vec4 vData;
varying mat3 vRot;
${LIGHTING}
${SHADOW_GLSL}
void main() {
  vec3 V = normalize(cameraPosition - vPosW), Ng = normalize(vNormalW), No = normalize(vNObj);
  // Triplanar mapping: project the texture along x, y and z, blend by the normal (no UV seams).
  vec3 w = pow(abs(No), vec3(4.0)); w /= w.x + w.y + w.z;
  vec3 p = vObj * 0.55 + vData.y;
  vec4 tx = texture2D(uRock, p.zy), ty = texture2D(uRock, p.xz), tz = texture2D(uRock, p.xy);
  vec4 t = tx * w.x + ty * w.y + tz * w.z;
  // Bump mapping: tilt the normal by the slope of the height texture.
  vec3 g = w.x * vec3(0.0, tx.g - 0.5, tx.r - 0.5) + w.y * vec3(ty.r - 0.5, 0.0, ty.g - 0.5) + w.z * vec3(tz.r - 0.5, tz.g - 0.5, 0.0);
  g -= dot(g, No) * No;
  vec3 N = normalize(vRot * (No - 1.5 * g));
  float relief = 0.35 + 1.35 * smoothstep(0.15, 0.8, t.b);
  vec3 C = vColor * relief;
  if (uLodView > 0.5) C = (vData.z < 0.5 ? vec3(0.25, 1.0, 0.4) : vData.z < 1.5 ? vec3(1.0, 0.8, 0.12)
                         : vData.z < 2.5 ? vec3(1.0, 0.35, 0.06) : vec3(0.9, 0.08, 0.25)) * (0.22 + 0.22 * relief);
  float sh = shadowAt(vPosW, Ng);
  vec3 col;
  if (uModel == 0) {
    vec3 Nf = normalize(cross(dFdx(vPosW), dFdy(vPosW)));
    if (dot(Nf, V) < 0.0) Nf = -Nf;
    col = illuminate(Nf, V, C, false);
  } else if (uModel == 1) col = vGouraud * relief;
  else if (uModel == 2) col = illuminate(N, V, C, false);
  else if (uModel == 3) col = illuminate(N, V, C, true);
  else if (uModel == 4) {
    float d = max(dot(N, normalize(uLightDir)), 0.0);
    d = d > 0.75 ? 1.0 : d > 0.4 ? 0.65 : d > 0.12 ? 0.4 : 0.2;
    col = C * d; if (dot(Ng, V) < 0.25) col *= 0.1;
  } else col = N * 0.5 + 0.5;
  if (uModel < 5) {                      // shadow removes direct light, ambient stays
    vec3 amb = uKa * C;
    col = amb * vec3(0.45, 0.6, 0.95) + max(col - amb, vec3(0.0)) * 1.25 * sh;
  }
  // Impact heat: molten cracks and a hot rim, bright enough (HDR) to bloom.
  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  col += vData.x * (t.a * vec3(4.0, 0.75, 0.08) + rim * vec3(0.8, 0.16, 0.03) + vec3(0.1, 0.012, 0.0));
  gl_FragColor = vec4(col, uOpacity);
  #include <colorspace_fragment>
}`;

const upload = (attr, count) => { attr.clearUpdateRanges(); attr.addUpdateRange(0, count * attr.itemSize); attr.needsUpdate = true; };

export function createRocks(scene, lightUniforms, shadow, max) {
  const material = new THREE.ShaderMaterial({
    uniforms: { ...lightUniforms, ...shadow.uniforms, uRock: { value: rockTexture() }, uLodView: { value: 0 } },
    vertexShader: VERT, fragmentShader: FRAG });
  const group = new THREE.Group(); scene.add(group);
  const buckets = [], tris = LOD_DETAIL.map((d) => 20 * (d + 1) ** 2);
  for (let s = 0; s < SHAPES; s++) for (let l = 0; l < 4; l++) {
    const geom = rockGeometry(s + 1, LOD_DETAIL[l]);
    const data = new THREE.InstancedBufferAttribute(new Float32Array(max * 4), 4).setUsage(THREE.DynamicDrawUsage);
    geom.setAttribute('aData', data);
    const mesh = new THREE.InstancedMesh(geom, material, max);
    mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(max * 3), 3).setUsage(THREE.DynamicDrawUsage);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false; mesh.renderOrder = 1;      // culling is done below, per rock
    group.add(mesh); buckets.push({ mesh, data, n: 0 });
  }
  // Fixed look of each rock: colour, spin axis, spin speed, texture offset
  const rnd = mulberry(7), c = new THREE.Color(), v = new THREE.Vector3();
  const base = new Float32Array(max * 3), axis = new Float32Array(max * 3), spin = new Float32Array(max), seed = new Float32Array(max);
  for (let i = 0; i < max; i++) {
    const red = rnd() < 0.2;
    c.setHSL(red ? 0.03 : 0.07 + rnd() * 0.04, red ? 0.34 : 0.08 + rnd() * 0.22, 0.17 + rnd() * 0.17).toArray(base, i * 3);
    v.set(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize().toArray(axis, i * 3);
    spin[i] = (rnd() - 0.5) * 1.6; seed[i] = rnd() * 10;
  }
  const state = new Uint8Array(max), visible = new Int32Array(max), next = new Int32Array(max);
  const frustum = new THREE.Frustum(), pv = new THREE.Matrix4(), box = new THREE.Box3(), sph = new THREE.Sphere();
  const stats = { drawn: 0, culled: 0, hidden: 0, cells: 0, cellsCulled: 0, tris: 0, fullTris: 0, lod: [0, 0, 0, 0], ms: 0 };

  /** S = simulation-to-world scale; occluder = radius of an opaque planet at the origin (0 = none). */
  function update({ N, px, py, pz, scale, heat, colors, S, cell, time, camera, viewH, cull, lod, occluder }) {
    const t0 = performance.now(), M = shadow.rocks.instanceMatrix.array;
    let rMax = 0;
    for (let i = 0; i < N; i++) {                          // model matrix = T * R(axis, angle) * S
      const a = time * spin[i] + seed[i] * 7, cs = Math.cos(a), sn = Math.sin(a), o = 1 - cs, r = scale[i] * S, k = i * 16;
      const x = axis[i * 3], y = axis[i * 3 + 1], z = axis[i * 3 + 2];
      M[k] = (cs + x * x * o) * r; M[k + 1] = (y * x * o + z * sn) * r; M[k + 2] = (z * x * o - y * sn) * r;
      M[k + 4] = (x * y * o - z * sn) * r; M[k + 5] = (cs + y * y * o) * r; M[k + 6] = (z * y * o + x * sn) * r;
      M[k + 8] = (x * z * o + y * sn) * r; M[k + 9] = (y * z * o - x * sn) * r; M[k + 10] = (cs + z * z * o) * r;
      M[k + 12] = px[i] * S; M[k + 13] = py[i] * S; M[k + 14] = pz[i] * S; M[k + 15] = 1;
      if (scale[i] > rMax) rMax = scale[i];
    }
    shadow.rocks.count = N; upload(shadow.rocks.instanceMatrix, N);

    // 1. Bin rocks into grid cells (linked list per cell)
    const cells = new Map();
    for (let i = 0; i < N; i++) {
      const k = ((Math.floor(px[i] / cell) + 64) * 128 + Math.floor(py[i] / cell) + 64) * 128 + Math.floor(pz[i] / cell) + 64;
      const h = cells.get(k); next[i] = h === undefined ? -1 : h; cells.set(k, i);
    }
    Object.assign(stats, { drawn: 0, culled: 0, hidden: 0, cells: cells.size, cellsCulled: 0, tris: 0 });
    stats.lod.fill(0);
    for (const b of buckets) b.n = 0;

    // 2. View-frustum culling: cell first, then the rocks in the cells that survive
    camera.updateMatrixWorld();
    frustum.setFromProjectionMatrix(pv.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    const m = rMax * 1.1;
    let nVis = 0;
    for (const [k, head] of cells) {
      if (cull) {
        const x = Math.floor(k / 16384) - 64, y = Math.floor(k / 128) % 128 - 64, z = k % 128 - 64;
        box.min.set(x * cell - m, y * cell - m, z * cell - m).multiplyScalar(S);
        box.max.set((x + 1) * cell + m, (y + 1) * cell + m, (z + 1) * cell + m).multiplyScalar(S);
        if (!frustum.intersectsBox(box)) {
          stats.cellsCulled++;
          for (let i = head; i >= 0; i = next[i]) { state[i] = OUTSIDE; stats.culled++; }
          continue;
        }
      }
      for (let i = head; i >= 0; i = next[i]) {
        if (cull) {
          sph.center.set(px[i] * S, py[i] * S, pz[i] * S); sph.radius = scale[i] * S * 1.1;
          if (!frustum.intersectsSphere(sph)) { state[i] = OUTSIDE; stats.culled++; continue; }
        }
        visible[nVis++] = i;
      }
    }

    // 3. Occlusion by the planet + 4. level of detail
    const cam = camera.position, persp = camera.isPerspectiveCamera, P11 = camera.projectionMatrix.elements[5];
    const oD = cam.length(), occ = cull && persp && occluder > 0 && oD > occluder;
    const oAng = occ ? Math.asin(occluder / oD) : 0, horizon = occ ? Math.sqrt(oD * oD - occluder * occluder) : 0;
    for (let n = 0; n < nVis; n++) {
      const i = visible[n], dx = px[i] * S - cam.x, dy = py[i] * S - cam.y, dz = pz[i] * S - cam.z;
      const d = Math.hypot(dx, dy, dz) || 1e-6, r = scale[i] * S;
      if (occ && d - r > horizon && d > r * 1.1) {
        const cosA = -(dx * cam.x + dy * cam.y + dz * cam.z) / (d * oD);
        if (Math.acos(THREE.MathUtils.clamp(cosA, -1, 1)) + Math.asin(r * 1.1 / d) < oAng) { state[i] = HIDDEN; stats.hidden++; continue; }
      }
      const pixels = r * P11 * viewH * 0.5 / (persp ? d : 1);      // projected radius
      const l = !lod ? 0 : pixels > LOD_PX[0] ? 0 : pixels > LOD_PX[1] ? 1 : pixels > LOD_PX[2] ? 2 : 3;
      state[i] = l; stats.lod[l]++; stats.drawn++; stats.tris += tris[l];
      const b = buckets[(i % SHAPES) * 4 + l], j = b.n++;
      const ma = b.mesh.instanceMatrix.array, co = b.mesh.instanceColor.array, da = b.data.array;
      for (let e = 0; e < 16; e++) ma[j * 16 + e] = M[i * 16 + e];
      for (let e = 0; e < 3; e++) co[j * 3 + e] = colors[i * 3 + e];
      da[j * 4] = heat[i]; da[j * 4 + 1] = seed[i]; da[j * 4 + 2] = l;
    }
    for (const b of buckets) {
      b.mesh.visible = b.n > 0; b.mesh.count = b.n;
      if (b.n) { upload(b.mesh.instanceMatrix, b.n); upload(b.mesh.instanceColor, b.n); upload(b.data, b.n); }
    }
    stats.fullTris = N * tris[0]; stats.ms = performance.now() - t0;
  }
  return { group, material, base, state, stats, update };
}
