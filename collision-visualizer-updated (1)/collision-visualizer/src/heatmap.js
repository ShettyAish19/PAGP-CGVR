import * as THREE from 'three';

/* =====================================================================
   CELL OCCUPANCY HEATMAP
   One colour map is shared by: the GLSL fragment shader, sphere tinting,
   the legend, the histogram and the 2D layer map, so every view agrees.
   low occupancy = cool (deep blue)  ->  high occupancy = warm (red)
   ===================================================================== */
export const HEAT_STOPS = [
  [0.00, [0.10, 0.16, 0.55]],   // deep blue   (very low)
  [0.20, [0.12, 0.45, 0.90]],   // blue
  [0.40, [0.10, 0.78, 0.80]],   // cyan
  [0.60, [0.55, 0.88, 0.30]],   // green
  [0.80, [1.00, 0.76, 0.12]],   // amber
  [1.00, [0.93, 0.15, 0.10]],   // red         (very high)
];

export function heatColor(t, out = new THREE.Color()) {
  t = Math.min(1, Math.max(0, t));
  for (let i = 1; i < HEAT_STOPS.length; i++) {
    if (t <= HEAT_STOPS[i][0]) {
      const [t0, a] = HEAT_STOPS[i - 1], [t1, b] = HEAT_STOPS[i], f = (t - t0) / (t1 - t0);
      return out.setRGB(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f);
    }
  }
  const l = HEAT_STOPS[HEAT_STOPS.length - 1][1];
  return out.setRGB(l[0], l[1], l[2]);
}
const css = (c) => `rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)})`;
const _tmp = new THREE.Color();
export function heatCSS(t) {
  heatColor(t, _tmp);
  return `rgb(${Math.round(_tmp.r * 255)},${Math.round(_tmp.g * 255)},${Math.round(_tmp.b * 255)})`;
}
export const HEAT_GRADIENT_CSS =
  `linear-gradient(90deg, ${HEAT_STOPS.map(([t, c]) => `${css(c)} ${t * 100}%`).join(', ')})`;

// GLSL version of the same colour map, generated from HEAT_STOPS
const glslHeat = (() => {
  const v = (c) => `vec3(${c.map((x) => x.toFixed(3)).join(',')})`;
  let s = 'vec3 heat(float t){ t = clamp(t, 0.0, 1.0);\n';
  for (let i = 1; i < HEAT_STOPS.length; i++) {
    const [t0, a] = HEAT_STOPS[i - 1], [t1, b] = HEAT_STOPS[i];
    s += `  if (t <= ${t1.toFixed(3)}) return mix(${v(a)}, ${v(b)}, (t - ${t0.toFixed(3)}) / ${(t1 - t0).toFixed(3)});\n`;
  }
  return s + `  return ${v(HEAT_STOPS[HEAT_STOPS.length - 1][1])};\n}`;
})();

const VERT = /* glsl */ `
attribute float aOcc;            // spheres in this cell (per instance)
varying vec3 vLocal;
varying float vOcc;
void main() {
  vLocal = position;             // -0.5 .. 0.5 inside the unit cube
  vOcc = aOcc;
  gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
}`;

const FRAG = /* glsl */ `
precision highp float;
uniform float uMax;              // occupancy mapped to the hottest colour
uniform float uOpacity;          // fill opacity
varying vec3 vLocal;
varying float vOcc;
${glslHeat}
void main() {
  float t = clamp(vOcc / uMax, 0.0, 1.0);
  vec3 c = heat(t);
  vec3 a = abs(vLocal) * 2.0;                        // 0 centre .. 1 face
  float ex = smoothstep(0.86, 0.98, a.x), ey = smoothstep(0.86, 0.98, a.y), ez = smoothstep(0.86, 0.98, a.z);
  float edge = max(ex * ey, max(ey * ez, ex * ez));   // only where two faces meet = cube edges
  float fill = uOpacity * (0.20 + 1.30 * t);          // empty-ish cells fade back, busy cells stand out
  vec3 col = mix(c, min(c * 1.25 + 0.12, vec3(1.0)), edge);
  gl_FragColor = vec4(col, mix(fill, 0.25 + 0.6 * t, edge));
}`;

export function createHeatLayer(scene, { maxCells = 12000 } = {}) {
  const geom = new THREE.BoxGeometry(1, 1, 1);
  const occ = new THREE.InstancedBufferAttribute(new Float32Array(maxCells), 1);
  occ.setUsage(THREE.DynamicDrawUsage);
  geom.setAttribute('aOcc', occ);
  const mat = new THREE.ShaderMaterial({
    uniforms: { uMax: { value: 64 }, uOpacity: { value: 0.28 } },
    vertexShader: VERT, fragmentShader: FRAG,
    transparent: true, depthWrite: false, side: THREE.FrontSide,
  });
  const mesh = new THREE.InstancedMesh(geom, mat, maxCells);
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.frustumCulled = false; mesh.count = 0; mesh.renderOrder = 2;
  scene.add(mesh);

  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), s = new THREE.Vector3();
  return {
    mesh,
    /** cells: Map(key -> {x,y,z,n}); layerY: cell-y index to show or null for all layers */
    update(cells, { cellWorld, scaleMax, opacity, layerY, visible }) {
      mesh.visible = visible;
      mat.uniforms.uMax.value = Math.max(1, scaleMax);
      mat.uniforms.uOpacity.value = opacity;
      if (!visible) return;
      let k = 0;
      const size = cellWorld * 0.94;                  // small gap so neighbouring cells stay distinguishable
      s.set(size, size, size);
      for (const c of cells.values()) {
        if (k >= maxCells) break;
        if (layerY !== null && c.y !== layerY) continue;
        p.set((c.x + 0.5) * cellWorld, (c.y + 0.5) * cellWorld, (c.z + 0.5) * cellWorld);
        m.compose(p, q, s);
        mesh.setMatrixAt(k, m);
        occ.array[k] = c.n;
        k++;
      }
      mesh.count = k;
      mesh.instanceMatrix.needsUpdate = true;
      occ.needsUpdate = true;
    },
  };
}
