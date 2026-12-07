import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createHeatLayer, heatColor, heatCSS, HEAT_GRADIENT_CSS } from './heatmap.js';
import { createGpuQueue } from './gpuqueue.js';
import { aabbCellCounts, workloadStats } from './workload.js';
import './layout.css';

/* =====================================================================
   SCENE-ADAPTIVE COLLISION LAB
   - Scene generation mirrors SceneGenerator.cpp (100^3 space, radius 0.3-1.0,
     cell size 16, 5 clusters / sparse = 3x space)
   - Broad-phase algorithms run live in the browser (JS ports)
   - Feature extraction + selector rules are ported from SceneFeatures.cpp
     and AdaptiveSelector.cpp
   - Benchmark comparison uses the RECORDED results from your
     OpenMP/csv (600 rows) and CUDA/results CSVs, unless the Flask API on
     :5000 answers, in which case live times are used. Source is always shown.
   ===================================================================== */

// ---------- Recorded benchmark data (aggregated from your CSVs) ----------
// OMP[algorithm][distribution][sceneSize] = [sequential, omp2, omp4, omp8, omp16] mean ms
const OMP = {"BruteForce":{"UNIFORM":{"1000":[1.426,2.163,1.973,1.905,1.502],"2000":[5.652,8.24,7.486,6.526,4.872],"5000":[38.129,49.64,43.096,39.416,28.874],"10000":[153.552,195.747,175.616,159.621,118.024]},"CLUSTERED":{"1000":[1.428,2.175,1.874,1.903,1.457],"2000":[5.662,8.152,7.303,6.261,5.379],"5000":[38.552,50.946,43.434,40.801,30.205],"10000":[155.418,196.427,180.005,168.113,113.944]},"SPARSE":{"1000":[1.417,2.202,2.132,1.87,1.426],"2000":[5.622,8.268,7.613,6.752,5.208],"5000":[37.958,49.679,44.98,41.482,29.193],"10000":[152.7,201.643,176.491,162.319,119.997]}},"UniformGrid":{"UNIFORM":{"1000":[0.446,0.551,0.566,0.653,0.789],"2000":[0.864,1.013,1.071,1.026,1.277],"5000":[2.164,2.26,2.224,2.28,2.474],"10000":[5.046,4.658,4.244,4.519,4.719]},"CLUSTERED":{"1000":[0.486,0.434,0.392,0.439,0.465],"2000":[1.658,1.279,1.152,1.246,1.311],"5000":[9.377,6.644,5.776,7.441,6.888],"10000":[37.298,25.249,23.502,27.034,29.709]},"SPARSE":{"1000":[0.646,0.798,0.882,0.992,1.096],"2000":[1.412,1.622,1.703,1.864,2.178],"5000":[3.71,4.392,4.344,4.845,5.443],"10000":[7.462,8.16,8.306,9.117,10.322]}},"SpatialHashing":{"UNIFORM":{"1000":[0.302,0.428,0.432,0.515,0.626],"2000":[0.563,0.734,0.759,0.775,0.953],"5000":[1.489,1.65,1.539,1.784,1.815],"10000":[3.629,3.676,3.337,3.534,3.505]},"CLUSTERED":{"1000":[0.435,0.446,0.411,0.466,0.475],"2000":[1.535,1.389,1.28,1.37,1.37],"5000":[8.913,7.643,7.05,8.647,7.634],"10000":[36.055,29.887,27.946,33.458,30.753]},"SPARSE":{"1000":[0.42,0.556,0.623,0.735,0.828],"2000":[0.875,1.083,1.148,1.438,1.63],"5000":[2.212,2.777,2.917,3.441,3.8],"10000":[4.244,5.016,5.112,6.109,6.919]}},"SweepAndPrune":{"UNIFORM":{"1000":[0.206,0.184,0.165,0.181,0.208],"2000":[0.62,0.559,0.517,0.498,0.503],"5000":[2.827,2.387,2.123,2.122,1.882],"10000":[9.727,7.725,6.732,6.825,5.984]},"CLUSTERED":{"1000":[0.271,0.253,0.232,0.243,0.232],"2000":[0.956,0.863,0.754,0.735,0.675],"5000":[5.1,4.381,3.818,3.688,3.655],"10000":[19.056,16.176,13.646,13.249,11.743]},"SPARSE":{"1000":[0.133,0.127,0.173,0.149,0.161],"2000":[0.396,0.389,0.38,0.395,0.389],"5000":[1.576,1.54,1.364,1.356,1.251],"10000":[4.658,3.938,3.521,3.695,3.342]}}};
// CUDA[distribution][sceneSize] = [cpuUniformGridMs, gpuUniformGridMs]
const CUDA = {"CLUSTERED":{"1000":[0.551,0.835],"2000":[2.169,1.313],"5000":[10.194,2.962]},"SPARSE":{"1000":[0.51,0.788],"2000":[1.065,0.808],"5000":[2.551,0.879]},"UNIFORM":{"1000":[0.342,0.709],"2000":[0.641,0.781],"5000":[1.74,0.856]}};
const BENCH_SIZES = [1000, 2000, 5000, 10000];
const ALG_NAMES = { BruteForce: 'Brute Force', UniformGrid: 'Uniform Grid',
  SpatialHashing: 'Spatial Hashing', SweepAndPrune: 'Sweep-and-Prune' };

// ---------- Constants (same as benchmark) ----------
const SPACE = 100, CELL = 16, MAX = 10000, AVAILABLE_THREADS = 16;
const SCALE = 0.2;                       // sim units -> three.js units
const API = 'http://127.0.0.1:5000/collision';


// ---------- Three.js setup (renders inside #viewport, never over the panels) ----------
const sceneHooks = [];
const viewportEl = document.getElementById('viewport');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d1526);
const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 2000);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
viewportEl.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.AmbientLight(0xffffff, 1.4));
const sun = new THREE.DirectionalLight(0xffffff, 2); sun.position.set(10, 15, 10); scene.add(sun);
new ResizeObserver(() => {
  const w = viewportEl.clientWidth, h = viewportEl.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h; camera.updateProjectionMatrix();
}).observe(viewportEl);

let floor = null, boundsBox = null;
function buildEnvironment(space) {
  if (floor) scene.remove(floor);
  if (boundsBox) scene.remove(boundsBox);
  const size = space * SCALE;
  floor = new THREE.GridHelper(size, Math.round(space / CELL * 2), 0x38bdf8, 0x334155);
  floor.position.y = -size / 2;
  scene.add(floor);
  boundsBox = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(size, size, size)),
    new THREE.LineBasicMaterial({ color: 0x475569, transparent: true, opacity: 0.6 }));
  scene.add(boundsBox);
  camera.position.set(size * 0.9, size * 0.7, size * 1.1);
  controls.target.set(0, 0, 0);
  controls.update();
}

// ---------- Simulation state ----------
const px = new Float32Array(MAX), py = new Float32Array(MAX), pz = new Float32Array(MAX);
const vx = new Float32Array(MAX), vy = new Float32Array(MAX), vz = new Float32Array(MAX);
const rad = new Float32Array(MAX);
let N = 1000, dist = 'UNIFORM', space = SPACE, userAlg = 'AUTO';
let effectiveAlg = 'SweepAndPrune', features = null, decision = null;
let pairs = [], tests = 0, jsTime = 0, flash = new Uint8Array(MAX);
let totalEvents = 0, frame = 0;

function randn() { // Box-Muller
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}

function generateScene() {
  space = dist === 'SPARSE' ? SPACE * 3 : SPACE;       // sparse = 3x space (SceneGenerator.cpp)
  const half = space / 2;
  const speed = (dist === 'CLUSTERED' ? 0.10 : 0.18) * space / SPACE;
  const centers = Array.from({ length: 5 }, () =>
    [0, 0, 0].map(() => (Math.random() * 0.8 - 0.4) * space));
  const clamp = (v) => Math.max(-half, Math.min(half, v));
  for (let i = 0; i < MAX; i++) {
    rad[i] = 0.3 + Math.random() * 0.7;
    if (dist === 'CLUSTERED') {
      const c = centers[(Math.random() * 5) | 0], sd = 0.05 * space;
      px[i] = clamp(c[0] + randn() * sd);
      py[i] = clamp(c[1] + randn() * sd);
      pz[i] = clamp(c[2] + randn() * sd);
    } else {
      px[i] = (Math.random() - 0.5) * space;
      py[i] = (Math.random() - 0.5) * space;
      pz[i] = (Math.random() - 0.5) * space;
    }
    vx[i] = (Math.random() - 0.5) * speed;
    vy[i] = (Math.random() - 0.5) * speed;
    vz[i] = (Math.random() - 0.5) * speed;
  }
  flash.fill(0); totalEvents = 0;
  buildEnvironment(space);
  refreshDecision();
  sceneHooks.forEach((f) => f());
}

// ---------- Broad-phase algorithms (JS ports) ----------
const hit = (i, j) => {
  const dx = px[i] - px[j], dy = py[i] - py[j], dz = pz[i] - pz[j], rr = rad[i] + rad[j];
  return dx * dx + dy * dy + dz * dz <= rr * rr;
};
const cellOf = (v) => Math.floor(v / CELL);
const cellKey = (x, y, z) => ((x + 64) * 128 + (y + 64)) * 128 + (z + 64);
const bucketOf = (x, y, z) => (((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) >>> 0) % 8192;

function bruteForce() {
  const out = []; let t = 0;
  for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) { t++; if (hit(i, j)) out.push(i, j); }
  return { out, t };
}
function uniformGrid() {
  const grid = new Map(), out = []; let t = 0;
  for (let i = 0; i < N; i++) {
    const k = cellKey(cellOf(px[i]), cellOf(py[i]), cellOf(pz[i]));
    (grid.get(k) || grid.set(k, []).get(k)).push(i);
  }
  for (let i = 0; i < N; i++) {
    const cx = cellOf(px[i]), cy = cellOf(py[i]), cz = cellOf(pz[i]);
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) {
      const list = grid.get(cellKey(cx + a, cy + b, cz + c));
      if (!list) continue;
      for (const j of list) if (j > i) { t++; if (hit(i, j)) out.push(i, j); }
    }
  }
  return { out, t };
}
function spatialHashing() {
  const table = new Array(8192), out = []; let t = 0;
  for (let i = 0; i < N; i++) {
    const b = bucketOf(cellOf(px[i]), cellOf(py[i]), cellOf(pz[i]));
    (table[b] || (table[b] = [])).push(i);
  }
  for (let i = 0; i < N; i++) {
    const cx = cellOf(px[i]), cy = cellOf(py[i]), cz = cellOf(pz[i]), seen = [];
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) {
      const bk = bucketOf(cx + a, cy + b, cz + c);
      if (seen.includes(bk) || !table[bk]) continue;
      seen.push(bk);
      for (const j of table[bk]) if (j > i) { t++; if (hit(i, j)) out.push(i, j); }
    }
  }
  return { out, t };
}
let sapOrder = [];
function sweepAndPrune() {
  const idx = Array.from({ length: N }, (_, i) => i);
  idx.sort((a, b) => (px[a] - rad[a]) - (px[b] - rad[b]));
  sapOrder = idx;
  const out = []; let t = 0;
  for (let a = 0; a < N; a++) {
    const i = idx[a], maxX = px[i] + rad[i];
    for (let b = a + 1; b < N; b++) {
      const j = idx[b];
      if (px[j] - rad[j] > maxX) break;
      t++; if (hit(i, j)) out.push(i, j);
    }
  }
  return { out, t };
}
const ALGOS = { BruteForce: bruteForce, UniformGrid: uniformGrid,
  SpatialHashing: spatialHashing, SweepAndPrune: sweepAndPrune };

// ---------- Scene features + selector (ported from your C++) ----------
function calculateSceneFeatures() {
  let mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  const occ = new Map();
  for (let i = 0; i < N; i++) {
    mn = [Math.min(mn[0], px[i]), Math.min(mn[1], py[i]), Math.min(mn[2], pz[i])];
    mx = [Math.max(mx[0], px[i]), Math.max(mx[1], py[i]), Math.max(mx[2], pz[i])];
    const k = cellKey(cellOf(px[i]), cellOf(py[i]), cellOf(pz[i]));
    occ.set(k, (occ.get(k) || 0) + 1);
  }
  const volume = (mx[0] - mn[0]) * (mx[1] - mn[1]) * (mx[2] - mn[2]);
  const density = N / Math.max(volume, 1e-6);
  const counts = [...occ.values()], cells = counts.length;
  const mean = counts.reduce((a, b) => a + b, 0) / cells;
  const variance = counts.reduce((a, b) => a + (b - mean) ** 2, 0) / cells;
  return { objectCount: N, volume, spatialDensity: density, cells, mean,
    maxOcc: Math.max(...counts), variance, cv: Math.sqrt(variance) / mean };
}
function selectAlgorithm(f) {
  if (f.objectCount >= 10000 && f.spatialDensity < 0.0005)
    return ['SpatialHashing', 'Rule 1: large sparse scene (N>=10000, density<0.0005)'];
  if (f.objectCount < 1500) return ['SweepAndPrune', 'Rule 2: small scene (N<1500)'];
  if (f.spatialDensity < 0.0005) return ['SweepAndPrune', 'Rule 3: sparse scene (density<0.0005)'];
  if (f.cv > 1.1) return ['SweepAndPrune', 'Rule 4: highly non-uniform occupancy (CV>1.1)'];
  if (f.objectCount >= 5000) return ['SpatialHashing', 'Rule 5: large non-sparse scene (N>=5000)'];
  return ['UniformGrid', 'Rule 6: intermediate workload'];
}
function selectThreadCount(f) {
  let t = f.objectCount >= 10000 ? 16 : f.objectCount >= 5000 ? 8 : f.objectCount >= 2000 ? 4 : 1;
  if (f.cv > 1.5 && t > 2) t = Math.max(2, t / 2);
  return Math.min(t, AVAILABLE_THREADS);
}
function refreshDecision() {
  const t0 = performance.now();
  features = calculateSceneFeatures();
  const featureMs = performance.now() - t0;
  const [alg, reason] = selectAlgorithm(features);
  decision = { alg, reason, threads: selectThreadCount(features), featureMs };
  effectiveAlg = userAlg === 'AUTO' ? alg : userAlg;
}


// ---------- Rendering objects ----------
const sphereMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.35, metalness: 0.1 });
const sphereMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 14, 10), sphereMat, MAX);
sphereMesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(MAX * 3), 3);
sphereMesh.renderOrder = 1;
scene.add(sphereMesh);
const dummy = new THREE.Object3D();

const pairGeom = new THREE.BufferGeometry();
pairGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3000 * 6), 3));
const pairMat = new THREE.LineBasicMaterial({ color: 0xef4444 });
const pairLines = new THREE.LineSegments(pairGeom, pairMat);
pairLines.frustumCulled = false;
scene.add(pairLines);

const overlay = new THREE.LineSegments(new THREE.BufferGeometry(),
  new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.8 }));
overlay.frustumCulled = false;
scene.add(overlay);

const heatLayer = createHeatLayer(scene);

const sweepPlane = new THREE.Mesh(new THREE.PlaneGeometry(1, 1),
  new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.18,
    side: THREE.DoubleSide, depthWrite: false }));
sweepPlane.rotation.y = Math.PI / 2;
scene.add(sweepPlane);

const BOX_EDGES = (() => {
  const c = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]];
  const e = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  return e.flatMap(([a, b]) => [...c[a], ...c[b]]);
})();
function loadColor(t, c) { c.setHSL(0.58 - 0.58 * t, 0.9, 0.55); return c; }
function hashColor(b, c) { c.setHSL((b * 0.61803) % 1, 0.8, 0.55); return c; }

// ---------- View state ----------
const view = { overlay: 'HEAT', spheres: 'TINT', scale: 'FIXED', opacity: 0.22, layer: 0 };
const FIXED_MAX = 64;                                    // spheres/cell mapped to the hottest colour
const layerRange = () => [Math.floor(-space / 2 / CELL), Math.floor(space / 2 / CELL)];
const layerY = () => view.layer === 0 ? null : layerRange()[0] + view.layer - 1;
const heatMax = (ov) => view.scale === 'FIXED' ? FIXED_MAX : Math.max(1, ov.maxN);

function updateOverlay() {
  const cells = new Map();
  for (let i = 0; i < N; i++) {
    const x = cellOf(px[i]), y = cellOf(py[i]), z = cellOf(pz[i]);
    const k = cellKey(x, y, z);
    const e = cells.get(k) || { x, y, z, n: 0 };
    e.n++; cells.set(k, e);
  }
  let maxN = 1; for (const c of cells.values()) if (c.n > maxN) maxN = c.n;
  const ov = { cells, maxN };
  const heat = view.overlay === 'HEAT', algo = view.overlay === 'ALGO';
  heatLayer.update(cells, { cellWorld: CELL * SCALE, scaleMax: heatMax(ov), opacity: view.opacity,
    layerY: layerY(), visible: heat });
  const showCells = algo && (effectiveAlg === 'UniformGrid' || effectiveAlg === 'SpatialHashing');
  sweepPlane.visible = algo && effectiveAlg === 'SweepAndPrune';
  if (!showCells) overlay.visible = false;
  else {
    overlay.visible = true;
    const pos = [], colors = [], c = new THREE.Color();
    for (const cell of cells.values()) {
      if (effectiveAlg === 'UniformGrid') loadColor(cell.n / maxN, c);
      else hashColor(bucketOf(cell.x, cell.y, cell.z), c);
      for (let v = 0; v < BOX_EDGES.length; v += 3) {
        pos.push((cell.x + BOX_EDGES[v]) * CELL * SCALE, (cell.y + BOX_EDGES[v + 1]) * CELL * SCALE,
                 (cell.z + BOX_EDGES[v + 2]) * CELL * SCALE);
        colors.push(c.r, c.g, c.b);
      }
    }
    overlay.geometry.dispose();
    overlay.geometry = new THREE.BufferGeometry();
    overlay.geometry.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    overlay.geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  }
  return ov;
}

function applySphereMode() {
  const ghost = view.spheres === 'GHOST' && view.overlay === 'HEAT';
  sphereMat.transparent = ghost; sphereMat.opacity = ghost ? 0.3 : 1; sphereMat.depthWrite = !ghost;
  sphereMat.needsUpdate = true;
  sphereMesh.visible = !(view.overlay === 'HEAT' && view.spheres === 'HIDDEN');
  pairMat.color.set(view.overlay === 'HEAT' ? 0xffffff : 0xef4444);
}

// ---------- UI ----------
const $ = (id) => document.getElementById(id);
const left = $('left'), right = $('right');
left.innerHTML = '<div class="card" id="lab"></div>';
right.innerHTML = `
 <div class="card">
  <h4>Configuration</h4>
  Algorithm<br><select id="alg" style="width:100%;margin:4px 0 10px">
   <option value="AUTO">Auto (Scene-Adaptive)</option>
   <option value="BruteForce">Brute Force</option><option value="UniformGrid">Uniform Grid</option>
   <option value="SpatialHashing">Spatial Hashing</option><option value="SweepAndPrune">Sweep-and-Prune</option></select>
  Scene distribution
  <div class="row full" id="dists"><button data-d="UNIFORM" class="on">Uniform</button><button data-d="CLUSTERED">Clustered</button><button data-d="SPARSE">Sparse</button></div>
  <div class="lbl"><span>Spheres</span><span class="v" id="nv">1000</span></div>
  <input id="ns" type="range" min="100" max="${MAX}" step="100" value="1000">
  <button id="reg" style="width:100%;margin-top:8px">Regenerate random scene</button>
 </div>
 <div class="card">
  <h4>Cell occupancy heatmap</h4>
  <div class="row full" id="ovm"><button data-o="HEAT" class="on">Heatmap</button><button data-o="ALGO">Algorithm view</button><button data-o="OFF">Off</button></div>
  <div class="lbl"><span>Spheres</span>
   <select id="sph"><option value="TINT">Tinted by cell heat</option><option value="GHOST">Ghost (see-through)</option><option value="HIDDEN">Hidden (cells only)</option></select></div>
  <div class="lbl"><span>Colour scale</span>
   <select id="scl"><option value="FIXED">Fixed 0-${FIXED_MAX} per cell</option><option value="AUTO">Auto (scene maximum)</option></select></div>
  <div class="lbl"><span>Cell opacity</span><span class="v" id="opv">22%</span></div>
  <input id="op" type="range" min="5" max="80" value="22">
  <div class="lbl"><span>Height layer (cut-away)</span><span class="v" id="lyv">All</span></div>
  <input id="ly" type="range" min="0" max="8" value="0">
  <div class="legend-bar" style="background:${HEAT_GRADIENT_CSS}"></div>
  <div class="legend-ticks"><span>0 sparse / cool</span><span id="lg-mid"></span><span id="lg-max"></span></div>
  <hr>
  <div class="k small">Cells by number of spheres</div>
  <canvas id="hist" class="fit" width="600" height="150"></canvas>
  <div id="hist-t" class="small" style="margin-top:2px"></div>
  <div class="k small" style="margin-top:8px" id="map-t">Top-down map</div>
  <canvas id="map" class="fit" width="600" height="300"></canvas>
 </div>
 <div class="card">
  <h4>CPU workload balance (per-cell work = n(n-1)/2)</h4>
  <canvas id="wlc" class="fit" width="276" height="210"></canvas>
  <div id="wlt" class="small" style="margin-top:4px"></div>
 </div>`;
$('tab-bench').innerHTML = `
  <canvas id="cv" width="1000" height="230" style="width:100%;max-width:1100px"></canvas>
  <div style="display:flex;justify-content:space-between;align-items:center;margin-top:6px;max-width:1100px">
   <span id="src" class="k small"></span><button id="run">Run comparison</button></div>
  <div id="note" class="k small" style="margin-top:4px"></div>`;

const gq = createGpuQueue($('tab-gpu'), { getSnapshot: () => {
  // CUDA counts a sphere in every cell its bounding box overlaps (not just its centre cell)
  const m = aabbCellCounts(px, py, pz, rad, N, CELL);
  const counts = [...m.entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1]);
  return { counts, maxWork: workloadStats(m).max, N, dist };
} });
sceneHooks.push(() => { window.__ov = null; syncLayerSlider(); gq.resnap(); });

function syncLayerSlider() {
  const [lo, hi] = layerRange(); $('ly').max = hi - lo + 1; view.layer = Math.min(view.layer, hi - lo + 1);
  $('ly').value = view.layer; updateLayerLabel();
}
function updateLayerLabel() {
  const y = layerY(); $('lyv').textContent = y === null ? 'All layers' : `layer y=${y} only`;
}
document.querySelectorAll('.tab').forEach((b) => b.onclick = () => {
  document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('on', x === b));
  $('tab-gpu').hidden = b.dataset.tab !== 'gpu'; $('tab-bench').hidden = b.dataset.tab !== 'bench';
  gq.setActive(b.dataset.tab === 'gpu'); if (b.dataset.tab === 'bench') drawChart(1);
});
$('dock-toggle').onclick = (e) => { const c = $('dock').classList.toggle('collapsed'); e.target.innerHTML = c ? '&#9652; Expand' : '&#9662; Collapse'; };

$('alg').onchange = (e) => { userAlg = e.target.value; refreshDecision(); drawChart(1); };
document.querySelectorAll('#dists [data-d]').forEach((b) => b.onclick = () => {
  document.querySelectorAll('#dists [data-d]').forEach((x) => x.classList.remove('on'));
  b.classList.add('on'); dist = b.dataset.d; generateScene(); drawChart(1);
});
$('ns').oninput = (e) => { N = +e.target.value; $('nv').textContent = N; generateScene(); drawChart(1); };
$('reg').onclick = () => { generateScene(); drawChart(1); };
document.querySelectorAll('#ovm [data-o]').forEach((b) => b.onclick = () => {
  document.querySelectorAll('#ovm [data-o]').forEach((x) => x.classList.toggle('on', x === b));
  view.overlay = b.dataset.o; applySphereMode(); window.__ov = null;
});
$('sph').onchange = (e) => { view.spheres = e.target.value; applySphereMode(); };
$('scl').onchange = (e) => { view.scale = e.target.value; window.__ov = null; };
$('op').oninput = (e) => { view.opacity = +e.target.value / 100; $('opv').textContent = e.target.value + '%'; window.__ov = null; };
$('ly').oninput = (e) => { view.layer = +e.target.value; updateLayerLabel(); window.__ov = null; };

// ---------- Comparison chart (recorded data, or live backend) ----------
let chartRows = [], chartSource = 'recorded', chartProgress = 1;
function nearestSize(n) { return BENCH_SIZES.reduce((a, b) => Math.abs(b - n) < Math.abs(a - n) ? b : a); }
function recordedRows() {
  const size = nearestSize(N), alg = effectiveAlg;
  const t = OMP[alg][dist][size];
  const rows = [
    { label: 'Sequential CPU', ms: t[0], color: '#94a3b8' },
    { label: 'OpenMP 2T', ms: t[1], color: '#38bdf8' }, { label: 'OpenMP 4T', ms: t[2], color: '#38bdf8' },
    { label: 'OpenMP 8T', ms: t[3], color: '#38bdf8' }, { label: 'OpenMP 16T', ms: t[4], color: '#38bdf8' }];
  const cu = CUDA[dist] && CUDA[dist][size];
  if (cu) rows.push({ label: 'CUDA (Uniform Grid)', ms: cu[1], color: '#a3e635',
    extra: `CPU Uniform Grid ${cu[0].toFixed(3)} ms -> CUDA ${cu[1].toFixed(3)} ms (${(cu[0] / cu[1]).toFixed(2)}x)` });
  else rows.push({ label: 'CUDA (not measured)', ms: 0, color: '#475569',
    extra: 'No CUDA run recorded for this scene size (measured: 1000, 2000, 5000).' });
  return rows;
}
async function backendTime(mode, threads) {
  const ctl = new AbortController(); const to = setTimeout(() => ctl.abort(), 2000);
  try {
    const times = [];
    for (let r = 0; r < 3; r++) {
      const res = await fetch(API, { method: 'POST', signal: ctl.signal,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ algorithm: effectiveAlg, mode, threads, cellSize: CELL,
          spheres: Array.from({ length: N }, (_, i) => ({ id: i, x: px[i], y: py[i], z: pz[i], radius: rad[i] })) }) });
      if (!res.ok) return null;
      times.push(Number((await res.json()).executionTimeMs));
    }
    return times.sort((a, b) => a - b)[1];
  } catch { return null; } finally { clearTimeout(to); }
}
async function runComparison() {
  $('run').disabled = true; $('src').textContent = 'Checking backend...';
  const rows = recordedRows();
  const cfg = [['CPU', 1], ['OpenMP', 2], ['OpenMP', 4], ['OpenMP', 8], ['OpenMP', 16]];
  let live = true;
  for (let i = 0; i < cfg.length && live; i++) {
    const ms = await backendTime(cfg[i][0], cfg[i][1]);
    if (ms === null || isNaN(ms)) live = false; else rows[i].liveMs = ms;
  }
  if (live) rows.slice(0, 5).forEach(r => r.ms = r.liveMs);
  chartSource = live ? 'live' : 'recorded'; chartRows = rows;
  const start = performance.now();
  await new Promise(res => { (function step() {
    chartProgress = Math.min(1, (performance.now() - start) / 900); drawChart(chartProgress);
    chartProgress < 1 ? requestAnimationFrame(step) : res(); })(); });
  $('run').disabled = false;
}
$('run').onclick = runComparison;

function drawChart(p) {
  if (p === 1 && !$('run').disabled) { chartRows = recordedRows(); chartSource = 'recorded'; }
  const cv = $('cv'), g = cv.getContext('2d'), rows = chartRows;
  g.clearRect(0, 0, cv.width, cv.height);
  const max = Math.max(...rows.map(r => r.ms), 0.001), base = rows[0].ms;
  const gap = 18, bw = (cv.width - 16 - gap * (rows.length - 1)) / rows.length, top = 30, h = 140;
  g.font = '13px Arial'; g.textAlign = 'center';
  rows.forEach((r, i) => {
    const x = 8 + i * (bw + gap), bh = (r.ms / max) * h * p;
    g.fillStyle = r.color; g.fillRect(x, top + h - bh, bw, bh);
    g.fillStyle = '#e2e8f0';
    g.fillText(r.ms ? r.ms.toFixed(3) + ' ms' : 'n/a', x + bw / 2, top + h - bh - 18);
    if (r.ms && i > 0 && r.label.startsWith('OpenMP')) {
      const s = base / r.ms;
      g.fillStyle = s >= 1 ? '#4ade80' : '#fbbf24';
      g.fillText(s.toFixed(2) + 'x', x + bw / 2, top + h - bh - 3);
    }
    g.fillStyle = '#94a3b8'; g.fillText(r.label.split(' (')[0], x + bw / 2, top + h + 18);
    if (r.label.includes('(')) g.fillText('(' + r.label.split('(')[1], x + bw / 2, top + h + 34);
  });
  g.textAlign = 'left'; g.fillStyle = '#e2e8f0'; g.font = 'bold 14px Arial';
  g.fillText(`${ALG_NAMES[effectiveAlg]} | ${dist} | ${nearestSize(N)} spheres (nearest benchmark size)`, 8, 16);
  $('src').innerHTML = chartSource === 'live'
    ? '<span class="good">Source: live backend (median of 3)</span>'
    : 'Source: recorded benchmark data (OpenMP/csv, CUDA/results)';
  const cuda = rows.find(r => r.extra);
  const slow = rows.slice(1, 5).every(r => r.ms >= base);
  $('note').textContent = (cuda ? cuda.extra + '. ' : '') +
    (slow ? 'OpenMP is slower here: thread start-up cost exceeds the tiny workload.' : '');
}

// ---------- Heatmap side views: histogram + top-down map ----------
function drawHeatViews(ov) {
  const max = heatMax(ov);
  $('lg-mid').textContent = Math.round(max / 2); $('lg-max').textContent = (view.scale === 'FIXED' ? '>= ' : '') + max + ' spheres';
  const [lo, hi] = layerRange(), side = hi - lo + 1, total = side ** 3;
  // histogram
  const edges = [1, 2, 4, 8, 16, 32, 64], bins = new Array(edges.length).fill(0);
  for (const c of ov.cells.values()) { let b = 0; while (b + 1 < edges.length && c.n >= edges[b + 1]) b++; bins[b]++; }
  const empty = total - ov.cells.size;
  const h = $('hist'), g = h.getContext('2d'); g.clearRect(0, 0, h.width, h.height);
  g.font = '15px Arial';
  const labels = edges.map((e, i) => i === edges.length - 1 ? `${e}+` : edges[i + 1] - 1 === e ? `${e}` : `${e}-${edges[i + 1] - 1}`);
  const mx = Math.max(...bins, 1), rowH = 20;
  bins.forEach((n, i) => {
    const y = 4 + i * rowH, w = (h.width - 150) * n / mx;
    g.fillStyle = '#94a3b8'; g.textAlign = 'right'; g.fillText(labels[i], 52, y + 14);
    g.fillStyle = heatCSS(edges[i] / max); g.fillRect(60, y + 2, Math.max(n ? 3 : 0, w), rowH - 5);
    g.fillStyle = '#e2e8f0'; g.textAlign = 'left'; g.fillText(n, 66 + w, y + 14);
  });
  $('hist-t').innerHTML = `<span class="k">Occupied:</span> <span class="v">${ov.cells.size.toLocaleString()}</span> &nbsp; <span class="k">Empty:</span> <span class="v">${empty.toLocaleString()}</span> (${(100 * empty / total).toFixed(0)}% of ${total.toLocaleString()} grid cells)`;
  // top-down map: X by Z, one layer or the peak over all layers
  const m = $('map'), mg = m.getContext('2d'), ly = layerY();
  const cell = Math.floor(m.width / side); m.height = cell * side; m.style.aspectRatio = '1';
  mg.clearRect(0, 0, m.width, m.height);
  const grid = new Float32Array(side * side);
  for (const c of ov.cells.values()) {
    if (ly !== null && c.y !== ly) continue;
    const i = (c.x - lo) * side + (c.z - lo);
    if (i >= 0 && i < grid.length) grid[i] = Math.max(grid[i], c.n);
  }
  for (let x = 0; x < side; x++) for (let z = 0; z < side; z++) {
    const v = grid[x * side + z];
    mg.fillStyle = v ? heatCSS(v / max) : '#131d33'; mg.fillRect(x * cell + 1, z * cell + 1, cell - 2, cell - 2);
  }
  $('map-t').textContent = ly === null ? 'Top-down map (X by Z): peak occupancy over all height layers' : `Top-down map (X by Z): layer y=${ly}`;
}

// ---------- Metrics panel ----------
function updatePanel(ov) {
  const bf = N * (N - 1) / 2, pruned = 100 * (1 - tests / bf);
  $('lab').innerHTML = `
   <h4>Collision lab</h4>
   <span class="k">Active algorithm:</span> <span class="v">${ALG_NAMES[effectiveAlg]}${userAlg === 'AUTO' ? ' (auto)' : ''}</span><br>
   <span class="k">Spheres:</span> <span class="v">${N}</span> &nbsp; <span class="k">Scene:</span> <span class="v">${dist}</span><br>
   <span class="k">Live narrow-phase tests:</span> <span class="v">${tests.toLocaleString()}</span><br>
   <span class="k">Brute-force pairs:</span> <span class="v">${bf.toLocaleString()}</span><br>
   <span class="k">Pairs pruned:</span> <span class="v">${pruned.toFixed(2)}%</span><br>
   <span class="k">Collision pairs:</span> <span class="bad v">${pairs.length / 2}</span> &nbsp; <span class="k">Events:</span> <span class="v">${totalEvents}</span><br>
   <span class="k">Browser step time:</span> <span class="v">${jsTime.toFixed(2)} ms</span>
   <hr>
   <h4>Scene features</h4>
   <span class="k">Density:</span> <span class="v">${features.spatialDensity.toExponential(2)}</span><br>
   <span class="k">Occupied cells (16u):</span> <span class="v">${features.cells}</span><br>
   <span class="k">Mean / max occupancy:</span> <span class="v">${features.mean.toFixed(2)} / ${features.maxOcc}</span><br>
   <span class="k">Occupancy CV:</span> <span class="v">${features.cv.toFixed(2)}</span><br>
   <span class="k">Feature extraction:</span> <span class="v">${decision.featureMs.toFixed(3)} ms</span>
   <hr>
   <h4>Adaptive selector</h4>
   <span class="v">${ALG_NAMES[decision.alg]}</span>, ${decision.threads} OpenMP thread(s)<br>
   <span class="warn small">${decision.reason}</span>`;
  updateWorkload(ov); drawHeatViews(ov);
}

function updateWorkload(ov) {
  const T = decision.threads > 1 ? decision.threads : 4;
  const cells = [...ov.cells.entries()].sort((a, b) => a[0] - b[0]).map(e => e[1].n);
  const work = cells.map(n => n * (n - 1) / 2);
  const total = work.reduce((a, b) => a + b, 0), maxW = Math.max(...work, 0);
  const avgW = total / Math.max(cells.length, 1), ideal = total / T;
  const st = new Array(T).fill(0), per = Math.ceil(work.length / T);
  work.forEach((w, i) => st[Math.min(T - 1, (i / per) | 0)] += w);
  const dy = new Array(T).fill(0);
  work.forEach(w => { let m = 0; for (let t = 1; t < T; t++) if (dy[t] < dy[m]) m = t; dy[m] += w; });
  const TILE = 32;
  const gm = aabbCellCounts(px, py, pz, rad, N, CELL), gs = workloadStats(gm);   // CUDA grid view
  const tasks = [...gm.values()].reduce((a, n) => { if (n < 2) return a; const t = Math.ceil(n / TILE); return a + t * (t + 1) / 2; }, 0);
  const strategy = gs.max < 10000 ? 'BASELINE' : 'ADAPTIVE_32';
  const maxTask = Math.min(gs.max, TILE * TILE);

  const cv = $('wlc'), g = cv.getContext('2d'); g.clearRect(0, 0, cv.width, cv.height);
  g.font = '11px Arial';
  const maxLoad = Math.max(...st, ...dy, ideal, 1);
  const lane = (y, arr, label, color) => {
    g.fillStyle = '#94a3b8'; g.textAlign = 'left'; g.fillText(label, 0, y - 4);
    const bw = (cv.width - 4) / T;
    arr.forEach((v, t) => { const h = (v / maxLoad) * 40; g.fillStyle = color; g.fillRect(2 + t * bw, y + 40 - h, bw - 2, h); });
    const iy = y + 40 - (ideal / maxLoad) * 40;
    g.strokeStyle = '#fbbf24'; g.setLineDash([4, 3]); g.beginPath(); g.moveTo(0, iy); g.lineTo(cv.width, iy); g.stroke(); g.setLineDash([]);
  };
  lane(18, st, `Static schedule (${T} threads)  worst/ideal = ${(Math.max(...st) / ideal).toFixed(2)}x`, '#f87171');
  lane(78, dy, `Dynamic schedule  worst/ideal = ${(Math.max(...dy) / ideal).toFixed(2)}x`, '#4ade80');
  const top = [...work].sort((a, b) => b - a).slice(0, 60);
  g.fillStyle = '#94a3b8'; g.fillText('Top 60 cells by work (log scale), yellow = average cell', 0, 134);
  const bw2 = (cv.width - 4) / 60, lm = Math.log10(maxW + 1) || 1;
  top.forEach((w, i) => { const h = (Math.log10(w + 1) / lm) * 52;
    g.fillStyle = w >= 10000 ? '#f87171' : '#38bdf8'; g.fillRect(2 + i * bw2, 196 - h, bw2 - 1, h); });
  g.strokeStyle = '#fbbf24'; const ay = 196 - (Math.log10(avgW + 1) / lm) * 52;
  g.beginPath(); g.moveTo(0, ay); g.lineTo(cv.width, ay); g.stroke();

  $('wlt').innerHTML = `
   <span class="k">Total candidate pairs:</span> <span class="v">${Math.round(total).toLocaleString()}</span><br>
   <span class="k">Max / avg cell work:</span> <span class="v">${maxW.toLocaleString()} / ${avgW.toFixed(1)} = ${(maxW / Math.max(avgW, 1e-9)).toFixed(1)}x</span><br>
   <span class="k">Heaviest cell share of work:</span> <span class="v">${(100 * maxW / Math.max(total, 1)).toFixed(1)}%</span><br>
   <span class="k">CUDA grid (AABB) max cell work:</span> <span class="v">${gs.max.toLocaleString()}</span><br>
   <span class="k">GPU strategy (max work &lt; 10,000?):</span> <span class="${strategy === 'BASELINE' ? 'good' : 'warn'} v">${strategy}</span><br>
   <span class="k">Tiled tasks (32x32, CUDA grid):</span> <span class="v">${tasks.toLocaleString()}</span>, <span class="k">biggest:</span> <span class="v">${maxTask} pairs</span>`;
}

// ---------- Main loop ----------
function physicsAndDetect() {
  const half = space / 2;
  for (let i = 0; i < N; i++) {
    px[i] += vx[i]; py[i] += vy[i]; pz[i] += vz[i];
    if (px[i] < -half) { px[i] = -half; vx[i] = Math.abs(vx[i]); } else if (px[i] > half) { px[i] = half; vx[i] = -Math.abs(vx[i]); }
    if (py[i] < -half) { py[i] = -half; vy[i] = Math.abs(vy[i]); } else if (py[i] > half) { py[i] = half; vy[i] = -Math.abs(vy[i]); }
    if (pz[i] < -half) { pz[i] = -half; vz[i] = Math.abs(vz[i]); } else if (pz[i] > half) { pz[i] = half; vz[i] = -Math.abs(vz[i]); }
    if (flash[i] > 0) flash[i]--;
  }
  const t0 = performance.now();
  const r = ALGOS[effectiveAlg]();
  jsTime = performance.now() - t0;
  pairs = r.out; tests = r.t;
  for (let k = 0; k < pairs.length; k += 2) {
    const i = pairs[k], j = pairs[k + 1];
    let dx = px[j] - px[i], dy = py[j] - py[i], dz = pz[j] - pz[i];
    const d = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-6;
    dx /= d; dy /= d; dz /= d;
    const push = (rad[i] + rad[j] - d) * 0.5 + 0.001;
    px[i] -= dx * push; py[i] -= dy * push; pz[i] -= dz * push;
    px[j] += dx * push; py[j] += dy * push; pz[j] += dz * push;
    const vn = (vx[j] - vx[i]) * dx + (vy[j] - vy[i]) * dy + (vz[j] - vz[i]) * dz;
    if (vn < 0) {
      const imp = -(1 + 0.9) * vn / 2; totalEvents++;
      vx[i] -= imp * dx; vy[i] -= imp * dy; vz[i] -= imp * dz;
      vx[j] += imp * dx; vy[j] += imp * dy; vz[j] += imp * dz;
    }
    flash[i] = flash[j] = 14;
  }
}

function render(ov) {
  const c = new THREE.Color(), heat = view.overlay === 'HEAT', ly = layerY(), hmax = heatMax(ov);
  const rank = new Float32Array(N);
  if (effectiveAlg === 'SweepAndPrune' && sapOrder.length === N) sapOrder.forEach((id, r) => rank[id] = r / N);
  for (let i = 0; i < N; i++) {
    const cy = cellOf(py[i]);
    const hidden = heat && ly !== null && cy !== ly;      // cut-away: only the chosen layer's spheres
    dummy.position.set(px[i] * SCALE, py[i] * SCALE, pz[i] * SCALE);
    dummy.scale.setScalar(hidden ? 0 : rad[i] * SCALE);
    dummy.updateMatrix(); sphereMesh.setMatrixAt(i, dummy.matrix);
    if (flash[i] > 0) c.set(heat ? 0xffffff : 0xef4444);
    else if (heat) {
      if (view.spheres === 'GHOST') c.set(0xb6c5e0);
      else { const k = ov.cells.get(cellKey(cellOf(px[i]), cy, cellOf(pz[i]))); heatColor(k ? k.n / hmax : 0, c); }
    }
    else if (view.overlay === 'OFF' || effectiveAlg === 'BruteForce') c.set(0x38bdf8);
    else if (effectiveAlg === 'UniformGrid') {
      const k = ov.cells.get(cellKey(cellOf(px[i]), cy, cellOf(pz[i])));
      loadColor(k ? k.n / ov.maxN : 0, c);
    } else if (effectiveAlg === 'SpatialHashing') hashColor(bucketOf(cellOf(px[i]), cy, cellOf(pz[i])), c);
    else c.setHSL(0.55 + rank[i] * 0.3, 0.8, 0.55);
    sphereMesh.setColorAt(i, c);
  }
  sphereMesh.count = N;
  sphereMesh.instanceMatrix.needsUpdate = true;
  sphereMesh.instanceColor.needsUpdate = true;

  const arr = pairGeom.attributes.position.array, np = Math.min(pairs.length / 2, 3000);
  for (let k = 0; k < np; k++) {
    const i = pairs[2 * k], j = pairs[2 * k + 1];
    arr.set([px[i] * SCALE, py[i] * SCALE, pz[i] * SCALE, px[j] * SCALE, py[j] * SCALE, pz[j] * SCALE], k * 6);
  }
  pairGeom.setDrawRange(0, np * 2);
  pairGeom.attributes.position.needsUpdate = true;

  const half = space * SCALE / 2, size = space * SCALE;
  sweepPlane.scale.set(size, size, 1);
  sweepPlane.position.x = -half + ((performance.now() / 4000) % 1) * size;
}

function animate(now) {
  requestAnimationFrame(animate);
  frame++;
  physicsAndDetect();
  if (frame % 15 === 0) refreshDecision();
  if (frame % 6 === 0 || !window.__ov) window.__ov = updateOverlay();
  const ov = window.__ov;
  render(ov);
  if (frame % 6 === 0) updatePanel(ov);
  gq.tick(now || performance.now());
  controls.update();
  renderer.render(scene, camera);
}

applySphereMode();
generateScene();
chartRows = recordedRows();
drawChart(1);
requestAnimationFrame(animate);
