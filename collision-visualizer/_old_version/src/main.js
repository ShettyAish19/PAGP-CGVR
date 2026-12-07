import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/* =====================================================================
   GPU COLLISION DETECTION LABORATORY (PAgP Benchmark Interactive Sim)
   - Scene generation mirrors SceneGenerator.cpp (Uniform, Clustered, Sparse)
   - Broad-phase algorithms run live in-browser (JS ports)
   - SceneFeatures & AdaptiveSelector ported from C++
   - Cell Occupancy Heatmap Shader / Coloring (Priority 2)
   - CUDA Workload Queue & GPU Block Scheduler Simulation (Priority 1)
   - Benchmark comparisons using recorded OpenMP & CUDA CSV results
   ===================================================================== */

// ---------- Recorded benchmark data (from your CSVs) ----------
const OMP = {
  "BruteForce": {
    "1000": [1.426, 2.163, 1.973, 1.905, 1.502],
    "2000": [5.652, 8.24, 7.486, 6.526, 4.872],
    "5000": [38.129, 49.64, 43.096, 39.416, 28.874],
    "10000": [153.552, 195.747, 175.616, 159.621, 118.024]
  },
  "UniformGrid": {
    "UNIFORM": { "1000": [0.446, 0.551, 0.566, 0.653, 0.789], "2000": [0.864, 1.013, 1.071, 1.026, 1.277], "5000": [2.164, 2.26, 2.224, 2.28, 2.474], "10000": [5.046, 4.658, 4.244, 4.519, 4.719] },
    "CLUSTERED": { "1000": [0.486, 0.434, 0.392, 0.439, 0.465], "2000": [1.658, 1.279, 1.152, 1.246, 1.311], "5000": [9.377, 6.644, 5.776, 7.441, 6.888], "10000": [37.298, 25.249, 23.502, 27.034, 29.709] },
    "SPARSE": { "1000": [0.646, 0.798, 0.882, 0.992, 1.096], "2000": [1.412, 1.622, 1.703, 1.864, 2.178], "5000": [3.71, 4.392, 4.344, 4.845, 5.443], "10000": [7.462, 8.16, 8.306, 9.117, 10.322] }
  },
  "SpatialHashing": {
    "UNIFORM": { "1000": [0.302, 0.428, 0.432, 0.515, 0.626], "2000": [0.563, 0.734, 0.759, 0.775, 0.953], "5000": [1.489, 1.65, 1.539, 1.784, 1.815], "10000": [3.629, 3.676, 3.337, 3.534, 3.505] },
    "CLUSTERED": { "1000": [0.435, 0.446, 0.411, 0.466, 0.475], "2000": [1.535, 1.389, 1.28, 1.37, 1.37], "5000": [8.913, 7.643, 7.05, 8.647, 7.634], "10000": [36.055, 29.887, 27.946, 33.458, 30.753] },
    "SPARSE": { "1000": [0.42, 0.556, 0.623, 0.735, 0.828], "2000": [0.875, 1.083, 1.148, 1.438, 1.63], "5000": [2.212, 2.777, 2.917, 3.441, 3.8], "10000": [4.244, 5.016, 5.112, 6.109, 6.919] }
  },
  "SweepAndPrune": {
    "UNIFORM": { "1000": [0.206, 0.184, 0.165, 0.181, 0.208], "2000": [0.62, 0.559, 0.517, 0.498, 0.503], "5000": [2.827, 2.387, 2.123, 2.122, 1.882], "10000": [9.727, 7.725, 6.732, 6.825, 5.984] },
    "CLUSTERED": { "1000": [0.271, 0.253, 0.232, 0.243, 0.232], "2000": [0.956, 0.863, 0.754, 0.735, 0.675], "5000": [5.1, 4.381, 3.818, 3.688, 3.655], "10000": [19.056, 16.176, 13.646, 13.249, 11.743] },
    "SPARSE": { "1000": [0.133, 0.127, 0.173, 0.149, 0.161], "2000": [0.396, 0.389, 0.38, 0.395, 0.389], "5000": [1.576, 1.54, 1.364, 1.356, 1.251], "10000": [4.658, 3.938, 3.521, 3.695, 3.342] }
  }
};

const CUDA = {
  "CLUSTERED": { "1000": [0.551, 0.835], "2000": [2.169, 1.313], "5000": [10.194, 2.962] },
  "SPARSE":    { "1000": [0.510, 0.788], "2000": [1.065, 0.808], "5000": [2.551, 0.879] },
  "UNIFORM":   { "1000": [0.342, 0.709], "2000": [0.641, 0.781], "5000": [1.740, 0.856] }
};

// Real PAgP Adaptive Kernel results (Tesla T4)
const CUDA_ADAPTIVE = {
  CLUSTERED: {
    1000:  { base: 0.835, adap: 0.901 },
    2000:  { base: 1.313, adap: 1.147 },
    5000:  { base: 1.935, adap: 1.578 },  // 1.22x speedup
    10000: { base: 6.057, adap: 4.530 }   // 1.34x speedup
  },
  UNIFORM: {
    1000:  { base: 0.709, adap: 0.753 },
    2000:  { base: 0.781, adap: 0.862 },
    5000:  { base: 0.802, adap: 0.862 },  // 7% slower (task queue overhead)
    10000: { base: 1.891, adap: 2.014 }
  },
  SPARSE: {
    1000:  { base: 0.788, adap: 0.831 },
    2000:  { base: 0.808, adap: 0.879 },
    5000:  { base: 0.879, adap: 0.953 },
    10000: { base: 1.512, adap: 1.671 }
  }
};

const BENCH_SIZES = [1000, 2000, 5000, 10000];
const ALG_NAMES = {
  BruteForce: 'Brute Force',
  UniformGrid: 'Uniform Grid',
  SpatialHashing: 'Spatial Hashing',
  SweepAndPrune: 'Sweep-and-Prune'
};

// ---------- Constants ----------
const SPACE = 100, CELL = 16, MAX = 10000, AVAILABLE_THREADS = 16;
const SCALE = 0.2;
const API = 'http://127.0.0.1:5000/collision';

// Tesla T4 GPU Architecture constants
const GPU_SMS = 40;
const GPU_MAX_BLOCKS = GPU_SMS * 4; // 160 persistent worker blocks
const TILE_SIZE = 32;

// ---------- Three.js Scene Setup ----------
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0a101d);
const camera = new THREE.PerspectiveCamera(55, innerWidth / innerHeight, 0.1, 2000);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
document.body.appendChild(renderer.domElement);
document.body.style.margin = '0';
document.body.style.overflow = 'hidden';

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.AmbientLight(0xffffff, 1.4));
const sun = new THREE.DirectionalLight(0xffffff, 2);
sun.position.set(10, 15, 10);
scene.add(sun);

let floor = null, boundsBox = null;
function buildEnvironment(spaceSize) {
  if (floor) scene.remove(floor);
  if (boundsBox) scene.remove(boundsBox);
  const size = spaceSize * SCALE;
  floor = new THREE.GridHelper(size, Math.round(spaceSize / CELL * 2), 0x38bdf8, 0x1e293b);
  floor.position.y = -size / 2;
  scene.add(floor);
  boundsBox = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(size, size, size)),
    new THREE.LineBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.7 }));
  scene.add(boundsBox);
  camera.position.set(size * 0.95, size * 0.75, size * 1.15);
  controls.target.set(0, 0, 0);
  controls.update();
}

// ---------- Simulation State ----------
const px = new Float32Array(MAX), py = new Float32Array(MAX), pz = new Float32Array(MAX);
const vx = new Float32Array(MAX), vy = new Float32Array(MAX), vz = new Float32Array(MAX);
const rad = new Float32Array(MAX);
let N = 1000, dist = 'UNIFORM', space = SPACE, userAlg = 'AUTO';
let effectiveAlg = 'SweepAndPrune', features = null, decision = null;
let pairs = [], tests = 0, jsTime = 0, flash = new Uint8Array(MAX);
let totalEvents = 0, frame = 0, showOverlay = true;

function randn() { // Box-Muller transform for Gaussian distribution
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}

function generateScene() {
  space = dist === 'SPARSE' ? SPACE * 3 : SPACE; // 3x volume for SPARSE (matches SceneGenerator.cpp)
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
  flash.fill(0);
  totalEvents = 0;
  buildEnvironment(space);
  refreshDecision();
}

// ---------- Collision Algorithms (In-Browser Broadphase Ports) ----------
const hit = (i, j) => {
  const dx = px[i] - px[j], dy = py[i] - py[j], dz = pz[i] - pz[j], rr = rad[i] + rad[j];
  return dx * dx + dy * dy + dz * dz <= rr * rr;
};
const cellOf = (v) => Math.floor(v / CELL);
const cellKey = (x, y, z) => ((x + 64) * 128 + (y + 64)) * 128 + (z + 64);
const bucketOf = (x, y, z) => (((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) >>> 0) % 8192;

function bruteForce() {
  const out = []; let t = 0;
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      t++;
      if (hit(i, j)) out.push(i, j);
    }
  }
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
    for (let a = -1; a <= 1; a++) {
      for (let b = -1; b <= 1; b++) {
        for (let c = -1; c <= 1; c++) {
          const list = grid.get(cellKey(cx + a, cy + b, cz + c));
          if (!list) continue;
          for (const j of list) {
            if (j > i) {
              t++;
              if (hit(i, j)) out.push(i, j);
            }
          }
        }
      }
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
    for (let a = -1; a <= 1; a++) {
      for (let b = -1; b <= 1; b++) {
        for (let c = -1; c <= 1; c++) {
          const bk = bucketOf(cx + a, cy + b, cz + c);
          if (seen.includes(bk) || !table[bk]) continue;
          seen.push(bk);
          for (const j of table[bk]) {
            if (j > i) {
              t++;
              if (hit(i, j)) out.push(i, j);
            }
          }
        }
      }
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
      t++;
      if (hit(i, j)) out.push(i, j);
    }
  }
  return { out, t };
}

const ALGOS = {
  BruteForce: bruteForce,
  UniformGrid: uniformGrid,
  SpatialHashing: spatialHashing,
  SweepAndPrune: sweepAndPrune
};

// ---------- Scene Features & Adaptive Decision (C++ Port) ----------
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
  const mean = counts.reduce((a, b) => a + b, 0) / Math.max(cells, 1);
  const variance = counts.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(cells, 1);
  return {
    objectCount: N, volume, spatialDensity: density, cells, mean,
    maxOcc: Math.max(...counts, 0), variance, cv: Math.sqrt(variance) / Math.max(mean, 1e-6)
  };
}

function selectAlgorithm(f) {
  if (f.objectCount >= 10000 && f.spatialDensity < 0.0005)
    return ['SpatialHashing', 'Rule 1: large sparse scene (N>=10000, density<0.0005)'];
  if (f.objectCount < 1500) return ['SweepAndPrune', 'Rule 2: small scene (N<1500)'];
  if (f.spatialDensity < 0.0005) return ['SweepAndPrune', 'Rule 3: sparse scene (density<0.0005)'];
  if (f.cv > 1.1) return ['SweepAndPrune', 'Rule 4: highly non-uniform occupancy (CV>1.1)'];
  if (f.objectCount >= 5000) return ['SpatialHashing', 'Rule 5: large non-sparse scene (N>=5000)'];
  return ['UniformGrid', 'Rule 6: intermediate uniform workload'];
}

function selectThreadCount(f) {
  let t = f.objectCount >= 10000 ? 16 : f.objectCount >= 5000 ? 8 : f.objectCount >= 2000 ? 4 : 1;
  if (f.cv > 1.5 && t > 2) t = Math.max(2, Math.floor(t / 2));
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

// ---------- CELL OCCUPANCY HEATMAP GRADIENT (Priority 2) ----------
// Smooth multi-stop thermal gradient: Cool Blue (0.0) -> Cyan -> Green -> Orange -> Warm Red (1.0)
function heatmapColor(t, c) {
  const clamped = Math.max(0, Math.min(1, t));
  const stops = [
    [0.141, 0.506, 0.890],  // Blue   #2481e3 (low occupancy)
    [0.063, 0.773, 0.773],  // Cyan   #10c5c5
    [0.157, 0.820, 0.314],  // Green  #28d150
    [0.980, 0.647, 0.000],  // Orange #faa500
    [0.937, 0.200, 0.200]   // Red    #ef3333 (peak hot-cell occupancy)
  ];
  const idx = Math.min(Math.floor(clamped * (stops.length - 1)), stops.length - 2);
  const frac = clamped * (stops.length - 1) - idx;
  const a = stops[idx], b = stops[idx + 1];
  c.setRGB(a[0] + frac * (b[0] - a[0]), a[1] + frac * (b[1] - a[1]), a[2] + frac * (b[2] - a[2]));
  return c;
}

function hashColor(b, c) {
  c.setHSL((b * 0.61803) % 1, 0.8, 0.55);
  return c;
}

// ---------- 3D Rendering Objects ----------
const sphereMesh = new THREE.InstancedMesh(
  new THREE.SphereGeometry(1, 14, 10),
  new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.35, metalness: 0.1 }),
  MAX
);
sphereMesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(MAX * 3), 3);
scene.add(sphereMesh);
const dummy = new THREE.Object3D(), col = new THREE.Color();

const pairGeom = new THREE.BufferGeometry();
pairGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3000 * 6), 3));
const pairLines = new THREE.LineSegments(pairGeom, new THREE.LineBasicMaterial({ color: 0xef4444 }));
pairLines.frustumCulled = false;
scene.add(pairLines);

const overlay = new THREE.LineSegments(
  new THREE.BufferGeometry(),
  new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.85 })
);
overlay.frustumCulled = false;
scene.add(overlay);

const sweepPlane = new THREE.Mesh(
  new THREE.PlaneGeometry(1, 1),
  new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.18, side: THREE.DoubleSide, depthWrite: false })
);
sweepPlane.rotation.y = Math.PI / 2;
scene.add(sweepPlane);

const BOX_EDGES = (() => {
  const c = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]];
  const e = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  return e.flatMap(([a, b]) => [...c[a], ...c[b]]);
})();

function updateOverlay() {
  const cells = new Map();
  for (let i = 0; i < N; i++) {
    const x = cellOf(px[i]), y = cellOf(py[i]), z = cellOf(pz[i]);
    const k = cellKey(x, y, z);
    const e = cells.get(k) || { x, y, z, n: 0 };
    e.n++;
    cells.set(k, e);
  }
  const maxN = Math.max(...[...cells.values()].map(c => c.n), 1);
  const showCells = showOverlay && (effectiveAlg === 'UniformGrid' || effectiveAlg === 'SpatialHashing');
  sweepPlane.visible = showOverlay && effectiveAlg === 'SweepAndPrune';

  if (!showCells) {
    overlay.visible = false;
  } else {
    overlay.visible = true;
    const pos = [], colors = [], c = new THREE.Color();
    for (const cell of cells.values()) {
      if (effectiveAlg === 'UniformGrid') {
        heatmapColor(cell.n / maxN, c);
      } else {
        hashColor(bucketOf(cell.x, cell.y, cell.z), c);
      }
      for (let v = 0; v < BOX_EDGES.length; v += 3) {
        pos.push(
          (cell.x + BOX_EDGES[v]) * CELL * SCALE,
          (cell.y + BOX_EDGES[v + 1]) * CELL * SCALE,
          (cell.z + BOX_EDGES[v + 2]) * CELL * SCALE
        );
        colors.push(c.r, c.g, c.b);
      }
    }
    overlay.geometry.dispose();
    overlay.geometry = new THREE.BufferGeometry();
    overlay.geometry.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    overlay.geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  }
  return { cells, maxN };
}

// ---------- UI Panels (Non-Overlapping Layout) ----------
const css = document.createElement('style');
css.textContent = `
  * { box-sizing: border-box; }
  .p {
    position: fixed;
    background: rgba(10, 18, 36, 0.94);
    border: 1px solid #334155;
    border-radius: 10px;
    color: #e2e8f0;
    font: 12px/1.5 Arial, sans-serif;
    padding: 12px 14px;
    z-index: 10;
    box-shadow: 0 8px 24px rgba(0,0,0,0.5);
    backdrop-filter: blur(6px);
  }
  .p h4 { margin: 0 0 6px; color: #38bdf8; font-size: 11px; letter-spacing: 0.8px; text-transform: uppercase; }
  .p select, .p button {
    background: #1e293b; color: #e2e8f0; border: 1px solid #38bdf8; border-radius: 5px;
    padding: 4px 8px; cursor: pointer; font-size: 11px; transition: background 0.15s;
  }
  .p select:hover, .p button:hover { background: #334155; }
  .p button.on { background: #38bdf8; color: #0f172a; font-weight: bold; }
  .k { color: #94a3b8; }
  .v { color: #fff; font-weight: bold; }
  .warn { color: #facc15; }
  .good { color: #4ade80; }
  .bad { color: #f87171; }
  .gpu-legend { display: flex; gap: 8px; flex-wrap: wrap; font-size: 10px; margin-top: 5px; }
  .gpu-legend span { display: flex; align-items: center; gap: 4px; }
  .gpu-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; }
`;
document.head.appendChild(css);

function panel(style, html) {
  const d = document.createElement('div');
  d.className = 'p';
  d.style.cssText = style;
  d.innerHTML = html;
  document.body.appendChild(d);
  return d;
}

// 1. TOP-LEFT: Metrics & SceneFeatures
const left = panel('top:16px;left:16px;width:290px', '');

// 2. TOP-RIGHT: Configuration
const right = panel('top:16px;right:16px;width:290px', `
  <h4>CONFIGURATION</h4>
  Algorithm<br>
  <select id="alg" style="width:100%;margin:4px 0 8px">
    <option value="AUTO">Auto (Scene-Adaptive)</option>
    <option value="BruteForce">Brute Force</option>
    <option value="UniformGrid">Uniform Grid</option>
    <option value="SpatialHashing">Spatial Hashing</option>
    <option value="SweepAndPrune">Sweep-and-Prune</option>
  </select>
  Scene distribution<br>
  <div style="display:flex;gap:4px;margin:4px 0 8px">
    <button data-d="UNIFORM" class="on" style="flex:1">Uniform</button>
    <button data-d="CLUSTERED" style="flex:1">Clustered</button>
    <button data-d="SPARSE" style="flex:1">Sparse</button>
  </div>
  Spheres: <span class="v" id="nv">1000</span><br>
  <input id="ns" type="range" min="100" max="${MAX}" step="100" value="1000" style="width:100%">
  <div style="display:flex;gap:6px;margin-top:8px">
    <button id="reg" style="flex:1">Regenerate Scene</button>
    <button id="ov" style="flex:1">Hide Heatmap</button>
  </div>
`);

// 3. MID-RIGHT (Below Configuration): CUDA Workload Queue Panel (Priority 1)
const gpuPanel = panel('top:250px;right:16px;width:290px', `
  <h4>CUDA WORKLOAD QUEUE (Tesla T4 · 40 SMs)</h4>
  <div style="display:flex;gap:4px;margin-bottom:6px">
    <button id="gpu-base" class="on" style="flex:1">Baseline</button>
    <button id="gpu-adap" style="flex:1">Adaptive (t32)</button>
    <button id="gpu-comp" style="flex:1">Compare</button>
  </div>
  <canvas id="gpuc" width="262" height="150" style="width:100%;height:150px;background:#0d1527;border-radius:4px;display:block"></canvas>
  <div class="gpu-legend">
    <span><i style="background:#ef4444"></i>Overloaded</span>
    <span><i style="background:#4ade80"></i>Balanced</span>
    <span><i style="background:#475569"></i>Idle</span>
    <span><i style="background:#facc15"></i>Queued</span>
  </div>
  <div id="gput" style="font-size:11px;margin-top:6px;line-height:1.4"></div>
`);

// 4. BOTTOM-CENTER: Execution Time Benchmark Comparison
const bottom = panel('bottom:16px;left:50%;transform:translateX(-50%);width:660px', `
  <h4>EXECUTION TIME: SEQUENTIAL CPU vs OPENMP vs CUDA</h4>
  <canvas id="cv" width="630" height="160" style="display:block"></canvas>
  <div style="display:flex;justify-content:space-between;align-items:center;margin-top:4px">
    <span id="src" class="k" style="font-size:11px"></span>
    <button id="run">Run Benchmark Comparison</button>
  </div>
  <div id="note" class="k" style="font-size:11px;margin-top:2px"></div>
`);

const $ = (id) => document.getElementById(id);

// ---------- Event Handling ----------
$('alg').onchange = (e) => { userAlg = e.target.value; refreshDecision(); drawChart(1); };
right.querySelectorAll('[data-d]').forEach(b => b.onclick = () => {
  right.querySelectorAll('[data-d]').forEach(x => x.classList.remove('on'));
  b.classList.add('on');
  dist = b.dataset.d;
  generateScene();
  drawChart(1);
});
$('ns').oninput = (e) => { N = +e.target.value; $('nv').textContent = N; generateScene(); drawChart(1); };
$('reg').onclick = () => { generateScene(); drawChart(1); };
$('ov').onclick = (e) => {
  showOverlay = !showOverlay;
  e.target.textContent = showOverlay ? 'Hide Heatmap' : 'Show Heatmap';
};

let gpuMode = 'baseline'; // 'baseline' | 'adaptive' | 'compare'
let gpuAnimPhase = 0;
const gpuBtns = [$('gpu-base'), $('gpu-adap'), $('gpu-comp')];
gpuBtns.forEach(btn => {
  btn.onclick = () => {
    gpuBtns.forEach(b => b.classList.remove('on'));
    btn.classList.add('on');
    gpuMode = btn.id === 'gpu-base' ? 'baseline' : btn.id === 'gpu-adap' ? 'adaptive' : 'compare';
    gpuAnimPhase = 0;
  };
});

// ---------- Execution Time Comparison Chart ----------
let chartRows = [], chartSource = 'recorded', chartProgress = 1;

function nearestSize(n) {
  return BENCH_SIZES.reduce((a, b) => Math.abs(b - n) < Math.abs(a - n) ? b : a);
}

function recordedRows() {
  const size = nearestSize(N), alg = effectiveAlg;
  const t = OMP[alg][dist] ? OMP[alg][dist][size] : OMP.BruteForce[size];
  const rows = [
    { label: 'Sequential CPU', ms: t[0], color: '#94a3b8' },
    { label: 'OpenMP 2T', ms: t[1], color: '#38bdf8' },
    { label: 'OpenMP 4T', ms: t[2], color: '#38bdf8' },
    { label: 'OpenMP 8T', ms: t[3], color: '#38bdf8' },
    { label: 'OpenMP 16T', ms: t[4], color: '#38bdf8' }
  ];
  const cu = CUDA[dist] && CUDA[dist][size];
  if (cu) {
    rows.push({
      label: 'CUDA (Uniform Grid)', ms: cu[1], color: '#a3e635',
      extra: `CPU ${cu[0].toFixed(3)} ms → CUDA ${cu[1].toFixed(3)} ms (${(cu[0] / cu[1]).toFixed(2)}x)`
    });
  } else {
    rows.push({ label: 'CUDA (not measured)', ms: 0, color: '#475569', extra: 'Measured at 1k, 2k, 5k' });
  }
  return rows;
}

function drawChart(p) {
  if (p === 1 && !$('run').disabled) {
    chartRows = recordedRows();
    chartSource = 'recorded';
  }
  const cv = $('cv'), g = cv.getContext('2d'), rows = chartRows;
  g.clearRect(0, 0, cv.width, cv.height);
  const max = Math.max(...rows.map(r => r.ms), 0.001), base = rows[0].ms;
  const bw = 74, gap = 14, top = 20, h = 95;
  g.font = '10px Arial';
  g.textAlign = 'center';

  rows.forEach((r, i) => {
    const x = 8 + i * (bw + gap), bh = (r.ms / max) * h * p;
    g.fillStyle = r.color;
    g.fillRect(x, top + h - bh, bw, bh);
    g.fillStyle = '#e2e8f0';
    g.fillText(r.ms ? r.ms.toFixed(3) + ' ms' : 'n/a', x + bw / 2, top + h - bh - 10);
    if (r.ms && i > 0 && r.label.startsWith('OpenMP')) {
      const s = base / r.ms;
      g.fillStyle = s >= 1 ? '#4ade80' : '#facc15';
      g.fillText(s.toFixed(2) + 'x', x + bw / 2, top + h - bh - 1);
    }
    g.fillStyle = '#94a3b8';
    g.fillText(r.label.replace(' (', '\n(').split('\n')[0], x + bw / 2, top + h + 13);
    if (r.label.includes('(')) g.fillText('(' + r.label.split('(')[1], x + bw / 2, top + h + 24);
  });

  g.textAlign = 'left';
  g.fillStyle = '#e2e8f0';
  g.font = 'bold 11px Arial';
  g.fillText(`${ALG_NAMES[effectiveAlg]} | ${dist} | ${nearestSize(N)} spheres`, 8, 12);
  $('src').innerHTML = chartSource === 'live'
    ? '<span class="good">Source: live backend (median of 3)</span>'
    : 'Source: recorded benchmark data (OpenMP/csv, CUDA/results)';
  const cuda = rows.find(r => r.extra);
  const slow = rows.slice(1, 5).every(r => r.ms >= base);
  $('note').textContent = (cuda ? cuda.extra + '. ' : '') +
    (slow ? 'OpenMP is slower here: thread start-up cost exceeds small workload.' : '');
}

async function backendTime(mode, threads) {
  const ctl = new AbortController();
  const to = setTimeout(() => ctl.abort(), 2000);
  try {
    const times = [];
    for (let r = 0; r < 3; r++) {
      const res = await fetch(API, {
        method: 'POST', signal: ctl.signal,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          algorithm: effectiveAlg, mode, threads, cellSize: CELL,
          spheres: Array.from({ length: N }, (_, i) => ({ id: i, x: px[i], y: py[i], z: pz[i], radius: rad[i] }))
        })
      });
      if (!res.ok) return null;
      times.push(Number((await res.json()).executionTimeMs));
    }
    return times.sort((a, b) => a - b)[1];
  } catch {
    return null;
  } finally {
    clearTimeout(to);
  }
}

async function runComparison() {
  $('run').disabled = true;
  $('src').textContent = 'Connecting to backend...';
  const rows = recordedRows();
  const cfg = [['CPU', 1], ['OpenMP', 2], ['OpenMP', 4], ['OpenMP', 8], ['OpenMP', 16]];
  let live = true;
  for (let i = 0; i < cfg.length && live; i++) {
    const ms = await backendTime(cfg[i][0], cfg[i][1]);
    if (ms === null || isNaN(ms)) live = false; else rows[i].liveMs = ms;
  }
  if (live) rows.slice(0, 5).forEach(r => r.ms = r.liveMs);
  chartSource = live ? 'live' : 'recorded';
  chartRows = rows;
  const start = performance.now();
  await new Promise(res => {
    (function step() {
      chartProgress = Math.min(1, (performance.now() - start) / 900);
      drawChart(chartProgress);
      chartProgress < 1 ? requestAnimationFrame(step) : res();
    })();
  });
  $('run').disabled = false;
}
$('run').onclick = runComparison;

// ---------- CUDA WORKLOAD QUEUE VISUALIZATION (Priority 1) ----------
function buildGpuData(ov) {
  const cells = [...ov.cells.entries()].sort((a, b) => b[1].n - a[1].n);
  const works = cells.map(([, c]) => c.n * (c.n - 1) / 2);
  const total = works.reduce((a, b) => a + b, 0);
  const maxWork = Math.max(...works, 1);
  const avgWork = total / Math.max(cells.length, 1);

  // Baseline: 1 block per cell (cap at 36 blocks for clean canvas view)
  const baselineCells = cells.slice(0, 36);
  const baselineWork = baselineCells.map(([, c]) => c.n * (c.n - 1) / 2);

  // Adaptive: split into tiles of size 32
  const taskList = [];
  for (const [, c] of cells) {
    const tiles = Math.ceil(c.n / TILE_SIZE);
    for (let ti = 0; ti < tiles; ti++) {
      for (let tj = ti; tj < tiles; tj++) {
        taskList.push({ work: TILE_SIZE * TILE_SIZE, cellOcc: c.n });
      }
    }
  }
  const persistentBlocks = Math.min(taskList.length, GPU_MAX_BLOCKS);
  const blockLoad = new Array(persistentBlocks).fill(0);
  taskList.forEach((t, i) => { blockLoad[i % persistentBlocks] += t.work; });
  const maxBlockLoad = Math.max(...blockLoad, 1);

  // Real benchmark recorded numbers for nearest size
  const sz = nearestSize(N);
  const adaptData = CUDA_ADAPTIVE[dist] && CUDA_ADAPTIVE[dist][sz];
  const baseMs = adaptData ? adaptData.base : null;
  const adapMs = adaptData ? adaptData.adap : null;
  const speedup = (baseMs && adapMs) ? baseMs / adapMs : null;

  return {
    cells, works, total, maxWork, avgWork,
    baselineCells, baselineWork,
    taskList, persistentBlocks, blockLoad, maxBlockLoad,
    baseMs, adapMs, speedup, sz
  };
}

function drawGpuBaseline(g, x, y, w, h, data) {
  const { baselineCells, baselineWork, maxWork, avgWork } = data;
  const n = baselineCells.length;
  if (n === 0) return;

  g.fillStyle = '#0f172a';
  g.fillRect(x, y, w, h);

  const bw = Math.max(2, Math.floor((w - 2) / n) - 1);
  const threshold = avgWork * 2; // >2x average work = overloaded

  baselineWork.forEach((work, i) => {
    const bh = Math.max(1, (work / maxWork) * (h - 16));
    const bx = x + 1 + i * (bw + 1);
    const by = y + h - 2 - bh;
    const overloaded = work > threshold;
    g.fillStyle = overloaded ? '#ef4444' : (work > 0 ? '#4ade80' : '#475569');
    g.fillRect(bx, by, bw, bh);
  });

  // Average line (dashed yellow)
  const avgH = (avgWork / maxWork) * (h - 16);
  g.strokeStyle = '#facc15';
  g.lineWidth = 1;
  g.setLineDash([3, 2]);
  g.beginPath();
  g.moveTo(x, y + h - 2 - avgH);
  g.lineTo(x + w, y + h - 2 - avgH);
  g.stroke();
  g.setLineDash([]);
}

function drawGpuAdaptive(g, x, y, w, h, data, animPhase) {
  const { persistentBlocks, blockLoad, maxBlockLoad, taskList } = data;
  if (persistentBlocks === 0) return;

  g.fillStyle = '#0f172a';
  g.fillRect(x, y, w, h);

  // Top queue bar
  const queueH = 10;
  const totalTasks = taskList.length;
  const dispatched = Math.round(totalTasks * Math.min(animPhase * 1.4, 1.0));
  const queueFrac = Math.max(0, (totalTasks - dispatched) / Math.max(totalTasks, 1));
  g.fillStyle = '#1e293b';
  g.fillRect(x + 1, y + 1, w - 2, queueH);
  g.fillStyle = '#facc15';
  g.fillRect(x + 1, y + 1, Math.round((w - 2) * queueFrac), queueH);

  // Persistent worker block bars
  const barAreaH = h - queueH - 4;
  const bw = Math.max(2, Math.floor((w - 2) / persistentBlocks) - 1);

  blockLoad.forEach((load, i) => {
    const filled = load * Math.min(animPhase * 1.5, 1.0);
    const bh = Math.max(1, (filled / maxBlockLoad) * (barAreaH - 4));
    const bx = x + 1 + i * (bw + 1);
    const by = y + queueH + 2 + barAreaH - bh;
    g.fillStyle = '#4ade80';
    g.fillRect(bx, by, bw, bh);
  });
}

function drawGpuPanel(ov) {
  const cv = $('gpuc');
  if (!cv) return;
  const g = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  g.clearRect(0, 0, W, H);

  if (!ov || ov.cells.size === 0) {
    g.fillStyle = '#94a3b8';
    g.font = '10px Arial';
    g.textAlign = 'center';
    g.fillText('No cell data available', W / 2, H / 2);
    return;
  }

  const data = buildGpuData(ov);
  const { baseMs, adapMs, speedup, sz, maxWork, avgWork, persistentBlocks, taskList } = data;

  if (gpuMode !== 'baseline') {
    gpuAnimPhase = Math.min(gpuAnimPhase + 0.012, 1.0);
  }

  const LABEL_H = 14;
  g.font = '10px Arial';

  if (gpuMode === 'baseline') {
    g.fillStyle = '#38bdf8';
    g.textAlign = 'left';
    g.fillText('BASELINE (1 block / cell · imbalanced)', 4, 10);
    drawGpuBaseline(g, 2, LABEL_H, W - 4, H - LABEL_H - 2, data);
  } else if (gpuMode === 'adaptive') {
    g.fillStyle = '#a3e635';
    g.textAlign = 'left';
    g.fillText(`ADAPTIVE (${persistentBlocks} blocks · ${taskList.length} tiles)`, 4, 10);
    drawGpuAdaptive(g, 2, LABEL_H, W - 4, H - LABEL_H - 2, data, gpuAnimPhase);
  } else {
    // Compare (side-by-side)
    const halfW = Math.floor((W - 8) / 2);
    g.fillStyle = '#ef4444';
    g.textAlign = 'left';
    g.fillText('BASELINE', 4, 10);
    drawGpuBaseline(g, 2, LABEL_H, halfW, H - LABEL_H - 2, data);

    g.fillStyle = '#a3e635';
    g.fillText('ADAPTIVE', halfW + 6, 10);
    drawGpuAdaptive(g, halfW + 6, LABEL_H, halfW, H - LABEL_H - 2, data, gpuAnimPhase);
  }

  // Summary statistics
  const imbalRatio = maxWork / Math.max(avgWork, 1);
  let txt = `<span class="k">Occupied cells:</span> <span class="v">${data.cells.length}</span> | `
    + `<span class="k">Imbalance:</span> <span class="${imbalRatio > 5 ? 'bad' : 'good'} v">${imbalRatio.toFixed(1)}x</span><br>`;

  if (baseMs && adapMs) {
    const isFaster = adapMs < baseMs;
    txt += `<span class="k">Benchmark (N=${sz}):</span> `
      + `Base <span class="v">${baseMs.toFixed(3)}ms</span> → `
      + `Adap <span class="${isFaster ? 'good' : 'warn'} v">${adapMs.toFixed(3)}ms</span> `
      + `<span class="${isFaster ? 'good' : 'warn'} v">(${speedup.toFixed(2)}x ${isFaster ? 'speedup ✓' : 'overhead'})</span>`;
  } else {
    txt += `<span class="k">Benchmark: baseline vs adaptive tiling active</span>`;
  }
  $('gput').innerHTML = txt;
}

// ---------- Update Left Metrics Panel ----------
function updateLeftPanel() {
  const bf = N * (N - 1) / 2;
  const pruned = 100 * (1 - tests / bf);
  left.innerHTML = `
    <h4>COLLISION LAB</h4>
    <span class="k">Active algorithm:</span> <span class="v">${ALG_NAMES[effectiveAlg]}${userAlg === 'AUTO' ? ' (auto)' : ''}</span><br>
    <span class="k">Spheres:</span> <span class="v">${N}</span> &nbsp;
    <span class="k">Scene:</span> <span class="v">${dist}</span><br>
    <span class="k">Live narrow-phase tests:</span> <span class="v">${tests.toLocaleString()}</span><br>
    <span class="k">Brute-force pairs:</span> <span class="v">${bf.toLocaleString()}</span><br>
    <span class="k">Pairs pruned:</span> <span class="v">${pruned.toFixed(2)}%</span><br>
    <span class="k">Collisions:</span> <span style="color:#f87171" class="v">${pairs.length / 2}</span> &nbsp;
    <span class="k">Events:</span> <span class="v">${totalEvents}</span><br>
    <span class="k">Step time:</span> <span class="v">${jsTime.toFixed(2)} ms</span>
    <hr style="border-color:#334155;margin:8px 0">
    <h4>SCENE FEATURES</h4>
    <span class="k">Density:</span> <span class="v">${features.spatialDensity.toExponential(2)}</span><br>
    <span class="k">Occupied cells:</span> <span class="v">${features.cells}</span><br>
    <span class="k">Mean / max occupancy:</span> <span class="v">${features.mean.toFixed(2)} / ${features.maxOcc}</span><br>
    <span class="k">Occupancy CV:</span> <span class="v">${features.cv.toFixed(2)}</span><br>
    <span class="k">Feature extraction:</span> <span class="v">${(features.featureMs ?? decision.featureMs).toFixed(3)} ms</span>
    <hr style="border-color:#334155;margin:8px 0">
    <h4>ADAPTIVE SELECTOR</h4>
    <span class="v">${ALG_NAMES[decision.alg]}</span>, ${decision.threads} OpenMP thread(s)<br>
    <span class="warn" style="font-size:11px">${decision.reason}</span>
  `;
}

// ---------- Main Simulation Loop ----------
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

  // Elastic collision response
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
      const imp = -(1 + 0.9) * vn / 2;
      totalEvents++;
      vx[i] -= imp * dx; vy[i] -= imp * dy; vz[i] -= imp * dz;
      vx[j] += imp * dx; vy[j] += imp * dy; vz[j] += imp * dz;
    }
    flash[i] = flash[j] = 14;
  }
}

function render(ov) {
  const c = new THREE.Color();
  const rank = new Float32Array(N);
  if (effectiveAlg === 'SweepAndPrune' && sapOrder.length === N) {
    sapOrder.forEach((id, r) => rank[id] = r / N);
  }

  for (let i = 0; i < N; i++) {
    dummy.position.set(px[i] * SCALE, py[i] * SCALE, pz[i] * SCALE);
    dummy.scale.setScalar(rad[i] * SCALE);
    dummy.updateMatrix();
    sphereMesh.setMatrixAt(i, dummy.matrix);

    if (flash[i] > 0) {
      c.set(0xef4444);
    } else if (showOverlay) {
      // Shading based on Cell Occupancy Heatmap (Priority 2)
      const cellData = ov.cells.get(cellKey(cellOf(px[i]), cellOf(py[i]), cellOf(pz[i])));
      heatmapColor(cellData ? cellData.n / ov.maxN : 0, c);
    } else {
      c.set(0x38bdf8);
    }
    sphereMesh.setColorAt(i, c);
  }

  sphereMesh.count = N;
  sphereMesh.instanceMatrix.needsUpdate = true;
  sphereMesh.instanceColor.needsUpdate = true;

  // Collision pair lines
  const arr = pairGeom.attributes.position.array, np = Math.min(pairs.length / 2, 3000);
  for (let k = 0; k < np; k++) {
    const i = pairs[2 * k], j = pairs[2 * k + 1];
    arr.set([
      px[i] * SCALE, py[i] * SCALE, pz[i] * SCALE,
      px[j] * SCALE, py[j] * SCALE, pz[j] * SCALE
    ], k * 6);
  }
  pairGeom.setDrawRange(0, np * 2);
  pairGeom.attributes.position.needsUpdate = true;

  // Sweep plane animation for Sweep-and-Prune
  const half = space * SCALE / 2, size = space * SCALE;
  sweepPlane.scale.set(size, size, 1);
  sweepPlane.position.x = -half + ((performance.now() / 4000) % 1) * size;
}

function animate() {
  requestAnimationFrame(animate);
  frame++;
  physicsAndDetect();
  if (frame % 15 === 0) refreshDecision();

  let ov = window.__ov || { cells: new Map(), maxN: 1 };
  if (frame % 6 === 0 || !window.__ov) {
    ov = window.__ov = updateOverlay();
  }

  render(ov);

  if (frame % 6 === 0) {
    updateLeftPanel();
    drawGpuPanel(ov);
  }

  controls.update();
  renderer.render(scene, camera);
}

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

// ---------- Initialization ----------
generateScene();
chartRows = recordedRows();
drawChart(1);
animate();
