/* Pure workload maths (no DOM), shared by the visualizer and the validation script.
   aabbCellCounts  = how the CUDA grid inserts spheres (UniformGridCUDA.cu countEntriesKernel /
                     generateEntriesKernel): a sphere is added to EVERY cell its bounding box overlaps.
   centreCellCounts = how SceneFeatures.cpp (CPU selector) counts: one cell per sphere centre.
   Math.fround keeps the float32 arithmetic of the C++/CUDA code, so cell boundaries agree. */
const f = Math.fround;
const key = (x, y, z) => ((x + 512) * 1024 + (y + 512)) * 1024 + (z + 512);

export function aabbCellCounts(px, py, pz, rad, N, cell = 16) {
  const m = new Map();
  for (let i = 0; i < N; i++) {
    const r = rad[i];
    const x0 = Math.floor(f(f(px[i] - r) / cell)), x1 = Math.floor(f(f(px[i] + r) / cell));
    const y0 = Math.floor(f(f(py[i] - r) / cell)), y1 = Math.floor(f(f(py[i] + r) / cell));
    const z0 = Math.floor(f(f(pz[i] - r) / cell)), z1 = Math.floor(f(f(pz[i] + r) / cell));
    for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) for (let z = z0; z <= z1; z++) {
      const k = key(x, y, z); m.set(k, (m.get(k) || 0) + 1);
    }
  }
  return m;                                   // Map(cellKey -> sphere entries in that cell)
}

export function centreCellCounts(px, py, pz, N, cell = 16) {
  const m = new Map();
  for (let i = 0; i < N; i++) {
    const k = key(Math.floor(f(px[i] / cell)), Math.floor(f(py[i] / cell)), Math.floor(f(pz[i] / cell)));
    m.set(k, (m.get(k) || 0) + 1);
  }
  return m;
}

// Same definitions as CellWorkloadStats.cuh / workload_analysis.cpp
export function workloadStats(countMap) {
  let occupied = 0, total = 0, max = 0, maxN = 0;
  for (const n of countMap.values()) {
    if (n <= 0) continue;
    occupied++; maxN = Math.max(maxN, n);
    const w = n * (n - 1) / 2; total += w; max = Math.max(max, w);
  }
  const avg = occupied ? total / occupied : 0;
  return { occupied, total, max, avg, imbalance: avg > 0 ? max / avg : 0, maxN };
}
