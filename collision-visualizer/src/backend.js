/* =====================================================================
   BACKEND CLIENT
   Browser  --HTTP/JSON-->  Vite proxy /api  -->  Flask (OpenMP/api_server.py :5000)
            --stdin-->  VisualizationRunner.exe (your C++ / OpenMP code)
            --stdout JSON-->  back to the browser
   ===================================================================== */
const BASE = '/api';

async function withTimeout(ms, fn) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), ms);
  try { return await fn(ctl.signal); } finally { clearTimeout(timer); }
}

/** Resolves to the server's /health JSON, or null if the backend is not reachable. */
export async function checkHealth() {
  try {
    return await withTimeout(1500, async (signal) => {
      const res = await fetch(`${BASE}/health`, { signal });
      return res.ok ? await res.json() : null;
    });
  } catch { return null; }
}

/**
 * Sends one scene snapshot to the C++ runner.
 * algorithm: 'AUTO' | 'BruteForce' | 'UniformGrid' | 'SpatialHashing' | 'SweepAndPrune'
 * mode: 'CPU' | 'OpenMP'
 * Returns { result, roundTripMs } or throws.
 */
export async function detectCollisions({ algorithm, mode, threads, cellSize, px, py, pz, rad, N, timeoutMs = 8000 }) {
  const spheres = new Array(N);
  for (let i = 0; i < N; i++) spheres[i] = { id: i, x: px[i], y: py[i], z: pz[i], radius: rad[i] };
  const body = JSON.stringify({ algorithm, mode, threads, cellSize, spheres });
  const t0 = performance.now();
  return withTimeout(timeoutMs, async (signal) => {
    const res = await fetch(`${BASE}/collision`, {
      method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body,
    });
    const json = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(json.error || `HTTP ${res.status}`);
    return { result: json, roundTripMs: performance.now() - t0 };
  });
}
