/* =====================================================================
   CUDA WORKLOAD QUEUE VISUALISATION
   Mirrors the two kernels in CUDA/src:
     BASELINE  UniformGridCUDA.cu          collisionKernel<<<cellCount,128>>>
               one block per grid cell; thread t handles rows t, t+128, ...
     ADAPTIVE  AdaptiveUniformGridCUDA.cu  adaptiveWorkQueueKernel
               a global atomic queue of {cell, tileI, tileJ} tasks; each
               resident block fetches one task at a time (atomicAdd).
   Both are replayed on the same G resident blocks from the live scene's
   real per-cell sphere counts. The timeline is a MODEL (not a GPU trace):
     task time = pair tests on the slowest thread (the critical path)
                 + a small fixed overhead (block launch / queue fetch+sync)
   It covers the kernel phase only; host-side task-list construction and
   upload are NOT modelled (that cost is why the selector keeps BASELINE
   for light scenes).
   ===================================================================== */
export { baselineTasks, adaptiveTasks };
const THREADS = 128, OVH_BASE = 2, OVH_TASK = 8;
const fmt = (n) => Math.round(n).toLocaleString();

function baselineTasks(counts) {
  const dur = [], work = [];
  for (const n of counts) {
    if (n < 2) continue;                       // 0/1-sphere cells exit immediately
    let t = 0;                                  // thread 0 owns rows 0,128,256..: the slowest thread
    for (let i = 0; i < n; i += THREADS) t += n - 1 - i;
    dur.push(t + OVH_BASE); work.push(n * (n - 1) / 2);
  }
  return { dur: Float32Array.from(dur), work: Float32Array.from(work) };
}

function adaptiveTasks(counts, tile) {
  const dur = [], work = [];
  for (const n of counts) {
    if (n < 2) continue;
    const tc = Math.ceil(n / tile);
    for (let ti = 0; ti < tc; ti++) {
      const rows = Math.min(tile, n - ti * tile);
      for (let tj = ti; tj < tc; tj++) {
        const cols = Math.min(tile, n - tj * tile);
        if (ti === tj) { dur.push(Math.max(0, cols - 1) + OVH_TASK); work.push(cols * (cols - 1) / 2); }
        else { dur.push(cols + OVH_TASK); work.push(rows * cols); }
      }
    }
  }
  return { dur: Float32Array.from(dur), work: Float32Array.from(work) };
}

// In-order dispatch to the earliest-free block (hardware block scheduler / atomic queue behave alike).
function simulate(tasks, G) {
  const T = tasks.dur.length, dur = tasks.dur;
  const start = new Float32Array(T), blk = new Uint16Array(T), lb = new Float32Array(T);
  const free = new Float64Array(G), acc = new Float64Array(G);
  for (let k = 0; k < T; k++) {
    let b = 0, m = free[0];
    for (let j = 1; j < G; j++) if (free[j] < m) { m = free[j]; b = j; }
    start[k] = m; blk[k] = b; lb[k] = acc[b];
    free[b] = m + dur[k]; acc[b] += dur[k];
  }
  const lens = new Int32Array(G);
  for (let k = 0; k < T; k++) lens[blk[k]]++;
  const lists = Array.from({ length: G }, (_, b) => new Int32Array(lens[b])), fill = new Int32Array(G);
  for (let k = 0; k < T; k++) lists[blk[k]][fill[blk[k]]++] = k;
  const ends = new Float32Array(T);
  for (let k = 0; k < T; k++) ends[k] = start[k] + dur[k];
  ends.sort();
  let makespan = 0, totalBusy = 0, maxLoad = 0, maxDur = 0, totalWork = 0;
  for (let b = 0; b < G; b++) { makespan = Math.max(makespan, free[b]); maxLoad = Math.max(maxLoad, acc[b]); }
  for (let k = 0; k < T; k++) { totalBusy += dur[k]; maxDur = Math.max(maxDur, dur[k]); totalWork += tasks.work[k]; }
  const meanLoad = totalBusy / G;
  return { G, T, dur, start, blk, lb, lists, ends, load: acc, makespan, totalBusy, maxDur, totalWork,
    util: makespan ? totalBusy / (G * makespan) : 0, imbalance: meanLoad ? maxLoad / meanLoad : 1,
    ptr: new Int32Array(G) };
}

const upperBound = (arr, v, n = arr.length) => { let lo = 0, hi = n; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] <= v) lo = m + 1; else hi = m; } return lo; };

function taskColor(d, maxDur) {                      // short = teal, long = orange
  const t = Math.sqrt(Math.min(1, d / maxDur));
  return `rgb(${Math.round(34 + t * 215)},${Math.round(211 - t * 100)},${Math.round(238 - t * 190)})`;
}

function currentTask(sim, b, t) {
  const L = sim.lists[b]; let p = sim.ptr[b];
  while (p < L.length && sim.start[L[p]] + sim.dur[L[p]] <= t) p++;
  sim.ptr[b] = p;
  return p < L.length && sim.start[L[p]] <= t ? L[p] : -1;
}
function busyOf(sim, b, t) {
  const L = sim.lists[b], p = sim.ptr[b];
  if (p >= L.length) return sim.load[b];
  const k = L[p];
  return sim.lb[k] + Math.min(Math.max(t - sim.start[k], 0), sim.dur[k]);
}

function drawLane(c, sim, t, maxMake, maxDur) {
  const ctx = c.ctx, W = c.w, H = c.h, G = sim.G;
  ctx.clearRect(0, 0, W, H);
  ctx.font = '11px system-ui, Arial'; ctx.textBaseline = 'alphabetic';
  const cols = G <= 64 ? 16 : 32, rows = Math.ceil(G / cols), gap = 3;
  const s = Math.max(6, Math.min(26, Math.floor((W - (cols - 1) * gap) / cols)));

  ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'left';
  ctx.fillText(`${G} GPU blocks  (coloured = running a task, dark = idle)`, 0, 11);
  const gy = 18; let running = 0;
  for (let b = 0; b < G; b++) {
    const x = (b % cols) * (s + gap), y = gy + Math.floor(b / cols) * (s + gap);
    const k = currentTask(sim, b, t);
    if (k >= 0) {
      running++;
      const f = Math.min(1, (t - sim.start[k]) / sim.dur[k]), col = taskColor(sim.dur[k], maxDur);
      ctx.globalAlpha = 0.3; ctx.fillStyle = col; ctx.fillRect(x, y, s, s);
      ctx.globalAlpha = 1; ctx.fillRect(x, y + s * (1 - f), s, s * f);
    } else {
      ctx.fillStyle = '#1b2640'; ctx.fillRect(x, y, s, s);
      ctx.strokeStyle = '#33415f'; ctx.strokeRect(x + .5, y + .5, s - 1, s - 1);
    }
  }
  const started = upperBound(sim.start, t), queued = sim.T - started;
  const done = upperBound(sim.ends, t);

  // queue strip
  const qy = gy + rows * (s + gap) + 14, qh = 38;
  ctx.fillStyle = '#94a3b8';
  ctx.fillText(`Task queue, next task on the left  (${fmt(queued)} waiting)`, 0, qy);
  const chipW = 4, step = 5, maxChips = Math.max(10, Math.floor((W - 70) / step));
  const show = Math.min(maxChips, queued);
  for (let i = 0; i < show; i++) {
    const k = started + i, h = 5 + (qh - 6) * Math.sqrt(sim.dur[k] / maxDur);
    ctx.fillStyle = taskColor(sim.dur[k], maxDur); ctx.fillRect(i * step, qy + 4 + qh - h, chipW, h);
  }
  ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'left';
  if (queued > show) ctx.fillText(`+${fmt(queued - show)} more`, show * step + 6, qy + 4 + qh - 4);
  else if (queued === 0) ctx.fillText(sim.T ? 'queue empty: all tasks handed out' : 'no candidate pairs', 0, qy + 4 + qh - 4);

  // per-block work bars
  const by = qy + qh + 24, bh = Math.max(30, H - by - 4), bw = W / G;
  ctx.fillStyle = '#94a3b8'; ctx.fillText('Work done per block (dashed line = perfect balance)', 0, by - 5);
  ctx.fillStyle = '#1b2640'; ctx.fillRect(0, by, W, bh);
  for (let b = 0; b < G; b++) {
    const v = busyOf(sim, b, t) / maxMake;
    ctx.fillStyle = '#38bdf8'; ctx.fillRect(b * bw + .5, by + bh - v * bh, Math.max(1, bw - 1), v * bh);
  }
  const iy = by + bh - (sim.totalBusy / G / maxMake) * bh;
  ctx.strokeStyle = '#fbbf24'; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(0, iy); ctx.lineTo(W, iy); ctx.stroke(); ctx.setLineDash([]);
  return { running, queued, done, started };
}

export function createGpuQueue(root, { getSnapshot }) {
  root.innerHTML = `
   <div class="gq-bar">
     <button id="gq-play" class="on">&#10074;&#10074; Pause</button>
     <button id="gq-restart">&#8635; Restart on current scene</button>
     <label>Speed <select id="gq-speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select></label>
     <label>Tile <select id="gq-tile"><option>8</option><option>16</option><option selected>32</option></select></label>
     <label>GPU blocks <select id="gq-g"><option>32</option><option selected>64</option><option>128</option></select></label>
     <span id="gq-snap" class="k small"></span>
   </div>
   <div id="gq-sum" class="gq-sum"></div>
   <div class="gq-lanes">
     <div class="lane" id="lane-b"><h5>Baseline: one block per cell <span class="badge" hidden>selector picks this</span></h5><canvas></canvas><div class="stats"></div></div>
     <div class="lane" id="lane-a"><h5>Adaptive: global queue of tile-pair tasks <span class="badge" hidden>selector picks this</span></h5><canvas></canvas><div class="stats"></div></div>
   </div>
   <div class="gq-foot">
     <span><i class="sw" style="background:rgb(34,211,238)"></i>short task</span>
     <span><i class="sw" style="background:rgb(249,111,48)"></i>long task</span>
     <span><i class="sw" style="background:#1b2640"></i>idle block</span>
     <span>Modelled timeline from the live scene's real per-cell counts (kernel phase only; no host-side task-list build). Time unit = pair tests on the slowest thread.</span>
   </div>`;
  const $ = (s) => root.querySelector(s);
  const lanes = ['#lane-b', '#lane-a'].map((sel) => {
    const el = $(sel), canvas = el.querySelector('canvas'), ctx = canvas.getContext('2d');
    return { el, canvas, ctx, stats: el.querySelector('.stats'), badge: el.querySelector('.badge'), w: 300, h: 250 };
  });
  const fit = () => lanes.forEach((l) => {
    const dpr = Math.min(devicePixelRatio || 1, 2), r = l.canvas.getBoundingClientRect();
    if (!r.width) return;
    l.w = r.width; l.h = r.height; l.canvas.width = Math.round(r.width * dpr); l.canvas.height = Math.round(r.height * dpr);
    l.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  });
  new ResizeObserver(fit).observe(root);

  const st = { playing: true, speed: 1, tile: 32, G: 64, t: 0, hold: 0, base: null, adapt: null, snap: null, last: performance.now(), maxMake: 1, maxDur: 1 };

  function snapshot() {
    const snap = getSnapshot();
    st.snap = snap;
    st.base = simulate(baselineTasks(snap.counts), st.G);
    st.adapt = simulate(adaptiveTasks(snap.counts, st.tile), st.G);
    st.maxMake = Math.max(st.base.makespan, st.adapt.makespan, 1);
    st.maxDur = Math.max(st.base.maxDur, st.adapt.maxDur, 1);
    st.t = 0; st.hold = 0; st.base.ptr.fill(0); st.adapt.ptr.fill(0);
    const strategy = snap.maxWork < 10000 ? 'BASELINE' : 'ADAPTIVE_32';
    lanes[0].badge.hidden = strategy !== 'BASELINE'; lanes[1].badge.hidden = strategy === 'BASELINE';
    lanes[0].el.classList.toggle('sel', strategy === 'BASELINE'); lanes[1].el.classList.toggle('sel', strategy !== 'BASELINE');
    $('#gq-snap').textContent = `snapshot: ${snap.dist}, ${fmt(snap.N)} spheres, ${fmt(snap.counts.length)} CUDA grid cells (AABB entries)`;
    const a = st.adapt, b = st.base;
    const speedup = a.makespan ? b.makespan / a.makespan : 1;
    const why = strategy === 'BASELINE'
      ? `max cell work ${fmt(snap.maxWork)} &lt; 10,000: cells are light, the selector avoids adaptive scheduling overhead`
      : `max cell work ${fmt(snap.maxWork)} &ge; 10,000: heavy cells, the selector splits them into ${st.tile === 32 ? '32x32' : st.tile + 'x' + st.tile} tile tasks`;
    $('#gq-sum').innerHTML = b.T === 0
      ? '<span class="k">No cell holds two or more spheres, so there is no pair work to schedule.</span>'
      : `<span class="k">Selector decision:</span> <span class="${strategy === 'BASELINE' ? 'good' : 'warn'} v">${strategy}</span>
         <span class="k small">(${why})</span><br>
         <span class="k">Modelled kernel time:</span> baseline <span class="v">${fmt(b.makespan)}</span> vs adaptive <span class="v">${fmt(a.makespan)}</span>
         &rarr; <span class="${speedup >= 1 ? 'good' : 'bad'} v">${speedup.toFixed(2)}x ${speedup >= 1 ? 'shorter' : 'longer'}</span> with adaptive.
         <span class="k">Block utilisation:</span> <span class="v">${(100 * b.util).toFixed(0)}%</span> &rarr; <span class="v">${(100 * a.util).toFixed(0)}%</span>.
         <span class="k">Heaviest task:</span> <span class="v">${fmt(b.maxDur)}</span> &rarr; <span class="v">${fmt(a.maxDur)}</span>`;
  }

  function stats(l, sim, info, title) {
    const nowUtil = 100 * info.running / sim.G;
    l.stats.innerHTML = `
      <span><span class="k">Tasks:</span> <span class="v">${fmt(sim.T)}</span></span>
      <span><span class="k">Running now:</span> <span class="v">${info.running}/${sim.G} blocks (${nowUtil.toFixed(0)}%)</span></span>
      <span><span class="k">Queued:</span> <span class="v">${fmt(info.queued)}</span></span>
      <span><span class="k">Idle blocks now:</span> <span class="v ${sim.G - info.running > sim.G / 2 ? 'warn' : ''}">${sim.G - info.running}</span></span>
      <span><span class="k">Completed:</span> <span class="v">${fmt(info.done)}</span></span>
      <span><span class="k">Avg utilisation:</span> <span class="v">${(100 * sim.util).toFixed(0)}%</span></span>
      <span><span class="k">Finishes at:</span> <span class="v">${fmt(sim.makespan)}</span></span>
      <span><span class="k">Load imbalance (max/mean):</span> <span class="v ${sim.imbalance > 1.5 ? 'bad' : 'good'}">${sim.imbalance.toFixed(2)}x</span></span>`;
  }

  $('#gq-play').onclick = (e) => { st.playing = !st.playing; e.target.innerHTML = st.playing ? '&#10074;&#10074; Pause' : '&#9654; Play'; e.target.classList.toggle('on', st.playing); };
  $('#gq-restart').onclick = snapshot;
  $('#gq-speed').onchange = (e) => (st.speed = +e.target.value);
  $('#gq-tile').onchange = (e) => { st.tile = +e.target.value; snapshot(); };
  $('#gq-g').onchange = (e) => { st.G = +e.target.value; snapshot(); };

  let active = true;
  fit(); snapshot();
  return {
    resnap: snapshot,
    setActive(v) { active = v; if (v) { st.last = performance.now(); fit(); } },
    tick(now) {
      const dt = Math.min(0.1, (now - st.last) / 1000); st.last = now;
      if (!active || !st.base) return;
      if (st.playing) {
        st.t += dt * st.speed * (st.maxMake / 9);        // whole run lasts about 9 s at 1x
        if (st.t >= st.maxMake) { st.t = st.maxMake; st.hold += dt; if (st.hold > 1.6) snapshot(); }
      }
      const i0 = drawLane(lanes[0], st.base, st.t, st.maxMake, st.maxDur);
      const i1 = drawLane(lanes[1], st.adapt, st.t, st.maxMake, st.maxDur);
      stats(lanes[0], st.base, i0); stats(lanes[1], st.adapt, i1);
    },
  };
}
