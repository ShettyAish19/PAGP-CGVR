import json, random, sys, os
OUT = sys.argv[1]
random.seed(7)

class Scene:
    def __init__(self): self.el = []; self.ids = {}; self.n = 0
    def _id(self, p): self.n += 1; return f'{p}{self.n}'
    def _base(self, typ, x, y, w, h, stroke='#1e1e1e', bg='transparent', sw=2, ss='solid', rough=0, rnd=True):
        return dict(id=self._id(typ[:2]), type=typ, x=x, y=y, width=w, height=h, angle=0, strokeColor=stroke,
                    backgroundColor=bg, fillStyle='solid', strokeWidth=sw, strokeStyle=ss, roughness=rough, opacity=100,
                    groupIds=[], frameId=None, roundness={'type': 3} if rnd else None, seed=random.randint(1, 2**31 - 1),
                    version=1, versionNonce=random.randint(1, 2**31 - 1), isDeleted=False, boundElements=[],
                    updated=1764288000000, link=None, locked=False)
    def _text(self, text, x, y, size=16, color='#1e1e1e', align='center', valign='middle', container=None, family=2):
        lines = text.split('\n'); w = max(len(l) for l in lines) * size * 0.55; h = len(lines) * size * 1.25
        t = self._base('text', x, y, w, h, stroke=color, rnd=False)
        t.update(text=text, originalText=text, fontSize=size, fontFamily=family, textAlign=align, verticalAlign=valign,
                 containerId=container, autoResize=True, lineHeight=1.25)
        return t
    def label(self, text, x, y, size=16, color='#1e1e1e', align='left'):
        t = self._text(text, x, y, size, color, align, 'top'); self.el.append(t); return t
    def shape(self, key, typ, x, y, w, h, text='', bg='#ffffff', stroke='#1e1e1e', size=16, ss='solid', sw=2, tcolor='#1e1e1e'):
        s = self._base(typ, x, y, w, h, stroke, bg, sw, ss, rnd=(typ == 'rectangle'))
        if typ == 'diamond': s['roundness'] = {'type': 2}
        self.el.append(s)
        if text:
            t = self._text(text, 0, 0, size, tcolor, container=s['id'])
            t['x'] = x + (w - t['width']) / 2; t['y'] = y + (h - t['height']) / 2
            s['boundElements'].append({'type': 'text', 'id': t['id']}); self.el.append(t)
        if key: self.ids[key] = s
        return s
    def box(self, key, x, y, w, h, text, bg='#ffffff', **k): return self.shape(key, 'rectangle', x, y, w, h, text, bg, **k)
    def diamond(self, key, x, y, w, h, text, bg='#fff3bf', **k): return self.shape(key, 'diamond', x, y, w, h, text, bg, **k)
    def ellipse(self, key, x, y, w, h, text, bg='#e7f5ff', **k): return self.shape(key, 'ellipse', x, y, w, h, text, bg, **k)
    def zone(self, x, y, w, h, title, stroke, bg):
        z = self._base('rectangle', x, y, w, h, stroke, bg, 2, 'dashed'); z['opacity'] = 100; self.el.insert(0, z)
        t = self._text(title, x + 14, y + 10, 20, stroke, 'left', 'top'); self.el.append(t); return z
    @staticmethod
    def _pt(s, side):
        x, y, w, h = s['x'], s['y'], s['width'], s['height']
        if isinstance(side, tuple):
            sd, v = side
            return {'t': (v, y), 'b': (v, y + h), 'l': (x, v), 'r': (x + w, v)}[sd]
        return {'t': (x + w / 2, y), 'b': (x + w / 2, y + h), 'l': (x, y + h / 2), 'r': (x + w, y + h / 2)}[side]
    def arrow(self, a, b, sa='b', sb='t', text='', color='#495057', ss='solid', via=None):
        A, B = self.ids[a], self.ids[b]
        (x1, y1), (x2, y2) = self._pt(A, sa), self._pt(B, sb)
        pts = [(x1, y1)] + (via or []) + [(x2, y2)]
        rel = [[px - x1, py - y1] for px, py in pts]
        xs = [p[0] for p in rel]; ys = [p[1] for p in rel]
        ar = self._base('arrow', x1, y1, max(xs) - min(xs), max(ys) - min(ys), color, 'transparent', 2, ss, rnd=False)
        ar['roundness'] = None if via else {'type': 2}
        ar.update(points=rel, lastCommittedPoint=None, startArrowhead=None, endArrowhead='arrow', elbowed=False,
                  startBinding={'elementId': A['id'], 'focus': 0, 'gap': 4}, endBinding={'elementId': B['id'], 'focus': 0, 'gap': 4})
        A['boundElements'].append({'type': 'arrow', 'id': ar['id']}); B['boundElements'].append({'type': 'arrow', 'id': ar['id']})
        self.el.append(ar)
        if text:
            mid = rel[len(rel) // 2] if len(rel) > 2 else [(rel[0][0] + rel[-1][0]) / 2, (rel[0][1] + rel[-1][1]) / 2]
            t = self._text(text, 0, 0, 14, '#495057', container=ar['id'])
            t['x'] = x1 + mid[0] - t['width'] / 2; t['y'] = y1 + mid[1] - t['height'] / 2
            ar['boundElements'].append({'type': 'text', 'id': t['id']}); self.el.append(t)
        return ar
    def save(self, path):
        json.dump({'type': 'excalidraw', 'version': 2, 'source': 'https://excalidraw.com', 'elements': self.el,
                   'appState': {'gridSize': 20, 'viewBackgroundColor': '#ffffff'}, 'files': {}}, open(path, 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=1)
        print('saved', path, len(self.el), 'elements')

BLUE, BLUEB = '#1971c2', '#d0ebff'; TEAL, TEALB = '#0c8599', '#c3fae8'; ORG, ORGB = '#e8590c', '#ffe8cc'
YEL, YELB = '#f08c00', '#fff3bf'; GRY, GRYB = '#495057', '#f1f3f5'; VIO, VIOB = '#7048e8', '#e5dbff'; RED, REDB = '#c92a2a', '#ffe3e3'

# =========================================================== 1. SYSTEM ARCHITECTURE
s = Scene()
s.label('Scene-Adaptive Parallel Collision Detection: System Architecture', 40, -70, 30)
# presentation layer
s.zone(20, 0, 1000, 240, 'PRESENTATION LAYER  (Browser: Three.js / WebGL)', BLUE, '#f3f9ff')
s.box('ui', 50, 55, 210, 150, 'Control panel\n\nalgorithm, distribution,\nN, mode (CPU/OpenMP),\nthreads, cell size', BLUEB, stroke=BLUE, size=14)
s.box('scene', 290, 55, 210, 150, 'Three.js scene\n\nmoving spheres,\ncamera, lighting,\ncollision highlighting', BLUEB, stroke=BLUE, size=14)
s.box('jsalg', 530, 55, 210, 150, 'JS collision engine\n\nBF / Grid / Hash / SAP\n+ selector rules\n(live animation)', BLUEB, stroke=BLUE, size=14)
s.box('viz', 770, 55, 220, 150, 'Algorithm overlays\n+ performance chart\n\ngrid cells, hash buckets,\nsweep plane, timings', BLUEB, stroke=BLUE, size=14)
s.arrow('ui', 'scene', 'r', 'l'); s.arrow('scene', 'jsalg', 'r', 'l'); s.arrow('jsalg', 'viz', 'r', 'l')
# communication layer
s.zone(20, 300, 1000, 160, 'COMMUNICATION LAYER  (Python Flask API)', ORG, '#fff9f3')
s.box('api', 50, 350, 940, 80, 'POST /collision  ->  validate algorithm & mode  ->  write sphere input\n->  subprocess: C++ executable  ->  parse output  ->  JSON response',
      ORGB, stroke=ORG, size=15)
s.arrow('ui', 'api', 'b', ('t', 155), 'spheres + config')
s.arrow('api', 'viz', ('t', 880), 'b', 'pairs, timings')
# computation layer
s.zone(20, 520, 1000, 560, 'COMPUTATION LAYER  (C++17 + OpenMP, Windows)', TEAL, '#f3fcfa')
s.box('gen', 50, 580, 200, 110, 'Scene generator\n\nuniform / clustered /\nsparse, seeded', TEALB, stroke=TEAL, size=14)
s.box('feat', 290, 580, 200, 110, 'Feature extractor\n\nN, volume, density,\noccupancy mean/max/var/CV', TEALB, stroke=TEAL, size=14)
s.box('sel', 530, 580, 200, 110, 'Adaptive selector\n\n6 ordered rules\n+ thread policy', YELB, stroke=YEL, size=14)
s.box('bp', 770, 580, 220, 110, 'Broad phase\n\nBrute Force, Uniform Grid,\nSpatial Hashing, SAP', YELB, stroke=YEL, size=14)
s.arrow('gen', 'feat', 'r', 'l'); s.arrow('feat', 'sel', 'r', 'l'); s.arrow('sel', 'bp', 'r', 'l')
s.arrow('api', 'feat', ('b', 390), 't', 'scene input')
s.box('seq', 770, 740, 105, 80, 'Sequential\nCPU', GRYB, stroke=GRY, size=14)
s.box('omp', 885, 740, 105, 80, 'OpenMP\n1-16 thr.', GRYB, stroke=GRY, size=14)
s.arrow('bp', 'seq', 'b', 't'); s.arrow('bp', 'omp', 'b', 't')
s.box('np', 530, 740, 200, 110, 'Narrow phase\n\nexact sphere test\nd <= r1 + r2', VIOB, stroke=VIO, size=14)
s.arrow('seq', 'np', 'l', 'r')
s.box('val', 290, 740, 200, 110, 'Validation\n\npairs == Brute Force\npair list', VIOB, stroke=VIO, size=14)
s.arrow('np', 'val', 'l', 'r')
s.box('met', 50, 740, 200, 110, 'Metrics\n\ntime, speedup, efficiency,\nwork counters, imbalance', GRYB, stroke=GRY, size=14)
s.arrow('val', 'met', 'l', 'r')
s.box('omp_note', 290, 900, 700, 140, 'OpenMP pattern (all algorithms)\n\n#pragma omp parallel + schedule(dynamic)\nover rows / cells / buckets; thread-local result vectors\nmerged after the loop (no locks in the hot loop)\nimbalance = max work / average work per thread',
      '#ffffff', stroke=TEAL, size=14, ss='dashed')
s.arrow('met', 'api', 'l', ('b', 100), 'results', via=[(35, 795), (35, 480), (100, 480)])
# GPU layer
s.zone(1080, 0, 560, 1080, 'GPU LAYER  (CUDA 13, NVIDIA Tesla T4, Google Colab)', RED, '#fff8f8')
s.box('h2d', 1120, 60, 480, 70, 'Copy spheres to device memory', REDB, stroke=RED, size=15)
s.box('est', 1120, 170, 480, 80, 'Workload estimator (CPU)\nW = n(n-1)/2 per cell, hash-based (22% faster)', TEALB, stroke=TEAL, size=14)
s.diamond('cdec', 1220, 290, 280, 140, 'max W < 10,000 ?', YELB, stroke=YEL, size=16)
s.box('base', 1110, 480, 230, 300, 'Baseline Uniform Grid\n\n1 count cell overlaps\n2 exclusive scan\n3 generate entries\n4 thrust::sort by cell\n5 cell start / count\n6 per-cell pair checks', YELB, stroke=YEL, size=14)
s.box('adap', 1380, 480, 230, 300, 'Adaptive tiled kernel\n\nsame steps 1-5, then:\nsplit cells into tiles\n(T = 8 / 16 / 32)\ntile-pair tasks K(K+1)/2\nglobal work queue\natomicAdd(nextTask)', YELB, stroke=YEL, size=14)
s.box('d2h', 1120, 830, 480, 80, 'atomicAdd output slot -> copy pairs back\nsort + unique (pairs shared by cells)', REDB, stroke=RED, size=14)
s.box('csv', 1120, 960, 480, 80, 'Benchmark CSVs -> Python analysis\n(tables, graphs, 95% CI)', GRYB, stroke=GRY, size=14)
s.arrow('h2d', 'est'); s.arrow('est', 'cdec'); s.arrow('cdec', 'base', 'l', 't', 'yes', via=[(1225, 360)])
s.arrow('cdec', 'adap', 'r', 't', 'no', via=[(1495, 360)])
s.arrow('base', 'd2h', 'b', 't', via=[(1225, 810)]); s.arrow('adap', 'd2h', 'b', 't', via=[(1495, 810)]); s.arrow('d2h', 'csv')
s.label('CUDA path is benchmarked offline;\nit is not called through the Flask API.', 1120, 1095, 15, RED)
s.save(os.path.join(OUT, 'system_architecture.excalidraw'))

# =========================================================== 2. METHODOLOGY
m = Scene()
m.label('Methodology: Adaptive Pipeline, CUDA Execution and Evaluation', 40, -70, 30)
# --- A: per-scene adaptive pipeline
m.zone(20, 0, 900, 1780, 'A. PER-SCENE ADAPTIVE PIPELINE (CPU / OpenMP)', TEAL, '#f3fcfa')
m.ellipse('st', 260, 60, 260, 70, 'Scene: N spheres', BLUEB, stroke=BLUE)
m.box('fx', 210, 170, 360, 100, 'Feature extraction  O(N)\nPass 1: bounding box -> V, D = N / V\nPass 2: bin centres into 16-unit cells\nPass 3: Welford -> mean, max, var, CV', TEALB, stroke=TEAL, size=14)
m.arrow('st', 'fx')
rules = [('r1', 'N >= 10,000\nand D < 0.0005 ?', 'Spatial Hashing', TEALB, TEAL),
         ('r2', 'N < 1,500 ?', 'Sweep-and-Prune', ORGB, ORG),
         ('r3', 'D < 0.0005 ?', 'Sweep-and-Prune', ORGB, ORG),
         ('r4', 'CV > 1.1 ?', 'Sweep-and-Prune', ORGB, ORG),
         ('r5', 'N >= 5,000 ?', 'Spatial Hashing', TEALB, TEAL)]
y = 310
for k, (key, q, alg, bg, st) in enumerate(rules):
    m.diamond(key, 250, y, 280, 130, f'Rule {k + 1}\n{q}', YELB, stroke=YEL, size=14)
    m.box(key + 'a', 600, y + 35, 190, 60, alg, bg, stroke=st, size=15)
    m.arrow(key, key + 'a', 'r', 'l', 'yes')
    if k: m.arrow(rules[k - 1][0], key, 'b', 't', 'no')
    y += 170
m.arrow('fx', 'r1')
m.box('r6a', 600, y + 10, 190, 60, 'Uniform Grid', BLUEB, stroke=BLUE, size=15)
m.arrow('r5', 'r6a', 'b', 'l', 'no (rule 6)', via=[(390, y + 40)])
m.box('chosen', 815, 340, 90, y - 260, 'selected\nalgorithm', '#ffffff', stroke=GRY, size=12)
for key, *_ in rules: m.arrow(key + 'a', 'chosen', 'r', ('l', m.ids[key + 'a']['y'] + 30))
m.arrow('r6a', 'chosen', 'r', ('l', m.ids['r6a']['y'] + 30))
m.box('thr', 210, y + 110, 560, 110, 'Thread policy\nN >= 10k: 16   |   N >= 5k: 8   |   N >= 2k: 4   |   else: 1\nif CV > 1.5 and request > 2: halve (min 2); cap at available threads', VIOB, stroke=VIO, size=14)
m.arrow('chosen', 'thr', 'b', 'r', via=[(860, y + 165)])
m.box('exe', 210, y + 260, 560, 70, 'Execute broad phase: sequential or OpenMP (dynamic schedule)', YELB, stroke=YEL, size=15)
m.box('np', 210, y + 370, 560, 70, 'Narrow phase: exact sphere test  d <= r1 + r2', VIOB, stroke=VIO, size=15)
m.box('vd', 210, y + 480, 560, 80, 'Validate vs Brute Force pairs; record time, work per thread,\nimbalance = max / average work', GRYB, stroke=GRY, size=14)
m.arrow('thr', 'exe'); m.arrow('exe', 'np'); m.arrow('np', 'vd')
# --- B: CUDA
m.zone(980, 0, 760, 1780, 'B. CUDA EXECUTION (Tesla T4)', RED, '#fff8f8')
m.box('c1', 1020, 60, 680, 70, 'Copy spheres to GPU; estimate max cell work W = n(n-1)/2 (CPU, hash estimator)', REDB, stroke=RED, size=14)
m.diamond('cd', 1220, 170, 280, 130, 'max W < 10,000 ?', YELB, stroke=YEL, size=16)
m.arrow('c1', 'cd')
steps = ['1  Count cell overlaps per sphere (1 thread / sphere)', '2  Exclusive scan -> private write offsets',
         '3  Generate entries (cell x, y, z, sphere)', '4  thrust::sort entries by cell',
         '5  Mark cell starts + inclusive scan -> start, count']
yy = 350
for k, t in enumerate(steps):
    m.box(f'cs{k}', 1020, yy, 680, 55, t, '#ffffff', stroke=GRY, size=14)
    if k: m.arrow(f'cs{k - 1}', f'cs{k}')
    yy += 85
m.arrow('cd', 'cs0', 'b', 't', 'both paths share steps 1-5')
m.box('bl', 1020, yy + 30, 310, 150, 'BASELINE (yes)\n\none block per occupied cell\ntest all pairs in the cell\n(heavy cell -> idle blocks)', YELB, stroke=YEL, size=14)
m.box('ad', 1390, yy + 30, 310, 150, 'ADAPTIVE, tile 32 (no)\n\nK = ceil(n / T) tiles per cell\ntasks (cell, tileI, tileJ>=tileI)\nK(K+1)/2 tasks per cell', YELB, stroke=YEL, size=14)
m.arrow('cs4', 'bl', ('b', 1175), 't'); m.arrow('cs4', 'ad', ('b', 1545), 't')
m.box('q', 1390, yy + 220, 310, 150, 'Global work queue\n\nthread 0: t = atomicAdd(nextTask,1)\n__syncthreads(); 128 threads split rows\ndiagonal tile: only b > a', ORGB, stroke=ORG, size=13)
m.arrow('ad', 'q')
m.box('out', 1020, yy + 420, 680, 80, 'Hit -> atomicAdd(outputCount) reserves slot; copy back; sort + unique', REDB, stroke=RED, size=14)
m.arrow('bl', 'out', 'b', ('t', 1175)); m.arrow('q', 'out', 'b', ('t', 1545))
m.box('why', 1020, yy + 560, 680, 170, 'Why tiles + queue?\n\ncell with n spheres -> n(n-1)/2 tests: 10 -> 45, 100 -> 4,950 (110x)\none block per heavy cell leaves the other blocks idle\ntiles split the work; fast blocks pull more tasks from the queue\nresult: 1.34x at 10k clustered, slower on uniform / sparse', '#ffffff', stroke=RED, size=14, ss='dashed')
# --- C: evaluation
m.zone(20, 1840, 1720, 430, 'C. EVALUATION METHODOLOGY', BLUE, '#f3f9ff')
cols = [('ds', 'Datasets\n\ncalibration: 78 scenes\n(3 dist x 13 N x 2 seeds)\nbenchmark: 120 x 5 thread caps\n= 600 records\nunseen: 240 scenes (20 new seeds)\nCUDA: 27 + fair 120 + e2e 120', BLUEB, BLUE),
        ('pr', 'Protocol\n\nwarm-up runs\n5-30 repetitions per scene\nrandomised order (CUDA)\nCPU and GPU timings\nnever mixed', TEALB, TEAL),
        ('mt', 'Metrics\n\nspeedup S = T_seq / T_par\nefficiency E = S / p\nimbalance = max / avg work\nselector accuracy, regret\nT_baseline / T_adaptive, 95% CI', YELB, YEL),
        ('cr', 'Correctness\n\nevery optimised version\ncompared pair-by-pair with\nBrute Force / CPU result\n600/600, 27/27, 120/120 pass', VIOB, VIO),
        ('an', 'Analysis\n\nPython: CSV -> tables, graphs\nthreshold sweeps\nrepeat-run reliability (CV)\n-> report + PPT', GRYB, GRY)]
for k, (key, t, bg, st) in enumerate(cols):
    m.box(key, 50 + k * 340, 1900, 300, 330, t, bg, stroke=st, size=14)
    if k: m.arrow(cols[k - 1][0], key, 'r', 'l')
m.save(os.path.join(OUT, 'methodology.excalidraw'))
