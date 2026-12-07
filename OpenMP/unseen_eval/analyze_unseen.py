"""Analyse unseen_selector_results.csv  ->  tables (CSV) + figures (PNG) + summary.md
Usage: python3 analyze_unseen.py unseen_selector_results.csv [dev_600_rows.csv]
"""
import sys, math, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1]
dev_path = sys.argv[2] if len(sys.argv) > 2 else None
out = os.path.dirname(os.path.abspath(src))
ALG = ["BruteForce", "UniformGrid", "SpatialHashing", "SweepAndPrune"]
THR = [1, 2, 4, 8, 16]
d = pd.read_csv(src)
n = len(d)

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h)))

def acc_row(label, hit):
    k, m = int(hit.sum()), len(hit); lo, hi = wilson(k, m)
    return {"group": label, "scenes": m, "correct": k,
            "accuracy_pct": round(100 * k / m, 1), "ci95_low": round(lo, 1), "ci95_high": round(hi, 1)}

# ---------------- sequential (same definition as the repo's main.cpp) ----------------
seq = d[[f"seq_{a}_ms" for a in ALG]].values
d["fastest_seq"] = [ALG[i] for i in seq.argmin(1)]
d["sel_seq_ms"] = [seq[i, ALG.index(a)] for i, a in enumerate(d.selected_algorithm)]
d["best_seq_ms"] = seq.min(1)
d["seq_regret"] = d.sel_seq_ms / d.best_seq_ms          # 1.00 = optimal
d["seq_hit"] = d.selected_algorithm == d.fastest_seq

rows = [acc_row("ALL (sequential CPU)", d.seq_hit)]
for k, g in d.groupby("distribution"): rows.append(acc_row(f"dist={k}", g.seq_hit))
for k, g in d.groupby("size"):         rows.append(acc_row(f"N={k}", g.seq_hit))
for (a, b), g in d.groupby(["distribution", "size"]): rows.append(acc_row(f"{a} N={b}", g.seq_hit))
seq_tbl = pd.DataFrame(rows); seq_tbl.to_csv(f"{out}/accuracy_sequential.csv", index=False)

reg = pd.DataFrame([{
    "scope": "sequential",
    "mean_slowdown_vs_best": round(d.seq_regret.mean(), 3),
    "median": round(d.seq_regret.median(), 3),
    "max": round(d.seq_regret.max(), 3),
    "pct_within_10pct_of_best": round(100 * (d.seq_regret <= 1.10).mean(), 1),
    "pct_within_25pct_of_best": round(100 * (d.seq_regret <= 1.25).mean(), 1)}])

conf = pd.crosstab(d.fastest_seq, d.selected_algorithm, rownames=["fastest (measured)"],
                   colnames=["selector chose"]).reindex(index=ALG, columns=ALG, fill_value=0)
conf.to_csv(f"{out}/confusion_sequential.csv")

# ---------------- OpenMP at each thread count ----------------
orow, oall = [], []
for t in THR:
    m = d[[f"omp{t}_{a}_ms" for a in ALG]].values
    best = m.min(1)
    fastest = np.array([ALG[i] for i in m.argmin(1)])
    sel_ms = np.array([m[i, ALG.index(a)] for i, a in enumerate(d.selected_algorithm)])
    hit = (d.selected_algorithm.values == fastest)
    d[f"omp{t}_fastest"] = fastest; d[f"omp{t}_hit"] = hit; d[f"omp{t}_regret"] = sel_ms / best
    r = acc_row(f"OpenMP T={t}", pd.Series(hit)); r["mean_slowdown_vs_best"] = round((sel_ms / best).mean(), 3)
    r["pct_within_10pct"] = round(100 * ((sel_ms / best) <= 1.10).mean(), 1)
    orow.append(r)
    for (a, b), g in d.groupby(["distribution", "size"]):
        oall.append({"threads": t, "distribution": a, "size": b,
                     "accuracy_pct": round(100 * g[f"omp{t}_hit"].mean(), 1)})
omp_tbl = pd.DataFrame(orow); omp_tbl.to_csv(f"{out}/accuracy_openmp_by_threads.csv", index=False)
pd.DataFrame(oall).to_csv(f"{out}/accuracy_openmp_by_threads_dist_size.csv", index=False)

# ---------------- mean runtimes (algorithm x thread config) ----------------
rt = []
for (a, b), g in d.groupby(["distribution", "size"]):
    for al in ALG:
        r = {"distribution": a, "size": b, "algorithm": al, "sequential_ms": g[f"seq_{al}_ms"].mean()}
        for t in THR: r[f"omp_T{t}_ms"] = g[f"omp{t}_{al}_ms"].mean()
        for t in THR: r[f"speedup_T{t}"] = r["sequential_ms"] / r[f"omp_T{t}_ms"]
        rt.append(r)
rt = pd.DataFrame(rt).round(4); rt.to_csv(f"{out}/mean_runtime_and_speedup.csv", index=False)

# ---------------- thread-count rule + full pipeline (adaptive choice vs best over all configs) ----
sel_thr = d["selected_threads_T16"]
t_sel, t_best_same_alg, t_best_any = [], [], []
for i, r in d.iterrows():
    a = r.selected_algorithm
    t_sel.append(r[f"omp{int(sel_thr[i])}_{a}_ms"])
    t_best_same_alg.append(min([r[f"seq_{a}_ms"]] + [r[f"omp{t}_{a}_ms"] for t in THR]))
    t_best_any.append(min([r[f"seq_{x}_ms"] for x in ALG] + [r[f"omp{t}_{x}_ms"] for t in THR for x in ALG]))
d["adaptive_cfg_ms"] = t_sel; d["best_cfg_same_alg_ms"] = t_best_same_alg; d["best_any_ms"] = t_best_any
pipe = pd.DataFrame([{
    "adaptive_cfg_vs_best_sequential (x faster)": round((d.best_seq_ms / d.adaptive_cfg_ms).mean(), 3),
    "adaptive_cfg_slowdown_vs_best_overall": round((d.adaptive_cfg_ms / d.best_any_ms).mean(), 3),
    "adaptive_thread_choice_slowdown_vs_best_T_same_alg": round((d.adaptive_cfg_ms / d.best_cfg_same_alg_ms).mean(), 3)}])
pipe.to_csv(f"{out}/adaptive_pipeline_vs_best.csv", index=False)

# ---------------- mismatches ----------------
mm = d[~d.seq_hit][["distribution", "size", "seed", "cv", "density", "selected_algorithm",
                     "fastest_seq", "sel_seq_ms", "best_seq_ms", "seq_regret"]].round(4)
mm.to_csv(f"{out}/mismatched_scenes_sequential.csv", index=False)
mm_group = (d.groupby(["distribution", "size", "selected_algorithm", "fastest_seq"]).size()
            .rename("scenes").reset_index())
mm_group = mm_group[mm_group.selected_algorithm != mm_group.fastest_seq]
mm_group.to_csv(f"{out}/mismatch_groups_sequential.csv", index=False)

d.to_csv(f"{out}/unseen_scene_level_with_labels.csv", index=False)

# ---------------- dev-set comparison ----------------
dev_txt = ""
if dev_path and os.path.exists(dev_path):
    dv = pd.read_csv(dev_path)
    g = dv.groupby("thread_config").selector_correct.agg(["sum", "count"])
    g["accuracy_pct"] = (100 * g["sum"] / g["count"]).round(1)
    g.to_csv(f"{out}/dev_600_accuracy_by_config.csv")
    dev_txt = g.to_string()
    dv120 = dv[dv.thread_config == 1]
    dev_dist = dv120.groupby("distribution").selector_correct.mean().mul(100).round(1)
    dev_size = dv120.groupby("scene_size").selector_correct.mean().mul(100).round(1)

# ---------------- figures ----------------
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
pv = d.groupby(["distribution", "size"]).seq_hit.mean().mul(100).unstack()
pv = pv.reindex(["UNIFORM", "CLUSTERED", "SPARSE"])
im = ax[0].imshow(pv.values, vmin=0, vmax=100, cmap="RdYlGn")
ax[0].set_xticks(range(len(pv.columns))); ax[0].set_xticklabels(pv.columns)
ax[0].set_yticks(range(len(pv.index))); ax[0].set_yticklabels(pv.index)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]): ax[0].text(j, i, f"{pv.values[i, j]:.0f}%", ha="center", va="center")
ax[0].set_title("Selector accuracy on unseen seeds (sequential)"); ax[0].set_xlabel("spheres")
labels = ["Seq"] + [f"{t}T" for t in THR]
accs = [100 * d.seq_hit.mean()] + [100 * d[f"omp{t}_hit"].mean() for t in THR]
ax[1].bar(labels, accs, color=["#94a3b8"] + ["#38bdf8"] * 5); ax[1].set_ylim(0, 100)
for i, v in enumerate(accs): ax[1].text(i, v + 1, f"{v:.1f}%", ha="center")
ax[1].set_title("Accuracy vs. fastest algorithm per configuration"); ax[1].set_ylabel("%")
plt.tight_layout(); plt.savefig(f"{out}/fig_unseen_accuracy.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.hist(d.seq_regret, bins=np.arange(1, max(2.0, d.seq_regret.max() + 0.1), 0.05), color="#38bdf8", edgecolor="#0f172a")
ax.set_xlabel("selected-algorithm time / fastest time (1.00 = optimal)"); ax.set_ylabel("scenes")
ax.set_title("Cost of a wrong choice (sequential)")
plt.tight_layout(); plt.savefig(f"{out}/fig_unseen_regret.png", dpi=200); plt.close()

# ---------------- summary ----------------
with open(f"{out}/summary_results.txt", "w") as f:
    f.write(f"UNSEEN-SEED SELECTOR EVALUATION  ({n} scenes = 3 distributions x 4 sizes x "
            f"{d.seed.nunique()} new seeds)\n\n")
    f.write("== Sequential CPU accuracy (selector vs fastest of the 4 sequential algorithms) ==\n")
    f.write(seq_tbl.head(1 + d.distribution.nunique() + d['size'].nunique()).to_string(index=False) + "\n\n")
    f.write("== Per distribution x size ==\n" + seq_tbl.iloc[1 + d.distribution.nunique() + d['size'].nunique():].to_string(index=False) + "\n\n")
    f.write("== Cost of selection (sequential) ==\n" + reg.to_string(index=False) + "\n\n")
    f.write("== Confusion matrix ==\n" + conf.to_string() + "\n\n")
    f.write("== OpenMP accuracy by thread count (selector vs fastest OpenMP algorithm at T) ==\n"
            + omp_tbl.to_string(index=False) + "\n\n")
    f.write("== Adaptive pipeline ==\n" + pipe.T.to_string(header=False) + "\n\n")
    f.write("== Mismatch groups ==\n" + (mm_group.to_string(index=False) if len(mm_group) else "none") + "\n\n")
    if dev_txt: f.write("== Development set (600 records) accuracy by thread config ==\n" + dev_txt + "\n")
print(open(f"{out}/summary_results.txt").read())
