import csv, os, statistics
import matplotlib.pyplot as plt

def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

raw=read("threshold_raw_results.csv")
summ=read("threshold_summary.csv")
sweep=read("threshold_sweep.csv")
thread=read("thread_policy_analysis.csv")
os.makedirs("threshold_graphs",exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join("threshold_graphs",name),dpi=180,bbox_inches="tight")
    plt.close()

# 1: density vs timing by algorithm (all scene samples summarized into bins)
for algo in ["UNIFORM_GRID","SPATIAL_HASH","SWEEP_AND_PRUNE"]:
    rows=[r for r in summ if r["algorithm"]==algo and r["threads"]=="1"]
    xs=[float(r["spatial_density"]) if "spatial_density" in r else None for r in []]
# join feature table by scene identity
features=read("threshold_scene_features.csv")
fmap={(r["distribution"],r["object_count"],r["seed"]):r for r in features}
groups={}
for r in summ:
    if r["threads"]!="1" or r["algorithm"]=="BRUTE_FORCE": continue
    key=(r["distribution"],r["object_count"],r["seed"])
    f=fmap.get(key)
    if not f: continue
    groups.setdefault(r["algorithm"],([],[]))
    groups[r["algorithm"]][0].append(float(f["spatial_density"]))
    groups[r["algorithm"]][1].append(float(r["mean_ms"]))
plt.figure(figsize=(8,5))
for a,(x,y) in groups.items():
    plt.scatter(x,y,s=18,alpha=.65,label=a)
plt.xscale("log")
plt.xlabel("Measured spatial density (objects / centre-bounds volume)")
plt.ylabel("Mean execution time (ms), 1 thread")
plt.title("Measured density vs algorithm runtime")
plt.legend()
save("01_density_vs_runtime.png")

# 2: CV vs runtime
groups={}
for r in summ:
    if r["threads"]!="1" or r["algorithm"]=="BRUTE_FORCE": continue
    groups.setdefault(r["algorithm"],([],[]))
    groups[r["algorithm"]][0].append(float(r["occupancy_cv"]))
    groups[r["algorithm"]][1].append(float(r["mean_ms"]))
plt.figure(figsize=(8,5))
for a,(x,y) in groups.items(): plt.scatter(x,y,s=18,alpha=.65,label=a)
plt.xlabel("Measured occupancy coefficient of variation")
plt.ylabel("Mean execution time (ms), 1 thread")
plt.title("Measured occupancy CV vs algorithm runtime")
plt.legend()
save("02_cv_vs_runtime.png")

# 3: object count vs algorithm time, 1 thread
groups={}
for r in summ:
    if r["threads"]!="1" or r["algorithm"]=="BRUTE_FORCE": continue
    groups.setdefault(r["algorithm"],([],[]))
    groups[r["algorithm"]][0].append(int(r["object_count"]))
    groups[r["algorithm"]][1].append(float(r["mean_ms"]))
plt.figure(figsize=(8,5))
for a,(x,y) in groups.items():
    pairs=sorted(zip(x,y))
    # plot individual scene points to show spread
    plt.scatter([p[0] for p in pairs],[p[1] for p in pairs],s=18,alpha=.6,label=a)
plt.xlabel("Sphere count")
plt.ylabel("Mean execution time (ms), 1 thread")
plt.title("Object count vs algorithm runtime")
plt.legend()
save("03_object_count_vs_runtime.png")

# 4: density and CV threshold sweep
for typ,filename,title in [
    ("DENSITY","04_density_threshold_sweep.png","Density cutoff sweep"),
    ("CV","05_cv_algorithm_threshold_sweep.png","CV cutoff sweep for algorithm selection"),
    ("THREAD_CV","06_cv_thread_threshold_sweep.png","CV cutoff sweep for thread reduction"),
    ("SMALL_N","08_small_scene_count_threshold.png","Small-scene object-count cutoff sweep"),
    ("LARGE_N","09_large_scene_count_threshold.png","Large-scene hash cutoff sweep"),
    ("SPARSE_N","10_sparse_override_count_threshold.png","Large sparse override count cutoff sweep")]:
    rows=[r for r in sweep if r["sweep_type"]==typ]
    x=[float(r["threshold"]) for r in rows]
    acc=[float(r["exact_match_percent"]) for r in rows]
    regret=[float(r["mean_runtime_regret"]) for r in rows]
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(x,acc,marker="o",label="Exact-match (%)")
    ax.set_xlabel("Candidate threshold")
    ax.set_ylabel("Exact-match (%)")
    ax2=ax.twinx()
    ax2.plot(x,regret,marker="s",linestyle="--",label="Mean runtime regret")
    ax2.set_ylabel("Mean runtime regret (selected time / fastest time)")
    ax.set_title(title+" (same-run calibration data)")
    lines,labels=ax.get_legend_handles_labels()
    lines2,labels2=ax2.get_legend_handles_labels()
    ax.legend(lines+lines2,labels+labels2,loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join("threshold_graphs",filename),dpi=180,bbox_inches="tight")
    plt.close()

# 7: thread count before/after current CV policy vs best tier
plt.figure(figsize=(8,5))
xs=[int(r["object_count"]) for r in thread]
ys=[float(r["best_measured_threads"]) for r in thread]
plt.scatter(xs,ys,c=[float(r["cv"]) for r in thread],cmap="viridis",s=30)
plt.xlabel("Sphere count")
plt.ylabel("Best measured thread tier")
plt.title("Best measured thread tier by scene (colour = occupancy CV)")
cb=plt.colorbar(); cb.set_label("Occupancy CV")
save("07_best_thread_tier.png")
print("Graphs saved in threshold_graphs/")
