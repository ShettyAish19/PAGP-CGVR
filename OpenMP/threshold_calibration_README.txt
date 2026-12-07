Threshold calibration benchmark completed.
Scenes: 3 distributions x 13 object counts x 2 seeds = 78 scenes.
Algorithms: Brute Force OpenMP for N<=2000; Uniform Grid, Spatial Hash, Sweep-and-Prune OpenMP for all sizes.
Thread settings: 1,2,4,8,16; timed repetitions per setting: 2; one warm-up.
Cell size: 16; generator space size: 100.

Files:
 threshold_scene_features.csv: measured features for each scene.
 threshold_raw_results.csv: every timed sample.
 threshold_summary.csv: mean and standard deviation by scene/algorithm/thread.
 threshold_sweep.csv: candidate density/CV cutoff performance against fastest measured algorithm at one thread.
 thread_policy_analysis.csv: measured thread-tier comparison for the count/CV policy.

IMPORTANT LIMITATIONS:
1) These are measurements on the machine where this program is run.
2) Brute force is intentionally omitted above 2,000 objects to avoid excessive quadratic runtime; it is not a candidate in the current selector.
3) Exact-match accuracy is sensitive to near-ties. Use runtime regret alongside it.
4) Threshold sweeps use the same measured scenes for selecting and evaluating cutoffs; use a separate held-out seed set for a final generalization claim.
5) Current feature density is N / bounding-box volume of sphere CENTRES, as implemented in SceneFeatures.cpp.
6) The code uses the project's existing scene generator and collision implementations.
