// =====================================================================
// Unseen-seed evaluation of the scene-adaptive selector.
//
// Reuses the project's own code UNCHANGED:
//   generateScene, calculateSceneFeatures, selectAdaptiveConfiguration,
//   all 4 sequential + 4 OpenMP broad-phase algorithms.
//
// For every (distribution, size, NEW seed) it:
//   1. extracts scene features and asks the C++ selector for a choice
//   2. times the 4 sequential algorithms   (same reps as main.cpp)
//   3. times the 4 OpenMP algorithms at T = 1,2,4,8,16 threads
//   4. checks every result against Brute Force (pair-by-pair)
//   5. writes one CSV row (all measured times + labels)
//
// Timing method is identical to main.cpp: steady_clock, no warm-up,
// mean over 20/20/10/5 repetitions for N = 1000/2000/5000/10000.
// Usage:  unseen_selector_eval [output.csv] [unseen|dev]
// =====================================================================
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <string>
#include <utility>
#include <vector>

#include "AdaptiveSelector.h"
#include "BruteForce_OMP.h"
#include "Collision.h"
#include "SceneFeatures.h"
#include "SceneGenerator.h"
#include "SpatialHash.h"
#include "SpatialHash_OMP.h"
#include "SweepAndPrune.h"
#include "SweepAndPrune_OMP.h"
#include "UniformGrid.h"
#include "UniformGrid_OMP.h"

using Pairs = std::vector<std::pair<int, int>>;

std::vector<std::pair<int, int>> bruteForceCollisionDetection(
    const std::vector<Sphere>& spheres);

// Seeds that do NOT appear in the 600 development records
// (those used: 42,123,456,777,789,999,1024,2026,12345,54321).
static const std::vector<unsigned int> UNSEEN_SEEDS = {
    7, 31, 101, 202, 303, 404, 505, 606, 707, 808,
    1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999, 31415};

// Development seeds (already present in the 600 records) - used only as a
// same-machine control:  unseen_selector_eval out.csv dev
static const std::vector<unsigned int> DEV_SEEDS = {
    42, 123, 456, 777, 789, 999, 1024, 2026, 12345, 54321};

static const std::vector<int> THREADS = {1, 2, 4, 8, 16};
static const float SPACE = 100.0f, CELL = 16.0f;

template <typename F>
double timeIt(int reps, F f, Pairs& out)
{
    double sum = 0.0;
    for (int i = 0; i < reps; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        out = f();
        auto t1 = std::chrono::steady_clock::now();
        sum += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return sum / reps;
}

static const char* algName(AlgorithmType a)
{
    switch (a) {
        case AlgorithmType::BRUTE_FORCE:     return "BruteForce";
        case AlgorithmType::UNIFORM_GRID:    return "UniformGrid";
        case AlgorithmType::SPATIAL_HASH:    return "SpatialHashing";
        case AlgorithmType::SWEEP_AND_PRUNE: return "SweepAndPrune";
    }
    return "?";
}

int main(int argc, char** argv)
{
    const std::string outPath = argc > 1 ? argv[1] : "unseen_selector_results.csv";
    const bool useDev = argc > 2 && std::string(argv[2]) == "dev";
    const std::vector<unsigned int>& SEEDS = useDev ? DEV_SEEDS : UNSEEN_SEEDS;
    omp_set_dynamic(0);

    const std::vector<std::pair<int, int>> sizes = {
        {1000, 20}, {2000, 20}, {5000, 10}, {10000, 5}};
    const std::vector<std::pair<SceneType, const char*>> dists = {
        {SceneType::UNIFORM, "UNIFORM"},
        {SceneType::CLUSTERED, "CLUSTERED"},
        {SceneType::SPARSE, "SPARSE"}};
    const char* ALG[4] = {"BruteForce", "UniformGrid", "SpatialHashing", "SweepAndPrune"};

    std::ofstream csv(outPath);
    csv << "distribution,size,seed,reps,density,cv,max_occupancy,selected_algorithm";
    for (int t : THREADS) csv << ",selected_threads_T" << t;
    for (auto a : ALG) csv << ",seq_" << a << "_ms";
    for (int t : THREADS) for (auto a : ALG) csv << ",omp" << t << "_" << a << "_ms";
    csv << ",all_correct\n";
    csv << std::fixed << std::setprecision(6);

    int scene = 0;
    const int total = (int)(dists.size() * sizes.size() * SEEDS.size());
    for (auto& d : dists)
    for (auto& sz : sizes)
    for (unsigned int seed : SEEDS) {
        ++scene;
        const int N = sz.first, reps = sz.second;
        std::vector<Sphere> s = generateScene(N, SPACE, seed, d.first);
        SceneFeatures f = calculateSceneFeatures(s, CELL);

        // ---- selector decision (the real C++ rules) ----
        AdaptiveConfiguration base = selectAdaptiveConfiguration(f, 16);
        csv << d.second << ',' << N << ',' << seed << ',' << reps << ','
            << f.spatialDensity << ',' << f.occupancyCoefficientOfVariation << ','
            << f.maximumCellOccupancy << ',' << algName(base.algorithm);
        for (int t : THREADS)
            csv << ',' << selectAdaptiveConfiguration(f, t).threadCount;

        bool ok = true;
        Pairs ref, p;
        omp_set_num_threads(1);

        // ---- sequential ----
        double seq[4];
        seq[0] = timeIt(reps, [&] { return bruteForceCollisionDetection(s); }, ref);
        std::sort(ref.begin(), ref.end());
        seq[1] = timeIt(reps, [&] { return uniformGridCollisionDetection(s, CELL); }, p);
        std::sort(p.begin(), p.end()); ok &= (p == ref);
        seq[2] = timeIt(reps, [&] { return spatialHashCollisionDetection(s, CELL); }, p);
        std::sort(p.begin(), p.end()); ok &= (p == ref);
        seq[3] = timeIt(reps, [&] { return sweepAndPruneCollisionDetection(s); }, p);
        std::sort(p.begin(), p.end()); ok &= (p == ref);
        for (double v : seq) csv << ',' << v;

        // ---- OpenMP at each thread count ----
        for (int t : THREADS) {
            omp_set_num_threads(t);
            double o[4];
            o[0] = timeIt(reps, [&] { return bruteForceCollisionDetectionOMP(s); }, p);
            std::sort(p.begin(), p.end()); ok &= (p == ref);
            o[1] = timeIt(reps, [&] { return uniformGridCollisionDetectionOMP(s, CELL); }, p);
            std::sort(p.begin(), p.end()); ok &= (p == ref);
            o[2] = timeIt(reps, [&] { return spatialHashCollisionDetectionOMP(s, CELL); }, p);
            std::sort(p.begin(), p.end()); ok &= (p == ref);
            o[3] = timeIt(reps, [&] { return sweepAndPruneCollisionDetectionOMP(s); }, p);
            std::sort(p.begin(), p.end()); ok &= (p == ref);
            for (double v : o) csv << ',' << v;
        }
        csv << ',' << (ok ? 1 : 0) << '\n';
        csv.flush();
        std::cerr << "[" << scene << "/" << total << "] " << d.second << " N=" << N
                  << " seed=" << seed << " selected=" << algName(base.algorithm)
                  << " correct=" << ok << "\n";
    }
    return 0;
}
