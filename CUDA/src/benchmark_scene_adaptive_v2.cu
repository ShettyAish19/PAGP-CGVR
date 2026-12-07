
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <iomanip>

#include "../include/SphereGPU.cuh"
#include "../include/SceneAdaptiveCUDA.cuh"
#include "../include/AdaptiveUniformGridCUDA.cuh"
#include "../../OpenMP/include/SceneGenerator.h"
#include "../../OpenMP/include/UniformGrid.h"

// Baseline CUDA function
std::vector<std::pair<int,int>>
uniformGridCollisionDetectionCUDA(
    const std::vector<SphereGPU>& spheres,
    float cellSize
);

// CPU reference
std::vector<std::pair<int,int>>
uniformGridCollisionDetection(
    const std::vector<Sphere>& spheres,
    float cellSize
);

using Clock = std::chrono::steady_clock;

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    size_t n = values.size();

    if (n % 2 == 0)
        return (values[n/2 - 1] + values[n/2]) / 2.0;

    return values[n/2];
}

template<typename Function>
double measure(Function function) {
    auto start = Clock::now();
    function();
    auto end = Clock::now();

    return std::chrono::duration<double, std::milli>(
        end - start
    ).count();
}

std::vector<SphereGPU> convertScene(
    const std::vector<Sphere>& input
) {
    std::vector<SphereGPU> output;
    output.reserve(input.size());

    for (const auto& s : input) {
        output.push_back({
            s.id, s.x, s.y, s.z, s.radius
        });
    }

    return output;
}

bool samePairs(
    std::vector<std::pair<int,int>> a,
    std::vector<std::pair<int,int>> b
) {
    for (auto& p : a)
        if (p.first > p.second)
            std::swap(p.first, p.second);

    for (auto& p : b)
        if (p.first > p.second)
            std::swap(p.first, p.second);

    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());

    a.erase(std::unique(a.begin(), a.end()), a.end());
    b.erase(std::unique(b.begin(), b.end()), b.end());

    return a == b;
}

int main() {
    const float cellSize = 16.0f;
    const int repetitions = 5;

    const std::vector<std::string> distributions = {
        "UNIFORM", "CLUSTERED", "SPARSE"
    };

    const std::vector<int> counts = {
        1000, 2000, 5000
    };

    const std::vector<unsigned int> seeds = {
        42, 123, 456
    };

    std::ofstream csv("results/scene_adaptive_comparison_v2.csv");

    if (!csv.is_open()) {
        std::cerr << "Could not open CSV output file.\n";
        return 1;
    }

    csv << "distribution,spheres,seed,"
        << "baseline_avg_ms,baseline_median_ms,"
        << "adaptive32_avg_ms,adaptive32_median_ms,"
        << "selector_avg_ms,selector_median_ms,"
        << "selected_strategy,tile_size,max_cell_work,"
        << "correctness\n";

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "\nSCENE-ADAPTIVE THREE-WAY BENCHMARK\n";
    std::cout << "Repetitions: " << repetitions << "\n\n";

    int passed = 0;
    int failed = 0;

    for (const auto& distribution : distributions) {
        for (int n : counts) {
            for (unsigned int seed : seeds) {

                SceneType sceneType;

                if (distribution == "UNIFORM")
                    sceneType = SceneType::UNIFORM;
                else if (distribution == "CLUSTERED")
                    sceneType = SceneType::CLUSTERED;
                else
                    sceneType = SceneType::SPARSE;

                auto cpuScene = generateScene(
                    n, 100.0f, seed, sceneType
                );

                auto gpuScene = convertScene(cpuScene);

                // CPU reference
                auto reference = uniformGridCollisionDetection(
                    cpuScene, cellSize
                );

                // Warm-up all three methods
                uniformGridCollisionDetectionCUDA(
                    gpuScene, cellSize
                );

                uniformGridCollisionDetectionAdaptiveCUDAWithTileSize(
                    gpuScene, cellSize, 32
                );

                auto warmupSelector =
                    uniformGridCollisionDetectionSceneAdaptiveCUDA(
                        gpuScene, cellSize
                    );

                (void)warmupSelector;

                std::vector<double> baselineTimes;
                std::vector<double> adaptiveTimes;
                std::vector<double> selectorTimes;

                std::vector<std::pair<int,int>> baselineResult;
                std::vector<std::pair<int,int>> adaptiveResult;
                SceneAdaptiveCUDAResult selectorResult;

                // Rotate execution order to reduce fixed-order bias.
                for (int r = 0; r < repetitions; ++r) {

                    int order = r % 3;

                    for (int k = 0; k < 3; ++k) {

                        int method = (order + k) % 3;

                        if (method == 0) {
                            double t = measure([&]() {
                                baselineResult =
                                    uniformGridCollisionDetectionCUDA(
                                        gpuScene, cellSize
                                    );
                            });
                            baselineTimes.push_back(t);
                        }
                        else if (method == 1) {
                            double t = measure([&]() {
                                adaptiveResult =
                                    uniformGridCollisionDetectionAdaptiveCUDAWithTileSize(
                                        gpuScene, cellSize, 32
                                    );
                            });
                            adaptiveTimes.push_back(t);
                        }
                        else {
                            double t = measure([&]() {
                                selectorResult =
                                    uniformGridCollisionDetectionSceneAdaptiveCUDA(
                                        gpuScene, cellSize
                                    );
                            });
                            selectorTimes.push_back(t);
                        }
                    }
                }

                bool correct =
                    samePairs(reference, baselineResult) &&
                    samePairs(reference, adaptiveResult) &&
                    samePairs(reference, selectorResult.collisionPairs);

                if (correct)
                    passed++;
                else
                    failed++;

                double baselineAvg =
                    std::accumulate(
                        baselineTimes.begin(),
                        baselineTimes.end(), 0.0
                    ) / repetitions;

                double adaptiveAvg =
                    std::accumulate(
                        adaptiveTimes.begin(),
                        adaptiveTimes.end(), 0.0
                    ) / repetitions;

                double selectorAvg =
                    std::accumulate(
                        selectorTimes.begin(),
                        selectorTimes.end(), 0.0
                    ) / repetitions;

                std::string strategy =
                    selectorResult.decision.strategy ==
                    CUDAExecutionStrategy::BASELINE
                    ? "BASELINE" : "ADAPTIVE";

                std::cout
                    << distribution
                    << " | N=" << n
                    << " | Seed=" << seed
                    << " | Strategy=" << strategy
                    << " | Baseline=" << baselineAvg
                    << " ms | Adaptive32=" << adaptiveAvg
                    << " ms | Selector=" << selectorAvg
                    << " ms | "
                    << (correct ? "PASS" : "FAIL")
                    << "\n";

                csv
                    << distribution << ","
                    << n << ","
                    << seed << ","
                    << baselineAvg << ","
                    << median(baselineTimes) << ","
                    << adaptiveAvg << ","
                    << median(adaptiveTimes) << ","
                    << selectorAvg << ","
                    << median(selectorTimes) << ","
                    << strategy << ","
                    << selectorResult.decision.tileSize << ","
                    << selectorResult.workloadStats.maximumCellWork << ","
                    << (correct ? "PASS" : "FAIL")
                    << "\n";

                csv.flush();
            }
        }
    }

    csv.close();

    std::cout << "\n====================================\n";
    std::cout << "CORRECTNESS SUMMARY\n";
    std::cout << "Passed: " << passed << "/27\n";
    std::cout << "Failed: " << failed << "/27\n";
    std::cout << "CSV: results/scene_adaptive_comparison_v2.csv\n";
    std::cout << "====================================\n";

    return failed == 0 ? 0 : 1;
}
