
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <utility>
#include <chrono>
#include <iomanip>
#include <cuda_runtime.h>

#include "SphereGPU.cuh"
#include "SceneGenerator.h"
#include "UniformGrid.h"

std::vector<std::pair<int,int>>
uniformGridCollisionDetectionCUDA(
    const std::vector<SphereGPU>&, float);

std::vector<std::pair<int,int>>
uniformGridCollisionDetectionAdaptiveCUDA(
    const std::vector<SphereGPU>&, float);

std::vector<SphereGPU> convertToGPU(
    const std::vector<Sphere>& input)
{
    std::vector<SphereGPU> output;
    output.reserve(input.size());

    for (const auto& s : input)
        output.push_back({s.id, s.x, s.y, s.z, s.radius});

    return output;
}

template <typename Function>
double averageTime(Function function, int repetitions)
{
    double total = 0.0;

    for (int i = 0; i < repetitions; ++i)
    {
        auto start = std::chrono::steady_clock::now();

        function();

        cudaDeviceSynchronize();

        auto end = std::chrono::steady_clock::now();

        total += std::chrono::duration<double, std::milli>(
            end - start).count();
    }

    return total / repetitions;
}

int main()
{
    const int counts[] = {1000, 2000, 5000};
    const unsigned int seeds[] = {42, 123, 456};

    const SceneType types[] = {
        SceneType::UNIFORM,
        SceneType::CLUSTERED,
        SceneType::SPARSE
    };

    const char* names[] = {
        "UNIFORM", "CLUSTERED", "SPARSE"
    };

    const int repetitions = 5;
    const float cellSize = 16.0f;

    std::ofstream csv(
        "/content/PAGP-CGVR/PAGP-CGVR/CUDA/results/"
        "adaptive_performance.csv");

    if (!csv.is_open())
    {
        std::cerr << "Cannot open output CSV.\n";
        return 1;
    }

    csv << "distribution,spheres,seed,cpu_ms,"
        << "baseline_gpu_ms,adaptive_gpu_ms,"
        << "baseline_speedup,adaptive_speedup,"
        << "adaptive_vs_baseline,correct\n";

    int passed = 0;
    int failed = 0;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Baseline CUDA vs Adaptive CUDA Benchmark\n";
    std::cout << "Repetitions: " << repetitions << "\n\n";

    for (int t = 0; t < 3; ++t)
    {
        for (int n : counts)
        {
            for (unsigned int seed : seeds)
            {
                auto cpuScene = generateScene(
                    n, 100.0f, seed, types[t]);

                auto gpuScene = convertToGPU(cpuScene);

                // Warm-up both GPU implementations.
                auto warmBase =
                    uniformGridCollisionDetectionCUDA(
                        gpuScene, cellSize);

                auto warmAdaptive =
                    uniformGridCollisionDetectionAdaptiveCUDA(
                        gpuScene, cellSize);

                cudaDeviceSynchronize();

                auto cpuPairs =
                    uniformGridCollisionDetection(
                        cpuScene, cellSize);

                auto baselinePairs =
                    uniformGridCollisionDetectionCUDA(
                        gpuScene, cellSize);

                auto adaptivePairs =
                    uniformGridCollisionDetectionAdaptiveCUDA(
                        gpuScene, cellSize);

                std::sort(cpuPairs.begin(), cpuPairs.end());
                std::sort(baselinePairs.begin(), baselinePairs.end());
                std::sort(adaptivePairs.begin(), adaptivePairs.end());

                bool correct =
                    cpuPairs == baselinePairs &&
                    cpuPairs == adaptivePairs;

                double cpuMs = averageTime([&]() {
                    auto result = uniformGridCollisionDetection(
                        cpuScene, cellSize);
                }, repetitions);

                double baselineMs = averageTime([&]() {
                    auto result = uniformGridCollisionDetectionCUDA(
                        gpuScene, cellSize);
                }, repetitions);

                double adaptiveMs = averageTime([&]() {
                    auto result =
                        uniformGridCollisionDetectionAdaptiveCUDA(
                            gpuScene, cellSize);
                }, repetitions);

                double baselineSpeedup =
                    baselineMs > 0 ? cpuMs / baselineMs : 0;

                double adaptiveSpeedup =
                    adaptiveMs > 0 ? cpuMs / adaptiveMs : 0;

                double adaptiveVsBaseline =
                    adaptiveMs > 0 ? baselineMs / adaptiveMs : 0;

                std::cout
                    << names[t]
                    << " | N=" << n
                    << " | Seed=" << seed
                    << " | Baseline=" << baselineMs << " ms"
                    << " | Adaptive=" << adaptiveMs << " ms"
                    << " | Adaptive/Baseline="
                    << adaptiveVsBaseline << "x"
                    << " | " << (correct ? "PASS" : "FAIL")
                    << "\n";

                csv << names[t] << ","
                    << n << ","
                    << seed << ","
                    << cpuMs << ","
                    << baselineMs << ","
                    << adaptiveMs << ","
                    << baselineSpeedup << ","
                    << adaptiveSpeedup << ","
                    << adaptiveVsBaseline << ","
                    << (correct ? "PASS" : "FAIL")
                    << "\n";

                if (correct) ++passed;
                else ++failed;
            }
        }
    }

    csv.close();

    std::cout << "\n========== SUMMARY ==========\n";
    std::cout << "Passed: " << passed << "\n";
    std::cout << "Failed: " << failed << "\n";
    std::cout << "CSV: CUDA/results/adaptive_performance.csv\n";

    return failed == 0 ? 0 : 1;
}
