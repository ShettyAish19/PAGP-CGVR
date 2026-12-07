
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

#include "SphereGPU.cuh"
#include "SceneGenerator.h"
#include "UniformGrid.h"

std::vector<std::pair<int, int>> uniformGridCollisionDetectionCUDA(
    const std::vector<SphereGPU>& spheres,
    float cellSize
);

std::vector<SphereGPU> convertToGPU(const std::vector<Sphere>& input)
{
    std::vector<SphereGPU> output;
    output.reserve(input.size());

    for (const auto& s : input)
        output.push_back({s.id, s.x, s.y, s.z, s.radius});

    return output;
}

bool sameResults(
    std::vector<std::pair<int,int>> cpu,
    std::vector<std::pair<int,int>> gpu)
{
    std::sort(cpu.begin(), cpu.end());
    std::sort(gpu.begin(), gpu.end());
    cpu.erase(std::unique(cpu.begin(), cpu.end()), cpu.end());
    gpu.erase(std::unique(gpu.begin(), gpu.end()), gpu.end());
    return cpu == gpu;
}

template <typename Function>
double measureAverageMs(Function function, int repetitions)
{
    double totalMs = 0.0;
    for (int i = 0; i < repetitions; ++i)
    { 
        auto start = std::chrono::steady_clock::now();
        function();
        auto end = std::chrono::steady_clock::now();
        totalMs += std::chrono::duration<double, std::milli>(end - start).count();
    }
    return totalMs / repetitions;
}

int main()
{
    const int sphereCounts[] = {1000, 2000, 5000};
    const unsigned int seeds[] = {42, 123, 456};

    const SceneType sceneTypes[] = {
        SceneType::UNIFORM,
        SceneType::CLUSTERED,
        SceneType::SPARSE
    };

    const char* sceneNames[] = {
        "UNIFORM", "CLUSTERED", "SPARSE"
    };

    const float spaceSize = 100.0f;
    const float cellSize = 16.0f;
    const int repetitions = 5;

    std::ofstream csv(
        "/content/PAGP-CGVR/PAGP-CGVR/CUDA/results/"
        "uniform_grid_performance.csv"
    );

    if (!csv.is_open())
    {
        std::cerr << "Could not open CSV output file.\n";
        return 1;
    }

    csv << "distribution,spheres,seed,cpu_pairs,gpu_pairs,"
        << "cpu_avg_ms,gpu_avg_ms,speedup,correct\n";

    int passed = 0;
    int failed = 0;

    std::cout << "CUDA Uniform Grid Performance Benchmark\n";
    std::cout << "Repetitions: " << repetitions << "\n\n";

    for (int t = 0; t < 3; ++t)
    {
        for (int n : sphereCounts)
        { 
            for (unsigned int seed : seeds)
            {
                auto cpuScene = generateScene(n, spaceSize, seed, sceneTypes[t]);
                auto gpuScene = convertToGPU(cpuScene);

                auto warmup = uniformGridCollisionDetectionCUDA(gpuScene, cellSize);
                cudaDeviceSynchronize();

                auto cpuPairs = uniformGridCollisionDetection(cpuScene, cellSize);
                auto gpuPairs = uniformGridCollisionDetectionCUDA(gpuScene, cellSize);
                cudaDeviceSynchronize();

                bool correct = sameResults(cpuPairs, gpuPairs);

                double cpuMs = measureAverageMs([&]() {
                    auto result = uniformGridCollisionDetection(cpuScene, cellSize);
                }, repetitions);

                double gpuMs = measureAverageMs([&]() {
                    auto result = uniformGridCollisionDetectionCUDA(gpuScene, cellSize);
                    cudaDeviceSynchronize();
                }, repetitions);

                double speedup = gpuMs > 0.0 ? cpuMs / gpuMs : 0.0;

                std::cout
                    << sceneNames[t]
                    << " | N=" << n
                    << " | Seed=" << seed
                    << " | CPU=" << cpuMs << " ms"
                    << " | GPU=" << gpuMs << " ms"
                    << " | Speedup=" << speedup << "x"
                    << " | " << (correct ? "PASS" : "FAIL")
                    << "\n";

                csv << sceneNames[t] << ","
                    << n << ","
                    << seed << ","
                    << cpuPairs.size() << ","
                    << gpuPairs.size() << ","
                    << cpuMs << ","
                    << gpuMs << ","
                    << speedup << ","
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
    return failed == 0 ? 0 : 1;
}
