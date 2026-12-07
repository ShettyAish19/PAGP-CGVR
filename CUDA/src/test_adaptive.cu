
#include <iostream>
#include <vector>
#include <algorithm>
#include <utility>

#include "SphereGPU.cuh"
#include "SceneGenerator.h"
#include "UniformGrid.h"

std::vector<std::pair<int,int>>
uniformGridCollisionDetectionAdaptiveCUDA(
    const std::vector<SphereGPU>& spheres,
    float cellSize);

std::vector<SphereGPU> convertToGPU(
    const std::vector<Sphere>& input)
{
    std::vector<SphereGPU> output;
    output.reserve(input.size());

    for (const auto& s : input)
        output.push_back({s.id, s.x, s.y, s.z, s.radius});

    return output;
}

bool compareResults(
    std::vector<std::pair<int,int>> cpu,
    std::vector<std::pair<int,int>> gpu)
{
    std::sort(cpu.begin(), cpu.end());
    std::sort(gpu.begin(), gpu.end());

    cpu.erase(std::unique(cpu.begin(), cpu.end()), cpu.end());
    gpu.erase(std::unique(gpu.begin(), gpu.end()), gpu.end());

    return cpu == gpu;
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

    int passed = 0;
    int failed = 0;

    for (int t = 0; t < 3; ++t)
    {
        for (int n : counts)
        {
            for (unsigned int seed : seeds)
            {
                auto cpuScene = generateScene(
                    n, 100.0f, seed, types[t]);

                auto gpuScene = convertToGPU(cpuScene);

                auto cpuPairs =
                    uniformGridCollisionDetection(cpuScene, 16.0f);

                auto gpuPairs =
                    uniformGridCollisionDetectionAdaptiveCUDA(
                        gpuScene, 16.0f);

                bool correct = compareResults(cpuPairs, gpuPairs);

                std::cout
                    << names[t]
                    << " | N=" << n
                    << " | Seed=" << seed
                    << " | CPU pairs=" << cpuPairs.size()
                    << " | Adaptive GPU pairs=" << gpuPairs.size()
                    << " | " << (correct ? "PASS" : "FAIL")
                    << "\n";

                if (correct) ++passed;
                else ++failed;
            }
        }
    }

    std::cout << "\n========== ADAPTIVE CUDA SUMMARY ==========\n";
    std::cout << "Passed: " << passed << "\n";
    std::cout << "Failed: " << failed << "\n";

    return failed == 0 ? 0 : 1;
}
