
#include <iostream>
#include <vector>
#include <algorithm>
#include <string>

#include "SphereGPU.cuh"
#include "SceneGenerator.h"
#include "UniformGrid.h"  // Added: declares uniformGridCollisionDetection()

std::vector<CollisionPair> uniformGridCollisionDetectionCUDA(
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
    std::vector<std::pair<int, int>> cpu,
    std::vector<CollisionPair> gpu)
{
    for (auto& p : gpu)
        if (p.first > p.second)
            std::swap(p.first, p.second);

    std::sort(cpu.begin(), cpu.end());
    std::sort(gpu.begin(), gpu.end(),
        [](const CollisionPair& a, const CollisionPair& b)
        {
            return a.first != b.first
                ? a.first < b.first
                : a.second < b.second;
        });

    cpu.erase(std::unique(cpu.begin(), cpu.end()), cpu.end());

    gpu.erase(std::unique(gpu.begin(), gpu.end(),
        [](const CollisionPair& a, const CollisionPair& b)
        {
            return a.first == b.first && a.second == b.second;
        }), gpu.end());

    if (cpu.size() != gpu.size())
        return false;

    for (size_t i = 0; i < cpu.size(); ++i)
        if (cpu[i].first != gpu[i].first ||
            cpu[i].second != gpu[i].second)
            return false;

    return true;
}

int main()
{
    const int sphereCounts[] = {1000, 2000, 5000};
    const unsigned int seeds[] = {42, 123, 456};
    const float spaceSize = 100.0f;
    const float cellSize = 16.0f;

    const SceneType sceneTypes[] = {
        SceneType::UNIFORM,
        SceneType::CLUSTERED,
        SceneType::SPARSE
    };

    const char* sceneNames[] = {
        "UNIFORM", "CLUSTERED", "SPARSE"
    };

    int passed = 0;
    int failed = 0;

    for (int t = 0; t < 3; ++t)
    {
        for (int n : sphereCounts)
        {
            for (unsigned int seed : seeds)
            {
                auto cpuScene = generateScene(
                    n, spaceSize, seed, sceneTypes[t]);

                auto gpuScene = convertToGPU(cpuScene);

                auto cpuPairs = uniformGridCollisionDetection(
                    cpuScene, cellSize);

                auto gpuPairs = uniformGridCollisionDetectionCUDA(
                    gpuScene, cellSize);

                bool correct = sameResults(cpuPairs, gpuPairs);

                std::cout << sceneNames[t]
                          << " | Spheres: " << n
                          << " | Seed: " << seed
                          << " | CPU pairs: " << cpuPairs.size()
                          << " | GPU pairs: " << gpuPairs.size()
                          << " | " << (correct ? "PASS" : "FAIL")
                          << std::endl;

                correct ? ++passed : ++failed;
            }
        }
    }

    std::cout << "\n========== SUMMARY ==========\n"
              << "Passed: " << passed << "\n"
              << "Failed: " << failed << std::endl;

    return failed == 0 ? 0 : 1;
}
