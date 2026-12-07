
#include <iostream>
#include <vector>
#include <algorithm>
#include <string>

#include "../include/SceneAdaptiveCUDA.cuh"
#include "../../OpenMP/include/SceneGenerator.h"
#include "../../OpenMP/include/UniformGrid.h"

int main() {

    const float spaceSize = 100.0f;
    const float cellSize = 16.0f;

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

    int passed = 0;
    int failed = 0;

    std::cout << "\n===== 27-SCENE ADAPTIVE VALIDATION =====\n";

    for (int t = 0; t < 3; ++t) {
        for (int n : sphereCounts) {
            for (unsigned int seed : seeds) {

                auto scene = generateScene(
                    n, spaceSize, seed, sceneTypes[t]
                );

                std::vector<SphereGPU> gpuSpheres;

                for (const auto& s : scene) {
                    gpuSpheres.push_back({
                        s.id, s.x, s.y, s.z, s.radius
                    });
                }

                auto cpuPairs =
                    uniformGridCollisionDetection(scene, cellSize);

                auto result =
                    uniformGridCollisionDetectionSceneAdaptiveCUDA(
                        gpuSpheres, cellSize
                    );

                std::sort(cpuPairs.begin(), cpuPairs.end());

                std::sort(
                    result.collisionPairs.begin(),
                    result.collisionPairs.end()
                );

                bool correct =
                    (cpuPairs == result.collisionPairs);

                if (correct) passed++;
                else failed++;

                std::string strategy =
                    result.decision.strategy ==
                    CUDAExecutionStrategy::BASELINE
                    ? "BASELINE"
                    : "ADAPTIVE";

                std::cout
                    << sceneNames[t]
                    << " | N=" << n
                    << " | Seed=" << seed
                    << " | MaxWork="
                    << result.workloadStats.maximumCellWork
                    << " | Strategy=" << strategy
                    << " | Tile=" << result.decision.tileSize
                    << " | CPU=" << cpuPairs.size()
                    << " | GPU=" << result.collisionPairs.size()
                    << " | " << (correct ? "PASS" : "FAIL")
                    << std::endl;
            }
        }
    }

    std::cout << "\n===== FINAL SUMMARY =====\n";
    std::cout << "Passed: " << passed << "/27\n";
    std::cout << "Failed: " << failed << "/27\n";
    std::cout << "=========================\n";

    return failed == 0 ? 0 : 1;
}
