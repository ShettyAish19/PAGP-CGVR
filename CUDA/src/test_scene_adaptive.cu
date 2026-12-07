
#include <iostream>
#include <vector>
#include <algorithm>

#include "../include/SceneAdaptiveCUDA.cuh"
#include "../../OpenMP/include/SceneGenerator.h"
#include "../../OpenMP/include/UniformGrid.h"

int main() {
    const int sphereCount = 5000;
    const float spaceSize = 100.0f;
    const float cellSize = 16.0f;
    const unsigned int seed = 42;

    auto scene = generateScene(
        sphereCount, spaceSize, seed, SceneType::CLUSTERED
    );

    std::vector<SphereGPU> gpuSpheres;

    for (const auto& s : scene) {
        gpuSpheres.push_back({
            s.id, s.x, s.y, s.z, s.radius
        });
    }

    // CPU reference
    auto cpuPairs =
        uniformGridCollisionDetection(scene, cellSize);

    // Scene-adaptive CUDA
    auto result =
        uniformGridCollisionDetectionSceneAdaptiveCUDA(
            gpuSpheres, cellSize
        );

    // Compare the complete collision-pair sets
    std::sort(cpuPairs.begin(), cpuPairs.end());
    std::sort(
        result.collisionPairs.begin(),
        result.collisionPairs.end()
    );

    bool correct = (cpuPairs == result.collisionPairs);

    std::cout << "\n===== SCENE-ADAPTIVE VALIDATION =====\n";

    std::cout << "CPU collision pairs: "
              << cpuPairs.size() << "\n";

    std::cout << "GPU collision pairs: "
              << result.collisionPairs.size() << "\n";

    std::cout << "Pair-by-pair correctness: "
              << (correct ? "PASS" : "FAIL") << "\n";

    std::cout << "Selected tile size: "
              << result.decision.tileSize << "\n";

    std::cout << "=====================================\n";

    return correct ? 0 : 1;
}
