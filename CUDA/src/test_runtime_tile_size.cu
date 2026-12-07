
#include <iostream>
#include <vector>
#include <algorithm>

#include "../include/SphereGPU.cuh"
#include "../include/AdaptiveUniformGridCUDA.cuh"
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

    // CPU reference using the actual project function
    auto cpuPairs =
        uniformGridCollisionDetection(scene, cellSize);

    std::sort(cpuPairs.begin(), cpuPairs.end());

    for (int tileSize : {16, 32}) {
        auto gpuPairs =
            uniformGridCollisionDetectionAdaptiveCUDAWithTileSize(
                gpuSpheres, cellSize, tileSize
            );

        std::sort(gpuPairs.begin(), gpuPairs.end());

        bool passed = (cpuPairs == gpuPairs);

        std::cout << "Tile size: " << tileSize
                  << " | CPU pairs: " << cpuPairs.size()
                  << " | GPU pairs: " << gpuPairs.size()
                  << " | " << (passed ? "PASS" : "FAIL")
                  << std::endl;

        if (!passed) return 1;
    }

    return 0;
}
