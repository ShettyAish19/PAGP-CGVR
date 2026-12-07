
#include <cmath>
#include <unordered_map>
#include <tuple>
#include <vector>
#include <stdexcept>

#include "../include/SceneAdaptiveCUDA.cuh"
#include "../include/AdaptiveUniformGridCUDA.cuh"

// Existing baseline CUDA function.
std::vector<std::pair<int, int>>
uniformGridCollisionDetectionCUDA(
    const std::vector<SphereGPU>& spheres,
    float cellSize
);


struct CellCoordinateHash {
    size_t operator()(
        const std::tuple<int, int, int>& key
    ) const noexcept {
        size_t h1 = std::hash<int>{}(std::get<0>(key));
        size_t h2 = std::hash<int>{}(std::get<1>(key));
        size_t h3 = std::hash<int>{}(std::get<2>(key));

        size_t seed = h1;
        seed ^= h2 + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= h3 + 0x9e3779b9 + (seed << 6) + (seed >> 2);

        return seed;
    }
};

// Estimate the number of spheres assigned to each grid cell.
static CellWorkloadStats estimateSceneWorkload(
    const std::vector<SphereGPU>& spheres,
    float cellSize)
{
    std::unordered_map<std::tuple<int, int, int>, int, CellCoordinateHash> cellCounts;

    for (const auto& s : spheres) {
        int minX = static_cast<int>(
            std::floor((s.x - s.radius) / cellSize));
        int maxX = static_cast<int>(
            std::floor((s.x + s.radius) / cellSize));

        int minY = static_cast<int>(
            std::floor((s.y - s.radius) / cellSize));
        int maxY = static_cast<int>(
            std::floor((s.y + s.radius) / cellSize));

        int minZ = static_cast<int>(
            std::floor((s.z - s.radius) / cellSize));
        int maxZ = static_cast<int>(
            std::floor((s.z + s.radius) / cellSize));

        for (int x = minX; x <= maxX; ++x) {
            for (int y = minY; y <= maxY; ++y) {
                for (int z = minZ; z <= maxZ; ++z) {
                    cellCounts[{x, y, z}]++;
                }
            }
        }
    }

    std::vector<int> counts;
    counts.reserve(cellCounts.size());

    for (const auto& cell : cellCounts) {
        counts.push_back(cell.second);
    }

    return calculateCellWorkloadStats(counts);
}

// Main scene-adaptive CUDA function.
SceneAdaptiveCUDAResult
uniformGridCollisionDetectionSceneAdaptiveCUDA(
    const std::vector<SphereGPU>& spheres,
    float cellSize)
{
    if (cellSize <= 0.0f) {
        throw std::invalid_argument(
            "Cell size must be positive.");
    }

    SceneAdaptiveCUDAResult result;

    // Step 1: Estimate workload.
    result.workloadStats =
        estimateSceneWorkload(spheres, cellSize);

    // Step 2: Select the execution strategy.
    result.decision =
        selectCUDAExecutionStrategy(result.workloadStats);

    // Step 3: Execute the selected CUDA implementation.
    if (result.decision.strategy ==
        CUDAExecutionStrategy::BASELINE) {

        result.collisionPairs =
            uniformGridCollisionDetectionCUDA(
                spheres, cellSize);
    }
    else {
        result.collisionPairs =
            uniformGridCollisionDetectionAdaptiveCUDAWithTileSize(
                spheres,
                cellSize,
                result.decision.tileSize);
    }

    return result;
}
