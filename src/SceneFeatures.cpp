
#include "SceneFeatures.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <tuple>
#include <unordered_map>

// Hash function for 3D cell coordinates.
// Uses the same general approach as SpatialHash.cpp.
struct SceneCellHash
{
    std::size_t operator()(
        const std::tuple<int, int, int>& cell) const
    {
        auto [x, y, z] = cell;

        std::size_t h1 = std::hash<int>{}(x);
        std::size_t h2 = std::hash<int>{}(y);
        std::size_t h3 = std::hash<int>{}(z);

        return h1 ^ (h2 << 1) ^ (h3 << 2);
    }
};

SceneFeatures calculateSceneFeatures(
    const std::vector<Sphere>& spheres,
    float cellSize
)
{
    SceneFeatures features{};

    // Step 1: Handle invalid input.
    if (spheres.empty() || cellSize <= 0.0f)
    {
        return features;
    }

    // Step 2: Count objects.
    features.objectCount = static_cast<int>(spheres.size());

    // Step 3: Calculate the bounding box of sphere centres.

    float minX = spheres[0].x;
    float maxX = spheres[0].x;

    float minY = spheres[0].y;
    float maxY = spheres[0].y;

    float minZ = spheres[0].z;
    float maxZ = spheres[0].z;

    for (const Sphere& sphere : spheres)
    {
        minX = std::min(minX, sphere.x);
        maxX = std::max(maxX, sphere.x);

        minY = std::min(minY, sphere.y);
        maxY = std::max(maxY, sphere.y);

        minZ = std::min(minZ, sphere.z);
        maxZ = std::max(maxZ, sphere.z);
    }

    float lengthX = maxX - minX;
    float lengthY = maxY - minY;
    float lengthZ = maxZ - minZ;

    features.boundingBoxVolume =
        lengthX * lengthY * lengthZ;

    // Step 4: Calculate spatial density.

    const float minimumVolume = 0.000001f;

    features.spatialDensity =
        features.objectCount /
        std::max(features.boundingBoxVolume, minimumVolume);

    // Step 5: Count sphere centres in grid cells.
    // unordered_map provides average constant-time lookup.

    std::unordered_map<
        std::tuple<int, int, int>,
        int,
        SceneCellHash
    > cellOccupancy;

    // Reserve space to reduce repeated hash-table resizing.
    cellOccupancy.reserve(spheres.size());

    for (const Sphere& sphere : spheres)
    {
        int cellX = static_cast<int>(
            std::floor(sphere.x / cellSize));

        int cellY = static_cast<int>(
            std::floor(sphere.y / cellSize));

        int cellZ = static_cast<int>(
            std::floor(sphere.z / cellSize));

        auto cellKey = std::make_tuple(cellX, cellY, cellZ);

        cellOccupancy[cellKey]++;
    }

    // Step 6: Calculate average occupancy,
    // maximum occupancy and variance.

    int occupiedCellCount = 0;
    int maximumOccupancy = 0;

    // Welford's online algorithm for population variance.
    double mean = 0.0;
    double varianceSum = 0.0;

    for (const auto& cell : cellOccupancy)
    {
        int occupancy = cell.second;

        occupiedCellCount++;

        maximumOccupancy =
            std::max(maximumOccupancy, occupancy);

        double difference = occupancy - mean;

        mean += difference / occupiedCellCount;

        double differenceAfterMeanUpdate = occupancy - mean;

        varianceSum +=
            difference * differenceAfterMeanUpdate;
    }

    features.averageCellOccupancy =
        static_cast<float>(mean);

    features.maximumCellOccupancy =
        maximumOccupancy;

    features.occupancyVariance =
        static_cast<float>(
            varianceSum / occupiedCellCount
        );

    // Step 7: Calculate coefficient of variation.

    if (features.averageCellOccupancy > 0.0f)
    {
        features.occupancyCoefficientOfVariation =
            std::sqrt(features.occupancyVariance) /
            features.averageCellOccupancy;
    }

    return features;
}
