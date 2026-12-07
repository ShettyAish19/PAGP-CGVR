
#include <iostream>
#include <vector>
#include <utility>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <string>
#include <cmath>
#include <omp.h>

#include "Sphere.h"
#include "Collision.h"
#include "UniformGrid.h"
#include "SpatialHash.h"
#include "SweepAndPrune.h"
#include "SceneFeatures.h"
#include "AdaptiveSelector.h"
#include "BruteForce_OMP.h"
#include "UniformGrid_OMP.h"
#include "SpatialHash_OMP.h"
#include "SweepAndPrune_OMP.h"
#include "WorkloadStats.h"

std::vector<std::pair<int, int>> bruteForceCollisionDetection(
    const std::vector<Sphere>& spheres
);

const char* algorithmId(AlgorithmType algorithm)
{
    switch (algorithm)
    {
        case AlgorithmType::BRUTE_FORCE:
            return "BruteForce";
        case AlgorithmType::UNIFORM_GRID:
            return "UniformGrid";
        case AlgorithmType::SPATIAL_HASH:
            return "SpatialHashing";
        case AlgorithmType::SWEEP_AND_PRUNE:
            return "SweepAndPrune";
        default:
            return "Unknown";
    }
}

const char* selectionReason(const SceneFeatures& f)
{
    if (f.objectCount >= 10000 &&
        f.spatialDensity < 0.0005f)
        return "Large, very sparse scene";

    if (f.objectCount < 1500)
        return "Small scene";

    if (f.spatialDensity < 0.0005f)
        return "Sparse scene";

    if (f.occupancyCoefficientOfVariation > 1.1f)
        return "High cell occupancy variation";

    if (f.objectCount >= 5000)
        return "Large scene";

    return "Intermediate scene";
}

int main()
{
    std::ios::sync_with_stdio(false);

    std::string requestedAlgorithm, algorithm, mode;
    int threads, sphereCount;
    float cellSize;

    if (!(std::cin >> requestedAlgorithm >> mode >> threads
          >> cellSize >> sphereCount))
    {
        std::cerr << "Invalid input header\n";
        return 1;
    }

    if (sphereCount < 0 || sphereCount > 100000)
    {
        std::cerr << "Invalid sphere count\n";
        return 1;
    }

    if (cellSize <= 0.0f)
    {
        std::cerr << "Invalid cell size\n";
        return 1;
    }

    std::vector<Sphere> spheres;
    spheres.reserve(sphereCount);

    for (int i = 0; i < sphereCount; ++i)
    {
        Sphere s;

        if (!(std::cin >> s.id >> s.x >> s.y
              >> s.z >> s.radius))
        {
            std::cerr << "Invalid sphere data\n";
            return 1;
        }

        if (s.radius < 0.0f)
        {
            std::cerr << "Invalid sphere radius\n";
            return 1;
        }

        spheres.push_back(s);
    }

    if (threads < 1)
        threads = 1;

    SceneFeatures features =
        calculateSceneFeatures(spheres, cellSize);

    std::string reason = "Manual algorithm selection";

    if (requestedAlgorithm == "AUTO")
    {
        int availableThreads = std::max(1, omp_get_num_procs());

        AdaptiveConfiguration config =
            selectAdaptiveConfiguration(features, availableThreads);

        algorithm = algorithmId(config.algorithm);
        reason = selectionReason(features);

        if (mode == "OpenMP")
            threads = config.threadCount;
        else
            threads = 1;
    }
    else
    {
        algorithm = requestedAlgorithm;

        if (mode == "CPU")
            threads = 1;
    }

    const std::vector<std::string> validAlgorithms = {
        "BruteForce",
        "UniformGrid",
        "SpatialHashing",
        "SweepAndPrune"
    };

    if (std::find(validAlgorithms.begin(),
                  validAlgorithms.end(),
                  algorithm) == validAlgorithms.end())
    {
        std::cerr << "Unknown algorithm\n";
        return 1;
    }

    if (mode != "CPU" && mode != "OpenMP")
    {
        std::cerr << "Unknown execution mode\n";
        return 1;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    std::vector<std::pair<int, int>> collisions;
    WorkloadStats workloadStats;

    const auto start =
        std::chrono::high_resolution_clock::now();

    if (mode == "CPU")
    {
        if (algorithm == "BruteForce")
            collisions = bruteForceCollisionDetection(spheres);
        else if (algorithm == "UniformGrid")
            collisions = uniformGridCollisionDetection(
                spheres, cellSize);
        else if (algorithm == "SpatialHashing")
            collisions = spatialHashCollisionDetection(
                spheres, cellSize);
        else if (algorithm == "SweepAndPrune")
            collisions = sweepAndPruneCollisionDetection(spheres);
    }
    else
    {
        if (algorithm == "BruteForce")
            collisions = bruteForceCollisionDetectionOMP(
                spheres, &workloadStats);
        else if (algorithm == "UniformGrid")
            collisions = uniformGridCollisionDetectionOMP(
                spheres, cellSize, &workloadStats);
        else if (algorithm == "SpatialHashing")
            collisions = spatialHashCollisionDetectionOMP(
                spheres, cellSize, &workloadStats);
        else if (algorithm == "SweepAndPrune")
            collisions = sweepAndPruneCollisionDetectionOMP(
                spheres, nullptr);
    }

    const auto end =
        std::chrono::high_resolution_clock::now();

    const double elapsedMs =
        std::chrono::duration<double, std::milli>(
            end - start).count();

    std::sort(collisions.begin(), collisions.end());

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "{";
    std::cout << "\"requestedAlgorithm\":\""
              << requestedAlgorithm << "\",";
    std::cout << "\"algorithm\":\"" << algorithm << "\",";
    std::cout << "\"mode\":\"" << mode << "\",";
    std::cout << "\"threads\":" << threads << ",";
    std::cout << "\"selectionReason\":\"" << reason << "\",";
    std::cout << "\"sceneFeatures\":{";
    std::cout << "\"objectCount\":" << features.objectCount << ",";
    std::cout << "\"boundingBoxVolume\":"
              << features.boundingBoxVolume << ",";
    std::cout << "\"spatialDensity\":"
              << features.spatialDensity << ",";
    std::cout << "\"averageCellOccupancy\":"
              << features.averageCellOccupancy << ",";
    std::cout << "\"maximumCellOccupancy\":"
              << features.maximumCellOccupancy << ",";
    std::cout << "\"occupancyVariance\":"
              << features.occupancyVariance << ",";
    std::cout << "\"occupancyCoefficientOfVariation\":"
              << features.occupancyCoefficientOfVariation;
    std::cout << "},";

    std::cout << "\"executionTimeMs\":" << elapsedMs << ",";
    std::cout << "\"collisionCount\":" << collisions.size() << ",";
    std::cout << "\"collisions\":[";

    for (size_t i = 0; i < collisions.size(); ++i)
    {
        if (i > 0)
            std::cout << ",";

        std::cout << "["
                  << collisions[i].first << ","
                  << collisions[i].second << "]";
    }

    std::cout << "],";

    std::cout << "\"workload\":{";
    std::cout << "\"threadsUsed\":"
              << workloadStats.threadsUsed << ",";
    std::cout << "\"totalWorkUnits\":"
              << workloadStats.totalWorkUnits << ",";
    std::cout << "\"imbalanceRatio\":"
              << workloadStats.imbalanceRatio;
    std::cout << "}";

    std::cout << "}\n";

    return 0;
}
