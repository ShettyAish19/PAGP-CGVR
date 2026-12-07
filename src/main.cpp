
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <iomanip>


#include "Sphere.h"
#include "Collision.h"
#include "SceneGenerator.h"
#include "UniformGrid.h"
#include "SpatialHash.h"
#include "SweepAndPrune.h"
#include "SceneFeatures.h"
#include "AdaptiveSelector.h"

std::vector<std::pair<int, int>> bruteForceCollisionDetection(
    const std::vector<Sphere>& spheres
);

// Stores the results of one algorithm's benchmark.
struct BenchmarkResult
{
    double averageTime;
    double standardDeviation;

    std::vector<std::pair<int, int>> collisions;
};

// Reusable benchmark function.
template <typename Algorithm>
BenchmarkResult benchmarkAlgorithm(
    const std::vector<Sphere>& spheres,
    int repetitions,
    Algorithm algorithm)
{
    std::vector<double> times;
    std::vector<std::pair<int, int>> collisions;

    // Execute the algorithm multiple times.
    for (int i = 0; i < repetitions; i++)
    {
        auto start = std::chrono::steady_clock::now();

        collisions = algorithm(spheres);

        auto end = std::chrono::steady_clock::now();

        double timeTaken =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        times.push_back(timeTaken);
    }

    // Calculate average execution time.
    double average =
        std::accumulate(times.begin(), times.end(), 0.0)
        / repetitions;

    // Calculate variance.
    double variance = 0.0;

    for (double time : times)
    {
        variance += (time - average) * (time - average);
    }

    variance /= repetitions;

    // Calculate standard deviation.
    double standardDeviation = std::sqrt(variance);

    return {
        average,
        standardDeviation,
        collisions
    };
}


// Stores the timing breakdown of the complete adaptive pipeline.
struct AdaptivePipelineResult
{
    double featureExtractionTime;
    double selectionTime;
    double collisionDetectionTime;
    double totalTime;

    AlgorithmType selectedAlgorithm;

    std::vector<std::pair<int, int>> collisions;
};


// Measures the complete adaptive process.
AdaptivePipelineResult benchmarkAdaptivePipeline(
    const std::vector<Sphere>& spheres,
    float cellSize,
    int repetitions)
{
    double totalFeatureTime = 0.0;
    double totalSelectionTime = 0.0;
    double totalCollisionTime = 0.0;
    double totalPipelineTime = 0.0;

    AlgorithmType selectedAlgorithm = AlgorithmType::BRUTE_FORCE;

    std::vector<std::pair<int, int>> collisions;

    for (int i = 0; i < repetitions; i++)
    {
        // Start timing the complete adaptive pipeline.
        auto pipelineStart = std::chrono::steady_clock::now();

        // 1. Feature extraction
        auto featureStart = std::chrono::steady_clock::now();

        SceneFeatures features =
            calculateSceneFeatures(spheres, cellSize);

        auto featureEnd = std::chrono::steady_clock::now();

        // 2. Algorithm selection
        auto selectionStart = std::chrono::steady_clock::now();

        selectedAlgorithm = selectAlgorithm(features);

        auto selectionEnd = std::chrono::steady_clock::now();

        // 3. Execute the selected collision detection algorithm.
        auto collisionStart = std::chrono::steady_clock::now();

        switch (selectedAlgorithm)
        {
            case AlgorithmType::BRUTE_FORCE:
                collisions = bruteForceCollisionDetection(spheres);
                break;

            case AlgorithmType::UNIFORM_GRID:
                collisions = uniformGridCollisionDetection(
                    spheres, cellSize
                );
                break;

            case AlgorithmType::SPATIAL_HASH:
                collisions = spatialHashCollisionDetection(
                    spheres, cellSize
                );
                break;

            case AlgorithmType::SWEEP_AND_PRUNE:
                collisions = sweepAndPruneCollisionDetection(spheres);
                break;
        }

        auto collisionEnd = std::chrono::steady_clock::now();

        auto pipelineEnd = std::chrono::steady_clock::now();

        // Accumulate individual timings.
        totalFeatureTime +=
            std::chrono::duration<double, std::milli>(
                featureEnd - featureStart
            ).count();

        totalSelectionTime +=
            std::chrono::duration<double, std::milli>(
                selectionEnd - selectionStart
            ).count();

        totalCollisionTime +=
            std::chrono::duration<double, std::milli>(
                collisionEnd - collisionStart
            ).count();

        totalPipelineTime +=
            std::chrono::duration<double, std::milli>(
                pipelineEnd - pipelineStart
            ).count();
    }

    return {
        totalFeatureTime / repetitions,
        totalSelectionTime / repetitions,
        totalCollisionTime / repetitions,
        totalPipelineTime / repetitions,
        selectedAlgorithm,
        collisions
    };
}


// Convert scene type to readable text.
const char* getSceneTypeName(SceneType sceneType)
{
    switch (sceneType)
    {
        case SceneType::UNIFORM:
            return "UNIFORM";

        case SceneType::CLUSTERED:
            return "CLUSTERED";

        case SceneType::SPARSE:
            return "SPARSE";

        default:
            return "UNKNOWN";
    }
}

// Runs all four algorithms for one scene configuration and seed.
void runBenchmark(
    int numberOfSpheres,
    int repetitions,
    SceneType sceneType,
    unsigned int seed
)
{
    const float spaceSize = 100.0f;
    const float cellSize = 16.0f;

    std::cout << "\n\n========================================";
    std::cout << "\nSCENE SIZE: " << numberOfSpheres << " SPHERES";
    std::cout << "\nSCENE TYPE: " << getSceneTypeName(sceneType);
    std::cout << "\nSEED: " << seed;
    std::cout << "\nREPETITIONS: " << repetitions;
    std::cout << "\n========================================\n";

    // Generate scene using the supplied seed.
    std::vector<Sphere> spheres = generateScene(
        numberOfSpheres,
        spaceSize,
        seed,
        sceneType
    );
    // Calculate scene characteristics from actual sphere positions
SceneFeatures features =
    calculateSceneFeatures(spheres, cellSize);
    // Let the adaptive selector choose an algorithm
AlgorithmType selectedAlgorithm = selectAlgorithm(features);

std::cout << "\n--- ADAPTIVE SELECTION ---\n";

std::cout << "Selected Algorithm: "
          << getAlgorithmName(selectedAlgorithm)
          << "\n";
    // Display scene characteristics
    std::cout << std::fixed << std::setprecision(6);
std::cout << "\n--- Scene Characteristics ---\n";

std::cout << "Object Count: "
          << features.objectCount << "\n";

std::cout << "Bounding Box Volume: "
          << features.boundingBoxVolume << "\n";

std::cout << "Spatial Density: "
          << features.spatialDensity << "\n";

std::cout << "Average Cell Occupancy: "
          << features.averageCellOccupancy << "\n";

std::cout << "Maximum Cell Occupancy: "
          << features.maximumCellOccupancy << "\n";

std::cout << "Occupancy Variance: "
          << features.occupancyVariance << "\n";

          std::cout << "Occupancy Coefficient of Variation: "
          << features.occupancyCoefficientOfVariation
          << std::endl;

    std::cout << "Scene generated successfully!\n";

    // 1. Brute Force
    BenchmarkResult brute = benchmarkAlgorithm(
        spheres,
        repetitions,
        [](const std::vector<Sphere>& s)
        {
            return bruteForceCollisionDetection(s);
        }
    );

    // 2. Uniform Grid
    BenchmarkResult grid = benchmarkAlgorithm(
        spheres,
        repetitions,
        [cellSize](const std::vector<Sphere>& s)
        {
            return uniformGridCollisionDetection(s, cellSize);
        }
    );

    // 3. Spatial Hashing
    BenchmarkResult hash = benchmarkAlgorithm(
        spheres,
        repetitions,
        [cellSize](const std::vector<Sphere>& s)
        {
            return spatialHashCollisionDetection(s, cellSize);
        }
    );

    // 4. Sweep-and-Prune
    BenchmarkResult sap = benchmarkAlgorithm(
        spheres,
        repetitions,
        [](const std::vector<Sphere>& s)
        {
            return sweepAndPruneCollisionDetection(s);
        }
    );
    // Run the algorithm selected by the adaptive selector
BenchmarkResult adaptive = benchmarkAlgorithm(
    spheres,
    repetitions,
    [selectedAlgorithm, cellSize](const std::vector<Sphere>& s)
    {
        switch (selectedAlgorithm)
        {
            case AlgorithmType::BRUTE_FORCE:
                return bruteForceCollisionDetection(s);

            case AlgorithmType::UNIFORM_GRID:
                return uniformGridCollisionDetection(s, cellSize);

            case AlgorithmType::SPATIAL_HASH:
                return spatialHashCollisionDetection(s, cellSize);

            case AlgorithmType::SWEEP_AND_PRUNE:
                return sweepAndPruneCollisionDetection(s);
        }

        return bruteForceCollisionDetection(s);
    }
);
// Measure the complete adaptive pipeline.
AdaptivePipelineResult adaptivePipeline =
    benchmarkAdaptivePipeline(
        spheres,
        cellSize,
        repetitions
    );

    /// Sort collision pairs before correctness comparison.
std::sort(brute.collisions.begin(), brute.collisions.end());
std::sort(grid.collisions.begin(), grid.collisions.end());
std::sort(hash.collisions.begin(), hash.collisions.end());
std::sort(sap.collisions.begin(), sap.collisions.end());
std::sort(adaptive.collisions.begin(), adaptive.collisions.end());
std::sort(
    adaptivePipeline.collisions.begin(),
    adaptivePipeline.collisions.end()
);

bool adaptivePipelineMatch =
    brute.collisions == adaptivePipeline.collisions;

    // Correctness validation.
    bool gridMatch = brute.collisions == grid.collisions;
    bool hashMatch = brute.collisions == hash.collisions;
    bool sapMatch = brute.collisions == sap.collisions;
    bool adaptiveMatch = brute.collisions == adaptive.collisions;

    // Identify the actual fastest algorithm from measured timings
AlgorithmType measuredWinner = AlgorithmType::BRUTE_FORCE;
double fastestTime = brute.averageTime;

if (grid.averageTime < fastestTime)
{
    fastestTime = grid.averageTime;
    measuredWinner = AlgorithmType::UNIFORM_GRID;
}

if (hash.averageTime < fastestTime)
{
    fastestTime = hash.averageTime;
    measuredWinner = AlgorithmType::SPATIAL_HASH;
}

if (sap.averageTime < fastestTime)
{
    fastestTime = sap.averageTime;
    measuredWinner = AlgorithmType::SWEEP_AND_PRUNE;
}

// Compare adaptive selection with measured winner
std::cout << "\n--- ADAPTIVE SELECTOR EVALUATION ---\n";

std::cout << "Selector chose: "
          << getAlgorithmName(selectedAlgorithm) << "\n";

std::cout << "Actual fastest: "
          << getAlgorithmName(measuredWinner) << "\n";

std::cout << "Selector decision: "
          << (selectedAlgorithm == measuredWinner
              ? "CORRECT" : "NOT OPTIMAL") << "\n";

std::cout << "Adaptive execution time: "
          << adaptive.averageTime << " ms\n";

std::cout << "\n--- COMPLETE ADAPTIVE PIPELINE TIMING ---\n";

std::cout << "Feature Extraction Time: "
          << adaptivePipeline.featureExtractionTime
          << " ms\n";

std::cout << "Algorithm Selection Time: "
          << adaptivePipeline.selectionTime
          << " ms\n";

std::cout << "Collision Detection Time: "
          << adaptivePipeline.collisionDetectionTime
          << " ms\n";

std::cout << "Total Adaptive Pipeline Time: "
          << adaptivePipeline.totalTime
          << " ms\n";

std::cout << "Fastest execution time: "
          << fastestTime << " ms\n";

    // Display benchmark results.
    std::cout << std::fixed << std::setprecision(3);

    std::cout << "\n--- BENCHMARK RESULTS ---\n";

    std::cout << std::left
              << std::setw(20) << "Algorithm"
              << std::setw(18) << "Average (ms)"
              << std::setw(18) << "Std Dev (ms)"
              << "Speedup\n";

    std::cout << "----------------------------------------------------------\n";

    std::cout << std::left
              << std::setw(20) << "Brute Force"
              << std::setw(18) << brute.averageTime
              << std::setw(18) << brute.standardDeviation
              << "1.00x\n";

    std::cout << std::left
              << std::setw(20) << "Uniform Grid"
              << std::setw(18) << grid.averageTime
              << std::setw(18) << grid.standardDeviation
              << brute.averageTime / grid.averageTime << "x\n";

    std::cout << std::left
              << std::setw(20) << "Spatial Hashing"
              << std::setw(18) << hash.averageTime
              << std::setw(18) << hash.standardDeviation
              << brute.averageTime / hash.averageTime << "x\n";

    std::cout << std::left
              << std::setw(20) << "Sweep-and-Prune"
              << std::setw(18) << sap.averageTime
              << std::setw(18) << sap.standardDeviation
              << brute.averageTime / sap.averageTime << "x\n";

    std::cout << std::left
          << std::setw(20) << "Adaptive Selector"
          << std::setw(18) << adaptive.averageTime
          << std::setw(18) << adaptive.standardDeviation
          << brute.averageTime / adaptive.averageTime << "x\n";

    // Display collision counts.
    std::cout << "\n--- COLLISION COUNTS ---\n";

    std::cout << "Brute Force: "
              << brute.collisions.size() << "\n";

    std::cout << "Uniform Grid: "
              << grid.collisions.size() << "\n";

    std::cout << "Spatial Hashing: "
              << hash.collisions.size() << "\n";

    std::cout << "Sweep-and-Prune: "
              << sap.collisions.size() << "\n";

    // Display correctness.
    std::cout << "\n--- CORRECTNESS CHECK ---\n";

    std::cout << "Uniform Grid: "
              << (gridMatch ? "PASS" : "FAIL") << "\n";

    std::cout << "Spatial Hashing: "
              << (hashMatch ? "PASS" : "FAIL") << "\n";

    std::cout << "Sweep-and-Prune: "
              << (sapMatch ? "PASS" : "FAIL") << "\n";

    std::cout << "Complete Adaptive Pipeline: "
          << (adaptivePipelineMatch ? "PASS" : "FAIL")
          << "\n";

    if (gridMatch && hashMatch && sapMatch  && adaptiveMatch)
    {
        std::cout << "All algorithms detected identical collisions.\n";
    }
    else
    {
        std::cout << "WARNING: Collision results do not match!\n";
    }
    std::cout << "Adaptive Selector: "
          << (adaptiveMatch ? "PASS" : "FAIL") << "\n";
}

int main()
{
    // Each entry contains:
    // {number of spheres, number of repetitions}
    const std::vector<std::pair<int, int>> configurations =
    {
        {1000, 20},
        {2000, 20},
        {5000, 10},
        {10000, 5}
    };

    // Three different spatial distributions.
    const std::vector<SceneType> sceneTypes =
    {
        SceneType::UNIFORM,
        SceneType::CLUSTERED,
        SceneType::SPARSE
    };

    // Five different random seeds.
    const std::vector<unsigned int> seeds =
    {
        42, 123, 456, 789, 1024
    };
    // New unseen seeds for generalization testing.
const std::vector<unsigned int> unseenSeeds =
{
    2026, 777, 999, 12345, 54321
};

    // Run all combinations.
    for (SceneType sceneType : sceneTypes)
    {
        for (auto config : configurations)
        {
            for (unsigned int seed : seeds)
            {
                runBenchmark(
                    config.first,
                    config.second,
                    sceneType,
                    seed
                );
            }
        }
    }
    // Run additional tests using unseen seeds.
std::cout << "\n\n========== UNSEEN SEED EXPERIMENT ==========\n";

for (SceneType sceneType : sceneTypes)
{
    for (auto config : configurations)
    {
        for (unsigned int seed : unseenSeeds)
        {
            runBenchmark(
                config.first,
                config.second,
                sceneType,
                seed
            );
        }
    }
}

    return 0;
}
