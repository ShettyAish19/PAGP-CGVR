
#include "AdaptiveSelector.h"
#include <algorithm>

AlgorithmType selectAlgorithm(const SceneFeatures& f)
{
    // Rule 1: Large sparse scenes.
    // Benchmark evidence indicates Spatial Hashing is preferable
    // for the tested large sparse workloads.
    if (f.objectCount >= 10000 &&
        f.spatialDensity < 0.0005f)
    {
        return AlgorithmType::SPATIAL_HASH;
    }

    // Rule 2: Small scenes.
    if (f.objectCount < 1500)
        return AlgorithmType::SWEEP_AND_PRUNE;

    // Rule 3: General sparse scenes.
    if (f.spatialDensity < 0.0005f)
        return AlgorithmType::SWEEP_AND_PRUNE;

    // Rule 4: Highly non-uniform occupancy.
    if (f.occupancyCoefficientOfVariation > 1.1f)
        return AlgorithmType::SWEEP_AND_PRUNE;

    // Rule 5: Large non-sparse scenes.
    if (f.objectCount >= 5000)
        return AlgorithmType::SPATIAL_HASH;

    // Rule 6: Intermediate workloads.
    return AlgorithmType::UNIFORM_GRID;
}


// Select a practical thread count based on scene size.
int selectThreadCount(const SceneFeatures& f, int availableThreads)
{
    const int cap = std::max(1, availableThreads);
    int requested = 1;

    if (f.objectCount >= 10000)
        requested = 16;
    else if (f.objectCount >= 5000)
        requested = 8;
    else if (f.objectCount >= 2000)
        requested = 4;

    // Reduce requested parallelism for highly uneven occupancy.
    if (f.occupancyCoefficientOfVariation > 1.5f &&
        requested > 2)
    {
        requested = std::max(2, requested / 2);
    }

    // Never request more threads than are available.
    return std::min(requested, cap);
}

AdaptiveConfiguration selectAdaptiveConfiguration(
    const SceneFeatures& features,
    int availableThreads)
{
    return {
        selectAlgorithm(features),
        selectThreadCount(features, availableThreads)
    };
}


const char* getAlgorithmName(AlgorithmType algorithm)
{
    switch (algorithm)
    {
        case AlgorithmType::BRUTE_FORCE:
            return "Brute Force";

        case AlgorithmType::UNIFORM_GRID:
            return "Uniform Grid";

        case AlgorithmType::SPATIAL_HASH:
            return "Spatial Hashing";

        case AlgorithmType::SWEEP_AND_PRUNE:
            return "Sweep and Prune";

        default:
            return "Unknown";
    }
}
