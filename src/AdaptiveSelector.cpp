
#include "AdaptiveSelector.h"

AlgorithmType selectAlgorithm(const SceneFeatures& features) {

    // Rule 1: Detect sparse-like scenes
    if (features.spatialDensity < 0.0005f) {
        return AlgorithmType::SWEEP_AND_PRUNE;
    }

    // Rule 2: Detect clustered-like scenes
    if (features.occupancyCoefficientOfVariation > 1.1f) {
        return AlgorithmType::SWEEP_AND_PRUNE;
    }

    // Rule 3: For uniform-like scenes,
    // choose based on the number of objects
    if (features.objectCount >= 5000) {
        return AlgorithmType::SPATIAL_HASH;
    }

    return AlgorithmType::SWEEP_AND_PRUNE;
}


const char* getAlgorithmName(AlgorithmType algorithm) {

    switch (algorithm) {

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
