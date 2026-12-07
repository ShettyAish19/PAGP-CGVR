
#ifndef ADAPTIVE_SELECTOR_H
#define ADAPTIVE_SELECTOR_H

#include "SceneFeatures.h"

// Algorithms supported by our collision detection system
enum class AlgorithmType {
    BRUTE_FORCE,
    UNIFORM_GRID,
    SPATIAL_HASH,
    SWEEP_AND_PRUNE
};

// Select an algorithm using extracted scene features
AlgorithmType selectAlgorithm(const SceneFeatures& features);

// Convert algorithm name to readable text
const char* getAlgorithmName(AlgorithmType algorithm);

#endif
