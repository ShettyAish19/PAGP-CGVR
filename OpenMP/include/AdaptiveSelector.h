
#ifndef ADAPTIVE_SELECTOR_H
#define ADAPTIVE_SELECTOR_H

#include "SceneFeatures.h"

enum class AlgorithmType {
    BRUTE_FORCE,
    UNIFORM_GRID,
    SPATIAL_HASH,
    SWEEP_AND_PRUNE
};

struct AdaptiveConfiguration
{
    AlgorithmType algorithm;
    int threadCount;
};

AlgorithmType selectAlgorithm(const SceneFeatures& features);

int selectThreadCount(
    const SceneFeatures& features,
    int availableThreads
);

AdaptiveConfiguration selectAdaptiveConfiguration(
    const SceneFeatures& features,
    int availableThreads
);

const char* getAlgorithmName(AlgorithmType algorithm);

#endif
