#ifndef SCENE_ADAPTIVE_SELECTOR_CUH
#define SCENE_ADAPTIVE_SELECTOR_CUH

#include "CellWorkloadStats.cuh"

enum class CUDAExecutionStrategy {
    BASELINE,
    ADAPTIVE_16,
    ADAPTIVE_32
};

struct SelectorDecision {
    CUDAExecutionStrategy strategy;
    int tileSize;
};

inline SelectorDecision selectCUDAExecutionStrategy(
    const CellWorkloadStats& stats)
{
    // Low or moderate cell workload:
    // avoid adaptive scheduling overhead.
    if (stats.maximumCellWork < 10000) {
        return {
            CUDAExecutionStrategy::BASELINE,
            0
        };
    }

    // Heavy cells:
    // use larger adaptive tasks.
    return {
        CUDAExecutionStrategy::ADAPTIVE_32,
        32
    };
}

#endif
