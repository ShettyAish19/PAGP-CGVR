
#ifndef SCENE_ADAPTIVE_CUDA_CUH
#define SCENE_ADAPTIVE_CUDA_CUH

#include <vector>
#include <utility>

#include "SphereGPU.cuh"
#include "CellWorkloadStats.cuh"
#include "SceneAdaptiveSelector.cuh"

struct SceneAdaptiveCUDAResult {
    std::vector<std::pair<int, int>> collisionPairs;
    CellWorkloadStats workloadStats;
    SelectorDecision decision;
};

SceneAdaptiveCUDAResult
uniformGridCollisionDetectionSceneAdaptiveCUDA(
    const std::vector<SphereGPU>& spheres,
    float cellSize
);

#endif
