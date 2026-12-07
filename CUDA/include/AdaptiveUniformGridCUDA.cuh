#ifndef ADAPTIVE_UNIFORM_GRID_CUDA_CUH
#define ADAPTIVE_UNIFORM_GRID_CUDA_CUH

#include <vector>
#include <utility>

#include "SphereGPU.cuh"

std::vector<std::pair<int, int>>
uniformGridCollisionDetectionAdaptiveCUDA(
    const std::vector<SphereGPU>& hostSpheres,
    float cellSize);

std::vector<std::pair<int, int>>
uniformGridCollisionDetectionAdaptiveCUDAWithTileSize(
    const std::vector<SphereGPU>& hostSpheres,
    float cellSize,
    int tileSize);

#endif
