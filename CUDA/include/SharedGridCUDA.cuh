#ifndef SHARED_GRID_CUDA_CUH
#define SHARED_GRID_CUDA_CUH

#include <vector>
#include <thrust/device_vector.h>
#include "SphereGPU.cuh"

struct SharedGridCUDA
{
    thrust::device_vector<SphereGPU> spheres;
    thrust::device_vector<CellEntry> entries;

    thrust::device_vector<int> cellStarts;
    thrust::device_vector<int> cellCounts;

    int cellCount = 0;
    int entryCount = 0;
};

// Build the shared GPU grid.
SharedGridCUDA buildSharedGridCUDA(
    const std::vector<SphereGPU>& hostSpheres,
    float cellSize
);

#endif
