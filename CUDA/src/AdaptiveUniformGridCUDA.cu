
#include <cuda_runtime.h>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>
#include <thrust/scan.h>
#include <thrust/copy.h>

#include <vector>
#include <utility>
#include <algorithm>
#include <stdexcept>
#include <iostream>
#include <cmath>
#include <climits>

#include "../include/SphereGPU.cuh"
#include "../include/CollisionGPU.cuh"
#include "../include/CellWorkloadStats.cuh"

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) \
        throw std::runtime_error(cudaGetErrorString(err)); \
} while (0)

#ifndef ADAPTIVE_TILE_SIZE
#define ADAPTIVE_TILE_SIZE 16
#endif

static constexpr int DEFAULT_TILE_SIZE = ADAPTIVE_TILE_SIZE;
static constexpr int THREADS_PER_BLOCK = 128;

struct AdaptiveCellLess {
    __host__ __device__
    bool operator()(const CellEntry& a,
                    const CellEntry& b) const {
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        if (a.z != b.z) return a.z < b.z;
        return a.sphereIndex < b.sphereIndex;
    }
};

// One task represents one tile pair within one occupied cell.
struct GPUTask {
    int cellId;
    int tileI;
    int tileJ;
};

// Count cell overlaps for each sphere.
__global__ void adaptiveCountEntriesKernel(
    const SphereGPU* spheres,
    int sphereCount,
    float cellSize,
    int* counts)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sphereCount) return;

    SphereGPU s = spheres[i];

    int minX = (int)floorf((s.x - s.radius) / cellSize);
    int maxX = (int)floorf((s.x + s.radius) / cellSize);
    int minY = (int)floorf((s.y - s.radius) / cellSize);
    int maxY = (int)floorf((s.y + s.radius) / cellSize);
    int minZ = (int)floorf((s.z - s.radius) / cellSize);
    int maxZ = (int)floorf((s.z + s.radius) / cellSize);

    long long nx = (long long)maxX - minX + 1;
    long long ny = (long long)maxY - minY + 1;
    long long nz = (long long)maxZ - minZ + 1;

    long long total = nx * ny * nz;

    counts[i] = (total > 0 && total <= INT_MAX)
        ? (int)total : 0;
}

// Generate sphere-cell entries.
__global__ void adaptiveGenerateEntriesKernel(
    const SphereGPU* spheres,
    int sphereCount,
    float cellSize,
    const int* offsets,
    CellEntry* entries)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sphereCount) return;

    SphereGPU s = spheres[i];

    int minX = (int)floorf((s.x - s.radius) / cellSize);
    int maxX = (int)floorf((s.x + s.radius) / cellSize);
    int minY = (int)floorf((s.y - s.radius) / cellSize);
    int maxY = (int)floorf((s.y + s.radius) / cellSize);
    int minZ = (int)floorf((s.z - s.radius) / cellSize);
    int maxZ = (int)floorf((s.z + s.radius) / cellSize);

    int out = offsets[i];

    for (int x = minX; x <= maxX; ++x)
        for (int y = minY; y <= maxY; ++y)
            for (int z = minZ; z <= maxZ; ++z) {
                entries[out++] = {x, y, z, i};
            }
}

// Mark the first entry of each occupied cell.
__global__ void adaptiveMarkCellStartsKernel(
    const CellEntry* entries,
    int entryCount,
    int* flags)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entryCount) return;

    if (i == 0) {
        flags[i] = 1;
        return;
    }

    CellEntry a = entries[i - 1];
    CellEntry b = entries[i];

    flags[i] =
        (a.x != b.x || a.y != b.y || a.z != b.z) ? 1 : 0;
}

// Build cell start/count arrays.
__global__ void adaptiveBuildRangesKernel(
    int entryCount,
    const int* flags,
    const int* groupIds,
    int* cellStarts,
    int* cellCounts)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entryCount) return;

    int cellId = groupIds[i] - 1;

    if (flags[i])
        cellStarts[cellId] = i;

    atomicAdd(&cellCounts[cellId], 1);
}

// Global queue scheduler.
// Each CUDA block fetches one task at a time.
// Threads within that block cooperate on the tile.
__global__ void adaptiveWorkQueueKernel(
    const SphereGPU* spheres,
    const CellEntry* entries,
    const int* cellStarts,
    const int* cellCounts,
    const GPUTask* tasks,
    int taskCount,
    int tileSize,
    unsigned int* nextTask,
    CollisionPair* output,
    unsigned int* outputCount)
{
    __shared__ int sharedTaskIndex;

    while (true) {
        if (threadIdx.x == 0) {
            sharedTaskIndex = (int)atomicAdd(nextTask, 1U);
        }

        __syncthreads();

        int taskIndex = sharedTaskIndex;

        if (taskIndex >= taskCount)
            return;

        GPUTask task = tasks[taskIndex];

        int cellStart = cellStarts[task.cellId];
        int cellCount = cellCounts[task.cellId];

        int rowStart = task.tileI * tileSize;
        int colStart = task.tileJ * tileSize;

        int rowEnd = min(rowStart + tileSize, cellCount);
        int colEnd = min(colStart + tileSize, cellCount);

        // Threads in this block process different rows of the tile.
        for (int localI = rowStart + threadIdx.x;
             localI < rowEnd;
             localI += blockDim.x)
        {
            int sphereIndexA =
                entries[cellStart + localI].sphereIndex;

            SphereGPU a = spheres[sphereIndexA];

            int firstJ = colStart;

            // Diagonal tiles must only process j > i.
            if (task.tileI == task.tileJ)
                firstJ = max(firstJ, localI + 1);

            for (int localJ = firstJ; localJ < colEnd; ++localJ) {
                int sphereIndexB =
                    entries[cellStart + localJ].sphereIndex;

                SphereGPU b = spheres[sphereIndexB];

                if (checkCollisionGPU(a, b)) {
                    unsigned int outputIndex =
                        atomicAdd(outputCount, 1U);

                    output[outputIndex].first = min(a.id, b.id);
                    output[outputIndex].second = max(a.id, b.id);
                }
            }
        }

        // All threads finish this task before fetching another.
        __syncthreads();
    }
}

// Adaptive CUDA Uniform Grid with a global task queue.
std::vector<std::pair<int, int>>
uniformGridCollisionDetectionAdaptiveCUDAWithTileSize(
    const std::vector<SphereGPU>& hostSpheres,
    float cellSize,
    int tileSize)
{
    if (tileSize <= 0)
        throw std::invalid_argument("Tile size must be positive.");

    std::vector<std::pair<int, int>> result;

    if (cellSize <= 0.0f || hostSpheres.size() < 2)
        return result;

    if (hostSpheres.size() > (size_t)INT_MAX)
        throw std::runtime_error("Too many spheres.");

    int sphereCount = (int)hostSpheres.size();

    thrust::device_vector<SphereGPU> dSpheres(
        hostSpheres.begin(), hostSpheres.end());

    thrust::device_vector<int> dCounts(sphereCount);
    thrust::device_vector<int> dOffsets(sphereCount);

    const int blockSize = 256;
    int sphereBlocks = (sphereCount + blockSize - 1) / blockSize;

    adaptiveCountEntriesKernel<<<sphereBlocks, blockSize>>>(
        thrust::raw_pointer_cast(dSpheres.data()),
        sphereCount,
        cellSize,
        thrust::raw_pointer_cast(dCounts.data()));

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    thrust::exclusive_scan(
        dCounts.begin(), dCounts.end(), dOffsets.begin());

    int totalEntries = 0;
    int lastCount = 0;

    CUDA_CHECK(cudaMemcpy(
        &totalEntries,
        thrust::raw_pointer_cast(dOffsets.data()) + sphereCount - 1,
        sizeof(int), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        &lastCount,
        thrust::raw_pointer_cast(dCounts.data()) + sphereCount - 1,
        sizeof(int), cudaMemcpyDeviceToHost));

    if (lastCount > INT_MAX - totalEntries)
        throw std::runtime_error("Too many cell entries.");

    totalEntries += lastCount;

    if (totalEntries <= 0)
        return result;

    thrust::device_vector<CellEntry> dEntries(totalEntries);

    adaptiveGenerateEntriesKernel<<<sphereBlocks, blockSize>>>(
        thrust::raw_pointer_cast(dSpheres.data()),
        sphereCount,
        cellSize,
        thrust::raw_pointer_cast(dOffsets.data()),
        thrust::raw_pointer_cast(dEntries.data()));

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    thrust::sort(dEntries.begin(), dEntries.end(), AdaptiveCellLess());

    thrust::device_vector<int> dFlags(totalEntries);
    thrust::device_vector<int> dGroupIds(totalEntries);

    int entryBlocks = (totalEntries + blockSize - 1) / blockSize;

    adaptiveMarkCellStartsKernel<<<entryBlocks, blockSize>>>(
        thrust::raw_pointer_cast(dEntries.data()),
        totalEntries,
        thrust::raw_pointer_cast(dFlags.data()));

    CUDA_CHECK(cudaGetLastError());

    thrust::inclusive_scan(
        dFlags.begin(), dFlags.end(), dGroupIds.begin());

    int cellCount = 0;

    CUDA_CHECK(cudaMemcpy(
        &cellCount,
        thrust::raw_pointer_cast(dGroupIds.data()) + totalEntries - 1,
        sizeof(int), cudaMemcpyDeviceToHost));

    if (cellCount <= 0)
        return result;

    thrust::device_vector<int> dCellStarts(cellCount);
    thrust::device_vector<int> dCellCounts(cellCount);

    CUDA_CHECK(cudaMemset(
        thrust::raw_pointer_cast(dCellStarts.data()),
        0, cellCount * sizeof(int)));

    CUDA_CHECK(cudaMemset(
        thrust::raw_pointer_cast(dCellCounts.data()),
        0, cellCount * sizeof(int)));

    adaptiveBuildRangesKernel<<<entryBlocks, blockSize>>>(
        totalEntries,
        thrust::raw_pointer_cast(dFlags.data()),
        thrust::raw_pointer_cast(dGroupIds.data()),
        thrust::raw_pointer_cast(dCellStarts.data()),
        thrust::raw_pointer_cast(dCellCounts.data()));

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Read cell populations and construct tile-pair tasks.
    thrust::host_vector<int> hCellCounts = dCellCounts;

    // Calculate workload statistics from occupied grid cells.
    std::vector<int> cellCounts(
        hCellCounts.begin(), hCellCounts.end());

    CellWorkloadStats workloadStats =
        calculateCellWorkloadStats(cellCounts);



    std::vector<GPUTask> hostTasks;

    unsigned long long maxPairs = 0;

    for (int cell = 0; cell < cellCount; ++cell) {
        int n = hCellCounts[cell];

        if (n < 2)
            continue;

        maxPairs += (unsigned long long)n * (n - 1) / 2;

        int tileCount = (n + tileSize - 1) / tileSize;

        for (int tileI = 0; tileI < tileCount; ++tileI) {
            for (int tileJ = tileI; tileJ < tileCount; ++tileJ) {
                hostTasks.push_back({cell, tileI, tileJ});
            }
        }
    }

    if (hostTasks.empty())
        return result;

    if (hostTasks.size() > (size_t)INT_MAX)
        throw std::runtime_error("Too many adaptive tasks.");

    if (maxPairs > 2147483647ULL)
        throw std::runtime_error("Candidate output capacity too large.");

    int taskCount = (int)hostTasks.size();

    thrust::device_vector<GPUTask> dTasks(
        hostTasks.begin(), hostTasks.end());

    thrust::device_vector<unsigned int> dNextTask(1, 0U);
    thrust::device_vector<unsigned int> dOutputCount(1, 0U);

    thrust::device_vector<CollisionPair> dOutput(
        (size_t)maxPairs);

    int device = 0;
    cudaDeviceProp properties;

    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    // Launch enough blocks to keep the GPU supplied with tasks.
    int schedulerBlocks = std::min(
        taskCount, properties.multiProcessorCount * 4);

    adaptiveWorkQueueKernel<<<schedulerBlocks, THREADS_PER_BLOCK>>>(
        thrust::raw_pointer_cast(dSpheres.data()),
        thrust::raw_pointer_cast(dEntries.data()),
        thrust::raw_pointer_cast(dCellStarts.data()),
        thrust::raw_pointer_cast(dCellCounts.data()),
        thrust::raw_pointer_cast(dTasks.data()),
        taskCount,
        tileSize,
        thrust::raw_pointer_cast(dNextTask.data()),
        thrust::raw_pointer_cast(dOutput.data()),
        thrust::raw_pointer_cast(dOutputCount.data()));

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned int actualOutput = 0;

    CUDA_CHECK(cudaMemcpy(
        &actualOutput,
        thrust::raw_pointer_cast(dOutputCount.data()),
        sizeof(unsigned int),
        cudaMemcpyDeviceToHost));

    if (actualOutput > maxPairs)
        throw std::runtime_error("GPU output count exceeded capacity.");

    thrust::host_vector<CollisionPair> hOutput(actualOutput);

    if (actualOutput > 0) {
        thrust::copy(
            dOutput.begin(),
            dOutput.begin() + actualOutput,
            hOutput.begin());
    }

    result.reserve(actualOutput);

    for (const auto& p : hOutput)
        result.emplace_back(p.first, p.second);

    std::sort(result.begin(), result.end());

    result.erase(
        std::unique(result.begin(), result.end()),
        result.end());

    return result;
}


// Compatibility wrapper: preserves the original two-argument API.
std::vector<std::pair<int, int>>
uniformGridCollisionDetectionAdaptiveCUDA(
    const std::vector<SphereGPU>& hostSpheres,
    float cellSize)
{
    return uniformGridCollisionDetectionAdaptiveCUDAWithTileSize(
        hostSpheres, cellSize, DEFAULT_TILE_SIZE);
}
