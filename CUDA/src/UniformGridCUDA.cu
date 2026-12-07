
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

#include "../include/SphereGPU.cuh"
#include "../include/CollisionGPU.cuh"

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            throw std::runtime_error(cudaGetErrorString(err));\
        }                                                     \
    } while (0)

struct CellLess
{
    __host__ __device__
    bool operator()(const CellEntry& a,
                    const CellEntry& b) const
    {
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        if (a.z != b.z) return a.z < b.z;
        return a.sphereIndex < b.sphereIndex;
    }
};

// Count the number of cells overlapped by each sphere.
__global__ void countEntriesKernel(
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

    if (total > 0 && total <= 2147483647LL)
        counts[i] = (int)total;
    else
        counts[i] = 0;
}

// Generate one entry for every sphere-cell overlap.
__global__ void generateEntriesKernel(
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
            for (int z = minZ; z <= maxZ; ++z)
            {
                entries[out].x = x;
                entries[out].y = y;
                entries[out].z = z;
                entries[out].sphereIndex = i;
                ++out;
            }
}

// Mark the first entry of each new cell.
__global__ void markCellStartsKernel(
    const CellEntry* entries,
    int entryCount,
    int* flags)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entryCount) return;

    if (i == 0)
    {
        flags[i] = 1;
        return;
    }

    CellEntry a = entries[i - 1];
    CellEntry b = entries[i];

    flags[i] =
        (a.x != b.x || a.y != b.y || a.z != b.z) ? 1 : 0;
}

// Convert the scanned cell IDs into cell start/count arrays.
__global__ void buildRangesKernel(
    const CellEntry* entries,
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

// One CUDA block processes one cell.
// Threads share the work of checking pairs in that cell.
__global__ void collisionKernel(
    const SphereGPU* spheres,
    const CellEntry* entries,
    const int* cellStarts,
    const int* cellCounts,
    int cellCount,
    CollisionPair* output,
    unsigned int* outputCount)
{
    int cell = blockIdx.x;
    if (cell >= cellCount) return;

    int start = cellStarts[cell];
    int count = cellCounts[cell];

    for (int localI = threadIdx.x;
         localI < count;
         localI += blockDim.x)
    {
        int sphereIndexA = entries[start + localI].sphereIndex;
        SphereGPU a = spheres[sphereIndexA];

        for (int localJ = localI + 1;
             localJ < count;
             ++localJ)
        {
            int sphereIndexB = entries[start + localJ].sphereIndex;
            SphereGPU b = spheres[sphereIndexB];

            if (checkCollisionGPU(a, b))
            {
                unsigned int outputIndex =
                    atomicAdd(outputCount, 1);

                int firstID = min(a.id, b.id);
                int secondID = max(a.id, b.id);

                output[outputIndex].first = firstID;
                output[outputIndex].second = secondID;
            }
        }
    }
}

// Host-side CUDA Uniform Grid implementation.
std::vector<std::pair<int, int>> uniformGridCollisionDetectionCUDA(
    const std::vector<SphereGPU>& hostSpheres,
    float cellSize)
{
    std::vector<std::pair<int, int>> result;

    if (cellSize <= 0.0f || hostSpheres.size() < 2)
        return result;

    if (hostSpheres.size() > 2147483647ULL)
        throw std::runtime_error("Too many spheres for this implementation.");

    int sphereCount = (int)hostSpheres.size();

    thrust::device_vector<SphereGPU> dSpheres(
        hostSpheres.begin(), hostSpheres.end());

    thrust::device_vector<int> dCounts(sphereCount);
    thrust::device_vector<int> dOffsets(sphereCount);

    const int blockSize = 256;
    const int sphereBlocks = (sphereCount + blockSize - 1) / blockSize;

    countEntriesKernel<<<sphereBlocks, blockSize>>>(
        thrust::raw_pointer_cast(dSpheres.data()),
        sphereCount,
        cellSize,
        thrust::raw_pointer_cast(dCounts.data()));

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    thrust::exclusive_scan(
        dCounts.begin(), dCounts.end(), dOffsets.begin());

    int totalEntries = 0;

    CUDA_CHECK(cudaMemcpy(
        &totalEntries,
        thrust::raw_pointer_cast(dOffsets.data()) + sphereCount - 1,
        sizeof(int),
        cudaMemcpyDeviceToHost));

    int lastCount = 0;
    CUDA_CHECK(cudaMemcpy(
        &lastCount,
        thrust::raw_pointer_cast(dCounts.data()) + sphereCount - 1,
        sizeof(int),
        cudaMemcpyDeviceToHost));

    totalEntries += lastCount;

    if (totalEntries <= 0)
        return result;

    thrust::device_vector<CellEntry> dEntries(totalEntries);

    generateEntriesKernel<<<sphereBlocks, blockSize>>>(
        thrust::raw_pointer_cast(dSpheres.data()),
        sphereCount,
        cellSize,
        thrust::raw_pointer_cast(dOffsets.data()),
        thrust::raw_pointer_cast(dEntries.data()));

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Sort by 3D cell coordinate, then sphere index.
    thrust::sort(dEntries.begin(), dEntries.end(), CellLess());

    thrust::device_vector<int> dFlags(totalEntries);
    thrust::device_vector<int> dGroupIds(totalEntries);

    int entryBlocks = (totalEntries + blockSize - 1) / blockSize;

    markCellStartsKernel<<<entryBlocks, blockSize>>>(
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
        sizeof(int),
        cudaMemcpyDeviceToHost));

    if (cellCount <= 0)
        return result;

    thrust::device_vector<int> dCellStarts(cellCount);
    thrust::device_vector<int> dCellCounts(cellCount);

    CUDA_CHECK(cudaMemset(
        thrust::raw_pointer_cast(dCellStarts.data()),
        0,
        cellCount * sizeof(int)));

    CUDA_CHECK(cudaMemset(
        thrust::raw_pointer_cast(dCellCounts.data()),
        0,
        cellCount * sizeof(int)));

    buildRangesKernel<<<entryBlocks, blockSize>>>(
        thrust::raw_pointer_cast(dEntries.data()),
        totalEntries,
        thrust::raw_pointer_cast(dFlags.data()),
        thrust::raw_pointer_cast(dGroupIds.data()),
        thrust::raw_pointer_cast(dCellStarts.data()),
        thrust::raw_pointer_cast(dCellCounts.data()));

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Compute the exact output capacity: sum of n*(n-1)/2.
    thrust::host_vector<int> hCellCounts = dCellCounts;

    unsigned long long maxPairs = 0;

    for (int n : hCellCounts)
        maxPairs += (unsigned long long)n * (n - 1) / 2;

    if (maxPairs == 0)
        return result;

    if (maxPairs > 2147483647ULL)
        throw std::runtime_error("Candidate output capacity is too large.");

    thrust::device_vector<CollisionPair> dOutput((size_t)maxPairs);
    thrust::device_vector<unsigned int> dOutputCount(1, 0);

    collisionKernel<<<cellCount, 128>>>(
        thrust::raw_pointer_cast(dSpheres.data()),
        thrust::raw_pointer_cast(dEntries.data()),
        thrust::raw_pointer_cast(dCellStarts.data()),
        thrust::raw_pointer_cast(dCellCounts.data()),
        cellCount,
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

    thrust::host_vector<CollisionPair> hOutput(actualOutput);

    if (actualOutput > 0)
        thrust::copy(
            dOutput.begin(),
            dOutput.begin() + actualOutput,
            hOutput.begin());

    result.reserve(actualOutput);

    for (const auto& p : hOutput)
        result.emplace_back(p.first, p.second);

    // A sphere pair may share more than one grid cell.
    std::sort(result.begin(), result.end());
    result.erase(
        std::unique(result.begin(), result.end()),
        result.end());

    return result;
}
