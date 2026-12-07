
#include <cuda_runtime.h>

#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/scan.h>

#include <vector>
#include <stdexcept>
#include <climits>

#include "../include/SharedGridCUDA.cuh"

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) \
        throw std::runtime_error(cudaGetErrorString(err)); \
} while (0)

// Sort entries by cell coordinates, then sphere index.
struct SharedCellLess
{
    __host__ __device__
    bool operator()(const CellEntry& a, const CellEntry& b) const
    {
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        if (a.z != b.z) return a.z < b.z;
        return a.sphereIndex < b.sphereIndex;
    }
};

// Count the cells overlapped by each sphere.
__global__ void sharedCountEntriesKernel(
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

// Generate one entry for each sphere-cell overlap.
__global__ void sharedGenerateEntriesKernel(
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
                entries[out++] = {x, y, z, i};
}

// Mark the first entry belonging to each new cell.
__global__ void sharedMarkCellStartsKernel(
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

// Construct the start and count arrays for occupied cells.
__global__ void sharedBuildRangesKernel(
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

// Build the shared GPU grid.
SharedGridCUDA buildSharedGridCUDA(
    const std::vector<SphereGPU>& hostSpheres,
    float cellSize)
{
    if (cellSize <= 0.0f)
        throw std::invalid_argument("Cell size must be positive.");

    SharedGridCUDA grid;

    if (hostSpheres.size() > (size_t)INT_MAX)
        throw std::runtime_error("Too many spheres.");

    if (hostSpheres.empty())
        return grid;

    int sphereCount = (int)hostSpheres.size();
    const int blockSize = 256;

    // Copy input spheres to the GPU.
    grid.spheres.assign(hostSpheres.begin(), hostSpheres.end());

    thrust::device_vector<int> dCounts(sphereCount);
    thrust::device_vector<int> dOffsets(sphereCount);

    int sphereBlocks = (sphereCount + blockSize - 1) / blockSize;

    // Count sphere-cell overlaps.
    sharedCountEntriesKernel<<<sphereBlocks, blockSize>>>(
        thrust::raw_pointer_cast(grid.spheres.data()),
        sphereCount,
        cellSize,
        thrust::raw_pointer_cast(dCounts.data()));

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Calculate entry offsets.
    thrust::exclusive_scan(
        dCounts.begin(), dCounts.end(), dOffsets.begin());

    int totalEntries = 0;
    int lastCount = 0;

    CUDA_CHECK(cudaMemcpy(
        &totalEntries,
        thrust::raw_pointer_cast(dOffsets.data()) + sphereCount - 1,
        sizeof(int),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        &lastCount,
        thrust::raw_pointer_cast(dCounts.data()) + sphereCount - 1,
        sizeof(int),
        cudaMemcpyDeviceToHost));

    if (lastCount > INT_MAX - totalEntries)
        throw std::runtime_error("Too many cell entries.");

    totalEntries += lastCount;

    if (totalEntries <= 0)
        return grid;

    grid.entryCount = totalEntries;
    grid.entries.resize(totalEntries);

    // Generate sphere-cell entries.
    sharedGenerateEntriesKernel<<<sphereBlocks, blockSize>>>(
        thrust::raw_pointer_cast(grid.spheres.data()),
        sphereCount,
        cellSize,
        thrust::raw_pointer_cast(dOffsets.data()),
        thrust::raw_pointer_cast(grid.entries.data()));

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Sort entries by cell coordinate.
    thrust::sort(
        grid.entries.begin(),
        grid.entries.end(),
        SharedCellLess());

    thrust::device_vector<int> dFlags(totalEntries);
    thrust::device_vector<int> dGroupIds(totalEntries);

    int entryBlocks = (totalEntries + blockSize - 1) / blockSize;

    sharedMarkCellStartsKernel<<<entryBlocks, blockSize>>>(
        thrust::raw_pointer_cast(grid.entries.data()),
        totalEntries,
        thrust::raw_pointer_cast(dFlags.data()));

    CUDA_CHECK(cudaGetLastError());

    // Assign an occupied-cell ID to every entry.
    thrust::inclusive_scan(
        dFlags.begin(), dFlags.end(), dGroupIds.begin());

    CUDA_CHECK(cudaMemcpy(
        &grid.cellCount,
        thrust::raw_pointer_cast(dGroupIds.data()) + totalEntries - 1,
        sizeof(int),
        cudaMemcpyDeviceToHost));

    if (grid.cellCount <= 0)
        return grid;

    grid.cellStarts.resize(grid.cellCount);
    grid.cellCounts.resize(grid.cellCount);

    CUDA_CHECK(cudaMemset(
        thrust::raw_pointer_cast(grid.cellStarts.data()),
        0,
        grid.cellCount * sizeof(int)));

    CUDA_CHECK(cudaMemset(
        thrust::raw_pointer_cast(grid.cellCounts.data()),
        0,
        grid.cellCount * sizeof(int)));

    sharedBuildRangesKernel<<<entryBlocks, blockSize>>>(
        totalEntries,
        thrust::raw_pointer_cast(dFlags.data()),
        thrust::raw_pointer_cast(dGroupIds.data()),
        thrust::raw_pointer_cast(grid.cellStarts.data()),
        thrust::raw_pointer_cast(grid.cellCounts.data()));

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    return grid;
}
