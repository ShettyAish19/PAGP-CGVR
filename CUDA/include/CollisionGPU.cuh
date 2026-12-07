
#ifndef CUDA_COLLISION_CUH
#define CUDA_COLLISION_CUH

#include "SphereGPU.cuh"

__device__ inline bool checkCollisionGPU(
    const SphereGPU& a,
    const SphereGPU& b)
{
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;

    float distanceSquared =
        dx * dx + dy * dy + dz * dz;

    float radiusSum = a.radius + b.radius;

    return distanceSquared <= radiusSum * radiusSum;
}

#endif
