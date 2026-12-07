#ifndef SPATIAL_HASH_OMP_H
#define SPATIAL_HASH_OMP_H

#include <utility>
#include <vector>
#include "Sphere.h"
#include "WorkloadStats.h"

// Hash-grid construction is sequential; per-cell pair checks are parallel.
std::vector<std::pair<int, int>> spatialHashCollisionDetectionOMP(
    const std::vector<Sphere>& spheres,
    float cellSize,
    WorkloadStats* stats = nullptr
);

#endif
