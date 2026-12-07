#ifndef UNIFORM_GRID_OMP_H
#define UNIFORM_GRID_OMP_H

#include <utility>
#include <vector>
#include "Sphere.h"
#include "WorkloadStats.h"

// OpenMP version of uniform-grid collision detection.
// Grid construction is sequential; cell candidate checks are parallel.
std::vector<std::pair<int, int>> uniformGridCollisionDetectionOMP(
    const std::vector<Sphere>& spheres,
    float cellSize,
    WorkloadStats* stats = nullptr
);

#endif
