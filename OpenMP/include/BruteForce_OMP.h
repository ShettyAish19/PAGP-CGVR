#ifndef BRUTE_FORCE_OMP_H
#define BRUTE_FORCE_OMP_H

#include <utility>
#include <vector>
#include "Sphere.h"
#include "WorkloadStats.h"

// Parallel brute-force collision detection. Thread count is controlled
// by OMP_NUM_THREADS or the OpenMP runtime.
std::vector<std::pair<int, int>> bruteForceCollisionDetectionOMP(
    const std::vector<Sphere>& spheres,
    WorkloadStats* stats = nullptr
);

#endif
