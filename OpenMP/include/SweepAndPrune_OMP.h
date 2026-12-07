#pragma once

#include "Sphere.h"
#include <vector>
#include <utility>

struct SweepAndPruneOMPStats {
    int threadsUsed = 0;
    double parallelSweepTimeMs = 0.0;
    double totalTimeMs = 0.0;
    long long totalCandidateChecks = 0;
    long long totalCollisions = 0;
    double averageWorkPerThread = 0.0;
    long long maximumWorkPerThread = 0;
    double imbalanceRatio = 0.0;
    std::vector<long long> candidateChecksPerThread;
    std::vector<long long> collisionsPerThread;
};

std::vector<std::pair<int, int>> sweepAndPruneCollisionDetectionOMP(
    const std::vector<Sphere>& spheres,
    SweepAndPruneOMPStats* stats = nullptr
);
