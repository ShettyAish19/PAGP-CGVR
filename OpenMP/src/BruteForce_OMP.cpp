#include "BruteForce_OMP.h"
#include "Collision.h"

#include <algorithm>
#include <omp.h>
#include <utility>
#include <vector>

std::vector<std::pair<int, int>> bruteForceCollisionDetectionOMP(
    const std::vector<Sphere>& spheres, WorkloadStats* stats)
{
    const int n = static_cast<int>(spheres.size());
    if (n < 2) {
        finalizeWorkloadStats(stats, {});
        return {};
    }

    const int capacity = std::max(1, omp_get_max_threads());
    std::vector<std::vector<std::pair<int, int>>> localCollisions(capacity);
    std::vector<long long> work(capacity, 0);
    int actualThreads = 1;

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        #pragma omp single
        actualThreads = omp_get_num_threads();

        auto& output = localCollisions[tid];
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                ++work[tid]; // one exact sphere-pair test
                if (checkCollision(spheres[i], spheres[j])) {
                    output.emplace_back(
                        std::min(spheres[i].id, spheres[j].id),
                        std::max(spheres[i].id, spheres[j].id));
                }
            }
        }
    }

    std::vector<std::pair<int, int>> collisions;
    for (int t = 0; t < actualThreads; ++t)
        collisions.insert(collisions.end(),
            localCollisions[t].begin(), localCollisions[t].end());

    work.resize(actualThreads);
    finalizeWorkloadStats(stats, work);
    return collisions;
}
