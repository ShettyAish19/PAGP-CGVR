
#include "SweepAndPrune_OMP.h"
#include "Collision.h"

#include <vector>
#include <utility>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <omp.h>

struct IntervalOMP
{
    int sphereIndex;
    float minX;
    float maxX;
};

std::vector<std::pair<int, int>>
sweepAndPruneCollisionDetectionOMP(
    const std::vector<Sphere>& spheres,
    SweepAndPruneOMPStats* stats)
{
    const double totalStart = omp_get_wtime();

    std::vector<std::pair<int, int>> collisions;

    const int numberOfSpheres =
        static_cast<int>(spheres.size());

    if (numberOfSpheres < 2)
    {
        if (stats != nullptr)
        {
            *stats = SweepAndPruneOMPStats{};
            stats->totalTimeMs =
                (omp_get_wtime() - totalStart) * 1000.0;
        }

        return collisions;
    }

    // Step 1: Create X-axis intervals.
    std::vector<IntervalOMP> intervals(numberOfSpheres);

    for (int i = 0; i < numberOfSpheres; i++)
    {
        intervals[i] = {
            i,
            spheres[i].x - spheres[i].radius,
            spheres[i].x + spheres[i].radius
        };
    }

    // Step 2: Sort intervals.
    std::sort(
        intervals.begin(),
        intervals.end(),
        [](const IntervalOMP& a, const IntervalOMP& b)
        {
            return a.minX < b.minX;
        }
    );

    // Step 3: Prepare thread-local storage.
    const int maximumThreads = omp_get_max_threads();

    std::vector<std::vector<std::pair<int, int>>>
        threadCollisions(maximumThreads);

    std::vector<long long>
        threadCandidateChecks(maximumThreads, 0);

    std::vector<long long>
        threadCollisionCounts(maximumThreads, 0);

    int actualThreadCount = 0;

    // Step 4: Parallel sweep.
    const double parallelStart = omp_get_wtime();

    #pragma omp parallel shared(actualThreadCount)
    {
        const int threadID = omp_get_thread_num();

        #pragma omp single
        {
            actualThreadCount = omp_get_num_threads();
        }

        auto& localCollisions = threadCollisions[threadID];

        #pragma omp for schedule(dynamic, 8)
        for (int i = 0; i < numberOfSpheres; i++)
        {
            const IntervalOMP& a = intervals[i];

            const Sphere& sphereA =
                spheres[a.sphereIndex];

            for (int j = i + 1; j < numberOfSpheres; j++)
            {
                const IntervalOMP& b = intervals[j];

                // No later interval can overlap this interval.
                if (b.minX > a.maxX)
                    break;

                // Count candidate pairs that pass the X-axis test.
                threadCandidateChecks[threadID]++;

                const Sphere& sphereB =
                    spheres[b.sphereIndex];

                if (checkCollision(sphereA, sphereB))
                {
                    int firstID =
                        std::min(sphereA.id, sphereB.id);

                    int secondID =
                        std::max(sphereA.id, sphereB.id);

                    localCollisions.push_back(
                        {firstID, secondID}
                    );

                    threadCollisionCounts[threadID]++;
                }
            }
        }
    }

    const double parallelEnd = omp_get_wtime();

    // Step 5: Merge thread-local collision results.
    for (int t = 0; t < actualThreadCount; t++)
    {
        collisions.insert(
            collisions.end(),
            threadCollisions[t].begin(),
            threadCollisions[t].end()
        );
    }

    const double totalEnd = omp_get_wtime();

    // Step 6: Calculate workload statistics.
    if (stats != nullptr)
    {
        stats->threadsUsed = actualThreadCount;

        stats->parallelSweepTimeMs =
            (parallelEnd - parallelStart) * 1000.0;

        stats->totalTimeMs =
            (totalEnd - totalStart) * 1000.0;

        stats->candidateChecksPerThread.clear();
        stats->collisionsPerThread.clear();

        long long totalChecks = 0;
        long long totalThreadCollisions = 0;
        long long maximumWork = 0;

        for (int t = 0; t < actualThreadCount; t++)
        {
            const long long work =
                threadCandidateChecks[t];

            stats->candidateChecksPerThread.push_back(work);

            stats->collisionsPerThread.push_back(
                threadCollisionCounts[t]
            );

            totalChecks += work;
            totalThreadCollisions +=
                threadCollisionCounts[t];

            maximumWork = std::max(maximumWork, work);
        }

        const double averageWork =
            actualThreadCount > 0
                ? static_cast<double>(totalChecks) /
                  actualThreadCount
                : 0.0;

        stats->totalCandidateChecks = totalChecks;
        stats->totalCollisions = totalThreadCollisions;
        stats->averageWorkPerThread = averageWork;
        stats->maximumWorkPerThread = maximumWork;

        stats->imbalanceRatio =
            averageWork > 0.0
                ? maximumWork / averageWork
                : 0.0;
    }

    return collisions;
}
