#include "UniformGrid_OMP.h"
#include "Collision.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <omp.h>
#include <tuple>
#include <utility>
#include <vector>

std::vector<std::pair<int, int>> uniformGridCollisionDetectionOMP(
    const std::vector<Sphere>& spheres,
    float cellSize, WorkloadStats* stats)
{
    std::vector<std::pair<int, int>> collisions;

    if (cellSize <= 0.0f || spheres.size() < 2) {
        finalizeWorkloadStats(stats, {});
        return collisions;
    }

    // Step 1: Build the grid sequentially.
    // This avoids concurrent modifications to std::map and its cell vectors.
    std::map<std::tuple<int, int, int>, std::vector<int>> grid;

    for (int i = 0; i < static_cast<int>(spheres.size()); ++i)
    {
        const Sphere& sphere = spheres[i];

        const int minX = static_cast<int>(std::floor(
            (sphere.x - sphere.radius) / cellSize));
        const int maxX = static_cast<int>(std::floor(
            (sphere.x + sphere.radius) / cellSize));
        const int minY = static_cast<int>(std::floor(
            (sphere.y - sphere.radius) / cellSize));
        const int maxY = static_cast<int>(std::floor(
            (sphere.y + sphere.radius) / cellSize));
        const int minZ = static_cast<int>(std::floor(
            (sphere.z - sphere.radius) / cellSize));
        const int maxZ = static_cast<int>(std::floor(
            (sphere.z + sphere.radius) / cellSize));

        for (int x = minX; x <= maxX; ++x)
            for (int y = minY; y <= maxY; ++y)
                for (int z = minZ; z <= maxZ; ++z)
                    grid[{x, y, z}].push_back(i);
    }

    // Step 2: Store pointers to cell contents so OpenMP can use an indexed loop.
    std::vector<const std::vector<int>*> cells;
    cells.reserve(grid.size());

    for (const auto& entry : grid)
        cells.push_back(&entry.second);

    // Step 3: Check each cell independently using thread-local output.
    const int maximumThreads = std::max(1, omp_get_max_threads());
    std::vector<std::vector<std::pair<int, int>>> localCollisions(maximumThreads);
    std::vector<long long> work(maximumThreads, 0);
    int actualThreads = 1;

    #pragma omp parallel
    {
        const int threadID = omp_get_thread_num();
        #pragma omp single
        actualThreads = omp_get_num_threads();
        auto& output = localCollisions[threadID];

        #pragma omp for schedule(dynamic, 1)
        for (int cellIndex = 0;
             cellIndex < static_cast<int>(cells.size());
             ++cellIndex)
        {
            const std::vector<int>& objects = *cells[cellIndex];

            for (int i = 0; i < static_cast<int>(objects.size()); ++i)
            {
                for (int j = i + 1;
                     j < static_cast<int>(objects.size());
                     ++j)
                {
                    const Sphere& a = spheres[objects[i]];
                    const Sphere& b = spheres[objects[j]];

                    ++work[threadID]; // one candidate pair test
                    if (checkCollision(a, b))
                    {
                        const int firstID = std::min(a.id, b.id);
                        const int secondID = std::max(a.id, b.id);
                        output.emplace_back(firstID, secondID);
                    }
                }
            }
        }
    }

    // Step 4: Merge, sort, and remove duplicate pairs.
    // A pair may have been found in more than one shared grid cell.
    for (const auto& threadResults : localCollisions)
    {
        collisions.insert(
            collisions.end(),
            threadResults.begin(),
            threadResults.end()
        );
    }

    work.resize(actualThreads);
    finalizeWorkloadStats(stats, work);
    std::sort(collisions.begin(), collisions.end());
    collisions.erase(
        std::unique(collisions.begin(), collisions.end()),
        collisions.end()
    );

    return collisions;
}
