#include "SpatialHash_OMP.h"
#include "Collision.h"

#include <unordered_map>
#include <tuple>
#include <vector>
#include <algorithm>
#include <cmath>
#include <omp.h>

namespace {
struct CellHashOMP {
    std::size_t operator()(const std::tuple<int,int,int>& cell) const {
        auto [x,y,z] = cell;
        const std::size_t h1 = std::hash<int>{}(x);
        const std::size_t h2 = std::hash<int>{}(y);
        const std::size_t h3 = std::hash<int>{}(z);
        return h1 ^ (h2 << 1) ^ (h3 << 2);
    }
};
}

std::vector<std::pair<int, int>> spatialHashCollisionDetectionOMP(
    const std::vector<Sphere>& spheres, float cellSize, WorkloadStats* stats)
{
    std::vector<std::pair<int,int>> collisions;
    if (cellSize <= 0.0f || spheres.size() < 2) { finalizeWorkloadStats(stats, {}); return collisions; }

    using Cell = std::tuple<int,int,int>;
    std::unordered_map<Cell, std::vector<int>, CellHashOMP> hashGrid;

    // Keep construction identical to the sequential implementation.
    for (int i = 0; i < static_cast<int>(spheres.size()); ++i) {
        const Sphere& s = spheres[i];
        const int minX = static_cast<int>(std::floor((s.x-s.radius)/cellSize));
        const int maxX = static_cast<int>(std::floor((s.x+s.radius)/cellSize));
        const int minY = static_cast<int>(std::floor((s.y-s.radius)/cellSize));
        const int maxY = static_cast<int>(std::floor((s.y+s.radius)/cellSize));
        const int minZ = static_cast<int>(std::floor((s.z-s.radius)/cellSize));
        const int maxZ = static_cast<int>(std::floor((s.z+s.radius)/cellSize));
        for (int x=minX; x<=maxX; ++x)
            for (int y=minY; y<=maxY; ++y)
                for (int z=minZ; z<=maxZ; ++z)
                    hashGrid[{x,y,z}].push_back(i);
    }

    // Freeze cell membership before parallel work; no shared writes in the loop.
    std::vector<const std::vector<int>*> cells;
    cells.reserve(hashGrid.size());
    for (const auto& entry : hashGrid) cells.push_back(&entry.second);

    const int threadCapacity = std::max(1, omp_get_max_threads());
    std::vector<std::vector<std::pair<int,int>>> localPairs(threadCapacity);
    std::vector<long long> work(threadCapacity, 0);
    int actualThreads = 1;

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        #pragma omp single
        actualThreads = omp_get_num_threads();
        auto& output = localPairs[tid];
        #pragma omp for schedule(dynamic, 1)
        for (int c=0; c<static_cast<int>(cells.size()); ++c) {
            const auto& objects = *cells[c];
            for (int i=0; i<static_cast<int>(objects.size()); ++i) {
                for (int j=i+1; j<static_cast<int>(objects.size()); ++j) {
                    const Sphere& a = spheres[objects[i]];
                    const Sphere& b = spheres[objects[j]];
                    ++work[tid]; // one candidate pair test
                    if (checkCollision(a,b))
                        output.emplace_back(std::min(a.id,b.id), std::max(a.id,b.id));
                }
            }
        }
    }

    work.resize(actualThreads);
    finalizeWorkloadStats(stats, work);
    std::size_t total = 0;
    for (const auto& v : localPairs) total += v.size();
    collisions.reserve(total);
    for (auto& v : localPairs)
        collisions.insert(collisions.end(), v.begin(), v.end());
    std::sort(collisions.begin(), collisions.end());
    collisions.erase(std::unique(collisions.begin(), collisions.end()), collisions.end());
    return collisions;
}
