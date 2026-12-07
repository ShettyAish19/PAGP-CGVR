#ifndef CELL_WORKLOAD_STATS_CUH
#define CELL_WORKLOAD_STATS_CUH

#include <algorithm>
#include <vector>

struct CellWorkloadStats {
    int occupiedCells = 0;

    long long totalCandidateWork = 0;
    long long maximumCellWork = 0;

    double averageCellWork = 0.0;
    double maximumToAverageRatio = 0.0;
};

inline CellWorkloadStats calculateCellWorkloadStats(
    const std::vector<int>& sphereCountsPerCell)
{
    CellWorkloadStats stats;

    for (int count : sphereCountsPerCell) {

        // Ignore empty cells.
        if (count <= 0)
            continue;

        stats.occupiedCells++;

        if (count < 2)
            continue;

        long long work =
            static_cast<long long>(count) * (count - 1) / 2;

        stats.totalCandidateWork += work;

        stats.maximumCellWork =
            std::max(stats.maximumCellWork, work);
    }

    stats.averageCellWork =
        stats.occupiedCells > 0
        ? static_cast<double>(stats.totalCandidateWork)
            / stats.occupiedCells
        : 0.0;

    stats.maximumToAverageRatio =
        stats.averageCellWork > 0.0
        ? stats.maximumCellWork / stats.averageCellWork
        : 0.0;

    return stats;
}

#endif
