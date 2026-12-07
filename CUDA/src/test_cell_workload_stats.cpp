#include <iostream>
#include <vector>
#include "CellWorkloadStats.cuh"

int main() {

    // Includes empty cells to test occupied-cell counting.
    std::vector<int> counts = {0, 4, 0, 10, 2, 0};

    CellWorkloadStats stats =
        calculateCellWorkloadStats(counts);

    std::cout << "Occupied cells: "
              << stats.occupiedCells << "\n";

    std::cout << "Total candidate work: "
              << stats.totalCandidateWork << "\n";

    std::cout << "Maximum cell work: "
              << stats.maximumCellWork << "\n";

    std::cout << "Average cell work: "
              << stats.averageCellWork << "\n";

    std::cout << "Maximum-to-average ratio: "
              << stats.maximumToAverageRatio << "\n";

    return 0;
}
