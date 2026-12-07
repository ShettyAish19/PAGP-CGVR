#include <iostream>
#include "SceneAdaptiveSelector.cuh"

int main() {

    CellWorkloadStats lowWork;
    lowWork.totalCandidateWork = 2868;
    lowWork.maximumCellWork = 15;

    CellWorkloadStats highWork;
    highWork.totalCandidateWork = 1207681;
    highWork.maximumCellWork = 207690;

    SelectorDecision lowDecision =
        selectCUDAExecutionStrategy(lowWork);

    SelectorDecision highDecision =
        selectCUDAExecutionStrategy(highWork);

    std::cout << "Low workload tile size: "
              << lowDecision.tileSize << "\n";

    std::cout << "High workload tile size: "
              << highDecision.tileSize << "\n";

    return 0;
}
