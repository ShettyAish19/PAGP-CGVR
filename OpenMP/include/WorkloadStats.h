#ifndef WORKLOAD_STATS_H
#define WORKLOAD_STATS_H

#include <algorithm>
#include <vector>

struct WorkloadStats {
    int threadsUsed = 0;
    long long totalWorkUnits = 0;
    double averageWorkPerThread = 0.0;
    long long maximumWorkPerThread = 0;
    double imbalanceRatio = 0.0; // max thread work / average thread work
    std::vector<long long> workUnitsPerThread;
};

inline void finalizeWorkloadStats(
    WorkloadStats* stats,
    const std::vector<long long>& perThread)
{
    if (!stats) return;
    stats->workUnitsPerThread = perThread;
    stats->threadsUsed = static_cast<int>(perThread.size());
    stats->totalWorkUnits = 0;
    stats->maximumWorkPerThread = 0;
    for (long long value : perThread) {
        stats->totalWorkUnits += value;
        stats->maximumWorkPerThread =
            std::max(stats->maximumWorkPerThread, value);
    }
    stats->averageWorkPerThread = perThread.empty()
        ? 0.0
        : static_cast<double>(stats->totalWorkUnits) / perThread.size();
    stats->imbalanceRatio =
        stats->averageWorkPerThread > 0.0
        ? stats->maximumWorkPerThread / stats->averageWorkPerThread
        : 0.0;
}
#endif
