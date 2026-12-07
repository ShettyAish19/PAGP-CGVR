
#include <iostream>
#include <fstream>
#include <vector>
#include <map>
#include <unordered_map>
#include <tuple>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <iomanip>
#include <functional>

#include "../../OpenMP/include/SceneGenerator.h"

using Clock = std::chrono::steady_clock;

struct WorkStats {
    int occupiedCells = 0;
    long long totalWork = 0;
    long long maximumWork = 0;
};

struct CellHash {
    size_t operator()(
        const std::tuple<int,int,int>& key
    ) const noexcept {
        size_t h1 = std::hash<int>{}(std::get<0>(key));
        size_t h2 = std::hash<int>{}(std::get<1>(key));
        size_t h3 = std::hash<int>{}(std::get<2>(key));

        size_t seed = h1;
        seed ^= h2 + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        seed ^= h3 + 0x9e3779b9 + (seed << 6) + (seed >> 2);

        return seed;
    }
};

WorkStats calculateStats(const std::vector<int>& counts) {
    WorkStats stats;

    for (int count : counts) {
        if (count <= 0) continue;

        stats.occupiedCells++;

        if (count < 2) continue;

        long long work =
            static_cast<long long>(count) * (count - 1) / 2;

        stats.totalWork += work;
        stats.maximumWork =
            std::max(stats.maximumWork, work);
    }

    return stats;
}

// Version 1: ordered map
WorkStats estimateMap(
    const std::vector<Sphere>& spheres,
    float cellSize
) {
    std::map<std::tuple<int,int,int>, int> cellCounts;

    for (const auto& s : spheres) {
        int minX = static_cast<int>(std::floor((s.x-s.radius)/cellSize));
        int maxX = static_cast<int>(std::floor((s.x+s.radius)/cellSize));
        int minY = static_cast<int>(std::floor((s.y-s.radius)/cellSize));
        int maxY = static_cast<int>(std::floor((s.y+s.radius)/cellSize));
        int minZ = static_cast<int>(std::floor((s.z-s.radius)/cellSize));
        int maxZ = static_cast<int>(std::floor((s.z+s.radius)/cellSize));

        for (int x=minX; x<=maxX; ++x)
            for (int y=minY; y<=maxY; ++y)
                for (int z=minZ; z<=maxZ; ++z)
                    cellCounts[{x,y,z}]++;
    }

    std::vector<int> counts;
    counts.reserve(cellCounts.size());

    for (const auto& cell : cellCounts)
        counts.push_back(cell.second);

    return calculateStats(counts);
}

// Version 2: unordered map
WorkStats estimateHash(
    const std::vector<Sphere>& spheres,
    float cellSize
) {
    std::unordered_map<
        std::tuple<int,int,int>, int, CellHash
    > cellCounts;

    for (const auto& s : spheres) {
        int minX = static_cast<int>(std::floor((s.x-s.radius)/cellSize));
        int maxX = static_cast<int>(std::floor((s.x+s.radius)/cellSize));
        int minY = static_cast<int>(std::floor((s.y-s.radius)/cellSize));
        int maxY = static_cast<int>(std::floor((s.y+s.radius)/cellSize));
        int minZ = static_cast<int>(std::floor((s.z-s.radius)/cellSize));
        int maxZ = static_cast<int>(std::floor((s.z+s.radius)/cellSize));

        for (int x=minX; x<=maxX; ++x)
            for (int y=minY; y<=maxY; ++y)
                for (int z=minZ; z<=maxZ; ++z)
                    cellCounts[{x,y,z}]++;
    }

    std::vector<int> counts;
    counts.reserve(cellCounts.size());

    for (const auto& cell : cellCounts)
        counts.push_back(cell.second);

    return calculateStats(counts);
}

bool sameStats(const WorkStats& a, const WorkStats& b) {
    return a.occupiedCells == b.occupiedCells &&
           a.totalWork == b.totalWork &&
           a.maximumWork == b.maximumWork;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    size_t n = values.size();

    return n % 2
        ? values[n/2]
        : (values[n/2-1] + values[n/2]) / 2.0;
}

template<typename Function>
double measure(Function function) {
    auto start = Clock::now();
    function();
    auto end = Clock::now();

    return std::chrono::duration<double, std::micro>(
        end-start
    ).count();
}

int main() {
    const float cellSize = 16.0f;
    const int repetitions = 100;

    std::ofstream csv("results/estimator_comparison.csv");

    if (!csv.is_open()) {
        std::cerr << "Cannot open output CSV.\n";
        return 1;
    }

    csv << "distribution,spheres,seed,"
        << "map_avg_us,map_median_us,"
        << "hash_avg_us,hash_median_us,"
        << "hash_improvement_percent,stats_match\n";

    std::vector<std::string> distributions = {
        "UNIFORM", "CLUSTERED", "SPARSE"
    };

    std::vector<int> sizes = {1000, 2000, 5000};
    std::vector<unsigned int> seeds = {42, 123, 456};

    int passed = 0;
    int failed = 0;

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "ESTIMATOR COMPARISON: MAP vs HASH\n";
    std::cout << "Repetitions: " << repetitions << "\n\n";

    for (const auto& distribution : distributions) {
        for (int n : sizes) {
            for (unsigned int seed : seeds) {

                SceneType type =
                    distribution == "UNIFORM" ? SceneType::UNIFORM :
                    distribution == "CLUSTERED" ? SceneType::CLUSTERED :
                    SceneType::SPARSE;

                auto scene = generateScene(
                    n, 100.0f, seed, type
                );

                WorkStats mapStats = estimateMap(scene, cellSize);
                WorkStats hashStats = estimateHash(scene, cellSize);

                bool correct = sameStats(mapStats, hashStats);

                if (correct) passed++;
                else failed++;

                std::vector<double> mapTimes;
                std::vector<double> hashTimes;

                // Warm-up
                estimateMap(scene, cellSize);
                estimateHash(scene, cellSize);

                // Alternate order to reduce systematic order bias.
                for (int r = 0; r < repetitions; ++r) {
                    if (r % 2 == 0) {
                        mapTimes.push_back(measure([&]() {
                            auto result = estimateMap(scene, cellSize);
                            (void)result;
                        }));

                        hashTimes.push_back(measure([&]() {
                            auto result = estimateHash(scene, cellSize);
                            (void)result;
                        }));
                    } else {
                        hashTimes.push_back(measure([&]() {
                            auto result = estimateHash(scene, cellSize);
                            (void)result;
                        }));

                        mapTimes.push_back(measure([&]() {
                            auto result = estimateMap(scene, cellSize);
                            (void)result;
                        }));
                    }
                }

                double mapAvg =
                    std::accumulate(mapTimes.begin(), mapTimes.end(), 0.0)
                    / repetitions;

                double hashAvg =
                    std::accumulate(hashTimes.begin(), hashTimes.end(), 0.0)
                    / repetitions;

                double improvement =
                    (mapAvg - hashAvg) / mapAvg * 100.0;

                std::cout
                    << distribution
                    << " | N=" << n
                    << " | Seed=" << seed
                    << " | Map=" << mapAvg
                    << " us | Hash=" << hashAvg
                    << " us | Improvement=" << improvement
                    << "% | " << (correct ? "PASS" : "FAIL")
                    << "\n";

                csv << distribution << ","
                    << n << ","
                    << seed << ","
                    << mapAvg << ","
                    << median(mapTimes) << ","
                    << hashAvg << ","
                    << median(hashTimes) << ","
                    << improvement << ","
                    << (correct ? "PASS" : "FAIL")
                    << "\n";

                csv.flush();
            }
        }
    }

    csv.close();

    std::cout << "\nCorrectness: "
              << passed << "/27 passed, "
              << failed << " failed\n";

    std::cout << "Saved: results/estimator_comparison.csv\n";

    return failed == 0 ? 0 : 1;
}
