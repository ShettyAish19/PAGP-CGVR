
#include <iostream>
#include <vector>
#include <utility>
#include <map>
#include <tuple>
#include <set>
#include <algorithm>
#include <cmath>
#include <random>

#include "../include/SphereGPU.cuh"

// Implemented in UniformGridCUDA.cu
std::vector<std::pair<int,int>> uniformGridCollisionDetectionCUDA(
    const std::vector<SphereGPU>& spheres,
    float cellSize
);

// CPU reference: follows the original UniformGrid.cpp logic.
bool cpuCheckCollision(const SphereGPU& a, const SphereGPU& b)
{
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;
    float sum = a.radius + b.radius;

    return dx*dx + dy*dy + dz*dz <= sum*sum;
}

std::vector<std::pair<int,int>> uniformGridCPU(
    const std::vector<SphereGPU>& spheres,
    float cellSize)
{
    std::vector<std::pair<int,int>> result;

    if (cellSize <= 0.0f)
        return result;

    std::map<std::tuple<int,int,int>, std::vector<int>> grid;

    for (int i = 0; i < (int)spheres.size(); ++i)
    {
        const auto& s = spheres[i];

        int minX = (int)std::floor((s.x - s.radius) / cellSize);
        int maxX = (int)std::floor((s.x + s.radius) / cellSize);
        int minY = (int)std::floor((s.y - s.radius) / cellSize);
        int maxY = (int)std::floor((s.y + s.radius) / cellSize);
        int minZ = (int)std::floor((s.z - s.radius) / cellSize);
        int maxZ = (int)std::floor((s.z + s.radius) / cellSize);

        for (int x = minX; x <= maxX; ++x)
            for (int y = minY; y <= maxY; ++y)
                for (int z = minZ; z <= maxZ; ++z)
                    grid[{x,y,z}].push_back(i);
    }

    std::set<std::pair<int,int>> uniquePairs;

    for (const auto& cell : grid)
    {
        const auto& objects = cell.second;

        for (int i = 0; i < (int)objects.size(); ++i)
            for (int j = i + 1; j < (int)objects.size(); ++j)
            {
                const auto& a = spheres[objects[i]];
                const auto& b = spheres[objects[j]];

                if (cpuCheckCollision(a,b))
                    uniquePairs.insert({
                        std::min(a.id,b.id),
                        std::max(a.id,b.id)
                    });
            }
    }

    result.assign(uniquePairs.begin(), uniquePairs.end());
    return result;
}

std::vector<SphereGPU> generateTestScene(int n, unsigned int seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> pos(-50.0f, 50.0f);
    std::uniform_real_distribution<float> radius(0.3f, 1.0f);

    std::vector<SphereGPU> spheres;
    spheres.reserve(n);

    for (int i = 0; i < n; ++i)
    {
        SphereGPU s;
        s.id = i;
        s.x = pos(gen);
        s.y = pos(gen);
        s.z = pos(gen);
        s.radius = radius(gen);
        spheres.push_back(s);
    }

    return spheres;
}

int main()
{
    const float cellSize = 16.0f;
    const int testSizes[] = {100, 1000, 2000, 5000};

    try
    {
        for (int n : testSizes)
        {
            auto spheres = generateTestScene(n, 42);

            auto cpu = uniformGridCPU(spheres, cellSize);
            auto gpu = uniformGridCollisionDetectionCUDA(spheres, cellSize);

            std::sort(cpu.begin(), cpu.end());
            std::sort(gpu.begin(), gpu.end());

            bool match = (cpu == gpu);

            std::cout << "\nSpheres: " << n << "\n";
            std::cout << "CPU collision pairs: " << cpu.size() << "\n";
            std::cout << "GPU collision pairs: " << gpu.size() << "\n";
            std::cout << "Result: " << (match ? "PASS" : "FAIL") << "\n";

            if (!match)
            {
                std::vector<std::pair<int,int>> missing, extra;

                std::set_difference(
                    cpu.begin(), cpu.end(),
                    gpu.begin(), gpu.end(),
                    std::back_inserter(missing));

                std::set_difference(
                    gpu.begin(), gpu.end(),
                    cpu.begin(), cpu.end(),
                    std::back_inserter(extra));

                std::cout << "Missing GPU pairs: " << missing.size() << "\n";
                std::cout << "Extra GPU pairs: " << extra.size() << "\n";

                for (int i = 0; i < std::min(5, (int)missing.size()); ++i)
                    std::cout << "Missing: "
                              << missing[i].first << ","
                              << missing[i].second << "\n";

                for (int i = 0; i < std::min(5, (int)extra.size()); ++i)
                    std::cout << "Extra: "
                              << extra[i].first << ","
                              << extra[i].second << "\n";
            }
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
