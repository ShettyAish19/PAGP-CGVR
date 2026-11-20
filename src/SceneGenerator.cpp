
#include "SceneGenerator.h"

#include <array>
#include <algorithm>

// Existing uniform scene generator.
// Kept unchanged to preserve the original benchmark behaviour.
std::vector<Sphere> generateRandomScene(
    int numberOfSpheres,
    float spaceSize,
    unsigned int seed)
{
    std::vector<Sphere> spheres;

    std::mt19937 generator(seed);

    std::uniform_real_distribution<float> positionDistribution(
        -spaceSize / 2.0f,
        spaceSize / 2.0f
    );

    std::uniform_real_distribution<float> radiusDistribution(
        0.3f,
        1.0f
    );

    for (int i = 0; i < numberOfSpheres; i++)
    {
        Sphere sphere;

        sphere.id = i;

        sphere.x = positionDistribution(generator);
        sphere.y = positionDistribution(generator);
        sphere.z = positionDistribution(generator);

        sphere.radius = radiusDistribution(generator);

        spheres.push_back(sphere);
    }

    return spheres;
}


// New scene generator supporting multiple distributions.
std::vector<Sphere> generateScene(
    int numberOfSpheres,
    float spaceSize,
    unsigned int seed,
    SceneType sceneType)
{
    // Preserve the original uniform implementation exactly.
    if (sceneType == SceneType::UNIFORM)
    {
        return generateRandomScene(
            numberOfSpheres,
            spaceSize,
            seed
        );
    }

    std::vector<Sphere> spheres;

    if (numberOfSpheres <= 0 || spaceSize <= 0.0f)
    {
        return spheres;
    }

    std::mt19937 generator(seed);

    std::uniform_real_distribution<float> radiusDistribution(
        0.3f,
        1.0f
    );

    // ------------------------------------------------
    // 1. CLUSTERED DISTRIBUTION
    // ------------------------------------------------
    if (sceneType == SceneType::CLUSTERED)
    {
        const int numberOfClusters = 5;

        std::vector<std::array<float, 3>> clusterCenters;

        // Generate cluster centers within the simulation space.
        std::uniform_real_distribution<float> centerDistribution(
            -0.4f * spaceSize,
             0.4f * spaceSize
        );

        for (int i = 0; i < numberOfClusters; i++)
        {
            clusterCenters.push_back({
                centerDistribution(generator),
                centerDistribution(generator),
                centerDistribution(generator)
            });
        }

        // Objects are concentrated around their cluster centers.
        float standardDeviation = 0.05f * spaceSize;

        std::normal_distribution<float> offsetDistribution(
            0.0f,
            standardDeviation
        );

        std::uniform_int_distribution<int> clusterDistribution(
            0,
            numberOfClusters - 1
        );

        float halfSpace = spaceSize / 2.0f;

        for (int i = 0; i < numberOfSpheres; i++)
        {
            Sphere sphere;

            sphere.id = i;

            int clusterIndex = clusterDistribution(generator);

            const auto& center = clusterCenters[clusterIndex];

            sphere.x = std::clamp(
                center[0] + offsetDistribution(generator),
                -halfSpace,
                halfSpace
            );

            sphere.y = std::clamp(
                center[1] + offsetDistribution(generator),
                -halfSpace,
                halfSpace
            );

            sphere.z = std::clamp(
                center[2] + offsetDistribution(generator),
                -halfSpace,
                halfSpace
            );

            sphere.radius = radiusDistribution(generator);

            spheres.push_back(sphere);
        }
    }

    // ------------------------------------------------
    // 2. SPARSE DISTRIBUTION
    // ------------------------------------------------
    else if (sceneType == SceneType::SPARSE)
    {
        // Increase the simulation space to reduce density.
        float sparseSpaceSize = spaceSize * 3.0f;

        std::uniform_real_distribution<float> positionDistribution(
            -sparseSpaceSize / 2.0f,
             sparseSpaceSize / 2.0f
        );

        for (int i = 0; i < numberOfSpheres; i++)
        {
            Sphere sphere;

            sphere.id = i;

            sphere.x = positionDistribution(generator);
            sphere.y = positionDistribution(generator);
            sphere.z = positionDistribution(generator);

            sphere.radius = radiusDistribution(generator);

            spheres.push_back(sphere);
        }
    }

    return spheres;
}
