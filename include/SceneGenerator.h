
#ifndef SCENE_GENERATOR_H
#define SCENE_GENERATOR_H

#include <vector>
#include <random>

#include "Sphere.h"

// Different spatial distributions for scene generation.
enum class SceneType
{
    UNIFORM,
    CLUSTERED,
    SPARSE
};

// Existing function - maintained for compatibility.
std::vector<Sphere> generateRandomScene(
    int numberOfSpheres,
    float spaceSize,
    unsigned int seed
);

// New function - supports multiple scene distributions.
std::vector<Sphere> generateScene(
    int numberOfSpheres,
    float spaceSize,
    unsigned int seed,
    SceneType sceneType
);

#endif
