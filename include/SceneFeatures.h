
#ifndef SCENE_FEATURES_H
#define SCENE_FEATURES_H

#include <vector>
#include "Sphere.h"

struct SceneFeatures {

    int objectCount;

    float boundingBoxVolume;
    float spatialDensity;

    float averageCellOccupancy;
    int maximumCellOccupancy;
    float occupancyVariance;
    float occupancyCoefficientOfVariation;
};

SceneFeatures calculateSceneFeatures(
    const std::vector<Sphere>& spheres,
    float cellSize
);

#endif
