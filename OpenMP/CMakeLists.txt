
cmake_minimum_required(VERSION 3.16)

project(CollisionDetectionOpenMP LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenMP.
find_package(OpenMP REQUIRED)

# Build the OpenMP benchmark executable.
add_executable(CollisionBenchmarkOMP

    src/main.cpp

    src/AdaptiveSelector.cpp
    src/Collision.cpp
    src/SceneFeatures.cpp
    src/SceneGenerator.cpp
    src/SpatialHash.cpp
    src/SweepAndPrune.cpp
    src/SweepAndPrune_OMP.cpp
    src/UniformGrid.cpp
    src/BruteForce_OMP.cpp
    src/UniformGrid_OMP.cpp
    src/SpatialHash_OMP.cpp
)

# Locate headers.
target_include_directories(CollisionBenchmarkOMP PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Link OpenMP.
target_link_libraries(CollisionBenchmarkOMP PRIVATE
    OpenMP::OpenMP_CXX
)

# Visualization runner: reuses CPU, OpenMP, and adaptive selection.
add_executable(VisualizationRunner
    src/visualization_runner.cpp
    src/AdaptiveSelector.cpp
    src/SceneFeatures.cpp
    src/Collision.cpp
    src/UniformGrid.cpp
    src/SpatialHash.cpp
    src/SweepAndPrune.cpp
    src/BruteForce_OMP.cpp
    src/UniformGrid_OMP.cpp
    src/SpatialHash_OMP.cpp
    src/SweepAndPrune_OMP.cpp
)

target_include_directories(VisualizationRunner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(VisualizationRunner PRIVATE
    OpenMP::OpenMP_CXX
)


add_executable(UnseenSelectorEval
    src/unseen_selector_eval.cpp
    src/AdaptiveSelector.cpp
    src/Collision.cpp
    src/SceneFeatures.cpp
    src/SceneGenerator.cpp
    src/SpatialHash.cpp
    src/SweepAndPrune.cpp
    src/SweepAndPrune_OMP.cpp
    src/UniformGrid.cpp
    src/BruteForce_OMP.cpp
    src/UniformGrid_OMP.cpp
    src/SpatialHash_OMP.cpp
)

target_include_directories(UnseenSelectorEval PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(UnseenSelectorEval PRIVATE OpenMP::OpenMP_CXX)


# One-run threshold calibration experiment (adds no changes to existing targets).
add_executable(ThresholdCalibration
    src/threshold_calibration.cpp
    src/SceneFeatures.cpp
    src/SceneGenerator.cpp
    src/Collision.cpp
    src/BruteForce_OMP.cpp
    src/UniformGrid_OMP.cpp
    src/SpatialHash_OMP.cpp
    src/SweepAndPrune_OMP.cpp
)
target_include_directories(ThresholdCalibration PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(ThresholdCalibration PRIVATE OpenMP::OpenMP_CXX)
