
#ifndef CUDA_SPHERE_H
#define CUDA_SPHERE_H

struct SphereGPU
{
    int id;
    float x;
    float y;
    float z;
    float radius;
};

struct CellEntry
{
    int x;
    int y;
    int z;
    int sphereIndex;
};

struct CellRange
{
    int start;
    int count;
    unsigned long long estimatedWork;
};

struct CollisionPair
{
    int first;
    int second;
};

#endif
