#ifndef MATADD_H
#define MATADD_H


// #include<cuda_runtime.h>
// #include <omp.h>
#include <chrono>
#include <cstdio>



extern void matadd_2dmatrix_cpu(float *a, float *b, float *c, int rows, int cols);
extern void matadd_2dmatrix_multithreaded_cpu(float *a, float *b, float *c, int rows, int cols);

extern void metadd_2dmatrix_gpu(float *a, float *b, float *c, int rows, int cols);



#endif // MATADD_H