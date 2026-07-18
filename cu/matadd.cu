#include "matadd.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>

__global__ void metadd_2dmatrix_gpu_internal(float *a, float *b, float *c, int total_elements)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elements)
        c[i] = a[i] + b[i];
}

void metadd_2dmatrix_gpu(float *a, float *b, float *c, int rows, int cols)
{
    int total_elements = rows * cols;
    size_t size = total_elements * sizeof(float);

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);

    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);

    const int threads_per_block = 256;
    const int blocks_per_grid = (total_elements + threads_per_block - 1) / threads_per_block;

    dim3 blockspergrid(blocks_per_grid, 1, 1);
    dim3 threadsperblock(threads_per_block, 1, 1);

    auto start = std::chrono::high_resolution_clock::now();
    metadd_2dmatrix_gpu_internal<<<blockspergrid, threadsperblock>>>(d_a, d_b, d_c, total_elements);
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    printf("gpu_kernel_v1 takes: %ld ms\n", ms);

    cudaMemcpy(c, d_c, size, cudaMemcpyDeviceToHost);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
}
