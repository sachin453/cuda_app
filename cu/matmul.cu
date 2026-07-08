#include <stdio.h>
#include <chrono>
#include <thread>
#include <vector>

void cpu_kernel(int t, float *a, float *b, float *c, int N)
{
    int sr = t * 64;
    for (int sc = 0; sc < N; sc += 64)
    {
        for (int sk = 0; sk < N; sk += 64)
        {
            for (int row = sr; row < sr + 64; row++)
            {
                for (int k = 0; k < 64; k++)
                {
                    float a_val = a[row * N + sk + k];
                    int shared_k = (sk + k) * N;
                    float *c_row = &c[row * N];
                    float *b_row = &b[shared_k];
                    for (int col = sc; col < sc + 64; col++)
                    {
                        c_row[col] += a_val * b_row[col];
                    }
                }
            }
        }
    }
}

void matmul_cpu(float *a, float *b, float *c, int n)
{
    int num_of_threads = 16*4;
    std::vector<std::thread> threads;
    threads.reserve(num_of_threads);

    for (int t = 0; t < num_of_threads; t++)
    {
        threads.emplace_back(cpu_kernel, t, std::ref(a), std::ref(b), std::ref(c), n);
    }

    for (auto &th : threads)
    {
        if (th.joinable())
            th.join();
    }
}

// GPU kernel for matrix multiplication

__global__ void gpu_kernel_v1(float *a, float *b, float *c, const int n)
{
    int global_thread_id = blockIdx.x * blockDim.x + threadIdx.x; // 0 --> (n^3)-1
    // int i = global_thread_id / (n*n);
    // int j = global_thread_id % (n*n);
    // int x = j / n;
    // int y = j % n;
    // c[x*n + y] += a[x*n + i] + b[i*n + y]; // causes race condition

    int c_i = global_thread_id / n;
    int c_j = global_thread_id % n;

    for (int i = 0; i < n; i++)
    {
        c[c_i * n + c_j] += a[c_i * n + i] * b[i * n + c_j];
    }
}

void matmul_gpu_v1(float *a, float *b, float *c, const int n)
{
    // lets do every single c[i] = a[i] * b[i] on separate GPU thread ==> n^3 total threads

    int size = n * n * sizeof(float);
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);

    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, c, size, cudaMemcpyHostToDevice);

    const int total_threads = n * n;
    const int threads_per_block = 256;
    const int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;

    dim3 blockspergrid(blocks_per_grid, 1, 1);
    dim3 threadsperblock(threads_per_block, 1, 1);

    {
        auto start = std::chrono::high_resolution_clock::now();
        gpu_kernel_v1<<<blockspergrid, threadsperblock>>>(d_a, d_b, d_c, n);
        cudaDeviceSynchronize();
        auto end = std::chrono::high_resolution_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        printf("gpu_kernel_v1 takes: %ld ms\n", ms);
    }

    // copy output matrix back to host
    cudaFree(d_a);
    cudaFree(d_b);
    cudaMemcpy(c, d_c, size, cudaMemcpyDeviceToHost);
    cudaFree(d_c);
}

__global__ void gpu_kernel_v2(float *a, float *b, float *c, const int n,  const int tile_size)
{
    int global_thread_id = blockIdx.x * blockDim.x + threadIdx.x; // 0 --> tiles_in_row ^ 3 - 1
    const int sections_per_row_col = n/tile_size;
    // global_thread_id = i*sections_per_row_col*sections_per_row_col + j*sections_per_row_col + k
    int i = global_thread_id / (sections_per_row_col);
    int j = global_thread_id % (sections_per_row_col);

    // int c_r_start = i*tile_size , c_r_end = (i+1)*tile_size , c_c_start = j*tile_size , c_c_end = (j+1)*tile_size; //c
    int b_c_start = j*tile_size , b_c_end = (j+1)*tile_size; // b
    int a_r_start = i*tile_size , a_r_end = (i+1)*tile_size; // a

    for(int k = 0 ; k < sections_per_row_col ; k++)
    {
        int a_c_start = k*tile_size; //a
        int b_r_start = k*tile_size; //b

        for(int row = a_r_start ; row < a_r_end ; row++)
        {
            for(int col = b_c_start ; col < b_c_end ; col++)
            {
                for(int ii = 0 ; ii < tile_size ; ii++)
                {
                    // c[r][c] = a[r][a_c_start + ii] * b[b_r_start + ii][c];
                    c[row*n + col] += a[row*n + (a_c_start + ii)] * b[(b_r_start + ii)*n + col];
                }
            }
        }
    }
}

void matmul_gpu_v2(float *a, float *b, float *c, const int n)
{
    // Lets do tiling

    int size = n * n * sizeof(float);
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);

    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, c, size, cudaMemcpyHostToDevice);

    // Launch Kernel

    const int tile_size = 16;
    const int number_of_tile_rows = n / tile_size;
    const int number_of_tile_columns = n / tile_size;
    const int number_of_threads = number_of_tile_rows * number_of_tile_columns;
    const int threads_per_block = 256;
    const int blocks_per_grid = (number_of_threads + threads_per_block - 1) / threads_per_block;

    dim3 blockspergrid(blocks_per_grid, 1, 1);
    dim3 threadsperblock(threads_per_block, 1, 1);

    {
        auto start = std::chrono::high_resolution_clock::now();
        gpu_kernel_v2<<<blockspergrid, threadsperblock>>>(d_a, d_b, d_c, n,  tile_size);
        cudaDeviceSynchronize();
        auto end = std::chrono::high_resolution_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        printf("gpu_kernel_v2 takes: %ld ms\n", ms);
    }

    // copy output matrix back to host
    cudaFree(d_a);
    cudaFree(d_b);
    cudaMemcpy(c, d_c, size, cudaMemcpyDeviceToHost);
    cudaFree(d_c);
}


void memset_arr(float *arr, float val, int n)
{
    for (int i = 0; i < n; i++)
        arr[i] = val;
}

bool check_result(float *arr, float val, int n)
{
    for (int i = 0; i < n; i++)
        if (arr[i] != val)
        {
            printf("arr[%d] = %f , expected %f\n", i, arr[i], val);
            return false;
        }
    return true;
}

void print_arr_header(float *arr, int n)
{
    for (int i = 0; i < 10; i++)
        printf("%f ", arr[i]);
    printf("\n");
}

// int main()
// {

//     float *h_a, *h_b, *h_c;
//     const int N = 1024*4;
//     const int size = N * N * sizeof(float);

//     h_a = (float *)malloc(size);
//     h_b = (float *)malloc(size);
//     h_c = (float *)malloc(size);

//     memset_arr(h_a, 1.0f, N * N);
//     memset_arr(h_b, 2.0f, N * N);
//     memset_arr(h_c, 0.0f, N * N);

//     {
//         auto start = std::chrono::high_resolution_clock::now();
//         matmul_cpu(h_a, h_b, h_c, N);
//         auto end = std::chrono::high_resolution_clock::now();
//         auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
//         printf("matmul_cpu takes: %ld ms\n", ms);
//     }
//     if(!check_result(h_c, 2.0f*N, N*N))printf("matmul_cpu result is wrong\n");
//     print_arr_header(h_c, N*N);

//     memset_arr(h_a, 1.0f, N * N);
//     memset_arr(h_b, 2.0f, N * N);
//     memset_arr(h_c, 0.0f, N * N);

//     {
//         auto start = std::chrono::high_resolution_clock::now();
//         matmul_gpu_v1(h_a, h_b, h_c, N);
//         auto end = std::chrono::high_resolution_clock::now();
//         auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
//         printf("matmul_gpu_v1 takes: %ld ms\n", ms);
//     }
//     if(!check_result(h_c, 2.0f*N, N*N))printf("matmul_gpu_v1 result is wrong\n");
//     print_arr_header(h_c, N*N);

//     memset_arr(h_a, 1.0f, N * N);
//     memset_arr(h_b, 2.0f, N * N);
//     memset_arr(h_c, 0.0f, N * N);

//     {
//         auto start = std::chrono::high_resolution_clock::now();
//         matmul_gpu_v2(h_a, h_b, h_c, N);
//         auto end = std::chrono::high_resolution_clock::now();
//         auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
//         printf("matmul_gpu_v2 takes: %ld ms\n", ms);
//     }
//     if(!check_result(h_c, 2.0f*N, N*N))printf("matmul_gpu_v2 result is wrong\n");
//     print_arr_header(h_c, N*N);

//     memset_arr(h_a, 1.0f, N * N);
//     memset_arr(h_b, 2.0f, N * N);
//     memset_arr(h_c, 0.0f, N * N);

//     {
//         auto start = std::chrono::high_resolution_clock::now();
//         matmul_gpu_v3(h_a, h_b, h_c, N);
//         auto end = std::chrono::high_resolution_clock::now();
//         auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
//         printf("matmul_gpu_v3 takes: %ld ms\n", ms);
//     }
//     if(!check_result(h_c, 2.0f*N, N*N))printf("matmul_gpu_v3 result is wrong\n");
//     print_arr_header(h_c, N*N);

//     // free
//     free(h_a);
//     free(h_b);
//     free(h_c);
// }