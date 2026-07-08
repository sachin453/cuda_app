#include<vector>
#include<thread>
#include <omp.h>

#define MAX_CPU_THREADS 8


void matadd_2dmatrix_cpu(float *a, float *b, float *c, int rows, int cols)
{
    int total_elements = rows*cols;
    for(int i = 0 ; i < total_elements ; i++)
    {
        c[i] = a[i] + b[i];
    }
}

void matadd_2dmatrix_multithreaded_cpu_internal(float *a, float *b, float *c, int start_idx, int end_idx)
{
    for(int i = start_idx ; i < end_idx ; i++)
    {
        c[i] = a[i] + b[i];
    }
}

void matadd_2dmatrix_multithreaded_cpu(float *a, float *b, float *c, int rows, int cols)
{
    int total_elements = rows*cols;
    if (total_elements <= 10000)
    {
        // Do in single thread
        for(int i = 0 ; i < total_elements ; i++)
        {
            c[i] = a[i] + b[i];
        }
        return;
    }

    int each_thread_elements = total_elements / MAX_CPU_THREADS;

    std::vector<std::thread> threads;
    threads.reserve(MAX_CPU_THREADS);

    for(int i = 0 ; i < MAX_CPU_THREADS-1 ; i++)
    {
        int start_idx = i*each_thread_elements;
        int end_idx = (i+1)*each_thread_elements;
        threads.emplace_back(matadd_2dmatrix_multithreaded_cpu_internal,a,b,c,start_idx,end_idx);
    }
    threads.emplace_back(matadd_2dmatrix_multithreaded_cpu_internal,a,b,c,(MAX_CPU_THREADS-1)*each_thread_elements,total_elements);

    for(auto &t:threads)
    {
        if (t.joinable())
        {
            t.join();
        }
    }
}

void matadd_2dmatrix_openmp_cpu(float *a, float *b, float *c, int rows, int cols)
{
    int total_elements = rows*cols;

    #pragma omp parallel for simd
    for(int i = 0 ; i < total_elements ; i++)
    {
        c[i] = a[i] + b[i];
    }
}
