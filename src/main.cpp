#include<iostream>


#include "timer.h"
#include "matmul.h"
#include "matadd.h"
#include "utils.h"



int main()
{
    const int N  = 4096;
    float *a = get_random_2dmatrix(N,N);
    float *b = get_random_2dmatrix(N,N);
    float *c = get_random_2dmatrix(N,N);
    
    {
        Timer t("matadd_2dmatrix_cpu");
        matadd_2dmatrix_cpu(a,b,c,N,N);
    }

    {
        Timer t("matadd_2dmatrix_multithreaded_cpu");
        matadd_2dmatrix_multithreaded_cpu(a,b,c,N,N);
    }

    {
        Timer t("matadd_2dmatrix_openmp_cpu");
        matadd_2dmatrix_openmp_cpu(a,b,c,N,N);
    }

    return 0;
}