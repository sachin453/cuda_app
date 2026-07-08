#include <cstdlib>

float* get_random_2dmatrix(int m, int n)
{
    float* matrix = new float[m * n];
    for (int i = 0; i < m * n; ++i) 
    {
        matrix[i] = static_cast<float>(rand()) / RAND_MAX;
    }
    return matrix;
}