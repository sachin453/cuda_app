cmake_minimum_required(VERSION 3.12) # Bumped slightly for better modern target support
project(cuda_app LANGUAGES CXX CUDA)
set(CMAKE_CUDA_ARCHITECTURES 86)


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(cuda_app 
    src/main.cpp
    src/matadd.cpp
    cu/matmul.cu
    cu/matadd.cu
)

target_include_directories(cuda_app PRIVATE inc/)


find_package(OpenMP REQUIRED)
target_link_libraries(cuda_app PRIVATE OpenMP::OpenMP_CXX)

# 3. Apply optimization flags cleanly to the target
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(cuda_app PRIVATE
        $<$<CONFIG:Release>:-O3;-march=native;-mtune=native;-ffast-math;-funroll-loops;-flto;-fopenmp>
    )
    target_link_options(cuda_app PRIVATE
        $<$<CONFIG:Release>:-flto>
    )
endif()