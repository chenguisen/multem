cmake_minimum_required(VERSION 3.21)
project(multem_cli LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Prefer a sensible default; override with -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW REQUIRED IMPORTED_TARGET fftw3f)
find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(multem_cli
  cli/main.cu
)

target_include_directories(multem_cli PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(multem_cli PRIVATE
  PkgConfig::FFTW
  OpenMP::OpenMP_CXX
  CUDA::cudart
  CUDA::cufft
  CUDA::cublas
)

# BLAS/LAPACK are usually provided by system libblas/liblapack on Ubuntu.
target_link_libraries(multem_cli PRIVATE blas lapack)

