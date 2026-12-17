cmake_minimum_required(VERSION 3.24)
project(lab4 LANGUAGES CXX)

option(LAB4_CPU_ONLY "Build only the host checks without CUDA, cuDNN or GoogleTest" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Keep executable paths identical for single and multiple configuration generators.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}>")
include(CTest)

add_library(lab4_common STATIC src/conv.cpp)
target_include_directories(lab4_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(lab4_common PUBLIC cxx_std_17)

add_executable(host_selfcheck tools/host_selfcheck.cpp)
target_link_libraries(host_selfcheck PRIVATE lab4_common)
if(BUILD_TESTING)
    add_test(NAME host_selfcheck COMMAND host_selfcheck)
endif()

if(LAB4_CPU_ONLY)
    if(BUILD_TESTING)
        add_custom_target(check
            COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure --build-config $<CONFIG>
            WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
            DEPENDS host_selfcheck
            USES_TERMINAL
        )
    endif()
    message(STATUS "CPU-only build: CUDA convolution and GPU benchmarks are not compiled")
    return()
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING
        "CUDA architectures, for example native or an explicit architecture number")
elseif("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    message(FATAL_ERROR
        "CMAKE_CUDA_ARCHITECTURES must not be empty. Use native on the target GPU, "
        "or supply its architecture number with -DCMAKE_CUDA_ARCHITECTURES=... .")
endif()

include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR
        "The CUDA compiler was not found. Install the NVIDIA CUDA Toolkit and make nvcc "
        "available, or pass -DCMAKE_CUDA_COMPILER=/path/to/nvcc. "
        "For host-only verification, configure a separate build with -DLAB4_CPU_ONLY=ON.")
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
find_package(CUDAToolkit REQUIRED)
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "The native architecture requires a visible GPU. For another machine, specify its architecture number.")

set(CUDNN_ROOT "" CACHE PATH "cuDNN installation prefix containing include and library directories")
find_path(CUDNN_INCLUDE_DIR cudnn.h
    HINTS "${CUDNN_ROOT}" ENV CUDNN_ROOT
          ${CUDAToolkit_INCLUDE_DIRS} "${CUDAToolkit_LIBRARY_ROOT}" "${CUDAToolkit_ROOT}"
    PATH_SUFFIXES include include/x86_64-linux-gnu include/aarch64-linux-gnu
                  targets/x86_64-linux/include targets/aarch64-linux/include
)
find_library(CUDNN_LIBRARY NAMES cudnn
    HINTS "${CUDNN_ROOT}" ENV CUDNN_ROOT
          "${CUDAToolkit_LIBRARY_DIR}" "${CUDAToolkit_LIBRARY_ROOT}" "${CUDAToolkit_ROOT}"
    PATH_SUFFIXES lib lib64 lib/x64 lib/x86_64-linux-gnu lib/aarch64-linux-gnu
                  targets/x86_64-linux/lib targets/aarch64-linux/lib
)
if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
    message(FATAL_ERROR
        "cuDNN headers or its library were not found. Install the cuDNN development package "
        "compatible with your CUDA Toolkit. Set -DCUDNN_ROOT=/path/to/cudnn if needed. "
        "Separate locations can be supplied as -DCUDNN_INCLUDE_DIR=/path/to/include "
        "and -DCUDNN_LIBRARY=/path/to/libcudnn.so (or the platform's library file).")
endif()
mark_as_advanced(CUDNN_INCLUDE_DIR CUDNN_LIBRARY)
add_library(cudnn::cudnn UNKNOWN IMPORTED)
set_target_properties(cudnn::cudnn PROPERTIES
    IMPORTED_LOCATION "${CUDNN_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${CUDNN_INCLUDE_DIR}"
)

message(STATUS "GoogleTest must be installed locally. No dependencies are downloaded by this project.")
find_package(GTest REQUIRED)

add_library(lab4_gpu STATIC src/gpu.cu student/direct_conv.cu)
target_include_directories(lab4_gpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(lab4_gpu PUBLIC lab4_common CUDA::cudart cudnn::cudnn)
set_target_properties(lab4_gpu PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(test_conv tests/test_conv.cpp)
target_link_libraries(test_conv PRIVATE lab4_gpu GTest::gtest_main)
if(BUILD_TESTING)
    include(GoogleTest)
    gtest_discover_tests(test_conv DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 30)
endif()

add_executable(bench_conv bench/bench_conv.cpp)
target_link_libraries(bench_conv PRIVATE lab4_gpu)

add_executable(device_info tools/device_info.cu)
target_link_libraries(device_info PRIVATE lab4_gpu)

if(BUILD_TESTING)
    add_custom_target(check
        COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure --build-config $<CONFIG>
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
        DEPENDS host_selfcheck test_conv
        USES_TERMINAL
    )
endif()
