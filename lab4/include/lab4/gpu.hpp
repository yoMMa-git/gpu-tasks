#pragma once

#include "lab4/conv.hpp"
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <vector>

namespace lab4 {

// Device pointers. X is NCHW, filters are KCRS, Y is NKPQ.
void launch_direct(const float* input, const float* filters, float* output,
                   const ConvShape& shape, int threads, cudaStream_t stream);

class GpuCase {
public:
    GpuCase(const ConvShape& shape, const Inputs& inputs);
    ~GpuCase();
    GpuCase(const GpuCase&) = delete;
    GpuCase& operator=(const GpuCase&) = delete;

    void reference();
    void student(int threads = 256);
    void synchronize() const;
    std::vector<float> reference_result() const;
    std::vector<float> student_result() const;
    std::vector<float> measure_reference(int warmups = 3, int repeats = 10);
    std::vector<float> measure_student(int threads = 256,
                                     int warmups = 3, int repeats = 10);
    std::string reference_algorithm() const;
    static std::string device_info();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lab4
