#include "lab4/gpu.hpp"

#include <limits>
#include <stdexcept>

namespace lab4 {
namespace {

__global__ void direct_conv_kernel(const float* input, const float* filters, float* output,
                                   int n, int c, int h, int w, int k, int r, int s,
                                   int p, int q) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<std::size_t>(n) * k * p * q) return;

    // NKPQ хранится непрерывно, быстрее всего меняется координата Q.
    const int x = index % q;
    const int y = (index / q) % p;
    const std::size_t plane = index / q / p;
    const int out_channel = plane % k;
    const int batch = plane / k;

    float sum = 0.0f;
    for (int channel = 0; channel < c; ++channel) {
        const std::size_t input_plane = static_cast<std::size_t>(batch) * c + channel;
        const std::size_t filter_plane = static_cast<std::size_t>(out_channel) * c + channel;
        for (int row = 0; row < r; ++row) {
            const std::size_t input_row = (input_plane * h + y + row) * w + x;
            const std::size_t filter_row = (filter_plane * r + row) * s;
            for (int col = 0; col < s; ++col) {
                sum += input[input_row + col] * filters[filter_row + col];
            }
        }
    }
    output[index] = sum;
}

} // namespace

void launch_direct(const float* input, const float* filters, float* output,
                   const ConvShape& shape, int threads, cudaStream_t stream) {
    if (threads <= 0) throw std::invalid_argument("threads must be positive");
    const auto blocks = (shape.output_size() + threads - 1) / threads;
    if (blocks > std::numeric_limits<int>::max()) {
        throw std::overflow_error("Direct Convolution grid is too large");
    }
    direct_conv_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        input, filters, output, shape.n, shape.c, shape.h, shape.w, shape.k,
        shape.r, shape.s, shape.out_h(), shape.out_w());
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("direct_conv_kernel: ") + cudaGetErrorString(status));
    }
}

} // namespace lab4
