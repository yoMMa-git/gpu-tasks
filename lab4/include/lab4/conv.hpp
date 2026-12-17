#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lab4 {

constexpr float kAtol = 1.0e-4f;
constexpr float kRtol = 1.0e-3f;
constexpr std::uint32_t kSeed = 2026;

struct ConvShape {
    int n, c, h, w, k, r, s;
    void validate() const;
    int out_h() const;
    int out_w() const;
    std::size_t input_size() const;
    std::size_t filter_size() const;
    std::size_t output_size() const;
};

struct ConvCase {
    std::string name;
    ConvShape shape;
};

struct Inputs {
    std::vector<float> input;
    std::vector<float> filters;
};

struct Comparison {
    bool ok = false;
    std::size_t mismatch_count = 0;
    std::size_t first_mismatch = 0;
    float max_abs_error = 0.0f;
    std::string message;
};

const std::vector<ConvCase>& correctness_cases();
const std::vector<ConvCase>& benchmark_cases();
Inputs make_inputs(const ConvShape& shape, std::uint32_t seed = kSeed);
std::vector<float> cpu_reference(const ConvShape& shape, const Inputs& inputs);
Comparison compare(const std::vector<float>& actual,
                   const std::vector<float>& expected,
                   float atol = kAtol, float rtol = kRtol);
float median(std::vector<float> values);

} // namespace lab4
