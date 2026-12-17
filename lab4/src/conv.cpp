#include "lab4/conv.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

namespace lab4 {
namespace {

std::size_t checked_elements(std::initializer_list<int> dimensions)
{
    // Reserve enough addressable bytes for the resulting float tensor.
    constexpr std::size_t limit =
        std::numeric_limits<std::size_t>::max() / sizeof(float);
    std::size_t result = 1;
    for (const int dimension : dimensions) {
        if (dimension <= 0) {
            throw std::invalid_argument("Tensor dimensions must be positive");
        }
        const auto value = static_cast<std::size_t>(dimension);
        if (result > limit / value) {
            throw std::overflow_error("Tensor size exceeds the addressable float storage");
        }
        result *= value;
    }
    return result;
}

} // namespace

void ConvShape::validate() const
{
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0 ||
        k <= 0 || r <= 0 || s <= 0) {
        throw std::invalid_argument("N, C, H, W, K, R and S must all be positive");
    }
    if (r > h || s > w) {
        throw std::invalid_argument("The filter must fit the input when padding is zero");
    }
    checked_elements({n, c, h, w});
    checked_elements({k, c, r, s});
    checked_elements({n, k, h - r + 1, w - s + 1});
}

int ConvShape::out_h() const
{
    validate();
    return h - r + 1;
}

int ConvShape::out_w() const
{
    validate();
    return w - s + 1;
}

std::size_t ConvShape::input_size() const
{
    validate();
    return checked_elements({n, c, h, w});
}

std::size_t ConvShape::filter_size() const
{
    validate();
    return checked_elements({k, c, r, s});
}

std::size_t ConvShape::output_size() const
{
    validate();
    return checked_elements({n, k, h - r + 1, w - s + 1});
}

const std::vector<ConvCase>& correctness_cases()
{
    static const std::vector<ConvCase> cases{
        {"tiny", {1, 1, 3, 4, 1, 2, 2}},
        {"pointwise", {1, 2, 3, 5, 3, 1, 1}},
        {"rectangular", {2, 3, 7, 11, 4, 3, 2}},
        {"whole_input", {2, 2, 3, 5, 3, 3, 5}},
    };
    return cases;
}

const std::vector<ConvCase>& benchmark_cases()
{
    static const std::vector<ConvCase> cases{
        {"config1", {4, 16, 32, 32, 32, 3, 3}},
        {"config2", {4, 16, 64, 64, 32, 3, 3}},
        {"config3", {4, 32, 64, 64, 32, 3, 3}},
        {"config4", {4, 32, 64, 64, 32, 5, 5}},
    };
    return cases;
}

Inputs make_inputs(const ConvShape& shape, std::uint32_t seed)
{
    shape.validate();
    Inputs result{std::vector<float>(shape.input_size()),
                  std::vector<float>(shape.filter_size())};
    std::mt19937 generator(seed);
    const auto next_value = [&generator]() {
        // The integer mapping avoids library-specific real distributions.
        // These 24-bit values and the power-of-two scale are exact in FP32.
        const auto bits = static_cast<std::int32_t>(generator() >> 8);
        return static_cast<float>(bits - 8388608) / 8388608.0f;
    };
    std::generate(result.input.begin(), result.input.end(), next_value);
    std::generate(result.filters.begin(), result.filters.end(), next_value);
    return result;
}

std::vector<float> cpu_reference(const ConvShape& shape, const Inputs& inputs)
{
    shape.validate();
    if (inputs.input.size() != shape.input_size() ||
        inputs.filters.size() != shape.filter_size()) {
        throw std::invalid_argument("Input or filter vector size does not match ConvShape");
    }
    const int p_count = shape.h - shape.r + 1;
    const int q_count = shape.w - shape.s + 1;
    std::vector<float> output(shape.output_size());

    // This small-case oracle uses double accumulation before rounding to FP32.
    for (int batch = 0; batch < shape.n; ++batch) {
        for (int channel_out = 0; channel_out < shape.k; ++channel_out) {
            for (int p = 0; p < p_count; ++p) {
                for (int q = 0; q < q_count; ++q) {
                    double sum = 0.0;
                    for (int channel_in = 0; channel_in < shape.c; ++channel_in) {
                        for (int row = 0; row < shape.r; ++row) {
                            for (int col = 0; col < shape.s; ++col) {
                                const std::size_t input_index =
                                    ((static_cast<std::size_t>(batch) * shape.c + channel_in) *
                                     shape.h + (p + row)) * shape.w + (q + col);
                                const std::size_t filter_index =
                                    ((static_cast<std::size_t>(channel_out) * shape.c + channel_in) *
                                     shape.r + row) * shape.s + col;
                                sum += static_cast<double>(inputs.input[input_index]) *
                                       static_cast<double>(inputs.filters[filter_index]);
                            }
                        }
                    }
                    const std::size_t output_index =
                        ((static_cast<std::size_t>(batch) * shape.k + channel_out) *
                         p_count + p) * q_count + q;
                    output[output_index] = static_cast<float>(sum);
                }
            }
        }
    }
    return output;
}

Comparison compare(const std::vector<float>& actual,
                   const std::vector<float>& expected,
                   float atol, float rtol)
{
    if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0.0f || rtol < 0.0f) {
        throw std::invalid_argument("Comparison tolerances must be finite and nonnegative");
    }

    Comparison result;
    const std::size_t common_size = std::min(actual.size(), expected.size());
    double max_abs_error = 0.0;
    const auto record_mismatch = [&result](std::size_t index) {
        if (result.mismatch_count == 0) {
            result.first_mismatch = index;
        }
        ++result.mismatch_count;
    };

    for (std::size_t index = 0; index < common_size; ++index) {
        if (!std::isfinite(actual[index]) || !std::isfinite(expected[index])) {
            max_abs_error = std::numeric_limits<double>::infinity();
            record_mismatch(index);
            continue;
        }
        const double error = std::fabs(static_cast<double>(actual[index]) - expected[index]);
        const double tolerance = static_cast<double>(atol) +
                                 static_cast<double>(rtol) * std::fabs(expected[index]);
        max_abs_error = std::max(max_abs_error, error);
        if (error > tolerance) {
            record_mismatch(index);
        }
    }

    if (actual.size() != expected.size()) {
        if (result.mismatch_count == 0) {
            result.first_mismatch = common_size;
        }
        result.mismatch_count += std::max(actual.size(), expected.size()) - common_size;
        max_abs_error = std::numeric_limits<double>::infinity();
    }

    result.ok = result.mismatch_count == 0;
    result.max_abs_error = max_abs_error > std::numeric_limits<float>::max()
                               ? std::numeric_limits<float>::infinity()
                               : static_cast<float>(max_abs_error);
    std::ostringstream message;
    if (result.ok) {
        message << "All " << actual.size() << " values match";
    } else {
        message << result.mismatch_count << " mismatches, first index " << result.first_mismatch;
        if (actual.size() != expected.size()) {
            message << ", size mismatch: actual=" << actual.size()
                    << ", expected=" << expected.size();
        }
    }
    message << ", max absolute error=" << result.max_abs_error
            << ", atol=" << atol << ", rtol=" << rtol;
    result.message = message.str();
    return result;
}

float median(std::vector<float> values)
{
    if (values.empty()) {
        throw std::invalid_argument("The median requires at least one value");
    }
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("The median requires finite values");
        }
    }
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 != 0) {
        return values[middle];
    }
    return static_cast<float>((static_cast<double>(values[middle - 1]) + values[middle]) / 2.0);
}

} // namespace lab4
