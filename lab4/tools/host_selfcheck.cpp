#include "lab4/conv.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Function>
bool throws(Function&& function) {
    try {
        function();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

} // namespace

int main() {
    try {
        // Значения рассчитаны вручную для фильтра без переворота.
        const lab4::ConvShape rectangle{1, 1, 3, 4, 1, 2, 2};
        const lab4::Inputs rectangle_data{
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {1, 2, 3, 4}};
        require(lab4::cpu_reference(rectangle, rectangle_data) ==
                    std::vector<float>({44, 54, 64, 84, 94, 104}),
                "Cross-correlation oracle failed");

        const lab4::ConvShape channels{2, 2, 2, 2, 2, 1, 1};
        const lab4::Inputs channels_data{
            {1, 2, 3, 4, 10, 20, 30, 40, 5, 6, 7, 8, 50, 60, 70, 80},
            {2, -1, -1, 3}};
        require(lab4::cpu_reference(channels, channels_data) ==
                    std::vector<float>({-8, -16, -24, -32, 29, 58, 87, 116,
                                        -40, -48, -56, -64, 145, 174, 203, 232}),
                "Batch/channel/filter indexing oracle failed");

        const auto& cases = lab4::benchmark_cases();
        require(cases.size() == 4, "Expected four benchmark cases");
        const int sides[] = {30, 62, 62, 60};
        for (std::size_t i = 0; i < cases.size(); ++i) {
            const auto& s = cases[i].shape;
            require(s.out_h() == sides[i] && s.out_w() == sides[i],
                    "Incorrect benchmark output dimensions");
            require(s.output_size() == std::size_t(4 * 32) * sides[i] * sides[i],
                    "Incorrect output element count");
        }

        const lab4::ConvShape zero_batch{0, 1, 3, 3, 1, 1, 1};
        const lab4::ConvShape large_filter{1, 1, 3, 3, 1, 4, 1};
        require(throws([&] { zero_batch.validate(); }), "Zero batch accepted");
        require(throws([&] { large_filter.validate(); }), "Invalid filter accepted");

        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        require(!lab4::compare({1, 2}, {1}).ok, "Unequal lengths accepted");
        require(!lab4::compare({nan}, {0}).ok, "NaN output accepted");
        require(!lab4::compare({0}, {nan}).ok, "NaN reference accepted");
        require(!lab4::compare({inf}, {inf}).ok, "Infinite values accepted");
        require(lab4::compare({0.00005f}, {0.0f}).ok,
                "Absolute tolerance rejected a matching value");
        require(!lab4::compare({0.0002f}, {0.0f}).ok,
                "Absolute tolerance accepted an incorrect value");
        require(lab4::compare({100.05f}, {100.0f}).ok,
                "Relative tolerance rejected a matching value");
        require(!lab4::compare({100.2f}, {100.0f}).ok,
                "Relative tolerance accepted an incorrect value");
        require(lab4::median({9, 1, 3}) == 3.0f, "Odd median failed");
        require(lab4::median({4, 1, 3, 2}) == 2.5f, "Even median failed");
        require(throws([] { lab4::median({}); }), "Empty samples accepted");

        std::cout << "Host self-check passed. CUDA and cuDNN were not exercised.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Host self-check failed: " << error.what() << '\n';
        return 1;
    }
}
