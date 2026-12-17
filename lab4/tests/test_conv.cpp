#include "lab4/conv.hpp"
#include "lab4/gpu.hpp"

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

TEST(Host, NonSymmetricFilterUsesCrossCorrelation) {
    const lab4::ConvShape shape{1, 1, 3, 4, 1, 2, 2};
    const lab4::Inputs data{{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
                            {1, 2, 3, 4}};
    const std::vector<float> expected{44, 54, 64, 84, 94, 104};
    EXPECT_EQ(lab4::cpu_reference(shape, data), expected);
}

TEST(Host, BatchChannelsAndFiltersHaveIndependentOffsets) {
    const lab4::ConvShape shape{2, 2, 2, 2, 2, 1, 1};
    const lab4::Inputs data{{1, 2, 3, 4, 10, 20, 30, 40,
                             5, 6, 7, 8, 50, 60, 70, 80},
                            {2, -1, -1, 3}};
    const std::vector<float> expected{-8, -16, -24, -32, 29, 58, 87, 116,
                                     -40, -48, -56, -64, 145, 174, 203, 232};
    EXPECT_EQ(lab4::cpu_reference(shape, data), expected);
}

TEST(Host, BenchmarkOutputShapes) {
    const auto& cases = lab4::benchmark_cases();
    ASSERT_EQ(cases.size(), 4u);
    const int expected_side[] = {30, 62, 62, 60};
    for (std::size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(cases[i].name);
        const auto& shape = cases[i].shape;
        EXPECT_EQ(shape.out_h(), expected_side[i]);
        EXPECT_EQ(shape.out_w(), expected_side[i]);
        EXPECT_EQ(shape.output_size(),
                  std::size_t(4 * 32) * expected_side[i] * expected_side[i]);
    }
}

TEST(Host, InvalidShapesAreRejected) {
    const lab4::ConvShape zero_batch{0, 1, 3, 3, 1, 1, 1};
    const lab4::ConvShape oversized_filter{1, 1, 3, 3, 1, 4, 1};
    EXPECT_THROW(zero_batch.validate(), std::exception);
    EXPECT_THROW(oversized_filter.validate(), std::exception);
}

TEST(Host, ComparisonRejectsMissingAndNonFiniteValues) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(lab4::compare({1, 2}, {1}).ok);
    EXPECT_FALSE(lab4::compare({nan}, {0}).ok);
    EXPECT_FALSE(lab4::compare({0}, {nan}).ok);
    EXPECT_FALSE(lab4::compare({inf}, {inf}).ok);
    EXPECT_FALSE(lab4::compare({-inf}, {0}).ok);
}

TEST(Host, ComparisonUsesAbsoluteAndRelativeTolerance) {
    EXPECT_TRUE(lab4::compare({0.00005f}, {0.0f}).ok);
    EXPECT_FALSE(lab4::compare({0.0002f}, {0.0f}).ok);
    EXPECT_TRUE(lab4::compare({100.05f}, {100.0f}).ok);
    EXPECT_FALSE(lab4::compare({100.2f}, {100.0f}).ok);
}

TEST(Host, MedianHandlesOddAndEvenSampleCounts) {
    EXPECT_FLOAT_EQ(lab4::median({9, 1, 3}), 3.0f);
    EXPECT_FLOAT_EQ(lab4::median({4, 1, 3, 2}), 2.5f);
    EXPECT_THROW(lab4::median({}), std::exception);
}

TEST(Reference, MatchesCpuOnSmallCases) {
    for (const auto& test : lab4::correctness_cases()) {
        SCOPED_TRACE(test.name);
        const auto data = lab4::make_inputs(test.shape);
        lab4::GpuCase gpu(test.shape, data);
        gpu.reference();
        const auto check = lab4::compare(gpu.reference_result(),
                                         lab4::cpu_reference(test.shape, data));
        EXPECT_TRUE(check.ok) << check.message;
    }
}

void check_student(const lab4::ConvCase& test, int threads) {
    SCOPED_TRACE(test.name);
    SCOPED_TRACE(threads);
    lab4::GpuCase gpu(test.shape, lab4::make_inputs(test.shape));
    gpu.reference();
    gpu.student(threads);
    const auto check = lab4::compare(gpu.student_result(), gpu.reference_result());
    EXPECT_TRUE(check.ok) << check.message;
}

TEST(Student, MatchesCudnnOnSmallCases) {
    for (const auto& test : lab4::correctness_cases()) {
        check_student(test, 256);
    }
}

TEST(Student, MatchesCudnnOnBenchmarkCases) {
    for (const auto& test : lab4::benchmark_cases()) {
        check_student(test, 256);
    }
}

TEST(Student, HandlesRectangularFilterAndIncompleteBlock) {
    const lab4::ConvCase test{"rectangular_tail", {2, 3, 7, 11, 4, 2, 3}};
    for (const int threads : {32, 128, 256}) {
        check_student(test, threads);
    }
}

} // namespace
