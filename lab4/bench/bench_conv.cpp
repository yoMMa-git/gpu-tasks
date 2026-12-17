#include "lab4/conv.hpp"
#include "lab4/gpu.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Options {
    std::filesystem::path csv;
    bool reference_only = false;
    bool help = false;
    int warmups = 3;
    int repeats = 10;
    int threads = 256;
};

struct Result {
    lab4::ConvCase test;
    std::string algorithm;
    float direct_ms = 0;
    float cudnn_ms = 0;
    float ratio = 0;
    float max_abs_error = 0;
};

void usage() {
    std::cout
        << "Usage: bench_conv [--csv PATH] [--reference-only]\n"
        << "                  [--warmup N] [--repeats N] [--threads N]\n\n"
        << "Defaults: 3 warmups, 10 measurements, 256 threads.\n"
        << "CSV: results/timings.csv, or results/reference.csv with --reference-only.\n"
        << "Student and cuDNN outputs are checked before reporting measurements.\n"
        << "--reference-only measures cuDNN without running the student stub.\n";
}

int integer(const std::string& value, const std::string& option, int minimum) {
    int parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() ||
        parsed < minimum) {
        throw std::invalid_argument(option + " expects an integer >= " +
                                    std::to_string(minimum));
    }
    return parsed;
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            options.help = true;
        } else if (arg == "--reference-only") {
            options.reference_only = true;
        } else if (arg == "--csv" || arg == "--warmup" ||
                   arg == "--repeats" || arg == "--threads") {
            if (++i == argc) throw std::invalid_argument("Missing value for " + arg);
            const std::string value = argv[i];
            if (arg == "--csv") {
                if (value.empty()) throw std::invalid_argument("CSV path is empty");
                options.csv = value;
            } else if (arg == "--warmup") {
                options.warmups = integer(value, arg, 0);
            } else if (arg == "--repeats") {
                options.repeats = integer(value, arg, 1);
            } else {
                options.threads = integer(value, arg, 1);
            }
        } else {
            throw std::invalid_argument("Unknown option: " + arg);
        }
    }
    if (options.csv.empty()) {
        options.csv = options.reference_only ? "results/reference.csv" : "results/timings.csv";
    }
    return options;
}

void verify_reference() {
    for (const auto& test : lab4::correctness_cases()) {
        const auto inputs = lab4::make_inputs(test.shape);
        lab4::GpuCase gpu(test.shape, inputs);
        gpu.reference();
        const auto check = lab4::compare(gpu.reference_result(),
                                         lab4::cpu_reference(test.shape, inputs));
        if (!check.ok) {
            throw std::runtime_error("cuDNN check failed for " + test.name + ": " + check.message);
        }
    }
}

float measured_median(std::vector<float> samples) {
    const float result = lab4::median(std::move(samples));
    if (!std::isfinite(result) || result <= 0.0f) {
        throw std::runtime_error("GPU timing must be finite and positive");
    }
    return result;
}

Result measure_case(const lab4::ConvCase& test, const Options& options) {
    lab4::GpuCase gpu(test.shape, lab4::make_inputs(test.shape));
    Result result;
    result.test = test;
    result.algorithm = gpu.reference_algorithm();
    gpu.reference();
    const auto expected = gpu.reference_result();
    if (!options.reference_only) {
        gpu.student(options.threads);
        const auto check = lab4::compare(gpu.student_result(), expected);
        if (!check.ok) {
            throw std::runtime_error("Student check failed for " + test.name + ": " + check.message);
        }
        result.max_abs_error = check.max_abs_error;
    }

    result.cudnn_ms = measured_median(gpu.measure_reference(options.warmups, options.repeats));
    if (!options.reference_only) {
        result.direct_ms = measured_median(
            gpu.measure_student(options.threads, options.warmups, options.repeats));
        result.ratio = result.direct_ms / result.cudnn_ms;
        if (!std::isfinite(result.ratio)) throw std::runtime_error("Invalid timing ratio");
        const auto check = lab4::compare(gpu.student_result(), expected);
        if (!check.ok) {
            throw std::runtime_error("Student result changed during measurement for " +
                                     test.name + ": " + check.message);
        }
        result.max_abs_error = std::max(result.max_abs_error, check.max_abs_error);
    }
    return result;
}

std::string csv_string(const std::string& value) {
    std::string out = "\"";
    for (const char ch : value) {
        if (ch == '"') out += '"';
        out += ch;
    }
    return out + '"';
}

void write_csv(const std::vector<Result>& results, const Options& options) {
    if (!options.csv.parent_path().empty()) {
        std::filesystem::create_directories(options.csv.parent_path());
    }
    std::ofstream file(options.csv);
    if (!file) throw std::runtime_error("Cannot open CSV: " + options.csv.string());
    file << "case,n,c,h,w,k,r,s,p,q,threads,warmups,repeats,reference_algorithm,"
            "direct_ms,cudnn_ms,direct_over_cudnn,max_abs_error\n";
    file << std::setprecision(9);
    for (const auto& result : results) {
        const auto& s = result.test.shape;
        file << csv_string(result.test.name) << ',' << s.n << ',' << s.c << ','
             << s.h << ',' << s.w << ',' << s.k << ',' << s.r << ',' << s.s << ','
             << s.out_h() << ',' << s.out_w() << ',' << options.threads << ','
             << options.warmups << ',' << options.repeats << ','
             << csv_string(result.algorithm) << ',';
        if (!options.reference_only) file << result.direct_ms;
        file << ',' << result.cudnn_ms << ',';
        if (!options.reference_only) file << result.ratio;
        file << ',';
        if (!options.reference_only) file << result.max_abs_error;
        file << '\n';
    }
    file.close();
    if (!file) throw std::runtime_error("Cannot finish writing CSV: " + options.csv.string());
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        if (options.help) {
            usage();
            return 0;
        }
        std::cout << lab4::GpuCase::device_info() << '\n';
        std::cout << "Mode: " << (options.reference_only ? "cuDNN only" : "student and cuDNN")
                  << ", warmups=" << options.warmups << ", repeats=" << options.repeats << '\n';
        verify_reference();
        std::vector<Result> results;
        for (const auto& test : lab4::benchmark_cases()) {
            const auto result = measure_case(test, options);
            std::cout << result.test.name << ": cuDNN " << result.cudnn_ms << " ms";
            if (!options.reference_only) {
                std::cout << ", Direct " << result.direct_ms << " ms, ratio " << result.ratio;
            }
            std::cout << '\n';
            results.push_back(result);
        }
        write_csv(results, options);
        std::cout << "CSV written to " << options.csv.string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
