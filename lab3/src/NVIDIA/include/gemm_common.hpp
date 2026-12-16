#pragma once
#include <cblas.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace lab3 {
// Column-major: A(row,p)=A[row+p*m]; B(p,col)=B[p+col*k]; C(row,col)=C[row+col*m].
struct Problem {
    int m = 256, n = 256, k = 256;
    float alpha = 1.0f, beta = 0.0f;
};
struct LaunchConfig {
    int tile = 16;    // Output tile edge; supported study values: 8, 16, 32.
    int reg_m = 2;    // Rows per thread in the register-blocked implementation.
    int reg_n = 2;    // Columns per thread in the register-blocked implementation.
};
inline std::size_t elements(int rows, int cols) {
    if (rows <= 0 || cols <= 0) throw std::invalid_argument("Matrix dimensions must be positive");
    const auto a = static_cast<std::size_t>(rows), b = static_cast<std::size_t>(cols);
    if (a > std::numeric_limits<std::size_t>::max() / b / sizeof(float))
        throw std::overflow_error("Matrix size overflow");
    return a * b;
}
inline void validate(const Problem& p) {
    (void)elements(p.m,p.k); (void)elements(p.k,p.n); (void)elements(p.m,p.n);
    if (!std::isfinite(p.alpha) || !std::isfinite(p.beta))
        throw std::invalid_argument("alpha and beta must be finite");
}
inline void validate(const LaunchConfig& c) {
    if (c.tile != 8 && c.tile != 16 && c.tile != 32)
        throw std::invalid_argument("tile must be 8, 16 or 32");
    if ((c.reg_m != 1 && c.reg_m != 2 && c.reg_m != 4) ||
        (c.reg_n != 1 && c.reg_n != 2 && c.reg_n != 4))
        throw std::invalid_argument("reg_m and reg_n must be 1, 2 or 4");
}
inline std::size_t idx(int row, int col, int ld) {
    return static_cast<std::size_t>(col) * ld + row;
}
struct Input {
    Problem p;
    std::vector<float> a, b, c0;
};
inline Input make_input(Problem p, std::uint32_t seed=42, bool half_exact=false) {
    validate(p);
    Input in{p, std::vector<float>(elements(p.m,p.k)),
               std::vector<float>(elements(p.k,p.n)), std::vector<float>(elements(p.m,p.n))};
    std::mt19937 rng(seed);
    auto value = [&]() {
        // Deterministic conversion from integer RNG output; no dependence on uniform_real_distribution.
        if (half_exact) return static_cast<float>(static_cast<int>(rng()%65)-32) / 32.0f;
        return static_cast<float>(static_cast<int>(rng()%20001)-10000) / 10000.0f;
    };
    for (auto* v : {&in.a, &in.b, &in.c0}) for (auto& x : *v) x=value();
    return in;
}
inline void check_input(const Input& in) {
    validate(in.p);
    if(in.a.size()!=elements(in.p.m,in.p.k) || in.b.size()!=elements(in.p.k,in.p.n) ||
       in.c0.size()!=elements(in.p.m,in.p.n)) throw std::invalid_argument("Input sizes do not match M,N,K");
}
inline void RunBlasCPU(const Input& in, std::vector<float>& c) {
    check_input(in);
    if(c.size()!=in.c0.size()) throw std::invalid_argument("CPU output has wrong size");
    const auto& p=in.p;
    cblas_sgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,p.m,p.n,p.k,
                p.alpha,in.a.data(),p.m,in.b.data(),p.k,p.beta,c.data(),p.m);
}
inline std::vector<float> cpu_reference(const Input& in) {
    auto result=in.c0;
    RunBlasCPU(in,result);
    return result;
}
// Independent double-accumulation oracle for small host/reference tests only.
inline std::vector<float> scalar_reference(const Input& in) {
    check_input(in);
    const auto& p=in.p;
    std::vector<float> out(in.c0.size());
    for(int j=0;j<p.n;++j) for(int i=0;i<p.m;++i) {
        double sum=0.0;
        if (p.alpha!=0.0f)
            for(int q=0;q<p.k;++q) sum+=double(in.a[idx(i,q,p.m)])*in.b[idx(q,j,p.k)];
        double value=double(p.alpha)*sum;
        if(p.beta!=0.0f) value+=double(p.beta)*in.c0[idx(i,j,p.m)];
        out[idx(i,j,p.m)]=static_cast<float>(value);
    }
    return out;
}
struct Error {
    bool ok=true;
    double max_abs=0.0, max_scaled=0.0;
    std::size_t first_bad=std::numeric_limits<std::size_t>::max();
    std::string message() const {
        std::ostringstream s;
        s << "max_abs=" << max_abs << ", max_scaled=" << max_scaled;
        if(!ok) s << ", first_bad_index=" << first_bad;
        return s.str();
    }
};
inline Error compare(const std::vector<float>& got, const std::vector<float>& ref,
                     double atol=1e-4, double rtol=1e-3) {
    if(atol<=0 || rtol<0 || !std::isfinite(atol) || !std::isfinite(rtol))
        throw std::invalid_argument("Invalid comparison tolerance");
    Error e;
    if(got.size()!=ref.size()) {e.ok=false;e.first_bad=0;e.max_abs=e.max_scaled=INFINITY;return e;}
    for(std::size_t i=0;i<ref.size();++i) {
        const bool finite=std::isfinite(got[i])&&std::isfinite(ref[i]);
        const double d=finite?std::abs(double(got[i])-ref[i]):INFINITY;
        const double scaled=finite?d/(atol+rtol*std::abs(double(ref[i]))):INFINITY;
        e.max_abs=std::max(e.max_abs,d); e.max_scaled=std::max(e.max_scaled,scaled);
        if(scaled>1.0) {if(e.ok)e.first_bad=i;e.ok=false;}
    }
    return e;
}
inline double gflops(const Problem& p,double ms) {
    if(ms<=0 || !std::isfinite(ms)) throw std::runtime_error("Timer returned non-positive/non-finite duration");
    return (2.0*double(p.m)*double(p.n)*double(p.k))/(ms*1.0e6);
}
} // namespace lab3
