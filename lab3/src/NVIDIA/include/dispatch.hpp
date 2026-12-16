#pragma once
#include "matmul.h"
namespace lab3 {
inline void run_student(const std::string& impl,DeviceInput& d,const Problem& p,const LaunchConfig& c) {
    cublasStatus_t s=CUBLAS_STATUS_NOT_SUPPORTED;
    if(impl=="naive")s=RunGPUImplNaive(d.a,d.b,d.c,p.m,p.n,p.k,p.alpha,p.beta,c);
    else if(impl=="tiled")s=RunGPUImplLDS(d.a,d.b,d.c,p.m,p.n,p.k,p.alpha,p.beta,c);
    else if(impl=="registers")s=RunGPUImplRegisters(d.a,d.b,d.c,p.m,p.n,p.k,p.alpha,p.beta,c);
#if LAB3_ENABLE_WMMA
    else if(impl=="wmma")s=RunGPUImplTensorCore(d.a,d.b,d.c,p.m,p.n,p.k,p.alpha,p.beta,c);
#endif
    else throw std::invalid_argument("Unknown/disabled GPU implementation: "+impl);
    CUBLAS_CHECK(s);
    CUDA_CHECK(cudaGetLastError());
}
}
