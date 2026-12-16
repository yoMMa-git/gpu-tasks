#pragma once
#include "gemm_common.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/memory.h>
#include <stdexcept>
#include <string>

namespace lab3 {
inline void cuda_check(cudaError_t s,const char* call,const char* file,int line) {
    if(s!=cudaSuccess) throw std::runtime_error(std::string(file)+":"+std::to_string(line)+" "+call+": "+cudaGetErrorString(s));
}
inline void cublas_check(cublasStatus_t s,const char* call,const char* file,int line) {
    if(s!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(file)+":"+std::to_string(line)+" "+call+": cuBLAS status "+std::to_string(int(s)));
}
}
#define CUDA_CHECK(call) ::lab3::cuda_check((call),#call,__FILE__,__LINE__)
#define CUBLAS_CHECK(call) ::lab3::cublas_check((call),#call,__FILE__,__LINE__)
namespace lab3 {
using DeviceVector=thrust::device_vector<float>;
inline float* ptr(DeviceVector& v){return thrust::raw_pointer_cast(v.data());}
inline const float* ptr(const DeviceVector& v){return thrust::raw_pointer_cast(v.data());}
inline cudaDeviceProp device_properties() {
    int device=0,count=0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if(!count)throw std::runtime_error("No CUDA GPU is visible");
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp p{};CUDA_CHECK(cudaGetDeviceProperties(&p,device));return p;
}
inline void validate_device_launch(const LaunchConfig& c, bool registers=false) {
    validate(c);const auto p=device_properties();
    const int bx=registers?c.tile/c.reg_m:c.tile;
    const int by=registers?c.tile/c.reg_n:c.tile;
    if(bx*by>p.maxThreadsPerBlock || bx>p.maxThreadsDim[0] || by>p.maxThreadsDim[1])
        throw std::invalid_argument("Launch configuration exceeds device thread limits");
    if(2ULL*c.tile*c.tile*sizeof(float)>p.sharedMemPerBlock)
        throw std::invalid_argument("Two shared-memory tiles exceed device limit");
}
class CublasHandle {
    cublasHandle_t h_=nullptr;
public:
    CublasHandle() {
        CUBLAS_CHECK(cublasCreate(&h_));
        try {
            CUBLAS_CHECK(cublasSetPointerMode(h_,CUBLAS_POINTER_MODE_HOST));
            // Keep the baseline in FP32; do not silently enable TF32.
            CUBLAS_CHECK(cublasSetMathMode(h_,CUBLAS_PEDANTIC_MATH));
            CUBLAS_CHECK(cublasSetStream(h_,nullptr));
        } catch(...) { cublasDestroy(h_);h_=nullptr;throw; }
    }
    ~CublasHandle(){if(h_)cublasDestroy(h_);}
    CublasHandle(const CublasHandle&)=delete;
    CublasHandle& operator=(const CublasHandle&)=delete;
    cublasHandle_t get()const{return h_;}
};
class Event {
    cudaEvent_t event_{};
public:
    Event(){CUDA_CHECK(cudaEventCreate(&event_));}
    ~Event(){if(event_)cudaEventDestroy(event_);}
    Event(const Event&)=delete;
    Event& operator=(const Event&)=delete;
    cudaEvent_t get()const{return event_;}
};
struct DeviceInput {
    DeviceVector a,b,c,c0;
    explicit DeviceInput(const Input& in):a(in.a.begin(),in.a.end()),b(in.b.begin(),in.b.end()),
        c(in.c0.begin(),in.c0.end()),c0(in.c0.begin(),in.c0.end()){}
    void reset() {
        CUDA_CHECK(cudaMemcpyAsync(ptr(c),ptr(c0),c.size()*sizeof(float),cudaMemcpyDeviceToDevice,nullptr));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    std::vector<float> output()const {
        std::vector<float> h(c.size());
        CUDA_CHECK(cudaMemcpy(h.data(),ptr(c),h.size()*sizeof(float),cudaMemcpyDeviceToHost));return h;
    }
};
inline void RunBlasGPU(CublasHandle& h,DeviceInput& d,const Problem& p) {
    CUBLAS_CHECK(cublasSgemm(h.get(),CUBLAS_OP_N,CUBLAS_OP_N,p.m,p.n,p.k,
        &p.alpha,ptr(d.a),p.m,ptr(d.b),p.k,&p.beta,ptr(d.c),p.m));
}
inline bool inputs_unchanged(const DeviceInput& d,const Input& in) {
    std::vector<float> a(in.a.size()),b(in.b.size());
    CUDA_CHECK(cudaMemcpy(a.data(),ptr(d.a),a.size()*sizeof(float),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(),ptr(d.b),b.size()*sizeof(float),cudaMemcpyDeviceToHost));
    return a==in.a && b==in.b;
}
} // namespace lab3
