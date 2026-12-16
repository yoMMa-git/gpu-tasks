// Compile this translation unit with nvcc --ptx / --cubin to inspect student kernels.
#include "matmul.h"
cublasStatus_t inspect_naive(lab3::DeviceVector& a,lab3::DeviceVector& b,lab3::DeviceVector& c,
 int m,int n,int k){return RunGPUImplNaive(a,b,c,m,n,k,1.0f,0.0f);}
cublasStatus_t inspect_tiled(lab3::DeviceVector& a,lab3::DeviceVector& b,lab3::DeviceVector& c,
 int m,int n,int k){return RunGPUImplLDS(a,b,c,m,n,k,1.0f,0.0f);}
cublasStatus_t inspect_registers(lab3::DeviceVector& a,lab3::DeviceVector& b,lab3::DeviceVector& c,
 int m,int n,int k){return RunGPUImplRegisters(a,b,c,m,n,k,1.0f,0.0f);}
#if LAB3_ENABLE_WMMA
cublasStatus_t inspect_wmma(lab3::DeviceVector& a,lab3::DeviceVector& b,lab3::DeviceVector& c,
 int m,int n,int k){return RunGPUImplTensorCore(a,b,c,m,n,k,1.0f,0.0f);}
#endif
