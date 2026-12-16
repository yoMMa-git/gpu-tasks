#include <cuda_runtime.h>
#include <iostream>
#include <string>
int main(int argc,char** argv) {
    bool arch=argc==2 && std::string(argv[1])=="--arch";
    if(argc>2 || (argc==2&&!arch)){std::cerr<<"Usage: device_info [--arch]\n";return 2;}
    int count=0,dev=0;auto s=cudaGetDeviceCount(&count);
    if(s!=cudaSuccess || count==0){std::cerr<<"CUDA GPU unavailable: "<<cudaGetErrorString(s)<<"\n";return 1;}
    s=cudaGetDevice(&dev);if(s!=cudaSuccess){std::cerr<<cudaGetErrorString(s)<<"\n";return 1;}
    cudaDeviceProp p{};s=cudaGetDeviceProperties(&p,dev);
    if(s!=cudaSuccess){std::cerr<<cudaGetErrorString(s)<<"\n";return 1;}
    if(arch){std::cout<<p.major<<p.minor<<"\n";return 0;}
    int drv=0,rt=0;cudaDriverGetVersion(&drv);cudaRuntimeGetVersion(&rt);
    std::cout<<"GPU: "<<p.name<<"\nCompute capability: "<<p.major<<'.'<<p.minor
      <<"\nCMAKE_CUDA_ARCHITECTURES="<<p.major<<p.minor
      <<"\nVRAM MiB: "<<p.totalGlobalMem/(1024*1024)
      <<"\nMax threads/block: "<<p.maxThreadsPerBlock
      <<"\nShared memory/block bytes: "<<p.sharedMemPerBlock
      <<"\nCUDA driver API version: "<<drv<<"\nCUDA runtime version: "<<rt
      <<"\nWMMA is optional. Check the GPU model and supported FP16 WMMA instructions.\n";
}
