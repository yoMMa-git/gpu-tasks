#include "dispatch.hpp"
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>

namespace {
struct Options {
    lab3::Problem p;
    lab3::LaunchConfig launch;
    std::string impl="references", csv="results/matmul.csv";
    int repeats=10, warmup=3;
    std::uint32_t seed=42;
    bool half_exact=false;
};
int parse_int(const std::string& s,int lo,int hi,const std::string& name) {
    std::size_t pos=0;long long x=0;
    try{x=std::stoll(s,&pos);}catch(...){throw std::invalid_argument("Invalid "+name);}
    if(pos!=s.size() || x<lo || x>hi)throw std::invalid_argument("Out of range: "+name);
    return int(x);
}
float parse_float(const std::string& s,const std::string& name) {
    std::size_t pos=0;float x=0;
    try{x=std::stof(s,&pos);}catch(...){throw std::invalid_argument("Invalid "+name);}
    if(pos!=s.size() || !std::isfinite(x))throw std::invalid_argument("Invalid "+name);
    return x;
}
void help() {
    std::cout<<
      "Usage: bench_matmul [options]\n"
      "  --impl references|core|all|cpu|cublas|naive|tiled|registers|wmma\n"
      "         or comma-separated names, e.g. cpu,cublas,naive\n"
      "  --m M --n N --k K           Positive dimensions, default 256\n"
      "  --alpha A --beta B          Default 1, 0\n"
      "  --tile 8|16|32              Default 16\n"
      "  --reg-m 1|2|4 --reg-n 1|2|4 Default 2, 2\n"
      "  --warmup W --repeats R      Default 3, 10\n"
      "  --seed S                   Default 42\n"
      "  --half-exact                FP16-exact input values for optional WMMA\n"
      "  --csv PATH                 Append checked samples; default results/matmul.csv\n"
      "references = cpu,cublas; core = cpu,cublas,naive,tiled,registers\n"
      "all = core plus wmma ONLY when compiled with LAB3_ENABLE_WMMA=ON\n"
      "All timings exclude C0 restore and host/device input/output transfers.\n";
}
Options parse(int argc,char** argv) {
    Options o;
    for(int i=1;i<argc;++i) {
        std::string a=argv[i];
        if(a=="--help"){help();std::exit(0);}
        if(a=="--half-exact"){o.half_exact=true;continue;}
        if(i+1==argc)throw std::invalid_argument("Missing value after "+a);
        std::string v=argv[++i];
        if(a=="--impl")o.impl=v;
        else if(a=="--csv")o.csv=v;
        else if(a=="--m")o.p.m=parse_int(v,1,32768,a);
        else if(a=="--n")o.p.n=parse_int(v,1,32768,a);
        else if(a=="--k")o.p.k=parse_int(v,1,32768,a);
        else if(a=="--alpha")o.p.alpha=parse_float(v,a);
        else if(a=="--beta")o.p.beta=parse_float(v,a);
        else if(a=="--tile")o.launch.tile=parse_int(v,1,32,a);
        else if(a=="--reg-m")o.launch.reg_m=parse_int(v,1,4,a);
        else if(a=="--reg-n")o.launch.reg_n=parse_int(v,1,4,a);
        else if(a=="--warmup")o.warmup=parse_int(v,1,10000,a);
        else if(a=="--repeats")o.repeats=parse_int(v,1,10000,a);
        else if(a=="--seed")o.seed=static_cast<std::uint32_t>(parse_int(v,0,2147483647,a));
        else throw std::invalid_argument("Unknown option: "+a);
    }
    lab3::validate(o.p);lab3::validate(o.launch);
    return o;
}
std::vector<std::string> implementations(std::string spec) {
    if(spec=="references")spec="cpu,cublas";
    else if(spec=="core" || spec=="all") {
        const bool optional=spec=="all";spec="cpu,cublas,naive,tiled,registers";
#if LAB3_ENABLE_WMMA
        if(optional)spec+=",wmma";
#else
        (void)optional;
#endif
    }
    std::vector<std::string> out;std::set<std::string> seen;
    std::istringstream s(spec);std::string x;
    while(std::getline(s,x,',')) {
        if(x!="cpu"&&x!="cublas"&&x!="naive"&&x!="tiled"&&x!="registers"&&x!="wmma")
            throw std::invalid_argument("Unknown implementation: "+x);
#if !LAB3_ENABLE_WMMA
        if(x=="wmma")throw std::invalid_argument("WMMA disabled. Configure -DLAB3_ENABLE_WMMA=ON for task (*).");
#endif
        if(!seen.insert(x).second)throw std::invalid_argument("Repeated implementation: "+x);
        out.push_back(x);
    }
    if(out.empty())throw std::invalid_argument("No implementations selected");
    return out;
}
std::string quote(const std::string& s) {
    std::string out="\"";for(char c:s){if(c=='\"')out+='\"';out+=c;}return out+'\"';
}
std::string thread_env() {
    std::string s;
    for(const char* k:{"OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"}) {
        if(!s.empty())s+=';';s+=k;s+='=';const auto* p=std::getenv(k);s+=p?p:"unset";
    }return s;
}
const std::string header=
 "implementation,m,n,k,alpha,beta,tile,reg_m,reg_n,seed,input_kind,sample,time_scope,time_ms,host_wait_ms,gflops,max_abs_error,max_scaled_error,valid,gpu,cc,driver_api,runtime_api,cublas_math,cpu_threads_env";
std::ofstream csv_open(const std::string& path) {
    std::filesystem::path p(path);
    if(!p.parent_path().empty())std::filesystem::create_directories(p.parent_path());
    const bool exists=std::filesystem::exists(p)&&std::filesystem::file_size(p)>0;
    if(exists){std::ifstream in(p);std::string h;std::getline(in,h);if(!h.empty()&&h.back()=='\r')h.pop_back();
        if(h!=header)throw std::runtime_error("Existing CSV has a different schema: "+path);}
    std::ofstream out(p,std::ios::app);if(!out)throw std::runtime_error("Cannot open CSV: "+path);
    if(!exists)out<<header<<'\n';out<<std::setprecision(10);return out;
}
double ms(std::chrono::steady_clock::time_point a,std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
} // namespace

int main(int argc,char** argv) {
    try {
        const auto o=parse(argc,argv);
        const auto impls=implementations(o.impl);
        const bool needs_gpu=std::any_of(impls.begin(),impls.end(),[](auto& x){return x!="cpu";});
        std::string gpu="CPU_ONLY",cc="none";int driver=0,runtime=0;
        cudaDeviceProp prop{};
        if(needs_gpu) {
            prop=lab3::device_properties();gpu=prop.name;cc=std::to_string(prop.major)+std::to_string(prop.minor);
            CUDA_CHECK(cudaDriverGetVersion(&driver));CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
        } else {
            // Include GPU identity for grouping a CPU-only measurement with its GPU session, when available.
            int count=0;auto e=cudaGetDeviceCount(&count);
            if(e==cudaSuccess&&count){prop=lab3::device_properties();gpu=prop.name;
                cc=std::to_string(prop.major)+std::to_string(prop.minor);
                cudaDriverGetVersion(&driver);cudaRuntimeGetVersion(&runtime);}
            else cudaGetLastError();
        }
        if(std::find(impls.begin(),impls.end(),"wmma")!=impls.end()) {
            if(prop.major<7)throw std::runtime_error("Optional WMMA requires a compatible Tensor Core GPU");
            if(o.p.m%16||o.p.n%16||o.p.k%16)
                throw std::invalid_argument("Optional WMMA experiment uses M,N,K divisible by 16");
            if(!o.half_exact)throw std::invalid_argument("Use --half-exact for the initial optional FP16 WMMA comparison");
        }
        const auto in=lab3::make_input(o.p,o.seed,o.half_exact);
        const auto ref=lab3::cpu_reference(in);
        auto cpu_work=in.c0;
        std::unique_ptr<lab3::DeviceInput> d;
        std::unique_ptr<lab3::CublasHandle> h;
        if(needs_gpu){d=std::make_unique<lab3::DeviceInput>(in);h=std::make_unique<lab3::CublasHandle>();}
        auto file=csv_open(o.csv);
        const auto env=thread_env();
        std::cout<<"GPU="<<gpu<<" CC="<<cc<<"; column-major; alpha="<<o.p.alpha<<" beta="<<o.p.beta<<'\n';
        for(const auto& impl:impls) {
            const bool cpu=impl=="cpu";
            if(!cpu&&impl!="cublas"&&impl!="wmma")lab3::validate_device_launch(o.launch,impl=="registers");
            auto invoke=[&]() {
                if(cpu)lab3::RunBlasCPU(in,cpu_work);
                else if(impl=="cublas")lab3::RunBlasGPU(*h,*d,o.p);
                else lab3::run_student(impl,*d,o.p,o.launch);
            };
            auto reset=[&]() {if(cpu)std::copy(in.c0.begin(),in.c0.end(),cpu_work.begin());else d->reset();};
            auto check=[&]() {
                auto error=lab3::compare(cpu?cpu_work:d->output(),ref,impl=="wmma"?2e-3:1e-4,impl=="wmma"?2e-3:1e-3);
                if(!error.ok)throw std::runtime_error(impl+" failed verification: "+error.message());
                if(!cpu&&!lab3::inputs_unchanged(*d,in))throw std::runtime_error(impl+" modified A or B");
                return error;
            };
            for(int j=0;j<o.warmup;++j){reset();invoke();if(!cpu)CUDA_CHECK(cudaStreamSynchronize(nullptr));check();}
            std::unique_ptr<lab3::Event> start,stop;
            if(!cpu){start=std::make_unique<lab3::Event>();stop=std::make_unique<lab3::Event>();}
            std::vector<double> times;
            for(int sample=0;sample<o.repeats;++sample) {
                reset(); // Not timed; ensures every sample computes alpha*A*B + beta*C0.
                const auto begin=std::chrono::steady_clock::now();
                if(!cpu)CUDA_CHECK(cudaEventRecord(start->get(),nullptr));
                invoke();
                if(!cpu){CUDA_CHECK(cudaEventRecord(stop->get(),nullptr));CUDA_CHECK(cudaEventSynchronize(stop->get()));}
                const auto end=std::chrono::steady_clock::now();
                double duration=ms(begin,end),wall=duration;
                if(!cpu){float t=0;CUDA_CHECK(cudaEventElapsedTime(&t,start->get(),stop->get()));duration=t;}
                const auto error=check(); // Copy/validation is outside both timers.
                const auto throughput=lab3::gflops(o.p,duration);
                times.push_back(duration);
                const int tile=(cpu||impl=="cublas"||impl=="wmma")?0:o.launch.tile;
                const int rm=impl=="registers"?o.launch.reg_m:0, rn=impl=="registers"?o.launch.reg_n:0;
                file<<impl<<','<<o.p.m<<','<<o.p.n<<','<<o.p.k<<','<<o.p.alpha<<','<<o.p.beta<<','
                    <<tile<<','<<rm<<','<<rn<<','<<o.seed<<','<<(o.half_exact?"half_exact":"float")<<','
                    <<sample<<','<<(cpu?"cpu_call":"gpu_operation_events")<<','<<duration<<','<<wall<<','<<throughput<<','
                    <<error.max_abs<<','<<error.max_scaled<<",1,"<<quote(gpu)<<','<<cc<<','<<driver<<','<<runtime<<','
                    <<quote("FP32_PEDANTIC")<<','<<quote(env)<<'\n';
                if(!file)throw std::runtime_error("CSV write failed");
            }
            if(!cpu&&!lab3::inputs_unchanged(*d,in))throw std::runtime_error(impl+" modified A or B");
            std::sort(times.begin(),times.end());
            const auto n=times.size();const double median=n%2?times[n/2]:(times[n/2-1]+times[n/2])/2;
            std::cout<<std::setw(10)<<impl<<": median "<<median<<" ms; "<<lab3::gflops(o.p,median)<<" GFLOP/s; verified\n";
        }
        std::cout<<"CSV: "<<o.csv<<'\n';return 0;
    } catch(const std::exception& e) {
        std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;
    }
}
