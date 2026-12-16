#include "gemm_common.hpp"
#include <iostream>
#include <limits>
static void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
int main() {
    try {
        int cases=0;
        for(int m:{1,2,3,7,17})for(int n:{1,2,5,19})for(int k:{1,3,9,23})
          for(auto ab:std::vector<std::pair<float,float>>{{1,0},{0.5f,-0.25f},{0,1},{-1,0}}) {
            auto in=lab3::make_input({m,n,k,ab.first,ab.second},17+cases);
            auto out=lab3::cpu_reference(in);
            auto err=lab3::compare(out,lab3::scalar_reference(in));
            require(err.ok,err.message().c_str());++cases;
          }
        auto in=lab3::make_input({3,5,7,1,0});
        std::fill(in.c0.begin(),in.c0.end(),std::numeric_limits<float>::quiet_NaN());
        require(lab3::compare(lab3::cpu_reference(in),lab3::scalar_reference(in)).ok,"beta=0 must ignore C0 NaN");++cases;
        const std::vector<float> ref{0.0f,1.0f,-2.0f};
        require(lab3::compare(ref,ref).ok,"identity comparison");
        require(!lab3::compare({0,1},ref).ok,"size mismatch not caught");
        require(!lab3::compare({0,1,100},ref).ok,"wrong result not caught");
        require(!lab3::compare({0,NAN,-2},ref).ok,"NaN not caught");
        require(!lab3::compare({0,INFINITY,-2},ref).ok,"Inf not caught");
        bool invalid=false;try{lab3::make_input({0,1,1,1,0});}catch(const std::invalid_argument&){invalid=true;}
        require(invalid,"zero dimension not rejected");
        require(std::abs(lab3::gflops({1024,1024,1024,1,0},2)-1073.741824)<1e-6,"GFLOP/s formula");
        std::cout<<"CPU reference checks passed: "<<cases<<" GEMM cases + comparator/argument checks.\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAILED: "<<e.what()<<'\n';return 1;}
}
