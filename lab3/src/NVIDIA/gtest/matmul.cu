#include "dispatch.hpp"
#include <gtest/gtest.h>
#include <limits>

// Preserve the original test organisation, but test every student stage separately.
struct GEMMTestCase {
    lab3::Problem p;
    lab3::LaunchConfig launch;
    bool c_nan=false;
};
std::vector<GEMMTestCase> GEMMTestConfigs() {
    std::vector<GEMMTestCase> out;
    for(int tile:{8,16,32}) {
        for(auto p:std::vector<lab3::Problem>{{1,1,1,1,0},{3,5,7,1,0},{17,19,23,0.5f,-0.25f},
            {31,7,33,-1,1},{65,33,17,1,0},{16,32,48,0,0.5f},{64,64,64,1,0},{256,256,256,1,0}})
            out.push_back({p,{tile,2,2},false});
    }
    out.push_back({{7,11,5,1,0},{16,2,2},true});
    out.push_back({{512,512,512,1,0},{16,2,2},false});
    out.push_back({{127,95,33,1,0.25f},{16,4,4},false});
    out.push_back({{33,65,19,-0.5f,-0.25f},{8,1,1},false});
    return out;
}
class GEMMTestFloat:public ::testing::TestWithParam<GEMMTestCase> {
protected:
    lab3::Input in;
    std::vector<float> ref;
    void SetUp()override {
        ASSERT_NO_THROW((void)lab3::device_properties());
        in=lab3::make_input(GetParam().p,123);
        if(GetParam().c_nan)std::fill(in.c0.begin(),in.c0.end(),std::numeric_limits<float>::quiet_NaN());
        ref=lab3::cpu_reference(in);
    }
    void Run(const std::string& impl) {
        auto cfg=GetParam().launch;
        ASSERT_NO_THROW(lab3::validate_device_launch(cfg,impl=="registers"));
        lab3::DeviceInput d(in);
        lab3::CublasHandle handle;
        // Repeat from the same C0: beta must never use the previous test's result.
        for(int repeat=0;repeat<2;++repeat) {
            d.reset();
            ASSERT_NO_THROW({
                if(impl=="cublas") lab3::RunBlasGPU(handle,d,in.p);
                else lab3::run_student(impl,d,in.p,cfg);
                CUDA_CHECK(cudaStreamSynchronize(nullptr));
            });
            const auto error=lab3::compare(d.output(),ref);
            ASSERT_TRUE(error.ok)<<impl<<": "<<error.message();
            ASSERT_TRUE(lab3::inputs_unchanged(d,in))<<"A or B was modified";
        }
    }
};
TEST_P(GEMMTestFloat,Reference){Run("cublas");}
TEST_P(GEMMTestFloat,Naive){Run("naive");}
TEST_P(GEMMTestFloat,Tiled){Run("tiled");}
TEST_P(GEMMTestFloat,Registers){Run("registers");}
INSTANTIATE_TEST_SUITE_P(GEMMTestSet,GEMMTestFloat,::testing::ValuesIn(GEMMTestConfigs()));
#if LAB3_ENABLE_WMMA
TEST(Optional,TensorCore) {
    cudaDeviceProp prop{};ASSERT_NO_THROW(prop=lab3::device_properties());
    if(prop.major<7)GTEST_SKIP()<<"No SM70+ WMMA support";
    for(int n:{16,32,64,128}) {
        auto in=lab3::make_input({n,2*n,n,0.5f,0.25f},17,true);
        auto ref=lab3::cpu_reference(in);
        lab3::DeviceInput d(in);
        ASSERT_NO_THROW({lab3::run_student("wmma",d,in.p,{});CUDA_CHECK(cudaStreamSynchronize(nullptr));});
        auto err=lab3::compare(d.output(),ref,2e-3,2e-3);
        ASSERT_TRUE(err.ok)<<err.message();
        ASSERT_TRUE(lab3::inputs_unchanged(d,in));
    }
}
#endif
