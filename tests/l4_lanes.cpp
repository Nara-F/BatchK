// Independent resident + per-lane estimate for k=1024, D=128, B=32.
#include "cuda_engine.hpp"
#include <cuda_runtime_api.h>
#include <iostream>
using namespace batchk;

static std::size_t available() {
    std::size_t free,total;
    if (cudaMemGetInfo(&free,&total)!=cudaSuccess) throw std::runtime_error("memory query");
    return free;
}

int main() {
    constexpr int n=2500000;
    auto before=available();
    auto index=cuda_index(std::vector<Vector>(n,Vector(128,0.25f)));
    const auto resident=before-available();
    std::cout<<"mode,lanes,index_bytes,candidates_per_lane,scores_per_lane,query_per_lane,observed_lane_bytes_total\n";
    Config cfg;
    cfg.k=1024;
    cfg.batch=32;
    for (auto mode:{Scoring::cutlass_dual,Scoring::cublas}) {
        bool gemm=mode==Scoring::cublas;
        int stripe=gemm ? 1024 : 4096;
        int lists=(n+stripe-1)/stripe;
        std::size_t candidates=8ULL*32*1024*(lists+(lists+1)/2);
        std::size_t scores=gemm ? 4ULL*32*n : 0;
        for (int lanes:{1,2,4,8,16}) {
            cfg.lanes=lanes;
            before=available();
            auto engine=cuda_engine(index,cfg,Selection::automatic,mode);
            Vector query(128,0.5f);
            auto hits=engine->run(lanes-1,Batch(32,&query));
            if (hits.at(31).at(1023).id!=1023) throw std::runtime_error("lane tie mismatch");
            std::cout<<(gemm ? "cublas" : "dual")<<','<<lanes<<','<<resident<<','
                     <<candidates<<','<<scores<<",16384,"<<before-available()<<std::endl;
        }
    }
}
