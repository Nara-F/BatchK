// CPU-only boundary checks and policy replay for summarize_adaptive.py.
#include "cuda_engine.hpp"
#include <iostream>
using namespace batchk;

int main() {
    using S=Scoring;
    struct Case { int n,k,b; S expected; };
    const Case cases[]={
        {499999,10,1,S::tiled}, {500000,10,23,S::cutlass_dual}, {500000,10,24,S::tiled},
        {50000,10,32,S::tiled}, {50000,11,32,S::cutlass},
        {50000,256,4,S::cutlass}, {50000,257,4,S::cublas},
        {50001,257,4,S::tiled}, {50001,257,5,S::cutlass_dual},
        {100000,1024,23,S::cutlass_dual}, {100000,1024,24,S::cutlass},
        {100000,32,4,S::cutlass}, {100000,33,4,S::cutlass_dual},
        {100000,32,5,S::cutlass_dual}, {100001,32,4,S::cutlass_dual},
        {100001,1024,24,S::cutlass_dual}
    };
    for (auto c:cases) {
        if (l4_scoring(c.n,c.k,c.b)!=c.expected) {
            std::cerr<<"unexpected path for "<<c.n<<" "<<c.k<<" "<<c.b<<"\n";
            return 1;
        }
    }
    int n,k,b;
    while (std::cin>>n>>k>>b) {
        switch (l4_scoring(n,k,b)) {
            case S::cutlass_dual: std::cout<<"dual\n"; break;
            case S::cutlass: std::cout<<"single\n"; break;
            case S::tiled: std::cout<<"multi\n"; break;
            case S::cublas: std::cout<<"cublas\n"; break;
            default: return 1;
        }
    }
}
