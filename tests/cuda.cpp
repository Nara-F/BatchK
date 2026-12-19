#include "cuda_engine.hpp"
#include <iostream>
#include <random>
using namespace batchk;
int main() {
    std::mt19937 rng(42);
    for (int n : {10, 517, 100000}) {
        int d=n==100000 ? 128 : 7;
        std::vector<Vector> db(n,Vector(d));
        for (auto& row : db) for (auto& x : row) x=int(rng()%17)-8;
        db.back()=db[0];
        Config cfg;
        auto engine=cuda_engine(db,cfg);
        Runtime runtime(*engine,cfg);
        std::vector<Vector> queries(65,Vector(d));
        std::vector<std::future<Reply>> pending;
        for (int i=0;i<65;++i) {
            if (i) for (auto& x : queries[i]) x=int(rng()%17)-8;
            pending.push_back(runtime.submit(queries[i],Clock::now()+std::chrono::seconds(10),i%3==0));
        }
        for (int i=0;i<65;++i) {
            auto r=pending[i].get();
            if (r.status!=Status::ok || r.hits.size()!=10) return 1;
            auto expected=exact_ip(db,queries[i],10);
            for (int j=0;j<10;++j)
                if (r.hits[j].id!=expected[j].id || r.hits[j].score!=expected[j].score) return 2;
        }
        std::cout<<"PASS: CUDA N="<<n<<" D="<<d<<" queries=65\n";
    }
}
