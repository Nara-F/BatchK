#include "cuda_engine.hpp"
#include <iostream>
#include <random>
using namespace batchk;
static void check_tiles() {
    std::mt19937 rng(123);
    for (int n:{13,2053}) {
        std::vector<Vector> db(n,Vector(128)),queries(31,Vector(128));
        auto fill=[&](Vector& v){ for (float& x:v) x=int(rng()%7)-3; };
        for (auto& v:db) fill(v);
        db.back()=db[0];
        for (int i=1;i<=30;++i) fill(queries[i]);
        Batch batch;
        std::vector<Hits> expected;
        for (auto& q:queries) {
            batch.push_back(&q);
            expected.push_back(exact_ip(db,q,std::min(n,1024)));
        }
        for (int k:{10,17,33,1024}) {
            if (k>n) continue;
            Config cfg;
            cfg.lanes=1;
            cfg.k=k;
            auto selection=k<=17 ? Selection::repeated : Selection::radix;
            for (int group:{0,1,2,4,8,16,32}) {
                if (group>8 && k>17) continue;
                auto engine=cuda_engine(db,cfg,selection,Scoring::tiled,group);
                for (int count:{1,3,15,31}) {
                    auto hits=engine->run(0,Batch(batch.begin(),batch.begin()+count));
                    for (int i=0;i<count;++i) {
                        if (int(hits.at(i).size())!=k) throw std::runtime_error("tile length");
                        for (int j=0;j<k;++j)
                            if (hits[i][j].id!=expected[i][j].id ||
                                hits[i][j].score!=expected[i][j].score)
                                throw std::runtime_error("tile mismatch");
                    }
                }
            }
        }
    }
    std::cout<<"PASS: tiled scoring, partial batches, row tails and ties\n";
}
static void check_cutlass() {
    std::mt19937 rng(123);
    for (int n:{10,256,1024,4103}) {
        std::vector<Vector> db(n,Vector(128)),queries(11,Vector(128));
        for (auto& row:db) for (auto& x:row) x=int(rng()%7)-3;
        // Include exact ties on opposite sides of the outer tile boundary.
        db.back()=db.front();
        Batch batch;
        std::vector<Hits> oracle;
        for (int i=0;i<11;++i) {
            if (i) for (auto& x:queries[i]) x=int(rng()%9)-4;
            batch.push_back(&queries[i]);
            oracle.push_back(exact_ip(db,queries[i],std::min(1024,n)));
        }
        Config cfg;
        cfg.lanes=1;
        for (int k:{10,11,16,17,31,32,127,255,256,257,513,1023,1024}) {
            if (n<k) continue;
            cfg.k=k;
            for (auto mode:{Scoring::cutlass,Scoring::cutlass_dual,Scoring::adaptive}) {
                auto engine=cuda_engine(db,cfg,Selection::automatic,mode);
                auto results=engine->run(0,batch);
                for (int i=0;i<11;++i) {
                    if (int(results.at(i).size())!=k) throw std::runtime_error("CUTLASS length");
                    for (int j=0;j<k;++j) {
                        auto v=results[i][j];
                        if (v.id!=oracle[i][j].id || v.score!=oracle[i][j].score)
                            throw std::runtime_error("CUTLASS mismatch n="+std::to_string(n)+
                                " k="+std::to_string(k)+" rank="+std::to_string(j));
                    }
                }
            }
        }
    }
    std::cout<<"PASS: CUTLASS single/dual, K boundaries, ties and tail blocks"<<std::endl;
}

static void check_adaptive() {
    std::vector<Vector> db(20003,Vector(128)),queries(32,Vector(128));
    std::mt19937 rng(1337);
    for (auto& r:db) for (auto& x:r) x=int(rng()%7)-3;
    Batch batch;
    std::vector<Hits> oracle;
    for (auto& q:queries) {
        for (auto& x:q) x=int(rng()%9)-4;
        batch.push_back(&q);
        oracle.push_back(exact_ip(db,q,1024));
    }
    auto index=cuda_index(db);
    Config cfg;
    cfg.lanes=1;
    for (int k:{10,32,128,256,512,1024}) {
        cfg.k=k;
        auto engine=cuda_engine(index,cfg,Selection::automatic,Scoring::adaptive);
        for (int b:{32,1,2,4,5,8,16,23,24,31}) {
            auto result=engine->run(0,Batch(batch.begin(),batch.begin()+b));
            for (int i=0;i<b;++i) for (int j=0;j<k;++j)
                if (result.at(i).at(j).id!=oracle[i][j].id ||
                    result[i][j].score!=oracle[i][j].score)
                    throw std::runtime_error("adaptive scoring mismatch");
        }
    }
    std::cout<<"PASS: shared index and adaptive batch dispatch\n";
}

int main(int argc,char** argv) {
    if (argc==2 && std::string(argv[1])=="cutlass") { check_cutlass(); check_adaptive(); }
    check_tiles();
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
