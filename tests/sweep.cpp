#include "cuda_engine.hpp"
#include <iostream>
#include <random>
#include <cuda_profiler_api.h>
using namespace batchk;

static constexpr int ks[]={10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,26,28,32,
                           48,64,96,128,192,256,257,384,512,768,1023,1024};

static void compare(const std::vector<Vector>& db,const std::vector<Vector>& queries,
                    const std::vector<Hits>& oracle,int runs,bool interleave,bool spot) {
    Vector zero(queries.front().size());
    std::cout<<"n,d,batch,k,selection,round,scoring,p50_us,p95_us,qps\n";
    for (int k:ks) {
        if (spot && k!=10 && k!=32 && k!=1024) continue;
        for (auto strategy:{Selection::repeated,Selection::radix}) {
            if (strategy==Selection::repeated ? k>19 : k<16) continue;
            Config cfg;
            cfg.k=k;
            cfg.lanes=1;
            auto fused=cuda_engine(db,cfg,strategy,Scoring::fused);
            auto gemm=cuda_engine(db,cfg,strategy,Scoring::cublas);
            for (auto engine:{fused.get(),gemm.get()}) {
                auto ties=engine->run(0,{&zero}).at(0);
                for (int j=0;j<k;++j)
                    if (ties.at(j).id!=std::size_t(j) || ties[j].score!=0)
                        throw std::runtime_error("tie mismatch k="+std::to_string(k));
            }
            for (int b:{1,2,4,8,16,32}) {
                // Keep the same selection algorithm on both paths at each point.
                int cutoff=b==1 ? 19 : b<=4 ? 20 : b==8 ? 18 : 16;
                if ((strategy==Selection::radix)!=(k>=cutoff)) continue;
                Batch batch;
                for (int i=0;i<b;++i) batch.push_back(&queries[i]);
                for (auto engine:{fused.get(),gemm.get()}) {
                    auto hits=engine->run(0,batch);
                    for (int i=0;i<b;++i) {
                        if (int(hits.at(i).size())!=k) throw std::runtime_error("wrong length");
                        for (int j=0;j<k;++j)
                            if (hits[i][j].id!=oracle[i][j].id || hits[i][j].score!=oracle[i][j].score)
                                throw std::runtime_error("oracle mismatch k="+std::to_string(k));
                    }
                    for (int i=0;i<3;++i) engine->run(0,batch);
                }
                for (int round=0;round<3;++round) {
                    std::vector<double> us[2];
                    double total[2]={};
                    // Warm each resident index independently before a timed block.
                    // Interleaving two copies can evict the other index from L2.
                    for (int step=0;step<2*runs;++step) {
                        int path=interleave ? (round+step/2+step%2)%2 : (round+step/runs)%2;
                        auto& engine=path ? gemm : fused;
                        if (!interleave && step%runs==0)
                            for (int i=0;i<5;++i) engine->run(0,batch);
                        auto start=Clock::now();
                        engine->run(0,batch);
                        double elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
                        us[path].push_back(elapsed);
                        total[path]+=elapsed;
                    }
                    for (int path=0;path<2;++path) {
                        std::sort(us[path].begin(),us[path].end());
                        std::cout<<db.size()<<','<<zero.size()<<','<<b<<','<<k<<','
                                 <<(strategy==Selection::radix ? "radix" : "repeated")<<','
                                 <<round<<','<<(path ? "cublas" : "fusion")<<','
                                 <<us[path][(runs-1)/2]<<','<<us[path][(95LL*runs-1)/100]<<','
                                 <<1e6*b*runs/total[path]<<std::endl;
                    }
                }
            }
        }
    }
}

static void tiles(const std::vector<Vector>& db,const std::vector<Vector>& queries,
                  const std::vector<Hits>& oracle,int runs,bool verify) {
    std::cout<<"n,k,batch,block_b,p50_us,p95_us,qps\n";
    for (int k:{10,32,1024}) {
        for (int tile:{0,1,2,4,8,16,32,-1,-2}) {
            if (verify ? tile>0 : tile==-2) continue;
            if (k>10 && tile>8) continue;
            Config cfg;
            cfg.lanes=1;
            cfg.k=k;
            auto engine=cuda_engine(db,cfg,Selection::automatic,
                tile==-1 ? Scoring::cublas : tile==0 ? Scoring::fused : Scoring::tiled,tile<0 ? 0 : tile);
            for (int b:{2,4,8,16,32}) {
                if (tile>b) continue;
                Batch batch;
                for (int i=0;i<b;++i) batch.push_back(&queries[i]);
                auto hits=engine->run(0,batch);
                for (int i=0;i<b;++i) {
                    if (int(hits.at(i).size())!=k) throw std::runtime_error("wrong length");
                    for (int j=0;j<k;++j)
                        if (hits[i][j].id!=oracle[i][j].id || hits[i][j].score!=oracle[i][j].score)
                            throw std::runtime_error("tile oracle mismatch");
                }
                for (int i=0;i<5;++i) engine->run(0,batch);
                std::vector<double> us;
                double total=0;
                for (int i=0;i<runs;++i) {
                    auto start=Clock::now();
                    engine->run(0,batch);
                    us.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
                    total+=us.back();
                }
                std::sort(us.begin(),us.end());
                std::cout<<db.size()<<','<<k<<','<<b<<','<<tile<<','<<us[(runs-1)/2]<<','
                         <<us[(95LL*runs-1)/100]<<','<<1e6*b*runs/total<<std::endl;
            }
        }
    }
}

static void benchmark_cutlass(const std::vector<Vector>& db,const std::vector<Vector>& queries,
                              const std::vector<Hits>& oracle,int runs,int round,int max_batch,bool stress,bool adaptive,bool heldout,bool validate,bool scale) {
    auto index=cuda_index(db);
    struct Variant { Scoring mode; const char* name; };
    std::vector<Variant> modes={{Scoring::fused,"original"},{Scoring::cublas,"cublas"},
        {Scoring::tiled,"multi"},{Scoring::cutlass,"single"},{Scoring::cutlass_dual,"dual"}};
    if (round<0 || max_batch<1 || max_batch>32) throw std::invalid_argument("invalid round or max batch");
    if (validate || scale) modes.push_back({Scoring::adaptive,"adaptive"});
    if (heldout) modes={{Scoring::adaptive,"adaptive"},{Scoring::cublas,"cublas"},{Scoring::cutlass_dual,"dual"}};
    if (adaptive) modes={{Scoring::adaptive,"adaptive"}};
    auto shift=heldout ? round%3 : (round%modes.size())*2%modes.size();
    std::rotate(modes.begin(),modes.begin()+shift,modes.end());
    std::cout<<"n,d,k,batch,mode,runs,p50_us,p95_us,qps\n";
    const std::vector<int> ks_test=validate ? std::vector<int>{10,24,96,256,257,512,1024}
                                           : heldout ? std::vector<int>{10,31,32,33,255,256,257,512,1024}
                                           : std::vector<int>{10,32,128,256,512,1024};
    const std::vector<int> batches=validate ? std::vector<int>{1,3,7,16,29}
                                           : heldout ? std::vector<int>{1,3,7,15,25,31}
                                           : std::vector<int>{1,2,4,8,16,32};
    for (int k:ks_test) {
        if (stress && (k==32 || k==512)) continue;
        Config cfg;
        cfg.lanes=1;
        cfg.k=k;
        for (auto& variant:modes) {
            auto engine=cuda_engine(index,cfg,Selection::automatic,variant.mode);
            for (int b:batches) {
                if (b>max_batch) break;
                Batch batch;
                for (int i=0;i<b;++i) batch.push_back(&queries[i]);
                auto hits=engine->run(0,batch);
                for (int i=0;i<b;++i) {
                    if (int(hits.at(i).size())!=k) throw std::runtime_error("wrong length");
                    for (int j=0;j<k;++j)
                        if (hits[i][j].id!=oracle[i][j].id || hits[i][j].score!=oracle[i][j].score)
                            throw std::runtime_error(std::string(variant.name)+" mismatch k="+std::to_string(k));
                }
                for (int i=0;i<5;++i) engine->run(0,batch);
                std::vector<double> us;
                double total=0;
                for (int i=0;i<runs;++i) {
                    auto start=Clock::now();
                    engine->run(0,batch);
                    us.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
                    total+=us.back();
                }
                std::sort(us.begin(),us.end());
                std::cout<<db.size()<<",128,"<<k<<','<<b<<','<<variant.name<<','<<runs<<','
                         <<us[(runs-1)/2]<<','<<us[(95LL*runs-1)/100]<<','<<1e6*b*runs/total<<std::endl;
            }
        }
    }
}

// Keep exactly one warmed batch inside the Nsight capture range.
static void profile(const std::vector<Vector>& db,const std::vector<Vector>& queries,
                    const std::string& mode,int b,int k) {
    if (b<1 || b>32) throw std::invalid_argument("batch must be 1..32");
    Config cfg;
    cfg.lanes=1;
    cfg.k=k;
    auto scoring=mode=="single" ? Scoring::cutlass : mode=="dual" ? Scoring::cutlass_dual :
                 mode=="cublas" ? Scoring::cublas : mode=="fusion" ? Scoring::fused : Scoring::tiled;
    auto engine=cuda_engine(db,cfg,Selection::automatic,scoring,
                            scoring==Scoring::tiled ? std::stoi(mode) : 0);
    Batch batch;
    for (int i=0;i<b;++i) batch.push_back(&queries[i]);
    for (int i=0;i<5;++i) engine->run(0,batch);
    if (cudaProfilerStart()!=cudaSuccess) throw std::runtime_error("profiler start");
    engine->run(0,batch);
    if (cudaProfilerStop()!=cudaSuccess) throw std::runtime_error("profiler stop");
}

int main(int argc,char** argv) try {
    int n=argc>1 ? std::stoi(argv[1]) : 100000;
    int d=argc>2 ? std::stoi(argv[2]) : 128;
    int runs=argc>3 ? std::stoi(argv[3]) : 100;
    if (n<1024 || n>max_cuda_rows || d<1 || d>2048 || runs<1)
        throw std::invalid_argument("usage: sweep [N>=1024 [D [runs [round|compare|interleave [focus|spot]]]]]");
    std::mt19937 rng(42);
    auto fill=[&](Vector& v) { for (auto& x:v) x=int(rng()%17)-8; };
    std::vector<Vector> db(n,Vector(d)),queries(32,Vector(d));
    for (auto& row:db) fill(row);
    db.back()=db.front();
    if (argc==8 && std::string(argv[4])=="profile") {
        for (auto& q:queries) fill(q);
        profile(db,queries,argv[5],std::stoi(argv[6]),std::stoi(argv[7]));
        return 0;
    }
    std::vector<Hits> oracle;
    bool adaptive=argc>4 && std::string(argv[4])=="adaptive";
    bool heldout=argc>4 && std::string(argv[4])=="heldout";
    bool validate=argc>4 && std::string(argv[4])=="validate";
    bool scale=argc>4 && std::string(argv[4])=="scale";
    bool sweep=scale || validate || heldout || adaptive || (argc>4 && std::string(argv[4])=="cutlass");
    int oracle_count=argc>6 && sweep ? std::stoi(argv[6]) : 32;
    if (oracle_count<1 || oracle_count>32) throw std::invalid_argument("invalid query count");
    for (int i=0;i<oracle_count;++i) fill(queries[i]);
    oracle.resize(oracle_count);
    if (n>2500000) {
        // Bounded per-thread CPU reference scratch for the large-index sweep.
        std::vector<std::future<void>> workers;
        for (int t=0;t<4;++t) workers.push_back(std::async(std::launch::async,[&,t]{
            for (int i=t;i<oracle_count;i+=4)
                oracle[i]=tiled_ip(db,queries[i],1024,65536);
        }));
        for (auto& worker:workers) worker.get();
    } else {
        for (int i=0;i<oracle_count;++i) oracle[i]=exact_ip(db,queries[i],1024);
    }
    if (sweep) {
        if (d!=128) throw std::invalid_argument("CUTLASS requires D=128");
        benchmark_cutlass(db,queries,oracle,runs,argc>5 ? std::stoi(argv[5]) : 0,
                          oracle_count,argc>7 && std::string(argv[7])=="stress",adaptive,heldout,validate,scale);
        return 0;
    }
    if (argc>4 && std::string(argv[4])=="tiles") {
        tiles(db,queries,oracle,runs,argc>5 && std::string(argv[5])=="verify");
        return 0;
    }
    if (argc>4 && (std::string(argv[4])=="compare" || std::string(argv[4])=="interleave")) {
        compare(db,queries,oracle,runs,std::string(argv[4])=="interleave",
                argc>5 && std::string(argv[5])=="spot");
        return 0;
    }
    Vector zero(d);
    std::cout<<"n,d,batch,k,strategy,p50_us,p95_us,qps\n";
    std::vector<Selection> order{Selection::repeated,Selection::radix,Selection::shared_radix};
    int round=argc>4 ? std::stoi(argv[4]) : 0;
    if (round<0) throw std::invalid_argument("negative round");
    std::rotate(order.begin(),order.begin()+round%3,order.end());
    for (int k:ks) {
        if (argc>5 && (k<14 || k>20)) continue;
        for (auto strategy:order) {
            if (strategy==Selection::repeated && k>256) continue;
            Config cfg;
            cfg.lanes=1;
            cfg.k=k;
            auto engine=cuda_engine(db,cfg,strategy,Scoring::fused);
            auto ties=engine->run(0,{&zero}).at(0);
            for (int j=0;j<k;++j)
                if (ties.at(j).id!=std::size_t(j) || ties[j].score!=0)
                    throw std::runtime_error("tie mismatch k="+std::to_string(k));
            for (int b:{1,2,4,8,16,32}) {
                Batch batch;
                for (int i=0;i<b;++i) batch.push_back(&queries[i]);
                auto hits=engine->run(0,batch);
                for (int i=0;i<b;++i) {
                    if (int(hits.at(i).size())!=k) throw std::runtime_error("wrong length");
                    for (int j=0;j<k;++j)
                        if (hits[i][j].id!=oracle[i][j].id || hits[i][j].score!=oracle[i][j].score)
                            throw std::runtime_error("oracle mismatch k="+std::to_string(k));
                }
                for (int i=0;i<5;++i) engine->run(0,batch);
                std::vector<double> us;
                double total=0;
                for (int i=0;i<runs;++i) {
                    auto start=Clock::now();
                    engine->run(0,batch);
                    us.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
                    total+=us.back();
                }
                std::sort(us.begin(),us.end());
                std::cout<<n<<','<<d<<','<<b<<','<<k<<','
                         <<(strategy==Selection::radix ? "radix" : strategy==Selection::shared_radix ? "shared" : "repeated")<<','
                         <<us[(runs-1)/2]<<','<<us[(95LL*runs-1)/100]<<','
                         <<1e6*b*runs/total<<std::endl;
            }
        }
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
