#include "topk.hpp"
#include <iostream>
#include <random>
using namespace batchk;
template<class Fn> void rejects(Fn f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid input accepted");
}
int main() {
    auto r = exact_ip({{1,1},{-2,5},{1,1},{2,-3}},{1,1},3);
    if (r.size()!=3 || r[0].id!=1 || r[0].score!=3 || r[1].id!=0 || r[2].id!=2) return 1;
    if (exact_ip({{-2},{-1}},{3},1)[0].score!=-3) return 2;
    rejects([]{exact_ip({{1}}, {1}, 2);});
    rejects([]{exact_ip({{1}}, {1}, 0);});
    rejects([]{exact_ip({{}}, {}, 1);});
    rejects([]{exact_ip({{1}}, {1,2}, 1);});
    rejects([]{exact_ip({{NAN}}, {1}, 1);});
    rejects([]{exact_ip({{1}}, {INFINITY}, 1);});
    rejects([]{tiled_ip({{1}}, {1}, 1, 0);});
    rejects([]{tiled_ip({{1},{NAN}}, {1}, 1, 1);});
    rejects([]{tiled_ip({{1}}, {}, 1, 1);});
    rejects([]{tiled_ip({{1}}, {1}, 2, 1);});
    std::mt19937 rng(8401);
    for (int run=0; run<100; ++run) {
        std::vector<Vector> db(37,Vector(7));
        std::vector<std::pair<int,int>> ref;
        for (int i=0; i<37; ++i) {
            int sum=0;
            for (float& v : db[i]) {v=static_cast<int>(rng()%21)-10;sum+=static_cast<int>(v);}
            ref.emplace_back(-sum,i);
        }
        std::sort(ref.begin(),ref.end());
        std::size_t k=1+rng()%37;
        auto out=exact_ip(db,Vector(7,1),k);
        for (auto count : {k, db.size()}) {
            auto expected = exact_ip(db, Vector(7,1), count);
            for (auto block : {1,3,16,37,50}) {
                auto hits = tiled_ip(db, Vector(7,1), count, block);
                if (hits.size()!=count) return 5;
                for (std::size_t j=0;j<count;++j)
                    if (hits[j].id!=expected[j].id || hits[j].score!=expected[j].score) return 6;
            }
        }
        if(out.size()!=k) return 3;
        for(std::size_t j=0;j<k;++j)
            if(out[j].id!=static_cast<std::size_t>(ref[j].second)||out[j].score!=-ref[j].first) return 4;
    }
    std::cout << "PASS: exact inner product reference (100 randomized cases plus edge cases)\n";
}
