#include "topk.hpp"
#include <iomanip>
#include <iostream>
int main() try {
    long long n,d,k,block;
    if (!(std::cin >> n >> d >> k >> block) || n<=0 || d<=0 || k<=0 || k>n || block<=0)
        throw std::invalid_argument("expected N D K block with positive sizes and K <= N");
    auto read = [d]() {
        batchk::Vector row(d);
        for (auto& value : row)
            if (!(std::cin >> value)) throw std::invalid_argument("missing or invalid value");
        return row;
    };
    auto query = read();
    std::vector<batchk::Vector> db;
    while (n--) db.push_back(read());
    for (auto hit : batchk::tiled_ip(db, query, k, block))
        std::cout << hit.id << ' ' << std::setprecision(17) << hit.score << '\n';
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
