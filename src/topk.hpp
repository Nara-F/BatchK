#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace batchk {
using Vector = std::vector<float>;
struct Hit { double score; std::size_t id; };
inline bool better(Hit a, Hit b) {
    return a.score == b.score ? a.id < b.id : a.score > b.score;
}
inline double dot(const Vector& row, const Vector& query) {
    if (query.empty() || row.size() != query.size())
        throw std::invalid_argument("dimension mismatch");
    double score = 0;
    for (std::size_t j = 0; j < row.size(); ++j) {
        if (!std::isfinite(row[j]) || !std::isfinite(query[j]))
            throw std::invalid_argument("invalid vector");
        score += static_cast<double>(query[j]) * row[j];
    }
    return score;
}
// Exhaustive correctness oracle. Scores accumulate in double; ties use row ID.
inline std::vector<Hit> exact_ip(const std::vector<Vector>& db, const Vector& query,
                                 std::size_t k) {
    if (query.empty() || !k || k > db.size())
        throw std::invalid_argument("invalid dimension or k");
    for (auto v : query)
        if (!std::isfinite(v)) throw std::invalid_argument("invalid query");
    std::vector<Hit> hits;
    hits.reserve(db.size());
    for (std::size_t i = 0; i < db.size(); ++i) {
        hits.push_back({dot(db[i], query),i});
    }
    std::partial_sort(hits.begin(), hits.begin()+k, hits.end(), better);
    hits.resize(k);
    return hits;
}

inline std::vector<Hit> tiled_ip(const std::vector<Vector>& db, const Vector& query,
                                 std::size_t k, std::size_t block) {
    if (!block || !k || k > db.size()) throw std::invalid_argument("invalid block or k");
    std::vector<Hit> best, tile, merged;
    for (std::size_t start = 0; start < db.size();) {
        auto count = std::min(block, db.size() - start);
        tile.clear();
        for (std::size_t i = start; i < start + count; ++i)
            tile.push_back({dot(db[i], query), i});
        auto keep = std::min(k, count);
        std::partial_sort(tile.begin(), tile.begin()+keep, tile.end(), better);
        merged.resize(best.size()+keep);
        std::merge(best.begin(), best.end(), tile.begin(), tile.begin()+keep,
                   merged.begin(), better);
        merged.resize(std::min(k, merged.size()));
        best.swap(merged);
        start += count;
    }
    return best;
}
}
