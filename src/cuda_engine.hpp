#pragma once
#include "runtime.hpp"
namespace batchk {
// The narrowest grid stripe is 256 rows. grid.y is limited to 65535.
inline constexpr int max_cuda_rows=16000000;
struct CudaIndex;
using IndexPtr=std::shared_ptr<const CudaIndex>;
IndexPtr cuda_index(const std::vector<Vector>& db);
enum class Scoring { fused, cublas, tiled, cutlass, cutlass_dual, adaptive };
// L4 / D=128 heuristic. Only the sampled sizes are measured; the branch
// boundaries are conservative interpolations, not hardware limits.
inline Scoring l4_scoring(int n,int k,int batch) {
    if (k==10)
        return n<500000 || batch>=24 ? Scoring::tiled : Scoring::cutlass_dual;
    if (n<=50000)
        return k>256 ? Scoring::cublas : Scoring::cutlass;
    if (n<=100000) {
        if (k>256 && batch<=4) return Scoring::tiled;
        if ((k>256 && batch>=24) || (k<=32 && batch<=4)) return Scoring::cutlass;
    }
    return Scoring::cutlass_dual;
}
enum class Selection { automatic, repeated, radix, shared_radix };
std::unique_ptr<Engine> cuda_engine(IndexPtr index, Config config,
                                    Selection strategy = Selection::automatic,
                                    Scoring scoring = Scoring::tiled, int block_b = 0);
std::unique_ptr<Engine> cuda_engine(const std::vector<Vector>& db, Config config,
                                    Selection strategy = Selection::automatic,
                                    Scoring scoring = Scoring::tiled, int block_b = 0);
}
