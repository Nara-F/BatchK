#include "cuda_engine.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <climits>
#include <cstdio>
#ifdef BATCHK_CUTLASS
#include <cute/tensor.hpp>
#include <cute/algorithm/gemm.hpp>
#endif
#include <cublas_v2.h>
#include <cub/block/block_radix_sort.cuh>

namespace batchk {
namespace {
constexpr int width=256;
struct Candidate { float score; int row; };

__device__ bool before(Candidate a, Candidate b) {
    return a.score>b.score || (a.score==b.score && a.row<b.row);
}

// One column-major stripe per block. In the final pass, reduce stripe winners.
template<bool merge,bool scored=false>
__global__ void select(const float* matrix, const float* queries, const Candidate* partial,
                       Candidate* output, int n, int dim, int stripes,int k) {
    __shared__ Candidate shared[width];
    int t=threadIdx.x, b=blockIdx.y, row=blockIdx.x*width+t;
    Candidate empty={-CUDART_INF_F,INT_MAX};
    Candidate own=empty;
    if (!merge && row<n) {
        float sum=0;
        if constexpr (scored) sum=matrix[b*n+row];
        else for (int j=0;j<dim;++j)
            sum=fmaf(matrix[std::size_t(j)*n+row],queries[b*dim+j],sum);
        own={sum,row};
    }
    Candidate last={CUDART_INF_F,-1};
    for (int rank=0;rank<k;++rank) {
        Candidate best=own;
        if (merge) {
            for (int j=t;j<stripes*k;j+=width) {
                Candidate v=partial[b*stripes*k+j];
                if (before(last,v) && before(v,best)) best=v;
            }
        }
        shared[t]=best;
        __syncthreads();
        for (int stride=width/2;stride;stride/=2) {
            if (t<stride && before(shared[t+stride],shared[t])) shared[t]=shared[t+stride];
            __syncthreads();
        }
        last=shared[0];
        if (!t) output[(b*gridDim.x+blockIdx.x)*k+rank]=last;
        if (own.row==last.row) own=empty;
        __syncthreads();
    }
}

// D=128. Load each database element once for B queries. All lanes of a
// warp read the same shared query coefficient (broadcast).
template<int B>
__device__ void stage_queries(const float* queries,float* q,int count) {
    int base=blockIdx.x*B;
    for (int i=threadIdx.x;i<B*128;i+=width)
        q[i]=base+i/128<count ? queries[base*128+i] : 0.f;
    __syncthreads();
}

template<int B>
__device__ __forceinline__ void score_rows(const float* matrix,const float* q,
                                            int n,int row,float (&acc)[B]) {
    #pragma unroll
    for (int i=0;i<B;++i) acc[i]=0;
    if (row>=n) return;
    #pragma unroll 4
    for (int d=0;d<128;++d) {
        float x=matrix[d*n+row];
        #pragma unroll
        for (int i=0;i<B;++i) acc[i]=fmaf(x,q[i*128+d],acc[i]);
    }
}

__device__ __forceinline__ unsigned ordered_score(float x) {
    unsigned bits=x==0 ? 0u : __float_as_uint(x);
    return bits ^ ((bits>>31) ? ~0u : 0x80000000u);
}

__device__ __forceinline__ float unpack_score(unsigned ordered) {
    return __uint_as_float(ordered ^ ((ordered>>31) ? 0x80000000u : ~0u));
}

// Each warp selects one query at a time from the 256-row stripe.
template<int B>
__global__ void multi_select(const float* matrix,const float* queries,Candidate* out,
                             int n,int count,int k) {
    __shared__ float q[B*128];
    __shared__ unsigned scores[B][width];
    stage_queries<B>(queries,q,count);
    int t=threadIdx.x,base=blockIdx.y*width,row=base+t;
    float acc[B];
    score_rows(matrix,q,n,row,acc);
    #pragma unroll
    for (int i=0;i<B;++i) scores[i][t]=row<n ? ordered_score(acc[i]) : 0;
    __syncthreads();
    int lane=t%32;
    for (int i=t/32;i<B;i+=width/32) {
        int b=blockIdx.x*B+i;
        if (b>=count) break;
        unsigned local[width/32];
        #pragma unroll
        for (int j=0;j<width/32;++j) local[j]=scores[i][lane+j*32];
        for (int rank=0;rank<k;++rank) {
            unsigned best=0;
            int offset=lane;
            #pragma unroll
            for (int j=0;j<width/32;++j) {
                if (local[j]>best) offset=lane+j*32;
                best=max(best,local[j]);
            }
            unsigned top=__reduce_max_sync(0xffffffff,best);
            int winner=__reduce_min_sync(0xffffffff,best==top ? offset : INT_MAX);
            if (!lane) out[(b*gridDim.y+blockIdx.y)*k+rank]=top ?
                Candidate{unpack_score(top),base+winner} : Candidate{-CUDART_INF_F,INT_MAX};
            #pragma unroll
            for (int j=0;j<width/32;++j)
                if (lane+j*32==winner) local[j]=0;
        }
    }
}

constexpr int tile=width*4;
using Key=unsigned long long;

// Larger keys win. Invert IDs so equal scores prefer the smallest row.
template<bool scored>
__global__ void sort_tiles(const float* matrix,const float* queries,Candidate* out,
                           int n,int dim,int k) {
    using Sort=cub::BlockRadixSort<Key,width,4>;
    __shared__ typename Sort::TempStorage scratch;
    Key keys[4];
    int b=blockIdx.y;
    #pragma unroll
    for (int i=0;i<4;++i) {
        int row=blockIdx.x*tile+threadIdx.x+i*width;
        keys[i]=0;
        if (row<n) {
            float sum=0;
            if constexpr (scored) sum=matrix[b*n+row];
            else for (int j=0;j<dim;++j)
                sum=fmaf(matrix[std::size_t(j)*n+row],queries[b*dim+j],sum);
            unsigned bits=sum==0 ? 0u : __float_as_uint(sum);
            unsigned ordered=bits ^ ((bits>>31) ? ~0u : 0x80000000u);
            keys[i]=(Key(ordered)<<32) | ~unsigned(row);
        }
    }
    Sort(scratch).SortDescendingBlockedToStriped(keys);
    #pragma unroll
    for (int i=0;i<4;++i) {
        int rank=threadIdx.x+i*width;
        if (rank<k) {
            unsigned ordered=keys[i]>>32;
            unsigned bits=ordered ^ ((ordered>>31) ? 0x80000000u : ~0u);
            Candidate v=keys[i] ? Candidate{__uint_as_float(bits),int(~unsigned(keys[i]))}
                                : Candidate{-CUDART_INF_F,INT_MAX};
            out[(b*gridDim.x+blockIdx.x)*k+rank]=v;
        }
    }
}

template<int B>
__global__ void multi_sort(const float* matrix,const float* queries,Candidate* out,
                           int n,int count,int k) {
    using Sort=cub::BlockRadixSort<Key,width,4>;
    __shared__ typename Sort::TempStorage scratch;
    __shared__ float q[B*128];
    stage_queries<B>(queries,q,count);
    float sums[4][B];
    int row0=blockIdx.y*tile+threadIdx.x;
    #pragma unroll
    for (int j=0;j<4;++j) score_rows(matrix,q,n,row0+j*width,sums[j]);
    #pragma unroll
    for (int i=0;i<B;++i) {
        int b=blockIdx.x*B+i;
        if (b>=count) break;
        Key keys[4];
        #pragma unroll
        for (int j=0;j<4;++j) {
            int row=row0+j*width;
            keys[j]=row<n ? (Key(ordered_score(sums[j][i]))<<32) | ~unsigned(row) : 0;
        }
        Sort(scratch).SortDescendingBlockedToStriped(keys);
        #pragma unroll
        for (int j=0;j<4;++j) {
            int rank=threadIdx.x+j*width;
            if (rank<k)
                out[(b*gridDim.y+blockIdx.y)*k+rank]=keys[j] ?
                    Candidate{unpack_score(keys[j]>>32),int(~unsigned(keys[j]))} :
                    Candidate{-CUDART_INF_F,INT_MAX};
        }
        __syncthreads();
    }
}

#ifndef BATCHK_DUAL_STEPS
#define BATCHK_DUAL_STEPS 4
#endif
constexpr int dual_steps=BATCHK_DUAL_STEPS;
static_assert(dual_steps==2 || dual_steps==4 || dual_steps==8);
#ifdef BATCHK_RADIX_ROWS
constexpr int radix_rows=BATCHK_RADIX_ROWS;
constexpr int radix_b=BATCHK_RADIX_B;
static_assert(radix_rows==1 || radix_rows==2 || radix_rows==4);
static_assert(radix_b==2 || radix_b==4 || radix_b==8);
static_assert(radix_rows*radix_b<=16);
#endif
#ifdef BATCHK_CUTLASS
#include "cutlass_topk.hpp"
#endif

int gemm_steps(Scoring mode) {
    return mode==Scoring::cutlass ? 1 : mode==Scoring::cutlass_dual ? dual_steps : 0;
}

int stripe_count(int n,int k,bool radix,int steps) {
#ifdef BATCHK_RADIX_ROWS
    if (steps && k<=width*radix_rows)
        return (n-1)/(steps*width*radix_rows)+1;
#endif
    int size=steps ? steps*(k<=width ? width : tile) : (radix ? tile : width);
    return (n+size-1)/size;
}

// Find the split of the first r elements between two sorted lists.
__global__ void merge_pairs(const Candidate* input,Candidate* output,int lists,int k,bool cache) {
    extern __shared__ Candidate local[];
    int b=blockIdx.y,pair=blockIdx.x;
    const Candidate* left=input+(b*lists+2*pair)*k;
    const Candidate* right=left+k;
    if (cache && 2*pair+1<lists) {
        for (int i=threadIdx.x;i<2*k;i+=blockDim.x) local[i]=left[i];
        __syncthreads();
        left=local;
        right=local+k;
    }
    Candidate* out=output+(b*gridDim.x+pair)*k;
    for (int r=threadIdx.x;r<k;r+=blockDim.x) {
        if (2*pair+1==lists) { out[r]=left[r]; continue; }
        int lo=0,hi=r;
        while (lo<hi) {
            int mid=(lo+hi)/2;
            if (before(left[mid],right[r-mid-1])) lo=mid+1;
            else hi=mid;
        }
        Candidate a=left[lo],c=right[r-lo];
        out[r]=before(a,c) ? a : c;
    }
}

void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T, bool host=false> struct Buffer {
    T* ptr=nullptr;
    explicit Buffer(std::size_t count) {
        if (host) check(cudaMallocHost(&ptr,count*sizeof(T)));
        else check(cudaMalloc(&ptr,count*sizeof(T)));
    }
    Buffer(const Buffer&)=delete;
    ~Buffer() { if (host) cudaFreeHost(ptr); else cudaFree(ptr); }
};
void check(cublasStatus_t status) {
    if (status!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}
struct Lane {
    cublasHandle_t handle{};
    std::unique_ptr<Buffer<float>> scores;
    void enable_gemm(std::size_t count) {
        scores=std::make_unique<Buffer<float>>(count);
        check(cublasCreate(&handle));
        check(cublasSetStream(handle,stream));
        check(cublasSetMathMode(handle,CUBLAS_PEDANTIC_MATH));
    }
    Buffer<float,true> input;
    Buffer<Candidate,true> result;
    Buffer<float> queries;
    Buffer<Candidate> partial, output;
    cudaStream_t stream{};
    cudaEvent_t done{};
    Lane(int batch,int dim,int k,int partial_count,int output_count) :
        input(batch*dim),result(batch*k),queries(batch*dim),
        partial(partial_count),output(output_count) {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        auto err=cudaEventCreateWithFlags(&done,cudaEventDisableTiming|cudaEventBlockingSync);
        if (err!=cudaSuccess) { cudaStreamDestroy(stream); check(err); }
    }
    ~Lane() {
        cudaStreamSynchronize(stream);
        if (handle) cublasDestroy(handle);
        cudaEventDestroy(done);
        cudaStreamDestroy(stream);
    }
};
} // namespace

// Keep one immutable resident index across lane/strategy changes. Transpose
// bounded row chunks so host staging never needs a second complete index.
struct CudaIndex {
    int n,dim;
    Buffer<float> matrix;
    explicit CudaIndex(const std::vector<Vector>& db):
        n(db.size()),dim(db.front().size()),matrix(db.size()*dim) {
        int chunk=std::min(n, (1<<23)/dim);
        std::vector<float> columns(std::size_t(chunk)*dim);
        for (int base=0;base<n;base+=chunk) {
            int rows=std::min(n-base,chunk);
            for (int i=0;i<rows;++i) {
                const auto& row=db[base+i];
                if (int(row.size())!=dim) throw std::invalid_argument("ragged database");
                for (int j=0;j<dim;++j) {
                    if (!std::isfinite(row[j])) throw std::invalid_argument("invalid database");
                    columns[j*chunk+i]=row[j];
                }
            }
            check(cudaMemcpy2D(matrix.ptr+base,std::size_t(n)*sizeof(float),
                               columns.data(),chunk*sizeof(float),rows*sizeof(float),
                               dim,cudaMemcpyHostToDevice));
        }
        check(cudaStreamSynchronize(nullptr));
    }
};

IndexPtr cuda_index(const std::vector<Vector>& db) {
    if (db.size()<10 || db.size()>max_cuda_rows || db.front().empty() || db.front().size()>2048)
        throw std::invalid_argument("expected N=10..16000000 D=1..2048");
    return std::make_shared<CudaIndex>(db);
}

namespace {
class Device final : public Engine {
    bool radix,cache;
    int n,dim,k,block_b;
    Scoring mode;
    Scoring path(int b) const {
        return mode==Scoring::adaptive ? l4_scoring(n,k,b) : mode;
    }
    // Zero here means the original one-query kernel. Overrides are for sweeps.
    int query_group(int b) const {
        if (dim!=128) return 0;
        if (block_b) return block_b;
        if (b==1) return 0;
        if (radix) {
            if (n<=100000 && k>=512 && b<=8) return 0;
            if (b>=24 || (b>=16 && n>100000)) return 8;
            if (b>=12 || (b>=8 && n>100000)) return 4;
            return 2;
        }
        if (b>=24) return 16;
        if (b>=12 && n>100000) return 8;
        return b>=4 ? 4 : 2;
    }
    template<int B>
    void launch_multi(Lane& s,int b,int stripes) {
        // Adjacent blocks consume the same row stripe for different query
        // groups, making L2 reuse possible even when the index exceeds L2.
        dim3 grid((b+B-1)/B,stripes);
        if (radix) {
            if constexpr (B<=8)
                multi_sort<B><<<grid,width,0,s.stream>>>(matrix.ptr,s.queries.ptr,s.partial.ptr,n,b,k);
            else throw std::invalid_argument("radix block_b exceeds 8");
        } else {
            multi_select<B><<<grid,width,0,s.stream>>>(matrix.ptr,s.queries.ptr,s.partial.ptr,n,b,k);
        }
    }
    std::size_t capacity;
    IndexPtr index;
    const Buffer<float>& matrix;
    std::vector<std::unique_ptr<Lane>> lanes;
public:
    Device(IndexPtr data, Config cfg,bool use_radix,bool use_cache,Scoring scoring,int requested):
        radix(use_radix),cache(use_cache),
        n(data->n),dim(data->dim),k(cfg.k),block_b(requested),mode(scoring),
        capacity(cfg.batch),index(std::move(data)),matrix(index->matrix) {
        // A smaller batch can need more lists than the maximum batch.
        // Size one shared scratch pair per lane across all reachable paths.
        int partial=0,output=0,gemm_batch=0;
        for (int b=1;b<=int(capacity);++b) {
            auto selected=path(b);
            int steps=gemm_steps(selected);
            int lists=stripe_count(n,k,radix,steps);
            partial=std::max(partial,b*k*lists);
            output=std::max(output,b*k*((radix || steps) ? (lists+1)/2 : 1));
            if (selected==Scoring::cublas) gemm_batch=b;
        }
        // The resident index has already been deducted from free memory.
        // Library workspaces and concurrent allocations can still cause OOM.
        const auto candidates=(std::size_t(partial)+output)*sizeof(Candidate);
        const auto scores=std::size_t(gemm_batch)*n*sizeof(float);
        const auto per_lane=candidates+scores+capacity*dim*sizeof(float);
        std::size_t available,total;
        check(cudaMemGetInfo(&available,&total));
        if (per_lane>available/cfg.lanes)
            throw std::runtime_error("insufficient GPU memory (bytes): resident index="+
                std::to_string(std::size_t(n)*dim*sizeof(float))+
                " candidates/lane="+std::to_string(candidates)+
                " scores/lane="+std::to_string(scores)+
                " all lanes including queries="+std::to_string(per_lane*cfg.lanes)+
                " free="+std::to_string(available));
        for (std::size_t i=0;i<cfg.lanes;++i) {
            lanes.emplace_back(std::make_unique<Lane>(cfg.batch,dim,k,partial,output));
            if (gemm_batch) lanes.back()->enable_gemm(std::size_t(gemm_batch)*n);
        }
    }
    std::size_t dimension() const override { return dim; }
    std::vector<Hits> run(std::size_t lane, const Batch& batch) override {
        if (batch.empty() || batch.size()>capacity) throw std::invalid_argument("invalid batch");
        Lane& s=*lanes.at(lane);
        for (std::size_t i=0;i<batch.size();++i) {
            if (!batch[i] || batch[i]->size()!=dimension()) throw std::invalid_argument("invalid query");
            std::copy(batch[i]->begin(),batch[i]->end(),s.input.ptr+i*dim);
        }
        int b=batch.size();
        auto selected=path(b);
        bool gemm=selected==Scoring::cublas;
        int steps=gemm_steps(selected);
        int stripes=stripe_count(n,k,radix,steps);
        try {
            check(cudaMemcpyAsync(s.queries.ptr,s.input.ptr,b*dim*sizeof(float),cudaMemcpyHostToDevice,s.stream));
            // Column-major [N,D] x [D,B] produces a contiguous score list per query.
            if (gemm) {
                const float alpha=1, beta=0;
                check(cublasGemmEx(s.handle,CUBLAS_OP_N,CUBLAS_OP_N,n,b,dim,
                    &alpha,matrix.ptr,CUDA_R_32F,n,s.queries.ptr,CUDA_R_32F,dim,
                    &beta,s.scores->ptr,CUDA_R_32F,n,CUBLAS_COMPUTE_32F_PEDANTIC,
                    CUBLAS_GEMM_DEFAULT));
            }
            int group=selected==Scoring::tiled ? query_group(b) : 0;
            switch (group) {
            case 0: break;
            case 1: launch_multi<1>(s,b,stripes); break;
            case 2: launch_multi<2>(s,b,stripes); break;
            case 4: launch_multi<4>(s,b,stripes); break;
            case 8: launch_multi<8>(s,b,stripes); break;
            case 16: launch_multi<16>(s,b,stripes); break;
            case 32: launch_multi<32>(s,b,stripes); break;
            }
            Candidate* winners=s.output.ptr;
            if (radix || steps) {
                winners=s.partial.ptr;
                Candidate* next=s.output.ptr;
#ifdef BATCHK_CUTLASS
                if (steps==1)
                    launch_cutlass<1>(s.stream,matrix.ptr,s.queries.ptr,winners,n,b,k,stripes);
                else if (steps==dual_steps)
                    launch_cutlass<dual_steps>(s.stream,matrix.ptr,s.queries.ptr,winners,n,b,k,stripes);
                else
#endif
                if (gemm)
                    sort_tiles<true><<<dim3(stripes,b),width,0,s.stream>>>
                        (s.scores->ptr,nullptr,winners,n,dim,k);
                else if (!group)
                    sort_tiles<false><<<dim3(stripes,b),width,0,s.stream>>>
                        (matrix.ptr,s.queries.ptr,winners,n,dim,k);
                check(cudaGetLastError());
#if defined(BATCHK_PHASE_CLOCKS) && defined(BATCHK_CUTLASS)
                if (steps && k>width) {
                    unsigned long long clocks[3]{};
                    check(cudaStreamSynchronize(s.stream));
                    check(cudaMemcpyFromSymbol(clocks,phase_cycles,sizeof(clocks)));
                    std::fprintf(stderr,"%d,%d,%llu,%llu,%llu\n",steps,k,clocks[0],clocks[1],clocks[2]);
                    unsigned long long zero[3]{};
                    check(cudaMemcpyToSymbol(phase_cycles,zero,sizeof(zero)));
                }
#endif
                for (int lists=stripes;lists>1;lists=(lists+1)/2) {
                    merge_pairs<<<dim3((lists+1)/2,b),std::min(width,((k+31)/32)*32),cache ? 2*k*sizeof(Candidate) : 0,s.stream>>>
                        (winners,next,lists,k,cache);
                    check(cudaGetLastError());
                    std::swap(winners,next);
                }
            } else {
                if (gemm)
                    select<false,true><<<dim3(stripes,b),width,0,s.stream>>>
                        (s.scores->ptr,nullptr,nullptr,s.partial.ptr,n,dim,stripes,k);
                else if (!group)
                    select<false><<<dim3(stripes,b),width,0,s.stream>>>
                        (matrix.ptr,s.queries.ptr,nullptr,s.partial.ptr,n,dim,stripes,k);
                check(cudaGetLastError());
                select<true><<<dim3(1,b),width,0,s.stream>>>
                    (nullptr,nullptr,s.partial.ptr,s.output.ptr,n,dim,stripes,k);
                check(cudaGetLastError());
            }
            check(cudaMemcpyAsync(s.result.ptr,winners,b*k*sizeof(Candidate),cudaMemcpyDeviceToHost,s.stream));
            check(cudaEventRecord(s.done,s.stream));
            check(cudaEventSynchronize(s.done));
        } catch (...) {
            cudaStreamSynchronize(s.stream);
            throw;
        }
        std::vector<Hits> hits(b);
        for (int i=0;i<b*k;++i) {
            auto v=s.result.ptr[i];
            if (v.row>=n || !std::isfinite(v.score)) throw std::runtime_error("invalid CUDA score");
            hits[i/k].push_back({v.score,std::size_t(v.row)});
        }
        return hits;
    }
};
}
std::unique_ptr<Engine> cuda_engine(const std::vector<Vector>& db, Config cfg, Selection strategy, Scoring scoring,int block_b) {
    return cuda_engine(cuda_index(db),cfg,strategy,scoring,block_b);
}
std::unique_ptr<Engine> cuda_engine(IndexPtr index, Config cfg, Selection strategy, Scoring scoring,int block_b) {
    int k=cfg.k;
    if (k<10 || k>1024 || (strategy==Selection::repeated && k>width))
        throw std::invalid_argument("expected k=10..1024 (repeated up to 256)");
    if (!index || index->n<k || !cfg.lanes || cfg.lanes>16 || !cfg.batch || cfg.batch>32)
        throw std::invalid_argument("expected N=k..16000000 D=1..2048 lanes=1..16 batch=1..32");
    if (gemm_steps(scoring) || scoring==Scoring::adaptive) {
#ifndef BATCHK_CUTLASS
        throw std::invalid_argument("build with CUTLASS_HOME to enable fused GEMM");
#endif
        if (index->dim!=128 || strategy!=Selection::automatic)
            throw std::invalid_argument("CUTLASS requires D=128 and automatic selection");
    }
    bool radix=gemm_steps(scoring) || strategy==Selection::shared_radix || strategy==Selection::radix || (strategy==Selection::automatic && k>10);
    if (block_b && scoring!=Scoring::tiled) throw std::invalid_argument("block_b requires tiled scoring");
    if (block_b<0 || block_b>(radix ? 8 : 32) || (block_b & (block_b-1)))
        throw std::invalid_argument("invalid block_b");
    return std::make_unique<Device>(std::move(index),cfg,radix,strategy==Selection::shared_radix,scoring,block_b);
}
}
