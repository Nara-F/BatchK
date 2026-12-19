#include "cuda_engine.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <climits>

namespace batchk {
namespace {
constexpr int width=256, k=10;
struct Candidate { float score; int row; };

__device__ bool before(Candidate a, Candidate b) {
    return a.score>b.score || (a.score==b.score && a.row<b.row);
}

// One column-major stripe per block. In the final pass, reduce stripe winners.
template<bool merge>
__global__ void select(const float* matrix, const float* queries, const Candidate* partial,
                       Candidate* output, int n, int dim, int stripes) {
    __shared__ Candidate shared[width];
    int t=threadIdx.x, b=blockIdx.y, row=blockIdx.x*width+t;
    Candidate empty={-CUDART_INF_F,INT_MAX};
    Candidate own=empty;
    if (!merge && row<n) {
        float sum=0;
        for (int j=0;j<dim;++j)
            sum=fmaf(matrix[j*n+row],queries[b*dim+j],sum);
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
struct Lane {
    Buffer<float,true> input;
    Buffer<Candidate,true> result;
    Buffer<float> queries;
    Buffer<Candidate> partial, output;
    cudaStream_t stream{};
    cudaEvent_t done{};
    Lane(int batch,int dim,int stripes) :
        input(batch*dim),result(batch*k),queries(batch*dim),
        partial(batch*stripes*k),output(batch*k) {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        auto err=cudaEventCreateWithFlags(&done,cudaEventDisableTiming|cudaEventBlockingSync);
        if (err!=cudaSuccess) { cudaStreamDestroy(stream); check(err); }
    }
    ~Lane() {
        cudaStreamSynchronize(stream);
        cudaEventDestroy(done);
        cudaStreamDestroy(stream);
    }
};
class Device final : public Engine {
    int n,dim,stripes;
    std::size_t capacity;
    Buffer<float> matrix;
    std::vector<std::unique_ptr<Lane>> lanes;
public:
    Device(const std::vector<Vector>& db, Config cfg):
        n(db.size()),dim(db.front().size()),stripes((n+width-1)/width),
        capacity(cfg.batch),matrix(db.size()*dim) {
        std::vector<float> columns(db.size()*dim);
        for (int i=0;i<n;++i) {
            if (db[i].size()!=dimension()) throw std::invalid_argument("ragged database");
            for (int j=0;j<dim;++j) {
                if (!std::isfinite(db[i][j])) throw std::invalid_argument("invalid database");
                columns[j*n+i]=db[i][j];
            }
        }
        check(cudaMemcpy(matrix.ptr,columns.data(),columns.size()*sizeof(float),cudaMemcpyHostToDevice));
        check(cudaStreamSynchronize(nullptr));
        for (std::size_t i=0;i<cfg.lanes;++i)
            lanes.emplace_back(std::make_unique<Lane>(cfg.batch,dim,stripes));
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
        try {
            check(cudaMemcpyAsync(s.queries.ptr,s.input.ptr,b*dim*sizeof(float),cudaMemcpyHostToDevice,s.stream));
            select<false><<<dim3(stripes,b),width,0,s.stream>>>
                (matrix.ptr,s.queries.ptr,nullptr,s.partial.ptr,n,dim,stripes);
            check(cudaGetLastError());
            select<true><<<dim3(1,b),width,0,s.stream>>>
                (nullptr,nullptr,s.partial.ptr,s.output.ptr,n,dim,stripes);
            check(cudaGetLastError());
            check(cudaMemcpyAsync(s.result.ptr,s.output.ptr,b*k*sizeof(Candidate),cudaMemcpyDeviceToHost,s.stream));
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
std::unique_ptr<Engine> cuda_engine(const std::vector<Vector>& db, Config cfg) {
    if (db.size()<k || db.size()>1000000 || db.front().empty() ||
        db.front().size()>2048 || !cfg.lanes || cfg.lanes>16 || !cfg.batch || cfg.batch>32)
        throw std::invalid_argument("expected N=10..1000000 D=1..2048 lanes=1..16 batch=1..32");
    return std::make_unique<Device>(db,cfg);
}
}
