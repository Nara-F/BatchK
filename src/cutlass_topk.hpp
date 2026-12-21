// Included inside cuda_engine.cu's implementation namespace when CUTLASS is enabled.
// One SIMT register tile per thread. D is reduced in order, without TF32.
template<int Rows,int B>
__device__ __forceinline__ auto fragment_gemm(const float* matrix,const float* q,
                                                int n,int first) {
    using namespace cute;
    auto c=make_tensor<float>(make_shape(Int<Rows>{},Int<B>{}));
    clear(c);
    #pragma unroll 1
    for (int d=0;d<128;d+=4) {
        auto a=make_tensor<float>(make_shape(Int<Rows>{},_4{}));
        auto b=make_tensor<float>(make_shape(Int<B>{},_4{}));
        #pragma unroll
        for (int j=0;j<4;++j) {
            #pragma unroll
            for (int r=0;r<Rows;++r) {
                int row=first+r*width;
                a(r,j)=row<n ? matrix[(d+j)*n+row] : 0.f;
            }
            #pragma unroll
            for (int i=0;i<B;++i) b(i,j)=q[i*128+d+j];
        }
        cute::gemm(a,b,c);
    }
    return c;
}

// One thread per output rank (or several striped ranks). Read the entire
// previous prefix before overwriting it. Zero keys are padding.
template<int Rows>
__device__ __forceinline__ void fold_prefix(Key* best,const Key* incoming,int k) {
    Key values[Rows];
    #pragma unroll
    for (int j=0;j<Rows;++j) {
        int rank=threadIdx.x+j*width;
        if (rank<k) {
            int lo=0,hi=rank;
            while (lo<hi) {
                int mid=(lo+hi)/2;
                if (best[mid]>incoming[rank-mid-1]) lo=mid+1;
                else hi=mid;
            }
            values[j]=max(best[lo],incoming[rank-lo]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j=0;j<Rows;++j) {
        int rank=threadIdx.x+j*width;
        if (rank<k) best[rank]=values[j];
    }
    __syncthreads();
}

#ifdef BATCHK_PHASE_CLOCKS
// Diagnostic build only. Sum elapsed cycles over CTAs, including stalls.
// These counters cannot be converted to wall time by adding across SMs.
__device__ unsigned long long phase_cycles[3];
#endif

template<int Rows,int B,int Steps>
__global__ void cutlass_topk(const float* matrix,const float* queries,Candidate* out,
                            int n,int count,int k) {
    constexpr int rows=Rows*width;
    using Sort=cub::BlockRadixSort<Key,width,Rows>;
    __shared__ union {
        typename Sort::TempStorage sort;
        Key incoming[rows];
    } work;
    __shared__ Key best[Steps==1 ? 1 : B*rows];
    __shared__ float q[B*128];
    stage_queries<B>(queries,q,count);
    int start=blockIdx.y*Steps*rows;
    #pragma unroll 1
    for (int step=0;step<Steps;++step) {
        int first=start+step*rows+threadIdx.x;
        if (start+step*rows>=n) break;
#ifdef BATCHK_PHASE_CLOCKS
        __syncthreads();
        auto begin=clock64();
#endif
        auto acc=fragment_gemm<Rows,B>(matrix,q,n,first);
#ifdef BATCHK_PHASE_CLOCKS
        // Keep the compiler from sinking accumulator instructions past the clock.
        #pragma unroll
        for (int x=0;x<Rows;++x)
            #pragma unroll
            for (int y=0;y<B;++y) asm volatile("" :: "f"(acc(x,y)));
        __syncthreads();
        auto scored=clock64();
#endif
        // Custom epilogue: the accumulator never becomes a global score matrix.
        #pragma unroll
        for (int i=0;i<B;++i) {
            int b=blockIdx.x*B+i;
            if (b>=count) break;
            Key keys[Rows];
            #pragma unroll
            for (int j=0;j<Rows;++j) {
                int row=first+j*width;
                keys[j]=row<n ? (Key(ordered_score(acc(j,i)))<<32) | ~unsigned(row) : 0;
            }
            Sort(work.sort).SortDescendingBlockedToStriped(keys);
            __syncthreads();
            #pragma unroll
            for (int j=0;j<Rows;++j) {
                int rank=threadIdx.x+j*width;
                if (rank>=k) continue;
                if constexpr (Steps==1) {
                    out[(b*gridDim.y+blockIdx.y)*k+rank]=keys[j] ?
                        Candidate{unpack_score(keys[j]>>32),int(~unsigned(keys[j]))} :
                        Candidate{-CUDART_INF_F,INT_MAX};
                } else {
                    if (!step) best[i*k+rank]=keys[j];
                    else work.incoming[rank]=keys[j];
                }
            }
            if constexpr (Steps>1) {
                __syncthreads();
                if (step) fold_prefix<Rows>(best+i*k,work.incoming,k);
            }
        }
#ifdef BATCHK_PHASE_CLOCKS
        __syncthreads();
        auto selected=clock64();
        if (!threadIdx.x) {
            atomicAdd(phase_cycles,scored-begin);
            atomicAdd(phase_cycles+1,selected-scored);
            atomicAdd(phase_cycles+2,1ULL);
        }
#endif
    }
    if constexpr (Steps>1) {
        for (int j=threadIdx.x;j<B*k;j+=width) {
            int b=blockIdx.x*B+j/k;
            if (b>=count) break;
            Key key=best[j];
            out[(b*gridDim.y+blockIdx.y)*k+j%k]=key ?
                Candidate{unpack_score(key>>32),int(~unsigned(key))} :
                Candidate{-CUDART_INF_F,INT_MAX};
        }
    }
}

// Each lane owns ranks lane + 32*j. A bitonic step with distance >=32
// exchanges registers locally, smaller distances exchange lanes.
template<int Size,int Distance>
__device__ __forceinline__ void warp_merge(Key (&x)[8]) {
    int lane=threadIdx.x%32;
    #pragma unroll
    for (int j=0;j<8;++j) {
        int rank=32*j+lane;
        if constexpr (Distance>=32) {
            constexpr int delta=Distance/32;
            if ((j & delta)==0) {
                Key a=x[j],b=x[j^delta];
                bool down=(rank&Size)==0;
                x[j]=down ? max(a,b) : min(a,b);
                x[j^delta]=down ? min(a,b) : max(a,b);
            }
        } else {
            Key other=__shfl_xor_sync(0xffffffff,x[j],Distance);
            bool high=((rank&Size)==0)==((rank&Distance)==0);
            x[j]=high ? max(x[j],other) : min(x[j],other);
        }
    }
    if constexpr (Distance>1) warp_merge<Size,Distance/2>(x);
}

template<int Size=2>
__device__ __forceinline__ void warp_sort(Key (&x)[8]) {
    warp_merge<Size,Size/2>(x);
    if constexpr (Size<256) warp_sort<Size*2>(x);
}

__device__ __forceinline__ Candidate decode_winner(Key key) {
    return key ? Candidate{unpack_score(key>>32),int(~unsigned(key))} :
                 Candidate{-CUDART_INF_F,INT_MAX};
}

// Eight independent query warps. For k<=32 each lane holds at most one
// carried winner in addition to its eight new scores.
template<int Steps,bool Small>
__global__ void cutlass_warp(const float* matrix,const float* queries,Candidate* out,
                            int n,int count,int k) {
    __shared__ float q[8*128];
    __shared__ unsigned scores[8][width];
    stage_queries<8>(queries,q,count);
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int b=blockIdx.x*8+warp;
    Key carry=0,sorted[8]={};
    #pragma unroll 1
    for (int step=0;step<Steps;++step) {
        int start=(blockIdx.y*Steps+step)*width;
        if (start>=n) break;
        int row=start+threadIdx.x;
        auto acc=fragment_gemm<1,8>(matrix,q,n,row);
        #pragma unroll
        for (int i=0;i<8;++i) scores[i][threadIdx.x]=row<n ? ordered_score(acc(0,i)) : 0;
        __syncthreads();
        unsigned local[8];
        #pragma unroll
        for (int j=0;j<8;++j) local[j]=scores[warp][lane+j*32];
        __syncthreads();
        if (b>=count) continue;
        if constexpr (Small) {
            Key next=0;
            for (int rank=0;rank<k;++rank) {
                unsigned best=carry>>32;
                int index=carry ? int(~unsigned(carry)) : INT_MAX;
                #pragma unroll
                for (int j=0;j<8;++j) {
                    if (local[j]>best) index=start+lane+j*32;
                    best=max(best,local[j]);
                }
                unsigned top=__reduce_max_sync(0xffffffff,best);
                int id=__reduce_min_sync(0xffffffff,top==best ? index : INT_MAX);
                if (lane==rank && top) next=(Key(top)<<32)|~unsigned(id);
                if (carry && int(~unsigned(carry))==id) carry=0;
                #pragma unroll
                for (int j=0;j<8;++j) if (start+lane+j*32==id) local[j]=0;
            }
            carry=next;
        } else {
            Key incoming[8];
            #pragma unroll
            for (int j=0;j<8;++j)
                incoming[j]=local[j] ? (Key(local[j])<<32)|~unsigned(start+lane+j*32) : 0;
            warp_sort(incoming);
            if (step) {
                // Pair the old descending prefix with the new ascending
                // list, keep the larger half and restore descending order.
                #pragma unroll
                for (int j=0;j<8;++j)
                    sorted[j]=max(sorted[j],__shfl_xor_sync(0xffffffff,incoming[7-j],31));
                warp_merge<256,128>(sorted);
            } else {
                #pragma unroll
                for (int j=0;j<8;++j) sorted[j]=incoming[j];
            }
            #pragma unroll
            for (int j=0;j<8;++j) if (lane+j*32>=k) sorted[j]=0;
        }
    }
    if (b>=count) return;
    int offset=(b*gridDim.y+blockIdx.y)*k;
    if constexpr (Small) {
        if (lane<k) out[offset+lane]=decode_winner(carry);
    } else {
        #pragma unroll
        for (int j=0;j<8;++j)
            if (lane+j*32<k) out[offset+lane+j*32]=decode_winner(sorted[j]);
    }
}

template<int Steps>
void launch_cutlass(cudaStream_t stream,const float* matrix,const float* queries,
                    Candidate* out,int n,int b,int k,int stripes) {
#ifdef BATCHK_RADIX_ROWS
    if (k<=width*radix_rows) {
        cutlass_topk<radix_rows,radix_b,Steps>
            <<<dim3((b+radix_b-1)/radix_b,stripes),width,0,stream>>>
            (matrix,queries,out,n,b,k);
        return;
    }
#endif
    if (k<=32)
        cutlass_warp<Steps,true><<<dim3((b+7)/8,stripes),width,0,stream>>>
            (matrix,queries,out,n,b,k);
    else if (k<=width)
        cutlass_warp<Steps,false><<<dim3((b+7)/8,stripes),width,0,stream>>>
            (matrix,queries,out,n,b,k);
    else
        cutlass_topk<4,4,Steps><<<dim3((b+3)/4,stripes),width,0,stream>>>
            (matrix,queries,out,n,b,k);
}
