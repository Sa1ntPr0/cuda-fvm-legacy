extern "C" {
__device__ __forceinline__ unsigned f32_to_ord(float x){
    unsigned u = __float_as_uint(x);
    unsigned s = u >> 31;
    return u ^ (s ? 0xFFFFFFFFu : 0x80000000u);
}
__device__ __forceinline__ unsigned long long pack_min(float v, int idx){
    return ( (unsigned long long)f32_to_ord(v) << 32 ) | unsigned(idx >= 0 ? idx : 0u);
}
__device__ __forceinline__ unsigned long long pack_max(float v, int idx){
    unsigned inv = ~ (unsigned)(idx >= 0 ? idx : 0u);
    return ( (unsigned long long)f32_to_ord(v) << 32 ) | inv;
}
__device__ __forceinline__ float FLT_POS_MAX(){ return __int_as_float(0x7f7fffff); }
__device__ __forceinline__ float FLT_NEG_MAX(){ return -__int_as_float(0x7f7fffff); }

__global__ void minmax_arg_init(unsigned long long* __restrict__ min_pack, unsigned long long* __restrict__ max_pack, float* __restrict__ min, float* __restrict__ max, int* __restrict__ argmin, int* __restrict__ argmax){
    if (threadIdx.x == 0 && blockIdx.x == 0){
        *min_pack = pack_min(FLT_POS_MAX(), 0);
        *max_pack = pack_max(FLT_NEG_MAX(), 0);

        *min = FLT_POS_MAX();
        *max = FLT_NEG_MAX();
        *argmin = -1;
        *argmax = -1;
    }
}

__global__ void minmax_arg_kernel(const float* __restrict__ a, unsigned n, unsigned long long* __restrict__ min_pack, unsigned long long* __restrict__ max_pack){
    int lane = threadIdx.x & (warpSize - 1);
    int warp = threadIdx.x / warpSize;
    int lanes = min(warpSize, blockDim.x - warp*warpSize);
    unsigned mask = (lanes == warpSize) ? 0xFFFFFFFFu : ((1u << lanes) - 1u);

    unsigned index  = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned stride = blockDim.x * gridDim.x;
    float temp_min = FLT_POS_MAX();
    float temp_max = FLT_NEG_MAX();
    int temp_argmin = -1;
    int temp_argmax = -1;

    for (unsigned i = index; i < n; i += stride){
        float val = a[i];
        if (val < temp_min) {
            temp_min = val;
            temp_argmin = int(i);
        }
        if (val > temp_max) {
            temp_max = val;
            temp_argmax = int(i);
        }
    }

    for (int off = warpSize>>1; off > 0; off >>= 1){
        float val = __shfl_down_sync(mask, temp_min, off);
        int arg = __shfl_down_sync(mask, temp_argmin, off);
        if ((val < temp_min || (val == temp_min && arg < temp_argmin)) && lane+off<lanes){
            temp_min = val;
            temp_argmin = arg;
        }
    }

    for (int off = warpSize>>1; off > 0; off >>= 1){
        float val = __shfl_down_sync(mask, temp_max, off);
        int arg = __shfl_down_sync(mask, temp_argmax, off);
        if ((val > temp_max || (val == temp_max && arg < temp_argmax)) && lane+off<lanes){
            temp_max = val;
            temp_argmax = arg;
        }
    }

    __shared__ float shared_warp_min[32];
    __shared__ float shared_warp_max[32];
    __shared__ int shared_warp_argmin[32];
    __shared__ int shared_warp_argmax[32];

    if (lane == 0){
        shared_warp_min[warp] = temp_min;
        shared_warp_argmin[warp] = temp_argmin;
        shared_warp_max[warp] = temp_max;
        shared_warp_argmax[warp] = temp_argmax;
    }
    __syncthreads();

    if (threadIdx.x == 0){
        int warps = (blockDim.x + warpSize- 1) / warpSize;
        float block_min = FLT_POS_MAX();
        int block_argmin = -1;
        float block_max = FLT_NEG_MAX();
        int block_argmax = -1;
        for (int w=0; w<warps; ++w){
            float val;
            int arg;
            val = shared_warp_min[w];
            arg = shared_warp_argmin[w];
            if (val < block_min || (val == block_min && arg < block_argmin)){
                block_min = val;
                block_argmin = arg;
            }
            val = shared_warp_max[w];
            arg = shared_warp_argmax[w];
            if (val > block_max || (val == block_max && arg < block_argmax)){
                block_max = val;
                block_argmax = arg;
            }
        }

        unsigned long long block_min_pack = pack_min(block_min, block_argmin);
        unsigned long long old = atomicAdd(min_pack, 0ull);
        while (block_min_pack < old){
            unsigned long long prev = atomicCAS(min_pack, old, block_min_pack);
            if (prev == old) break;
            old = prev;
        }

        unsigned long long block_max_pack = pack_max(block_max, block_argmax);
        old = atomicAdd(max_pack, 0ull);
        while (block_max_pack > old){
            unsigned long long prev = atomicCAS(max_pack, old, block_max_pack);
            if (prev == old) break;
            old = prev;
        }
    }
}
__device__ __forceinline__ float ord_to_f32(unsigned ord){
    unsigned u;
    if (ord & 0x80000000u) {
        u = ord ^ 0x80000000u;
    } else {
        u = ~ord;
    }
    return __uint_as_float(u);
}
__global__ void unpack_minmax_arg(const unsigned long long* __restrict__ min_pack, const unsigned long long* __restrict__ max_pack, float* __restrict__ min, float* __restrict__ max,  int* __restrict__ argmin,  int* __restrict__ argmax){
    if (blockIdx.x==0 && threadIdx.x==0){
        unsigned long long pmin = *min_pack;
        unsigned long long pmax = *max_pack;

        unsigned ord_min = unsigned(pmin >> 32);
        unsigned ord_max = unsigned(pmax >> 32);

        *min = ord_to_f32(ord_min);
        *max = ord_to_f32(ord_max);
        *argmin = int(pmin & 0xffffffffu);
        *argmax = int(~unsigned(pmax & 0xffffffffu));
    }
}


__global__ void minmax_init(unsigned * __restrict__ min_ord, unsigned * __restrict__ max_ord, float* __restrict__ min, float* __restrict__ max){
    if (threadIdx.x == 0 && blockIdx.x == 0){
        *min_ord = f32_to_ord(FLT_POS_MAX());
        *max_ord = f32_to_ord(FLT_NEG_MAX());

        *min = FLT_POS_MAX();
        *max = FLT_NEG_MAX();
    }
}

__global__ void minmax_kernel(const float* __restrict__ a, unsigned n, unsigned * __restrict__ min_ord, unsigned * __restrict__ max_ord){
    int lane = threadIdx.x & (warpSize - 1);
    int warp = threadIdx.x / warpSize;
    int lanes = min(warpSize, blockDim.x - warp*warpSize);
    unsigned mask = (lanes == warpSize) ? 0xFFFFFFFFu : ((1u << lanes) - 1u);

    unsigned index  = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned stride = blockDim.x * gridDim.x;

    float temp_min = FLT_POS_MAX();
    float temp_max = FLT_NEG_MAX();

    for (unsigned i = index; i < n; i += stride){
        float val = a[i];
        if (val < temp_min) {
            temp_min = val;
        }
        if (val > temp_max) {
            temp_max = val;
        }
    }


    for (int off = warpSize>>1; off > 0; off >>= 1){
        float val = __shfl_down_sync(mask, temp_min, off);
        if (val < temp_min && lane+off<lanes){
            temp_min = val;
        }
    }

    for (int off = warpSize>>1; off > 0; off >>= 1){
        float val = __shfl_down_sync(mask, temp_max, off);
        if (val > temp_max && lane+off<lanes){
            temp_max = val;
        }
    }

    __shared__ float shared_warp_min[32];
    __shared__ float shared_warp_max[32];

    if (lane == 0){
        shared_warp_min[warp] = temp_min;
        shared_warp_max[warp] = temp_max;
    }
    __syncthreads();

    if (threadIdx.x == 0){
        int warps = (blockDim.x + warpSize-1) / warpSize;
        float block_min = FLT_POS_MAX();
        float block_max = FLT_NEG_MAX();
        for (int w=0; w<warps; ++w){
            float val;
            val = shared_warp_min[w];
            if (val < block_min){
                block_min = val;
            }
            val = shared_warp_max[w];
            if (val > block_max){
                block_max = val;
            }
        }

        atomicMin(min_ord, f32_to_ord(block_min));
        atomicMax(max_ord, f32_to_ord(block_max));
    }
}

__global__ void unpack_minmax(const unsigned * __restrict__ min_ord, const unsigned * __restrict__ max_ord, float* __restrict__ min, float* __restrict__ max){
    if (blockIdx.x==0 && threadIdx.x==0){
        *min = ord_to_f32(*min_ord);
        *max = ord_to_f32(*max_ord);
    }
}


__global__ void minmax_constrained_kernel(const float* __restrict__ a, unsigned n, const float2 *__restrict__ coord_array, const float min_x, const float max_x, const float min_y, const float max_y, unsigned * __restrict__ min_ord, unsigned * __restrict__ max_ord){
    int lane = threadIdx.x & (warpSize - 1);
    int warp = threadIdx.x / warpSize;
    int lanes = min(warpSize, blockDim.x - warp*warpSize);
    unsigned mask = (lanes == warpSize) ? 0xFFFFFFFFu : ((1u << lanes) - 1u);

    unsigned index  = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned stride = blockDim.x * gridDim.x;

    float temp_min = FLT_POS_MAX();
    float temp_max = FLT_NEG_MAX();

    for (unsigned i = index; i < n; i += stride){
        float val = a[i];
        float2 coords = coord_array[i];
        if (min_x<=coords.x && max_x>=coords.x && min_y<=coords.y && max_y>=coords.y){
            if (val < temp_min) {
                temp_min = val;
            }
            if (val > temp_max) {
                temp_max = val;
            }
        }
    }


    for (int off = warpSize>>1; off > 0; off >>= 1){
        float val = __shfl_down_sync(mask, temp_min, off);
        if (val < temp_min && lane+off<lanes){
            temp_min = val;
        }
    }

    for (int off = warpSize>>1; off > 0; off >>= 1){
        float val = __shfl_down_sync(mask, temp_max, off);
        if (val > temp_max && lane+off<lanes){
            temp_max = val;
        }
    }

    __shared__ float shared_warp_min[32];
    __shared__ float shared_warp_max[32];

    if (lane == 0){
        shared_warp_min[warp] = temp_min;
        shared_warp_max[warp] = temp_max;
    }
    __syncthreads();

    if (threadIdx.x == 0){
        int warps = (blockDim.x + warpSize - 1) / warpSize;
        float block_min = FLT_POS_MAX();
        float block_max = FLT_NEG_MAX();
        for (int w=0; w<warps; ++w){
            float val;
            val = shared_warp_min[w];
            if (val < block_min){
                block_min = val;
            }
            val = shared_warp_max[w];
            if (val > block_max){
                block_max = val;
            }
        }

        atomicMin(min_ord, f32_to_ord(block_min));
        atomicMax(max_ord, f32_to_ord(block_max));
    }
}

}