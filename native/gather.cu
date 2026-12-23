#include <cuda_runtime.h>
#include <cstdint>

// One warp per (sample, neighbour). The map has 32 features per point.
// Negative point IDs are padding slots. Read the same last point as tensor[-1].
template<bool backward>
__global__ void map_features(const float* base, const float* local, const int64_t* lookup,
        const int64_t* ids, int rows, int n_local, int n_ids, float* out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int j = t >> 5;
    if (j >= n_ids) return;
    int c = t & 31;
    int64_t id = ids[j];
    if (id < 0) id += rows;
    if (id < 0 || id >= rows) {
        if (!backward) out[t]=0.0f;
        return;
    }
    int64_t loc = lookup[id];
    if (backward) {
        // Only trainable points receive gradients. Skip zero contributions,
        // especially padding and empty rays, to avoid contending atomics.
        if (loc >= 0 && loc < n_local) {
            float grad = base[t];
            if (grad != 0.0f) atomicAdd(out+loc*32+c, grad);
        }
    } else {
        out[t] = (loc >= 0 && loc < n_local) ? local[loc*32+c] : base[id*32+c];
    }
}

extern "C" __declspec(dllexport)
int local_gather(int backward, const float* base, const float* local, const int64_t* lookup,
    const int64_t* ids, int rows, int n_local, int count, float* output, cudaStream_t stream) {
    if (count==0) return 0;
    if (count<0 || count>=(1<<26) || rows<0 || n_local<0) return (int)cudaErrorInvalidValue;
    int blocks=(count+7)/8;
    if (backward)
        map_features<true><<<blocks,256,0,stream>>>(base,local,lookup,ids,rows,n_local,count,output);
    else
        map_features<false><<<blocks,256,0,stream>>>(base,local,lookup,ids,rows,n_local,count,output);
    return (int)cudaGetLastError();
}
