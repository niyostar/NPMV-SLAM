// CUDA radius KNN. The hash grid is rebuilt only when the point cloud grows.
// Every buffer is owned by PyTorch. Both kernels run on the caller's stream.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <climits>
#include <cstdint>

static __device__ __forceinline__ unsigned bucket(int x, int y, int z, int mask) {
    unsigned val = unsigned(x)*73856093u ^ unsigned(y)*19349663u ^ unsigned(z)*83492791u;
    return (val ^ (val >> 16)) & unsigned(mask);
}
static __device__ __forceinline__ bool valid(float3 p) {
    return isfinite(p.x) && isfinite(p.y) && isfinite(p.z) &&
           fabsf(p.x)<1.e6f && fabsf(p.y)<1.e6f && fabsf(p.z)<1.e6f;
}
static __global__ void insert_points(const float3* p, int n, float scale, int mask,
                                      int* head, int4* nodes) {
    int i=blockIdx.x*blockDim.x + threadIdx.x;
    if(i>=n) return;
    const float3 v=p[i];
    if(!valid(v)) return;
    int x=__float2int_rd(v.x*scale), y=__float2int_rd(v.y*scale), z=__float2int_rd(v.z*scale);
    int prev=atomicExch(head+bucket(x,y,z,mask),i);
    nodes[i]=make_int4(x,y,z,prev);
}

template<int K>
__device__ __forceinline__ void consider(float3 q, const float3* points, int i,
                                         float limit, float* d, int* index) {
    float3 v=points[i];
    float x=q.x-v.x, y=q.y-v.y, z=q.z-v.z;
    float ds=x*x+y*y+z*z;
    if(ds>limit || ds>d[K-1]) return;
    #pragma unroll
    for(int j=0;j<K;++j) {
        if(ds<d[j] || (ds==d[j] && i<index[j])) {
            float old=d[j]; int id=index[j];
            d[j]=ds; index[j]=i;
            ds=old; i=id;
        }
    }
}

template<int K>
__device__ void query_one(int i, const float3* pts, int n, const int* head, const int4* nodes,
                      float scale, int mask, const float3* q, int m, const float* radii,
                      float radius, float* out, int64_t* ids) {
    const float3 v=q[i];
    float r=radii ? radii[i] : radius;
    float dist[K]; int ind[K];
    #pragma unroll
    for (int j=0;j<K;++j) {dist[j]=CUDART_INF_F; ind[j]=-1;}
    if(valid(v) && r>=0.f && isfinite(r)) {
        // Round the candidate radius outwards. The decoder applies its exact bound.
        r=nextafterf(r,CUDART_INF_F);
        float maxd=nextafterf(r*r,CUDART_INF_F);
        if(r*scale>4.f) {
            for(int j=0;j<n;++j) if(valid(pts[j])) consider<K>(v,pts,j,maxd,dist,ind);
        } else {
            int x0=__float2int_rd((v.x-r)*scale), x1=__float2int_rd((v.x+r)*scale);
            int y0=__float2int_rd((v.y-r)*scale), y1=__float2int_rd((v.y+r)*scale);
            int z0=__float2int_rd((v.z-r)*scale), z1=__float2int_rd((v.z+r)*scale);
            for(int z=z0;z<=z1;++z) for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) {
                int j=head[bucket(x,y,z,mask)];
                while(j>=0) {
                    const int4 node=nodes[j];
                    if(node.x==x && node.y==y && node.z==z)
                        consider<K>(v,pts,j,maxd,dist,ind);
                    j=node.w;
                }
            }
        }
    }
    #pragma unroll
    for(int j=0;j<K;++j) {out[i*K+j]=dist[j];ids[i*K+j]=ind[j];}
}
template<int K>
__global__ void query(const float3* pts, int n, const int* head, const int4* nodes,
                      float scale, int mask, const float3* q, int m, const float* radii,
                      float radius, float* out, int64_t* ids) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<m) query_one<K>(i,pts,n,head,nodes,scale,mask,q,m,radii,radius,out,ids);
}

extern "C" __declspec(dllexport) int build_grid(const float3* p,int n,float scale,
                int mask,int* heads,int4* nodes,cudaStream_t stream) {
    if(n>0) insert_points<<<(n+255)/256,256,0,stream>>>(p,n,scale,mask,heads,nodes);
    return int(cudaGetLastError());
}
extern "C" __declspec(dllexport) int radius_knn(const float3* p,int n,const int* heads,
           const int4* nodes,float scale,int mask,const float3* q,int m,const float* radii,
           float radius,float* d,int64_t* ids,cudaStream_t stream) {
    if(m>0) query<8><<<(m+127)/128,128,0,stream>>>(p,n,heads,nodes,scale,mask,q,m,radii,radius,d,ids);
    return int(cudaGetLastError());
}


// RGB-D adaptation of HashPoint's per-ray candidate reuse. Visit the union
// bounding box once, then maintain a separate exact top eight at each depth.
__global__ void query_surface(const float3* pts, int n, const int* head, const int4* nodes,
                             float scale, int mask, const float3* q, int m, const float* radii,
                             float radius, float* out, int64_t* ids) {
    constexpr int S=5, K=8;
    int base=(blockIdx.x*blockDim.x+threadIdx.x)*S;
    if(base>=m) return;
    float3 v[S];
    float limit[S], dist[S][K];
    int ind[S][K];
    int3 lo=make_int3(INT_MAX,INT_MAX,INT_MAX);
    int3 hi=make_int3(INT_MIN,INT_MIN,INT_MIN);
    bool fallback=false;
    #pragma unroll
    for(int s=0;s<S;s++) {
        v[s]=q[base+s];
        float r=radii ? radii[base+s] : radius;
        if(!valid(v[s]) || !isfinite(r) || r<0 || r*scale>=4.f) {
            fallback=true;
            continue;
        }
        r=nextafterf(r,CUDART_INF_F);
        limit[s]=nextafterf(r*r,CUDART_INF_F);
        lo.x=min(lo.x,__float2int_rd((v[s].x-r)*scale));
        lo.y=min(lo.y,__float2int_rd((v[s].y-r)*scale));
        lo.z=min(lo.z,__float2int_rd((v[s].z-r)*scale));
        hi.x=max(hi.x,__float2int_rd((v[s].x+r)*scale));
        hi.y=max(hi.y,__float2int_rd((v[s].y+r)*scale));
        hi.z=max(hi.z,__float2int_rd((v[s].z+r)*scale));
        #pragma unroll
        for(int k=0;k<K;k++) {dist[s][k]=CUDART_INF_F; ind[s][k]=-1;}
    }
    // Unusual inputs or widely separated samples use the original search.
    if(fallback || hi.x-lo.x>8 || hi.y-lo.y>8 || hi.z-lo.z>8) {
        for(int s=0;s<S;s++)
            query_one<K>(base+s,pts,n,head,nodes,scale,mask,q,m,radii,radius,out,ids);
        return;
    }
    for(int z=lo.z;z<=hi.z;z++) for(int y=lo.y;y<=hi.y;y++) for(int x=lo.x;x<=hi.x;x++) {
        int j=head[bucket(x,y,z,mask)];
        while(j>=0) {
            int4 node=nodes[j];
            if(node.x==x && node.y==y && node.z==z) {
                #pragma unroll
                for(int s=0;s<S;s++) consider<K>(v[s],pts,j,limit[s],dist[s],ind[s]);
            }
            j=node.w;
        }
    }
    #pragma unroll
    for(int s=0;s<S;s++) {
        #pragma unroll
        for(int k=0;k<K;k++) {
            out[(base+s)*K+k]=dist[s][k];
            ids[(base+s)*K+k]=ind[s][k];
        }
    }
}
extern "C" __declspec(dllexport) int surface_knn(const float3* p,int n,const int* heads,
           const int4* nodes,float scale,int mask,const float3* q,int m,const float* radii,
           float radius,float* d,int64_t* ids,cudaStream_t stream) {
    if(m%5) return int(cudaErrorInvalidValue);
    if(m>0) query_surface<<<(m/5+127)/128,128,0,stream>>>(p,n,heads,nodes,scale,mask,q,m,radii,radius,d,ids);
    return int(cudaGetLastError());
}

