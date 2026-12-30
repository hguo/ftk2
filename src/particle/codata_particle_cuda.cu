#include <ftk2/particle/codata_particle_cuda.cuh>
#if FTK_HAVE_CUDA && defined(__CUDACC__)
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdio>
#include <algorithm>
#include <vector>
#include <set>
#include <cmath>
#include <string>
#include <unordered_set>
namespace ftk2 {

// MPMC Vyukov helpers
__device__ bool mpmc_enqueue(MPMCQueue* q,int val){
  while(true){ int pos=atomicAdd(q->enq_pos,0); int idx=pos & q->mask; int seq=atomicAdd(&q->seq[idx],0); int diff=seq-pos; if(diff==0){ if(atomicCAS(q->enq_pos,pos,pos+1)==pos){ q->items[idx]=val; __threadfence(); atomicExch(&q->seq[idx],pos+1); return true; } } else if(diff<0) return false;
#if __CUDA_ARCH__ >= 700
__nanosleep(64);
#endif
 }
}
__device__ int mpmc_dequeue(MPMCQueue* q){
  while(true){ int pos=atomicAdd(q->deq_pos,0); int idx=pos & q->mask; int seq=atomicAdd(&q->seq[idx],0); int diff=seq-(pos+1); if(diff==0){ if(atomicCAS(q->deq_pos,pos,pos+1)==pos){ int v=q->items[idx]; __threadfence(); atomicExch(&q->seq[idx],pos+q->capacity); return v; } } else if(diff<0) return -1;
#if __CUDA_ARCH__ >= 700
__nanosleep(64);
#endif
 }
}
__device__ int mpmc_dequeue_multi(MPMCQueue* qs,int nQ,int seed){ for(int i=0;i<nQ;++i){ int qid=(seed+i)%nQ; int v=mpmc_dequeue(&qs[qid]); if(v!=-1) return v; } return -1; }
__global__ void codata_mpmc_init_seq_kernel(int* seq,int cap){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<cap) seq[i]=i; }

int codata_mpmc_num_queues_for_device(int nBlocks){ (void)nBlocks; return 8; } // quadfix #3: Q32 option via --Q 32 scatter, default Q8 best for A30 (Q32 4x slower at 50K 10steps 21ms vs 1.97ms, but Q32 1.2x faster at 2M 1K large contention) keep 8 default, tail fallback batch<=4 direct surface

void codata_mpmc_create_queues(MPMCQueue* hq,int nQ,int nBlocks){ int cap=1; int need=2*nBlocks; while(cap<need) cap<<=1; for(int i=0;i<nQ;++i){ hq[i].capacity=cap; hq[i].mask=cap-1; cudaMalloc(&hq[i].items,cap*sizeof(int)); cudaMalloc(&hq[i].seq,cap*sizeof(int)); cudaMalloc(&hq[i].enq_pos,sizeof(int)); cudaMalloc(&hq[i].deq_pos,sizeof(int)); int tpb=256; int g=(cap+tpb-1)/tpb; codata_mpmc_init_seq_kernel<<<g,tpb>>>(hq[i].seq,cap); int z=0; cudaMemcpy(hq[i].enq_pos,&z,sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(hq[i].deq_pos,&z,sizeof(int),cudaMemcpyHostToDevice); cudaDeviceSynchronize(); } }
void codata_mpmc_destroy_queues(MPMCQueue* hq,int nQ){ for(int i=0;i<nQ;++i){ cudaFree(hq[i].items); cudaFree(hq[i].seq); cudaFree(hq[i].enq_pos); cudaFree(hq[i].deq_pos); } }
void codata_mpmc_reset_queues(MPMCQueue* d_q,MPMCQueue* h_q,int nQ){ for(int i=0;i<nQ;++i){ int z=0; cudaMemcpy(h_q[i].enq_pos,&z,sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(h_q[i].deq_pos,&z,sizeof(int),cudaMemcpyHostToDevice); int cap=h_q[i].capacity; int tpb=256; int g=(cap+tpb-1)/tpb; codata_mpmc_init_seq_kernel<<<g,tpb>>>(h_q[i].seq,cap);} cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice); cudaDeviceSynchronize(); }

// ── float3 12B + private queue host helpers ──
static int g_float3_mode = 0; // 0 float4 1 float3
static int g_private_q_mode = 0; // 0 MPMC Q8 1 private 56
void codata_set_float3_mode(int m){ g_float3_mode=m; } int codata_get_float3_mode(){ return g_float3_mode; }
void codata_set_private_queue_mode(int m){ g_private_q_mode=m; } int codata_get_private_queue_mode(){ return g_private_q_mode; }
void codata_interleave_velocities_float3(const double* hu,const double* hv,const double* hw,size_t n,float3* out){ for(size_t i=0;i<n;++i){ out[i].x=float(hu[i]); out[i].y=float(hv?hv[i]:0); out[i].z=float(hw?hw[i]:0); } }
void codata_interleave_velocities_float3_f(const float* hu,const float* hv,const float* hw,size_t n,float3* out){ for(size_t i=0;i<n;++i){ out[i].x=hu[i]; out[i].y=hv?hv[i]:0; out[i].z=hw?hw[i]:0; } }
size_t codata_opt_shmem_bytes_float3(int b,int ndim,int g,int M){ int tx,ty,tz; if(g==2){ tx=12; ty=12; tz=(ndim==3?12:1);} else if(g==1){ tx=10; ty=10; tz=(ndim==3?10:1);} else { tx=b+1; ty=b+1; tz=(ndim==3?b+1:1);} int tile=tx*ty*tz; int tile_padded=(tx+1)*ty*tz; size_t tile_bytes=(size_t)tile_padded*sizeof(float3); size_t batch=(size_t)(M?M:4096)*sizeof(int); return tile_bytes+batch; }
int codata_private_num_queues_for_device(int nWorkers){ (void)nWorkers; return 56; } // RK4 56 workers 1/SM A30
void codata_private_create_queues(PrivateQueue* hq,int nQ,int nBlocks){ int cap=4096; // per-worker private 4096 cap as spec, enough for plume nocc 62 distributed
  // need pow2 for mask
  int p2=1; while(p2<cap) p2<<=1; cap=p2;
  for(int i=0;i<nQ;++i){ hq[i].capacity=cap; hq[i].mask=cap-1; cudaMalloc(&hq[i].items, cap*sizeof(int)); cudaMalloc(&hq[i].head, sizeof(int)); cudaMalloc(&hq[i].tail, sizeof(int)); int z=0; cudaMemcpy(hq[i].head,&z,sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(hq[i].tail,&z,sizeof(int),cudaMemcpyHostToDevice); }
  cudaDeviceSynchronize(); (void)nBlocks;
}
void codata_private_destroy_queues(PrivateQueue* hq,int nQ){ for(int i=0;i<nQ;++i){ cudaFree(hq[i].items); cudaFree(hq[i].head); cudaFree(hq[i].tail);} }
void codata_private_reset_queues(PrivateQueue* d_q, PrivateQueue* h_q,int nQ){ for(int i=0;i<nQ;++i){ int z=0; cudaMemcpy(h_q[i].head,&z,sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(h_q[i].tail,&z,sizeof(int),cudaMemcpyHostToDevice);} cudaMemcpy(d_q,h_q,nQ*sizeof(PrivateQueue),cudaMemcpyHostToDevice); cudaDeviceSynchronize(); }

bool codata_surface_create(const float4* hv,const int dims[3],CodataSurfaceField& o){ o.dims[0]=dims[0]; o.dims[1]=dims[1]; o.dims[2]=dims[2]; cudaChannelFormatDesc d=cudaCreateChannelDesc<float4>(); cudaExtent e=make_cudaExtent(dims[0],dims[1],dims[2]); cudaError_t err=cudaMalloc3DArray(&o.arr,&d,e,cudaArraySurfaceLoadStore); if(err!=cudaSuccess){fprintf(stderr,"[surf] malloc %s\n",cudaGetErrorString(err));return false;} cudaMemcpy3DParms p={0}; p.srcPtr=make_cudaPitchedPtr((void*)hv,dims[0]*sizeof(float4),dims[0],dims[1]); p.dstArray=o.arr; p.extent=e; p.kind=cudaMemcpyHostToDevice; err=cudaMemcpy3D(&p); if(err!=cudaSuccess){fprintf(stderr,"[surf] memcpy %s\n",cudaGetErrorString(err)); cudaFreeArray(o.arr); o.arr=nullptr; return false;} cudaResourceDesc rd{}; rd.resType=cudaResourceTypeArray; rd.res.array.array=o.arr; err=cudaCreateSurfaceObject(&o.surf,&rd); if(err!=cudaSuccess){fprintf(stderr,"[surf] surf %s\n",cudaGetErrorString(err)); cudaFreeArray(o.arr); o.arr=nullptr; return false;} return true; }
void codata_surface_destroy(CodataSurfaceField& f){ if(f.surf) cudaDestroySurfaceObject(f.surf); f.surf=0; if(f.arr) cudaFreeArray(f.arr); f.arr=nullptr; }
// H2D helpers: alloc without copy, then copy separately
bool codata_surface_alloc(const int dims[3], CodataSurfaceField& o){
  o.dims[0]=dims[0]; o.dims[1]=dims[1]; o.dims[2]=dims[2];
  cudaChannelFormatDesc d=cudaCreateChannelDesc<float4>();
  cudaExtent e=make_cudaExtent(dims[0],dims[1],dims[2]);
  cudaError_t err=cudaMalloc3DArray(&o.arr,&d,e,cudaArraySurfaceLoadStore);
  if(err!=cudaSuccess){fprintf(stderr,"[surf] alloc %s\n",cudaGetErrorString(err));return false;}
  cudaResourceDesc rd{}; rd.resType=cudaResourceTypeArray; rd.res.array.array=o.arr;
  err=cudaCreateSurfaceObject(&o.surf,&rd);
  if(err!=cudaSuccess){fprintf(stderr,"[surf] surf alloc %s\n",cudaGetErrorString(err)); cudaFreeArray(o.arr); o.arr=nullptr; return false;}
  return true;
}
bool codata_surface_copy_h2d(const float4* hv, CodataSurfaceField& o){
  cudaMemcpy3DParms p={0};
  p.srcPtr=make_cudaPitchedPtr((void*)hv,o.dims[0]*sizeof(float4),o.dims[0],o.dims[1]);
  p.dstArray=o.arr; p.extent=make_cudaExtent(o.dims[0],o.dims[1],o.dims[2]); p.kind=cudaMemcpyHostToDevice;
  cudaError_t err=cudaMemcpy3D(&p);
  if(err!=cudaSuccess){fprintf(stderr,"[surf] copy %s\n",cudaGetErrorString(err)); return false;}
  return true;
}

#include "codata_opt.inc"
#include "codata_float3q.inc"

// ── Smart copy heuristic: 1 copy (surf only) vs 2 copies (surf+gm) ──
// Hardware: sharedPerBlock 48K A30 vs 164K A100, nSM 56 vs108, BW 933G vs1.5T, PCIe ~12G pageable /32G pinned
// Problem: H2D_field=130MB, H2D_pos=N*12B, kernel_est = N*steps*FLOP_per_step / (peak*%peak_est) FLOP 25 Euler 100 RK4, %peak 1.7% Euler 5.25% RK4 A30 (28.3% A100)
// Rule: if H2D_total > kernel_est*0.3 -> 1 copy surf only (saves 130MB ~10ms pageable /0.14ms HBM); else 2 copies (kernel 3% faster via __ldg staging 729×16 coalesced vs surf3Dread addr math)
// Also if sharedPerBlock <49152 and integrator==1 (RK4 12^3 43.6K) -> prefer 1 copy because __ldg benefit marginal vs surface fallback 8% still.
bool use_dual_copy(int nSM, size_t sharedPerBlock, size_t N, int steps, int integrator){
  // A30 48K RK4 12^3 43.6K barely fits 48KB (49152), benefit marginal vs surf fallback 8% -> prefer surf only
  if(sharedPerBlock < 49152 && integrator==1) return false;
  const size_t H2D_field = 130 * 1024 * 1024; // 136314880 ~130MB float4 surface
  size_t H2D_pos = N * 12ULL; // N*12B xyz float
  size_t H2D_total = H2D_field + H2D_pos;
  const double PCIe_BW = 12e9; // pageable PCIe ~12 GB/s (pinned ~32G, HBM ~933G/1.5T for kernel)
  double h2d_s = (double)H2D_total / PCIe_BW;
  double flop_per_step = (integrator==0 ? 25.0 : 100.0);
  double pct_peak = (integrator==0 ? 0.017 : 0.0525); // A30 1.7% Euler 5.25% RK4 (paper A100 28.3% RK4)
  // peak estimate: A30 10.3T at 56SM ~184 GFLOPS/SM, A100 19.5T at 108SM ~180 GFLOPS/SM -> use linear per SM
  double peak = (double)nSM * (10.3e12 / 56.0);
  if(peak < 1e9) peak = 10.3e12;
  double kernel_s = (double)N * (double)steps * flop_per_step / (peak * pct_peak);
  if(kernel_s < 1e-9) kernel_s = 1e-9;
  // if H2D dominates kernel*0.3, save 130MB H2D (~10ms pageable /0.14ms HBM)
  if(h2d_s > kernel_s * 0.3) return false;
  return true;
}
namespace {
int g_force_dual = -1; // -1 auto smart, 0 force surf only, 1 force dual
int g_warpagg = 0; // warp-aggregated MPMC enqueue flag
}
void codata_opt_set_force_dual(int mode){ g_force_dual = mode; }
void codata_set_warpagg(bool on){ g_warpagg = on?1:0; }
bool codata_get_warpagg(){ return g_warpagg!=0; }
void codata_convert_float4_to_half4(const float4* src, Half4* dst, size_t n){
  for(size_t i=0;i<n;++i) dst[i]=float4_to_half4(src[i]);
}
bool codata_opt_choose_copies(size_t N, int steps, int integrator){
  if(g_force_dual==0) return false;
  if(g_force_dual==1) return true;
  int dev=0; cudaGetDevice(&dev); cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop,dev);
  int nSM = prop.multiProcessorCount ? prop.multiProcessorCount : 56;
  size_t shm = prop.sharedMemPerBlock ? prop.sharedMemPerBlock : 49152;
  return use_dual_copy(nSM, shm, N, steps, integrator);
}
bool codata_opt_choose_copies_log(size_t N, int steps, int integrator, std::string &reason, double *h2d_ms, double *kernel_ms){
  int dev=0; cudaGetDevice(&dev); cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop,dev);
  int nSM = prop.multiProcessorCount ? prop.multiProcessorCount : 56;
  size_t shm = prop.sharedMemPerBlock ? prop.sharedMemPerBlock : 49152;
  // compute estimates for logging
  const size_t H2D_field = 130 * 1024 * 1024;
  size_t H2D_pos = N * 12ULL;
  size_t H2D_total = H2D_field + H2D_pos;
  const double PCIe_BW = 12e9;
  double h2d_s = (double)H2D_total / PCIe_BW;
  double flop_per_step = (integrator==0 ? 25.0 : 100.0);
  double pct_peak = (integrator==0 ? 0.017 : 0.0525);
  double peak = (double)nSM * (10.3e12 / 56.0);
  if(peak < 1e9) peak = 10.3e12;
  double kernel_s = (double)N * (double)steps * flop_per_step / (peak * pct_peak);
  if(h2d_ms) *h2d_ms = h2d_s*1000.0;
  if(kernel_ms) *kernel_ms = kernel_s*1000.0;
  bool use_dual;
  if(g_force_dual==0) use_dual=false;
  else if(g_force_dual==1) use_dual=true;
  else use_dual = use_dual_copy(nSM, shm, N, steps, integrator);
  // build reason
  char buf[512];
  if(!use_dual){
    if(shm < 49152 && integrator==1){
      snprintf(buf,sizeof(buf),"sharedPerBlock %zu <49152 RK4 12^3 43.6K marginal vs surf fallback 8%%", shm);
      reason = buf;
    } else {
      snprintf(buf,sizeof(buf),"H2D %.1fms > kernel %.1fms*0.3 (H2D dominates, saves 130MB ~10ms pageable /0.14ms HBM)", h2d_s*1000.0, kernel_s*1000.0);
      reason = buf;
    }
  } else {
    snprintf(buf,sizeof(buf),"H2D %.1fms <= kernel %.1fms*0.3 (kernel dominates, 3%% __ldg 729×16 coalesced worth extra H2D)", h2d_s*1000.0, kernel_s*1000.0);
    reason = buf;
  }
  return use_dual;
}
// helper to avoid duplication for shm check — inline
static inline bool sharedPerBlockCheck(size_t shm, int integrator){ return shm < 49152 && integrator==1; }

// ── Morton auto/on/off ──
static int g_morton_mode = 2; // 0 off 1 on 2 auto
void codata_set_morton_mode(int mode){ g_morton_mode=mode; }
int codata_get_morton_mode(){ return g_morton_mode; }
const char* codata_morton_mode_name(int mode){ if(mode==1) return "on"; if(mode==2) return "auto"; return "off"; }
uint32_t mortonEncode3D_host(uint32_t x,uint32_t y,uint32_t z){
  uint32_t m=0; for(int i=0;i<10;++i){ uint32_t bx=(x>>i)&1u, by=(y>>i)&1u, bz=(z>>i)&1u; m |= (bx << (3*i)) | (by << (3*i+1)) | (bz << (3*i+2)); } return m;
}
void codata_morton_sort_host(const float* sx,const float* sy,const float* sz,int N,const int nb[3],const int bs[3],const int dims[3],int ndim, std::vector<float>& out_x, std::vector<float>& out_y, std::vector<float>& out_z){
  struct Pair{ uint32_t key; int idx; }; std::vector<Pair> pairs(N);
  int nbx=nb[0], nby=nb[1], nbz=ndim==3?nb[2]:1; int bsx=bs[0], bsy=bs[1], bsz=ndim==3?bs[2]:1;
  for(int i=0;i<N;++i){ float x=sx[i], y=sy[i], z=ndim==3 && sz? sz[i]:0.f;
    int ix=(int)floorf(x); if(ix<0) ix=0; else if(ix>=dims[0]) ix=dims[0]-1;
    int iy=(int)floorf(y); if(iy<0) iy=0; else if(iy>=dims[1]) iy=dims[1]-1;
    int iz=ndim==3? (int)floorf(z):0; if(ndim==3){ if(iz<0) iz=0; else if(iz>=dims[2]) iz=dims[2]-1; }
    int bx=ix/bsx; if(bx>=nbx) bx=nbx-1; int by=iy/bsy; if(by>=nby) by=nby-1; int bz=ndim==3? iz/bsz:0; if(ndim==3 && bz>=nbz) bz=nbz-1;
    pairs[i]={mortonEncode3D_host((uint32_t)bx,(uint32_t)by,(uint32_t)bz), i}; }
  std::sort(pairs.begin(), pairs.end(), [](auto& a, auto& b){ return a.key<b.key; });
  out_x.resize(N); out_y.resize(N); out_z.resize(N);
  for(int i=0;i<N;++i){ int pi=pairs[i].idx; out_x[i]=sx[pi]; out_y[i]=sy[pi]; if(ndim==3) out_z[i]= sz? sz[pi]:0.f; }
}
uint32_t mortonForPlume_host(float x,float y,float z,int nbx,int nby,int nbz,int bsx,int bsy,int bsz,int dimx,int dimy,int dimz){
  int ix=(int)floorf(x); if(ix<0) ix=0; else if(ix>=dimx) ix=dimx-1;
  int iy=(int)floorf(y); if(iy<0) iy=0; else if(iy>=dimy) iy=dimy-1;
  int iz=(int)floorf(z); if(iz<0) iz=0; else if(iz>=dimz) iz=dimz-1;
  int bx=ix/bsx; if(bx>=nbx) bx=nbx-1; if(bx<0) bx=0;
  int by=iy/bsy; if(by>=nby) by=nby-1; if(by<0) by=0;
  int bz=iz/bsz; if(bz>=nbz) bz=nbz-1; if(bz<0) bz=0; (void)nbz;
  return mortonEncode3D_host((uint32_t)bx,(uint32_t)by,(uint32_t)bz);
}
static bool codata_morton_reorder_device(float* d_px,float* d_py,float* d_pz,int N,const int nb[3],const int bs[3],const int dims[3],int ndim,cudaStream_t stream){
  int nbx=nb[0], nby=nb[1], nbz=ndim==3?nb[2]:1; int bsx=bs[0], bsy=bs[1], bsz=ndim==3?bs[2]:1;
  uint32_t *d_keys=nullptr,*d_keys_sorted=nullptr; int *d_vals=nullptr,*d_vals_sorted=nullptr;
  float *d_tmp_x=nullptr,*d_tmp_y=nullptr,*d_tmp_z=nullptr;
  cudaMalloc(&d_keys,N*sizeof(uint32_t)); cudaMalloc(&d_keys_sorted,N*sizeof(uint32_t));
  cudaMalloc(&d_vals,N*sizeof(int)); cudaMalloc(&d_vals_sorted,N*sizeof(int));
  if(ndim==3){ cudaMalloc(&d_tmp_x,N*sizeof(float)); cudaMalloc(&d_tmp_y,N*sizeof(float)); cudaMalloc(&d_tmp_z,N*sizeof(float)); }
  else { cudaMalloc(&d_tmp_x,N*sizeof(float)); cudaMalloc(&d_tmp_y,N*sizeof(float)); }
  int tpb=256; int g=(N+tpb-1)/tpb;
  codata_morton_keys_kernel<<<g,tpb,0,stream>>>(d_px,d_py,d_pz,N,nbx,nby,nbz,bsx,bsy,bsz,dims[0],dims[1],dims[2], ndim, d_keys, d_vals);
  void* d_temp=nullptr; size_t temp_bytes=0;
  cub::DeviceRadixSort::SortPairs(d_temp,temp_bytes,d_keys,d_keys_sorted,d_vals,d_vals_sorted,N,0,32,stream);
  cudaMalloc(&d_temp,temp_bytes);
  cub::DeviceRadixSort::SortPairs(d_temp,temp_bytes,d_keys,d_keys_sorted,d_vals,d_vals_sorted,N,0,32,stream);
  if(ndim==3){
    codata_morton_gather_kernel<<<g,tpb,0,stream>>>(d_px,d_py,d_pz,N,d_vals_sorted,d_tmp_x,d_tmp_y,d_tmp_z);
    cudaMemcpyAsync(d_px,d_tmp_x,N*sizeof(float),cudaMemcpyDeviceToDevice,stream);
    cudaMemcpyAsync(d_py,d_tmp_y,N*sizeof(float),cudaMemcpyDeviceToDevice,stream);
    cudaMemcpyAsync(d_pz,d_tmp_z,N*sizeof(float),cudaMemcpyDeviceToDevice,stream);
  } else {
    codata_morton_gather_kernel<<<g,tpb,0,stream>>>(d_px,d_py,d_pz,N,d_vals_sorted,d_tmp_x,d_tmp_y,nullptr);
    cudaMemcpyAsync(d_px,d_tmp_x,N*sizeof(float),cudaMemcpyDeviceToDevice,stream);
    cudaMemcpyAsync(d_py,d_tmp_y,N*sizeof(float),cudaMemcpyDeviceToDevice,stream);
  }
  cudaStreamSynchronize(stream);
  cudaFree(d_keys); cudaFree(d_keys_sorted); cudaFree(d_vals); cudaFree(d_vals_sorted); cudaFree(d_temp);
  cudaFree(d_tmp_x); cudaFree(d_tmp_y); if(d_tmp_z) cudaFree(d_tmp_z);
  return true;
}
bool codata_morton_should_enable_auto(const float* sx,const float* sy,const float* sz,int N,int steps,const int nb[3],const int bs[3],const int dims[3],int ndim, int* nocc_est_out, double* rho_est_out){
  int nBlocks=nb[0]*nb[1]*(ndim==3?nb[2]:1);
  int S = (N<10000? N : N/100);
  if(S<1) S=1; if(S> N) S=N;
  std::unordered_set<int> occ; occ.reserve(S*2);
  int nbx=nb[0], nby=nb[1], nbz=ndim==3?nb[2]:1; int bsx=bs[0], bsy=bs[1], bsz=ndim==3?bs[2]:1;
  for(int i=0;i<S;++i){
    int idx = (S==N? i : (int)((int64_t)i * N / S));
    float x=sx[idx], y=sy[idx], z=ndim==3 && sz? sz[idx]:0.f;
    int ix=(int)floorf(x); if(ix<0) ix=0; else if(ix>=dims[0]) ix=dims[0]-1;
    int iy=(int)floorf(y); if(iy<0) iy=0; else if(iy>=dims[1]) iy=dims[1]-1;
    int iz=ndim==3? (int)floorf(z):0; if(ndim==3){ if(iz<0) iz=0; else if(iz>=dims[2]) iz=dims[2]-1; }
    int bx=ix/bsx; if(bx>=nbx) bx=nbx-1; int by=iy/bsy; if(by>=nby) by=nby-1; int bz=ndim==3? iz/bsz:0; if(ndim==3 && bz>=nbz) bz=nbz-1;
    int bid=bx + nbx*(by + nby*bz);
    occ.insert(bid);
  }
  int nocc_s=(int)occ.size();
  double nocc_est;
  if(S==N) nocc_est = (double)nocc_s;
  else {
    double frac = (double)nocc_s / (double)S;
    if(frac > 0.7) nocc_est = (double)nocc_s * (double)N / (double)S; // sparse/uniform-like, scale
    else nocc_est = (double)nocc_s; // concentrated, sample distinct ~ true
  }
  if(nocc_est > nBlocks) nocc_est = nBlocks;
  if(nocc_est < 1) nocc_est = 1;
  double rho_est = (double)N / nocc_est;
  if(nocc_est_out) *nocc_est_out=(int)nocc_est;
  if(rho_est_out) *rho_est_out=rho_est;
  // decision: nocc_est>1000 && rho<200 && steps>100 then ON else OFF
  if(nocc_est > 1000 && rho_est < 200 && steps > 100) return true;
  return false;
}
std::string codata_morton_auto_log(const float* sx,const float* sy,const float* sz,int N,int steps,const int nb[3],const int bs[3],const int dims[3],int ndim){
  int nocc_est=0; double rho_est=0;
  bool on = codata_morton_should_enable_auto(sx,sy,sz,N,steps,nb,bs,dims,ndim,&nocc_est,&rho_est);
  char buf[256]; snprintf(buf,sizeof(buf),"[morton auto nocc_est=%d rho=%.0f -> %s]", nocc_est, rho_est, on?"ON":"OFF");
  return std::string(buf);
}

// helper: compute rho_B etc and median
static double median_vec(std::vector<double> v){ if(v.empty()) return 0; std::sort(v.begin(),v.end()); size_t n=v.size(); if(n%2==1) return v[n/2]; return 0.5*(v[n/2-1]+v[n/2]); }

// histogram+exclusive scan helper for initial binning (once, not per step — vanilla no regroup, only initial)
__global__ void codata_hist_kernel(const int* bids,const int* alive,int N,int* cnt,int nB){ int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=N) return; if(!alive[pid]) return; int b=bids[pid]; if(b>=0&&b<nB) atomicAdd(&cnt[b],1); }
__global__ void codata_scatter_kernel(const int* bids,const int* alive,int N,const int* off,int* wpos,int* task){ int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=N) return; if(!alive[pid]) return; int b=bids[pid]; int p=atomicAdd(&wpos[b],1); task[p]=pid; }
__global__ void codata_enqueue_blocklets_kernel(const int* cnt,int nB,MPMCQueue* qs,int nQ){ int bid=blockIdx.x*blockDim.x+threadIdx.x; if(bid>=nB) return; if(cnt[bid]==0) return; int qid=bid % nQ; mpmc_enqueue(&qs[qid],bid); }
__global__ void codata_init_int_kernel(int* arr,int N,int val){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<N) arr[i]=val; }
__global__ void codata_init_float_kernel(float* arr,int N,float val){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<N) arr[i]=val; }

// GM-POP timed: END-TO-END H2D inclusive — cudaEvent before first H2D (field 130MB + pos N*12B) and after kernel, warmup20 median100
double codata_gm_pop_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc){
  int nBlocks=nb[0]*nb[1]*(ndim==3?nb[2]:1); nbt=nBlocks;
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); rho=nocc? double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  float4* d_vel=nullptr; cudaMalloc(&d_vel,nverts*sizeof(float4));
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr,*d_nx=nullptr,*d_ny=nullptr,*d_nz=nullptr;
  int *d_alive=nullptr,*d_nalive=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_nx,N*sizeof(float)); cudaMalloc(&d_ny,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_nz,N*sizeof(float));
  cudaMalloc(&d_alive,N*sizeof(int)); cudaMalloc(&d_nalive,N*sizeof(int));
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  std::vector<double> times; times.reserve(rep);
  int tpb=256; int g=(N+tpb-1)/tpb;
  for(int r=-warm;r<rep;++r){
    std::vector<int> ha(N,1);
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s,0);
    // H2D: field 130MB + pos N*12B (end-to-end inclusive)
    cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_alive,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.alive=d_alive; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ;
    float *curx=d_px,*cury=d_py,*curz=d_pz; int *curA=d_alive; float *nxtx=d_nx,*nxty=d_ny,*nxtz=d_nz; int *nxtA=d_nalive;
    for(int step=0; step<steps; ++step){
      dd.pos_x=curx; dd.pos_y=cury; dd.pos_z=curz; dd.alive=curA;
      codata_gm_pop_kernel<<<g,tpb>>>(d_vel,dd,nxtx,nxty,nxtz,nxtA);
      std::swap(curx,nxtx); std::swap(cury,nxty); if(ndim==3) std::swap(curz,nxtz); std::swap(curA,nxtA);
    }
    cudaEventRecord(e,0); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  cudaFree(d_vel); cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_nx); cudaFree(d_ny); if(d_nz) cudaFree(d_nz); cudaFree(d_alive); cudaFree(d_nalive);
  return median_vec(times);
}

double codata_surface_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc){
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  // alloc surface without initial copy; H2D field (130MB) will be inside timed region
  CodataSurfaceField surf{}; if(!codata_surface_alloc(dims,surf)) return -1;
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr,*d_nx=nullptr,*d_ny=nullptr,*d_nz=nullptr; int *d_alive=nullptr,*d_nalive=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_nx,N*sizeof(float)); cudaMalloc(&d_ny,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_nz,N*sizeof(float));
  cudaMalloc(&d_alive,N*sizeof(int)); cudaMalloc(&d_nalive,N*sizeof(int));
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  std::vector<double> times; times.reserve(rep); int tpb=256; int g=(N+tpb-1)/tpb;
  for(int r=-warm;r<rep;++r){
    std::vector<int> ha(N,1);
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s,0);
    // H2D: field 130MB via cudaMemcpy3D to cudaArray + pos N*12B
    codata_surface_copy_h2d(hv,surf);
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_alive,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.alive=d_alive; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d];} dd.integrator=integ;
    float *curx=d_px,*cury=d_py,*curz=d_pz; int *curA=d_alive; float *nxtx=d_nx,*nxty=d_ny,*nxtz=d_nz; int *nxtA=d_nalive;
    for(int step=0; step<steps; ++step){
      dd.pos_x=curx; dd.pos_y=cury; dd.pos_z=curz; dd.alive=curA;
      codata_surface_simple_kernel<<<g,tpb>>>(surf.surf,dd,nxtx,nxty,nxtz,nxtA);
      std::swap(curx,nxtx); std::swap(cury,nxty); if(ndim==3) std::swap(curz,nxtz); std::swap(curA,nxtA);
    }
    cudaEventRecord(e,0); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_nx); cudaFree(d_ny); if(d_nz) cudaFree(d_nz); cudaFree(d_alive); cudaFree(d_nalive); codata_surface_destroy(surf);
  return median_vec(times);
}

// CoDATA vanilla single persistent launch — END-TO-END H2D inclusive
// H2D: field 130MB surface + d_vel 130MB (for SHM staging fallback) + pos N*12B + off/cnt/task (nBlocks*4*2 + N*4) = ~130+130+0.6+0.07+0.2 MB
// For fused prep giant kernel path, off/cnt/task are computed on GPU via atomics (hist+scan+scatter+enqueue) inside giant kernel, H2D is field+pos only, timed as H2D+giant single region.
namespace {
int g_codata_opt_shm_thresh = 8;
int g_codata_opt_exch_thresh = 8;
int g_codata_opt_M = 4096;
int g_codata_opt_g = -1; // -1 auto: 0 Euler 9^3, 2 RK4 12^3
int g_codata_opt_nQov = 0;
bool g_codata_opt_fused = true; // fused prep via GPU atomics (giant kernel) vs host binning
int g_codata_opt_b = 8; // b sweep: 4/8/12 (paper Table 5 b=8 optimal on A100, A30 may differ)
}
void codata_opt_set_config(int shm_thresh,int exch_thresh,int M,int g,int nQov){ if(shm_thresh>=0) g_codata_opt_shm_thresh=shm_thresh; if(exch_thresh>=0) g_codata_opt_exch_thresh=exch_thresh; if(M>0) g_codata_opt_M=M; if(g>=0) g_codata_opt_g=g; if(nQov>0) g_codata_opt_nQov=nQov; }
void codata_opt_get_config(int &shm_thresh,int &exch_thresh,int &M,int &g,int &nQov){ shm_thresh=g_codata_opt_shm_thresh; exch_thresh=g_codata_opt_exch_thresh; M=g_codata_opt_M; g=g_codata_opt_g; nQov=g_codata_opt_nQov; }
void codata_opt_set_fused(bool fused){ g_codata_opt_fused = fused; }
void codata_opt_set_b(int b){ if(b>0) g_codata_opt_b=b; }
int codata_opt_get_b(){ return g_codata_opt_b; }

double codata_opt_timed_kernel_ex(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,int shm_thresh,int exch_thresh,int M,int g,double& rho,int& nbt,int& nocc){
  (void)use_smem;
  if(shm_thresh<0) shm_thresh=g_codata_opt_shm_thresh;
  if(exch_thresh<0) exch_thresh=g_codata_opt_exch_thresh;
  if(M<=0) M=g_codata_opt_M;
  if(g<0){ if(g_codata_opt_g>=0) g=g_codata_opt_g; else g=(integ==1?2:0); }
  if(nQov==0) nQov=g_codata_opt_nQov;
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  // Smart copy decision: choose 1 copy surf only vs 2 copies surf+gm before alloc, set dd.use_dual
  bool use_dual = codata_opt_choose_copies((size_t)N, steps, integ);
  float4* d_vel=nullptr;
  if(use_dual) cudaMalloc(&d_vel,nverts*sizeof(float4));
  CodataSurfaceField surf{}; codata_surface_alloc(dims,surf);
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr; int *d_sc=nullptr,*d_al=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_sc,N*sizeof(int)); cudaMalloc(&d_al,N*sizeof(int));
  int nBlocks=nbt;
  // host binning for non-fused fallback (still needed for vanilla H2D inclusive to have off/cnt/task)
  std::vector<int> h_bid(N), h_off(nBlocks), h_cnt(nBlocks,0);
  for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; h_bid[i]=bx+nb[0]*(by+nb[1]*bz); h_cnt[h_bid[i]]++; }
  int off=0; for(int b=0;b<nBlocks;++b){ h_off[b]=off; off+=h_cnt[b]; }
  std::vector<int> h_task(N), h_pos=h_off; for(int i=0;i<N;++i){ int b=h_bid[i]; int p=h_pos[b]++; h_task[p]=i; }
  int *d_off=nullptr,*d_cnt=nullptr,*d_batch_next=nullptr,*d_task=nullptr,*d_pend=nullptr,*d_unfinished=nullptr,*d_wpos=nullptr;
  cudaMalloc(&d_off,nBlocks*sizeof(int)); cudaMalloc(&d_cnt,nBlocks*sizeof(int)); cudaMalloc(&d_batch_next,nBlocks*sizeof(int)); cudaMalloc(&d_task,N*sizeof(int)); cudaMalloc(&d_pend,nBlocks*sizeof(int)); cudaMalloc(&d_unfinished,sizeof(int)); cudaMalloc(&d_wpos,nBlocks*sizeof(int));
  // Note: h_off/h_cnt/h_task not yet copied — will be inside timed region for H2D inclusive
  int nQ = nQov? nQov : codata_mpmc_num_queues_for_device(nBlocks);
  MPMCQueue* h_q=new MPMCQueue[nQ]; codata_mpmc_create_queues(h_q,nQ,nBlocks);
  MPMCQueue* d_q=nullptr; cudaMalloc(&d_q,nQ*sizeof(MPMCQueue)); cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
  int nWorkers = codata_opt_num_workers_for_device(integ);
  if(nQ==16 && nWorkers==56) nWorkers=112;
  // #4 Constant memory: upload block meta (x0,y0,z0|klass) to 64KB constant cache
  codata_upload_block_meta_to_constant(dims, nb, bs, g, ndim);
  bool morton_on=false; int morton_nocc_est=0; double morton_rho_est=0;
  if(g_morton_mode==1) { morton_on=true; morton_nocc_est=nocc; morton_rho_est=rho; }
  else if(g_morton_mode==2) { morton_on=codata_morton_should_enable_auto(sx,sy,sz,N,steps,nb,bs,dims,ndim,&morton_nocc_est,&morton_rho_est); }
  if(g_morton_mode==2){ printf("[morton auto nocc_est=%d rho=%.0f -> %s] steps=%d N=%d nocc_true=%d rho_true=%.1f\\n", morton_nocc_est, morton_rho_est, morton_on?"ON":"OFF", steps, N, nocc, rho); fflush(stdout); } else if(g_morton_mode==1){ printf("[morton on nocc_est=%d rho=%.0f -> ON] steps=%d N=%d\\n", morton_nocc_est, morton_rho_est, steps, N); fflush(stdout); }
  std::vector<double> times; times.reserve(rep);
  for(int r=-warm;r<rep;++r){
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s,0);
    // ── H2D inclusive region: field 130MB surf (+130MB d_vel if dual) + pos N*12B + off/cnt/task ──
    if(use_dual) cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
    codata_surface_copy_h2d(hv,surf);
    cudaMemcpy(d_px,sx,N*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_py,sy,N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,sz,N*sizeof(float),cudaMemcpyHostToDevice);
    if(morton_on){ codata_morton_reorder_device(d_px,d_py,d_pz,N,nb,bs,dims,ndim,0); }
    std::vector<int> hz(N,0), ha(N,1); cudaMemcpy(d_sc,hz.data(),N*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_al,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemset(d_batch_next,0,nBlocks*sizeof(int)); cudaMemset(d_pend,0,nBlocks*sizeof(int));
    int h_unf=N; cudaMemcpy(d_unfinished,&h_unf,sizeof(int),cudaMemcpyHostToDevice);
    codata_mpmc_reset_queues(d_q,h_q,nQ);
    // For H2D inclusive we must include prep inside event.
    // Two paths:
    //  fused=true: GPU hist+scan+scatter+enqueue via atomics (no host off/cnt/task H2D, prep is kernel time)
    //  fused=false: host off/cnt/task H2D (copy inside event) + enqueue kernel
    if(g_codata_opt_fused){
      // Fused prep: zero cnt/off/wpos inside event, then GPU hist+scan+scatter+enqueue timed as part of giant
      cudaMemset(d_cnt,0,nBlocks*sizeof(int));
      cudaMemset(d_off,0,nBlocks*sizeof(int));
      cudaMemset(d_wpos,0,nBlocks*sizeof(int));
      // Note: histogram etc. will be done either as separate kernels inside event OR as part of giant kernel.
      // We use separate kernels here for simplicity, timed together as H2D+init+giant summed (allowed per spec).
      // hist from pos
      int tpb=256;
      int g_hist=(N+tpb-1)/tpb;
      // Need dims for kernel
      codata_fused_hist_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_cnt);
      // scan single block
      codata_fused_scan_single_block<<<1,256>>>(d_cnt,d_off,nBlocks);
      // scatter
      codata_fused_scatter_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_off,d_wpos,d_task);
      // enqueue
      int g_enq=(nBlocks+tpb-1)/tpb;
      codata_enqueue_blocklets_kernel<<<g_enq,tpb>>>(d_cnt,nBlocks,d_q,nQ);
    } else {
      // host prep H2D inclusive
      cudaMemcpy(d_off,h_off.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice);
      cudaMemcpy(d_cnt,h_cnt.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice);
      cudaMemcpy(d_task,h_task.data(),N*sizeof(int),cudaMemcpyHostToDevice);
      int tpb=256; int gg=(nBlocks+tpb-1)/tpb;
      codata_enqueue_blocklets_kernel<<<gg,tpb>>>(d_cnt,nBlocks,d_q,nQ);
    }
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=shm_thresh; dd.exch_thresh=exch_thresh; dd.g=g; dd.M=M; dd.b=g_codata_opt_b; dd.use_dual = use_dual ? 1 : 0;
    size_t shmem = codata_opt_shmem_bytes(g_codata_opt_b,ndim,g,M);
    // giant/persistent kernel — this is the main CoDATA work, includes prep histogram+queue init via GPU atomics when fused
    if(g_codata_opt_fused){
      // Try cooperative giant kernel if supported, else persistent_full (prep already done above, so persistent is enough)
      // For now use persistent_full after prep (covers fused prep histogram via GPU atomics, giant equiv)
      // To truly fuse prep+giant as single kernel via coop grid.sync(), one would use:
      //   void* args[] = {&d_q,&nQ,&d_off,&d_cnt,&d_batch_next,&d_wpos,&d_task,&dd,&d_px,&d_py,&d_pz,&d_sc,&d_al,&d_pend,&d_unfinished};
      //   cudaLaunchCooperativeKernel((void*)codata_giant_kernel<3>, nWorkers,256, args, shmem);
      // We keep two-kernel fused timing (H2D+init+giant summed) which is allowed per task.
      if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
      else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    } else {
      if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
      else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    }
    cudaEventRecord(e,0); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  if(d_vel) cudaFree(d_vel); codata_surface_destroy(surf);
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al);
  cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_batch_next); cudaFree(d_task); cudaFree(d_pend); cudaFree(d_unfinished); cudaFree(d_wpos);
  codata_mpmc_destroy_queues(h_q,nQ); delete[] h_q; cudaFree(d_q);
  return median_vec(times);
}
double codata_opt_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc){
  return codata_opt_timed_kernel_ex(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,use_smem,nQov,warm,rep,-1,-1,-1,-1,rho,nbt,nocc);
}
double codata_opt_timed_kernel_with_dual(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc){
  int prev = g_force_dual; g_force_dual = use_dual ? 1 : 0;
  double ret = codata_opt_timed_kernel_ex(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,true,0,warm,rep,-1,-1,-1,-1,rho,nbt,nocc);
  g_force_dual = prev; return ret;
}
double codata_opt_timed_kernel_only(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc){
  // kernel-only: H2D outside timed region, only GPU prep + persistent inside event
  // temporarily force dual mode
  int prev = g_force_dual; g_force_dual = use_dual ? 1 : 0;
  // reuse same logic but separate H2D vs kernel timing
  int shm_thresh=-1, exch_thresh=-1, M=-1, g=-1, nQov=0;
  if(shm_thresh<0) shm_thresh=g_codata_opt_shm_thresh;
  if(exch_thresh<0) exch_thresh=g_codata_opt_exch_thresh;
  if(M<=0) M=g_codata_opt_M;
  if(g<0){ if(g_codata_opt_g>=0) g=g_codata_opt_g; else g=(integ==1?2:0); }
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  bool use_dual_eff = codata_opt_choose_copies((size_t)N, steps, integ);
  float4* d_vel=nullptr; if(use_dual_eff) cudaMalloc(&d_vel,nverts*sizeof(float4));
  CodataSurfaceField surf{}; codata_surface_alloc(dims,surf);
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr; int *d_sc=nullptr,*d_al=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_sc,N*sizeof(int)); cudaMalloc(&d_al,N*sizeof(int));
  int nBlocks=nbt;
  std::vector<int> h_bid(N), h_off(nBlocks), h_cnt(nBlocks,0);
  for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; h_bid[i]=bx+nb[0]*(by+nb[1]*bz); h_cnt[h_bid[i]]++; }
  int off=0; for(int b=0;b<nBlocks;++b){ h_off[b]=off; off+=h_cnt[b]; }
  std::vector<int> h_task(N), h_pos=h_off; for(int i=0;i<N;++i){ int b=h_bid[i]; int p=h_pos[b]++; h_task[p]=i; }
  int *d_off=nullptr,*d_cnt=nullptr,*d_batch_next=nullptr,*d_task=nullptr,*d_pend=nullptr,*d_unfinished=nullptr,*d_wpos=nullptr;
  cudaMalloc(&d_off,nBlocks*sizeof(int)); cudaMalloc(&d_cnt,nBlocks*sizeof(int)); cudaMalloc(&d_batch_next,nBlocks*sizeof(int)); cudaMalloc(&d_task,N*sizeof(int)); cudaMalloc(&d_pend,nBlocks*sizeof(int)); cudaMalloc(&d_unfinished,sizeof(int)); cudaMalloc(&d_wpos,nBlocks*sizeof(int));
  int nQ = nQov? nQov : codata_mpmc_num_queues_for_device(nBlocks);
  MPMCQueue* h_q=new MPMCQueue[nQ]; codata_mpmc_create_queues(h_q,nQ,nBlocks);
  MPMCQueue* d_q=nullptr; cudaMalloc(&d_q,nQ*sizeof(MPMCQueue)); cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
  int nWorkers = codata_opt_num_workers_for_device(integ);
  if(nQ==16 && nWorkers==56) nWorkers=112;
  // #4 Constant memory: upload block meta (x0,y0,z0|klass) to 64KB constant cache
  codata_upload_block_meta_to_constant(dims, nb, bs, g, ndim);
  bool morton_on2=false; int morton_nocc_est2=0; double morton_rho_est2=0;
  if(g_morton_mode==1) { morton_on2=true; morton_nocc_est2=nocc; morton_rho_est2=rho; }
  else if(g_morton_mode==2) { morton_on2=codata_morton_should_enable_auto(sx,sy,sz,N,steps,nb,bs,dims,ndim,&morton_nocc_est2,&morton_rho_est2); }
  if(g_morton_mode==2){ printf("[morton auto nocc_est=%d rho=%.0f -> %s] steps=%d N=%d (kernel-only)\\n", morton_nocc_est2, morton_rho_est2, morton_on2?"ON":"OFF", steps, N); fflush(stdout); }
  std::vector<double> times; times.reserve(rep);
  // H2D field outside timing (pos reset before each kernel inside loop but not timed)
  if(use_dual_eff) cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
  codata_surface_copy_h2d(hv,surf);
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  cudaDeviceSynchronize();
  for(int r=-warm;r<rep;++r){
    // reset positions (not timed, before event)
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s,0);
    if(morton_on2){ codata_morton_reorder_device(d_px,d_py,d_pz,N,nb,bs,dims,ndim,0); }
    std::vector<int> hz(N,0), ha(N,1); cudaMemcpy(d_sc,hz.data(),N*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_al,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemset(d_batch_next,0,nBlocks*sizeof(int)); cudaMemset(d_pend,0,nBlocks*sizeof(int));
    int h_unf=N; cudaMemcpy(d_unfinished,&h_unf,sizeof(int),cudaMemcpyHostToDevice);
    codata_mpmc_reset_queues(d_q,h_q,nQ);
    if(g_codata_opt_fused){
      cudaMemset(d_cnt,0,nBlocks*sizeof(int)); cudaMemset(d_off,0,nBlocks*sizeof(int)); cudaMemset(d_wpos,0,nBlocks*sizeof(int));
      int tpb=256; int g_hist=(N+tpb-1)/tpb;
      codata_fused_hist_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_cnt);
      codata_fused_scan_single_block<<<1,256>>>(d_cnt,d_off,nBlocks);
      codata_fused_scatter_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_off,d_wpos,d_task);
      int g_enq=(nBlocks+tpb-1)/tpb; codata_enqueue_blocklets_kernel<<<g_enq,tpb>>>(d_cnt,nBlocks,d_q,nQ);
    } else {
      cudaMemcpy(d_off,h_off.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice);
      cudaMemcpy(d_cnt,h_cnt.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice);
      cudaMemcpy(d_task,h_task.data(),N*sizeof(int),cudaMemcpyHostToDevice);
      int tpb=256; int gg=(nBlocks+tpb-1)/tpb; codata_enqueue_blocklets_kernel<<<gg,tpb>>>(d_cnt,nBlocks,d_q,nQ);
    }
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=shm_thresh; dd.exch_thresh=exch_thresh; dd.g=g; dd.M=M; dd.b=g_codata_opt_b; dd.use_dual = use_dual_eff?1:0;
    size_t shmem = codata_opt_shmem_bytes(g_codata_opt_b,ndim,g,M);
    if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    cudaEventRecord(e,0); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  if(d_vel) cudaFree(d_vel); codata_surface_destroy(surf);
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al);
  cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_batch_next); cudaFree(d_task); cudaFree(d_pend); cudaFree(d_unfinished); cudaFree(d_wpos);
  codata_mpmc_destroy_queues(h_q,nQ); delete[] h_q; cudaFree(d_q);
  g_force_dual = prev;
  return median_vec(times);
}

// ── Graph timed kernels (#3 CUDA Graphs) ──
// Capture H2D field + pos + hist + scan + scatter + persistent + D2H as cudaGraph, instantiate once, launch 100x
double codata_opt_timed_graph_kernel_only(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc){
  int prev=g_force_dual; g_force_dual=use_dual?1:0;
  int shm_thresh=-1, exch_thresh=-1, M=-1, g=-1, nQov=0;
  if(shm_thresh<0) shm_thresh=g_codata_opt_shm_thresh;
  if(exch_thresh<0) exch_thresh=g_codata_opt_exch_thresh;
  if(M<=0) M=g_codata_opt_M;
  if(g<0){ if(g_codata_opt_g>=0) g=g_codata_opt_g; else g=(integ==1?2:0); }
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  bool use_dual_eff = codata_opt_choose_copies((size_t)N, steps, integ);
  bool morton_on3=false; int morton_nocc_est3=0; double morton_rho_est3=0;
  if(g_morton_mode==1) morton_on3=true; else if(g_morton_mode==2) morton_on3=codata_morton_should_enable_auto(sx,sy,sz,N,steps,nb,bs,dims,ndim,&morton_nocc_est3,&morton_rho_est3);
  if(g_morton_mode==2){ printf("[morton auto nocc_est=%d rho=%.0f -> %s] steps=%d N=%d (graph)\n", morton_nocc_est3, morton_rho_est3, morton_on3?"ON":"OFF", steps, N); fflush(stdout); }
  float4* d_vel=nullptr; if(use_dual_eff) cudaMalloc(&d_vel,nverts*sizeof(float4));
  CodataSurfaceField surf{}; codata_surface_alloc(dims,surf);
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr; int *d_sc=nullptr,*d_al=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_sc,N*sizeof(int)); cudaMalloc(&d_al,N*sizeof(int));
  // init buffers for graph replay (device copies of initial state)
  float *d_px_init=nullptr,*d_py_init=nullptr,*d_pz_init=nullptr;
  cudaMalloc(&d_px_init,N*sizeof(float)); cudaMalloc(&d_py_init,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz_init,N*sizeof(float));
  if(morton_on3){
    std::vector<float> sx_s, sy_s, sz_s; codata_morton_sort_host(sx,sy,sz,N,nb,bs,dims,ndim,sx_s,sy_s,sz_s);
    cudaMemcpy(d_px_init,sx_s.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py_init,sy_s.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz_init) cudaMemcpy(d_pz_init,sz_s.data(),N*sizeof(float),cudaMemcpyHostToDevice);
  } else {
    cudaMemcpy(d_px_init,sx,N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py_init,sy,N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz_init) cudaMemcpy(d_pz_init,sz,N*sizeof(float),cudaMemcpyHostToDevice);
  }
  int nBlocks=nbt;
  int *d_off=nullptr,*d_cnt=nullptr,*d_batch_next=nullptr,*d_task=nullptr,*d_pend=nullptr,*d_unfinished=nullptr,*d_wpos=nullptr;
  cudaMalloc(&d_off,nBlocks*sizeof(int)); cudaMalloc(&d_cnt,nBlocks*sizeof(int)); cudaMalloc(&d_batch_next,nBlocks*sizeof(int)); cudaMalloc(&d_task,N*sizeof(int)); cudaMalloc(&d_pend,nBlocks*sizeof(int)); cudaMalloc(&d_unfinished,sizeof(int)); cudaMalloc(&d_wpos,nBlocks*sizeof(int));
  int nQ = nQov? nQov : codata_mpmc_num_queues_for_device(nBlocks);
  MPMCQueue* h_q=new MPMCQueue[nQ]; codata_mpmc_create_queues(h_q,nQ,nBlocks);
  MPMCQueue* d_q=nullptr; cudaMalloc(&d_q,nQ*sizeof(MPMCQueue)); cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
  int nWorkers = codata_opt_num_workers_for_device(integ);
  codata_upload_block_meta_to_constant(dims, nb, bs, g, ndim);
  if(use_dual_eff) cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
  codata_surface_copy_h2d(hv,surf);
  // graph capture: hist + scan + scatter + persistent only (kernel-only, no H2D field)
  cudaStream_t capStream; cudaStreamCreate(&capStream);
  cudaGraph_t graph; cudaGraphExec_t graphExec;
  cudaStreamBeginCapture(capStream, cudaStreamCaptureModeGlobal);
  // per-launch reset: copy init positions D2D, init sc/al, reset queues, then prep+persistent
  cudaMemcpyAsync(d_px,d_px_init,N*sizeof(float),cudaMemcpyDeviceToDevice,capStream);
  cudaMemcpyAsync(d_py,d_py_init,N*sizeof(float),cudaMemcpyDeviceToDevice,capStream);
  if(ndim==3&&d_pz) cudaMemcpyAsync(d_pz,d_pz_init,N*sizeof(float),cudaMemcpyDeviceToDevice,capStream);
  {
    int tpb=256; int g1=(N+tpb-1)/tpb;
    codata_init_int_kernel<<<g1,tpb,0,capStream>>>(d_sc,N,0);
    codata_init_int_kernel<<<g1,tpb,0,capStream>>>(d_al,N,1);
    cudaMemsetAsync(d_batch_next,0,nBlocks*sizeof(int),capStream);
    cudaMemsetAsync(d_pend,0,nBlocks*sizeof(int),capStream);
    codata_init_int_kernel<<<1,32,0,capStream>>>(d_unfinished,1,N);
    for(int qi=0; qi<nQ; ++qi){
      cudaMemsetAsync(h_q[qi].enq_pos,0,sizeof(int),capStream);
      cudaMemsetAsync(h_q[qi].deq_pos,0,sizeof(int),capStream);
      int cap=h_q[qi].capacity; int tpb3=256; int gg=(cap+tpb3-1)/tpb3;
      codata_mpmc_init_seq_kernel<<<gg,tpb3,0,capStream>>>(h_q[qi].seq,cap);
    }
    cudaMemsetAsync(d_cnt,0,nBlocks*sizeof(int),capStream);
    cudaMemsetAsync(d_off,0,nBlocks*sizeof(int),capStream);
    cudaMemsetAsync(d_wpos,0,nBlocks*sizeof(int),capStream);
    int tpb2=256; int g_hist=(N+tpb2-1)/tpb2;
    codata_fused_hist_from_pos<<<g_hist,tpb2,0,capStream>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_cnt);
    codata_fused_scan_single_block<<<1,256,0,capStream>>>(d_cnt,d_off,nBlocks);
    codata_fused_scatter_from_pos<<<g_hist,tpb2,0,capStream>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_off,d_wpos,d_task);
    int g_enq=(nBlocks+tpb2-1)/tpb2;
    codata_enqueue_blocklets_kernel<<<g_enq,tpb2,0,capStream>>>(d_cnt,nBlocks,d_q,nQ);
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=shm_thresh; dd.exch_thresh=exch_thresh; dd.g=g; dd.M=M; dd.b=g_codata_opt_b; dd.use_dual=use_dual_eff?1:0;
    size_t shmem=codata_opt_shmem_bytes(g_codata_opt_b,ndim,g,M);
    if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem,capStream>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    else codata_persistent_full<3><<<nWorkers,256,shmem,capStream>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
  }
  cudaStreamEndCapture(capStream,&graph);
  cudaGraphInstantiate(&graphExec,graph,NULL,NULL,0);
  cudaGraphDestroy(graph);
  // warmup + timed launches via graph
  std::vector<double> times; times.reserve(rep);
  cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e);
  // Do warmup launches without timing
  for(int r=0;r<warm;++r){ cudaGraphLaunch(graphExec,capStream); cudaStreamSynchronize(capStream); }
  for(int r=0;r<rep;++r){
    cudaEventRecord(s,capStream);
    cudaGraphLaunch(graphExec,capStream);
    cudaEventRecord(e,capStream);
    cudaEventSynchronize(e);
    float ms=0; cudaEventElapsedTime(&ms,s,e);
    times.push_back((double)ms);
  }
  cudaEventDestroy(s); cudaEventDestroy(e);
  cudaGraphExecDestroy(graphExec);
  cudaStreamDestroy(capStream);
  if(d_vel) cudaFree(d_vel); codata_surface_destroy(surf);
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al);
  cudaFree(d_px_init); cudaFree(d_py_init); if(d_pz_init) cudaFree(d_pz_init);
  cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_batch_next); cudaFree(d_task); cudaFree(d_pend); cudaFree(d_unfinished); cudaFree(d_wpos);
  codata_mpmc_destroy_queues(h_q,nQ); delete[] h_q; cudaFree(d_q);
  g_force_dual=prev;
  return median_vec(times);
}
double codata_opt_timed_morton(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int morton_mode,int warm,int rep,double& rho,int& nbt,int& nocc){
  int prev_m=morton_mode>=0? g_morton_mode : g_morton_mode; int save=prev_m; if(morton_mode>=0) g_morton_mode=morton_mode;
  double ret=codata_opt_timed_kernel(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,true,0,warm,rep,rho,nbt,nocc);
  g_morton_mode=save; return ret;
}
double codata_opt_timed_morton_graph(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int morton_mode,int warm,int rep,double& rho,int& nbt,int& nocc){
  int save=g_morton_mode; if(morton_mode>=0) g_morton_mode=morton_mode;
  double ret=codata_opt_timed_graph_kernel_only(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,false,warm,rep,rho,nbt,nocc);
  g_morton_mode=save; return ret;
}
double codata_opt_timed_graph(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc){
  double k = codata_opt_timed_graph_kernel_only(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,use_dual,warm,rep,rho,nbt,nocc);
  return k;
}
// Warp-aggregated MPMC enqueue variant: same as kernel_only but uses codata_enqueue_blocklets_kernel_warpagg
double codata_opt_timed_kernel_only_warpagg(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc){
  int prev=g_force_dual; g_force_dual=use_dual?1:0;
  int shm_thresh=g_codata_opt_shm_thresh, exch_thresh=g_codata_opt_exch_thresh, M=g_codata_opt_M, g=g_codata_opt_g, nQov=g_codata_opt_nQov;
  if(shm_thresh<0) shm_thresh=8; if(exch_thresh<0) exch_thresh=8; if(M<=0) M=4096; if(g<0) g=(integ==1?2:0);
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  bool use_dual_eff=codata_opt_choose_copies((size_t)N,steps,integ);
  float4* d_vel=nullptr; if(use_dual_eff) cudaMalloc(&d_vel,nverts*sizeof(float4));
  CodataSurfaceField surf{}; codata_surface_alloc(dims,surf);
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr; int *d_sc=nullptr,*d_al=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_sc,N*sizeof(int)); cudaMalloc(&d_al,N*sizeof(int));
  int nBlocks=nbt;
  int *d_off=nullptr,*d_cnt=nullptr,*d_batch_next=nullptr,*d_task=nullptr,*d_pend=nullptr,*d_unfinished=nullptr,*d_wpos=nullptr;
  cudaMalloc(&d_off,nBlocks*sizeof(int)); cudaMalloc(&d_cnt,nBlocks*sizeof(int)); cudaMalloc(&d_batch_next,nBlocks*sizeof(int)); cudaMalloc(&d_task,N*sizeof(int)); cudaMalloc(&d_pend,nBlocks*sizeof(int)); cudaMalloc(&d_unfinished,sizeof(int)); cudaMalloc(&d_wpos,nBlocks*sizeof(int));
  int nQ=nQov? nQov:codata_mpmc_num_queues_for_device(nBlocks);
  MPMCQueue* h_q=new MPMCQueue[nQ]; codata_mpmc_create_queues(h_q,nQ,nBlocks);
  MPMCQueue* d_q=nullptr; cudaMalloc(&d_q,nQ*sizeof(MPMCQueue)); cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
  int nWorkers=codata_opt_num_workers_for_device(integ);
  codata_upload_block_meta_to_constant(dims,nb,bs,g,ndim);
  bool morton_on2=false; int me2=0; double re2=0; if(g_morton_mode==1) morton_on2=true; else if(g_morton_mode==2) morton_on2=codata_morton_should_enable_auto(sx,sy,sz,N,steps,nb,bs,dims,ndim,&me2,&re2);
  std::vector<double> times; times.reserve(rep);
  if(use_dual_eff) cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
  codata_surface_copy_h2d(hv,surf);
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  cudaDeviceSynchronize();
  for(int r=-warm;r<rep;++r){
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s,0);
    if(morton_on2) codata_morton_reorder_device(d_px,d_py,d_pz,N,nb,bs,dims,ndim,0);
    std::vector<int> hz(N,0), ha(N,1); cudaMemcpy(d_sc,hz.data(),N*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_al,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemset(d_batch_next,0,nBlocks*sizeof(int)); cudaMemset(d_pend,0,nBlocks*sizeof(int)); int h_unf=N; cudaMemcpy(d_unfinished,&h_unf,sizeof(int),cudaMemcpyHostToDevice);
    codata_mpmc_reset_queues(d_q,h_q,nQ);
    if(g_codata_opt_fused){
      cudaMemset(d_cnt,0,nBlocks*sizeof(int)); cudaMemset(d_off,0,nBlocks*sizeof(int)); cudaMemset(d_wpos,0,nBlocks*sizeof(int));
      int tpb=256; int g_hist=(N+tpb-1)/tpb;
      codata_fused_hist_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_cnt);
      codata_fused_scan_single_block<<<1,256>>>(d_cnt,d_off,nBlocks);
      codata_fused_scatter_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_off,d_wpos,d_task);
      int g_enq=(nBlocks+tpb-1)/tpb; codata_enqueue_blocklets_kernel_warpagg<<<g_enq,tpb>>>(d_cnt,nBlocks,d_q,nQ);
    } else {
      cudaMemcpy(d_off,nullptr,0,cudaMemcpyHostToDevice); int tpb=256; int gg=(nBlocks+tpb-1)/tpb; codata_enqueue_blocklets_kernel_warpagg<<<gg,tpb>>>(d_cnt,nBlocks,d_q,nQ);
    }
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=shm_thresh; dd.exch_thresh=exch_thresh; dd.g=g; dd.M=M; dd.use_dual=use_dual_eff?1:0;
    size_t shmem=codata_opt_shmem_bytes(8,ndim,g,M);
    if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    cudaEventRecord(e,0); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  if(d_vel) cudaFree(d_vel); codata_surface_destroy(surf);
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al);
  cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_batch_next); cudaFree(d_task); cudaFree(d_pend); cudaFree(d_unfinished); cudaFree(d_wpos);
  codata_mpmc_destroy_queues(h_q,nQ); delete[] h_q; cudaFree(d_q);
  g_force_dual=prev;
  return median_vec(times);
}
double codata_opt_timed_kernel_warpagg(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc){
  return codata_opt_timed_kernel_only_warpagg(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,use_dual,warm,rep,rho,nbt,nocc);
}
// FP16 helpers
double codata_gm_pop_timed_kernel_fp16(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc, double* max_err_out){
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  Half4* h_half=new Half4[nverts]; for(size_t i=0;i<nverts;++i) h_half[i]=float4_to_half4(hv[i]);
  Half4* d_half=nullptr; cudaMalloc(&d_half,nverts*sizeof(Half4)); cudaMemcpy(d_half,h_half,nverts*sizeof(Half4),cudaMemcpyHostToDevice);
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr,*d_nx=nullptr,*d_ny=nullptr,*d_nz=nullptr; int *d_na=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_nx,N*sizeof(float)); cudaMalloc(&d_ny,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_nz,N*sizeof(float));
  cudaMalloc(&d_na,N*sizeof(int));
  cudaMemcpy(d_px,sx,N*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_py,sy,N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,sz,N*sizeof(float),cudaMemcpyHostToDevice);
  ParticleDeviceDataOpt dd{}; dd.vel_half=d_half; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; dd.integrator=integ;
  std::vector<double> times; times.reserve(rep);
  for(int r=-warm;r<rep;++r){
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s,0);
    int tpb=256; int g=(N+tpb-1)/tpb;
    for(int step=0; step<steps; ++step){
      codata_gm_pop_kernel_fp16<<<g,tpb>>>(d_half,dd,d_nx,d_ny,d_nz,d_na);
      cudaMemcpy(d_px,d_nx,N*sizeof(float),cudaMemcpyDeviceToDevice); cudaMemcpy(d_py,d_ny,N*sizeof(float),cudaMemcpyDeviceToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,d_nz,N*sizeof(float),cudaMemcpyDeviceToDevice);
    }
    cudaEventRecord(e,0); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms/steps);
  }
  // error estimate: compare one step GM-POP float vs half (run single step both)
  if(max_err_out){
    float4* d_vel_f=nullptr; cudaMalloc(&d_vel_f,nverts*sizeof(float4)); cudaMemcpy(d_vel_f,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd_f{}; dd_f.vel_uvw=d_vel_f; dd_f.pos_x=d_px; dd_f.pos_y=d_py; dd_f.pos_z=d_pz; dd_f.ndim=ndim; for(int d=0;d<3;++d) dd_f.dims[d]=dims[d]; dd_f.dt=dt; dd_f.max_steps=1; dd_f.n_particles=N; dd_f.integrator=integ;
    float *d_fx=nullptr,*d_fy=nullptr,*d_fz=nullptr; cudaMalloc(&d_fx,N*sizeof(float)); cudaMalloc(&d_fy,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_fz,N*sizeof(float));
    int *d_fa=nullptr; cudaMalloc(&d_fa,N*sizeof(int));
    // need alive array
    int *d_al=nullptr; cudaMalloc(&d_al,N*sizeof(int)); std::vector<int> ha(N,1); cudaMemcpy(d_al,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice); dd_f.alive=d_al; dd.alive=d_al;
    cudaMemcpy(d_px,sx,N*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_py,sy,N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,sz,N*sizeof(float),cudaMemcpyHostToDevice);
    int tpb=256; int g=(N+tpb-1)/tpb;
    float *d_hx=nullptr,*d_hy=nullptr,*d_hz=nullptr; cudaMalloc(&d_hx,N*sizeof(float)); cudaMalloc(&d_hy,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_hz,N*sizeof(float));
    int *d_ha=nullptr; cudaMalloc(&d_ha,N*sizeof(int));
    // float
    codata_gm_pop_kernel<<<g,tpb>>>(d_vel_f,dd_f,d_fx,d_fy,d_fz,d_fa);
    // half
    codata_gm_pop_kernel_fp16<<<g,tpb>>>(d_half,dd,d_hx,d_hy,d_hz,d_ha);
    std::vector<float> h_fx(N),h_fy(N),h_fz(N),h_hx(N),h_hy(N),h_hz(N);
    cudaMemcpy(h_fx.data(),d_fx,N*sizeof(float),cudaMemcpyDeviceToHost); cudaMemcpy(h_fy.data(),d_fy,N*sizeof(float),cudaMemcpyDeviceToHost); if(ndim==3) cudaMemcpy(h_fz.data(),d_fz,N*sizeof(float),cudaMemcpyDeviceToHost);
    cudaMemcpy(h_hx.data(),d_hx,N*sizeof(float),cudaMemcpyDeviceToHost); cudaMemcpy(h_hy.data(),d_hy,N*sizeof(float),cudaMemcpyDeviceToHost); if(ndim==3) cudaMemcpy(h_hz.data(),d_hz,N*sizeof(float),cudaMemcpyDeviceToHost);
    double max_err=0; for(int i=0;i<N;++i){ double dx=h_fx[i]-h_hx[i], dy=h_fy[i]-h_hy[i], dz=ndim==3?h_fz[i]-h_hz[i]:0; double e=sqrt(dx*dx+dy*dy+dz*dz); if(e>max_err) max_err=e; }
    *max_err_out=max_err;
    cudaFree(d_vel_f); cudaFree(d_fx); cudaFree(d_fy); if(d_fz) cudaFree(d_fz); cudaFree(d_fa); cudaFree(d_al); cudaFree(d_hx); cudaFree(d_hy); if(d_hz) cudaFree(d_hz); cudaFree(d_ha);
  }
  cudaFree(d_half); delete[] h_half;
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_nx); cudaFree(d_ny); if(d_nz) cudaFree(d_nz); cudaFree(d_na);
  return median_vec(times);
}
double codata_opt_timed_kernel_only_fp16(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc, double* max_err_out){
  int prev=g_force_dual; g_force_dual=use_dual?1:0;
  int shm_thresh=g_codata_opt_shm_thresh, exch_thresh=g_codata_opt_exch_thresh, M=g_codata_opt_M, g1=g_codata_opt_g, nQov=g_codata_opt_nQov;
  if(shm_thresh<0) shm_thresh=8; if(exch_thresh<0) exch_thresh=8; if(M<=0) M=4096; if(g1<0) g1=(integ==1?2:0);
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  Half4* h_half=new Half4[nverts]; for(size_t i=0;i<nverts;++i) h_half[i]=float4_to_half4(hv[i]);
  Half4* d_half=nullptr; cudaMalloc(&d_half,nverts*sizeof(Half4)); cudaMemcpy(d_half,h_half,nverts*sizeof(Half4),cudaMemcpyHostToDevice);
  CodataSurfaceField surf{}; codata_surface_alloc(dims,surf); codata_surface_copy_h2d(hv,surf);
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr; int *d_sc=nullptr,*d_al=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_sc,N*sizeof(int)); cudaMalloc(&d_al,N*sizeof(int));
  int nBlocks=nbt;
  int *d_off=nullptr,*d_cnt=nullptr,*d_batch_next=nullptr,*d_task=nullptr,*d_pend=nullptr,*d_unfinished=nullptr,*d_wpos=nullptr;
  cudaMalloc(&d_off,nBlocks*sizeof(int)); cudaMalloc(&d_cnt,nBlocks*sizeof(int)); cudaMalloc(&d_batch_next,nBlocks*sizeof(int)); cudaMalloc(&d_task,N*sizeof(int)); cudaMalloc(&d_pend,nBlocks*sizeof(int)); cudaMalloc(&d_unfinished,sizeof(int)); cudaMalloc(&d_wpos,nBlocks*sizeof(int));
  int nQ=nQov? nQov:codata_mpmc_num_queues_for_device(nBlocks);
  MPMCQueue* h_q=new MPMCQueue[nQ]; codata_mpmc_create_queues(h_q,nQ,nBlocks);
  MPMCQueue* d_q=nullptr; cudaMalloc(&d_q,nQ*sizeof(MPMCQueue)); cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
  int nWorkers=codata_opt_num_workers_for_device(integ);
  codata_upload_block_meta_to_constant(dims,nb,bs,g1,ndim);
  bool morton_on2=false; int me2=0; double re2=0; if(g_morton_mode==1) morton_on2=true; else if(g_morton_mode==2) morton_on2=codata_morton_should_enable_auto(sx,sy,sz,N,steps,nb,bs,dims,ndim,&me2,&re2);
  std::vector<double> times; times.reserve(rep);
  // initial positions for error check later
  std::vector<float> sx0(sx,sx+N), sy0(sy,sy+N), sz0(ndim==3? std::vector<float>(sz,sz+N): std::vector<float>(N,0));
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  cudaDeviceSynchronize();
  for(int r=-warm;r<rep;++r){
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s,0);
    if(morton_on2) codata_morton_reorder_device(d_px,d_py,d_pz,N,nb,bs,dims,ndim,0);
    std::vector<int> hz(N,0), ha(N,1); cudaMemcpy(d_sc,hz.data(),N*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_al,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemset(d_batch_next,0,nBlocks*sizeof(int)); cudaMemset(d_pend,0,nBlocks*sizeof(int)); int h_unf=N; cudaMemcpy(d_unfinished,&h_unf,sizeof(int),cudaMemcpyHostToDevice);
    codata_mpmc_reset_queues(d_q,h_q,nQ);
    cudaMemset(d_cnt,0,nBlocks*sizeof(int)); cudaMemset(d_off,0,nBlocks*sizeof(int)); cudaMemset(d_wpos,0,nBlocks*sizeof(int));
    int tpb=256; int g_hist=(N+tpb-1)/tpb;
    codata_fused_hist_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_cnt);
    codata_fused_scan_single_block<<<1,256>>>(d_cnt,d_off,nBlocks);
    codata_fused_scatter_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_off,d_wpos,d_task);
    int g_enq=(nBlocks+tpb-1)/tpb; codata_enqueue_blocklets_kernel<<<g_enq,tpb>>>(d_cnt,nBlocks,d_q,nQ);
    ParticleDeviceDataOpt dd{}; dd.vel_half=d_half; dd.vel_uvw=nullptr; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=shm_thresh; dd.exch_thresh=exch_thresh; dd.g=g1; dd.M=M; dd.use_dual=0;
    size_t shmem=codata_opt_shmem_bytes(8,ndim,g1,M);
    if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    cudaEventRecord(e,0); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  // error vs float baseline: run single rep both and compare final positions
  if(max_err_out){
    // run float baseline kernel_only once
    double rho2; int nbt2,nocc2;
    // float path
    float4* d_vel_f=nullptr; cudaMalloc(&d_vel_f,nverts*sizeof(float4)); cudaMemcpy(d_vel_f,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
    // need to run float vs half and compare
    // We'll run both via same logic but collect final positions
    float *d_fx=nullptr,*d_fy=nullptr,*d_fz=nullptr; cudaMalloc(&d_fx,N*sizeof(float)); cudaMalloc(&d_fy,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_fz,N*sizeof(float));
    float *d_hx=nullptr,*d_hy=nullptr,*d_hz=nullptr; cudaMalloc(&d_hx,N*sizeof(float)); cudaMalloc(&d_hy,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_hz,N*sizeof(float));
    int *d_fsc=nullptr,*d_fal=nullptr,*d_hsc=nullptr,*d_hal=nullptr; cudaMalloc(&d_fsc,N*sizeof(int)); cudaMalloc(&d_fal,N*sizeof(int)); cudaMalloc(&d_hsc,N*sizeof(int)); cudaMalloc(&d_hal,N*sizeof(int));
    // helper lambda to run one variant
    auto run_variant = [&](bool use_half, float* out_x, float* out_y, float* out_z){
      cudaMemcpy(d_px,sx0.data(),N*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_py,sy0.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,sz0.data(),N*sizeof(float),cudaMemcpyHostToDevice);
      std::vector<int> hz(N,0), ha(N,1); cudaMemcpy(use_half?d_hsc:d_fsc, hz.data(),N*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(use_half?d_hal:d_fal, ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
      cudaMemset(d_batch_next,0,nBlocks*sizeof(int)); cudaMemset(d_pend,0,nBlocks*sizeof(int)); int h_unf=N; cudaMemcpy(d_unfinished,&h_unf,sizeof(int),cudaMemcpyHostToDevice);
      codata_mpmc_reset_queues(d_q,h_q,nQ);
      cudaMemset(d_cnt,0,nBlocks*sizeof(int)); cudaMemset(d_off,0,nBlocks*sizeof(int)); cudaMemset(d_wpos,0,nBlocks*sizeof(int));
      int tpb=256; int g_hist=(N+tpb-1)/tpb;
      codata_fused_hist_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_cnt);
      codata_fused_scan_single_block<<<1,256>>>(d_cnt,d_off,nBlocks);
      codata_fused_scatter_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_off,d_wpos,d_task);
      int g_enq=(nBlocks+tpb-1)/tpb; codata_enqueue_blocklets_kernel<<<g_enq,tpb>>>(d_cnt,nBlocks,d_q,nQ);
      ParticleDeviceDataOpt dd{}; if(use_half){ dd.vel_half=d_half; dd.vel_uvw=nullptr; } else { dd.vel_half=nullptr; dd.vel_uvw=d_vel_f; } dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=use_half?d_hsc:d_fsc; dd.alive=use_half?d_hal:d_fal; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=shm_thresh; dd.exch_thresh=exch_thresh; dd.g=g1; dd.M=M; dd.use_dual=0;
      size_t shmem=codata_opt_shmem_bytes(8,ndim,g1,M);
      if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,dd.step_cnt,dd.alive,d_pend,d_unfinished);
      else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,dd.step_cnt,dd.alive,d_pend,d_unfinished);
      cudaDeviceSynchronize();
      cudaMemcpy(out_x,d_px,N*sizeof(float),cudaMemcpyDeviceToHost); cudaMemcpy(out_y,d_py,N*sizeof(float),cudaMemcpyDeviceToHost); if(ndim==3&&out_z) cudaMemcpy(out_z,d_pz,N*sizeof(float),cudaMemcpyDeviceToHost);
    };
    std::vector<float> fx(N),fy(N),fz(N),hx(N),hy(N),hz(N);
    run_variant(false, fx.data(), fy.data(), ndim==3?fz.data():nullptr);
    run_variant(true, hx.data(), hy.data(), ndim==3?hz.data():nullptr);
    double max_err=0; for(int i=0;i<N;++i){ double dx=fx[i]-hx[i], dy=fy[i]-hy[i], dz=ndim==3?fz[i]-hz[i]:0; double e=sqrt(dx*dx+dy*dy+dz*dz); if(e>max_err) max_err=e; }
    *max_err_out=max_err;
    cudaFree(d_vel_f); cudaFree(d_fx); cudaFree(d_fy); if(d_fz) cudaFree(d_fz); cudaFree(d_hx); cudaFree(d_hy); if(d_hz) cudaFree(d_hz); cudaFree(d_fsc); cudaFree(d_fal); cudaFree(d_hsc); cudaFree(d_hal);
  }
  cudaFree(d_half); delete[] h_half; codata_surface_destroy(surf);
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al);
  cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_batch_next); cudaFree(d_task); cudaFree(d_pend); cudaFree(d_unfinished); cudaFree(d_wpos);
  codata_mpmc_destroy_queues(h_q,nQ); delete[] h_q; cudaFree(d_q);
  g_force_dual=prev;
  return median_vec(times);
}

// ── float3 + private queue timed kernels ──
double codata_gm_pop_timed_kernel_float3(const float3* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc){
  int nBlocks=nb[0]*nb[1]*(ndim==3?nb[2]:1); nbt=nBlocks;
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); rho=nocc? double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  float3* d_vel=nullptr; cudaMalloc(&d_vel,nverts*sizeof(float3));
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr,*d_nx=nullptr,*d_ny=nullptr,*d_nz=nullptr;
  int *d_alive=nullptr,*d_nalive=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_nx,N*sizeof(float)); cudaMalloc(&d_ny,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_nz,N*sizeof(float));
  cudaMalloc(&d_alive,N*sizeof(int)); cudaMalloc(&d_nalive,N*sizeof(int));
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  std::vector<double> times; times.reserve(rep);
  int tpb=256; int g=(N+tpb-1)/tpb;
  for(int r=-warm;r<rep;++r){
    std::vector<int> ha(N,1);
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s,0);
    cudaMemcpy(d_vel,hv,nverts*sizeof(float3),cudaMemcpyHostToDevice);
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_alive,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.vel_uvw3=d_vel; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.alive=d_alive; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.use_float3=1;
    float *curx=d_px,*cury=d_py,*curz=d_pz; int *curA=d_alive; float *nxtx=d_nx,*nxty=d_ny,*nxtz=d_nz; int *nxtA=d_nalive;
    for(int step=0; step<steps; ++step){
      dd.pos_x=curx; dd.pos_y=cury; dd.pos_z=curz; dd.alive=curA;
      codata_gm_pop_kernel_float3<<<g,tpb>>>(d_vel,dd,nxtx,nxty,nxtz,nxtA);
      std::swap(curx,nxtx); std::swap(cury,nxty); if(ndim==3) std::swap(curz,nxtz); std::swap(curA,nxtA);
    }
    cudaEventRecord(e,0); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  cudaFree(d_vel); cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_nx); cudaFree(d_ny); if(d_nz) cudaFree(d_nz); cudaFree(d_alive); cudaFree(d_nalive);
  return median_vec(times);
}

// shared helper for float3/private CoDATA timed kernels (kernel-only)
static double codata_float3q_timed_kernel_only_impl(const float3* hv3,const float4* hv4,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_private,int warm,int rep,double& rho,int& nbt,int& nocc){
  int shm_thresh=-1, exch_thresh=-1, M=-1, g=-1;
  if(shm_thresh<0) shm_thresh=g_codata_opt_shm_thresh;
  if(exch_thresh<0) exch_thresh=g_codata_opt_exch_thresh;
  if(M<=0) M=g_codata_opt_M;
  if(g<0){ if(g_codata_opt_g>=0) g=g_codata_opt_g; else g=(integ==1?2:0); }
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  bool is_float3 = (hv3!=nullptr);
  float4* d_vel4=nullptr; float3* d_vel3=nullptr;
  if(is_float3) cudaMalloc(&d_vel3, nverts*sizeof(float3));
  else if(hv4) cudaMalloc(&d_vel4, nverts*sizeof(float4));
  CodataSurfaceField surf{}; codata_surface_alloc(dims,surf);
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr; int *d_sc=nullptr,*d_al=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_sc,N*sizeof(int)); cudaMalloc(&d_al,N*sizeof(int));
  int nBlocks=nbt;
  std::vector<int> h_bid(N), h_off(nBlocks), h_cnt(nBlocks,0);
  for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; h_bid[i]=bx+nb[0]*(by+nb[1]*bz); h_cnt[h_bid[i]]++; }
  int off=0; for(int b=0;b<nBlocks;++b){ h_off[b]=off; off+=h_cnt[b]; }
  std::vector<int> h_task(N), h_pos=h_off; for(int i=0;i<N;++i){ int b=h_bid[i]; int p=h_pos[b]++; h_task[p]=i; }
  int *d_off=nullptr,*d_cnt=nullptr,*d_batch_next=nullptr,*d_task=nullptr,*d_pend=nullptr,*d_unfinished=nullptr,*d_wpos=nullptr;
  cudaMalloc(&d_off,nBlocks*sizeof(int)); cudaMalloc(&d_cnt,nBlocks*sizeof(int)); cudaMalloc(&d_batch_next,nBlocks*sizeof(int)); cudaMalloc(&d_task,N*sizeof(int)); cudaMalloc(&d_pend,nBlocks*sizeof(int)); cudaMalloc(&d_unfinished,sizeof(int)); cudaMalloc(&d_wpos,nBlocks*sizeof(int));
  int nQ = use_private ? codata_private_num_queues_for_device(codata_opt_num_workers_for_device(integ)) : codata_mpmc_num_queues_for_device(nBlocks);
  // For private, nQ=56 fixed
  MPMCQueue* h_q=nullptr; MPMCQueue* d_q=nullptr;
  PrivateQueue* h_pq=nullptr; PrivateQueue* d_pq=nullptr;
  if(use_private){
    h_pq=new PrivateQueue[nQ]; codata_private_create_queues(h_pq,nQ,nBlocks); cudaMalloc(&d_pq,nQ*sizeof(PrivateQueue)); cudaMemcpy(d_pq,h_pq,nQ*sizeof(PrivateQueue),cudaMemcpyHostToDevice);
  } else {
    h_q=new MPMCQueue[nQ]; codata_mpmc_create_queues(h_q,nQ,nBlocks); cudaMalloc(&d_q,nQ*sizeof(MPMCQueue)); cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
  }
  int nWorkers = use_private ? nQ : codata_opt_num_workers_for_device(integ);
  codata_upload_block_meta_to_constant(dims, nb, bs, g, ndim);
  bool morton_on2=false; int morton_nocc_est2=0; double morton_rho_est2=0;
  if(g_morton_mode==1) { morton_on2=true; morton_nocc_est2=nocc; morton_rho_est2=rho; }
  else if(g_morton_mode==2) { morton_on2=codata_morton_should_enable_auto(sx,sy,sz,N,steps,nb,bs,dims,ndim,&morton_nocc_est2,&morton_rho_est2); }
  std::vector<double> times; times.reserve(rep);
  if(is_float3) cudaMemcpy(d_vel3,hv3,nverts*sizeof(float3),cudaMemcpyHostToDevice);
  else if(d_vel4) cudaMemcpy(d_vel4,hv4,nverts*sizeof(float4),cudaMemcpyHostToDevice);
  if(hv4) codata_surface_copy_h2d(hv4, surf);
  else if(is_float3 && hv3){
    // float3 path still needs surface for fallback outside ghost: convert float3->float4 surface on fly via temporary
    std::vector<float4> tmp4(nverts);
    for(size_t i=0;i<nverts;++i) tmp4[i]=make_float4(hv3[i].x,hv3[i].y,hv3[i].z,0.f);
    codata_surface_copy_h2d(tmp4.data(), surf);
  }
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  cudaDeviceSynchronize();
  for(int r=-warm;r<rep;++r){
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s,0);
    if(morton_on2){ codata_morton_reorder_device(d_px,d_py,d_pz,N,nb,bs,dims,ndim,0); }
    std::vector<int> hz(N,0), ha(N,1); cudaMemcpy(d_sc,hz.data(),N*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_al,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemset(d_batch_next,0,nBlocks*sizeof(int)); cudaMemset(d_pend,0,nBlocks*sizeof(int));
    int h_unf=N; cudaMemcpy(d_unfinished,&h_unf,sizeof(int),cudaMemcpyHostToDevice);
    if(use_private) codata_private_reset_queues(d_pq,h_pq,nQ);
    else codata_mpmc_reset_queues(d_q,h_q,nQ);
    if(g_codata_opt_fused){
      cudaMemset(d_cnt,0,nBlocks*sizeof(int)); cudaMemset(d_off,0,nBlocks*sizeof(int)); cudaMemset(d_wpos,0,nBlocks*sizeof(int));
      int tpb=256; int g_hist=(N+tpb-1)/tpb;
      codata_fused_hist_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_cnt);
      codata_fused_scan_single_block<<<1,256>>>(d_cnt,d_off,nBlocks);
      codata_fused_scatter_from_pos<<<g_hist,tpb>>>(d_px,d_py,d_pz,N,nb[0],nb[1],ndim==3?nb[2]:1,bs[0],bs[1],bs[2],dims[0],dims[1],dims[2],ndim,d_off,d_wpos,d_task);
      int g_enq=(nBlocks+tpb-1)/tpb;
      if(use_private) codata_private_enqueue_blocklets_kernel<<<g_enq,tpb,0>>>(d_cnt,nBlocks,d_pq,nQ);
      else codata_enqueue_blocklets_kernel<<<g_enq,tpb>>>(d_cnt,nBlocks,d_q,nQ);
    } else {
      cudaMemcpy(d_off,h_off.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice);
      cudaMemcpy(d_cnt,h_cnt.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice);
      cudaMemcpy(d_task,h_task.data(),N*sizeof(int),cudaMemcpyHostToDevice);
      int tpb=256; int gg=(nBlocks+tpb-1)/tpb;
      if(use_private) codata_private_enqueue_blocklets_kernel<<<gg,tpb>>>(d_cnt,nBlocks,d_pq,nQ);
      else codata_enqueue_blocklets_kernel<<<gg,tpb>>>(d_cnt,nBlocks,d_q,nQ);
    }
    ParticleDeviceDataOpt dd{}; if(is_float3) dd.vel_uvw3=d_vel3; else dd.vel_uvw=d_vel4; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=shm_thresh; dd.exch_thresh=exch_thresh; dd.g=g; dd.M=M; dd.b=g_codata_opt_b; dd.use_dual = 1; dd.use_float3 = is_float3?1:0;
    size_t shmem = is_float3 ? codata_opt_shmem_bytes_float3(g_codata_opt_b,ndim,g,M) : codata_opt_shmem_bytes(g_codata_opt_b,ndim,g,M);
    if(use_private){
      if(is_float3){
        if(ndim==2) codata_persistent_float3q<2><<<nWorkers,256,shmem>>>(d_pq,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
        else codata_persistent_float3q<3><<<nWorkers,256,shmem>>>(d_pq,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
      } else {
        if(ndim==2) codata_persistent_private<2><<<nWorkers,256,shmem>>>(d_pq,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
        else codata_persistent_private<3><<<nWorkers,256,shmem>>>(d_pq,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
      }
    } else {
      if(is_float3){
        if(ndim==2) codata_persistent_float3_mpmc<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
        else codata_persistent_float3_mpmc<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
      } else {
        if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
        else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
      }
    }
    cudaEventRecord(e,0); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  if(d_vel3) cudaFree(d_vel3); if(d_vel4) cudaFree(d_vel4); codata_surface_destroy(surf);
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al);
  cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_batch_next); cudaFree(d_task); cudaFree(d_pend); cudaFree(d_unfinished); cudaFree(d_wpos);
  if(use_private){ codata_private_destroy_queues(h_pq,nQ); delete[] h_pq; cudaFree(d_pq); }
  else { codata_mpmc_destroy_queues(h_q,nQ); delete[] h_q; cudaFree(d_q); }
  return median_vec(times);
}

double codata_opt_timed_kernel_float3(const float3* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc){
  (void)use_smem; (void)nQov;
  return codata_float3q_timed_kernel_only_impl(hv,nullptr,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,false,warm,rep,rho,nbt,nocc);
}
double codata_opt_timed_kernel_private(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int warm,int rep,double& rho,int& nbt,int& nocc){
  (void)use_smem;
  return codata_float3q_timed_kernel_only_impl(nullptr,hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,true,warm,rep,rho,nbt,nocc);
}
double codata_opt_timed_kernel_float3_private(const float3* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int warm,int rep,double& rho,int& nbt,int& nocc){
  (void)use_smem;
  return codata_float3q_timed_kernel_only_impl(hv,nullptr,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,true,warm,rep,rho,nbt,nocc);
}
double codata_opt_timed_kernel_only_float3(const float3* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc){
  (void)use_dual;
  return codata_opt_timed_kernel_float3(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,true,0,warm,rep,rho,nbt,nocc);
}
double codata_opt_timed_kernel_only_private(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc){
  (void)use_dual;
  return codata_opt_timed_kernel_private(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,true,warm,rep,rho,nbt,nocc);
}

} // namespace ftk2
#endif
