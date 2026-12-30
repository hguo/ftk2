#pragma once
/**
 * CoDATA vanilla — faithful to paper 2612.18765, pure-GPU live MPMC
 * Three versions only: GM-POP (__ldg global), TM-POP (surface), CoDATA vanilla
 * (NO regroup, NO host loop).
 * Plume 126x126x512 97542144B planar → float4 surface cudaArray 130MB
 * Fixed ghost (b+1)^3 9^3 11.6K+M*4=28K <48KB 1/SM (both Euler/RK4 same tile, not 10^3 vs 12^3), single prec, M=4096 Q=8
 * nWorkers 168 Euler (3/SM) / 56 RK4 (1/SM), shm_thresh=32 exch_thresh=32, block held by multiple SMs via atomic batch_next + MPMC
 */
#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <string>
#include <vector>
namespace ftk2 {

struct MPMCQueue {
  int* items=nullptr;
  int* seq=nullptr;
  int* enq_pos=nullptr;
  int* deq_pos=nullptr;
  int capacity=0;
  int mask=0;
};
// ── float3 12B storage + per-worker private queue (codata-float3q) ──
struct PrivateQueue {
  int* items=nullptr;
  int* head=nullptr; // dequeue pos (atomicAdd)
  int* tail=nullptr; // enqueue pos (atomicAdd)
  int capacity=0;
  int mask=0;
};

// Device data — single prec float, AoS float4 padded (12B→16B, 1 tx/corner)
// Final config: fixed ghost (b+1)^3 9^3 28K Euler / (b+2g)^3 12^3 43.6K RK4 1/SM, surface substrate always cudaArray 130MB
// affinity cache sh_cache_bid reuse without flush, Q8 M4096 thresh8 (paper default 4, optimized 8), single persistent <<<nWorkers,256,shmem>>> 56 RK4 1/SM 168 Euler 3/SM
// Smart copy: use_dual true => surf+gm dual 260MB (staging via __ldg 729×16 coalesced), false => surf only 130MB (staging via surf3Dread cooperative 3/thread, fallback always surf)
// float3q: vel_uvw3 12B linear (97MB vs 130MB), 12^3=1728*12=20.7K vs 27.6K float4, total 36.7K <48K; private queues 56×4096 without CAS
struct Half4 { uint32_t xy; uint32_t zw; };
struct ParticleDeviceDataOpt {
  const float4* vel_uvw=nullptr;
  const float3* vel_uvw3=nullptr; // float3 storage 12B (float3q)
  const Half4* vel_half=nullptr; // FP16 variant: 8B per corner 65MB, load as half2 convert to float
  float* pos_x=nullptr;
  float* pos_y=nullptr;
  float* pos_z=nullptr;
  int* step_cnt=nullptr; // steps taken per particle
  int* alive=nullptr;    // 1 alive 0 done
  int ndim=3;
  int dims[3]={0,0,0};
  float dt=0.05f;
  int max_steps=100;
  int n_particles=0;
  int n_blocks[3]={1,1,1};
  int block_size[3]={8,8,8};
  int integrator=1; // 0 Euler 1 RK4
  cudaSurfaceObject_t surf=0; // 0 → __ldg global fallback, else surface cache (always for CoDATA)
  int shm_thresh=8;  // SHM vs surface: batch <= thresh skip SHM (paper default 4, optimized 8)
  int exch_thresh=8; // exchange vs local: batch <= thresh keep local (paper default 4, optimized 8)
  int g=0;           // ghost expansion: 0=Euler 9^3 28K, 2=RK4 12^3 43.6K (b+1+2*g)
  int M=4096;        // batch size, shmem M*4
  int use_dual=1;    // smart copy: 1 => dual surf+gm (stage via __ldg), 0 => surf only (stage via surf3Dread)
  int use_float3=0;  // float3q: 1 => vel_uvw3 12B linear __ldg 20.7K tile, 0 => vel_uvw 16B
  int b=8;           // NEW3: block size for b sweep (4/8/12), tile = b+2*g, default 8
};

inline void codata_default_blocking(const int dims[3], int ndim, int n_blocks[3], int block_size[3]){
  int bs=8;
  for(int d=0;d<3;++d){
    if(d<ndim){ int dim=dims[d]>1?dims[d]-1:1; block_size[d]=std::min(bs,dim); if(block_size[d]<1) block_size[d]=1; n_blocks[d]=(dim+block_size[d]-1)/block_size[d]; if(n_blocks[d]<1) n_blocks[d]=1; } else { n_blocks[d]=1; block_size[d]=1; }
  }
}

#if defined(__CUDACC__)
// kernels (defined in .cu via codata_opt.inc)
__device__ bool mpmc_enqueue(MPMCQueue* q,int val);
__device__ bool mpmc_enqueue_warp_batch(MPMCQueue* q,int val,bool has_val);
__device__ int mpmc_dequeue(MPMCQueue* q);
__device__ int mpmc_dequeue_multi(MPMCQueue* qs,int nQ,int seed);
__global__ void codata_mpmc_init_seq_kernel(int* seq,int cap);
__global__ void codata_enqueue_blocklets_kernel_warpagg(const int* cnt,int nB,MPMCQueue* qs,int nQ);
template<int NDIM> __global__ void codata_persistent_full(MPMCQueue* qs,int nQ,const int* off,const int* cnt,int* batch_next,const int* task,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished);
__global__ void codata_fused_hist_from_pos(const float* px, const float* py, const float* pz, int N, int nbx, int nby, int nbz, int bsx, int bsy, int bsz, int dimx, int dimy, int dimz, int ndim, int* cnt);
__global__ void codata_fused_scan_single_block(const int* cnt, int* off, int nB);
__global__ void codata_fused_scatter_from_pos(const float* px, const float* py, const float* pz, int N, int nbx, int nby, int nbz, int bsx, int bsy, int bsz, int dimx, int dimy, int dimz, int ndim, const int* off, int* wpos, int* task);
__global__ void codata_enqueue_blocklets_kernel(const int* cnt,int nB,MPMCQueue* qs,int nQ);
__global__ void codata_gm_pop_kernel(const float4* vel, ParticleDeviceDataOpt dd, float* nx,float* ny,float* nz,int* na);
__global__ void codata_gm_pop_kernel_fp16(const Half4* vel_half, ParticleDeviceDataOpt dd, float* nx,float* ny,float* nz,int* na);
__global__ void codata_surface_simple_kernel(cudaSurfaceObject_t surf, ParticleDeviceDataOpt dd,float* nx,float* ny,float* nz,int* na);
// float3 12B + private queue kernels (codata_float3q.inc)
__device__ bool private_enqueue(PrivateQueue* q,int val);
__device__ int private_dequeue(PrivateQueue* q);
__device__ int private_dequeue_steal(PrivateQueue* qs,int nQ,int wid);
__global__ void codata_private_init_kernel(int* head, int* tail);
__global__ void codata_private_enqueue_blocklets_kernel(const int* cnt,int nB,PrivateQueue* qs,int nQ);
template<int NDIM> __global__ void codata_persistent_float3q(PrivateQueue* qs,int nQ,const int* off,const int* cnt,int* batch_next,const int* task,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished);
template<int NDIM> __global__ void codata_persistent_private(PrivateQueue* qs,int nQ,const int* off,const int* cnt,int* batch_next,const int* task,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished);
template<int NDIM> __global__ void codata_persistent_float3_mpmc(MPMCQueue* qs,int nQ,const int* off,const int* cnt,int* batch_next,const int* task,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished);
__global__ void codata_gm_pop_kernel_float3(const float3* vel, ParticleDeviceDataOpt dd, float* nx,float* ny,float* nz,int* na);
#endif

// host helpers
int codata_mpmc_num_queues_for_device(int nBlocks);
int codata_opt_num_workers_for_device(int integrator);
size_t codata_opt_shmem_bytes(int b,int ndim,int g,int M);
size_t codata_opt_shmem_bytes(int b,int ndim);
void codata_opt_set_config(int shm_thresh,int exch_thresh,int M,int g,int nQov);
void codata_opt_get_config(int &shm_thresh,int &exch_thresh,int &M,int &g,int &nQov);
void codata_opt_set_fused(bool fused);
void codata_opt_set_b(int b); int codata_opt_get_b();
void codata_mpmc_create_queues(MPMCQueue* hq,int nQ,int nBlocks);
void codata_mpmc_destroy_queues(MPMCQueue* hq,int nQ);
void codata_mpmc_reset_queues(MPMCQueue* d_queues, MPMCQueue* h_queues, int nQueues);
void codata_interleave_velocities_float4(const double* hu,const double* hv,const double* hw,size_t n,float4* out);
void codata_interleave_velocities_float4_f(const float* hu,const float* hv,const float* hw,size_t n,float4* out);
struct CodataSurfaceField{ cudaArray_t arr=nullptr; cudaSurfaceObject_t surf=0; int dims[3]={0,0,0}; };
bool codata_surface_create(const float4* hv,const int dims[3],CodataSurfaceField& o);
void codata_surface_destroy(CodataSurfaceField& f);
bool codata_surface_alloc(const int dims[3], CodataSurfaceField& o);
bool codata_surface_copy_h2d(const float4* hv, CodataSurfaceField& o);
// float3 12B storage: 97MB vs 130MB float4 (25% less), SHM 20.7K vs 27.6K (12^3*12 vs 16), 36.7K total
void codata_interleave_velocities_float3(const double* hu,const double* hv,const double* hw,size_t n,float3* out);
void codata_interleave_velocities_float3_f(const float* hu,const float* hv,const float* hw,size_t n,float3* out);
size_t codata_opt_shmem_bytes_float3(int b,int ndim,int g,int M);
// per-worker private queue: 56 private rings 4096 cap, single owner atomicAdd without CAS, steal via (wid*7919)%56
int codata_private_num_queues_for_device(int nWorkers);
void codata_private_create_queues(PrivateQueue* hq,int nQ,int nBlocks);
void codata_private_destroy_queues(PrivateQueue* hq,int nQ);
void codata_private_reset_queues(PrivateQueue* d_q, PrivateQueue* h_q,int nQ);
void codata_set_float3_mode(int mode); int codata_get_float3_mode();
void codata_set_private_queue_mode(int mode); int codata_get_private_queue_mode();

// Smart copy heuristic — choose 1 copy (surf only) vs 2 copies (surf+gm) based on hardware and problem size
// Hardware: sharedPerBlock 48K A30 vs 164K A100, multiProcessorCount 56 vs108, BW ~933G vs1.5T, PCIe ~12G pageable /32G pinned
// Problem: H2D_field=130MB, H2D_pos=N*12B, kernel_est = N*steps*FLOP_per_step / (peak*%peak_est) FLOP 25 Euler 100 RK4, %peak 1.7% Euler 5.25% RK4 A30 (28.3% A100)
// Rule: if H2D_total > kernel_est*0.3 -> 1 copy surf only (saves 130MB ~10ms pageable /0.14ms HBM); else 2 copies (kernel 3% faster via __ldg staging)
// Also if sharedPerBlock <49152 and integrator==1 (RK4 12^3 43.6K) -> prefer 1 copy because __ldg benefit marginal vs surface fallback 8%
bool use_dual_copy(int nSM, size_t sharedPerBlock, size_t N, int steps, int integrator);
bool codata_opt_choose_copies(size_t N, int steps, int integrator);
bool codata_opt_choose_copies_log(size_t N, int steps, int integrator, std::string &reason, double *h2d_ms=nullptr, double *kernel_ms=nullptr);
void codata_opt_set_force_dual(int mode); // -1 auto smart, 0 force surf only, 1 force dual

// timed kernels — kernel-only warmup20 median100, end-location ping-pong
double codata_gm_pop_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_gm_pop_timed_kernel_float3(const float3* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_surface_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc);
// float3q + private queue timed variants (kernel-only, warmup20 median100)
double codata_opt_timed_kernel_float3(const float3* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel_private(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel_float3_private(const float3* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel_only_float3(const float3* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel_only_private(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel_ex(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,int shm_thresh,int exch_thresh,int M,int g,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel_with_dual(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel_only(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc);
// Further optimizations: CUDA Graphs (kept) + Constant Memory + Loop Unroll/FMA (new)
// Graph: capture H2D + hist + scan + scatter + persistent + D2H as single graph, instantiate once, launch 100x
double codata_opt_timed_graph(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_graph_kernel_only(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc);
// Constant memory for block meta: 16384*4=64KB packed x0|y0|z0|klass, replaces global div/mod per batch, uploaded via c_block_meta
void codata_upload_block_meta_to_constant(const int dims[3], const int nblocks[3], const int block_size[3], int g, int ndim);
// Morton auto/on/off — host+device Z-order interleave(bx,by,bz) + CUB SortPairs before hist (init only, no resort)
enum CodataMortonMode { CODATA_MORTON_OFF=0, CODATA_MORTON_ON=1, CODATA_MORTON_AUTO=2 };
void codata_set_morton_mode(int mode); // 0 off 1 on 2 auto
int codata_get_morton_mode();
const char* codata_morton_mode_name(int mode);
uint32_t mortonEncode3D_host(uint32_t x,uint32_t y,uint32_t z);
uint32_t mortonForPlume_host(float x,float y,float z,int nbx,int nby,int nbz,int bsx,int bsy,int bsz,int dimx,int dimy,int dimz);
void codata_morton_sort_host(const float* sx,const float* sy,const float* sz,int N,const int nb[3],const int bs[3],const int dims[3],int ndim, std::vector<float>& out_x, std::vector<float>& out_y, std::vector<float>& out_z);
bool codata_morton_should_enable_auto(const float* sx,const float* sy,const float* sz,int N,int steps,const int nb[3],const int bs[3],const int dims[3],int ndim, int* nocc_est_out=nullptr, double* rho_est_out=nullptr);
std::string codata_morton_auto_log(const float* sx,const float* sy,const float* sz,int N,int steps,const int nb[3],const int bs[3],const int dims[3],int ndim);
// warp-aggregated MPMC enqueue variant
void codata_set_warpagg(bool on);
bool codata_get_warpagg();
double codata_opt_timed_kernel_warpagg(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel_only_warpagg(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc);
// FP16 mixed lerp variant
void codata_convert_float4_to_half4(const float4* src, Half4* dst, size_t n);
double codata_gm_pop_timed_kernel_fp16(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc, double* max_err_out=nullptr);
double codata_opt_timed_kernel_only_fp16(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_dual,int warm,int rep,double& rho,int& nbt,int& nocc, double* max_err_out=nullptr);
// morton-aware timed variants (branch inside)
double codata_opt_timed_morton(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int morton_mode,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_morton_graph(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int morton_mode,int warm,int rep,double& rho,int& nbt,int& nocc);

} // ftk2
