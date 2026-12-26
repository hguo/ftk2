#pragma once
/**
 * CoDATA vanilla — faithful to paper 2612.18765, pure-GPU live MPMC
 * Three versions only: GM-POP (__ldg global), TM-POP (surface), CoDATA vanilla
 * (NO regroup, NO host loop).
 * Fused-prep giant kernel: Phase-0 GPU histogram+scan+scatter+enqueue inside
 * codata_giant_kernel<<<nWorkers,256,shmem>>> via cooperative_groups grid.sync()
 * (fallback 2-kernel fused timing if coop unavailable). End-to-end timing
 * includes prep (pos H2D + GPU binning) for all baselines; field upload
 * (97.5MB planar -> 130MB surface) stays outside per paper, documented.
 * Plume 126x126x512 97542144B planar → float4 surface cudaArray 130MB
 * Fixed ghost (b+1)^3 9^3 11.6K+M*4=28K <48KB 1/SM (both Euler/RK4 same tile, not 10^3 vs 12^3), single prec, M=4096 Q=8
 * nWorkers 56 both (1/SM for 12^3 43.6K), shm_thresh=32 exch_thresh=32, block held by multiple SMs via atomic batch_next + MPMC
 */
#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif
#include <cstddef>
#include <algorithm>
namespace ftk2 {

struct MPMCQueue {
  int* items=nullptr;
  int* seq=nullptr;
  int* enq_pos=nullptr;
  int* deq_pos=nullptr;
  int capacity=0;
  int mask=0;
};

// Device data — single prec float, AoS float4 padded (12B→16B, 1 tx/corner)
struct ParticleDeviceDataOpt {
  const float4* vel_uvw=nullptr;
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
  cudaSurfaceObject_t surf=0; // 0 → __ldg global fallback, else surface cache
  int shm_thresh=4;  // SHM vs surface: batch <= thresh skip SHM (default 4)
  int exch_thresh=4; // exchange vs local: batch <= thresh keep local (default 4)
  int M=4096;        // batch cap per block (default 4096)
  int g=0;           // ghost extension (0 Euler 9^3, 2 RK4 12^3)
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
__device__ int mpmc_dequeue(MPMCQueue* q);
__device__ int mpmc_dequeue_multi(MPMCQueue* qs,int nQ,int seed);
__global__ void codata_mpmc_init_seq_kernel(int* seq,int cap);
template<int NDIM> __global__ void codata_persistent_full(MPMCQueue* qs,int nQ,const int* off,const int* cnt,int* batch_next,const int* task,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished);
template<int NDIM> __global__ void codata_giant_kernel(MPMCQueue* qs,int nQ,int* off,int* cnt,int* wpos,int* task,int* batch_next,int* pend,int* unfinished,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al);
__global__ void codata_gm_pop_kernel(const float4* vel, ParticleDeviceDataOpt dd, float* nx,float* ny,float* nz,int* na);
__global__ void codata_surface_simple_kernel(cudaSurfaceObject_t surf, ParticleDeviceDataOpt dd,float* nx,float* ny,float* nz,int* na);
// fused-prep helpers (GPU histogram/scatter without host hist)
template<int NDIM> __global__ void codata_fused_hist_kernel(const float* px,const float* py,const float* pz,int N,ParticleDeviceDataOpt dd,int* cnt);
template<int NDIM> __global__ void codata_fused_scatter_kernel(const float* px,const float* py,const float* pz,int N,ParticleDeviceDataOpt dd,const int* off,int* wpos,int* task);
__global__ void codata_scan_kernel(const int* cnt,int nB,int* off,int* wpos);
#endif

// host helpers
int codata_mpmc_num_queues_for_device(int nBlocks);
int codata_opt_num_workers_for_device(int integrator);
size_t codata_opt_shmem_bytes(int b,int ndim);
void codata_mpmc_create_queues(MPMCQueue* hq,int nQ,int nBlocks);
void codata_mpmc_destroy_queues(MPMCQueue* hq,int nQ);
void codata_mpmc_reset_queues(MPMCQueue* d_queues, MPMCQueue* h_queues, int nQueues);
void codata_interleave_velocities_float4(const double* hu,const double* hv,const double* hw,size_t n,float4* out);
void codata_interleave_velocities_float4_f(const float* hu,const float* hv,const float* hw,size_t n,float4* out);
struct CodataSurfaceField{ cudaArray_t arr=nullptr; cudaSurfaceObject_t surf=0; int dims[3]={0,0,0}; };
bool codata_surface_create(const float4* hv,const int dims[3],CodataSurfaceField& o);
void codata_surface_destroy(CodataSurfaceField& f);

// timed kernels — end-to-end (includes prep: pos H2D + GPU binning). Field H2D/surface creation stays outside per paper but documented.
// Old kernel-only names kept as aliases for comparison; new fused giant is default.
double codata_gm_pop_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_surface_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel_ex(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,int shm_thresh,int exch_thresh,int M,int g,double& rho,int& nbt,int& nocc);
// explicit fused variants (new API, same as timed_kernel now)
double codata_gm_pop_timed_e2e(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_surface_timed_e2e(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_fused(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,int shm_thresh,int exch_thresh,int M,int g,double& rho,int& nbt,int& nocc);
size_t codata_opt_shmem_bytes(int b,int ndim,int g,int M);
int codata_giant_supports_coop();
void codata_opt_set_config(int shm_thresh,int exch_thresh,int M,int g,int nQov);
void codata_opt_get_config(int &shm_thresh,int &exch_thresh,int &M,int &g,int &nQov);

} // ftk2
