#pragma once
/**
 * CoDATA vanilla — faithful to paper 2612.18765
 * Three versions only: GM-POP (__ldg global), TM-POP (surface), CoDATA vanilla
 * (pure-GPU live MPMC, NO regroup, NO host loop).
 * Plume 126x126x512 97542144B planar → float4 surface cudaArray 130MB
 * Fixed ghost (b+1)^3 9^3 11.6K+M*4=28K 3/SM, single prec, M=4096 Q=4
 * nWorkers 168 Euler/56 RK4 (168 both if 28K fits), shm_thresh=4 exch_thresh=4
 */
#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif
#include <cstddef>
#include <cstdint>
#include <vector>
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

// SlowFast: per-blocklet predicted residence classification
// SLOW: predicted steps >8 (|v|<20 for b=8 dt0.05), low velocity recirculating -> staging beneficial
// FAST: predicted steps <4 (|v|>40), high velocity jet -> direct surface, no staging 0.7us save
// MID: 4<=pred<=8 intermediate
static constexpr uint8_t BLOCK_SLOW = 0;
static constexpr uint8_t BLOCK_MID  = 1;
static constexpr uint8_t BLOCK_FAST = 2;
struct BlockMetaHost {
  uint8_t klass = BLOCK_SLOW;
  float avgV = 0.f;
  float predSteps = 0.f;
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
  int g=0;           // ghost expansion: 0=Euler 9^3, 2=RK4 12^3 (b+1+2*g ~12^3)
  int M=4096;        // batch size, shmem M*4
  // SlowFast per-blocklet strategy
  const uint8_t* block_klass=nullptr; // nBlocks, BLOCK_SLOW/MID/FAST, nullptr=uniform
  const float* block_avgV=nullptr;    // nBlocks, for analysis
  const float* block_predSteps=nullptr;
  int* block_visit_cnt=nullptr;       // nBlocks instrumentation atomicAdd visits
  int* block_step_sum=nullptr;        // nBlocks instrumentation atomicAdd steps executed
  int* block_residence_sum=nullptr;   // nBlocks sum of residence steps until tile exit
  int use_slowfast=0;                 // 1 enable per-block strategy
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
__global__ void codata_gm_pop_kernel(const float4* vel, ParticleDeviceDataOpt dd, float* nx,float* ny,float* nz,int* na);
__global__ void codata_surface_simple_kernel(cudaSurfaceObject_t surf, ParticleDeviceDataOpt dd,float* nx,float* ny,float* nz,int* na);
#endif

// host helpers
int codata_mpmc_num_queues_for_device(int nBlocks);
// SlowFast host: compute per-blocklet predicted steps from field stats
void codata_compute_block_meta(const float4* hv, const int dims[3], int ndim,
                               const int n_blocks[3], const int block_size[3], float dt,
                               std::vector<uint8_t>& out_klass, std::vector<float>& out_avgV, std::vector<float>& out_pred);
void codata_compute_block_meta_stats(const std::vector<uint8_t>& klass, int& nSlow, int& nMid, int& nFast);
int codata_opt_num_workers_for_device(int integrator);
size_t codata_opt_shmem_bytes(int b,int ndim,int g,int M);
size_t codata_opt_shmem_bytes(int b,int ndim);
void codata_mpmc_create_queues(MPMCQueue* hq,int nQ,int nBlocks);
void codata_mpmc_destroy_queues(MPMCQueue* hq,int nQ);
void codata_mpmc_reset_queues(MPMCQueue* d_queues, MPMCQueue* h_queues, int nQueues);
void codata_interleave_velocities_float4(const double* hu,const double* hv,const double* hw,size_t n,float4* out);
void codata_interleave_velocities_float4_f(const float* hu,const float* hv,const float* hw,size_t n,float4* out);
struct CodataSurfaceField{ cudaArray_t arr=nullptr; cudaSurfaceObject_t surf=0; int dims[3]={0,0,0}; };
bool codata_surface_create(const float4* hv,const int dims[3],CodataSurfaceField& o);
void codata_surface_destroy(CodataSurfaceField& f);

// timed kernels — kernel-only warmup20 median100, end-location ping-pong
double codata_gm_pop_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_surface_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_opt_timed_kernel_ex(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,int shm_thresh,int exch_thresh,int M,int g,double& rho,int& nbt,int& nocc);
// SlowFast variant: if use_slowfast true, uses per-blocklet strategy (block_klass from field stats)
double codata_opt_timed_kernel_slowfast(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_slowfast,int warm,int rep,double& rho,int& nbt,int& nocc,
                                        std::vector<uint8_t>* out_klass=nullptr, std::vector<float>* out_avgV=nullptr, std::vector<float>* out_pred=nullptr,
                                        std::vector<int>* out_visit_cnt=nullptr, std::vector<int>* out_step_sum=nullptr, std::vector<int>* out_residence_sum=nullptr);
void codata_opt_set_config(int shm_thresh,int exch_thresh,int M,int g,int nQov);
void codata_opt_get_config(int &shm_thresh,int &exch_thresh,int &M,int &g,int &nQov);

} // ftk2
