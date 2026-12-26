#pragma once
/**
 * CoDATA pure-GPU — live MPMC without regrouping
 * Paper SC25: persistent <<<nWorkers,256,shmem>>> nWorkers 168 Euler/56 RK4, 28K shmem 9^3+M*4
 */
#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif
#include <cstddef>
#include <algorithm>
namespace ftk2 {
struct ParticleDeviceData {
  const double* vel_u=nullptr; const double* vel_v=nullptr; const double* vel_w=nullptr;
  double* pos_x=nullptr; double* pos_y=nullptr; double* pos_z=nullptr;
  int* block_ids=nullptr; int* active=nullptr;
  int ndim=3; int dims[3]={0,0,0}; double dt=0.01; int max_steps=1000; int n_particles=0;
  int n_blocks[3]={1,1,1}; int block_size[3]={8,8,8}; int integrator=1; int use_smem=1;
};
inline void codata_default_blocking(const int dims[3], int ndim, int n_blocks[3], int block_size[3]){
  int bs=8; for(int d=0;d<3;++d){ if(d<ndim){ int dim=dims[d]>1?dims[d]-1:1; block_size[d]=std::min(bs,dim); if(block_size[d]<1) block_size[d]=1; n_blocks[d]=(dim+block_size[d]-1)/block_size[d]; if(n_blocks[d]<1) n_blocks[d]=1; } else { n_blocks[d]=1; block_size[d]=1; } }
}
struct MPMCQueue {
  int* items=nullptr; int* seq=nullptr; int* enq_pos=nullptr; int* deq_pos=nullptr;
  int capacity=0; int mask=0;
};
// Opt device struct float32
struct ParticleDeviceDataOpt {
  const float4* vel_uvw=nullptr;
  float* pos_x=nullptr; float* pos_y=nullptr; float* pos_z=nullptr;
  int* step_cnt=nullptr; int* alive=nullptr;
  int ndim=3; int dims[3]={0,0,0}; float dt=0.05f; int max_steps=1000; int n_particles=0;
  int n_blocks[3]={1,1,1}; int block_size[3]={8,8,8}; int integrator=1; int g=1;
  cudaSurfaceObject_t surf=0;
};

#if defined(__CUDACC__)
__device__ bool mpmc_enqueue(MPMCQueue* q,int val);
__device__ int mpmc_dequeue(MPMCQueue* q);
__device__ int mpmc_dequeue_multi(MPMCQueue* qs,int nQ,int seed);
__global__ void codata_mpmc_init_seq_kernel(int* seq,int cap);
template<int NDIM> __global__ void codata_persistent_full(MPMCQueue* qs,int nQ,int* off,int* cnt,int* task,int* ov_task,int* ov_cnt,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished);
__global__ void codata_gm_pop_kernel(const float4* vel, ParticleDeviceDataOpt dd, float* nx,float* ny,float* nz,int* na);
__global__ void codata_surface_simple_kernel(cudaSurfaceObject_t surf, ParticleDeviceDataOpt dd,float* nx,float* ny,float* nz,int* na);
#endif

// legacy double API (for codata_tracer.cpp fallback — stubs)
bool codata_gpu_trace_many(const double* hu,const double* hv,const double* hw,const int dims[3],int ndim,const double* sx,const double* sy,const double* sz,int N,double dt,int steps,int integ,const int nb[3],const int bs[3],double* ox,double* oy,double* oz,int* oa,bool pers);
bool codata_gpu_fff_trace_many(const double* hu,const double* hv,const double* hw,const int dims[3],int ndim,const double* sx,const double* sy,const double* sz,int N,double dt,int steps,int integ,const int nb[3],const int bs[3],double* ox,double* oy,double* oz,int* oa,bool pers);
int codata_mpmc_num_queues_for_device(int nBlocks);
int codata_opt_num_workers_for_device(int integrator);
size_t codata_opt_shmem_bytes(int b,int g,int ndim);
void codata_mpmc_create_queues(MPMCQueue* hq,int nQ,int nBlocks);
void codata_mpmc_destroy_queues(MPMCQueue* hq,int nQ);
void codata_interleave_velocities_float4(const double* hu,const double* hv,const double* hw,size_t n,float4* out);
void codata_interleave_velocities_float4_f(const float* hu,const float* hv,const float* hw,size_t n,float4* out);
double codata_opt_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_gm_pop_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc);
double codata_surface_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc);
} // ftk2
