#pragma once
/**
 * @file codata_particle_cuda.cuh
 * @brief CoDATA GPU particle tracing — persistent thread blocks (SC'25).
 *
 * Implements GPU-accelerated particle tracing per
 *   https://arxiv.org/abs/2612.18765  (CoDATA: persistent thread blocks,
 *   shared-mem staging, 10.22× GPU POP, 28.3% peak FLOPS proxy).
 *
 * CPU fallback is always available (FTK_HAVE_CUDA==0 or no device).
 * CUDA kernels are gated FTK_HAVE_CUDA && __CUDACC__.
 */

#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstddef>

namespace ftk2 {

// ─────────────────────────────────────────────────────────────
// POD for device — must be trivially copyable, passed by value to kernels
// ─────────────────────────────────────────────────────────────
struct ParticleDeviceData {
  const double* vel_u = nullptr;   ///< device ptr: velocity u component [nverts]
  const double* vel_v = nullptr;   ///< device ptr: v component
  const double* vel_w = nullptr;   ///< device ptr: w component (3D only, may be null)

  double* pos_x = nullptr;         ///< device ptr: particle x positions [n_particles] (SoA)
  double* pos_y = nullptr;
  double* pos_z = nullptr;         ///< null for 2D

  int* block_ids = nullptr;        ///< device ptr: spatial block assignment per particle
  int* active    = nullptr;        ///< device ptr: 1=alive, 0=exited

  int ndim = 3;                    ///< 2 or 3
  int dims[3] = {0,0,0};           ///< grid dims {nx, ny, nz}
  double dt = 0.01;
  int max_steps = 1000;
  int n_particles = 0;

  int n_blocks[3] = {1,1,1};       ///< spatial decomposition (# blocks per axis)
  int block_size[3] = {8,8,8};  ///< block size in grid cells — paper Table 1 optimal b=8
  int integrator = 1;              ///< 0=RK1/Euler, 1=RK4
  int use_smem = 1;                ///< 1=allow shared staging if tile fits, 0=force global (for bench w/o SMEM)
};

// Default CoDATA GPU block tiling: 8^3 cells per spatial block (paper Table 1 optimal).
// b=8 => tile (b+1)^3*3*8 = 9^3*24 = 17496 B < 48 KB shared, 3 workers/SM.
// Mirrors the paper's block granularity; adjust to match mesh dims.
inline void codata_default_blocking(const int dims[3], int ndim,
                                    int n_blocks[3], int block_size[3]) {
  int bs = 8;
  for (int d=0; d<3; ++d) {
    if (d < ndim) {
      block_size[d] = bs;
      int dim = dims[d] > 1 ? dims[d]-1 : 1; // cells, not verts
      n_blocks[d] = (dim + bs -1)/ bs;
      if (n_blocks[d] < 1) n_blocks[d]=1;
    } else {
      n_blocks[d]=1; block_size[d]=1;
    }
  }
}

#if FTK_HAVE_CUDA
#if defined(__CUDACC__)
// Kernels (defined in .cu, nvcc only)
template<int NDIM>
__global__ void codata_trace_kernel_persistent(
    ParticleDeviceData dd,
    double* next_pos_x, double* next_pos_y, double* next_pos_z,
    int* next_active);

__global__ void codata_trace_kernel_simple(
    ParticleDeviceData dd,
    double* next_pos_x, double* next_pos_y, double* next_pos_z,
    int* next_active);

__global__ void codata_rebin_kernel(
    const double* pos_x, const double* pos_y, const double* pos_z,
    int* block_ids, const int* active,
    int n_particles, int ndim,
    int dims0,int dims1,int dims2,
    int nbx,int nby,int nbz,
    int bsx,int bsy,int bsz);
#endif // __CUDACC__

// Host wrappers — visible to C++ (FTK_HAVE_CUDA=1) and to nvcc
int  codata_gpu_step(ParticleDeviceData& dd,
                     double* d_next_x, double* d_next_y, double* d_next_z,
                     int* d_next_active, bool use_persistent=true);

// Extended step with explicit SMEM control — force_no_smem=true forces global path even if tile fits
int  codata_gpu_step_ex(ParticleDeviceData& dd,
                        double* d_next_x, double* d_next_y, double* d_next_z,
                        int* d_next_active, bool use_persistent=true, bool force_no_smem=false);

void codata_gpu_rebin(double* d_pos_x, double* d_pos_y, double* d_pos_z,
                      int* d_block_ids, int* d_active,
                      int n_particles, const ParticleDeviceData& dd);

// Multi-step: host owns h_vel_* [nverts] and seeds, provides output SoA [(max_steps+1)*n_particles].
bool codata_gpu_trace_many(
    const double* h_vel_u, const double* h_vel_v, const double* h_vel_w,
    const int dims[3], int ndim,
    const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
    int n_particles, double dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    double* h_out_x, double* h_out_y, double* h_out_z,
    int* h_out_active, bool use_persistent=true);

// FFF overload — identical binning, semantically distinct for docs/perf tracking
bool codata_gpu_fff_trace_many(
    const double* h_vel_u, const double* h_vel_v, const double* h_vel_w,
    const int dims[3], int ndim,
    const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
    int n_particles, double dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    double* h_out_x, double* h_out_y, double* h_out_z,
    int* h_out_active, bool use_persistent=true);

#endif // FTK_HAVE_CUDA

// ─────────────────────────────────────────────────────────────
 // MPMC queue (Vyukov bounded MPMC) — Supplement Implementation Details
 // Multiple queues distribute contention (paper: 8 for A100, 4 for A30 with 38 SMs)
 // Each queue: ring buffer + sequence-number array + atomic enq/deq counters
 // ─────────────────────────────────────────────────────────────
 struct MPMCQueue {
   int* items;       ///< ring buffer [capacity]
   int* seq;         ///< sequence numbers [capacity] — Vyukov
   int* enq_pos;     ///< atomic enqueue counter (device ptr to single int)
   int* deq_pos;     ///< atomic dequeue counter (device ptr to single int)
   int  capacity;    ///< power-of-two for mask
   int  mask;        ///< capacity-1 for fast modulo
 };

 #if defined(__CUDACC__)
 __device__ bool mpmc_enqueue(MPMCQueue* q, int val);
 __device__ int  mpmc_dequeue(MPMCQueue* q);
 __device__ int  mpmc_dequeue_multi(MPMCQueue* queues, int nQueues, int wid_seed);
 template<int NDIM>
 __global__ void codata_mpmc_step_kernel(
     MPMCQueue* queues, int nQueues,
     const int* block_offsets, const int* block_counts,
     const int* block_tasklets,
     ParticleDeviceData dd,
     double* next_pos_x, double* next_pos_y, double* next_pos_z,
     int* next_active, int* next_block_ids,
     int* global_unfinished);
 __global__ void codata_histogram_kernel(
     const int* block_ids, const int* active,
     int n_particles, int* block_counts, int nBlocks);
 __global__ void codata_scatter_kernel(
     const int* block_ids, const int* active,
     int n_particles,
     const int* block_offsets, int* block_write_pos,
     int* block_tasklets);
 __global__ void codata_enqueue_blocklets_kernel(
     const int* block_counts, int nBlocks,
     MPMCQueue* queues, int nQueues);
 __global__ void codata_mpmc_init_seq_kernel(int* seq, int capacity);
 #endif // __CUDACC__

 // MPMC host helpers
 int  codata_mpmc_num_queues_for_device(int nBlocks);
 int  codata_mpmc_num_workers_for_device();
 void codata_mpmc_create_queues(MPMCQueue* h_queues, int nQueues, int nBlocks);
 void codata_mpmc_destroy_queues(MPMCQueue* h_queues, int nQueues);
 void codata_mpmc_reset_queues(MPMCQueue* d_queues, MPMCQueue* h_queues, int nQueues);
 int  codata_gpu_step_mpmc(
     ParticleDeviceData& dd,
     double* d_next_x, double* d_next_y, double* d_next_z,
     int* d_next_active, int* d_next_block_ids,
     int* d_block_counts, int* d_block_offsets, int* d_block_write_pos,
     int* d_block_tasklets,
     MPMCQueue* d_queues, int nQueues,
     int* d_global_unfinished,
     bool force_no_smem=false);
 bool codata_gpu_trace_many_mpmc(
     const double* h_vel_u, const double* h_vel_v, const double* h_vel_w,
     const int dims[3], int ndim,
     const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
     int n_particles, double dt, int max_steps, int integrator,
     const int n_blocks[3], const int block_size[3],
     double* h_out_x, double* h_out_y, double* h_out_z,
     int* h_out_active, int nQueues_override=0);

 
// ── CoDATA-Opt persistent full (float32 AoS, fixed ghost (b+1)^3 9^3 17.5K, M=4096) ──
struct ParticleDeviceDataOpt {
  const float4* vel_uvw = nullptr;
  float* pos_x = nullptr;
  float* pos_y = nullptr;
  float* pos_z = nullptr;
  int* step_cnt = nullptr;
  int* alive = nullptr;
  int ndim = 3;
  int dims[3] = {0,0,0};
  float dt = 0.05f;
  int max_steps = 10000;
  int n_particles = 0;
  int n_blocks[3] = {1,1,1};
  int block_size[3] = {8,8,8};
  int integrator = 1;
  int g = 1;
  cudaSurfaceObject_t surf = 0; // 0=global __ldg fallback, else surface cache (TM-POP / CoDATA fallback)
  int shm_thresh = 4;   ///< shm vs surface threshold: if batch > shm_thresh use SHM staging else direct surface
  int exch_thresh = 4;  ///< exchange vs local threshold: if batch > exch_thresh enqueue dst via MPMC else keep locally
};
int  codata_opt_num_workers_for_device(int integrator);
size_t codata_opt_shmem_bytes(int b, int g, int ndim);
void codata_opt_set_thresholds(int shm_thresh, int exch_thresh);
void codata_opt_get_thresholds(int &shm_thresh, int &exch_thresh);
bool codata_gpu_trace_many_opt(
    const float4* h_vel_uvw,
    const int dims[3], int ndim,
    const float* h_seed_x, const float* h_seed_y, const float* h_seed_z,
    int n_particles, float dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    float* h_out_x, float* h_out_y, float* h_out_z,
    int* h_out_step_cnt, int* h_out_alive,
    bool use_smem=true, int nQueues_override=0);
// VANILLA single persistent kernel — no host loops, live MPMC, while(global_unfinished)
template<int NDIM>
__global__ void codata_vanilla_persistent(
    MPMCQueue* queues, int nQueues,
    const int* block_offsets, const int* block_counts,
    int* block_batch_next,
    const int* block_tasklets,
    ParticleDeviceDataOpt dd,
    float* pos_x, float* pos_y, float* pos_z,
    int* step_cnt, int* alive,
    int* block_pending,
    int* global_unfinished);

void codata_interleave_velocities_float4(const double* h_u, const double* h_v, const double* h_w, size_t nverts, float4* out_uvw);
void codata_interleave_velocities_float4_f(const float* h_u, const float* h_v, const float* h_w, size_t nverts, float4* out_uvw);
double codata_opt_timed_kernel(
    const float4* h_vel_uvw,
    const int dims[3], int ndim,
    const float* h_seed_x, const float* h_seed_y, const float* h_seed_z,
    int n_particles, float dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    bool use_smem, int nQueues_override,
    int warmup, int repeats,
    double& out_rho_B, int& out_nblocks, int& out_nocc);
// Surface TM-POP vs GM-POP vs CoDATA+surface fallback (plume 126x126x512 97MB 16384 blocks)
struct CodataSurfaceField;
bool codata_surface_create(const float4* h_vel_uvw, const int dims[3], CodataSurfaceField& out);
void codata_surface_destroy(CodataSurfaceField& f);
double codata_surface_timed_kernel(
    const float4* h_vel_uvw,
    const int dims[3], int ndim,
    const float* h_seed_x, const float* h_seed_y, const float* h_seed_z,
    int n_particles, float dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    int warmup, int repeats,
    double& out_rho_B, int& out_nblocks, int& out_nocc);
double codata_surface_codata_timed_kernel(
    const float4* h_vel_uvw,
    const int dims[3], int ndim,
    const float* h_seed_x, const float* h_seed_y, const float* h_seed_z,
    int n_particles, float dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    bool use_smem, int nQueues_override,
    int warmup, int repeats,
    double& out_rho_B, int& out_nblocks, int& out_nocc);
} // namespace ftk2
