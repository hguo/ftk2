#pragma once
/**
 * @file codata_particle_cuda.cuh
 * @brief CoDATA GPU particle tracing — persistent thread blocks (SC'25) with AoS coalescing.
 *
 * Implements GPU-accelerated particle tracing per
 *   https://arxiv.org/abs/2612.18765  (CoDATA: persistent thread blocks,
 *   shared-mem staging, 10.22× GPU POP, 28.3% peak FLOPS).
 *
 * CPU fallback is always available (FTK_HAVE_CUDA==0 or no device).
 * CUDA kernels are gated FTK_HAVE_CUDA && __CUDACC__.
 *
 * Memory layout (coherency optimized):
 *   SoA (legacy, fallback via -DCODATA_USE_SOA): 3× separate vel_u/v/w double*,
 *     3× fetches per corner uncoalesced (4×3×8=96B RK4 per trilinear with float,
 *     192B with double), 3 transactions per corner.
 *   AoS (default, coalesced): single float4* vel_uvw (x=u,y=v,z=w,w=0) 16B per
 *     vertex, one coalesced 16B transaction per corner via __ldg(&vel[idx]),
 *     8 corners =128B in 8 transactions vs SoA 3×8=24 transactions (float).
 *     For double field, double4 (32B) or stride-3 double (24B) with 1-2 tx/corner
 *     vs 3 tx. Shared staging: float4 tile_n =16KB for b=8 (9^3) vs SoA 3×tile*4=12KB,
 *     still fits 48KB with 3 workers/SM (3×16KB=48KB), one cooperative load loop vs 3.
 *
 * Paper: Sec 4 single-precision field+positions (Plume 97MB float32 vs 194MB double,
 *   2× BW). We provide both float (default, BW-optimal) and double templated paths.
 */

#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstddef>

namespace ftk2 {

// ─────────────────────────────────────────────────────────────
// Velocity field layout — SoA vs AoS
// ─────────────────────────────────────────────────────────────

// AoS interleaved field: float4 per vertex (x=u,y=v,z=w,w=0) — 16B aligned coalesced
// For double field, use double3 (24B) or double4 (32B padded). We provide both.
struct VelocityAoS_Float {
  float4* uvw = nullptr;   ///< device ptr: interleaved [nverts] float4 (16B/vert)
};

struct VelocityAoS_Double {
  double* uvw = nullptr;   ///< device ptr: interleaved [nverts*3] double stride-3 (24B/vert)
  // alternative padded: double4* uvw4; // 32B/vert, 1 extra double padding
};

struct VelocitySoA {
  const float*  u_f = nullptr;  ///< float SoA (for BW comparison)
  const float*  v_f = nullptr;
  const float*  w_f = nullptr;
  const double* u_d = nullptr;  ///< double SoA (legacy)
  const double* v_d = nullptr;
  const double* w_d = nullptr;
};

// ─────────────────────────────────────────────────────────────
// POD for device — must be trivially copyable, passed by value to kernels
// ─────────────────────────────────────────────────────────────
struct ParticleDeviceData {
  // Unified layout: both SoA and AoS members always present; CODATA_USE_SOA selects kernel path
  // AoS coalesced (default): single float4* vel_uvw 16B/vert, one __ldg per corner (8 tx vs 24 SoA)
  const float4* vel_uvw = nullptr;   ///< AoS: interleaved [nverts] float4 (x=u,y=v,z=w,w=0) 16B
  const double* vel_uvw_d = nullptr; ///< AoS double: interleaved [nverts*3] double stride-3 24B, null if float
  int vel_is_double = 0;             ///< AoS flag: 0=float4, 1=double stride-3
  // SoA legacy (fallback via -DCODATA_USE_SOA): 3 separate arrays, uncoalesced 3× fetches/corner
  const double* vel_u = nullptr;   ///< SoA: velocity u component [nverts] (may be null in AoS mode)
  const double* vel_v = nullptr;   ///< SoA: v component
  const double* vel_w = nullptr;   ///< SoA: w component (3D only, may be null)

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

// Helper to compute AoS shared memory bytes: tile=float4 per vert =16*tile_n
// vs SoA 3*tile*4=12*tile_n (float) or 3*tile*8=24*tile_n (double)
// b=8 => tile=9^3=729, AoS float4: 11,664 B (vs SoA float 8,748 B / double 17,496 B)
// Both fit 48KB with 3 workers/SM: 3*11,664=34,992 <48KB (AoS), 3*17,496=52,488 ~48KB limit (double SoA)
inline size_t codata_aos_shmem_bytes(int tx,int ty,int tz) {
  return (size_t)tx*ty*tz * sizeof(float4); // 16*tile_n
}
inline size_t codata_soa_shmem_bytes(int tx,int ty,int tz) {
  return (size_t)tx*ty*tz * 3 * sizeof(double); // 24*tile_n (double) or 12*tile_n (float)
}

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

// ── Host helpers for AoS interleaved field ──
// make_paper_field_interleaved: create single float4 array from 3 ndarrays
// upload via cudaMemcpy of nverts*16B (float4) vs 3× nverts*8B (double SoA) = 50% more BW but coalesced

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

// AoS multi-step: host owns interleaved float4 [nverts] (x=u,y=v,z=w,w=0) — coalesced path
bool codata_gpu_trace_many_aos(
    const float4* h_vel_uvw, // host interleaved float4 [nverts]
    const int dims[3], int ndim,
    const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
    int n_particles, double dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    double* h_out_x, double* h_out_y, double* h_out_z,
    int* h_out_active, bool use_persistent=true);

// AoS float helpers: interleave 3 double/float arrays into float4 host array for upload
void codata_interleave_velocities_float(
    const double* h_u, const double* h_v, const double* h_w,
    size_t nverts, float4* out_uvw);
void codata_interleave_velocities_float_f(
    const float* h_u, const float* h_v, const float* h_w,
    size_t nverts, float4* out_uvw);

// Templated field generator for benchmarks: make_paper_field_interleaved<T>
// T=float or double, generates swirl proxy as interleaved AoS
template<typename VelT>
void codata_make_field_interleaved(int grid, VelT* out_vel, size_t nverts, int ndim=3);

// FFF overload — identical binning, semantically distinct for docs/perf tracking
bool codata_gpu_fff_trace_many(
    const double* h_vel_u, const double* h_vel_v, const double* h_vel_w,
    const int dims[3], int ndim,
    const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
    int n_particles, double dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    double* h_out_x, double* h_out_y, double* h_out_z,
    int* h_out_active, bool use_persistent=true);

bool codata_gpu_fff_trace_many_aos(
    const float4* h_vel_uvw,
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
 // AoS MPMC variant — coalesced field
 bool codata_gpu_trace_many_mpmc_aos(
     const float4* h_vel_uvw,
     const int dims[3], int ndim,
     const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
     int n_particles, double dt, int max_steps, int integrator,
     const int n_blocks[3], const int block_size[3],
     double* h_out_x, double* h_out_y, double* h_out_z,
     int* h_out_active, int nQueues_override=0);

 } // namespace ftk2
