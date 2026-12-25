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

} // namespace ftk2
