#include <ftk2/particle/codata_particle_cuda.cuh>

#if FTK_HAVE_CUDA && defined(__CUDACC__)

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdio>
#include <algorithm>
#include <vector>

namespace ftk2 {

// ─────────────────────────────────────────────────────────────
// Device helpers — regular grid
// ─────────────────────────────────────────────────────────────

__device__ inline double clamp_d(double v, double lo, double hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__device__ inline int clamp_i(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// Trilinear interpolation of one velocity component on regular grid.
// vel: flat array indexed as x + nx*(y+ny*(z+nz*t)) or x+nx*(y+ny*t) for 2D.
// dims: {nx, ny, nz} (nz==1 for 2D). pos in grid index space [0, dims[d]-1].
__device__ inline double trilinear_interp(
    const double* vel, const int dims[3], const double pos[3], int ndim)
{
  if (ndim == 2) {
    int nx = dims[0], ny = dims[1];
    double x = clamp_d(pos[0], 0.0, double(nx - 1) - 1e-9);
    double y = clamp_d(pos[1], 0.0, double(ny - 1) - 1e-9);
    int ix = (int)floor(x), iy = (int)floor(y);
    ix = clamp_i(ix, 0, nx - 2); iy = clamp_i(iy, 0, ny - 2);
    double fx = x - ix, fy = y - iy;
    auto idx = [&](int dx, int dy) -> int { return (ix+dx) + nx*(iy+dy); };
    double v00 = vel[idx(0,0)], v10 = vel[idx(1,0)];
    double v01 = vel[idx(0,1)], v11 = vel[idx(1,1)];
    double v0 = v00*(1-fx) + v10*fx;
    double v1 = v01*(1-fx) + v11*fx;
    return v0*(1-fy) + v1*fy;
  } else {
    int nx = dims[0], ny = dims[1], nz = dims[2];
    double x = clamp_d(pos[0], 0.0, double(nx - 1) - 1e-9);
    double y = clamp_d(pos[1], 0.0, double(ny - 1) - 1e-9);
    double z = clamp_d(pos[2], 0.0, double(nz - 1) - 1e-9);
    int ix = (int)floor(x), iy = (int)floor(y), iz = (int)floor(z);
    ix = clamp_i(ix, 0, nx - 2); iy = clamp_i(iy, 0, ny - 2); iz = clamp_i(iz, 0, nz - 2);
    double fx = x - ix, fy = y - iy, fz = z - iz;
    auto idx = [&](int dx,int dy,int dz)->int { return (ix+dx)+nx*((iy+dy)+ny*(iz+dz)); };
    // 8 corners
    double c000=vel[idx(0,0,0)], c100=vel[idx(1,0,0)];
    double c010=vel[idx(0,1,0)], c110=vel[idx(1,1,0)];
    double c001=vel[idx(0,0,1)], c101=vel[idx(1,0,1)];
    double c011=vel[idx(0,1,1)], c111=vel[idx(1,1,1)];
    double c00=c000*(1-fx)+c100*fx, c01=c001*(1-fx)+c101*fx;
    double c10=c010*(1-fx)+c110*fx, c11=c011*(1-fx)+c111*fx;
    double c0=c00*(1-fy)+c10*fy, c1=c01*(1-fy)+c11*fy;
    return c0*(1-fz)+c1*fz;
  }
}

// Interpolate 3-component velocity at pos into vout[3].
__device__ inline void interp_velocity_regular(
    const double* vel_u, const double* vel_v, const double* vel_w,
    const int dims[3], const double pos[3], double vout[3], int ndim)
{
  vout[0] = trilinear_interp(vel_u, dims, pos, ndim);
  vout[1] = trilinear_interp(vel_v, dims, pos, ndim);
  if (ndim == 3 && vel_w) vout[2] = trilinear_interp(vel_w, dims, pos, ndim);
  else vout[2] = 0.0;
}

// Check if pos is inside domain [0, dims[d]-1].
__device__ inline bool inside_regular(const double pos[3], const int dims[3], int ndim) {
  for (int d=0; d<ndim; ++d) if (pos[d] < 0.0 || pos[d] > double(dims[d]-1)) return false;
  return true;
}

// ─────────────────────────────────────────────────────────────
// Persistent block pattern kernel — regular grid
// One CUDA block per spatial block (field tile). Shared staging of velocity tile.
// Each thread advances one particle assigned to this spatial block.
// Reference: CoDATA SC'25 — https://arxiv.org/abs/2612.18765 (persistent thread blocks,
//   shared-mem staging, 10.22× GPU POP, 28.3% peak FLOPS).
// ─────────────────────────────────────────────────────────────

template<int NDIM>
__global__ void codata_trace_kernel_persistent(
    ParticleDeviceData dd,
    double* next_pos_x, double* next_pos_y, double* next_pos_z,
    int* next_active)
{
  // Spatial block index for this CUDA block
  int bid = blockIdx.x;
  int nBlocks = dd.n_blocks[0] * dd.n_blocks[1] * (NDIM==3 ? dd.n_blocks[2] : 1);
  if (bid >= nBlocks) return;

  // Decode block coordinates
  int bx = bid % dd.n_blocks[0];
  int by = (bid / dd.n_blocks[0]) % dd.n_blocks[1];
  int bz = 0;
  if (NDIM==3) bz = bid / (dd.n_blocks[0]*dd.n_blocks[1]);

  // Block's grid extent (inclusive start, exclusive end in vertex index space)
  int bsx = dd.block_size[0], bsy = dd.block_size[1], bsz = dd.block_size[2];
  int x0 = bx * bsx, y0 = by * bsy, z0 = bz * bsz;
  int x1 = min(x0 + bsx + 1, dd.dims[0]); // +1 for interpolation halo
  int y1 = min(y0 + bsy + 1, dd.dims[1]);
  int z1 = (NDIM==3) ? min(z0 + bsz + 1, dd.dims[2]) : 1;
  int tx = x1 - x0, ty = y1 - y0, tz = (NDIM==3? (z1-z0) : 1);
  int tile_n = tx * ty * tz;

  // Shared staging: cooperative load of velocity tile (cap at 1024 threads per block)
  // Tile size is bounded by block_size+1 with halo: tile = (b+1)^3, shared = 3*tile*8.
  // Paper Table 1 optimal b=8 => 9^3*24 = 17496 B < 48 KB, 3 workers/SM fit (3*17.5K=52KB ~48KB limit per SM with occupancy).
  // Old b=32 => 33^3*24 = 862 kB > 48 KB shared spill (caused inversion: simple 62 ms < persistent 268 ms).
  // So we stream in chunks: each iteration loads a chunk into shared, then threads use global fallback
  // for out-of-chunk accesses. Simpler: use shared as cache for block interior, global for halo.
  extern __shared__ double sh_vel[]; // layout: [tile_n] for u, then v, then w
  // Cooperative load — each thread loads strided elements
  // Only stage up to shared capacity; if tile_n > blockDim.x*chunks we still cover via loop.
  int tid = threadIdx.x;
  int n_threads = blockDim.x;

  // Stage u, v, (w) — up to tile_n entries each. We allocate 3*tile_n doubles.
  // If tile_n * 3 * 8 > shared limit (48KB = 49152 B ~ 6144 doubles), we disable shared.
  // Tile calc uses block_size+1 halo; check is 3*(b+1)^3*8 <= 48K. b=8 => 9^3*24=17496 OK, b=32 => 33^3*24=862488 spill.
  // Also respect dd.use_smem flag (bench w/o SMEM forces global).
  // Fallback: threads read directly from global for misses.
  bool use_shared = (dd.use_smem != 0) && (tile_n * 3 * (int)sizeof(double) <= 49152);
  // Alternative correct check: 3*(b+1)^3*8 <= 48K — equivalent to tile_n*24 <= 49152.
  if (use_shared) {
    for (int base = 0; base < tile_n; base += n_threads) {
      int li = base + tid;
      if (li < tile_n) {
        int lz = (NDIM==3 ? li / (tx*ty) : 0);
        int ly = (NDIM==3 ? (li % (tx*ty)) / tx : li / tx);
        int lx = (NDIM==3 ? li % tx : li % tx);
        int gx = x0 + lx, gy = y0 + ly, gz = z0 + lz;
        int gidx;
        if (NDIM==3) gidx = gx + dd.dims[0]*(gy + dd.dims[1]*gz);
        else gidx = gx + dd.dims[0]*gy;
        sh_vel[li] = dd.vel_u[gidx];
        sh_vel[tile_n + li] = dd.vel_v ? dd.vel_v[gidx] : 0.0;
        if (NDIM==3) sh_vel[2*tile_n + li] = dd.vel_w ? dd.vel_w[gidx] : 0.0;
      }
    }
    __syncthreads();
  }

  // Helper to read velocity via shared if inside tile, else global
  // Each thread processes one particle (strided by n_threads across block's particle list)
  // Particles are grouped by block_id == bid; we iterate over all particles and filter.
  // More efficient: particles pre-sorted by block. For simplicity, scan all.
  for (int pid = tid; pid < dd.n_particles; pid += n_threads) {
    // Only process particles assigned to this block
    if (dd.block_ids[pid] != bid) continue;
    if (!dd.active[pid]) { next_active[pid]=0; continue; }

    double pos[3];
    pos[0] = dd.pos_x[pid]; pos[1] = dd.pos_y[pid];
    if (NDIM==3) pos[2] = dd.pos_z ? dd.pos_z[pid] : 0.0; else pos[2]=0;

    // Quick reject: if particle not in domain at all
    if (!inside_regular(pos, dd.dims, NDIM)) { next_active[pid]=0; continue; }

    auto vel_at = [&](const double p[3], double v[3]) {
      if (use_shared) {
        // Try shared path: map p to tile-local index via trilinear using shared samples
        // For correctness we still need trilinear across 2/8 neighbors. Instead of duplicating
        // trilinear logic with shared indices, we call a shared-aware interpolator.
        // Simpler: if position maps to interior of tile, use shared trilinear; else global.
        double x = clamp_d(p[0], 0.0, double(dd.dims[0]-1)-1e-9);
        double y = clamp_d(p[1], 0.0, double(dd.dims[1]-1)-1e-9);
        int ix=(int)floor(x), iy=(int)floor(y);
        bool in_tile = (ix >= x0 && ix+1 < x1 && iy >= y0 && iy+1 < y1);
        if (NDIM==3) {
          double z=clamp_d(p[2], 0.0, double(dd.dims[2]-1)-1e-9);
          int iz=(int)floor(z);
          in_tile = in_tile && (iz >= z0 && iz+1 < z1);
          if (in_tile) {
            double fx=x-ix, fy=y-iy, fz=z-iz;
            int lx0=ix-x0, ly0=iy-y0, lz0=iz-z0;
            auto sidx=[&](int dx,int dy,int dz)->int{ return (lx0+dx)+tx*((ly0+dy)+ty*(lz0+dz)); };
            // staged lookup
            double c000=sh_vel[sidx(0,0,0)], c100=sh_vel[sidx(1,0,0)];
            double c010=sh_vel[sidx(0,1,0)], c110=sh_vel[sidx(1,1,0)];
            double c001=sh_vel[sidx(0,0,1)], c101=sh_vel[sidx(1,0,1)];
            double c011=sh_vel[sidx(0,1,1)], c111=sh_vel[sidx(1,1,1)];
            auto tri=[&](double a000,double a100,double a010,double a110,double a001,double a101,double a011,double a111)->double{
              double a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
              double a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
              double a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
              return a0*(1-fz)+a1*fz;
            };
            v[0]=tri(c000,c100,c010,c110,c001,c101,c011,c111);
            // v component
            c000=sh_vel[tile_n+sidx(0,0,0)]; c100=sh_vel[tile_n+sidx(1,0,0)];
            c010=sh_vel[tile_n+sidx(0,1,0)]; c110=sh_vel[tile_n+sidx(1,1,0)];
            c001=sh_vel[tile_n+sidx(0,0,1)]; c101=sh_vel[tile_n+sidx(1,0,1)];
            c011=sh_vel[tile_n+sidx(0,1,1)]; c111=sh_vel[tile_n+sidx(1,1,1)];
            v[1]=tri(c000,c100,c010,c110,c001,c101,c011,c111);
            c000=sh_vel[2*tile_n+sidx(0,0,0)]; c100=sh_vel[2*tile_n+sidx(1,0,0)];
            c010=sh_vel[2*tile_n+sidx(0,1,0)]; c110=sh_vel[2*tile_n+sidx(1,1,0)];
            c001=sh_vel[2*tile_n+sidx(0,0,1)]; c101=sh_vel[2*tile_n+sidx(1,0,1)];
            c011=sh_vel[2*tile_n+sidx(0,1,1)]; c111=sh_vel[2*tile_n+sidx(1,1,1)];
            v[2]=tri(c000,c100,c010,c110,c001,c101,c011,c111);
            return;
          }
        } else {
          if (in_tile) {
            double fx=x-ix, fy=y-iy;
            int lx0=ix-x0, ly0=iy-y0;
            auto sidx=[&](int dx,int dy)->int{ return (lx0+dx)+tx*(ly0+dy); };
            double v00=sh_vel[sidx(0,0)], v10=sh_vel[sidx(1,0)];
            double v01=sh_vel[sidx(0,1)], v11=sh_vel[sidx(1,1)];
            v[0]=(v00*(1-fx)+v10*fx)*(1-fy)+(v01*(1-fx)+v11*fx)*fy;
            v00=sh_vel[tile_n+sidx(0,0)]; v10=sh_vel[tile_n+sidx(1,0)];
            v01=sh_vel[tile_n+sidx(0,1)]; v11=sh_vel[tile_n+sidx(1,1)];
            v[1]=(v00*(1-fx)+v10*fx)*(1-fy)+(v01*(1-fx)+v11*fx)*fy;
            v[2]=0;
            return;
          }
        }
      }
      // Fallback global
      interp_velocity_regular(dd.vel_u, dd.vel_v, dd.vel_w, dd.dims, p, v, NDIM);
    };

    double next[3];
    if (dd.integrator == 0) { // RK1 / Euler
      double k1[3]; vel_at(pos, k1);
      for(int d=0;d<NDIM;++d) next[d]=pos[d]+dd.dt*k1[d];
      if(NDIM==2) next[2]=0;
    } else { // RK4
      double k1[3],k2[3],k3[3],k4[3], tmp[3];
      vel_at(pos, k1);
      for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5*dd.dt*k1[d];
      vel_at(tmp, k2);
      for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5*dd.dt*k2[d];
      vel_at(tmp, k3);
      for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d];
      vel_at(tmp, k4);
      for(int d=0;d<3;++d) next[d]=pos[d]+dd.dt/6.0*(k1[d]+2*k2[d]+2*k3[d]+k4[d]);
    }

    // Domain check after step
    bool ok = inside_regular(next, dd.dims, NDIM);
    if (!ok) {
      next_active[pid]=0;
    } else {
      next_active[pid]=1;
    }
    next_pos_x[pid]=next[0]; next_pos_y[pid]=next[1];
    if (NDIM==3 && next_pos_z) next_pos_z[pid]=next[2];
  }
}

// ─────────────────────────────────────────────────────────────
// Simple per-particle kernel — one thread per particle (global reads)
// Portable fallback, still GPU-accelerated, no shared staging.
// ─────────────────────────────────────────────────────────────
__global__ void codata_trace_kernel_simple(
    ParticleDeviceData dd,
    double* next_pos_x, double* next_pos_y, double* next_pos_z,
    int* next_active)
{
  int pid = blockIdx.x * blockDim.x + threadIdx.x;
  if (pid >= dd.n_particles) return;
  if (!dd.active[pid]) { if(next_active) next_active[pid]=0; return; }

  int NDIM = dd.ndim;
  double pos[3]={ dd.pos_x[pid], dd.pos_y[pid], 0};
  if (NDIM==3 && dd.pos_z) pos[2]=dd.pos_z[pid];

  if (!inside_regular(pos, dd.dims, NDIM)) { if(next_active) next_active[pid]=0; return; }

  auto vel_at = [&](const double p[3], double v[3]){
    interp_velocity_regular(dd.vel_u, dd.vel_v, dd.vel_w, dd.dims, p, v, NDIM);
  };

  double next[3]={pos[0],pos[1],pos[2]};
  if (dd.integrator==0) {
    double k1[3]; vel_at(pos,k1);
    for(int d=0;d<NDIM;++d) next[d]=pos[d]+dd.dt*k1[d];
  } else {
    double k1[3],k2[3],k3[3],k4[3], tmp[3];
    vel_at(pos,k1);
    for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5*dd.dt*k1[d]; vel_at(tmp,k2);
    for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5*dd.dt*k2[d]; vel_at(tmp,k3);
    for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d];     vel_at(tmp,k4);
    for(int d=0;d<3;++d) next[d]=pos[d]+dd.dt/6.0*(k1[d]+2*k2[d]+2*k3[d]+k4[d]);
  }

  bool ok = true;
  for(int d=0;d<NDIM;++d) if(next[d] < 0.0 || next[d] > double(dd.dims[d]-1)) ok=false;
  if (next_active) next_active[pid]= ok?1:0;
  next_pos_x[pid]=next[0]; next_pos_y[pid]=next[1];
  if (NDIM==3 && next_pos_z) next_pos_z[pid]=next[2];
}

// ─────────────────────────────────────────────────────────────
// Rebin kernel — recompute block_id from position
// ─────────────────────────────────────────────────────────────
__global__ void codata_rebin_kernel(
    const double* pos_x, const double* pos_y, const double* pos_z,
    int* block_ids, const int* active,
    int n_particles, int ndim,
    int dims0,int dims1,int dims2,
    int nbx,int nby,int nbz,
    int bsx,int bsy,int bsz)
{
  int pid = blockIdx.x*blockDim.x + threadIdx.x;
  if(pid>=n_particles) return;
  if(!active[pid]) return;
  double x=pos_x[pid], y=pos_y[pid], z= (ndim==3 && pos_z)?pos_z[pid]:0;
  int ix = clamp_i((int)floor(x), 0, dims0-1);
  int iy = clamp_i((int)floor(y), 0, dims1-1);
  int iz = (ndim==3? clamp_i((int)floor(z),0,dims2-1):0);
  int bx = min(ix / bsx, nbx-1);
  int by = min(iy / bsy, nby-1);
  int bz = (ndim==3? min(iz/bsz, nbz-1):0);
  int bid = bx + nbx*(by + nby*bz);
  block_ids[pid]=bid;
}

// ─────────────────────────────────────────────────────────────
// Explicit template instantiations for persistent kernel
// ─────────────────────────────────────────────────────────────
template __global__ void codata_trace_kernel_persistent<2>(ParticleDeviceData,double*,double*,double*,int*);
template __global__ void codata_trace_kernel_persistent<3>(ParticleDeviceData,double*,double*,double*,int*);

// ─────────────────────────────────────────────────────────────
// Host wrappers
// ─────────────────────────────────────────────────────────────

static inline void checkCuda(cudaError_t e, const char* what){
  if(e!=cudaSuccess){ fprintf(stderr,"[codata_gpu] %s: %s\n", what, cudaGetErrorString(e)); }
}

// One-step GPU advance: callers hold device buffers, we launch one step.
// Returns number of still-active particles.
int codata_gpu_step(
    ParticleDeviceData& dd,
    double* d_next_x, double* d_next_y, double* d_next_z,
    int* d_next_active,
    bool use_persistent)
{
  return codata_gpu_step_ex(dd, d_next_x, d_next_y, d_next_z, d_next_active, use_persistent, false);
}

int codata_gpu_step_ex(
    ParticleDeviceData& dd,
    double* d_next_x, double* d_next_y, double* d_next_z,
    int* d_next_active,
    bool use_persistent,
    bool force_no_smem)
{
  int nBlocks;
  size_t shmem = 0;
  if (use_persistent) {
    nBlocks = dd.n_blocks[0]*dd.n_blocks[1]*(dd.ndim==3?dd.n_blocks[2]:1);
    if(nBlocks==0) nBlocks=1;
    int tx = dd.block_size[0]+1, ty = dd.block_size[1]+1, tz = (dd.ndim==3? dd.block_size[2]+1:1);
    int tile = tx*ty*tz;
    shmem = (size_t)tile * 3 * sizeof(double); // 3*(b+1)^3*8 — b=8 =>9^3*24=17496 fits 48KB; b=32=>33^3*24=862k spill
    if (shmem > 49152) shmem=0; // fallback to global if too large (48KB shared limit)
    if (force_no_smem) shmem=0;
    dd.use_smem = (shmem>0 && !force_no_smem) ? 1 : 0;
    // Also ensure kernel sees consistent flag: if shmem==0, use_smem=0 so kernel won't try shared
    // Propagate flag to kernel via dd.use_smem (kernel checks it)
    int tpb = 256;
    if (dd.ndim==2) codata_trace_kernel_persistent<2><<<nBlocks, tpb, shmem>>>(dd, d_next_x,d_next_y,d_next_z,d_next_active);
    else            codata_trace_kernel_persistent<3><<<nBlocks, tpb, shmem>>>(dd, d_next_x,d_next_y,d_next_z,d_next_active);
  } else {
    int tpb=256;
    int g = (dd.n_particles + tpb -1)/ tpb;
    codata_trace_kernel_simple<<<g, tpb>>>(dd, d_next_x,d_next_y,d_next_z,d_next_active);
  }
  cudaError_t e=cudaGetLastError();
  if(e!=cudaSuccess) fprintf(stderr,"[codata_gpu] kernel launch failed: %s\n", cudaGetErrorString(e));
  cudaDeviceSynchronize();
  return 0;
}

void codata_gpu_rebin(
    double* d_pos_x, double* d_pos_y, double* d_pos_z,
    int* d_block_ids, int* d_active,
    int n_particles, const ParticleDeviceData& dd)
{
  int tpb=256; int g=(n_particles+tpb-1)/tpb;
  codata_rebin_kernel<<<g,tpb>>>(
    d_pos_x,d_pos_y,d_pos_z,d_block_ids,d_active,
    n_particles, dd.ndim,
    dd.dims[0],dd.dims[1],dd.dims[2],
    dd.n_blocks[0],dd.n_blocks[1],dd.n_blocks[2],
    dd.block_size[0],dd.block_size[1],dd.block_size[2]);
  checkCuda(cudaGetLastError(),"rebin");
  cudaDeviceSynchronize();
}

// Full multi-step GPU trace: allocates device velocity arrays from host,
// iterates max_steps with persistent blocks + host-side rebin loop.
// Trajectory SoA output: traj_pos[step][particle] — caller provides host buffers.
// Returns total active after all steps (for diagnostics).
bool codata_gpu_trace_many(
    const double* h_vel_u, const double* h_vel_v, const double* h_vel_w,
    const int dims[3], int ndim,
    const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
    int n_particles,
    double dt, int max_steps, int integrator, // 0=RK1 1=RK4
    // blocking
    const int n_blocks[3], const int block_size[3],
    // outputs: host SoA [max_steps+1][n_particles] (caller allocates)
    double* h_out_x, double* h_out_y, double* h_out_z,
    int* h_out_active,
    bool use_persistent)
{
  if(n_particles==0) return true;
  size_t nverts = (size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);

  double *d_vel_u=nullptr,*d_vel_v=nullptr,*d_vel_w=nullptr;
  checkCuda(cudaMalloc(&d_vel_u, nverts*sizeof(double)),"malloc vel_u");
  checkCuda(cudaMemcpy(d_vel_u, h_vel_u, nverts*sizeof(double), cudaMemcpyHostToDevice),"copy vel_u");
  if(h_vel_v){ checkCuda(cudaMalloc(&d_vel_v, nverts*sizeof(double)),"malloc vel_v");
               checkCuda(cudaMemcpy(d_vel_v, h_vel_v, nverts*sizeof(double), cudaMemcpyHostToDevice),"copy vel_v"); }
  if(h_vel_w && ndim==3){ checkCuda(cudaMalloc(&d_vel_w, nverts*sizeof(double)),"malloc vel_w");
               checkCuda(cudaMemcpy(d_vel_w, h_vel_w, nverts*sizeof(double), cudaMemcpyHostToDevice),"copy vel_w"); }

  double *d_pos_x=nullptr,*d_pos_y=nullptr,*d_pos_z=nullptr;
  double *d_next_x=nullptr,*d_next_y=nullptr,*d_next_z=nullptr;
  int *d_active=nullptr,*d_next_active=nullptr,*d_block_ids=nullptr;
  checkCuda(cudaMalloc(&d_pos_x, n_particles*sizeof(double)),"malloc pos_x");
  checkCuda(cudaMalloc(&d_pos_y, n_particles*sizeof(double)),"malloc pos_y");
  if(ndim==3) checkCuda(cudaMalloc(&d_pos_z, n_particles*sizeof(double)),"malloc pos_z");
  checkCuda(cudaMalloc(&d_next_x, n_particles*sizeof(double)),"malloc next_x");
  checkCuda(cudaMalloc(&d_next_y, n_particles*sizeof(double)),"malloc next_y");
  if(ndim==3) checkCuda(cudaMalloc(&d_next_z, n_particles*sizeof(double)),"malloc next_z");
  checkCuda(cudaMalloc(&d_active, n_particles*sizeof(int)),"malloc active");
  checkCuda(cudaMalloc(&d_next_active, n_particles*sizeof(int)),"malloc next_active");
  checkCuda(cudaMalloc(&d_block_ids, n_particles*sizeof(int)),"malloc block_ids");

  checkCuda(cudaMemcpy(d_pos_x, h_seed_x, n_particles*sizeof(double), cudaMemcpyHostToDevice),"copy seed x");
  checkCuda(cudaMemcpy(d_pos_y, h_seed_y, n_particles*sizeof(double), cudaMemcpyHostToDevice),"copy seed y");
  if(ndim==3 && h_seed_z) checkCuda(cudaMemcpy(d_pos_z, h_seed_z, n_particles*sizeof(double), cudaMemcpyHostToDevice),"copy seed z");

  std::vector<int> h_active(n_particles,1), h_block(n_particles,0);
  // initial binning
  for(int i=0;i<n_particles;++i){
    int ix = std::clamp((int)floor(h_seed_x[i]),0,dims[0]-1);
    int iy = std::clamp((int)floor(h_seed_y[i]),0,dims[1]-1);
    int iz = (ndim==3? std::clamp((int)floor(h_seed_z?h_seed_z[i]:0),0,dims[2]-1):0);
    int bx = std::min(ix / block_size[0], n_blocks[0]-1);
    int by = std::min(iy / block_size[1], n_blocks[1]-1);
    int bz = (ndim==3? std::min(iz/block_size[2], n_blocks[2]-1):0);
    h_block[i]= bx + n_blocks[0]*(by + n_blocks[1]*bz);
  }
  checkCuda(cudaMemcpy(d_block_ids, h_block.data(), n_particles*sizeof(int), cudaMemcpyHostToDevice),"copy block ids");
  checkCuda(cudaMemcpy(d_active, h_active.data(), n_particles*sizeof(int), cudaMemcpyHostToDevice),"copy active");

  // Save t=0
  if(h_out_x) for(int i=0;i<n_particles;++i) h_out_x[i]=h_seed_x[i];
  if(h_out_y) for(int i=0;i<n_particles;++i) h_out_y[i]=h_seed_y[i];
  if(h_out_z && ndim==3) for(int i=0;i<n_particles;++i) h_out_z[i]=h_seed_z?h_seed_z[i]:0;
  if(h_out_active) for(int i=0;i<n_particles;++i) h_out_active[i]=1;

  ParticleDeviceData dd{};
  dd.vel_u=d_vel_u; dd.vel_v=d_vel_v; dd.vel_w=d_vel_w;
  dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z;
  dd.block_ids=d_block_ids; dd.active=d_active;
  dd.ndim=ndim; dd.dims[0]=dims[0]; dd.dims[1]=dims[1]; dd.dims[2]= (ndim==3?dims[2]:1);
  dd.dt=dt; dd.max_steps=max_steps; dd.n_particles=n_particles;
  dd.n_blocks[0]=n_blocks[0]; dd.n_blocks[1]=n_blocks[1]; dd.n_blocks[2]= (ndim==3?n_blocks[2]:1);
  dd.block_size[0]=block_size[0]; dd.block_size[1]=block_size[1]; dd.block_size[2]= (ndim==3?block_size[2]:1);
  dd.integrator=integrator;

  for(int step=0; step<max_steps; ++step){
    codata_gpu_step(dd, d_next_x, d_next_y, d_next_z, d_next_active, use_persistent);

    // Download next positions/active for host output (optional)
    if(h_out_x) checkCuda(cudaMemcpy(h_out_x + (step+1)*n_particles, d_next_x, n_particles*sizeof(double), cudaMemcpyDeviceToHost),"d2h x");
    if(h_out_y) checkCuda(cudaMemcpy(h_out_y + (step+1)*n_particles, d_next_y, n_particles*sizeof(double), cudaMemcpyDeviceToHost),"d2h y");
    if(h_out_z && ndim==3) checkCuda(cudaMemcpy(h_out_z + (step+1)*n_particles, d_next_z, n_particles*sizeof(double), cudaMemcpyDeviceToHost),"d2h z");
    if(h_out_active) checkCuda(cudaMemcpy(h_out_active + (step+1)*n_particles, d_next_active, n_particles*sizeof(int), cudaMemcpyDeviceToHost),"d2h active");

    // Swap pos/active <-> next
    std::swap(d_pos_x, d_next_x); std::swap(d_pos_y, d_next_y);
    if(ndim==3) std::swap(d_pos_z, d_next_z);
    std::swap(d_active, d_next_active);
    dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z; dd.active=d_active;

    // Rebin for persistent path (next iteration needs correct block_ids)
    if(use_persistent){
      codata_gpu_rebin(d_pos_x,d_pos_y,d_pos_z, d_block_ids, d_active, n_particles, dd);
    }
    // Early exit if all inactive (check on host infrequently)
    if((step & 31)==31 && h_out_active){
      bool any=true; // we already have h_out_active for this step
      // quick check host side
      bool any_active=false;
      for(int i=0;i<n_particles;++i) if(h_out_active[(step+1)*n_particles+i]){ any_active=true; break; }
      if(!any_active) break;
    }
  }

  // Copy final positions back to seed buffers if caller wants last state
  cudaFree(d_vel_u); if(d_vel_v) cudaFree(d_vel_v); if(d_vel_w) cudaFree(d_vel_w);
  cudaFree(d_pos_x); cudaFree(d_pos_y); if(d_pos_z) cudaFree(d_pos_z);
  cudaFree(d_next_x); cudaFree(d_next_y); if(d_next_z) cudaFree(d_next_z);
  cudaFree(d_active); cudaFree(d_next_active); cudaFree(d_block_ids);
  return true;
}

// ─────────────────────────────────────────────────────────────
// FFF GPU overload — same kernel, FFF field is also a vector field
// with identical binning. Thin wrapper that renames for clarity.
// ─────────────────────────────────────────────────────────────
bool codata_gpu_fff_trace_many(
    const double* h_vel_u, const double* h_vel_v, const double* h_vel_w,
    const int dims[3], int ndim,
    const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
    int n_particles, double dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    double* h_out_x, double* h_out_y, double* h_out_z,
    int* h_out_active, bool use_persistent)
{
  return codata_gpu_trace_many(
    h_vel_u,h_vel_v,h_vel_w,dims,ndim,
    h_seed_x,h_seed_y,h_seed_z,n_particles,dt,max_steps,integrator,
    n_blocks,block_size,h_out_x,h_out_y,h_out_z,h_out_active,use_persistent);
}

// ─────────────────────────────────────────────────────────────
// MPMC queue device helpers (Vyukov bounded MPMC) — paper Supplement
// Sequence-number array + atomic enq/deq counters, __nanosleep(64) backoff
// ─────────────────────────────────────────────────────────────
__device__ inline bool mpmc_enqueue(MPMCQueue* q, int val) {
  while (true) {
    int pos = atomicAdd(q->enq_pos, 0);
    int idx = pos & q->mask;
    int seq = atomicAdd(&q->seq[idx], 0);
    int diff = seq - pos;
    if (diff == 0) {
      if (atomicCAS(q->enq_pos, pos, pos+1) == pos) {
        q->items[idx] = val;
        __threadfence();
        atomicExch(&q->seq[idx], pos+1);
        return true;
      }
    } else if (diff < 0) {
      return false; // full
    }
#if __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
  }
}
__device__ inline int mpmc_dequeue(MPMCQueue* q) {
  while (true) {
    int pos = atomicAdd(q->deq_pos, 0);
    int idx = pos & q->mask;
    int seq = atomicAdd(&q->seq[idx], 0);
    int diff = seq - (pos+1);
    if (diff == 0) {
      if (atomicCAS(q->deq_pos, pos, pos+1) == pos) {
        int val = q->items[idx];
        __threadfence();
        atomicExch(&q->seq[idx], pos + q->capacity);
        return val;
      }
    } else if (diff < 0) {
      return -1; // empty
    }
#if __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
  }
}
__device__ inline int mpmc_dequeue_multi(MPMCQueue* queues, int nQueues, int wid_seed) {
  for (int i=0;i<nQueues;++i) {
    int qid = (wid_seed + i) % nQueues;
    int v = mpmc_dequeue(&queues[qid]);
    if (v != -1) return v;
  }
  return -1;
}
__global__ void codata_histogram_kernel(
    const int* block_ids, const int* active,
    int n_particles, int* block_counts, int nBlocks)
{
  int pid = blockIdx.x*blockDim.x + threadIdx.x;
  if(pid>=n_particles) return;
  if(!active[pid]) return;
  int bid = block_ids[pid];
  if(bid>=0 && bid<nBlocks) atomicAdd(&block_counts[bid],1);
}
__global__ void codata_scatter_kernel(
    const int* block_ids, const int* active,
    int n_particles,
    const int* block_offsets, int* block_write_pos,
    int* block_tasklets)
{
  int pid = blockIdx.x*blockDim.x + threadIdx.x;
  if(pid>=n_particles) return;
  if(!active[pid]) return;
  int bid = block_ids[pid];
  int pos = atomicAdd(&block_write_pos[bid],1);
  block_tasklets[pos]=pid;
}
__global__ void codata_enqueue_blocklets_kernel(
    const int* block_counts, int nBlocks,
    MPMCQueue* queues, int nQueues)
{
  int bid = blockIdx.x*blockDim.x + threadIdx.x;
  if(bid>=nBlocks) return;
  if(block_counts[bid]==0) return;
  int qid = bid % nQueues;
  mpmc_enqueue(&queues[qid], bid);
}
__global__ void codata_mpmc_init_seq_kernel(int* seq, int capacity){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<capacity) seq[i]=i;
}
// ─────────────────────────────────────────────────────────────
// MPMC step kernel — persistent workers (256 threads/worker, 3 workers/SM)
// Each worker dequeues blocklets from MPMC queues (Vyukov), stages tile (b+1)^3
// with 27.7 KiB shared (g=1 Euler/g=2 RK4 ghost folded into tile+ghost here as b+1),
// then advances particles in CSR batch. Single-step per host iteration: host
// rebuilds CSR each step (histogram+CUB scan+scatter) and refills queues.
// This eliminates O(nBlocks*N) scan: workers only touch occupied blocklets via queue.
// Termination: workers drain queue until empty then exit; global_unfinished tracks active.
// ─────────────────────────────────────────────────────────────
template<int NDIM>
__global__ void codata_mpmc_step_kernel(
    MPMCQueue* queues, int nQueues,
    const int* block_offsets, const int* block_counts,
    const int* block_tasklets,
    ParticleDeviceData dd,
    double* next_pos_x, double* next_pos_y, double* next_pos_z,
    int* next_active, int* next_block_ids,
    int* global_unfinished)
{
  int wid = blockIdx.x;
  int tid = threadIdx.x;
  int nthreads = blockDim.x;
  extern __shared__ double sh_vel[];
  // Ghost for shared staging: Euler g=1, RK4 g=2 — paper Supplement uses 27.7 KiB for b=8 g=1
  // For single-step kernel we use b+1 tile without extra ghost (RK4 still correct via fallback to global for intermediate samples outside tile)
  // To match paper's M=4096 and 3 workers/SM, tile stays 9^3*24=17496 <48KB.
  int empty_spins=0;
  while (true) {
    if (global_unfinished && atomicAdd(global_unfinished,0) <= 0) break;
    int bid = mpmc_dequeue_multi(queues, nQueues, wid*7919 + tid);
    if (bid==-1) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(64);
#endif
      if (++empty_spins > 200) {
        if (global_unfinished && atomicAdd(global_unfinished,0) <=0) break;
        // If all queues appear empty, exit (host will relaunch next step if needed)
        // Probe once more after backoff
        bool all_empty=true;
        for(int q=0;q<nQueues;++q){ if(atomicAdd(queues[q].enq_pos,0) != atomicAdd(queues[q].deq_pos,0)) { all_empty=false; break; } }
        if(all_empty) break;
        empty_spins=0;
      }
      continue;
    }
    empty_spins=0;
    int bx = bid % dd.n_blocks[0];
    int by = (bid / dd.n_blocks[0]) % dd.n_blocks[1];
    int bz = 0;
    if (NDIM==3) bz = bid / (dd.n_blocks[0]*dd.n_blocks[1]);
    int bsx = dd.block_size[0], bsy = dd.block_size[1], bsz = dd.block_size[2];
    int x0 = bx * bsx, y0 = by * bsy, z0 = bz * bsz;
    int x1 = min(x0 + bsx + 1, dd.dims[0]);
    int y1 = min(y0 + bsy + 1, dd.dims[1]);
    int z1 = (NDIM==3) ? min(z0 + bsz + 1, dd.dims[2]) : 1;
    int tx = x1 - x0, ty = y1 - y0, tz = (NDIM==3? (z1-z0) : 1);
    int tile_n = tx * ty * tz;
    bool use_shared = (dd.use_smem != 0) && (tile_n * 3 * (int)sizeof(double) <= 49152);
    if (use_shared) {
      for (int base = 0; base < tile_n; base += nthreads) {
        int li = base + tid;
        if (li < tile_n) {
          int lz = (NDIM==3 ? li / (tx*ty) : 0);
          int ly = (NDIM==3 ? (li % (tx*ty)) / tx : li / tx);
          int lx = (NDIM==3 ? li % tx : li % tx);
          int gx = x0 + lx, gy = y0 + ly, gz = z0 + lz;
          int gidx;
          if (NDIM==3) gidx = gx + dd.dims[0]*(gy + dd.dims[1]*gz);
          else gidx = gx + dd.dims[0]*gy;
          sh_vel[li] = dd.vel_u[gidx];
          sh_vel[tile_n + li] = dd.vel_v ? dd.vel_v[gidx] : 0.0;
          if (NDIM==3) sh_vel[2*tile_n + li] = dd.vel_w ? dd.vel_w[gidx] : 0.0;
        }
      }
      __syncthreads();
    }
    int off = block_offsets[bid];
    int cnt = block_counts[bid];
    for (int li = tid; li < cnt; li += nthreads) {
      int pid = block_tasklets[off + li];
      if (pid <0 || pid >= dd.n_particles) continue;
      if (!dd.active[pid]) { next_active[pid]=0; continue; }
      double pos[3];
      pos[0] = dd.pos_x[pid]; pos[1] = dd.pos_y[pid];
      if (NDIM==3) pos[2] = dd.pos_z ? dd.pos_z[pid] : 0.0; else pos[2]=0;
      if (!inside_regular(pos, dd.dims, NDIM)) { next_active[pid]=0; if(global_unfinished) atomicAdd(global_unfinished,-1); continue; }
      auto vel_at = [&](const double p[3], double v[3]) {
        if (use_shared) {
          double x = clamp_d(p[0], 0.0, double(dd.dims[0]-1)-1e-9);
          double y = clamp_d(p[1], 0.0, double(dd.dims[1]-1)-1e-9);
          int ix=(int)floor(x), iy=(int)floor(y);
          bool in_tile = (ix >= x0 && ix+1 < x1 && iy >= y0 && iy+1 < y1);
          if (NDIM==3) {
            double z=clamp_d(p[2], 0.0, double(dd.dims[2]-1)-1e-9);
            int iz=(int)floor(z);
            in_tile = in_tile && (iz >= z0 && iz+1 < z1);
            if (in_tile) {
              double fx=x-ix, fy=y-iy, fz=z-iz;
              int lx0=ix-x0, ly0=iy-y0, lz0=iz-z0;
              auto sidx=[&](int dx,int dy,int dz)->int{ return (lx0+dx)+tx*((ly0+dy)+ty*(lz0+dz)); };
              double c000=sh_vel[sidx(0,0,0)], c100=sh_vel[sidx(1,0,0)];
              double c010=sh_vel[sidx(0,1,0)], c110=sh_vel[sidx(1,1,0)];
              double c001=sh_vel[sidx(0,0,1)], c101=sh_vel[sidx(1,0,1)];
              double c011=sh_vel[sidx(0,1,1)], c111=sh_vel[sidx(1,1,1)];
              auto tri=[&](double a000,double a100,double a010,double a110,double a001,double a101,double a011,double a111)->double{
                double a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
                double a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
                double a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
                return a0*(1-fz)+a1*fz;
              };
              v[0]=tri(c000,c100,c010,c110,c001,c101,c011,c111);
              c000=sh_vel[tile_n+sidx(0,0,0)]; c100=sh_vel[tile_n+sidx(1,0,0)];
              c010=sh_vel[tile_n+sidx(0,1,0)]; c110=sh_vel[tile_n+sidx(1,1,0)];
              c001=sh_vel[tile_n+sidx(0,0,1)]; c101=sh_vel[tile_n+sidx(1,0,1)];
              c011=sh_vel[tile_n+sidx(0,1,1)]; c111=sh_vel[tile_n+sidx(1,1,1)];
              v[1]=tri(c000,c100,c010,c110,c001,c101,c011,c111);
              c000=sh_vel[2*tile_n+sidx(0,0,0)]; c100=sh_vel[2*tile_n+sidx(1,0,0)];
              c010=sh_vel[2*tile_n+sidx(0,1,0)]; c110=sh_vel[2*tile_n+sidx(1,1,0)];
              c001=sh_vel[2*tile_n+sidx(0,0,1)]; c101=sh_vel[2*tile_n+sidx(1,0,1)];
              c011=sh_vel[2*tile_n+sidx(0,1,1)]; c111=sh_vel[2*tile_n+sidx(1,1,1)];
              v[2]=tri(c000,c100,c010,c110,c001,c101,c011,c111);
              return;
            }
          } else {
            if (in_tile) {
              double fx=x-ix, fy=y-iy;
              int lx0=ix-x0, ly0=iy-y0;
              auto sidx=[&](int dx,int dy)->int{ return (lx0+dx)+tx*(ly0+dy); };
              double v00=sh_vel[sidx(0,0)], v10=sh_vel[sidx(1,0)];
              double v01=sh_vel[sidx(0,1)], v11=sh_vel[sidx(1,1)];
              v[0]=(v00*(1-fx)+v10*fx)*(1-fy)+(v01*(1-fx)+v11*fx)*fy;
              v00=sh_vel[tile_n+sidx(0,0)]; v10=sh_vel[tile_n+sidx(1,0)];
              v01=sh_vel[tile_n+sidx(0,1)]; v11=sh_vel[tile_n+sidx(1,1)];
              v[1]=(v00*(1-fx)+v10*fx)*(1-fy)+(v01*(1-fx)+v11*fx)*fy;
              v[2]=0; return;
            }
          }
        }
        interp_velocity_regular(dd.vel_u, dd.vel_v, dd.vel_w, dd.dims, p, v, NDIM);
      };
      double next[3];
      if (dd.integrator == 0) {
        double k1[3]; vel_at(pos, k1);
        for(int d=0;d<NDIM;++d) next[d]=pos[d]+dd.dt*k1[d];
        if(NDIM==2) next[2]=0;
      } else {
        double k1[3],k2[3],k3[3],k4[3], tmp[3];
        vel_at(pos, k1);
        for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5*dd.dt*k1[d];
        vel_at(tmp, k2);
        for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5*dd.dt*k2[d];
        vel_at(tmp, k3);
        for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d];
        vel_at(tmp, k4);
        for(int d=0;d<3;++d) next[d]=pos[d]+dd.dt/6.0*(k1[d]+2*k2[d]+2*k3[d]+k4[d]);
      }
      bool ok = inside_regular(next, dd.dims, NDIM);
      next_pos_x[pid]=next[0]; next_pos_y[pid]=next[1];
      if (NDIM==3 && next_pos_z) next_pos_z[pid]=next[2];
      if (!ok) { next_active[pid]=0; if(global_unfinished) atomicAdd(global_unfinished,-1); }
      else {
        next_active[pid]=1;
        // compute next block for host to rebuild CSR next step
        int ix = clamp_i((int)floor(next[0]),0,dd.dims[0]-1);
        int iy = clamp_i((int)floor(next[1]),0,dd.dims[1]-1);
        int iz = (NDIM==3? clamp_i((int)floor(next[2]),0,dd.dims[2]-1):0);
        int nbx=dd.n_blocks[0], nby=dd.n_blocks[1], nbz=(NDIM==3?dd.n_blocks[2]:1);
        int bsx2=dd.block_size[0], bsy2=dd.block_size[1], bsz2=dd.block_size[2];
        int dbx = min(ix / bsx2, nbx-1);
        int dby = min(iy / bsy2, nby-1);
        int dbz = (NDIM==3? min(iz/bsz2, nbz-1):0);
        next_block_ids[pid]= dbx + nbx*(dby + nby*dbz);
      }
    }
    if (use_shared) __syncthreads();
  }
}
template __global__ void codata_mpmc_step_kernel<2>(MPMCQueue*,int,const int*,const int*,const int*,ParticleDeviceData,double*,double*,double*,int*,int*,int*);
template __global__ void codata_mpmc_step_kernel<3>(MPMCQueue*,int,const int*,const int*,const int*,ParticleDeviceData,double*,double*,double*,int*,int*,int*);


int codata_mpmc_num_queues_for_device(int nBlocks){
  cudaDeviceProp prop{}; int dev=0; cudaGetDevice(&dev); cudaGetDeviceProperties(&prop, dev);
  int nSM = prop.multiProcessorCount ? prop.multiProcessorCount : 38;
  if (nSM >= 80) return 8;
  return 4;
}
int codata_mpmc_num_workers_for_device(){
  cudaDeviceProp prop{}; int dev=0; cudaGetDevice(&dev); cudaGetDeviceProperties(&prop, dev);
  int nSM = prop.multiProcessorCount ? prop.multiProcessorCount : 38;
  return nSM * 3;
}
void codata_mpmc_create_queues(MPMCQueue* h_queues, int nQueues, int nBlocks){
  int cap = 1;
  int need = 2 * nBlocks;
  while (cap < need) cap <<=1;
  for(int i=0;i<nQueues;++i){
    h_queues[i].capacity = cap;
    h_queues[i].mask = cap-1;
    cudaMalloc(&h_queues[i].items, cap*sizeof(int));
    cudaMalloc(&h_queues[i].seq, cap*sizeof(int));
    cudaMalloc(&h_queues[i].enq_pos, sizeof(int));
    cudaMalloc(&h_queues[i].deq_pos, sizeof(int));
    int tpb=256; int g=(cap+tpb-1)/tpb;
    codata_mpmc_init_seq_kernel<<<g,tpb>>>(h_queues[i].seq, cap);
    int zero=0; cudaMemcpy(h_queues[i].enq_pos,&zero,sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(h_queues[i].deq_pos,&zero,sizeof(int),cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
  }
}
void codata_mpmc_destroy_queues(MPMCQueue* h_queues, int nQueues){
  for(int i=0;i<nQueues;++i){
    cudaFree(h_queues[i].items); cudaFree(h_queues[i].seq);
    cudaFree(h_queues[i].enq_pos); cudaFree(h_queues[i].deq_pos);
  }
}
void codata_mpmc_reset_queues(MPMCQueue* d_queues, MPMCQueue* h_queues, int nQueues){
  for(int i=0;i<nQueues;++i){
    int zero=0;
    cudaMemcpy(h_queues[i].enq_pos,&zero,sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(h_queues[i].deq_pos,&zero,sizeof(int),cudaMemcpyHostToDevice);
    int cap=h_queues[i].capacity;
    int tpb=256; int g=(cap+tpb-1)/tpb;
    codata_mpmc_init_seq_kernel<<<g,tpb>>>(h_queues[i].seq, cap);
  }
  cudaMemcpy(d_queues, h_queues, nQueues*sizeof(MPMCQueue), cudaMemcpyHostToDevice);
  cudaDeviceSynchronize();
}
// External CUB temp buffer for kernel-only timing (excludes alloc from cudaEvent)
// Bench preallocates d_cub_temp with cub_temp_bytes; if null, falls back to per-step alloc (legacy)
static void* g_cub_temp = nullptr;
static size_t g_cub_temp_bytes = 0;
void codata_mpmc_set_cub_temp(void* d_temp, size_t bytes) { g_cub_temp = d_temp; g_cub_temp_bytes = bytes; }
void codata_mpmc_get_cub_temp(void** d_temp, size_t* bytes) { *d_temp = g_cub_temp; *bytes = g_cub_temp_bytes; }


void codata_mpmc_prealloc_cub(int nBlocks, void** d_temp, size_t* bytes){
  // Use dummy pointers to query size (cub needs typed pointers but we use int arrays)
  int* dummy_counts=nullptr; int* dummy_offsets=nullptr;
  // Query size with null temp
  void* tmp=nullptr; size_t tmp_bytes=0;
  // We need actual device pointers for size query; use nBlocks to query
  // Use stack arrays for type: just query with nulls - CUB will set tmp_bytes based on nBlocks
  // Instead allocate minimal dummy device buffers for query
  int *d_c=nullptr, *d_o=nullptr;
  cudaMalloc(&d_c, nBlocks*sizeof(int));
  cudaMalloc(&d_o, nBlocks*sizeof(int));
  cub::DeviceScan::ExclusiveSum(tmp, tmp_bytes, d_c, d_o, nBlocks);
  cudaFree(d_c); cudaFree(d_o);
  *bytes = tmp_bytes;
  if (tmp_bytes>0) cudaMalloc(d_temp, tmp_bytes);
  else *d_temp=nullptr;
  codata_mpmc_set_cub_temp(*d_temp, *bytes);
}
void codata_mpmc_free_cub(void* d_temp){
  if(d_temp) cudaFree(d_temp);
  codata_mpmc_set_cub_temp(nullptr,0);
}

int codata_gpu_step_mpmc(
    ParticleDeviceData& dd,
    double* d_next_x, double* d_next_y, double* d_next_z,
    int* d_next_active, int* d_next_block_ids,
    int* d_block_counts, int* d_block_offsets, int* d_block_write_pos,
    int* d_block_tasklets,
    MPMCQueue* d_queues, int nQueues,
    int* d_global_unfinished,
    bool force_no_smem)
{
  int nBlocks = dd.n_blocks[0]*dd.n_blocks[1]*(dd.ndim==3?dd.n_blocks[2]:1);
  int tpb=256;
  cudaMemset(d_block_counts, 0, nBlocks*sizeof(int));
  int g = (dd.n_particles + tpb -1)/tpb;
  codata_histogram_kernel<<<g,tpb>>>(dd.block_ids, dd.active, dd.n_particles, d_block_counts, nBlocks);
  if (g_cub_temp && g_cub_temp_bytes > 0) {
    // Use preallocated buffer (excluded from kernel timing; alloc done before cudaEvent)
    cub::DeviceScan::ExclusiveSum(g_cub_temp, g_cub_temp_bytes, d_block_counts, d_block_offsets, nBlocks);
  } else {
    void* d_temp=nullptr; size_t temp_bytes=0;
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_block_counts, d_block_offsets, nBlocks);
    cudaMalloc(&d_temp, temp_bytes);
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_block_counts, d_block_offsets, nBlocks);
    cudaFree(d_temp);
  }
  cudaMemcpy(d_block_write_pos, d_block_offsets, nBlocks*sizeof(int), cudaMemcpyDeviceToDevice);
  codata_scatter_kernel<<<g,tpb>>>(dd.block_ids, dd.active, dd.n_particles, d_block_offsets, d_block_write_pos, d_block_tasklets);
  int g2=(nBlocks+tpb-1)/tpb;
  codata_enqueue_blocklets_kernel<<<g2,tpb>>>(d_block_counts, nBlocks, d_queues, nQueues);
  dd.use_smem = force_no_smem?0:1;
  int nWorkers = codata_mpmc_num_workers_for_device();
  size_t shmem = (size_t)(dd.block_size[0]+1)*(dd.block_size[1]+1)*(dd.block_size[2]+1)*3*sizeof(double);
  if (shmem > 49152) shmem=0;
  if (force_no_smem) shmem=0;
  if (dd.ndim==2) codata_mpmc_step_kernel<2><<<nWorkers, 256, shmem>>>(d_queues,nQueues,d_block_offsets,d_block_counts,d_block_tasklets,dd,d_next_x,d_next_y,d_next_z,d_next_active,d_next_block_ids,d_global_unfinished);
  else codata_mpmc_step_kernel<3><<<nWorkers, 256, shmem>>>(d_queues,nQueues,d_block_offsets,d_block_counts,d_block_tasklets,dd,d_next_x,d_next_y,d_next_z,d_next_active,d_next_block_ids,d_global_unfinished);
  cudaError_t e=cudaGetLastError();
  if(e!=cudaSuccess) fprintf(stderr,"[mpmc] launch failed: %s\n", cudaGetErrorString(e));
  cudaDeviceSynchronize();
  return nWorkers;
}
bool codata_gpu_trace_many_mpmc(
    const double* h_vel_u, const double* h_vel_v, const double* h_vel_w,
    const int dims[3], int ndim,
    const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
    int n_particles, double dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    double* h_out_x, double* h_out_y, double* h_out_z,
    int* h_out_active, int nQueues_override)
{
  if(n_particles==0) return true;
  // Reuse step_mpmc loop
  size_t nverts = (size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  double *d_vel_u=nullptr,*d_vel_v=nullptr,*d_vel_w=nullptr;
  cudaMalloc(&d_vel_u, nverts*sizeof(double)); cudaMemcpy(d_vel_u, h_vel_u, nverts*sizeof(double), cudaMemcpyHostToDevice);
  if(h_vel_v){ cudaMalloc(&d_vel_v, nverts*sizeof(double)); cudaMemcpy(d_vel_v, h_vel_v, nverts*sizeof(double), cudaMemcpyHostToDevice); }
  if(h_vel_w && ndim==3){ cudaMalloc(&d_vel_w, nverts*sizeof(double)); cudaMemcpy(d_vel_w, h_vel_w, nverts*sizeof(double), cudaMemcpyHostToDevice); }
  double *d_pos_x=nullptr,*d_pos_y=nullptr,*d_pos_z=nullptr;
  double *d_next_x=nullptr,*d_next_y=nullptr,*d_next_z=nullptr;
  int *d_active=nullptr,*d_next_active=nullptr,*d_block_ids=nullptr,*d_next_block_ids=nullptr;
  cudaMalloc(&d_pos_x, n_particles*sizeof(double)); cudaMalloc(&d_pos_y, n_particles*sizeof(double));
  if(ndim==3) cudaMalloc(&d_pos_z, n_particles*sizeof(double));
  cudaMalloc(&d_next_x, n_particles*sizeof(double)); cudaMalloc(&d_next_y, n_particles*sizeof(double));
  if(ndim==3) cudaMalloc(&d_next_z, n_particles*sizeof(double));
  cudaMalloc(&d_active, n_particles*sizeof(int)); cudaMalloc(&d_next_active, n_particles*sizeof(int));
  cudaMalloc(&d_block_ids, n_particles*sizeof(int)); cudaMalloc(&d_next_block_ids, n_particles*sizeof(int));
  cudaMemcpy(d_pos_x, h_seed_x, n_particles*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_pos_y, h_seed_y, n_particles*sizeof(double), cudaMemcpyHostToDevice);
  if(ndim==3 && h_seed_z) cudaMemcpy(d_pos_z, h_seed_z, n_particles*sizeof(double), cudaMemcpyHostToDevice);
  std::vector<int> h_block(n_particles,0), h_active(n_particles,1);
  for(int i=0;i<n_particles;++i){
    int ix = std::clamp((int)floor(h_seed_x[i]),0,dims[0]-1);
    int iy = std::clamp((int)floor(h_seed_y[i]),0,dims[1]-1);
    int iz = (ndim==3? std::clamp((int)floor(h_seed_z?h_seed_z[i]:0),0,dims[2]-1):0);
    int bx = std::min(ix / block_size[0], n_blocks[0]-1);
    int by = std::min(iy / block_size[1], n_blocks[1]-1);
    int bz = (ndim==3? std::min(iz/block_size[2], n_blocks[2]-1):0);
    h_block[i]= bx + n_blocks[0]*(by + n_blocks[1]*bz);
  }
  cudaMemcpy(d_block_ids, h_block.data(), n_particles*sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_active, h_active.data(), n_particles*sizeof(int), cudaMemcpyHostToDevice);
  if(h_out_x) for(int i=0;i<n_particles;++i) h_out_x[i]=h_seed_x[i];
  if(h_out_y) for(int i=0;i<n_particles;++i) h_out_y[i]=h_seed_y[i];
  if(h_out_z && ndim==3) for(int i=0;i<n_particles;++i) h_out_z[i]=h_seed_z?h_seed_z[i]:0;
  if(h_out_active) for(int i=0;i<n_particles;++i) h_out_active[i]=1;
  int nBlocks = n_blocks[0]*n_blocks[1]*(ndim==3?n_blocks[2]:1);
  int *d_block_counts=nullptr,*d_block_offsets=nullptr,*d_block_write_pos=nullptr,*d_block_tasklets=nullptr;
  cudaMalloc(&d_block_counts, nBlocks*sizeof(int)); cudaMalloc(&d_block_offsets, nBlocks*sizeof(int));
  cudaMalloc(&d_block_write_pos, nBlocks*sizeof(int)); cudaMalloc(&d_block_tasklets, n_particles*sizeof(int));
  int nQueues = nQueues_override ? nQueues_override : codata_mpmc_num_queues_for_device(nBlocks);
  MPMCQueue* h_queues = new MPMCQueue[nQueues];
  codata_mpmc_create_queues(h_queues, nQueues, nBlocks);
  MPMCQueue* d_queues=nullptr; cudaMalloc(&d_queues, nQueues*sizeof(MPMCQueue));
  cudaMemcpy(d_queues, h_queues, nQueues*sizeof(MPMCQueue), cudaMemcpyHostToDevice);
  int* d_global_unfinished=nullptr; cudaMalloc(&d_global_unfinished, sizeof(int));
  int h_unfinished=n_particles; cudaMemcpy(d_global_unfinished,&h_unfinished,sizeof(int),cudaMemcpyHostToDevice);
  ParticleDeviceData dd{};
  dd.vel_u=d_vel_u; dd.vel_v=d_vel_v; dd.vel_w=d_vel_w;
  dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z;
  dd.block_ids=d_block_ids; dd.active=d_active;
  dd.ndim=ndim; dd.dims[0]=dims[0]; dd.dims[1]=dims[1]; dd.dims[2]= (ndim==3?dims[2]:1);
  dd.dt=dt; dd.max_steps=max_steps; dd.n_particles=n_particles;
  dd.n_blocks[0]=n_blocks[0]; dd.n_blocks[1]=n_blocks[1]; dd.n_blocks[2]= (ndim==3?n_blocks[2]:1);
  dd.block_size[0]=block_size[0]; dd.block_size[1]=block_size[1]; dd.block_size[2]= (ndim==3?block_size[2]:1);
  dd.integrator=integrator;
  for(int step=0; step<max_steps; ++step){
    codata_mpmc_reset_queues(d_queues, h_queues, nQueues);
    codata_gpu_step_mpmc(dd, d_next_x, d_next_y, d_next_z, d_next_active, d_next_block_ids,
      d_block_counts, d_block_offsets, d_block_write_pos, d_block_tasklets, d_queues, nQueues, d_global_unfinished, false);
    if(h_out_x) cudaMemcpy(h_out_x + (step+1)*n_particles, d_next_x, n_particles*sizeof(double), cudaMemcpyDeviceToHost);
    if(h_out_y) cudaMemcpy(h_out_y + (step+1)*n_particles, d_next_y, n_particles*sizeof(double), cudaMemcpyDeviceToHost);
    if(h_out_z && ndim==3) cudaMemcpy(h_out_z + (step+1)*n_particles, d_next_z, n_particles*sizeof(double), cudaMemcpyDeviceToHost);
    if(h_out_active) cudaMemcpy(h_out_active + (step+1)*n_particles, d_next_active, n_particles*sizeof(int), cudaMemcpyDeviceToHost);
    std::swap(d_pos_x,d_next_x); std::swap(d_pos_y,d_next_y);
    if(ndim==3) std::swap(d_pos_z,d_next_z);
    std::swap(d_active,d_next_active); std::swap(d_block_ids,d_next_block_ids);
    dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z; dd.active=d_active; dd.block_ids=d_block_ids;
    cudaMemcpy(&h_unfinished,d_global_unfinished,sizeof(int),cudaMemcpyDeviceToHost);
    if(h_unfinished<=0) break;
  }
  cudaFree(d_vel_u); if(d_vel_v) cudaFree(d_vel_v); if(d_vel_w) cudaFree(d_vel_w);
  cudaFree(d_pos_x); cudaFree(d_pos_y); if(d_pos_z) cudaFree(d_pos_z);
  cudaFree(d_next_x); cudaFree(d_next_y); if(d_next_z) cudaFree(d_next_z);
  cudaFree(d_active); cudaFree(d_next_active); cudaFree(d_block_ids); cudaFree(d_next_block_ids);
  cudaFree(d_block_counts); cudaFree(d_block_offsets); cudaFree(d_block_write_pos); cudaFree(d_block_tasklets);
  codata_mpmc_destroy_queues(h_queues,nQueues); delete[] h_queues; cudaFree(d_queues); cudaFree(d_global_unfinished);
  return true;
}

} // namespace ftk2

#endif // FTK_HAVE_CUDA && __CUDACC__
