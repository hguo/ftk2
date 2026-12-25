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

__device__ inline float clamp_f(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

#ifdef CODATA_USE_SOA
// ─────────────────────────────────────────────────────────────
// SoA path (fallback for comparison): 3× separate arrays, uncoalesced
// Each RK4 step does 4×3×8=96B fetches (float) /192B (double) in 24 transactions
// Kept via -DCODATA_USE_SOA for DRAM traffic comparison (nsys) / proxy BW
// ─────────────────────────────────────────────────────────────

// Trilinear interpolation of one velocity component on regular grid (SoA).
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

__device__ inline void interp_velocity_regular(
    const double* vel_u, const double* vel_v, const double* vel_w,
    const int dims[3], const double pos[3], double vout[3], int ndim)
{
  vout[0] = trilinear_interp(vel_u, dims, pos, ndim);
  vout[1] = trilinear_interp(vel_v, dims, pos, ndim);
  if (ndim == 3 && vel_w) vout[2] = trilinear_interp(vel_w, dims, pos, ndim);
  else vout[2] = 0.0;
}

#else
// ─────────────────────────────────────────────────────────────
// AoS coalesced path (default): single float4* vel_uvw, 16B per vertex
// One coalesced 16B transaction per corner via __ldg(&vel[idx]) vs 3×4B/8B scattered
// 8 corners =128B in 8 transactions vs SoA 96B/192B in 24 transactions (float/double)
// Shared staging: float4 tile_n =16KB for b=8 (9^3) vs SoA 12KB/17.5KB, one load loop vs 3
// Paper Sec 4: single-precision field+positions (Plume 97MB float32 vs 194MB double =2× BW)
// Provide both float (default) and templated double stride-3 paths
// ─────────────────────────────────────────────────────────────

// Trilinear interpolation of 3-component velocity via AoS float4 (coalesced)
// vel: flat array of float4 indexed as x + nx*(y+ny*(z+nz*t)), .x=u/.y=v/.z=w/.w=0
// dims: {nx, ny, nz}, pos in grid index space [0, dims[d]-1], vout[3] double output
__device__ inline void trilinear_interp_uvw(
    const float4* vel, const int dims[3], const double pos[3], double vout[3], int ndim)
{
  if (ndim == 2) {
    int nx = dims[0], ny = dims[1];
    double x = clamp_d(pos[0], 0.0, double(nx - 1) - 1e-9);
    double y = clamp_d(pos[1], 0.0, double(ny - 1) - 1e-9);
    int ix = (int)floor(x), iy = (int)floor(y);
    ix = clamp_i(ix, 0, nx - 2); iy = clamp_i(iy, 0, ny - 2);
    double fx = x - ix, fy = y - iy;
    auto idx = [&](int dx, int dy) -> int { return (ix+dx) + nx*(iy+dy); };
    // One coalesced 16B fetch per corner (float4 via __ldg), extract .x/.y/.z
    float4 f00 = __ldg(&vel[idx(0,0)]), f10 = __ldg(&vel[idx(1,0)]);
    float4 f01 = __ldg(&vel[idx(0,1)]), f11 = __ldg(&vel[idx(1,1)]);
    // U component
    double v00 = f00.x, v10 = f10.x, v01 = f01.x, v11 = f11.x;
    double v0 = v00*(1-fx) + v10*fx, v1 = v01*(1-fx) + v11*fx;
    vout[0] = v0*(1-fy) + v1*fy;
    // V component
    v00 = f00.y; v10 = f10.y; v01 = f01.y; v11 = f11.y;
    v0 = v00*(1-fx) + v10*fx; v1 = v01*(1-fx) + v11*fx;
    vout[1] = v0*(1-fy) + v1*fy;
    vout[2] = 0.0;
  } else {
    int nx = dims[0], ny = dims[1], nz = dims[2];
    double x = clamp_d(pos[0], 0.0, double(nx - 1) - 1e-9);
    double y = clamp_d(pos[1], 0.0, double(ny - 1) - 1e-9);
    double z = clamp_d(pos[2], 0.0, double(nz - 1) - 1e-9);
    int ix = (int)floor(x), iy = (int)floor(y), iz = (int)floor(z);
    ix = clamp_i(ix, 0, nx - 2); iy = clamp_i(iy, 0, ny - 2); iz = clamp_i(iz, 0, nz - 2);
    double fx = x - ix, fy = y - iy, fz = z - iz;
    auto idx = [&](int dx,int dy,int dz)->int { return (ix+dx)+nx*((iy+dy)+ny*(iz+dz)); };
    // 8 corners as float4 coalesced (8×16B=128B, 8 tx) vs SoA 24 tx
    float4 c000 = __ldg(&vel[idx(0,0,0)]), c100 = __ldg(&vel[idx(1,0,0)]);
    float4 c010 = __ldg(&vel[idx(0,1,0)]), c110 = __ldg(&vel[idx(1,1,0)]);
    float4 c001 = __ldg(&vel[idx(0,0,1)]), c101 = __ldg(&vel[idx(1,0,1)]);
    float4 c011 = __ldg(&vel[idx(0,1,1)]), c111 = __ldg(&vel[idx(1,1,1)]);
    // U
    {
      double a000=c000.x, a100=c100.x, a010=c010.x, a110=c110.x;
      double a001=c001.x, a101=c101.x, a011=c011.x, a111=c111.x;
      double a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
      double a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
      double a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
      vout[0]=a0*(1-fz)+a1*fz;
    }
    // V
    {
      double a000=c000.y, a100=c100.y, a010=c010.y, a110=c110.y;
      double a001=c001.y, a101=c101.y, a011=c011.y, a111=c111.y;
      double a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
      double a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
      double a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
      vout[1]=a0*(1-fz)+a1*fz;
    }
    // W
    {
      double a000=c000.z, a100=c100.z, a010=c010.z, a110=c110.z;
      double a001=c001.z, a101=c101.z, a011=c011.z, a111=c111.z;
      double a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
      double a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
      double a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
      vout[2]=a0*(1-fz)+a1*fz;
    }
  }
}

// Double AoS variant: double* stride-3 (24B/vert) — 1-2 tx per corner vs 3×8B
__device__ inline void trilinear_interp_uvw_double(
    const double* vel, const int dims[3], const double pos[3], double vout[3], int ndim)
{
  if (ndim == 2) {
    int nx = dims[0], ny = dims[1];
    double x = clamp_d(pos[0], 0.0, double(nx - 1) - 1e-9);
    double y = clamp_d(pos[1], 0.0, double(ny - 1) - 1e-9);
    int ix = (int)floor(x), iy = (int)floor(y);
    ix = clamp_i(ix, 0, nx - 2); iy = clamp_i(iy, 0, ny - 2);
    double fx = x - ix, fy = y - iy;
    auto idx = [&](int dx,int dy)->int { return ((ix+dx)+nx*(iy+dy))*3; };
    int i00=idx(0,0), i10=idx(1,0), i01=idx(0,1), i11=idx(1,1);
    double v00=__ldg(&vel[i00]), v10=__ldg(&vel[i10]);
    double v01=__ldg(&vel[i01]), v11=__ldg(&vel[i11]);
    double v0=v00*(1-fx)+v10*fx, v1=v01*(1-fx)+v11*fx;
    vout[0]=v0*(1-fy)+v1*fy;
    v00=__ldg(&vel[i00+1]); v10=__ldg(&vel[i10+1]); v01=__ldg(&vel[i01+1]); v11=__ldg(&vel[i11+1]);
    v0=v00*(1-fx)+v10*fx; v1=v01*(1-fx)+v11*fx;
    vout[1]=v0*(1-fy)+v1*fy;
    vout[2]=0;
  } else {
    int nx=dims[0], ny=dims[1], nz=dims[2];
    double x=clamp_d(pos[0],0,double(nx-1)-1e-9), y=clamp_d(pos[1],0,double(ny-1)-1e-9), z=clamp_d(pos[2],0,double(nz-1)-1e-9);
    int ix=(int)floor(x), iy=(int)floor(y), iz=(int)floor(z);
    ix=clamp_i(ix,0,nx-2); iy=clamp_i(iy,0,ny-2); iz=clamp_i(iz,0,nz-2);
    double fx=x-ix, fy=y-iy, fz=z-iz;
    auto idx=[&](int dx,int dy,int dz)->int{ return ((ix+dx)+nx*((iy+dy)+ny*(iz+dz)))*3; };
    int i000=idx(0,0,0), i100=idx(1,0,0), i010=idx(0,1,0), i110=idx(1,1,0);
    int i001=idx(0,0,1), i101=idx(1,0,1), i011=idx(0,1,1), i111=idx(1,1,1);
    // U
    {
      double c000=__ldg(&vel[i000]), c100=__ldg(&vel[i100]), c010=__ldg(&vel[i010]), c110=__ldg(&vel[i110]);
      double c001=__ldg(&vel[i001]), c101=__ldg(&vel[i101]), c011=__ldg(&vel[i011]), c111=__ldg(&vel[i111]);
      double c00=c000*(1-fx)+c100*fx, c01=c001*(1-fx)+c101*fx;
      double c10=c010*(1-fx)+c110*fx, c11=c011*(1-fx)+c111*fx;
      double c0=c00*(1-fy)+c10*fy, c1=c01*(1-fy)+c11*fy;
      vout[0]=c0*(1-fz)+c1*fz;
    }
    {
      double c000=__ldg(&vel[i000+1]),c100=__ldg(&vel[i100+1]),c010=__ldg(&vel[i010+1]),c110=__ldg(&vel[i110+1]);
      double c001=__ldg(&vel[i001+1]),c101=__ldg(&vel[i101+1]),c011=__ldg(&vel[i011+1]),c111=__ldg(&vel[i111+1]);
      double c00=c000*(1-fx)+c100*fx, c01=c001*(1-fx)+c101*fx;
      double c10=c010*(1-fx)+c110*fx, c11=c011*(1-fx)+c111*fx;
      double c0=c00*(1-fy)+c10*fy, c1=c01*(1-fy)+c11*fy;
      vout[1]=c0*(1-fz)+c1*fz;
    }
    {
      double c000=__ldg(&vel[i000+2]),c100=__ldg(&vel[i100+2]),c010=__ldg(&vel[i010+2]),c110=__ldg(&vel[i110+2]);
      double c001=__ldg(&vel[i001+2]),c101=__ldg(&vel[i101+2]),c011=__ldg(&vel[i011+2]),c111=__ldg(&vel[i111+2]);
      double c00=c000*(1-fx)+c100*fx, c01=c001*(1-fx)+c101*fx;
      double c10=c010*(1-fx)+c110*fx, c11=c011*(1-fx)+c111*fx;
      double c0=c00*(1-fy)+c10*fy, c1=c01*(1-fy)+c11*fy;
      vout[2]=c0*(1-fz)+c1*fz;
    }
  }
}

// Unified AoS interpolator dispatched via dd.vel_is_double
__device__ inline void interp_velocity_regular_aos(
    const float4* vel_f, const double* vel_d, int is_double,
    const int dims[3], const double pos[3], double vout[3], int ndim)
{
  if (is_double && vel_d) trilinear_interp_uvw_double(vel_d, dims, pos, vout, ndim);
  else trilinear_interp_uvw(vel_f, dims, pos, vout, ndim);
}

// Legacy SoA wrapper for compat when included via fallback (kept for reference)
__device__ inline double trilinear_interp(const double* vel, const int dims[3], const double pos[3], int ndim) {
  double tmp[3];
  // Not used in AoS path — provided to keep SoA helper signatures compiling if referenced
  // Dummy: return 0
  (void)vel; (void)dims; (void)pos; (void)ndim; (void)tmp;
  return 0;
}
__device__ inline void interp_velocity_regular(const double* vel_u, const double* vel_v, const double* vel_w,
    const int dims[3], const double pos[3], double vout[3], int ndim) {
  (void)vel_u; (void)vel_v; (void)vel_w; (void)dims; (void)pos; (void)vout; (void)ndim;
  vout[0]=vout[1]=vout[2]=0;
}

#endif // CODATA_USE_SOA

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
  int bid = blockIdx.x;
  int nBlocks = dd.n_blocks[0] * dd.n_blocks[1] * (NDIM==3 ? dd.n_blocks[2] : 1);
  if (bid >= nBlocks) return;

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

  // Thread/block setup shared by both SoA and AoS paths
  int tid = threadIdx.x;
  int n_threads = blockDim.x;
  bool use_shared = false;
#ifdef CODATA_USE_SOA
  extern __shared__ double sh_vel[]; // layout: [tile_n] for u, then v, then w
  use_shared = (dd.use_smem != 0) && (tile_n * 3 * (int)sizeof(double) <= 49152);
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
#else
  // AoS shared staging: float4 tile_n (16B/vert) — one cooperative load loop vs 3
  // b=8 => 9^3*16=11,664 B <48KB, 3 workers/SM => 34,992 <48KB fits (vs double SoA 52KB spill)
  // Single dynamic shared allocation (CUDA allows only one extern __shared__); reinterpret for double path
  extern __shared__ char sh_raw[];
  float4* sh_vel_uvw = (float4*)sh_raw;
  if (dd.use_smem != 0) {
    if (dd.vel_is_double) {
      size_t need = (size_t)tile_n * 3 * sizeof(double);
      use_shared = (need <= 49152);
    } else {
      size_t need = (size_t)tile_n * sizeof(float4); // 16*tile_n
      use_shared = (need <= 49152);
    }
  }
  if (use_shared) {
    if (dd.vel_is_double) {
      double* sh_d = (double*)sh_raw; // alias shared as double* stride-3
      for (int base = 0; base < tile_n; base += n_threads) {
        int li = base + tid;
        if (li < tile_n) {
          int lz = (NDIM==3 ? li / (tx*ty) : 0);
          int ly = (NDIM==3 ? (li % (tx*ty)) / tx : li / tx);
          int lx = (NDIM==3 ? li % tx : li % tx);
          int gx = x0 + lx, gy = y0 + ly, gz = z0 + lz;
          int gidx = (NDIM==3) ? gx + dd.dims[0]*(gy + dd.dims[1]*gz) : gx + dd.dims[0]*gy;
          int gi3 = gidx*3;
          // Coalesced float4-style load for double stride-3: 3 separate doubles but from contiguous 24B
          sh_d[li*3+0] = __ldg(&dd.vel_uvw_d[gi3+0]);
          sh_d[li*3+1] = __ldg(&dd.vel_uvw_d[gi3+1]);
          sh_d[li*3+2] = (NDIM==3 ? __ldg(&dd.vel_uvw_d[gi3+2]) : 0.0);
        }
      }
    } else {
      for (int base = 0; base < tile_n; base += n_threads) {
        int li = base + tid;
        if (li < tile_n) {
          int lz = (NDIM==3 ? li / (tx*ty) : 0);
          int ly = (NDIM==3 ? (li % (tx*ty)) / tx : li / tx);
          int lx = (NDIM==3 ? li % tx : li % tx);
          int gx = x0 + lx, gy = y0 + ly, gz = z0 + lz;
          int gidx = (NDIM==3) ? gx + dd.dims[0]*(gy + dd.dims[1]*gz) : gx + dd.dims[0]*gy;
          sh_vel_uvw[li] = __ldg(&dd.vel_uvw[gidx]); // one 16B coalesced transaction
        }
      }
    }
    __syncthreads();
  }
#endif

  for (int pid = tid; pid < dd.n_particles; pid += n_threads) {
    if (dd.block_ids[pid] != bid) continue;
    if (!dd.active[pid]) { next_active[pid]=0; continue; }

    double pos[3];
    pos[0] = dd.pos_x[pid]; pos[1] = dd.pos_y[pid];
    if (NDIM==3) pos[2] = dd.pos_z ? dd.pos_z[pid] : 0.0; else pos[2]=0;

    if (!inside_regular(pos, dd.dims, NDIM)) { next_active[pid]=0; continue; }

#ifdef CODATA_USE_SOA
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
            v[2]=0;
            return;
          }
        }
      }
      interp_velocity_regular(dd.vel_u, dd.vel_v, dd.vel_w, dd.dims, p, v, NDIM);
    };
#else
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
            if (dd.vel_is_double) {
              double* sh_d = (double*)sh_raw;
              auto get=[&](int dx,int dy,int dz,int comp)->double{ return sh_d[sidx(dx,dy,dz)*3+comp]; };
              auto tri=[&](int comp)->double{
                double a000=get(0,0,0,comp), a100=get(1,0,0,comp), a010=get(0,1,0,comp), a110=get(1,1,0,comp);
                double a001=get(0,0,1,comp), a101=get(1,0,1,comp), a011=get(0,1,1,comp), a111=get(1,1,1,comp);
                double a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
                double a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
                double a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
                return a0*(1-fz)+a1*fz;
              };
              v[0]=tri(0); v[1]=tri(1); v[2]=tri(2);
            } else {
              // float4 shared tile
              float4 c000=sh_vel_uvw[sidx(0,0,0)], c100=sh_vel_uvw[sidx(1,0,0)];
              float4 c010=sh_vel_uvw[sidx(0,1,0)], c110=sh_vel_uvw[sidx(1,1,0)];
              float4 c001=sh_vel_uvw[sidx(0,0,1)], c101=sh_vel_uvw[sidx(1,0,1)];
              float4 c011=sh_vel_uvw[sidx(0,1,1)], c111=sh_vel_uvw[sidx(1,1,1)];
              auto tri=[&](float a000,float a100,float a010,float a110,float a001,float a101,float a011,float a111)->double{
                double a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
                double a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
                double a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
                return a0*(1-fz)+a1*fz;
              };
              v[0]=tri(c000.x,c100.x,c010.x,c110.x,c001.x,c101.x,c011.x,c111.x);
              v[1]=tri(c000.y,c100.y,c010.y,c110.y,c001.y,c101.y,c011.y,c111.y);
              v[2]=tri(c000.z,c100.z,c010.z,c110.z,c001.z,c101.z,c011.z,c111.z);
            }
            return;
          }
        } else {
          if (in_tile) {
            double fx=x-ix, fy=y-iy;
            int lx0=ix-x0, ly0=iy-y0;
            auto sidx=[&](int dx,int dy)->int{ return (lx0+dx)+tx*(ly0+dy); };
            if (dd.vel_is_double) {
              double* sh_d=(double*)sh_raw;
              double v00=sh_d[sidx(0,0)*3], v10=sh_d[sidx(1,0)*3];
              double v01=sh_d[sidx(0,1)*3], v11=sh_d[sidx(1,1)*3];
              v[0]=(v00*(1-fx)+v10*fx)*(1-fy)+(v01*(1-fx)+v11*fx)*fy;
              v00=sh_d[sidx(0,0)*3+1]; v10=sh_d[sidx(1,0)*3+1];
              v01=sh_d[sidx(0,1)*3+1]; v11=sh_d[sidx(1,1)*3+1];
              v[1]=(v00*(1-fx)+v10*fx)*(1-fy)+(v01*(1-fx)+v11*fx)*fy;
              v[2]=0; return;
            } else {
              float4 f00=sh_vel_uvw[sidx(0,0)], f10=sh_vel_uvw[sidx(1,0)];
              float4 f01=sh_vel_uvw[sidx(0,1)], f11=sh_vel_uvw[sidx(1,1)];
              v[0]=((double)f00.x*(1-fx)+(double)f10.x*fx)*(1-fy)+((double)f01.x*(1-fx)+(double)f11.x*fx)*fy;
              v[1]=((double)f00.y*(1-fx)+(double)f10.y*fx)*(1-fy)+((double)f01.y*(1-fx)+(double)f11.y*fx)*fy;
              v[2]=0; return;
            }
          }
        }
      }
      interp_velocity_regular_aos(dd.vel_uvw, dd.vel_uvw_d, dd.vel_is_double, dd.dims, p, v, NDIM);
    };
#endif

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
    if (!ok) next_active[pid]=0; else next_active[pid]=1;
    next_pos_x[pid]=next[0]; next_pos_y[pid]=next[1];
    if (NDIM==3 && next_pos_z) next_pos_z[pid]=next[2];
  }
}

// ─────────────────────────────────────────────────────────────
// Simple per-particle kernel — global reads (portable fallback)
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

#ifdef CODATA_USE_SOA
  auto vel_at = [&](const double p[3], double v[3]){
    interp_velocity_regular(dd.vel_u, dd.vel_v, dd.vel_w, dd.dims, p, v, NDIM);
  };
#else
  auto vel_at = [&](const double p[3], double v[3]){
    interp_velocity_regular_aos(dd.vel_uvw, dd.vel_uvw_d, dd.vel_is_double, dd.dims, p, v, NDIM);
  };
#endif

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

// AoS interleaving helpers (host)
void codata_interleave_velocities_float(
    const double* h_u, const double* h_v, const double* h_w,
    size_t nverts, float4* out_uvw)
{
  for(size_t i=0;i<nverts;++i){
    float4 v;
    v.x = h_u ? (float)h_u[i] : 0.f;
    v.y = h_v ? (float)h_v[i] : 0.f;
    v.z = h_w ? (float)h_w[i] : 0.f;
    v.w = 0.f;
    out_uvw[i]=v;
  }
}
void codata_interleave_velocities_float_f(
    const float* h_u, const float* h_v, const float* h_w,
    size_t nverts, float4* out_uvw)
{
  for(size_t i=0;i<nverts;++i){
    float4 v;
    v.x = h_u ? h_u[i] : 0.f;
    v.y = h_v ? h_v[i] : 0.f;
    v.z = h_w ? h_w[i] : 0.f;
    v.w = 0.f;
    out_uvw[i]=v;
  }
}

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
#ifdef CODATA_USE_SOA
    shmem = (size_t)tile * 3 * sizeof(double);
    if (shmem > 49152) shmem=0;
#else
    if (dd.vel_is_double) shmem = (size_t)tile * 3 * sizeof(double); // 24*tile
    else shmem = (size_t)tile * sizeof(float4); // 16*tile AoS coalesced
    if (shmem > 49152) shmem=0;
#endif
    if (force_no_smem) shmem=0;
    dd.use_smem = (shmem>0 && !force_no_smem) ? 1 : 0;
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

// Full multi-step GPU trace — AoS path (coalesced, 16B/float4 per vertex)
// This is the default path; SoA path is retained under CODATA_USE_SOA for comparison.
// Trajectory SoA output: traj_pos[step][particle] — caller provides host buffers.
bool codata_gpu_trace_many_aos(
    const float4* h_vel_uvw,
    const int dims[3], int ndim,
    const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
    int n_particles,
    double dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    double* h_out_x, double* h_out_y, double* h_out_z,
    int* h_out_active,
    bool use_persistent)
{
  if(n_particles==0) return true;
  size_t nverts = (size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);

  float4 *d_vel_uvw=nullptr;
  checkCuda(cudaMalloc(&d_vel_uvw, nverts*sizeof(float4)),"malloc vel_uvw");
  checkCuda(cudaMemcpy(d_vel_uvw, h_vel_uvw, nverts*sizeof(float4), cudaMemcpyHostToDevice),"copy vel_uvw");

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

  if(h_out_x) for(int i=0;i<n_particles;++i) h_out_x[i]=h_seed_x[i];
  if(h_out_y) for(int i=0;i<n_particles;++i) h_out_y[i]=h_seed_y[i];
  if(h_out_z && ndim==3) for(int i=0;i<n_particles;++i) h_out_z[i]=h_seed_z?h_seed_z[i]:0;
  if(h_out_active) for(int i=0;i<n_particles;++i) h_out_active[i]=1;

  ParticleDeviceData dd{};
  dd.vel_uvw=d_vel_uvw; dd.vel_is_double=0;
  dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z;
  dd.block_ids=d_block_ids; dd.active=d_active;
  dd.ndim=ndim; dd.dims[0]=dims[0]; dd.dims[1]=dims[1]; dd.dims[2]= (ndim==3?dims[2]:1);
  dd.dt=dt; dd.max_steps=max_steps; dd.n_particles=n_particles;
  dd.n_blocks[0]=n_blocks[0]; dd.n_blocks[1]=n_blocks[1]; dd.n_blocks[2]= (ndim==3?n_blocks[2]:1);
  dd.block_size[0]=block_size[0]; dd.block_size[1]=block_size[1]; dd.block_size[2]= (ndim==3?block_size[2]:1);
  dd.integrator=integrator;

  for(int step=0; step<max_steps; ++step){
    codata_gpu_step(dd, d_next_x, d_next_y, d_next_z, d_next_active, use_persistent);
    if(h_out_x) checkCuda(cudaMemcpy(h_out_x + (step+1)*n_particles, d_next_x, n_particles*sizeof(double), cudaMemcpyDeviceToHost),"d2h x");
    if(h_out_y) checkCuda(cudaMemcpy(h_out_y + (step+1)*n_particles, d_next_y, n_particles*sizeof(double), cudaMemcpyDeviceToHost),"d2h y");
    if(h_out_z && ndim==3) checkCuda(cudaMemcpy(h_out_z + (step+1)*n_particles, d_next_z, n_particles*sizeof(double), cudaMemcpyDeviceToHost),"d2h z");
    if(h_out_active) checkCuda(cudaMemcpy(h_out_active + (step+1)*n_particles, d_next_active, n_particles*sizeof(int), cudaMemcpyDeviceToHost),"d2h active");
    std::swap(d_pos_x, d_next_x); std::swap(d_pos_y, d_next_y);
    if(ndim==3) std::swap(d_pos_z, d_next_z);
    std::swap(d_active, d_next_active);
    dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z; dd.active=d_active;
    if(use_persistent){
      codata_gpu_rebin(d_pos_x,d_pos_y,d_pos_z, d_block_ids, d_active, n_particles, dd);
    }
    if((step & 31)==31 && h_out_active){
      bool any_active=false;
      for(int i=0;i<n_particles;++i) if(h_out_active[(step+1)*n_particles+i]){ any_active=true; break; }
      if(!any_active) break;
    }
  }

  cudaFree(d_vel_uvw);
  cudaFree(d_pos_x); cudaFree(d_pos_y); if(d_pos_z) cudaFree(d_pos_z);
  cudaFree(d_next_x); cudaFree(d_next_y); if(d_next_z) cudaFree(d_next_z);
  cudaFree(d_active); cudaFree(d_next_active); cudaFree(d_block_ids);
  return true;
}

// Double SoA fallback for comparison (ifdef CODATA_USE_SOA path also uses this)
bool codata_gpu_trace_many(
    const double* h_vel_u, const double* h_vel_v, const double* h_vel_w,
    const int dims[3], int ndim,
    const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
    int n_particles,
    double dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    double* h_out_x, double* h_out_y, double* h_out_z,
    int* h_out_active,
    bool use_persistent)
{
#ifdef CODATA_USE_SOA
  // SoA path — direct upload of 3× double arrays (legacy, for BW comparison)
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
    if(h_out_x) checkCuda(cudaMemcpy(h_out_x + (step+1)*n_particles, d_next_x, n_particles*sizeof(double), cudaMemcpyDeviceToHost),"d2h x");
    if(h_out_y) checkCuda(cudaMemcpy(h_out_y + (step+1)*n_particles, d_next_y, n_particles*sizeof(double), cudaMemcpyDeviceToHost),"d2h y");
    if(h_out_z && ndim==3) checkCuda(cudaMemcpy(h_out_z + (step+1)*n_particles, d_next_z, n_particles*sizeof(double), cudaMemcpyDeviceToHost),"d2h z");
    if(h_out_active) checkCuda(cudaMemcpy(h_out_active + (step+1)*n_particles, d_next_active, n_particles*sizeof(int), cudaMemcpyDeviceToHost),"d2h active");
    std::swap(d_pos_x, d_next_x); std::swap(d_pos_y, d_next_y);
    if(ndim==3) std::swap(d_pos_z, d_next_z);
    std::swap(d_active, d_next_active);
    dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z; dd.active=d_active;
    if(use_persistent){ codata_gpu_rebin(d_pos_x,d_pos_y,d_pos_z, d_block_ids, d_active, n_particles, dd); }
    if((step & 31)==31 && h_out_active){
      bool any_active=false;
      for(int i=0;i<n_particles;++i) if(h_out_active[(step+1)*n_particles+i]){ any_active=true; break; }
      if(!any_active) break;
    }
  }
  cudaFree(d_vel_u); if(d_vel_v) cudaFree(d_vel_v); if(d_vel_w) cudaFree(d_vel_w);
  cudaFree(d_pos_x); cudaFree(d_pos_y); if(d_pos_z) cudaFree(d_pos_z);
  cudaFree(d_next_x); cudaFree(d_next_y); if(d_next_z) cudaFree(d_next_z);
  cudaFree(d_active); cudaFree(d_next_active); cudaFree(d_block_ids);
  return true;
#else
  // Default AoS path: interleave SoA doubles into float4 and dispatch to AoS kernel
  // This keeps existing caller API working while using coalesced AoS internally.
  // Paper Sec 4: single-precision field (Plume 97MB float32 vs 194MB double =2× BW saving)
  if(n_particles==0) return true;
  size_t nverts = (size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  std::vector<float4> h_uvw(nverts);
  codata_interleave_velocities_float(h_vel_u, h_vel_v, h_vel_w, nverts, h_uvw.data());
  return codata_gpu_trace_many_aos(h_uvw.data(), dims, ndim, h_seed_x, h_seed_y, h_seed_z,
                                   n_particles, dt, max_steps, integrator,
                                   n_blocks, block_size, h_out_x, h_out_y, h_out_z, h_out_active, use_persistent);
#endif
}

// ─────────────────────────────────────────────────────────────
// FFF GPU overload — same kernel, FFF field is also a vector field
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
bool codata_gpu_fff_trace_many_aos(
    const float4* h_vel_uvw,
    const int dims[3], int ndim,
    const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
    int n_particles, double dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    double* h_out_x, double* h_out_y, double* h_out_z,
    int* h_out_active, bool use_persistent)
{
  return codata_gpu_trace_many_aos(
    h_vel_uvw,dims,ndim,
    h_seed_x,h_seed_y,h_seed_z,n_particles,dt,max_steps,integrator,
    n_blocks,block_size,h_out_x,h_out_y,h_out_z,h_out_active,use_persistent);
}

// ─────────────────────────────────────────────────────────────
// MPMC queue device helpers (Vyukov bounded MPMC)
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
      return false;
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
      return -1;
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
// AoS shared staging: float4 tile (16*tile_n) vs SoA 3*tile*8, one load loop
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
#ifdef CODATA_USE_SOA
  extern __shared__ double sh_vel[];
#else
  extern __shared__ char sh_raw[];
  float4* sh_vel_uvw = (float4*)sh_raw;
#endif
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
#ifdef CODATA_USE_SOA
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
#else
    bool use_shared = false;
    if (dd.use_smem != 0) {
      if (dd.vel_is_double) use_shared = ((size_t)tile_n*3*sizeof(double) <= 49152);
      else use_shared = ((size_t)tile_n*sizeof(float4) <= 49152);
    }
    if (use_shared) {
      if (dd.vel_is_double) {
        double* sh_d=(double*)sh_raw;
        for (int base=0; base<tile_n; base+=nthreads){
          int li=base+tid;
          if(li<tile_n){
            int lz=(NDIM==3?li/(tx*ty):0), ly=(NDIM==3?(li%(tx*ty))/tx:li/tx), lx=li%tx;
            int gx=x0+lx, gy=y0+ly, gz=z0+lz;
            int gidx=(NDIM==3? gx+dd.dims[0]*(gy+dd.dims[1]*gz): gx+dd.dims[0]*gy);
            int gi3=gidx*3;
            sh_d[li*3+0]=__ldg(&dd.vel_uvw_d[gi3+0]);
            sh_d[li*3+1]=__ldg(&dd.vel_uvw_d[gi3+1]);
            sh_d[li*3+2]=(NDIM==3?__ldg(&dd.vel_uvw_d[gi3+2]):0.0);
          }
        }
      } else {
        for (int base=0; base<tile_n; base+=nthreads){
          int li=base+tid;
          if(li<tile_n){
            int lz=(NDIM==3?li/(tx*ty):0), ly=(NDIM==3?(li%(tx*ty))/tx:li/tx), lx=li%tx;
            int gx=x0+lx, gy=y0+ly, gz=z0+lz;
            int gidx=(NDIM==3? gx+dd.dims[0]*(gy+dd.dims[1]*gz): gx+dd.dims[0]*gy);
            sh_vel_uvw[li]=__ldg(&dd.vel_uvw[gidx]);
          }
        }
      }
      __syncthreads();
    }
#endif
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
#ifdef CODATA_USE_SOA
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
#else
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
              if (dd.vel_is_double) {
                double* sh_d=(double*)sh_raw;
                auto tri=[&](int c)->double{
                  double a000=sh_d[sidx(0,0,0)*3+c],a100=sh_d[sidx(1,0,0)*3+c],a010=sh_d[sidx(0,1,0)*3+c],a110=sh_d[sidx(1,1,0)*3+c];
                  double a001=sh_d[sidx(0,0,1)*3+c],a101=sh_d[sidx(1,0,1)*3+c],a011=sh_d[sidx(0,1,1)*3+c],a111=sh_d[sidx(1,1,1)*3+c];
                  double a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
                  double a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
                  double a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
                  return a0*(1-fz)+a1*fz;
                };
                v[0]=tri(0); v[1]=tri(1); v[2]=tri(2); return;
              } else {
                float4 c000=sh_vel_uvw[sidx(0,0,0)], c100=sh_vel_uvw[sidx(1,0,0)];
                float4 c010=sh_vel_uvw[sidx(0,1,0)], c110=sh_vel_uvw[sidx(1,1,0)];
                float4 c001=sh_vel_uvw[sidx(0,0,1)], c101=sh_vel_uvw[sidx(1,0,1)];
                float4 c011=sh_vel_uvw[sidx(0,1,1)], c111=sh_vel_uvw[sidx(1,1,1)];
                auto tri=[&](float a000,float a100,float a010,float a110,float a001,float a101,float a011,float a111)->double{
                  double a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
                  double a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
                  double a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
                  return a0*(1-fz)+a1*fz;
                };
                v[0]=tri(c000.x,c100.x,c010.x,c110.x,c001.x,c101.x,c011.x,c111.x);
                v[1]=tri(c000.y,c100.y,c010.y,c110.y,c001.y,c101.y,c011.y,c111.y);
                v[2]=tri(c000.z,c100.z,c010.z,c110.z,c001.z,c101.z,c011.z,c111.z);
                return;
              }
            }
          } else {
            if (in_tile) {
              double fx=x-ix, fy=y-iy;
              int lx0=ix-x0, ly0=iy-y0;
              auto sidx=[&](int dx,int dy)->int{ return (lx0+dx)+tx*(ly0+dy); };
              if (dd.vel_is_double) {
                double* sh_d=(double*)sh_raw;
                double v00=sh_d[sidx(0,0)*3], v10=sh_d[sidx(1,0)*3];
                double v01=sh_d[sidx(0,1)*3], v11=sh_d[sidx(1,1)*3];
                v[0]=(v00*(1-fx)+v10*fx)*(1-fy)+(v01*(1-fx)+v11*fx)*fy;
                v00=sh_d[sidx(0,0)*3+1]; v10=sh_d[sidx(1,0)*3+1];
                v01=sh_d[sidx(0,1)*3+1]; v11=sh_d[sidx(1,1)*3+1];
                v[1]=(v00*(1-fx)+v10*fx)*(1-fy)+(v01*(1-fx)+v11*fx)*fy;
                v[2]=0; return;
              } else {
                float4 f00=sh_vel_uvw[sidx(0,0)], f10=sh_vel_uvw[sidx(1,0)];
                float4 f01=sh_vel_uvw[sidx(0,1)], f11=sh_vel_uvw[sidx(1,1)];
                v[0]=((double)f00.x*(1-fx)+(double)f10.x*fx)*(1-fy)+((double)f01.x*(1-fx)+(double)f11.x*fx)*fy;
                v[1]=((double)f00.y*(1-fx)+(double)f10.y*fx)*(1-fy)+((double)f01.y*(1-fx)+(double)f11.y*fx)*fy;
                v[2]=0; return;
              }
            }
          }
        }
        interp_velocity_regular_aos(dd.vel_uvw, dd.vel_uvw_d, dd.vel_is_double, dd.dims, p, v, NDIM);
      };
#endif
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
  void* d_temp=nullptr; size_t temp_bytes=0;
  cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_block_counts, d_block_offsets, nBlocks);
  cudaMalloc(&d_temp, temp_bytes);
  cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_block_counts, d_block_offsets, nBlocks);
  cudaFree(d_temp);
  cudaMemcpy(d_block_write_pos, d_block_offsets, nBlocks*sizeof(int), cudaMemcpyDeviceToDevice);
  codata_scatter_kernel<<<g,tpb>>>(dd.block_ids, dd.active, dd.n_particles, d_block_offsets, d_block_write_pos, d_block_tasklets);
  int g2=(nBlocks+tpb-1)/tpb;
  codata_enqueue_blocklets_kernel<<<g2,tpb>>>(d_block_counts, nBlocks, d_queues, nQueues);
  dd.use_smem = force_no_smem?0:1;
  int nWorkers = codata_mpmc_num_workers_for_device();
  size_t shmem = 0;
#ifdef CODATA_USE_SOA
  shmem = (size_t)(dd.block_size[0]+1)*(dd.block_size[1]+1)*(dd.block_size[2]+1)*3*sizeof(double);
#else
  if (dd.vel_is_double) shmem = (size_t)(dd.block_size[0]+1)*(dd.block_size[1]+1)*(dd.block_size[2]+1)*3*sizeof(double);
  else shmem = (size_t)(dd.block_size[0]+1)*(dd.block_size[1]+1)*(dd.block_size[2]+1)*sizeof(float4);
#endif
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
#ifdef CODATA_USE_SOA
  if(n_particles==0) return true;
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
#else
  // AoS default: interleave then call AoS MPMC
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  std::vector<float4> h_uvw(nverts);
  codata_interleave_velocities_float(h_vel_u,h_vel_v,h_vel_w,nverts,h_uvw.data());
  return codata_gpu_trace_many_mpmc_aos(h_uvw.data(),dims,ndim,h_seed_x,h_seed_y,h_seed_z,n_particles,dt,max_steps,integrator,n_blocks,block_size,h_out_x,h_out_y,h_out_z,h_out_active,nQueues_override);
#endif
}
bool codata_gpu_trace_many_mpmc_aos(
    const float4* h_vel_uvw,
    const int dims[3], int ndim,
    const double* h_seed_x, const double* h_seed_y, const double* h_seed_z,
    int n_particles, double dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    double* h_out_x, double* h_out_y, double* h_out_z,
    int* h_out_active, int nQueues_override)
{
  if(n_particles==0) return true;
  size_t nverts = (size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  float4 *d_vel_uvw=nullptr;
  cudaMalloc(&d_vel_uvw, nverts*sizeof(float4)); cudaMemcpy(d_vel_uvw, h_vel_uvw, nverts*sizeof(float4), cudaMemcpyHostToDevice);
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
  dd.vel_uvw=d_vel_uvw; dd.vel_is_double=0;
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
  cudaFree(d_vel_uvw);
  cudaFree(d_pos_x); cudaFree(d_pos_y); if(d_pos_z) cudaFree(d_pos_z);
  cudaFree(d_next_x); cudaFree(d_next_y); if(d_next_z) cudaFree(d_next_z);
  cudaFree(d_active); cudaFree(d_next_active); cudaFree(d_block_ids); cudaFree(d_next_block_ids);
  cudaFree(d_block_counts); cudaFree(d_block_offsets); cudaFree(d_block_write_pos); cudaFree(d_block_tasklets);
  codata_mpmc_destroy_queues(h_queues,nQueues); delete[] h_queues; cudaFree(d_queues); cudaFree(d_global_unfinished);
  return true;
}

} // namespace ftk2

#endif // FTK_HAVE_CUDA && __CUDACC__

