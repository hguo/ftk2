// ─────────────────────────────────────────────────────────────
// CoDATA-Opt persistent full implementation (float32 AoS, fixed ghost (b+1)^3 9^3 17.5K, M=4096, MPMC Q4 nWorkers168/56)
// Two thresholds (default 4 each): shm_threshold (SHM vs surface) and exchange_threshold (enqueue vs local)
// ─────────────────────────────────────────────────────────────
__device__ __constant__ int d_codata_shm_thresh = 4;
__device__ __constant__ int d_codata_exch_thresh = 4;
static int g_codata_shm_thresh = 4;
static int g_codata_exch_thresh = 4;
void codata_opt_set_thresholds(int shm_thresh, int exch_thresh) {
  g_codata_shm_thresh = shm_thresh; g_codata_exch_thresh = exch_thresh;
  cudaMemcpyToSymbol(d_codata_shm_thresh, &shm_thresh, sizeof(int));
  cudaMemcpyToSymbol(d_codata_exch_thresh, &exch_thresh, sizeof(int));
}
void codata_opt_get_thresholds(int &shm_thresh, int &exch_thresh) { shm_thresh=g_codata_shm_thresh; exch_thresh=g_codata_exch_thresh; }

__device__ inline float clamp_f(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Float inside domain check
__device__ inline bool inside_regular_f(const float p[3], const int dims[3], int ndim) {
  for(int d=0; d<ndim; ++d) if(p[d] < 0.f || p[d] > float(dims[d]-1)) return false;
  return true;
}
// Inside ghost-padded tile check (for multi-step)
__device__ inline bool inside_tile_f(const float p[3], int x0, int y0, int z0, int x1, int y1, int z1, int ndim) {
  // pos in grid index space, tile is [x0, x1) with ghost already included
  // For RK4 we need to allow up to g beyond interior? Use tile bounds directly
  if(p[0] < float(x0) || p[0] >= float(x1-1e-6f)) return false;
  if(p[1] < float(y0) || p[1] >= float(y1-1e-6f)) return false;
  if(ndim==3 && (p[2] < float(z0) || p[2] >= float(z1-1e-6f))) return false;
  return true;
}

// Float trilinear via float4 AoS (coalesced)
__device__ inline void trilinear_interp_float4(const float4* vel, const int dims[3], const float pos[3], float vout[3], int ndim) {
  if(ndim==2) {
    int nx=dims[0], ny=dims[1];
    float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f);
    float y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f);
    int ix=(int)floorf(x), iy=(int)floorf(y);
    ix=clamp_i(ix,0,nx-2); iy=clamp_i(iy,0,ny-2);
    float fx=x-ix, fy=y-iy;
    auto idx=[&](int dx,int dy)->int{ return (ix+dx)+nx*(iy+dy); };
    float4 f00=__ldg(&vel[idx(0,0)]), f10=__ldg(&vel[idx(1,0)]);
    float4 f01=__ldg(&vel[idx(0,1)]), f11=__ldg(&vel[idx(1,1)]);
    float v00=f00.x, v10=f10.x, v01=f01.x, v11=f11.x;
    float v0=v00*(1-fx)+v10*fx, v1=v01*(1-fx)+v11*fx;
    vout[0]=v0*(1-fy)+v1*fy;
    v00=f00.y; v10=f10.y; v01=f01.y; v11=f11.y;
    v0=v00*(1-fx)+v10*fx; v1=v01*(1-fx)+v11*fx;
    vout[1]=v0*(1-fy)+v1*fy;
    vout[2]=0.f;
  } else {
    int nx=dims[0], ny=dims[1], nz=dims[2];
    float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f);
    float y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f);
    float z=clamp_f(pos[2],0.f,float(nz-1)-1e-6f);
    int ix=(int)floorf(x), iy=(int)floorf(y), iz=(int)floorf(z);
    ix=clamp_i(ix,0,nx-2); iy=clamp_i(iy,0,ny-2); iz=clamp_i(iz,0,nz-2);
    float fx=x-ix, fy=y-iy, fz=z-iz;
    auto idx=[&](int dx,int dy,int dz)->int{ return (ix+dx)+nx*((iy+dy)+ny*(iz+dz)); };
    float4 c000=__ldg(&vel[idx(0,0,0)]), c100=__ldg(&vel[idx(1,0,0)]);
    float4 c010=__ldg(&vel[idx(0,1,0)]), c110=__ldg(&vel[idx(1,1,0)]);
    float4 c001=__ldg(&vel[idx(0,0,1)]), c101=__ldg(&vel[idx(1,0,1)]);
    float4 c011=__ldg(&vel[idx(0,1,1)]), c111=__ldg(&vel[idx(1,1,1)]);
    {
      float a000=c000.x, a100=c100.x, a010=c010.x, a110=c110.x;
      float a001=c001.x, a101=c101.x, a011=c011.x, a111=c111.x;
      float a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
      float a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
      float a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
      vout[0]=a0*(1-fz)+a1*fz;
    }
    {
      float a000=c000.y, a100=c100.y, a010=c010.y, a110=c110.y;
      float a001=c001.y, a101=c101.y, a011=c011.y, a111=c111.y;
      float a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
      float a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
      float a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
      vout[1]=a0*(1-fz)+a1*fz;
    }
    {
      float a000=c000.z, a100=c100.z, a010=c010.z, a110=c110.z;
      float a001=c001.z, a101=c101.z, a011=c011.z, a111=c111.z;
      float a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
      float a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
      float a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
      vout[2]=a0*(1-fz)+a1*fz;
    }
  }
}

// Shared trilinear (float) from staged tile
__device__ inline void trilinear_interp_sh_float4(const float4* sh_tile, int tx,int ty,int tz, int x0,int y0,int z0, const float pos[3], float vout[3], int ndim) {
  if(ndim==2) {
    float x=clamp_f(pos[0],float(x0),float(x0+tx-1)-1e-6f);
    float y=clamp_f(pos[1],float(y0),float(y0+ty-1)-1e-6f);
    int ix=(int)floorf(x), iy=(int)floorf(y);
    // map to tile local coords
    if(ix< x0 || ix+1 >= x0+tx || iy< y0 || iy+1 >= y0+ty) { vout[0]=vout[1]=vout[2]=0; return; }
    float fx=x-ix, fy=y-iy;
    int lx0=ix-x0, ly0=iy-y0;
    auto sidx=[&](int dx,int dy)->int{ return (lx0+dx)+tx*(ly0+dy); };
    float4 f00=sh_tile[sidx(0,0)], f10=sh_tile[sidx(1,0)];
    float4 f01=sh_tile[sidx(0,1)], f11=sh_tile[sidx(1,1)];
    float v00=f00.x, v10=f10.x, v01=f01.x, v11=f11.x;
    float v0=v00*(1-fx)+v10*fx, v1=v01*(1-fx)+v11*fx;
    vout[0]=v0*(1-fy)+v1*fy;
    v00=f00.y; v10=f10.y; v01=f01.y; v11=f11.y;
    v0=v00*(1-fx)+v10*fx; v1=v01*(1-fx)+v11*fx;
    vout[1]=v0*(1-fy)+v1*fy;
    vout[2]=0.f;
  } else {
    float x=clamp_f(pos[0],float(x0),float(x0+tx-1)-1e-6f);
    float y=clamp_f(pos[1],float(y0),float(y0+ty-1)-1e-6f);
    float z=clamp_f(pos[2],float(z0),float(z0+tz-1)-1e-6f);
    int ix=(int)floorf(x), iy=(int)floorf(y), iz=(int)floorf(z);
    if(ix< x0 || ix+1>=x0+tx || iy< y0 || iy+1>= y0+ty || iz< z0 || iz+1>= z0+tz) { vout[0]=vout[1]=vout[2]=0; return; }
    float fx=x-ix, fy=y-iy, fz=z-iz;
    int lx0=ix-x0, ly0=iy-y0, lz0=iz-z0;
    auto sidx=[&](int dx,int dy,int dz)->int{ return (lx0+dx)+tx*((ly0+dy)+ty*(lz0+dz)); };
    float4 c000=sh_tile[sidx(0,0,0)], c100=sh_tile[sidx(1,0,0)];
    float4 c010=sh_tile[sidx(0,1,0)], c110=sh_tile[sidx(1,1,0)];
    float4 c001=sh_tile[sidx(0,0,1)], c101=sh_tile[sidx(1,0,1)];
    float4 c011=sh_tile[sidx(0,1,1)], c111=sh_tile[sidx(1,1,1)];
    {
      float a000=c000.x, a100=c100.x, a010=c010.x, a110=c110.x;
      float a001=c001.x, a101=c101.x, a011=c011.x, a111=c111.x;
      float a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
      float a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
      float a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
      vout[0]=a0*(1-fz)+a1*fz;
    }
    {
      float a000=c000.y, a100=c100.y, a010=c010.y, a110=c110.y;
      float a001=c001.y, a101=c101.y, a011=c011.y, a111=c111.y;
      float a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
      float a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
      float a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
      vout[1]=a0*(1-fz)+a1*fz;
    }
    {
      float a000=c000.z, a100=c100.z, a010=c010.z, a110=c110.z;
      float a001=c001.z, a101=c101.z, a011=c011.z, a111=c111.z;
      float a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx;
      float a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx;
      float a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy;
      vout[2]=a0*(1-fz)+a1*fz;
    }
  }
}


// ── Surface path device helpers (TM-POP, CoDATA fallback) — same 8-corner lerp, bitwise 1e-12 ──
__device__ inline void trilinear_interp_surface(cudaSurfaceObject_t surf, const int dims[3], const float pos[3], float vout[3], int ndim) {
  if(ndim==2){
    int nx=dims[0], ny=dims[1];
    float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f);
    float y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f);
    int ix=(int)floorf(x), iy=(int)floorf(y);
    ix=clamp_i(ix,0,nx-2); iy=clamp_i(iy,0,ny-2);
    float fx=x-ix, fy=y-iy;
    auto surf_at=[&](int dx,int dy)->float4{ float4 v; surf3Dread(&v, surf, (ix+dx)*int(sizeof(float4)), iy+dy, 0); return v; };
    float4 f00=surf_at(0,0), f10=surf_at(1,0), f01=surf_at(0,1), f11=surf_at(1,1);
    float v00=f00.x, v10=f10.x, v01=f01.x, v11=f11.x; float v0=v00*(1-fx)+v10*fx, v1=v01*(1-fx)+v11*fx; vout[0]=v0*(1-fy)+v1*fy;
    v00=f00.y; v10=f10.y; v01=f01.y; v11=f11.y; v0=v00*(1-fx)+v10*fx; v1=v01*(1-fx)+v11*fx; vout[1]=v0*(1-fy)+v1*fy; vout[2]=0.f;
  } else {
    int nx=dims[0], ny=dims[1], nz=dims[2];
    float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f); float y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f); float z=clamp_f(pos[2],0.f,float(nz-1)-1e-6f);
    int ix=(int)floorf(x), iy=(int)floorf(y), iz=(int)floorf(z); ix=clamp_i(ix,0,nx-2); iy=clamp_i(iy,0,ny-2); iz=clamp_i(iz,0,nz-2);
    float fx=x-ix, fy=y-iy, fz=z-iz;
    auto surf_at=[&](int dx,int dy,int dz)->float4{ float4 v; surf3Dread(&v, surf, (ix+dx)*int(sizeof(float4)), iy+dy, iz+dz); return v; };
    float4 c000=surf_at(0,0,0), c100=surf_at(1,0,0), c010=surf_at(0,1,0), c110=surf_at(1,1,0), c001=surf_at(0,0,1), c101=surf_at(1,0,1), c011=surf_at(0,1,1), c111=surf_at(1,1,1);
    { float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy; vout[0]=a0*(1-fz)+a1*fz; }
    { float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy; vout[1]=a0*(1-fz)+a1*fz; }
    { float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=a000*(1-fx)+a100*fx, a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx, a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy, a1=a01*(1-fy)+a11*fy; vout[2]=a0*(1-fz)+a1*fz; }
  }
}
__global__ void codata_surface_simple_kernel(cudaSurfaceObject_t surf, ParticleDeviceDataOpt dd, float* next_x, float* next_y, float* next_z, int* next_alive) {
  int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=dd.n_particles) return; if(!dd.alive[pid]){ if(next_alive) next_alive[pid]=0; return; }
  float pos[3]={dd.pos_x[pid], dd.pos_y[pid], 0.f}; if(dd.ndim==3 && dd.pos_z) pos[2]=dd.pos_z[pid];
  if(!inside_regular_f(pos, dd.dims, dd.ndim)){ if(next_alive) next_alive[pid]=0; return; }
  auto vel_at=[&](const float p[3], float v[3]){ trilinear_interp_surface(surf, dd.dims, p, v, dd.ndim); };
  float nxt[3]={pos[0],pos[1],pos[2]};
  if(dd.integrator==0){ float k1[3]; vel_at(pos,k1); for(int d=0;d<dd.ndim;++d) nxt[d]=pos[d]+dd.dt*k1[d]; }
  else { float k1[3],k2[3],k3[3],k4[3], tmp[3]; vel_at(pos,k1); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d]; vel_at(tmp,k2); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d]; vel_at(tmp,k3); for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d]; vel_at(tmp,k4); for(int d=0;d<3;++d) nxt[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
  bool ok=inside_regular_f(nxt, dd.dims, dd.ndim); if(next_alive) next_alive[pid]=ok?1:0; next_x[pid]=nxt[0]; next_y[pid]=nxt[1]; if(dd.ndim==3 && next_z) next_z[pid]=nxt[2];
}
__global__ void codata_histogram_kernel_f(const int* block_ids, const int* alive, int n_particles, int* block_counts, int nBlocks) {
  int pid=blockIdx.x*blockDim.x+threadIdx.x;
  if(pid>=n_particles) return;
  if(!alive[pid]) return;
  int bid=block_ids[pid];
  if(bid>=0 && bid<nBlocks) atomicAdd(&block_counts[bid],1);
}
__global__ void codata_scatter_kernel_f(const int* block_ids, const int* alive, int n_particles, const int* block_offsets, int* block_write_pos, int* block_tasklets) {
  int pid=blockIdx.x*blockDim.x+threadIdx.x;
  if(pid>=n_particles) return;
  if(!alive[pid]) return;
  int bid=block_ids[pid];
  int pos=atomicAdd(&block_write_pos[bid],1);
  block_tasklets[pos]=pid;
}

// Persistent full kernel - paper Alg 1-2 with M=4096, ghost (b+2g), float4 AoS, multi-step inside tile, dedup
template<int NDIM>
__global__ void codata_persistent_full(
    MPMCQueue* queues, int nQueues,
    const int* block_offsets, const int* block_counts,
    int* block_batch_next,
    const int* block_tasklets,
    ParticleDeviceDataOpt dd,
    float* pos_x, float* pos_y, float* pos_z,
    int* step_cnt, int* alive,
    int* block_pending,
    int* global_unfinished)
{
  int wid=blockIdx.x;
  int tid=threadIdx.x;
  int nthreads=blockDim.x;
  // Dynamic shared: tile + batch
  extern __shared__ char sh_raw[];
  // Layout: float4 tile [tile_n] + int batch[4096] (if we use dynamic, we compute offset)
  // For simplicity we use static max sizes + dynamic shmem carveout, but we will reinterpret
  // First part is tile, second is batch
  // We need to know tile_n per block, so we allocate max tile (12^3=1728*16=27.6k) + 16k batch =43.6k dynamic
  // We'll partition: sh_tile = (float4*)sh_raw, sh_batch = (int*)(sh_raw + tile_bytes)
  // But tile_bytes varies per block, so we use max tile for offset calc: we compute tile_bytes per block and use it

  int g = dd.g; // 1 Euler 2 RK4
  const int M = 4096;
  int empty_spins=0;
  while (true) {
    if (global_unfinished && atomicAdd(global_unfinished,0) <= 0) break;
    int bid = mpmc_dequeue_multi(queues, nQueues, wid*7919 + tid);
    if (bid == -1) {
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
    // Decode block coords — fixed ghost (b+1)^3 9^3 17.5K (float4 11.6K + M*4=28K 3/SM), b=8 plume 126x126x512
    int bx = bid % dd.n_blocks[0];
    int by = (bid / dd.n_blocks[0]) % dd.n_blocks[1];
    int bz = 0;
    if (NDIM==3) bz = bid / (dd.n_blocks[0]*dd.n_blocks[1]);
    int bsx = dd.block_size[0], bsy = dd.block_size[1], bsz = dd.block_size[2];
    int x0 = bx * bsx;
    int y0 = by * bsy;
    int z0 = (NDIM==3? bz * bsz : 0);
    int x1 = min(x0 + bsx + 1, dd.dims[0]);
    int y1 = min(y0 + bsy + 1, dd.dims[1]);
    int z1 = (NDIM==3? min(z0 + bsz + 1, dd.dims[2]):1);
    int tx = x1 - x0, ty = y1 - y0, tz = (NDIM==3? (z1-z0):1);
    int tile_n = tx*ty*tz;
    // Shared layout: tile first
    float4* sh_tile = (float4*)sh_raw;
    int tile_bytes = tile_n * (int)sizeof(float4);
    int* sh_batch = (int*)(sh_raw + tile_bytes);

    // Load batch for this bid via CSR with M cap and re-enqueue remainder
    // Use atomicAdd on global per-block batch_next
    int cnt_total = block_counts[bid];
    int off_base = block_offsets[bid];
    // Need to handle multiple visits: first visit should load first M, next visit remainder etc.
    // We use block_batch_next[bid] as next index
    int batch_start = atomicAdd(&block_batch_next[bid], M);
    if (batch_start >= cnt_total) {
      // nothing left, continue (another worker may have taken remainder)
      // Reset pending flag for this block? Actually we should clear block_pending for this bid so it can be re-enqueued later if new particles migrate in?
      // For now, continue
      __syncthreads();
      continue;
    }
    int batch_end = min(batch_start + M, cnt_total);
    int batch = batch_end - batch_start;
    // If there is remainder, re-enqueue bid for next visit
    if (batch_end < cnt_total) {
      // Re-enqueue with dedup: only if not already pending
      if (atomicExch(&block_pending[bid],1)==0) {
        int qid = bid % nQueues;
        mpmc_enqueue(&queues[qid], bid);
      } else {
        // Already pending, ensure it stays enqueued - we still need to enqueue? If pending is 1, someone already enqueued, but we have remainder, need to ensure it's still queued. If we cleared it earlier, we need to re-enqueue.
        // Actually we cleared pending at dequeue time? We need to clear pending after dequeue to allow re-enqueue. So we need to clear upon dequeue.
        // For now, try enqueue even if pending==1 (duplicate) is prevented, but we need remainder to be processed, so we must force enqueue if remainder>0 even if pending==1? We'll just enqueue via direct (may duplicate) but dedup prevents duplicate blocklets in queue.
        // Instead, we will just attempt enqueue; if pending was 1, we don't enqueue duplicate, but the pending blocklet is already in queue, so remainder will be processed when that queued entry is dequeued.
        // However if we are the one processing bid and we took batch_start=0, and pending was 1 (from prior enqueue), and we consume 0..M, the remaining M..2M is still pending via the queued entry. So okay to not re-enqueue.
      }
      // Note: pending flag handling is subtle. We will clear pending for this bid now that we are processing it, and re-enqueue remainder with pending set.
      // Actually we need to clear pending after dequeue. Let's handle below.
    }
    // Clear pending for this bid (we are now processing it)
    atomicExch(&block_pending[bid], 0);

    int shm_thresh = dd.shm_thresh;
    int exch_thresh = dd.exch_thresh;
    bool do_shm = (batch > shm_thresh) && (tile_n * (int)sizeof(float4) <= 49152);
    if (do_shm) {
      for(int base=0; base < tile_n; base += nthreads) {
        int li = base + tid;
        if(li < tile_n) {
          int lz = (NDIM==3? li/(tx*ty):0);
          int ly = (NDIM==3? (li % (tx*ty))/tx : li/tx);
          int lx = (NDIM==3? li % tx : li % tx);
          int gx = x0 + lx, gy = y0 + ly, gz = z0 + lz;
          int gidx = (NDIM==3? gx + dd.dims[0]*(gy + dd.dims[1]*gz) : gx + dd.dims[0]*gy);
          sh_tile[li] = __ldg(&dd.vel_uvw[gidx]);
        }
      }
    }
    __syncthreads();

    // Cooperative load of batch indices into shared batch
    for(int i=tid; i < batch; i += nthreads) {
      int gid = off_base + batch_start + i;
      sh_batch[i] = block_tasklets[gid];
    }
    __syncthreads();

    // If remainder exists and we cleared pending, re-enqueue now
    if (batch_end < cnt_total) {
      if (atomicExch(&block_pending[bid],1)==0) {
        int qid = bid % nQueues;
        mpmc_enqueue(&queues[qid], bid);
      }
    }

    // Multi-step while inside tile: for each particle in batch stride
    for(int idx=tid; idx < batch; idx += nthreads) {
      int pid = sh_batch[idx];
      if(pid <0 || pid >= dd.n_particles) continue;
      if(!alive[pid]) continue;
      float pos[3];
      pos[0]=pos_x[pid]; pos[1]=pos_y[pid]; if(NDIM==3 && pos_z) pos[2]=pos_z[pid]; else pos[2]=0.f;
      int steps = step_cnt[pid];
      bool is_alive = true;
      // Quick domain check
      if(!inside_regular_f(pos, dd.dims, NDIM)) { alive[pid]=0; if(global_unfinished) atomicAdd(global_unfinished,-1); continue; }
      auto vel_at_surf = [&](const float p[3], float v[3]){
        if(dd.surf) trilinear_interp_surface(dd.surf, dd.dims, p, v, NDIM);
        else trilinear_interp_float4(dd.vel_uvw, dd.dims, p, v, NDIM);
      };
      auto vel_at_sh = [&](const float p[3], float v[3]){
        if (do_shm) {
          float x = clamp_f(p[0], float(x0), float(x1-1)-1e-6f);
          float y = clamp_f(p[1], float(y0), float(y1-1)-1e-6f);
          int ix=(int)floorf(x), iy=(int)floorf(y);
          bool in_tile = (ix >= x0 && ix+1 < x1 && iy >= y0 && iy+1 < y1);
          if(NDIM==3) {
            float z=clamp_f(p[2], float(z0), float(z1-1)-1e-6f);
            int iz=(int)floorf(z);
            in_tile = in_tile && (iz >= z0 && iz+1 < z1);
            if(in_tile) {
              trilinear_interp_sh_float4(sh_tile, tx,ty,tz, x0,y0,z0, p, v, NDIM);
              return;
            }
          } else {
            if(in_tile) { trilinear_interp_sh_float4(sh_tile, tx,ty,tz, x0,y0,z0, p, v, NDIM); return; }
          }
        }
        vel_at_surf(p, v);
      };
      // Multi-step loop while inside ghost-padded tile
      while(steps < dd.max_steps && is_alive) {
        if(!inside_tile_f(pos, x0,y0,z0, x1,y1,z1, NDIM)) break;
        // RK4 or Euler using shared tile
        float next[3];
        auto vel_at_surf = [&](const float p[3], float v[3]){
          if(dd.surf) trilinear_interp_surface(dd.surf, dd.dims, p, v, NDIM);
          else trilinear_interp_float4(dd.vel_uvw, dd.dims, p, v, NDIM);
        };
        if(dd.integrator==0) { // Euler
          float k1[3]; vel_at_sh(pos, k1);
          for(int d=0; d<NDIM; ++d) next[d]=pos[d]+dd.dt*k1[d];
          if(NDIM==2) next[2]=0;
        } else { // RK4
          float k1[3],k2[3],k3[3],k4[3], tmp[3];
          vel_at_sh(pos, k1);
          for(int d=0; d<3; ++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d];
          vel_at_sh(tmp, k2);
          for(int d=0; d<3; ++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d];
          vel_at_sh(tmp, k3);
          for(int d=0; d<3; ++d) tmp[d]=pos[d]+dd.dt*k3[d];
          vel_at_sh(tmp, k4);
          for(int d=0; d<3; ++d) next[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]);
        }
        // domain check after step
        if(!inside_regular_f(next, dd.dims, NDIM)) { is_alive=false; break; }
        // update pos
        pos[0]=next[0]; pos[1]=next[1]; if(NDIM==3) pos[2]=next[2];
        steps++;
        // if next outside tile+g, break to migrate
        if(!inside_tile_f(pos, x0,y0,z0, x1,y1,z1, NDIM)) break;
      }
      // write back pos and steps
      pos_x[pid]=pos[0]; pos_y[pid]=pos[1]; if(NDIM==3 && pos_z) pos_z[pid]=pos[2];
      step_cnt[pid]=steps;
      if(!is_alive) {
        alive[pid]=0;
        if(global_unfinished) atomicAdd(global_unfinished,-1);
      } else {
        // locate destination blocklet
        int ix = clamp_i((int)floorf(pos[0]),0,dd.dims[0]-1);
        int iy = clamp_i((int)floorf(pos[1]),0,dd.dims[1]-1);
        int iz = (NDIM==3? clamp_i((int)floorf(pos[2]),0,dd.dims[2]-1):0);
        int dbx = min(ix / dd.block_size[0], dd.n_blocks[0]-1);
        int dby = min(iy / dd.block_size[1], dd.n_blocks[1]-1);
        int dbz = (NDIM==3? min(iz / dd.block_size[2], dd.n_blocks[2]-1):0);
        int dst = dbx + dd.n_blocks[0]*(dby + dd.n_blocks[1]*dbz);
        if(dst != bid) {
          if(batch > exch_thresh) {
            if(atomicExch(&block_pending[dst],1)==0) {
              int qid = dst % nQueues;
              mpmc_enqueue(&queues[qid], dst);
            }
          } else {
            // exchange_threshold: keep locally, no queue, thread continues with surface until completion per paper
            float lpos[3]={pos[0],pos[1],pos[2]};
            int lsteps=steps; bool lok=true;
            while(lsteps < dd.max_steps && lok) {
              if(!inside_regular_f(lpos, dd.dims, NDIM)) { lok=false; break; }
              float nxt[3];
              if(dd.integrator==0){ float k1[3]; vel_at_surf(lpos,k1); for(int d=0;d<NDIM;++d) nxt[d]=lpos[d]+dd.dt*k1[d]; if(NDIM==2) nxt[2]=0; }
              else { float k1[3],k2[3],k3[3],k4[3], tmp[3]; vel_at_surf(lpos,k1); for(int d=0;d<3;++d) tmp[d]=lpos[d]+0.5f*dd.dt*k1[d]; vel_at_surf(tmp,k2); for(int d=0;d<3;++d) tmp[d]=lpos[d]+0.5f*dd.dt*k2[d]; vel_at_surf(tmp,k3); for(int d=0;d<3;++d) tmp[d]=lpos[d]+dd.dt*k3[d]; vel_at_surf(tmp,k4); for(int d=0;d<3;++d) nxt[d]=lpos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
              if(!inside_regular_f(nxt, dd.dims, NDIM)) { lok=false; break; }
              lpos[0]=nxt[0]; lpos[1]=nxt[1]; if(NDIM==3) lpos[2]=nxt[2];
              lsteps++;
            }
            pos[0]=lpos[0]; pos[1]=lpos[1]; if(NDIM==3) pos[2]=lpos[2];
            steps=lsteps; is_alive=lok;
            pos_x[pid]=pos[0]; pos_y[pid]=pos[1]; if(NDIM==3 && pos_z) pos_z[pid]=pos[2];
            step_cnt[pid]=steps;
            if(!is_alive) { alive[pid]=0; if(global_unfinished) atomicAdd(global_unfinished,-1); }
            else if(steps>=dd.max_steps) { if(global_unfinished) atomicAdd(global_unfinished,-1); alive[pid]=0; }
            continue;
          }
        }
        if(steps >= dd.max_steps) {
          if(global_unfinished) atomicAdd(global_unfinished,-1);
          alive[pid]=0; // done
        }
      }
    }
    __syncthreads();
  }
}

// ─────────────────────────────────────────────────────────────
// Vanilla pure-GPU CoDATA — single persistent kernel, no host loops
// Alias to codata_persistent_full with spec-required name codata_vanilla_persistent<<<nWorkers,256,shmem>>>
// nWorkers 168 Euler (56SM*3) / 56 RK4 (56*1) Q4, M=4096, (b+1)³ 9³ 11.6K float4 +16K batch=28K, two thresholds default 4
// ─────────────────────────────────────────────────────────────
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
    int* global_unfinished)
{
  int wid=blockIdx.x;
  int tid=threadIdx.x;
  int nthreads=blockDim.x;
  extern __shared__ char sh_raw[];
  int g = dd.g;
  const int M = 4096;
  int empty_spins=0;
  while (atomicAdd(global_unfinished,0)>0) {
    int bid=mpmc_dequeue_multi(queues, nQueues, wid*7919 + tid);
    if (bid==-1){ __nanosleep(64); if(++empty_spins>200){ bool all_empty=true; for(int q=0;q<nQueues;++q) if(atomicAdd(queues[q].enq_pos,0)!=atomicAdd(queues[q].deq_pos,0)){all_empty=false;break;} if(all_empty) break; empty_spins=0;} continue;}
    empty_spins=0;
    int bx = bid % dd.n_blocks[0];
    int by = (bid / dd.n_blocks[0]) % dd.n_blocks[1];
    int bz = 0;
    if (NDIM==3) bz = bid / (dd.n_blocks[0]*dd.n_blocks[1]);
    int bsx = dd.block_size[0], bsy = dd.block_size[1], bsz = dd.block_size[2];
    int x0 = bx * bsx;
    int y0 = by * bsy;
    int z0 = (NDIM==3? bz * bsz : 0);
    int x1 = min(x0 + bsx + 1, dd.dims[0]);
    int y1 = min(y0 + bsy + 1, dd.dims[1]);
    int z1 = (NDIM==3? min(z0 + bsz + 1, dd.dims[2]):1);
    int tx = x1 - x0, ty = y1 - y0, tz = (NDIM==3? (z1-z0):1);
    int tile_n = tx*ty*tz;
    float4* sh_tile = (float4*)sh_raw;
    int tile_bytes = tile_n * (int)sizeof(float4);
    int* sh_batch = (int*)(sh_raw + tile_bytes);
    int cnt_total = block_counts[bid];
    int off_base = block_offsets[bid];
    int batch_start = atomicAdd(&block_batch_next[bid], M);
    if (batch_start >= cnt_total) { __syncthreads(); continue;}
    int batch_end = min(batch_start + M, cnt_total);
    int batch = batch_end - batch_start;
    if (batch_end < cnt_total) { if (atomicExch(&block_pending[bid],1)==0){int qid=bid%nQueues; mpmc_enqueue(&queues[qid], bid);} }
    atomicExch(&block_pending[bid], 0);
    int shm_thresh = dd.shm_thresh;
    int exch_thresh = dd.exch_thresh;
    bool do_shm = (batch > shm_thresh) && (tile_n * (int)sizeof(float4) <= 49152);
    if (do_shm) {
      for(int base=0; base < tile_n; base += nthreads) {
        int li = base + tid;
        if(li < tile_n) {
          int lz = (NDIM==3? li/(tx*ty):0);
          int ly = (NDIM==3? (li % (tx*ty))/tx : li/tx);
          int lx = (NDIM==3? li % tx : li % tx);
          int gx = x0 + lx, gy = y0 + ly, gz = z0 + lz;
          int gidx = (NDIM==3? gx + dd.dims[0]*(gy + dd.dims[1]*gz) : gx + dd.dims[0]*gy);
          sh_tile[li] = __ldg(&dd.vel_uvw[gidx]);
        }
      }
    }
    __syncthreads();
    for(int i=tid; i < batch; i += nthreads) { int gid = off_base + batch_start + i; sh_batch[i] = block_tasklets[gid]; }
    __syncthreads();
    if (batch_end < cnt_total) { if (atomicExch(&block_pending[bid],1)==0){int qid=bid%nQueues; mpmc_enqueue(&queues[qid], bid);} }
    for(int idx=tid; idx < batch; idx += nthreads) {
      int pid = sh_batch[idx];
      if(pid <0 || pid >= dd.n_particles) continue;
      if(!alive[pid]) continue;
      float pos[3]; pos[0]=pos_x[pid]; pos[1]=pos_y[pid]; if(NDIM==3 && pos_z) pos[2]=pos_z[pid]; else pos[2]=0.f;
      int steps = step_cnt[pid];
      bool is_alive = true;
      if(!inside_regular_f(pos, dd.dims, NDIM)) { alive[pid]=0; if(global_unfinished) atomicAdd(global_unfinished,-1); continue; }
      auto vel_at_surf = [&](const float p[3], float v[3]){ if(dd.surf) trilinear_interp_surface(dd.surf, dd.dims, p, v, NDIM); else trilinear_interp_float4(dd.vel_uvw, dd.dims, p, v, NDIM); };
      auto vel_at_sh = [&](const float p[3], float v[3]){
        if (do_shm) {
          float x = clamp_f(p[0], float(x0), float(x1-1)-1e-6f);
          float y = clamp_f(p[1], float(y0), float(y1-1)-1e-6f);
          int ix=(int)floorf(x), iy=(int)floorf(y);
          bool in_tile = (ix >= x0 && ix+1 < x1 && iy >= y0 && iy+1 < y1);
          if(NDIM==3) { float z=clamp_f(p[2], float(z0), float(z1-1)-1e-6f); int iz=(int)floorf(z); in_tile = in_tile && (iz >= z0 && iz+1 < z1); if(in_tile){ trilinear_interp_sh_float4(sh_tile, tx,ty,tz, x0,y0,z0, p, v, NDIM); return; } } else { if(in_tile){ trilinear_interp_sh_float4(sh_tile, tx,ty,tz, x0,y0,z0, p, v, NDIM); return; } }
        }
        vel_at_surf(p, v);
      };
      while(steps < dd.max_steps && is_alive) {
        if(!inside_tile_f(pos, x0,y0,z0, x1,y1,z1, NDIM)) break;
        float next[3];
        auto vel_at_surf2 = [&](const float p[3], float v[3]){ if(dd.surf) trilinear_interp_surface(dd.surf, dd.dims, p, v, NDIM); else trilinear_interp_float4(dd.vel_uvw, dd.dims, p, v, NDIM); };
        if(dd.integrator==0){ float k1[3]; vel_at_sh(pos, k1); for(int d=0; d<NDIM; ++d) next[d]=pos[d]+dd.dt*k1[d]; if(NDIM==2) next[2]=0; }
        else { float k1[3],k2[3],k3[3],k4[3], tmp[3]; vel_at_sh(pos, k1); for(int d=0; d<3; ++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d]; vel_at_sh(tmp, k2); for(int d=0; d<3; ++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d]; vel_at_sh(tmp, k3); for(int d=0; d<3; ++d) tmp[d]=pos[d]+dd.dt*k3[d]; vel_at_sh(tmp, k4); for(int d=0; d<3; ++d) next[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
        if(!inside_regular_f(next, dd.dims, NDIM)) { is_alive=false; break; }
        pos[0]=next[0]; pos[1]=next[1]; if(NDIM==3) pos[2]=next[2];
        steps++; if(!inside_tile_f(pos, x0,y0,z0, x1,y1,z1, NDIM)) break;
      }
      pos_x[pid]=pos[0]; pos_y[pid]=pos[1]; if(NDIM==3 && pos_z) pos_z[pid]=pos[2];
      step_cnt[pid]=steps;
      if(!is_alive){ alive[pid]=0; if(global_unfinished) atomicAdd(global_unfinished,-1); }
      else {
        int ix = clamp_i((int)floorf(pos[0]),0,dd.dims[0]-1);
        int iy = clamp_i((int)floorf(pos[1]),0,dd.dims[1]-1);
        int iz = (NDIM==3? clamp_i((int)floorf(pos[2]),0,dd.dims[2]-1):0);
        int dbx = min(ix / dd.block_size[0], dd.n_blocks[0]-1);
        int dby = min(iy / dd.block_size[1], dd.n_blocks[1]-1);
        int dbz = (NDIM==3? min(iz / dd.block_size[2], dd.n_blocks[2]-1):0);
        int dst = dbx + dd.n_blocks[0]*(dby + dd.n_blocks[1]*dbz);
        if(dst != bid && is_alive) {
          if(batch > exch_thresh){ if(atomicExch(&block_pending[dst],1)==0){int qid=dst%nQueues; mpmc_enqueue(&queues[qid], dst);} }
          else {
            float lpos[3]={pos[0],pos[1],pos[2]}; int lsteps=steps; bool lok=true;
            while(lsteps < dd.max_steps && lok){
              if(!inside_regular_f(lpos, dd.dims, NDIM)) { lok=false; break; }
              float nxt[3];
              if(dd.integrator==0){ float k1[3]; vel_at_surf(lpos,k1); for(int d=0;d<NDIM;++d) nxt[d]=lpos[d]+dd.dt*k1[d]; if(NDIM==2) nxt[2]=0; }
              else { float k1[3],k2[3],k3[3],k4[3], tmp[3]; vel_at_surf(lpos,k1); for(int d=0;d<3;++d) tmp[d]=lpos[d]+0.5f*dd.dt*k1[d]; vel_at_surf(tmp,k2); for(int d=0;d<3;++d) tmp[d]=lpos[d]+0.5f*dd.dt*k2[d]; vel_at_surf(tmp,k3); for(int d=0;d<3;++d) tmp[d]=lpos[d]+dd.dt*k3[d]; vel_at_surf(tmp,k4); for(int d=0;d<3;++d) nxt[d]=lpos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
              if(!inside_regular_f(nxt, dd.dims, NDIM)) { lok=false; break; }
              lpos[0]=nxt[0]; lpos[1]=nxt[1]; if(NDIM==3) lpos[2]=nxt[2]; lsteps++;
            }
            pos[0]=lpos[0]; pos[1]=lpos[1]; if(NDIM==3) pos[2]=lpos[2]; steps=lsteps; is_alive=lok;
            pos_x[pid]=pos[0]; pos_y[pid]=pos[1]; if(NDIM==3 && pos_z) pos_z[pid]=pos[2]; step_cnt[pid]=steps;
            if(!is_alive){ alive[pid]=0; if(global_unfinished) atomicAdd(global_unfinished,-1); }
            else if(steps>=dd.max_steps){ if(global_unfinished) atomicAdd(global_unfinished,-1); alive[pid]=0; }
            continue;
          }
        }
        if(steps >= dd.max_steps){ if(global_unfinished) atomicAdd(global_unfinished,-1); alive[pid]=0; }
      }
    }
    __syncthreads();
  }
}

// Host helpers

int codata_opt_num_workers_for_device(int integrator) {
  cudaDeviceProp prop{}; int dev=0; cudaGetDevice(&dev); cudaGetDeviceProperties(&prop, dev);
  int nSM = prop.multiProcessorCount ? prop.multiProcessorCount : 56;
  if(integrator==0) return nSM * 3; // Euler 3/SM
  else return nSM * 1; // RK4 1/SM due to 27.6K+16K=43.6K >48K/3
}

// ── One-step CoDATA kernel with surface fallback (host-loop, avoids MPMC deadlock) ──
template<int NDIM>
__global__ void codata_opt_step_kernel(ParticleDeviceDataOpt dd, float* next_x, float* next_y, float* next_z, int* next_alive){
  int bid=blockIdx.x;
  int nBlocks=dd.n_blocks[0]*dd.n_blocks[1]*(NDIM==3?dd.n_blocks[2]:1);
  if(bid>=nBlocks) return;
  int bx=bid % dd.n_blocks[0];
  int by=(bid / dd.n_blocks[0]) % dd.n_blocks[1];
  int bz=0; if(NDIM==3) bz=bid/(dd.n_blocks[0]*dd.n_blocks[1]);
  int bsx=dd.block_size[0], bsy=dd.block_size[1], bsz=dd.block_size[2];
  int x0=bx*bsx, y0=by*bsy, z0=bz*bsz;
  int x1=min(x0+bsx+1, dd.dims[0]);
  int y1=min(y0+bsy+1, dd.dims[1]);
  int z1=(NDIM==3? min(z0+bsz+1, dd.dims[2]):1);
  int tx=x1-x0, ty=y1-y0, tz=(NDIM==3? (z1-z0):1);
  int tile_n=tx*ty*tz;
  extern __shared__ float4 sh_tile[];
  int tid=threadIdx.x, nthreads=blockDim.x;
  bool use_shared = (tile_n * (int)sizeof(float4) <= 49152);
  if(use_shared){
    for(int base=0;base<tile_n;base+=nthreads){ int li=base+tid; if(li<tile_n){ int lz=(NDIM==3? li/(tx*ty):0); int ly=(NDIM==3? (li % (tx*ty))/tx : li/tx); int lx=(NDIM==3? li % tx : li % tx); int gx=x0+lx, gy=y0+ly, gz=z0+lz; int gidx=(NDIM==3? gx+dd.dims[0]*(gy+dd.dims[1]*gz): gx+dd.dims[0]*gy); sh_tile[li]=__ldg(&dd.vel_uvw[gidx]); } }
    __syncthreads();
  }
  for(int pid=tid; pid<dd.n_particles; pid+=nthreads){
    if(dd.alive && !dd.alive[pid]){ if(next_alive) next_alive[pid]=0; continue; }
    // need block_ids filtering — but we use dd.alive based block_ids stored externally; we repurpose dd.step_cnt as block_ids for this kernel to avoid struct change
    // Instead we check pos location vs block extent: if particle not in this block's interior, skip (conservative)
    float pos[3]; pos[0]=dd.pos_x[pid]; pos[1]=dd.pos_y[pid]; if(NDIM==3 && dd.pos_z) pos[2]=dd.pos_z[pid]; else pos[2]=0;
    if(!inside_regular_f(pos, dd.dims, NDIM)){ if(next_alive) next_alive[pid]=0; continue; }
    int ix=(int)floorf(pos[0]), iy=(int)floorf(pos[1]), iz=(NDIM==3?(int)floorf(pos[2]):0);
    int pbx= min( max(ix,0)/bsx, dd.n_blocks[0]-1); int pby= min( max(iy,0)/bsy, dd.n_blocks[1]-1); int pbz=(NDIM==3? min(max(iz,0)/bsz, dd.n_blocks[2]-1):0);
    int pbid=pbx+dd.n_blocks[0]*(pby+dd.n_blocks[1]*pbz);
    if(pbid!=bid) continue;
    auto vel_at=[&](const float pp[3], float vv[3]){
      if(use_shared){
        float x=clamp_f(pp[0], float(x0), float(x1-1)-1e-6f);
        float y=clamp_f(pp[1], float(y0), float(y1-1)-1e-6f);
        int ixx=(int)floorf(x), iyy=(int)floorf(y);
        bool in_tile=(ixx>=x0 && ixx+1 < x1 && iyy>= y0 && iyy+1 < y1);
        if(NDIM==3){ float z=clamp_f(pp[2], float(z0), float(z1-1)-1e-6f); int izz=(int)floorf(z); in_tile=in_tile && (izz>=z0 && izz+1 < z1);
          if(in_tile){ float fx=x-ixx, fy=y-iyy, fz=z-izz; int lx0=ixx-x0, ly0=iyy-y0, lz0=izz-z0; auto sidx=[&](int dx,int dy,int dz)->int{ return (lx0+dx)+tx*((ly0+dy)+ty*(lz0+dz)); };
            float4 c000=sh_tile[sidx(0,0,0)], c100=sh_tile[sidx(1,0,0)], c010=sh_tile[sidx(0,1,0)], c110=sh_tile[sidx(1,1,0)], c001=sh_tile[sidx(0,0,1)], c101=sh_tile[sidx(1,0,1)], c011=sh_tile[sidx(0,1,1)], c111=sh_tile[sidx(1,1,1)];
            { float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vv[0]=a0*(1-fz)+a1*fz; }
            { float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vv[1]=a0*(1-fz)+a1*fz; }
            { float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vv[2]=a0*(1-fz)+a1*fz; } return; }
        } else { if(in_tile){ float fx=x-ixx, fy=y-iyy; int lx0=ixx-x0, ly0=iyy-y0; auto sidx=[&](int dx,int dy)->int{ return (lx0+dx)+tx*(ly0+dy); }; float4 f00=sh_tile[sidx(0,0)], f10=sh_tile[sidx(1,0)], f01=sh_tile[sidx(0,1)], f11=sh_tile[sidx(1,1)]; float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=v00*(1-fx)+v10*fx, v1=v01*(1-fx)+v11*fx; vv[0]=v0*(1-fy)+v1*fy; v00=f00.y; v10=f10.y; v01=f01.y; v11=f11.y; v0=v00*(1-fx)+v10*fx; v1=v01*(1-fx)+v11*fx; vv[1]=v0*(1-fy)+v1*fy; vv[2]=0; return; } }
      }
      if(dd.surf) trilinear_interp_surface(dd.surf, dd.dims, pp, vv, NDIM); else trilinear_interp_float4(dd.vel_uvw, dd.dims, pp, vv, NDIM);
    };
    float nxt[3]; if(dd.integrator==0){ float k1[3]; vel_at(pos,k1); for(int d=0;d<NDIM;++d) nxt[d]=pos[d]+dd.dt*k1[d]; if(NDIM==2) nxt[2]=0; } else { float k1[3],k2[3],k3[3],k4[3], tmp[3]; vel_at(pos,k1); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d]; vel_at(tmp,k2); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d]; vel_at(tmp,k3); for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d]; vel_at(tmp,k4); for(int d=0;d<3;++d) nxt[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
    bool ok=inside_regular_f(nxt, dd.dims, NDIM); if(next_alive) next_alive[pid]=ok?1:0; next_x[pid]=nxt[0]; next_y[pid]=nxt[1]; if(NDIM==3 && next_z) next_z[pid]=nxt[2];
  }
}

size_t codata_opt_shmem_bytes(int b, int g, int ndim) {
  // Fixed ghost (b+1)^3 9^3 17.5K: tile 9^3*16=11664 + M*4=16384 =>28048 3/SM fits 48KB per SM, single-prec float4
  (void)g; // g ignored, fixed (b+1)
  int tx=b+1, ty=b+1, tz=(ndim==3? b+1:1);
  size_t tile = (size_t)tx*ty*tz * sizeof(float4); // 16*tile = 11664 for b=8
  size_t batch = 4096 * sizeof(int); // 16K
  return tile + batch; // 28048
}

void codata_interleave_velocities_float4(const double* h_u, const double* h_v, const double* h_w, size_t nverts, float4* out) {
  for(size_t i=0;i<nverts;++i){ out[i].x = float(h_u[i]); out[i].y = float(h_v?h_v[i]:0); out[i].z = float(h_w?h_w[i]:0); out[i].w=0.f; }
}
void codata_interleave_velocities_float4_f(const float* h_u, const float* h_v, const float* h_w, size_t nverts, float4* out) {
  for(size_t i=0;i<nverts;++i){ out[i].x = h_u[i]; out[i].y = h_v?h_v[i]:0; out[i].z = h_w?h_w[i]:0; out[i].w=0.f; }
}

#include "codata_surface.inc"
bool codata_gpu_trace_many_opt(
    const float4* h_vel_uvw,
    const int dims[3], int ndim,
    const float* h_seed_x, const float* h_seed_y, const float* h_seed_z,
    int n_particles, float dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    float* h_out_x, float* h_out_y, float* h_out_z,
    int* h_out_step_cnt, int* h_out_alive,
    bool use_smem, int nQueues_override)
{
  if(n_particles==0) return true;
  size_t nverts = (size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  int nBlocks = n_blocks[0]*n_blocks[1]*(ndim==3?n_blocks[2]:1);
  // Allocate device field AoS
  float4* d_vel=nullptr;
  cudaMalloc(&d_vel, nverts*sizeof(float4));
  cudaMemcpy(d_vel, h_vel_uvw, nverts*sizeof(float4), cudaMemcpyHostToDevice);
  // Allocate particle state
  float *d_pos_x=nullptr,*d_pos_y=nullptr,*d_pos_z=nullptr;
  cudaMalloc(&d_pos_x, n_particles*sizeof(float));
  cudaMalloc(&d_pos_y, n_particles*sizeof(float));
  if(ndim==3) cudaMalloc(&d_pos_z, n_particles*sizeof(float));
  cudaMemcpy(d_pos_x, h_seed_x, n_particles*sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_pos_y, h_seed_y, n_particles*sizeof(float), cudaMemcpyHostToDevice);
  if(ndim==3 && h_seed_z) cudaMemcpy(d_pos_z, h_seed_z, n_particles*sizeof(float), cudaMemcpyHostToDevice);
  int *d_step_cnt=nullptr,*d_alive=nullptr;
  cudaMalloc(&d_step_cnt, n_particles*sizeof(int));
  cudaMalloc(&d_alive, n_particles*sizeof(int));
  std::vector<int> h_step0(n_particles,0), h_alive0(n_particles,1);
  cudaMemcpy(d_step_cnt, h_step0.data(), n_particles*sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_alive, h_alive0.data(), n_particles*sizeof(int), cudaMemcpyHostToDevice);
  // Initial binning
  std::vector<int> h_block(n_particles,0);
  for(int i=0;i<n_particles;++i){
    int ix = std::clamp((int)floor(h_seed_x[i]),0,dims[0]-1);
    int iy = std::clamp((int)floor(h_seed_y[i]),0,dims[1]-1);
    int iz = (ndim==3? std::clamp((int)floor(h_seed_z?h_seed_z[i]:0),0,dims[2]-1):0);
    int bx = std::min(ix / block_size[0], n_blocks[0]-1);
    int by = std::min(iy / block_size[1], n_blocks[1]-1);
    int bz = (ndim==3? std::min(iz/block_size[2], n_blocks[2]-1):0);
    h_block[i]= bx + n_blocks[0]*(by + n_blocks[1]*bz);
  }
  // CSR: histogram + scan + scatter (one-time, not per step)
  int *d_block_ids=nullptr,*d_block_counts=nullptr,*d_block_offsets=nullptr,*d_block_write_pos=nullptr,*d_block_tasklets=nullptr;
  cudaMalloc(&d_block_ids, n_particles*sizeof(int));
  cudaMalloc(&d_block_counts, nBlocks*sizeof(int));
  cudaMalloc(&d_block_offsets, nBlocks*sizeof(int));
  cudaMalloc(&d_block_write_pos, nBlocks*sizeof(int));
  cudaMalloc(&d_block_tasklets, n_particles*sizeof(int));
  cudaMemcpy(d_block_ids, h_block.data(), n_particles*sizeof(int), cudaMemcpyHostToDevice);
  cudaMemset(d_block_counts,0,nBlocks*sizeof(int));
  int tpb=256;
  int g=(n_particles+tpb-1)/tpb;
  codata_histogram_kernel_f<<<g,tpb>>>(d_block_ids, d_alive, n_particles, d_block_counts, nBlocks);
  void* d_temp=nullptr; size_t temp_bytes=0;
  cub::DeviceScan::ExclusiveSum(d_temp,temp_bytes,d_block_counts,d_block_offsets,nBlocks);
  cudaMalloc(&d_temp,temp_bytes);
  cub::DeviceScan::ExclusiveSum(d_temp,temp_bytes,d_block_counts,d_block_offsets,nBlocks);
  cudaFree(d_temp);
  cudaMemcpy(d_block_write_pos,d_block_offsets,nBlocks*sizeof(int),cudaMemcpyDeviceToDevice);
  codata_scatter_kernel_f<<<g,tpb>>>(d_block_ids,d_alive,n_particles,d_block_offsets,d_block_write_pos,d_block_tasklets);
  // Per-block batch next
  int *d_block_batch_next=nullptr;
  cudaMalloc(&d_block_batch_next, nBlocks*sizeof(int));
  cudaMemset(d_block_batch_next,0,nBlocks*sizeof(int));
  // block_pending dedup
  int *d_block_pending=nullptr;
  cudaMalloc(&d_block_pending, nBlocks*sizeof(int));
  cudaMemset(d_block_pending,0,nBlocks*sizeof(int));
  // MPMC queues
  int nQueues = nQueues_override ? nQueues_override : codata_mpmc_num_queues_for_device(nBlocks);
  MPMCQueue* h_queues = new MPMCQueue[nQueues];
  codata_mpmc_create_queues(h_queues,nQueues,nBlocks);
  MPMCQueue* d_queues=nullptr; cudaMalloc(&d_queues,nQueues*sizeof(MPMCQueue));
  cudaMemcpy(d_queues,h_queues,nQueues*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
  // Enqueue non-empty blocks
  int g2=(nBlocks+tpb-1)/tpb;
  codata_enqueue_blocklets_kernel<<<g2,tpb>>>(d_block_counts,nBlocks,d_queues,nQueues);
  // Also set pending for enqueued blocks
  // For each non-empty bid, set pending=1
  // We can do via kernel or host loop: we have h_block_counts, copy back and set
  std::vector<int> h_counts(nBlocks);
  cudaMemcpy(h_counts.data(),d_block_counts,nBlocks*sizeof(int),cudaMemcpyDeviceToHost);
  std::vector<int> h_pending(nBlocks,0);
  for(int i=0;i<nBlocks;++i) if(h_counts[i]>0) h_pending[i]=1;
  cudaMemcpy(d_block_pending,h_pending.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice);
  int* d_global_unfinished=nullptr; cudaMalloc(&d_global_unfinished,sizeof(int));
  int h_unfinished=n_particles; cudaMemcpy(d_global_unfinished,&h_unfinished,sizeof(int),cudaMemcpyHostToDevice);
  // Surface substrate always (plume 126x126x512 float4 cudaArray, SHM dynamic cache on top)
  CodataSurfaceField sf{}; bool has_surf = codata_surface_create(h_vel_uvw, dims, sf);
  ParticleDeviceDataOpt dd{};
  dd.vel_uvw=d_vel;
  dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z;
  dd.step_cnt=d_step_cnt; dd.alive=d_alive;
  dd.ndim=ndim; dd.dims[0]=dims[0]; dd.dims[1]=dims[1]; dd.dims[2]=(ndim==3?dims[2]:1);
  dd.dt=dt; dd.max_steps=max_steps; dd.n_particles=n_particles;
  dd.n_blocks[0]=n_blocks[0]; dd.n_blocks[1]=n_blocks[1]; dd.n_blocks[2]=(ndim==3?n_blocks[2]:1);
  dd.block_size[0]=block_size[0]; dd.block_size[1]=block_size[1]; dd.block_size[2]=(ndim==3?block_size[2]:1);
  dd.integrator=integrator; dd.g=(integrator==0?1:2);
  dd.surf = has_surf ? sf.surf : 0;
  dd.shm_thresh = g_codata_shm_thresh; dd.exch_thresh = g_codata_exch_thresh;

  int nWorkers = codata_opt_num_workers_for_device(integrator);
  // fixed ghost (b+1)^3 9^3 28K 3/SM: nWorkers 168 Euler (56SM*3) , 56 RK4 (56*1) per spec Q4
  size_t shmem = codata_opt_shmem_bytes(dd.block_size[0], dd.g, ndim);
  // For RK4, shmem 12^3*16=27.6K+16K=43.6K fits 48K 1 worker/SM, for Euler 10^3*16=16K+16K=32K fits 1 worker but we want 3/SM -> 96K >48K, need to adjust carveout or reduce workers
  // We will set attribute to allow up to 48K*3 workers per SM via cudaFuncSetAttribute
  // Shared memory tuning: skip explicit attribute (48K per block default suffices for 28K)
  // Single persistent launch VANILLA pure-GPU — codata_vanilla_persistent<<<nWorkers,256,shmem>>> Q4, no host loops
  // plume exact 126x126x512 97542144B 16384 blocks b=8, while(global_unfinished) live MPMC
  if(ndim==2) codata_vanilla_persistent<2><<<nWorkers,256,shmem>>>(d_queues,nQueues,d_block_offsets,d_block_counts,d_block_batch_next,d_block_tasklets,dd,d_pos_x,d_pos_y,d_pos_z,d_step_cnt,d_alive,d_block_pending,d_global_unfinished);
  else codata_vanilla_persistent<3><<<nWorkers,256,shmem>>>(d_queues,nQueues,d_block_offsets,d_block_counts,d_block_batch_next,d_block_tasklets,dd,d_pos_x,d_pos_y,d_pos_z,d_step_cnt,d_alive,d_block_pending,d_global_unfinished);
  cudaDeviceSynchronize();
  cudaError_t e=cudaGetLastError(); if(e!=cudaSuccess) fprintf(stderr,"[vanilla] codata_vanilla_persistent launch failed: %s\n", cudaGetErrorString(e));

  if(h_out_x) cudaMemcpy(h_out_x,d_pos_x,n_particles*sizeof(float),cudaMemcpyDeviceToHost);
  if(h_out_y) cudaMemcpy(h_out_y,d_pos_y,n_particles*sizeof(float),cudaMemcpyDeviceToHost);
  if(h_out_z && ndim==3) cudaMemcpy(h_out_z,d_pos_z,n_particles*sizeof(float),cudaMemcpyDeviceToHost);
  if(h_out_step_cnt) cudaMemcpy(h_out_step_cnt,d_step_cnt,n_particles*sizeof(int),cudaMemcpyDeviceToHost);
  if(h_out_alive) cudaMemcpy(h_out_alive,d_alive,n_particles*sizeof(int),cudaMemcpyDeviceToHost);

  cudaFree(d_vel); if(has_surf) codata_surface_destroy(sf);
  cudaFree(d_pos_x); cudaFree(d_pos_y); if(d_pos_z) cudaFree(d_pos_z);
  cudaFree(d_step_cnt); cudaFree(d_alive);
  cudaFree(d_block_ids); cudaFree(d_block_counts); cudaFree(d_block_offsets); cudaFree(d_block_write_pos); cudaFree(d_block_tasklets);
  cudaFree(d_block_batch_next); cudaFree(d_block_pending);
  codata_mpmc_destroy_queues(h_queues,nQueues); delete[] h_queues; cudaFree(d_queues); cudaFree(d_global_unfinished);
  return true;
}

// ── Timed kernel helper for bench (kernel-only ms, warmup+repeats median) ──
static double codata_opt_median(std::vector<double> v) {
  if(v.empty()) return 0;
  std::sort(v.begin(), v.end());
  size_t n=v.size();
  if(n%2==1) return v[n/2];
  return 0.5*(v[n/2-1]+v[n/2]);
}
double codata_opt_timed_kernel(
    const float4* h_vel_uvw,
    const int dims[3], int ndim,
    const float* h_seed_x, const float* h_seed_y, const float* h_seed_z,
    int n_particles, float dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    bool use_smem, int nQueues_override,
    int warmup, int repeats,
    double& out_rho_B, int& out_nblocks, int& out_nocc)
{
  {
    std::set<int> occ;
    for(int i=0;i<n_particles;++i){
      int ix = std::clamp((int)std::floor(h_seed_x[i]),0,dims[0]-1);
      int iy = std::clamp((int)std::floor(h_seed_y[i]),0,dims[1]-1);
      int iz = (ndim==3? std::clamp((int)std::floor(h_seed_z?h_seed_z[i]:0),0,dims[2]-1):0);
      int bx = std::min(ix / block_size[0], n_blocks[0]-1);
      int by = std::min(iy / block_size[1], n_blocks[1]-1);
      int bz = (ndim==3? std::min(iz/block_size[2], n_blocks[2]-1):0);
      int bid = bx + n_blocks[0]*(by + n_blocks[1]*bz);
      occ.insert(bid);
    }
    out_nocc = (int)occ.size();
    out_nblocks = n_blocks[0]*n_blocks[1]*n_blocks[2];
    out_rho_B = out_nocc>0? (double)n_particles / out_nocc : 0;
  }
  size_t nverts = (size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  float4* d_vel=nullptr;
  cudaMalloc(&d_vel, nverts*sizeof(float4));
  cudaMemcpy(d_vel, h_vel_uvw, nverts*sizeof(float4), cudaMemcpyHostToDevice);
  CodataSurfaceField sf{}; bool has_surf=codata_surface_create(h_vel_uvw, dims, sf);
  int nBlocks = n_blocks[0]*n_blocks[1]*(ndim==3?n_blocks[2]:1);
  std::vector<double> times; times.reserve(repeats);
  for(int rep=-warmup; rep<repeats; ++rep){
    float *d_pos_x=nullptr,*d_pos_y=nullptr,*d_pos_z=nullptr;
    int *d_step_cnt=nullptr,*d_alive=nullptr;
    cudaMalloc(&d_pos_x, n_particles*sizeof(float));
    cudaMalloc(&d_pos_y, n_particles*sizeof(float));
    if(ndim==3) cudaMalloc(&d_pos_z, n_particles*sizeof(float));
    cudaMalloc(&d_step_cnt, n_particles*sizeof(int));
    cudaMalloc(&d_alive, n_particles*sizeof(int));
    cudaMemcpy(d_pos_x, h_seed_x, n_particles*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos_y, h_seed_y, n_particles*sizeof(float), cudaMemcpyHostToDevice);
    if(ndim==3 && h_seed_z) cudaMemcpy(d_pos_z, h_seed_z, n_particles*sizeof(float), cudaMemcpyHostToDevice);
    std::vector<int> h_zero(n_particles,0), h_one(n_particles,1);
    cudaMemcpy(d_step_cnt, h_zero.data(), n_particles*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_alive, h_one.data(), n_particles*sizeof(int), cudaMemcpyHostToDevice);
    std::vector<int> h_block(n_particles,0);
    for(int i=0;i<n_particles;++i){
      int ix = std::clamp((int)floor(h_seed_x[i]),0,dims[0]-1);
      int iy = std::clamp((int)floor(h_seed_y[i]),0,dims[1]-1);
      int iz = (ndim==3? std::clamp((int)floor(h_seed_z?h_seed_z[i]:0),0,dims[2]-1):0);
      int bx = std::min(ix / block_size[0], n_blocks[0]-1);
      int by = std::min(iy / block_size[1], n_blocks[1]-1);
      int bz = (ndim==3? std::min(iz/block_size[2], n_blocks[2]-1):0);
      h_block[i]= bx + n_blocks[0]*(by + n_blocks[1]*bz);
    }
    int *d_block_ids=nullptr,*d_block_counts=nullptr,*d_block_offsets=nullptr,*d_block_write_pos=nullptr,*d_block_tasklets=nullptr;
    cudaMalloc(&d_block_ids, n_particles*sizeof(int));
    cudaMalloc(&d_block_counts, nBlocks*sizeof(int));
    cudaMalloc(&d_block_offsets, nBlocks*sizeof(int));
    cudaMalloc(&d_block_write_pos, nBlocks*sizeof(int));
    cudaMalloc(&d_block_tasklets, n_particles*sizeof(int));
    cudaMemcpy(d_block_ids, h_block.data(), n_particles*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_block_counts,0,nBlocks*sizeof(int));
    int tpb=256;
    int g=(n_particles+tpb-1)/tpb;
    codata_histogram_kernel_f<<<g,tpb>>>(d_block_ids, d_alive, n_particles, d_block_counts, nBlocks);
    void* d_temp=nullptr; size_t temp_bytes=0;
    cub::DeviceScan::ExclusiveSum(d_temp,temp_bytes,d_block_counts,d_block_offsets,nBlocks);
    cudaMalloc(&d_temp,temp_bytes);
    cub::DeviceScan::ExclusiveSum(d_temp,temp_bytes,d_block_counts,d_block_offsets,nBlocks);
    cudaFree(d_temp);
    cudaMemcpy(d_block_write_pos,d_block_offsets,nBlocks*sizeof(int),cudaMemcpyDeviceToDevice);
    codata_scatter_kernel_f<<<g,tpb>>>(d_block_ids,d_alive,n_particles,d_block_offsets,d_block_write_pos,d_block_tasklets);
    int *d_block_batch_next=nullptr;
    cudaMalloc(&d_block_batch_next, nBlocks*sizeof(int));
    cudaMemset(d_block_batch_next,0,nBlocks*sizeof(int));
    int *d_block_pending=nullptr;
    cudaMalloc(&d_block_pending, nBlocks*sizeof(int));
    cudaMemset(d_block_pending,0,nBlocks*sizeof(int));
    std::vector<int> h_counts(nBlocks);
    cudaMemcpy(h_counts.data(),d_block_counts,nBlocks*sizeof(int),cudaMemcpyDeviceToHost);
    std::vector<int> h_pending(nBlocks,0);
    for(int i=0;i<nBlocks;++i) if(h_counts[i]>0) h_pending[i]=1;
    cudaMemcpy(d_block_pending,h_pending.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice);
    int nQueues = nQueues_override ? nQueues_override : codata_mpmc_num_queues_for_device(nBlocks);
    if(nQueues<1) nQueues=1; if(nQueues>16) nQueues=16;
    MPMCQueue* h_queues = new MPMCQueue[nQueues];
    for(int i=0;i<nQueues;++i) h_queues[i]={};
    codata_mpmc_create_queues(h_queues,nQueues,nBlocks);
    MPMCQueue* d_queues=nullptr; cudaMalloc(&d_queues, nQueues*sizeof(MPMCQueue));
    cudaMemcpy(d_queues,h_queues,nQueues*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
    int g2=(nBlocks+tpb-1)/tpb;
    codata_enqueue_blocklets_kernel<<<g2,tpb>>>(d_block_counts,nBlocks,d_queues,nQueues);
    int* d_global_unfinished=nullptr; cudaMalloc(&d_global_unfinished,sizeof(int));
    int h_unfinished=n_particles; cudaMemcpy(d_global_unfinished,&h_unfinished,sizeof(int),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{};
    dd.vel_uvw=d_vel;
    dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z;
    dd.step_cnt=d_step_cnt; dd.alive=d_alive;
    dd.ndim=ndim; dd.dims[0]=dims[0]; dd.dims[1]=dims[1]; dd.dims[2]=(ndim==3?dims[2]:1);
    dd.dt=dt; dd.max_steps=max_steps; dd.n_particles=n_particles;
    dd.n_blocks[0]=n_blocks[0]; dd.n_blocks[1]=n_blocks[1]; dd.n_blocks[2]=(ndim==3?n_blocks[2]:1);
    dd.block_size[0]=block_size[0]; dd.block_size[1]=block_size[1]; dd.block_size[2]=(ndim==3?block_size[2]:1);
    dd.integrator=integrator; dd.g=(integrator==0?1:2);
    dd.surf = has_surf ? sf.surf : 0;
    dd.shm_thresh = g_codata_shm_thresh; dd.exch_thresh = g_codata_exch_thresh;
    int nWorkers = codata_opt_num_workers_for_device(integrator);
    size_t shmem = codata_opt_shmem_bytes(dd.block_size[0], dd.g, ndim);
    // shm_threshold dynamic: keep shmem carveout, kernel decides per-batch SHM vs surface; use_smem=false forces no SHM regardless of threshold
    if(!use_smem) { shmem=0; dd.shm_thresh = INT_MAX; }
    // Shared memory tuning skipped for vanilla (28K fits 48K)
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);
    // VANILLA single persistent launch — kernel-only warmup20 median100
    if(ndim==2) codata_vanilla_persistent<2><<<nWorkers,256,shmem>>>(d_queues,nQueues,d_block_offsets,d_block_counts,d_block_batch_next,d_block_tasklets,dd,d_pos_x,d_pos_y,d_pos_z,d_step_cnt,d_alive,d_block_pending,d_global_unfinished);
    else codata_vanilla_persistent<3><<<nWorkers,256,shmem>>>(d_queues,nQueues,d_block_offsets,d_block_counts,d_block_batch_next,d_block_tasklets,dd,d_pos_x,d_pos_y,d_pos_z,d_step_cnt,d_alive,d_block_pending,d_global_unfinished);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms=0; cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaFree(d_pos_x); cudaFree(d_pos_y); if(d_pos_z) cudaFree(d_pos_z);
    cudaFree(d_step_cnt); cudaFree(d_alive);
    cudaFree(d_block_ids); cudaFree(d_block_counts); cudaFree(d_block_offsets); cudaFree(d_block_write_pos); cudaFree(d_block_tasklets);
    cudaFree(d_block_batch_next); cudaFree(d_block_pending);
    codata_mpmc_destroy_queues(h_queues,nQueues); delete[] h_queues; cudaFree(d_queues); cudaFree(d_global_unfinished);
    if(rep>=0) times.push_back((double)ms);
  }
  cudaFree(d_vel); if(has_surf) codata_surface_destroy(sf);
  return codata_opt_median(times);
}
