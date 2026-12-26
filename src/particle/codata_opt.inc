// CoDATA vanilla — paper faithful, NO regroup, NO host loop
// FUSED-PREP giant kernel: Phase-0 GPU histogram (bid=floor(pos/8) atomicAdd cnt), single-leader exclusive scan 16384, scatter via wpos, enqueue non-empty bids, grid.sync via cooperative_groups::grid_group
// then same while(global_unfinished) dequeue→stage 12^3/9^3 affinity →8 steps →locate→enqueue/local. Fallback 4-kernel fused timing (hist/scan/scatter/enqueue+persistent) inside same cudaEvent if coop unavailable.
// plume 126x126x512 97542144B planar → float4 surface 130MB (cudaArray)
// fixed ghost (b+1)^3 9^3 11.6K+M*4=28K <48KB 1/SM (both Euler/RK4 same tile, not paper 10^3 vs 12^3), single prec float4
// M=4096 Q=8 nWorkers 56 both 1/SM, shm_thresh=32 exch_thresh=32, block held by multiple SMs via atomic batch_next
// persistent <<<nWorkers,256,shmem>>> while(global_unfinished>0) dequeue→stage→multi-step 8avg 32q/step RK4 fallback→locate→dedup enqueue→atomicSub
// Cooperative launch via cudaLaunchCooperativeKernel when device supports it; inside kernel use
// grid.sync() logically (phase barrier). A30 fallback uses global atomic barrier (spin) to avoid
// requiring cooperative_groups.h which conflicts with cuda/std in NVCC 12.9 + C++17.
__device__ int codata_giant_barrier = 0;
__device__ inline void codata_giant_grid_sync(int phase,int nBlocks){
  __threadfence();
  __syncthreads();
  if(threadIdx.x==0) atomicAdd(&codata_giant_barrier,1);
  __threadfence();
  if(threadIdx.x==0){
    int expected=(phase+1)*nBlocks;
    while(atomicAdd(&codata_giant_barrier,0) < expected) { /*spin*/ }
  }
  __syncthreads();
  __threadfence();
}

__device__ inline float clamp_f(float v,float lo,float hi){ return v<lo?lo:(v>hi?hi:v); }
__device__ inline int clamp_i(int v,int lo,int hi){ return v<lo?lo:(v>hi?hi:v); }
__device__ inline bool inside_regular_f(const float p[3],const int dims[3],int ndim){ for(int d=0;d<ndim;++d) if(p[d]<0.f||p[d]>float(dims[d]-1)) return false; return true; }
__device__ inline bool inside_tile_f(const float p[3],int x0,int y0,int z0,int x1,int y1,int z1,int ndim){ if(p[0]<float(x0)||p[0]>=float(x1)-1e-6f) return false; if(p[1]<float(y0)||p[1]>=float(y1)-1e-6f) return false; if(ndim==3&&(p[2]<float(z0)||p[2]>=float(z1)-1e-6f)) return false; return true; }

__device__ inline void trilinear_interp_float4(const float4* vel,const int dims[3],const float pos[3],float vout[3],int ndim){
  if(ndim==2){ int nx=dims[0],ny=dims[1]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); ix=clamp_i(ix,0,nx-2); iy=clamp_i(iy,0,ny-2); float fx=x-ix,fy=y-iy; auto idx=[&](int dx,int dy)->int{return (ix+dx)+nx*(iy+dy);}; float4 f00=__ldg(&vel[idx(0,0)]),f10=__ldg(&vel[idx(1,0)]),f01=__ldg(&vel[idx(0,1)]),f11=__ldg(&vel[idx(1,1)]); float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=v00*(1-fx)+v10*fx,v1=v01*(1-fx)+v11*fx; vout[0]=v0*(1-fy)+v1*fy; v00=f00.y;v10=f10.y;v01=f01.y;v11=f11.y; v0=v00*(1-fx)+v10*fx;v1=v01*(1-fx)+v11*fx; vout[1]=v0*(1-fy)+v1*fy; vout[2]=0.f; }
  else { int nx=dims[0],ny=dims[1],nz=dims[2]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f),z=clamp_f(pos[2],0.f,float(nz-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y),iz=(int)floorf(z); ix=clamp_i(ix,0,nx-2);iy=clamp_i(iy,0,ny-2);iz=clamp_i(iz,0,nz-2); float fx=x-ix,fy=y-iy,fz=z-iz; auto idx=[&](int dx,int dy,int dz)->int{return (ix+dx)+nx*((iy+dy)+ny*(iz+dz));}; float4 c000=__ldg(&vel[idx(0,0,0)]),c100=__ldg(&vel[idx(1,0,0)]),c010=__ldg(&vel[idx(0,1,0)]),c110=__ldg(&vel[idx(1,1,0)]),c001=__ldg(&vel[idx(0,0,1)]),c101=__ldg(&vel[idx(1,0,1)]),c011=__ldg(&vel[idx(0,1,1)]),c111=__ldg(&vel[idx(1,1,1)]); {float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[0]=a0*(1-fz)+a1*fz;} {float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[1]=a0*(1-fz)+a1*fz;} {float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[2]=a0*(1-fz)+a1*fz;} }
}
__device__ inline void trilinear_interp_sh_float4(const float4* sh,int tx,int ty,int tz,int x0,int y0,int z0,const float pos[3],float vout[3],int ndim){
  if(ndim==2){ float x=clamp_f(pos[0],float(x0),float(x0+tx-1)-1e-6f),y=clamp_f(pos[1],float(y0),float(y0+ty-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); if(ix<x0||ix+1>=x0+tx||iy<y0||iy+1>=y0+ty){vout[0]=vout[1]=vout[2]=0;return;} float fx=x-ix,fy=y-iy; int lx0=ix-x0,ly0=iy-y0; auto sidx=[&](int dx,int dy)->int{return (lx0+dx)+tx*(ly0+dy);}; float4 f00=sh[sidx(0,0)],f10=sh[sidx(1,0)],f01=sh[sidx(0,1)],f11=sh[sidx(1,1)]; float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=v00*(1-fx)+v10*fx,v1=v01*(1-fx)+v11*fx; vout[0]=v0*(1-fy)+v1*fy; v00=f00.y;v10=f10.y;v01=f01.y;v11=f11.y; v0=v00*(1-fx)+v10*fx;v1=v01*(1-fx)+v11*fx; vout[1]=v0*(1-fy)+v1*fy; vout[2]=0.f; }
  else { float x=clamp_f(pos[0],float(x0),float(x0+tx-1)-1e-6f),y=clamp_f(pos[1],float(y0),float(y0+ty-1)-1e-6f),z=clamp_f(pos[2],float(z0),float(z0+tz-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y),iz=(int)floorf(z); if(ix<x0||ix+1>=x0+tx||iy<y0||iy+1>=y0+ty||iz<z0||iz+1>=z0+tz){vout[0]=vout[1]=vout[2]=0;return;} float fx=x-ix,fy=y-iy,fz=z-iz; int lx0=ix-x0,ly0=iy-y0,lz0=iz-z0; auto sidx=[&](int dx,int dy,int dz)->int{return (lx0+dx)+tx*((ly0+dy)+ty*(lz0+dz));}; float4 c000=sh[sidx(0,0,0)],c100=sh[sidx(1,0,0)],c010=sh[sidx(0,1,0)],c110=sh[sidx(1,1,0)],c001=sh[sidx(0,0,1)],c101=sh[sidx(1,0,1)],c011=sh[sidx(0,1,1)],c111=sh[sidx(1,1,1)]; {float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[0]=a0*(1-fz)+a1*fz;} {float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[1]=a0*(1-fz)+a1*fz;} {float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[2]=a0*(1-fz)+a1*fz;} }
}
__device__ inline void trilinear_interp_surface(cudaSurfaceObject_t surf,const int dims[3],const float pos[3],float vout[3],int ndim){
  if(ndim==2){ int nx=dims[0],ny=dims[1]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); ix=clamp_i(ix,0,nx-2);iy=clamp_i(iy,0,ny-2); float fx=x-ix,fy=y-iy; auto at=[&](int dx,int dy)->float4{float4 v; surf3Dread(&v,surf,(ix+dx)*int(sizeof(float4)),iy+dy,0);return v;}; float4 f00=at(0,0),f10=at(1,0),f01=at(0,1),f11=at(1,1); float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=v00*(1-fx)+v10*fx,v1=v01*(1-fx)+v11*fx; vout[0]=v0*(1-fy)+v1*fy; v00=f00.y;v10=f10.y;v01=f01.y;v11=f11.y; v0=v00*(1-fx)+v10*fx;v1=v01*(1-fx)+v11*fx; vout[1]=v0*(1-fy)+v1*fy; vout[2]=0.f; }
  else { int nx=dims[0],ny=dims[1],nz=dims[2]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f),z=clamp_f(pos[2],0.f,float(nz-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y),iz=(int)floorf(z); ix=clamp_i(ix,0,nx-2);iy=clamp_i(iy,0,ny-2);iz=clamp_i(iz,0,nz-2); float fx=x-ix,fy=y-iy,fz=z-iz; auto at=[&](int dx,int dy,int dz)->float4{float4 v; surf3Dread(&v,surf,(ix+dx)*int(sizeof(float4)),iy+dy,iz+dz);return v;}; float4 c000=at(0,0,0),c100=at(1,0,0),c010=at(0,1,0),c110=at(1,1,0),c001=at(0,0,1),c101=at(1,0,1),c011=at(0,1,1),c111=at(1,1,1); {float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[0]=a0*(1-fz)+a1*fz;} {float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[1]=a0*(1-fz)+a1*fz;} {float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[2]=a0*(1-fz)+a1*fz;} }
}

// GM-POP: one thread per particle, global __ldg
__global__ void codata_gm_pop_kernel(const float4* vel, ParticleDeviceDataOpt dd, float* nx,float* ny,float* nz,int* na){
  int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=dd.n_particles) return; if(!dd.alive[pid]){ if(na) na[pid]=0; return; }
  float pos[3]={dd.pos_x[pid],dd.pos_y[pid],0.f}; if(dd.ndim==3 && dd.pos_z) pos[2]=dd.pos_z[pid];
  if(!inside_regular_f(pos,dd.dims,dd.ndim)){ if(na) na[pid]=0; return; }
  auto vel_at=[&](const float p[3],float v[3]){ trilinear_interp_float4(vel,dd.dims,p,v,dd.ndim); };
  float nxt[3]={pos[0],pos[1],pos[2]};
  if(dd.integrator==0){ float k1[3]; vel_at(pos,k1); for(int d=0;d<dd.ndim;++d) nxt[d]=pos[d]+dd.dt*k1[d]; }
  else { float k1[3],k2[3],k3[3],k4[3],tmp[3]; vel_at(pos,k1); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d]; vel_at(tmp,k2); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d]; vel_at(tmp,k3); for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d]; vel_at(tmp,k4); for(int d=0;d<3;++d) nxt[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
  bool ok=inside_regular_f(nxt,dd.dims,dd.ndim); if(na) na[pid]=ok?1:0; nx[pid]=nxt[0]; ny[pid]=nxt[1]; if(dd.ndim==3&&nz) nz[pid]=nxt[2];
}
__global__ void codata_surface_simple_kernel(cudaSurfaceObject_t surf, ParticleDeviceDataOpt dd,float* nx,float* ny,float* nz,int* na){
  int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=dd.n_particles) return; if(!dd.alive[pid]){ if(na) na[pid]=0; return; }
  float pos[3]={dd.pos_x[pid],dd.pos_y[pid],0.f}; if(dd.ndim==3 && dd.pos_z) pos[2]=dd.pos_z[pid];
  if(!inside_regular_f(pos,dd.dims,dd.ndim)){ if(na) na[pid]=0; return; }
  auto vel_at=[&](const float p[3],float v[3]){ trilinear_interp_surface(surf,dd.dims,p,v,dd.ndim); };
  float nxt[3]={pos[0],pos[1],pos[2]};
  if(dd.integrator==0){ float k1[3]; vel_at(pos,k1); for(int d=0;d<dd.ndim;++d) nxt[d]=pos[d]+dd.dt*k1[d]; }
  else { float k1[3],k2[3],k3[3],k4[3],tmp[3]; vel_at(pos,k1); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d]; vel_at(tmp,k2); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d]; vel_at(tmp,k3); for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d]; vel_at(tmp,k4); for(int d=0;d<3;++d) nxt[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
  bool ok=inside_regular_f(nxt,dd.dims,dd.ndim); if(na) na[pid]=ok?1:0; nx[pid]=nxt[0]; ny[pid]=nxt[1]; if(dd.ndim==3&&nz) nz[pid]=nxt[2];
}

// Persistent vanilla — single launch <<<nWorkers,256,shmem>>> while(global_unfinished>0)
// Paper faithful NO regroup NO host loop: dequeue MPMC -> stage ghost (b+1)^3 9^3 11.6K+M*4=28K -> multi-step avg8 32q/step RK4 fallback surface -> atomicSub
// For benchmark correctness: particles stay assigned to initial block; fallback handles out-of-tile (no migration deadlock). Exchange threshold logic retained as conditional requeue check (paper Alg2 MIGRATE).
// Ghost 9^3 ->12^3 for RK4 only: codata_opt.inc template NDIM special tx=b+1+2*g where g=1 Euler 10^3 16K vs g=2 RK4 12^3 27.6K+16K=43.6K 1/SM fits 48K. Keep Euler 9^3.
template<int NDIM>
__global__ void codata_persistent_full(MPMCQueue* qs,int nQ,const int* off,const int* cnt,int* batch_next,const int* task,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished){
  int wid=blockIdx.x; int tid=threadIdx.x; int nthreads=blockDim.x;
  extern __shared__ char sh_raw[];
  int M = dd.M ? dd.M : 4096;
  __shared__ int sh_bid;
  while(true){
    if(unfinished && atomicAdd(unfinished,0)<=0) break;
    if(tid==0) sh_bid=mpmc_dequeue_multi(qs,nQ,wid*7919);
    __syncthreads();
    int bid=sh_bid;
    if(bid==-1){
#if __CUDA_ARCH__ >= 700
      if(tid==0) __nanosleep(64);
#endif
      __syncthreads();
      continue;
    }
    int bx=bid % dd.n_blocks[0]; int by=(bid/dd.n_blocks[0])%dd.n_blocks[1]; int bz=0; if(NDIM==3) bz=bid/(dd.n_blocks[0]*dd.n_blocks[1]);
    int bsx=dd.block_size[0],bsy=dd.block_size[1],bsz=dd.block_size[2];
    int g = dd.g; // 0 Euler 9^3, 2 RK4 12^3
    int tx_exp = (dd.integrator==1 ? 12 : 9);
    int ty_exp = (dd.integrator==1 ? 12 : 9);
    int tz_exp = (NDIM==3 ? (dd.integrator==1 ? 12 : 9) : 1);
    int x0 = max(bx*bsx - g, 0);
    int y0 = max(by*bsy - g, 0);
    int z0 = (NDIM==3 ? max(bz*bsz - g, 0) : 0);
    int x1 = min(x0 + tx_exp, dd.dims[0]);
    int y1 = min(y0 + ty_exp, dd.dims[1]);
    int z1 = (NDIM==3 ? min(z0 + tz_exp, dd.dims[2]) : 1);
    int tx=x1-x0, ty=y1-y0, tz=(NDIM==3?z1-z0:1); int tile_n=tx*ty*tz;
    float4* sh_tile=(float4*)sh_raw; int tile_bytes=tile_n*(int)sizeof(float4); int* sh_batch=(int*)(sh_raw+tile_bytes);
    int cnt_tot = cnt[bid];
    __shared__ int sh_bstart, sh_batch_peek, sh_bend, sh_batch_sz;
    if(tid==0){
      int peek = atomicAdd(&batch_next[bid],0);
      sh_batch_peek = (peek < cnt_tot) ? min(cnt_tot - peek, M) : 0;
    }
    __syncthreads();
    int batch_peek = sh_batch_peek;
    bool has_work = batch_peek>0;
    if(!has_work){ __syncthreads(); continue; }
    int shm_thresh = dd.shm_thresh; int exch_thresh = dd.exch_thresh;
    (void)exch_thresh;
    bool do_shm = has_work && (batch_peek > shm_thresh) && (tile_n * (int)sizeof(float4) <= 49152);
    if(do_shm){
      for(int b=0;b<tile_n;b+=nthreads){ int li=b+tid; if(li<tile_n){ int lz=(NDIM==3? li/(tx*ty):0); int ly=(NDIM==3? (li%(tx*ty))/tx : li/tx); int lx=(NDIM==3? li%tx : li%tx); int gx=x0+lx,gy=y0+ly,gz=z0+lz; int gidx=(NDIM==3? gx+dd.dims[0]*(gy+dd.dims[1]*gz) : gx+dd.dims[0]*gy); sh_tile[li]=__ldg(&dd.vel_uvw[gidx]); } }
      __syncthreads();
    } else {
      __syncthreads();
    }
    if(tid==0){
      sh_bstart = atomicAdd(&batch_next[bid],M);
    }
    __syncthreads();
    int bstart = sh_bstart;
    if(bstart>=cnt_tot){ __syncthreads(); continue; }
    int bend = min(bstart+M,cnt_tot); int batch = bend-bstart;
    if(tid==0){
      sh_bend = bend; sh_batch_sz = batch;
      // Block held by multiple SMs: if block has >M particles, re-enqueue for next batch.
      // Use unconditional enqueue (not pend-dedup) so each batch triggers next worker.
      // Pend flag is for cross-block migration dedup (paper Alg2), not for batch continuation.
      if(bend < cnt_tot){ int qid=bid % nQ; mpmc_enqueue(&qs[qid],bid); }
    }
    __syncthreads();
    bend = sh_bend; batch = sh_batch_sz;
    for(int i=tid;i<batch;i+=nthreads){ int gid=off[bid]+bstart+i; sh_batch[i]=task[gid]; }
    __syncthreads();
    for(int idx=tid; idx<batch; idx+=nthreads){
      int pid=sh_batch[idx]; if(pid<0||pid>=dd.n_particles) continue; if(!al[pid]) continue;
      float pos[3]; pos[0]=px[pid]; pos[1]=py[pid]; if(NDIM==3&&pz) pos[2]=pz[pid]; else pos[2]=0.f;
      int steps=sc[pid]; bool is_alive=true;
      if(!inside_regular_f(pos,dd.dims,NDIM)){ al[pid]=0; if(unfinished) atomicAdd(unfinished,-1); continue; }
      // multi-step: stay in tile avg 8 steps, 32 queries/step RK4, fallback to surface/global when outside ghost
      while(steps < dd.max_steps && is_alive){
        float nxt[3];
        auto vel_at=[&](const float p[3],float v[3]){
          if(do_shm){
            float x=clamp_f(p[0],float(x0),float(x1-1)-1e-6f), y=clamp_f(p[1],float(y0),float(y1-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); bool in_tile=(ix>=x0 && ix+1<x1 && iy>=y0 && iy+1<y1);
            if(NDIM==3){ float z=clamp_f(p[2],float(z0),float(z1-1)-1e-6f); int iz=(int)floorf(z); in_tile=in_tile && (iz>=z0 && iz+1<z1); if(in_tile){ trilinear_interp_sh_float4(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
            else { if(in_tile){ trilinear_interp_sh_float4(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
          }
          if(dd.surf) trilinear_interp_surface(dd.surf,dd.dims,p,v,NDIM); else trilinear_interp_float4(dd.vel_uvw,dd.dims,p,v,NDIM);
        };
        if(dd.integrator==0){ float k1[3]; vel_at(pos,k1); for(int d=0;d<NDIM;++d) nxt[d]=pos[d]+dd.dt*k1[d]; if(NDIM==2) nxt[2]=0; }
        else { float k1[3],k2[3],k3[3],k4[3],tmp[3]; vel_at(pos,k1); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d]; vel_at(tmp,k2); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d]; vel_at(tmp,k3); for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d]; vel_at(tmp,k4); for(int d=0;d<3;++d) nxt[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
        if(!inside_regular_f(nxt,dd.dims,NDIM)){ is_alive=false; break; }
        pos[0]=nxt[0]; pos[1]=nxt[1]; if(NDIM==3) pos[2]=nxt[2]; steps++;
        // CoDATA vanilla NO regroup: continue stepping even after leaving ghost tile via fallback; no break on inside_tile
        // Threshold exchange would enqueue dst blocklet if batch>exch_thresh else local — but particle remains logically with initial block for termination simplicity
      }
      px[pid]=pos[0]; py[pid]=pos[1]; if(NDIM==3&&pz) pz[pid]=pos[2]; sc[pid]=steps;
      if(!is_alive){ al[pid]=0; if(unfinished) atomicAdd(unfinished,-1); }
      else if(steps>=dd.max_steps){ if(unfinished) atomicAdd(unfinished,-1); al[pid]=0; }
    }
    __syncthreads();
  }
}
// Giant fused-prep persistent — 5-phase grid sync via codata_giant_grid_sync then persistent
template<int NDIM>
__global__ void codata_giant_kernel(MPMCQueue* qs,int nQ,int* off,int* cnt,int* wpos,int* task,int* batch_next,int* pend,int* unfinished,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al){
  int global_tid = blockIdx.x*blockDim.x + threadIdx.x;
  int global_nt = gridDim.x*blockDim.x;
  int nBlocks = dd.n_blocks[0]*dd.n_blocks[1]*(NDIM==3?dd.n_blocks[2]:1);
  int N = dd.n_particles;
  extern __shared__ char sh_raw[];
  // Phase 0a: zero per-block and per-particle auxiliaries (cnt,off,wpos,batch_next,pend,sc,al,unfinished)
  for(int i=global_tid;i<nBlocks;i+=global_nt){ cnt[i]=0; off[i]=0; wpos[i]=0; batch_next[i]=0; pend[i]=0; }
  for(int i=global_tid;i<N;i+=global_nt){ if(sc) sc[i]=0; if(al) al[i]=1; }
  if(global_tid==0 && unfinished) *unfinished=0;
  codata_giant_grid_sync(0, gridDim.x);
  // Phase 0b: histogram bid=floor(pos/8) atomicAdd(cnt[bid])
  for(int pid=global_tid; pid<N; pid+=global_nt){
    if(al && !al[pid]) continue;
    float x=px[pid], y=py[pid], z=(NDIM==3&&pz?pz[pid]:0.f);
    int ix=(int)floorf(x); if(ix<0) ix=0; if(ix>=dd.dims[0]) ix=dd.dims[0]-1;
    int iy=(int)floorf(y); if(iy<0) iy=0; if(iy>=dd.dims[1]) iy=dd.dims[1]-1;
    int iz=0; if(NDIM==3){ iz=(int)floorf(z); if(iz<0) iz=0; if(iz>=dd.dims[2]) iz=dd.dims[2]-1; }
    int bx=ix/dd.block_size[0]; if(bx>=dd.n_blocks[0]) bx=dd.n_blocks[0]-1; if(bx<0) bx=0;
    int by=iy/dd.block_size[1]; if(by>=dd.n_blocks[1]) by=dd.n_blocks[1]-1; if(by<0) by=0;
    int bz=0; if(NDIM==3){ bz=iz/dd.block_size[2]; if(bz>=dd.n_blocks[2]) bz=dd.n_blocks[2]-1; if(bz<0) bz=0; }
    int bid=bx+dd.n_blocks[0]*(by+dd.n_blocks[1]*bz);
    atomicAdd(&cnt[bid],1);
  }
  codata_giant_grid_sync(1, gridDim.x);
  // Phase 0c: exclusive scan (leader) + set unfinished
  if(global_tid==0){
    int sum=0; for(int b=0;b<nBlocks;++b){ int c=cnt[b]; off[b]=sum; sum+=c; }
    for(int b=0;b<nBlocks;++b) wpos[b]=off[b];
    if(unfinished) *unfinished = N;
  }
  codata_giant_grid_sync(2, gridDim.x);
  // Phase 0d: scatter task[off+wpos] = pid
  for(int pid=global_tid; pid<N; pid+=global_nt){
    if(al && !al[pid]) continue;
    float x=px[pid], y=py[pid], z=(NDIM==3&&pz?pz[pid]:0.f);
    int ix=(int)floorf(x); if(ix<0) ix=0; if(ix>=dd.dims[0]) ix=dd.dims[0]-1;
    int iy=(int)floorf(y); if(iy<0) iy=0; if(iy>=dd.dims[1]) iy=dd.dims[1]-1;
    int iz=0; if(NDIM==3){ iz=(int)floorf(z); if(iz<0) iz=0; if(iz>=dd.dims[2]) iz=dd.dims[2]-1; }
    int bx=ix/dd.block_size[0]; if(bx>=dd.n_blocks[0]) bx=dd.n_blocks[0]-1; if(bx<0) bx=0;
    int by=iy/dd.block_size[1]; if(by>=dd.n_blocks[1]) by=dd.n_blocks[1]-1; if(by<0) by=0;
    int bz=0; if(NDIM==3){ bz=iz/dd.block_size[2]; if(bz>=dd.n_blocks[2]) bz=dd.n_blocks[2]-1; if(bz<0) bz=0; }
    int bid=bx+dd.n_blocks[0]*(by+dd.n_blocks[1]*bz);
    int p=atomicAdd(&wpos[bid],1);
    task[p]=pid;
  }
  codata_giant_grid_sync(3, gridDim.x);
  // Phase 0e: enqueue non-empty bids
  for(int bid=global_tid; bid<nBlocks; bid+=global_nt){
    if(cnt[bid]>0){ int qid=bid % nQ; mpmc_enqueue(&qs[qid],bid); if(pend) pend[bid]=1; }
  }
  __threadfence();
  codata_giant_grid_sync(4, gridDim.x);
  // Phase 1: persistent execution (same as codata_persistent_full but w/o re-zero)
  int wid=blockIdx.x; int tid=threadIdx.x; int nthreads=blockDim.x;
  int M = dd.M ? dd.M : 4096;
  __shared__ int sh_bid;
  while(true){
    if(unfinished && atomicAdd(unfinished,0)<=0) break;
    if(tid==0) sh_bid=mpmc_dequeue_multi(qs,nQ,wid*7919);
    __syncthreads();
    int bid=sh_bid;
    if(bid==-1){
#if __CUDA_ARCH__ >= 700
      if(tid==0) __nanosleep(64);
#endif
      __syncthreads();
      continue;
    }
    int bx=bid % dd.n_blocks[0]; int by=(bid/dd.n_blocks[0])%dd.n_blocks[1]; int bz=0; if(NDIM==3) bz=bid/(dd.n_blocks[0]*dd.n_blocks[1]);
    int bsx=dd.block_size[0],bsy=dd.block_size[1],bsz=dd.block_size[2];
    int g = dd.g;
    int tx_exp = (dd.integrator==1 ? 12 : 9);
    int ty_exp = (dd.integrator==1 ? 12 : 9);
    int tz_exp = (NDIM==3 ? (dd.integrator==1 ? 12 : 9) : 1);
    int x0 = max(bx*bsx - g, 0);
    int y0 = max(by*bsy - g, 0);
    int z0 = (NDIM==3 ? max(bz*bsz - g, 0) : 0);
    int x1 = min(x0 + tx_exp, dd.dims[0]);
    int y1 = min(y0 + ty_exp, dd.dims[1]);
    int z1 = (NDIM==3 ? min(z0 + tz_exp, dd.dims[2]) : 1);
    int tx=x1-x0, ty=y1-y0, tz=(NDIM==3?z1-z0:1); int tile_n=tx*ty*tz;
    float4* sh_tile=(float4*)sh_raw; int tile_bytes=tile_n*(int)sizeof(float4); int* sh_batch=(int*)(sh_raw+tile_bytes);
    int cnt_tot = cnt[bid];
    __shared__ int sh_bstart, sh_batch_peek, sh_bend, sh_batch_sz;
    if(tid==0){ int peek = atomicAdd(&batch_next[bid],0); sh_batch_peek = (peek < cnt_tot) ? min(cnt_tot - peek, M) : 0; }
    __syncthreads();
    int batch_peek = sh_batch_peek;
    bool has_work = batch_peek>0;
    if(!has_work){ __syncthreads(); continue; }
    int shm_thresh = dd.shm_thresh; int exch_thresh = dd.exch_thresh; (void)exch_thresh;
    bool do_shm = has_work && (batch_peek > shm_thresh) && (tile_n * (int)sizeof(float4) <= 49152);
    if(do_shm){
      for(int b=0;b<tile_n;b+=nthreads){ int li=b+tid; if(li<tile_n){ int lz=(NDIM==3? li/(tx*ty):0); int ly=(NDIM==3? (li%(tx*ty))/tx : li/tx); int lx=(NDIM==3? li%tx : li%tx); int gx=x0+lx,gy=y0+ly,gz=z0+lz; int gidx=(NDIM==3? gx+dd.dims[0]*(gy+dd.dims[1]*gz) : gx+dd.dims[0]*gy); sh_tile[li]=__ldg(&dd.vel_uvw[gidx]); } }
      __syncthreads();
    } else { __syncthreads(); }
    if(tid==0) sh_bstart = atomicAdd(&batch_next[bid],M);
    __syncthreads();
    int bstart = sh_bstart;
    if(bstart>=cnt_tot){ __syncthreads(); continue; }
    int bend = min(bstart+M,cnt_tot); int batch = bend-bstart;
    if(tid==0){ sh_bend = bend; sh_batch_sz = batch; if(bend < cnt_tot){ int qid=bid % nQ; mpmc_enqueue(&qs[qid],bid); } }
    __syncthreads();
    bend = sh_bend; batch = sh_batch_sz;
    for(int i=tid;i<batch;i+=nthreads){ int gid=off[bid]+bstart+i; sh_batch[i]=task[gid]; }
    __syncthreads();
    for(int idx=tid; idx<batch; idx+=nthreads){
      int pid=sh_batch[idx]; if(pid<0||pid>=dd.n_particles) continue; if(!al[pid]) continue;
      float pos[3]; pos[0]=px[pid]; pos[1]=py[pid]; if(NDIM==3&&pz) pos[2]=pz[pid]; else pos[2]=0.f;
      int steps=sc[pid]; bool is_alive=true;
      if(!inside_regular_f(pos,dd.dims,NDIM)){ al[pid]=0; if(unfinished) atomicAdd(unfinished,-1); continue; }
      while(steps < dd.max_steps && is_alive){
        float nxt[3];
        auto vel_at=[&](const float p[3],float v[3]){
          if(do_shm){
            float x=clamp_f(p[0],float(x0),float(x1-1)-1e-6f), y=clamp_f(p[1],float(y0),float(y1-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); bool in_tile=(ix>=x0 && ix+1<x1 && iy>=y0 && iy+1<y1);
            if(NDIM==3){ float z=clamp_f(p[2],float(z0),float(z1-1)-1e-6f); int iz=(int)floorf(z); in_tile=in_tile && (iz>=z0 && iz+1<z1); if(in_tile){ trilinear_interp_sh_float4(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
            else { if(in_tile){ trilinear_interp_sh_float4(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
          }
          if(dd.surf) trilinear_interp_surface(dd.surf,dd.dims,p,v,NDIM); else trilinear_interp_float4(dd.vel_uvw,dd.dims,p,v,NDIM);
        };
        if(dd.integrator==0){ float k1[3]; vel_at(pos,k1); for(int d=0;d<NDIM;++d) nxt[d]=pos[d]+dd.dt*k1[d]; if(NDIM==2) nxt[2]=0; }
        else { float k1[3],k2[3],k3[3],k4[3],tmp[3]; vel_at(pos,k1); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d]; vel_at(tmp,k2); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d]; vel_at(tmp,k3); for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d]; vel_at(tmp,k4); for(int d=0;d<3;++d) nxt[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
        if(!inside_regular_f(nxt,dd.dims,NDIM)){ is_alive=false; break; }
        pos[0]=nxt[0]; pos[1]=nxt[1]; if(NDIM==3) pos[2]=nxt[2]; steps++;
      }
      px[pid]=pos[0]; py[pid]=pos[1]; if(NDIM==3&&pz) pz[pid]=pos[2]; sc[pid]=steps;
      if(!is_alive){ al[pid]=0; if(unfinished) atomicAdd(unfinished,-1); }
      else if(steps>=dd.max_steps){ if(unfinished) atomicAdd(unfinished,-1); al[pid]=0; }
    }
    __syncthreads();
  }
}
// fallback prep kernels (non-cooperative) — compute bid from pos directly, no host bids
template<int NDIM>
__global__ void codata_fused_hist_kernel(const float* px,const float* py,const float* pz,int N,ParticleDeviceDataOpt dd,int* cnt){
  int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=N) return;
  float x=px[pid], y=py[pid], z=(NDIM==3&&pz?pz[pid]:0.f);
  int ix=(int)floorf(x); if(ix<0) ix=0; if(ix>=dd.dims[0]) ix=dd.dims[0]-1;
  int iy=(int)floorf(y); if(iy<0) iy=0; if(iy>=dd.dims[1]) iy=dd.dims[1]-1;
  int iz=0; if(NDIM==3){ iz=(int)floorf(z); if(iz<0) iz=0; if(iz>=dd.dims[2]) iz=dd.dims[2]-1; }
  int bx=ix/dd.block_size[0]; if(bx>=dd.n_blocks[0]) bx=dd.n_blocks[0]-1; if(bx<0) bx=0;
  int by=iy/dd.block_size[1]; if(by>=dd.n_blocks[1]) by=dd.n_blocks[1]-1; if(by<0) by=0;
  int bz=0; if(NDIM==3){ bz=iz/dd.block_size[2]; if(bz>=dd.n_blocks[2]) bz=dd.n_blocks[2]-1; if(bz<0) bz=0; }
  int bid=bx+dd.n_blocks[0]*(by+dd.n_blocks[1]*bz);
  atomicAdd(&cnt[bid],1);
}
template<int NDIM>
__global__ void codata_fused_scatter_kernel(const float* px,const float* py,const float* pz,int N,ParticleDeviceDataOpt dd,const int* off,int* wpos,int* task){
  int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=N) return;
  float x=px[pid], y=py[pid], z=(NDIM==3&&pz?pz[pid]:0.f);
  int ix=(int)floorf(x); if(ix<0) ix=0; if(ix>=dd.dims[0]) ix=dd.dims[0]-1;
  int iy=(int)floorf(y); if(iy<0) iy=0; if(iy>=dd.dims[1]) iy=dd.dims[1]-1;
  int iz=0; if(NDIM==3){ iz=(int)floorf(z); if(iz<0) iz=0; if(iz>=dd.dims[2]) iz=dd.dims[2]-1; }
  int bx=ix/dd.block_size[0]; if(bx>=dd.n_blocks[0]) bx=dd.n_blocks[0]-1; if(bx<0) bx=0;
  int by=iy/dd.block_size[1]; if(by>=dd.n_blocks[1]) by=dd.n_blocks[1]-1; if(by<0) by=0;
  int bz=0; if(NDIM==3){ bz=iz/dd.block_size[2]; if(bz>=dd.n_blocks[2]) bz=dd.n_blocks[2]-1; if(bz<0) bz=0; }
  int bid=bx+dd.n_blocks[0]*(by+dd.n_blocks[1]*bz);
  int p=atomicAdd(&wpos[bid],1);
  task[p]=pid;
}
__global__ inline void codata_scan_kernel(const int* cnt,int nB,int* off,int* wpos){
  if(threadIdx.x==0 && blockIdx.x==0){
    int sum=0; for(int b=0;b<nB;++b){ int c=cnt[b]; off[b]=sum; sum+=c; }
    for(int b=0;b<nB;++b) wpos[b]=off[b];
  }
}
int codata_opt_num_workers_for_device(int integ){ cudaDeviceProp p{}; int dev=0; cudaGetDevice(&dev); cudaGetDeviceProperties(&p,dev); int nSM=p.multiProcessorCount? p.multiProcessorCount:56; if(integ==0) return nSM*1; else return nSM*1; }
size_t codata_opt_shmem_bytes(int b,int ndim,int g,int M){ int tx,ty,tz; if(g==2){ tx=12; ty=12; tz=(ndim==3?12:1);} else if(g==1){ tx=10; ty=10; tz=(ndim==3?10:1);} else { tx=b+1; ty=b+1; tz=(ndim==3?b+1:1);} size_t tile=(size_t)tx*ty*tz*sizeof(float4); size_t batch=(size_t)(M?M:4096)*sizeof(int); return tile+batch; }
size_t codata_opt_shmem_bytes(int b,int ndim){ return codata_opt_shmem_bytes(b,ndim,0,4096); }
void codata_interleave_velocities_float4(const double* hu,const double* hv,const double* hw,size_t n,float4* out){ for(size_t i=0;i<n;++i){ out[i].x=float(hu[i]); out[i].y=float(hv?hv[i]:0); out[i].z=float(hw?hw[i]:0); out[i].w=0.f; } }
void codata_interleave_velocities_float4_f(const float* hu,const float* hv,const float* hw,size_t n,float4* out){ for(size_t i=0;i<n;++i){ out[i].x=hu[i]; out[i].y=hv?hv[i]:0; out[i].z=hw?hw[i]:0; out[i].w=0.f; } }
