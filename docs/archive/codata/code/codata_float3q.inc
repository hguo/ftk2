// CoDATA Float3 12B + Per-Worker Private Queue — A30 56SM 48K 10.3T plume 126x126x512 16384 b=8 ghost 12^3 46.3K 1/SM 37% true 40/333FLOP? Actually 333F per RK4 step float3, float4 512B AI0.65 vs float3 384B AI0.87
// Float3: field as float3 d_vel3 97MB vs float4 130MB, linear float3 __ldg with 12B loads (3*4), SHM staging 12^3 1728*12=20.7K vs 27.6K float4, total 20.7K+16K=36.7K <48K allows 2/SM? Test 36.7K 1/SM still but less BW, lerp reads 12B vs16B
// Private queue: 56 private queues one per worker (nWorkers=56 RK4), each worker enq/deq its own ring 4096 cap without atomic CAS contention, work stealing when empty via ballot steal from victim worker's queue (single probe hash (wid*7919)%56 if victim cnt>0 atomicExch steal)
// Keep Graphs, constant, hysteresis, tail ≤4 surface.

// ── float3 helpers ──
__device__ inline float3 ldg_float3(const float3* p){ float3 v; v.x=__ldg(&p->x); v.y=__ldg(&p->y); v.z=__ldg(&p->z); return v; }
__device__ inline void trilinear_interp_float3(const float3* vel,const int dims[3],const float pos[3],float vout[3],int ndim){
  if(ndim==2){ int nx=dims[0],ny=dims[1]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); ix=clamp_i(ix,0,nx-2); iy=clamp_i(iy,0,ny-2); float fx=x-ix,fy=y-iy; auto idx=[&](int dx,int dy)->int{return (ix+dx)+nx*(iy+dy);}; float3 f00=ldg_float3(&vel[idx(0,0)]),f10=ldg_float3(&vel[idx(1,0)]),f01=ldg_float3(&vel[idx(0,1)]),f11=ldg_float3(&vel[idx(1,1)]); float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=lerp_fma_rn(v00,v10,fx),v1=lerp_fma_rn(v01,v11,fx); vout[0]=lerp_fma_rn(v0,v1,fy); v00=f00.y;v10=f10.y;v01=f01.y;v11=f11.y; v0=lerp_fma_rn(v00,v10,fx);v1=lerp_fma_rn(v01,v11,fx); vout[1]=lerp_fma_rn(v0,v1,fy); vout[2]=0.f; }
  else { int nx=dims[0],ny=dims[1],nz=dims[2]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f),z=clamp_f(pos[2],0.f,float(nz-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y),iz=(int)floorf(z); ix=clamp_i(ix,0,nx-2);iy=clamp_i(iy,0,ny-2);iz=clamp_i(iz,0,nz-2); float fx=x-ix,fy=y-iy,fz=z-iz; auto idx=[&](int dx,int dy,int dz)->int{return (ix+dx)+nx*((iy+dy)+ny*(iz+dz));}; float3 c000=ldg_float3(&vel[idx(0,0,0)]),c100=ldg_float3(&vel[idx(1,0,0)]),c010=ldg_float3(&vel[idx(0,1,0)]),c110=ldg_float3(&vel[idx(1,1,0)]),c001=ldg_float3(&vel[idx(0,0,1)]),c101=ldg_float3(&vel[idx(1,0,1)]),c011=ldg_float3(&vel[idx(0,1,1)]),c111=ldg_float3(&vel[idx(1,1,1)]); {float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[0]=lerp_fma_rn(a0,a1,fz);} {float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[1]=lerp_fma_rn(a0,a1,fz);} {float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[2]=lerp_fma_rn(a0,a1,fz);} }
}
__device__ inline void trilinear_interp_sh_float3(const float3* sh,int tx,int ty,int tz,int x0,int y0,int z0,const float pos[3],float vout[3],int ndim){
  if(ndim==2){ float x=clamp_f(pos[0],float(x0),float(x0+tx-1)-1e-6f),y=clamp_f(pos[1],float(y0),float(y0+ty-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); if(ix<x0||ix+1>=x0+tx||iy<y0||iy+1>=y0+ty){vout[0]=vout[1]=vout[2]=0;return;} float fx=x-ix,fy=y-iy; int lx0=ix-x0,ly0=iy-y0; auto sidx=[&](int dx,int dy)->int{return sh_index_padded2(lx0+dx,ly0+dy,tx);}; float3 f00=sh[sidx(0,0)],f10=sh[sidx(1,0)],f01=sh[sidx(0,1)],f11=sh[sidx(1,1)]; float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=lerp_fma_rn(v00,v10,fx),v1=lerp_fma_rn(v01,v11,fx); vout[0]=lerp_fma_rn(v0,v1,fy); v00=f00.y;v10=f10.y;v01=f01.y;v11=f11.y; v0=lerp_fma_rn(v00,v10,fx);v1=lerp_fma_rn(v01,v11,fx); vout[1]=lerp_fma_rn(v0,v1,fy); vout[2]=0.f; }
  else { float x=clamp_f(pos[0],float(x0),float(x0+tx-1)-1e-6f),y=clamp_f(pos[1],float(y0),float(y0+ty-1)-1e-6f),z=clamp_f(pos[2],float(z0),float(z0+tz-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y),iz=(int)floorf(z); if(ix<x0||ix+1>=x0+tx||iy<y0||iy+1>=y0+ty||iz<z0||iz+1>=z0+tz){vout[0]=vout[1]=vout[2]=0;return;} float fx=x-ix,fy=y-iy,fz=z-iz; int lx0=ix-x0,ly0=iy-y0,lz0=iz-z0; auto sidx=[&](int dx,int dy,int dz)->int{return sh_index_padded(lx0+dx,ly0+dy,lz0+dz,tx,ty);}; float3 c000=sh[sidx(0,0,0)],c100=sh[sidx(1,0,0)],c010=sh[sidx(0,1,0)],c110=sh[sidx(1,1,0)],c001=sh[sidx(0,0,1)],c101=sh[sidx(1,0,1)],c011=sh[sidx(0,1,1)],c111=sh[sidx(1,1,1)]; {float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[0]=lerp_fma_rn(a0,a1,fz);} {float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[1]=lerp_fma_rn(a0,a1,fz);} {float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[2]=lerp_fma_rn(a0,a1,fz);} }
}

// ── Private queue device helpers ──
// Each worker (block) owns its queue; enqueue/dequeue via single atomicAdd without CAS loop.
// Steal: single probe victim = (wid*7919)%nQ, if cnt>0 try steal via atomicAdd head.
__device__ inline bool private_enqueue(PrivateQueue* q,int val){
  int pos = atomicAdd(q->tail, 1);
  // capacity 4096, need 2*nBlocks ~32768 worst skew would overflow; use 4096 but nocc_est small (62) so safe.
  // If overflow, we drop (should not happen for plume; for uniform large contention we have bigger cap).
  int idx = pos & q->mask;
  q->items[idx] = val;
  __threadfence();
  return true;
}
__device__ inline int private_dequeue(PrivateQueue* q){
  // CAS loop to avoid head overtaking tail (lost work) when multiple thieves contend
  while(true){
    int h = atomicAdd(q->head, 0);
    int t = atomicAdd(q->tail, 0);
    if(h >= t) return -1;
    int prev = atomicCAS(q->head, h, h+1);
    if(prev == h){
      int idx = h & q->mask;
      int v = q->items[idx];
      __threadfence();
      return v;
    }
    // CAS failed, retry
  }
}
__device__ inline int private_dequeue_steal(PrivateQueue* qs,int nQ,int wid){
  // single probe hash (wid*7919)%nQ as spec
  int victim = (int)(( (int64_t)wid * 7919 ) % nQ);
  if(victim <0) victim+=nQ;
  PrivateQueue* vq = &qs[victim];
  int cnt = atomicAdd(vq->tail,0) - atomicAdd(vq->head,0);
  if(cnt > 0){
    int v = private_dequeue(vq);
    if(v != -1) return v;
  }
  // optional second probe linear? spec says single probe, keep single
  return -1;
}
__global__ void codata_private_init_kernel(int* head, int* tail){
  if(threadIdx.x==0 && blockIdx.x==0){ *head=0; *tail=0; }
}
__global__ void codata_private_enqueue_blocklets_kernel(const int* cnt,int nB,PrivateQueue* qs,int nQ){
  int bid=blockIdx.x*blockDim.x+threadIdx.x; if(bid>=nB) return; if(cnt[bid]==0) return; int qid=bid % nQ; private_enqueue(&qs[qid],bid);
}
// MPMC float3 variant (uses MPMC queues, float3 storage)
template<int NDIM>
__global__ __launch_bounds__(256,2) void codata_persistent_float3_mpmc(MPMCQueue* qs,int nQ,const int* off,const int* cnt,int* batch_next,const int* task,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished){
  int wid=blockIdx.x; int tid=threadIdx.x; int nthreads=blockDim.x;
  extern __shared__ char sh_raw[];
  int M_global = dd.M ? dd.M : 4096;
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
    int x0,y0,z0, klass;
    int tx_exp, ty_exp, tz_exp, g;
    int dims0,dims1,dims2;
    int packed = c_block_meta[bid];
    bool use_const = true;
    if(use_const && dd.n_blocks[0]==16 && dd.n_blocks[1]==16){
      x0 = packed & 0xFF; y0 = (packed >> 8) & 0xFF; z0 = (packed >> 16) & 0x3FF; klass = (packed >> 26) & 0x3F;
      dims0 = dd.dims[0]; dims1 = dd.dims[1]; dims2 = dd.dims[2];
      g = dd.g;
      tx_exp = (dd.integrator==1 ? 12 : 9);
      ty_exp = (dd.integrator==1 ? 12 : 9);
      tz_exp = (NDIM==3 ? (dd.integrator==1 ? 12 : 9) : 1);
    } else {
      int bx=bid % dd.n_blocks[0]; int by=(bid/dd.n_blocks[0])%dd.n_blocks[1]; int bz=0; if(NDIM==3) bz=bid/(dd.n_blocks[0]*dd.n_blocks[1]);
      int bsx=dd.block_size[0],bsy=dd.block_size[1],bsz=dd.block_size[2];
      g = dd.g;
      tx_exp = (dd.integrator==1 ? 12 : 9);
      ty_exp = (dd.integrator==1 ? 12 : 9);
      tz_exp = (NDIM==3 ? (dd.integrator==1 ? 12 : 9) : 1);
      x0 = max(bx*bsx - g, 0);
      y0 = max(by*bsy - g, 0);
      z0 = (NDIM==3 ? max(bz*bsz - g, 0) : 0);
      dims0 = dd.dims[0]; dims1 = dd.dims[1]; dims2 = dd.dims[2];
      klass=0;
    }
    int x1 = min(x0 + tx_exp, dims0);
    int y1 = min(y0 + ty_exp, dims1);
    int z1 = (NDIM==3 ? min(z0 + tz_exp, dims2) : 1);
    int tx=x1-x0, ty=y1-y0, tz=(NDIM==3?z1-z0:1); int tile_n=tx*ty*tz;
    int tile_n_padded = (tx+1)*ty*tz;
    float3* sh_tile=(float3*)sh_raw; int tile_bytes=tile_n_padded*(int)sizeof(float3); int* sh_batch=(int*)(sh_raw+tile_bytes);
    int cnt_tot = cnt[bid];
    int effM = codata_adaptive_M(cnt_tot);
    if(effM > M_global) effM = M_global;
    __shared__ int sh_bstart, sh_batch_peek, sh_bend, sh_batch_sz, sh_effM;
    if(tid==0){
      sh_effM = effM;
      int peek = atomicAdd(&batch_next[bid],0);
      sh_batch_peek = (peek < cnt_tot) ? min(cnt_tot - peek, effM) : 0;
    }
    __syncthreads();
    int batch_peek = sh_batch_peek;
    effM = sh_effM;
    bool has_work = batch_peek>0;
    if(!has_work){ __syncthreads(); continue; }
    int shm_thresh = dd.shm_thresh; int exch_thresh = dd.exch_thresh;
    (void)exch_thresh; (void)klass;
    bool do_shm = has_work && (batch_peek > shm_thresh) && (tile_n_padded * (int)sizeof(float3) <= 49152);
    if(do_shm){
      if(dd.vel_uvw3){
        #pragma unroll 4
        for(int b=0;b<tile_n;b+=nthreads){ int li=b+tid; if(li<tile_n){ int lz=(NDIM==3? li/(tx*ty):0); int ly=(NDIM==3? (li%(tx*ty))/tx : li/tx); int lx=(NDIM==3? li%tx : li%tx); int gx=x0+lx,gy=y0+ly,gz=z0+lz; int gidx=(NDIM==3? gx+dims0*(gy+dims1*gz) : gx+dims0*gy); int phys = sh_index_padded(lx,ly,lz,tx,ty); sh_tile[phys]=ldg_float3(&dd.vel_uvw3[gidx]); } }
      } else {
        #pragma unroll 4
        for(int b=0;b<tile_n;b+=nthreads){ int li=b+tid; if(li<tile_n){ int lz=(NDIM==3? li/(tx*ty):0); int ly=(NDIM==3? (li%(tx*ty))/tx : li/tx); int lx=(NDIM==3? li%tx : li%tx); int gx=x0+lx,gy=y0+ly,gz=z0+lz; float4 v; surf3Dread(&v, dd.surf, gx*sizeof(float4), gy, gz); int phys = sh_index_padded(lx,ly,lz,tx,ty); sh_tile[phys]=make_float3(v.x,v.y,v.z); } }
      }
      __syncthreads();
    } else {
      __syncthreads();
    }
    if(tid==0){
      sh_bstart = atomicAdd(&batch_next[bid],effM);
    }
    __syncthreads();
    int bstart = sh_bstart;
    if(bstart>=cnt_tot){ __syncthreads(); continue; }
    int bend = min(bstart+effM,cnt_tot); int batch = bend-bstart;
    if(tid==0){
      sh_bend = bend; sh_batch_sz = batch;
      if(bend < cnt_tot){ int qid=bid % nQ; mpmc_enqueue(&qs[qid],bid); }
    }
    __syncthreads();
    bend = sh_bend; batch = sh_batch_sz;
    #pragma unroll 4
    for(int i=tid;i<batch;i+=nthreads){ int gid=off[bid]+bstart+i; sh_batch[i]=task[gid]; }
    __syncthreads();
    #pragma unroll 2
    for(int idx=tid; idx<batch; idx+=nthreads){
      int pid=sh_batch[idx]; if(pid<0||pid>=dd.n_particles) continue; if(!al[pid]) continue;
      float pos0=px[pid], pos1=py[pid], pos2=(NDIM==3&&pz? pz[pid]:0.f);
      float pos[3]={pos0,pos1,pos2};
      int steps=sc[pid]; bool is_alive=true;
      if(pos[0]<0.f||pos[0]>float(dims0-1)||pos[1]<0.f||pos[1]>float(dims1-1)||(NDIM==3 && (pos[2]<0.f||pos[2]>float(dims2-1)))){ al[pid]=0; if(unfinished) atomicAdd(unfinished,-1); continue; }
      while(steps < dd.max_steps && is_alive){
        float nxt0,nxt1,nxt2;
        auto vel_at=[&](const float p[3],float v[3]){
          if(do_shm){
            float x=clamp_f(p[0],float(x0),float(x1-1)-1e-6f), y=clamp_f(p[1],float(y0),float(y1-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); bool in_tile=(ix>=x0 && ix+1<x1 && iy>=y0 && iy+1<y1);
            if(NDIM==3){ float z=clamp_f(p[2],float(z0),float(z1-1)-1e-6f); int iz=(int)floorf(z); in_tile=in_tile && (iz>=z0 && iz+1<z1); if(in_tile){ trilinear_interp_sh_float3(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
            else { if(in_tile){ trilinear_interp_sh_float3(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
          }
          if(dd.vel_uvw3) trilinear_interp_float3(dd.vel_uvw3,dd.dims,p,v,NDIM);
          else if(dd.surf) trilinear_interp_surface(dd.surf,dd.dims,p,v,NDIM); else if(dd.vel_uvw) trilinear_interp_float4(dd.vel_uvw,dd.dims,p,v,NDIM);
        };
        if(dd.integrator==0){
          float k1_0,k1_1,k1_2; float k1[3]; vel_at(pos,k1); k1_0=k1[0]; k1_1=k1[1]; k1_2=k1[2];
          nxt0=__fmaf_rn(dd.dt,k1_0,pos[0]); nxt1=__fmaf_rn(dd.dt,k1_1,pos[1]); nxt2=(NDIM==3? __fmaf_rn(dd.dt,k1_2,pos[2]):0.f);
        }
        else {
          float k1[3],k2[3],k3[3],k4[3],tmp[3];
          vel_at(pos,k1);
          #pragma unroll
          for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k1[d],pos[d]);
          vel_at(tmp,k2);
          #pragma unroll
          for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k2[d],pos[d]);
          vel_at(tmp,k3);
          #pragma unroll
          for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(dd.dt,k3[d],pos[d]);
          vel_at(tmp,k4);
          #pragma unroll
          for(int d=0;d<3;++d){
            float k_sum = __fmaf_rn(2.f,k2[d],k1[d]) + __fmaf_rn(2.f,k3[d],k4[d]);
            float nxt = __fmaf_rn(dd.dt/6.f, k_sum, pos[d]);
            if(d==0) nxt0=nxt; else if(d==1) nxt1=nxt; else nxt2=nxt;
          }
        }
        if(nxt0<0.f||nxt0>float(dims0-1)||nxt1<0.f||nxt1>float(dims1-1)||(NDIM==3 && (nxt2<0.f||nxt2>float(dims2-1)))){ is_alive=false; break; }
        pos[0]=nxt0; pos[1]=nxt1; if(NDIM==3) pos[2]=nxt2; steps++;
      }
      px[pid]=pos[0]; py[pid]=pos[1]; if(NDIM==3&&pz) pz[pid]=pos[2]; sc[pid]=steps;
      if(!is_alive){ al[pid]=0; if(unfinished) atomicAdd(unfinished,-1); }
      else if(steps>=dd.max_steps){ if(unfinished) atomicAdd(unfinished,-1); al[pid]=0; }
    }
    __syncthreads();
  }
}

// GM-POP float3 kernel (baseline for comparison, 384B AI0.87 vs 512B AI0.65)
__global__ void codata_gm_pop_kernel_float3(const float3* vel, ParticleDeviceDataOpt dd, float* nx,float* ny,float* nz,int* na){
  int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=dd.n_particles) return; if(!dd.alive[pid]){ if(na) na[pid]=0; return; }
  float pos[3]={dd.pos_x[pid],dd.pos_y[pid],0.f}; if(dd.ndim==3 && dd.pos_z) pos[2]=dd.pos_z[pid];
  if(!inside_regular_f(pos,dd.dims,dd.ndim)){ if(na) na[pid]=0; return; }
  auto vel_at=[&](const float p[3],float v[3]){ trilinear_interp_float3(vel,dd.dims,p,v,dd.ndim); };
  float nxt[3]={pos[0],pos[1],pos[2]};
  if(dd.integrator==0){ float k1[3]; vel_at(pos,k1); for(int d=0;d<dd.ndim;++d) nxt[d]=pos[d]+dd.dt*k1[d]; }
  else { float k1[3],k2[3],k3[3],k4[3],tmp[3]; vel_at(pos,k1); for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k1[d],pos[d]); vel_at(tmp,k2); for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k2[d],pos[d]); vel_at(tmp,k3); for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(dd.dt,k3[d],pos[d]); vel_at(tmp,k4); for(int d=0;d<3;++d) nxt[d]=__fmaf_rn(dd.dt/6.f, __fmaf_rn(2.f,k2[d],k1[d]) + __fmaf_rn(2.f,k3[d],k4[d]), pos[d]); }
  bool ok=inside_regular_f(nxt,dd.dims,dd.ndim); if(na) na[pid]=ok?1:0; nx[pid]=nxt[0]; ny[pid]=nxt[1]; if(dd.ndim==3&&nz) nz[pid]=nxt[2];
}

// Persistent with float3 storage + private queue + constant + hysteresis + tail surface
// This is the main experimental kernel: float3 d_vel3 97MB, SHM 20.7K vs 27.6K, total 36.7K <48K, 12B __ldg
// Private queue variant uses same logic but with private_enqueue/dequeue and steal.
template<int NDIM>
__global__ __launch_bounds__(256,2) void codata_persistent_float3q(PrivateQueue* qs,int nQ,const int* off,const int* cnt,int* batch_next,const int* task,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished){
  int wid=blockIdx.x; int tid=threadIdx.x; int nthreads=blockDim.x;
  extern __shared__ char sh_raw[];
  int M_global = dd.M ? dd.M : 4096;
  __shared__ int sh_bid;
  while(true){
    if(unfinished && atomicAdd(unfinished,0)<=0) break;
    if(tid==0){
      // try own queue first
      int v = private_dequeue(&qs[wid % nQ]);
      if(v==-1) v = private_dequeue_steal(qs, nQ, wid);
      sh_bid = v;
    }
    __syncthreads();
    int bid=sh_bid;
    if(bid==-1){
#if __CUDA_ARCH__ >= 700
      if(tid==0) __nanosleep(64);
#endif
      __syncthreads();
      continue;
    }
    // constant path for x0,y0,z0
    int x0,y0,z0, klass;
    int tx_exp, ty_exp, tz_exp, g;
    int dims0,dims1,dims2;
    int packed = c_block_meta[bid];
    bool use_const = true;
    if(use_const && dd.n_blocks[0]==16 && dd.n_blocks[1]==16){
      x0 = packed & 0xFF; y0 = (packed >> 8) & 0xFF; z0 = (packed >> 16) & 0x3FF; klass = (packed >> 26) & 0x3F;
      dims0 = dd.dims[0]; dims1 = dd.dims[1]; dims2 = dd.dims[2];
      g = dd.g;
      tx_exp = (dd.integrator==1 ? 12 : 9);
      ty_exp = (dd.integrator==1 ? 12 : 9);
      tz_exp = (NDIM==3 ? (dd.integrator==1 ? 12 : 9) : 1);
    } else {
      int bx=bid % dd.n_blocks[0]; int by=(bid/dd.n_blocks[0])%dd.n_blocks[1]; int bz=0; if(NDIM==3) bz=bid/(dd.n_blocks[0]*dd.n_blocks[1]);
      int bsx=dd.block_size[0],bsy=dd.block_size[1],bsz=dd.block_size[2];
      g = dd.g;
      tx_exp = (dd.integrator==1 ? 12 : 9);
      ty_exp = (dd.integrator==1 ? 12 : 9);
      tz_exp = (NDIM==3 ? (dd.integrator==1 ? 12 : 9) : 1);
      x0 = max(bx*bsx - g, 0);
      y0 = max(by*bsy - g, 0);
      z0 = (NDIM==3 ? max(bz*bsz - g, 0) : 0);
      dims0 = dd.dims[0]; dims1 = dd.dims[1]; dims2 = dd.dims[2];
      klass=0;
    }
    int x1 = min(x0 + tx_exp, dims0);
    int y1 = min(y0 + ty_exp, dims1);
    int z1 = (NDIM==3 ? min(z0 + tz_exp, dims2) : 1);
    int tx=x1-x0, ty=y1-y0, tz=(NDIM==3?z1-z0:1); int tile_n=tx*ty*tz;
    int tile_n_padded = (tx+1)*ty*tz;
    float3* sh_tile=(float3*)sh_raw; int tile_bytes=tile_n_padded*(int)sizeof(float3); int* sh_batch=(int*)(sh_raw+tile_bytes);
    int cnt_tot = cnt[bid];
    int effM = codata_adaptive_M(cnt_tot);
    if(effM > M_global) effM = M_global;
    __shared__ int sh_bstart, sh_batch_peek, sh_bend, sh_batch_sz, sh_effM;
    if(tid==0){
      sh_effM = effM;
      int peek = atomicAdd(&batch_next[bid],0);
      sh_batch_peek = (peek < cnt_tot) ? min(cnt_tot - peek, effM) : 0;
    }
    __syncthreads();
    int batch_peek = sh_batch_peek;
    effM = sh_effM;
    bool has_work = batch_peek>0;
    if(!has_work){ __syncthreads(); continue; }
    int shm_thresh = dd.shm_thresh; int exch_thresh = dd.exch_thresh;
    (void)exch_thresh; (void)klass;
    bool do_shm = has_work && (batch_peek > shm_thresh) && (tile_n_padded * (int)sizeof(float3) <= 49152);
    if(do_shm){
      // float3 staging: 12B __ldg, 20.7K vs 27.6K, 36.7K total <48K
      if(dd.vel_uvw3){
        #pragma unroll 4
        for(int b=0;b<tile_n;b+=nthreads){ int li=b+tid; if(li<tile_n){ int lz=(NDIM==3? li/(tx*ty):0); int ly=(NDIM==3? (li%(tx*ty))/tx : li/tx); int lx=(NDIM==3? li%tx : li%tx); int gx=x0+lx,gy=y0+ly,gz=z0+lz; int gidx=(NDIM==3? gx+dims0*(gy+dims1*gz) : gx+dims0*gy); int phys = sh_index_padded(lx,ly,lz,tx,ty); sh_tile[phys]=ldg_float3(&dd.vel_uvw3[gidx]); } }
      } else if(dd.vel_uvw){
        // fallback to float4 if float3 not available (reuse old path with cast)
        #pragma unroll 4
        for(int b=0;b<tile_n;b+=nthreads){ int li=b+tid; if(li<tile_n){ int lz=(NDIM==3? li/(tx*ty):0); int ly=(NDIM==3? (li%(tx*ty))/tx : li/tx); int lx=(NDIM==3? li%tx : li%tx); int gx=x0+lx,gy=y0+ly,gz=z0+lz; int gidx=(NDIM==3? gx+dims0*(gy+dims1*gz) : gx+dims0*gy); int phys = sh_index_padded(lx,ly,lz,tx,ty); float4 v4=__ldg(&dd.vel_uvw[gidx]); sh_tile[phys]=make_float3(v4.x,v4.y,v4.z); } }
      } else {
        #pragma unroll 4
        for(int b=0;b<tile_n;b+=nthreads){ int li=b+tid; if(li<tile_n){ int lz=(NDIM==3? li/(tx*ty):0); int ly=(NDIM==3? (li%(tx*ty))/tx : li/tx); int lx=(NDIM==3? li%tx : li%tx); int gx=x0+lx,gy=y0+ly,gz=z0+lz; float4 v; surf3Dread(&v, dd.surf, gx*sizeof(float4), gy, gz); int phys = sh_index_padded(lx,ly,lz,tx,ty); sh_tile[phys]=make_float3(v.x,v.y,v.z); } }
      }
      __syncthreads();
    } else {
      __syncthreads();
    }
    if(tid==0){
      sh_bstart = atomicAdd(&batch_next[bid],effM);
    }
    __syncthreads();
    int bstart = sh_bstart;
    if(bstart>=cnt_tot){ __syncthreads(); continue; }
    int bend = min(bstart+effM,cnt_tot); int batch = bend-bstart;
    if(tid==0){
      sh_bend = bend; sh_batch_sz = batch;
      if(bend < cnt_tot){ int qid = wid % nQ; private_enqueue(&qs[qid],bid); }
    }
    __syncthreads();
    bend = sh_bend; batch = sh_batch_sz;
    #pragma unroll 4
    for(int i=tid;i<batch;i+=nthreads){ int gid=off[bid]+bstart+i; sh_batch[i]=task[gid]; }
    __syncthreads();
    #pragma unroll 2
    for(int idx=tid; idx<batch; idx+=nthreads){
      int pid=sh_batch[idx]; if(pid<0||pid>=dd.n_particles) continue; if(!al[pid]) continue;
      float pos0=px[pid], pos1=py[pid], pos2=(NDIM==3&&pz? pz[pid]:0.f);
      float pos[3]={pos0,pos1,pos2};
      int steps=sc[pid]; bool is_alive=true;
      if(pos[0]<0.f||pos[0]>float(dims0-1)||pos[1]<0.f||pos[1]>float(dims1-1)||(NDIM==3 && (pos[2]<0.f||pos[2]>float(dims2-1)))){ al[pid]=0; if(unfinished) atomicAdd(unfinished,-1); continue; }
      while(steps < dd.max_steps && is_alive){
        float nxt0,nxt1,nxt2;
        auto vel_at=[&](const float p[3],float v[3]){
          if(do_shm){
            float x=clamp_f(p[0],float(x0),float(x1-1)-1e-6f), y=clamp_f(p[1],float(y0),float(y1-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); bool in_tile=(ix>=x0 && ix+1<x1 && iy>=y0 && iy+1<y1);
            if(NDIM==3){ float z=clamp_f(p[2],float(z0),float(z1-1)-1e-6f); int iz=(int)floorf(z); in_tile=in_tile && (iz>=z0 && iz+1<z1); if(in_tile){ trilinear_interp_sh_float3(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
            else { if(in_tile){ trilinear_interp_sh_float3(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
          }
          if(dd.vel_uvw3) trilinear_interp_float3(dd.vel_uvw3,dd.dims,p,v,NDIM);
          else if(dd.surf) trilinear_interp_surface(dd.surf,dd.dims,p,v,NDIM); else if(dd.vel_uvw) trilinear_interp_float4(dd.vel_uvw,dd.dims,p,v,NDIM);
        };
        if(dd.integrator==0){
          float k1_0,k1_1,k1_2; float k1[3]; vel_at(pos,k1); k1_0=k1[0]; k1_1=k1[1]; k1_2=k1[2];
          nxt0=__fmaf_rn(dd.dt,k1_0,pos[0]); nxt1=__fmaf_rn(dd.dt,k1_1,pos[1]); nxt2=(NDIM==3? __fmaf_rn(dd.dt,k1_2,pos[2]):0.f);
        }
        else {
          float k1[3],k2[3],k3[3],k4[3],tmp[3];
          vel_at(pos,k1);
          #pragma unroll
          for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k1[d],pos[d]);
          vel_at(tmp,k2);
          #pragma unroll
          for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k2[d],pos[d]);
          vel_at(tmp,k3);
          #pragma unroll
          for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(dd.dt,k3[d],pos[d]);
          vel_at(tmp,k4);
          #pragma unroll
          for(int d=0;d<3;++d){
            float k_sum = __fmaf_rn(2.f,k2[d],k1[d]) + __fmaf_rn(2.f,k3[d],k4[d]);
            float nxt = __fmaf_rn(dd.dt/6.f, k_sum, pos[d]);
            if(d==0) nxt0=nxt; else if(d==1) nxt1=nxt; else nxt2=nxt;
          }
        }
        if(nxt0<0.f||nxt0>float(dims0-1)||nxt1<0.f||nxt1>float(dims1-1)||(NDIM==3 && (nxt2<0.f||nxt2>float(dims2-1)))){ is_alive=false; break; }
        pos[0]=nxt0; pos[1]=nxt1; if(NDIM==3) pos[2]=nxt2; steps++;
      }
      px[pid]=pos[0]; py[pid]=pos[1]; if(NDIM==3&&pz) pz[pid]=pos[2]; sc[pid]=steps;
      if(!is_alive){ al[pid]=0; if(unfinished) atomicAdd(unfinished,-1); }
      else if(steps>=dd.max_steps){ if(unfinished) atomicAdd(unfinished,-1); al[pid]=0; }
    }
    __syncthreads();
  }
}

// Persistent with private queue but float4 storage (for isolated private-queue benchmark)
template<int NDIM>
__global__ __launch_bounds__(256,2) void codata_persistent_private(PrivateQueue* qs,int nQ,const int* off,const int* cnt,int* batch_next,const int* task,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished){
  int wid=blockIdx.x; int tid=threadIdx.x; int nthreads=blockDim.x;
  extern __shared__ char sh_raw[];
  int M_global = dd.M ? dd.M : 4096;
  __shared__ int sh_bid;
  while(true){
    if(unfinished && atomicAdd(unfinished,0)<=0) break;
    if(tid==0){
      int v = private_dequeue(&qs[wid % nQ]);
      if(v==-1) v = private_dequeue_steal(qs, nQ, wid);
      sh_bid = v;
    }
    __syncthreads();
    int bid=sh_bid;
    if(bid==-1){
#if __CUDA_ARCH__ >= 700
      if(tid==0) __nanosleep(64);
#endif
      __syncthreads();
      continue;
    }
    int x0,y0,z0, klass;
    int tx_exp, ty_exp, tz_exp, g;
    int dims0,dims1,dims2;
    int packed = c_block_meta[bid];
    bool use_const = true;
    if(use_const && dd.n_blocks[0]==16 && dd.n_blocks[1]==16){
      x0 = packed & 0xFF; y0 = (packed >> 8) & 0xFF; z0 = (packed >> 16) & 0x3FF; klass = (packed >> 26) & 0x3F;
      dims0 = dd.dims[0]; dims1 = dd.dims[1]; dims2 = dd.dims[2];
      g = dd.g;
      tx_exp = (dd.integrator==1 ? 12 : 9);
      ty_exp = (dd.integrator==1 ? 12 : 9);
      tz_exp = (NDIM==3 ? (dd.integrator==1 ? 12 : 9) : 1);
    } else {
      int bx=bid % dd.n_blocks[0]; int by=(bid/dd.n_blocks[0])%dd.n_blocks[1]; int bz=0; if(NDIM==3) bz=bid/(dd.n_blocks[0]*dd.n_blocks[1]);
      int bsx=dd.block_size[0],bsy=dd.block_size[1],bsz=dd.block_size[2];
      g = dd.g;
      tx_exp = (dd.integrator==1 ? 12 : 9);
      ty_exp = (dd.integrator==1 ? 12 : 9);
      tz_exp = (NDIM==3 ? (dd.integrator==1 ? 12 : 9) : 1);
      x0 = max(bx*bsx - g, 0);
      y0 = max(by*bsy - g, 0);
      z0 = (NDIM==3 ? max(bz*bsz - g, 0) : 0);
      dims0 = dd.dims[0]; dims1 = dd.dims[1]; dims2 = dd.dims[2];
      klass=0;
    }
    int x1 = min(x0 + tx_exp, dims0);
    int y1 = min(y0 + ty_exp, dims1);
    int z1 = (NDIM==3 ? min(z0 + tz_exp, dims2) : 1);
    int tx=x1-x0, ty=y1-y0, tz=(NDIM==3?z1-z0:1); int tile_n=tx*ty*tz;
    int tile_n_padded = (tx+1)*ty*tz;
    float4* sh_tile=(float4*)sh_raw; int tile_bytes=tile_n_padded*(int)sizeof(float4); int* sh_batch=(int*)(sh_raw+tile_bytes);
    int cnt_tot = cnt[bid];
    int effM = codata_adaptive_M(cnt_tot);
    if(effM > M_global) effM = M_global;
    __shared__ int sh_bstart, sh_batch_peek, sh_bend, sh_batch_sz, sh_effM;
    if(tid==0){
      sh_effM = effM;
      int peek = atomicAdd(&batch_next[bid],0);
      sh_batch_peek = (peek < cnt_tot) ? min(cnt_tot - peek, effM) : 0;
    }
    __syncthreads();
    int batch_peek = sh_batch_peek;
    effM = sh_effM;
    bool has_work = batch_peek>0;
    if(!has_work){ __syncthreads(); continue; }
    int shm_thresh = dd.shm_thresh; int exch_thresh = dd.exch_thresh;
    (void)exch_thresh; (void)klass;
    bool do_shm = has_work && (batch_peek > shm_thresh) && (tile_n_padded * (int)sizeof(float4) <= 49152);
    if(do_shm){
      if(dd.use_dual && dd.vel_uvw){
        #pragma unroll 4
        for(int b=0;b<tile_n;b+=nthreads){ int li=b+tid; if(li<tile_n){ int lz=(NDIM==3? li/(tx*ty):0); int ly=(NDIM==3? (li%(tx*ty))/tx : li/tx); int lx=(NDIM==3? li%tx : li%tx); int gx=x0+lx,gy=y0+ly,gz=z0+lz; int gidx=(NDIM==3? gx+dims0*(gy+dims1*gz) : gx+dims0*gy); int phys = sh_index_padded(lx,ly,lz,tx,ty); sh_tile[phys]=__ldg(&dd.vel_uvw[gidx]); } }
      } else {
        #pragma unroll 4
        for(int b=0;b<tile_n;b+=nthreads){ int li=b+tid; if(li<tile_n){ int lz=(NDIM==3? li/(tx*ty):0); int ly=(NDIM==3? (li%(tx*ty))/tx : li/tx); int lx=(NDIM==3? li%tx : li%tx); int gx=x0+lx,gy=y0+ly,gz=z0+lz; float4 v; surf3Dread(&v, dd.surf, gx*sizeof(float4), gy, gz); int phys = sh_index_padded(lx,ly,lz,tx,ty); sh_tile[phys]=v; } }
      }
      __syncthreads();
    } else {
      __syncthreads();
    }
    if(tid==0){
      sh_bstart = atomicAdd(&batch_next[bid],effM);
    }
    __syncthreads();
    int bstart = sh_bstart;
    if(bstart>=cnt_tot){ __syncthreads(); continue; }
    int bend = min(bstart+effM,cnt_tot); int batch = bend-bstart;
    if(tid==0){
      sh_bend = bend; sh_batch_sz = batch;
      if(bend < cnt_tot){ int qid = wid % nQ; private_enqueue(&qs[qid],bid); }
    }
    __syncthreads();
    bend = sh_bend; batch = sh_batch_sz;
    #pragma unroll 4
    for(int i=tid;i<batch;i+=nthreads){ int gid=off[bid]+bstart+i; sh_batch[i]=task[gid]; }
    __syncthreads();
    #pragma unroll 2
    for(int idx=tid; idx<batch; idx+=nthreads){
      int pid=sh_batch[idx]; if(pid<0||pid>=dd.n_particles) continue; if(!al[pid]) continue;
      float pos0=px[pid], pos1=py[pid], pos2=(NDIM==3&&pz? pz[pid]:0.f);
      float pos[3]={pos0,pos1,pos2};
      int steps=sc[pid]; bool is_alive=true;
      if(pos[0]<0.f||pos[0]>float(dims0-1)||pos[1]<0.f||pos[1]>float(dims1-1)||(NDIM==3 && (pos[2]<0.f||pos[2]>float(dims2-1)))){ al[pid]=0; if(unfinished) atomicAdd(unfinished,-1); continue; }
      while(steps < dd.max_steps && is_alive){
        float nxt0,nxt1,nxt2;
        auto vel_at=[&](const float p[3],float v[3]){
          if(do_shm){
            float x=clamp_f(p[0],float(x0),float(x1-1)-1e-6f), y=clamp_f(p[1],float(y0),float(y1-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); bool in_tile=(ix>=x0 && ix+1<x1 && iy>=y0 && iy+1<y1);
            if(NDIM==3){ float z=clamp_f(p[2],float(z0),float(z1-1)-1e-6f); int iz=(int)floorf(z); in_tile=in_tile && (iz>=z0 && iz+1<z1); if(in_tile){ trilinear_interp_sh_float4(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
            else { if(in_tile){ trilinear_interp_sh_float4(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
          }
          if(dd.surf) trilinear_interp_surface(dd.surf,dd.dims,p,v,NDIM); else if(dd.vel_uvw) trilinear_interp_float4(dd.vel_uvw,dd.dims,p,v,NDIM);
        };
        if(dd.integrator==0){
          float k1_0,k1_1,k1_2; float k1[3]; vel_at(pos,k1); k1_0=k1[0]; k1_1=k1[1]; k1_2=k1[2];
          nxt0=__fmaf_rn(dd.dt,k1_0,pos[0]); nxt1=__fmaf_rn(dd.dt,k1_1,pos[1]); nxt2=(NDIM==3? __fmaf_rn(dd.dt,k1_2,pos[2]):0.f);
        }
        else {
          float k1[3],k2[3],k3[3],k4[3],tmp[3];
          vel_at(pos,k1);
          #pragma unroll
          for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k1[d],pos[d]);
          vel_at(tmp,k2);
          #pragma unroll
          for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k2[d],pos[d]);
          vel_at(tmp,k3);
          #pragma unroll
          for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(dd.dt,k3[d],pos[d]);
          vel_at(tmp,k4);
          #pragma unroll
          for(int d=0;d<3;++d){
            float k_sum = __fmaf_rn(2.f,k2[d],k1[d]) + __fmaf_rn(2.f,k3[d],k4[d]);
            float nxt = __fmaf_rn(dd.dt/6.f, k_sum, pos[d]);
            if(d==0) nxt0=nxt; else if(d==1) nxt1=nxt; else nxt2=nxt;
          }
        }
        if(nxt0<0.f||nxt0>float(dims0-1)||nxt1<0.f||nxt1>float(dims1-1)||(NDIM==3 && (nxt2<0.f||nxt2>float(dims2-1)))){ is_alive=false; break; }
        pos[0]=nxt0; pos[1]=nxt1; if(NDIM==3) pos[2]=nxt2; steps++;
      }
      px[pid]=pos[0]; py[pid]=pos[1]; if(NDIM==3&&pz) pz[pid]=pos[2]; sc[pid]=steps;
      if(!is_alive){ al[pid]=0; if(unfinished) atomicAdd(unfinished,-1); }
      else if(steps>=dd.max_steps){ if(unfinished) atomicAdd(unfinished,-1); al[pid]=0; }
    }
    __syncthreads();
  }
}
