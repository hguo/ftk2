// CoDATA pure-GPU live MPMC — no regrouping, fused stage+RK4*4+locate, 9^3 tile, scan via block_id
__device__ inline float clamp_f(float v,float lo,float hi){ return v<lo?lo:(v>hi?hi:v); }
__device__ inline bool inside_regular_f(const float p[3],const int dims[3],int ndim){
  for(int d=0;d<ndim;++d) if(p[d]<0.f || p[d]>float(dims[d]-1)) return false; return true;
}
__device__ inline bool inside_tile_f(const float p[3],int x0,int y0,int z0,int x1,int y1,int z1,int ndim){
  if(p[0]<float(x0) || p[0]>=float(x1-1e-6f)) return false;
  if(p[1]<float(y0) || p[1]>=float(y1-1e-6f)) return false;
  if(ndim==3 && (p[2]<float(z0) || p[2]>=float(z1-1e-6f))) return false;
  return true;
}
__device__ inline void trilinear_interp_float4(const float4* vel,const int dims[3],const float pos[3],float vout[3],int ndim){
  if(ndim==2){ int nx=dims[0],ny=dims[1]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f); float y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); ix=clamp_i(ix,0,nx-2); iy=clamp_i(iy,0,ny-2); float fx=x-ix,fy=y-iy; int i00=ix+nx*iy, i10=i00+1, i01=ix+nx*(iy+1), i11=i01+1; float4 f00=__ldg(&vel[i00]),f10=__ldg(&vel[i10]),f01=__ldg(&vel[i01]),f11=__ldg(&vel[i11]); float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=v00*(1-fx)+v10*fx,v1=v01*(1-fx)+v11*fx; vout[0]=v0*(1-fy)+v1*fy; v00=f00.y;v10=f10.y;v01=f01.y;v11=f11.y; v0=v00*(1-fx)+v10*fx;v1=v01*(1-fx)+v11*fx; vout[1]=v0*(1-fy)+v1*fy; vout[2]=0.f; }
  else { int nx=dims[0],ny=dims[1],nz=dims[2]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f),z=clamp_f(pos[2],0.f,float(nz-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y),iz=(int)floorf(z); ix=clamp_i(ix,0,nx-2);iy=clamp_i(iy,0,ny-2);iz=clamp_i(iz,0,nz-2); float fx=x-ix,fy=y-iy,fz=z-iz; int g00=(ix)+nx*((iy)+ny*(iz)), g10=g00+1, g01=(ix)+nx*((iy+1)+ny*(iz)), g11=g01+1, g02=(ix)+nx*((iy)+ny*(iz+1)), g12=g02+1, g03=(ix)+nx*((iy+1)+ny*(iz+1)), g13=g03+1; float4 c000=__ldg(&vel[g00]),c100=__ldg(&vel[g10]),c010=__ldg(&vel[g01]),c110=__ldg(&vel[g11]),c001=__ldg(&vel[g02]),c101=__ldg(&vel[g12]),c011=__ldg(&vel[g03]),c111=__ldg(&vel[g13]); {float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[0]=a0*(1-fz)+a1*fz;} {float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[1]=a0*(1-fz)+a1*fz;} {float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[2]=a0*(1-fz)+a1*fz;} }
}
__device__ inline void trilinear_interp_sh_float4(const float4* sh,int tx,int ty,int tz,int x0,int y0,int z0,const float pos[3],float vout[3],int ndim){
  if(ndim==2){ float x=clamp_f(pos[0],float(x0),float(x0+tx-1)-1e-6f),y=clamp_f(pos[1],float(y0),float(y0+ty-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); if(ix<x0||ix+1>=x0+tx||iy<y0||iy+1>=y0+ty){vout[0]=vout[1]=vout[2]=0;return;} float fx=x-ix,fy=y-iy; int lx0=ix-x0,ly0=iy-y0; int i00=lx0+tx*ly0, i10=i00+1, i01=lx0+tx*(ly0+1), i11=i01+1; float4 f00=sh[i00],f10=sh[i10],f01=sh[i01],f11=sh[i11]; float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=v00*(1-fx)+v10*fx,v1=v01*(1-fx)+v11*fx; vout[0]=v0*(1-fy)+v1*fy; v00=f00.y;v10=f10.y;v01=f01.y;v11=f11.y; v0=v00*(1-fx)+v10*fx;v1=v01*(1-fx)+v11*fx; vout[1]=v0*(1-fy)+v1*fy; vout[2]=0.f; }
  else { float x=clamp_f(pos[0],float(x0),float(x0+tx-1)-1e-6f),y=clamp_f(pos[1],float(y0),float(y0+ty-1)-1e-6f),z=clamp_f(pos[2],float(z0),float(z0+tz-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y),iz=(int)floorf(z); if(ix<x0||ix+1>=x0+tx||iy<y0||iy+1>=y0+ty||iz<z0||iz+1>=z0+tz){vout[0]=vout[1]=vout[2]=0;return;} float fx=x-ix,fy=y-iy,fz=z-iz; int lx0=ix-x0,ly0=iy-y0,lz0=iz-z0; int i000=lx0+tx*(ly0+ty*lz0),i100=i000+1,i010=lx0+tx*((ly0+1)+ty*lz0),i110=i010+1,i001=lx0+tx*(ly0+ty*(lz0+1)),i101=i001+1,i011=lx0+tx*((ly0+1)+ty*(lz0+1)),i111=i011+1; float4 c000=sh[i000],c100=sh[i100],c010=sh[i010],c110=sh[i110],c001=sh[i001],c101=sh[i101],c011=sh[i011],c111=sh[i111]; {float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[0]=a0*(1-fz)+a1*fz;} {float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[1]=a0*(1-fz)+a1*fz;} {float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[2]=a0*(1-fz)+a1*fz;} }
}
__device__ inline void trilinear_interp_surface(cudaSurfaceObject_t surf,const int dims[3],const float pos[3],float vout[3],int ndim){
  if(ndim==2){ int nx=dims[0],ny=dims[1]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); ix=clamp_i(ix,0,nx-2);iy=clamp_i(iy,0,ny-2); float fx=x-ix,fy=y-iy; float4 f00,f10,f01,f11; surf3Dread(&f00,surf,ix*int(sizeof(float4)),iy,0); surf3Dread(&f10,surf,(ix+1)*int(sizeof(float4)),iy,0); surf3Dread(&f01,surf,ix*int(sizeof(float4)),iy+1,0); surf3Dread(&f11,surf,(ix+1)*int(sizeof(float4)),iy+1,0); float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=v00*(1-fx)+v10*fx,v1=v01*(1-fx)+v11*fx; vout[0]=v0*(1-fy)+v1*fy; v00=f00.y;v10=f10.y;v01=f01.y;v11=f11.y; v0=v00*(1-fx)+v10*fx;v1=v01*(1-fx)+v11*fx; vout[1]=v0*(1-fy)+v1*fy; vout[2]=0.f; }
  else { int nx=dims[0],ny=dims[1],nz=dims[2]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f),z=clamp_f(pos[2],0.f,float(nz-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y),iz=(int)floorf(z); ix=clamp_i(ix,0,nx-2);iy=clamp_i(iy,0,ny-2);iz=clamp_i(iz,0,nz-2); float fx=x-ix,fy=y-iy,fz=z-iz; float4 c000,c100,c010,c110,c001,c101,c011,c111; surf3Dread(&c000,surf,ix*int(sizeof(float4)),iy,iz); surf3Dread(&c100,surf,(ix+1)*int(sizeof(float4)),iy,iz); surf3Dread(&c010,surf,ix*int(sizeof(float4)),iy+1,iz); surf3Dread(&c110,surf,(ix+1)*int(sizeof(float4)),iy+1,iz); surf3Dread(&c001,surf,ix*int(sizeof(float4)),iy,iz+1); surf3Dread(&c101,surf,(ix+1)*int(sizeof(float4)),iy,iz+1); surf3Dread(&c011,surf,ix*int(sizeof(float4)),iy+1,iz+1); surf3Dread(&c111,surf,(ix+1)*int(sizeof(float4)),iy+1,iz+1); {float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[0]=a0*(1-fz)+a1*fz;} {float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[1]=a0*(1-fz)+a1*fz;} {float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=a000*(1-fx)+a100*fx,a01=a001*(1-fx)+a101*fx; float a10=a010*(1-fx)+a110*fx,a11=a011*(1-fx)+a111*fx; float a0=a00*(1-fy)+a10*fy,a1=a01*(1-fy)+a11*fy; vout[2]=a0*(1-fz)+a1*fz;} }
}
__device__ inline void vel_at_sh_or_global(const float4* sh_tile,int tx,int ty,int tz,int x0,int y0,int z0,const float4* vel_uvw,cudaSurfaceObject_t surf,const int dims[3],const float p[3],float vout[3],int ndim,int x1,int y1,int z1){
  float x=clamp_f(p[0],float(x0),float(x1-1)-1e-6f), y=clamp_f(p[1],float(y0),float(y1-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); bool in_tile=(ix>=x0 && ix+1<x1 && iy>=y0 && iy+1<y1);
  if(ndim==3){ float z=clamp_f(p[2],float(z0),float(z1-1)-1e-6f); int iz=(int)floorf(z); in_tile=in_tile && (iz>=z0 && iz+1<z1); if(in_tile){ trilinear_interp_sh_float4(sh_tile,tx,ty,tz,x0,y0,z0,p,vout,ndim); return; } } else { if(in_tile){ trilinear_interp_sh_float4(sh_tile,tx,ty,tz,x0,y0,z0,p,vout,ndim); return; } }
  if(surf) trilinear_interp_surface(surf,dims,p,vout,ndim); else trilinear_interp_float4(vel_uvw,dims,p,vout,ndim);
}
// GM-POP kernel: one thread per particle, global __ldg
__global__ void codata_gm_pop_kernel(const float4* vel, ParticleDeviceDataOpt dd, float* nx,float* ny,float* nz,int* na){
  int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=dd.n_particles) return; if(!dd.alive[pid]){ if(na) na[pid]=0; return; }
  float pos[3]={dd.pos_x[pid],dd.pos_y[pid],0.f}; if(dd.ndim==3 && dd.pos_z) pos[2]=dd.pos_z[pid];
  if(!inside_regular_f(pos,dd.dims,dd.ndim)){ if(na) na[pid]=0; return; }
  float nxt[3]={pos[0],pos[1],pos[2]};
  if(dd.integrator==0){ float k1[3]; trilinear_interp_float4(vel,dd.dims,pos,k1,dd.ndim); for(int d=0;d<dd.ndim;++d) nxt[d]=pos[d]+dd.dt*k1[d]; }
  else { float k1[3],k2[3],k3[3],k4[3],tmp[3]; trilinear_interp_float4(vel,dd.dims,pos,k1,dd.ndim); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d]; trilinear_interp_float4(vel,dd.dims,tmp,k2,dd.ndim); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d]; trilinear_interp_float4(vel,dd.dims,tmp,k3,dd.ndim); for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d]; trilinear_interp_float4(vel,dd.dims,tmp,k4,dd.ndim); for(int d=0;d<3;++d) nxt[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
  bool ok=inside_regular_f(nxt,dd.dims,dd.ndim); if(na) na[pid]=ok?1:0; nx[pid]=nxt[0]; ny[pid]=nxt[1]; if(dd.ndim==3&&nz) nz[pid]=nxt[2];
}
__global__ void codata_surface_simple_kernel(cudaSurfaceObject_t surf, ParticleDeviceDataOpt dd,float* nx,float* ny,float* nz,int* na){
  int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=dd.n_particles) return; if(!dd.alive[pid]){ if(na) na[pid]=0; return; }
  float pos[3]={dd.pos_x[pid],dd.pos_y[pid],0.f}; if(dd.ndim==3 && dd.pos_z) pos[2]=dd.pos_z[pid];
  if(!inside_regular_f(pos,dd.dims,dd.ndim)){ if(na) na[pid]=0; return; }
  float nxt[3]={pos[0],pos[1],pos[2]};
  if(dd.integrator==0){ float k1[3]; trilinear_interp_surface(surf,dd.dims,pos,k1,dd.ndim); for(int d=0;d<dd.ndim;++d) nxt[d]=pos[d]+dd.dt*k1[d]; }
  else { float k1[3],k2[3],k3[3],k4[3],tmp[3]; trilinear_interp_surface(surf,dd.dims,pos,k1,dd.ndim); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d]; trilinear_interp_surface(surf,dd.dims,tmp,k2,dd.ndim); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d]; trilinear_interp_surface(surf,dd.dims,tmp,k3,dd.ndim); for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d]; trilinear_interp_surface(surf,dd.dims,tmp,k4,dd.ndim); for(int d=0;d<3;++d) nxt[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
  bool ok=inside_regular_f(nxt,dd.dims,dd.ndim); if(na) na[pid]=ok?1:0; nx[pid]=nxt[0]; ny[pid]=nxt[1]; if(dd.ndim==3&&nz) nz[pid]=nxt[2];
}
// Persistent full — fused stage+multi-step+locate, CSR+overflow live MPMC
#define OVERFLOW_PB 4096
template<int NDIM>
__global__ void codata_persistent_full(MPMCQueue* qs,int nQ,int* off,int* cnt,int* task,int* ov_task,int* ov_cnt,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished){
  int wid=blockIdx.x; int tid=threadIdx.x;
  extern __shared__ char sh_raw[]; float4* sh_tile=(float4*)sh_raw;
  __shared__ int s_bid;
  __shared__ int s_empty;
  __shared__ int s_iters;
  if(tid==0){ s_empty=0; s_iters=0; }
  __syncthreads();
  while(true){
    if(unfinished && atomicAdd(unfinished,0)<=0) break;
    if(tid==0){
      if(s_empty>500000) s_iters=1000000;
      if(s_iters++>50000) { }
    }
    __syncthreads();
    if(s_iters>50000) break;
    if(s_empty>500000) break;
    if(tid==0) s_bid=mpmc_dequeue_multi(qs,nQ,wid*7919);
    __syncthreads();
    int bid=s_bid;
    if(bid==-1){ if(tid==0) s_empty++; 
#if __CUDA_ARCH__ >=700
if(tid==0) __nanosleep(64);
#endif
__syncthreads(); continue;} if(tid==0) s_empty=0;
    __syncthreads();
    int bx=bid % dd.n_blocks[0]; int by=(bid/dd.n_blocks[0])%dd.n_blocks[1]; int bz=0; if(NDIM==3) bz=bid/(dd.n_blocks[0]*dd.n_blocks[1]);
    int bsx=dd.block_size[0],bsy=dd.block_size[1],bsz=dd.block_size[2];
    int x0=bx*bsx, y0=by*bsy, z0=bz*bsz;
    int x1=min(x0+bsx+1,dd.dims[0]); int y1=min(y0+bsy+1,dd.dims[1]); int z1=(NDIM==3? min(z0+bsz+1,dd.dims[2]):1);
    int tx=x1-x0, ty=y1-y0, tz=(NDIM==3?z1-z0:1); int tile_n=tx*ty*tz;
    for(int b=tid;b<tile_n;b+=blockDim.x){ int li=b; int lz=(NDIM==3? li/(tx*ty):0); int ly=(NDIM==3? (li%(tx*ty))/tx : li/tx); int lx=(NDIM==3? li%tx : li%tx); int gx=x0+lx,gy=y0+ly,gz=z0+lz; int gidx=(NDIM==3? gx+dd.dims[0]*(gy+dd.dims[1]*gz) : gx+dd.dims[0]*gy); sh_tile[li]=__ldg(&dd.vel_uvw[gidx]); }
    __syncthreads();
    atomicExch(&pend[bid],0);
    __syncthreads();
    int my_off = off[bid];
    int my_cnt = cnt[bid];
    int my_ov  = ov_cnt[bid];
    // process initial CSR
    for(int idx=tid; idx<my_cnt; idx+=blockDim.x){
      int pid = task[my_off+idx];
      if(!al[pid]) continue;
      int steps=sc[pid]; if(steps>=dd.max_steps) continue;
      float pos[3]; pos[0]=px[pid]; pos[1]=py[pid]; if(NDIM==3&&pz) pos[2]=pz[pid]; else pos[2]=0.f;
      if(!inside_regular_f(pos,dd.dims,NDIM)){ if(al[pid]){ al[pid]=0; atomicAdd(unfinished,-1);} continue; }
      bool is_alive=true; bool moved=false;
      while(steps < dd.max_steps && is_alive){
        if(!inside_tile_f(pos,x0,y0,z0,x1,y1,z1,NDIM)) break;
        float nxt[3]; float k1[3],k2[3],k3[3],k4[3],tmp[3];
        if(dd.integrator==0){ vel_at_sh_or_global(sh_tile,tx,ty,tz,x0,y0,z0,dd.vel_uvw,dd.surf,dd.dims,pos,k1,NDIM,x1,y1,z1); for(int d=0;d<NDIM;++d) nxt[d]=pos[d]+dd.dt*k1[d]; if(NDIM==2) nxt[2]=0; }
        else { vel_at_sh_or_global(sh_tile,tx,ty,tz,x0,y0,z0,dd.vel_uvw,dd.surf,dd.dims,pos,k1,NDIM,x1,y1,z1); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d]; vel_at_sh_or_global(sh_tile,tx,ty,tz,x0,y0,z0,dd.vel_uvw,dd.surf,dd.dims,tmp,k2,NDIM,x1,y1,z1); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d]; vel_at_sh_or_global(sh_tile,tx,ty,tz,x0,y0,z0,dd.vel_uvw,dd.surf,dd.dims,tmp,k3,NDIM,x1,y1,z1); for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d]; vel_at_sh_or_global(sh_tile,tx,ty,tz,x0,y0,z0,dd.vel_uvw,dd.surf,dd.dims,tmp,k4,NDIM,x1,y1,z1); for(int d=0;d<3;++d) nxt[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
        if(!inside_regular_f(nxt,dd.dims,NDIM)){ is_alive=false; break; }
        pos[0]=nxt[0]; pos[1]=nxt[1]; if(NDIM==3) pos[2]=nxt[2]; steps++;
        if(!inside_tile_f(pos,x0,y0,z0,x1,y1,z1,NDIM)){ moved=true; break; }
        if(steps>=dd.max_steps) break;
      }
      px[pid]=pos[0]; py[pid]=pos[1]; if(NDIM==3&&pz) pz[pid]=pos[2]; sc[pid]=steps;
      if(!is_alive){ al[pid]=0; atomicAdd(unfinished,-1); }
      else if(steps>=dd.max_steps){ al[pid]=0; atomicAdd(unfinished,-1); }
      else if(moved){
        int ix=clamp_i((int)floorf(pos[0]),0,dd.dims[0]-1),iy=clamp_i((int)floorf(pos[1]),0,dd.dims[1]-1),iz=(NDIM==3?clamp_i((int)floorf(pos[2]),0,dd.dims[2]-1):0); int dbx=min(ix/dd.block_size[0],dd.n_blocks[0]-1),dby=min(iy/dd.block_size[1],dd.n_blocks[1]-1),dbz=(NDIM==3?min(iz/dd.block_size[2],dd.n_blocks[2]-1):0); int dst=dbx+dd.n_blocks[0]*(dby+dd.n_blocks[1]*dbz);
        int oidx=atomicAdd(&ov_cnt[dst],1);
        if(oidx < OVERFLOW_PB) ov_task[dst*OVERFLOW_PB+oidx]=pid;
        if(dst!=bid){ if(atomicExch(&pend[dst],1)==0){ int qid=dst % nQ; mpmc_enqueue(&qs[qid],dst);} }
      }
    }
    __syncthreads();
    // process overflow for this bid (snapshot taken at start, but overflow may have grown; re-read for second pass to catch arrivals before tile done)
    // we already processed initial snapshot my_ov; if new arrivals arrived during processing, they will be handled via re-enqueue, not here
    for(int idx=tid; idx<my_ov; idx+=blockDim.x){
      int pid = ov_task[bid*OVERFLOW_PB+idx];
      if(!al[pid]) continue;
      int steps=sc[pid]; if(steps>=dd.max_steps) continue;
      float pos[3]; pos[0]=px[pid]; pos[1]=py[pid]; if(NDIM==3&&pz) pos[2]=pz[pid]; else pos[2]=0.f;
      if(!inside_regular_f(pos,dd.dims,NDIM)){ if(al[pid]){ al[pid]=0; atomicAdd(unfinished,-1);} continue; }
      bool is_alive=true; bool moved=false;
      while(steps < dd.max_steps && is_alive){
        if(!inside_tile_f(pos,x0,y0,z0,x1,y1,z1,NDIM)) break;
        float nxt[3]; float k1[3],k2[3],k3[3],k4[3],tmp[3];
        if(dd.integrator==0){ vel_at_sh_or_global(sh_tile,tx,ty,tz,x0,y0,z0,dd.vel_uvw,dd.surf,dd.dims,pos,k1,NDIM,x1,y1,z1); for(int d=0;d<NDIM;++d) nxt[d]=pos[d]+dd.dt*k1[d]; if(NDIM==2) nxt[2]=0; }
        else { vel_at_sh_or_global(sh_tile,tx,ty,tz,x0,y0,z0,dd.vel_uvw,dd.surf,dd.dims,pos,k1,NDIM,x1,y1,z1); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k1[d]; vel_at_sh_or_global(sh_tile,tx,ty,tz,x0,y0,z0,dd.vel_uvw,dd.surf,dd.dims,tmp,k2,NDIM,x1,y1,z1); for(int d=0;d<3;++d) tmp[d]=pos[d]+0.5f*dd.dt*k2[d]; vel_at_sh_or_global(sh_tile,tx,ty,tz,x0,y0,z0,dd.vel_uvw,dd.surf,dd.dims,tmp,k3,NDIM,x1,y1,z1); for(int d=0;d<3;++d) tmp[d]=pos[d]+dd.dt*k3[d]; vel_at_sh_or_global(sh_tile,tx,ty,tz,x0,y0,z0,dd.vel_uvw,dd.surf,dd.dims,tmp,k4,NDIM,x1,y1,z1); for(int d=0;d<3;++d) nxt[d]=pos[d]+dd.dt/6.f*(k1[d]+2.f*k2[d]+2.f*k3[d]+k4[d]); }
        if(!inside_regular_f(nxt,dd.dims,NDIM)){ is_alive=false; break; }
        pos[0]=nxt[0]; pos[1]=nxt[1]; if(NDIM==3) pos[2]=nxt[2]; steps++;
        if(!inside_tile_f(pos,x0,y0,z0,x1,y1,z1,NDIM)){ moved=true; break; }
        if(steps>=dd.max_steps) break;
      }
      px[pid]=pos[0]; py[pid]=pos[1]; if(NDIM==3&&pz) pz[pid]=pos[2]; sc[pid]=steps;
      if(!is_alive){ al[pid]=0; atomicAdd(unfinished,-1); }
      else if(steps>=dd.max_steps){ al[pid]=0; atomicAdd(unfinished,-1); }
      else if(moved){
        int ix=clamp_i((int)floorf(pos[0]),0,dd.dims[0]-1),iy=clamp_i((int)floorf(pos[1]),0,dd.dims[1]-1),iz=(NDIM==3?clamp_i((int)floorf(pos[2]),0,dd.dims[2]-1):0); int dbx=min(ix/dd.block_size[0],dd.n_blocks[0]-1),dby=min(iy/dd.block_size[1],dd.n_blocks[1]-1),dbz=(NDIM==3?min(iz/dd.block_size[2],dd.n_blocks[2]-1):0); int dst=dbx+dd.n_blocks[0]*(dby+dd.n_blocks[1]*dbz);
        int oidx=atomicAdd(&ov_cnt[dst],1);
        if(oidx < OVERFLOW_PB) ov_task[dst*OVERFLOW_PB+oidx]=pid;
        if(dst!=bid){ if(atomicExch(&pend[dst],1)==0){ int qid=dst % nQ; mpmc_enqueue(&qs[qid],dst);} }
      }
    }
    __syncthreads();
  }
}

int codata_opt_num_workers_for_device(int integ){ cudaDeviceProp p{}; int dev=0; cudaGetDevice(&dev); cudaGetDeviceProperties(&p,dev); int nSM=p.multiProcessorCount? p.multiProcessorCount:56; if(integ==0) return nSM*3; else return nSM*1; }
size_t codata_opt_shmem_bytes(int b,int g,int ndim){ int tx=b+1,ty=b+1,tz=(ndim==3?b+1:1); size_t tile=(size_t)tx*ty*tz*sizeof(float4); return tile; }
void codata_interleave_velocities_float4(const double* hu,const double* hv,const double* hw,size_t n,float4* out){ for(size_t i=0;i<n;++i){ out[i].x=float(hu[i]); out[i].y=float(hv?hv[i]:0); out[i].z=float(hw?hw[i]:0); out[i].w=0.f; } }
void codata_interleave_velocities_float4_f(const float* hu,const float* hv,const float* hw,size_t n,float4* out){ for(size_t i=0;i<n;++i){ out[i].x=hu[i]; out[i].y=hv?hv[i]:0; out[i].z=hw?hw[i]:0; out[i].w=0.f; } }
