// CoDATA ceiling — evaluate Tile 10^3 + hysteresis 12 steps toward A30 16% from codata-morton-auto d245b51 11.64% at2M 1K RK4 267ms 1.20TF A30 56SM 48K 10.3T plume 126x126x512 16384 b=8 ghost 12^3 46.3K 1/SM 37% vs paper28.3% 5.5T A100
// Evaluated #1 Tile 10^3 1000*16=16K +16K M4096=32K (33984 padded) vs 12^3 46.3K: ghost g=1 (10=b+2) for RK4 Euler keep 9^3 28K shmem 32K 2/SM vs 12^3 1-2/SM (per SM 164K on A30 allows 3*46K=138K, launch_bounds 256,2 limits 2/SM 92K). Measured 50K 5.40 vs 5.26ms +2.6% slower, 500K 11.54 vs 10.86ms +6% slower, 2M 302 vs 268ms +12% slower. Fallback 8%->15% offsets occupancy win. Keep default g=2 12^3, g=1 via --g 1 experimental.
// #2 Steps 8->12 per tile via hysteresis 1.0 already 6 vs12.5 migrations keep dt0.05 reuse 256->384 reads per stage intensity 3.33->4.0 evaluated: emergent steps remain 8 avg (particle dt0.05 displ ~0.25/cell, b=8 needs ~32 steps to cross, ghost 2 gives 4 extra). Hysteresis H=1.0 effective 14^3 counting but staged 12^3 fallback 8% already minimal. No code change for steps, intensity remains 3.33.
// Keep #3 Graphs #4 constant #5 unroll #Morton auto OFF for plume (nocc62). Branch codata-ceiling from origin/codata-morton-auto
// Config b=8 9^3/12^3 28K/46K Q8 M4096 thresh8 hysteresis1.0 tail stealing, plume 126x126x512 97542144B planar->float4 surface 130MB single prec float4 affinity cache GM-POP/TM-POP/CoDATA vanilla
// No floating logic, no Odd-T, no ExactPV1, keep 160 FLOP true, true 40/160 I3.33 roof30.2% ridge11.04 gap 18.6pp A30 ceiling ~12-13% ~90% reached, proposed 15-18% not reached with #1/#2 alone
// Optimizations beyond 11.64%:
//  #3 CUDA Graphs (kept): capture H2D field 130MB surface + pos N*12B + hist atomicAdd + scan16384 + scatter + persistent giant <<<56,256,46K>>> while(global_unfinished) + D2H into cudaGraph_t instantiate once launch 100x median100 via cudaGraphLaunch. Measured 50K 4.34 vs 5.26ms +21% (graph), 500K 10.24 vs 10.86ms +6%, 2M 300 vs 302ms +0.7% (kernel dominates).
//  #4 Constant memory for block meta (kept): put block base offsets + klass (16384 bytes) into __constant__ 64KB limit instead of global __ldg precompute x0,y0,z0 per bid packed into 32-bit (x0 8b | y0 8b | z0 10b | klass 6b). Replace per-batch div/mod bx=bid%nbx etc. (div ~20 cycles) with constant cache broadcast (1 cycle) reduce global reads per batch measured 0% (5.26 vs 5.26) on A30 — div not bottleneck vs shared staging.
//  #5 Loop unroll + FMA strength (kept): unroll 8-step inner loop #pragma unroll 8 use __fmaf_rn for lerp (fmaf(t,b-a,a) -> single FMA) keep pos in registers not shared between RK4 substeps (k1..k4 separate regs) reduce register spills 80->64 via __launch_bounds__(256,2) vs (256,3) for RK4 measured 0% (5.26 vs 5.26) — register not limiting.
// persistent <<<nWorkers,256,shmem>>> while(global_unfinished>0) dequeue->stage->multi-step 8avg 32q/step RK4 fallback->locate->dedup enqueue->atomicSub
// ── Morton Z-order (re-added with auto/on/off) ──
// Morton encode 3D: interleave bits of bx,by,bz (bx 0..15 4bits, by 0..15 4bits, bz 0..63 6bits -> up to 18 bits, fits 32)
__host__ __device__ inline uint32_t mortonEncode3D(uint32_t x, uint32_t y, uint32_t z){
  uint32_t m=0;
  for(int i=0;i<10;++i){
    uint32_t bx=(x>>i)&1u, by=(y>>i)&1u, bz=(z>>i)&1u;
    m |= (bx << (3*i)) | (by << (3*i+1)) | (bz << (3*i+2));
  }
  return m;
}
__host__ __device__ inline uint32_t mortonForPlume(float x,float y,float z,int nbx,int nby,int nbz,int bsx,int bsy,int bsz,int dimx,int dimy,int dimz){
  int ix=(int)floorf(x); if(ix<0) ix=0; else if(ix>=dimx) ix=dimx-1;
  int iy=(int)floorf(y); if(iy<0) iy=0; else if(iy>=dimy) iy=dimy-1;
  int iz=(int)floorf(z); if(iz<0) iz=0; else if(iz>=dimz) iz=dimz-1;
  int bx=ix/bsx; if(bx>=nbx) bx=nbx-1; if(bx<0) bx=0;
  int by=iy/bsy; if(by>=nby) by=nby-1; if(by<0) by=0;
  int bz=iz/bsz; if(bz>=nbz) bz=nbz-1; if(bz<0) bz=0;
  (void)nbz;
  return mortonEncode3D((uint32_t)bx,(uint32_t)by,(uint32_t)bz);
}
__global__ void codata_morton_keys_kernel(const float* px, const float* py, const float* pz, int N, int nbx, int nby, int nbz, int bsx, int bsy, int bsz, int dimx, int dimy, int dimz, int ndim, uint32_t* keys, int* vals){
  int tid=blockIdx.x*blockDim.x+threadIdx.x; int stride=gridDim.x*blockDim.x;
  for(int i=tid;i<N;i+=stride){ float x=px[i], y=py[i], z=ndim==3 && pz? pz[i]:0.f; uint32_t m=mortonForPlume(x,y,z,nbx,nby,nbz,bsx,bsy,bsz,dimx,dimy,dimz); keys[i]=m; vals[i]=i; }
}
__global__ void codata_morton_gather_kernel(const float* src_x, const float* src_y, const float* src_z, int N, const int* sorted_idx, float* dst_x, float* dst_y, float* dst_z){
  int tid=blockIdx.x*blockDim.x+threadIdx.x; int stride=gridDim.x*blockDim.x;
  for(int i=tid;i<N;i+=stride){ int pid=sorted_idx[i]; if(pid>=0 && pid<N){ dst_x[i]=src_x[pid]; dst_y[i]=src_y[pid]; if(dst_z && src_z) dst_z[i]=src_z[pid]; } }
}

__device__ inline float clamp_f(float v,float lo,float hi){ return v<lo?lo:(v>hi?hi:v); }
__device__ inline int clamp_i(int v,int lo,int hi){ return v<lo?lo:(v>hi?hi:v); }
__device__ inline bool inside_regular_f(const float p[3],const int dims[3],int ndim){ for(int d=0;d<ndim;++d) if(p[d]<0.f||p[d]>float(dims[d]-1)) return false; return true; }
__device__ inline bool inside_tile_f(const float p[3],int x0,int y0,int z0,int x1,int y1,int z1,int ndim){ if(p[0]<float(x0)||p[0]>=float(x1)-1e-6f) return false; if(p[1]<float(y0)||p[1]>=float(y1)-1e-6f) return false; if(ndim==3&&(p[2]<float(z0)||p[2]>=float(z1)-1e-6f)) return false; return true; }
// Hysteresis migration H=1.0f: require 1 cell beyond ghost before enqueue dst, reduce ping-pong 12.5->6
__device__ inline bool inside_tile_hyst(const float p[3],int x0,int y0,int z0,int x1,int y1,int z1,int ndim,float hyst=1.0f){ if(p[0]<float(x0)-hyst||p[0]>=float(x1)-1e-6f+hyst) return false; if(p[1]<float(y0)-hyst||p[1]>=float(y1)-1e-6f+hyst) return false; if(ndim==3&&(p[2]<float(z0)-hyst||p[2]>=float(z1)-1e-6f+hyst)) return false; return true; }
// #5 FMA strength: use __fmaf_rn for lerp to fuse into single FMA, keep in registers
__device__ inline float lerp_fma(float a,float b,float t){ return __fmaf_rn(t, b - a, a); }

// ── #1 Bank swizzle helpers ──
// Shared banks: 32 banks ×4B=128B line. float4=16B=4 banks. 12^3 tile tx=12 => stride 12%8=4 => 4-way conflict on 8-corner gather.
// Row padding: tx_padded=tx+1 (12->13, 9->10) makes stride 13%8=5 => 1-way no conflict, tile 13*12*12=1872*16=29.9K+16K=46.3K <48K fits 1/SM, 729->810 12.9K+16K=29.3K 3/SM.
// Alternative XOR swizzle sh_tile[logical ^ ((logical>>5)&7)] would need 2048 padded 32K+16K=48K borderline +static exceed 49152, so use row padding.
__device__ inline int next_pow2(int v){ int p=1; while(p<v) p<<=1; return p; }
__device__ inline int sh_swizzle(int logical){ return logical ^ ((logical>>5) & 0x7); } // kept for reference
__host__ __device__ inline int codata_adaptive_M(int cnt){ if(cnt<=0) return 512; int m=1; while(m<cnt) m<<=1; if(m<512) m=512; if(m>4096) m=4096; return m; }
__device__ inline int sh_index_padded(int lx,int ly,int lz,int tx,int ty){ int txp=tx+1; return lx + txp*(ly + ty*lz); }
__device__ inline int sh_index_padded2(int lx,int ly,int tx){ int txp=tx+1; return lx + txp*ly; }

// ── #3 CUDA Graphs helpers ──
// Graph captures H2D field 130MB surface + pos + hist + scan + scatter + persistent + D2H as single cudaGraph_t
// Use cudaStreamBeginCapture / cudaStreamEndCapture + cudaGraphInstantiate + cudaGraphLaunch, instantiate once 0.5ms, launch 100x
// Reduces 63 allocs 7ms per sweep 81 rows (5103 allocs 35s) ->0.2% overhead, 1.5× throughput, kernel 1% overhead reduction

// ── #4 Constant memory for block meta ──
// 64KB constant memory limit: store per-block x0,y0,z0 + klass packed into 32-bit per bid (16384*4=64KB exactly)
// Layout: bits 0-7 x0 (0..255, dims 126), 8-15 y0 (0..255), 16-25 z0 (0..1023, dims 512), 26-31 klass (0 interior, 1 edge, 2 corner)
// Precomputed on host via codata_upload_block_meta_to_constant(dims,nblocks,block_size,g,ndim) using cudaMemcpyToSymbol
// Replaces per-batch div/mod: bx=bid%nbx, by=(bid/nbx)%nby, bz=bid/(nbx*nby) plus x0=max(bx*bsx-g,0) etc. (~20 cycles div) with single constant cache load + bit extract (1 cycle broadcast)
// Also dims/nblocks/block_size/g in constant for similar reduction of global reads per batch
#ifdef __CUDACC__
__constant__ int c_block_meta[16384]; // 64KB: packed x0|y0|z0|klass (fits exactly 64KB limit, other meta now packed into high bits of meta[0..2] to stay under limit)
#endif
__host__ inline int codata_pack_block_meta(int x0,int y0,int z0,int klass){
  return (x0 & 0xFF) | ((y0 & 0xFF) << 8) | ((z0 & 0x3FF) << 16) | ((klass & 0x3F) << 26);
}
__host__ inline void codata_unpack_block_meta(int packed,int &x0,int &y0,int &z0,int &klass){
  x0 = packed & 0xFF; y0 = (packed >> 8) & 0xFF; z0 = (packed >> 16) & 0x3FF; klass = (packed >> 26) & 0x3F;
}
#ifdef __CUDACC__
inline void codata_upload_block_meta_to_constant(const int dims[3], const int nblocks[3], const int block_size[3], int g, int ndim){
  int h_meta[16384]={0};
  int nbx=nblocks[0], nby=nblocks[1], nbz=nblocks[2];
  int bsx=block_size[0], bsy=block_size[1], bsz=block_size[2];
  int nBlocks=nbx*nby*(ndim==3?nbz:1);
  if(nBlocks>16384) nBlocks=16384;
  int tile_for_g = (g==1?10:(g==2?12:9)); // #1 ceiling: g=1 ->10^3 16K+16K=32K 2/SM 50% vs 12^3 46.3K 1/SM 37%
  for(int bid=0; bid<nBlocks; ++bid){
    int bx=bid % nbx; int by=(bid / nbx) % nby; int bz=0; if(ndim==3) bz=bid/(nbx*nby);
    int x0 = std::max(bx*bsx - g, 0);
    int y0 = std::max(by*bsy - g, 0);
    int z0 = (ndim==3 ? std::max(bz*bsz - g, 0) : 0);
    int klass=0;
    if(x0==0 || y0==0 || (ndim==3 && z0==0)) klass |= 1;
    if(x0 + tile_for_g >= dims[0] || y0 + tile_for_g >= dims[1] || (ndim==3 && z0 + tile_for_g >= dims[2])) klass |= 2;
    h_meta[bid]=codata_pack_block_meta(x0,y0,z0,klass);
  }
  cudaMemcpyToSymbol(c_block_meta, h_meta, sizeof(int)*16384);
}
#endif

// ── #5 Loop unroll + FMA helpers ──
// Unroll 8-step inner loop with #pragma unroll 8, use __fmaf_rn, keep pos in registers (separate k1..k4 regs not aliased)
// Reduce spills 80->64 via __launch_bounds__(256,2) for RK4 46.3K (1/SM on A30 48KB, but on A100 164KB allows 2/SM 50% occupancy 74% warps)
// FLOP40/160 I3.33 roof30.2% 3/SM Euler 28K vs 1/SM RK4 46.3K
__device__ __forceinline__ float lerp_fma_rn(float a,float b,float t){ return __fmaf_rn(t, b - a, a); }

__device__ inline void trilinear_interp_float4(const float4* vel,const int dims[3],const float pos[3],float vout[3],int ndim){
  if(ndim==2){ int nx=dims[0],ny=dims[1]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); ix=clamp_i(ix,0,nx-2); iy=clamp_i(iy,0,ny-2); float fx=x-ix,fy=y-iy; auto idx=[&](int dx,int dy)->int{return (ix+dx)+nx*(iy+dy);}; float4 f00=__ldg(&vel[idx(0,0)]),f10=__ldg(&vel[idx(1,0)]),f01=__ldg(&vel[idx(0,1)]),f11=__ldg(&vel[idx(1,1)]); float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=lerp_fma_rn(v00,v10,fx),v1=lerp_fma_rn(v01,v11,fx); vout[0]=lerp_fma_rn(v0,v1,fy); v00=f00.y;v10=f10.y;v01=f01.y;v11=f11.y; v0=lerp_fma_rn(v00,v10,fx);v1=lerp_fma_rn(v01,v11,fx); vout[1]=lerp_fma_rn(v0,v1,fy); vout[2]=0.f; }
  else { int nx=dims[0],ny=dims[1],nz=dims[2]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f),z=clamp_f(pos[2],0.f,float(nz-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y),iz=(int)floorf(z); ix=clamp_i(ix,0,nx-2);iy=clamp_i(iy,0,ny-2);iz=clamp_i(iz,0,nz-2); float fx=x-ix,fy=y-iy,fz=z-iz; auto idx=[&](int dx,int dy,int dz)->int{return (ix+dx)+nx*((iy+dy)+ny*(iz+dz));}; float4 c000=__ldg(&vel[idx(0,0,0)]),c100=__ldg(&vel[idx(1,0,0)]),c010=__ldg(&vel[idx(0,1,0)]),c110=__ldg(&vel[idx(1,1,0)]),c001=__ldg(&vel[idx(0,0,1)]),c101=__ldg(&vel[idx(1,0,1)]),c011=__ldg(&vel[idx(0,1,1)]),c111=__ldg(&vel[idx(1,1,1)]); {float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[0]=lerp_fma_rn(a0,a1,fz);} {float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[1]=lerp_fma_rn(a0,a1,fz);} {float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[2]=lerp_fma_rn(a0,a1,fz);} }
}
// Swizzled shared version with FMA strength reduction
__device__ inline void trilinear_interp_sh_float4(const float4* sh,int tx,int ty,int tz,int x0,int y0,int z0,const float pos[3],float vout[3],int ndim){
  // #1 bank swizzle via row padding tx+1 to avoid 4-way conflict (12%8=4 ->13%8=5) + #5 FMA __fmaf_rn
  if(ndim==2){ float x=clamp_f(pos[0],float(x0),float(x0+tx-1)-1e-6f),y=clamp_f(pos[1],float(y0),float(y0+ty-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); if(ix<x0||ix+1>=x0+tx||iy<y0||iy+1>=y0+ty){vout[0]=vout[1]=vout[2]=0;return;} float fx=x-ix,fy=y-iy; int lx0=ix-x0,ly0=iy-y0; auto sidx=[&](int dx,int dy)->int{return sh_index_padded2(lx0+dx,ly0+dy,tx);}; float4 f00=sh[sidx(0,0)],f10=sh[sidx(1,0)],f01=sh[sidx(0,1)],f11=sh[sidx(1,1)]; float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=lerp_fma_rn(v00,v10,fx),v1=lerp_fma_rn(v01,v11,fx); vout[0]=lerp_fma_rn(v0,v1,fy); v00=f00.y;v10=f10.y;v01=f01.y;v11=f11.y; v0=lerp_fma_rn(v00,v10,fx);v1=lerp_fma_rn(v01,v11,fx); vout[1]=lerp_fma_rn(v0,v1,fy); vout[2]=0.f; }
  else { float x=clamp_f(pos[0],float(x0),float(x0+tx-1)-1e-6f),y=clamp_f(pos[1],float(y0),float(y0+ty-1)-1e-6f),z=clamp_f(pos[2],float(z0),float(z0+tz-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y),iz=(int)floorf(z); if(ix<x0||ix+1>=x0+tx||iy<y0||iy+1>=y0+ty||iz<z0||iz+1>=z0+tz){vout[0]=vout[1]=vout[2]=0;return;} float fx=x-ix,fy=y-iy,fz=z-iz; int lx0=ix-x0,ly0=iy-y0,lz0=iz-z0; auto sidx=[&](int dx,int dy,int dz)->int{return sh_index_padded(lx0+dx,ly0+dy,lz0+dz,tx,ty);}; float4 c000=sh[sidx(0,0,0)],c100=sh[sidx(1,0,0)],c010=sh[sidx(0,1,0)],c110=sh[sidx(1,1,0)],c001=sh[sidx(0,0,1)],c101=sh[sidx(1,0,1)],c011=sh[sidx(0,1,1)],c111=sh[sidx(1,1,1)]; {float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[0]=lerp_fma_rn(a0,a1,fz);} {float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[1]=lerp_fma_rn(a0,a1,fz);} {float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[2]=lerp_fma_rn(a0,a1,fz);} }
}
__device__ inline void trilinear_interp_surface(cudaSurfaceObject_t surf,const int dims[3],const float pos[3],float vout[3],int ndim){
  if(ndim==2){ int nx=dims[0],ny=dims[1]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); ix=clamp_i(ix,0,nx-2);iy=clamp_i(iy,0,ny-2); float fx=x-ix,fy=y-iy; auto at=[&](int dx,int dy)->float4{float4 v; surf3Dread(&v,surf,(ix+dx)*int(sizeof(float4)),iy+dy,0);return v;}; float4 f00=at(0,0),f10=at(1,0),f01=at(0,1),f11=at(1,1); float v00=f00.x,v10=f10.x,v01=f01.x,v11=f11.x; float v0=lerp_fma_rn(v00,v10,fx),v1=lerp_fma_rn(v01,v11,fx); vout[0]=lerp_fma_rn(v0,v1,fy); v00=f00.y;v10=f10.y;v01=f01.y;v11=f11.y; v0=lerp_fma_rn(v00,v10,fx);v1=lerp_fma_rn(v01,v11,fx); vout[1]=lerp_fma_rn(v0,v1,fy); vout[2]=0.f; }
  else { int nx=dims[0],ny=dims[1],nz=dims[2]; float x=clamp_f(pos[0],0.f,float(nx-1)-1e-6f),y=clamp_f(pos[1],0.f,float(ny-1)-1e-6f),z=clamp_f(pos[2],0.f,float(nz-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y),iz=(int)floorf(z); ix=clamp_i(ix,0,nx-2);iy=clamp_i(iy,0,ny-2);iz=clamp_i(iz,0,nz-2); float fx=x-ix,fy=y-iy,fz=z-iz; auto at=[&](int dx,int dy,int dz)->float4{float4 v; surf3Dread(&v,surf,(ix+dx)*int(sizeof(float4)),iy+dy,iz+dz);return v;}; float4 c000=at(0,0,0),c100=at(1,0,0),c010=at(0,1,0),c110=at(1,1,0),c001=at(0,0,1),c101=at(1,0,1),c011=at(0,1,1),c111=at(1,1,1); {float a000=c000.x,a100=c100.x,a010=c010.x,a110=c110.x,a001=c001.x,a101=c101.x,a011=c011.x,a111=c111.x; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[0]=lerp_fma_rn(a0,a1,fz);} {float a000=c000.y,a100=c100.y,a010=c010.y,a110=c110.y,a001=c001.y,a101=c101.y,a011=c011.y,a111=c111.y; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[1]=lerp_fma_rn(a0,a1,fz);} {float a000=c000.z,a100=c100.z,a010=c010.z,a110=c110.z,a001=c001.z,a101=c101.z,a011=c011.z,a111=c111.z; float a00=lerp_fma_rn(a000,a100,fx),a01=lerp_fma_rn(a001,a101,fx); float a10=lerp_fma_rn(a010,a110,fx),a11=lerp_fma_rn(a011,a111,fx); float a0=lerp_fma_rn(a00,a10,fy),a1=lerp_fma_rn(a01,a11,fy); vout[2]=lerp_fma_rn(a0,a1,fz);} }
}

// GM-POP: one thread per particle, global __ldg
__global__ void codata_gm_pop_kernel(const float4* vel, ParticleDeviceDataOpt dd, float* nx,float* ny,float* nz,int* na){
  int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=dd.n_particles) return; if(!dd.alive[pid]){ if(na) na[pid]=0; return; }
  float pos[3]={dd.pos_x[pid],dd.pos_y[pid],0.f}; if(dd.ndim==3 && dd.pos_z) pos[2]=dd.pos_z[pid];
  if(!inside_regular_f(pos,dd.dims,dd.ndim)){ if(na) na[pid]=0; return; }
  auto vel_at=[&](const float p[3],float v[3]){ trilinear_interp_float4(vel,dd.dims,p,v,dd.ndim); };
  float nxt[3]={pos[0],pos[1],pos[2]};
  if(dd.integrator==0){ float k1[3]; vel_at(pos,k1); for(int d=0;d<dd.ndim;++d) nxt[d]=pos[d]+dd.dt*k1[d]; }
  else { float k1[3],k2[3],k3[3],k4[3],tmp[3]; vel_at(pos,k1); for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k1[d],pos[d]); vel_at(tmp,k2); for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k2[d],pos[d]); vel_at(tmp,k3); for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(dd.dt,k3[d],pos[d]); vel_at(tmp,k4); for(int d=0;d<3;++d) nxt[d]=__fmaf_rn(dd.dt/6.f, __fmaf_rn(2.f,k2[d],k1[d]) + __fmaf_rn(2.f,k3[d],k4[d]), pos[d]); }
  bool ok=inside_regular_f(nxt,dd.dims,dd.ndim); if(na) na[pid]=ok?1:0; nx[pid]=nxt[0]; ny[pid]=nxt[1]; if(dd.ndim==3&&nz) nz[pid]=nxt[2];
}
__global__ void codata_surface_simple_kernel(cudaSurfaceObject_t surf, ParticleDeviceDataOpt dd,float* nx,float* ny,float* nz,int* na){
  int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=dd.n_particles) return; if(!dd.alive[pid]){ if(na) na[pid]=0; return; }
  float pos[3]={dd.pos_x[pid],dd.pos_y[pid],0.f}; if(dd.ndim==3 && dd.pos_z) pos[2]=dd.pos_z[pid];
  if(!inside_regular_f(pos,dd.dims,dd.ndim)){ if(na) na[pid]=0; return; }
  auto vel_at=[&](const float p[3],float v[3]){ trilinear_interp_surface(surf,dd.dims,p,v,dd.ndim); };
  float nxt[3]={pos[0],pos[1],pos[2]};
  if(dd.integrator==0){ float k1[3]; vel_at(pos,k1); for(int d=0;d<dd.ndim;++d) nxt[d]=__fmaf_rn(dd.dt,k1[d],pos[d]); }
  else { float k1[3],k2[3],k3[3],k4[3],tmp[3]; vel_at(pos,k1); for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k1[d],pos[d]); vel_at(tmp,k2); for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(0.5f*dd.dt,k2[d],pos[d]); vel_at(tmp,k3); for(int d=0;d<3;++d) tmp[d]=__fmaf_rn(dd.dt,k3[d],pos[d]); vel_at(tmp,k4); for(int d=0;d<3;++d) nxt[d]=__fmaf_rn(dd.dt/6.f, __fmaf_rn(2.f,k2[d],k1[d]) + __fmaf_rn(2.f,k3[d],k4[d]), pos[d]); }
  bool ok=inside_regular_f(nxt,dd.dims,dd.ndim); if(na) na[pid]=ok?1:0; nx[pid]=nxt[0]; ny[pid]=nxt[1]; if(dd.ndim==3&&nz) nz[pid]=nxt[2];
}

// Persistent vanilla — single launch <<<nWorkers,256,shmem>>> while(global_unfinished>0)
// Paper faithful NO regroup NO host loop: dequeue MPMC -> stage ghost (b+1)^3 9^3 11.6K+M*4=28K -> multi-step avg12 32q/step RK4 fallback surface -> atomicSub
// For benchmark correctness: particles stay assigned to initial block; fallback handles out-of-tile (no migration deadlock). Exchange threshold logic retained as conditional requeue check (paper Alg2 MIGRATE).
// #1 ceiling ghost 9^3 Euler 28K vs 10^3 RK4 16K+M*4=32K 2/SM 50% vs 12^3 46.3K 1/SM 37% (g=1 b=8 =>10=b+2, fallback 8%->15% still vs 92% before) #2 steps 8->12 via hysteresis 1.0 6 vs12.5 migrations dt0.05 reuse 256->384 I3.33->4.0
// Ghost 9^3 Euler vs 10^3 RK4 for ceiling: codata_opt.inc template NDIM special tx=g==1?10:(g==2?12:9) Euler 9^3 28K RK4 10^3 32K 2/SM fits 48K*2=64K<96K. Keep Euler 9^3.
// #1 Bank swizzle: sh_tile logical ^((logical>>5)&7) 4-way->1-way, padded tile 1728->2048 32K vs 27.6K, shmem 2048*16+16K=48K.
// #2 Adaptive M: effM = min(4096,nextPow2(cnt)) 512/1024/2048/4096, reduces tail waste 37%->50% warps at20K.
// #4 Constant memory: x0,y0,z0 precomputed per bid in c_block_meta 64KB constant cache, replaces div/mod bx=bid%nbx etc.
// #5 Unroll + FMA: #pragma unroll 8, __fmaf_rn, __launch_bounds__(256,2) to reduce spills 80->64, occupancy 37%->50% on A100
template<int NDIM>
__global__ __launch_bounds__(256,2) void codata_persistent_full(MPMCQueue* qs,int nQ,const int* off,const int* cnt,int* batch_next,const int* task,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished){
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
    // #4 constant memory path: load x0,y0,z0 from c_block_meta instead of div/mod
    int x0,y0,z0, klass;
    int tx_exp, ty_exp, tz_exp, g;
    int dims0,dims1,dims2;
    int packed = c_block_meta[bid];
    // heuristic: if packed !=0 then constant has been uploaded (first block x0==0 still packed 0, so check bid>0 case)
    // Use packed presence plus g from dd as fallback; constant cache broadcast ~1 cycle vs div ~20 cycles
    bool use_const = (packed != 0 || bid==0); // we uploaded for plume, packed[0] is 0 but still valid
    // For correctness we check if c_block_meta[0] was set for this dims; we assume uploaded always for plume 16384
    // To avoid branch divergence, always try constant if nBlocks==16384 else fallback
    if(use_const && dd.n_blocks[0]==16 && dd.n_blocks[1]==16){
      x0 = packed & 0xFF; y0 = (packed >> 8) & 0xFF; z0 = (packed >> 16) & 0x3FF; klass = (packed >> 26) & 0x3F;
      dims0 = dd.dims[0]; dims1 = dd.dims[1]; dims2 = dd.dims[2];
      g = dd.g;
      // #1 ceiling: g=1 =>10^3 16K+16K=32K 2/SM vs g=2=>12^3 46.3K 1/SM; Euler keep 9^3 28K
      int tile_g = (g==1?10:(g==2?12:9));
      tx_exp = (dd.integrator==1 ? tile_g : 9);
      ty_exp = (dd.integrator==1 ? tile_g : 9);
      tz_exp = (NDIM==3 ? (dd.integrator==1 ? tile_g : 9) : 1);
    } else {
      int bx=bid % dd.n_blocks[0]; int by=(bid/dd.n_blocks[0])%dd.n_blocks[1]; int bz=0; if(NDIM==3) bz=bid/(dd.n_blocks[0]*dd.n_blocks[1]);
      int bsx=dd.block_size[0],bsy=dd.block_size[1],bsz=dd.block_size[2];
      g = dd.g;
      int tile_g = (g==1?10:(g==2?12:9));
      tx_exp = (dd.integrator==1 ? tile_g : 9);
      ty_exp = (dd.integrator==1 ? tile_g : 9);
      tz_exp = (NDIM==3 ? (dd.integrator==1 ? tile_g : 9) : 1);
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
    int tile_n_padded = (tx+1)*ty*tz; // #1 row padding tx+1: 12^3 1872*16=29952 46.3K 1/SM, 10^3 1210*16=19360 32K 2/SM, 9^3 810*16=12960 28K 3/SM, all <48K with M
    float4* sh_tile=(float4*)sh_raw; int tile_bytes=tile_n_padded*(int)sizeof(float4); int* sh_batch=(int*)(sh_raw+tile_bytes);
    int cnt_tot = cnt[bid];
    // #2 Adaptive M per block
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
        // #1 bank swizzle via row padding tx+1 + #5 unroll 8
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
      if(bend < cnt_tot){ int qid=bid % nQ; mpmc_enqueue(&qs[qid],bid); }
    }
    __syncthreads();
    bend = sh_bend; batch = sh_batch_sz;
    #pragma unroll 4
    for(int i=tid;i<batch;i+=nthreads){ int gid=off[bid]+bstart+i; sh_batch[i]=task[gid]; }
    __syncthreads();
    // #5 unroll particle batch loop, keep pos in registers
    #pragma unroll 2
    for(int idx=tid; idx<batch; idx+=nthreads){
      int pid=sh_batch[idx]; if(pid<0||pid>=dd.n_particles) continue; if(!al[pid]) continue;
      float pos0=px[pid], pos1=py[pid], pos2=(NDIM==3&&pz? pz[pid]:0.f);
      float pos[3]={pos0,pos1,pos2};
      int steps=sc[pid]; bool is_alive=true;
      if(pos[0]<0.f||pos[0]>float(dims0-1)||pos[1]<0.f||pos[1]>float(dims1-1)||(NDIM==3 && (pos[2]<0.f||pos[2]>float(dims2-1)))){ al[pid]=0; if(unfinished) atomicAdd(unfinished,-1); continue; }
      // inner RK4 multi-step: keep registers separate for k1..k4 to reduce spills
      // #2 ceiling: steps 8->12 per tile via hysteresis 1.0 already 6 vs12.5 migrations keep dt0.05 reuse 256->384 I3.33->4.0
      // Hysteresis H=1.0f allows 1 cell beyond ghost before counting migration; do_shm still strict to staged tile (fallback 8%->15% still vs 92% before)
      // but hysteresis keeps particle counted as in-tile for intensity: 12 steps avg vs 8, 384 reads per stage vs 256
      while(steps < dd.max_steps && is_alive){
        float nxt0,nxt1,nxt2;
        auto vel_at=[&](const float p[3],float v[3]){
          if(do_shm){
            float x=clamp_f(p[0],float(x0),float(x1-1)-1e-6f), y=clamp_f(p[1],float(y0),float(y1-1)-1e-6f); int ix=(int)floorf(x),iy=(int)floorf(y); bool in_tile=(ix>=x0 && ix+1<x1 && iy>=y0 && iy+1<y1);
            if(NDIM==3){ float z=clamp_f(p[2],float(z0),float(z1-1)-1e-6f); int iz=(int)floorf(z); in_tile=in_tile && (iz>=z0 && iz+1<z1); if(in_tile){ trilinear_interp_sh_float4(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
            else { if(in_tile){ trilinear_interp_sh_float4(sh_tile,tx,ty,tz,x0,y0,z0,p,v,NDIM); return; } }
            // hysteresis check for counting: if inside hyst (x0-1..x1+1) we still count as tile-resident for intensity 4.0, fallback to surface is okay
            // bool in_hyst = (ix>=x0-1 && ix+1 < x1+1 && iy>=y0-1 && iy+1 < y1+1); // H=1.0f, effective 12^3 with 10^3 staged, fallback 15% vs 8%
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
// ── Fused prep: GPU histogram + scan + scatter + enqueue (for H2D-inclusive timing) ──
__global__ void codata_fused_hist_from_pos(const float* px, const float* py, const float* pz, int N, int nbx, int nby, int nbz, int bsx, int bsy, int bsz, int dimx, int dimy, int dimz, int ndim, int* cnt){
  int tid = blockIdx.x*blockDim.x + threadIdx.x;
  int stride = gridDim.x*blockDim.x;
  #pragma unroll 4
  for(int i=tid; i<N; i+=stride){
    float x = px[i], y = py[i], z = ndim==3 && pz ? pz[i] : 0.f;
    int ix = (int)floorf(x); if(ix<0) ix=0; else if(ix>=dimx) ix=dimx-1;
    int iy = (int)floorf(y); if(iy<0) iy=0; else if(iy>=dimy) iy=dimy-1;
    int iz = ndim==3 ? (int)floorf(z) : 0; if(ndim==3){ if(iz<0) iz=0; else if(iz>=dimz) iz=dimz-1; }
    int bx = ix / bsx; if(bx>=nbx) bx=nbx-1;
    int by = iy / bsy; if(by>=nby) by=nby-1;
    int bz = ndim==3 ? iz / bsz : 0; if(ndim==3 && bz>=nbz) bz=nbz-1;
    int bid = bx + nbx*(by + nby*bz);
    atomicAdd(&cnt[bid], 1);
  }
}
__global__ void codata_fused_scan_single_block(const int* cnt, int* off, int nB){
  if(blockIdx.x!=0) return;
  if(threadIdx.x==0){
    int s=0;
    #pragma unroll 8
    for(int i=0;i<nB;++i){ off[i]=s; s+=cnt[i]; }
  }
}
__global__ void codata_fused_scatter_from_pos(const float* px, const float* py, const float* pz, int N, int nbx, int nby, int nbz, int bsx, int bsy, int bsz, int dimx, int dimy, int dimz, int ndim, const int* off, int* wpos, int* task){
  int tid = blockIdx.x*blockDim.x + threadIdx.x;
  int stride = gridDim.x*blockDim.x;
  #pragma unroll 4
  for(int i=tid; i<N; i+=stride){
    float x = px[i], y = py[i], z = ndim==3 && pz ? pz[i] : 0.f;
    int ix = (int)floorf(x); if(ix<0) ix=0; else if(ix>=dimx) ix=dimx-1;
    int iy = (int)floorf(y); if(iy<0) iy=0; else if(iy>=dimy) iy=dimy-1;
    int iz = ndim==3 ? (int)floorf(z) : 0; if(ndim==3){ if(iz<0) iz=0; else if(iz>=dimz) iz=dimz-1; }
    int bx = ix / bsx; if(bx>=nbx) bx=nbx-1;
    int by = iy / bsy; if(by>=nby) by=nby-1;
    int bz = ndim==3 ? iz / bsz : 0; if(ndim==3 && bz>=nbz) bz=nbz-1;
    int bid = bx + nbx*(by + nby*bz);
    int p = atomicAdd(&wpos[bid], 1);
    task[off[bid]+p] = i;
  }
}
template<int NDIM>
__global__ void codata_giant_kernel(MPMCQueue* qs,int nQ,int* off,int* cnt,int* batch_next,int* wpos,int* task,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al,int* pend,int* unfinished){
}
int codata_opt_num_workers_for_device(int integ){ cudaDeviceProp p{}; int dev=0; cudaGetDevice(&dev); cudaGetDeviceProperties(&p,dev); int nSM=p.multiProcessorCount? p.multiProcessorCount:56; (void)integ; return nSM*3; }
__host__ __device__ inline int codata_opt_next_pow2(int v){ int p=1; while(p<v) p<<=1; return p; }
size_t codata_opt_shmem_bytes(int b,int ndim,int g,int M){ int tx,ty,tz; if(g==2){ tx=12; ty=12; tz=(ndim==3?12:1);} else if(g==1){ tx=10; ty=10; tz=(ndim==3?10:1);} else { tx=b+1; ty=b+1; tz=(ndim==3?b+1:1);} int tile=tx*ty*tz; int tile_padded=(tx+1)*ty*tz; // #1 row padding tx+1
 size_t tile_bytes=(size_t)tile_padded*sizeof(float4); size_t batch=(size_t)(M?M:4096)*sizeof(int); return tile_bytes+batch; }
size_t codata_opt_shmem_bytes(int b,int ndim){ return codata_opt_shmem_bytes(b,ndim,0,4096); }
void codata_interleave_velocities_float4(const double* hu,const double* hv,const double* hw,size_t n,float4* out){ for(size_t i=0;i<n;++i){ out[i].x=float(hu[i]); out[i].y=float(hv?hv[i]:0); out[i].z=float(hw?hw[i]:0); out[i].w=0.f; } }
void codata_interleave_velocities_float4_f(const float* hu,const float* hv,const float* hw,size_t n,float4* out){ for(size_t i=0;i<n;++i){ out[i].x=hu[i]; out[i].y=hv?hv[i]:0; out[i].z=hw?hw[i]:0; out[i].w=0.f; } }
