#include <ftk2/particle/codata_particle_cuda.cuh>
#if FTK_HAVE_CUDA && defined(__CUDACC__)
#include <cuda_runtime.h>
#include <cstdio>
#include <algorithm>
#include <vector>
#include <set>
#include <cmath>
#include <cstdint>
#ifndef BLOCK_SLOW
#define BLOCK_SLOW 0
#define BLOCK_MID  1
#define BLOCK_FAST 2
#endif
namespace ftk2 {

// MPMC Vyukov helpers
__device__ bool mpmc_enqueue(MPMCQueue* q,int val){
  while(true){ int pos=atomicAdd(q->enq_pos,0); int idx=pos & q->mask; int seq=atomicAdd(&q->seq[idx],0); int diff=seq-pos; if(diff==0){ if(atomicCAS(q->enq_pos,pos,pos+1)==pos){ q->items[idx]=val; __threadfence(); atomicExch(&q->seq[idx],pos+1); return true; } } else if(diff<0) return false;
#if __CUDA_ARCH__ >= 700
__nanosleep(64);
#endif
 }
}
__device__ int mpmc_dequeue(MPMCQueue* q){
  while(true){ int pos=atomicAdd(q->deq_pos,0); int idx=pos & q->mask; int seq=atomicAdd(&q->seq[idx],0); int diff=seq-(pos+1); if(diff==0){ if(atomicCAS(q->deq_pos,pos,pos+1)==pos){ int v=q->items[idx]; __threadfence(); atomicExch(&q->seq[idx],pos+q->capacity); return v; } } else if(diff<0) return -1;
#if __CUDA_ARCH__ >= 700
__nanosleep(64);
#endif
 }
}
__device__ int mpmc_dequeue_multi(MPMCQueue* qs,int nQ,int seed){ for(int i=0;i<nQ;++i){ int qid=(seed+i)%nQ; int v=mpmc_dequeue(&qs[qid]); if(v!=-1) return v; } return -1; }
__global__ void codata_mpmc_init_seq_kernel(int* seq,int cap){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<cap) seq[i]=i; }

int codata_mpmc_num_queues_for_device(int nBlocks){ (void)nBlocks; return 8; }

void codata_mpmc_create_queues(MPMCQueue* hq,int nQ,int nBlocks){ int cap=1; int need=2*nBlocks; while(cap<need) cap<<=1; for(int i=0;i<nQ;++i){ hq[i].capacity=cap; hq[i].mask=cap-1; cudaMalloc(&hq[i].items,cap*sizeof(int)); cudaMalloc(&hq[i].seq,cap*sizeof(int)); cudaMalloc(&hq[i].enq_pos,sizeof(int)); cudaMalloc(&hq[i].deq_pos,sizeof(int)); int tpb=256; int g=(cap+tpb-1)/tpb; codata_mpmc_init_seq_kernel<<<g,tpb>>>(hq[i].seq,cap); int z=0; cudaMemcpy(hq[i].enq_pos,&z,sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(hq[i].deq_pos,&z,sizeof(int),cudaMemcpyHostToDevice); cudaDeviceSynchronize(); } }
void codata_mpmc_destroy_queues(MPMCQueue* hq,int nQ){ for(int i=0;i<nQ;++i){ cudaFree(hq[i].items); cudaFree(hq[i].seq); cudaFree(hq[i].enq_pos); cudaFree(hq[i].deq_pos); } }
void codata_mpmc_reset_queues(MPMCQueue* d_q,MPMCQueue* h_q,int nQ){ for(int i=0;i<nQ;++i){ int z=0; cudaMemcpy(h_q[i].enq_pos,&z,sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(h_q[i].deq_pos,&z,sizeof(int),cudaMemcpyHostToDevice); int cap=h_q[i].capacity; int tpb=256; int g=(cap+tpb-1)/tpb; codata_mpmc_init_seq_kernel<<<g,tpb>>>(h_q[i].seq,cap);} cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice); cudaDeviceSynchronize(); }

bool codata_surface_create(const float4* hv,const int dims[3],CodataSurfaceField& o){ o.dims[0]=dims[0]; o.dims[1]=dims[1]; o.dims[2]=dims[2]; cudaChannelFormatDesc d=cudaCreateChannelDesc<float4>(); cudaExtent e=make_cudaExtent(dims[0],dims[1],dims[2]); cudaError_t err=cudaMalloc3DArray(&o.arr,&d,e,cudaArraySurfaceLoadStore); if(err!=cudaSuccess){fprintf(stderr,"[surf] malloc %s\n",cudaGetErrorString(err));return false;} cudaMemcpy3DParms p={0}; p.srcPtr=make_cudaPitchedPtr((void*)hv,dims[0]*sizeof(float4),dims[0],dims[1]); p.dstArray=o.arr; p.extent=e; p.kind=cudaMemcpyHostToDevice; err=cudaMemcpy3D(&p); if(err!=cudaSuccess){fprintf(stderr,"[surf] memcpy %s\n",cudaGetErrorString(err)); cudaFreeArray(o.arr); o.arr=nullptr; return false;} cudaResourceDesc rd{}; rd.resType=cudaResourceTypeArray; rd.res.array.array=o.arr; err=cudaCreateSurfaceObject(&o.surf,&rd); if(err!=cudaSuccess){fprintf(stderr,"[surf] surf %s\n",cudaGetErrorString(err)); cudaFreeArray(o.arr); o.arr=nullptr; return false;} return true; }
void codata_surface_destroy(CodataSurfaceField& f){ if(f.surf) cudaDestroySurfaceObject(f.surf); f.surf=0; if(f.arr) cudaFreeArray(f.arr); f.arr=nullptr; }

#include "codata_opt.inc"

// helper: compute rho_B etc and median
static double median_vec(std::vector<double> v){ if(v.empty()) return 0; std::sort(v.begin(),v.end()); size_t n=v.size(); if(n%2==1) return v[n/2]; return 0.5*(v[n/2-1]+v[n/2]); }

// histogram+exclusive scan helper for initial binning (once, not per step — vanilla no regroup, only initial)
__global__ void codata_hist_kernel(const int* bids,const int* alive,int N,int* cnt,int nB){ int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=N) return; if(!alive[pid]) return; int b=bids[pid]; if(b>=0&&b<nB) atomicAdd(&cnt[b],1); }
__global__ void codata_scatter_kernel(const int* bids,const int* alive,int N,const int* off,int* wpos,int* task){ int pid=blockIdx.x*blockDim.x+threadIdx.x; if(pid>=N) return; if(!alive[pid]) return; int b=bids[pid]; int p=atomicAdd(&wpos[b],1); task[p]=pid; }
__global__ void codata_enqueue_blocklets_kernel(const int* cnt,int nB,MPMCQueue* qs,int nQ){ int bid=blockIdx.x*blockDim.x+threadIdx.x; if(bid>=nB) return; if(cnt[bid]==0) return; int qid=bid % nQ; mpmc_enqueue(&qs[qid],bid); }

// GM-POP timed: kernel-only, warmup20 median100, end-location ping-pong
double codata_gm_pop_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc){
  int nBlocks=nb[0]*nb[1]*(ndim==3?nb[2]:1); nbt=nBlocks;
  // rho_B via initial binning
  { std::vector<int> occ; occ.reserve(N); std::sort(occ.begin(),occ.end()); // placeholder
  }
  // compute nocc and rho
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); rho=nocc? double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  float4* d_vel=nullptr; cudaMalloc(&d_vel,nverts*sizeof(float4)); cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr,*d_nx=nullptr,*d_ny=nullptr,*d_nz=nullptr;
  int *d_alive=nullptr,*d_nalive=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_nx,N*sizeof(float)); cudaMalloc(&d_ny,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_nz,N*sizeof(float));
  cudaMalloc(&d_alive,N*sizeof(int)); cudaMalloc(&d_nalive,N*sizeof(int));
  // initial copy once outside timing (end-location ping-pong)
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  // timed region: kernel-only
  std::vector<double> times; times.reserve(rep);
  int tpb=256; int g=(N+tpb-1)/tpb;
  for(int r=-warm;r<rep;++r){
    // copy seeds to device (outside kernel time but we measure kernel only, so we reset before event)
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> ha(N,1); cudaMemcpy(d_alive,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.alive=d_alive; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ;
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    // ping-pong host loop per step but no regroup, just swap pointers logically via device ping-pong of alive/next
    float *curx=d_px,*cury=d_py,*curz=d_pz; int *curA=d_alive; float *nxtx=d_nx,*nxty=d_ny,*nxtz=d_nz; int *nxtA=d_nalive;
    for(int step=0; step<steps; ++step){
      dd.pos_x=curx; dd.pos_y=cury; dd.pos_z=curz; dd.alive=curA;
      codata_gm_pop_kernel<<<g,tpb>>>(d_vel,dd,nxtx,nxty,nxtz,nxtA);
      std::swap(curx,nxtx); std::swap(cury,nxty); if(ndim==3) std::swap(curz,nxtz); std::swap(curA,nxtA);
    }
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  cudaFree(d_vel); cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_nx); cudaFree(d_ny); if(d_nz) cudaFree(d_nz); cudaFree(d_alive); cudaFree(d_nalive);
  return median_vec(times);
}

double codata_surface_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc){
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  // create surface cudaArray 130MB for plume
  CodataSurfaceField surf{}; if(!codata_surface_create(hv,dims,surf)) return -1;
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr,*d_nx=nullptr,*d_ny=nullptr,*d_nz=nullptr; int *d_alive=nullptr,*d_nalive=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_nx,N*sizeof(float)); cudaMalloc(&d_ny,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_nz,N*sizeof(float));
  cudaMalloc(&d_alive,N*sizeof(int)); cudaMalloc(&d_nalive,N*sizeof(int));
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  std::vector<double> times; times.reserve(rep); int tpb=256; int g=(N+tpb-1)/tpb;
  for(int r=-warm;r<rep;++r){
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> ha(N,1); cudaMemcpy(d_alive,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.alive=d_alive; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d];} dd.integrator=integ;
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    float *curx=d_px,*cury=d_py,*curz=d_pz; int *curA=d_alive; float *nxtx=d_nx,*nxty=d_ny,*nxtz=d_nz; int *nxtA=d_nalive;
    for(int step=0; step<steps; ++step){
      dd.pos_x=curx; dd.pos_y=cury; dd.pos_z=curz; dd.alive=curA;
      codata_surface_simple_kernel<<<g,tpb>>>(surf.surf,dd,nxtx,nxty,nxtz,nxtA);
      std::swap(curx,nxtx); std::swap(cury,nxty); if(ndim==3) std::swap(curz,nxtz); std::swap(curA,nxtA);
    }
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_nx); cudaFree(d_ny); if(d_nz) cudaFree(d_nz); cudaFree(d_alive); cudaFree(d_nalive); codata_surface_destroy(surf);
  return median_vec(times);
}

// CoDATA vanilla single persistent launch — NO regroup, NO host loop, kernel-only timing
namespace {
int g_codata_opt_shm_thresh = 32;
int g_codata_opt_exch_thresh = 32;
int g_codata_opt_M = 4096;
int g_codata_opt_g = -1; // -1 auto: 0 Euler 2 RK4, else override
int g_codata_opt_nQov = 0;
}
void codata_opt_set_config(int shm_thresh,int exch_thresh,int M,int g,int nQov){ if(shm_thresh>=0) g_codata_opt_shm_thresh=shm_thresh; if(exch_thresh>=0) g_codata_opt_exch_thresh=exch_thresh; if(M>0) g_codata_opt_M=M; if(g>=0) g_codata_opt_g=g; if(nQov>0) g_codata_opt_nQov=nQov; }
void codata_opt_get_config(int &shm_thresh,int &exch_thresh,int &M,int &g,int &nQov){ shm_thresh=g_codata_opt_shm_thresh; exch_thresh=g_codata_opt_exch_thresh; M=g_codata_opt_M; g=g_codata_opt_g; nQov=g_codata_opt_nQov; }

double codata_opt_timed_kernel_ex(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,int shm_thresh,int exch_thresh,int M,int g,double& rho,int& nbt,int& nocc){
  (void)use_smem;
  if(shm_thresh<0) shm_thresh=g_codata_opt_shm_thresh;
  if(exch_thresh<0) exch_thresh=g_codata_opt_exch_thresh;
  if(M<=0) M=g_codata_opt_M;
  if(g<0){ if(g_codata_opt_g>=0) g=g_codata_opt_g; else g=(integ==1?2:0); }
  if(nQov==0) nQov=g_codata_opt_nQov;
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  float4* d_vel=nullptr; cudaMalloc(&d_vel,nverts*sizeof(float4)); cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
  CodataSurfaceField surf{}; codata_surface_create(hv,dims,surf);
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr; int *d_sc=nullptr,*d_al=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_sc,N*sizeof(int)); cudaMalloc(&d_al,N*sizeof(int));
  int nBlocks=nbt;
  std::vector<int> h_bid(N), h_off(nBlocks), h_cnt(nBlocks,0), h_wpos(nBlocks);
  for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; h_bid[i]=bx+nb[0]*(by+nb[1]*bz); h_cnt[h_bid[i]]++; }
  int off=0; for(int b=0;b<nBlocks;++b){ h_off[b]=off; off+=h_cnt[b]; }
  std::vector<int> h_task(N), h_pos=h_off; for(int i=0;i<N;++i){ int b=h_bid[i]; int p=h_pos[b]++; h_task[p]=i; }
  int *d_off=nullptr,*d_cnt=nullptr,*d_batch_next=nullptr,*d_task=nullptr,*d_pend=nullptr,*d_unfinished=nullptr;
  cudaMalloc(&d_off,nBlocks*sizeof(int)); cudaMalloc(&d_cnt,nBlocks*sizeof(int)); cudaMalloc(&d_batch_next,nBlocks*sizeof(int)); cudaMalloc(&d_task,N*sizeof(int)); cudaMalloc(&d_pend,nBlocks*sizeof(int)); cudaMalloc(&d_unfinished,sizeof(int));
  cudaMemcpy(d_off,h_off.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_cnt,h_cnt.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_task,h_task.data(),N*sizeof(int),cudaMemcpyHostToDevice);
  int nQ = nQov? nQov : codata_mpmc_num_queues_for_device(nBlocks);
  MPMCQueue* h_q=new MPMCQueue[nQ]; codata_mpmc_create_queues(h_q,nQ,nBlocks);
  MPMCQueue* d_q=nullptr; cudaMalloc(&d_q,nQ*sizeof(MPMCQueue)); cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
  int nWorkers = codata_opt_num_workers_for_device(integ);
  // allow override via env: if nQov==16 test 112 workers (2/SM) else 1/SM
  if(nQ==16 && nWorkers==56) nWorkers=112;
  std::vector<double> times; times.reserve(rep);
  for(int r=-warm;r<rep;++r){
    cudaMemcpy(d_px,sx,N*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_py,sy,N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,sz,N*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> hz(N,0), ha(N,1); cudaMemcpy(d_sc,hz.data(),N*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_al,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemset(d_batch_next,0,nBlocks*sizeof(int)); cudaMemset(d_pend,0,nBlocks*sizeof(int));
    int h_unf=N; cudaMemcpy(d_unfinished,&h_unf,sizeof(int),cudaMemcpyHostToDevice);
    codata_mpmc_reset_queues(d_q,h_q,nQ);
    { int tpb=256; int gg=(nBlocks+tpb-1)/tpb; codata_enqueue_blocklets_kernel<<<gg,tpb>>>(d_cnt,nBlocks,d_q,nQ); cudaDeviceSynchronize(); }
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=shm_thresh; dd.exch_thresh=exch_thresh; dd.g=g; dd.M=M;
    size_t shmem = codata_opt_shmem_bytes(8,ndim,g,M);
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  cudaFree(d_vel); codata_surface_destroy(surf);
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al);
  cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_batch_next); cudaFree(d_task); cudaFree(d_pend); cudaFree(d_unfinished);
  codata_mpmc_destroy_queues(h_q,nQ); delete[] h_q; cudaFree(d_q);
  return median_vec(times);
}
double codata_opt_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc){
  return codata_opt_timed_kernel_ex(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,use_smem,nQov,warm,rep,-1,-1,-1,-1,rho,nbt,nocc);
}

// ─────────────────────────────────────────────────────────────
// SlowFast: per-blocklet predicted steps and per-block strategy
// ─────────────────────────────────────────────────────────────
void codata_compute_block_meta(const float4* hv, const int dims[3], int ndim,
                               const int n_blocks[3], const int block_size[3], float dt,
                               std::vector<uint8_t>& out_klass, std::vector<float>& out_avgV, std::vector<float>& out_pred){
  int nx=dims[0], ny=dims[1], nz= ndim==3? dims[2]:1;
  int nbx=n_blocks[0], nby=n_blocks[1], nbz= ndim==3? n_blocks[2]:1;
  int nBlocks = nbx*nby*nbz;
  out_klass.assign(nBlocks, BLOCK_SLOW);
  out_avgV.assign(nBlocks, 0.f);
  out_pred.assign(nBlocks, 0.f);
  const int b = 8; // block size for residence formula
  // For each blocklet, sample 8^3 core (or smaller at edges) and compute avg |v|
  for(int bz=0; bz<nbz; ++bz) for(int by=0; by<nby; ++by) for(int bx=0; bx<nbx; ++bx){
    int bid = bx + nbx*(by + nby*bz);
    int x0 = bx*block_size[0];
    int y0 = by*block_size[1];
    int z0 = ndim==3? bz*block_size[2]:0;
    int x1 = std::min(x0 + block_size[0], nx);
    int y1 = std::min(y0 + block_size[1], ny);
    int z1 = ndim==3? std::min(z0 + block_size[2], nz):1;
    // Sample 8^3 core: if block is interior, it's exactly 8x8x8 =512 samples
    // At edges, fewer samples
    double sumV=0; int cnt=0;
    for(int k=z0;k<z1;++k) for(int j=y0;j<y1;++j) for(int i=x0;i<x1;++i){
      size_t gidx = ndim==3? (size_t)i + (size_t)nx*((size_t)j + (size_t)ny*k) : (size_t)i + (size_t)nx*j;
      float4 v = hv[gidx];
      float mag = std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
      sumV += mag;
      cnt++;
    }
    float avgV = cnt? float(sumV / cnt) : 0.f;
    float pred = 0.f;
    if(avgV < 1e-6f) pred = 1000.f; // near-zero velocity -> very slow recirculating
    else pred = float(b) / (avgV * dt); // e.g., |v|=20 -> 8/(20*0.05)=8 steps, |v|=0.5 -> 320 steps
    uint8_t klass;
    if(pred > 8.f) klass = BLOCK_SLOW; // low velocity recirculating
    else if(pred < 4.f) klass = BLOCK_FAST; // high velocity jet
    else klass = BLOCK_MID;
    out_klass[bid]=klass;
    out_avgV[bid]=avgV;
    out_pred[bid]=pred;
  }
}
void codata_compute_block_meta_stats(const std::vector<uint8_t>& klass, int& nSlow, int& nMid, int& nFast){
  nSlow=nMid=nFast=0;
  for(auto k: klass){ if(k==BLOCK_SLOW) nSlow++; else if(k==BLOCK_FAST) nFast++; else nMid++; }
}

double codata_opt_timed_kernel_slowfast(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_slowfast,int warm,int rep,double& rho,int& nbt,int& nocc,
                                        std::vector<uint8_t>* out_klass, std::vector<float>* out_avgV, std::vector<float>* out_pred,
                                        std::vector<int>* out_visit_cnt, std::vector<int>* out_step_sum, std::vector<int>* out_residence_sum){
  // This is wrapper around codata_opt_timed_kernel_ex with slowfast instrumentation
  // If use_slowfast false, falls back to uniform thresh8 baseline
  int shm_thresh = 8, exch_thresh = 8, M = 4096;
  int g = (integ==1? 2: 0);
  // Use global config if set, else default 8
  {
    int cur_shm,cur_exch,cur_M,cur_g,cur_Q;
    codata_opt_get_config(cur_shm,cur_exch,cur_M,cur_g,cur_Q);
    if(cur_shm>=0) shm_thresh=cur_shm;
    if(cur_exch>=0) exch_thresh=cur_exch;
    if(cur_M>0) M=cur_M;
    if(cur_g>=0) g=cur_g;
  }
  // force thresh8 baseline for uniform per task spec, unless slowfast overrides per block
  if(!use_slowfast){ shm_thresh=8; exch_thresh=8; }

  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }

  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  float4* d_vel=nullptr; cudaMalloc(&d_vel,nverts*sizeof(float4)); cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
  CodataSurfaceField surf{}; codata_surface_create(hv,dims,surf);
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr; int *d_sc=nullptr,*d_al=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_sc,N*sizeof(int)); cudaMalloc(&d_al,N*sizeof(int));
  int nBlocks=nbt;
  std::vector<int> h_bid(N), h_off(nBlocks), h_cnt(nBlocks,0);
  for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; h_bid[i]=bx+nb[0]*(by+nb[1]*bz); h_cnt[h_bid[i]]++; }
  int off=0; for(int b=0;b<nBlocks;++b){ h_off[b]=off; off+=h_cnt[b]; }
  std::vector<int> h_task(N), h_pos=h_off; for(int i=0;i<N;++i){ int b=h_bid[i]; int p=h_pos[b]++; h_task[p]=i; }
  int *d_off=nullptr,*d_cnt=nullptr,*d_batch_next=nullptr,*d_task=nullptr,*d_pend=nullptr,*d_unfinished=nullptr;
  cudaMalloc(&d_off,nBlocks*sizeof(int)); cudaMalloc(&d_cnt,nBlocks*sizeof(int)); cudaMalloc(&d_batch_next,nBlocks*sizeof(int)); cudaMalloc(&d_task,N*sizeof(int)); cudaMalloc(&d_pend,nBlocks*sizeof(int)); cudaMalloc(&d_unfinished,sizeof(int));
  cudaMemcpy(d_off,h_off.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_cnt,h_cnt.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_task,h_task.data(),N*sizeof(int),cudaMemcpyHostToDevice);
  int nQ = codata_mpmc_num_queues_for_device(nBlocks);
  MPMCQueue* h_q=new MPMCQueue[nQ]; codata_mpmc_create_queues(h_q,nQ,nBlocks);
  MPMCQueue* d_q=nullptr; cudaMalloc(&d_q,nQ*sizeof(MPMCQueue)); cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
  int nWorkers = codata_opt_num_workers_for_device(integ);
  // compute per-blocklet meta if slowfast enabled
  std::vector<uint8_t> h_klass;
  std::vector<float> h_avgV, h_pred;
  uint8_t* d_klass=nullptr; float* d_avgV=nullptr; float* d_pred=nullptr;
  int* d_visit=nullptr; int* d_step_sum=nullptr; int* d_residence=nullptr;
  if(use_slowfast){
    codata_compute_block_meta(hv,dims,ndim,nb,bs,dt,h_klass,h_avgV,h_pred);
    cudaMalloc(&d_klass,nBlocks*sizeof(uint8_t)); cudaMemcpy(d_klass,h_klass.data(),nBlocks*sizeof(uint8_t),cudaMemcpyHostToDevice);
    cudaMalloc(&d_avgV,nBlocks*sizeof(float)); cudaMemcpy(d_avgV,h_avgV.data(),nBlocks*sizeof(float),cudaMemcpyHostToDevice);
    cudaMalloc(&d_pred,nBlocks*sizeof(float)); cudaMemcpy(d_pred,h_pred.data(),nBlocks*sizeof(float),cudaMemcpyHostToDevice);
    cudaMalloc(&d_visit,nBlocks*sizeof(int)); cudaMemset(d_visit,0,nBlocks*sizeof(int));
    cudaMalloc(&d_step_sum,nBlocks*sizeof(int)); cudaMemset(d_step_sum,0,nBlocks*sizeof(int));
    cudaMalloc(&d_residence,nBlocks*sizeof(int)); cudaMemset(d_residence,0,nBlocks*sizeof(int));
    if(out_klass) *out_klass = h_klass;
    if(out_avgV) *out_avgV = h_avgV;
    if(out_pred) *out_pred = h_pred;
  } else {
    // uniform baseline: still provide klass for stats if requested (but mark as nullptr)
    if(out_klass || out_avgV || out_pred){
      codata_compute_block_meta(hv,dims,ndim,nb,bs,dt,h_klass,h_avgV,h_pred);
      if(out_klass) *out_klass=h_klass;
      if(out_avgV) *out_avgV=h_avgV;
      if(out_pred) *out_pred=h_pred;
    }
  }
  std::vector<double> times; times.reserve(rep);
  for(int r=-warm;r<rep;++r){
    cudaMemcpy(d_px,sx,N*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_py,sy,N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,sz,N*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> hz(N,0), ha(N,1); cudaMemcpy(d_sc,hz.data(),N*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_al,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemset(d_batch_next,0,nBlocks*sizeof(int)); cudaMemset(d_pend,0,nBlocks*sizeof(int));
    if(d_visit) cudaMemset(d_visit,0,nBlocks*sizeof(int));
    if(d_step_sum) cudaMemset(d_step_sum,0,nBlocks*sizeof(int));
    if(d_residence) cudaMemset(d_residence,0,nBlocks*sizeof(int));
    int h_unf=N; cudaMemcpy(d_unfinished,&h_unf,sizeof(int),cudaMemcpyHostToDevice);
    codata_mpmc_reset_queues(d_q,h_q,nQ);
    { int tpb=256; int gg=(nBlocks+tpb-1)/tpb; codata_enqueue_blocklets_kernel<<<gg,tpb>>>(d_cnt,nBlocks,d_q,nQ); cudaDeviceSynchronize(); }
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=shm_thresh; dd.exch_thresh=exch_thresh; dd.g=g; dd.M=M;
    dd.block_klass = d_klass;
    dd.block_avgV = d_avgV;
    dd.block_predSteps = d_pred;
    dd.block_visit_cnt = d_visit;
    dd.block_step_sum = d_step_sum;
    dd.block_residence_sum = d_residence;
    dd.use_slowfast = use_slowfast?1:0;
    size_t shmem = codata_opt_shmem_bytes(8,ndim,g,M);
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  // retrieve instrumentation if requested (last rep)
  if(out_visit_cnt && d_visit){ out_visit_cnt->assign(nBlocks,0); cudaMemcpy(out_visit_cnt->data(), d_visit, nBlocks*sizeof(int), cudaMemcpyDeviceToHost); }
  if(out_step_sum && d_step_sum){ out_step_sum->assign(nBlocks,0); cudaMemcpy(out_step_sum->data(), d_step_sum, nBlocks*sizeof(int), cudaMemcpyDeviceToHost); }
  if(out_residence_sum && d_residence){ out_residence_sum->assign(nBlocks,0); cudaMemcpy(out_residence_sum->data(), d_residence, nBlocks*sizeof(int), cudaMemcpyDeviceToHost); }

  if(d_klass) cudaFree(d_klass);
  if(d_avgV) cudaFree(d_avgV);
  if(d_pred) cudaFree(d_pred);
  if(d_visit) cudaFree(d_visit);
  if(d_step_sum) cudaFree(d_step_sum);
  if(d_residence) cudaFree(d_residence);
  cudaFree(d_vel); codata_surface_destroy(surf);
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al);
  cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_batch_next); cudaFree(d_task); cudaFree(d_pend); cudaFree(d_unfinished);
  codata_mpmc_destroy_queues(h_q,nQ); delete[] h_q; cudaFree(d_q);
  return median_vec(times);
}

} // namespace ftk2
#endif
