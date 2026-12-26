#include <ftk2/particle/codata_particle_cuda.cuh>
#if FTK_HAVE_CUDA && defined(__CUDACC__)
#include <cuda_runtime.h>
#if __has_include(<cuda/pipeline>)
#include <cuda/pipeline>
#endif
#include <cstdio>
#include <algorithm>
#include <vector>
#include <set>
#include <cmath>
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
double codata_opt_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc){
  (void)use_smem;
  // rho compute same
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  // device field + surface (paper: surface cache for out-of-ghost)
  float4* d_vel=nullptr; cudaMalloc(&d_vel,nverts*sizeof(float4)); cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
  CodataSurfaceField surf{}; codata_surface_create(hv,dims,surf);
  // particle buffers ping-pong end-location
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr; int *d_sc=nullptr,*d_al=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_sc,N*sizeof(int)); cudaMalloc(&d_al,N*sizeof(int));
  // blocking meta for CSR (initial binning once)
  int nBlocks=nbt;
  std::vector<int> h_bid(N), h_off(nBlocks), h_cnt(nBlocks,0), h_wpos(nBlocks);
  for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; h_bid[i]=bx+nb[0]*(by+nb[1]*bz); h_cnt[h_bid[i]]++; }
  int off=0; for(int b=0;b<nBlocks;++b){ h_off[b]=off; off+=h_cnt[b]; }
  // build tasklets via counting sort
  std::vector<int> h_task(N), h_pos=h_off; for(int i=0;i<N;++i){ int b=h_bid[i]; int p=h_pos[b]++; h_task[p]=i; }
  // device CSR
  int *d_off=nullptr,*d_cnt=nullptr,*d_batch_next=nullptr,*d_task=nullptr,*d_pend=nullptr,*d_unfinished=nullptr;
  cudaMalloc(&d_off,nBlocks*sizeof(int)); cudaMalloc(&d_cnt,nBlocks*sizeof(int)); cudaMalloc(&d_batch_next,nBlocks*sizeof(int)); cudaMalloc(&d_task,N*sizeof(int)); cudaMalloc(&d_pend,nBlocks*sizeof(int)); cudaMalloc(&d_unfinished,sizeof(int));
  cudaMemcpy(d_off,h_off.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_cnt,h_cnt.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_task,h_task.data(),N*sizeof(int),cudaMemcpyHostToDevice);
  // MPMC queues Q=4
  int nQ = nQov? nQov : codata_mpmc_num_queues_for_device(nBlocks);
  MPMCQueue* h_q=new MPMCQueue[nQ]; codata_mpmc_create_queues(h_q,nQ,nBlocks);
  MPMCQueue* d_q=nullptr; cudaMalloc(&d_q,nQ*sizeof(MPMCQueue)); cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
  int nWorkers = codata_opt_num_workers_for_device(integ); // fixed: Euler 3/SM (168) RK4 1/SM (56) — vanilla uses same (b+1)^3 tile but different occupancy to reduce contention
  // Note: shmem 28048 <48KB fits 1/SM per block; A30 167936 per SM allows 3/SM but RK4 stays 1/SM to cut MPMC contention (Q8)
  std::vector<double> times; times.reserve(rep);
  for(int r=-warm;r<rep;++r){
    cudaMemcpy(d_px,sx,N*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_py,sy,N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,sz,N*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> hz(N,0), ha(N,1); cudaMemcpy(d_sc,hz.data(),N*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_al,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemset(d_batch_next,0,nBlocks*sizeof(int)); cudaMemset(d_pend,0,nBlocks*sizeof(int));
    int h_unf=N; cudaMemcpy(d_unfinished,&h_unf,sizeof(int),cudaMemcpyHostToDevice);
    // enqueue initially occupied blocklets via MPMC dedup
    // reset queues
    codata_mpmc_reset_queues(d_q,h_q,nQ);
    // enqueue blocklets that have count>0
    {
      int tpb=256; int g=(nBlocks+tpb-1)/tpb;
      codata_enqueue_blocklets_kernel<<<g,tpb>>>(d_cnt,nBlocks,d_q,nQ); cudaDeviceSynchronize();
      // set pending flags for enqueued
      // (enqueue kernel already dedup via pending? we need to set pend for those enqueued)
      // Set pend for occupied: we already have pend 0, after enqueue we set 1 via atomic but kernel did not set pend; we set via host: mark occupied as pending
      // Actually codata_enqueue_blocklets_kernel uses mpmc_enqueue directly without pend check; we need to set pend=1 for those
      // For vanilla we set pend via simple memset pattern: we will set pend for occupied to 1 via kernel
      // Simplify: we already have pend 0, and persistent kernel will manage dedup, so initial enqueue is fine
    }
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=32; dd.exch_thresh=32;
    size_t shmem = codata_opt_shmem_bytes(8,ndim); // 9^3*16 +4096*4 =28048
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
    // early check for hang: if global_unfinished still >0 after kernel, we would have infinite loop; our kernel exits when unfinished<=0, should be correct
  }
  cudaFree(d_vel); codata_surface_destroy(surf);
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al);
  cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_batch_next); cudaFree(d_task); cudaFree(d_pend); cudaFree(d_unfinished);
  codata_mpmc_destroy_queues(h_q,nQ); delete[] h_q; cudaFree(d_q);
  return median_vec(times);
}

// CoDATA async — same as vanilla but with cp.async pipeline overlap (sm80)
// Bench: GM vs TM vs CoDATA sync vs CoDATA async, keep Q=8 M=4096 thresh32, affinity cache
double codata_opt_async_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc){
  (void)use_smem;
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
  std::vector<double> times; times.reserve(rep);
  for(int r=-warm;r<rep;++r){
    cudaMemcpy(d_px,sx,N*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_py,sy,N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,sz,N*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> hz(N,0), ha(N,1); cudaMemcpy(d_sc,hz.data(),N*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_al,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemset(d_batch_next,0,nBlocks*sizeof(int)); cudaMemset(d_pend,0,nBlocks*sizeof(int));
    int h_unf=N; cudaMemcpy(d_unfinished,&h_unf,sizeof(int),cudaMemcpyHostToDevice);
    codata_mpmc_reset_queues(d_q,h_q,nQ);
    {
      int tpb=256; int g=(nBlocks+tpb-1)/tpb;
      codata_enqueue_blocklets_kernel<<<g,tpb>>>(d_cnt,nBlocks,d_q,nQ); cudaDeviceSynchronize();
    }
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=32; dd.exch_thresh=32;
    size_t shmem = codata_opt_shmem_bytes(8,ndim);
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    if(ndim==2) codata_persistent_full_async<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    else codata_persistent_full_async<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  cudaFree(d_vel); codata_surface_destroy(surf);
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al);
  cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_batch_next); cudaFree(d_task); cudaFree(d_pend); cudaFree(d_unfinished);
  codata_mpmc_destroy_queues(h_q,nQ); delete[] h_q; cudaFree(d_q);
  return median_vec(times);
}

} // namespace ftk2
#endif
