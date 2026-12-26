#include <ftk2/particle/codata_particle_cuda.cuh>
#if FTK_HAVE_CUDA && defined(__CUDACC__)
#include <cuda_runtime.h>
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

int codata_giant_supports_coop(){
  int dev=0; cudaGetDevice(&dev); cudaDeviceProp p{}; cudaGetDeviceProperties(&p,dev);
  return 0; // force fallback for debug
}

// launch helper for giant cooperative
template<int NDIM>
static bool launch_giant_coop(MPMCQueue* d_q,int nQ,int* d_off,int* d_cnt,int* d_wpos,int* d_task,int* d_batch_next,int* d_pend,int* d_unfinished,ParticleDeviceDataOpt dd,float* d_px,float* d_py,float* d_pz,int* d_sc,int* d_al,int nWorkers,size_t shmem){
  void* args2[] = {(void*)&d_q,(void*)&nQ,(void*)&d_off,(void*)&d_cnt,(void*)&d_wpos,(void*)&d_task,(void*)&d_batch_next,(void*)&d_pend,(void*)&d_unfinished,(void*)&dd,(void*)&d_px,(void*)&d_py,(void*)&d_pz,(void*)&d_sc,(void*)&d_al};
  // Use driver API coop launch via cudaLaunchCooperativeKernel
  cudaError_t err;
  if(NDIM==2) err = cudaLaunchCooperativeKernel((void*)codata_giant_kernel<2>, nWorkers, 256, args2, shmem, 0);
  else err = cudaLaunchCooperativeKernel((void*)codata_giant_kernel<3>, nWorkers, 256, args2, shmem, 0);
  return err==cudaSuccess;
}

// GM-POP timed: end-to-end (includes pos H2D + alive init). Field H2D outside per paper but documented.
double codata_gm_pop_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc){
  int nBlocks=nb[0]*nb[1]*(ndim==3?nb[2]:1); nbt=nBlocks;
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); rho=nocc? double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  float4* d_vel=nullptr; cudaMalloc(&d_vel,nverts*sizeof(float4)); cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr,*d_nx=nullptr,*d_ny=nullptr,*d_nz=nullptr;
  int *d_alive=nullptr,*d_nalive=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_nx,N*sizeof(float)); cudaMalloc(&d_ny,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_nz,N*sizeof(float));
  cudaMalloc(&d_alive,N*sizeof(int)); cudaMalloc(&d_nalive,N*sizeof(int));
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  std::vector<double> times; times.reserve(rep);
  int tpb=256; int g=(N+tpb-1)/tpb;
  for(int r=-warm;r<rep;++r){
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.alive=d_alive; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ;
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    // prep included: pos H2D + alive init
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> ha(N,1); cudaMemcpy(d_alive,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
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
double codata_gm_pop_timed_e2e(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc){
  return codata_gm_pop_timed_kernel(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,warm,rep,rho,nbt,nocc);
}

double codata_surface_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc){
  { std::set<int> s; for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=ndim==3?std::clamp((int)floorf(sz?sz[i]:0),0,dims[2]-1):0; int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=ndim==3?std::min(iz/bs[2],nb[2]-1):0; int bid=bx+nb[0]*(by+nb[1]*bz); s.insert(bid);} nocc=(int)s.size(); nbt=nb[0]*nb[1]*(ndim==3?nb[2]:1); rho=nocc?double(N)/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  CodataSurfaceField surf{}; if(!codata_surface_create(hv,dims,surf)) return -1;
  float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr,*d_nx=nullptr,*d_ny=nullptr,*d_nz=nullptr; int *d_alive=nullptr,*d_nalive=nullptr;
  cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
  cudaMalloc(&d_nx,N*sizeof(float)); cudaMalloc(&d_ny,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_nz,N*sizeof(float));
  cudaMalloc(&d_alive,N*sizeof(int)); cudaMalloc(&d_nalive,N*sizeof(int));
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  std::vector<double> times; times.reserve(rep); int tpb=256; int g=(N+tpb-1)/tpb;
  for(int r=-warm;r<rep;++r){
    ParticleDeviceDataOpt dd{}; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.alive=d_alive; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d];} dd.integrator=integ;
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> ha(N,1); cudaMemcpy(d_alive,ha.data(),N*sizeof(int),cudaMemcpyHostToDevice);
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
double codata_surface_timed_e2e(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc){
  return codata_surface_timed_kernel(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,warm,rep,rho,nbt,nocc);
}

// CoDATA giant fused: end-to-end includes prep (pos H2D + GPU histogram/scan/scatter/enqueue) + persistent. Field H2D/surface outside per paper.
namespace {
int g_codata_opt_shm_thresh = 32;
int g_codata_opt_exch_thresh = 32;
int g_codata_opt_M = 4096;
int g_codata_opt_g = -1;
int g_codata_opt_nQov = 0;
}
void codata_opt_set_config(int shm_thresh,int exch_thresh,int M,int g,int nQov){ if(shm_thresh>=0) g_codata_opt_shm_thresh=shm_thresh; if(exch_thresh>=0) g_codata_opt_exch_thresh=exch_thresh; if(M>0) g_codata_opt_M=M; if(g>=0) g_codata_opt_g=g; if(nQov>0) g_codata_opt_nQov=nQov; }
void codata_opt_get_config(int &shm_thresh,int &exch_thresh,int &M,int &g,int &nQov){ shm_thresh=g_codata_opt_shm_thresh; exch_thresh=g_codata_opt_exch_thresh; M=g_codata_opt_M; g=g_codata_opt_g; nQov=g_codata_opt_nQov; }

double codata_opt_timed_kernel_ex(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,int shm_thresh,int exch_thresh,int M,int g,double& rho,int& nbt,int& nocc){
  return codata_opt_timed_fused(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,use_smem,nQov,warm,rep,shm_thresh,exch_thresh,M,g,rho,nbt,nocc);
}
double codata_opt_timed_fused(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,int shm_thresh,int exch_thresh,int M,int g,double& rho,int& nbt,int& nocc){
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
  int *d_off=nullptr,*d_cnt=nullptr,*d_batch_next=nullptr,*d_task=nullptr,*d_pend=nullptr,*d_unfinished=nullptr,*d_wpos=nullptr;
  cudaMalloc(&d_off,nBlocks*sizeof(int)); cudaMalloc(&d_cnt,nBlocks*sizeof(int)); cudaMalloc(&d_batch_next,nBlocks*sizeof(int)); cudaMalloc(&d_task,N*sizeof(int)); cudaMalloc(&d_pend,nBlocks*sizeof(int)); cudaMalloc(&d_unfinished,sizeof(int)); cudaMalloc(&d_wpos,nBlocks*sizeof(int));
  int nQ = nQov? nQov : codata_mpmc_num_queues_for_device(nBlocks);
  MPMCQueue* h_q=new MPMCQueue[nQ]; codata_mpmc_create_queues(h_q,nQ,nBlocks);
  MPMCQueue* d_q=nullptr; cudaMalloc(&d_q,nQ*sizeof(MPMCQueue)); cudaMemcpy(d_q,h_q,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
  int nWorkers = codata_opt_num_workers_for_device(integ);
  if(nQ==16 && nWorkers==56) nWorkers=112;
  std::vector<double> times; times.reserve(rep);
  std::vector<float> h_px(sx,sx+N), h_py(sy,sy+N), h_pz(sz?std::vector<float>(sz,sz+N):std::vector<float>(N,0));
  size_t shmem = codata_opt_shmem_bytes(8,ndim,g,M);
  std::vector<int> ones(N,1);
  for(int r=-warm;r<rep;++r){
    codata_mpmc_reset_queues(d_q,h_q,nQ);
    // prep + giant inside single cudaEvent (end-to-end). Do not do host histogram; giant does it.
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    // H2D pos (included per task: prep time includes assignment)
    cudaMemcpy(d_px,h_px.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(d_py,h_py.data(),N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&d_pz) cudaMemcpy(d_pz,h_pz.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.surf=surf.surf; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; for(int d=0;d<3;++d) dd.dims[d]=dims[d]; dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; for(int d=0;d<3;++d){ dd.n_blocks[d]=nb[d]; dd.block_size[d]=bs[d]; } dd.integrator=integ; dd.shm_thresh=shm_thresh; dd.exch_thresh=exch_thresh; dd.g=g; dd.M=M;
    bool launched=false;
    if(codata_giant_supports_coop()){
      launched = launch_giant_coop<3>(d_q,nQ,d_off,d_cnt,d_wpos,d_task,d_batch_next,d_pend,d_unfinished,dd,d_px,d_py,d_pz,d_sc,d_al,nWorkers,shmem);
      // try NDIM specialization
      if(!launched && ndim==2) launched = launch_giant_coop<2>(d_q,nQ,d_off,d_cnt,d_wpos,d_task,d_batch_next,d_pend,d_unfinished,dd,d_px,d_py,d_pz,d_sc,d_al,nWorkers,shmem);
      // if launch failed, fallback below
      if(launched){
        cudaError_t err=cudaGetLastError(); if(err!=cudaSuccess) launched=false;
      }
    }
    if(!launched){
      // fallback: 4-kernel prep + persistent, all inside same event (fused timing region)
      int tpb=256;
      int g1=(N+tpb-1)/tpb;
      int gB=(nBlocks+tpb-1)/tpb;
      cudaMemset(d_cnt,0,nBlocks*sizeof(int));
      cudaMemset(d_batch_next,0,nBlocks*sizeof(int));
      cudaMemset(d_pend,0,nBlocks*sizeof(int));
      cudaMemset(d_off,0,nBlocks*sizeof(int));
      cudaMemset(d_wpos,0,nBlocks*sizeof(int));
      cudaMemset(d_sc,0,N*sizeof(int));
      cudaMemcpy(d_al, ones.data(), N*sizeof(int), cudaMemcpyHostToDevice);
      // histogram from pos
      if(ndim==3) codata_fused_hist_kernel<3><<<g1,tpb>>>(d_px,d_py,d_pz,N,dd,d_cnt);
      else codata_fused_hist_kernel<2><<<g1,tpb>>>(d_px,d_py,d_pz,N,dd,d_cnt);
      // scan (single thread)
      codata_scan_kernel<<<1,1>>>(d_cnt,nBlocks,d_off,d_wpos);
      // scatter
      if(ndim==3) codata_fused_scatter_kernel<3><<<g1,tpb>>>(d_px,d_py,d_pz,N,dd,d_off,d_wpos,d_task);
      else codata_fused_scatter_kernel<2><<<g1,tpb>>>(d_px,d_py,d_pz,N,dd,d_off,d_wpos,d_task);
      // enqueue initial
      codata_enqueue_blocklets_kernel<<<gB,tpb>>>(d_cnt,nBlocks,d_q,nQ);
      // set unfinished = N (alive count)
      { int h_unf=N; cudaMemcpy(d_unfinished,&h_unf,sizeof(int),cudaMemcpyHostToDevice); }
      // persistent
      if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
      else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unfinished);
    }
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    if(r>=0) times.push_back(ms);
  }
  cudaFree(d_vel); codata_surface_destroy(surf);
  cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al);
  cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_batch_next); cudaFree(d_task); cudaFree(d_pend); cudaFree(d_unfinished); cudaFree(d_wpos);
  codata_mpmc_destroy_queues(h_q,nQ); delete[] h_q; cudaFree(d_q);
  return median_vec(times);
}
double codata_opt_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc){
  return codata_opt_timed_fused(hv,dims,ndim,sx,sy,sz,N,dt,steps,integ,nb,bs,use_smem,nQov,warm,rep,-1,-1,-1,-1,rho,nbt,nocc);
}

} // namespace ftk2
#endif
