#include <ftk2/particle/codata_particle_cuda.cuh>
#if FTK_HAVE_CUDA && defined(__CUDACC__)
#include <cuda_runtime.h>
#include <cstdio>
#include <algorithm>
#include <vector>
#include <set>
namespace ftk2 {
__device__ inline int clamp_i(int v,int lo,int hi){ return v<lo?lo:(v>hi?hi:v); }
__device__ inline bool mpmc_enqueue(MPMCQueue* q,int val){
  while(true){ int pos=atomicAdd(q->enq_pos,0); int idx=pos & q->mask; int seq=atomicAdd(&q->seq[idx],0); int diff=seq-pos; if(diff==0){ if(atomicCAS(q->enq_pos,pos,pos+1)==pos){ q->items[idx]=val; __threadfence(); atomicExch(&q->seq[idx],pos+1); return true; } } else if(diff<0) return false;
#if __CUDA_ARCH__ >=700
__nanosleep(64);
#endif
  }
}
__device__ inline int mpmc_dequeue(MPMCQueue* q){
  while(true){ int pos=atomicAdd(q->deq_pos,0); int idx=pos & q->mask; int seq=atomicAdd(&q->seq[idx],0); int diff=seq-(pos+1); if(diff==0){ if(atomicCAS(q->deq_pos,pos,pos+1)==pos){ int v=q->items[idx]; __threadfence(); atomicExch(&q->seq[idx],pos+q->capacity); return v; } } else if(diff<0) return -1;
#if __CUDA_ARCH__ >=700
__nanosleep(64);
#endif
  }
}
__device__ inline int mpmc_dequeue_multi(MPMCQueue* qs,int nQ,int seed){
  for(int i=0;i<nQ;++i){ int qid=(seed+i)%nQ; int v=mpmc_dequeue(&qs[qid]); if(v!=-1) return v; } return -1;
}
__global__ void codata_mpmc_init_seq_kernel(int* seq,int cap){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<cap) seq[i]=i; }
int codata_mpmc_num_queues_for_device(int nBlocks){ cudaDeviceProp p{}; int dev=0; cudaGetDevice(&dev); cudaGetDeviceProperties(&p,dev); int nSM=p.multiProcessorCount?p.multiProcessorCount:56; if(nSM>=80) return 8; return 4; }
void codata_mpmc_create_queues(MPMCQueue* hq,int nQ,int nBlocks){ int cap=1; int need=2*nBlocks; while(cap<need) cap<<=1; if(cap<1024) cap=1024; for(int i=0;i<nQ;++i){ hq[i].capacity=cap; hq[i].mask=cap-1; cudaMalloc(&hq[i].items,cap*sizeof(int)); cudaMalloc(&hq[i].seq,cap*sizeof(int)); cudaMalloc(&hq[i].enq_pos,sizeof(int)); cudaMalloc(&hq[i].deq_pos,sizeof(int)); int tpb=256; int g=(cap+tpb-1)/tpb; codata_mpmc_init_seq_kernel<<<g,tpb>>>(hq[i].seq,cap); int z=0; cudaMemcpy(hq[i].enq_pos,&z,sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(hq[i].deq_pos,&z,sizeof(int),cudaMemcpyHostToDevice); cudaDeviceSynchronize(); } }
void codata_mpmc_destroy_queues(MPMCQueue* hq,int nQ){ for(int i=0;i<nQ;++i){ cudaFree(hq[i].items); cudaFree(hq[i].seq); cudaFree(hq[i].enq_pos); cudaFree(hq[i].deq_pos);} }
// Host-side enqueue via direct device memory writes using current enq_pos
static void mpmc_host_enqueue(MPMCQueue* hq, int nQ, int bid){
  int qid = ((bid % nQ)+nQ)%nQ;
  MPMCQueue* q=&hq[qid];
  int pos=0; cudaMemcpy(&pos,q->enq_pos,sizeof(int),cudaMemcpyDeviceToHost);
  int idx = pos & q->mask;
  cudaMemcpy(q->items+idx,&bid,sizeof(int),cudaMemcpyHostToDevice);
  int nseq = pos+1; cudaMemcpy(q->seq+idx,&nseq,sizeof(int),cudaMemcpyHostToDevice);
  int npos = pos+1; cudaMemcpy(q->enq_pos,&npos,sizeof(int),cudaMemcpyHostToDevice);
}
#include "codata_opt.inc"
#include "codata_surface.inc"
template __global__ void codata_persistent_full<2>(MPMCQueue*,int,int*,int*,int*,int*,int*,ParticleDeviceDataOpt,float*,float*,float*,int*,int*,int*,int*);
template __global__ void codata_persistent_full<3>(MPMCQueue*,int,int*,int*,int*,int*,int*,ParticleDeviceDataOpt,float*,float*,float*,int*,int*,int*,int*);

static double median_v(std::vector<double> v){ if(v.empty()) return 0; std::sort(v.begin(),v.end()); size_t n=v.size(); if(n%2==1) return v[n/2]; return 0.5*(v[n/2-1]+v[n/2]); }

double codata_gm_pop_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc){
  { std::set<int> occ; for(int i=0;i<N;++i){int ix=std::clamp((int)floor(sx[i]),0,dims[0]-1),iy=std::clamp((int)floor(sy[i]),0,dims[1]-1),iz=(ndim==3?std::clamp((int)floor(sz?sz[i]:0),0,dims[2]-1):0); int bx=std::min(ix/bs[0],nb[0]-1),by=std::min(iy/bs[1],nb[1]-1),bz=(ndim==3?std::min(iz/bs[2],nb[2]-1):0); occ.insert(bx+nb[0]*(by+nb[1]*bz));} nocc=(int)occ.size(); nbt=nb[0]*nb[1]*nb[2]; rho=nocc>0?(double)N/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1); float4* d_vel=nullptr; cudaMalloc(&d_vel,nverts*sizeof(float4)); cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
  std::vector<double> times; times.reserve(rep); int tpb=256;
  for(int r=-warm;r<rep;++r){
    float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr,*d_nx=nullptr,*d_ny=nullptr,*d_nz=nullptr; int *d_al=nullptr,*d_na=nullptr;
    cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
    cudaMalloc(&d_nx,N*sizeof(float)); cudaMalloc(&d_ny,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_nz,N*sizeof(float));
    cudaMalloc(&d_al,N*sizeof(int)); cudaMalloc(&d_na,N*sizeof(int));
    cudaMemcpy(d_px,sx,N*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_py,sy,N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&sz) cudaMemcpy(d_pz,sz,N*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> h1(N,1); cudaMemcpy(d_al,h1.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.alive=d_al; dd.ndim=ndim; dd.dims[0]=dims[0]; dd.dims[1]=dims[1]; dd.dims[2]=(ndim==3?dims[2]:1); dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; dd.n_blocks[0]=nb[0]; dd.n_blocks[1]=nb[1]; dd.n_blocks[2]=(ndim==3?nb[2]:1); dd.block_size[0]=bs[0]; dd.block_size[1]=bs[1]; dd.block_size[2]=(ndim==3?bs[2]:1); dd.integrator=integ;
    int g=(N+tpb-1)/tpb; cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    for(int step=0; step<steps; ++step){ codata_gm_pop_kernel<<<g,tpb>>>(d_vel,dd,d_nx,d_ny,d_nz,d_na); std::swap(d_px,d_nx); std::swap(d_py,d_ny); if(ndim==3) std::swap(d_pz,d_nz); std::swap(d_al,d_na); dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.alive=d_al; }
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_nx); cudaFree(d_ny); if(d_nz) cudaFree(d_nz); cudaFree(d_al); cudaFree(d_na);
    if(r>=0) times.push_back((double)ms);
  }
  cudaFree(d_vel); return median_v(times);
}
double codata_surface_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],int warm,int rep,double& rho,int& nbt,int& nocc){
  { std::set<int> occ; for(int i=0;i<N;++i){int ix=std::clamp((int)floor(sx[i]),0,dims[0]-1),iy=std::clamp((int)floor(sy[i]),0,dims[1]-1),iz=(ndim==3?std::clamp((int)floor(sz?sz[i]:0),0,dims[2]-1):0); int bx=std::min(ix/bs[0],nb[0]-1),by=std::min(iy/bs[1],nb[1]-1),bz=(ndim==3?std::min(iz/bs[2],nb[2]-1):0); occ.insert(bx+nb[0]*(by+nb[1]*bz));} nocc=(int)occ.size(); nbt=nb[0]*nb[1]*nb[2]; rho=nocc>0?(double)N/nocc:0; }
  CodataSurfaceField sf{}; if(!codata_surface_create(hv,dims,sf)) return 0; std::vector<double> times; times.reserve(rep); int tpb=256;
  for(int r=-warm;r<rep;++r){
    float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr,*d_nx=nullptr,*d_ny=nullptr,*d_nz=nullptr; int *d_al=nullptr,*d_na=nullptr;
    cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
    cudaMalloc(&d_nx,N*sizeof(float)); cudaMalloc(&d_ny,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_nz,N*sizeof(float));
    cudaMalloc(&d_al,N*sizeof(int)); cudaMalloc(&d_na,N*sizeof(int));
    cudaMemcpy(d_px,sx,N*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_py,sy,N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&sz) cudaMemcpy(d_pz,sz,N*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> h1(N,1); cudaMemcpy(d_al,h1.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.alive=d_al; dd.ndim=ndim; dd.dims[0]=dims[0]; dd.dims[1]=dims[1]; dd.dims[2]=(ndim==3?dims[2]:1); dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; dd.n_blocks[0]=nb[0]; dd.n_blocks[1]=nb[1]; dd.n_blocks[2]=(ndim==3?nb[2]:1); dd.block_size[0]=bs[0]; dd.block_size[1]=bs[1]; dd.block_size[2]=(ndim==3?bs[2]:1); dd.integrator=integ; dd.surf=sf.surf;
    int g=(N+tpb-1)/tpb; cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    for(int step=0; step<steps; ++step){ codata_surface_simple_kernel<<<g,tpb>>>(sf.surf,dd,d_nx,d_ny,d_nz,d_na); std::swap(d_px,d_nx); std::swap(d_py,d_ny); if(ndim==3) std::swap(d_pz,d_nz); std::swap(d_al,d_na); dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.alive=d_al; }
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_nx); cudaFree(d_ny); if(d_nz) cudaFree(d_nz); cudaFree(d_al); cudaFree(d_na);
    if(r>=0) times.push_back((double)ms);
  }
  codata_surface_destroy(sf); return median_v(times);
}
double codata_opt_timed_kernel(const float4* hv,const int dims[3],int ndim,const float* sx,const float* sy,const float* sz,int N,float dt,int steps,int integ,const int nb[3],const int bs[3],bool use_smem,int nQov,int warm,int rep,double& rho,int& nbt,int& nocc){
  { std::set<int> occ; for(int i=0;i<N;++i){int ix=std::clamp((int)floor(sx[i]),0,dims[0]-1),iy=std::clamp((int)floor(sy[i]),0,dims[1]-1),iz=(ndim==3?std::clamp((int)floor(sz?sz[i]:0),0,dims[2]-1):0); int bx=std::min(ix/bs[0],nb[0]-1),by=std::min(iy/bs[1],nb[1]-1),bz=(ndim==3?std::min(iz/bs[2],nb[2]-1):0); occ.insert(bx+nb[0]*(by+nb[1]*bz));} nocc=(int)occ.size(); nbt=nb[0]*nb[1]*nb[2]; rho=nocc>0?(double)N/nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1); std::vector<double> times; times.reserve(rep);
  float4* d_vel=nullptr; cudaMalloc(&d_vel,nverts*sizeof(float4)); cudaMemcpy(d_vel,hv,nverts*sizeof(float4),cudaMemcpyHostToDevice);
  CodataSurfaceField sf{}; codata_surface_create(hv,dims,sf);
  int nBlocks=nb[0]*nb[1]*(ndim==3?nb[2]:1);
  for(int r=-warm;r<rep;++r){
    float *d_px=nullptr,*d_py=nullptr,*d_pz=nullptr; int *d_sc=nullptr,*d_al=nullptr;
    cudaMalloc(&d_px,N*sizeof(float)); cudaMalloc(&d_py,N*sizeof(float)); if(ndim==3) cudaMalloc(&d_pz,N*sizeof(float));
    cudaMalloc(&d_sc,N*sizeof(int)); cudaMalloc(&d_al,N*sizeof(int));
    cudaMemcpy(d_px,sx,N*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_py,sy,N*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&sz) cudaMemcpy(d_pz,sz,N*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> h0(N,0),h1(N,1); cudaMemcpy(d_sc,h0.data(),N*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_al,h1.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    // CSR build once (host)
    std::vector<int> h_cnt(nBlocks,0);
    std::vector<int> h_bid_tmp(N);
    for(int i=0;i<N;++i){int ix=std::clamp((int)floor(sx[i]),0,dims[0]-1),iy=std::clamp((int)floor(sy[i]),0,dims[1]-1),iz=(ndim==3?std::clamp((int)floor(sz?sz[i]:0),0,dims[2]-1):0); int bx=std::min(ix/bs[0],nb[0]-1),by=std::min(iy/bs[1],nb[1]-1),bz=(ndim==3?std::min(iz/bs[2],nb[2]-1):0); int bid=bx+nb[0]*(by+nb[1]*bz); h_bid_tmp[i]=bid; h_cnt[bid]++; }
    std::vector<int> h_off(nBlocks+1,0);
    for(int i=0;i<nBlocks;++i) h_off[i+1]=h_off[i]+h_cnt[i];
    std::vector<int> h_task(N);
    std::vector<int> h_pos=h_off;
    for(int i=0;i<N;++i){int bid=h_bid_tmp[i]; int p=h_pos[bid]++; h_task[p]=i; }
    // trim h_off to nBlocks
    std::vector<int> h_off_n(nBlocks); for(int i=0;i<nBlocks;++i) h_off_n[i]=h_off[i];
    int *d_off=nullptr,*d_cnt=nullptr,*d_task=nullptr,*d_ov_task=nullptr,*d_ov_cnt=nullptr;
    cudaMalloc(&d_off,nBlocks*sizeof(int)); cudaMalloc(&d_cnt,nBlocks*sizeof(int)); cudaMalloc(&d_task,N*sizeof(int));
    cudaMemcpy(d_off,h_off_n.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(d_cnt,h_cnt.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(d_task,h_task.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    const int PB=4096;
    cudaMalloc(&d_ov_task,(size_t)nBlocks*PB*sizeof(int));
    cudaMalloc(&d_ov_cnt,nBlocks*sizeof(int)); cudaMemset(d_ov_cnt,0,nBlocks*sizeof(int));
    std::vector<int> h_pend(nBlocks,0); for(int i=0;i<nBlocks;++i) if(h_cnt[i]>0) h_pend[i]=1;
    int *d_pend=nullptr; int* d_unf=nullptr;
    cudaMalloc(&d_pend,nBlocks*sizeof(int)); cudaMalloc(&d_unf,sizeof(int));
    cudaMemcpy(d_pend,h_pend.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice); int h_unf=N; cudaMemcpy(d_unf,&h_unf,sizeof(int),cudaMemcpyHostToDevice);
    int nQ=nQov? nQov : codata_mpmc_num_queues_for_device(nBlocks); MPMCQueue* hq=new MPMCQueue[nQ]; codata_mpmc_create_queues(hq,nQ,nBlocks); MPMCQueue* d_q=nullptr; cudaMalloc(&d_q,nQ*sizeof(MPMCQueue)); cudaMemcpy(d_q,hq,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
    for(int i=0;i<nBlocks;++i) if(h_pend[i]) mpmc_host_enqueue(hq,nQ,i);
    cudaMemcpy(d_q,hq,nQ*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.pos_x=d_px; dd.pos_y=d_py; dd.pos_z=d_pz; dd.step_cnt=d_sc; dd.alive=d_al; dd.ndim=ndim; dd.dims[0]=dims[0]; dd.dims[1]=dims[1]; dd.dims[2]=(ndim==3?dims[2]:1); dd.dt=dt; dd.max_steps=steps; dd.n_particles=N; dd.n_blocks[0]=nb[0]; dd.n_blocks[1]=nb[1]; dd.n_blocks[2]=(ndim==3?nb[2]:1); dd.block_size[0]=bs[0]; dd.block_size[1]=bs[1]; dd.block_size[2]=(ndim==3?bs[2]:1); dd.integrator=integ; dd.g=(integ==0?1:2); dd.surf=sf.surf;
    int nWorkers=codata_opt_num_workers_for_device(integ); size_t shmem=codata_opt_shmem_bytes(dd.block_size[0],dd.g,ndim); if(!use_smem) shmem=0;
    if(ndim==3){ cudaFuncSetAttribute(codata_persistent_full<3>,cudaFuncAttributeMaxDynamicSharedMemorySize,49152); } else { cudaFuncSetAttribute(codata_persistent_full<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,49152); }
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_task,d_ov_task,d_ov_cnt,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unf); else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_q,nQ,d_off,d_cnt,d_task,d_ov_task,d_ov_cnt,dd,d_px,d_py,d_pz,d_sc,d_al,d_pend,d_unf);
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    cudaFree(d_px); cudaFree(d_py); if(d_pz) cudaFree(d_pz); cudaFree(d_sc); cudaFree(d_al); cudaFree(d_off); cudaFree(d_cnt); cudaFree(d_task); cudaFree(d_ov_task); cudaFree(d_ov_cnt); cudaFree(d_pend); cudaFree(d_unf); codata_mpmc_destroy_queues(hq,nQ); delete[] hq; cudaFree(d_q);
    if(r>=0) times.push_back((double)ms);
  }
  cudaFree(d_vel); codata_surface_destroy(sf); return median_v(times);
}
bool codata_gpu_trace_many(const double*,const double*,const double*,const int[3],int,const double*,const double*,const double*,int,double,int,int,const int[3],const int[3],double*,double*,double*,int*,bool){ return false; }
bool codata_gpu_fff_trace_many(const double*,const double*,const double*,const int[3],int,const double*,const double*,const double*,int,double,int,int,const int[3],const int[3],double*,double*,double*,int*,bool){ return false; }
} // ftk2
#endif
