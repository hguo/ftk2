// ─────────────────────────────────────────────────────────────
// CoDATA Surface host helpers — TM-POP via cudaSurfaceObject_t
// Device helpers (trilinear_interp_surface, codata_surface_simple_kernel) are now in codata_opt.inc
// This file provides host array creation and timed kernels.
// ─────────────────────────────────────────────────────────────
struct CodataSurfaceField {
  cudaArray_t arr=nullptr;
  cudaSurfaceObject_t surf=0;
  int dims[3]={0,0,0};
};
inline bool codata_surface_create(const float4* h_vel_uvw, const int dims[3], CodataSurfaceField& out) {
  out.dims[0]=dims[0]; out.dims[1]=dims[1]; out.dims[2]=dims[2];
  cudaChannelFormatDesc desc = cudaCreateChannelDesc<float4>();
  cudaExtent ext = make_cudaExtent(dims[0], dims[1], dims[2]);
  cudaError_t e = cudaMalloc3DArray(&out.arr, &desc, ext, cudaArraySurfaceLoadStore);
  if(e!=cudaSuccess){ fprintf(stderr,"[surface] cudaMalloc3DArray failed: %s\n", cudaGetErrorString(e)); return false; }
  cudaMemcpy3DParms p={0};
  p.srcPtr = make_cudaPitchedPtr((void*)h_vel_uvw, dims[0]*sizeof(float4), dims[0], dims[1]);
  p.dstArray = out.arr; p.extent = ext; p.kind = cudaMemcpyHostToDevice;
  e = cudaMemcpy3D(&p);
  if(e!=cudaSuccess){ fprintf(stderr,"[surface] cudaMemcpy3D failed: %s\n", cudaGetErrorString(e)); cudaFreeArray(out.arr); out.arr=nullptr; return false; }
  cudaResourceDesc resDesc={}; resDesc.resType=cudaResourceTypeArray; resDesc.res.array.array=out.arr;
  e = cudaCreateSurfaceObject(&out.surf, &resDesc);
  if(e!=cudaSuccess){ fprintf(stderr,"[surface] cudaCreateSurfaceObject failed: %s\n", cudaGetErrorString(e)); cudaFreeArray(out.arr); out.arr=nullptr; return false; }
  return true;
}
inline void codata_surface_destroy(CodataSurfaceField& f){ if(f.surf) cudaDestroySurfaceObject(f.surf); f.surf=0; if(f.arr) cudaFreeArray(f.arr); f.arr=nullptr; }
inline double codata_surface_median(std::vector<double> v){ if(v.empty()) return 0; std::sort(v.begin(), v.end()); size_t n=v.size(); if(n%2==1) return v[n/2]; return 0.5*(v[n/2-1]+v[n/2]); }
double codata_surface_timed_kernel(
    const float4* h_vel_uvw, const int dims[3], int ndim, const float* h_seed_x, const float* h_seed_y, const float* h_seed_z,
    int n_particles, float dt, int max_steps, int integrator, const int n_blocks[3], const int block_size[3],
    int warmup, int repeats, double& out_rho_B, int& out_nblocks, int& out_nocc) {
  { std::set<int> occ; for(int i=0;i<n_particles;++i){int ix=std::clamp((int)std::floor(h_seed_x[i]),0,dims[0]-1);int iy=std::clamp((int)std::floor(h_seed_y[i]),0,dims[1]-1);int iz=(ndim==3?std::clamp((int)std::floor(h_seed_z?h_seed_z[i]:0),0,dims[2]-1):0);int bx=std::min(ix/block_size[0],n_blocks[0]-1);int by=std::min(iy/block_size[1],n_blocks[1]-1);int bz=(ndim==3?std::min(iz/block_size[2],n_blocks[2]-1):0);int bid=bx+n_blocks[0]*(by+n_blocks[1]*bz); occ.insert(bid);} out_nocc=(int)occ.size(); out_nblocks=n_blocks[0]*n_blocks[1]*n_blocks[2]; out_rho_B=out_nocc>0?(double)n_particles/out_nocc:0; }
  CodataSurfaceField sf{}; if(!codata_surface_create(h_vel_uvw, dims, sf)) return 0;
  std::vector<double> times; times.reserve(repeats); int tpb=256;
  for(int rep=-warmup; rep<repeats; ++rep){
    float *d_pos_x=nullptr,*d_pos_y=nullptr,*d_pos_z=nullptr,*d_next_x=nullptr,*d_next_y=nullptr,*d_next_z=nullptr; int *d_alive=nullptr,*d_next_alive=nullptr;
    cudaMalloc(&d_pos_x, n_particles*sizeof(float)); cudaMalloc(&d_pos_y, n_particles*sizeof(float)); if(ndim==3) cudaMalloc(&d_pos_z, n_particles*sizeof(float));
    cudaMalloc(&d_next_x, n_particles*sizeof(float)); cudaMalloc(&d_next_y, n_particles*sizeof(float)); if(ndim==3) cudaMalloc(&d_next_z, n_particles*sizeof(float));
    cudaMalloc(&d_alive, n_particles*sizeof(int)); cudaMalloc(&d_next_alive, n_particles*sizeof(int));
    cudaMemcpy(d_pos_x, h_seed_x, n_particles*sizeof(float), cudaMemcpyHostToDevice); cudaMemcpy(d_pos_y, h_seed_y, n_particles*sizeof(float), cudaMemcpyHostToDevice); if(ndim==3 && h_seed_z) cudaMemcpy(d_pos_z, h_seed_z, n_particles*sizeof(float), cudaMemcpyHostToDevice);
    std::vector<int> h_one(n_particles,1); cudaMemcpy(d_alive, h_one.data(), n_particles*sizeof(int), cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z; dd.alive=d_alive; dd.ndim=ndim; dd.dims[0]=dims[0]; dd.dims[1]=dims[1]; dd.dims[2]=(ndim==3?dims[2]:1); dd.dt=dt; dd.max_steps=max_steps; dd.n_particles=n_particles; dd.n_blocks[0]=n_blocks[0]; dd.n_blocks[1]=n_blocks[1]; dd.n_blocks[2]=(ndim==3?n_blocks[2]:1); dd.block_size[0]=block_size[0]; dd.block_size[1]=block_size[1]; dd.block_size[2]=(ndim==3?block_size[2]:1); dd.integrator=integrator; dd.surf=sf.surf;
    int g=(n_particles+tpb-1)/tpb;
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    for(int step=0; step<max_steps; ++step){
      codata_surface_simple_kernel<<<g,tpb>>>(sf.surf, dd, d_next_x,d_next_y,d_next_z,d_next_alive);
      std::swap(d_pos_x,d_next_x); std::swap(d_pos_y,d_next_y); if(ndim==3) std::swap(d_pos_z,d_next_z); std::swap(d_alive,d_next_alive); dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z; dd.alive=d_alive;
    }
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    cudaFree(d_pos_x); cudaFree(d_pos_y); if(d_pos_z) cudaFree(d_pos_z); cudaFree(d_next_x); cudaFree(d_next_y); if(d_next_z) cudaFree(d_next_z); cudaFree(d_alive); cudaFree(d_next_alive);
    if(rep>=0) times.push_back((double)ms);
  }
  codata_surface_destroy(sf); return codata_surface_median(times);
}
double codata_surface_codata_timed_kernel(
    const float4* h_vel_uvw, const int dims[3], int ndim, const float* h_seed_x, const float* h_seed_y, const float* h_seed_z,
    int n_particles, float dt, int max_steps, int integrator, const int n_blocks[3], const int block_size[3],
    bool use_smem, int nQueues_override, int warmup, int repeats, double& out_rho_B, int& out_nblocks, int& out_nocc) {
  { std::set<int> occ; for(int i=0;i<n_particles;++i){int ix=std::clamp((int)std::floor(h_seed_x[i]),0,dims[0]-1);int iy=std::clamp((int)std::floor(h_seed_y[i]),0,dims[1]-1);int iz=(ndim==3?std::clamp((int)std::floor(h_seed_z?h_seed_z[i]:0),0,dims[2]-1):0);int bx=std::min(ix/block_size[0],n_blocks[0]-1);int by=std::min(iy/block_size[1],n_blocks[1]-1);int bz=(ndim==3?std::min(iz/block_size[2],n_blocks[2]-1):0);int bid=bx+n_blocks[0]*(by+n_blocks[1]*bz); occ.insert(bid);} out_nocc=(int)occ.size(); out_nblocks=n_blocks[0]*n_blocks[1]*n_blocks[2]; out_rho_B=out_nocc>0?(double)n_particles/out_nocc:0; }
  size_t nverts=(size_t)dims[0]*dims[1]*(ndim==3?dims[2]:1);
  float4* d_vel=nullptr; cudaMalloc(&d_vel, nverts*sizeof(float4)); cudaMemcpy(d_vel, h_vel_uvw, nverts*sizeof(float4), cudaMemcpyHostToDevice);
  CodataSurfaceField sf{}; codata_surface_create(h_vel_uvw, dims, sf);
  int nBlocks=n_blocks[0]*n_blocks[1]*(ndim==3?n_blocks[2]:1);
  std::vector<double> times; times.reserve(repeats);
  for(int rep=-warmup; rep<repeats; ++rep){
    float *d_pos_x=nullptr,*d_pos_y=nullptr,*d_pos_z=nullptr; int *d_step_cnt=nullptr,*d_alive=nullptr;
    cudaMalloc(&d_pos_x,n_particles*sizeof(float)); cudaMalloc(&d_pos_y,n_particles*sizeof(float)); if(ndim==3) cudaMalloc(&d_pos_z,n_particles*sizeof(float));
    cudaMalloc(&d_step_cnt,n_particles*sizeof(int)); cudaMalloc(&d_alive,n_particles*sizeof(int));
    cudaMemcpy(d_pos_x,h_seed_x,n_particles*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_pos_y,h_seed_y,n_particles*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&h_seed_z) cudaMemcpy(d_pos_z,h_seed_z,n_particles*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> h_zero(n_particles,0), h_one(n_particles,1); cudaMemcpy(d_step_cnt,h_zero.data(),n_particles*sizeof(int),cudaMemcpyHostToDevice); cudaMemcpy(d_alive,h_one.data(),n_particles*sizeof(int),cudaMemcpyHostToDevice);
    std::vector<int> h_block(n_particles,0); for(int i=0;i<n_particles;++i){int ix=std::clamp((int)floor(h_seed_x[i]),0,dims[0]-1);int iy=std::clamp((int)floor(h_seed_y[i]),0,dims[1]-1);int iz=(ndim==3?std::clamp((int)floor(h_seed_z?h_seed_z[i]:0),0,dims[2]-1):0);int bx=std::min(ix/block_size[0],n_blocks[0]-1);int by=std::min(iy/block_size[1],n_blocks[1]-1);int bz=(ndim==3?std::min(iz/block_size[2],n_blocks[2]-1):0); h_block[i]=bx+n_blocks[0]*(by+n_blocks[1]*bz);}
    int *d_block_ids=nullptr,*d_block_counts=nullptr,*d_block_offsets=nullptr,*d_block_write_pos=nullptr,*d_block_tasklets=nullptr;
    cudaMalloc(&d_block_ids,n_particles*sizeof(int)); cudaMalloc(&d_block_counts,nBlocks*sizeof(int)); cudaMalloc(&d_block_offsets,nBlocks*sizeof(int)); cudaMalloc(&d_block_write_pos,nBlocks*sizeof(int)); cudaMalloc(&d_block_tasklets,n_particles*sizeof(int));
    cudaMemcpy(d_block_ids,h_block.data(),n_particles*sizeof(int),cudaMemcpyHostToDevice); cudaMemset(d_block_counts,0,nBlocks*sizeof(int));
    int tpb=256; int gg=(n_particles+tpb-1)/tpb; codata_histogram_kernel_f<<<gg,tpb>>>(d_block_ids,d_alive,n_particles,d_block_counts,nBlocks);
    void* d_temp=nullptr; size_t temp_bytes=0; cub::DeviceScan::ExclusiveSum(d_temp,temp_bytes,d_block_counts,d_block_offsets,nBlocks); cudaMalloc(&d_temp,temp_bytes); cub::DeviceScan::ExclusiveSum(d_temp,temp_bytes,d_block_counts,d_block_offsets,nBlocks); cudaFree(d_temp);
    cudaMemcpy(d_block_write_pos,d_block_offsets,nBlocks*sizeof(int),cudaMemcpyDeviceToDevice); codata_scatter_kernel_f<<<gg,tpb>>>(d_block_ids,d_alive,n_particles,d_block_offsets,d_block_write_pos,d_block_tasklets);
    int *d_block_batch_next=nullptr; cudaMalloc(&d_block_batch_next,nBlocks*sizeof(int)); cudaMemset(d_block_batch_next,0,nBlocks*sizeof(int));
    int *d_block_pending=nullptr; cudaMalloc(&d_block_pending,nBlocks*sizeof(int)); cudaMemset(d_block_pending,0,nBlocks*sizeof(int));
    std::vector<int> h_counts(nBlocks); cudaMemcpy(h_counts.data(),d_block_counts,nBlocks*sizeof(int),cudaMemcpyDeviceToHost); std::vector<int> h_pending(nBlocks,0); for(int i=0;i<nBlocks;++i) if(h_counts[i]>0) h_pending[i]=1; cudaMemcpy(d_block_pending,h_pending.data(),nBlocks*sizeof(int),cudaMemcpyHostToDevice);
    int nQueues=nQueues_override? nQueues_override : codata_mpmc_num_queues_for_device(nBlocks); if(nQueues<1)nQueues=1; if(nQueues>16)nQueues=16;
    MPMCQueue* h_queues=new MPMCQueue[nQueues]; for(int i=0;i<nQueues;++i) h_queues[i]={}; codata_mpmc_create_queues(h_queues,nQueues,nBlocks);
    MPMCQueue* d_queues=nullptr; cudaMalloc(&d_queues,nQueues*sizeof(MPMCQueue)); cudaMemcpy(d_queues,h_queues,nQueues*sizeof(MPMCQueue),cudaMemcpyHostToDevice);
    int g2=(nBlocks+tpb-1)/tpb; codata_enqueue_blocklets_kernel<<<g2,tpb>>>(d_block_counts,nBlocks,d_queues,nQueues);
    int* d_global_unfinished=nullptr; cudaMalloc(&d_global_unfinished,sizeof(int)); int h_unfinished=n_particles; cudaMemcpy(d_global_unfinished,&h_unfinished,sizeof(int),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z; dd.step_cnt=d_step_cnt; dd.alive=d_alive; dd.ndim=ndim; dd.dims[0]=dims[0]; dd.dims[1]=dims[1]; dd.dims[2]=(ndim==3?dims[2]:1); dd.dt=dt; dd.max_steps=max_steps; dd.n_particles=n_particles; dd.n_blocks[0]=n_blocks[0]; dd.n_blocks[1]=n_blocks[1]; dd.n_blocks[2]=(ndim==3?n_blocks[2]:1); dd.block_size[0]=block_size[0]; dd.block_size[1]=block_size[1]; dd.block_size[2]=(ndim==3?block_size[2]:1); dd.integrator=integrator; dd.g=(integrator==0?1:2); dd.surf=sf.surf;
    int nWorkers=codata_opt_num_workers_for_device(integrator); size_t shmem=codata_opt_shmem_bytes(dd.block_size[0],dd.g,ndim); if(!use_smem) shmem=0;
    if(ndim==3){ if(integrator==0){ cudaFuncSetAttribute(codata_persistent_full<3>, cudaFuncAttributeMaxDynamicSharedMemorySize,49152); cudaFuncSetAttribute(codata_persistent_full<3>, cudaFuncAttributePreferredSharedMemoryCarveout,100);} else cudaFuncSetAttribute(codata_persistent_full<3>, cudaFuncAttributeMaxDynamicSharedMemorySize,49152);} else cudaFuncSetAttribute(codata_persistent_full<2>, cudaFuncAttributeMaxDynamicSharedMemorySize,49152);
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    if(ndim==2) codata_persistent_full<2><<<nWorkers,256,shmem>>>(d_queues,nQueues,d_block_offsets,d_block_counts,d_block_batch_next,d_block_tasklets,dd,d_pos_x,d_pos_y,d_pos_z,d_step_cnt,d_alive,d_block_pending,d_global_unfinished);
    else codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_queues,nQueues,d_block_offsets,d_block_counts,d_block_batch_next,d_block_tasklets,dd,d_pos_x,d_pos_y,d_pos_z,d_step_cnt,d_alive,d_block_pending,d_global_unfinished);
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    cudaFree(d_pos_x); cudaFree(d_pos_y); if(d_pos_z) cudaFree(d_pos_z); cudaFree(d_step_cnt); cudaFree(d_alive);
    cudaFree(d_block_ids); cudaFree(d_block_counts); cudaFree(d_block_offsets); cudaFree(d_block_write_pos); cudaFree(d_block_tasklets); cudaFree(d_block_batch_next); cudaFree(d_block_pending);
    codata_mpmc_destroy_queues(h_queues,nQueues); delete[] h_queues; cudaFree(d_queues); cudaFree(d_global_unfinished);
    if(rep>=0) times.push_back((double)ms);
  }
  cudaFree(d_vel); codata_surface_destroy(sf); return codata_surface_median(times);
}
