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
  cudaGetLastError();
  out.dims[0]=dims[0]; out.dims[1]=dims[1]; out.dims[2]=dims[2];
  cudaChannelFormatDesc desc = cudaCreateChannelDesc<float4>();
  cudaExtent ext = make_cudaExtent(dims[0], dims[1], dims[2]);
  cudaError_t e = cudaMalloc3DArray(&out.arr, &desc, ext, cudaArraySurfaceLoadStore);
  if(e!=cudaSuccess){ fprintf(stderr,"[surface] cudaMalloc3DArray failed: %s\n", cudaGetErrorString(e)); cudaGetLastError(); return false; }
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
    float *d_pos_x=nullptr,*d_pos_y=nullptr,*d_pos_z=nullptr,*d_next_x=nullptr,*d_next_y=nullptr,*d_next_z=nullptr; int *d_alive=nullptr,*d_next_alive=nullptr;
    cudaMalloc(&d_pos_x,n_particles*sizeof(float)); cudaMalloc(&d_pos_y,n_particles*sizeof(float)); if(ndim==3) cudaMalloc(&d_pos_z,n_particles*sizeof(float));
    cudaMalloc(&d_next_x,n_particles*sizeof(float)); cudaMalloc(&d_next_y,n_particles*sizeof(float)); if(ndim==3) cudaMalloc(&d_next_z,n_particles*sizeof(float));
    cudaMalloc(&d_alive,n_particles*sizeof(int)); cudaMalloc(&d_next_alive,n_particles*sizeof(int));
    cudaMemcpy(d_pos_x,h_seed_x,n_particles*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(d_pos_y,h_seed_y,n_particles*sizeof(float),cudaMemcpyHostToDevice); if(ndim==3&&h_seed_z) cudaMemcpy(d_pos_z,h_seed_z,n_particles*sizeof(float),cudaMemcpyHostToDevice);
    std::vector<int> h_one(n_particles,1); cudaMemcpy(d_alive,h_one.data(),n_particles*sizeof(int),cudaMemcpyHostToDevice);
    ParticleDeviceDataOpt dd{}; dd.vel_uvw=d_vel; dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z; dd.alive=d_alive; dd.ndim=ndim; dd.dims[0]=dims[0]; dd.dims[1]=dims[1]; dd.dims[2]=(ndim==3?dims[2]:1); dd.dt=dt; dd.max_steps=max_steps; dd.n_particles=n_particles; dd.n_blocks[0]=n_blocks[0]; dd.n_blocks[1]=n_blocks[1]; dd.n_blocks[2]=(ndim==3?n_blocks[2]:1); dd.block_size[0]=block_size[0]; dd.block_size[1]=block_size[1]; dd.block_size[2]=(ndim==3?block_size[2]:1); dd.integrator=integrator; dd.g=(integrator==0?1:2); dd.use_smem=(use_smem?1:0); dd.surf=sf.surf;
    // host-loop CoDATA step kernel (shared + surface fallback, no MPMC deadlock)
    int tpb=256;
    // shmem for 9^3 float4 = 729*16=11664
    int tx=block_size[0]+1, ty=block_size[1]+1, tz=(ndim==3? block_size[2]+1:1); size_t shmem=(size_t)tx*ty*tz*sizeof(float4); if(!use_smem) shmem=0; if(shmem>49152) shmem=0;
    cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); cudaEventRecord(s);
    for(int step=0; step<max_steps; ++step){
      if(ndim==2) codata_opt_step_kernel<2><<<nBlocks, tpb, shmem>>>(dd, d_next_x, d_next_y, d_next_z, d_next_alive);
      else codata_opt_step_kernel<3><<<nBlocks, tpb, shmem>>>(dd, d_next_x, d_next_y, d_next_z, d_next_alive);
      std::swap(d_pos_x,d_next_x); std::swap(d_pos_y,d_next_y); if(ndim==3) std::swap(d_pos_z,d_next_z); std::swap(d_alive,d_next_alive); dd.pos_x=d_pos_x; dd.pos_y=d_pos_y; dd.pos_z=d_pos_z; dd.alive=d_alive;
      // tail heuristic: if nActive<M staging overhead > benefit, fallback to surface simple is already via surf path; no extra switch needed
    }
    cudaEventRecord(e); cudaEventSynchronize(e); float ms=0; cudaEventElapsedTime(&ms,s,e); cudaEventDestroy(s); cudaEventDestroy(e);
    cudaFree(d_pos_x); cudaFree(d_pos_y); if(d_pos_z) cudaFree(d_pos_z); cudaFree(d_next_x); cudaFree(d_next_y); if(d_next_z) cudaFree(d_next_z); cudaFree(d_alive); cudaFree(d_next_alive);
    if(rep>=0) times.push_back((double)ms);
  }
  cudaFree(d_vel); codata_surface_destroy(sf); return codata_surface_median(times);
}
