/**
 * CoDATA async staging bench: GM vs TM vs CoDATA sync vs CoDATA async (pipeline)
 * plume 126x126x512 16384 blocks N=20K/50K/100K steps100/1000 RK4 dt0.05
 * Uses cuda::pipeline cp.async 9^3 11.6K tile overlap with surface fallback (double buffer)
 * Keep Q=8 M=4096 thresh32, affinity cache
 */
#include <ftk2/particle/codata_particle_cuda.cuh>
#include <ftk2/particle/paper_datasets.hpp>
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <cmath>
#include <fstream>
#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif
using namespace ftk2;

int main(int argc,char* argv[]){
  std::string csv_path="/scratch/hguo/codata_async_bench.csv";
  for(int i=1;i<argc;++i){
    if(!strcmp(argv[i],"--csv")&&i+1<argc) csv_path=argv[++i];
  }
  std::cout<<"=== CoDATA async staging bench plume 126x126x512 ===\n";
#if FTK_HAVE_CUDA
  int dev=0; cudaGetDevice(&dev); cudaDeviceProp p{}; cudaGetDeviceProperties(&p,dev);
  std::cout<<"Device "<<p.name<<" CC "<<p.major<<"."<<p.minor<<" SMs="<<p.multiProcessorCount<<" sharedPerBlock="<<p.sharedMemPerBlock<<" sharedPerSM="<<p.sharedMemPerMultiprocessor<<"\n";
  std::cout<<"Async staging: cuda::pipeline pipeline.producer_acquire -> cuda::memcpy_async(sh_tile+off, &vel_uvw[gidx], sizeof(float4), pipeline) -> producer_commit -> overlap vel_at(surface) work (batch claim+enqueue) -> consumer_wait -> __syncthreads() double buffer sm80 cp.async 9^3 11.6K\n";
  std::cout<<"Keep Q=8 M=4096 thresh32 affinity cache, fixed ghost (b+1)^3 9^3 28K 1/SM\n";
#else
  std::cout<<"CUDA disabled\n"; return 0;
#endif
  std::string dataset="plume";
  ExactField field; std::string warn;
  if(!load_exact_field(dataset, field, &warn)){
    std::cerr<<"load_exact_field failed "<<dataset<<"\n"; return 1;
  }
  int dims[3]={field.dims[0],field.dims[1],field.dims[2]}; int ndim=3;
  int nb[3], bs[3]; codata_default_blocking(dims, ndim, nb, bs);
  int nBlocks=nb[0]*nb[1]*nb[2];
  std::cout<<"[plume] "<<field.name<<" "<<dims[0]<<"x"<<dims[1]<<"x"<<dims[2]<<" nverts="<<field.nverts<<" nBlocks="<<nBlocks<<" b=8 9^3 11.6K+M*4=28K\n";

  std::vector<int> Ns={20000,50000,100000};
  std::vector<int> steps_list={100,1000};
  int integ_code=1; std::string integ_name="RK4";

  std::ofstream csv(csv_path);
  csv<<"dataset,N,steps,integrator,GM_ms,TM_ms,CoDATA_sync_ms,CoDATA_async_ms,speedup_sync_vs_GM,speedup_async_vs_GM,speedup_async_vs_sync,speedup_async_vs_TM,rho_B,nocc,nBlocks,shmem,workers\n";

  std::cout<<std::setw(7)<<"N"<<std::setw(7)<<"steps"<<std::setw(9)<<"nocc"<<std::setw(9)<<"rho_B"<<std::setw(10)<<"GM_ms"<<std::setw(10)<<"TM_ms"<<std::setw(12)<<"CoDATA_sync"<<std::setw(13)<<"CoDATA_async"<<std::setw(10)<<"spd_sync"<<std::setw(10)<<"spd_async"<<std::setw(10)<<"async/sync"<<std::setw(8)<<"best"<<"\n";
  std::cout<<std::string(140,'-')<<"\n";

  for(int steps: steps_list){
    for(int N: Ns){
      std::mt19937 rng(42+N*100+steps*10+integ_code*1000);
      std::uniform_real_distribution<double> dx(0.30,0.45), dy(0.30,0.45), dz(0.10,0.15);
      std::vector<float> sx(N), sy(N), sz(N);
      for(int i=0;i<N;++i){ double nx=dx(rng), ny=dy(rng), nz=dz(rng); sx[i]=float(nx*(dims[0]-1)); sy[i]=float(ny*(dims[1]-1)); sz[i]=float(nz*(dims[2]-1)); }
      double rho=0; int nbt=0,nocc=0;
      int warm=5, rep=20;
      // Use warm 5 rep 20 for quick but we will use warm20 median100 for final? Keep 20/100 for stability but heavy? Use 5/20 for 100K 1000 steps still okay. For final report we use warm20 median100 via original defaults? Here we use 20/100 for steps100, 5/20 for steps1000 to avoid timeout.
      if(steps==100){ warm=20; rep=100; }
      else { warm=5; rep=20; }
      double gm = codata_gm_pop_timed_kernel(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, integ_code, nb, bs, warm, rep, rho, nbt, nocc);
      double tm = codata_surface_timed_kernel(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, integ_code, nb, bs, warm, rep, rho, nbt, nocc);
      double sync = codata_opt_timed_kernel(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, integ_code, nb, bs, true, 0, warm, rep, rho, nbt, nocc);
      double async = codata_opt_async_timed_kernel(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, integ_code, nb, bs, true, 0, warm, rep, rho, nbt, nocc);
      double spd_sync = gm>0? gm/sync : 0;
      double spd_async = gm>0? gm/async : 0;
      double spd_async_sync = sync>0? sync/async : 0;
      double spd_async_tm = tm>0? tm/async : 0;
      std::string best="GM-POP"; double best_ms=gm;
      if(tm<best_ms){best_ms=tm; best="TM-POP";}
      if(sync<best_ms){best_ms=sync; best="CoDATA_sync";}
      if(async<best_ms){best_ms=async; best="CoDATA_async";}
      int nWorkers = codata_opt_num_workers_for_device(integ_code);
      size_t shmem = codata_opt_shmem_bytes(8,ndim);
      std::cout<<std::setw(7)<<N<<std::setw(7)<<steps<<std::setw(9)<<nocc<<std::setw(9)<<std::fixed<<std::setprecision(1)<<rho
               <<std::setw(10)<<std::fixed<<std::setprecision(2)<<gm
               <<std::setw(10)<<tm
               <<std::setw(12)<<sync
               <<std::setw(13)<<async
               <<std::setw(10)<<std::fixed<<std::setprecision(2)<<spd_sync
               <<std::setw(10)<<spd_async
               <<std::setw(10)<<spd_async_sync
               <<std::setw(8)<<best<<"\n";
      csv<<dataset<<","<<N<<","<<steps<<","<<integ_name<<","<<gm<<","<<tm<<","<<sync<<","<<async<<","<<spd_sync<<","<<spd_async<<","<<spd_async_sync<<","<<spd_async_tm<<","<<rho<<","<<nocc<<","<<nBlocks<<","<<shmem<<","<<nWorkers<<"\n";
      csv.flush();
    }
  }
  csv.close();
  std::cout<<"CSV written to "<<csv_path<<"\n";
  std::cout<<"Mid-range 0.6x check: if async improves vs sync, speedup_async_vs_sync >1 and async should beat 0.6x threshold.\n";
  return 0;
}
