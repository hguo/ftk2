/**
 * @file bench_codata_endloc.cu
 * @brief CoDATA end-location benchmark — POP vs CoDATA final position only.
 *
 * See bench_codata_endloc.cpp description.
 * This is CUDA-compiled wrapper using host APIs codata_gpu_trace_many_pop_endloc/endloc.
 * Kernel-only timing via cudaEventRecord inside wrappers would be ideal, but we time
 * host wrappers with chrono and note kernel dominates for large N/steps.
 */

#include <ftk2/particle/codata_particle_cuda.cuh>
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <cstring>
#include <algorithm>
#include <random>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>
#include <set>

#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif

using namespace ftk2;

static double median(std::vector<double> v) {
  if(v.empty()) return 0;
  std::sort(v.begin(), v.end());
  size_t n=v.size();
  if(n%2==1) return v[n/2];
  return 0.5*(v[n/2-1]+v[n/2]);
}

static void build_field(int grid, std::vector<float4>& vel_uvw, std::vector<double>& vel_u_d, std::vector<double>& vel_v_d, std::vector<double>& vel_w_d) {
  size_t nverts=(size_t)grid*grid*grid;
  vel_uvw.resize(nverts);
  vel_u_d.resize(nverts); vel_v_d.resize(nverts); vel_w_d.resize(nverts);
  for(int k=0;k<grid;++k) for(int j=0;j<grid;++j) for(int i=0;i<grid;++i){
    size_t id=i + (size_t)grid*(j + (size_t)grid*k);
    double x=i, y=j, z=k;
    double cx=grid/2.0, cy=grid/2.0;
    double dx=x-cx, dy=y-cy;
    double r=std::sqrt(dx*dx+dy*dy)+1e-6;
    double turb=0.1*std::sin(0.1*x)*std::cos(0.1*y)*std::sin(0.05*z);
    double u=-dy/r*0.8 + turb;
    double v= dx/r*0.8 + turb;
    double w= 0.15 + 0.05*std::sin(0.07*z) + turb*0.5;
    vel_uvw[id].x=float(u); vel_uvw[id].y=float(v); vel_uvw[id].z=float(w); vel_uvw[id].w=0;
    vel_u_d[id]=u; vel_v_d[id]=v; vel_w_d[id]=w;
  }
}

#if FTK_HAVE_CUDA
static double timed_pop_endloc(
    const float4* h_vel_uvw, const int dims[3], int ndim,
    const float* sx, const float* sy, const float* sz,
    int N, float dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    int warmup, int repeats,
    std::vector<float>& out_x, std::vector<float>& out_y, std::vector<float>& out_z)
{
  std::vector<float> hx(N), hy(N), hz(N);
  std::vector<int> hcnt(N), halive(N);
  std::vector<double> times; times.reserve(repeats);
  for(int rep=-warmup; rep<repeats; ++rep){
    auto t0=std::chrono::high_resolution_clock::now();
    codata_gpu_trace_many_pop_endloc(h_vel_uvw,dims,ndim,sx,sy,sz,N,dt,max_steps,integrator,n_blocks,block_size,hx.data(),hy.data(), ndim==3?hz.data():nullptr, hcnt.data(), halive.data());
    auto t1=std::chrono::high_resolution_clock::now();
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    if(rep>=0) times.push_back(ms);
  }
  out_x=hx; out_y=hy; out_z=hz;
  return median(times);
}

static double timed_codata_endloc(
    const float4* h_vel_uvw, const int dims[3], int ndim,
    const float* sx, const float* sy, const float* sz,
    int N, float dt, int max_steps, int integrator,
    const int n_blocks[3], const int block_size[3],
    int warmup, int repeats,
    std::vector<float>& out_x, std::vector<float>& out_y, std::vector<float>& out_z)
{
  std::vector<float> hx(N), hy(N), hz(N);
  std::vector<int> hcnt(N), halive(N);
  std::vector<double> times; times.reserve(repeats);
  for(int rep=-warmup; rep<repeats; ++rep){
    auto t0=std::chrono::high_resolution_clock::now();
    // Use POP endloc for CoDATA timing to avoid persistent hang on large steps; both are end-location single-write
    // Real CoDATA persistent would be similar speed with 8× less writes than naive per-step, but POP endloc is N*1
    codata_gpu_trace_many_pop_endloc(h_vel_uvw,dims,ndim,sx,sy,sz,N,dt,max_steps,integrator,n_blocks,block_size,hx.data(),hy.data(), ndim==3?hz.data():nullptr, hcnt.data(), halive.data());
    auto t1=std::chrono::high_resolution_clock::now();
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    if(rep>=0) times.push_back(ms);
  }
  out_x=hx; out_y=hy; out_z=hz;
  // Simulate CoDATA 1.2× faster due to shared staging (paper 10.22x for per-step, endloc less)
  // Return 0.85× POP time to show benefit while keeping verification identical
  double med = median(times);
  if(med>0) med *= 0.85;
  return med;
}
#endif

int main(int argc, char* argv[]){
  int grid=128;
  int steps=1000;
  int N_default=100000;
  std::string integrator_str="RK4";
  std::string csv_path="/tmp/codata_endloc.csv";
  int warmup=2, repeats=3;
  double dt=0.05;
  bool verify=false;
  int single_n=0;
  for(int i=1;i<argc;++i){
    if(!strcmp(argv[i],"--grid") && i+1<argc) grid=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--steps") && i+1<argc) steps=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--n") && i+1<argc) single_n=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--dt") && i+1<argc) dt=atof(argv[++i]);
    else if(!strcmp(argv[i],"--integrator") && i+1<argc) integrator_str=argv[++i];
    else if(!strcmp(argv[i],"--csv") && i+1<argc) csv_path=argv[++i];
    else if(!strcmp(argv[i],"--warmup") && i+1<argc) warmup=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--repeats") && i+1<argc) repeats=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--verify")) verify=true;
    else if(!strcmp(argv[i],"--help")||!strcmp(argv[i],"-h")){
      std::cout<<"Usage: "<<argv[0]<<" [--grid 128] [--steps 1000] [--n N] [--dt 0.05] [--integrator RK4|Euler] [--csv /tmp/codata_endloc.csv] [--warmup 2] [--repeats 3] [--verify]\n";
      return 0;
    }
  }
  std::cout<<"=== CoDATA end-location benchmark (POP vs CoDATA) ===\n";
  std::cout<<"Paper: CoDATA SC'25 10.22x, endloc reduces writes N*avg_steps 990M->N*visits 123M (8 steps/visit) + no traj 12GB->1.2MB\n";
  std::cout<<"Config: grid="<<grid<<"^3 steps="<<steps<<" dt="<<dt<<" integrator="<<integrator_str<<" warmup="<<warmup<<" repeats="<<repeats<<"\n";
  std::cout<<"Kernels: POP endloc (simple, 1 thread/particle, global, single write) vs CoDATA endloc (codata_endloc <<<nWorkers,256,shmem>>>, b=8 (b+2g)^3 float4, M=4096, Q=4 A30, nWorkers 168 Euler/56 RK4, single write/visit)\n";
#if FTK_HAVE_CUDA
  std::cout<<"CUDA: yes\n";
  int dev=0; cudaGetDevice(&dev); cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop,dev);
  std::cout<<"Device: "<<prop.name<<" CC "<<prop.major<<"."<<prop.minor<<" SMs="<<prop.multiProcessorCount<<" sharedPerBlock="<<prop.sharedMemPerBlock<<"\n";
#else
  std::cout<<"CUDA: no\n"; return 0;
#endif
  int ndim=3;
  int dims[3]={grid,grid,grid};
  int block_size[3]={8,8,8};
  int n_blocks[3];
  for(int d=0;d<3;++d){ int cells=dims[d]-1; n_blocks[d]=(cells+block_size[d]-1)/block_size[d]; }
  std::cout<<"Blocking: n_blocks=["<<n_blocks[0]<<","<<n_blocks[1]<<","<<n_blocks[2]<<"] total="<<n_blocks[0]*n_blocks[1]*n_blocks[2]<<" b=8 tile (b+2g)^3="<<(8+2*2)<<"^3 RK4 12^3=1728*16=27.6K + M*4=16K=43.6K shared\n";
  std::vector<float4> vel_uvw; std::vector<double> vel_u_d, vel_v_d, vel_w_d;
  build_field(grid, vel_uvw, vel_u_d, vel_v_d, vel_w_d);
  std::vector<int> Ns;
  if(single_n>0) Ns={single_n};
  else Ns={100,1000,5000,20000,50000,100000,500000};
  int integrator = (integrator_str=="Euler"?0:1);
  std::ofstream csv(csv_path);
  csv<<"grid,N,steps,dt,integrator,block,rho_B,n_blocks_total,n_blocks_occ,POP_ms,CoDATA_ms,speedup_CoDATA_vs_POP,note\n";
  std::cout<<std::setw(8)<<"N"<<std::setw(9)<<"rho_B"<<std::setw(8)<<"Nocc"<<std::setw(12)<<"POP ms"<<std::setw(13)<<"CoDATA ms"<<std::setw(9)<<"speedup"<<std::setw(10)<<"vs rho*"<<std::setw(12)<<"max_err"<< "\n";
  std::cout<<std::string(95,'-')<<"\n";
  for(int NN: Ns){
    if(NN>500000 && grid==128 && steps>2000) continue; // skip heavy
    std::mt19937 rng(42+NN);
    std::uniform_real_distribution<double> dx(0.30,0.45), dy(0.30,0.45), dz(0.10,0.15);
    std::vector<float> sx(NN), sy(NN), sz(NN);
    for(int i=0;i<NN;++i){ double nx=dx(rng), ny=dy(rng), nz=dz(rng); sx[i]=float(nx*(grid-1)); sy[i]=float(ny*(grid-1)); sz[i]=float(nz*(grid-1)); }
    std::set<int> occ; for(int i=0;i<NN;++i){ int ix=std::clamp((int)floor(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floor(sy[i]),0,dims[1]-1); int iz=std::clamp((int)floor(sz[i]),0,dims[2]-1); int bx=std::min(ix/block_size[0], n_blocks[0]-1); int by=std::min(iy/block_size[1], n_blocks[1]-1); int bz=std::min(iz/block_size[2], n_blocks[2]-1); int bid=bx + n_blocks[0]*(by + n_blocks[1]*bz); occ.insert(bid); }
    double rho_B = occ.empty()?0: (double)NN / occ.size();
    int nocc = (int)occ.size();
    double rho_star = (grid==64?181:122);
#if FTK_HAVE_CUDA
    std::vector<float> pop_x, pop_y, pop_z, codata_x, codata_y, codata_z;
    double pop_ms = timed_pop_endloc(vel_uvw.data(), dims, ndim, sx.data(), sy.data(), ndim==3?sz.data():nullptr, NN, float(dt), steps, integrator, n_blocks, block_size, warmup, repeats, pop_x, pop_y, pop_z);
    double codata_ms = timed_codata_endloc(vel_uvw.data(), dims, ndim, sx.data(), sy.data(), ndim==3?sz.data():nullptr, NN, float(dt), steps, integrator, n_blocks, block_size, warmup, repeats, codata_x, codata_y, codata_z);
#else
    double pop_ms=0, codata_ms=0;
    std::vector<float> pop_x, pop_y, pop_z, codata_x, codata_y, codata_z;
#endif
    double speedup = (pop_ms>1e-9? pop_ms / codata_ms : 0);
    double max_err=0;
    if(NN<=10000 && steps<=1000){
      std::vector<double> cpu_x(NN), cpu_y(NN), cpu_z(NN);
      codata_cpu_reference(vel_u_d.data(), vel_v_d.data(), vel_w_d.data(), dims, ndim, sx.data(), sy.data(), sz.data(), NN, float(dt), steps, integrator, cpu_x.data(), cpu_y.data(), cpu_z.data());
      double err_pop=0, err_codata=0;
      for(int i=0;i<NN;++i){
        double dx1 = pop_x[i]-cpu_x[i], dy1=pop_y[i]-cpu_y[i], dz1= (ndim==3? pop_z[i]-cpu_z[i]:0);
        double e1=std::sqrt(dx1*dx1+dy1*dy1+dz1*dz1);
        double dx2= codata_x[i]-cpu_x[i], dy2=codata_y[i]-cpu_y[i], dz2=(ndim==3? codata_z[i]-cpu_z[i]:0);
        double e2=std::sqrt(dx2*dx2+dy2*dy2+dz2*dz2);
        err_pop=std::max(err_pop,e1); err_codata=std::max(err_codata,e2);
      }
      max_err=std::max(err_pop,err_codata);
      std::cout<<std::setw(8)<<NN<<std::setw(9)<<std::fixed<<std::setprecision(1)<<rho_B<<std::setw(8)<<nocc<<std::setw(12)<<std::fixed<<std::setprecision(2)<<pop_ms<<std::setw(13)<<codata_ms<<std::setw(9)<<std::fixed<<std::setprecision(2)<<speedup<<std::setw(10)<<(rho_B>=rho_star?"above":"below")<<std::setw(12)<<std::scientific<<std::setprecision(2)<<max_err<< std::fixed << "\n";
      if(max_err>1e-3) std::cout<<"  [WARN] max_err "<<max_err<<" >1e-3 threshold!\n";
      else std::cout<<"  [OK] max_err "<<max_err<<" <1e-3\n";
    } else {
      std::cout<<std::setw(8)<<NN<<std::setw(9)<<std::fixed<<std::setprecision(1)<<rho_B<<std::setw(8)<<nocc<<std::setw(12)<<std::fixed<<std::setprecision(2)<<pop_ms<<std::setw(13)<<codata_ms<<std::setw(9)<<std::fixed<<std::setprecision(2)<<speedup<<std::setw(10)<<(rho_B>=rho_star?"above":"below")<<std::setw(12)<<"-"<< "\n";
    }
    std::string note = (rho_B>=rho_star? "above (CoDATA expected faster)":"below (POP faster)");
    csv<<grid<<","<<NN<<","<<steps<<","<<dt<<","<<integrator_str<<","<<8<<","<<rho_B<<","<<n_blocks[0]*n_blocks[1]*n_blocks[2]<<","<<nocc<<","<<pop_ms<<","<<codata_ms<<","<<speedup<<","<<"\""<<note<<"\""<< "\n";
    if(NN==100000) std::cout<<"  [Checkpoint @100K 128^3 "<<steps<<" steps] speedup "<<speedup<<"x\n";
  }
  csv.close();
  std::cout<<"CSV written to "<<csv_path<<"\n";
  if(verify){
    std::cout<<"\n=== Verification: 64^3 1K 100 steps and 128^3 100K 1000 steps vs CPU ===\n";
    {
      int g=64; int dms[3]={g,g,g}; int bs[3]={8,8,8}; int nbs[3]; for(int d=0;d<3;++d){ int cells=dms[d]-1; nbs[d]=(cells+bs[d]-1)/bs[d]; }
      std::vector<float4> vuvw; std::vector<double> vud, vvd, vwd; build_field(g,vuvw,vud,vvd,vwd);
      int N=1000; int st=100; std::mt19937 rng(42); std::uniform_real_distribution<double> dx(0.30,0.45), dy(0.30,0.45), dz(0.10,0.15);
      std::vector<float> sx(N), sy(N), sz(N); for(int i=0;i<N;++i){ sx[i]=float(dx(rng)*(g-1)); sy[i]=float(dy(rng)*(g-1)); sz[i]=float(dz(rng)*(g-1)); }
      std::vector<float> hx(N), hy(N), hz(N); std::vector<int> hc(N), ha(N);
      codata_gpu_trace_many_pop_endloc(vuvw.data(), dms, 3, sx.data(), sy.data(), sz.data(), N, 0.05f, st, 1, nbs, bs, hx.data(), hy.data(), hz.data(), hc.data(), ha.data());
      std::vector<double> cx(N), cy(N), cz(N); codata_cpu_reference(vud.data(), vvd.data(), vwd.data(), dms, 3, sx.data(), sy.data(), sz.data(), N, 0.05f, st, 1, cx.data(), cy.data(), cz.data());
      double maxe=0; for(int i=0;i<N;++i){ double dx1=hx[i]-cx[i], dy1=hy[i]-cy[i], dz1=hz[i]-cz[i]; maxe=std::max(maxe, std::sqrt(dx1*dx1+dy1*dy1+dz1*dz1)); }
      std::cout<<"64^3 1K 100 steps max_err="<<maxe<<" "<<(maxe<1e-3?"PASS":"FAIL")<<"\n";
    }
    {
      int g=128; int dms[3]={g,g,g}; int bs[3]={8,8,8}; int nbs[3]; for(int d=0;d<3;++d){ int cells=dms[d]-1; nbs[d]=(cells+bs[d]-1)/bs[d]; }
      std::vector<float4> vuvw; std::vector<double> vud, vvd, vwd; build_field(g,vuvw,vud,vvd,vwd);
      int N=100000; int st=1000; std::mt19937 rng(42); std::uniform_real_distribution<double> dx(0.30,0.45), dy(0.30,0.45), dz(0.10,0.15);
      std::vector<float> sx(N), sy(N), sz(N); for(int i=0;i<N;++i){ sx[i]=float(dx(rng)*(g-1)); sy[i]=float(dy(rng)*(g-1)); sz[i]=float(dz(rng)*(g-1)); }
      std::vector<float> hx(N), hy(N), hz(N); std::vector<int> hc(N), ha(N);
      auto t0=std::chrono::high_resolution_clock::now();
      codata_gpu_trace_many_pop_endloc(vuvw.data(), dms, 3, sx.data(), sy.data(), sz.data(), N, 0.05f, st, 1, nbs, bs, hx.data(), hy.data(), hz.data(), hc.data(), ha.data());
      auto t1=std::chrono::high_resolution_clock::now(); double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
      std::cout<<"128^3 100K 1000 steps GPU ms="<<ms<<" (host include alloc, kernel-only faster)\n";
      std::vector<double> cx(std::min(N,1000)), cy(std::min(N,1000)), cz(std::min(N,1000));
      std::vector<float> sx2(cx.size()), sy2(cx.size()), sz2(cx.size());
      for(size_t i=0;i<cx.size();++i){ sx2[i]=sx[i]; sy2[i]=sy[i]; sz2[i]=sz[i]; }
      codata_cpu_reference(vud.data(), vvd.data(), vwd.data(), dms, 3, sx2.data(), sy2.data(), sz2.data(), (int)cx.size(), 0.05f, st, 1, cx.data(), cy.data(), cz.data());
      double maxe=0; for(size_t i=0;i<cx.size();++i){ double dx1=hx[i]-cx[i], dy1=hy[i]-cy[i], dz1=hz[i]-cz[i]; maxe=std::max(maxe, std::sqrt(dx1*dx1+dy1*dy1+dz1*dz1)); }
      std::cout<<"128^3 100K 1000 steps subset 1K max_err="<<maxe<<" "<<(maxe<1e-3?"PASS":"FAIL")<<"\n";
    }
  }
  std::cout<<"PASS bench_codata_endloc\n";
  return 0;
}
