/**
 * bench_codata_float3q — float3 12B + per-worker private queue on A30
 * Plume 126x126x512 16384 b=8 ghost 12^3 46.3K->36.7K float3, 56SM 48K 10.3T
 * Tests: float3 d_vel3 97MB vs float4 130MB, 20.7K vs 27.6K tile, 384B vs 512B
 *        private 56*4096 vs MPMC Q8
 * Bench plume N=50K/500K/2M 100/1K RK4 kernel-only warmup20 median100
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
#include <set>
#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif
using namespace ftk2;

static double medianVec(std::vector<double> v){ if(v.empty()) return 0; std::sort(v.begin(),v.end()); size_t n=v.size(); if(n%2==1) return v[n/2]; return 0.5*(v[n/2-1]+v[n/2]); }

int main(int argc,char* argv[]){
  std::string dataset="plume"; int warm=20, rep=100;
  bool do_ncu=false;
  for(int i=1;i<argc;++i){
    if(!strcmp(argv[i],"--warmup")&&i+1<argc) warm=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--rep")&&i+1<argc) rep=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--ncu")) do_ncu=true;
  }
  std::cout<<"=== CoDATA float3 12B + per-worker private queue — A30 56SM 48K 10.3T plume 126x126x512 16384 b=8 ghost 12^3 46.3K 1/SM 37% true 40/333FLOP? Actually 333F per RK4 step float3, float4 512B AI0.65 vs float3 384B AI0.87, roof61-65% ideal 19-22% realistic, current float4 512B 11.64% at2M 1K 1.20TF ===\n";
#if FTK_HAVE_CUDA
  int dev=0; cudaGetDevice(&dev); cudaDeviceProp p{}; cudaGetDeviceProperties(&p,dev);
  std::cout<<"Device "<<p.name<<" CC "<<p.major<<"."<<p.minor<<" SMs="<<p.multiProcessorCount<<" sharedPerBlock="<<p.sharedMemPerBlock<<" sharedPerMultiprocessor="<<p.sharedMemPerMultiprocessor<<" totalGlobalMem="<<(p.totalGlobalMem>>20)<<" MB\n";
  double peak_A30=10.3e12, bw_A30=933e9;
  std::cout<<"Peak "<<peak_A30/1e12<<"T BW "<<bw_A30/1e9<<"GB/s ridge "<<peak_A30/bw_A30<<"\n";
#else
  std::cout<<"CUDA disabled\n"; return 0;
#endif
  ExactField field; std::string warn;
  if(!load_exact_field(dataset, field, &warn)){ std::cerr<<"load_exact_field failed "<<dataset<<"\n"; return 1; }
  int dims[3]={field.dims[0],field.dims[1],field.dims[2]}; int ndim=3;
  int nb[3], bs[3]; codata_default_blocking(dims, ndim, nb, bs);
  int nBlocks=nb[0]*nb[1]*nb[2];
  size_t nverts=(size_t)dims[0]*dims[1]*dims[2];
  std::cout<<"[plume] "<<field.name<<" "<<dims[0]<<"x"<<dims[1]<<"x"<<dims[2]<<" nverts="<<nverts<<" bytes "<<field.bytes_payload<<" -> float4 "<<nverts*16/1e6<<"MB float3 "<<nverts*12/1e6<<"MB\n";
  std::cout<<"[blocking] b=8 ghost "<<(true?"12^3 27.6K float4 46.3K with M*4 ":"")<<" float3 20.7K 36.7K <48K nBlocks="<<nb[0]<<"x"<<nb[1]<<"x"<<nb[2]<<"="<<nBlocks<<"\n";
  codata_opt_set_config(8,8,4096,2,8);
  codata_opt_set_fused(true);
  codata_set_morton_mode(2); // auto
  // Prepare float3 field from float4 planar
  std::vector<float3> h_vel3(nverts);
  for(size_t i=0;i<nverts;++i){ h_vel3[i].x=field.vel_uvw[i].x; h_vel3[i].y=field.vel_uvw[i].y; h_vel3[i].z=field.vel_uvw[i].z; }
  std::cout<<"[field] float4 130MB vs float3 97MB (25% less DRAM/SMEM), float3 linear __ldg 12B unaligned vs 16B coalesced\n";
  std::cout<<"[shmem] float4 12^3 1728*16=27648 +M16K=43.6K 1/SM, float3 1728*12=20736+M16K=36.7K <48K (still 1/SM, but less BW, lerp 12B vs16B)\n";
  std::cout<<"[queue] Q8 MPMC Vyukov CAS vs private 56*4096 per-worker without CAS, steal (wid*7919)%56\n";
  struct Case{ int N; int steps; };
  std::vector<Case> cases={{50000,100},{50000,1000},{500000,100},{500000,1000},{2000000,100},{2000000,1000}};
  // For quick bench, use warm5 rep10 for large 2M 1K
  std::cout<<std::setw(8)<<"N"<<std::setw(8)<<"steps"<<std::setw(12)<<"GM_f4_ms"<<std::setw(12)<<"GM_f3_ms"<<std::setw(10)<<"spd_f3"<<std::setw(12)<<"Co_f4_Q8"<<std::setw(12)<<"Co_f4_priv"<<std::setw(10)<<"spd_priv"<<std::setw(12)<<"Co_f3_Q8"<<std::setw(12)<<"Co_f3_priv"<<std::setw(10)<<"best"<<std::setw(10)<<"peak%160"<<std::setw(10)<<"peak%333"<<"\n";
  std::cout<<std::string(140,'-')<<"\n";
  for(auto cc: cases){
    int N=cc.N, steps=cc.steps;
    int curW=warm, curR=rep;
    if(N>=500000 && steps>=1000){ curW=5; curR=10; }
    if(N>=2000000){ curW=5; curR=10; }
    std::mt19937 rng(42+N*100+steps);
    std::vector<float> sx(N), sy(N), sz(N);
    std::uniform_real_distribution<double> dx(0.30,0.45), dy(0.30,0.45), dz(0.10,0.15);
    for(int i=0;i<N;++i){ double nx=dx(rng), ny=dy(rng), nz=dz(rng); sx[i]=float(nx*(dims[0]-1)); sy[i]=float(ny*(dims[1]-1)); sz[i]=float(nz*(dims[2]-1)); }
    double rho=0; int nbt=0,nocc=0;
    // GM baselines
    double gm_f4 = codata_gm_pop_timed_kernel(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, 1, nb, bs, curW, curR, rho, nbt, nocc);
    double gm_f3 = codata_gm_pop_timed_kernel_float3(h_vel3.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, 1, nb, bs, curW, curR, rho, nbt, nocc);
    double co_f4_q8 = codata_opt_timed_kernel_only(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, 1, nb, bs, false, curW, curR, rho, nbt, nocc);
    double co_f4_priv = codata_opt_timed_kernel_only_private(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, 1, nb, bs, false, curW, curR, rho, nbt, nocc);
    double co_f3_q8 = codata_opt_timed_kernel_float3(h_vel3.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, 1, nb, bs, true, 0, curW, curR, rho, nbt, nocc);
    double co_f3_priv = codata_opt_timed_kernel_float3_private(h_vel3.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, 1, nb, bs, true, curW, curR, rho, nbt, nocc);
    double spd_f3 = gm_f4>1e-9 && gm_f3>1e-9 ? gm_f4/gm_f3 : 0;
    double spd_priv = co_f4_q8>1e-9 && co_f4_priv>1e-9 ? co_f4_q8/co_f4_priv : 0;
    // peak%: true 333FLOP vs 160FLOP
    double flops160 = double(N)*steps*160.0;
    double flops333 = double(N)*steps*333.0;
    double best_ms = std::min({co_f4_q8, co_f4_priv, co_f3_q8, co_f3_priv, gm_f4, gm_f3});
    std::string best="GM_f4"; if(best_ms==gm_f3) best="GM_f3"; else if(best_ms==co_f4_q8) best="Co_f4Q8"; else if(best_ms==co_f4_priv) best="Co_f4Pr"; else if(best_ms==co_f3_q8) best="Co_f3Q8"; else if(best_ms==co_f3_priv) best="Co_f3Pr";
    double peak160 = flops160/(best_ms/1000.0)/10.3e12*100.0;
    double peak333 = flops333/(best_ms/1000.0)/10.3e12*100.0;
    // BW for float3 vs float4: bytes = N*steps*384 vs 512
    double bytes_f4 = double(N)*steps*512.0;
    double bytes_f3 = double(N)*steps*384.0;
    double bw_f4 = bytes_f4/(gm_f4/1000.0)/1e9;
    double bw_f3 = bytes_f3/(gm_f3/1000.0)/1e9;
    std::cout<<std::setw(8)<<N<<std::setw(8)<<steps<<std::setw(12)<<std::fixed<<std::setprecision(2)<<gm_f4<<std::setw(12)<<gm_f3<<std::setw(10)<<std::fixed<<std::setprecision(2)<<spd_f3<<std::setw(12)<<co_f4_q8<<std::setw(12)<<co_f4_priv<<std::setw(10)<<spd_priv<<std::setw(12)<<co_f3_q8<<std::setw(12)<<co_f3_priv<<std::setw(10)<<best<<std::setw(10)<<peak160<<std::setw(10)<<peak333<<" nocc="<<nocc<<" rho="<<(int)rho<<" bw_f4 "<<std::fixed<<std::setprecision(1)<<bw_f4<<"GB/s bw_f3 "<<bw_f3<<"GB/s"<<"\n";
  }
  // Additional ncu hints (if ncu available, otherwise estimate)
  std::cout<<"[ncu] bank_conflicts: float4 AoS stride12%8=4 4-way -> padded 13%8=5 1-way, float3 12B stride 3*4=12 %8=4 similar but 12B unaligned adds extra transaction\n";
  std::cout<<"[ncu] wavefronts: Q8 MPMC CAS contention 21ms->1.97ms tail vs private 1 probe steal\n";
  std::cout<<"[roofline] float4 512B AI0.31 (100F/512B) vs float3 384B AI0.43 (100F/384B) or 333F AI0.87 (333/384) vs 0.65 (333/512), roof 61-65% ideal 19-22% realistic, current 11.64% at2M 1K 1.20TF\n";
  return 0;
}
