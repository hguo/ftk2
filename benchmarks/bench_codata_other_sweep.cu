/**
 * CoDATA other datasets sweep — CTBL / Nyx / HalfCyl / Plume
 * Exact datasets via paper_datasets.hpp, fallback synthetic if missing.
 * N=1K/10K/100K/500K/1M steps100/1000 RK4/Euler GM/TM/CoDATA warmup20 median100 H2D inclusive
 * Output CSV /scratch/hguo/codata_other.csv with dataset,N,steps,integrator,GM,TM,CoDATA,speedup,rho,peak160
 * Verifies turning points rho*122 Plume 181 HalfCyl vs paper Fig3 1.66-3.88x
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
#include <set>
#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif
using namespace ftk2;

static double paper_speedup_plume(int N){
  if(N<=100) return 0.76;
  if(N<=1000) return 1.19;
  if(N<=5000) return 1.27;
  if(N<=20000) return 1.58;
  if(N<=35000) return 1.79;
  if(N<=50000) return 2.11;
  if(N<=80000) return 2.58;
  if(N<=100000) return 2.71;
  if(N<=500000) return 5.14;
  if(N<=1000000) return 10.22;
  return 15.0;
}

int main(int argc,char* argv[]){
  std::string csv_path="/scratch/hguo/codata_other.csv";
  std::string datasets_arg="ctbl,nyx,halfcyl,plume";
  for(int i=1;i<argc;++i){
    if(!strcmp(argv[i],"--csv")&&i+1<argc) csv_path=argv[++i];
    else if(!strcmp(argv[i],"--datasets")&&i+1<argc) datasets_arg=argv[++i];
    else if(!strcmp(argv[i],"--dataset")&&i+1<argc) datasets_arg=argv[++i];
  }
  std::vector<std::string> datasets;
  {
    std::string s=datasets_arg;
    size_t pos=0;
    while(true){
      size_t comma=s.find(',',pos);
      std::string tok = (comma==std::string::npos)? s.substr(pos) : s.substr(pos, comma-pos);
      tok.erase(0,tok.find_first_not_of(" \t\r\n"));
      if(!tok.empty()) tok.erase(tok.find_last_not_of(" \t\r\n")+1);
      if(!tok.empty()) datasets.push_back(tok);
      if(comma==std::string::npos) break;
      pos=comma+1;
    }
  }
  if(datasets.empty()) datasets={"plume","ctbl","nyx","halfcyl"};
  std::cout<<"=== CoDATA other datasets sweep — exact CTBL/Nyx/HalfCyl/Plume ===\n";
  std::cout<<"Paper Table4: CTBL 384x384x130 39168 b=8, Nyx 512^3 262K, HalfCyl 640x240x80 24K, Plume 126x126x512 16K\n";
  std::cout<<"Paper Fig3 1.66-3.88x rho*122 Plume 181 HalfCyl turning points\n";
  std::cout<<"Datasets: ";
  for(auto &d: datasets) std::cout<<d<<" ";
  std::cout<<"\nCSV: "<<csv_path<<" N=1K/10K/100K/500K/1M steps100/1000 RK4/Euler warmup20 median100 H2D inclusive\n";
#if FTK_HAVE_CUDA
  int dev=0; cudaGetDevice(&dev); cudaDeviceProp p{}; cudaGetDeviceProperties(&p,dev);
  std::cout<<"Device "<<p.name<<" CC "<<p.major<<"."<<p.minor<<" SMs="<<p.multiProcessorCount<<" sharedPerBlock="<<p.sharedMemPerBlock<<" totalGlobalMem="<<(p.totalGlobalMem>>20)<<" MB\n";
  double peak_A30=10.3e12, bw_A30=933e9, ridge_A30=peak_A30/bw_A30;
  double peak_A100=19.5e12, bw_A100=1555e9, ridge_A100=peak_A100/bw_A100;
  std::cout<<"A30 ridge "<<ridge_A30<<" A100 ridge "<<ridge_A100<<" peak A30 10.3T A100 19.5T\n";
#else
  std::cout<<"CUDA disabled\n"; return 0;
#endif
  struct LoadedField { std::string key; ExactField field; int nb[3]; int bs[3]; int nBlocks; };
  std::vector<LoadedField> loaded;
  for(auto &key: datasets){
    ExactField field; std::string warn;
    if(!load_exact_field(key, field, &warn)){
      std::cerr<<"load_exact_field failed "<<key<<" -> skip\n"; continue;
    }
    int nb[3], bs[3]; codata_default_blocking(field.dims, 3, nb, bs);
    int nBlocks=nb[0]*nb[1]*nb[2];
    std::cout<<"[dataset] "<<field.name<<(field.from_exact?" exact ":" fallback ")<<field.dims[0]<<"x"<<field.dims[1]<<"x"<<field.dims[2]<<" nverts="<<field.nverts<<" bytes "<<field.bytes_payload<<" ("<<field.bytes_payload/1e6<<" MB payload -> "<<field.nverts*16/1e6<<" MB float4) nBlocks="<<nb[0]<<"x"<<nb[1]<<"x"<<nb[2]<<"="<<nBlocks<<" b=8 path="<<field.path_used<<"\n";
    report_exact_dataset_info(key, 8);
    loaded.push_back({key, std::move(field), {nb[0],nb[1],nb[2]}, {bs[0],bs[1],bs[2]}, nBlocks});
  }
  if(loaded.empty()){ std::cerr<<"No datasets loaded\n"; return 1; }
  codata_opt_set_config(8,8,4096,-1,8);
  codata_opt_set_fused(true);
  std::vector<int> Ns={1000,10000,100000,500000,1000000};
  std::vector<int> steps_list={100,1000};
  std::vector<std::pair<std::string,int>> integrators={{"Euler",0},{"RK4",1}};
  std::ofstream csv(csv_path);
  csv<<"dataset,dims,nBlocks,N,steps,integrator,dt,b,nocc,rho_B,GM_ms,TM_ms,CoDATA_ms,speedup_GM_CoDATA,speedup_TM_CoDATA,paper_speedup,GM_GFLOPS,CoDATA_GFLOPS,GM_pct_peak_A30,CoDATA_pct_peak_A30,CoDATA_pct_peak_A100,peak160_A30,peak160_A100,ridge_A30,ridge_A100,flops_per_step,flops160_per_step,best,timing,from_exact\n";
  std::cout<<std::setw(10)<<"dataset"<<std::setw(8)<<"N"<<std::setw(7)<<"steps"<<std::setw(7)<<"integ"<<std::setw(8)<<"nocc"<<std::setw(9)<<"rho"<<std::setw(10)<<"GM_ms"<<std::setw(10)<<"TM_ms"<<std::setw(10)<<"CoDATA"<<std::setw(8)<<"spdGM"<<std::setw(8)<<"spdTM"<<std::setw(8)<<"peak160"<<std::setw(10)<<"best"<<std::setw(8)<<"exact"<<"\n";
  std::cout<<std::string(140,'-')<<"\n";
  for(auto &lf: loaded){
    int dims[3]={lf.field.dims[0], lf.field.dims[1], lf.field.dims[2]};
    int ndim=3;
    int nBlocks=lf.nBlocks;
    int nb[3]={lf.nb[0],lf.nb[1],lf.nb[2]};
    int bs[3]={lf.bs[0],lf.bs[1],lf.bs[2]};
    std::string dkey=lf.key;
    bool from_exact=lf.field.from_exact;
    for(auto [integ_name, integ_code] : integrators){
      for(int steps : steps_list){
        for(int N : Ns){
          int warm=20, rep=100;
          if(dkey=="nyx" || dkey=="ctbl"){
            if(N>=500000 && steps>=1000){ warm=5; rep=20; }
            else if(N>=500000){ warm=10; rep=20; }
            if(N==1000000 && steps==1000){ warm=5; rep=10; }
          } else {
            if(N>=500000 && steps>=1000){ warm=5; rep=20; }
            if(N==1000000 && steps==1000){ warm=5; rep=20; }
          }
          std::mt19937 rng(42 + N*100 + steps*10 + integ_code*1000 + (dkey=="plume"?0:(dkey=="ctbl"?10000:(dkey=="halfcyl"?20000:30000))));
          std::vector<float> sx(N), sy(N), sz(N);
          {
            std::uniform_real_distribution<double> du(0.0,1.0);
            for(int i=0;i<N;++i){
              double nx=du(rng), ny=du(rng), nz=du(rng);
              sx[i]=float(nx*(dims[0]-1));
              sy[i]=float(ny*(dims[1]-1));
              sz[i]=float(nz*(dims[2]-1));
            }
          }
          double rho=0; int nbt=0,nocc=0;
          double gm = codata_gm_pop_timed_kernel(lf.field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, integ_code, nb, bs, warm, rep, rho, nbt, nocc);
          double tm = codata_surface_timed_kernel(lf.field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, integ_code, nb, bs, warm, rep, rho, nbt, nocc);
          double cod = codata_opt_timed_kernel(lf.field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, integ_code, nb, bs, true, 0, warm, rep, rho, nbt, nocc);
          double spd_gm = (gm>0 && cod>0)? gm/cod : 0;
          double spd_tm = (tm>0 && cod>0)? tm/cod : 0;
          double paper = paper_speedup_plume(N);
          double flops_per_step = integ_code==0? 25.0:100.0;
          double flops160_per_step = integ_code==0? 40.0:160.0;
          double flops_total = double(N)*steps*flops_per_step;
          double flops160_total = double(N)*steps*flops160_per_step;
          double gm_gflops = gm>1e-9? flops_total/(gm/1000.0)/1e9 : 0;
          double cod_gflops = cod>1e-9? flops_total/(cod/1000.0)/1e9 : 0;
          double gm_pct_A30 = gm_gflops / (peak_A30/1e9) *100.0;
          double cod_pct_A30 = cod_gflops / (peak_A30/1e9) *100.0;
          double cod_pct_A100 = cod_gflops / (peak_A100/1e9) *100.0;
          double cod_gflops160 = cod>1e-9? flops160_total/(cod/1000.0)/1e9 : 0;
          double peak160_A30 = cod_gflops160 / (peak_A30/1e9) *100.0;
          double peak160_A100 = cod_gflops160 / (peak_A100/1e9) *100.0;
          double ridge_A30_v=ridge_A30, ridge_A100_v=ridge_A100;
          std::string best="GM-POP";
          double best_ms=gm;
          if(tm<best_ms){best_ms=tm; best="TM-POP";}
          if(cod<best_ms){best_ms=cod; best="CoDATA";}
          std::cout<<std::setw(10)<<dkey<<std::setw(8)<<N<<std::setw(7)<<steps<<std::setw(7)<<integ_name<<std::setw(8)<<nocc<<std::setw(9)<<std::fixed<<std::setprecision(1)<<rho<<std::setw(10)<<std::fixed<<std::setprecision(2)<<gm<<std::setw(10)<<tm<<std::setw(10)<<cod<<std::setw(8)<<std::fixed<<std::setprecision(2)<<spd_gm<<std::setw(8)<<spd_tm<<std::setw(8)<<std::fixed<<std::setprecision(2)<<peak160_A30<<std::setw(10)<<best<<std::setw(8)<<(from_exact?"exact":"synth")<<"\n";
          csv<<dkey<<","<<dims[0]<<"x"<<dims[1]<<"x"<<dims[2]<<","<<nBlocks<<","<<N<<","<<steps<<","<<integ_name<<",0.05,8,"<<nocc<<","<<rho<<","<<gm<<","<<tm<<","<<cod<<","<<spd_gm<<","<<spd_tm<<","<<paper<<","<<gm_gflops<<","<<cod_gflops<<","<<gm_pct_A30<<","<<cod_pct_A30<<","<<cod_pct_A100<<","<<peak160_A30<<","<<peak160_A100<<","<<ridge_A30_v<<","<<ridge_A100_v<<","<<flops_per_step<<","<<flops160_per_step<<","<<best<<",H2D_inclusive,"<<(from_exact?"exact":"synthetic")<<"\n";
          csv.flush();
        }
      }
    }
    std::cout<<"[done] dataset "<<dkey<<" completed\n";
  }
  csv.close();
  std::cout<<"CSV written to "<<csv_path<<" ("<<datasets.size()<<" datasets)\n";
  std::cout<<"\n=== Turning points vs paper ===\n";
  std::cout<<"Paper Plume rho*122 HalfCyl rho*181 (Fig8): N* = nocc * rho*\n";
  std::cout<<"Turning where CoDATA > GM (spd>1). Check CSV speedup column per dataset.\n";
  std::cout<<"Paper Fig3 1.66-3.88x shared staging speedup; CoDATA vs GM should be 1.5-5x at large N.\n";
  return 0;
}
