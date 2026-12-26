/**
 * Comprehensive vanilla CoDATA bench on exact plume — FUSED PREP end-to-end
 * N=100,1K,5K,20K,35K,50K,80K,100K,500K,1M,2M dt0.05 steps 100/1000/10000 centered [0.30,0.45]^3
 * Euler g0 vs RK4 g2, b=8 end-to-end (pos H2D + GPU hist/scan/scatter/enqueue + persistent) warmup20 median100
 * CoDATA now uses giant kernel (coop grid.sync hist->scan->scatter->enqueue->persistent) — no host CUB.
 * GM/TM baselines also include pos H2D for fair comparison; field H2D/surface outside per paper.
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

static double paper_speedup(int N){
  // paper Plume RK4: 0.76@100 1.19@1K 1.27@5K 1.58@20K 1.79@35K 2.11@50K 2.58@80K 2.71@100K 5.14@500K 10.22@1M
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
  return 15.0; // extrap
}

int main(int argc,char* argv[]){
  std::string csv_path="/scratch/hguo/codata_fusedprep.csv";
  std::string dataset="plume";
  for(int i=1;i<argc;++i){
    if(!strcmp(argv[i],"--csv")&&i+1<argc) csv_path=argv[++i];
    else if(!strcmp(argv[i],"--dataset")&&i+1<argc) dataset=argv[++i];
  }
  std::cout<<"=== CoDATA fused-prep comprehensive bench exact plume (end-to-end) ===\n";
#if FTK_HAVE_CUDA
  int dev=0; cudaGetDevice(&dev); cudaDeviceProp p{}; cudaGetDeviceProperties(&p,dev);
  std::cout<<"Device "<<p.name<<" CC "<<p.major<<"."<<p.minor<<" SMs="<<p.multiProcessorCount<<" sharedPerBlock="<<p.sharedMemPerBlock<<" totalGlobalMem="<<(p.totalGlobalMem>>20)<<" MB\n";
  double peak_A30=10.3e12, bw_A30=933e9, ridge_A30=peak_A30/bw_A30;
  double peak_A100=19.5e12, bw_A100=1555e9, ridge_A100=peak_A100/bw_A100;
  std::cout<<"A30 ridge "<<ridge_A30<<" (10.3T/933G) A100 ridge "<<ridge_A100<<" (19.5T/1.55T) paper 2.09%->28.3% peak\n";
#else
  std::cout<<"CUDA disabled\n"; return 0;
#endif
  ExactField field; std::string warn;
  if(!load_exact_field(dataset, field, &warn)){
    std::cerr<<"load_exact_field failed "<<dataset<<"\n"; return 1;
  }
  int dims[3]={field.dims[0],field.dims[1],field.dims[2]}; int ndim=3;
  int nb[3], bs[3]; codata_default_blocking(dims, ndim, nb, bs);
  int nBlocks=nb[0]*nb[1]*nb[2];
  int cur_shm,cur_exch,cur_M,cur_g,cur_Q; codata_opt_get_config(cur_shm,cur_exch,cur_M,cur_g,cur_Q);
  std::cout<<"[plume] "<<field.name<<(field.from_exact?" exact ":" fallback ")<<dims[0]<<"x"<<dims[1]<<"x"<<dims[2]<<" nverts="<<field.nverts<<" bytes "<<field.bytes_payload<<" nBlocks="<<nBlocks<<" b=8 ghost "<<(cur_g==2?"12^3 43.6K":"9^3")<<" 1/SM M=4096 Q8 coop="<<codata_giant_supports_coop()<<"\n";
  std::cout<<"[timing] END-TO-END (pos H2D + GPU prep hist/scan/scatter/enqueue + persistent) — field H2D/surface outside, baselines GM/TM include pos H2D for fairness\n";

  std::vector<int> Ns={100,1000,5000,20000,35000,50000,80000,100000,500000,1000000,2000000};
  std::vector<int> steps_list={100,1000,10000};
  std::vector<std::pair<std::string,int>> integrators={{"Euler",0},{"RK4",1}};

  std::ofstream csv(csv_path);
  csv<<"dataset,N,steps,integrator,dt,b,nBlocks,nocc,rho_B,GM_ms_e2e,TM_ms_e2e,CoDATA_ms_fused,speedup_CoDATA_vs_GM,speedup_CoDATA_vs_TM,paper_speedup,GM_GFLOPS,CoDATA_GFLOPS,GM_pct_peak_A30,CoDATA_pct_peak_A30,CoDATA_pct_peak_A100,ridge_A30,ridge_A100,intensity_naive,intensity_codata,flops_per_step,best,note\n";

  std::cout<<std::setw(7)<<"N"<<std::setw(7)<<"steps"<<std::setw(7)<<"integ"<<std::setw(9)<<"nocc"<<std::setw(9)<<"rho_B"<<std::setw(10)<<"GM_ms"<<std::setw(10)<<"TM_ms"<<std::setw(10)<<"CoDATA"<<std::setw(8)<<"spd_GM"<<std::setw(8)<<"spd_TM"<<std::setw(8)<<"paper"<<std::setw(9)<<"GM_GF"<<std::setw(9)<<"CoD_GF"<<std::setw(8)<<"%pkA30"<<std::setw(8)<<"best"<<"\n";
  std::cout<<std::string(130,'-')<<"\n";

  for(auto [integ_name, integ_code] : integrators){
    for(int steps : steps_list){
      for(int N : Ns){
        // skip heavy combos: 1M*10k and 2M*10k too heavy, use projection via 1k*10
        bool heavy = (N>=500000 && steps>=10000) || (N>=1000000 && steps>=1000 && false);
        // For N>=500K steps 10k skip actual and project
        double proj_factor=1;
        int actual_steps=steps;
        int warm=20, rep=100;
        if(N>=500000 && steps==10000){
          // project: measure 1000 steps *10
          actual_steps=1000;
          proj_factor=10.0;
          warm=5; rep=20;
        }
        if(N>=1000000 && steps==1000){
          warm=5; rep=20;
        }
        if(N>=500000 && steps==1000){
          warm=5; rep=20;
        }
        if(N==2000000){
          // 2M with 100 steps warm5 rep10 else heavy
          if(steps>=1000){ warm=5; rep=10; }
        }
        // seeds centered [0.30,0.45] x [0.30,0.45] x [0.10,0.15] scaled to dims-1 (0.34% vol)
        // also compute nocc~N/32 for centered
        std::mt19937 rng(42+N*100+steps*10+integ_code*1000);
        std::uniform_real_distribution<double> dx(0.30,0.45), dy(0.30,0.45), dz(0.10,0.15);
        std::vector<float> sx(N), sy(N), sz(N);
        for(int i=0;i<N;++i){ double nx=dx(rng), ny=dy(rng), nz=dz(rng); sx[i]=float(nx*(dims[0]-1)); sy[i]=float(ny*(dims[1]-1)); sz[i]=float(nz*(dims[2]-1)); }

        double rho=0; int nbt=0,nocc=0;
        double gm = codata_gm_pop_timed_kernel(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, actual_steps, integ_code, nb, bs, warm, rep, rho, nbt, nocc);
        if(proj_factor!=1) gm*=proj_factor;
        double tm = codata_surface_timed_kernel(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, actual_steps, integ_code, nb, bs, warm, rep, rho, nbt, nocc);
        if(proj_factor!=1) tm*=proj_factor;
        double cod = codata_opt_timed_kernel(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, actual_steps, integ_code, nb, bs, true, 0, warm, rep, rho, nbt, nocc);
        if(proj_factor!=1) cod*=proj_factor;

        double spd_gm = gm>0? gm/cod : 0; // CoDATA speedup vs GM as GM/CoDATA >1 means CoDATA faster
        // Task says speedup CoDATA/GM — but paper numbers are CoDATA faster >1 at large N, so interpret as GM/CoDATA
        // We report both: CoDATA vs GM = GM/CoDATA, and also CoDATA vs TM = TM/CoDATA
        double spd_tm = tm>0? tm/cod : 0;
        // Actually CoDATA/GM <1 at small N, but we report speedup as CoDATA faster ratio = GM/CoDATA
        double paper = paper_speedup(N);
        // FLOP/s: flops = N*steps*FLOPS_per_step
        double flops_per_step = integ_code==0? 25.0:100.0;
        double flops_total = double(N)*steps*flops_per_step;
        double gm_gflops = gm>1e-9? flops_total/(gm/1000.0)/1e9 : 0;
        double cod_gflops = cod>1e-9? flops_total/(cod/1000.0)/1e9 : 0;
        double gm_pct_A30 = gm_gflops / (peak_A30/1e9) *100.0;
        double cod_pct_A30 = cod_gflops / (peak_A30/1e9) *100.0;
        double cod_pct_A100 = cod_gflops / (peak_A100/1e9) *100.0;
        double intensity_naive = flops_per_step / (integ_code==0? 96.0:384.0); // 0.26 RK4 0.26 Euler similar
        double intensity_codata = flops_per_step / (integ_code==0? 12.0:48.0); // 2.08
        std::string best="GM-POP";
        double best_ms=gm;
        if(tm<best_ms){best_ms=tm; best="TM-POP";}
        if(cod<best_ms){best_ms=cod; best="CoDATA";}
        // if heavy, mark note
        std::string note="";
        if(proj_factor!=1) note=" proj "+std::to_string(actual_steps)+"*"+std::to_string((int)proj_factor);

        std::cout<<std::setw(7)<<N<<std::setw(7)<<steps<<std::setw(7)<<integ_name<<std::setw(9)<<nocc<<std::setw(9)<<std::fixed<<std::setprecision(1)<<rho<<std::setw(10)<<std::fixed<<std::setprecision(2)<<gm<<std::setw(10)<<tm<<std::setw(10)<<cod<<std::setw(8)<<std::fixed<<std::setprecision(2)<<spd_gm<<std::setw(8)<<spd_tm<<std::setw(8)<<paper<<std::setw(9)<<std::fixed<<std::setprecision(2)<<gm_gflops<<std::setw(9)<<cod_gflops<<std::setw(8)<<std::fixed<<std::setprecision(2)<<cod_pct_A30<<std::setw(8)<<best<<note<<"\n";
        std::string csv_note = note.empty()? std::string("fused giant coop=")+std::to_string(codata_giant_supports_coop()) : note+" fused";
        csv<<dataset<<","<<N<<","<<steps<<","<<integ_name<<",0.05,8,"<<nBlocks<<","<<nocc<<","<<rho<<","<<gm<<","<<tm<<","<<cod<<","<<spd_gm<<","<<spd_tm<<","<<paper<<","<<gm_gflops<<","<<cod_gflops<<","<<gm_pct_A30<<","<<cod_pct_A30<<","<<cod_pct_A100<<","<<ridge_A30<<","<<ridge_A100<<","<<intensity_naive<<","<<intensity_codata<<","<<flops_per_step<<","<<best<<","<<csv_note<<"\n";
        csv.flush();
        // early timeout guard: if gm>5000ms and N large, still continue but log
      }
    }
  }
  csv.close();
  std::cout<<"CSV written to "<<csv_path<<"\n";
  // turning point summary for RK4 steps 1000
  std::cout<<"\n=== Turning point (A30 exact plume) RK4 steps=1000 ===\n";
  // we already printed per row; user can inspect best column
  std::cout<<"Paper turning point A100 ~35K where CoDATA>GM-POP (rho_B~122) vs A30 expected ~70K (56SM vs108SM)\n";
  std::cout<<"See CSV for best per N and speedups vs paper 0.76@100 1.19@1K 1.79@35K 2.71@100K 5.14@500K 10.22@1M\n";
  return 0;
}
