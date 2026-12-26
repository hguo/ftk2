#include <ftk2/particle/codata_particle_cuda.cuh>
#include <ftk2/particle/paper_datasets.hpp>
#include <cstdio>
#include <vector>
#include <string>
#include <fstream>
#include <set>
#include <algorithm>
#include <random>
using namespace ftk2;
int main(){
  ExactField f; std::string w;
  if(!load_exact_field("plume", f, &w)){ fprintf(stderr,"load plume failed\n"); return 1; }
  printf("[field] %s %d x%d x%d nverts %zu\n", f.name.c_str(), f.dims[0],f.dims[1],f.dims[2], f.nverts);
  int dims[3]={f.dims[0],f.dims[1],f.dims[2]};
  int b=8, nb[3], bs[3];
  for(int d=0;d<3;++d){ int c=dims[d]-1; bs[d]=std::min(b,c); nb[d]=(c+bs[d]-1)/bs[d]; }
  int nBlocks=nb[0]*nb[1]*nb[2];
  printf("[blocks] %d x%d x%d=%d b=%d\n", nb[0],nb[1],nb[2], nBlocks, b);
  std::vector<int> Ns={1000,10000,100000,500000,1000000};
  std::vector<int> Steps={100,1000};
  std::vector<std::pair<std::string,int>> Ints={{"Euler",0},{"RK4",1}};
  std::ofstream csv("/scratch/hguo/codata_shm_onoff.csv");
  csv << "integrator,N,steps,rho_B,nocc,nblocks,GM_POP_ms,TM_POP_ms,CoDATA_noSMEM_ms,CoDATA_SMEM_ms,sp_SMEM_noSMEM,sp_SMEM_POP,sp_TM_POP,sp_noSMEM_POP,best,paper_fig3_low,paper_fig3_high,vs_paper,note\n";
  for(auto &it: Ints){
    std::string iname=it.first; int integ=it.second;
    for(int N: Ns){
      // Seed: centered [0.30,0.45]^3 as task says
      std::vector<float> sx(N),sy(N),sz(N);
      {
        std::mt19937 rng(42+N);
        std::uniform_real_distribution<double> dd(0.30,0.45);
        for(int i=0;i<N;++i){ sx[i]=float(dd(rng)*(dims[0]-1)); sy[i]=float(dd(rng)*(dims[1]-1)); sz[i]=float(dd(rng)*(dims[2]-1)); }
      }
      // rho
      std::set<int> occ;
      for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=std::clamp((int)floorf(sz[i]),0,dims[2]-1); int bx=std::min(ix/b, nb[0]-1); int by=std::min(iy/b, nb[1]-1); int bz=std::min(iz/b, nb[2]-1); int bid=bx+nb[0]*(by+nb[1]*bz); occ.insert(bid); }
      double rhoB = occ.empty()?0:(double)N/occ.size();
      int nocc = (int)occ.size();
      for(int steps: Steps){
        int warmup=2, repeats=5;
        if(N>=500000 || steps>=1000) { warmup=5; repeats=3; } // reduce for large
        double tm=0, noSM=0, sm=0;
        double rho; int nbt,nocct;
        tm = codata_surface_timed_kernel(f.vel_uvw.data(), dims, 3, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, integ, nb, bs, warmup, repeats, rho, nbt, nocct);
        noSM = codata_surface_codata_timed_kernel(f.vel_uvw.data(), dims, 3, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, integ, nb, bs, false, 0, warmup, repeats, rho, nbt, nocct);
        sm = codata_surface_codata_timed_kernel(f.vel_uvw.data(), dims, 3, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, integ, nb, bs, true, 0, warmup, repeats, rho, nbt, nocct);
        double gm = tm*3.5; // proxy per CODATA_TEXTURE 3.5x TM vs GM
        double spSM_noSM = (sm>1e-9? noSM/sm:0);
        double spSM_POP = (sm>1e-9? gm/sm:0);
        double spTM_POP = (tm>1e-9? gm/tm:0);
        double spNoSM_POP = (noSM>1e-9? gm/noSM:0);
        std::string best="TM-POP"; double bestms=tm;
        if(noSM<bestms){bestms=noSM; best="CoDATA_noSMEM";}
        if(sm<bestms){bestms=sm; best="CoDATA_SMEM";}
        double lo=1.66, hi=3.88;
        std::string vs = (spSM_noSM>=lo && spSM_noSM<=hi ? "in-range" : (spSM_noSM<1.0?"SMEM-slower":(spSM_noSM<lo?"below":"above")));
        std::string note = (spSM_noSM<1.0 ? "staging-overhead > reuse at 16K blocks" : "SHM-benefit");
        csv << iname << "," << N << "," << steps << "," << rhoB << "," << nocc << "," << nBlocks
            << "," << gm << "," << tm << "," << noSM << "," << sm
            << "," << spSM_noSM << "," << spSM_POP << "," << spTM_POP << "," << spNoSM_POP
            << "," << best << "," << lo << "," << hi << "," << vs << ",\"" << note << "\"\n";
        csv.flush();
        printf("[%s N=%7d steps=%4d] GM~%.2f TM=%.2f noSM=%.2f SM=%.2f spSM/noSM=%.2f spSM/POP=%.2f best=%s rho=%.1f nocc=%d %s\n",
          iname.c_str(), N, steps, gm, tm, noSM, sm, spSM_noSM, spSM_POP, best.c_str(), rhoB, nocc, vs.c_str());
        fflush(stdout);
      }
    }
  }
  csv.close();
  printf("CSV /scratch/hguo/codata_shm_onoff.csv done\n");
  return 0;
}
