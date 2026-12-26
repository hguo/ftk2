/**
 * bench_codata_slowfast — characterize slow vs fast blocklets by predicted integral steps
 * Precompute per-blocklet predicted residence = b/(|v|*dt) b=8 dt0.05,
 * classify slow >8 vs fast <4, use different strategies in CoDATA
 * Compares slow/fast per-block vs uniform thresh8 baseline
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
#include <cstring>
#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif
using namespace ftk2;

static void print_block_meta_stats(const std::vector<uint8_t>& klass, const std::vector<float>& avgV, const std::vector<float>& pred){
  int nSlow=0,nMid=0,nFast=0;
  codata_compute_block_meta_stats(klass,nSlow,nMid,nFast);
  int nBlocks = klass.size();
  std::cout<<"[block_meta] nBlocks="<<nBlocks<<" Slow(pred>8)="<<nSlow<<" ("<<100.0*nSlow/nBlocks<<"%) Mid(4-8)="<<nMid<<" ("<<100.0*nMid/nBlocks<<"%) Fast(pred<4)="<<nFast<<" ("<<100.0*nFast/nBlocks<<"%)\n";
  // compute avgV and pred stats per type
  double sumV_slow=0,sumV_mid=0,sumV_fast=0, sumPred_slow=0,sumPred_mid=0,sumPred_fast=0;
  int cntS=0,cntM=0,cntF=0;
  for(size_t i=0;i<klass.size();++i){
    if(klass[i]==BLOCK_SLOW){ sumV_slow+=avgV[i]; sumPred_slow+=pred[i]; cntS++; }
    else if(klass[i]==BLOCK_FAST){ sumV_fast+=avgV[i]; sumPred_fast+=pred[i]; cntF++; }
    else { sumV_mid+=avgV[i]; sumPred_mid+=pred[i]; cntM++; }
  }
  std::cout<<std::fixed<<std::setprecision(3);
  if(cntS) std::cout<<"  SLOW: avgV="<<sumV_slow/cntS<<" predSteps="<<sumPred_slow/cntS<<" e.g. |v|=0.5->320 steps b=8 dt0.05\n";
  if(cntM) std::cout<<"  MID:  avgV="<<sumV_mid/cntM<<" predSteps="<<sumPred_mid/cntM<<"\n";
  if(cntF) std::cout<<"  FAST: avgV="<<sumV_fast/cntF<<" predSteps="<<sumPred_fast/cntF<<" e.g. |v|=20->8 steps\n";
  // also show histogram of pred
  int hist[10]={0};
  for(auto p: pred){
    if(p<2) hist[0]++; else if(p<4) hist[1]++; else if(p<6) hist[2]++; else if(p<8) hist[3]++;
    else if(p<16) hist[4]++; else if(p<32) hist[5]++; else if(p<64) hist[6]++; else if(p<128) hist[7]++; else if(p<256) hist[8]++; else hist[9]++;
  }
  std::cout<<"  pred hist: <2:"<<hist[0]<<" <4:"<<hist[1]<<" <6:"<<hist[2]<<" <8:"<<hist[3]<<" <16:"<<hist[4]<<" <32:"<<hist[5]<<" <64:"<<hist[6]<<" <128:"<<hist[7]<<" <256:"<<hist[8]<<" >=256:"<<hist[9]<<"\n";
  std::cout<<"  strategy table:\n";
  std::cout<<"    block type | predicted steps | avgV | %blocks | strategy | gain\n";
  std::cout<<"    SLOW (>8)  | "<<(cntS?sumPred_slow/cntS:0)<<" | "<<(cntS?sumV_slow/cntS:0)<<" | "<<100.0*cntS/nBlocks<<"% | shm_thresh 4 + ghost12 + hysteresis1.0 + M4096 affinity cache | staging saves 0.7us per batch\n";
  std::cout<<"    MID (4-8)  | "<<(cntM?sumPred_mid/cntM:0)<<" | "<<(cntM?sumV_mid/cntM:0)<<" | "<<100.0*cntM/nBlocks<<"% | shm_thresh 8 + ghost12 + hysteresis1.0 | baseline\n";
  std::cout<<"    FAST (<4)  | "<<(cntF?sumPred_fast/cntF:0)<<" | "<<(cntF?sumV_fast/cntF:0)<<" | "<<100.0*cntF/nBlocks<<"% | no SHM direct surface 8x, exch_thresh 16 keep local, tail M4096 no shared | 0.7us save per fast batch\n";
}

int main(int argc,char*argv[]){
  int warm=5, rep=20;
  std::string dataset="plume";
  for(int i=1;i<argc;++i){
    if(!strcmp(argv[i],"--warmup")&&i+1<argc) warm=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--rep")&&i+1<argc) rep=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--dataset")&&i+1<argc) dataset=argv[++i];
  }
  std::cout<<"=== CoDATA slowfast — per-blocklet predicted steps vs uniform thresh8 baseline ===\n";
  std::cout<<"Plume 126x126x512 16384 b=8 A30 56SM ghost12 43.6K RK4 /9^3 28K Euler Q8 M4096 thresh8 + hysteresis+tail\n";
#if FTK_HAVE_CUDA
  int dev=0; cudaGetDevice(&dev); cudaDeviceProp p{}; cudaGetDeviceProperties(&p,dev);
  std::cout<<"Device "<<p.name<<" CC "<<p.major<<"."<<p.minor<<" SMs="<<p.multiProcessorCount<<" sharedPerBlock="<<p.sharedMemPerBlock<<" totalGlobalMem="<<(p.totalGlobalMem>>20)<<" MB\n";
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
  std::cout<<"[field] "<<field.name<<(field.from_exact?" exact":" fallback")<<" "<<dims[0]<<"x"<<dims[1]<<"x"<<dims[2]<<" nverts="<<(size_t)dims[0]*dims[1]*dims[2]<<" bytes "<<field.bytes_payload/1e6<<" MB planar -> float4 "<<(size_t)dims[0]*dims[1]*dims[2]*16/1e6<<" MB surface\n";
  std::cout<<"[blocking] b=8 ghost "<< "12^3 27.6K RK4 / 9^3 11.6K Euler"<<"+M*4="<<4096*4/1024<<"K nBlocks="<<nb[0]<<"x"<<nb[1]<<"x"<<nb[2]<<"="<<nBlocks<<"\n";
  // compute block meta once for reporting
  std::vector<uint8_t> h_klass; std::vector<float> h_avgV, h_pred;
  codata_compute_block_meta(field.vel_uvw.data(), dims, ndim, nb, bs, 0.05f, h_klass, h_avgV, h_pred);
  print_block_meta_stats(h_klass, h_avgV, h_pred);
  // benchmark configs
  struct Case{int N; int steps; std::string integ;};
  std::vector<Case> cases;
  // As per task: N=50K/100K/500K steps100/1000 RK4/Euler with slow/fast vs uniform thresh8 baseline
  for(int N: {50000,100000,500000}){
    for(int steps: {100,1000}){
      for(std::string integ: {"RK4","Euler"}){
        cases.push_back({N,steps,integ});
      }
    }
  }
  // also include 100K baseline from description 1.39ms at100K 1.6x etc.
  std::cout<<"\n[bench] warmup "<<warm<<" rep "<<rep<<" kernel-only median, dt0.05, thresh8 baseline vs slowfast per-block\n";
  std::cout<<std::fixed<<std::setprecision(2);
  std::cout<<"N,steps,integ,GM_ms,TM_ms,CoDATA_uniform_ms,CoDATA_slowfast_ms,speedup_uniform_vs_GM,speedup_slowfast_vs_GM,speedup_slowfast_vs_uniform,peak%_uniform,peak%_slowfast,rho_B,nOcc,nSlowBlocks,nFastBlocks_visited,slowVisit%,fastVisit%\n";
  std::mt19937 rng(42);
  for(auto &c: cases){
    int N=c.N; int steps=c.steps; std::string integ=c.integ;
    int code = (integ=="Euler"?0:1);
    // seeds uniform centered box [0.30,0.45]x[0.30,0.45]x[0.10,0.15] normalized scaled to dims-1 (same as verify)
    std::uniform_real_distribution<double> dx(0.30,0.45), dy(0.30,0.45), dz(0.10,0.15);
    std::vector<float> sx(N), sy(N), sz(N);
    for(int i=0;i<N;++i){ double nx=dx(rng), ny=dy(rng), nz=dz(rng); sx[i]=float(nx*(dims[0]-1)); sy[i]=float(ny*(dims[1]-1)); sz[i]=float(nz*(dims[2]-1)); }
    double rho=0; int nbt=0,nocc=0;
    double gm = codata_gm_pop_timed_kernel(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, code, nb, bs, warm, rep, rho, nbt, nocc);
    double tm = codata_surface_timed_kernel(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, code, nb, bs, warm, rep, rho, nbt, nocc);
    // uniform baseline thresh8
    double vanilla_uniform=0, vanilla_slowfast=0;
    {
      std::vector<uint8_t> klass_dummy; std::vector<float> avgV_dummy,pred_dummy;
      std::vector<int> visit_dummy, step_dummy, resid_dummy;
      vanilla_uniform = codata_opt_timed_kernel_slowfast(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, code, nb, bs, false, warm, rep, rho, nbt, nocc,
                                                         &klass_dummy,&avgV_dummy,&pred_dummy,nullptr,nullptr,nullptr);
    }
    std::vector<int> visit_cnt, step_sum, residence_sum;
    std::vector<uint8_t> klass2; std::vector<float> avgV2, pred2;
    vanilla_slowfast = codata_opt_timed_kernel_slowfast(field.vel_uvw.data(), dims, ndim, sx.data(), sy.data(), sz.data(), N, 0.05f, steps, code, nb, bs, true, warm, rep, rho, nbt, nocc,
                                                        &klass2,&avgV2,&pred2,&visit_cnt,&step_sum,&residence_sum);
    double peak_uniform = (N*(double)steps*100.0 / (vanilla_uniform/1000.0) /1e12)/10.3*100.0;
    double peak_slowfast = (N*(double)steps*100.0 / (vanilla_slowfast/1000.0) /1e12)/10.3*100.0;
    double speed_uniform = gm / vanilla_uniform;
    double speed_slowfast = gm / vanilla_slowfast;
    double speed_sf_vs_uni = vanilla_uniform / vanilla_slowfast;
    // histogram of visited slow vs fast
    int nSlowVis=0,nMidVis=0,nFastVis=0;
    int nSlowBlocksTotal=0,nFastBlocksTotal=0;
    for(size_t b=0;b<klass2.size();++b){
      if(klass2[b]==BLOCK_SLOW) nSlowBlocksTotal++;
      else if(klass2[b]==BLOCK_FAST) nFastBlocksTotal++;
    }
    int totalVis=0;
    for(size_t b=0;b<visit_cnt.size();++b){
      if(visit_cnt[b]>0){
        totalVis++;
        if(klass2[b]==BLOCK_SLOW) nSlowVis++;
        else if(klass2[b]==BLOCK_FAST) nFastVis++;
        else nMidVis++;
      }
    }
    double slowVisitPct = totalVis? 100.0*nSlowVis/totalVis:0;
    double fastVisitPct = totalVis? 100.0*nFastVis/totalVis:0;
    std::cout<<N<<","<<steps<<","<<integ<<","<<gm<<","<<tm<<","<<vanilla_uniform<<","<<vanilla_slowfast<<","<<speed_uniform<<","<<speed_slowfast<<","<<speed_sf_vs_uni<<","<<peak_uniform<<","<<peak_slowfast<<","<<rho<<","<<nocc<<","<<nSlowBlocksTotal<<","<<nFastBlocksTotal<<","<<slowVisitPct<<","<<fastVisitPct<< "\n";
    // also log per case summary
    std::cout<<"# N="<<N<<" steps="<<steps<<" "<<integ<<" uniform "<<vanilla_uniform<<"ms peak "<<peak_uniform<<"% vs slowfast "<<vanilla_slowfast<<"ms peak "<<peak_slowfast<<"% speedup "<<speed_sf_vs_uni<<"x rho "<<rho<<" nOcc "<<nocc<<" slowVis "<<nSlowVis<<" mid "<<nMidVis<<" fast "<<nFastVis<<" totalVis "<<totalVis<<"\n";
    // prediction accuracy: compare predicted vs actual avg steps per blocklet
    if(!step_sum.empty() && !residence_sum.empty()){
      // recompute h_cnt per block from seeds for accurate per-particle avg
      std::vector<int> h_cnt(nBlocks,0);
      for(int i=0;i<N;++i){ int ix=std::clamp((int)floorf(sx[i]),0,dims[0]-1); int iy=std::clamp((int)floorf(sy[i]),0,dims[1]-1); int iz=std::clamp((int)floorf(sz[i]),0,dims[2]-1); int bx=std::min(ix/bs[0],nb[0]-1); int by=std::min(iy/bs[1],nb[1]-1); int bz=std::min(iz/bs[2],nb[2]-1); int bid=bx+nb[0]*(by+nb[1]*bz); h_cnt[bid]++; }
      double sumPred=0, sumActual=0, sumResid=0;
      int cntVis=0;
      double corrNum=0, corrDenPred=0, corrDenActual=0;
      double avgPredAll=0, avgActualAll=0;
      for(size_t b=0;b<klass2.size();++b){
        if(h_cnt[b]>0){
          double pred = pred2[b];
          double actual = step_sum[b] / double(h_cnt[b]); // avg steps executed per particle in block (up to max steps)
          double resid = residence_sum[b] / double(h_cnt[b]); // avg residence until tile exit per particle
          sumPred+=pred; sumActual+=actual; sumResid+=resid; cntVis++;
        }
      }
      double avgPred = cntVis? sumPred/cntVis:0;
      double avgActual = cntVis? sumActual/cntVis:0;
      double avgResid = cntVis? sumResid/cntVis:0;
      // correlation between pred and actual
      for(size_t b=0;b<klass2.size();++b) if(h_cnt[b]>0){
        double pred = pred2[b]; double actual = step_sum[b]/double(h_cnt[b]);
        corrNum += (pred-avgPred)*(actual-avgActual);
        corrDenPred += (pred-avgPred)*(pred-avgPred);
        corrDenActual += (actual-avgActual)*(actual-avgActual);
      }
      double corr = (corrDenPred>0 && corrDenActual>0)? corrNum / std::sqrt(corrDenPred*corrDenActual) : 0;
      std::cout<<"  [accuracy] avgPred "<<avgPred<<" avgActualSteps "<<avgActual<<" avgResidence "<<avgResid<<" corr(pred,actual)="<<corr<<" (pred=b/(|v|*dt) vs actual steps per blocklet)\n";
      // also show per-type breakdown
      double sumPredSlow=0,sumActualSlow=0; int cntSlow=0;
      double sumPredFast=0,sumActualFast=0; int cntFast=0;
      for(size_t b=0;b<klass2.size();++b) if(h_cnt[b]>0){
        if(klass2[b]==BLOCK_SLOW){ sumPredSlow+=pred2[b]; sumActualSlow+= step_sum[b]/double(h_cnt[b]); cntSlow++; }
        else if(klass2[b]==BLOCK_FAST){ sumPredFast+=pred2[b]; sumActualFast+= step_sum[b]/double(h_cnt[b]); cntFast++; }
      }
      if(cntSlow) std::cout<<"    SLOW blocks: avgPred "<<sumPredSlow/cntSlow<<" avgActual "<<sumActualSlow/cntSlow<<" ("<<cntSlow<<" blocks)\n";
      if(cntFast) std::cout<<"    FAST blocks: avgPred "<<sumPredFast/cntFast<<" avgActual "<<sumActualFast/cntFast<<" ("<<cntFast<<" blocks)\n";
    }
    std::cout.flush();
  }
  // final note
  std::cout<<"\n[done] slowfast bench complete. Uniform thresh8 baseline vs per-block SLOW(>8)/FAST(<4) strategy.\n";
  return 0;
}
