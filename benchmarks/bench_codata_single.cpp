// CoDATA single — GM-POP vs TM-POP vs CoDATA pure-GPU live MPMC
// 3-way only, float32 AoS float4, kernel-only warmup20 median, plume 126x126x512 16384 blocks
#include <ftk2/particle/codata_particle_cuda.cuh>
#include <ftk2/particle/paper_datasets.hpp>
#include <iostream>
#include <iomanip>
#include <vector>
#include <set>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
using namespace ftk2;
struct Res { double gm=0,tm=0,codata=0; double rho=0; int nbt=0,nocc=0; };
static Res bench3(const float4* vel,int dims[3],int ndim,int N,float dt,int steps,int integ,int nb[3],int bs[3],int warm,int rep,int nQov){
  Res r;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> ux(0.30f*(dims[0]-1),0.45f*(dims[0]-1));
  std::uniform_real_distribution<float> uy(0.30f*(dims[1]-1),0.45f*(dims[1]-1));
  std::uniform_real_distribution<float> uz(0.10f*(dims[2]-1),0.15f*(dims[2]-1));
  std::vector<float> sx(N),sy(N),sz(N);
  for(int i=0;i<N;++i){ sx[i]=ux(rng); sy[i]=uy(rng); sz[i]=uz(rng); }
  double rho2; int nbt2,nocc2;
  double t_gm = ftk2::codata_gm_pop_timed_kernel(vel,dims,ndim,sx.data(),sy.data(),sz.data(),N,dt,steps,integ,nb,bs,warm,rep,rho2,nbt2,nocc2);
  printf("GM done %f ms\n",t_gm); fflush(stdout);
  double rho3; int nbt3,nocc3;
  double t_tm = ftk2::codata_surface_timed_kernel(vel,dims,ndim,sx.data(),sy.data(),sz.data(),N,dt,steps,integ,nb,bs,warm,rep,rho3,nbt3,nocc3);
  printf("TM done %f ms\n",t_tm); fflush(stdout);
  double rho1; int nbt1,nocc1;
  double t_codata = ftk2::codata_opt_timed_kernel(vel,dims,ndim,sx.data(),sy.data(),sz.data(),N,dt,steps,integ,nb,bs,true,nQov,warm,rep,rho1,nbt1,nocc1);
  printf("CoDATA done %f ms\n",t_codata); fflush(stdout);
  r.gm=t_gm; r.tm=t_tm; r.codata=t_codata; r.rho=rho1; r.nbt=nbt1; r.nocc=nocc1;
  return r;
}
int main(int argc,char*argv[]){
  std::string dataset="plume";
  int steps=100, warm=20, rep=10;
  int integ=1; // RK4
  float dt=0.05f;
  int bs=8;
  for(int i=1;i<argc;++i){
    if(!strcmp(argv[i],"--dataset")&&i+1<argc) dataset=argv[++i];
    else if(!strcmp(argv[i],"--steps")&&i+1<argc) steps=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--warmup")&&i+1<argc) warm=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--repeats")&&i+1<argc) rep=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--dt")&&i+1<argc) dt=float(atof(argv[++i]));
    else if(!strcmp(argv[i],"--integrator")&&i+1<argc){ std::string s=argv[++i]; integ=(s=="Euler"?0:1); }
    else if(!strcmp(argv[i],"--block")&&i+1<argc) bs=atoi(argv[++i]);
  }
  ExactField ef; std::string warn;
  if(!load_exact_field(dataset,ef,&warn)){ fprintf(stderr,"load %s failed: %s\n",dataset.c_str(),warn.c_str()); return 1; }
  int dims[3]={ef.dims[0],ef.dims[1],ef.dims[2]}; int ndim=3;
  int nb[3]; ef.compute_nblocks(bs,nb);
  int block_size[3]={bs,bs,bs};
  int nbt=nb[0]*nb[1]*nb[2];
  printf("dataset %s %dx%dx%d nverts %zu nBlocks %dx%dx%d=%d bs=%d steps=%d RK4 dt=%.3f warm %d rep %d\n",
    ef.name.c_str(),dims[0],dims[1],dims[2],ef.nverts,nb[0],nb[1],nb[2],nbt,bs,steps,dt,warm,rep);
  cudaDeviceProp prop{}; int dev=0; cudaGetDevice(&dev); cudaGetDeviceProperties(&prop,dev);
  printf("GPU %s CC %d.%d SM %d\n",prop.name,prop.major,prop.minor,prop.multiProcessorCount);
  std::vector<int> Ns={1000,10000,100000,500000,1000000};
  if(dataset=="plume") Ns={10000,100000,1000000};
  // also test 100 and 1000 steps cases for paper speedup 0.76@100->10.22@1M
  printf("%8s %8s %8s %12s %12s %12s %8s %8s %8s %8s\n","N","rho_B","Nocc","GM-POP ms","TM-POP ms","CoDATA ms","sp_TM","sp_Co","vsPaper","fastest");
  for(int N: Ns){
    Res r=bench3(ef.vel_uvw.data(),dims,ndim,N,dt,steps,integ,nb,block_size,warm,rep,0);
    double sp_tm = r.gm>0? r.gm/r.tm : 0;
    double sp_co = r.gm>0? r.gm/r.codata : 0;
    std::string fastest="GM-POP"; double best=r.gm;
    if(r.tm<best){ best=r.tm; fastest="TM-POP"; }
    if(r.codata<best){ best=r.codata; fastest="CoDATA"; }
    // paper speedup lookup plume RK4
    double paper_sp=-1; if(N==100) paper_sp=0.76; else if(N==1000) paper_sp=1.19; else if(N==10000) paper_sp=1.19;
    else if(N==100000) paper_sp=2.71; else if(N==1000000) paper_sp=10.22;
    printf("%8d %8.2f %8d %12.2f %12.2f %12.2f %8.2f %8.2f %8.2f %8s\n",N,r.rho,r.nocc,r.gm,r.tm,r.codata,sp_tm,sp_co,paper_sp,fastest.c_str());
    fflush(stdout);
  }
  return 0;
}
