#include <ftk2/core/mesh.hpp>
#include <ftk2/core/stable_fff.hpp>
#include <ftk2/core/codata_fff.hpp>
#include <ftk2/particle/particle_tracer.hpp>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <random>

using namespace ftk2;

static double l2(const std::array<double,3>& a, const std::array<double,3>& b){
  double dx=a[0]-b[0], dy=a[1]-b[1], dz=a[2]-b[2];
  return std::sqrt(dx*dx+dy*dy+dz*dz);
}

int main(){
  std::cout<<"=== codata_fff_demo: moving Gaussian 16^3x8, 100 seeds POP vs CoDATA ===\n";
  const size_t NX=16, NY=16, NZ=16, NT=8;
  const double sig=2.0;
  ftk::ndarray<double> sc(std::vector<size_t>{NX,NY,NZ,NT});
  auto peak = [&](double t)->std::array<double,3>{ return {4.0+0.5*t, 8.0, 8.0}; };
  for(size_t t=0;t<NT;++t) for(size_t z=0;z<NZ;++z) for(size_t y=0;y<NY;++y) for(size_t x=0;x<NX;++x){
    auto pk=peak((double)t); double dx=(double)x-pk[0], dy=(double)y-pk[1], dz=(double)z-pk[2];
    sc.f(x,y,z,t)=std::exp(-(dx*dx+dy*dy+dz*dz)/(sig*sig));
  }
  std::cout<<"  Scalar "<<NX<<"x"<<NY<<"x"<<NZ<<"x"<<NT<<" peak moves 4+0.5*t\n";

  StableFFFConfig cfg; cfg.a=1.0;
  CoDataBlockConfig bc; bc.bx=8; bc.by=8; bc.bz=8;

  std::cout<<"  Computing FFF POP...\n";
  auto fff_pop = compute_stable_fff_scalar<double>(sc,cfg);
  std::cout<<"  Computing FFF CoDATA...\n";
  auto fff_cod = compute_stable_fff_scalar_codata<double>(sc,cfg,1,1,1,bc);
  // quick verify
  size_t nverts=NX*NY*NZ*NT; double md=0; for(size_t i=0;i<nverts;++i) md=std::max(md,std::fabs(fff_pop["u"].f(i)-fff_cod["u"].f(i)));
  std::cout<<"  FFF maxdiff POP vs CoDATA: "<<md<<(md<1e-12?" OK":" FAIL")<<"\n";

  // Use slice t=2 FFF for tracing (peak at 5.0,8,8) — ground truth drifts
  size_t t_slice=2;
  size_t nsp=NX*NY*NZ;
  ftk::ndarray<double> fu(std::vector<size_t>{nsp}), fv(std::vector<size_t>{nsp}), fw(std::vector<size_t>{nsp});
  auto vid4=[&](size_t x,size_t y,size_t z,size_t t){ return x+NX*(y+NY*(z+NZ*t)); };
  for(size_t z=0;z<NZ;++z) for(size_t y=0;y<NY;++y) for(size_t x=0;x<NX;++x){
    size_t sid=x+NX*(y+NY*z), pid=vid4(x,y,z,t_slice);
    fu.f(sid)=fff_pop["u"].f(pid); fv.f(sid)=fff_pop["v"].f(pid); fw.f(sid)=fff_pop["w"].f(pid);
  }
  std::map<std::string, ftk::ndarray<double>> fff_spatial{{"u",fu},{"v",fv},{"w",fw}};
  auto mesh = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{NX,NY,NZ});

  CoDataConfig cc; cc.block_size_arr = {bc.bx, bc.by, bc.bz}; cc.block_size = (double)bc.bx; cc.batch_size = 100; cc.steps_per_round = 200;
  StableFFFTracer pop_tracer(*mesh, fff_spatial, {"u","v","w"}, IntegratorType::RK4, 0.05, 200);
  CoDataFFFTracer cod_tracer(*mesh, fff_spatial, {"u","v","w"}, IntegratorType::RK4, 0.05, 200, StableFFFConfig{}, cc);

  // 100 seeds random around peak slice
  std::mt19937 rng(0);
  std::uniform_real_distribution<double> dx(-3,3), dy(-3,3), dz(-3,3);
  auto pk0=peak((double)t_slice);
  std::vector<ParticleSeed> seeds;
  for(int i=0;i<100;++i){
    double x=pk0[0]+dx(rng), y=pk0[1]+dy(rng), z=pk0[2]+dz(rng);
    if(x<0) x=0; if(x>= (double)NX) x=NX-1;
    if(y<0) y=0; if(y>= (double)NY) y=NY-1;
    if(z<0) z=0; if(z>= (double)NZ) z=NZ-1;
    seeds.push_back(ParticleSeed{{x,y,z}, (uint64_t)i});
  }
  std::cout<<"  Tracing "<<seeds.size()<<" seeds via POP and CoDATA...\n";
  auto trajs_pop = pop_tracer.trace_many(seeds);
  auto trajs_cod = cod_tracer.trace_many_codata(seeds);

  // Table
  std::cout<<"\n  seed_id |  pop_endpoint (x,y,z)       | codata_endpoint          | l2 diff | steps p/c\n";
  std::cout<<"  --------------------------------------------------------------------------------------\n";
  double maxdiff=0, meandiff=0;
  for(size_t i=0;i<seeds.size();++i){
    auto &pp = trajs_pop[i].positions.back();
    auto &pc = trajs_cod[i].positions.back();
    double d = l2(pp,pc);
    maxdiff=std::max(maxdiff,d); meandiff+=d;
    if(i<10 || d>1e-9){
      std::cout<<"  "<<std::setw(7)<<i<<" | "
               <<std::fixed<<std::setprecision(3)<<std::setw(6)<<pp[0]<<","<<std::setw(6)<<pp[1]<<","<<std::setw(6)<<pp[2]<<" | "
               <<std::setw(6)<<pc[0]<<","<<std::setw(6)<<pc[1]<<","<<std::setw(6)<<pc[2]<<" | "
               <<std::scientific<<std::setprecision(2)<<d<<std::fixed<<" | "<<trajs_pop[i].steps_taken<<"/"<<trajs_cod[i].steps_taken<<"\n";
    }
  }
  meandiff/=seeds.size();
  std::cout<<"  ... ("<<seeds.size()<<" total, first 10 shown)\n";
  std::cout<<"  max endpoint diff "<<maxdiff<<" mean "<<meandiff<<(maxdiff<1e-9?" OK (identical)":" FAIL")<<"\n";

  auto bs=cod_tracer.bin_stats(seeds);
  std::cout<<"  CoDATA bins: "<<bs.nbins<<" mean "<<bs.mean_bin<<" max "<<bs.max_bin<<" min "<<bs.min_bin<<"\n";
  std::cout<<"  Note: CoDATA scheduling groups by field BlockId (paper Sec 4); speedup via OpenMP persistent blocks.\n";
  return maxdiff>1e-9?1:0;
}
