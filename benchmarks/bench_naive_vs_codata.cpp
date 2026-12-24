#include <ftk2/core/mesh.hpp>
#include <ftk2/particle/particle_tracer.hpp>
#include <ftk2/particle/codata_tracer.hpp>
#include <ndarray/ndarray.hh>
#include <chrono>
#include <iostream>
#include <random>
using namespace ftk2;
int main(){
  int grid=64, n=10000, steps=100;
  double dt=0.05;
  RegularSimplicialMesh mesh({(uint64_t)grid,(uint64_t)grid,(uint64_t)grid});
  size_t nverts=(size_t)grid*grid*grid;
  ftk::ndarray<double> u,v,w;
  u.reshapef({nverts}); v.reshapef({nverts}); w.reshapef({nverts});
  for(int k=0;k<grid;++k) for(int j=0;j<grid;++j) for(int i=0;i<grid;++i){
    size_t id=i+(size_t)grid*(j+(size_t)grid*k);
    double x=i, y=j; double cx=grid/2.0, cy=grid/2.0;
    double dx=x-cx, dy=y-cy; double r=sqrt(dx*dx+dy*dy)+1e-6;
    u[id]=-dy/r*0.8; v[id]=dx/r*0.8; w[id]=0.1;
  }
  std::map<std::string, ftk::ndarray<double>> vel{{"u",u},{"v",v},{"w",w}};
  std::mt19937 rng(42); std::uniform_real_distribution<double> dist(1.0, grid-2.0);
  std::vector<ParticleSeed> seeds; seeds.reserve(n);
  for(int i=0;i<n;++i) seeds.push_back({{dist(rng), dist(rng), dist(rng)}, (uint64_t)i});
  ParticleTracer naive(mesh, vel, {"u","v","w"}, IntegratorType::RK4, dt, steps);
  auto t0=std::chrono::high_resolution_clock::now();
  auto trajs0=naive.trace_many(seeds);
  auto t1=std::chrono::high_resolution_clock::now();
  double naive_ms=std::chrono::duration<double,std::milli>(t1-t0).count();
  std::cout<<"Naive ParticleTracer::trace_many: "<<naive_ms<<" ms ("<<trajs0.size()<<" trajs)\n";
  CoDataParticleTracer codata(mesh, vel, {"u","v","w"}, IntegratorType::RK4, dt, steps, 32);
  t0=std::chrono::high_resolution_clock::now();
  auto trajs1=codata.trace_many_blocked(seeds);
  t1=std::chrono::high_resolution_clock::now();
  double pop_ms=std::chrono::duration<double,std::milli>(t1-t0).count();
  std::cout<<"CoDATA CPU POP trace_many_blocked: "<<pop_ms<<" ms speedup vs naive "<<naive_ms/pop_ms<<"x\n";
  if(CoDataParticleTracer::have_cuda()){
    t0=std::chrono::high_resolution_clock::now();
    auto trajs2=codata.trace_many_gpu(seeds, true);
    t1=std::chrono::high_resolution_clock::now();
    double gpu_ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    std::cout<<"CoDATA GPU persistent: "<<gpu_ms<<" ms speedup vs naive "<<naive_ms/gpu_ms<<"x vs POP "<<pop_ms/gpu_ms<<"x\n";
    t0=std::chrono::high_resolution_clock::now();
    auto trajs3=codata.trace_many_gpu(seeds, false);
    t1=std::chrono::high_resolution_clock::now();
    double gpu_simple=std::chrono::duration<double,std::milli>(t1-t0).count();
    std::cout<<"CoDATA GPU simple: "<<gpu_simple<<" ms speedup vs POP "<<pop_ms/gpu_simple<<"x\n";
  } else std::cout<<"No CUDA\n";
  return 0;
}
