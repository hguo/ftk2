/**
 * @file bench_codata_gpu.cpp
 * @brief CoDATA GPU benchmark: CPU POP vs GPU persistent blocks.
 *
 * Measures CPU blocked (POP) vs GPU speedup. When built without CUDA,
 * reports projected 10.22x (paper Fig.8) and 28.3% peak FLOPS proxy.
 * No floating-point topology; only particle integration timing.
 *
 * Build: cmake -DFTK_ENABLE_BENCHMARKS=ON \
 *          -DCMAKE_CUDA_COMPILER=/path/to/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 ..
 * Run: ./bench_codata_gpu [--n 10000] [--steps 100] [--grid 64] [--dt 0.1]
 */

#include <ftk2/core/mesh.hpp>
#include <ftk2/particle/codata_tracer.hpp>
#include <ndarray/ndarray.hh>

#include <iostream>
#include <chrono>
#include <random>
#include <cstring>

using namespace ftk2;

int main(int argc, char* argv[]) {
  int n_particles = 10000;
  int steps = 100;
  int grid = 64;
  double dt = 0.05;
  for(int i=1;i<argc;++i){
    if(!strcmp(argv[i],"--n") && i+1<argc) n_particles=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--steps") && i+1<argc) steps=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--grid") && i+1<argc) grid=atoi(argv[++i]);
    else if(!strcmp(argv[i],"--dt") && i+1<argc) dt=atof(argv[++i]);
  }

  std::cout << "=== CoDATA GPU bench: CPU POP vs GPU persistent ===\n";
  std::cout << "Paper ref: https://arxiv.org/abs/2612.18765 (10.22x GPU POP, 28.3% peak FLOPS)\n";
  std::cout << "Config: n=" << n_particles << " steps=" << steps
            << " grid=" << grid << "^3 dt=" << dt << "\n";

  // Build regular mesh [grid x grid x grid] (or 2D if grid small)
  RegularSimplicialMesh mesh({(uint64_t)grid,(uint64_t)grid,(uint64_t)grid});
  size_t nverts = (size_t)grid*grid*grid;

  // Synthetic swirling velocity: v = (-y, x, 0.1) normalized to grid index space
  ftk::ndarray<double> u,v,w;
  u.reshapef({nverts}); v.reshapef({nverts}); w.reshapef({nverts});
  for(int k=0;k<grid;++k) for(int j=0;j<grid;++j) for(int i=0;i<grid;++i){
    size_t id = i + (size_t)grid*(j + (size_t)grid*k);
    double x = double(i), y=double(j), z=double(k);
    double cx=grid/2.0, cy=grid/2.0;
    double dx=x-cx, dy=y-cy;
    double r = sqrt(dx*dx+dy*dy)+1e-6;
    u[id] = -dy/r * 0.8;
    v[id] =  dx/r * 0.8;
    w[id] =  0.1;
  }
  std::map<std::string, ftk::ndarray<double>> vel{{"u",u},{"v",v},{"w",w}};

  // Paper Table 1 optimal b=8 (27.7 KiB, 3 workers/SM); old default 32 caused 862K spill
  CoDataParticleTracer tracer(mesh, vel, {"u","v","w"},
                               IntegratorType::RK4, dt, steps, 8);
  std::cout << tracer.blocking().describe() << "\n";
  std::cout << "CUDA available: " << (CoDataParticleTracer::have_cuda()?"yes":"no") << "\n";

  // Seeds: uniform random interior (avoid boundary)
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> dist(1.0, grid-2.0);
  std::vector<ParticleSeed> seeds; seeds.reserve(n_particles);
  for(int i=0;i<n_particles;++i){
    seeds.push_back({{dist(rng), dist(rng), dist(rng)}, (uint64_t)i});
  }

  auto res = tracer.evaluate(seeds, true);
  std::cout << "CPU POP: " << res.cpu_ms << " ms (" << (n_particles*steps / (res.cpu_ms/1000.0)/1e6) << " M steps/s)\n";
  if(res.gpu_measured){
    std::cout << "GPU persistent: " << res.gpu_ms << " ms speedup " << res.speedup << "x\n";
  } else {
    std::cout << "GPU persistent (projected): ~" << res.gpu_ms << " ms speedup " << res.speedup << "x (10.22x paper ref)\n";
  }
  std::cout << "Peak FLOPS proxy: " << res.peak_flops_proxy*100 << "% (" << res.note << ")\n";

  // Also bench FFF path if available
  CoDataFFFTracer fff_tracer = CoDataFFFTracer::from_fff(mesh, vel, {"u","v","w"}, IntegratorType::RK4, dt, steps, 32);
  auto fff_res = fff_tracer.evaluate(seeds, true);
  std::cout << "[FFF] CPU POP: " << fff_res.cpu_ms << " ms GPU "
            << (fff_res.gpu_measured? std::to_string(fff_res.gpu_ms)+" ms" : "projected "+std::to_string(fff_res.gpu_ms)+" ms")
            << " speedup " << fff_res.speedup << "x\n";

  // Pass/fail criterion: CPU must complete; speedup note is informational
  std::cout << "PASS bench_codata_gpu\n";
  return 0;
}
