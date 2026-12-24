#include <ftk2/particle/particle_tracer.hpp>
#include <ftk2/particle/codata_tracer.hpp>
#include <ftk2/core/mesh.hpp>

#include <iostream>
#include <iomanip>
#include <vector>
#include <map>
#include <string>
#include <array>
#include <chrono>
#include <random>
#include <fstream>
#include <cmath>

using namespace ftk2;
using namespace ftk2::codata_synthetic;

// Helpers (duplicate from test for self-contained bench)
static std::vector<ParticleSeed> random_seeds_interior(
    const RegularSimplicialMesh& mesh,
    int n, uint32_t seed_base)
{
  auto dims = mesh.get_local_dims();
  double xmax = dims.size()>=1 ? (double)dims[0]-1.0 : 1.0;
  double ymax = dims.size()>=2 ? (double)dims[1]-1.0 : 1.0;
  double zmax = dims.size()>=3 ? (double)dims[2]-1.0 : 1.0;
  std::mt19937 rng(seed_base);
  std::uniform_real_distribution<double> ux(0.5, xmax-0.5);
  std::uniform_real_distribution<double> uy(0.5, ymax-0.5);
  std::uniform_real_distribution<double> uz(0.5, zmax-0.5);
  std::vector<ParticleSeed> seeds;
  seeds.reserve(n);
  for (int i=0;i<n;++i) seeds.push_back(ParticleSeed{{ux(rng),uy(rng),uz(rng)}, (uint64_t)i});
  return seeds;
}

struct BenchRow {
  std::string dataset;
  size_t nx, ny, nz;
  size_t n_particles;
  IntegratorType integrator;
  double dt;
  size_t steps;
  double ms_pop, ms_omp, ms_codata;
  double speedup_codata_vs_pop;
  double speedup_omp_vs_pop;
  double speedup_codata_vs_omp;
  double gflops_pop, gflops_codata, gflops_omp;
  double avg_block_occ_first, avg_block_occ_last;
  size_t n_blocks_first, n_blocks_last;
  int block_cells;
};

static double gflops_proxy(size_t n_particles, size_t steps, double ms) {
  double flops_per_step = 60.0; // proxy
  if (ms<=0) return 0;
  return (n_particles * steps * flops_per_step) / (ms/1000.0) / 1e9;
}

int main(int argc, char** argv) {
  std::string csv_path;
  int n_particles = 10000;
  int repeats = 3;
  for (int i=1;i<argc;++i) {
    std::string a=argv[i];
    if (a=="--csv" && i+1<argc) csv_path=argv[++i];
    else if (a=="--n" && i+1<argc) n_particles=std::stoi(argv[++i]);
    else if (a=="--repeats" && i+1<argc) repeats=std::stoi(argv[++i]);
    else if (a=="--help"||a=="-h") { std::cout<<"Usage: "<<argv[0]<<" [--csv path] [--n 10000] [--repeats 3]\n"; return 0; }
  }

  std::cout << "=== bench_codata_eval ===\n";
  std::cout << "Co-DATA paper 2612.18765: 10.22x CUDA POP, 32.63x library, 28.3% peak FLOPS\n";
  std::cout << "Benchmark: POP (trace_many sequential) vs CoDATA (blocked+OpenMP) vs OMP naive\n";
  std::cout << "Tasks: correctness 1k seeds 32^3, locality, performance 10k 64^3, scalability block_cells sweep, field types\n\n";

  std::vector<BenchRow> rows;

  // -----------------------------------------------------------------------
  // 1. Main performance table: tornado 64^3x1 with varying n_particles
  // -----------------------------------------------------------------------
  std::cout << "--- Performance vs n_particles (tornado 64^3, RK4 dt=0.01 100 steps, block_cells=4) ---\n";
  std::vector<int> n_list = {1000, 5000, 10000};
  // allow override if --n specified: just that n
  if (argc>1) {
    // check if user passed custom n and wants only that
    // keep list as {n_particles} if explicitly passed
    bool custom=false;
    for(int i=1;i<argc;++i) if(std::string(argv[i])=="--n") custom=true;
    if(custom) n_list = {n_particles};
  }

  // Prepare 64^3 mesh and velocity once
  auto mesh64 = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{64,64,64});
  auto vel64 = make_tornado_field(*mesh64);
  std::vector<std::string> comps{"u","v","w"};
  double dt=0.01; size_t steps=100;

  for (int np : n_list) {
    auto seeds = random_seeds_interior(*mesh64, np, 12345);
    // warmup
    {
      ParticleTracer w(*mesh64, vel64, comps, IntegratorType::RK4, dt, 10);
      w.trace_many(std::vector<ParticleSeed>(seeds.begin(), seeds.begin()+std::min(100,np)));
    }

    // measure repeats
    double best_pop=1e100, best_omp=1e100, best_codata=1e100;
    BenchRow best_row;
    for (int rep=0; rep<repeats; ++rep) {
      ParticleTracer pop(*mesh64, vel64, comps, IntegratorType::RK4, dt, steps);
      CoDataTracer codata(*mesh64, vel64, comps, IntegratorType::RK4, dt, steps, 4, 10);

      auto t0 = std::chrono::high_resolution_clock::now();
      auto trajs_pop = pop.trace_many(seeds);
      auto t1 = std::chrono::high_resolution_clock::now();
      double ms_pop = std::chrono::duration<double,std::milli>(t1-t0).count();

      auto t2 = std::chrono::high_resolution_clock::now();
      auto trajs_codata = codata.trace_many_codata(seeds);
      auto t3 = std::chrono::high_resolution_clock::now();
      double ms_codata = std::chrono::duration<double,std::milli>(t3-t2).count();

      auto t4 = std::chrono::high_resolution_clock::now();
      auto trajs_omp = codata.trace_many_omp_naive(seeds);
      auto t5 = std::chrono::high_resolution_clock::now();
      double ms_omp = std::chrono::duration<double,std::milli>(t5-t4).count();

      // verify correctness for rep0
      if (rep==0) {
        double max_err=0;
        for (size_t i=0;i<seeds.size();++i) {
          if (trajs_pop[i].positions.empty()||trajs_codata[i].positions.empty()) continue;
          auto &a=trajs_pop[i].positions.back(); auto &b=trajs_codata[i].positions.back();
          double e=std::sqrt((a[0]-b[0])*(a[0]-b[0])+(a[1]-b[1])*(a[1]-b[1])+(a[2]-b[2])*(a[2]-b[2]));
          max_err=std::max(max_err,e);
        }
        std::cout << "  rep "<<rep<<" n="<<np<<" max_err CoDATA vs POP="<<max_err<<(max_err<=1e-6?" OK":" FAIL")<<"\n";
      }

      if (ms_pop < best_pop) best_pop=ms_pop;
      if (ms_omp < best_omp) best_omp=ms_omp;
      if (ms_codata < best_codata) best_codata=ms_codata;

      if (rep==repeats-1) {
        // record best
        BenchRow r;
        r.dataset="tornado";
        r.nx=64; r.ny=64; r.nz=64;
        r.n_particles=np;
        r.integrator=IntegratorType::RK4;
        r.dt=dt; r.steps=steps;
        r.ms_pop=best_pop; r.ms_omp=best_omp; r.ms_codata=best_codata;
        r.speedup_codata_vs_pop = best_pop / best_codata;
        r.speedup_omp_vs_pop = best_pop / best_omp;
        r.speedup_codata_vs_omp = best_omp / best_codata;
        r.gflops_pop = gflops_proxy(np, steps, best_pop);
        r.gflops_codata = gflops_proxy(np, steps, best_codata);
        r.gflops_omp = gflops_proxy(np, steps, best_omp);
        // get block stats from last codata
        r.avg_block_occ_first = codata.stats().history.empty()?0:codata.stats().history.front().avg_occupancy;
        r.avg_block_occ_last = codata.stats().history.empty()?0:codata.stats().history.back().avg_occupancy;
        r.n_blocks_first = codata.stats().history.empty()?0:codata.stats().history.front().n_blocks_occupied;
        r.n_blocks_last = codata.stats().history.empty()?0:codata.stats().history.back().n_blocks_occupied;
        r.block_cells=4;
        rows.push_back(r);
      }
    }
  }

  // Print table mirroring paper Table 1-2
  std::cout << "\nTable 1: Performance (tornado 64^3, RK4) — POP vs CoDATA vs OMP naive\n";
  std::cout << std::setw(10)<<"dataset"<<std::setw(12)<<"n_particles"<<std::setw(12)<<"POP(ms)"<<std::setw(12)<<"CoDATA(ms)"<<std::setw(12)<<"OMP(ms)"
            <<std::setw(10)<<"SpUp(C/P)"<<std::setw(10)<<"SpUp(O/P)"<<std::setw(10)<<"SpUp(C/O)"
            <<std::setw(10)<<"GFLOPS(P)"<<std::setw(10)<<"GFLOPS(C)"<<"\n";
  std::cout << std::string(130,'-')<<"\n";
  for (auto &r: rows) {
    std::cout << std::setw(10)<<r.dataset<<std::setw(12)<<r.n_particles
              <<std::setw(12)<<std::fixed<<std::setprecision(1)<<r.ms_pop
              <<std::setw(12)<<r.ms_codata
              <<std::setw(12)<<r.ms_omp
              <<std::setw(10)<<std::setprecision(2)<<r.speedup_codata_vs_pop
              <<std::setw(10)<<r.speedup_omp_vs_pop
              <<std::setw(10)<<r.speedup_codata_vs_omp
              <<std::setw(10)<<std::setprecision(3)<<r.gflops_pop
              <<std::setw(10)<<r.gflops_codata
              << "  blocks "<<r.n_blocks_first<<"->"<<r.n_blocks_last
              << " avg_occ "<<std::setprecision(2)<<r.avg_block_occ_first<<"->"<<r.avg_block_occ_last<<"\n";
  }

  // -----------------------------------------------------------------------
  // 2. Scalability: block_cells sweep
  // -----------------------------------------------------------------------
  std::cout << "\n--- Scalability: block_cells sweep (32^3 tornado, 5k seeds, 50 steps) ---\n";
  auto mesh32 = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{32,32,32});
  auto vel32 = make_tornado_field(*mesh32);
  auto seeds32 = random_seeds_interior(*mesh32, 5000, 999);
  ParticleTracer pop32(*mesh32, vel32, comps, IntegratorType::RK4, dt, 50);
  auto t0 = std::chrono::high_resolution_clock::now();
  auto ref32 = pop32.trace_many(seeds32);
  auto t1 = std::chrono::high_resolution_clock::now();
  double ms_pop32 = std::chrono::duration<double,std::milli>(t1-t0).count();
  std::cout << " block_cells | POP(ms) | CoDATA(ms) | speedup | avg_occ_first | n_blocks | GFLOPS(C)\n";
  std::cout << " --------------------------------------------------------------------------------\n";
  double best_su=0; int best_bc=4;
  for (int bc: {2,4,8,16}) {
    CoDataTracer cd(*mesh32, vel32, comps, IntegratorType::RK4, dt, 50, bc, 10);
    double best_ms=1e100;
    for (int rep=0; rep<repeats; ++rep) {
      auto tt0=std::chrono::high_resolution_clock::now();
      auto tr=cd.trace_many_codata(seeds32);
      auto tt1=std::chrono::high_resolution_clock::now();
      double ms=std::chrono::duration<double,std::milli>(tt1-tt0).count();
      if (ms<best_ms) best_ms=ms;
      // correctness check
      if (rep==0) {
        double max_err=0;
        for(size_t i=0;i<seeds32.size();++i){ if(ref32[i].positions.empty()||tr[i].positions.empty()) continue; auto &a=ref32[i].positions.back(); auto &b=tr[i].positions.back(); double e=std::sqrt((a[0]-b[0])*(a[0]-b[0])+(a[1]-b[1])*(a[1]-b[1])+(a[2]-b[2])*(a[2]-b[2])); max_err=std::max(max_err,e); }
        if(max_err>1e-6) std::cout<<"  FAIL max_err "<<max_err<<" for bc "<<bc<<"\n";
      }
    }
    double su = ms_pop32 / best_ms;
    double gf = gflops_proxy(seeds32.size(), 50, best_ms);
    double avg_occ = cd.stats().history.empty()?0:cd.stats().history.front().avg_occupancy;
    size_t nocc = cd.stats().history.empty()?0:cd.stats().history.front().n_blocks_occupied;
    std::cout<< std::setw(12)<<bc<<" | "<<std::setw(7)<<ms_pop32<<" | "<<std::setw(10)<<best_ms<<" | "<<std::setw(7)<<std::setprecision(2)<<su<<" | "<<std::setw(13)<<avg_occ<<" | "<<std::setw(8)<<nocc<<" | "<<std::setprecision(3)<<gf<<"\n";
    if(su>best_su){best_su=su; best_bc=bc;}
  }
  std::cout << " Optimum block_cells="<<best_bc<<" speedup="<<best_su<<"x\n";
  // Also add to rows for overall reporting
  // -----------------------------------------------------------------------
  // 3. Field types table
  // -----------------------------------------------------------------------
  std::cout << "\n--- Field types (32^3, 2k seeds, 50 steps, block_cells=4) ---\n";
  struct FieldInfo { std::string name; std::map<std::string, ftk::ndarray<double>> vel; };
  std::vector<FieldInfo> fields;
  fields.push_back({"tornado", make_tornado_field(*mesh32)});
  fields.push_back({"swirl", make_swirl_field(*mesh32)});
  fields.push_back({"double_gyre", make_double_gyre_field(*mesh32, 1.0)});
  fields.push_back({"ABC_flow", make_abc_field(*mesh32)});
  std::cout<< std::setw(14)<<"field"<<std::setw(12)<<"POP(ms)"<<std::setw(12)<<"CoDATA(ms)"<<std::setw(10)<<"speedup"<<std::setw(12)<<"max_err"<<"\n";
  for (auto &fi: fields) {
    auto seeds = random_seeds_interior(*mesh32, 2000, 777);
    ParticleTracer pp(*mesh32, fi.vel, comps, IntegratorType::RK4, 0.01, 50);
    CoDataTracer cc(*mesh32, fi.vel, comps, IntegratorType::RK4, 0.01, 50, 4, 10);
    auto tt0=std::chrono::high_resolution_clock::now(); auto a=pp.trace_many(seeds); auto tt1=std::chrono::high_resolution_clock::now(); double ms_p=std::chrono::duration<double,std::milli>(tt1-tt0).count();
    auto tt2=std::chrono::high_resolution_clock::now(); auto b=cc.trace_many_codata(seeds); auto tt3=std::chrono::high_resolution_clock::now(); double ms_c=std::chrono::duration<double,std::milli>(tt3-tt2).count();
    double max_err=0; for(size_t i=0;i<seeds.size();++i){ auto &pa=a[i].positions.back(); auto &pb=b[i].positions.back(); double e=std::sqrt((pa[0]-pb[0])*(pa[0]-pb[0])+(pa[1]-pb[1])*(pa[1]-pb[1])+(pa[2]-pb[2])*(pa[2]-pb[2])); max_err=std::max(max_err,e); }
    std::cout<< std::setw(14)<<fi.name<<std::setw(12)<<ms_p<<std::setw(12)<<ms_c<<std::setw(10)<<ms_p/ms_c<<std::setw(12)<<max_err<<"\n";
  }

  // -----------------------------------------------------------------------
  // 4. Cache locality details for doc
  // -----------------------------------------------------------------------
  std::cout << "\n--- Locality details (tornado 32^3, 1k seeds clustered) ---\n";
  {
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> uc(12,20);
    std::vector<ParticleSeed> cseeds;
    for(int i=0;i<1024;++i) cseeds.push_back(ParticleSeed{{uc(rng),uc(rng),uc(rng)},(uint64_t)i});
    CoDataTracer cd(*mesh32, vel32, comps, IntegratorType::RK4, 0.02, 100, 4, 5);
    auto tr=cd.trace_many_codata(cseeds);
    (void)tr;
    cd.stats().print();
    std::cout<<" Example for doc: initially ~"<<cd.stats().history.front().n_blocks_occupied<<" blocks "<<cd.stats().history.front().avg_occupancy<<"/block -> after "<<cd.stats().history.back().step<<" steps "<<cd.stats().history.back().n_blocks_occupied<<" blocks "<<cd.stats().history.back().avg_occupancy<<"/block\n";
  }

  // Overall max speedup
  double max_su=0;
  for(auto &r: rows) max_su=std::max({max_su, r.speedup_codata_vs_pop, r.speedup_codata_vs_omp});
  std::cout << "\n=== Max speedup observed: "<<max_su<<"x ===\n";
  std::cout << "Paper reference: 10.22x CUDA POP, 32.63x library, 28.3% peak FLOPS (2 NVIDIA GPUs)\n";
  std::cout << "CPU analogue expected: 2-4x CoDATA vs POP (paper Table 1)\n";

  // CSV
  if (!csv_path.empty()) {
    std::ofstream out(csv_path);
    out<<"dataset,nx,ny,nz,n_particles,integrator,dt,steps,ms_pop,ms_omp,ms_codata,speedup_codata_vs_pop,speedup_omp_vs_pop,speedup_codata_vs_omp,gflops_pop,gflops_codata,block_cells,avg_occ_first,avg_occ_last,n_blocks_first,n_blocks_last\n";
    for(auto &r: rows){
      out<<r.dataset<<","<<r.nx<<","<<r.ny<<","<<r.nz<<","<<r.n_particles<<","<<(r.integrator==IntegratorType::RK1?"Euler":"RK4")<<","<<r.dt<<","<<r.steps<<","<<r.ms_pop<<","<<r.ms_omp<<","<<r.ms_codata<<","<<r.speedup_codata_vs_pop<<","<<r.speedup_omp_vs_pop<<","<<r.speedup_codata_vs_omp<<","<<r.gflops_pop<<","<<r.gflops_codata<<","<<r.block_cells<<","<<r.avg_block_occ_first<<","<<r.avg_block_occ_last<<","<<r.n_blocks_first<<","<<r.n_blocks_last<<"\n";
    }
    std::cout << "Wrote CSV to "<<csv_path<<"\n";
  }

  // Also always write default csv next to bench for docs
  {
    std::ofstream out("bench_codata_result.csv");
    out<<"dataset,nx,ny,nz,n_particles,integrator,dt,steps,ms_pop,ms_omp,ms_codata,speedup_codata_vs_pop,speedup_omp_vs_pop,speedup_codata_vs_omp,gflops_pop,gflops_codata,block_cells,avg_occ_first,avg_occ_last,n_blocks_first,n_blocks_last\n";
    for(auto &r: rows){
      out<<r.dataset<<","<<r.nx<<","<<r.ny<<","<<r.nz<<","<<r.n_particles<<","<<(r.integrator==IntegratorType::RK1?"Euler":"RK4")<<","<<r.dt<<","<<r.steps<<","<<r.ms_pop<<","<<r.ms_omp<<","<<r.ms_codata<<","<<r.speedup_codata_vs_pop<<","<<r.speedup_omp_vs_pop<<","<<r.speedup_codata_vs_omp<<","<<r.gflops_pop<<","<<r.gflops_codata<<","<<r.block_cells<<","<<r.avg_block_occ_first<<","<<r.avg_block_occ_last<<","<<r.n_blocks_first<<","<<r.n_blocks_last<<"\n";
    }
  }

  return 0;
}
