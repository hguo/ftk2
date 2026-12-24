#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <random>

#include <ftk2/core/stable_fff.hpp>
#include <ftk2/core/codata_fff.hpp>

using namespace ftk2;

static std::map<std::string, ftk::ndarray<double>> make_synthetic_vector_field(
    size_t nx, size_t ny, size_t nz, size_t nt)
{
  auto idx = [&](size_t x,size_t y,size_t z,size_t t){ return x + nx*(y + ny*(z + nz*t)); };
  ftk::ndarray<double> u(std::vector<size_t>{nx*ny*nz*nt});
  ftk::ndarray<double> v(std::vector<size_t>{nx*ny*nz*nt});
  ftk::ndarray<double> w(std::vector<size_t>{nx*ny*nz*nt});
  for (size_t t=0; t<nt; ++t) for (size_t z=0; z<nz; ++z) for (size_t y=0; y<ny; ++y) for (size_t x=0; x<nx; ++x) {
    double fx = double(x)/double(nx), fy = double(y)/double(ny), fz = double(z)/double(nz), ft = double(t)/double(nt);
    double cx = fx-0.5, cy = fy-0.5, cz = fz-0.5;
    double ux = -cy + 0.2*std::sin(6.283*fx + ft) + 0.1*cz;
    double vy =  cx + 0.2*std::cos(6.283*fy + ft) + 0.1*cz;
    double wz =  0.15*std::sin(6.283*fz + ft) + 0.05*(cx+cy);
    size_t id = idx(x,y,z,t);
    u.f(id)=ux; v.f(id)=vy; w.f(id)=wz;
  }
  return {{"u", std::move(u)}, {"v", std::move(v)}, {"w", std::move(w)}};
}

static double l2_endpoint(const ParticleTrajectory& tr, const std::array<double,3>& gt) {
  if (tr.positions.empty()) return 1e9;
  auto &p = tr.positions.back();
  double dx=p[0]-gt[0], dy=p[1]-gt[1], dz=p[2]-gt[2];
  return std::sqrt(dx*dx+dy*dy+dz*dz);
}
static double l2_between(const ParticleTrajectory& a, const ParticleTrajectory& b) {
  if (a.positions.empty() || b.positions.empty()) return 1e9;
  auto &pa=a.positions.back(), &pb=b.positions.back();
  double dx=pa[0]-pb[0], dy=pa[1]-pb[1], dz=pa[2]-pb[2];
  return std::sqrt(dx*dx+dy*dy+dz*dz);
}

int main(int argc, char** argv) {
  size_t nx=32, ny=32, nz=32, nt=8;
  int repeats = 5;
  int nseeds = 500;
  double a = 1.0;
  double dt = 0.02;
  size_t max_steps = 200;
  std::string csv_path;
  int block = 8;
  bool verify = true;

  for (int i=1;i<argc;++i){
    std::string arg=argv[i];
    if (arg=="--csv" && i+1<argc) csv_path=argv[++i];
    else if (arg=="--repeats" && i+1<argc) repeats=std::stoi(argv[++i]);
    else if (arg=="--seeds" && i+1<argc) nseeds=std::stoi(argv[++i]);
    else if (arg=="--a" && i+1<argc) a=std::stod(argv[++i]);
    else if (arg=="--block" && i+1<argc) block=std::stoi(argv[++i]);
    else if (arg=="--nx" && i+1<argc) nx=std::stoull(argv[++i]);
    else if (arg=="--help" || arg=="-h") {
      std::cout<<"Usage: "<<argv[0]<<" [--csv path] [--repeats N] [--seeds N] [--a val] [--block B] [--nx N]\n";
      return 0;
    }
  }

  std::cout<<"=== bench_codata_fff ===\n";
  std::cout<<"Field "<<nx<<"x"<<ny<<"x"<<nz<<"x"<<nt<<" a="<<a<<" seeds="<<nseeds<<" dt="<<dt<<" steps="<<max_steps<<" block="<<block<<"\n";

  // 1) Build synthetic vector field and FFF via both paths
  auto vec = make_synthetic_vector_field(nx,ny,nz,nt);
  StableFFFConfig cfg; cfg.a=a;
  CoDataBlockConfig bc; bc.bx=block; bc.by=block; bc.bz=block; bc.bt=1;

  std::cout<<"  Computing FFF POP...\n";
  auto t0 = std::chrono::high_resolution_clock::now();
  auto fff_pop = compute_stable_fff_vector<double>(vec, {"u","v","w"}, cfg);
  auto t1 = std::chrono::high_resolution_clock::now();
  double ms_pop_fff = std::chrono::duration<double,std::milli>(t1-t0).count();
  size_t nverts = nx*ny*nz*nt;
  double mvps_pop = (nverts / (ms_pop_fff/1000.0) / 1e6);

  std::cout<<"  Computing FFF CoDATA (Morton-tiled)...\n";
  // warmup
  compute_stable_fff_vector_codata<double>(vec, {"u","v","w"}, cfg, 1.0,1.0,1.0, bc);
  t0 = std::chrono::high_resolution_clock::now();
  for (int r=0;r<repeats;++r) {
    auto out = compute_stable_fff_vector_codata<double>(vec, {"u","v","w"}, cfg, 1.0,1.0,1.0, bc);
    (void)out;
  }
  t1 = std::chrono::high_resolution_clock::now();
  double ms_codata_fff = std::chrono::duration<double,std::milli>(t1-t0).count() / repeats;
  double mvps_codata = (ms_codata_fff>0? nverts/(ms_codata_fff/1000.0)/1e6 : 0);
  double fff_speedup = ms_pop_fff / std::max(1e-9, ms_codata_fff);

  // Verify FFF fields bitwise identical within tolerance
  auto fff_codata = compute_stable_fff_vector_codata<double>(vec, {"u","v","w"}, cfg, 1.0,1.0,1.0, bc);
  double maxdiff = 0;
  for (size_t i=0;i<nverts;++i){
    double d0 = std::fabs(fff_pop["u"].f(i)-fff_codata["u"].f(i));
    double d1 = std::fabs(fff_pop["v"].f(i)-fff_codata["v"].f(i));
    double d2 = std::fabs(fff_pop["w"].f(i)-fff_codata["w"].f(i));
    maxdiff = std::max({maxdiff,d0,d1,d2});
  }
  std::cout<<"  FFF POP "<<ms_pop_fff<<" ms "<<mvps_pop<<" MV/s\n";
  std::cout<<"  FFF CoDATA "<<ms_codata_fff<<" ms "<<mvps_codata<<" MV/s speedup "<<fff_speedup<<"x maxdiff "<<maxdiff<<"\n";

  // Also test scalar path briefly
  std::cout<<"\n  [Scalar] Morton sanity: FFF scalar tile == naive\n";
  {
    ftk::ndarray<double> sc(std::vector<size_t>{nx,ny,nz,nt});
    for (size_t t=0;t<nt;++t) for(size_t z=0;z<nz;++z) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
      double f= std::sin(0.2*x+0.1*t)*std::cos(0.2*y)+0.05*z;
      sc.f(x,y,z,t)=f;
    }
    auto s_pop = compute_stable_fff_scalar<double>(sc,cfg);
    auto s_cod = compute_stable_fff_scalar_codata<double>(sc,cfg,1,1,1,bc);
    double md=0; for(size_t i=0;i<nverts;++i) md=std::max(md,std::fabs(s_pop["u"].f(i)-s_cod["u"].f(i)));
    std::cout<<"    scalar maxdiff "<<md<<" "<<(md<1e-12?"OK":"FAIL")<<"\n";
  }

  // 2) Tracing benchmark: use spatial slice t=0 FFF field
  std::cout<<"\n  Preparing tracer mesh "<<nx<<"x"<<ny<<"x"<<nz<<"\n";
  auto mesh = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{nx,ny,nz});
  // extract slice t=0 into 1D vertex field
  auto slice = [&](const ftk::ndarray<double>& src)->ftk::ndarray<double>{
    size_t n = nx*ny*nz;
    ftk::ndarray<double> dst(std::vector<size_t>{n});
    auto vid4=[&](size_t x,size_t y,size_t z,size_t t){ return x+nx*(y+ny*(z+nz*t)); };
    for (size_t z=0;z<nz;++z) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
      size_t sid=x+nx*(y+ny*z), did=vid4(x,y,z,0);
      dst.f(sid)=src.f(did);
    }
    return dst;
  };
  ftk::ndarray<double> fu=slice(fff_pop["u"]), fv=slice(fff_pop["v"]), fw=slice(fff_pop["w"]);
  std::map<std::string, ftk::ndarray<double>> fff_spatial{{"u",fu},{"v",fv},{"w",fw}};

  // seeds uniform random but deterministic
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> ux(1, nx-1), uy(1, ny-1), uz(1, nz-1);
  std::vector<ParticleSeed> seeds;
  seeds.reserve(nseeds);
  for (int i=0;i<nseeds;++i) seeds.push_back(ParticleSeed{{ux(rng), uy(rng), uz(rng)}, (uint64_t)i});

  // Use same field for both tracers to isolate scheduling gain
  CoDataConfig cc; cc.block_size_arr = {block,block,block}; cc.block_size = (double)block; cc.batch_size = (int)nseeds; cc.steps_per_round = (int)max_steps;
  StableFFFTracer pop_tracer(*mesh, fff_spatial, {"u","v","w"}, IntegratorType::RK4, dt, max_steps);
  CoDataFFFTracer cod_tracer(*mesh, fff_spatial, {"u","v","w"}, IntegratorType::RK4, dt, max_steps, StableFFFConfig{}, cc);

  std::cout<<"  Tracing POP (trace_many) seeds="<<nseeds<<" ...\n";
  auto tr_pop = pop_tracer.trace_many(seeds); // warmup
  t0 = std::chrono::high_resolution_clock::now();
  for (int r=0;r<repeats;++r) tr_pop = pop_tracer.trace_many(seeds);
  t1 = std::chrono::high_resolution_clock::now();
  double ms_pop_trace = std::chrono::duration<double,std::milli>(t1-t0).count()/repeats;

  std::cout<<"  Tracing CoDATA (trace_many_codata) ...\n";
  auto tr_cod = cod_tracer.trace_many_codata(seeds);
  t0 = std::chrono::high_resolution_clock::now();
  for (int r=0;r<repeats;++r) tr_cod = cod_tracer.trace_many_codata(seeds);
  t1 = std::chrono::high_resolution_clock::now();
  double ms_cod_trace = std::chrono::duration<double,std::milli>(t1-t0).count()/repeats;

  double trace_speedup = ms_pop_trace / std::max(1e-9, ms_cod_trace);

  // Correctness: endpoint distance identical within tolerance
  double max_ep_diff = 0, mean_ep_diff=0;
  size_t bad=0;
  for (size_t i=0;i<seeds.size();++i){
    double d = l2_between(tr_pop[i], tr_cod[i]);
    max_ep_diff = std::max(max_ep_diff, d);
    mean_ep_diff += d;
    if (d > 1e-9) bad++;
  }
  mean_ep_diff /= seeds.size();
  auto bs = cod_tracer.bin_stats(seeds);

  std::cout<<"\n--- Results ---\n";
  std::cout<<"  FFF compute: POP "<<ms_pop_fff<<" ms ("<<mvps_pop<<" MV/s)"
            <<" CoDATA "<<ms_codata_fff<<" ms ("<<mvps_codata<<" MV/s)"
            <<" speedup "<<fff_speedup<<"x maxdiff "<<maxdiff<<"\n";
  std::cout<<"  Trace: POP "<<ms_pop_trace<<" ms CoDATA "<<ms_cod_trace<<" ms speedup "<<trace_speedup<<"x\n";
  std::cout<<"  Trace correctness: max endpoint diff "<<max_ep_diff<<" mean "<<mean_ep_diff<<" bad(>1e-9) "<<bad<<"/"<<seeds.size()<<"\n";
  std::cout<<"  Bins: "<<bs.nbins<<"  max_bin "<<bs.max_bin<<" min "<<bs.min_bin<<" mean "<<bs.mean_bin<<"\n";

  if (maxdiff > 1e-12) std::cout<<"  [WARN] FFF fields diverge (expected 0)\n";
  if (max_ep_diff > 1e-9) std::cout<<"  [WARN] Trace endpoints diverge (expected ~0)\n";
  else std::cout<<"  [OK] Endpoints identical within tolerance\n";

  std::cout<<"\n--- Speedup Table (for docs) ---\n";
  std::cout<<"Operation, POP ms, CoDATA ms, Speedup, MV/s POP, MV/s CoDATA\n";
  std::cout<<"FFF compute,"<<ms_pop_fff<<","<<ms_codata_fff<<","<<fff_speedup<<","<<mvps_pop<<","<<mvps_codata<<"\n";
  std::cout<<"Trace "<<nseeds<<" seeds,"<<ms_pop_trace<<","<<ms_cod_trace<<","<<trace_speedup<<",, \n";
  std::cout<<"Note: CPU speedup expect 1.5-3x; GPU texture analogue paper 10.22x.\n";

  if (!csv_path.empty()){
    std::ofstream out(csv_path);
    out<<"op,pop_ms,codata_ms,speedup,mvps_pop,mvps_codata,note\n";
    out<<"fff_compute,"<<ms_pop_fff<<","<<ms_codata_fff<<","<<fff_speedup<<","<<mvps_pop<<","<<mvps_codata<<",maxdiff="<<maxdiff<<"\n";
    out<<"trace,"<<ms_pop_trace<<","<<ms_cod_trace<<","<<trace_speedup<<",,,nseeds="<<nseeds<<" maxdiff="<<max_ep_diff<<"\n";
    std::cout<<"Wrote CSV to "<<csv_path<<"\n";
  }

  // Exit code 0 if correctness passes
  return (maxdiff>1e-9 || max_ep_diff>1e-9) ? 2 : 0;
}
