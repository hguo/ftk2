#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <ftk2/core/stable_fff.hpp>

using namespace ftk2;

struct FFFResult {
  std::string label;
  size_t nx, ny, nz, nt;
  size_t nverts;
  double ms_fff;
  double mverts_per_sec;
  double ms_per_mvert;
  std::string note;
};

static std::map<std::string, ftk::ndarray<double>> make_synthetic_vector_field(
    size_t nx, size_t ny, size_t nz, size_t nt)
{
  // Analytical swirling + time variation; cheap to evaluate.
  // Layout for compute_stable_fff_vector: vector ndarrays keyed by comp name,
  // each [nx,ny,nz,nt] (3D) flattened in x+nx*(y+ny*(z+nz*t)) order via ndarray::f.
  auto idx = [&](size_t x,size_t y,size_t z,size_t t){ return x + nx*(y + ny*(z + nz*t)); };
  ftk::ndarray<double> u(std::vector<size_t>{nx*ny*nz*nt});
  ftk::ndarray<double> v(std::vector<size_t>{nx*ny*nz*nt});
  ftk::ndarray<double> w(std::vector<size_t>{nx*ny*nz*nt});
  for (size_t t=0; t<nt; ++t) for (size_t z=0; z<nz; ++z) for (size_t y=0; y<ny; ++y) for (size_t x=0; x<nx; ++x) {
    double fx = double(x)/double(nx), fy = double(y)/double(ny), fz = double(z)/double(nz), ft = double(t)/double(nt);
    double cx = fx-0.5, cy = fy-0.5, cz = fz-0.5;
    // swirl in xy, plus z drift; time adds advection
    double ux = -cy + 0.2*std::sin(6.283*fx + ft) + 0.1*cz;
    double vy =  cx + 0.2*std::cos(6.283*fy + ft) + 0.1*cz;
    double wz =  0.15*std::sin(6.283*fz + ft) + 0.05*(cx+cy);
    size_t id = idx(x,y,z,t);
    u.f(id)=ux; v.f(id)=vy; w.f(id)=wz;
  }
  return {{"u", std::move(u)}, {"v", std::move(v)}, {"w", std::move(w)}};
}

static FFFResult bench_vector(size_t nx, size_t ny, size_t nz, size_t nt, double a, int repeats) {
  auto vec = make_synthetic_vector_field(nx, ny, nz, nt);
  StableFFFConfig cfg; cfg.a = a;
  // warmup
  compute_stable_fff_vector<double>(vec, {"u","v","w"}, cfg, 1.0, 1.0, 1.0);
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int r=0; r<repeats; ++r) {
    auto out = compute_stable_fff_vector<double>(vec, {"u","v","w"}, cfg, 1.0, 1.0, 1.0);
    (void)out;
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  double ms_total = std::chrono::duration<double, std::milli>(t1-t0).count();
  double ms_avg = ms_total / repeats;
  size_t nverts = nx*ny*nz*nt;
  double mvps = (ms_avg>0) ? (nverts / (ms_avg/1000.0) / 1e6) : 0;
  double ms_per_mv = (nverts>0) ? ms_avg / (nverts/1e6) : 0;
  return FFFResult{"vector_fff_a="+std::to_string(a), nx, ny, nz, nt, nverts, ms_avg, mvps, ms_per_mv, ""};
}

static void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --csv <path>        Write CSV\n"
            << "  --repeats N         Repeats per case (default 3)\n"
            << "  --a LIST            Comma-separated a values (default 0,1)\n"
            << "  --sizes LIST        Semicolon-separated Nx,Ny,Nz,Nt tuples (default 32,32,32,8;64,64,64,8)\n"
            << "  --engine            Also benchmark Engine on same data (if available, stub otherwise)\n"
            << "Measures stable_fff compute time on synthetic swirl field; reports MVerts/s.\n"
            << "Topology/singularity: integer-free FFF velocity is float; predicate is integer/SoS separately.\n";
}

int main(int argc, char** argv) {
  std::string csv_path;
  int repeats = 3;
  std::vector<double> a_vals = {0.0, 1.0};
  struct Dims{size_t nx,ny,nz,nt;};
  std::vector<Dims> sizes = {{32,32,32,8},{64,64,64,8}};
  bool with_engine = false;

  for (int i=1;i<argc;++i){
    std::string a=argv[i];
    if (a=="--csv" && i+1<argc) csv_path=argv[++i];
    else if (a=="--repeats" && i+1<argc) repeats=std::stoi(argv[++i]);
    else if (a=="--engine") with_engine=true;
    else if (a=="--a" && i+1<argc){
      a_vals.clear();
      std::string s=argv[++i]; size_t p=0;
      while(p<s.size()){ size_t q=s.find(',',p); if(q==std::string::npos) q=s.size(); a_vals.push_back(std::stod(s.substr(p,q-p))); p=q+1; }
    } else if (a=="--sizes" && i+1<argc){
      sizes.clear();
      std::string s=argv[++i]; size_t p=0;
      while(p<s.size()){
        size_t q=s.find(';',p); if(q==std::string::npos) q=s.size();
        std::string tok=s.substr(p,q-p); // Nx,Ny,Nz,Nt
        size_t pp=0; std::vector<size_t> v;
        while(pp<tok.size()){ size_t qq=tok.find(',',pp); if(qq==std::string::npos) qq=tok.size(); v.push_back((size_t)std::stoull(tok.substr(pp,qq-pp))); pp=qq+1; }
        if(v.size()==4) sizes.push_back({v[0],v[1],v[2],v[3]});
        p=q+1;
      }
    } else if (a=="--help" || a=="-h"){ print_usage(argv[0]); return 0; }
    else { std::cerr<<"Unknown arg "<<a<<"\n"; print_usage(argv[0]); return 1; }
  }

  std::cout<<"=== bench_fff_scaling ===\n";
  std::cout<<"Synthetic swirl vector field; stable_fff a values tested: ";
  for(auto av:a_vals) std::cout<<av<<" "; std::cout<<"\n";
  std::cout<<"Repeats "<<repeats<<" per case; Engine comparison "<<(with_engine?"ON (TODO)":"OFF")<<"\n\n";

  std::vector<FFFResult> rows;
  for (auto d: sizes){
    for (double av: a_vals){
      auto r = bench_vector(d.nx,d.ny,d.nz,d.nt, av, repeats);
      rows.push_back(r);
      std::cout<<"  ["<<r.nx<<"x"<<r.ny<<"x"<<r.nz<<"x"<<r.nt<<" a="<<av<<"]"
               <<" nverts="<<r.nverts
               <<"  avg="<<r.ms_fff<<" ms"
               <<"  "<<r.mverts_per_sec<<" MV/s"
               <<"  "<<r.ms_per_mvert<<" ms/MVert"
               <<"\n";
    }
    // Optional Engine comparison stub: create a simple pipeline and time predicate pass
    if (with_engine) {
      std::cout<<"    [engine] note: Engine timing requires full mesh+predicate setup; see docs/FFF_COMPARISON.md for baseline.\n";
    }
  }

  auto write_csv=[&](std::ostream& os){
    os<<"label,nx,ny,nz,nt,nverts,ms_avg,mverts_per_sec,ms_per_mvert\n";
    for(auto &r: rows){
      os<<r.label<<","<<r.nx<<","<<r.ny<<","<<r.nz<<","<<r.nt<<","<<r.nverts<<","<<r.ms_fff<<","<<r.mverts_per_sec<<","<<r.ms_per_mvert<<"\n";
    }
  };
  std::cout<<"\n--- CSV ---\n"; write_csv(std::cout);
  if(!csv_path.empty()){
    std::ofstream out(csv_path);
    if(!out){ std::cerr<<"Failed to open "<<csv_path<<"\n"; return 1; }
    write_csv(out);
    std::cout<<"\nWrote CSV to "<<csv_path<<"\n";
  }

  std::cout<<"\nNote: FFF stability parameter a>0 adds attraction toward feature manifold; a=0 is classical FFF.\n";
  std::cout<<"For docs: publish as MVerts/s and ms/MVert; compare to Engine simplex iteration cost separately.\n";
  return 0;
}
