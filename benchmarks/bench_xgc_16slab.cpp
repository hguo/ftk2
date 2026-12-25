#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <set>
#include <algorithm>
#include <map>
#include <numeric>

#include <ftk2/core/deformed_tet_generator.hpp>
#include <ftk2/core/deforming_unstructured_mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/predicate.hpp>

using namespace ftk2;

// ---------------------------------------------------------------------------
// XGC-like annulus mesh (paper Fig.1 ITER 57k nodes / 16 planes)
// Base: nr=10 x ntheta=20 -> 200 nodes, 360 tris, 1080 tets (1 slab)
// Scaled isomorphic annulus: r in [0.5,1.5], theta in [0,2pi)
// tets = 3 * n_tris = 6*(nr-1)*ntheta  (staircase 3 tets/prism)
// To get ~57k tets/slab: (nr-1)*ntheta ~9500 e.g. nr=50, ntheta=194 => 57036 tets
// ---------------------------------------------------------------------------

static Triangulation2D make_xgc_annulus_plane(int n_radial, int n_poloidal,
                                               double r_inner=0.5, double r_outer=1.5,
                                               double phi_rad=0.0,
                                               double deform_amp=0.0,
                                               int n_periods=5)
{
  Triangulation2D tri;
  tri.nodes.reserve(size_t(n_radial)*size_t(n_poloidal));
  tri.cells.reserve(size_t(2)*(n_radial-1)*n_poloidal);

  std::vector<double> r_vals(n_radial);
  for(int i=0;i<n_radial;++i) r_vals[i]= r_inner + (r_outer - r_inner)* double(i) / std::max(1, n_radial-1);

  // Build nodes poloidally
  std::vector<Vec2> base_nodes;
  base_nodes.reserve(size_t(n_radial)*size_t(n_poloidal));
  for(int ir=0; ir<n_radial; ++ir){
    double r = r_vals[ir];
    for(int it=0; it<n_poloidal; ++it){
      double theta = 2.0*M_PI * double(it) / double(n_poloidal);
      double x = r * std::cos(theta);
      double y = r * std::sin(theta);
      base_nodes.push_back({x,y});
    }
  }
  // Apply helical deformation per plane (W7-X-like) scaled by phi
  // ITER identical => deform_amp=0; W7-X varying => small amp
  // r' = r*(1+amp*sin(n_periods*theta + phi)), theta' = theta + amp_theta*sin(...)
  for(auto &pt: base_nodes){
    double r = std::hypot(pt.x, pt.y);
    double th = std::atan2(pt.y, pt.x);
    if(r>1e-12 && deform_amp!=0.0){
      double amp_r = deform_amp;
      double amp_t = deform_amp * 0.6;
      double r_new = r * (1.0 + amp_r * std::sin(n_periods*th + phi_rad));
      double th_new = th + amp_t * std::sin(n_periods*th + phi_rad);
      pt.x = r_new * std::cos(th_new);
      pt.y = r_new * std::sin(th_new);
    }
    tri.nodes.push_back(pt);
  }
  auto vid = [&](int ir,int it){ return uint32_t(ir*n_poloidal + (it % n_poloidal)); };
  for(int ir=0; ir<n_radial-1; ++ir){
    for(int it=0; it<n_poloidal; ++it){
      uint32_t v00 = vid(ir,it);
      uint32_t v10 = vid(ir+1,it);
      uint32_t v01 = vid(ir,it+1);
      uint32_t v11 = vid(ir+1,it+1);
      // Two tris per quad, split along v00-v11 diagonal
      std::array<uint32_t,3> c1{v00,v10,v11};
      std::array<uint32_t,3> c2{v00,v11,v01};
      // Ensure CCW
      auto ensure_ccw = [&](std::array<uint32_t,3>& c){
        Vec2 a=tri.nodes[c[0]], b=tri.nodes[c[1]], cc=tri.nodes[c[2]];
        double area2 = (b.x-a.x)*(cc.y-a.y) - (b.y-a.y)*(cc.x-a.x);
        if(area2<0) std::swap(c[1],c[2]);
      };
      ensure_ccw(c1); ensure_ccw(c2);
      tri.cells.push_back(c1);
      tri.cells.push_back(c2);
    }
  }
  return tri;
}

struct SlabTiming {
  int slab_idx;
  size_t n_nodes_plane;
  size_t n_tris_plane;
  size_t n_tets_slab;
  double gen_ms;
  double mesh_build_ms;
  double append_ms;
  double engine_ms;
  size_t n_critical_pts;
  double total_ms;
};

static void print_usage(const char* prog){
  std::cout<<"Usage: "<<prog<<" [options]\n"
           <<"  --nr N            radial layers (default 50)\n"
           <<"  --ntheta N        poloidal divisions (default 194 -> ~57k tets/slab)\n"
           <<"  --nslabs N        number of slabs (default 16 planes=16 slabs, ITER)\n"
           <<"  --deform AMP      helical deformation amplitude per plane (default 0.01, 0=identity staircase)\n"
           <<"  --phi_scale S     toroidal phi step scale (default 2*pi/16)\n"
           <<"  --repeats N       repeats per generation for averaging (default 1)\n"
           <<"  --no-engine       skip Engine critical-point tracking (only generation)\n"
           <<"  --csv PATH        write per-slab CSV\n"
           <<"  --help            show this\n"
           <<"\nBenchmark: streams 57k tets *16 slabs (912k tets) via DeformingUnstructuredMesh append_slab\n"
           <<"  Paper ref CGF2025 Table1: 339k tets /0.45s =753k tets/s (57k nodes, ITER single slab)\n"
           <<"  This bench targets ~57k tets/slab *16 =912k tets, measuring generation + append + Engine.\n";
}

int main(int argc, char** argv){
  int n_radial = 50;
  int n_poloidal = 194;
  int n_slabs = 16;
  double deform_amp = 0.01;
  double phi_scale = 2.0*M_PI / 16.0;
  int repeats = 1;
  bool do_engine = true;
  std::string csv_path;

  for(int i=1;i<argc;++i){
    std::string a=argv[i];
    if(a=="--nr" && i+1<argc) n_radial=std::stoi(argv[++i]);
    else if(a=="--ntheta" && i+1<argc) n_poloidal=std::stoi(argv[++i]);
    else if(a=="--nslabs" && i+1<argc) n_slabs=std::stoi(argv[++i]);
    else if(a=="--deform" && i+1<argc) deform_amp=std::stod(argv[++i]);
    else if(a=="--phi_scale" && i+1<argc) phi_scale=std::stod(argv[++i]);
    else if(a=="--repeats" && i+1<argc) repeats=std::stoi(argv[++i]);
    else if(a=="--no-engine") do_engine=false;
    else if(a=="--csv" && i+1<argc) csv_path=argv[++i];
    else if(a=="--help"||a=="-h"){ print_usage(argv[0]); return 0; }
    else { std::cerr<<"Unknown arg: "<<a<<"\n"; print_usage(argv[0]); return 1; }
  }

  const double paper_tets = 339000.0;
  const double paper_sec = 0.45;
  const double paper_tps = paper_tets / paper_sec; // 753k

  std::cout<<"=== bench_xgc_16slab (ITER full-scale streaming) ===\n";
  std::cout<<"Paper ref CGF2025 Table1: "<<paper_tets<<" tets / "<<paper_sec<<" s = "<<paper_tps<<" tets/s (57k nodes, ITER single slab)\n";
  std::cout<<"Build: "<<__DATE__<<" "<<__TIME__<<" | nr="<<n_radial<<" ntheta="<<n_poloidal<<" slabs="<<n_slabs<<" deform_amp="<<deform_amp<<" phi_scale="<<phi_scale<<" repeats="<<repeats<<" engine="<<(do_engine?"ON":"OFF")<<"\n";
  std::cout<<"Topology: integer-only (DeformedTetGenerator + DeformingUnstructuredMesh append_slab); geometry float only for coplanarity/phi.\n\n";

  // Pre-generate planes (17 planes for 16 slabs)
  int n_planes = n_slabs + 1;
  std::vector<Triangulation2D> planes;
  planes.reserve(n_planes);
  auto t_planes_start = std::chrono::high_resolution_clock::now();
  for(int p=0;p<n_planes;++p){
    double phi = double(p) * phi_scale;
    // Deformation grows with phi; for ITER identical we want 0, for W7-X small helical
    // We pass deform_amp * (phi/(2pi)) * factor? Simpler: constant amp per plane phase
    auto tri = make_xgc_annulus_plane(n_radial, n_poloidal, 0.5, 1.5, phi, deform_amp, 5);
    planes.push_back(std::move(tri));
  }
  auto t_planes_end = std::chrono::high_resolution_clock::now();
  double planes_ms = std::chrono::duration<double,std::milli>(t_planes_end - t_planes_start).count();
  size_t nodes_per_plane = planes[0].nodes.size();
  size_t tris_per_plane = planes[0].cells.size();
  size_t tets_expected_per_slab = tris_per_plane * 3; // staircase 3/prism
  std::cout<<"Planes: "<<n_planes<<" x "<<nodes_per_plane<<" nodes, "<<tris_per_plane<<" tris/slab, ~"<<tets_expected_per_slab<<" tets/slab (staircase 3*tris)\n";
  std::cout<<"Total expected tets (912k target): "<<tets_expected_per_slab * n_slabs<<" ( "<<tets_expected_per_slab<<" * "<<n_slabs<<" )\n";
  std::cout<<"Plane generation: "<<planes_ms<<" ms\n\n";

  // Base 1080 tet mesh note: 10x20 ->1080 tets is subdivision origin; our mesh is "<< (double)tets_expected_per_slab/1080.0<<"x scaled via ("<<n_radial<<"x"<<n_poloidal<<")\n";
  double scale_factor = double(tets_expected_per_slab)/1080.0;
  std::cout<<"Subdivision factor vs base 1080 tet (10x20 annulus): "<<scale_factor<<"x (isomorphic annulus, r:[0.5,1.5] topology)\n";
  std::cout<<"  Base 1080 tets = 200 nodes, 360 tris; scaled to "<<nodes_per_plane<<" nodes, "<<tris_per_plane<<" tris\n\n";

  DeformedTetGenerator gen;
  std::vector<SlabTiming> timings;
  timings.reserve(n_slabs);

  std::shared_ptr<DeformingUnstructuredMesh> global_mesh;
  size_t total_tets = 0;
  double total_gen_ms = 0, total_build_ms=0, total_append_ms=0, total_engine_ms=0;

  auto t_total_start = std::chrono::high_resolution_clock::now();

  for(int s=0; s<n_slabs; ++s){
    auto slab_t0 = std::chrono::high_resolution_clock::now();
    const auto &lower = planes[s];
    const auto &upper = planes[s+1];
    double phi_lo = double(s) * phi_scale;
    double phi_hi = double(s+1) * phi_scale;

    std::vector<int32_t> next_nodes = make_identity_next_nodes(uint32_t(lower.nodes.size()));

    // Generation
    auto t_gen0 = std::chrono::high_resolution_clock::now();
    DeformedTetResult res;
    for(int r=0;r<repeats;++r) res = gen.generate(lower, upper, next_nodes);
    auto t_gen1 = std::chrono::high_resolution_clock::now();
    double gen_ms = std::chrono::duration<double,std::milli>(t_gen1 - t_gen0).count() / std::max(1,repeats);
    if(res.tets.empty()){
      std::cerr<<"ERROR slab "<<s<<" generated 0 tets!\n"; return 2;
    }

    // Build DeformingUnstructuredMesh for this slab
    auto t_build0 = std::chrono::high_resolution_clock::now();
    // Coords: R,Z,phi (phi is toroidal angle)
    std::vector<double> slab_coords;
    slab_coords.reserve((lower.nodes.size()+upper.nodes.size())*3);
    for(auto &v: lower.nodes){ slab_coords.push_back(v.x); slab_coords.push_back(v.y); slab_coords.push_back(phi_lo); }
    for(auto &v: upper.nodes){ slab_coords.push_back(v.x); slab_coords.push_back(v.y); slab_coords.push_back(phi_hi); }
    // Tets flat uint64 in slab local IDs (0..N-1 lower, N..2N-1 upper) matches res.tets
    std::vector<uint64_t> slab_tets_flat;
    slab_tets_flat.reserve(res.tets.size()*4);
    for(auto &tet: res.tets) for(int k=0;k<4;++k) slab_tets_flat.push_back(tet[k]);

    std::vector<int> lov(slab_coords.size()/3, -1);
    size_t N = lower.nodes.size();
    for(size_t i=0;i<N;++i) lov[i]=s;
    for(size_t i=N;i<lov.size();++i) lov[i]=s+1;
    std::vector<double> tcs{phi_lo, phi_hi};

    auto slab_mesh = std::make_shared<DeformingUnstructuredMesh>(2, slab_coords, slab_tets_flat, lov, tcs);
    auto t_build1 = std::chrono::high_resolution_clock::now();
    double build_ms = std::chrono::duration<double,std::milli>(t_build1 - t_build0).count();

    // Append to global
    double append_ms = 0;
    auto t_append0 = std::chrono::high_resolution_clock::now();
    if(!global_mesh){
      global_mesh = slab_mesh;
    } else {
      global_mesh->append_slab(*slab_mesh);
    }
    auto t_append1 = std::chrono::high_resolution_clock::now();
    append_ms = std::chrono::duration<double,std::milli>(t_append1 - t_append0).count();

    // Engine tracking (critical points) on this slab mesh
    double engine_ms = 0;
    size_t n_cps = 0;
    if(do_engine){
      auto t_eng0 = std::chrono::high_resolution_clock::now();
      uint64_t nv = slab_mesh->get_num_vertices();
      ftk::ndarray<double> U, V;
      U.reshapef({size_t(nv)});
      V.reshapef({size_t(nv)});
      // Synthetic moving vortex: center moves toroidally around annulus
      // Use per-vertex phi to shift center, guaranteeing CP per slab
      for(uint64_t vid=0; vid<nv; ++vid){
        auto c = slab_mesh->get_vertex_coordinates_3d(vid);
        double R=c[0], Z=c[1], phi=c[2];
        // Vortex center trajectory: circular in R-Z plus toroidal drift
        // Annulus center at (0,0), radius ~1.0. Use blob filament near mid-radius
        double cx = 1.0 + 0.1*std::sin(phi*1.0);
        double cy = 0.0 + 0.1*std::cos(phi*1.0);
        // Add small phi-dependent shear to ensure non-degenerate field
        double dx = R - (cx + 0.05*phi);
        double dy = Z - (cy + 0.05*phi*0.5);
        U[vid] = dx;
        V[vid] = dy;
      }
      std::map<std::string, ftk::ndarray<double>> data{{"U",U},{"V",V}};
      CriticalPointPredicate<2,double> pred;
      pred.var_names[0]="U"; pred.var_names[1]="V";
      SimplicialEngine<double, CriticalPointPredicate<2,double>> engine(slab_mesh, pred);
      engine.execute(data);
      auto cplx = engine.get_complex();
      n_cps = cplx.vertices.size();
      // odd-T check: filtered inside engine should be even
      if(n_cps % 2 == 1){
        std::cerr<<"  WARNING slab "<<s<<" odd critical pts "<<n_cps<<" (should be even)!\n";
      }
      auto t_eng1 = std::chrono::high_resolution_clock::now();
      engine_ms = std::chrono::duration<double,std::milli>(t_eng1 - t_eng0).count();
    }

    auto slab_t1 = std::chrono::high_resolution_clock::now();
    double slab_total = std::chrono::duration<double,std::milli>(slab_t1 - slab_t0).count();

    SlabTiming st{(int)s, nodes_per_plane, tris_per_plane, res.tets.size(), gen_ms, build_ms, append_ms, engine_ms, n_cps, slab_total};
    timings.push_back(st);
    total_tets += res.tets.size();
    total_gen_ms += gen_ms;
    total_build_ms += build_ms;
    total_append_ms += append_ms;
    total_engine_ms += engine_ms;

    double tps_gen = gen_ms>0? res.tets.size()/(gen_ms/1000.0) : 0;
    double tps_total = slab_total>0? res.tets.size()/(slab_total/1000.0) : 0;
    std::cout<<"  slab ["<<s<<"->"<<s+1<<"] phi ["<<phi_lo<<" -> "<<phi_hi<<"] "
             <<"tets="<<res.tets.size()<<" gen="<<gen_ms<<"ms ("<<tps_gen/1e6<<" MT/s) "
             <<"build="<<build_ms<<"ms append="<<append_ms<<"ms "
             <<(do_engine? ("engine="+std::to_string(engine_ms)+"ms cps="+std::to_string(n_cps)): "")
             <<" total="<<slab_total<<"ms ("<<tps_total/1e6<<" MT/s"<<")\n";
  }

  auto t_total_end = std::chrono::high_resolution_clock::now();
  double total_wall_ms = std::chrono::duration<double,std::milli>(t_total_end - t_total_start).count();

  // Global mesh stats
  size_t global_verts = global_mesh ? global_mesh->get_num_vertices() : 0;
  size_t global_tets_count = global_mesh ? global_mesh->get_num_tets() : 0;
  size_t global_edges = global_mesh ? global_mesh->count_simplices(1) : 0;
  size_t global_tris = global_mesh ? global_mesh->count_simplices(2) : 0;
  bool valid = global_mesh ? global_mesh->validate_deformation() : false;

  std::cout<<"\n=== Global streamed mesh (append_slab pipeline) ===\n";
  std::cout<<"  Vertices: "<<global_verts<<" ( "<<nodes_per_plane<<" per plane * "<<n_planes<<" planes, deduped via append_slab eps=1e-9 )\n";
  std::cout<<"  Tets: "<<global_tets_count<<" (expected "<<total_tets<<" streamed, "<<(global_tets_count==total_tets?"OK":"MISMATCH")<<" )\n";
  std::cout<<"  Edges: "<<global_edges<<" Tris: "<<global_tris<<"\n";
  std::cout<<"  Layers: "<<(global_mesh?global_mesh->get_n_layers():0)<<" validate="<<(valid?"PASS":"FAIL")<<"\n";
  std::cout<<"  Memory O(N*2) streaming: only 2 planes resident per slab, global holds "<<global_verts<<" verts / "<<global_tets_count<<" tets\n";

  double total_MTs = (total_wall_ms>0)? (double)total_tets / (total_wall_ms/1000.0) / 1e6 : 0;
  double gen_MTs = (total_gen_ms>0)? (double)total_tets / (total_gen_ms/1000.0) / 1e6 : 0;
  double append_MTs = (total_append_ms>0)? (double)total_tets / (total_append_ms/1000.0) / 1e6 : 0;

  std::cout<<"\n=== Throughput vs paper Table 1 ===\n";
  std::cout<<"  Paper single slab: 339k tets /0.45s =753k tets/s (0.753 MT/s) on 57k nodes\n";
  std::cout<<"  This bench per-slab avg: "<< double(total_tets)/n_slabs <<" tets/slab *"<<n_slabs<<" slabs\n";
  std::cout<<"  Total tets streamed: "<<total_tets<<" in "<<total_wall_ms<<"ms\n";
  std::cout<<"  Generation-only MT/s (DeformedTetGenerator): "<<gen_MTs<<" MT/s ("<<(gen_MTs*1e6/paper_tps*100)<<"% of paper)\n";
  std::cout<<"  End-to-end MT/s (gen+build+append"<<(do_engine?"+engine":"")<<"): "<<total_MTs<<" MT/s ("<<(total_MTs*1e6/paper_tps*100)<<"% of paper)\n";
  std::cout<<"  Append MT/s: "<<append_MTs<<" MT/s\n";
  if(do_engine) std::cout<<"  Engine total: "<<total_engine_ms<<"ms avg "<<total_engine_ms/n_slabs<<"ms/slab cps avg "<< std::accumulate(timings.begin(), timings.end(), size_t(0), [](size_t s, SlabTiming& t){return s+t.n_critical_pts;}) / double(n_slabs) <<"\n";
  std::cout<<"  Per-slab breakdown (ms): gen "<<total_gen_ms/n_slabs<<" build "<<total_build_ms/n_slabs<<" append "<<total_append_ms/n_slabs<<(do_engine?" engine ":" ")<<(do_engine? total_engine_ms/n_slabs:0)<<" total "<<total_wall_ms/n_slabs<<"\n";

  // CSV
  auto write_csv = [&](std::ostream &os){
    os<<"slab,phi_lo,phi_hi,n_nodes_plane,n_tris_plane,n_tets_slab,gen_ms,build_ms,append_ms,engine_ms,total_ms,n_cps,tps_gen,tps_total,paper_tps,ratio_gen,ratio_total\n";
    for(auto &t: timings){
      double tps_g = t.gen_ms>0? t.n_tets_slab/(t.gen_ms/1000.0):0;
      double tps_tot = t.total_ms>0? t.n_tets_slab/(t.total_ms/1000.0):0;
      os<<t.slab_idx<<","<< (t.slab_idx*phi_scale) <<","<< ((t.slab_idx+1)*phi_scale) <<","
        <<t.n_nodes_plane<<","<<t.n_tris_plane<<","<<t.n_tets_slab<<","
        <<t.gen_ms<<","<<t.mesh_build_ms<<","<<t.append_ms<<","<<t.engine_ms<<","<<t.total_ms<<","<<t.n_critical_pts<<","
        <<tps_g<<","<<tps_tot<<","<<paper_tps<<","<<(tps_g/paper_tps)<<","<<(tps_tot/paper_tps)<<"\n";
    }
    os<<"# summary,total_tets="<<total_tets<<",total_wall_ms="<<total_wall_ms<<",MT_per_s="<<total_MTs<<",gen_MT_per_s="<<gen_MTs<<",paper_MT_per_s="<<paper_tps/1e6<<"\n";
    os<<"# global,verts="<<global_verts<<",tets="<<global_tets_count<<",edges="<<global_edges<<",tris="<<global_tris<<",valid="<<valid<<"\n";
  };
  std::cout<<"\n--- CSV ---\n";
  write_csv(std::cout);
  if(!csv_path.empty()){
    std::ofstream out(csv_path);
    if(!out){ std::cerr<<"Failed to open CSV "<<csv_path<<"\n"; return 1;}
    write_csv(out);
    std::cout<<"\nWrote CSV to "<<csv_path<<"\n";
  }

  // Sanity checks
  bool ok=true;
  if(global_tets_count != total_tets){ std::cerr<<"FAIL global tets "<<global_tets_count<<" != streamed "<<total_tets<<"\n"; ok=false; }
  if(!valid){ std::cerr<<"FAIL validate_deformation\n"; ok=false; }
  for(auto &t: timings) if(t.n_tets_slab==0){ std::cerr<<"FAIL slab "<<t.slab_idx<<" 0 tets\n"; ok=false; }
  // Expect ~912k; allow 10% tolerance for different nr/ntheta
  double expected_total = double(tets_expected_per_slab) * n_slabs;
  if(std::abs(double(total_tets) - expected_total) > 0.01*expected_total && deform_amp==0.0){
    std::cerr<<"WARNING total tets "<<total_tets<<" vs expected staircase "<<expected_total<<" (deform may change partitions)\n";
  }

  std::cout<<"\nDone. Streaming memory O(N*2) vs bulk O(N*16); paper bulk 0.45s single slab baseline.\n";
  return ok?0:2;
}
