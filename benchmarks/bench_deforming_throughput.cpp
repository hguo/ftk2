#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <ftk2/core/deformed_tet_generator.hpp>

using namespace ftk2;

// Shear the upper plane by shear*x? task says sheared 0.1*y in x (XGC-like)
static Triangulation2D make_sheared_upper(const Triangulation2D& lower, double shear) {
  Triangulation2D upper = lower;
  for (size_t i = 0; i < upper.nodes.size(); ++i) {
    upper.nodes[i].x += shear * lower.nodes[i].y;
  }
  return upper;
}

struct CaseResult {
  int nx, ny;
  std::string mode; // identity / sheared
  size_t n_nodes, n_tris, n_tets;
  double ms_wall;
  double tets_per_sec;
  double us_per_tet;
};

static CaseResult run_case(int nx, int ny, const std::string& mode, double shear, int repeats) {
  auto lower = make_regular_triangulation_2d(nx, ny, 1.0, 1.0, 0.0, 0.0);
  Triangulation2D upper;
  std::vector<int32_t> next_nodes;
  if (mode == "identity") {
    upper = lower;
    next_nodes = make_identity_next_nodes((uint32_t)lower.nodes.size());
  } else {
    upper = make_sheared_upper(lower, shear);
    next_nodes = make_identity_next_nodes((uint32_t)lower.nodes.size());
  }

  DeformedTetGenerator gen;
  // Warmup
  gen.generate(lower, upper, next_nodes);

  auto t0 = std::chrono::high_resolution_clock::now();
  DeformedTetResult res;
  for (int r = 0; r < repeats; ++r) {
    res = gen.generate(lower, upper, next_nodes);
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  double ms_total = std::chrono::duration<double, std::milli>(t1 - t0).count();
  double ms_avg = ms_total / repeats;

  size_t n_nodes = lower.nodes.size();
  size_t n_tris = lower.cells.size();
  size_t n_tets = res.tets.size();
  double tps = (ms_avg > 0) ? n_tets / (ms_avg / 1000.0) : 0.0;
  double us_per = (n_tets > 0) ? ms_avg * 1000.0 / n_tets : 0.0;

  return CaseResult{nx, ny, mode, n_nodes, n_tris, n_tets, ms_avg, tps, us_per};
}

static void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --csv <path>      Write CSV to file (default: stdout CSV + table)\n"
            << "  --repeats N       Repeats per case for averaging (default 5)\n"
            << "  --shear S         Shear factor for sheared mode (default 0.1)\n"
            << "  --only MODE       identity|sheared|both (default both)\n"
            << "  --sizes LIST      Comma-separated Nx list, Ny=Nx (default 20,40,80)\n"
            << "Benchmarks DeformedTetGenerator on regular grids vs CGF 2025 Table 1\n"
            << "  Paper ref: 339k tets / 0.45 s ~ 753k tets/s on 57k nodes (ITER tokamak).\n"
            << "  Identity case uses staircase (3 tets per prism); sheared is XGC-like.\n";
}

int main(int argc, char** argv) {
  std::string csv_path;
  int repeats = 5;
  double shear = 0.1;
  std::string only = "both";
  std::vector<int> sizes = {20, 40, 80};

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--csv" && i+1 < argc) csv_path = argv[++i];
    else if (a == "--repeats" && i+1 < argc) repeats = std::stoi(argv[++i]);
    else if (a == "--shear" && i+1 < argc) shear = std::stod(argv[++i]);
    else if (a == "--only" && i+1 < argc) only = argv[++i];
    else if (a == "--sizes" && i+1 < argc) {
      sizes.clear();
      std::string s = argv[++i];
      size_t p = 0;
      while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        sizes.push_back(std::stoi(s.substr(p, q-p)));
        p = q+1;
      }
    } else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
    else { std::cerr << "Unknown arg: " << a << "\n"; print_usage(argv[0]); return 1; }
  }

  // Reference from CGF 2025 Table 1 (ITER 57k nodes, one slab)
  const double paper_tets = 339000.0;
  const double paper_sec = 0.45;
  const double paper_tps = paper_tets / paper_sec; // ~753k tets/s

  std::vector<CaseResult> results;
  std::vector<std::string> modes;
  if (only == "identity") modes = {"identity"};
  else if (only == "sheared") modes = {"sheared"};
  else modes = {"identity", "sheared"};

  std::cout << "=== bench_deforming_throughput ===\n";
  std::cout << "Paper ref CGF 2025 Table 1: " << paper_tets << " tets / " << paper_sec
            << " s = " << paper_tps << " tets/s (57k nodes, ITER single slab)\n";
  std::cout << "Build: " << __DATE__ << " " << __TIME__
            << " | repeats=" << repeats << " shear=" << shear << "\n";
  std::cout << "Topology: integer-only (cutting edges, BFS partitions); geometry float only for coplanarity epsilon.\n\n";

  for (int nx : sizes) {
    int ny = nx;
    for (auto &mode : modes) {
      auto r = run_case(nx, ny, mode, shear, repeats);
      results.push_back(r);
      double ratio_to_paper = (paper_tps > 0) ? r.tets_per_sec / paper_tps : 0.0;
      std::cout << "  [" << r.mode << " " << r.nx << "x" << r.ny << "]"
                << " nodes=" << r.n_nodes
                << " tris=" << r.n_tris
                << " tets=" << r.n_tets
                << "  avg=" << r.ms_wall << " ms"
                << "  " << r.tets_per_sec << " tets/s"
                << "  " << r.us_per_tet << " us/tet"
                << "  (" << ratio_to_paper*100 << "% of paper)\n";
      if (r.n_tets == 0) std::cerr << "    WARNING: empty tets!\n";
    }
  }

  // CSV
  auto write_csv = [&](std::ostream& os){
    os << "nx,ny,mode,n_nodes,n_tris,n_tets,ms_avg,tets_per_sec,us_per_tet,paper_tps,ratio_to_paper\n";
    for (auto &r : results) {
      double ratio = (paper_tps>0)? r.tets_per_sec/paper_tps : 0;
      os << r.nx << "," << r.ny << "," << r.mode << ","
         << r.n_nodes << "," << r.n_tris << "," << r.n_tets << ","
         << r.ms_wall << "," << r.tets_per_sec << "," << r.us_per_tet << ","
         << paper_tps << "," << ratio << "\n";
    }
  };

  std::cout << "\n--- CSV ---\n";
  write_csv(std::cout);

  if (!csv_path.empty()) {
    std::ofstream out(csv_path);
    if (!out) { std::cerr << "Failed to open CSV: " << csv_path << "\n"; return 1; }
    write_csv(out);
    std::cout << "\nWrote CSV to " << csv_path << "\n";
  }

  // Quick sanity: staircase identity should have 6*(nx-1)*(ny-1) tets
  bool ok = true;
  for (auto &r : results) if (r.mode == "identity") {
    size_t expect = size_t(6)*(size_t(r.nx)-1)*(size_t(r.ny)-1);
    if (r.n_tets != expect) {
      std::cerr << "FAIL identity " << r.nx << "x" << r.ny << " expected " << expect << " got " << r.n_tets << "\n";
      ok = false;
    }
  }
  if (!ok) return 2;

  std::cout << "\nDone. For docs: extrapolate 57k-node slab ~ " << (paper_tets) << " tets bulk-measured as above; streaming memory O(Nx2) vs bulk.\n";
  return 0;
}
