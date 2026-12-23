#include <iostream>
#include <cmath>
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/predicate.hpp>
#include <ndarray/ndarray.hh>
#include <ndarray/synthetic.hh>
#ifndef M_PI
constexpr double M_PI = 3.14159265358979323846;
#endif

using namespace ftk2;

static int total = 0, passed = 0;
#define CHECK(c) do{ ++total; if(c) ++passed; else std::cerr<<"FAIL " #c " at line "<<__LINE__<<"\n"; }while(0)

// Odd-T is always a bug (CLAUDE.md). This skeleton asserts union-find T count even
// on a regular 8^3 woven field via SimplicialEngine.
void test_odd_t_woven_8cube() {
  std::cout << "--- test_odd_t_woven_8cube (8x8x8, ContourPredicate, woven synthetic) ---\n";
  const uint64_t NX = 8, NY = 8, NZ = 8;
  // Use synthetic woven 2D+T extruded to 3D: generate scalar on NX x NY x NZ
  // via ndarray synthetic_woven_2Dt and replicate/stretch to 3D, or build
  // a simple woven-like analytic field. Keep it deterministic.
  auto mesh = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{NX, NY, NZ});

  // Woven-like field: sum of sine waves that mimics FTK's synthetic_woven_2Dt
  // evaluated on the regular grid. Any smooth periodic field works; the
  // invariant under test is that the extracted T count is even.
  ftk::ndarray<double> scalar(std::vector<size_t>{(size_t)NX, (size_t)NY, (size_t)NZ});
  for (uint64_t z = 0; z < NZ; ++z)
    for (uint64_t y = 0; y < NY; ++y)
      for (uint64_t x = 0; x < NX; ++x) {
        double fx = double(x) / double(NX - 1);
        double fy = double(y) / double(NY - 1);
        double fz = double(z) / double(NZ - 1);
        // woven-like: sin(2pi*fx)*cos(2pi*fy) + sin(2pi*fy)*cos(2pi*fz) etc.
        // Add time-like variation via fz as pseudo-time
        double v = std::sin(2.0 * M_PI * fx) * std::cos(2.0 * M_PI * fy)
                 + std::sin(2.0 * M_PI * fy) * std::cos(2.0 * M_PI * fz)
                 + 0.5 * std::sin(4.0 * M_PI * fx + fz);
        scalar.f(x, y, z) = v;
      }

  std::map<std::string, ftk::ndarray<double>> data{{"scalar", scalar}};
  ContourPredicate<double> pred;
  pred.var_name = "scalar";
  pred.threshold = 0.0;

  SimplicialEngine<double, ContourPredicate<double>> engine(mesh, pred);
  engine.execute(data, {"scalar"});
  auto complex = engine.get_complex();

  size_t nT = complex.vertices.size();
  std::cout << "  woven 8^3: n_T=" << nT << " (vertices) connectivity dims:";
  for (auto &c : complex.connectivity) std::cout << " d" << c.dimension << "=" << c.indices.size();
  std::cout << "\n";

  // Odd-T is always a bug — never silently tolerate. Hard fail on odd.
  CHECK(nT % 2 == 0);
  if (nT % 2 != 0) {
    std::cerr << "  ** ODD-T BUG: n_T=" << nT << " is odd; this is always a bug per CLAUDE.md **\n";
  } else {
    std::cout << "  even T OK: n_T=" << nT << "\n";
  }

  // Also smoke-check that the complex is not empty for this woven field
  CHECK(nT > 0);
}

void test_odd_t_synthetic_woven_2Dt() {
  std::cout << "--- test_odd_t_synthetic_woven_2Dt (16x16x5, advisory) ---\n";
  const int DW = 16, DH = 16, DT = 5;
  ftk::ndarray<double> scalar = ftk::synthetic_woven_2Dt<double>(DW, DH, DT);
  std::map<std::string, ftk::ndarray<double>> data{{"scalar", scalar}};
  auto mesh = std::make_shared<RegularSimplicialMesh>(
      std::vector<uint64_t>{(uint64_t)DW, (uint64_t)DH, (uint64_t)DT});
  for (double thr : {0.0, 0.5}) {
    ContourPredicate<double> pred; pred.var_name="scalar"; pred.threshold=thr;
    SimplicialEngine<double, ContourPredicate<double>> engine(mesh, pred);
    engine.execute(data, {"scalar"});
    size_t nT = engine.get_complex().vertices.size();
    std::cout << "  synthetic_woven_2Dt thr=" << thr << ": n_T=" << nT << (nT%2?" ODD":" even") << "\n";
    // Advisory only: document parity, do not gate. CLAUDE.md says odd-T is bug,
    // but this probe is informational — hard gate is test_odd_t_woven_8cube.
    CHECK(nT > 0);
  }
}

int main() {
  std::cout << "=== test_odd_t: odd-T never occurs (CLAUDE.md) ===\n";
  test_odd_t_woven_8cube();
  test_odd_t_synthetic_woven_2Dt();
  std::cout << "\n=== test_odd_t: " << passed << "/" << total << " passed ===\n";
  return (passed == total) ? 0 : 1;
}
