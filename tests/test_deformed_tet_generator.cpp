/**
 * @file test_deformed_tet_generator.cpp
 * @brief Tests for DeformedTetGenerator (paper: Ren & Guo, CGF 2025, arXiv:2309.02677).
 *
 * Covers cutting-edge detection (Sec. 4.2), patch division (Sec. 4.3),
 * staircase baseline (Sec. 3), tri2node/tri2edge degenerate handling
 * (Sec. 4.5 Table 1), and end-to-end generation on synthetic 3x3 and
 * regular-grid triangulations with XGC-like next-node mappings.
 */

#include <ftk2/core/deformed_tet_generator.hpp>
#include <ftk2/core/unstructured_mesh.hpp>
#include <cassert>
#include <cmath>
#include <iostream>
#include <set>
#include <string>

using namespace ftk2;

static int n_pass = 0, n_fail = 0;
#define CHECK(cond, msg) do { \
  if (cond) { ++n_pass; } else { ++n_fail; std::cerr << "FAIL: " << (msg) << " @ " << __LINE__ << "\n"; } \
} while(0)

static Triangulation2D make_3x3() {
  return make_regular_triangulation_2d(3, 3, 1.0, 1.0, 0.0, 0.0);
}

void test_cutting_edges_identity() {
  auto lower = make_3x3();
  auto upper = make_3x3();
  auto next = make_identity_next_nodes(uint32_t(lower.nodes.size()));
  DeformedTetGenerator gen;
  auto cutting = gen.find_cutting_edges(lower, upper, next);
  CHECK(!cutting.empty(), "identity cutting edges non-empty");
  std::cout << "  [cutting identity] n_cutting=" << cutting.size() << "\n";
}

void test_cutting_edges_no_map() {
  auto lower = make_3x3();
  auto upper = make_3x3();
  std::vector<int32_t> next(lower.nodes.size(), kNoNext);
  DeformedTetGenerator gen;
  auto cutting = gen.find_cutting_edges(lower, upper, next);
  CHECK(cutting.empty(), "no-map cutting edges empty");
}

void test_cutting_edges_coincide() {
  Triangulation2D lower, upper;
  lower.nodes = {{0,0},{1,0},{0,1},{1,1}};
  lower.cells = {{0,1,2},{1,3,2}};
  upper.nodes = {{0,0},{1,0},{0.5,1.0}};
  upper.cells = {{0,1,2}};
  std::vector<int32_t> next = {0, 1, 0, 1};
  DeformedTetGenerator gen;
  auto cutting = gen.find_cutting_edges(lower, upper, next);
  CHECK(!cutting.empty(), "coincide cutting detected");
  std::cout << "  [cutting coincide] n_cutting=" << cutting.size() << "\n";
}

void test_partition_identity() {
  auto lower = make_3x3();
  auto upper = make_3x3();
  auto next = make_identity_next_nodes(uint32_t(lower.nodes.size()));
  DeformedTetGenerator gen;
  auto cutting = gen.find_cutting_edges(lower, upper, next);
  auto parts = gen.partition_lower(lower, cutting);
  CHECK(parts.size() == lower.nodes.size(), "partition identity singletons");
  std::cout << "  [partition identity] n_parts=" << parts.size() << "\n";
}

void test_partition_no_cutting() {
  auto lower = make_3x3();
  std::set<std::pair<uint32_t,uint32_t>> cutting;
  DeformedTetGenerator gen;
  auto parts = gen.partition_lower(lower, cutting);
  CHECK(parts.size()==1, "partition no-cutting single component");
  CHECK(parts[0].size()==lower.nodes.size(), "partition no-cutting covers all nodes");
}

void test_coplanar() {
  DeformedTetGenerator gen;
  Vec3 a{0,0,0}, b{1,0,0}, c{0,1,0}, d{1,1,0};
  CHECK(gen.is_four_points_coplanar(a,b,c,d, 1e-9), "coplanar true");
  Vec3 e{0,0,1};
  CHECK(!gen.is_four_points_coplanar(a,b,c,e, 1e-9), "coplanar false");
}

void test_staircase_single_prism() {
  Triangulation2D lower, upper;
  lower.nodes = {{0,0},{1,0},{0,1}};
  lower.cells = {{0,1,2}};
  upper = lower;
  auto next = make_identity_next_nodes(3);
  DeformedTetGenerator gen;
  auto res = gen.generate(lower, upper, next);
  CHECK(res.tets.size()==3, "staircase single prism 3 tets");
  for (auto &t : res.tets) {
    std::set<uint64_t> s{t[0],t[1],t[2],t[3]};
    CHECK(s.size()==4, "staircase tet non-degenerate");
  }
  CHECK(res.vertices.size()==6, "staircase 6 vertices (3+3)");
  std::cout << "  [staircase] n_tets=" << res.tets.size() << " partitions=" << res.partitions.size() << "\n";
}

void test_tri2node() {
  Triangulation2D lower, upper;
  lower.nodes = {{0,0},{1,0},{0.5,1.0}};
  lower.cells = {{0,1,2}};
  upper.nodes = {{0.5, 0.5}};
  upper.cells = {};
  std::vector<int32_t> next = {0,0,0};
  DeformedTetGenerator gen;
  bool is_t2n = gen.is_tri2node_partition({0,1,2}, {0});
  CHECK(is_t2n, "tri2node detector");
  auto res = gen.generate(lower, upper, next);
  CHECK(res.tets.size()>=1, "tri2node at least 1 tet");
  std::cout << "  [tri2node] n_tets=" << res.tets.size() << "\n";
  if (!res.tets.empty()) {
    std::set<uint64_t> s{res.tets[0][0],res.tets[0][1],res.tets[0][2],res.tets[0][3]};
    CHECK(s.size()==4, "tri2node tet non-degenerate");
  }
}

void test_tri2edge() {
  Triangulation2D lower, upper;
  lower.nodes = {{0,0},{1,0},{0.5,1.0}};
  lower.cells = {{0,1,2}};
  upper.nodes = {{0,0},{1,0},{0.5,0.5}};
  upper.cells = {{0,1,2}};
  std::vector<int32_t> next = {0, 1, 0};
  DeformedTetGenerator gen;
  bool is_t2e = gen.is_tri2edge_partition({0,1,2}, {0,1}, lower, upper, next);
  CHECK(is_t2e, "tri2edge detector");
  auto res = gen.generate(lower, upper, next);
  CHECK(res.tets.size()>=1, "tri2edge at least 1 tet");
  std::cout << "  [tri2edge] n_tets=" << res.tets.size() << "\n";
}

void test_regular_3x3_identity() {
  auto lower = make_3x3();
  auto next = make_identity_next_nodes(uint32_t(lower.nodes.size()));
  DeformedTetGenerator gen;
  auto res = gen.generate(lower, next);
  std::cout << "  [3x3 identity single-mesh] n_tets=" << res.tets.size() << "\n";
  for (auto &t : res.tets) {
    std::set<uint64_t> s{t[0],t[1],t[2],t[3]};
    CHECK(s.size()==4, "3x3 identity tet non-degenerate");
  }
}

void test_xgc_like_sheared() {
  auto lower = make_regular_triangulation_2d(4, 4, 1.0, 1.0, 0.0, 0.0);
  Triangulation2D upper;
  upper.nodes.reserve(lower.nodes.size());
  for (auto &v : lower.nodes) {
    upper.nodes.push_back({v.x + 0.1*v.y, v.y});
  }
  upper.cells = lower.cells;
  auto next = make_identity_next_nodes(uint32_t(lower.nodes.size()));
  DeformedTetGenerator gen;
  auto res = gen.generate(lower, upper, next);
  CHECK(!res.tets.empty(), "xgc sheared non-empty tets");
  std::cout << "  [xgc sheared] n_tets=" << res.tets.size()
            << " partitions=" << res.partitions.size() << "\n";
  for (auto &t : res.tets) {
    std::set<uint64_t> s{t[0],t[1],t[2],t[3]};
    CHECK(s.size()==4, "xgc sheared tet non-degenerate");
  }
  CHECK(res.vertices.size()== lower.nodes.size()+upper.nodes.size(), "xgc sheared vertex count");
}

void test_build_unstructured_mesh() {
  Triangulation2D lower, upper;
  lower.nodes = {{0,0},{1,0},{0,1}};
  lower.cells = {{0,1,2}};
  upper = lower;
  auto next = make_identity_next_nodes(3);
  DeformedTetGenerator gen;
  auto res = gen.generate(lower, upper, next);
  CHECK(!res.tets.empty(), "mesh build has tets");
  std::vector<double> coords;
  coords.reserve(res.vertices.size()*3);
  for (auto &v : res.vertices) { coords.push_back(v.x); coords.push_back(v.y); coords.push_back(v.z); }
  std::vector<uint64_t> cells;
  cells.reserve(res.tets.size()*4);
  for (auto &t : res.tets) for (int k=0;k<4;++k) cells.push_back(t[k]);
  UnstructuredSimplicialMesh mesh(3, 3, coords, cells);
  CHECK(mesh.get_num_vertices()==res.vertices.size(), "mesh vertex count matches");
  size_t n=0; mesh.iterate_simplices(3, [&](const Simplex& s){ (void)s; ++n; });
  CHECK(n==res.tets.size(), "mesh tet count matches");
  std::cout << "  [mesh build] verts=" << mesh.get_num_vertices() << " tets=" << n << "\n";
}

int main() {
  std::cout << "=== DeformedTetGenerator tests (Ren & Guo CGF 2025, Sec. 4) ===\n";
  test_cutting_edges_identity();
  test_cutting_edges_no_map();
  test_cutting_edges_coincide();
  test_partition_identity();
  test_partition_no_cutting();
  test_coplanar();
  test_staircase_single_prism();
  test_tri2node();
  test_tri2edge();
  test_regular_3x3_identity();
  test_xgc_like_sheared();
  test_build_unstructured_mesh();
  std::cout << "\n=== Result: " << n_pass << " passed, " << n_fail << " failed ===\n";
  return n_fail==0 ? 0 : 1;
}