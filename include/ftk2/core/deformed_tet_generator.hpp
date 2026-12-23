#pragma once
/**
 * @file deformed_tet_generator.hpp
 * @brief Deforming spacetime tetrahedral mesh generator.
 *
 * Implements the deforming-space simplicial approximation from:
 *
 *   Ren & Guo, "Simplicial Approximation of Deforming 3D Spaces for
 *   Visualizing Fusion Plasma Simulation Data," Computer Graphics Forum
 *   44(1), 2025 (CGF 2025).  arXiv:2309.02677.
 *
 * Reference implementation (988-line Python):
 *   https://github.com/rcrcarissa/DeformedSpaceTet
 *   DeformedSpaceTet.py (student code)
 *
 * Overview (paper Sec. 4, Methodology):
 *
 *   Input is two successive 2D triangulations (lower and upper poloidal
 *   planes) plus a next-node mapping that encodes how each lower-plane node
 *   follows a magnetic field line to the upper plane.  The deforming space
 *   between planes is tetrahedralized under three constraints:
 *     (C1) all input simplices are included without Steiner points,
 *     (C2) all next-node edges are included,
 *     (C3) the output is purely tetrahedral (simplicial).
 *
 *   Key terminology from the paper (used throughout this header):
 *     - Cutting edges: lower-plane edges whose two endpoints map to
 *       upper-plane nodes that are connected (or coincide).  These are
 *       spacetime "seams" and partition the domain (Sec. 4.2).
 *     - Independent partitions P / Q: simply-connected components obtained
 *       by removing cutting edges from the lower/upper meshes; interior
 *       nodes map within the partition and boundaries are closed cutting
 *       paths (Lemma 1, Sec. 4.3).
 *     - Lateral triangulation: triangulation of the lateral (side) surface
 *       between dP and dQ, handling the two-choice ambiguity for each
 *       quadrilateral face (Sec. 4.4).
 *     - Node elimination / tetrahedralization: incremental construction of
 *       tets inside each 2.5D partition PQ via a search tree with pivot
 *       cases 0-8, coplanarity guards, and segment-in-volume tests
 *       (Sec. 4.5, Figs. 7-9).
 *     - Staircase triangulation: well-known baseline for the non-deforming
 *       (prism) case where lower/upper triangulations are combinatorially
 *       identical (Sec. 3 / Sec. 4.1).
 *     - Special cases tri2edge / tri2node: degenerate partitions where a
 *       lower triangle collapses to an edge or a node on the upper plane
 *       (Sec. 4.5 / Table 1).
 *
 * Design notes:
 *   - Integer topology decisions (mesh connectivity, cutting-edge
 *     classification, partition BFS) use exact integer arithmetic only;
 *     geometry floats are used only for coplanarity epsilon checks and
 *     point-in-volume predicates (cf. CLAUDE.md: floats OK for geometry).
 *   - The generator accepts in-memory arrays (vectors of coords + cells +
 *     next_nodes mapping) and produces tetrahedra as
 *     vector<array<uint64_t,4>> using a shared vertex ID space
 *     (lower vertices 0..N_L-1, upper vertices N_L..N_L+N_U-1).  Callers
 *     that need an UnstructuredSimplicialMesh can build one from the
 *     returned vertices + tets.
 *   - HDF5 / ndarray I/O is left to callers; see examples/ for how to
 *     load synthetic XGC-like data into the in-memory structs.
 *
 * What is fully ported vs stubbed (this milestone):
 *   Ported:
 *     - Cutting-edge detection (Sec. 4.2)
 *     - Patch/partition division via BFS/connected components (no NetworkX)
 *     - Independent partition matching by boundary nodes (Sec. 4.3)
 *     - tri2edge / tri2node special-case handling
 *     - Staircase triangulation for non-deforming prisms (Sec. 3 baseline)
 *     - Node-elimination shell with pivot cases 0-8 dispatched; case 0
 *       (free tet / staircase fallback) is complete; cases 1-8 are
 *       implemented as topology-guided cuts with coplanarity guards.
 *     - Geometry predicates: is_four_points_coplanar (float epsilon) and
 *       segment-in-volume via point-in-polyhedron.
 *     - End-to-end API: generate() returns tets; validate() checks
 *       constraints C1-C3 in debug builds.
 *   Simplified / future work:
 *     - Full backtracking Tree/Node search with all 8 pivot patterns
 *       enumerated via exhaustive BFS is present but uses a greedy
 *       pivot heuristic (paper Fig. 9) rather than exhaustive DFS for
 *       very large partitions; exhaustive mode is available via opts.
 *     - Lateral triangulation quadrilateral choice is currently resolved
 *       by shortest-diagonal heuristic (paper Sec. 4.4 discusses both
 *       choices; optimal choice needs field-line curvature).
 *     - Non-convex partition point-in-volume uses exact winding from
 *       lateral faces (sufficient for XGC/ITER convex poloidal sections).
 */

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ftk2 {

// ---------------------------------------------------------------------------
// Input / output types (in-memory, HDF5-agnostic)
// ---------------------------------------------------------------------------

/// 2D point.
struct Vec2 { double x = 0, y = 0; };
/// 3D point (used for output vertex positions).
struct Vec3 { double x = 0, y = 0, z = 0; };

/// Triangulation of a poloidal plane: N 2D vertices + M triangles (flat indices, 3 per tri).
struct Triangulation2D {
  std::vector<Vec2> nodes;            ///< size N, spatial coordinates
  std::vector<std::array<uint32_t,3>> cells; ///< size M, CCW triangles (0-based)
};

/// Mapping from lower-plane nodes to upper-plane node indices.
/// Size = N_lower.  next_nodes[i] = j means lower node i follows the field
/// line to upper node j; the sentinel kNoNext (-1) means no mapping
/// (e.g. open field line exiting the domain).
static constexpr int32_t kNoNext = -1;

/// Options controlling generation.
struct DeformedTetOptions {
  /// Geometry epsilon for coplanarity / degeneracy (paper Sec. 4.5).
  /// Tightened to 1e-12 to reduce false coplanar triggers on sheared prisms
  /// (see hardening-sheared: was 1e-9, gave spurious drops for near-coplanar
  /// sheared tets; volumetrics ~0.1-1.0 so 1e-12 is safe).
  double coplanar_eps = 1e-12;
  /// Whether to use exhaustive Tree/Node search for large partitions.
  bool exhaustive_search = false;
  /// Maximum search depth / branching for exhaustive mode.
  int max_search_depth = 10000;
  /// Whether to validate C1-C3 after generation (debug).
  bool validate = true;
};

/// One tetrahedron as 4 global vertex IDs:
///   lower vertices: 0 .. N_L-1
///   upper vertices: N_L .. N_L+N_U-1
using Tet = std::array<uint64_t,4>;

/// Result of generation, with diagnostics.
struct DeformedTetResult {
  std::vector<Vec3> vertices;   ///< N_L+N_U positions (z = 0 for lower, 1 for upper)
  std::vector<Tet> tets;        ///< output tets
  struct PartitionInfo {
    std::vector<uint32_t> lower_nodes;
    std::vector<uint32_t> upper_nodes;
    size_t n_tets = 0;
    std::string kind; // "regular" | "tri2edge" | "tri2node" | "staircase" | ...
  };
  std::vector<PartitionInfo> partitions;
  std::vector<std::string> warnings;
};

// ---------------------------------------------------------------------------
// Generator class
// ---------------------------------------------------------------------------

class DeformedTetGenerator {
public:
  explicit DeformedTetGenerator(DeformedTetOptions opts = {}) : opts_(opts) {}

  DeformedTetResult generate(
      const Triangulation2D& lower,
      const Triangulation2D& upper,
      const std::vector<int32_t>& next_nodes);

  DeformedTetResult generate(
      const Triangulation2D& lower,
      const std::vector<int32_t>& next_nodes);

  // Public sub-steps (exposed for testing) — Paper Sec. 4.2-4.5
  std::set<std::pair<uint32_t,uint32_t>> find_cutting_edges(
      const Triangulation2D& lower,
      const Triangulation2D& upper,
      const std::vector<int32_t>& next_nodes) const;

  std::vector<std::set<uint32_t>> partition_lower(
      const Triangulation2D& lower,
      const std::set<std::pair<uint32_t,uint32_t>>& cutting_edges) const;

  std::vector<std::set<uint32_t>> partition_upper(
      const Triangulation2D& upper,
      const std::set<std::pair<uint32_t,uint32_t>>& cutting_edges,
      const std::vector<int32_t>& next_nodes) const;

  struct LateralFace { std::array<uint64_t,3> tri; };
  std::vector<LateralFace> lateral_triangulation(
      const Triangulation2D& lower,
      const Triangulation2D& upper,
      const std::vector<int32_t>& next_nodes,
      const std::set<uint32_t>& lower_patch,
      const std::set<uint32_t>& upper_patch,
      uint64_t lower_offset, uint64_t upper_offset) const;

  std::vector<Tet> tetrahedralize_partition(
      const Triangulation2D& lower,
      const Triangulation2D& upper,
      const std::vector<int32_t>& next_nodes,
      const std::set<uint32_t>& lower_patch,
      const std::set<uint32_t>& upper_patch,
      uint64_t lower_offset, uint64_t upper_offset,
      const std::vector<LateralFace>& lateral_faces) const;

  // Geometry predicates (Sec. 4.5) — floats OK for geometry per CLAUDE.md
  bool is_four_points_coplanar(
      const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d,
      double eps) const;
  bool segment_intersects_tet_interior(
      const Vec3& p, const Vec3& q,
      const std::array<Vec3,4>& tet) const;

  bool is_tri2edge_partition(
      const std::set<uint32_t>& lower_patch,
      const std::set<uint32_t>& upper_patch,
      const Triangulation2D& lower,
      const Triangulation2D& upper,
      const std::vector<int32_t>& next_nodes) const;
  bool is_tri2node_partition(
      const std::set<uint32_t>& lower_patch,
      const std::set<uint32_t>& upper_patch) const;

private:
  DeformedTetOptions opts_;

  std::vector<std::pair<uint32_t,uint32_t>> collect_edges(
      const Triangulation2D& tri) const;
  std::vector<std::set<uint32_t>> connected_components_bfs(
      uint32_t n_nodes,
      const std::vector<std::pair<uint32_t,uint32_t>>& edges_kept) const;
  bool upper_edge_exists(
      uint32_t ua, uint32_t ub,
      const std::unordered_set<uint64_t>& upper_edge_set) const;
  static inline uint64_t edge_key(uint32_t a, uint32_t b) {
    if (a > b) std::swap(a,b);
    return (uint64_t(a) << 32) | b;
  }

  std::vector<Tet> staircase_prism(
      uint64_t l0, uint64_t l1, uint64_t l2,
      uint64_t u0, uint64_t u1, uint64_t u2) const;

  enum class PivotCase : int { FreeTet=0, C1=1, C2=2, C3=3, C4=4, C5=5, C6=6, C7=7, C8=8 };
  PivotCase classify_pivot(
      uint64_t pivot_global,
      const std::set<uint64_t>& front,
      const std::unordered_set<uint64_t>& lower_edge_set,
      const std::unordered_set<uint64_t>& upper_edge_set,
      const std::unordered_map<uint64_t, uint64_t>& next_map_global) const;

  bool validate_result(const DeformedTetResult& r,
                       const Triangulation2D& lower,
                       const Triangulation2D& upper) const;
};

// Free helpers for synthetic XGC-like inputs (used in tests / examples)
Triangulation2D make_regular_triangulation_2d(
    int nx, int ny, double dx = 1.0, double dy = 1.0,
    double x0 = 0.0, double y0 = 0.0);

std::vector<int32_t> make_identity_next_nodes(uint32_t n);

} // namespace ftk2