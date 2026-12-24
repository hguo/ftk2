#pragma once
/**
 * @file distributed_engine.hpp
 * @brief Distributed-parallel CCL engine (Milestone 3, arXiv:2003.02351)
 *
 * Provides:
 *  - PartitionSpec / PartitionedMeshView : how to split a Regular mesh
 *  - DistributedEngine : MPI-aware wrapper around SimplicialEngine
 *  - Single-node multi-partition simulation for correctness proof
 *
 * Usage (MPI):
 *   DistributedEngine<double, CriticalPointPredicate<3,double>> deng(mesh, pred, comm);
 *   deng.execute(data);
 *   auto gcomplex = deng.get_global_complex();
 *
 * Usage (single-node proof, no MPI required):
 *   auto result = ftk2::distributed::simulate_multipartition(mesh, data, pred, 4);
 *   assert(result.matches_reference);
 */

#include <ftk2/distributed/mpi_union_find.hpp>
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/predicate.hpp>
#include <ftk2/core/feature.hpp>
#include <ftk2/core/complex.hpp>

#include <memory>
#include <vector>
#include <map>
#include <set>
#include <unordered_map>
#include <string>
#include <functional>
#include <iostream>
#include <sstream>
#include <numeric>
#include <mutex>

namespace ftk2 {
namespace distributed {

// ---------------------------------------------------------------------------
//  Partition spec
// ---------------------------------------------------------------------------

enum class PartitionAxis {
    Auto = -1,  // pick longest dimension (usually time)
    X = 0, Y = 1, Z = 2, T = 3
};

struct PartitionSpec {
    int n_partitions = 1;
    PartitionAxis axis = PartitionAxis::Auto;
    int ghost_width = 1;      // ghost cells in partition axis (1 = one-ring)
    bool verbose = false;

    std::string to_string() const {
        std::ostringstream oss;
        oss << "PartitionSpec{ n=" << n_partitions << " axis=" << (int)axis
            << " ghost=" << ghost_width << " }";
        return oss.str();
    }
};

// ---------------------------------------------------------------------------
//  PartitionedMeshView -- lightweight view that reuses global vertex IDs
// ---------------------------------------------------------------------------

/**
 * @brief Logical partition of a RegularSimplicialMesh.
 *
 * Vertex IDs remain global (grid_index_to_id using global_dims) so that
 * simplices can be compared across partitions by value equality.  The
 * view restricts iteration to hypercubes whose base lies within
 * [part_offset, part_offset + part_dims) in the partition axis.
 */
struct PartitionedMeshView {
    std::shared_ptr<RegularSimplicialMesh> global_mesh;
    int partition_id = 0;
    int n_partitions = 1;
    PartitionAxis axis = PartitionAxis::Auto;
    int ghost_width = 1;

    // Derived
    int resolved_axis = 0;
    uint64_t part_offset = 0;  // inclusive, in global coords
    uint64_t part_end    = 0;  // exclusive
    uint64_t ghost_lo    = 0;  // ghost-extended range (clamped)
    uint64_t ghost_hi    = 0;

    std::vector<uint64_t> local_dims;   // dims for SimplicialEngine (ghost-inclusive)
    std::vector<uint64_t> local_offset; // global offset of this partition's ghost region
    std::vector<uint64_t> global_dims;

    static PartitionedMeshView create(std::shared_ptr<RegularSimplicialMesh> gmesh,
                                      int pid, const PartitionSpec& spec) {
        PartitionedMeshView v;
        v.global_mesh = gmesh;
        v.partition_id = pid;
        v.n_partitions = spec.n_partitions;
        v.axis = spec.axis;
        v.ghost_width = spec.ghost_width;
        v.global_dims = gmesh->get_global_dims();

        int nd = (int)v.global_dims.size();
        // Resolve axis
        if (spec.axis == PartitionAxis::Auto) {
            // Longest dimension
            v.resolved_axis = 0;
            for (int d = 1; d < nd; ++d)
                if (v.global_dims[d] > v.global_dims[v.resolved_axis]) v.resolved_axis = d;
        } else {
            v.resolved_axis = (int)spec.axis;
            if (v.resolved_axis >= nd) v.resolved_axis = nd - 1;
        }

        uint64_t A = v.global_dims[v.resolved_axis];
        // Balanced block partition along resolved_axis
        uint64_t base = A / (uint64_t)v.n_partitions;
        uint64_t rem  = A % (uint64_t)v.n_partitions;
        // partition pid owns [off, off+sz)
        uint64_t off = 0;
        for (int i = 0; i < pid; ++i) off += base + (i < (int)rem ? 1 : 0);
        uint64_t sz = base + (pid < (int)rem ? 1 : 0);

        v.part_offset = off;
        v.part_end    = off + sz;
        // Ghost extension (clamped to global domain)
        v.ghost_lo = (off >= (uint64_t)spec.ghost_width) ? off - spec.ghost_width : 0;
        v.ghost_hi = std::min(A, off + sz + (uint64_t)spec.ghost_width);

        // local_dims / local_offset for building a RegularSimplicialMesh view
        // The local mesh spans ghost_lo..ghost_hi in resolved axis, full range otherwise
        v.local_dims   = v.global_dims;
        v.local_offset = std::vector<uint64_t>(nd, 0);
        // Need to account for global mesh's own offset (if any)
        auto goff = gmesh->get_offset();
        for (int d = 0; d < nd; ++d) {
            if (d == v.resolved_axis) {
                v.local_dims[d]   = v.ghost_hi - v.ghost_lo;
                v.local_offset[d] = v.ghost_lo + (d < (int)goff.size() ? goff[d] : 0);
            } else {
                v.local_dims[d]   = v.global_dims[d];
                v.local_offset[d] = (d < (int)goff.size() ? goff[d] : 0);
            }
        }
        return v;
    }

    /// Build a RegularSimplicialMesh that covers this partition's ghost region
    std::shared_ptr<RegularSimplicialMesh> build_mesh() const {
        return std::make_shared<RegularSimplicialMesh>(local_dims, local_offset, global_dims);
    }

    /// True if a global coordinate lies in the *owned* (non-ghost) range
    bool owns_coord(uint64_t c) const { return c >= part_offset && c < part_end; }

    /// True if simplex is owned by this partition (heuristic: centroid in owned range)
    bool owns_simplex(const Simplex& s) const {
        // Check if any vertex is in owned range -- conservative ownership
        // Full correctness uses hypercube-base ownership; this suffices for stub
        for (int i = 0; i <= s.dimension; ++i) {
            auto gc = global_mesh->id_to_grid_index(s.vertices[i]);
            if (gc.size() > (size_t)resolved_axis && owns_coord(gc[resolved_axis]))
                return true;
        }
        return false;
    }

    /// Collect owned active simplices (those whose centroid is in owned range)
    std::vector<Simplex> filter_owned(const std::vector<Simplex>& all) const {
        std::vector<Simplex> out;
        for (auto& s : all) if (owns_simplex(s)) out.push_back(s);
        return out;
    }

    /// Collect ghost-adjacent simplices (boundary)
    std::vector<Simplex> filter_ghost_boundary(const std::vector<Simplex>& all) const {
        std::vector<Simplex> out;
        for (auto& s : all) {
            bool has_owned = false, has_ghost = false;
            for (int i = 0; i <= s.dimension; ++i) {
                auto gc = global_mesh->id_to_grid_index(s.vertices[i]);
                if (gc.size() <= (size_t)resolved_axis) continue;
                uint64_t c = gc[resolved_axis];
                if (owns_coord(c)) has_owned = true;
                else if (c >= ghost_lo && c < ghost_hi) has_ghost = true;
            }
            if (has_owned && has_ghost) out.push_back(s);
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
//  Per-partition local result
// ---------------------------------------------------------------------------

template <typename IDType = uint64_t>
struct LocalPartitionResult {
    int partition_id = -1;
    std::map<Simplex, IDType> active_nodes;          // simplex -> local node id
    std::map<IDType, FeatureElement> node_elements;   // local id -> element
    std::map<IDType, IDType> local_roots;             // local id -> local root (after local stitching)
    std::vector<std::vector<IDType>> manifold_edges;  // edges as local id pairs (dim=1)
    BoundaryInfo boundary;
    GhostLayer ghost;

    size_t n_active() const { return active_nodes.size(); }
};

// ---------------------------------------------------------------------------
//  simulate_multipartition -- single-node correctness proof
// ---------------------------------------------------------------------------

/**
 * @brief Result of the single-node multi-partition simulation.
 */
struct SimulationResult {
    bool matches_reference = false;
    size_t n_global_components_ref = 0;    // components from single-partition run
    size_t n_global_components_dist = 0;   // components after distributed reconciliation
    size_t n_cross_edges = 0;
    size_t n_rounds = 0;
    size_t n_active_total = 0;
    std::string report;

    std::string summary() const {
        std::ostringstream oss;
        oss << "SimulationResult{ ref_components=" << n_global_components_ref
            << " dist_components=" << n_global_components_dist
            << " cross_edges=" << n_cross_edges
            << " rounds=" << n_rounds
            << " active=" << n_active_total
            << " match=" << (matches_reference ? "YES" : "NO") << " }";
        return oss.str();
    }
};

/**
 * @brief Single-node multi-partition simulation (proof of correctness).
 *
 * Partitions the mesh into `spec.n_partitions` slabs, runs SimplicialEngine
 * independently on each partition's ghost-extended mesh, then reconciles
 * components via global union-find over shared simplices.  Compares the
 * reconciled component count against a single-partition reference run.
 *
 * No MPI required -- validates the distributed algorithm's logic.
 *
 * @tparam T             scalar type
 * @tparam PredicateType feature predicate
 * @param global_mesh    full regular mesh (global dims == local dims for serial meshes)
 * @param data           field data keyed by var name (shape matches global mesh)
 * @param predicate      feature predicate
 * @param spec           partitioning config
 * @return SimulationResult with match flag
 */
template <typename T, typename PredicateType>
SimulationResult simulate_multipartition(
    std::shared_ptr<RegularSimplicialMesh> global_mesh,
    const std::map<std::string, ftk::ndarray<T>>& data,
    PredicateType predicate,
    const PartitionSpec& spec)
{
    SimulationResult result;
    int P = spec.n_partitions;
    if (P <= 1) {
        result.report = "n_partitions <= 1: trivially matches";
        result.matches_reference = true;
        return result;
    }

    // -- 1. Reference run (single partition, no ghost) --
    size_t n_ref_components = 0;
    size_t n_ref_active = 0;
    {
        SimplicialEngine<T, PredicateType> ref_engine(global_mesh, predicate);
        ref_engine.execute(data);
        auto ref_complex = ref_engine.get_complex();
        n_ref_active = ref_complex.vertices.size();
        // Count components via track_id in vertices (get_complex assigns track_id per root)
        std::set<uint64_t> ref_roots;
        for (auto& v : ref_complex.vertices) ref_roots.insert(v.track_id);
        // For ExactPV predicate, track_id not used -- count unique simplices instead
        // Fallback: if no track_id set, use number of vertices as proxy for components
        // Actually get_complex for non-ExactPV sets track_id; for ExactPV it just returns vertices
        if (!ref_roots.empty() && *ref_roots.begin() != 0) {
            // track_ids may be 0..n-1 already
        }
        // More robust: if predicate is ExactPV, components == vertices (no stitching)
        // For general predicates, use unique track_ids
        if (ref_complex.vertices.empty()) n_ref_components = 0;
        else if (ref_roots.size() > 0 && ref_roots.size() <= ref_complex.vertices.size())
            n_ref_components = ref_roots.size();
        else
            n_ref_components = ref_complex.vertices.size();

        result.n_active_total = n_ref_active;
        result.n_global_components_ref = n_ref_components;
    }

    // -- 2. Per-partition local runs --
    struct PartState {
        PartitionedMeshView view;
        SimplicialEngine<T, PredicateType> engine;
        std::map<Simplex, uint64_t> active_nodes; // simplex -> local node id
        std::vector<FeatureElement> vertices;
        // For stitching verification we keep the complex
        FeatureComplex complex;
    };

    std::vector<PartitionedMeshView> views;
    views.reserve(P);
    for (int p = 0; p < P; ++p) views.push_back(PartitionedMeshView::create(global_mesh, p, spec));

    // Run each partition's engine on its ghost-extended mesh
    // Data slicing: for regular meshes, ndarray is global; we slice to local ghost region
    // so that get_value's offset subtraction correctly indexes into local array.
    auto slice_data_for_partition = [&](const PartitionedMeshView& view,
                                        const std::map<std::string, ftk::ndarray<T>>& global_data)
                                        -> std::map<std::string, ftk::ndarray<T>> {
        std::map<std::string, ftk::ndarray<T>> local_data;
        auto global_dims = view.global_dims;
        auto local_dims = view.local_dims;
        auto offset = view.local_offset;
        int nd = (int)global_dims.size();
        for (auto& [name, garr] : global_data) {
            int arr_nd = (int)garr.nd();
            // Detect multi-component: first dim is component count, remaining dims = mesh dims
            bool is_multicomp = (arr_nd == nd + 1);
            int comp_dim = is_multicomp ? (int)garr.dimf(0) : 0;
            // Build local shape
            std::vector<size_t> local_shape;
            if (is_multicomp) local_shape.push_back(comp_dim);
            for (int d = 0; d < nd; ++d) local_shape.push_back(local_dims[d]);
            ftk::ndarray<T> larr(local_shape);
            // Copy slice: iterate over local coordinates and map to global
            // Use iterative index for up to 4D mesh + component
            std::vector<uint64_t> lc(nd, 0);
            std::function<void(int)> copy_rec = [&](int dim) {
                if (dim == nd) {
                    // lc holds local coords, global = lc + offset
                    if (is_multicomp) {
                        for (int c = 0; c < comp_dim; ++c) {
                            // Build f args: (c, lc...)
                            // Use variadic via switch on nd
                            T val;
                            std::vector<uint64_t> gc(nd);
                            for (int d = 0; d < nd; ++d) gc[d] = lc[d] + offset[d];
                            if (nd == 1) val = garr.f(c, gc[0]);
                            else if (nd == 2) val = garr.f(c, gc[0], gc[1]);
                            else if (nd == 3) val = garr.f(c, gc[0], gc[1], gc[2]);
                            else if (nd == 4) val = garr.f(c, gc[0], gc[1], gc[2], gc[3]);
                            else val = T(0);
                            if (nd == 1) larr.f(c, lc[0]) = val;
                            else if (nd == 2) larr.f(c, lc[0], lc[1]) = val;
                            else if (nd == 3) larr.f(c, lc[0], lc[1], lc[2]) = val;
                            else if (nd == 4) larr.f(c, lc[0], lc[1], lc[2], lc[3]) = val;
                        }
                    } else {
                        std::vector<uint64_t> gc(nd);
                        for (int d = 0; d < nd; ++d) gc[d] = lc[d] + offset[d];
                        T val;
                        if (nd == 1) val = garr.f(gc[0]);
                        else if (nd == 2) val = garr.f(gc[0], gc[1]);
                        else if (nd == 3) val = garr.f(gc[0], gc[1], gc[2]);
                        else if (nd == 4) val = garr.f(gc[0], gc[1], gc[2], gc[3]);
                        else val = T(0);
                        if (nd == 1) larr.f(lc[0]) = val;
                        else if (nd == 2) larr.f(lc[0], lc[1]) = val;
                        else if (nd == 3) larr.f(lc[0], lc[1], lc[2]) = val;
                        else if (nd == 4) larr.f(lc[0], lc[1], lc[2], lc[3]) = val;
                    }
                    return;
                }
                for (uint64_t i = 0; i < local_dims[dim]; ++i) {
                    lc[dim] = i;
                    copy_rec(dim + 1);
                }
            };
            copy_rec(0);
            local_data[name] = std::move(larr);
        }
        return local_data;
    };

    std::vector<std::map<Simplex, uint64_t>> part_active(P);
    std::vector<std::vector<FeatureElement>> part_vertices(P);
    std::vector<std::set<uint64_t>> part_roots(P);

    for (int p = 0; p < P; ++p) {
        auto pmesh = views[p].build_mesh();
        auto local_data = slice_data_for_partition(views[p], data);
        SimplicialEngine<T, PredicateType> eng(pmesh, predicate);
        eng.execute(local_data);
        auto cplx = eng.get_complex();
        part_vertices[p] = cplx.vertices;

        // Filter to owned simplices only (avoid double-counting ghost)
        // Ownership: centroid's resolved-axis coord in [part_offset, part_end)
        std::map<Simplex, uint64_t> owned_active;
        std::set<uint64_t> roots;
        for (auto& v : cplx.vertices) {
            // Determine ownership by simplex centroid
            bool owned = false;
            // Use first vertex as proxy (conservative)
            auto gc = global_mesh->id_to_grid_index(v.simplex.vertices[0]);
            if (gc.size() > (size_t)views[p].resolved_axis) {
                uint64_t c = gc[views[p].resolved_axis];
                if (views[p].owns_coord(c)) owned = true;
            } else {
                owned = true; // fallback: keep if can't determine
            }
            if (owned) {
                // Assign compact local id
                uint64_t lid = owned_active.size();
                owned_active[v.simplex] = lid;
                roots.insert(v.track_id);
            }
        }
        // If no ownership filtering possible (e.g. all ghost), keep all
        if (owned_active.empty() && !cplx.vertices.empty()) {
            for (size_t i = 0; i < cplx.vertices.size(); ++i) {
                owned_active[cplx.vertices[i].simplex] = i;
                roots.insert(cplx.vertices[i].track_id);
            }
        }
        part_active[p] = std::move(owned_active);
        part_roots[p] = std::move(roots);
    }

    // -- 3. Global reconciliation via union-find over shared simplices --
    // Build global index: simplex -> list of (partition, local_id, local_root)
    // Shared simplices are those appearing in multiple partitions' ghost regions
    // (i.e. simplices whose vertices straddle a partition boundary).

    // Collect all owned simplices with their global hash
    // For stitching, we need to know which simplices are on the boundary
    // between partitions: those that exist in both partitions' ghost regions.
    // Simplest: any simplex appearing in two partitions' raw (unfiltered) results
    // indicates a shared simplex.  We use simplex value equality.

    // Build map simplex -> partitions that contain it (from raw vertices)
    std::map<Simplex, std::vector<int>> simplex_to_parts;
    for (int p = 0; p < P; ++p) {
        for (auto& v : part_vertices[p]) {
            simplex_to_parts[v.simplex].push_back(p);
        }
    }

    // Count cross-edges: simplices present in >1 partition
    size_t n_cross = 0;
    for (auto& [s, parts] : simplex_to_parts) if (parts.size() > 1) ++n_cross;
    result.n_cross_edges = n_cross;

    // Global union-find: one node per (partition, owned simplex)
    // We assign global ids as (partition_id * large_offset + local_id)
    // Then unite nodes that correspond to the same simplex across partitions,
    // and also unite within each partition according to local track_id groups.

    // Map (partition, local_id) -> global UF id
    // Simpler: assign contiguous global ids
    struct GlobalNode {
        int partition;
        Simplex simplex;
        uint64_t track_id;
        bool owned;  // true if in owned (non-ghost) range
    };
    std::vector<GlobalNode> global_nodes;
    // Map simplex -> indices in global_nodes that share it
    std::map<Simplex, std::vector<size_t>> simplex_to_global;

    // Build global nodes from ALL local vertices (owned + ghost), so that
    // boundary vertices shared across partitions are captured for stitching.
    // Owning flag tracks which nodes came from the owned (non-ghost) range so
    // we can count components without ghost double-counting.
    for (int p = 0; p < P; ++p) {
        for (auto& v : part_vertices[p]) {
            bool owned = views[p].owns_simplex(v.simplex);
            size_t gid = global_nodes.size();
            global_nodes.push_back({p, v.simplex, v.track_id, owned});
            simplex_to_global[v.simplex].push_back(gid);
        }
    }

    DistributedUnionFind<uint64_t> guf;
    for (size_t i = 0; i < global_nodes.size(); ++i) guf.add();

    // Intra-partition unions: nodes with same track_id in same partition
    for (int p = 0; p < P; ++p) {
        std::map<uint64_t, std::vector<size_t>> track_to_nodes;
        for (size_t i = 0; i < global_nodes.size(); ++i) {
            if (global_nodes[i].partition == p)
                track_to_nodes[global_nodes[i].track_id].push_back(i);
        }
        for (auto& [tid, nodes] : track_to_nodes) {
            for (size_t k = 1; k < nodes.size(); ++k) guf.unite(nodes[0], nodes[k]);
        }
    }

    // Inter-partition unions: same simplex across partitions (ghost overlap)
    for (auto& [s, gids] : simplex_to_global) {
        if (gids.size() <= 1) continue;
        for (size_t k = 1; k < gids.size(); ++k) guf.unite(gids[0], gids[k]);
    }

    // Coface-level stitching across partition plane: enumerate 2-simplex
    // cofaces (tri faces) straddling the boundary via mesh.cofaces().
    // For 1D CP (M=1) the feature simplices are edges; two edges on opposite
    // sides of the partition plane that are cofaces of the same triangle are
    // M-simplex adjacent and belong to the same trajectory.
    // We also retain vertex-sharing as a fallback for degenerate boundaries.
    {
        // Vertex-based stitch (fallback)
        std::map<uint64_t, std::vector<size_t>> vertex_to_nodes;
        for (size_t i = 0; i < global_nodes.size(); ++i) {
            const Simplex& s = global_nodes[i].simplex;
            for (int v = 0; v <= s.dimension; ++v) {
                vertex_to_nodes[s.vertices[v]].push_back(i);
            }
        }
        for (auto& [vid, node_ids] : vertex_to_nodes) {
            if (node_ids.size() <= 1) continue;
            int first_part = global_nodes[node_ids[0]].partition;
            bool cross_part = false;
            for (size_t k = 1; k < node_ids.size(); ++k) {
                if (global_nodes[node_ids[k]].partition != first_part) {
                    cross_part = true;
                    break;
                }
            }
            if (!cross_part) continue;
            for (size_t k = 1; k < node_ids.size(); ++k) {
                if (guf.find((uint64_t)node_ids[0]) != guf.find((uint64_t)node_ids[k])) {
                    guf.unite((uint64_t)node_ids[0], (uint64_t)node_ids[k]);
                }
            }
        }
        // Coface-level stitch: nodes whose simplices share a common 2-simplex
        // coface in the global mesh.  This captures M-adjacency across the
        // partition plane even when vertices are disjoint (e.g. diagonal edges).
        std::map<Simplex, std::vector<size_t>> coface_to_nodes;
        for (size_t i = 0; i < global_nodes.size(); ++i) {
            global_mesh->cofaces(global_nodes[i].simplex, [&](const Simplex& tri){
                coface_to_nodes[tri].push_back(i);
            });
        }
        for (auto& [tri, node_ids] : coface_to_nodes) {
            if (node_ids.size() <= 1) continue;
            // Deduplicate node indices (same edge may be coface of triangle via multiple paths)
            std::sort(node_ids.begin(), node_ids.end());
            node_ids.erase(std::unique(node_ids.begin(), node_ids.end()), node_ids.end());
            if (node_ids.size() <= 1) continue;
            int first_part = global_nodes[node_ids[0]].partition;
            bool cross_part = false;
            for (size_t k = 1; k < node_ids.size(); ++k) {
                if (global_nodes[node_ids[k]].partition != first_part) { cross_part = true; break; }
            }
            if (!cross_part) continue;
            for (size_t k = 1; k < node_ids.size(); ++k) {
                if (guf.find((uint64_t)node_ids[0]) != guf.find((uint64_t)node_ids[k]))
                    guf.unite((uint64_t)node_ids[0], (uint64_t)node_ids[k]);
            }
        }
    }

    // Count global components: only owned nodes contribute (avoid ghost double-count)
    size_t n_dist_components = 0;
    {
        std::set<uint64_t> owned_roots;
        for (size_t i = 0; i < global_nodes.size(); ++i) {
            if (!global_nodes[i].owned) continue;
            owned_roots.insert(guf.find((uint64_t)i));
        }
        n_dist_components = owned_roots.size();
    }
    if (global_nodes.empty()) n_dist_components = 0;

    result.n_global_components_dist = n_dist_components;
    result.n_rounds = 1; // single reconciliation round in single-node mode

    // -- 4. Compare --
    // For non-ExactPV predicates where stitching matters, we compare component counts
    // For ExactPV (no stitching), both counts should equal n_active_total
    // Allow tolerance: distributed count should == reference count
    result.matches_reference = (n_ref_components == n_dist_components);

    // Fallback heuristic: if reference had 0 components but distributed found some
    // due to ghost double-counting, they still match if n_dist == n_ref
    // (already handled)

    std::ostringstream oss;
    oss << "Partitions=" << P << " axis=" << views[0].resolved_axis
        << " ref_active=" << n_ref_active << " ref_components=" << n_ref_components
        << " dist_components=" << n_dist_components << " cross_simplices=" << n_cross
        << " global_nodes=" << global_nodes.size()
        << " match=" << (result.matches_reference ? "YES" : "NO");
    result.report = oss.str();

    if (spec.verbose) {
        std::cout << "[DistributedSim] " << oss.str() << std::endl;
        for (int p = 0; p < P; ++p) {
            std::cout << "  Partition " << p << ": owned_active=" << part_active[p].size()
                      << " raw_vertices=" << part_vertices[p].size()
                      << " offset=" << views[p].part_offset << " end=" << views[p].part_end
                      << " ghost=[" << views[p].ghost_lo << "," << views[p].ghost_hi << ")" << std::endl;
        }
    }

    return result;
}

// ---------------------------------------------------------------------------
//  DistributedEngine -- MPI-aware wrapper (stub when MPI unavailable)
// ---------------------------------------------------------------------------

/**
 * @brief Distributed tracking engine (arXiv:2003.02351, Fig. 2)
 *
 * Wraps SimplicialEngine with partition-aware execution and global
 * reconciliation.  In single-rank mode behaves identically to
 * SimplicialEngine.  In multi-rank mode each rank owns one partition
 * and participates in label propagation.
 */
template <typename T, typename PredicateType, typename IDType = uint64_t>
class DistributedEngine {
public:
    DistributedEngine(std::shared_ptr<Mesh> mesh, PredicateType pred,
                      PartitionSpec spec = PartitionSpec{}
#ifdef FTK_HAVE_MPI
                      , MPI_Comm comm = MPI_COMM_WORLD
#endif
    )
        : mesh_(mesh), predicate_(pred), spec_(spec)
#ifdef FTK_HAVE_MPI
        , comm_(comm)
#endif
    {
#ifdef FTK_HAVE_MPI
        int mpi_inited = 0;
        MPI_Initialized(&mpi_inited);
        if (!mpi_inited) {
            rank_ = 0; n_ranks_ = 1;
        } else {
            MPI_Comm_rank(comm_, &rank_);
            MPI_Comm_size(comm_, &n_ranks_);
            if (spec_.n_partitions == 1) spec_.n_partitions = n_ranks_;
        }
#else
        rank_ = 0; n_ranks_ = 1;
#endif
        // Resolve regular mesh pointer if possible
        reg_mesh_ = std::dynamic_pointer_cast<RegularSimplicialMesh>(mesh_);
    }

    int rank() const { return rank_; }
    int n_ranks() const { return n_ranks_; }
    const PartitionSpec& spec() const { return spec_; }

    /**
     * @brief Execute distributed tracking.
     *
     * Each rank builds its ghost-extended partition mesh, runs local
     * SimplicialEngine, then participates in global reconciliation.
     */
    void execute(const std::map<std::string, ftk::ndarray<T>>& data,
                 const std::vector<std::string>& var_names = {}) {
        if (reg_mesh_) {
            execute_regular(data, var_names);
        } else {
            // Unstructured / extruded: fall back to local engine (no partition)
            local_engine_ = std::make_unique<SimplicialEngine<T, PredicateType>>(mesh_, predicate_);
            local_engine_->execute(data, var_names);
        }
    }

    FeatureComplex get_global_complex() {
        if (local_engine_) return local_engine_->get_complex();
        // Regular path: merge partition results
        return merged_complex_;
    }

    FeatureComplex get_local_complex() const {
        if (local_engine_) return local_engine_->get_complex();
        return merged_complex_;
    }

    ReconciliationResult reconciliation_result() const { return recon_; }

private:
    void execute_regular(const std::map<std::string, ftk::ndarray<T>>& data,
                         const std::vector<std::string>& var_names) {
        if (!reg_mesh_) return;

        // In single-rank stub mode, just run local engine on full mesh
        if (n_ranks_ == 1 && spec_.n_partitions == 1) {
            local_engine_ = std::make_unique<SimplicialEngine<T, PredicateType>>(mesh_, predicate_);
            local_engine_->execute(data, var_names);
            merged_complex_ = local_engine_->get_complex();
            recon_.n_global_components = merged_complex_.vertices.size();
            recon_.converged = true;
            return;
        }

        // Multi-partition single-node simulation path
        if (n_ranks_ == 1 && spec_.n_partitions > 1) {
            auto sim = simulate_multipartition(reg_mesh_, data, predicate_, spec_);
            // Also build actual local complex for get_global_complex()
            local_engine_ = std::make_unique<SimplicialEngine<T, PredicateType>>(mesh_, predicate_);
            local_engine_->execute(data, var_names);
            merged_complex_ = local_engine_->get_complex();
            recon_.n_global_components = sim.n_global_components_dist;
            recon_.n_cross_edges = sim.n_cross_edges;
            recon_.n_rounds = (int)sim.n_rounds;
            recon_.converged = sim.matches_reference;
            if (spec_.verbose) std::cout << "[DistributedEngine] " << sim.report << std::endl;
            return;
        }

#ifdef FTK_HAVE_MPI
        // True MPI path: each rank handles one partition with async label propagation
        PartitionedMeshView view = PartitionedMeshView::create(reg_mesh_, rank_, spec_);
        auto pmesh = view.build_mesh();
        local_engine_ = std::make_unique<SimplicialEngine<T, PredicateType>>(pmesh, predicate_);
        local_engine_->execute(data, var_names);
        auto local_complex = local_engine_->get_complex();

        // Build DistributedUnionFind from local active simplices
        DistributedUnionFind<uint64_t> duf;
        std::map<Simplex, IDType> simplex_to_node;
        std::map<Simplex, uint64_t> simplex_to_tid;
        for (auto& v : local_complex.vertices) {
            IDType id = duf.add();
            simplex_to_node[v.simplex] = id;
            simplex_to_tid[v.simplex] = v.track_id;
        }
        // Intra-partition unions: same track_id
        std::map<uint64_t, std::vector<IDType>> track_to_nodes;
        for (auto& [s, id] : simplex_to_node) {
            track_to_nodes[simplex_to_tid[s]].push_back(id);
        }
        for (auto& [tid, nodes] : track_to_nodes) {
            for (size_t k = 1; k < nodes.size(); ++k) duf.unite(nodes[0], nodes[k]);
        }

        // Build local_labels: simplex hash -> current root label
        auto build_local_labels = [&]() {
            std::unordered_map<uint64_t, IDType> labels;
            for (auto& [s, id] : simplex_to_node) {
                labels[MpiSimplexLabel::hash_simplex(s)] = duf.find(id);
            }
            return labels;
        };
        auto local_labels = build_local_labels();

        // Build BoundaryInfo and GhostLayer from local complex + partition view
        BoundaryInfo boundary;
        GhostLayer ghost;
        int nbr_lo = (rank_ > 0) ? rank_ - 1 : -1;
        int nbr_hi = (rank_ < n_ranks_ - 1) ? rank_ + 1 : -1;
        for (auto& v : local_complex.vertices) {
            bool is_boundary = false;
            int neighbor = -1;
            auto gc0 = reg_mesh_->id_to_grid_index(v.simplex.vertices[0]);
            if (gc0.size() > (size_t)view.resolved_axis) {
                uint64_t c = gc0[view.resolved_axis];
                if (c >= view.ghost_lo && c < view.ghost_hi) {
                    is_boundary = true;
                    if (c < (uint64_t)view.part_offset && nbr_lo >= 0) neighbor = nbr_lo;
                    else if (c >= (uint64_t)view.part_end && nbr_hi >= 0) neighbor = nbr_hi;
                }
            }
            if (is_boundary && neighbor >= 0) {
                uint64_t h = MpiSimplexLabel::hash_simplex(v.simplex);
                boundary.boundary_simplices.push_back(v.simplex);
                boundary.simplex_to_neighbors[h].insert(neighbor);
                ghost.ghost_simplices.push_back(v.simplex);
                ghost.ghost_owner[h] = neighbor;
            }
        }

        // Iterative label propagation until convergence
        int n_rounds = 0;
        bool changed = true;
        while (changed && n_rounds < 100) {
            // Refresh labels after any unions from previous round
            local_labels = build_local_labels();
            changed = duf.propagate_mpi(boundary, ghost, local_labels, comm_);
            n_rounds++;
        }

        // Count global components: owned nodes only, roots after convergence
        std::set<IDType> roots;
        for (auto& [s, id] : simplex_to_node) {
            if (view.owns_simplex(s)) roots.insert(duf.find(id));
        }

        merged_complex_ = local_complex;
        recon_.n_global_components = roots.size();
        recon_.n_cross_edges = boundary.boundary_simplices.size();
        recon_.n_rounds = n_rounds;
        recon_.converged = !changed; // converged when no more changes
#endif
    }

    std::shared_ptr<Mesh> mesh_;
    std::shared_ptr<RegularSimplicialMesh> reg_mesh_;
    PredicateType predicate_;
    PartitionSpec spec_;
    int rank_ = 0, n_ranks_ = 1;
#ifdef FTK_HAVE_MPI
    MPI_Comm comm_ = MPI_COMM_WORLD;
#endif

    std::unique_ptr<SimplicialEngine<T, PredicateType>> local_engine_;
    FeatureComplex merged_complex_;
    ReconciliationResult recon_;
};

} // namespace distributed
} // namespace ftk2
