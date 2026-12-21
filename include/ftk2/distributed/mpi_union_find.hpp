#pragma once
/**
 * @file mpi_union_find.hpp
 * @brief Distributed union-find and MPI communication for cross-node CCL
 *
 * Implements the distributed connected-component labeling (CCL) primitives
 * from arXiv:2003.02351 (Harrison et al., "Distributed-Memory Connected
 * Components Labeling").  The single-node path is always available; the
 * MPI path is compiled only when FTK_HAVE_MPI is defined (gated by the
 * CMake option FTK_ENABLE_MPI).
 *
 * Design mirrors the paper's three phases:
 *   1. Local CCL  -- each rank runs UnionFind on its owned simplices.
 *   2. Boundary exchange -- ranks exchange labels for ghost/shared simplices.
 *   3. Label propagation -- iterative min-label propagation until convergence.
 */

#include <ftk2/core/mesh.hpp>
#include <ftk2/core/feature.hpp>
#include <vector>
#include <map>
#include <set>
#include <unordered_map>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>

#ifdef FTK_HAVE_MPI
#include <mpi.h>
#endif

namespace ftk2 {
namespace distributed {

// ---------------------------------------------------------------------------
//  MPI datatype helpers (no-op when MPI unavailable)
// ---------------------------------------------------------------------------

struct MpiSimplexLabel {
    uint64_t simplex_vertices[5] = {0, 0, 0, 0, 0};
    int      simplex_dim = 0;
    uint64_t local_label = 0;   // sender's local component label (min root)
    uint64_t global_id  = 0;    // global simplex hash for matching
    int      owner_rank = -1;

    static uint64_t hash_simplex(const Simplex& s) {
        // 64-bit FNV-1a over dimension + vertices
        uint64_t h = 1469598103934665603ULL;
        h ^= (uint64_t)s.dimension; h *= 1099511628211ULL;
        for (int i = 0; i <= s.dimension; ++i) {
            h ^= s.vertices[i]; h *= 1099511628211ULL;
        }
        return h;
    }

    static MpiSimplexLabel from_simplex(const Simplex& s, uint64_t label, int rank) {
        MpiSimplexLabel m;
        m.simplex_dim = s.dimension;
        for (int i = 0; i <= s.dimension && i < 5; ++i) m.simplex_vertices[i] = s.vertices[i];
        m.local_label = label;
        m.global_id   = hash_simplex(s);
        m.owner_rank  = rank;
        return m;
    }

    Simplex to_simplex() const {
        Simplex s; s.dimension = simplex_dim;
        for (int i = 0; i <= simplex_dim && i < 5; ++i) s.vertices[i] = simplex_vertices[i];
        return s;
    }
};

#ifdef FTK_HAVE_MPI
/// Create / commit an MPI datatype for MpiSimplexLabel.  Caller must MPI_Type_free.
inline MPI_Datatype mpi_type_simplex_label() {
    MpiSimplexLabel dummy;
    MPI_Datatype dtype;
    int blocklen[5]    = {5, 1, 1, 1, 1};
    MPI_Aint disp[5];
    MPI_Datatype types[5] = {MPI_UINT64_T, MPI_INT, MPI_UINT64_T, MPI_UINT64_T, MPI_INT};
    MPI_Aint base;
    MPI_Get_address(&dummy, &base);
    MPI_Get_address(&dummy.simplex_vertices, &disp[0]);
    MPI_Get_address(&dummy.simplex_dim,      &disp[1]);
    MPI_Get_address(&dummy.local_label,      &disp[2]);
    MPI_Get_address(&dummy.global_id,        &disp[3]);
    MPI_Get_address(&dummy.owner_rank,       &disp[4]);
    for (int i = 0; i < 5; ++i) disp[i] -= base;
    MPI_Type_create_struct(5, blocklen, disp, types, &dtype);
    MPI_Type_commit(&dtype);
    return dtype;
}
#endif

// ---------------------------------------------------------------------------
//  Boundary / ghost-cell bookkeeping (MPI-agnostic)
// ---------------------------------------------------------------------------

/// Describes which simplices sit on a partition boundary and which ranks
/// share them.  Built locally without MPI by comparing ghost vs owned sets.
struct BoundaryInfo {
    // Simplices owned by this partition that touch the ghost layer
    std::vector<Simplex> boundary_simplices;
    // For each boundary simplex, the set of neighbor ranks that also own it
    // (single-node simulation stores partition indices instead of MPI ranks)
    std::map<uint64_t /* simplex hash */, std::set<int>> simplex_to_neighbors;

    size_t size() const { return boundary_simplices.size(); }
    bool empty() const { return boundary_simplices.empty(); }
};

/// One layer of ghost simplices around a partition.  Ghost simplices are
/// copies of simplices from neighboring partitions that share at least one
/// vertex with the local partition.  Used for stitching across boundaries.
struct GhostLayer {
    std::vector<Simplex> ghost_simplices;
    // Map ghost simplex hash -> originating partition rank
    std::unordered_map<uint64_t, int> ghost_owner;

    size_t size() const { return ghost_simplices.size(); }
};

// ---------------------------------------------------------------------------
//  DistributedUnionFind -- local UF + cross-partition edges
// ---------------------------------------------------------------------------

/**
 * @brief Distributed union-find (arXiv:2003.02351, Alg. 1-2)
 *
 * Each rank maintains a local UnionFind over its owned active simplices.
 * Cross-partition connectivity is represented as a bipartite edge list
 * between local labels and remote labels.  The `propagate()` routine
 * performs the async min-label propagation: ranks exchange the current
 * best label for each shared simplex and retain the minimum.
 *
 * Single-node simulation path: `add_cross_edge()` + `resolve_cross_edges()`
 * emulates the same convergence without MPI.
 */
template <typename IDType = uint64_t>
class DistributedUnionFind {
public:
    // -- local union-find --
    IDType add() {
        IDType id = parent_.size();
        parent_.push_back(id);
        rank_.push_back(0);
        return id;
    }

    IDType find(IDType x) {
        // Path compression (iterative to avoid deep recursion)
        IDType root = x;
        while (parent_[root] != root) root = parent_[root];
        while (parent_[x] != x) { IDType nxt = parent_[x]; parent_[x] = root; x = nxt; }
        return root;
    }

    void unite(IDType a, IDType b) {
        a = find(a); b = find(b);
        if (a == b) return;
        // Union by rank, tie-break by smaller root for deterministic minima
        if (rank_[a] < rank_[b]) std::swap(a, b);
        else if (rank_[a] == rank_[b] && b < a) std::swap(a, b);
        parent_[b] = a;
        if (rank_[a] == rank_[b]) ++rank_[a];
    }

    size_t size() const { return parent_.size(); }
    void clear() { parent_.clear(); rank_.clear(); cross_edges_.clear(); }

    // -- cross-partition edges (for single-node simulation & MPI round) --
    struct CrossEdge {
        IDType local_id;      // local component id (pre-find)
        uint64_t remote_gid;  // hash of the shared simplex (global id)
        IDType remote_label;  // label advertised by neighbor
        int    neighbor_rank;
    };

    void add_cross_edge(IDType local_id, uint64_t remote_gid,
                        IDType remote_label, int neighbor_rank) {
        cross_edges_.push_back({local_id, remote_gid, remote_label, neighbor_rank});
    }

    const std::vector<CrossEdge>& cross_edges() const { return cross_edges_; }
    void clear_cross_edges() { cross_edges_.clear(); }

    /**
     * @brief Resolve cross-partition labels by min-propagation.
     *
     * Groups cross-edges by global simplex id; for each group computes the
     * minimum label across all partitions that share the simplex, then
     * unites all local members to that minimum (represented as an extra
     * canonical node if needed).  Returns number of unions performed.
     *
     * In the MPI path this is called iteratively after each exchange round
     * until no label changes (see `propagate_mpi()` below).
     */
    size_t resolve_cross_edges() {
        if (cross_edges_.empty()) return 0;

        // Group by global simplex hash
        std::map<uint64_t, std::vector<CrossEdge*>> groups;
        for (auto& e : cross_edges_) groups[e.remote_gid].push_back(&e);

        size_t n_unions = 0;
        for (auto& [gid, edges] : groups) {
            // Find global minimum label for this shared simplex
            IDType gmin = edges[0]->local_id;
            // Need actual roots for comparison
            for (auto* e : edges) {
                IDType r = find(e->local_id);
                if (r < gmin) gmin = r;
                if (e->remote_label < gmin) gmin = e->remote_label;
            }
            // Unite all members to gmin
            for (auto* e : edges) {
                IDType r = find(e->local_id);
                if (r != gmin) {
                    // Ensure gmin exists as a node (expand if remote label beyond local range)
                    while (gmin >= parent_.size()) add();
                    unite(r, gmin);
                    ++n_unions;
                }
            }
        }
        return n_unions;
    }

    /**
     * @brief Remap labels to contiguous global ids after convergence.
     * @return map from old root -> new compact id [0..n_components)
     */
    std::map<IDType, IDType> compact() {
        std::map<IDType, IDType> root_to_compact;
        IDType next = 0;
        for (size_t i = 0; i < parent_.size(); ++i) {
            IDType r = find((IDType)i);
            if (!root_to_compact.count(r)) root_to_compact[r] = next++;
        }
        return root_to_compact;
    }

    // Debug
    size_t count_roots() {
        std::set<IDType> roots;
        for (size_t i = 0; i < parent_.size(); ++i) roots.insert(find((IDType)i));
        return roots.size();
    }

#ifdef FTK_HAVE_MPI
    /**
     * @brief MPI label-propagation round (arXiv:2003.02351 Sec. 3.2)
     *
     * Each rank sends MpiSimplexLabel for its boundary simplices to
     * neighbors, receives neighbors' labels, and performs unite() on
     * matching global ids.  Uses non-blocking Isend/Irecv for asynchrony.
     * Returns true if any label changed (need another round).
     *
     * @param boundary   locally-owned boundary simplices
     * @param ghost      ghost simplices from neighbors
     * @param local_labels map simplex hash -> local root label
     * @param comm       MPI communicator
     */
    bool propagate_mpi(const BoundaryInfo& boundary,
                       const GhostLayer& ghost,
                       const std::unordered_map<uint64_t, IDType>& local_labels,
                       MPI_Comm comm = MPI_COMM_WORLD) {
        int rank, n_ranks;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &n_ranks);
        if (n_ranks == 1) return false;

        // Collect neighbor ranks from boundary info
        std::set<int> neighbors;
        for (auto& [h, ranks] : boundary.simplex_to_neighbors) {
            for (int r : ranks) neighbors.insert(r);
        }
        if (neighbors.empty()) return false;

        // MPI datatype for MpiSimplexLabel
        MPI_Datatype dtype = mpi_type_simplex_label();

        // Phase 1: exchange label counts with each neighbor
        std::map<int, int> send_count, recv_count;
        for (int nbr : neighbors) {
            int my_count = 0;
            for (auto& s : boundary.boundary_simplices) {
                auto h = MpiSimplexLabel::hash_simplex(s);
                auto it = boundary.simplex_to_neighbors.find(h);
                if (it != boundary.simplex_to_neighbors.end() && it->second.count(nbr)) {
                    my_count++;
                }
            }
            send_count[nbr] = my_count;
            MPI_Sendrecv(&my_count, 1, MPI_INT, nbr, 0,
                         &recv_count[nbr], 1, MPI_INT, nbr, 0,
                         comm, MPI_STATUS_IGNORE);
        }

        // Phase 2: non-blocking label exchange with each neighbor
        size_t n_nbrs = neighbors.size();
        std::vector<MPI_Request> reqs(2 * n_nbrs);
        std::vector<std::vector<MpiSimplexLabel>> send_bufs(n_nbrs);
        std::vector<std::vector<MpiSimplexLabel>> recv_bufs(n_nbrs);

        size_t i = 0;
        for (int nbr : neighbors) {
            // Build send buffer: labels for boundary simplices shared with this neighbor
            auto& sbuf = send_bufs[i];
            for (auto& s : boundary.boundary_simplices) {
                auto h = MpiSimplexLabel::hash_simplex(s);
                auto it = boundary.simplex_to_neighbors.find(h);
                if (it != boundary.simplex_to_neighbors.end() && it->second.count(nbr)) {
                    auto lit = local_labels.find(h);
                    uint64_t label = (lit != local_labels.end()) ? lit->second : 0;
                    sbuf.push_back(MpiSimplexLabel::from_simplex(s, label, rank));
                }
            }
            // Post recv buffer
            auto& rbuf = recv_bufs[i];
            rbuf.resize(recv_count[nbr]);

            MPI_Isend(sbuf.data(), send_count[nbr], dtype, nbr, 0, comm, &reqs[2*i]);
            MPI_Irecv(rbuf.data(), recv_count[nbr], dtype, nbr, 0, comm, &reqs[2*i+1]);
            ++i;
        }

        MPI_Waitall(reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);
        MPI_Type_free(&dtype);

        // Process received labels: unite matching global ids
        bool changed = false;
        i = 0;
        for (int nbr : neighbors) {
            auto& rbuf = recv_bufs[i++];
            for (auto& msg : rbuf) {
                uint64_t gid = msg.global_id;
                auto lit = local_labels.find(gid);
                if (lit == local_labels.end()) continue;
                IDType my_root = find(lit->second);
                // Ensure remote label exists in our UF space
                IDType remote_root = msg.local_label;
                while (remote_root >= (IDType)parent_.size()) add();
                remote_root = find(remote_root);
                if (my_root != remote_root) {
                    unite(my_root, remote_root);
                    changed = true;
                }
            }
        }

        // Check convergence across all ranks via MPI_Allreduce
        int changed_int = changed ? 1 : 0;
        int global_changed = 0;
        MPI_Allreduce(&changed_int, &global_changed, 1, MPI_INT, MPI_MAX, comm);

        return global_changed != 0;
    }
#endif

private:
    std::vector<IDType> parent_;
    std::vector<int>    rank_;
    std::vector<CrossEdge> cross_edges_;
};

// ---------------------------------------------------------------------------
//  Reconciliation result (shared between MPI and single-node paths)
// ---------------------------------------------------------------------------

struct ReconciliationResult {
    size_t n_local_components_before = 0;
    size_t n_cross_edges = 0;
    size_t n_unions_cross = 0;
    size_t n_global_components = 0;
    bool   converged = false;
    int    n_rounds = 0;
};

} // namespace distributed
} // namespace ftk2
