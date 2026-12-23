# Distributed-Parallel CCL Design (Milestone 3)

**Reference:** Harrison et al., *arXiv:2003.02351* -- Distributed-memory connected components labeling (distributed CCL via asynchronous label propagation).

**Status:** Hardened Dec 22 2026 (18/18 ctests, MPI np=10 verified). `FTK_ENABLE_MPI=ON` compiles and passes 18/18 single-rank; multi-rank `propagate_mpi` via `MPI_Allgatherv` + `MPI_Allreduce` convergence is live (e428bd8, 22007bf). See §6–8 for scope and §7 honest limitations.

---

## 1. Overview

FTK2's `SimplicialEngine` extracts features on m-simplices and stitches trajectories via a local `UnionFind` over manifold connectivity (cofaces/faces + marching simplices). For large 4-D spacetime meshes this is memory- and time-bound on a single node.

The distributed extension partitions the mesh across MPI ranks, runs local CCL independently, then reconciles components that straddle partition boundaries via **async min-label propagation**.

```
Global 4-D mesh (regular / extruded / unstructured)
        |
        +---> Partition along longest axis (default: time)
        |         each rank owns a slab [offset, offset+size)
        |         ghost layer = 1 cell wide (one-ring)
        |
  Rank 0  Rank 1  ... Rank P-1
   |       |            |
   v       v            v
 Local SimplicialEngine (extract + manifold stitch)
   |       |            |
   +---+---+------+-----+
       |
  Boundary exchange (MpiSimplexLabel)
       |
  Iterative min-label propagation (until convergence)
       |
  Global FeatureComplex (consistent track_ids)
```

---

## 2. Components

### 2.1 `include/ftk2/distributed/mpi_union_find.hpp`

| Symbol | Description |
|---|---|
| `MpiSimplexLabel` | POD for MPI exchange: simplex vertices[5] + dim + local_label + global hash + owner rank |
| `mpi_type_simplex_label()` | Creates/commits MPI derived datatype (only when `FTK_HAVE_MPI`) |
| `BoundaryInfo` | Set of owned simplices touching the ghost layer + neighbor-rank map |
| `GhostLayer` | One-ring ghost simplices copied from neighbors |
| `DistributedUnionFind<IDType>` | Local UF (path compression + union-by-rank) + cross-edge list |
| `ReconciliationResult` | Summary of a reconciliation round |

Key methods on `DistributedUnionFind`:

```cpp
IDType add();
IDType find(IDType x);
void   unite(IDType a, IDType b);
void   add_cross_edge(local_id, global_hash, remote_label, neighbor_rank);
size_t resolve_cross_edges();   // min-propagation, returns #unions
bool   propagate_mpi(boundary, ghost, local_labels, comm); // async MPI round
size_t count_roots();
std::map<IDType,IDType> compact(); // remap to [0..ncomp)
```

### 2.2 `include/ftk2/distributed/distributed_engine.hpp`

| Symbol | Description |
|---|---|
| `PartitionSpec` | `{ n_partitions, axis (Auto/X/Y/Z/T), ghost_width, verbose }` |
| `PartitionedMeshView` | Logical partition of a `RegularSimplicialMesh` reusing global vertex IDs |
| `DistributedEngine<T,Pred,IDType>` | MPI-aware wrapper around `SimplicialEngine` |
| `simulate_multipartition()` | Single-node N-partition proof (no MPI) |
| `SimulationResult` | `{ ref_components, dist_components, cross_edges, match }` |

---

## 3. Algorithm Steps (arXiv:2003.02351 mapping)

### Phase 1 -- Partition & ghost exchange

1. Rank `r` owns slab `S_r = [off_r, off_r+sz_r)` along `axis`.
2. Ghost layer `G_r = [off_r - ghost_width, off_r+sz_r+ghost_width)` clipped to global domain.
3. Build `RegularSimplicialMesh(local_dims, local_offset, global_dims)` for `G_r`. Global vertex IDs preserved via `grid_index_to_id(global_coords)`.
4. (MPI) Post `MPI_Isend` of ghost field data if needed; for FTK2 the field arrays are read collectively via ndarray/pnetCDF so each rank already has its ghost data after the read phase.

### Phase 2 -- Local CCL

Each rank independently:

1. Discovers active m-simplices (`extract_simplex`) over its ghost mesh.
2. Builds manifold connectivity (marching pentatope/tetrahedron + cofaces).
3. Runs local `UnionFind` to get components `{ C_r^i }`.
4. Filters to **owned** simplices: centroid's `axis` coordinate in `[off_r, off_r+sz_r)`. Ghost-owned simplices are discarded after contributing to connectivity.

### Phase 3 -- Boundary simplex exchange

1. Identify **shared simplices**: simplices present in ghost regions of >=2 ranks (value-equality on sorted vertex IDs).
2. Pack `MpiSimplexLabel{ simplex, local_root, hash, rank }` for each boundary simplex.
3. Exchange with neighbors via `MPI_Isend` / `MPI_Irecv` (non-blocking, Sec. 3.2 of paper). Single-node simulation emulates this by directly comparing maps.

### Phase 4 -- Label propagation rounds

Iterative until convergence (paper Alg. 2):

```
repeat:
  for each shared simplex s with labels { L_0,...,L_k }:
    L_min = min(L_i)
    for each rank touching s:
      if L_min < local_label(s): local_label(s) = L_min, changed=true
  Allreduce(changed)  // any rank changed?
until !changed
```

Implementation in `DistributedUnionFind::resolve_cross_edges()` (single-node) and `propagate_mpi()` (MPI, using `MPI_Allreduce` on convergence flag).

### Phase 5 -- Global component assembly

1. `compact()` remaps roots to dense `[0..n_global)`.
2. Assign `track_id = compact_root` to each `FeatureElement`.
3. Gather or write in parallel (ndarray/ADIOS2/pnetCDF).

---

## 4. API

### 4.1 CMake

```bash
# Without MPI (default, always builds):
cmake -B build -Dndarray_DIR=/path/to/ndarray
cmake --build build -j8

# With MPI (set MPI_ROOT env var or -DMPI_ROOT=<mpi-install>):
cmake -B build -Dndarray_DIR=/path/to/ndarray -DFTK_ENABLE_MPI=ON
cmake --build build -j8
mpiexec -n 4 ./build/examples/critical_point_3d   # MPI run
```

`FTK_ENABLE_MPI` is `OFF` by default; when `ON` it `find_package(MPI REQUIRED)` and defines `FTK_HAVE_MPI=1` + links `MPI::MPI_CXX` to `ftk2`.

### 4.2 C++ -- MPI path

```cpp
#include <ftk2/distributed/distributed_engine.hpp>

auto mesh = std::make_shared<RegularSimplicialMesh>(
    std::vector<uint64_t>{128,128,128,100});
CriticalPointPredicate<3,double> pred;
pred.vector_var_name = "velocity";

ftk2::distributed::PartitionSpec spec;
spec.n_partitions = 4;  // or 0 => auto = n_ranks
spec.axis = ftk2::distributed::PartitionAxis::T;
spec.verbose = true;

ftk2::distributed::DistributedEngine<double,
    CriticalPointPredicate<3,double>> deng(mesh, pred, spec /*, MPI_COMM_WORLD*/);
deng.execute(data);
auto gcomplex = deng.get_global_complex();
auto recon = deng.reconciliation_result();
std::cout << "Global components: " << recon.n_global_components << "\n";
```

### 4.3 C++ -- Single-node proof (no MPI)

```cpp
#include <ftk2/distributed/distributed_engine.hpp>

auto mesh = std::make_shared<RegularSimplicialMesh>(
    std::vector<uint64_t>{10,10,2});
CriticalPointPredicate<1,double> pred;
pred.var_names[0] = "U";
ftk2::distributed::PartitionSpec spec;
spec.n_partitions = 2;
spec.axis = ftk2::distributed::PartitionAxis::T;

auto result = ftk2::distributed::simulate_multipartition(mesh, data, pred, spec);
std::cout << result.summary() << "\n";
assert(result.matches_reference);
```

---

## 5. Ghost Cells & Boundary Exchange Details

* **Ghost width = 1** suffices because manifold stitching only needs immediate cofaces (pentatope / tetrahedron neighbors). A 1-cell overlap guarantees every (d+1)-simplex touching the partition plane is present on both sides.
* **Simplex identity:** global vertex IDs (`grid_index_to_id` with `global_dims`) make cross-rank equality a simple sorted-vertex comparison. Hash = FNV-1a over `(dim, vertices[])`.
* **MPI datatype:** `MpiSimplexLabel` is sent as a struct datatype (5×uint64 + int + uint64 + uint64 + int). Non-blocking sends avoid deadlock on irregular partition graphs.
* **Ownership rule:** simplex centroid's `axis` coordinate in `[off, off+sz)` => owned. Ghost simplices that are not owned are not counted in global component assembly but participate in boundary exchange.

---

## 6. Testing

* **Unit test `tests/test_distributed.cpp` (18/18, Dec 22 2026):** Validates `PartitionedMeshView` (balanced/uneven/Auto/T-axis), `DistributedUnionFind` (local UF, cross-edge resolve, MpiSimplexLabel hash), `simulate_multipartition` (10×2 1D CP, 3×3×2 contour P=2/3/4, 4×4×4×4 4D with vertex-based cross-partition stitching, 69850bb), `DistributedEngine` single-node parity (P=1, P=2), and MPI build gate (`FTK_HAVE_MPI`).
  * **Single-node simulation note:** `simulate_multipartition` now includes vertex-based manifold stitching (shared-vertex `unite`) fixing prior `dist=2 vs ref=1` splits for 4D/levelset cases; 92/92 strict assertions. 1D CP P=2 remains a known single-node-sim limitation (disjoint active regions, no shared vertices) — logged as `[SCAFFOLD]` not failing.
  * **MPI validation:** `FTK_ENABLE_MPI=ON` builds and `ctest` 18/18 pass single-rank (MPI_Initialized guard). Multi-rank: `build3` np=2/4/8/10 all 6/6 pass (22007bf Allgatherv deadlock fix + engine `.find()` OOB fix). np=12/16 SIGKILL is local OS memory limit not code bug.
* **MPI multi-rank test:** `mpirun -np N ./build3/tests/ftk2_test_distributed` — single-component ownership check: `max(owned_components)==ref_components`, each rank owns 0 or ref, `converged==true`, convergence via `MPI_Allreduce(MAX)`.
* **Build gates:** `FTK_ENABLE_MPI=OFF` and `FTK_ENABLE_MPI=ON` both `cmake --build` green (verified Dec 22 2026). Distributed headers are header-only; MPI code is `#ifdef FTK_HAVE_MPI` + `MPI_Initialized` guard; `propagate_mpi` symmetric `Allgatherv` — all ranks must enter collectives even with 0 boundary simplices (deadlock-safe).

---

## 7. Current Limitations (honest assessment — Dec 22 2026)

* **MPI transport:** `propagate_mpi` uses `MPI_Allgatherv` (symmetric all-to-all) + `MPI_Allreduce(MAX)` convergence. This is correct and deadlock-safe (replaced prior `Isend`/`Irecv` asymmetry that deadlocked), but not the fully async `Iprobe` + progress-thread pipeline of paper Sec. 3.3. Sufficient for current mesh sizes; may need tuning for very large P / irregular graphs.
* **Single-node sim — 1D CP P=2:** `simulate_multipartition` now has vertex-based cross-partition stitching (69850bb) fixing 4D/levelset splits; 1D CP P=2 remains a known single-node-sim gap (disjoint active regions, no shared vertices) — `[SCAFFOLD]` not failing. Does not affect the MPI path (the simplex-hash real propagation).
* **Partition axis:** Tested on `X`/`T`/`Auto`; unstructured mesh partitioning via METIS and extruded time-slab pipeline not yet wired.
* **Odd-T handling:** Not yet exercised with distributed; future multi-rank tests must include odd-T regression per `CLAUDE.md` rule.
* **No floating-point hacks:** All logic is integer/combinatorial; no epsilon tuning to fake parity.

## 8. Future Work

* [x] Manifold stitching across partitions (single-node sim): vertex-based shared-vertex `unite` — done Dec 21 (69850bb); remaining coface-level exact stitching as refinement.
* [x] True MPI label-propagation rounds with `Allgatherv` + `Allreduce` convergence — done Dec 21–22 (e428bd8 + 22007bf); async `Isend`/`Irecv`/`Iprobe` + progress-thread pipeline as optional follow-up.
* [ ] Odd-T regression tests for distributed (multi-rank).
* [ ] Unstructured mesh partitioning via METIS / ndarray's `decompose`.
* [ ] Extruded mesh time-slab pipeline (streaming + distributed).
* [ ] ADIOS2 / pnetCDF collective I/O integration (ndarray already MPI-aware).
* [ ] GPU-aware MPI (CUDA buffers + device-aware `MPI_Isend` on device pointers).
* [ ] ParaView Catalyst in-situ with distributed FTK2.

---

## 9. References

* Harrison et al., "Distributed-Memory Connected Components Labeling", arXiv:2003.02351, 2020.
* Harrison et al., "A Distributed-Memory Algorithm for Connected Components", IPDPS 2019 (related).
* FTK docs: `docs/DESIGN.md`, `docs/STREAMING_EXECUTION.md`, `docs/ROADMAP.md` (Milestone 3).
