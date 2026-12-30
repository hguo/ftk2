#pragma once

#include <ftk2/core/mesh.hpp>

namespace ftk2 {

// ── GPU portability abstraction (Kokkos-style single-source stub) ──────────
// Provides a unified annotation layer so the same source compiles to
// CUDA (__CUDACC__), HIP (__HIPCC__), SYCL (SYCL_LANGUAGE_VERSION), or
// plain host.  No Kokkos runtime dependency — this is a header-only shim
// that maps FTK_* macros to the appropriate backend attributes.
//
//   FTK_DEVICE  — device-callable (maps to __device__ / SYCL device)
//   FTK_HOST    — host-callable
//   FTK_HOST_DEVICE — both
//   FTK_LAMBDA  — capture lambda for parallel dispatch
//   FTK_EXEC_SPACE — execution space tag (cuda/hip/sycl/host)
//   FTK_VIEW(T) — device-accessible view (raw pointer on CUDA/HIP, accessor on SYCL)
//
// Backend selection is automatic via compiler predefined macros.  To force
// host-only build, define FTK_FORCE_HOST.

#if defined(FTK_FORCE_HOST)
#  define FTK_BACKEND_HOST 1
#elif defined(__CUDACC__)
#  define FTK_BACKEND_CUDA 1
#elif defined(__HIPCC__)
#  define FTK_BACKEND_HIP 1
#elif defined(SYCL_LANGUAGE_VERSION)
#  define FTK_BACKEND_SYCL 1
#else
#  define FTK_BACKEND_HOST 1
#endif

#if FTK_BACKEND_CUDA
#  define FTK_DEVICE __device__
#  define FTK_HOST __host__
#  define FTK_HOST_DEVICE __host__ __device__
#  define FTK_LAMBDA [=] __device__
#  define FTK_GLOBAL __global__
#  define FTK_CONSTANT __constant__
#  define FTK_SHARED __shared__
#  define FTK_EXEC_SPACE cuda
#  define FTK_VIEW(T) T*
#  define FTK_BARRIER() __syncthreads()
#  define FTK_WARP_BARRIER() __syncwarp()
#elif FTK_BACKEND_HIP
#  define FTK_DEVICE __device__
#  define FTK_HOST __host__
#  define FTK_HOST_DEVICE __host__ __device__
#  define FTK_LAMBDA [=] __device__
#  define FTK_GLOBAL __global__
#  define FTK_CONSTANT __constant__
#  define FTK_SHARED __shared__
#  define FTK_EXEC_SPACE hip
#  define FTK_VIEW(T) T*
#  define FTK_BARRIER() __syncthreads()
#  define FTK_WARP_BARRIER() __syncwarp()
#elif FTK_BACKEND_SYCL
#  include <sycl/sycl.hpp>
#  define FTK_DEVICE
#  define FTK_HOST
#  define FTK_HOST_DEVICE
#  define FTK_LAMBDA [=]
#  define FTK_GLOBAL
#  define FTK_CONSTANT const
#  define FTK_SHARED /* use sycl::local_accessor */
#  define FTK_EXEC_SPACE sycl
#  define FTK_VIEW(T) sycl::accessor<T,1,sycl::access::mode::read_write>
#  define FTK_BARRIER() item.barrier(sycl::access::fence_space::local_space)
#  define FTK_WARP_BARRIER() sycl::group_barrier(item.get_group())
#else
#  define FTK_DEVICE
#  define FTK_HOST
#  define FTK_HOST_DEVICE
#  define FTK_LAMBDA [=]
#  define FTK_GLOBAL
#  define FTK_CONSTANT const
#  define FTK_SHARED
#  define FTK_EXEC_SPACE host
#  define FTK_VIEW(T) T*
#  define FTK_BARRIER() (void)0
#  define FTK_WARP_BARRIER() (void)0
#endif

// ── Portable execution policy descriptors ──────────────────────────────────
// Mimic Kokkos::RangePolicy / TeamPolicy enough for our two kernels.
// On CUDA/HIP they lower to <<<grid,block>>> launch bounds; on SYCL to
// parallel_for(nd_range); on host to sequential loop.

struct ExecSpace {
#if FTK_BACKEND_CUDA
  static constexpr const char* name = "CUDA";
#elif FTK_BACKEND_HIP
  static constexpr const char* name = "HIP";
#elif FTK_BACKEND_SYCL
  static constexpr const char* name = "SYCL";
#else
  static constexpr const char* name = "HOST";
#endif
};

struct RangePolicy {
  uint64_t begin, end;
  RangePolicy(uint64_t b, uint64_t e) : begin(b), end(e) {}
  uint64_t size() const { return end - begin; }
};

struct TeamPolicy {
  uint64_t league_size; // number of teams (warps / work-groups)
  int team_size;        // threads per team (32 for warp)
  TeamPolicy(uint64_t ls, int ts = 32) : league_size(ls), team_size(ts) {}
};

// Portable parallel_for / parallel_reduce wrappers (host fallback loops).
// Device specialization provided in cuda_engine.hpp / sycl_engine.hpp.

template <typename Functor>
inline void parallel_for(const char* /*label*/, RangePolicy policy, Functor f) {
  for (uint64_t i = policy.begin; i < policy.end; ++i) f(i);
}

template <typename Functor>
inline void parallel_for(const char* /*label*/, TeamPolicy policy, Functor f) {
  for (uint64_t t = 0; t < policy.league_size; ++t)
    for (int r = 0; r < policy.team_size; ++r) f(t, r);
}

// ── Lightweight device mesh types ─────────────────────────────────────────
// These are POD and usable from any backend via FTK_HOST_DEVICE.

/**
 * @brief Lightweight, POD-compatible regular mesh for device kernels.
 * Portable across CUDA / HIP / SYCL via FTK_HOST_DEVICE.
 */
struct RegularSimplicialMeshDevice {
    uint64_t local_dims[4];
    uint64_t offset[4];
    uint64_t global_dims[4];
    int ndims;

    FTK_HOST_DEVICE void id_to_coords(uint64_t id, uint64_t coords[4]) const {
        coords[0] = 0; coords[1] = 0; coords[2] = 0; coords[3] = 0;
        for (int i = 0; i < ndims; ++i) { coords[i] = id % global_dims[i]; id /= global_dims[i]; }
    }

    FTK_HOST_DEVICE uint64_t coords_to_id(const uint64_t coords[4]) const {
        uint64_t id = 0; uint64_t multiplier = 1;
        for (int i = 0; i < ndims; ++i) { id += coords[i] * multiplier; multiplier *= global_dims[i]; }
        return id;
    }

    FTK_HOST_DEVICE uint64_t get_num_vertices() const {
        uint64_t n = 1; for (int i = 0; i < ndims; ++i) n *= local_dims[i]; return n;
    }

    FTK_HOST_DEVICE void get_vertex_coords_local(uint64_t index, uint64_t coords[4]) const {
        for (int i = 0; i < ndims; ++i) { coords[i] = index % local_dims[i]; index /= local_dims[i]; }
    }

    FTK_HOST_DEVICE uint64_t get_num_hypercubes() const {
        uint64_t n = 1;
        for (int i = 0; i < ndims; ++i) n *= (local_dims[i] - 1);
        return n;
    }

    FTK_HOST_DEVICE bool is_hypercube_base(const uint64_t coords[4]) const {
        for (int i = 0; i < ndims; ++i) if (coords[i] >= local_dims[i] - 1) return false;
        return true;
    }

    FTK_HOST_DEVICE uint64_t hypercube_coords_to_idx(const uint64_t coords[4]) const {
        uint64_t idx = 0; uint64_t multiplier = 1;
        for (int i = 0; i < ndims; ++i) { idx += coords[i] * multiplier; multiplier *= (local_dims[i] - 1); }
        return idx;
    }

    FTK_HOST_DEVICE void get_d_simplex(uint64_t hc_index, int p_index, Simplex& s) const {
        s.dimension = ndims;
        uint64_t base[4]; uint64_t temp_idx = hc_index;
        for (int i = 0; i < ndims; ++i) { base[i] = temp_idx % (local_dims[i] - 1) + offset[i]; temp_idx /= (local_dims[i] - 1); }
        
        int p[4]; int available[4] = {0, 1, 2, 3}; int fact[5] = {1, 1, 2, 6, 24};
        int n = p_index;
        for (int i = 0; i < ndims; ++i) { int idx = n / fact[ndims - 1 - i]; p[i] = available[idx]; for (int j = idx; j < 3; ++j) available[j] = available[j + 1]; n %= fact[ndims - 1 - i]; }

        uint64_t curr[4]; for (int i = 0; i < ndims; ++i) curr[i] = base[i];
        s.vertices[0] = coords_to_id(curr);
        for (int i = 0; i < ndims; ++i) { curr[p[i]]++; s.vertices[i + 1] = coords_to_id(curr); }
        s.sort_vertices();
    }

    // Portable helper: write all vertex IDs of hypercube's corners into out[2^ndims]
    FTK_HOST_DEVICE void get_hypercube_corners(uint64_t hc_index, uint64_t* out) const {
        uint64_t base[4] = {0}; uint64_t tmp = hc_index;
        for (int k = 0; k < ndims; ++k) { base[k] = tmp % (local_dims[k]-1) + offset[k]; tmp /= (local_dims[k]-1); }
        int n_corners = 1 << ndims;
        for (int c = 0; c < n_corners; ++c) {
            uint64_t coords[4] = {0};
            for (int k = 0; k < ndims; ++k) coords[k] = base[k] + ((c>>k)&1);
            out[c] = coords_to_id(coords);
        }
    }
};

/**
 * @brief Lightweight, POD-compatible unstructured mesh for device kernels.
 */
struct UnstructuredSimplicialMeshDevice {
    const Simplex* simplices[4]; 
    uint64_t n_simplices[4];
    int spatial_dim;
    int cell_dim;

    FTK_HOST_DEVICE uint64_t get_num_vertices() const { return n_simplices[0]; }
    FTK_HOST_DEVICE uint64_t get_num_simplices(int k) const { return (k >= 0 && k <= cell_dim) ? n_simplices[k] : 0; }
    FTK_HOST_DEVICE const Simplex& get_simplex(int k, uint64_t idx) const { return simplices[k][idx]; }
    FTK_HOST_DEVICE int get_total_dimension() const { return cell_dim; }

    FTK_HOST_DEVICE void id_to_coords(uint64_t id, uint64_t coords[4]) const {
        coords[0] = id; coords[1] = 0; coords[2] = 0; coords[3] = 0;
    }
    FTK_HOST_DEVICE uint64_t coords_to_id(const uint64_t coords[4]) const {
        return coords[0];
    }
};

/**
 * @brief Lightweight representation of an extruded mesh on device.
 */
struct ExtrudedSimplicialMeshDevice {
    UnstructuredSimplicialMeshDevice base_mesh;
    uint64_t n_layers;
    uint64_t n_spatial_verts;

    FTK_HOST_DEVICE uint64_t get_num_vertices() const { return n_spatial_verts * (n_layers + 1); }
    FTK_HOST_DEVICE int get_total_dimension() const { return base_mesh.cell_dim + 1; }
    FTK_HOST_DEVICE void id_to_coords(uint64_t id, uint64_t coords[4]) const {
        coords[0] = id; coords[1] = 0; coords[2] = 0; coords[3] = 0;
    }
    FTK_HOST_DEVICE uint64_t coords_to_id(const uint64_t coords[4]) const {
        return coords[0];
    }
};

/**
 * @brief Helper to encode a simplex into a unique ID on device.
 * Portable — uses FTK_HOST_DEVICE instead of __device__.
 */
template <typename DeviceMesh>
FTK_HOST_DEVICE
inline uint64_t encode_simplex_id(const Simplex& s, const DeviceMesh& mesh) {
    uint64_t v_min = s.vertices[0];
    for (int i = 1; i <= s.dimension; ++i) if (s.vertices[i] < v_min) v_min = s.vertices[i];
    
    uint64_t c_min[4] = {0}; mesh.id_to_coords(v_min, c_min);
    uint64_t combined_mask = 0;
    for (int i = 0; i <= s.dimension; ++i) {
        if (s.vertices[i] == v_min) continue;
        uint64_t ci[4] = {0}; mesh.id_to_coords(s.vertices[i], ci);
        uint64_t mask = 0;
        for (int k = 0; k < 4; ++k) if (ci[k] > c_min[k]) mask |= (1 << k);
        combined_mask = (combined_mask << 4) | (mask & 0xF);
    }
    return (v_min << 24) | (combined_mask & 0xFFFFFF);
}

} // namespace ftk2
