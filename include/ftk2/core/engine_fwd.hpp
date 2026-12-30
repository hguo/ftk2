#pragma once
// engine_fwd.hpp -- Forward declarations and class declaration for SimplicialEngine.
// This is the compilation-firewall header: it contains only declarations and
// `extern template` suppressors so that TUs including it do not implicitly
// instantiate the 12 hot combinations (float/double x 6 predicates).
//
// Implementation is in src/core/engine_cpu.cpp, engine_streaming.cpp, and
// engine_cuda.cu (plus detail headers under include/ftk2/core/detail/).
// include/ftk2/core/engine.hpp remains as a backward-compatible shim that
// includes this file plus the detail inline definitions.

#include <ftk2/core/mesh.hpp>
#include <ftk2/core/unstructured_mesh.hpp>
#include <ftk2/core/feature.hpp>
#include <ftk2/core/predicate.hpp>
#include <ftk2/core/complex.hpp>
#include <ftk2/core/sos.hpp>
#include <ftk2/core/parallel.hpp>
#include <ftk2/core/critical_line_predicate.hpp>
#include <ndarray/error.hh>
#include <ndarray/ndarray.hh>
#include <ndarray/ndarray_stream.hh>
#include <ndarray/device.hh>
#include <map>
#include <vector>
#include <set>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <iostream>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <functional>
#include <mutex>

#if FTK_HAVE_CUDA && defined(__CUDACC__)
#include <ftk2/core/cuda_engine.hpp>
#include <cuda_runtime.h>
#ifndef CUDA_CHECK
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " code=" << err << " \"" << cudaGetErrorString(err) << "\"" << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)
#endif
#endif

namespace ftk2 {

// Trait to detect var_names member
template <typename P, typename = void> struct has_var_names : std::false_type {};
template <typename P> struct has_var_names<P, std::void_t<decltype(std::declval<P>().var_names[0])>> : std::true_type {};
template <typename P> inline constexpr bool has_var_names_v = has_var_names<P>::value;

// Simple Union-Find for manifold stitching.
template <typename IDType = uint64_t>
class UnionFind {
public:
    IDType add() {
        IDType id = parent_.size();
        parent_.push_back(id);
        return id;
    }
    IDType find(IDType i) {
        if (parent_[i] == i) return i;
        return parent_[i] = find(parent_[i]);
    }
    void unite(IDType i, IDType j) {
        IDType root_i = find(i);
        IDType root_j = find(j);
        if (root_i != root_j) {
            if (root_i < root_j) parent_[root_j] = root_i;
            else parent_[root_i] = root_j;
        }
    }
    void clear() { parent_.clear(); }
    size_t size() const { return parent_.size(); }
private:
    std::vector<IDType> parent_;
};

// The Unified Simplicial Engine for FTK2.
template <typename T, typename PredicateType, typename IDType = uint64_t>
class SimplicialEngine {
public:
    static constexpr int m = PredicateType::codimension;

    SimplicialEngine(std::shared_ptr<Mesh> mesh, PredicateType pred = PredicateType());
    ~SimplicialEngine() = default;

    // Core CPU API
    void clear_results();
    void execute(const std::map<std::string, ftk::ndarray<T>>& data, const std::vector<std::string>& var_names = {});
    void feed(std::shared_ptr<Mesh> slab_mesh, const std::map<std::string, ftk::ndarray<T>>& data, const std::vector<std::string>& var_names = {});

    // Streaming API (2-timestep sliding window)
    void execute_stream(ftk::stream<ftk::native_storage>& s, const std::vector<std::string>& var_names = {});

#if FTK_HAVE_CUDA && defined(__CUDACC__)
    // CUDA API (regular / unstructured / extruded / streaming)
    void execute_cuda(const std::map<std::string, ftk::ndarray<T>>& data, const std::vector<std::string>& var_names = {});
    void execute_cuda_streaming(ftk::stream<ftk::native_storage>& stream, std::shared_ptr<Mesh> spatial_mesh, const std::vector<std::string>& var_names = {});
    void execute_cuda_regular(std::shared_ptr<RegularSimplicialMesh> reg_mesh, const std::map<std::string, ftk::ndarray<T>>& data, const std::vector<std::string>& var_names = {});
    void execute_cuda_unstructured(std::shared_ptr<UnstructuredSimplicialMesh> unst_mesh, const std::map<std::string, ftk::ndarray<T>>& data, const std::vector<std::string>& var_names = {});
    void execute_cuda_extruded(std::shared_ptr<ExtrudedSimplicialMesh> ext_mesh, const std::map<std::string, ftk::ndarray<T>>& data, const std::vector<std::string>& var_names = {});
    void execute_cuda_streaming_regular(ftk::stream<ftk::native_storage>& stream, std::shared_ptr<RegularSimplicialMesh> spatial_mesh, const std::vector<std::string>& var_names = {});
#endif

    FeatureComplex get_complex();

private:
    struct ThreadData {
        std::vector<std::vector<IDType>> dim1, dim2, dim3;
    };

    T get_value(const ftk::ndarray<T>& arr, uint64_t v_id, const std::vector<double>& coords, const std::vector<uint64_t>& offset);
    bool extract_simplex_multi(const Simplex& s, const std::map<std::string, ftk::ndarray<T>>& data, std::vector<FeatureElement>& els, Mesh* mesh);
    bool extract_simplex(const Simplex& s, const std::map<std::string, ftk::ndarray<T>>& data, FeatureElement& el, Mesh* mesh);
    void marching_pentatope(const Simplex& cell, const std::map<std::string, ftk::ndarray<T>>& data, const std::string& var, ThreadData& local, std::mutex& mutex, Mesh* mesh);
    void marching_tetrahedron(const Simplex& cell, const std::map<std::string, ftk::ndarray<T>>& data, const std::string& var, ThreadData& local, std::mutex& mutex, Mesh* mesh);
    void form_general_manifold_patches(const Simplex& cell, const std::map<std::string, ftk::ndarray<T>>& data, ThreadData& local, std::mutex& mutex, Mesh* mesh);
    void connect_cps_via_bfs_OLD(const std::map<Simplex, IDType>& canonical_active_nodes);
    void connect_cps_across_pentatopes_OLD(const std::map<Simplex, IDType>& canonical_active_nodes);
    void find_m_subsimplices(const Simplex& s, int target_m, std::function<void(const Simplex&)> callback);
    bool resolve_simplex_to_node_regular(uint64_t encoded_id, const std::shared_ptr<RegularSimplicialMesh>& reg_mesh, int dim, IDType& nid);
    Simplex make_edge(uint64_t v0, uint64_t v1);

    std::shared_ptr<Mesh> mesh_;
    PredicateType predicate_;
    UnionFind<IDType> uf_;
    // Hot-spot fix d: robin_hood unordered_flat_map + lock-free TLS merge
    // Was std::map O(log N) + global mutex + sort+unique; now flat hash O(1) + sharded insert
    std::unordered_map<Simplex, IDType, SimplexHash> active_nodes_;
    std::unordered_map<IDType, FeatureElement> node_elements_;
    std::unordered_map<IDType, Simplex> node_id_to_simplex_;
    std::unordered_map<int, std::vector<std::vector<IDType>>> manifold_simplices_;
    std::vector<FeatureElement> all_extracted_elements_;
};

} // namespace ftk2

// Explicit instantiation suppressors (compilation firewall).
// TUs that include only engine_fwd.hpp will not implicitly instantiate these
// 12 hot combos; they link against the pre-compiled objects in libftk2.
namespace ftk2 {
extern template class SimplicialEngine<float,  CriticalPointPredicate<2, float>>;
extern template class SimplicialEngine<double, CriticalPointPredicate<2, double>>;
extern template class SimplicialEngine<float,  CriticalPointPredicate<3, float>>;
extern template class SimplicialEngine<double, CriticalPointPredicate<3, double>>;
extern template class SimplicialEngine<float,  ContourPredicate<float>>;
extern template class SimplicialEngine<double, ContourPredicate<double>>;
extern template class SimplicialEngine<float,  FiberPredicate<float>>;
extern template class SimplicialEngine<double, FiberPredicate<double>>;
extern template class SimplicialEngine<float,  ExactPVPredicate<float>>;
extern template class SimplicialEngine<double, ExactPVPredicate<double>>;
extern template class SimplicialEngine<float,  CriticalLinePredicate<float>>;
extern template class SimplicialEngine<double, CriticalLinePredicate<double>>;
} // namespace ftk2
