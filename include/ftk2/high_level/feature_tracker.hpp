#pragma once

#include <ftk2/high_level/tracking_config.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/predicate.hpp>
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/complex.hpp>
#include <ndarray/ndarray.hh>
#include <memory>
#include <string>
#include <functional>

namespace ftk2 {

/**
 * @brief Results from feature tracking
 */
class TrackingResults {
public:
    TrackingResults() = default;

    explicit TrackingResults(const FeatureComplex& complex)
        : complex_(complex) {}

    const FeatureComplex& get_complex() const {
        return complex_;
    }

    size_t num_vertices() const {
        return complex_.vertices.size();
    }

    std::shared_ptr<Mesh> get_complex_mesh_ptr_or_dummy(std::shared_ptr<Mesh> hint) const {
        if (hint) return hint;
        return std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{2, 2});
    }

private:
    FeatureComplex complex_;
};

/**
 * @brief Callback invoked after each slab completes in streaming execution.
 * @param slab_index  0-based index of completed slab (slab k = [t_k, t_{k+1}])
 * @param t0, t1      global timestep indices of the slab
 * @param n_vertices  feature count so far (best-effort, 0 if unavailable)
 * @param elapsed_ms  wall-clock time for this slab in milliseconds
 */
using StreamingProgressCallback = std::function<void(
    int slab_index, int t0, int t1, size_t n_vertices, long long elapsed_ms)>;

/**
 * @brief High-level feature tracker interface
 */
class FeatureTracker {
public:
    static std::unique_ptr<FeatureTracker> from_yaml(const std::string& yaml_path);
    static std::unique_ptr<FeatureTracker> create(const TrackingConfig& config);
    virtual ~FeatureTracker() = default;

    /** Execute tracking (auto-selects streaming if config requests it) */
    virtual TrackingResults execute() = 0;

    /** Streaming execution: 2 timesteps in memory, incremental stitching */
    virtual TrackingResults execute_streaming(
        StreamingProgressCallback progress_cb = nullptr,
        std::function<void(const FeatureComplex&)> checkpoint_cb = nullptr) = 0;

    virtual const TrackingConfig& get_config() const = 0;
    virtual std::string get_output_path() const = 0;

protected:
    FeatureTracker() = default;
};

/**
 * @brief Typed feature tracker implementation
 */
template <typename T>
class FeatureTrackerImpl : public FeatureTracker {
public:
    explicit FeatureTrackerImpl(const TrackingConfig& config)
        : config_(config) {}

    TrackingResults execute() override;

    TrackingResults execute_streaming(
        StreamingProgressCallback progress_cb = nullptr,
        std::function<void(const FeatureComplex&)> checkpoint_cb = nullptr) override;

    const TrackingConfig& get_config() const override {
        return config_;
    }

    std::string get_output_path() const override {
        return config_.output.trajectories;
    }

private:
    TrackingConfig config_;

    std::shared_ptr<Mesh> create_mesh();
    std::map<std::string, ftk::ndarray<T>> create_data();
    std::map<std::string, ftk::ndarray<T>> preprocess_data(
        const std::map<std::string, ftk::ndarray<T>>& raw_data);

    template <typename PredicateType>
    TrackingResults execute_with_predicate(
        std::shared_ptr<Mesh> mesh,
        const std::map<std::string, ftk::ndarray<T>>& data);

    // Streaming internals
    template <typename PredicateType>
    TrackingResults execute_streaming_with_predicate(
        std::shared_ptr<Mesh> spatial_mesh,
        const DataConfig& data_config,
        StreamingProgressCallback progress_cb,
        std::function<void(const FeatureComplex&)> checkpoint_cb);

    // Distributed streaming (time-axis sharded + GPU + deforming)
    template <typename PredicateType>
    TrackingResults execute_distributed_streaming_with_predicate(
        std::shared_ptr<Mesh> spatial_mesh,
        const DataConfig& data_config,
        StreamingProgressCallback progress_cb,
        std::function<void(const FeatureComplex&)> checkpoint_cb);

    bool should_use_streaming(int n_timesteps) const;
    std::shared_ptr<Mesh> infer_spatial_mesh(
        const std::map<std::string, ftk::ndarray<T>>& sample_data,
        int n_timesteps,
        const std::vector<uint64_t>& hint_spatial_dims,
        std::vector<uint64_t>& out_spatial_dims);
    ftk::ndarray<T> build_slab_array(
        const ftk::ndarray<T>& arr_t0,
        const ftk::ndarray<T>& arr_t1);

    int infer_dimension(const std::map<std::string, ftk::ndarray<T>>& data);
    void write_results(const TrackingResults& results);
    void write_results(const TrackingResults& results, const Mesh& mesh);

    // M4 Stable FFF / Particles helpers
    TrackingResults execute_stable_fff(const std::map<std::string, ftk::ndarray<T>>& raw_data,
                                       std::shared_ptr<Mesh> spatial_mesh);
    TrackingResults execute_particles(const std::map<std::string, ftk::ndarray<T>>& raw_data,
                                      std::shared_ptr<Mesh> spatial_mesh);
};

} // namespace ftk2
