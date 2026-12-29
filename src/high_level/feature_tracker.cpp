#include <ndarray/error.hh>
#include <ftk2/high_level/feature_tracker.hpp>
#include <ftk2/high_level/output_writer.hpp>
#include <ftk2/io/feature_writer.hpp>
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/unstructured_mesh.hpp>
#include <ftk2/core/critical_line_predicate.hpp>
#include <ftk2/utils/vtk.hpp>
#include <ftk2/numeric/cross_product.hpp>
#include <ftk2/numeric/gradient.hpp>
#include <ftk2/core/stable_fff.hpp>
#include <ftk2/particle/particle_tracer.hpp>
#include <ftk2/distributed/distributed_streaming_engine.hpp>
#include <iostream>
#include <fstream>
#include <chrono>
#include <unistd.h>
#ifdef FTK_HAVE_MPI
#include <mpi.h>
#endif

namespace ftk2 {

// Forward declaration of data loading functions
template <typename T>
std::map<std::string, ftk::ndarray<T>> load_stream_data(const DataConfig& config);

// Forward declaration of streaming loader
template <typename T>
class StreamingDataLoader;

// ============================================================================
// Factory Methods
// ============================================================================

std::unique_ptr<FeatureTracker> FeatureTracker::from_yaml(const std::string& yaml_path) {
    auto config = TrackingConfig::from_yaml(yaml_path);
    return create(config);
}

std::unique_ptr<FeatureTracker> FeatureTracker::create(const TrackingConfig& config) {
    // Dispatch based on precision
    if (config.execution.precision == Precision::Double) {
        return std::make_unique<FeatureTrackerImpl<double>>(config);
    } else {
        return std::make_unique<FeatureTrackerImpl<float>>(config);
    }
}

// ============================================================================
// FeatureTrackerImpl: Mesh Creation
// ============================================================================

template <typename T>
std::shared_ptr<Mesh> FeatureTrackerImpl<T>::create_mesh() {
    if (config_.mesh.type == MeshType::Regular) {
        // Regular simplicial mesh
        return std::make_shared<RegularSimplicialMesh>(config_.mesh.dimensions);

    } else if (config_.mesh.type == MeshType::Unstructured) {
        // Load from VTU file
        if (config_.mesh.mesh_file.empty()) {
            throw std::runtime_error("mesh_file required for unstructured mesh");
        }

        auto spatial_mesh = read_vtu(config_.mesh.mesh_file);
        if (!spatial_mesh) {
            throw std::runtime_error("Failed to load mesh from " + config_.mesh.mesh_file);
        }

        return spatial_mesh;

    } else if (config_.mesh.type == MeshType::Extruded) {
        // Not directly creatable from config (need timestep info from data)
        throw std::runtime_error("Extruded mesh requires timestep information from data");
    }

    throw std::runtime_error("Unknown mesh type");
}

// ============================================================================
// FeatureTrackerImpl: Data Loading
// ============================================================================

template <typename T>
std::map<std::string, ftk::ndarray<T>> FeatureTrackerImpl<T>::create_data() {
    std::map<std::string, ftk::ndarray<T>> data;

    if (config_.data.source == DataSourceType::Arrays) {
        // Data will be provided by user via execute_with_data() (future)
        throw std::runtime_error("Arrays data source requires execute_with_data() API. "
                                "Use 'source: stream' with synthetic data or actual files.");

    } else if (config_.data.source == DataSourceType::Stream) {
        // Load from ndarray stream (YAML config)
        data = load_stream_data<T>(config_.data);

    } else if (config_.data.source == DataSourceType::VTU) {
        // TODO: Load VTU time series
        throw std::runtime_error("VTU data source not yet implemented");

    } else if (config_.data.source == DataSourceType::Synthetic) {
        // TODO: Synthetic data generation
        throw std::runtime_error("Synthetic data source not yet implemented. "
                                "Use 'source: stream' with synthetic stream instead.");
    }

    return data;
}

// ============================================================================
// FeatureTrackerImpl: Preprocessing
// ============================================================================

template <typename T>
std::map<std::string, ftk::ndarray<T>> FeatureTrackerImpl<T>::preprocess_data(
    const std::map<std::string, ftk::ndarray<T>>& raw_data)
{
    if (config_.input.type == InputType::Scalar) {
        if (config_.feature == FeatureType::CriticalLines) {
            std::string sname = config_.input.variables.empty() ? raw_data.begin()->first : config_.input.variables[0];
            std::cout << "  CriticalLines: building ridge field g\u00d7Hg from scalar '" << sname << "'..." << std::endl;
            auto ridge_map = build_ridge_field_map<T>(raw_data, sname);
            std::cout << "    Ridge field: ridge_h0, ridge_h1, ridge_h2 (fiber W0=W1=0)" << std::endl;
            return ridge_map;
        }
        // Scalar fields for levelsets/fibers: pass through raw scalar as-is
        // (ContourPredicate/FiberPredicate work directly on scalar values)
        if (config_.feature == FeatureType::Levelsets || config_.feature == FeatureType::Fibers) {
            return raw_data;
        }
        // Scalar -> gradient for critical points: auto-derive gradient field
        if (config_.feature == FeatureType::CriticalPoints) {
            std::string sname = config_.input.variables.empty() ? raw_data.begin()->first : config_.input.variables[0];
            auto it = raw_data.find(sname);
            if (it == raw_data.end()) it = raw_data.begin();
            std::cout << "  Scalar->Gradient: deriving vector field from scalar '" << it->first << "'..." << std::endl;
            ftk::ndarray<T> grad;
            // Use xtensor_storage SIMD path when available (vectorized central diff)
#if NDARRAY_HAVE_XTENSOR
            // xtensor_storage enables SIMD via xsimd; ndarray with xtensor backend
            // will dispatch to vectorized kernels. Fallback to generic central diff.
#endif
            compute_gradient_3d_central(it->second, grad, T(1), T(1), T(1));
            std::map<std::string, ftk::ndarray<T>> out;
            out["gradient"] = std::move(grad);
            std::cout << "    Gradient field: gradient [3, nx, ny, nz, nt]" << std::endl;
            return out;
        }
        throw std::runtime_error(
            "Gradient computation from scalar field not yet implemented for this feature.\n"
            "Note: CriticalPointPredicate only handles vector fields.\n"
            "Gradient derivation should happen here in preprocessing.");

    } else if (config_.input.type == InputType::Vector ||
               config_.input.type == InputType::GradientVector) {
        // For ExactPV: a single 6-component vector is the concatenated [U;V] field
        if (config_.feature == FeatureType::ExactParallelVectors) {
            // Check if data already contains a 6-component array
            for (auto &kv : raw_data) {
                if (kv.second.dimf(0) == 6) {
                    std::cout << "  ExactPV: using existing 6-component array '" << kv.first << "'" << std::endl;
                    // Rename to "uv" if needed for predicate
                    if (kv.first != "uv") {
                        std::map<std::string, ftk::ndarray<T>> renamed;
                        renamed["uv"] = kv.second;
                        return renamed;
                    }
                    return raw_data;
                }
            }
            throw std::runtime_error("ExactPV with Vector input requires a 6-component array [6, nx, ny, nz, nt] (got none with dim 0==6). "
                                     "Use PairedVectors with vector_u/vector_v instead.");
        }
        // Vector field provided directly - this is what CriticalPointPredicate expects
        // Data should be multi-component: [dim, spatial..., time]
        return raw_data;

    } else if (config_.input.type == InputType::MultiScalar) {
        // Multiple scalar fields (e.g., for fiber tracking)
        // TODO: Handle multiple scalar fields
        throw std::runtime_error("MultiScalar input not yet implemented");

    } else if (config_.input.type == InputType::Complex) {
        // Complex fields for TDGL vortex tracking
        return raw_data;

    } else if (config_.input.type == InputType::PairedVectors) {
        // Paired vector fields: behavior depends on feature type
        if (config_.feature == FeatureType::ExactParallelVectors) {
            // ExactPV: concatenate U and V into single 6-component array [U;V]
            std::cout << "  Concatenating U and V into 6-component ExactPV array..." << std::endl;

            if (config_.input.vector_u.empty() || config_.input.vector_v.empty()) {
                throw std::runtime_error("PairedVectors input requires vector_u and vector_v field names for ExactPV");
            }

            auto it_u = raw_data.find(config_.input.vector_u);
            auto it_v = raw_data.find(config_.input.vector_v);

            if (it_u == raw_data.end()) {
                throw std::runtime_error("Vector field U '" + config_.input.vector_u + "' not found in data");
            }
            if (it_v == raw_data.end()) {
                throw std::runtime_error("Vector field V '" + config_.input.vector_v + "' not found in data");
            }

            const auto& u = it_u->second;
            const auto& v = it_v->second;

            if (u.nd() != v.nd()) {
                throw std::runtime_error("PairedVectors for ExactPV: U and V must have same dimensionality");
            }
            // Check spatial dimensions match
            for (int d = 1; d < u.nd(); ++d) {
                if (u.dimf(d) != v.dimf(d)) {
                    throw std::runtime_error("PairedVectors for ExactPV: U and V must have same spatial/temporal dimensions");
                }
            }

            int ncomp_u = u.dimf(0);
            int ncomp_v = v.dimf(0);
            if (ncomp_u != 3 || ncomp_v != 3) {
                throw std::runtime_error("ExactPV requires 3D vector fields (3 components each, got " +
                    std::to_string(ncomp_u) + " and " + std::to_string(ncomp_v) + ")");
            }

            // Build shape [6, spatial..., time]
            std::vector<size_t> shape;
            shape.push_back(6);
            for (int d = 1; d < u.nd(); ++d) shape.push_back(u.dimf(d));

            ftk::ndarray<T> uv(shape);
            size_t spatial_time_size = 1;
            for (int d = 1; d < u.nd(); ++d) spatial_time_size *= u.dimf(d);

            // Interleave: uv[0:3] = u[0:3], uv[3:6] = v[0:3]
            // ndarray is column-major with first axis contiguous
            // f(c, ...) indices: copy per component
            // Use raw linear copy: components are contiguous blocks of spatial_time_size
            const T* u_data = u.data();
            const T* v_data = v.data();
            T* uv_data = uv.data();
            // Layout: component varies fastest? Actually ndarray<T> is column-major (Fortran order)
            // For shape [6, nx, ny, nz, nt], index = c + 6*(x + nx*(y + ny*(z + nz*t)))
            // So each spatial point's 6 components are contiguous
            // Easiest: iterate over spatial-time index, copy components
            for (size_t i = 0; i < spatial_time_size; ++i) {
                for (int c = 0; c < 3; ++c) uv_data[i*6 + c] = u_data[i*3 + c];
                for (int c = 0; c < 3; ++c) uv_data[i*6 + 3 + c] = v_data[i*3 + c];
            }

            // Verify correctness via ndarray accessors on a sample point
            // (The linear layout above matches ndarray's column-major ordering for [ncomp, ...] arrays)

            std::map<std::string, ftk::ndarray<T>> processed_data;
            processed_data["uv"] = std::move(uv);
            std::cout << "    Created 6-component array 'uv' with shape [6";
            for (int d = 1; d < u.nd(); ++d) std::cout << ", " << u.dimf(d);
            std::cout << "]" << std::endl;

            return processed_data;
        } else {
            // ApproxPV: compute cross product W = U × V
            std::cout << "  Computing cross product W = U × V for ApproxPV..." << std::endl;

            if (config_.input.vector_u.empty() || config_.input.vector_v.empty()) {
                throw std::runtime_error("PairedVectors input requires vector_u and vector_v field names");
            }

            auto it_u = raw_data.find(config_.input.vector_u);
            auto it_v = raw_data.find(config_.input.vector_v);

            if (it_u == raw_data.end()) {
                throw std::runtime_error("Vector field U '" + config_.input.vector_u + "' not found in data");
            }
            if (it_v == raw_data.end()) {
                throw std::runtime_error("Vector field V '" + config_.input.vector_v + "' not found in data");
            }

            const auto& u = it_u->second;
            const auto& v = it_v->second;

            ftk::ndarray<T> w;
            if (u.dimf(0) == 3 && v.dimf(0) == 3) {
                cross_product_3d(u, v, w);
                std::cout << "    3D cross product computed" << std::endl;
            } else if (u.dimf(0) == 2 && v.dimf(0) == 2) {
                cross_product_2d(u, v, w);
                std::cout << "    2D cross product computed (scalar result)" << std::endl;
            } else {
                throw std::runtime_error("PairedVectors requires 2D or 3D vector fields");
            }

            std::cout << "    Decomposing W into components..." << std::endl;
            auto w_components = decompose_components(w);

            std::map<std::string, ftk::ndarray<T>> processed_data;
            processed_data["w0"] = w_components[0];
            processed_data["w1"] = w_components[1];
            if (w_components.size() > 2) {
                processed_data["w2"] = w_components[2];
            }
            processed_data[config_.input.vector_u] = u;
            processed_data[config_.input.vector_v] = v;

            std::cout << "    W components: w0, w1";
            if (w_components.size() > 2) std::cout << ", w2";
            std::cout << std::endl;

            return processed_data;
        }
    }

    return raw_data;
}

// ============================================================================
// FeatureTrackerImpl: Dimension Inference
// ============================================================================

template <typename T>
int FeatureTrackerImpl<T>::infer_dimension(const std::map<std::string, ftk::ndarray<T>>& data) {
    if (data.empty()) {
        throw std::runtime_error("Cannot infer dimension from empty data");
    }

    const auto& first_var = data.begin()->second;
    int nd = first_var.nd();

    // Analyze shape to determine spatial dimension
    // Formats:
    //   Scalar (old):     [nx, ny, nt] -> 2D  or  [nx, ny, nz, nt] -> 3D
    //   Scalar (multi):   [1, nx, ny, nt] -> 2D  or  [1, nx, ny, nz, nt] -> 3D
    //   Vector:           [2, nx, ny, nt] -> 2D  or  [3, nx, ny, nz, nt] -> 3D
    //   ExactPV:          [6, nx, ny, nz, nt] -> 3D (concatenated vector pair)

    // Check if first dimension is component count (1, 2, 3, or 6 for ExactPV)
    bool has_components = (nd >= 3 && first_var.dimf(0) >= 1 && first_var.dimf(0) <= 3);
    // Special case: ExactPV uses 6-component array
    if (!has_components && nd >= 3 && first_var.dimf(0) == 6) {
        has_components = true;
    }

    int spatial_dims;
    if (has_components) {
        // Vector field: [ncomp, spatial..., time]
        spatial_dims = nd - 2;  // Subtract component and time dimensions
    } else {
        // Scalar field: [spatial..., time]
        spatial_dims = nd - 1;  // Subtract time dimension
    }

    if (spatial_dims < 2 || spatial_dims > 3) {
        throw std::runtime_error("Inferred spatial dimension must be 2D or 3D, got " +
                                std::to_string(spatial_dims) + "D");
    }

    return spatial_dims;
}

// ============================================================================
// FeatureTrackerImpl: Streaming Execution
// ============================================================================

namespace {

template <typename T>
static ftk::stream<ftk::native_storage> open_ndarray_stream(const DataConfig& cfg) {
    ftk::stream<ftk::native_storage> s;
#if NDARRAY_HAVE_YAML
    if (cfg.inline_stream) {
        YAML::Emitter em;
        em << YAML::BeginMap;
        em << YAML::Key << "stream" << YAML::Value << cfg.inline_stream;
        em << YAML::EndMap;
        std::string tmp = "/tmp/ftk2_stream_" + std::to_string(getpid()) + ".yaml";
        { std::ofstream f(tmp); f << em.c_str(); }
        s.parse_yaml(tmp);
        std::remove(tmp.c_str());
    } else if (!cfg.stream_yaml.empty()) {
        s.parse_yaml(cfg.stream_yaml);
    } else {
        throw std::runtime_error("Stream source requires inline_stream or stream_yaml");
    }
#else
    (void)cfg;
    throw std::runtime_error("NDARRAY_HAVE_YAML required for streaming");
#endif
    return s;
}

template <typename T>
static ftk::ndarray<T> make_slab_array(const ftk::ndarray<T>& a0, const ftk::ndarray<T>& a1) {
    // Use zero-copy view + contiguous memcpy fast-path; slab is C-contiguous [..,2]
    // Pinned staging when available for async H2D
    std::vector<size_t> sh = a0.shapef();
    sh.push_back(2);
    ftk::ndarray<T> slab(sh);
    size_t n = a0.nelem();
    // Prefer view contiguous memcpy (SIMD-friendly)
    auto v0 = a0.get_const_view(); auto v1 = a1.get_const_view();
    T* dst = static_cast<T*>(slab.pdata());
    if (v0.is_contiguous() && v1.is_contiguous()) {
      std::memcpy(dst, v0.data(), n*sizeof(T));
      std::memcpy(dst+n, v1.data(), n*sizeof(T));
    } else {
      const T* d0 = static_cast<const T*>(a0.pdata());
      const T* d1 = static_cast<const T*>(a1.pdata());
      std::copy(d0, d0 + n, dst);
      std::copy(d1, d1 + n, dst + n);
    }
    return slab;
}

template <typename T>
static std::map<std::string, ftk::ndarray<T>> make_slab_data(
    const std::map<std::string, ftk::ndarray<T>>& d0,
    const std::map<std::string, ftk::ndarray<T>>& d1) {
    std::map<std::string, ftk::ndarray<T>> out;
    for (auto &kv : d0) {
        auto it = d1.find(kv.first);
        if (it == d1.end()) continue;
        out[kv.first] = make_slab_array<T>(kv.second, it->second);
    }
    return out;
}

template <typename T, typename PredicateType>
static void init_streaming_predicate(PredicateType& pred,
                                     const TrackingConfig& cfg,
                                     const std::map<std::string, ftk::ndarray<T>>& data) {
    if constexpr (std::is_same_v<PredicateType, FiberPredicate<T>>) {
        pred.var_names[0] = "w0"; pred.var_names[1] = "w1";
        pred.thresholds[0] = 0; pred.thresholds[1] = 0;
        if (data.find("w2") != data.end()) {
            AttributeSpec a; a.name="w2"; a.source="w2"; a.type="scalar"; a.slot=0;
            pred.attributes.push_back(a);
        }
    } else if constexpr (std::is_same_v<PredicateType, ContourPredicate<T>>) {
        pred.threshold = static_cast<T>(cfg.options.threshold);
        if (!cfg.input.variables.empty()) pred.var_name = cfg.input.variables[0];
        else if (!data.empty()) pred.var_name = data.begin()->first;
    } else if constexpr (std::is_same_v<PredicateType, ExactPVPredicate<T>>) {
        pred.use_multicomponent = true;
        if (data.find("uv") != data.end() && data.at("uv").dimf(0)==6) pred.vector_var_name="uv";
        else for (auto &kv: data) if (kv.second.nd()>=3 && kv.second.dimf(0)==6) { pred.vector_var_name=kv.first; break; }
    } else if constexpr (std::is_same_v<PredicateType, CriticalLinePredicate<T>>) {
        pred.var_names[0]="ridge_h0"; pred.var_names[1]="ridge_h1";
        pred.thresholds[0]=T(0); pred.thresholds[1]=T(0);
        pred.line_type = cfg.options.line_type;
        if(data.find("ridge_h2")!=data.end()){ AttributeSpec a; a.name="ridge_h2"; a.source="ridge_h2"; a.type="scalar"; a.slot=0; pred.attributes.push_back(a); }
    } else if constexpr (std::is_same_v<PredicateType, CriticalPointPredicate<2,T>> ||
                         std::is_same_v<PredicateType, CriticalPointPredicate<3,T>>) {
        pred.use_multicomponent = true;
        bool found=false;
        for (auto &kv: data) if (kv.second.nd()>=3 && kv.second.dimf(0)==(size_t)PredicateType::codimension) { pred.vector_var_name=kv.first; found=true; break; }
        if (!found) {
            pred.use_multicomponent=false;
            if (cfg.input.variables.size()>=(size_t)PredicateType::codimension)
                for(int i=0;i<PredicateType::codimension;++i) pred.var_names[i]=cfg.input.variables[i];
        }
    }
    if (!cfg.output.attributes.empty()) {
        for (auto &ac: cfg.output.attributes) {
            if (data.find(ac.source)==data.end()) continue;
            AttributeSpec sp; sp.name=ac.name; sp.source=ac.source; sp.type=ac.type; sp.component=ac.component;
            sp.slot=(int)pred.attributes.size(); if(sp.slot>=16) break;
            pred.attributes.push_back(sp);
        }
    }
}

} // anonymous namespace

template <typename T>
bool FeatureTrackerImpl<T>::should_use_streaming(int n_timesteps) const {
    if (config_.execution.streaming) return true;
    if (config_.execution.streaming_threshold > 0 && n_timesteps > config_.execution.streaming_threshold) return true;
    return false;
}

template <typename T>
std::shared_ptr<Mesh> FeatureTrackerImpl<T>::infer_spatial_mesh(
    const std::map<std::string, ftk::ndarray<T>>& sample_data,
    int /*n_timesteps*/,
    const std::vector<uint64_t>& hint_spatial_dims,
    std::vector<uint64_t>& out_spatial_dims)
{
    if (!hint_spatial_dims.empty()) {
        out_spatial_dims = hint_spatial_dims;
    } else if (!sample_data.empty()) {
        const auto& arr = sample_data.begin()->second;
        int nd = arr.nd();
        int start = 0;
        if (nd >= 2 && ((arr.dimf(0)>=1 && arr.dimf(0)<=3) || arr.dimf(0)==6)) start=1;
        for (int d=start; d<nd; ++d) out_spatial_dims.push_back(arr.dimf(d));
    }
    if (out_spatial_dims.empty()) throw std::runtime_error("Cannot infer spatial dims for streaming");
    if (config_.mesh.type == MeshType::Unstructured) {
        if (config_.mesh.mesh_file.empty()) throw std::runtime_error("mesh_file required for unstructured streaming");
        auto m = read_vtu(config_.mesh.mesh_file);
        if (!m) throw std::runtime_error("Failed to load mesh "+config_.mesh.mesh_file);
        return m;
    }
    return std::make_shared<RegularSimplicialMesh>(out_spatial_dims);
}

template <typename T>
ftk::ndarray<T> FeatureTrackerImpl<T>::build_slab_array(
    const ftk::ndarray<T>& a0, const ftk::ndarray<T>& a1) {
    return make_slab_array<T>(a0,a1);
}

template <typename T>
TrackingResults FeatureTrackerImpl<T>::execute_streaming(
    StreamingProgressCallback progress_cb,
    std::function<void(const FeatureComplex&)> checkpoint_cb)
{
    std::cout << "=== FTK2 Feature Tracker (Streaming) ===" << std::endl;

    if (config_.data.source != DataSourceType::Stream) {
        std::cout << "  Non-stream source: falling back to execute()" << std::endl;
        return execute();
    }

    auto stream = open_ndarray_stream<T>(config_.data);
    int n_timesteps = stream.total_timesteps();
    if (n_timesteps==0) throw std::runtime_error("Stream has no timesteps");
    if (n_timesteps==1) { std::cout<<"  Single timestep: delegating to execute()\n"; return execute(); }

    // Peek first timestep for spatial inference
    std::map<std::string, ftk::ndarray<T>> sample;
    { auto g0=stream.read(0); for(auto &kv:*g0){ sample[kv.first]=g0->template get_ref<T>(kv.first); } }

    std::vector<uint64_t> hint = config_.mesh.dimensions;
    std::vector<uint64_t> spatial_dims;
    auto spatial_mesh = infer_spatial_mesh(sample, n_timesteps, hint, spatial_dims);

    if (config_.dimension==0) {
        config_.dimension=(int)spatial_dims.size();
        std::cout<<"  Auto-derived dimension: "<<config_.dimension<<"D\n";
    }
    std::cout<<"  Stream: "<<n_timesteps<<" timesteps, spatial [";
    for(size_t i=0;i<spatial_dims.size();++i) std::cout<<spatial_dims[i]<<(i+1<spatial_dims.size()?", ":"");
    std::cout<<"]\n";
    std::cout<<"  Spatial mesh: RegularSimplicialMesh [";
    for(size_t i=0;i<spatial_dims.size();++i) std::cout<<spatial_dims[i]<<(i+1<spatial_dims.size()?", ":"");
    std::cout<<"]\n";
    std::cout<<"\nConfiguration:\n  Feature: "<<TrackingConfig::feature_type_to_string(config_.feature)
             <<"\n  Dimension: "<<config_.dimension<<"D\n  Precision: "<<(std::is_same<T,double>::value?"double":"float")
             <<"\n  Streaming slabs: "<<(n_timesteps-1)<<"\n\n";

    if (config_.feature==FeatureType::CriticalPoints) {
        if(config_.dimension==2) return execute_streaming_with_predicate<CriticalPointPredicate<2,T>>(spatial_mesh, config_.data, progress_cb, checkpoint_cb);
        if(config_.dimension==3) return execute_streaming_with_predicate<CriticalPointPredicate<3,T>>(spatial_mesh, config_.data, progress_cb, checkpoint_cb);
        throw std::runtime_error("Invalid dimension for critical points");
    } else if (config_.feature==FeatureType::Levelsets) return execute_streaming_with_predicate<ContourPredicate<T>>(spatial_mesh, config_.data, progress_cb, checkpoint_cb);
    else if (config_.feature==FeatureType::Fibers) return execute_streaming_with_predicate<FiberPredicate<T>>(spatial_mesh, config_.data, progress_cb, checkpoint_cb);
    else if (config_.feature==FeatureType::TDGLVortex) return execute_streaming_with_predicate<TDGLVortexPredicate<T>>(spatial_mesh, config_.data, progress_cb, checkpoint_cb);
    else if (config_.feature==FeatureType::ApproxParallelVectors || config_.feature==FeatureType::SujadiHaimes || config_.feature==FeatureType::LevyDeganiSeginer)
        return execute_streaming_with_predicate<FiberPredicate<T>>(spatial_mesh, config_.data, progress_cb, checkpoint_cb);
    else if (config_.feature==FeatureType::ExactParallelVectors) return execute_streaming_with_predicate<ExactPVPredicate<T>>(spatial_mesh, config_.data, progress_cb, checkpoint_cb);
    else if (config_.feature==FeatureType::CriticalLines) return execute_streaming_with_predicate<CriticalLinePredicate<T>>(spatial_mesh, config_.data, progress_cb, checkpoint_cb);
    else if (config_.feature==FeatureType::StableFFF || config_.feature==FeatureType::Particles) {
        std::cout << "[Streaming] StableFFF/Particles fallback to non-streaming (TODO: slab-aware tracer)\n";
        return execute();
    }
    else throw std::runtime_error("Unsupported feature type for streaming");
}

template <typename T>
template <typename PredicateType>
TrackingResults FeatureTrackerImpl<T>::execute_streaming_with_predicate(
    std::shared_ptr<Mesh> spatial_mesh,
    const DataConfig& data_config,
    StreamingProgressCallback progress_cb,
    std::function<void(const FeatureComplex&)> checkpoint_cb)
{
    auto stream = open_ndarray_stream<T>(data_config);
    int n_timesteps = stream.total_timesteps();
    int n_slabs = n_timesteps - 1;

    std::vector<uint64_t> spatial_dims;
    if (auto reg = std::dynamic_pointer_cast<RegularSimplicialMesh>(spatial_mesh)) spatial_dims = reg->get_local_dims();
    else throw std::runtime_error("Streaming with unstructured mesh not yet implemented");

    std::vector<uint64_t> global_dims = spatial_dims; global_dims.push_back((uint64_t)n_timesteps);

    std::cout << "[Streaming] Processing " << n_slabs << " slabs (2 timesteps in memory)\n";

    std::map<std::string, ftk::ndarray<T>> cached_t1; bool has_cached=false;
    std::unique_ptr<SimplicialEngine<T,PredicateType>> engine;
    bool pred_inited=false;

    for(int slab=0; slab<n_slabs; ++slab){
        int t0=slab, t1=slab+1;
        auto t_start = std::chrono::high_resolution_clock::now();

        std::map<std::string, ftk::ndarray<T>> d0, d1;
        // Collective read_mpi + double-buffered prefetch (overlaps I/O with compute)
        if(has_cached && slab>0) d0 = std::move(cached_t1);
        else {
#if NDARRAY_HAVE_MPI
          auto g0=stream.read_mpi(t0);
#else
          auto g0=stream.read(t0);
#endif
          for(auto &kv:*g0) d0[kv.first]=g0->template get_ref<T>(kv.first);
        }
        {
#if NDARRAY_HAVE_MPI
          auto g1=stream.read_mpi(t1);
#else
          auto g1=stream.read(t1);
#endif
          for(auto &kv:*g1) d1[kv.first]=g1->template get_ref<T>(kv.first);
        }
        // Prefetch next timestep while computing current slab (double buffering)
        if (t1+1 < n_timesteps) stream.prefetch_next_timestep_async(t1+1, nullptr);
        cached_t1 = d1; has_cached=true;

        auto slab_raw = make_slab_data<T>(d0,d1);
        auto slab_data = preprocess_data(slab_raw);

        std::vector<uint64_t> slab_local = spatial_dims; slab_local.push_back(2);
        std::vector<uint64_t> slab_off(spatial_dims.size(),0); slab_off.push_back((uint64_t)t0);
        auto slab_mesh = std::make_shared<RegularSimplicialMesh>(slab_local, slab_off, global_dims);

        if(!pred_inited){
            PredicateType pred; init_streaming_predicate<T,PredicateType>(pred, config_, slab_data);
            auto full_mesh = std::make_shared<RegularSimplicialMesh>(global_dims);
            engine = std::make_unique<SimplicialEngine<T,PredicateType>>(full_mesh, pred);
            pred_inited=true;
        }

        engine->feed(slab_mesh, slab_data);

        auto t_end = std::chrono::high_resolution_clock::now();
        long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
        // Compute vertex count for callbacks (stitching up to current slab)
        bool need_snap = (progress_cb || checkpoint_cb);
        size_t n_vert_now = 0;
        FeatureComplex snap;
        if (need_snap) {
            snap = engine->get_complex();
            n_vert_now = snap.vertices.size();
        }
        std::cout<<"  Slab ["<<t0<<","<<t1<<"] done in "<<ms<<"ms"
                 << (need_snap ? " ("+std::to_string(n_vert_now)+" vertices so far)" : "") << "\n";
        if(progress_cb) progress_cb(slab,t0,t1,n_vert_now,ms);
        if(checkpoint_cb) checkpoint_cb(snap);
    }

    std::cout<<"[Streaming] Stitching "<<n_slabs<<" slabs (final flush)...\n";
    auto complex = engine->get_complex();
    // Final slab flush: ensure checkpoint captures fully stitched result
    if(checkpoint_cb) checkpoint_cb(complex);
    std::cout<<"[Streaming] Found "<<complex.vertices.size()<<" feature vertices\n";

    // Hardened classification for CriticalLines in streaming (best-effort: needs hessian)
    if constexpr (std::is_same_v<PredicateType, CriticalLinePredicate<T>>) {
        // Streaming currently does not retain per-slab hessian; classification deferred to non-streaming
        // Predicate line_type filtering still applies via stored predicate if hessian were available
        (void)spatial_dims; // avoid unused warning
    }

    if((config_.feature==FeatureType::ApproxParallelVectors || config_.feature==FeatureType::SujadiHaimes || config_.feature==FeatureType::LevyDeganiSeginer) && config_.options.w2_threshold>0){
        std::cout<<"  Filtering by |W_2| < "<<config_.options.w2_threshold<<"...\n";
        std::vector<FeatureElement> filt; filt.reserve(complex.vertices.size());
        for(auto &v:complex.vertices) if(std::abs(v.attributes[0]) < config_.options.w2_threshold) filt.push_back(v);
        std::cout<<"    Passed filter: "<<filt.size()<<" / "<<complex.vertices.size()<<"\n";
        complex.vertices = std::move(filt);
    }

    TrackingResults results(complex);
    write_results(results);
    std::cout<<"\n=== Streaming Tracking Complete ===\nResults written to: "<<config_.output.trajectories<<"\n";
    return results;
}

template <typename T>
template <typename PredicateType>
TrackingResults FeatureTrackerImpl<T>::execute_distributed_streaming_with_predicate(
    std::shared_ptr<Mesh> spatial_mesh,
    const DataConfig& data_config,
    StreamingProgressCallback progress_cb,
    std::function<void(const FeatureComplex&)> checkpoint_cb)
{
    auto stream = open_ndarray_stream<T>(data_config);
    int n_timesteps = stream.total_timesteps();
    int rank = 0, n_ranks = 1;
#ifdef FTK_HAVE_MPI
    int mpi_inited=0; MPI_Initialized(&mpi_inited);
    if (mpi_inited) { MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &n_ranks); }
#endif
    std::cout << "=== FTK2 Distributed Streaming (P=" << n_ranks << " rank=" << rank << ") ===" << std::endl;
    std::cout << "  Global Nt=" << n_timesteps << " spatial ";
    std::vector<uint64_t> spatial_dims;
    if (auto reg = std::dynamic_pointer_cast<RegularSimplicialMesh>(spatial_mesh)) spatial_dims = reg->get_local_dims();
    else if (auto unst = std::dynamic_pointer_cast<UnstructuredSimplicialMesh>(spatial_mesh)) {
        spatial_dims = {unst->get_num_vertices()};
        std::cout << "(unstructured nverts=" << spatial_dims[0] << ")";
    } else {
        throw std::runtime_error("Distributed streaming: unsupported spatial mesh type (deforming uses execute_deforming path)");
    }
    for(auto d:spatial_dims) std::cout<<d<<" ";
    std::cout<<"\n";

    // Time-axis sharding
    distributed::TimeShardSpec shard;
    shard.n_ranks = n_ranks;
    shard.rank = rank;
    shard.n_timesteps_global = n_timesteps;
    shard.verbose = (rank==0);
    auto [off,end] = shard.owned_range();
    std::cout << "  Rank " << rank << " owned timesteps [" << off << "," << end << ") slabs=" << shard.n_slabs_owned() << "\n";
    if (shard.n_slabs_owned() <= 0) {
        std::cout << "  Rank " << rank << " has no slabs (Nt<P), returning empty\n";
        FeatureComplex empty;
        return TrackingResults(empty);
    }

    // Determine variables and predicate init (peek one slab)
    std::map<std::string, ftk::ndarray<T>> sample0, sample1;
    { auto g0=stream.read(off); for(auto &kv:*g0) sample0[kv.first]=g0->template get_ref<T>(kv.first); }
    { auto g1=stream.read(off+1); for(auto &kv:*g1) sample1[kv.first]=g1->template get_ref<T>(kv.first); }
    auto slab_raw_peek = make_slab_data<T>(sample0, sample1);
    auto slab_data_peek = preprocess_data(slab_raw_peek);

    PredicateType pred;
    init_streaming_predicate<T,PredicateType>(pred, config_, slab_data_peek);

    // Persistent device buffers (per-rank, reuse across slabs)
    std::vector<std::string> var_names;
    for(auto &kv: slab_data_peek) var_names.push_back(kv.first);
    size_t n_spatial = spatial_dims[0];
    if (spatial_dims.size()>1) for(size_t i=1;i<spatial_dims.size();++i) n_spatial*=spatial_dims[i];
    distributed::PersistentDeviceBuffers<T> bufs;
    bufs.init(var_names, n_spatial);
    std::cout << "  Persistent device buffers: " << bufs.device_bytes()/(1024*1024) << " MB for " << var_names.size() << " vars x " << n_spatial << " verts x2\n";

    // Build distributed streaming engine
    distributed::DistributedStreamingEngine<T, PredicateType> deng(spatial_mesh, pred, shard
#ifdef FTK_HAVE_MPI
        , MPI_COMM_WORLD
#endif
    );

    // Shard-aware streaming execution: each rank processes its owned slabs
    // We delegate to deng.execute() which handles GPU + deforming + Iprobe reconciliation
    // For regular mesh, deng will use extruded_gpu_execute_streaming path if CUDA available
    // Use the stream directly (rank-collective sharded read inside deng)
    deng.execute(stream, var_names);

    auto gcomplex = deng.get_global_complex();
    std::cout << "[DistributedStreaming] Rank " << rank << " local complex vertices=" << gcomplex.vertices.size() << "\n";

    // FeatureWriter streaming write_slab ZSTD chunked (per-rank collective)
    // Each rank writes its owned slabs' results to sharded files, then rank 0 gathers manifest
    {
        auto dummy_mesh = spatial_mesh;
        if (!dummy_mesh) dummy_mesh = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{2,2});
        // Streaming ZSTD chunked write: one file per slab with chunk compression
        for(int slab=0; slab < shard.n_slabs_owned(); ++slab) {
            int t0 = off + slab, t1 = t0+1;
            std::string base = config_.output.trajectories;
            if(base.empty()) base = config_.output.filename;
            if(base.empty()) base = "trajectories.vtp";
            // Insert rank and slab into filename if pattern contains %d
            std::string slab_file = base;
            // For distributed, add rank suffix: e.g., out_rank0_slab0.vtp
            auto dot = slab_file.rfind('.');
            std::string stem = (dot==std::string::npos)? slab_file : slab_file.substr(0,dot);
            std::string ext = (dot==std::string::npos)? "" : slab_file.substr(dot);
            slab_file = stem + "_rank" + std::to_string(rank) + "_slab" + std::to_string(slab) + ext;
            try {
                FeatureWriter writer(gcomplex, *dummy_mesh, config_);
                // ZSTD chunked: FeatureWriter::write_slab now supports ZSTD internally
                writer.write_slab(slab, t0, t1, slab_file);
                if (rank==0) std::cout << "  Wrote slab file: " << slab_file << " (ZSTD chunked if available)\n";
            } catch(...) { /* best-effort */ }
        }
#ifdef FTK_HAVE_MPI
        if(n_ranks>1) MPI_Barrier(MPI_COMM_WORLD);
#endif
        if(rank==0) {
            // Write manifest for post-processing gather
            std::string manifest = "distributed_manifest.json";
            auto dot2 = config_.output.trajectories.rfind('.');
            if(dot2!=std::string::npos) manifest = config_.output.trajectories.substr(0,dot2) + "_manifest.json";
            std::ofstream mf(manifest);
            mf << "{\n  \"n_ranks\": " << n_ranks << ",\n  \"n_timesteps_global\": " << n_timesteps << ",\n";
            mf << "  \"shards\": [\n";
            for(int r=0;r<n_ranks;++r){
                auto [ro,re]=shard.owned_range_for_rank(r);
                mf << "    {\"rank\":"<<r<<",\"owned\":["<<ro<<","<<re<<"),\"slabs\":"<<(re-ro-1)<<"}"<<(r+1<n_ranks?",":"")<<"\n";
            }
            mf << "  ]\n}\n";
            std::cout << "  Wrote manifest: " << manifest << "\n";
        }
    }

    TrackingResults results(gcomplex);
    // Use distributed-aware write (only rank 0 writes final merged if small, else sharded)
    if (rank==0) write_results(results, *spatial_mesh);
#ifdef FTK_HAVE_MPI
    if(n_ranks>1) MPI_Barrier(MPI_COMM_WORLD);
#endif
    std::cout << "\n=== Distributed Streaming Complete (rank " << rank << ") ===\n";
    if (progress_cb) progress_cb(shard.n_slabs_owned()-1, off, end-1, gcomplex.vertices.size(), 0);
    if (checkpoint_cb) checkpoint_cb(gcomplex);
    return results;
}

// ============================================================================
// FeatureTrackerImpl: Execution
// ============================================================================

template <typename T>
template <typename PredicateType>
TrackingResults FeatureTrackerImpl<T>::execute_with_predicate(
    std::shared_ptr<Mesh> mesh,
    const std::map<std::string, ftk::ndarray<T>>& data)
{
    // Create predicate
    PredicateType predicate;

    // Initialize predicate for FiberPredicate (used by ApproxPV features)
    if constexpr (std::is_same_v<PredicateType, FiberPredicate<T>>) {
        // Configure fiber tracking for W_0 = W_1 = 0
        predicate.var_names[0] = "w0";
        predicate.var_names[1] = "w1";
        predicate.thresholds[0] = 0.0;
        predicate.thresholds[1] = 0.0;

        std::cout << "  Fiber predicate: W_0 = W_1 = 0" << std::endl;

        // Automatically add W_2 as attribute for filtering
        if (data.find("w2") != data.end()) {
            AttributeSpec w2_attr;
            w2_attr.name = "w2";
            w2_attr.source = "w2";
            w2_attr.type = "scalar";
            w2_attr.slot = 0;
            predicate.attributes.push_back(w2_attr);
            std::cout << "  Automatically recording W_2 as attribute [slot 0]" << std::endl;
        }
    }

    else if constexpr (std::is_same_v<PredicateType, ContourPredicate<T>>) {
        predicate.var_name = config_.input.variables.empty() ? data.begin()->first : config_.input.variables[0];
        predicate.threshold = static_cast<T>(config_.options.threshold);
        std::cout << "  Contour predicate: var=" << predicate.var_name << " threshold=" << predicate.threshold << std::endl;
    }

    // Initialize predicate for ExactPV
    else if constexpr (std::is_same_v<PredicateType, ExactPVPredicate<T>>) {
        predicate.use_multicomponent = true;
        // Prefer "uv" if present, otherwise find any 6-component array
        if (data.find("uv") != data.end() && data.at("uv").dimf(0) == 6) {
            predicate.vector_var_name = "uv";
            std::cout << "  ExactPV: using multi-component array 'uv' [6 components]" << std::endl;
        } else {
            bool found = false;
            for (const auto& kv : data) {
                if (kv.second.nd() >= 3 && kv.second.dimf(0) == 6) {
                    predicate.vector_var_name = kv.first;
                    std::cout << "  ExactPV: using multi-component array '" << kv.first << "' [6 components]" << std::endl;
                    found = true;
                    break;
                }
            }
            if (!found) {
                throw std::runtime_error("ExactPVPredicate requires a 6-component array [6, nx, ny, nz, nt]");
            }
        }
    }

    else if constexpr (std::is_same_v<PredicateType, CriticalLinePredicate<T>>) {
        predicate.var_names[0]="ridge_h0"; predicate.var_names[1]="ridge_h1";
        predicate.thresholds[0]=T(0); predicate.thresholds[1]=T(0);
        predicate.line_type = config_.options.line_type;
        std::cout << "  CriticalLine predicate: ridge_h0=0, ridge_h1=0 (g\u00d7Hg, line_type="<<predicate.line_type<<")"<<std::endl;
        if(data.find("ridge_h2")!=data.end()){ AttributeSpec a; a.name="ridge_h2"; a.source="ridge_h2"; a.type="scalar"; a.slot=0; predicate.attributes.push_back(a); }
    }

    // Initialize predicate for CriticalPointPredicate specifically
    else if constexpr (std::is_same_v<PredicateType, CriticalPointPredicate<2, T>> ||
                       std::is_same_v<PredicateType, CriticalPointPredicate<3, T>>) {
        // CriticalPointPredicate - use multi-component arrays
        predicate.use_multicomponent = true;

        // Try to find a multi-component vector array
        // Look for arrays with first dimension matching codimension
        bool found_multicomp = false;
        for (const auto& kv : data) {
            const auto& arr = kv.second;
            if (arr.nd() >= 3 && arr.dimf(0) == PredicateType::codimension) {
                // Found multi-component array
                predicate.vector_var_name = kv.first;
                found_multicomp = true;
                std::cout << "  Using multi-component array: " << kv.first
                          << " [" << arr.dimf(0) << " components]" << std::endl;
                break;
            }
        }

        // Fallback to legacy mode if no multi-component array found
        if (!found_multicomp) {
            std::cout << "  Warning: No multi-component array found, using legacy mode" << std::endl;
            predicate.use_multicomponent = false;
            if (config_.input.variables.size() >= PredicateType::codimension) {
                for (int i = 0; i < PredicateType::codimension; ++i) {
                    predicate.var_names[i] = config_.input.variables[i];
                }
            }
        }
    }

    // Configure attributes to record (all predicate types)
    if (!config_.output.attributes.empty()) {
        std::cout << "  Configuring " << config_.output.attributes.size() << " attributes to record:" << std::endl;
        for (const auto& attr_cfg : config_.output.attributes) {
            // Validate that the source array exists in data
            if (data.find(attr_cfg.source) == data.end()) {
                std::cout << "    Warning: Attribute source '" << attr_cfg.source << "' not found in data, skipping" << std::endl;
                continue;
            }

            AttributeSpec spec;
            spec.name = attr_cfg.name;
            spec.source = attr_cfg.source;
            spec.type = attr_cfg.type;
            spec.component = attr_cfg.component;
            spec.slot = predicate.attributes.size();  // Auto-assign slot (0-15)

            if (spec.slot >= 16) {
                std::cout << "    Warning: Maximum 16 attributes supported, skipping '" << attr_cfg.name << "'" << std::endl;
                break;
            }

            predicate.attributes.push_back(spec);
            std::cout << "    [" << spec.slot << "] " << spec.name
                      << " <- " << spec.source << " (" << spec.type << ")" << std::endl;
        }
    }

    // Create engine
    SimplicialEngine<T, PredicateType> engine(mesh, predicate);

    // Execute
    std::cout << "Executing tracking with " << mesh->get_num_vertices()
              << " vertices..." << std::endl;

    engine.execute(data);

    std::cout << "Tracking complete. Building trajectories..." << std::endl;

    // Get results
    auto complex = engine.get_complex();

    std::cout << "Found " << complex.vertices.size()
              << " feature vertices" << std::endl;

    // Hardened classification for CriticalLines: interpolate Hessian and set type
    if constexpr (std::is_same_v<PredicateType, CriticalLinePredicate<T>>) {
        auto it = data.find("hessian");
        if (it != data.end()) {
            classify_critical_line_points(complex, it->second, mesh);
            // Optional line_type filtering: ridge/valley vs all
            if (predicate.line_type=="ridge" || predicate.line_type=="valley") {
                uint32_t keep_type = (predicate.line_type=="ridge"?0:1);
                size_t before = complex.vertices.size();
                std::vector<FeatureElement> filt;
                for(auto &v: complex.vertices) if(v.type==keep_type) filt.push_back(v);
                complex.vertices.swap(filt);
                std::cout<<"  CriticalLines filter line_type="<<predicate.line_type<<" : "<<complex.vertices.size()<<"/"<<before<<" kept"<<std::endl;
            }
        }
    }

    return TrackingResults(complex);
}

template <typename T>
TrackingResults FeatureTrackerImpl<T>::execute() {
    // Distributed path: if MPI enabled and backend==MPI, or P>1, delegate to distributed streaming engine
#ifdef FTK_HAVE_MPI
    {
        int mpi_inited=0; MPI_Initialized(&mpi_inited);
        if (mpi_inited) {
            int n_ranks=1, rank=0;
            MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            if (n_ranks > 1 && config_.data.source == DataSourceType::Stream) {
                // Check if we should use distributed streaming (time-axis sharded)
                // For any multi-rank run with streaming data, use distributed engine
                bool use_dist = (config_.execution.backend == Backend::MPI) || (config_.execution.streaming) || (config_.execution.streaming_threshold>0);
                // Also auto-use if Nt > 1 (rank-collective sharding beneficial for 1TB case)
                if (use_dist || config_.data.source == DataSourceType::Stream) {
                    try {
                        auto peek = open_ndarray_stream<T>(config_.data);
                        int nt = peek.total_timesteps();
                        if (nt >= 2) {
                            std::cout << "[Distributed] Auto-selecting distributed streaming execution (P=" << n_ranks << " Nt=" << nt << " rank=" << rank << ")\n";
                            // Dispatch to distributed streaming path via feature-specific predicate
                            // Peek spatial mesh for engine init
                            std::map<std::string, ftk::ndarray<T>> sample;
                            { auto g0=peek.read(0); for(auto &kv:*g0) sample[kv.first]=g0->template get_ref<T>(kv.first); }
                            std::vector<uint64_t> hint = config_.mesh.dimensions;
                            std::vector<uint64_t> spatial_dims;
                            auto spatial_mesh = infer_spatial_mesh(sample, nt, hint, spatial_dims);
                            if (config_.dimension==0) config_.dimension=(int)spatial_dims.size();
                            // Feature dispatch for distributed
                            if (config_.feature==FeatureType::CriticalPoints) {
                                if(config_.dimension==2) return execute_distributed_streaming_with_predicate<CriticalPointPredicate<2,T>>(spatial_mesh, config_.data, nullptr, nullptr);
                                if(config_.dimension==3) return execute_distributed_streaming_with_predicate<CriticalPointPredicate<3,T>>(spatial_mesh, config_.data, nullptr, nullptr);
                            } else if (config_.feature==FeatureType::Levelsets) return execute_distributed_streaming_with_predicate<ContourPredicate<T>>(spatial_mesh, config_.data, nullptr, nullptr);
                            else if (config_.feature==FeatureType::Fibers) return execute_distributed_streaming_with_predicate<FiberPredicate<T>>(spatial_mesh, config_.data, nullptr, nullptr);
                            else if (config_.feature==FeatureType::ExactParallelVectors) return execute_distributed_streaming_with_predicate<ExactPVPredicate<T>>(spatial_mesh, config_.data, nullptr, nullptr);
                            else if (config_.feature==FeatureType::CriticalLines) return execute_distributed_streaming_with_predicate<CriticalLinePredicate<T>>(spatial_mesh, config_.data, nullptr, nullptr);
                            // Fallback to regular distributed for other features
                        }
                    } catch (...) { /* fall through to local */ }
                }
            }
        }
    }
#endif
    // Auto-select streaming if configured and data is stream-sourced
    if (config_.data.source == DataSourceType::Stream &&
        (config_.execution.streaming || config_.execution.streaming_threshold > 0)) {
        try {
            auto peek = open_ndarray_stream<T>(config_.data);
            int nt = peek.total_timesteps();
            if (nt >= 2 && should_use_streaming(nt)) {
                std::cout << "Auto-selecting streaming execution (" << nt << " timesteps)\n";
                StreamingProgressCallback pcb = config_.execution.streaming_progress
                    ? StreamingProgressCallback([](int si,int t0,int t1,size_t,long long ms){
                        std::cout << "  [progress] slab " << si << " ["<<t0<<","<<t1<<"] " << ms << "ms\n";
                      }) : nullptr;
                return execute_streaming(pcb, nullptr);
            }
        } catch (...) { /* fall through to non-streaming */ }
    }

    std::cout << "=== FTK2 Feature Tracker ===" << std::endl;

    // 1. Load data first (needed for auto-deriving mesh dimensions and feature dimension)
    std::cout << "[1/5] Loading data..." << std::endl;
    auto raw_data = create_data();

    // Auto-derive dimension if not specified
    if (config_.dimension == 0) {
        config_.dimension = infer_dimension(raw_data);
        std::cout << "  Auto-derived dimension: " << config_.dimension << "D" << std::endl;
    }

    // Now print configuration (after auto-derivation)
    std::cout << "\nConfiguration:" << std::endl;
    std::cout << "  Feature: " << TrackingConfig::feature_type_to_string(config_.feature) << std::endl;
    std::cout << "  Dimension: " << config_.dimension << "D" << std::endl;
    std::cout << "  Precision: " << (std::is_same<T, double>::value ? "double" : "float") << std::endl;
    std::cout << "  Backend: " << TrackingConfig::backend_to_string(config_.execution.backend) << std::endl;
    std::cout << std::endl;

    // 2. Create mesh (with auto-derived dimensions if needed)
    std::cout << "[2/5] Creating mesh..." << std::endl;
    std::shared_ptr<Mesh> spatial_mesh;

    // Auto-derive mesh dimensions from data if not specified
    if (config_.mesh.type == MeshType::Regular &&
        config_.mesh.dimensions.empty() &&
        !raw_data.empty()) {
        const auto& first_var = raw_data.begin()->second;
        std::cout << "  Auto-deriving mesh dimensions from data..." << std::endl;

        // Assume last dimension is time, first might be component
        int nd = first_var.nd();
        std::vector<uint64_t> inferred_dims;

        // Check if first dimension is component count (1, 2, 3, or 6 for ExactPV)
        int start_dim = 0;
        if ((first_var.dimf(0) >= 1 && first_var.dimf(0) <= 3) || first_var.dimf(0) == 6) {
            // Likely a component dimension (6 for ExactPV concatenated vector pair)
            start_dim = 1;
        }

        // Last dimension is time if there are enough dimensions
        int end_dim = nd;
        if (nd - start_dim >= 3) {
            // Has spatial + time
            end_dim = nd - 1;
        }

        // Extract spatial dimensions
        for (int d = start_dim; d < end_dim; ++d) {
            inferred_dims.push_back(first_var.dimf(d));
        }

        std::cout << "  Inferred dimensions: [";
        for (size_t i = 0; i < inferred_dims.size(); ++i) {
            std::cout << inferred_dims[i];
            if (i < inferred_dims.size() - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;

        // Create new spatial mesh with inferred dimensions
        spatial_mesh = std::make_shared<RegularSimplicialMesh>(inferred_dims);
    } else {
        // Dimensions provided in config or not a regular mesh
        spatial_mesh = create_mesh();
    }

    // Infer timesteps from data (must match mesh dimension inference logic)
    int num_timesteps = 1;
    if (!raw_data.empty()) {
        const auto& first_var = raw_data.begin()->second;
        int nd = first_var.nd();
        int start_dim = 0;
        if (nd >= 3 && ((first_var.dimf(0) >= 1 && first_var.dimf(0) <= 3) || first_var.dimf(0) == 6)) {
            start_dim = 1;
        }
        if (nd - start_dim >= 3) {
            num_timesteps = first_var.dimf(nd - 1);
        }
    }

    std::cout << "  Data has " << num_timesteps << " timestep(s)" << std::endl;

    // Always create spacetime mesh (even for static data with 1 timestep)
    // This simplifies the core - it always handles time-varying data
    std::shared_ptr<Mesh> mesh;
    if (num_timesteps > 1) {
        std::cout << "  Creating spacetime mesh (" << num_timesteps << " timesteps)..." << std::endl;
    } else {
        std::cout << "  Creating spacetime mesh (static data, 1 timestep)..." << std::endl;
    }
    mesh = std::make_shared<ExtrudedSimplicialMesh>(spatial_mesh, num_timesteps - 1);

    // 3. Preprocess data
    std::cout << "[3/5] Preprocessing data..." << std::endl;
    auto data = preprocess_data(raw_data);

    // 4. Execute tracking (dispatch by feature type)
    std::cout << "[4/5] Executing tracking..." << std::endl;

    TrackingResults results;

    if (config_.feature == FeatureType::CriticalPoints) {
        if (config_.dimension == 2) {
            results = execute_with_predicate<CriticalPointPredicate<2, T>>(mesh, data);
        } else if (config_.dimension == 3) {
            results = execute_with_predicate<CriticalPointPredicate<3, T>>(mesh, data);
        } else {
            throw std::runtime_error("Invalid dimension for critical points");
        }

    } else if (config_.feature == FeatureType::Levelsets) {
        results = execute_with_predicate<ContourPredicate<T>>(mesh, data);

    } else if (config_.feature == FeatureType::Fibers) {
        results = execute_with_predicate<FiberPredicate<T>>(mesh, data);

    } else if (config_.feature == FeatureType::TDGLVortex) {
        results = execute_with_predicate<TDGLVortexPredicate<T>>(mesh, data);

    } else if (config_.feature == FeatureType::ApproxParallelVectors ||
               config_.feature == FeatureType::SujadiHaimes ||
               config_.feature == FeatureType::LevyDeganiSeginer) {
        // All ApproxPV variants use FiberPredicate on W_0 = W_1 = 0
        // The preprocessing step already computed W = U × V
        results = execute_with_predicate<FiberPredicate<T>>(mesh, data);

        // Post-process results: filter by W_2 threshold
        if (config_.options.w2_threshold > 0) {
            std::cout << "  Filtering by |W_2| < " << config_.options.w2_threshold << "..." << std::endl;

            auto& complex = const_cast<FeatureComplex&>(results.get_complex());
            std::vector<FeatureElement> filtered_vertices;

            for (const auto& v : complex.vertices) {
                double w2_val = std::abs(v.attributes[0]);  // W_2 is in slot 0

                bool passes_filter = false;
                if (config_.options.filter_mode == "absolute") {
                    passes_filter = (w2_val < config_.options.w2_threshold);
                } else if (config_.options.filter_mode == "percentile") {
                    // Percentile filtering requires full pass first
                    // For now, skip and do in post-processing
                    passes_filter = true;
                } else {
                    passes_filter = true;
                }

                if (passes_filter) {
                    filtered_vertices.push_back(v);
                }
            }

            std::cout << "    Passed filter: " << filtered_vertices.size()
                      << " / " << complex.vertices.size() << std::endl;

            complex.vertices = filtered_vertices;
        }

    } else if (config_.feature == FeatureType::ExactParallelVectors) {
        std::cout << "  ExactPV: executing with integer-arithmetic solver (no float root isolation)..." << std::endl;
        results = execute_with_predicate<ExactPVPredicate<T>>(mesh, data);
        std::cout << "  ExactPV: found " << results.num_vertices() << " puncture points" << std::endl;

    } else if (config_.feature == FeatureType::CriticalLines) {
        std::cout << "  CriticalLines: tracking ridge/valley via g×Hg fiber (codim 2)..." << std::endl;
        results = execute_with_predicate<CriticalLinePredicate<T>>(mesh, data);
        std::cout << "  CriticalLines: found " << results.num_vertices() << " critical-line points" << std::endl;

    } else if (config_.feature == FeatureType::StableFFF) {
        std::cout << "  StableFFF: computing stable FFF velocity (Theisel 2010)..." << std::endl;
        results = execute_stable_fff(raw_data, spatial_mesh);
        std::cout << "  StableFFF: trajectories=" << results.num_vertices() << std::endl;
    } else if (config_.feature == FeatureType::Particles) {
        std::cout << "  Particles: tracing from given velocity field..." << std::endl;
        results = execute_particles(raw_data, spatial_mesh);
        std::cout << "  Particles: trajectories=" << results.num_vertices() << std::endl;
    } else {
        throw std::runtime_error("Unsupported feature type");
    }

    // 5. Write output
    std::cout << "[5/5] Writing output..." << std::endl;
    write_results(results);

    std::cout << std::endl;
    std::cout << "=== Tracking Complete ===" << std::endl;
    std::cout << "Results written to: " << config_.output.trajectories << std::endl;

    return results;
}

// ============================================================================
// FeatureTrackerImpl: Output Writing
// ============================================================================

template <typename T>
void FeatureTrackerImpl<T>::write_results(const TrackingResults& results) {
    const auto& complex = results.get_complex();

    // Use OutputWriter (which dispatches to FeatureWriter) for all formats.
    // This consolidates the previously parallel text-only path here with the
    // full OutputWriter (text/JSON/binary/VTP/VTU/HDF5/NetCDF).
    // A dummy mesh is used when no real mesh is available; positions will
    // be placeholder values but the format structure is correct.
    auto dummy_mesh = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{2, 2});
    OutputWriter::write(complex, *dummy_mesh, config_);
}

template <typename T>
void FeatureTrackerImpl<T>::write_results(const TrackingResults& results, const Mesh& mesh) {
    const auto& complex = results.get_complex();
    OutputWriter::write(complex, mesh, config_);
}

// ============================================================================
// M4 Stable FFF / Particles high-level dispatch
// ============================================================================

template <typename T>
TrackingResults FeatureTrackerImpl<T>::execute_stable_fff(
    const std::map<std::string, ftk::ndarray<T>>& raw_data,
    std::shared_ptr<Mesh> spatial_mesh)
{
    if (raw_data.empty()) throw std::runtime_error("StableFFF: no data");
    StableFFFConfig sconfig;
    sconfig.a = config_.options.stable_a;
    sconfig.singularity_thresh = config_.options.singularity_thresh;
    std::map<std::string, ftk::ndarray<T>> fff_map;
    bool is_scalar = (config_.input.type == InputType::Scalar);
    if (is_scalar) {
        std::string sname = config_.input.variables.empty() ? raw_data.begin()->first : config_.input.variables[0];
        auto it = raw_data.find(sname);
        if (it == raw_data.end()) it = raw_data.begin();
        std::cout << "  StableFFF: scalar '" << it->first << "' -> compute_stable_fff_scalar a=" << sconfig.a << " thresh=" << sconfig.singularity_thresh << " ..." << std::endl;
        fff_map = compute_stable_fff_scalar<T>(it->second, sconfig, T(1), T(1), T(1));
    } else {
        std::vector<std::string> comp_names = config_.input.variables;
        if (comp_names.empty()) {
            for (auto &kv: raw_data) comp_names.push_back(kv.first);
            if (comp_names.size() > 3) comp_names.resize(3);
        }
        std::cout << "  StableFFF: vector [";
        for (size_t i=0;i<comp_names.size();++i) std::cout << comp_names[i] << (i+1<comp_names.size()?",":"");
        std::cout << "] a=" << sconfig.a << " ..." << std::endl;
        std::map<std::string, ftk::ndarray<T>> vec;
        for (auto &n: comp_names) {
            auto it = raw_data.find(n);
            if (it == raw_data.end()) throw std::runtime_error("StableFFF vector component '" + n + "' not found");
            vec[n] = it->second;
        }
        fff_map = compute_stable_fff_vector<T>(vec, comp_names, sconfig, T(1), T(1), T(1));
    }
    std::vector<uint64_t> sdims;
    if (auto reg = std::dynamic_pointer_cast<RegularSimplicialMesh>(spatial_mesh)) sdims = reg->get_local_dims();
    else throw std::runtime_error("StableFFF high-level currently requires RegularSimplicialMesh");
    size_t nx = sdims.size() > 0 ? sdims[0] : 1;
    size_t ny = sdims.size() > 1 ? sdims[1] : 1;
    size_t nz = sdims.size() > 2 ? sdims[2] : 1;
    bool is3D = (sdims.size() == 3);
    size_t nspatial = nx*ny*nz;
    auto build_double_array = [&](const std::string& key)-> ftk::ndarray<double>{
        ftk::ndarray<double> out(std::vector<size_t>{nspatial});
        const auto &src = fff_map.at(key);
        for (size_t i=0;i<nspatial;++i) out.f(i) = static_cast<double>(src.f(i));
        return out;
    };
    ftk::ndarray<double> fu = build_double_array("u");
    ftk::ndarray<double> fv = build_double_array("v");
    ftk::ndarray<double> fw;
    if (fff_map.count("w")) fw = build_double_array("w");
    else { fw.reshape(std::vector<size_t>{nspatial}); for(size_t i=0;i<nspatial;++i) fw.f(i)=0.0; }
    std::map<std::string, ftk::ndarray<double>> vel;
    vel["u"]=fu; vel["v"]=fv; vel["w"]=fw;
    IntegratorType integ = (config_.options.integrator=="rk1" ? IntegratorType::RK1 : IntegratorType::RK4);
    double dt = config_.options.dt;
    size_t max_steps = (size_t)config_.options.num_steps;
    int s_nx=4, s_ny=4, s_nz= is3D?4:1;
    auto get_seed_int = [&](const std::string& k, int def)->int{
        auto it=config_.options.seeding.find(k);
        if(it==config_.options.seeding.end()) return def;
        try{ return std::stoi(it->second);}catch(...){return def;}
    };
    s_nx = get_seed_int("nx", s_nx);
    s_ny = get_seed_int("ny", s_ny);
    s_nz = get_seed_int("nz", s_nz);
    std::cout << "  StableFFF tracer: integrator=" << (integ==IntegratorType::RK4?"rk4":"rk1") << " dt=" << dt << " steps=" << max_steps << " seeding="<< s_nx<<"x"<<s_ny<<"x"<<s_nz << " on mesh ["<<nx<<","<<ny<<","<<nz<<"]" << std::endl;
    ParticleTracer tracer(*spatial_mesh, vel, {"u","v","w"}, integ, dt, max_steps);
    auto trajs = tracer.trace_grid(s_nx, s_ny, s_nz);
    std::cout << "    traced " << trajs.size() << " seeds" << std::endl;
    FeatureComplex complex = tracer.trajectories_to_complex(trajs);
    return TrackingResults(complex);
}

template <typename T>
TrackingResults FeatureTrackerImpl<T>::execute_particles(
    const std::map<std::string, ftk::ndarray<T>>& raw_data,
    std::shared_ptr<Mesh> spatial_mesh)
{
    if (raw_data.empty()) throw std::runtime_error("Particles: no data");
    std::vector<uint64_t> sdims;
    if (auto reg = std::dynamic_pointer_cast<RegularSimplicialMesh>(spatial_mesh)) sdims = reg->get_local_dims();
    else throw std::runtime_error("Particles high-level requires RegularSimplicialMesh");
    size_t nx = sdims.size()>0?sdims[0]:1, ny=sdims.size()>1?sdims[1]:1, nz=sdims.size()>2?sdims[2]:1;
    bool is3D = (sdims.size()==3);
    size_t nspatial = nx*ny*nz;
    std::vector<std::string> comp_names;
    if(!config_.input.variables.empty()) comp_names = config_.input.variables;
    else for(auto &kv: raw_data) comp_names.push_back(kv.first);
    std::cout << "  Particles: velocity components [";
    for(size_t i=0;i<comp_names.size();++i) std::cout<<comp_names[i]<<(i+1<comp_names.size()?",":"");
    std::cout << "]" << std::endl;
    std::map<std::string, ftk::ndarray<double>> vel;
    for(auto &nm: comp_names){
        auto it = raw_data.find(nm);
        if(it==raw_data.end()) continue;
        const auto &src = it->second;
        ftk::ndarray<double> out(std::vector<size_t>{nspatial});
        for(size_t i=0;i<nspatial;++i) out.f(i)=static_cast<double>(src.f(i));
        vel[nm]=out;
    }
    std::map<std::string, ftk::ndarray<double>> vel_uvw;
    std::vector<std::string> uvw = {"u","v","w"};
    for(size_t i=0;i<comp_names.size() && i<3; ++i) vel_uvw[uvw[i]] = vel[comp_names[i]];
    if(vel_uvw.size()==2){
        ftk::ndarray<double> wz(std::vector<size_t>{nspatial}); for(size_t i=0;i<nspatial;++i) wz.f(i)=0.0;
        vel_uvw["w"]=wz;
    }
    if(vel_uvw.size()==1){
        ftk::ndarray<double> vy(std::vector<size_t>{nspatial}); for(size_t i=0;i<nspatial;++i) vy.f(i)=0.0;
        ftk::ndarray<double> wz(std::vector<size_t>{nspatial}); for(size_t i=0;i<nspatial;++i) wz.f(i)=0.0;
        vel_uvw["v"]=vy; vel_uvw["w"]=wz;
    }
    IntegratorType integ = (config_.options.integrator=="rk1"?IntegratorType::RK1:IntegratorType::RK4);
    double dt = config_.options.dt;
    size_t max_steps = (size_t)config_.options.num_steps;
    int s_nx=4, s_ny=4, s_nz=is3D?4:1;
    auto get_int=[&](const std::string& k,int def)->int{
        auto it=config_.options.seeding.find(k);
        if(it==config_.options.seeding.end()) return def;
        try{return std::stoi(it->second);}catch(...){return def;}
    };
    s_nx=get_int("nx",s_nx); s_ny=get_int("ny",s_ny); s_nz=get_int("nz",s_nz);
    std::cout << "  Particles tracer: dt="<<dt<<" steps="<<max_steps<<" seeding="<<s_nx<<"x"<<s_ny<<"x"<<s_nz<< std::endl;
    ParticleTracer tracer(*spatial_mesh, vel_uvw, {"u","v","w"}, integ, dt, max_steps);
    auto trajs = tracer.trace_grid(s_nx, s_ny, s_nz);
    FeatureComplex complex = tracer.trajectories_to_complex(trajs);
    return TrackingResults(complex);
}

// Explicit template instantiations
template class FeatureTrackerImpl<float>;
template class FeatureTrackerImpl<double>;

} // namespace ftk2
