#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <ftk2/high_level/tracking_config.hpp>
#include <ftk2/high_level/feature_tracker.hpp>
#include <ftk2/core/complex.hpp>
#include <ftk2/core/feature.hpp>
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/predicate.hpp>
#include <ftk2/core/engine.hpp>
#include <ndarray/ndarray.hh>

#include <memory>
#include <string>
#include <vector>
#include <map>

namespace py = pybind11;
using namespace ftk2;

// ---------------------------------------------------------------------------
// ndarray conversion helpers
// ---------------------------------------------------------------------------

template <typename T>
ftk::ndarray<T> ndarray_from_numpy(py::array_t<T, py::array::c_style | py::array::forcecast> arr) {
    py::buffer_info info = arr.request();
    std::vector<size_t> shape;
    shape.reserve(info.ndim);
    for (auto s : info.shape) shape.push_back(static_cast<size_t>(s));

    ftk::ndarray<T> nd;
    // Use Fortran-order reshape: ndarray's reshapef expects Fortran ordering
    // (first index contiguous). We will copy element-wise respecting strides.
    nd.reshapef(shape);

    // Copy with stride handling: info.strides are bytes, convert to element count
    // We iterate over linear index in ndarray's (Fortran) order and compute
    // corresponding numpy offset via C-order strides.
    // Simpler: iterate over all elements using multi-index in C-order shape,
    // then use ndarray's Fortran indexing to place.
    // For nd Fortran array with shape [d0,d1,d2,...], index = sum idx[i]*stride_f[i]
    // where stride_f[0]=1, stride_f[i]=prod(shape[0..i-1]).
    // Numpy C-order: stride_c[i] = info.strides[i] / sizeof(T) in elements.
    // We can iterate over all elements via flat C-order iteration and map.

    size_t total = nd.nelem();
    if (total == 0) return nd;

    // Build Fortran strides for ndarray
    std::vector<size_t> f_strides(shape.size(), 1);
    for (size_t i = 1; i < shape.size(); ++i)
        f_strides[i] = f_strides[i-1] * shape[i-1];

    // Build numpy element strides
    std::vector<ssize_t> np_strides_elem(info.ndim);
    for (int i = 0; i < info.ndim; ++i)
        np_strides_elem[i] = info.strides[i] / static_cast<ssize_t>(sizeof(T));

    T* src = static_cast<T*>(info.ptr);
    T* dst = static_cast<T*>(nd.pdata());

    // Iterate over all elements using multi-index counting in C-order
    // Use flat index in C-order (row-major): last index varies fastest
    // Compute C-order flat -> multi-index -> numpy offset -> fortran offset
    // Instead brute-force: iterate flat 0..total-1, decompose to C-order indices
    std::vector<size_t> idx(shape.size(), 0);
    for (size_t flat = 0; flat < total; ++flat) {
        // Decompose flat (C-order) into indices: flat = sum idx[i]*c_stride[i]
        // c_stride[i] = prod(shape[i+1..end])
        // We can increment idx like odometer with last dim fastest
        // Compute offsets for this idx
        ssize_t np_off = 0;
        size_t f_off = 0;
        for (size_t d = 0; d < shape.size(); ++d) {
            np_off += static_cast<ssize_t>(idx[d]) * np_strides_elem[d];
            f_off  += idx[d] * f_strides[d];
        }
        dst[f_off] = src[np_off];

        // Increment idx (C-order: last dim fastest)
        for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
            idx[d]++;
            if (idx[d] < shape[d]) break;
            idx[d] = 0;
        }
    }

    return nd;
}

template <typename T>
py::array_t<T> ndarray_to_numpy(const ftk::ndarray<T>& nd) {
    auto shape = nd.shapef();
    std::vector<ssize_t> py_shape(shape.begin(), shape.end());
    // Create numpy array with same shape, C-order (default)
    // Copy from Fortran-order ndarray to C-order numpy element-wise
    py::array_t<T> arr(py_shape);
    py::buffer_info info = arr.request();
    T* dst = static_cast<T*>(info.ptr);
    const T* src = static_cast<const T*>(nd.pdata());

    size_t total = nd.nelem();
    if (total == 0) return arr;

    std::vector<size_t> f_strides(shape.size(), 1);
    for (size_t i = 1; i < shape.size(); ++i)
        f_strides[i] = f_strides[i-1] * shape[i-1];

    std::vector<ssize_t> np_strides_elem(info.ndim);
    for (int i = 0; i < info.ndim; ++i)
        np_strides_elem[i] = info.strides[i] / static_cast<ssize_t>(sizeof(T));

    std::vector<size_t> idx(shape.size(), 0);
    for (size_t flat = 0; flat < total; ++flat) {
        ssize_t np_off = 0;
        size_t f_off = 0;
        for (size_t d = 0; d < shape.size(); ++d) {
            np_off += static_cast<ssize_t>(idx[d]) * np_strides_elem[d];
            f_off  += idx[d] * f_strides[d];
        }
        dst[np_off] = src[f_off];
        for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
            idx[d]++;
            if (idx[d] < shape[d]) break;
            idx[d] = 0;
        }
    }
    return arr;
}

// ---------------------------------------------------------------------------
// Convenience: track critical points from numpy arrays (low-level engine path)
// ---------------------------------------------------------------------------

py::dict track_critical_points_from_arrays(
    py::array_t<double> vector_field,
    std::vector<uint64_t> dims,
    int n_timesteps = 1,
    const std::string& field_type = "flow")
{
    // vector_field expected shape: [ncomp, nx, ny, (nz,) nt] or [ncomp, nx*ny*nz*nt] flattened variant
    // For simplicity, require the caller to pass dims + n_timesteps and array with nd = dims.size()+2
    // e.g. 2D: shape [2, nx, ny, nt], 3D: [3, nx, ny, nz, nt]
    auto nd = ndarray_from_numpy<double>(vector_field);
    int ndims = nd.nd();
    (void)ndims;

    // Build mesh
    auto spatial_dims = dims;
    std::shared_ptr<Mesh> spatial_mesh = std::make_shared<RegularSimplicialMesh>(spatial_dims);
    std::shared_ptr<Mesh> mesh;
    if (n_timesteps > 1) {
        mesh = std::make_shared<ExtrudedSimplicialMesh>(spatial_mesh, n_timesteps - 1);
    } else {
        mesh = std::make_shared<ExtrudedSimplicialMesh>(spatial_mesh, 0);
    }

    // Build data map
    std::map<std::string, ftk::ndarray<double>> data;
    data["vec"] = nd;

    // Create predicate
    int spatial_dim = static_cast<int>(dims.size());
    FeatureComplex complex;

    if (spatial_dim == 2) {
        CriticalPointPredicate<2, double> pred;
        pred.use_multicomponent = true;
        pred.vector_var_name = "vec";
        if (field_type == "gradient") {
            // Gradient: keep default; classification will use Hessian path if available
        }
        SimplicialEngine<double, CriticalPointPredicate<2, double>> engine(mesh, pred);
        engine.execute(data);
        complex = engine.get_complex();
    } else if (spatial_dim == 3) {
        CriticalPointPredicate<3, double> pred;
        pred.use_multicomponent = true;
        pred.vector_var_name = "vec";
        SimplicialEngine<double, CriticalPointPredicate<3, double>> engine(mesh, pred);
        engine.execute(data);
        complex = engine.get_complex();
    } else {
        throw std::invalid_argument("dims must be 2D or 3D");
    }

    py::dict result;
    result["num_vertices"] = complex.vertices.size();
    result["num_edges"] = 0;
    for (auto &c : complex.connectivity) if (c.dimension == 1) result["num_edges"] = c.indices.size() / 2;

    // Extract per-vertex info
    py::list vertices;
    for (auto &v : complex.vertices) {
        py::dict d;
        d["track_id"] = v.track_id;
        d["type"] = v.type;
        d["scalar"] = v.scalar;
        // Simplex vertices
        py::list simplex_verts;
        for (int i = 0; i <= v.simplex.dimension; ++i)
            simplex_verts.append(v.simplex.vertices[i]);
        d["simplex_dimension"] = v.simplex.dimension;
        d["simplex_vertices"] = simplex_verts;
        // Coordinates via mesh
        auto coords = mesh->get_vertex_coordinates(v.simplex.vertices[0]);
        py::list pos;
        for (auto c : coords) pos.append(c);
        d["position"] = pos;
        vertices.append(d);
    }
    result["vertices"] = vertices;
    return result;
}

PYBIND11_MODULE(_ftk2, m) {
    m.doc() = "FTK2 feature tracking - Python bindings";

    // ----- Enums -----
    py::enum_<FeatureType>(m, "FeatureType")
        .value("CriticalPoints", FeatureType::CriticalPoints)
        .value("Levelsets", FeatureType::Levelsets)
        .value("Fibers", FeatureType::Fibers)
        .value("TDGLVortex", FeatureType::TDGLVortex)
        .value("ApproxParallelVectors", FeatureType::ApproxParallelVectors)
        .value("SujadiHaimes", FeatureType::SujadiHaimes)
        .value("LevyDeganiSeginer", FeatureType::LevyDeganiSeginer)
        .value("ExactParallelVectors", FeatureType::ExactParallelVectors)
        .value("CriticalLines", FeatureType::CriticalLines)
        .export_values();

    py::enum_<InputType>(m, "InputType")
        .value("Scalar", InputType::Scalar)
        .value("Vector", InputType::Vector)
        .value("GradientVector", InputType::GradientVector)
        .value("MultiScalar", InputType::MultiScalar)
        .value("Complex", InputType::Complex)
        .value("PairedVectors", InputType::PairedVectors)
        .export_values();

    py::enum_<DataSourceType>(m, "DataSourceType")
        .value("Stream", DataSourceType::Stream)
        .value("Arrays", DataSourceType::Arrays)
        .value("VTU", DataSourceType::VTU)
        .value("Synthetic", DataSourceType::Synthetic)
        .export_values();

    py::enum_<Backend>(m, "Backend")
        .value("CPU", Backend::CPU)
        .value("CUDA", Backend::CUDA)
        .value("MPI", Backend::MPI)
        .export_values();

    py::enum_<Precision>(m, "Precision")
        .value("Float", Precision::Float)
        .value("Double", Precision::Double)
        .export_values();

    py::enum_<MeshType>(m, "MeshType")
        .value("Regular", MeshType::Regular)
        .value("Unstructured", MeshType::Unstructured)
        .value("Extruded", MeshType::Extruded)
        .export_values();

    py::enum_<OutputType>(m, "OutputType")
        .value("Discrete", OutputType::Discrete)
        .value("Traced", OutputType::Traced)
        .value("Sliced", OutputType::Sliced)
        .value("Intercepted", OutputType::Intercepted)
        .export_values();

    // ----- Config sub-structs -----
    py::class_<InputConfig>(m, "InputConfig")
        .def(py::init<>())
        .def_readwrite("type", &InputConfig::type)
        .def_readwrite("variables", &InputConfig::variables)
        .def_readwrite("field_type", &InputConfig::field_type)
        .def_readwrite("scalar_field", &InputConfig::scalar_field)
        .def_readwrite("field_map", &InputConfig::field_map)
        .def_readwrite("vector_u", &InputConfig::vector_u)
        .def_readwrite("vector_v", &InputConfig::vector_v)
        .def("validate", &InputConfig::validate);

    py::class_<DataConfig>(m, "DataConfig")
        .def(py::init<>())
        .def_readwrite("source", &DataConfig::source)
        .def_readwrite("stream_yaml", &DataConfig::stream_yaml)
        .def_readwrite("vtu_pattern", &DataConfig::vtu_pattern)
        .def_readwrite("generator", &DataConfig::generator)
        .def_readwrite("generator_params", &DataConfig::generator_params)
        .def("validate", &DataConfig::validate);

    py::class_<MeshConfig>(m, "MeshConfig")
        .def(py::init<>())
        .def_readwrite("type", &MeshConfig::type)
        .def_readwrite("dimensions", &MeshConfig::dimensions)
        .def_readwrite("spacing", &MeshConfig::spacing)
        .def_readwrite("origin", &MeshConfig::origin)
        .def_readwrite("mesh_file", &MeshConfig::mesh_file)
        .def("validate", &MeshConfig::validate);

    py::class_<ExecutionConfig>(m, "ExecutionConfig")
        .def(py::init<>())
        .def_readwrite("backend", &ExecutionConfig::backend)
        .def_readwrite("precision", &ExecutionConfig::precision)
        .def_readwrite("num_threads", &ExecutionConfig::num_threads)
        .def_readwrite("streaming", &ExecutionConfig::streaming)
        .def_readwrite("streaming_threshold", &ExecutionConfig::streaming_threshold)
        .def_readwrite("streaming_progress", &ExecutionConfig::streaming_progress)
        .def("validate", &ExecutionConfig::validate);

    py::class_<AttributeConfig>(m, "AttributeConfig")
        .def(py::init<>())
        .def_readwrite("name", &AttributeConfig::name)
        .def_readwrite("source", &AttributeConfig::source)
        .def_readwrite("type", &AttributeConfig::type)
        .def_readwrite("component", &AttributeConfig::component)
        .def("validate", &AttributeConfig::validate);

    py::class_<OutputConfig>(m, "OutputConfig")
        .def(py::init<>())
        .def_readwrite("type", &OutputConfig::type)
        .def_readwrite("filename", &OutputConfig::filename)
        .def_readwrite("trajectories", &OutputConfig::trajectories)
        .def_readwrite("format", &OutputConfig::format)
        .def_readwrite("statistics", &OutputConfig::statistics)
        .def_readwrite("attributes", &OutputConfig::attributes)
        .def("validate", &OutputConfig::validate);

    py::class_<FeatureOptions>(m, "FeatureOptions")
        .def(py::init<>())
        .def_readwrite("line_type", &FeatureOptions::line_type)
        .def_readwrite("integrator", &FeatureOptions::integrator)
        .def_readwrite("num_steps", &FeatureOptions::num_steps)
        .def_readwrite("dt", &FeatureOptions::dt)
        .def_readwrite("seeding", &FeatureOptions::seeding)
        .def_readwrite("min_winding", &FeatureOptions::min_winding)
        .def_readwrite("threshold", &FeatureOptions::threshold)
        .def_readwrite("w2_threshold", &FeatureOptions::w2_threshold)
        .def_readwrite("auto_compute_vorticity", &FeatureOptions::auto_compute_vorticity)
        .def_readwrite("filter_mode", &FeatureOptions::filter_mode)
        .def_readwrite("filter_percentile", &FeatureOptions::filter_percentile);

    py::class_<TrackingConfig>(m, "TrackingConfig")
        .def(py::init<>())
        .def_readwrite("feature", &TrackingConfig::feature)
        .def_readwrite("dimension", &TrackingConfig::dimension)
        .def_readwrite("input", &TrackingConfig::input)
        .def_readwrite("data", &TrackingConfig::data)
        .def_readwrite("mesh", &TrackingConfig::mesh)
        .def_readwrite("execution", &TrackingConfig::execution)
        .def_readwrite("output", &TrackingConfig::output)
        .def_readwrite("options", &TrackingConfig::options)
        .def("validate", &TrackingConfig::validate)
        .def_static("from_yaml", &TrackingConfig::from_yaml, py::arg("path"),
                    "Load TrackingConfig from YAML file")
        .def("to_yaml", &TrackingConfig::to_yaml, py::arg("path"),
             "Save TrackingConfig to YAML file")
        .def("__repr__", [](const TrackingConfig &c) {
            return "<TrackingConfig feature=" + TrackingConfig::feature_type_to_string(c.feature)
                 + " dimension=" + std::to_string(c.dimension) + ">";
        });

    // ----- TrackingResults -----
    py::class_<TrackingResults>(m, "TrackingResults")
        .def(py::init<>())
        .def("num_vertices", &TrackingResults::num_vertices)
        .def("get_complex", &TrackingResults::get_complex, py::return_value_policy::copy)
        .def("num_trajectories", [](const TrackingResults &r) {
            // Count unique track_ids
            std::set<uint64_t> ids;
            for (auto &v : r.get_complex().vertices) ids.insert(v.track_id);
            return ids.size();
        })
        .def("get_track_ids", [](const TrackingResults &r) {
            std::set<uint64_t> ids;
            for (auto &v : r.get_complex().vertices) ids.insert(v.track_id);
            py::list out;
            for (auto id : ids) out.append(id);
            return out;
        })
        .def("to_dict", [](const TrackingResults &r) {
            const auto &complex = r.get_complex();
            py::dict d;
            d["num_vertices"] = complex.vertices.size();
            py::list verts;
            for (auto &v : complex.vertices) {
                py::dict vd;
                vd["track_id"] = v.track_id;
                vd["type"] = v.type;
                vd["scalar"] = v.scalar;
                vd["simplex_dimension"] = v.simplex.dimension;
                py::list sverts;
                for (int i = 0; i <= v.simplex.dimension; ++i)
                    sverts.append(v.simplex.vertices[i]);
                vd["simplex_vertices"] = sverts;
                verts.append(vd);
            }
            d["vertices"] = verts;
            // Connectivity
            py::list conns;
            for (auto &c : complex.connectivity) {
                py::dict cd;
                cd["dimension"] = c.dimension;
                py::list idx;
                for (auto i : c.indices) idx.append(i);
                cd["indices"] = idx;
                conns.append(cd);
            }
            d["connectivity"] = conns;
            return d;
        });

    // ----- FeatureTracker -----
    py::class_<FeatureTracker, std::unique_ptr<FeatureTracker, py::nodelete>>(m, "FeatureTracker")
        .def_static("create", [](const TrackingConfig &config) {
            // FeatureTracker::create returns unique_ptr; release for pybind
            auto ptr = FeatureTracker::create(config);
            return ptr.release();
        }, py::return_value_policy::take_ownership, py::arg("config"))
        .def_static("from_yaml", [](const std::string &path) {
            auto ptr = FeatureTracker::from_yaml(path);
            return ptr.release();
        }, py::return_value_policy::take_ownership, py::arg("path"))
        .def("execute", &FeatureTracker::execute)
        .def("get_config", &FeatureTracker::get_config, py::return_value_policy::reference_internal)
        .def("get_output_path", &FeatureTracker::get_output_path);

    // ----- Free functions: ndarray conversions -----
    m.def("ndarray_from_numpy_double", &ndarray_from_numpy<double>,
          py::arg("array"), "Convert numpy array to ftk2 ndarray (double) - for testing");
    m.def("ndarray_from_numpy_float", &ndarray_from_numpy<float>,
          py::arg("array"), "Convert numpy array to ftk2 ndarray (float) - for testing");
    m.def("ndarray_to_numpy_double", [](const py::array_t<double> &arr) {
            auto nd = ndarray_from_numpy<double>(arr);
            return ndarray_to_numpy<double>(nd);
          }, py::arg("array"), "Round-trip numpy -> ndarray -> numpy (double)");

    // ----- Convenience: direct tracking from arrays -----
    m.def("track_critical_points", &track_critical_points_from_arrays,
          py::arg("vector_field"), py::arg("dims"), py::arg("n_timesteps") = 1,
          py::arg("field_type") = "flow",
          "Track critical points from numpy vector field.\n\n"
          "Parameters\n"
          "----------\n"
          "vector_field : ndarray, shape [ncomp, nx, ny, (nz,) nt]\n"
          "dims : list of spatial dimensions, e.g. [32, 32] or [16, 16, 16]\n"
          "n_timesteps : number of timesteps in last dimension\n"
          "field_type : 'flow' or 'gradient'\n");

    // Module version
    m.attr("__version__") = "0.1.0";
}
