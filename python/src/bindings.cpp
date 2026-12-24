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
#include <set>
#include <cstring>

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
    nd.reshapef(shape);

    size_t total = nd.nelem();
    if (total == 0) return nd;

    std::vector<size_t> f_strides(shape.size(), 1);
    for (size_t i = 1; i < shape.size(); ++i)
        f_strides[i] = f_strides[i-1] * shape[i-1];

    std::vector<ssize_t> np_strides_elem(info.ndim);
    for (int i = 0; i < info.ndim; ++i)
        np_strides_elem[i] = info.strides[i] / static_cast<ssize_t>(sizeof(T));

    T* src = static_cast<T*>(info.ptr);
    T* dst = static_cast<T*>(nd.pdata());

    std::vector<size_t> idx(shape.size(), 0);
    for (size_t flat = 0; flat < total; ++flat) {
        ssize_t np_off = 0;
        size_t f_off = 0;
        for (size_t d = 0; d < shape.size(); ++d) {
            np_off += static_cast<ssize_t>(idx[d]) * np_strides_elem[d];
            f_off  += idx[d] * f_strides[d];
        }
        dst[f_off] = src[np_off];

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
// FeatureComplex -> numpy structured arrays
// ---------------------------------------------------------------------------

py::dict complex_to_numpy(const FeatureComplex& complex, std::shared_ptr<Mesh> mesh = nullptr) {
    py::module np = py::module::import("numpy");
    size_t n = complex.vertices.size();
    py::dict result;

    // --- vertices structured array: track_id, type, scalar, simplex_dim ---
    py::list fields;
    fields.append(py::make_tuple("track_id", "u8"));
    fields.append(py::make_tuple("type", "u4"));
    fields.append(py::make_tuple("scalar", "f4"));
    fields.append(py::make_tuple("simplex_dim", "i4"));
    py::object dt = np.attr("dtype")(fields);
    py::object vertices_arr = np.attr("zeros")(py::cast(n), dt);
    for (size_t i = 0; i < n; ++i) {
        py::tuple tup = py::make_tuple(
            complex.vertices[i].track_id,
            complex.vertices[i].type,
            complex.vertices[i].scalar,
            complex.vertices[i].simplex.dimension
        );
        vertices_arr[py::cast(i)] = tup;
    }
    result["vertices"] = vertices_arr;

    // --- simplex_vertices: (n, 5) uint64 array, padded with UINT64_MAX ---
    {
        std::vector<ssize_t> shape = { (ssize_t)n, (ssize_t)5 };
        py::array_t<uint64_t> simplex_arr(shape);
        auto buf = simplex_arr.request();
        uint64_t* ptr = static_cast<uint64_t*>(buf.ptr);
        for (size_t i = 0; i < n; ++i) {
            int dim = complex.vertices[i].simplex.dimension;
            for (int j = 0; j < 5; ++j) {
                if (j <= dim) ptr[i*5 + j] = complex.vertices[i].simplex.vertices[j];
                else ptr[i*5 + j] = static_cast<uint64_t>(-1);
            }
        }
        result["simplex_vertices"] = simplex_arr;
    }

    // --- barycentric_coords: (n, 3, 16) float32 if needed ---
    {
        std::vector<ssize_t> shape = { (ssize_t)n, (ssize_t)3, (ssize_t)16 };
        py::array_t<float> bary_arr(shape);
        auto buf = bary_arr.request();
        float* ptr = static_cast<float*>(buf.ptr);
        // bary_arr is C-order: index = i*48 + k*16 + m
        for (size_t i = 0; i < n; ++i) {
            for (int k = 0; k < 3; ++k) {
                for (int m = 0; m < 16; ++m) {
                    ptr[i*48 + k*16 + m] = complex.vertices[i].barycentric_coords[k][m];
                }
            }
        }
        result["barycentric_coords"] = bary_arr;
    }

    // --- positions: (n, ndim) float64 from mesh interpolation if mesh provided ---
    if (mesh) {
        int ndim = mesh->get_total_dimension();
        if (ndim == 0) ndim = mesh->get_spatial_dimension();
        // Use last known ndim; fallback to 3
        if (ndim <= 0) ndim = 3;
        std::vector<ssize_t> shape = { (ssize_t)n, (ssize_t)ndim };
        py::array_t<double> pos_arr(shape);
        auto buf = pos_arr.request();
        double* ptr = static_cast<double*>(buf.ptr);
        for (size_t i = 0; i < n; ++i) {
            const auto& el = complex.vertices[i];
            std::vector<double> phys(ndim, 0.0);
            for (int vi = 0; vi <= el.simplex.dimension; ++vi) {
                auto vc = mesh->get_vertex_coordinates(el.simplex.vertices[vi]);
                float w = el.barycentric_coords[0][vi];
                for (int d = 0; d < ndim && d < (int)vc.size(); ++d) {
                    phys[d] += static_cast<double>(w) * vc[d];
                }
            }
            for (int d = 0; d < ndim; ++d) {
                ptr[i*ndim + d] = phys[d];
            }
        }
        result["positions"] = pos_arr;
        result["positions_dim"] = ndim;
    } else {
        // No mesh: provide empty positions with hint
        std::vector<ssize_t> shape = { (ssize_t)n, (ssize_t)0 };
        py::array_t<double> empty(shape);
        result["positions"] = empty;
    }

    // --- connectivity: each dimension as numpy array ---
    py::dict connectivity;
    for (auto &c : complex.connectivity) {
        int dim = c.dimension;
        int npts = dim + 1;
        size_t n_cells = (npts > 0) ? c.indices.size() / npts : 0;
        std::vector<ssize_t> shape;
        if (n_cells > 0) shape = { (ssize_t)n_cells, (ssize_t)npts };
        else shape = { (ssize_t)0, (ssize_t)npts };
        py::array_t<uint32_t> arr(shape);
        if (n_cells > 0) {
            auto buf = arr.request();
            uint32_t* ptr = static_cast<uint32_t*>(buf.ptr);
            for (size_t k = 0; k < c.indices.size(); ++k) ptr[k] = c.indices[k];
        }
        std::string key;
        if (dim == 0) key = "verts";
        else if (dim == 1) key = "edges";
        else if (dim == 2) key = "triangles";
        else if (dim == 3) key = "tets";
        else key = "dim" + std::to_string(dim);
        connectivity[key.c_str()] = arr;
        // Also store by integer key for programmatic access
        connectivity[py::cast(dim)] = arr;
    }
    result["connectivity"] = connectivity;

    // --- flat cell indices arrays for backwards compat ---
    py::list conn_list;
    for (auto &c : complex.connectivity) {
        py::dict cd;
        cd["dimension"] = c.dimension;
        std::vector<ssize_t> shape = { (ssize_t)c.indices.size() };
        py::array_t<uint32_t> idx_arr(shape);
        if (!c.indices.empty()) {
            auto buf = idx_arr.request();
            uint32_t* ptr = static_cast<uint32_t*>(buf.ptr);
            for (size_t k = 0; k < c.indices.size(); ++k) ptr[k] = c.indices[k];
        }
        cd["indices"] = idx_arr;
        conn_list.append(cd);
    }
    result["connectivity_list"] = conn_list;

    result["num_vertices"] = n;
    // Count edges etc for quick access
    for (auto &c : complex.connectivity) {
        if (c.dimension == 1) result["num_edges"] = c.indices.size() / 2;
        if (c.dimension == 2) result["num_triangles"] = c.indices.size() / 3;
    }
    return result;
}

// Helper for TrackingResults
py::dict tracking_results_to_numpy(const TrackingResults& results, std::shared_ptr<Mesh> mesh = nullptr) {
    return complex_to_numpy(results.get_complex(), mesh);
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
        py::list simplex_verts;
        for (int i = 0; i <= v.simplex.dimension; ++i)
            simplex_verts.append(v.simplex.vertices[i]);
        d["simplex_dimension"] = v.simplex.dimension;
        d["simplex_vertices"] = simplex_verts;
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

    // ----- Low-level mesh types -----
    py::class_<Simplex>(m, "Simplex")
        .def(py::init<>())
        .def_readwrite("dimension", &Simplex::dimension)
        .def_property("vertices",
            [](const Simplex& s) {
                py::list l;
                for (int i = 0; i <= s.dimension; ++i) l.append(s.vertices[i]);
                return l;
            },
            [](Simplex& s, py::list l) {
                s.dimension = (int)py::len(l) - 1;
                for (int i = 0; i <= s.dimension && i < 5; ++i) s.vertices[i] = py::cast<uint64_t>(l[i]);
            })
        .def("__repr__", [](const Simplex& s) {
            std::string r = "Simplex(dim=" + std::to_string(s.dimension) + ", verts=[";
            for (int i = 0; i <= s.dimension; ++i) {
                if (i) r += ",";
                r += std::to_string(s.vertices[i]);
            }
            r += "])";
            return r;
        });

    py::class_<FeatureElement>(m, "FeatureElement")
        .def(py::init<>())
        .def_readwrite("simplex", &FeatureElement::simplex)
        .def_readwrite("track_id", &FeatureElement::track_id)
        .def_readwrite("type", &FeatureElement::type)
        .def_readwrite("scalar", &FeatureElement::scalar)
        .def_property("barycentric_coords",
            [](const FeatureElement& e) {
                std::vector<ssize_t> shape = {3, 16};
                py::array_t<float> arr(shape);
                auto buf = arr.request();
                float* ptr = static_cast<float*>(buf.ptr);
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 16; ++j) ptr[i*16+j] = e.barycentric_coords[i][j];
                return arr;
            },
            [](FeatureElement& e, py::array_t<float> arr) {
                auto buf = arr.request();
                float* ptr = static_cast<float*>(buf.ptr);
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 16; ++j) e.barycentric_coords[i][j] = ptr[i*16+j];
            })
        .def("__repr__", [](const FeatureElement& e) {
            return "<FeatureElement track_id=" + std::to_string(e.track_id) + " type=" + std::to_string(e.type) + ">";
        });

    py::class_<FeatureComplex::SimplexIndices>(m, "SimplexIndices")
        .def(py::init<>())
        .def_readwrite("dimension", &FeatureComplex::SimplexIndices::dimension)
        .def_readwrite("indices", &FeatureComplex::SimplexIndices::indices);

    py::class_<FeatureComplex>(m, "FeatureComplex")
        .def(py::init<>())
        .def_readwrite("vertices", &FeatureComplex::vertices)
        .def_readwrite("connectivity", &FeatureComplex::connectivity)
        .def("sort", &FeatureComplex::sort)
        .def("num_vertices", [](const FeatureComplex& c){ return c.vertices.size(); })
        .def("__repr__", [](const FeatureComplex& c){
            return "<FeatureComplex vertices=" + std::to_string(c.vertices.size()) + " connectivity=" + std::to_string(c.connectivity.size()) + ">";
        });

    // Abstract Mesh base
    py::class_<Mesh, std::shared_ptr<Mesh>>(m, "Mesh")
        .def("get_num_vertices", &Mesh::get_num_vertices)
        .def("get_spatial_dimension", &Mesh::get_spatial_dimension)
        .def("get_total_dimension", &Mesh::get_total_dimension)
        .def("get_vertex_coordinates", &Mesh::get_vertex_coordinates);

    py::class_<RegularSimplicialMesh, Mesh, std::shared_ptr<RegularSimplicialMesh>>(m, "RegularSimplicialMesh")
        .def(py::init<const std::vector<uint64_t>&>())
        .def(py::init<const std::vector<uint64_t>&, const std::vector<uint64_t>&, const std::vector<uint64_t>&>(),
            py::arg("dims"), py::arg("offset")=std::vector<uint64_t>{}, py::arg("global_dims")=std::vector<uint64_t>{})
        .def("get_local_dims", &RegularSimplicialMesh::get_local_dims)
        .def("get_offset", &RegularSimplicialMesh::get_offset)
        .def("get_global_dims", &RegularSimplicialMesh::get_global_dims);

    py::class_<ExtrudedSimplicialMesh, Mesh, std::shared_ptr<ExtrudedSimplicialMesh>>(m, "ExtrudedSimplicialMesh")
        .def(py::init<std::shared_ptr<Mesh>, uint64_t>(), py::arg("base_mesh"), py::arg("n_layers")=0)
        .def("get_base_mesh", &ExtrudedSimplicialMesh::get_base_mesh)
        .def("get_n_layers", &ExtrudedSimplicialMesh::get_n_layers);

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
        })
        .def("to_numpy", [](const TrackingResults &r, std::shared_ptr<Mesh> mesh) {
            return tracking_results_to_numpy(r, mesh);
        }, py::arg("mesh")=nullptr, "Convert TrackingResults to numpy structured arrays via FeatureComplex")
        .def("complex_to_numpy", [](const TrackingResults &r, std::shared_ptr<Mesh> mesh) {
            return complex_to_numpy(r.get_complex(), mesh);
        }, py::arg("mesh")=nullptr);

    // ----- FeatureTracker -----
    py::class_<FeatureTracker, std::unique_ptr<FeatureTracker, py::nodelete>>(m, "FeatureTracker")
        .def_static("create", [](const TrackingConfig &config) {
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

    // ----- FeatureComplex -> numpy -----
    m.def("complex_to_numpy", &complex_to_numpy,
          py::arg("complex"), py::arg("mesh")=nullptr,
          "Convert FeatureComplex vertices/cells to numpy structured arrays.\n\n"
          "Returns dict with keys: vertices (structured array track_id/type/scalar/simplex_dim),\n"
          "simplex_vertices (n,5) uint64, barycentric_coords (n,3,16) float32,\n"
          "positions (n, ndim) float64 if mesh provided, connectivity (dict of arrays).");
    m.def("tracking_results_to_numpy", &tracking_results_to_numpy,
          py::arg("results"), py::arg("mesh")=nullptr,
          "Convert TrackingResults to numpy via FeatureComplex.");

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
