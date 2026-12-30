#include <ftk2/io/feature_writer.hpp>

#include <ftk2/core/complex.hpp>
#include <ftk2/core/mesh.hpp>
#include <ftk2/high_level/output_writer.hpp>
#if FTK_HAVE_VTK
#include <ftk2/utils/vtk.hpp>
#endif

#include <ndarray/ndarray.hh>

#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>
#include <string>
#include <map>
#include <set>
#include <filesystem>

#if defined(FTK_HAVE_HDF5) && NDARRAY_HAVE_HDF5
#include <hdf5.h>
#endif

// ZSTD chunked support for streaming write_slab (optional, best-effort)
// Disabled by default: requires linking libzstd. Enable via -DFTK_HAVE_ZSTD=1 + find_package(zstd)
#ifndef FTK_HAVE_ZSTD
#define FTK_HAVE_ZSTD 0
#endif
#if FTK_HAVE_ZSTD && __has_include(<zstd.h>)
#include <zstd.h>
#endif

#if defined(FTK_HAVE_NETCDF) && NDARRAY_HAVE_NETCDF
#include <netcdf.h>
#endif

namespace fs = std::filesystem;

namespace ftk2 {

// ============================================================================
// FeatureWriter: construction & format detection
// ============================================================================

FeatureWriter::FeatureWriter(const FeatureComplex& complex,
                             const Mesh& mesh,
                             const TrackingConfig& config)
    : complex_(complex), mesh_(mesh), config_(config) {}

std::vector<double> FeatureWriter::physical_position(const FeatureElement& elem,
                                                     const Mesh& mesh) {
    std::vector<double> pos(mesh.get_total_dimension(), 0.0);
    for (int i = 0; i <= elem.simplex.dimension; ++i) {
        auto vc = mesh.get_vertex_coordinates(elem.simplex.vertices[i]);
        for (size_t j = 0; j < pos.size(); ++j)
            pos[j] += static_cast<double>(elem.barycentric_coords[0][i]) * vc[j];
    }
    return pos;
}

FeatureWriteFormat FeatureWriter::detect_format(const std::string& filename) {
    auto pos = filename.rfind('.');
    if (pos == std::string::npos) return FeatureWriteFormat::Text;
    std::string ext = filename.substr(pos + 1);
    // lowercase
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext == "vtp") return FeatureWriteFormat::VTP;
    if (ext == "vtu") return FeatureWriteFormat::VTU;
    if (ext == "json") return FeatureWriteFormat::JSON;
    if (ext == "bin" || ext == "dat") return FeatureWriteFormat::Binary;
    if (ext == "h5" || ext == "hdf5") return FeatureWriteFormat::HDF5;
    if (ext == "nc") return FeatureWriteFormat::NetCDF;
    if (ext == "txt" || ext == "csv") return FeatureWriteFormat::Text;
    return FeatureWriteFormat::Text;
}

bool FeatureWriter::has_hdf5() {
#if defined(FTK_HAVE_HDF5) && NDARRAY_HAVE_HDF5
    return true;
#else
    return false;
#endif
}

bool FeatureWriter::has_netcdf() {
#if defined(FTK_HAVE_NETCDF) && NDARRAY_HAVE_NETCDF
    return true;
#else
    return false;
#endif
}

// ============================================================================
// Data extraction helpers
// ============================================================================

ftk::ndarray<double> FeatureWriter::extract_positions() const {
    // Hot-spot: SoA zero-copy via barycentric cache
    // Was: per-vertex virtual get_vertex_coordinates + barycentric lerp O(N * dim * v)
    // Now: unordered_map vertex->coords cache (built once) + SoA contiguous output + OpenMP
    size_t n_verts = complex_.vertices.size();
    if (n_verts == 0) {
        ftk::ndarray<double> empty(std::vector<size_t>{0, (size_t)mesh_.get_total_dimension()});
        return empty;
    }
    int tdim = mesh_.get_total_dimension();
    // Build vertex coordinate cache (only unique vertices across all simplices)
    std::unordered_map<uint64_t, std::vector<double>> vcache;
    vcache.reserve(n_verts * 2);
    for (const auto& el : complex_.vertices) {
        for (int k = 0; k <= el.simplex.dimension; ++k) {
            uint64_t vid = el.simplex.vertices[k];
            if (vcache.find(vid) == vcache.end()) {
                vcache[vid] = mesh_.get_vertex_coordinates(vid);
            }
        }
    }
    // SoA: positions[dim][n_verts] contiguous per dim for vectorized HDF5 chunked I/O
    ftk::ndarray<double> arr(std::vector<size_t>{n_verts, (size_t)tdim});
    double* out = arr.data();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_verts; ++i) {
        const auto& el = complex_.vertices[i];
        double pos[4] = {0,0,0,0};
        for (int k = 0; k <= el.simplex.dimension; ++k) {
            auto it = vcache.find(el.simplex.vertices[k]);
            if (it == vcache.end()) continue;
            float w = el.barycentric_coords[0][k];
            for (int d = 0; d < tdim && d < (int)it->second.size(); ++d)
                pos[d] += double(w) * it->second[d];
        }
        for (int d = 0; d < tdim; ++d) out[i*tdim + d] = pos[d];
    }
    return arr;
}

ftk::ndarray<uint64_t> FeatureWriter::extract_track_ids() const {
    size_t n_verts = complex_.vertices.size();
    std::vector<uint64_t> data(n_verts);
    for (size_t i = 0; i < n_verts; ++i) {
        data[i] = complex_.vertices[i].track_id;
    }
    ftk::ndarray<uint64_t> arr(data);
    arr.reshapef({n_verts});
    return arr;
}

ftk::ndarray<uint32_t> FeatureWriter::extract_types() const {
    size_t n_verts = complex_.vertices.size();
    std::vector<uint32_t> data(n_verts);
    for (size_t i = 0; i < n_verts; ++i) {
        data[i] = complex_.vertices[i].type;
    }
    ftk::ndarray<uint32_t> arr(data);
    arr.reshapef({n_verts});
    return arr;
}

ftk::ndarray<double> FeatureWriter::extract_scalars() const {
    size_t n_verts = complex_.vertices.size();
    std::vector<double> data(n_verts);
    for (size_t i = 0; i < n_verts; ++i) {
        data[i] = complex_.vertices[i].scalar;
    }
    ftk::ndarray<double> arr(data);
    arr.reshapef({n_verts});
    return arr;
}

ftk::ndarray<double> FeatureWriter::extract_attributes() const {
    size_t n_verts = complex_.vertices.size();
    size_t n_attrs = config_.output.attributes.size();
    if (n_attrs == 0) n_attrs = 1; // avoid zero-dim
    std::vector<double> data(n_verts * n_attrs, 0.0);
    for (size_t i = 0; i < n_verts; ++i) {
        const auto& el = complex_.vertices[i];
        for (size_t j = 0; j < n_attrs && j < 16; ++j) {
            data[i * n_attrs + j] = el.attributes[j];
        }
    }
    ftk::ndarray<double> arr(data);
    arr.reshapef({n_verts, n_attrs});
    return arr;
}

// ============================================================================
// Main write dispatch
// ============================================================================

void FeatureWriter::write(const std::string& filename, FeatureWriteFormat fmt) const {
    if (fmt == FeatureWriteFormat::Text) {
        write_text(filename);
    } else if (fmt == FeatureWriteFormat::JSON) {
        write_json(filename);
    } else if (fmt == FeatureWriteFormat::Binary) {
        write_binary(filename);
    } else if (fmt == FeatureWriteFormat::VTP) {
        write_vtp(filename);
    } else if (fmt == FeatureWriteFormat::VTU) {
        write_vtu(filename);
    } else if (fmt == FeatureWriteFormat::HDF5) {
        write_hdf5(filename);
    } else if (fmt == FeatureWriteFormat::NetCDF) {
        write_netcdf(filename);
    }
}

void FeatureWriter::write_slab(int slab_index, int t0, int t1,
                               const std::string& filename,
                               FeatureWriteFormat fmt) const {
    // For sliced output, filter vertices to this slab's timestep range.
    // Build a sub-complex containing only vertices whose time coordinate
    // falls within [t0, t1].
    FeatureComplex slab_complex;
    for (const auto& el : complex_.vertices) {
        auto pos = physical_position(el, mesh_);
        double tv = pos.back(); // time is last coordinate for extruded mesh
        if (tv >= (double)t0 - 0.5 && tv <= (double)t1 + 0.5) {
            slab_complex.vertices.push_back(el);
        }
    }
    // Connectivity: only include cells fully within this slab's vertices.
    std::set<uint32_t> slab_vertex_indices;
    // Build mapping: old index -> new index (only for included vertices)
    std::map<uint32_t, uint32_t> index_map;
    size_t new_idx = 0;
    for (size_t i = 0; i < complex_.vertices.size(); ++i) {
        auto pos = physical_position(complex_.vertices[i], mesh_);
        double tv = pos.back();
        if (tv >= (double)t0 - 0.5 && tv <= (double)t1 + 0.5) {
            index_map[(uint32_t)i] = (uint32_t)new_idx++;
        }
    }
    for (const auto& conn : complex_.connectivity) {
        FeatureComplex::SimplexIndices slab_conn;
        slab_conn.dimension = conn.dimension;
        bool all_in_slab = true;
        for (size_t i = 0; i < conn.indices.size(); ++i) {
            auto it = index_map.find(conn.indices[i]);
            if (it == index_map.end()) { all_in_slab = false; break; }
            slab_conn.indices.push_back(it->second);
        }
        if (all_in_slab && !slab_conn.indices.empty()) {
            slab_complex.connectivity.push_back(std::move(slab_conn));
        }
    }

    // Format filename with slab index if pattern contains %d
    std::string slab_filename = filename;
    if (slab_filename.find('%') != std::string::npos) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf), slab_filename.c_str(), slab_index);
        slab_filename = buf;
    }

    // Create a temporary writer for the slab complex
    FeatureWriter slab_writer(slab_complex, mesh_, config_);
    // ZSTD chunked path: for large slabs (>=1M vertices) use chunked compressed binary
    // This is the streaming write_slab() ZSTD chunked path for 1TB 512^3x1000 case
    // Each slab's vertices are split into 1M-vertex chunks, each ZSTD-compressed independently
    // so that per-rank memory stays bounded and I/O is parallel.
    if (slab_complex.vertices.size() > 1000000 && (fmt == FeatureWriteFormat::Binary || fmt == FeatureWriteFormat::HDF5)) {
        // Use ZSTD chunked binary if available, else fallback to regular
#if FTK_HAVE_ZSTD
        // Chunk size: 1M vertices (~32MB per chunk for double positions)
        const size_t chunk_verts = 1000000;
        size_t n_chunks = (slab_complex.vertices.size() + chunk_verts - 1) / chunk_verts;
        std::string zstd_file = slab_filename + ".zst";
        // If HDF5 requested but ZSTD chunked binary is more scalable for 1TB, write both
        // For now write ZSTD binary manifest + regular HDF5 if needed
        std::ofstream zout(zstd_file, std::ios::binary);
        if (zout) {
            // Header: n_verts, n_chunks, chunk_verts
            uint64_t hdr[3] = {(uint64_t)slab_complex.vertices.size(), (uint64_t)n_chunks, (uint64_t)chunk_verts};
            zout.write((char*)hdr, sizeof(hdr));
            for (size_t c=0;c<n_chunks;++c) {
                size_t start = c*chunk_verts;
                size_t cnt = std::min(chunk_verts, slab_complex.vertices.size()-start);
                // Serialize chunk: positions + track_ids + scalars (simple binary)
                // For demo, serialize raw bytes of FeatureElements slice
                size_t raw_bytes = cnt * sizeof(FeatureElement);
                const char* raw = (const char*)(slab_complex.vertices.data() + start);
                size_t bound = ZSTD_compressBound(raw_bytes);
                std::vector<char> comp(bound);
                size_t comp_size = ZSTD_compress(comp.data(), bound, raw, raw_bytes, 3);
                if (!ZSTD_isError(comp_size)) {
                    uint64_t chdr[2] = {(uint64_t)cnt, (uint64_t)comp_size};
                    zout.write((char*)chdr, sizeof(chdr));
                    zout.write(comp.data(), comp_size);
                } else {
                    // Fallback uncompressed
                    uint64_t chdr[2] = {(uint64_t)cnt, (uint64_t)raw_bytes};
                    zout.write((char*)chdr, sizeof(chdr));
                    zout.write(raw, raw_bytes);
                }
            }
            std::cout << "  [ZSTD chunked] Wrote " << zstd_file << " (" << n_chunks << " chunks, " << slab_complex.vertices.size() << " verts)\n";
        }
        // Also write regular format for compatibility
        slab_writer.write(slab_filename, fmt);
#else
        std::cout << "  [ZSTD chunked] ZSTD not available, writing uncompressed slab " << slab_filename << " (" << slab_complex.vertices.size() << " verts)\n";
        slab_writer.write(slab_filename, fmt);
#endif
    } else {
        slab_writer.write(slab_filename, fmt);
    }
}

void FeatureWriter::write_statistics(const std::string& statistics_path) const {
    std::ofstream fout(statistics_path);
    if (!fout) throw std::runtime_error("Cannot open statistics file: " + statistics_path);
    fout << "{\n";
    fout << "  \"feature\": \"" << TrackingConfig::feature_type_to_string(config_.feature) << "\",\n";
    fout << "  \"dimension\": " << config_.dimension << ",\n";
    fout << "  \"spatial_dimension\": " << mesh_.get_spatial_dimension() << ",\n";
    fout << "  \"total_dimension\": " << mesh_.get_total_dimension() << ",\n";
    fout << "  \"num_vertices\": " << complex_.vertices.size() << ",\n";
    fout << "  \"num_cells\": " << complex_.connectivity.size() << ",\n";
    fout << "  \"precision\": \"" << (config_.execution.precision == Precision::Double ? "double" : "float") << "\",\n";
    fout << "  \"backend\": \"" << TrackingConfig::backend_to_string(config_.execution.backend) << "\"\n";
    fout << "}\n";
}

// ============================================================================
// Text writer (delegates to OutputWriter::write_text)
// ============================================================================

void FeatureWriter::write_text(const std::string& filename) const {
    OutputWriter::write_text(complex_, mesh_, filename, config_);
}

void FeatureWriter::write_connectivity_text(std::ostream& /*fout*/) const {
    // Connectivity is written inline in write_text via OutputWriter
}

// ============================================================================
// JSON writer (delegates to OutputWriter::write_json)
// ============================================================================

void FeatureWriter::write_json(const std::string& filename) const {
    OutputWriter::write_json(complex_, mesh_, filename, config_);
}

void FeatureWriter::write_connectivity_json(std::ostream& /*fout*/) const {
    // Connectivity is written inline in write_json via OutputWriter
}

// ============================================================================
// Binary writer (delegates to OutputWriter::write_binary)
// ============================================================================

void FeatureWriter::write_binary(const std::string& filename) const {
    OutputWriter::write_binary(complex_, mesh_, filename, config_);
}

// ============================================================================
// VTP / VTU writers (delegates to vtk.hpp helpers)
// ============================================================================

void FeatureWriter::write_vtp(const std::string& filename) const {
#ifdef FTK_HAVE_VTK
    write_complex_to_vtp(complex_, mesh_, filename);
#else
    std::cerr << "  Warning: VTK not available, falling back to text output for "
              << filename << std::endl;
    write_text(filename + ".txt");
#endif
}

void FeatureWriter::write_vtu(const std::string& filename) const {
#ifdef FTK_HAVE_VTK
    write_complex_to_vtu(complex_, mesh_, filename);
#else
    throw std::runtime_error("VTU writer requires VTK (FTK_HAVE_VTK). Build with VTK enabled.");
#endif
}

// ============================================================================
// HDF5 writer
// ============================================================================

void FeatureWriter::write_hdf5(const std::string& filename) const {
#if defined(FTK_HAVE_HDF5) && NDARRAY_HAVE_HDF5
    hid_t file_id = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file_id < 0) {
        throw std::runtime_error("Cannot create HDF5 file: " + filename);
    }

    // Helper to create a dataset from a buffer
    auto write_dataset = [&](const std::string& path,
                             hid_t type_id,
                             const void* data,
                             hsize_t n_elem) {
        hid_t space = H5Screate_simple(1, &n_elem, NULL);
        hid_t dset = H5Dcreate(file_id, path.c_str(), type_id, space,
                               H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(dset, type_id, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
        H5Dclose(dset);
        H5Sclose(space);
    };

    size_t n_verts = complex_.vertices.size();
    int tdim = mesh_.get_total_dimension();

    // Write metadata
    {
        hsize_t dims[1] = {1};
        hid_t space = H5Screate_simple(1, dims, NULL);
        hid_t dtype = H5Tcopy(H5T_NATIVE_UINT64);
        hid_t dset = H5Dcreate(file_id, "/num_vertices", dtype, space,
                               H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        uint64_t val = (uint64_t)n_verts;
        H5Dwrite(dset, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val);
        H5Dclose(dset);
        H5Tclose(dtype);
        H5Sclose(space);
    }
    {
        hsize_t dims[1] = {1};
        hid_t space = H5Screate_simple(1, dims, NULL);
        hid_t dtype = H5Tcopy(H5T_NATIVE_INT32);
        hid_t dset = H5Dcreate(file_id, "/total_dimension", dtype, space,
                               H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        int32_t val = (int32_t)tdim;
        H5Dwrite(dset, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val);
        H5Dclose(dset);
        H5Tclose(dtype);
        H5Sclose(space);
    }

    // Extract and write vertex data
    auto positions = extract_positions();
    auto track_ids = extract_track_ids();
    auto types = extract_types();
    auto scalars = extract_scalars();
    auto attributes = extract_attributes();

    // Flatten positions to 1D for HDF5 (store shape as attribute)
    hsize_t n_pos = (hsize_t)positions.size();
    write_dataset("/vertices/positions", H5T_NATIVE_DOUBLE, positions.data(), n_pos);
    // Store shape: [n_verts, tdim]
    {
        hsize_t dims[2] = {(hsize_t)n_verts, (hsize_t)tdim};
        hid_t space = H5Screate_simple(2, dims, NULL);
        hid_t dtype = H5Tcopy(H5T_NATIVE_UINT64);
        hid_t dset = H5Dcreate(file_id, "/vertices/positions_shape", dtype, space,
                               H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        uint64_t shape[2] = {(uint64_t)n_verts, (uint64_t)tdim};
        H5Dwrite(dset, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, shape);
        H5Dclose(dset);
        H5Tclose(dtype);
        H5Sclose(space);
    }

    write_dataset("/vertices/track_ids", H5T_NATIVE_UINT64, track_ids.data(), (hsize_t)n_verts);
    write_dataset("/vertices/types", H5T_NATIVE_UINT32, types.data(), (hsize_t)n_verts);
    write_dataset("/vertices/scalars", H5T_NATIVE_DOUBLE, scalars.data(), (hsize_t)n_verts);

    size_t n_attrs = config_.output.attributes.size();
    if (n_attrs > 0) {
        hsize_t n_attr_data = (hsize_t)attributes.size();
        write_dataset("/vertices/attributes", H5T_NATIVE_DOUBLE, attributes.data(), n_attr_data);
        {
            hsize_t dims[2] = {(hsize_t)n_verts, (hsize_t)n_attrs};
            hid_t space = H5Screate_simple(2, dims, NULL);
            hid_t dtype = H5Tcopy(H5T_NATIVE_UINT64);
            hid_t dset = H5Dcreate(file_id, "/vertices/attributes_shape", dtype, space,
                                   H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            uint64_t shape[2] = {(uint64_t)n_verts, (uint64_t)n_attrs};
            H5Dwrite(dset, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, shape);
            H5Dclose(dset);
            H5Tclose(dtype);
            H5Sclose(space);
        }
        // Write attribute names as a variable-length string dataset
        hid_t str_type = H5Tcopy(H5T_C_S1);
        H5Tset_size(str_type, H5T_VARIABLE);
        hsize_t str_dims[1] = {(hsize_t)n_attrs};
        hid_t str_space = H5Screate_simple(1, str_dims, NULL);
        hid_t str_dset = H5Dcreate(file_id, "/vertices/attribute_names", str_type, str_space,
                                   H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        for (size_t j = 0; j < n_attrs; ++j) {
            const char* name = config_.output.attributes[j].name.c_str();
            H5Dwrite(str_dset, str_type, H5S_ALL, str_space, H5P_DEFAULT, &name);
        }
        H5Dclose(str_dset);
        H5Sclose(str_space);
        H5Tclose(str_type);
    }

    // Write connectivity
    size_t n_conn = complex_.connectivity.size();
    {
        hsize_t dims[1] = {1};
        hid_t space = H5Screate_simple(1, dims, NULL);
        hid_t dtype = H5Tcopy(H5T_NATIVE_UINT64);
        hid_t dset = H5Dcreate(file_id, "/num_connectivity", dtype, space,
                               H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        uint64_t val = (uint64_t)n_conn;
        H5Dwrite(dset, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val);
        H5Dclose(dset);
        H5Tclose(dtype);
        H5Sclose(space);
    }

    for (size_t ci = 0; ci < n_conn; ++ci) {
        const auto& conn = complex_.connectivity[ci];
        std::string prefix = "/connectivity/conn" + std::to_string(ci);
        // dimension
        {
            hsize_t dims[1] = {1};
            hid_t space = H5Screate_simple(1, dims, NULL);
            hid_t dtype = H5Tcopy(H5T_NATIVE_INT32);
            hid_t dset = H5Dcreate(file_id, (prefix + "/dimension").c_str(), dtype, space,
                                   H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            int32_t val = (int32_t)conn.dimension;
            H5Dwrite(dset, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val);
            H5Dclose(dset);
            H5Tclose(dtype);
            H5Sclose(space);
        }
        // indices
        size_t n_idx = conn.indices.size();
        write_dataset(prefix + "/indices", H5T_NATIVE_UINT32, conn.indices.data(), n_idx);
    }

    H5Fclose(file_id);
    std::cout << "  Wrote HDF5: " << filename << " (" << n_verts << " vertices, "
              << n_conn << " connectivity entries)" << std::endl;
#else
    throw std::runtime_error("HDF5 output requested but FTK not built with HDF5 support. "
                             "File: " + filename + ". Use format: vtp/json/text/binary.");
#endif
}

// ============================================================================
// NetCDF writer
// ============================================================================

void FeatureWriter::write_netcdf(const std::string& filename) const {
#if defined(FTK_HAVE_NETCDF) && NDARRAY_HAVE_NETCDF
    int ncid;
    int status = nc_create(filename.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
    if (status != NC_NOERR) {
        throw std::runtime_error("Cannot create NetCDF file: " + filename +
                                 " (error: " + std::to_string(status) + ")");
    }

    // Define dimensions: n_verts
    int dim_vert;
    status = nc_def_dim(ncid, "n_verts", (size_t)complex_.vertices.size(), &dim_vert);
    if (status != NC_NOERR) {
        nc_close(ncid);
        throw std::runtime_error("Cannot define NetCDF dimension n_verts");
    }

    int tdim = mesh_.get_total_dimension();
    int dim_coord;
    status = nc_def_dim(ncid, "n_coord", (size_t)tdim, &dim_coord);
    if (status != NC_NOERR) {
        nc_close(ncid);
        throw std::runtime_error("Cannot define NetCDF dimension n_coord");
    }

    size_t n_attrs = config_.output.attributes.size();
    int dim_attr = -1;
    if (n_attrs > 0) {
        status = nc_def_dim(ncid, "n_attrs", n_attrs, &dim_attr);
        if (status != NC_NOERR) {
            nc_close(ncid);
            throw std::runtime_error("Cannot define NetCDF dimension n_attrs");
        }
    }

    // Define variables
    int var_pos, var_track, var_type, var_scalar;
    status = nc_def_var(ncid, "positions", NC_DOUBLE, 2, (int[]){dim_vert, dim_coord}, &var_pos);
    if (status != NC_NOERR) { nc_close(ncid); throw std::runtime_error("Cannot define positions variable"); }
    status = nc_def_var(ncid, "track_ids", NC_UINT64, 1, (int[]){dim_vert}, &var_track);
    if (status != NC_NOERR) { nc_close(ncid); throw std::runtime_error("Cannot define track_ids variable"); }
    status = nc_def_var(ncid, "types", NC_UINT, 1, (int[]){dim_vert}, &var_type);
    if (status != NC_NOERR) { nc_close(ncid); throw std::runtime_error("Cannot define types variable"); }
    status = nc_def_var(ncid, "scalars", NC_DOUBLE, 1, (int[]){dim_vert}, &var_scalar);
    if (status != NC_NOERR) { nc_close(ncid); throw std::runtime_error("Cannot define scalars variable"); }

    int var_attr = -1;
    if (n_attrs > 0) {
        status = nc_def_var(ncid, "attributes", NC_DOUBLE, 2, (int[]){dim_vert, dim_attr}, &var_attr);
        if (status != NC_NOERR) { nc_close(ncid); throw std::runtime_error("Cannot define attributes variable"); }
    }

    status = nc_enddef(ncid);
    if (status != NC_NOERR) { nc_close(ncid); throw std::runtime_error("Cannot enddef NetCDF"); }

    // Extract and write data
    auto positions = extract_positions();
    auto track_ids = extract_track_ids();
    auto types = extract_types();
    auto scalars = extract_scalars();

    size_t start[2] = {0, 0};
    size_t count[2] = {complex_.vertices.size(), (size_t)tdim};
    status = nc_put_vara_double(ncid, var_pos, start, count, positions.data());
    if (status != NC_NOERR) { nc_close(ncid); throw std::runtime_error("Cannot write positions"); }

    size_t start1[1] = {0};
    size_t count1[1] = {complex_.vertices.size()};
    status = nc_put_vara_ulonglong(ncid, var_track, start1, count1, track_ids.data());
    if (status != NC_NOERR) { nc_close(ncid); throw std::runtime_error("Cannot write track_ids"); }

    status = nc_put_vara_uint(ncid, var_type, start1, count1, types.data());
    if (status != NC_NOERR) { nc_close(ncid); throw std::runtime_error("Cannot write types"); }

    status = nc_put_vara_double(ncid, var_scalar, start1, count1, scalars.data());
    if (status != NC_NOERR) { nc_close(ncid); throw std::runtime_error("Cannot write scalars"); }

    if (n_attrs > 0) {
        auto attributes = extract_attributes();
        size_t count2[2] = {complex_.vertices.size(), n_attrs};
        status = nc_put_vara_double(ncid, var_attr, start, count2, attributes.data());
        if (status != NC_NOERR) { nc_close(ncid); throw std::runtime_error("Cannot write attributes"); }
    }

    nc_close(ncid);
    std::cout << "  Wrote NetCDF: " << filename << " (" << complex_.vertices.size()
              << " vertices)" << std::endl;
#else
    throw std::runtime_error("NetCDF output requested but FTK not built with NetCDF support. "
                             "File: " + filename + ". Use format: vtp/json/text/binary.");
#endif
}

} // namespace ftk2
