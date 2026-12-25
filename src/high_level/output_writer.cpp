#include <ftk2/high_level/output_writer.hpp>
#include <ftk2/io/feature_writer.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <cstdio>
#include <thread>

#if __has_include(<vtkXMLPolyDataWriter.h>)
#define FTK_HAVE_VTK 1
#include <ftk2/utils/vtk.hpp>
#endif

namespace ftk2 {

static std::string to_lower_local(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c){ return std::tolower(c); });
    return s;
}

static std::string file_extension(const std::string& filename) {
    auto pos = filename.rfind('.');
    if (pos == std::string::npos) return "";
    return to_lower_local(filename.substr(pos + 1));
}

// ---------------------------------------------------------------------------
// Format helpers
// ---------------------------------------------------------------------------

OutputFormat OutputWriter::parse_format(const std::string& str) {
    std::string lower = to_lower_local(str);
    if (lower == "auto" || lower.empty()) return OutputFormat::Auto;
    if (lower == "text" || lower == "txt" || lower == "csv") return OutputFormat::Text;
    if (lower == "vtp") return OutputFormat::VTP;
    if (lower == "vtu") return OutputFormat::VTU;
    if (lower == "pvtp") return OutputFormat::PVTP;
    if (lower == "json") return OutputFormat::JSON;
    if (lower == "binary" || lower == "bin" || lower == "dat") return OutputFormat::Binary;
    if (lower == "hdf5" || lower == "h5" || lower == "hdf") return OutputFormat::HDF5;
    if (lower == "netcdf" || lower == "nc") return OutputFormat::NetCDF;
    throw std::invalid_argument("Unknown output format: " + str);
}

std::string OutputWriter::format_to_string(OutputFormat fmt) {
    switch (fmt) {
        case OutputFormat::Auto:   return "auto";
        case OutputFormat::Text:   return "text";
        case OutputFormat::VTP:    return "vtp";
        case OutputFormat::VTU:    return "vtu";
        case OutputFormat::PVTP:   return "pvtp";
        case OutputFormat::JSON:   return "json";
        case OutputFormat::Binary: return "binary";
        case OutputFormat::HDF5:   return "hdf5";
        case OutputFormat::NetCDF: return "netcdf";
        default: return "unknown";
    }
}

std::string OutputWriter::effective_filename(const OutputConfig& output) {
    if (!output.filename.empty()) return output.filename;
    return output.trajectories; // legacy fallback
}

OutputFormat OutputWriter::resolve_format(const OutputConfig& output) {
    OutputFormat fmt = parse_format(output.format);
    if (fmt != OutputFormat::Auto) return fmt;
    // Auto-detect from extension
    std::string fn = effective_filename(output);
    std::string ext = file_extension(fn);
    if (ext == "vtp") return OutputFormat::VTP;
    if (ext == "vtu") return OutputFormat::VTU;
    if (ext == "pvtp") return OutputFormat::PVTP;
    if (ext == "json") return OutputFormat::JSON;
    if (ext == "txt" || ext == "csv") return OutputFormat::Text;
    if (ext == "bin" || ext == "dat") return OutputFormat::Binary;
    if (ext == "h5" || ext == "hdf5") return OutputFormat::HDF5;
    if (ext == "nc") return OutputFormat::NetCDF;
    // Default to text when extension is unknown
    return OutputFormat::Text;
}

std::vector<double> OutputWriter::physical_position(const FeatureElement& elem,
                                                    const Mesh& mesh) {
    std::vector<double> pos(mesh.get_total_dimension(), 0.0);
    for (int i = 0; i <= elem.simplex.dimension; ++i) {
        auto vc = mesh.get_vertex_coordinates(elem.simplex.vertices[i]);
        for (size_t j = 0; j < pos.size(); ++j)
            pos[j] += static_cast<double>(elem.barycentric_coords[0][i]) * vc[j];
    }
    return pos;
}

// ---------------------------------------------------------------------------
// VTP / VTU writers (VTK)
// ---------------------------------------------------------------------------

void OutputWriter::write_vtp(const FeatureComplex& complex,
                             const Mesh& mesh,
                             const std::string& filename,
                             const TrackingConfig& /*config*/) {
#ifdef FTK_HAVE_VTK
    // Harden: ensure parent directory exists before VTK writer (race in parallel ctest)
    try {
        auto parent = std::filesystem::path(filename).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
    } catch (...) {}
    // File open check: if file exists from parallel writer, wait briefly
    for (int attempt = 0; attempt < 3; ++attempt) {
        std::ofstream probe(filename, std::ios::app);
        if (probe) { probe.close(); break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    write_complex_to_vtp(complex, mesh, filename);
    // Verify file was created
    if (!std::filesystem::exists(filename)) {
        std::cerr << "  Warning: VTP writer did not create " << filename << " (check permissions)" << std::endl;
    }
    std::cout << "  Wrote VTP: " << filename << " (" << complex.vertices.size() << " vertices)" << std::endl;
#else
    (void)mesh;
    std::cerr << "  Warning: VTK not available, falling back to text output for " << filename << std::endl;
    write_text(complex, mesh, filename + ".txt", TrackingConfig{});
#endif
}

void OutputWriter::write_vtu(const FeatureComplex& complex,
                             const Mesh& mesh,
                             const std::string& filename,
                             const TrackingConfig& /*config*/) {
#ifdef FTK_HAVE_VTK
    write_complex_to_vtu(complex, mesh, filename);
    std::cout << "  Wrote VTU: " << filename << " (" << complex.vertices.size() << " vertices)" << std::endl;
#else
    (void)complex; (void)mesh; (void)filename; (void)config;
    throw std::runtime_error("VTU writer requires VTK (FTK_HAVE_VTK). Build with VTK enabled.");
#endif
}

// ---------------------------------------------------------------------------
// Text writer: CSV of vertices (x,y,z,t,attributes)
// ---------------------------------------------------------------------------

void OutputWriter::write_text(const FeatureComplex& complex,
                              const Mesh& mesh,
                              const std::string& filename,
                              const TrackingConfig& config) {
    // Harden: ensure parent dir exists and retry on parallel race
    try {
        auto parent = std::filesystem::path(filename).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
    } catch (...) {}
    std::ofstream fout(filename);
    if (!fout) {
        // retry once for NFS/parallel race
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        fout.open(filename);
    }
    if (!fout) throw std::runtime_error("Cannot open output file: " + filename);

    fout << "# FTK2 Feature Complex\n";
    fout << "# Feature: " << TrackingConfig::feature_type_to_string(config.feature) << "\n";
    fout << "# Num vertices: " << complex.vertices.size() << "\n";
    if (!config.output.attributes.empty()) {
        fout << "# Attributes: ";
        for (size_t i = 0; i < config.output.attributes.size(); ++i) {
            fout << config.output.attributes[i].name;
            if (i + 1 < config.output.attributes.size()) fout << ", ";
        }
        fout << "\n";
    }
    fout << "\n";

    // CSV header
    int tdim = mesh.get_total_dimension();
    fout << "id,track_id,type,scalar";
    for (int d = 0; d < tdim; ++d) {
        if (d == tdim - 1 && tdim > mesh.get_spatial_dimension())
            fout << ",t";
        else
            fout << ",x" << d;
    }
    for (auto &attr : config.output.attributes) fout << "," << attr.name;
    fout << "\n";

    for (size_t i = 0; i < complex.vertices.size(); ++i) {
        const auto& el = complex.vertices[i];
        auto pos = physical_position(el, mesh);
        fout << i << "," << el.track_id << "," << el.type << "," << el.scalar;
        fout << std::setprecision(8);
        for (auto v : pos) fout << "," << v;
        for (size_t j = 0; j < config.output.attributes.size() && j < 16; ++j)
            fout << "," << el.attributes[j];
        fout << "\n";
    }
    std::cout << "  Wrote text/CSV: " << filename << " (" << complex.vertices.size() << " vertices)" << std::endl;
}

// ---------------------------------------------------------------------------
// JSON writer: statistics + vertices array
// ---------------------------------------------------------------------------

void OutputWriter::write_json(const FeatureComplex& complex,
                              const Mesh& mesh,
                              const std::string& filename,
                              const TrackingConfig& config) {
    try {
        auto parent = std::filesystem::path(filename).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
    } catch (...) {}
    std::ofstream fout(filename);
    if (!fout) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        fout.open(filename);
    }
    if (!fout) throw std::runtime_error("Cannot open output file: " + filename);

    fout << "{\n";
    fout << "  \"feature\": \"" << TrackingConfig::feature_type_to_string(config.feature) << "\",\n";
    fout << "  \"dimension\": " << config.dimension << ",\n";
    fout << "  \"spatial_dimension\": " << mesh.get_spatial_dimension() << ",\n";
    fout << "  \"total_dimension\": " << mesh.get_total_dimension() << ",\n";
    fout << "  \"num_vertices\": " << complex.vertices.size() << ",\n";
    fout << "  \"num_cells\": " << complex.connectivity.size() << ",\n";
    fout << "  \"precision\": \"" << (config.execution.precision == Precision::Double ? "double" : "float") << "\",\n";
    fout << "  \"backend\": \"" << TrackingConfig::backend_to_string(config.execution.backend) << "\"";

    if (!complex.connectivity.empty()) {
        fout << ",\n  \"connectivity\": [\n";
        for (size_t ci = 0; ci < complex.connectivity.size(); ++ci) {
            auto &conn = complex.connectivity[ci];
            fout << "    {\"dimension\": " << conn.dimension << ", \"cells\": " << (conn.indices.size() / (size_t)(conn.dimension+1)) << "}";
            if (ci + 1 < complex.connectivity.size()) fout << ",";
            fout << "\n";
        }
        fout << "  ]";
    }

    // vertices array
    fout << ",\n  \"vertices\": [\n";
    for (size_t i = 0; i < complex.vertices.size(); ++i) {
        const auto& el = complex.vertices[i];
        auto pos = physical_position(el, mesh);
        fout << "    {\"id\": " << i
             << ", \"track_id\": " << el.track_id
             << ", \"type\": " << el.type
             << ", \"scalar\": " << std::setprecision(8) << el.scalar
             << ", \"pos\": [";
        for (size_t d = 0; d < pos.size(); ++d) {
            fout << std::setprecision(8) << pos[d];
            if (d + 1 < pos.size()) fout << ", ";
        }
        fout << "]";
        if (!config.output.attributes.empty()) {
            fout << ", \"attributes\": {";
            for (size_t j = 0; j < config.output.attributes.size() && j < 16; ++j) {
                fout << "\"" << config.output.attributes[j].name << "\": " << std::setprecision(8) << el.attributes[j];
                if (j + 1 < config.output.attributes.size() && j + 1 < 16) fout << ", ";
            }
            fout << "}";
        }
        fout << "}";
        if (i + 1 < complex.vertices.size()) fout << ",";
        fout << "\n";
    }
    fout << "  ]\n}\n";
    std::cout << "  Wrote JSON: " << filename << " (" << complex.vertices.size() << " vertices)" << std::endl;
}

// ---------------------------------------------------------------------------
// Binary writer: simple native dump
// ---------------------------------------------------------------------------

void OutputWriter::write_binary(const FeatureComplex& complex,
                                const Mesh& mesh,
                                const std::string& filename,
                                const TrackingConfig& /*config*/) {
    try {
        auto parent = std::filesystem::path(filename).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
    } catch (...) {}
    std::ofstream fout(filename, std::ios::binary);
    if (!fout) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        fout.open(filename, std::ios::binary);
    }
    if (!fout) throw std::runtime_error("Cannot open output file: " + filename);

    uint64_t nverts = complex.vertices.size();
    int32_t tdim = mesh.get_total_dimension();
    fout.write(reinterpret_cast<const char*>(&nverts), sizeof(nverts));
    fout.write(reinterpret_cast<const char*>(&tdim), sizeof(tdim));

    for (auto &el : complex.vertices) {
        auto pos = physical_position(el, mesh);
        // Pad pos to tdim if needed (already tdim)
        fout.write(reinterpret_cast<const char*>(pos.data()), sizeof(double) * pos.size());
        fout.write(reinterpret_cast<const char*>(&el.track_id), sizeof(el.track_id));
        fout.write(reinterpret_cast<const char*>(&el.type), sizeof(el.type));
        fout.write(reinterpret_cast<const char*>(&el.scalar), sizeof(el.scalar));
        fout.write(reinterpret_cast<const char*>(el.attributes), sizeof(el.attributes));
    }
    // connectivity
    uint64_t nconn = complex.connectivity.size();
    fout.write(reinterpret_cast<const char*>(&nconn), sizeof(nconn));
    for (auto &conn : complex.connectivity) {
        int32_t dim = conn.dimension;
        uint64_t nidx = conn.indices.size();
        fout.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        fout.write(reinterpret_cast<const char*>(&nidx), sizeof(nidx));
        if (nidx) fout.write(reinterpret_cast<const char*>(conn.indices.data()), sizeof(uint32_t) * nidx);
    }
    std::cout << "  Wrote binary: " << filename << " (" << nverts << " vertices)" << std::endl;
}

void OutputWriter::write_hdf5(const FeatureComplex& complex,
                              const Mesh& mesh,
                              const std::string& filename,
                              const TrackingConfig& config) {
    FeatureWriter writer(complex, mesh, config);
    writer.write(filename, FeatureWriteFormat::HDF5);
}

void OutputWriter::write_netcdf(const FeatureComplex& complex,
                                const Mesh& mesh,
                                const std::string& filename,
                                const TrackingConfig& config) {
    FeatureWriter writer(complex, mesh, config);
    writer.write(filename, FeatureWriteFormat::NetCDF);
}

// ---------------------------------------------------------------------------
// Sliced output: one file per timestep
// ---------------------------------------------------------------------------

void OutputWriter::write_sliced(const FeatureComplex& complex,
                                const Mesh& mesh,
                                const TrackingConfig& config) {
    std::string pattern = effective_filename(config.output);
    // Determine number of timesteps from extruded mesh if possible
    int nt = 1;
    if (auto extruded = dynamic_cast<const ExtrudedSimplicialMesh*>(&mesh)) {
        nt = static_cast<int>(extruded->get_n_layers() + 1);
    } else {
        // No time dimension: treat as discrete single-slice
        std::cerr << "  Warning: sliced output requested but mesh has no time dimension, writing single file\n";
        OutputFormat fallback = resolve_format(config.output);
        if (fallback == OutputFormat::Auto) fallback = OutputFormat::Text;
        std::string single_file = pattern;
        if (single_file.find('%') != std::string::npos) {
            char tmp[1024]; snprintf(tmp, sizeof(tmp), single_file.c_str(), 0);
            single_file = tmp;
        }
        switch (fallback) {
            case OutputFormat::VTP: write_vtp(complex, mesh, single_file, config); break;
            case OutputFormat::VTU: write_vtu(complex, mesh, single_file, config); break;
            case OutputFormat::JSON: write_json(complex, mesh, single_file, config); break;
            case OutputFormat::Binary: write_binary(complex, mesh, single_file, config); break;
            default: write_text(complex, mesh, single_file, config); break;
        }
        return;
    }

    // Resolve base format from pattern extension (without %d)
    std::string probe = pattern;
    // Replace printf pattern with dummy to get extension
    // e.g. "slice-%04d.vtp" -> "slice.vtp"
    std::string ext = file_extension(pattern);
    // For sliced, we strip printf placeholders for format detection
    // Auto on pattern with vtp should be vtp
    OutputFormat slice_fmt = OutputFormat::Text;
    if (ext == "vtp") slice_fmt = OutputFormat::VTP;
    else if (ext == "vtu") slice_fmt = OutputFormat::VTU;
    else if (ext == "json") slice_fmt = OutputFormat::JSON;
    else if (ext == "txt" || ext == "csv") slice_fmt = OutputFormat::Text;
    else if (ext == "bin" || ext == "dat") slice_fmt = OutputFormat::Binary;
    else {
        // Try explicit format
        try { slice_fmt = parse_format(config.output.format); }
        catch (...) { slice_fmt = OutputFormat::Text; }
        if (slice_fmt == OutputFormat::Auto) slice_fmt = OutputFormat::Text;
    }

    for (int t = 0; t < nt; ++t) {
        char buf[1024];
        // Support both pattern with %d and plain pattern
        if (pattern.find('%') != std::string::npos) {
            snprintf(buf, sizeof(buf), pattern.c_str(), t);
        } else {
            // Append timestep before extension
            auto dot = pattern.rfind('.');
            if (dot != std::string::npos)
                snprintf(buf, sizeof(buf), "%s_%04d%s", pattern.substr(0, dot).c_str(), t, pattern.substr(dot).c_str());
            else
                snprintf(buf, sizeof(buf), "%s_%04d", pattern.c_str(), t);
        }
        std::string slice_file = buf;

        // Collect vertices whose time coordinate == t (within tolerance)
        FeatureComplex slice;
        for (auto &el : complex.vertices) {
            auto pos = physical_position(el, mesh);
            double tv = pos.back(); // time is last coordinate for extruded
            if (std::abs(tv - t) < 0.5) slice.vertices.push_back(el);
        }
        // Filter connectivity to only those involving slice vertices
        // For sliced we output only points (no connectivity filtering for now)
        // Build index remap
        // Simpler: don't emit connectivity for slices (points only)
        // But we can keep connectivity that is fully within slice: need remap
        // For now, emit points only.

        // Dispatch per-slice file with slice complex but same mesh (for positions)
        // Reuse writer but avoid recursion: call individual writers
        switch (slice_fmt) {
            case OutputFormat::VTP: write_vtp(slice, mesh, slice_file, config); break;
            case OutputFormat::VTU: write_vtu(slice, mesh, slice_file, config); break;
            case OutputFormat::JSON: write_json(slice, mesh, slice_file, config); break;
            case OutputFormat::Binary: write_binary(slice, mesh, slice_file, config); break;
            default: write_text(slice, mesh, slice_file, config); break;
        }
    }
    std::cout << "  Wrote " << nt << " sliced files with pattern: " << pattern << std::endl;
}

void OutputWriter::write_statistics(const FeatureComplex& complex,
                                    const Mesh& mesh,
                                    const TrackingConfig& config,
                                    const std::string& statistics_path) {
    try {
        auto parent = std::filesystem::path(statistics_path).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
    } catch (...) {}
    std::ofstream fout(statistics_path);
    if (!fout) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        fout.open(statistics_path);
    }
    if (!fout) throw std::runtime_error("Cannot open statistics file: " + statistics_path);
    fout << "{\n";
    fout << "  \"feature\": \"" << TrackingConfig::feature_type_to_string(config.feature) << "\",\n";
    fout << "  \"dimension\": " << config.dimension << ",\n";
    fout << "  \"spatial_dimension\": " << mesh.get_spatial_dimension() << ",\n";
    fout << "  \"total_dimension\": " << mesh.get_total_dimension() << ",\n";
    fout << "  \"num_vertices\": " << complex.vertices.size() << ",\n";
    fout << "  \"precision\": \"" << (config.execution.precision == Precision::Double ? "double" : "float") << "\",\n";
    fout << "  \"backend\": \"" << TrackingConfig::backend_to_string(config.execution.backend) << "\"\n";
    fout << "}\n";
    std::cout << "  Wrote statistics: " << statistics_path << std::endl;
}

void OutputWriter::write(const FeatureComplex& complex,
                         const Mesh& mesh,
                         const TrackingConfig& config) {
    std::string fn = effective_filename(config.output);
    if (fn.empty()) {
        std::cout << "  No output filename configured, skipping write\n";
        return;
    }

    // Handle sliced type specially (ignores format's single-file dispatch)
    if (config.output.type == OutputType::Sliced) {
        write_sliced(complex, mesh, config);
        if (!config.output.statistics.empty())
            write_statistics(complex, mesh, config, config.output.statistics);
        return;
    }

    OutputFormat fmt = resolve_format(config.output);

    switch (fmt) {
        case OutputFormat::VTP: write_vtp(complex, mesh, fn, config); break;
        case OutputFormat::VTU: write_vtu(complex, mesh, fn, config); break;
        case OutputFormat::PVTP:
            // PVTP is parallel VTP; for now write single VTP
            std::cerr << "  Note: pvtp requested, writing single vtp: " << fn << "\n";
            write_vtp(complex, mesh, fn, config);
            break;
        case OutputFormat::JSON: write_json(complex, mesh, fn, config); break;
        case OutputFormat::Binary: write_binary(complex, mesh, fn, config); break;
        case OutputFormat::HDF5: write_hdf5(complex, mesh, fn, config); break;
        case OutputFormat::NetCDF: write_netcdf(complex, mesh, fn, config); break;
        case OutputFormat::Text:
        default: write_text(complex, mesh, fn, config); break;
    }

    if (!config.output.statistics.empty())
        write_statistics(complex, mesh, config, config.output.statistics);
}

} // namespace ftk2
