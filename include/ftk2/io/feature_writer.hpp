#pragma once

/**
 * @file feature_writer.hpp
 * @brief Consolidated feature complex output writer for FTK2.
 *
 * This module provides a single `FeatureWriter` class that writes a
 * `FeatureComplex` (produced by `SimplicialEngine`) to multiple file formats,
 * leveraging ndarray's write capabilities (HDF5, NetCDF, binary, VTK) where
 * available.  It consolidates the two previously parallel output paths
 * (`OutputWriter` in `high_level/` and `FeatureTrackerImpl::write_results()`)
 * and adds streaming incremental output (one file per slab).
 *
 * Supported formats: text, JSON, binary, VTP/VTU (via VTK), HDF5, NetCDF.
 *
 * Constraints (from CLAUDE.md):
 *   - No floating-point logic in topological decisions.
 *   - No ExactPV1 Sturm sequences.
 *   - Odd-T count is always a bug.
 */

#include <ftk2/core/complex.hpp>
#include <ftk2/core/mesh.hpp>
#include <ftk2/high_level/tracking_config.hpp>
#include <ftk2/high_level/output_writer.hpp>

#include <ndarray/ndarray.hh>

#include <string>
#include <vector>
#include <map>
#include <memory>

namespace ftk2 {

/**
 * @brief Output format for feature complexes.
 */
enum class FeatureWriteFormat {
    Text,    ///< CSV text
    JSON,    ///< JSON
    Binary,  ///< Native binary dump
    VTP,     ///< VTK PolyData (.vtp)
    VTU,     ///< VTK UnstructuredGrid (.vtu)
    HDF5,    ///< HDF5 (requires NDARRAY_HAVE_HDF5)
    NetCDF,  ///< NetCDF (requires NDARRAY_HAVE_NETCDF)
};

/**
 * @brief FeatureWriter: writes a FeatureComplex to disk in various formats.
 *
 * The writer extracts vertex attributes (positions, track_id, type, scalar,
 * custom attributes) and connectivity from the FeatureComplex and writes them
 * using the most appropriate backend for each format:
 *
 *  - HDF5/NetCDF: per-array ndarray write (write_hdf5_auto / write_netcdf_auto)
 *  - Binary:      ndarray write_binary_auto
 *  - VTP/VTU:     existing vtk.hpp helpers
 *  - Text/JSON:   existing output_writer.cpp helpers
 *
 * For streaming execution, use write_slab() to write one slab at a time
 * (incremental), or write() for the final complete complex.
 */
class FeatureWriter {
public:
    /**
     * @brief Construct a writer for a feature complex.
     * @param complex  The feature complex to write (must outlive this writer).
     * @param mesh     The mesh the complex lives on (for position lookup).
     * @param config   Tracking config (output attributes, format, etc.).
     */
    FeatureWriter(const FeatureComplex& complex,
                  const Mesh& mesh,
                  const TrackingConfig& config);

    /**
     * @brief Write the complete complex to a single file.
     * @param filename Output file path.
     * @param fmt      Format to use (Auto = detect from extension).
     */
    void write(const std::string& filename,
               FeatureWriteFormat fmt = FeatureWriteFormat::Text) const;

    /**
     * @brief Write one streaming slab to a file (incremental output).
     * @param slab_index 0-based slab index (used in filename pattern if present).
     * @param t0, t1   Global timestep indices of the slab.
     * @param filename Output file path (may contain %d for slab index).
     * @param fmt      Format to use.
     */
    void write_slab(int slab_index, int t0, int t1,
                    const std::string& filename,
                    FeatureWriteFormat fmt = FeatureWriteFormat::Text) const;

    /**
     * @brief Write a statistics sidecar (JSON) alongside the main output.
     * @param statistics_path Path to the statistics file.
     */
    void write_statistics(const std::string& statistics_path) const;

    /**
     * @brief Detect format from filename extension.
     */
    static FeatureWriteFormat detect_format(const std::string& filename);

    /**
     * @brief Check if HDF5 output is available (ndarray built with HDF5).
     */
    static bool has_hdf5();

    /**
     * @brief Check if NetCDF output is available (ndarray built with NetCDF).
     */
    static bool has_netcdf();

private:
    const FeatureComplex& complex_;
    const Mesh& mesh_;
    const TrackingConfig& config_;

    // Physical position of a FeatureElement (computed via barycentric interpolation)
    static std::vector<double> physical_position(const FeatureElement& elem,
                                                 const Mesh& mesh);

    // Extract vertex positions into an ndarray (n_verts × tdim)
    ftk::ndarray<double> extract_positions() const;

    // Extract track_ids into an ndarray (n_verts)
    ftk::ndarray<uint64_t> extract_track_ids() const;

    // Extract types into an ndarray (n_verts)
    ftk::ndarray<uint32_t> extract_types() const;

    // Extract scalars into an ndarray (n_verts)
    ftk::ndarray<double> extract_scalars() const;

    // Extract custom attributes into an ndarray (n_verts × n_attrs)
    ftk::ndarray<double> extract_attributes() const;

    // Individual format writers
    void write_text(const std::string& filename) const;
    void write_json(const std::string& filename) const;
    void write_binary(const std::string& filename) const;
    void write_vtp(const std::string& filename) const;
    void write_vtu(const std::string& filename) const;
    void write_hdf5(const std::string& filename) const;
    void write_netcdf(const std::string& filename) const;

    // Write connectivity for a given format
    void write_connectivity_text(std::ostream& fout) const;
    void write_connectivity_json(std::ostream& fout) const;
};

} // namespace ftk2
