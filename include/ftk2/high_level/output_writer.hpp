#pragma once

#include <ftk2/high_level/tracking_config.hpp>
#include <ftk2/core/complex.hpp>
#include <ftk2/core/mesh.hpp>
#include <string>

namespace ftk2 {

enum class OutputFormat {
    Auto,
    Text,
    VTP,
    VTU,
    PVTP,
    JSON,
    Binary,
    HDF5,
    NetCDF
};

class OutputWriter {
public:
    // Format helpers
    static OutputFormat parse_format(const std::string& str);
    static std::string format_to_string(OutputFormat fmt);
    static std::string effective_filename(const OutputConfig& output);
    static OutputFormat resolve_format(const OutputConfig& output);

    // Main dispatch: handles OutputType (traced/sliced/discrete) + OutputFormat
    static void write(const FeatureComplex& complex,
                      const Mesh& mesh,
                      const TrackingConfig& config);

    // Individual writers
    static void write_vtp(const FeatureComplex& complex,
                          const Mesh& mesh,
                          const std::string& filename,
                          const TrackingConfig& config);

    static void write_vtu(const FeatureComplex& complex,
                          const Mesh& mesh,
                          const std::string& filename,
                          const TrackingConfig& config);

    static void write_text(const FeatureComplex& complex,
                           const Mesh& mesh,
                           const std::string& filename,
                           const TrackingConfig& config);

    static void write_json(const FeatureComplex& complex,
                           const Mesh& mesh,
                           const std::string& filename,
                           const TrackingConfig& config);

    static void write_binary(const FeatureComplex& complex,
                             const Mesh& mesh,
                             const std::string& filename,
                             const TrackingConfig& config);

    static void write_hdf5(const FeatureComplex& complex,
                           const Mesh& mesh,
                           const std::string& filename,
                           const TrackingConfig& config);

    static void write_netcdf(const FeatureComplex& complex,
                             const Mesh& mesh,
                             const std::string& filename,
                             const TrackingConfig& config);

    // Sliced output: one file per timestep
    static void write_sliced(const FeatureComplex& complex,
                             const Mesh& mesh,
                             const TrackingConfig& config);

    // Statistics sidecar (JSON)
    static void write_statistics(const FeatureComplex& complex,
                                 const Mesh& mesh,
                                 const TrackingConfig& config,
                                 const std::string& statistics_path);

private:
    // Physical position of a FeatureElement
    static std::vector<double> physical_position(const FeatureElement& elem,
                                                 const Mesh& mesh);
};

} // namespace ftk2
