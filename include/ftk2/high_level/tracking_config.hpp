#pragma once

#include <string>
#include <vector>
#include <map>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace ftk2 {

// Forward declarations
class TrackingConfig;

/**
 * @brief Feature types supported by FTK2
 */
enum class FeatureType {
    CriticalPoints,
    Levelsets,
    Fibers,
    TDGLVortex,
    ApproxParallelVectors,  // General U × V approach (fiber approximation)
    SujadiHaimes,           // velocity × vorticity (vortex cores, ApproxPV-derived)
    LevyDeganiSeginer,      // velocity × (∇×velocity - velocity·∇velocity)
    ExactParallelVectors,   // ExactPV: v × w = 0 via integer-arithmetic solver
    CriticalLines,          // Ridge/valley lines (g × H g = 0, codim 2)
    Particles,              // Lagrangian particle trajectories (M4)
    StableFFF,              // Stable Feature Flow Fields (Theisel 2010, M4)
    // Future features (see FEATURE_GAP_ANALYSIS.md):
};

/**
 * @brief Input data types
 */
enum class InputType {
    Scalar,           // Single scalar field
    Vector,           // Vector field (u, v, w)
    GradientVector,   // Pre-computed gradient
    MultiScalar,      // Multiple scalar fields (e.g., for fibers)
    Complex,          // Complex field (re, im) for TDGL
    PairedVectors     // Two vector fields (U, V) for approximate PV
};

/**
 * @brief Data source types
 */
enum class DataSourceType {
    Stream,      // ndarray YAML stream
    Arrays,      // Direct ndarray arrays (for testing)
    VTU,         // VTU file series
    Synthetic    // Synthetic data generator
};

/**
 * @brief Execution backend
 */
enum class Backend {
    CPU,
    CUDA,
    MPI
};

/**
 * @brief Numerical precision
 */
enum class Precision {
    Float,
    Double
};

/**
 * @brief Mesh types
 */
enum class MeshType {
    Regular,
    Unstructured,
    Extruded
};

/**
 * @brief Input configuration
 */
struct InputConfig {
    InputType type = InputType::Scalar;
    std::vector<std::string> variables;

    // Metadata: gradient vs non-gradient vector fields
    // "gradient" -> Hessian classification (min/max/saddle)
    // "flow" -> Jacobian classification (source/sink/spiral)
    std::string field_type = "gradient";

    // For GradientVector: optional scalar field for Hessian
    std::string scalar_field;

    // For MultiScalar: map of field names
    std::map<std::string, std::string> field_map;

    // For PairedVectors: two vector field names
    std::string vector_u;  // First vector field (e.g., "velocity")
    std::string vector_v;  // Second vector field (e.g., "vorticity")

    void validate() const {
        if (type == InputType::PairedVectors) {
            if (vector_u.empty() || vector_v.empty()) {
                throw std::invalid_argument("PairedVectors input requires vector_u and vector_v");
            }
        } else {
            if (variables.empty()) {
                throw std::invalid_argument("Input variables cannot be empty");
            }
        }

        if (field_type != "gradient" && field_type != "flow") {
            throw std::invalid_argument("field_type must be 'gradient' or 'flow'");
        }
    }
};

/**
 * @brief Data source configuration
 */
struct DataConfig {
    DataSourceType source = DataSourceType::Arrays;

    // For Stream source - can be external file or inline config
    std::string stream_yaml;        // Path to external stream YAML
    YAML::Node inline_stream;       // Inline stream configuration

    // For VTU source
    std::string vtu_pattern;  // e.g., "output_*.vtu"

    // For Arrays source (testing)
    // Actual arrays passed separately in execute()

    // For Synthetic source
    std::string generator;  // e.g., "moving_maximum", "tornado"
    std::map<std::string, double> generator_params;

    void validate() const {
        if (source == DataSourceType::Stream) {
            if (stream_yaml.empty() && !inline_stream) {
                throw std::invalid_argument("stream_yaml or inline stream config required for Stream source");
            }
        }
        if (source == DataSourceType::VTU && vtu_pattern.empty()) {
            throw std::invalid_argument("vtu_pattern required for VTU source");
        }
        if (source == DataSourceType::Synthetic && generator.empty()) {
            throw std::invalid_argument("generator required for Synthetic source");
        }
    }
};

/**
 * @brief Mesh configuration
 */
struct MeshConfig {
    MeshType type = MeshType::Regular;

    // For Regular mesh
    std::vector<uint64_t> dimensions;  // [nx, ny, nz]
    std::vector<double> spacing = {1.0, 1.0, 1.0};
    std::vector<double> origin = {0.0, 0.0, 0.0};

    // For Unstructured mesh
    std::string mesh_file;  // VTU file

    void validate() const {
        if (type == MeshType::Regular) {
            // Dimensions can be empty - will be auto-derived from data
            if (!dimensions.empty() && (dimensions.size() < 2 || dimensions.size() > 3)) {
                throw std::invalid_argument("dimensions must be 2D or 3D");
            }
        }
        if (type == MeshType::Unstructured && mesh_file.empty()) {
            throw std::invalid_argument("mesh_file required for Unstructured mesh");
        }
    }
};

/**
 * @brief Execution configuration
 */
struct ExecutionConfig {
    Backend backend = Backend::CPU;
    Precision precision = Precision::Double;
    int num_threads = -1;  // -1 = auto

    // Streaming execution: process timestep slabs incrementally (2 at a time)
    // Streaming reduces memory from O(N_spatial * N_timesteps) to O(N_spatial * 2).
    // When `streaming` is true, execute_streaming() is used instead of execute().
    // When `streaming` is false (default), non-streaming path loads all data.
    // Set `streaming_threshold` > 0 to auto-enable streaming when n_timesteps
    // exceeds the threshold (0 = disabled, use explicit flag only).
    bool streaming = false;
    int streaming_threshold = 0; // 0 = no auto; e.g. 64 means auto-stream when Nt > 64

    // Progress reporting: if enabled, per-slab timing and vertex counts are printed.
    bool streaming_progress = true;

    void validate() const {
        // Backend validation happens at runtime (check CUDA availability)
        if (streaming_threshold < 0)
            throw std::invalid_argument("streaming_threshold must be >= 0");
    }
};

/**
 * @brief Output types
 */
enum class OutputType {
    Discrete,   // Discrete and untraced feature points
    Traced,     // Feature trajectories (default)
    Sliced,     // Trajectories sliced into individual timesteps
    Intercepted // Intercepted features
};

/**
 * @brief Attribute to record at feature locations
 */
struct AttributeConfig {
    std::string name;           // Attribute name in output
    std::string source;         // Source data array name
    std::string type = "scalar"; // scalar, magnitude, component_0, component_1, etc.
    int component = -1;         // For multi-component arrays: which component (-1 = all)

    void validate() const {
        if (name.empty()) {
            throw std::invalid_argument("Attribute name cannot be empty");
        }
        if (source.empty()) {
            throw std::invalid_argument("Attribute source cannot be empty");
        }
    }
};

/**
 * @brief Output configuration
 */
struct OutputConfig {
    // Output type: discrete, traced, sliced, or intercepted
    OutputType type = OutputType::Traced;

    // Output filename or pattern
    // For sliced: use pattern like "slice-%04d.vtp"
    // For traced: use single filename like "trajectories.vtp"
    std::string filename;

    // Legacy field (for backwards compatibility, will be removed)
    std::string trajectories;

    // Format: auto, text, vtp, pvtp, json, binary, hdf5
    std::string format = "auto";

    // Optional: separate statistics file
    std::string statistics;

    // Attributes to record at feature locations
    // Examples:
    //   - Original scalar value of gradient field
    //   - Velocity magnitude at critical point
    //   - Temperature at feature location
    std::vector<AttributeConfig> attributes;

    void validate() const {
        if (filename.empty() && trajectories.empty()) {
            throw std::invalid_argument("Output filename cannot be empty");
        }
        for (const auto& attr : attributes) {
            attr.validate();
        }
    }
};

/**
 * @brief Feature-specific options
 */
struct FeatureOptions {
    // For Critical Lines (ridge/valley via g × H g = 0, codim 2)
    std::string line_type = "all";  // ridge | valley | all

    // For Particles
    std::string integrator = "rk4";  // rk1, rk4
    int num_steps = 1000;
    double dt = 0.01;
    std::map<std::string, std::string> seeding;

    // For TDGL
    int min_winding = 1;

    // For Levelsets
    double threshold = 0.0;

    // For ApproxParallelVectors and derived descriptors
    double w2_threshold = 0.1;  // Filter by |W_2| < threshold
    bool auto_compute_vorticity = false;  // Auto-compute curl for Sujudi-Haimes
    std::string filter_mode = "absolute";  // absolute, relative, percentile
    double filter_percentile = 0.1;  // For percentile mode (top 10%)

    // For Stable FFF (Theisel 2010)
    double stable_a = 1.0;              // stability parameter a >=0 (0=classical)
    double singularity_thresh = 1e-12;  // |det J| < thresh => zero velocity
};

/**
 * @brief Complete tracking configuration
 */
class TrackingConfig {
public:
    // Core settings
    FeatureType feature = FeatureType::CriticalPoints;
    int dimension = 0;  // Spatial dimension (2 or 3, 0 = auto-derive from data)

    // Sub-configurations
    InputConfig input;
    DataConfig data;
    MeshConfig mesh;
    ExecutionConfig execution;
    OutputConfig output;
    FeatureOptions options;

    /**
     * @brief Validate entire configuration
     */
    void validate() const {
        // dimension can be 0 (auto-derive), 2, or 3
        if (dimension != 0 && dimension != 2 && dimension != 3) {
            throw std::invalid_argument("dimension must be 0 (auto-derive), 2, or 3");
        }

        input.validate();
        data.validate();
        mesh.validate();
        execution.validate();
        output.validate();
    }

    /**
     * @brief Load configuration from YAML file
     */
    static TrackingConfig from_yaml(const std::string& path);

    /**
     * @brief Save configuration to YAML file
     */
    void to_yaml(const std::string& path) const;

    /**
     * @brief Load from YAML node (for nested configs)
     */
    static TrackingConfig from_yaml_node(const YAML::Node& node);

    /**
     * @brief Convert to YAML node
     */
    YAML::Node to_yaml_node() const;

    // Helper for enum conversions (public for use in implementation)
    static FeatureType parse_feature_type(const std::string& str);
    static std::string feature_type_to_string(FeatureType type);

    static InputType parse_input_type(const std::string& str);
    static std::string input_type_to_string(InputType type);

    static DataSourceType parse_data_source_type(const std::string& str);
    static std::string data_source_type_to_string(DataSourceType type);

    static Backend parse_backend(const std::string& str);
    static std::string backend_to_string(Backend backend);

    static Precision parse_precision(const std::string& str);
    static std::string precision_to_string(Precision precision);

    static MeshType parse_mesh_type(const std::string& str);
    static std::string mesh_type_to_string(MeshType type);

    static OutputType parse_output_type(const std::string& str);
    static std::string output_type_to_string(OutputType type);
};

} // namespace ftk2
