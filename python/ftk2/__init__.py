"""
PyFTK2 - Python bindings for FTK2 feature tracking.

High-level interface mirrors the C++ TrackingConfig / FeatureTracker API
and exposes numpy-friendly helpers.
"""

try:
    from ._ftk2 import (
        FeatureType,
        InputType,
        DataSourceType,
        Backend,
        Precision,
        MeshType,
        OutputType,
        InputConfig,
        DataConfig,
        MeshConfig,
        ExecutionConfig,
        AttributeConfig,
        OutputConfig,
        FeatureOptions,
        TrackingConfig,
        TrackingResults,
        FeatureTracker,
        track_critical_points,
        ndarray_from_numpy_double,
        ndarray_from_numpy_float,
        ndarray_to_numpy_double,
        __version__,
    )
    _native_available = True
except ImportError as _e:
    # Graceful fallback when extension not built (e.g. pybind11 unavailable)
    _native_available = False
    _import_error = str(_e)
    __version__ = "0.1.0"

    class _Unavailable:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                f"PyFTK2 native extension not available: {_import_error}. "
                "Build with pybind11: cmake -Dpybind11_DIR=<path> .. && make"
            )

    FeatureType = InputType = DataSourceType = Backend = Precision = None
    MeshType = OutputType = None
    InputConfig = DataConfig = MeshConfig = ExecutionConfig = None
    AttributeConfig = OutputConfig = FeatureOptions = None
    TrackingConfig = TrackingResults = FeatureTracker = _Unavailable

    def track_critical_points(*args, **kwargs):
        raise ImportError(f"PyFTK2 native extension not available: {_import_error}")

    def ndarray_from_numpy_double(*args, **kwargs):
        raise ImportError(f"PyFTK2 native extension not available: {_import_error}")

    def ndarray_from_numpy_float(*args, **kwargs):
        raise ImportError(f"PyFTK2 native extension not available: {_import_error}")

    def ndarray_to_numpy_double(*args, **kwargs):
        raise ImportError(f"PyFTK2 native extension not available: {_import_error}")


# Ecosystem helpers (pure-Python, always available — GPU/MPI emulation)
try:
    from .batch_mlerp import BatchMlerp, BatchMlerpConfig, plume_synthetic_field  # noqa: F401
    from .distributed_streaming import (  # noqa: F401
        TimeShardSpec,
        PersistentDeviceBuffers,
        simulate_distributed_streaming,
        weak_scale_projections,
    )
except Exception:
    pass


def is_available():
    """Return True if native extension was loaded."""
    return _native_available


def track_from_yaml(yaml_path):
    """Convenience: load config from YAML and execute tracking.

    Parameters
    ----------
    yaml_path : str
        Path to YAML tracking configuration.

    Returns
    -------
    TrackingResults
    """
    tracker = FeatureTracker.from_yaml(yaml_path)
    return tracker.execute()


__all__ = [
    "FeatureType",
    "InputType",
    "DataSourceType",
    "Backend",
    "Precision",
    "MeshType",
    "OutputType",
    "InputConfig",
    "DataConfig",
    "MeshConfig",
    "ExecutionConfig",
    "AttributeConfig",
    "OutputConfig",
    "FeatureOptions",
    "TrackingConfig",
    "TrackingResults",
    "FeatureTracker",
    "track_critical_points",
    "track_from_yaml",
    "ndarray_from_numpy_double",
    "ndarray_from_numpy_float",
    "ndarray_to_numpy_double",
    "is_available",
    "__version__",
]
