"""
PyFTK2 - Python bindings for FTK2 feature tracking.

High-level interface mirrors the C++ TrackingConfig / FeatureTracker API
and exposes numpy-friendly helpers including FeatureComplex -> numpy.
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
        FeatureComplex,
        FeatureElement,
        Simplex,
        SimplexIndices,
        Mesh,
        RegularSimplicialMesh,
        ExtrudedSimplicialMesh,
        track_critical_points as _track_critical_points_raw,
        complex_to_numpy,
        tracking_results_to_numpy,
        ndarray_from_numpy_double,
        ndarray_from_numpy_float,
        ndarray_to_numpy_double,
        __version__,
    )
    _native_available = True
except ImportError as _e:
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
    FeatureComplex = FeatureElement = Simplex = SimplexIndices = _Unavailable
    Mesh = RegularSimplicialMesh = ExtrudedSimplicialMesh = _Unavailable

    def _track_critical_points_raw(*args, **kwargs):
        raise ImportError(f"PyFTK2 native extension not available: {_import_error}")

    def complex_to_numpy(*args, **kwargs):
        raise ImportError(f"PyFTK2 native extension not available: {_import_error}")

    def tracking_results_to_numpy(*args, **kwargs):
        raise ImportError(f"PyFTK2 native extension not available: {_import_error}")

    def ndarray_from_numpy_double(*args, **kwargs):
        raise ImportError(f"PyFTK2 native extension not available: {_import_error}")

    def ndarray_from_numpy_float(*args, **kwargs):
        raise ImportError(f"PyFTK2 native extension not available: {_import_error}")

    def ndarray_to_numpy_double(*args, **kwargs):
        raise ImportError(f"PyFTK2 native extension not available: {_import_error}")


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


def track_critical_points(mesh, field=None, n_timesteps=1, field_type="flow", **kwargs):
    """Convenience wrapper: track critical points from numpy field.

    Supports both signatures:
      - track_critical_points(mesh, field)  # mesh first (preferred)
      - track_critical_points(field, dims)  # field first (legacy, dims=mesh)

    Parameters
    ----------
    mesh : list/tuple or Mesh or ndarray
        Spatial dimensions (e.g. [8,8,8] or [16,16]) or Mesh object.
        If a numpy array is passed as first arg, it is treated as field
        and second arg is interpreted as dims (legacy compatibility).
    field : ndarray, optional
        Vector field array, shape [ncomp, nx, ny, (nz,) nt] for regular grid.
        Required when mesh is dimensions/Mesh; if mesh is actually field,
        this should be dims.
    n_timesteps : int
        Number of timesteps in last dimension (default 1).
    field_type : str
        'flow' or 'gradient'.

    Returns
    -------
    dict
        Results dict with num_vertices, vertices, etc. as returned by
        the native track_critical_points.

    Examples
    --------
    >>> import numpy as np, ftk2
    >>> dims = [8,8,8]
    >>> field = np.zeros((3,8,8,8))  # synthetic
    >>> result = ftk2.track_critical_points(dims, field)
    >>> assert result['num_vertices'] % 2 == 0
    """
    import numpy as np
    # Detect legacy signature: first arg is ndarray (field), second is dims
    if field is not None and isinstance(mesh, np.ndarray):
        # mesh is actually field, field is dims — swap
        field_arr = mesh
        dims = field
        if isinstance(dims, (list, tuple)):
            dims = list(dims)
        else:
            # dims might be Mesh object passed as second arg incorrectly; handle
            try:
                dims = list(dims)
            except Exception:
                raise ValueError("Legacy signature: second arg must be dims list/tuple")
        return _track_critical_points_raw(field_arr, dims, n_timesteps=n_timesteps, field_type=field_type)

    # Preferred signature: mesh first
    if field is None:
        raise ValueError("track_critical_points(mesh, field): field is required (second arg)")

    # Resolve mesh -> dims
    if isinstance(mesh, (list, tuple)):
        dims = list(mesh)
    elif hasattr(mesh, "get_local_dims"):
        # Mesh object
        try:
            dims = list(mesh.get_local_dims())
        except Exception:
            # Extruded mesh: try base
            dims = list(mesh.get_local_dims())
    elif isinstance(mesh, Mesh):
        dims = list(mesh.get_local_dims())
    else:
        # Try to interpret mesh as dims-like
        try:
            dims = list(mesh)
        except Exception:
            raise ValueError(f"Cannot interpret mesh argument {mesh!r} as dims or Mesh")

    # field is ndarray
    if not isinstance(field, np.ndarray):
        raise ValueError("field must be numpy ndarray, got %r" % type(field))

    return _track_critical_points_raw(field, dims, n_timesteps=n_timesteps, field_type=field_type)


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
    "FeatureComplex",
    "FeatureElement",
    "Simplex",
    "SimplexIndices",
    "Mesh",
    "RegularSimplicialMesh",
    "ExtrudedSimplicialMesh",
    "track_critical_points",
    "complex_to_numpy",
    "tracking_results_to_numpy",
    "track_from_yaml",
    "ndarray_from_numpy_double",
    "ndarray_from_numpy_float",
    "ndarray_to_numpy_double",
    "is_available",
    "__version__",
]
