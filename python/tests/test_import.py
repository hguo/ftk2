import ftk2


def test_version():
    assert hasattr(ftk2, "__version__")
    assert isinstance(ftk2.__version__, str)


def test_is_available_callable():
    assert callable(ftk2.is_available)
    # Should not raise regardless of native build
    avail = ftk2.is_available()
    assert isinstance(avail, bool)


def test_native_symbols_present_or_fallback():
    # In fallback mode, symbols are None/Unavailable but module still importable
    # In native mode, they are real types
    assert hasattr(ftk2, "track_critical_points")
    assert hasattr(ftk2, "track_from_yaml")


def test_ecosystem_helpers_always_importable():
    # New BatchMlerp + distributed streaming APIs must be importable even without native
    assert hasattr(ftk2, "BatchMlerp")
    assert hasattr(ftk2, "TimeShardSpec")
    assert hasattr(ftk2, "PersistentDeviceBuffers")
    assert hasattr(ftk2, "simulate_distributed_streaming")
    assert hasattr(ftk2, "weak_scale_projections")


def test_batch_mlerp_import():
    from ftk2.batch_mlerp import BatchMlerp, plume_synthetic_field
    assert BatchMlerp is not None
    assert plume_synthetic_field is not None


def test_distributed_streaming_import():
    from ftk2.distributed_streaming import TimeShardSpec, PersistentDeviceBuffers
    assert TimeShardSpec is not None
    assert PersistentDeviceBuffers is not None
