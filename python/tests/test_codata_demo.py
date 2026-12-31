import numpy as np


def test_codata_demo_import():
    import pathlib, importlib.util
    p = pathlib.Path(__file__).parents[1] / "examples" / "codata_demo.py"
    assert p.exists(), f"{p} missing"
    spec = importlib.util.spec_from_file_location("codata_demo", str(p))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert hasattr(m, "demo_batch_mlerp")
    assert hasattr(m, "demo_distributed_streaming")


def test_codata_demo_batch_mlerp_small():
    from ftk2.batch_mlerp import BatchMlerp, plume_synthetic_field
    # Lightweight version of demo_batch_mlerp with tiny dims
    dims = (8, 8, 8)
    field = plume_synthetic_field(dims=dims, seed=0)
    mlerp = BatchMlerp(field, dims=dims)
    rng = np.random.default_rng(0)
    q = np.empty((3, 100), dtype=np.float32)
    for d, dim in enumerate(dims):
        q[d] = rng.uniform(0, dim - 1e-3, size=100).astype(np.float32)
    v = mlerp.interpolate_batch(q)
    assert v.shape == (3, 100)


def test_codata_demo_distributed_small():
    from ftk2.distributed_streaming import TimeShardSpec, PersistentDeviceBuffers
    P = 2
    Nt = 4
    for r in range(P):
        s = TimeShardSpec(n_ranks=P, rank=r, n_timesteps_global=Nt)
        assert s.n_slabs_owned() >= 0
    b = PersistentDeviceBuffers(["f"], 1000, dtype=np.float32)
    assert b.device_bytes() == 1000 * 4 * 2


def test_native_fallback_does_not_crash():
    import ftk2
    # In CI without build, native isUnavailable fallback should not crash
    assert hasattr(ftk2, "is_available")
    avail = ftk2.is_available()
    if not avail:
        # track_critical_points should raise ImportError with helpful message, not segfault
        try:
            ftk2.track_critical_points(np.zeros((2, 4, 4, 2)), [4, 4], n_timesteps=2)
            assert False, "should have raised ImportError in fallback"
        except ImportError as e:
            assert "native extension not available" in str(e).lower() or "pybind11" in str(e).lower()
    else:
        # When native available, smoke test synthetic 2D
        field = np.zeros((2, 8, 8, 2), dtype=np.float64)
        cx = cy = 4
        for t in range(2):
            for y in range(8):
                for x in range(8):
                    field[0, x, y, t] = x - cx
                    field[1, x, y, t] = y - cy
        r = ftk2.track_critical_points(field, [8, 8], n_timesteps=2)
        assert r["num_vertices"] % 2 == 0  # odd-T is always a bug
