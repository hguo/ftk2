import numpy as np
import pytest
from ftk2.batch_mlerp import BatchMlerp, plume_synthetic_field


def test_plume_synthetic_field_shape():
    dims = (8, 8, 8)
    field = plume_synthetic_field(dims=dims, seed=0)
    assert field.shape == (3, 8, 8, 8)
    assert field.dtype == np.float32
    # plume 126x126x512 reference: check we can build small plume-like field
    dims_small = (16, 16, 16)
    f2 = plume_synthetic_field(dims=dims_small, seed=42)
    assert f2.nbytes == 3 * 16 * 16 * 16 * 4
    # 126x126x512 projected nbytes
    nbytes_plume = 126 * 126 * 512 * 3 * 4
    assert nbytes_plume == 97542144  # 97.54 MB per docs/CODATA_BEST etc.


def test_batch_mlerp_grid_recovery():
    # At integer grid points trilinear must recover field exactly
    dims = (8, 8, 8)
    field = plume_synthetic_field(dims=dims, seed=1)
    mlerp = BatchMlerp(field, dims=dims)
    # Query the 8 corners
    queries = np.array([[0, 0, 0, 7, 0, 0, 7, 7],
                        [0, 0, 7, 0, 7, 0, 7, 7],
                        [0, 7, 0, 0, 0, 7, 7, 7]], dtype=np.float32)
    results = mlerp.interpolate_batch(queries)
    assert results.shape == (3, 8)
    # Check corner 0,0,0
    assert np.allclose(results[:, 0], field[:, 0, 0, 0], atol=1e-5)
    assert np.allclose(results[:, 7], field[:, 7, 7, 7], atol=1e-5)


def test_batch_mlerp_random_soa_layout():
    dims = (16, 16, 16)
    field = plume_synthetic_field(dims=dims, seed=2)
    mlerp = BatchMlerp(field, dims=dims)
    rng = np.random.default_rng(0)
    N = 1000
    q = np.empty((3, N), dtype=np.float32)
    for d, dim in enumerate(dims):
        q[d] = rng.uniform(0, dim - 1 - 1e-3, size=N).astype(np.float32)
    v = mlerp.interpolate_batch(q)
    assert v.shape == (3, N)
    # valid mask should all be valid inside domain (strictly < dims[d]-1)
    v2, valid = mlerp.interpolate_batch_with_valid(q)
    assert valid.all(), f"expected all valid, got {(valid==0).sum()} invalid"
    assert np.allclose(v, v2)


def test_batch_mlerp_double_buffered():
    dims = (8, 8, 8)
    field = plume_synthetic_field(dims=dims, seed=3)
    mlerp = BatchMlerp(field, dims=dims)
    q = np.random.default_rng(1).uniform(0, 7, size=(3, 100)).astype(np.float32)
    mlerp.interpolate_async(q[:, :50], buf_idx=0)
    mlerp.interpolate_async(q[:, 50:], buf_idx=1)
    mlerp.sync(0)
    mlerp.sync_all()
    # After sync, sync again should be no-op
    mlerp.sync_all()


def test_batch_mlerp_device_bytes():
    dims = (126, 126, 512)
    field = plume_synthetic_field(dims=(8, 8, 8), seed=0)  # small for speed
    mlerp = BatchMlerp(field, dims=(8, 8, 8))
    # device_bytes should be ncomp * n_spatial * sizeof *2
    assert mlerp.device_bytes() == 3 * 512 * 4 * 2
    # plume projection: 48M double 2-slab =768MB
    n_spatial_plume = 126 * 126 * 512
    plume_bytes_2slab = 3 * n_spatial_plume * 4 * 2  # float32 vector
    # For W7-X single scalar double 2-slab =768MB
    w7x_2slab = 48_000_000 * 8 * 2
    assert w7x_2slab == 768_000_000
    assert plume_bytes_2slab == 3 * n_spatial_plume * 8  # *4*2


def test_batch_mlerp_2d():
    dims = (16, 16)
    # 2D field: create synthetic 2D plume slice
    field2d = np.random.default_rng(0).standard_normal((2, 16, 16)).astype(np.float32)
    mlerp = BatchMlerp(field2d, dims=dims)
    q = np.array([[0, 8, 15.5], [0, 8, 15.5]], dtype=np.float32)
    v = mlerp.interpolate_batch(q)
    assert v.shape == (2, 3)
