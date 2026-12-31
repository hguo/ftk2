import numpy as np
import pytest
from ftk2.distributed_streaming import TimeShardSpec, PersistentDeviceBuffers, simulate_distributed_streaming


def test_time_shard_spec_basic():
    # From C++ test_time_shard_spec: Nt=8 P=2
    s = TimeShardSpec(n_ranks=2, n_timesteps_global=8, ghost_width=1, rank=0)
    assert s.owned_range() == (0, 4)
    assert s.n_slabs_owned() == 3
    s.rank = 1
    assert s.owned_range() == (4, 8)
    assert s.n_slabs_owned() == 3
    s.rank = 0
    assert s.ghost_range() == (0, 5)
    s.rank = 1
    assert s.ghost_range() == (3, 8)


def test_time_shard_spec_remainder():
    s = TimeShardSpec(n_ranks=3, n_timesteps_global=10, ghost_width=1)
    s.rank = 0
    assert s.owned_range() == (0, 4)
    s.rank = 1
    assert s.owned_range() == (4, 7)
    s.rank = 2
    assert s.owned_range() == (7, 10)


def test_time_shard_spec_plume_like():
    # W7-X 256 across 32 ranks
    P = 32
    Nt = 256
    total = 0
    for r in range(P):
        s = TimeShardSpec(n_ranks=P, rank=r, n_timesteps_global=Nt)
        off, end = s.owned_range()
        total += end - off
        # ghost clamped
        glo, ghi = s.ghost_range()
        assert 0 <= glo <= off
        assert end <= ghi <= Nt
        assert s.n_slabs_owned() == (end - off - 1) if end - off > 1 else 0
    assert total == Nt
    # 512^3 x1000 across 32
    Nt2 = 1000
    total2 = sum(TimeShardSpec(n_ranks=32, rank=r, n_timesteps_global=Nt2).owned_range()[1] -
                 TimeShardSpec(n_ranks=32, rank=r, n_timesteps_global=Nt2).owned_range()[0]
                 for r in range(32))
    assert total2 == 1000


def test_persistent_buffers_sizing():
    b = PersistentDeviceBuffers(["f"], 1000, dtype=np.float64)
    assert b.device_bytes() == 1000 * 8 * 2
    assert b.device_mb() == pytest.approx(1000 * 8 * 2 / (1024*1024))
    # W7-X 48M double 2-slab =768MB
    b2 = PersistentDeviceBuffers(["f"], 48_000_000, dtype=np.float64)
    assert b2.device_bytes() == 768_000_000
    assert b2.device_mb() == pytest.approx(768_000_000 / (1024*1024))
    # 512^3 double 2-slab =2.15GB
    n512 = 512**3
    b3 = PersistentDeviceBuffers(["f"], n512, dtype=np.float64)
    assert b3.device_bytes() == n512 * 8 * 2
    assert b3.device_mb() == pytest.approx(n512 * 16 / (1024*1024), rel=1e-6)


def test_persistent_buffers_upload_rotate():
    b = PersistentDeviceBuffers(["f", "g"], 10, dtype=np.float64)
    d0 = {"f": np.arange(10, dtype=np.float64), "g": np.arange(10, 20, dtype=np.float64)}
    d1 = {"f": np.arange(10, 20, dtype=np.float64), "g": np.arange(20, 30, dtype=np.float64)}
    b.upload_pair(d0, d1)
    assert np.allclose(b.h_t0["f"], np.arange(10))
    assert np.allclose(b.h_t1["f"], np.arange(10, 20))
    b.rotate()
    assert np.allclose(b.h_t0["f"], np.arange(10, 20))


def test_simulate_distributed_streaming():
    # Should not raise; prints but we just check it completes
    simulate_distributed_streaming(1000, 8, P=2, var_names=["f"])
    simulate_distributed_streaming(1000, 8, P=4, var_names=["u", "v", "w"])


def test_ghost_width_one_ring():
    # Ghost width 1 ensures stitching across partition boundaries (one-ring in time)
    s = TimeShardSpec(n_ranks=4, n_timesteps_global=16, ghost_width=1, rank=1)
    off, end = s.owned_range()
    glo, ghi = s.ghost_range()
    assert glo == off - 1
    assert ghi == end + 1
    # Edge ranks clamped
    s.rank = 0
    glo0, ghi0 = s.ghost_range()
    assert glo0 == 0
    s.rank = 3
    glo3, ghi3 = s.ghost_range()
    assert ghi3 == 16
