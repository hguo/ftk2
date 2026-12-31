"""
Distributed streaming — Python mirror of C++ distributed_streaming_engine.hpp

Provides TimeShardSpec, PersistentDeviceBuffers (projection), and
DistributedStreamingEngine (thin Python simulation) for tutorials.

C++ counterparts:
  ftk2::distributed::TimeShardSpec
  ftk2::distributed::PersistentDeviceBuffers<T>
  ftk2::distributed::DistributedStreamingEngine<T, Predicate>
  ftk2::distributed::ExtrudedGpuStreamingHelper<T>

For 48M W7-X: 384*384*325=47.9M verts/timestep x256 =98GB scalar, 1.5TB tets
  2-slab per rank = 0.768 GB fits 40GB A100
  With P=32: per-rank total w/o streaming would be 3.1GB but still fits,
             but 1TB 512^3 x1000 case blows to 33.6GB -> needs streaming.

This Python module simulates the sharding + streaming loop so tutorials
run without MPI or GPU.
"""

from dataclasses import dataclass
import numpy as np
from typing import Tuple, List, Optional, Dict
import time


@dataclass
class TimeShardSpec:
    """
    Time-axis sharding (mirrors C++ TimeShardSpec).
    Balanced: first rem ranks get +1 timestep.
    Ghost width =1 for one-ring in time.
    """
    n_ranks: int = 1
    rank: int = 0
    n_timesteps_global: int = 0
    ghost_width: int = 1
    verbose: bool = False

    def owned_range(self) -> Tuple[int, int]:
        return self.owned_range_for_rank(self.rank)

    def owned_range_for_rank(self, r: int) -> Tuple[int, int]:
        P = self.n_ranks
        Nt = self.n_timesteps_global
        if P <= 1:
            return (0, Nt)
        base = Nt // P
        rem = Nt % P
        off = 0
        for i in range(r):
            off += base + (1 if i < rem else 0)
        cnt = base + (1 if r < rem else 0)
        return (off, off + cnt)

    def ghost_range(self) -> Tuple[int, int]:
        off, end = self.owned_range()
        glo = max(0, off - self.ghost_width)
        ghi = min(self.n_timesteps_global, end + self.ghost_width)
        return (glo, ghi)

    def n_slabs_owned(self) -> int:
        off, end = self.owned_range()
        if end - off <= 1:
            return 0
        return (end - off) - 1

    def to_string(self) -> str:
        off, end = self.owned_range()
        glo, ghi = self.ghost_range()
        return (f"TimeShardSpec{{ rank={self.rank}/{self.n_ranks} "
                f"Nt={self.n_timesteps_global} owned=[{off},{end}) "
                f"ghost=[{glo},{ghi}) slabs={self.n_slabs_owned()} }}")


class PersistentDeviceBuffers:
    """
    Per-rank persistent device buffers projection (CPU emulation).
    C++ PersistentDeviceBuffers<T> allocates d_t0/d_t1 once per rank.
    Here we just track sizing and provide upload_pair/rotate helpers for demo.
    """

    def __init__(self, var_names: List[str], n_spatial: int, dtype=np.float64):
        self.var_names = list(var_names)
        self.n_spatial = n_spatial
        self.dtype = np.dtype(dtype)
        self.initialized = True
        # host mirrors [var][N]
        self.h_t0: Dict[str, np.ndarray] = {vn: np.zeros(n_spatial, dtype=dtype) for vn in var_names}
        self.h_t1: Dict[str, np.ndarray] = {vn: np.zeros(n_spatial, dtype=dtype) for vn in var_names}
        self._device_bytes = len(var_names) * n_spatial * self.dtype.itemsize * 2

    def device_bytes(self) -> int:
        return self._device_bytes

    def device_mb(self) -> float:
        return self._device_bytes / (1024 * 1024)

    def upload_pair(self, d0: Dict[str, np.ndarray], d1: Dict[str, np.ndarray]):
        for vn in self.var_names:
            if vn in d0:
                self.h_t0[vn][:] = d0[vn].reshape(-1)
            if vn in d1:
                self.h_t1[vn][:] = d1[vn].reshape(-1)

    def rotate(self):
        self.h_t0, self.h_t1 = self.h_t1, self.h_t0

    @staticmethod
    def projection_report(n_spatial: int, Nt: int, var_names: List[str], dtype=np.float64, P_list=(1, 2, 8, 32)):
        """Print weak-scale projection table (used in notebooks)."""
        dtype = np.dtype(dtype)
        bpe = dtype.itemsize
        nvars = len(var_names)
        total_bytes = n_spatial * Nt * nvars * bpe
        two_slab_bytes = n_spatial * 2 * nvars * bpe
        print(f"  n_spatial={n_spatial/1e6:.1f}M  Nt={Nt}  nvars={nvars}  bpe={bpe}")
        print(f"  total scalar: {total_bytes/1e9:.2f} GB")
        print(f"  2-slab per rank: {two_slab_bytes/1e6:.1f} MB ({two_slab_bytes/1e9:.3f} GB)")
        for P in P_list:
            per_rank_total = n_spatial * (Nt / P) * nvars * bpe
            print(f"  P={P:2d}: per-rank w/o streaming {per_rank_total/1e9:.2f} GB  "
                  f"slabs/rank={Nt//P}  2-slab still {two_slab_bytes/1e9:.3f} GB {'FITS 40GB' if two_slab_bytes < 40e9 else 'OOM'}")


def simulate_distributed_streaming(n_spatial: int, Nt: int, P: int = 4, var_names=("f",), dtype=np.float64):
    """
    Simulate rank-collective sharded stream.read() loop for tutorial.
    No MPI required — loops over ranks sequentially and reports what each rank would do.
    """
    print(f"=== Distributed streaming simulation: n_spatial={n_spatial} Nt={Nt} P={P} ===")
    for rank in range(P):
        shard = TimeShardSpec(n_ranks=P, rank=rank, n_timesteps_global=Nt, ghost_width=1)
        off, end = shard.owned_range()
        glo, ghi = shard.ghost_range()
        n_slabs = shard.n_slabs_owned()
        bufs = PersistentDeviceBuffers(list(var_names), n_spatial, dtype=dtype)
        print(f"  rank {rank}: owned [{off},{end}) ghost [{glo},{ghi}) slabs={n_slabs} "
              f"bufs {bufs.device_mb():.1f} MB")
        # simulate per-slab feed
        for slab in range(n_slabs):
            t0 = off + slab
            t1 = t0 + 1
            # mock upload/rotate
            if slab > 0:
                bufs.rotate()
            # In real C++: stream.read(t0) sharded, upload_pair, feed slab_mesh
            pass
    print(f"  -> All ranks O(2) slabs, max persistent {PersistentDeviceBuffers(list(var_names), n_spatial, dtype).device_mb():.1f} MB/rank")


def weak_scale_projections():
    """Print projections for W7-X, ITER, 512^3 benchmarks (for notebooks)."""
    targets = [
        ("W7-X 48M x256", 48e6, 256),
        ("W7-X native 47.9M (384x384x325) x256", 384*384*325, 256),
        ("ITER 5.4M x200", 5.4e6, 200),
        ("512^3 x1000 (1TB)", 512**3, 1000),
    ]
    for name, nsp, Nt in targets:
        print(f"\n{name}:")
        PersistentDeviceBuffers.projection_report(int(nsp), Nt, ["f"], dtype=np.float64)


__all__ = ["TimeShardSpec", "PersistentDeviceBuffers", "simulate_distributed_streaming", "weak_scale_projections"]
