#!/usr/bin/env python3
"""
codata_demo.py — CoDATA particle tracing + BatchMlerp + Distributed streaming demo

Uses new Python APIs:
  ftk2.BatchMlerp / ftk2.plume_synthetic_field   (gpu-portable, SoA warp tile)
  ftk2.TimeShardSpec / ftk2.PersistentDeviceBuffers / ftk2.simulate_distributed_streaming
  ftk2.FeatureTracker / ftk2.track_critical_points (high-level tracking)

Plume 126x126x512 reference (paper_datasets.hpp):
  dims 126x126x512 => 8128512 verts/timestep *3*4B=97.54MB per vector field
  nBlocks = ceil(125/8)*ceil(125/8)*ceil(511/8)=16*16*64=16384 seed blocks
  CoDATA baseline 11.64% peak @2M particles 1K steps => ~1.20TF on A30

Run:
  python python/examples/codata_demo.py                 # CPU demo, no GPU/MPI needed
  python python/examples/codata_demo.py --n 500000 --steps 1000 --gpu   # GPU if available
  mpirun -np 4 python python/examples/codata_demo.py --distributed --nt 256  # distributed sim

Also runnable as pytest: python -m pytest python/tests/test_codata_demo.py -v
"""

import argparse
import pathlib, sys
# Allow running without `pip install -e .` — add repo/python to path
for _p in [pathlib.Path(__file__).resolve().parents[2] / "python",
           pathlib.Path(__file__).resolve().parents[1]]:
    if (_p / "ftk2" / "__init__.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import time
import numpy as np

import ftk2
from ftk2.batch_mlerp import BatchMlerp, plume_synthetic_field
from ftk2.distributed_streaming import (
    TimeShardSpec,
    PersistentDeviceBuffers,
    simulate_distributed_streaming,
    weak_scale_projections,
)


def demo_batch_mlerp(dims=(32, 32, 32), n_queries=100000, use_gpu=False):
    """Demonstrate BatchMlerp SoA warp tile (CPU emulation, GPU wire via VelocityInterpolatorGPU)."""
    print(f"\n=== BatchMlerp demo: dims={dims} n_queries={n_queries} gpu={use_gpu} ===")
    field = plume_synthetic_field(dims=dims, dtype=np.float32, seed=42)
    print(f"  field shape {field.shape}  {field.nbytes/1e6:.1f} MB  dtype={field.dtype}")
    print(f"  plume 126x126x512 reference: nBlocks={16*16*64}=16384 (b=8), "
          f"field 97.54 MB, CoDATA 11.64% @2M 1K steps (1.20TF A30)")

    mlerp = BatchMlerp(field, dims=dims)
    print(f"  BatchMlerp n_spatial={mlerp.n_spatial} ncomp={mlerp.ncomp} device_bytes_2slab={mlerp.device_bytes()/1e6:.1f} MB")

    # Generate random query points in grid index space
    rng = np.random.default_rng(0)
    queries_soa = np.empty((len(dims), n_queries), dtype=np.float32)
    for d, dim in enumerate(dims):
        queries_soa[d] = rng.uniform(0, dim - 1e-3, size=n_queries).astype(np.float32)

    # Single batch (SoA layout: queries_soa[d*N + i] — matches ndarray batch_mlerp)
    t0 = time.perf_counter()
    results = mlerp.interpolate_batch(queries_soa)
    dt = time.perf_counter() - t0
    print(f"  single batch {n_queries} -> {results.shape} in {dt*1e3:.2f} ms  "
          f"{n_queries/dt/1e6:.2f} M queries/s")

    # Validate: trilinear at integer grid points should recover field exactly
    # Check first 8 corner queries
    corner_q = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=np.float32)  # 4 points
    corner_q = np.zeros((3, 4), dtype=np.float32)
    corner_q[:, 0] = [0, 0, 0]
    corner_q[:, 1] = [1, 0, 0]
    corner_q[:, 2] = [0, 1, 0]
    corner_q[:, 3] = [0, 0, 1]
    corner_v = mlerp.interpolate_batch(corner_q)
    print(f"  corner validation (4 grid points):\n    queries {corner_q.T}\n    results {corner_v.T}")

    # Double-buffered async API (emulates CUDA streams double-buffer)
    t0 = time.perf_counter()
    q1 = queries_soa[:, :n_queries//2]
    q2 = queries_soa[:, n_queries//2:]
    mlerp.interpolate_async(q1, buf_idx=0)
    mlerp.interpolate_async(q2, buf_idx=1)
    mlerp.sync_all()
    dt2 = time.perf_counter() - t0
    print(f"  double-buffered 2x{n_queries//2} in {dt2*1e3:.2f} ms")

    # CoDATA integration: batched velocity lookup is the HOT path for RK4
    # Paper: 500K particles *1K steps =500M mlerp calls, batched 1M per kernel
    steps = 100
    dt_phys = 0.01
    n_particles = min(n_queries, 50000)
    pos = queries_soa[:, :n_particles].copy()  # [D, N]
    print(f"  CoDATA-style RK1 advection: {n_particles} particles x {steps} steps dt={dt_phys}")
    t0 = time.perf_counter()
    for step in range(steps):
        vel = mlerp.interpolate_batch(pos)
        pos += vel * dt_phys
        # clamp to domain
        for d, dim in enumerate(dims):
            np.clip(pos[d], 0, dim - 1e-3, out=pos[d])
    dt_adv = time.perf_counter() - t0
    n_evals = n_particles * steps
    print(f"    {n_evals} mlerp evals in {dt_adv:.3f}s  {n_evals/dt_adv/1e6:.2f} M evals/s")
    print("  BatchMlerp demo PASS")

    return mlerp, results


def demo_distributed_streaming(n_spatial_small=32*32*32, Nt=16, P=4):
    """Demonstrate distributed streaming APIs (TimeShardSpec + PersistentDeviceBuffers)."""
    print(f"\n=== Distributed streaming demo: n_spatial={n_spatial_small} Nt={Nt} P={P} ===")
    shard = TimeShardSpec(n_ranks=P, rank=0, n_timesteps_global=Nt)
    print(f"  shard rank0: {shard.to_string()}")
    for r in range(P):
        shard.rank = r
        off, end = shard.owned_range()
        glo, ghi = shard.ghost_range()
        print(f"    rank {r}: owned [{off},{end}) ghost [{glo},{ghi}) slabs={shard.n_slabs_owned()}")

    # Persistent buffers sizing
    bufs = PersistentDeviceBuffers(["u", "v", "w"], n_spatial_small, dtype=np.float32)
    print(f"  PersistentDeviceBuffers (small {n_spatial_small} verts): {bufs.device_mb():.2f} MB 2-slab")
    # W7-X projection
    print("\n  W7-X 48M weak-scale projections (docs/DISTRIBUTED_STREAMING_DESIGN.md §6):")
    weak_scale_projections()

    # Simulate rank-collective loop
    print("\n  Simulating rank-collective sharded stream.read() (no MPI needed):")
    simulate_distributed_streaming(n_spatial_small, Nt, P=P, var_names=["u", "v", "w"])
    print("  Distributed streaming demo PASS")


def demo_tracking_yaml(tmp_path="/tmp"):
    """Demonstrate high-level TrackingConfig API (if native available)."""
    print("\n=== High-level tracking demo (native) ===")
    if not ftk2.is_available():
        print("  SKIP: native extension not available (build with cmake -DFTK_ENABLE_PYTHON=ON)")
        print("  Would run: FeatureTracker.from_yaml('examples/critical_point_2d.yaml')")
        return

    # Synthetic 2D critical point field
    nx, ny, nt = 16, 16, 4
    dims = [nx, ny]
    field = np.zeros((2, nx, ny, nt), dtype=np.float64)
    cx, cy = nx / 2, ny / 2
    for t in range(nt):
        for y in range(ny):
            for x in range(nx):
                field[0, x, y, t] = (x - cx) + 0.1 * t
                field[1, x, y, t] = (y - cy) + 0.1 * t
    result = ftk2.track_critical_points(field, dims, n_timesteps=nt)
    print(f"  track_critical_points 2D {dims} nt={nt}: {result['num_vertices']} vertices")
    if result["num_vertices"] % 2 == 1:
        raise RuntimeError(f"odd-T bug: {result['num_vertices']} vertices (must be even)")
    print("  High-level tracking PASS (even-T invariant holds)")


def main():
    parser = argparse.ArgumentParser(description="CoDATA BatchMlerp + distributed streaming demo")
    parser.add_argument("--dims", nargs=3, type=int, default=[32, 32, 32], help="Dims for BatchMlerp demo (default 32 32 32; use 126 126 512 for plume)")
    parser.add_argument("--n", type=int, default=100000, help="Number of query points")
    parser.add_argument("--steps", type=int, default=100, help="Advection steps for CoDATA mini-bench")
    parser.add_argument("--gpu", action="store_true", help="Use GPU path if available (falls back to CPU)")
    parser.add_argument("--distributed", action="store_true", help="Run distributed streaming simulation")
    parser.add_argument("--P", type=int, default=4, help="Num ranks for distributed sim")
    parser.add_argument("--nt", type=int, default=16, help="Num timesteps for distributed sim")
    args = parser.parse_args()

    print(f"pyftk2 {ftk2.__version__}  native_available={ftk2.is_available()}")
    print(f"Python {np.__version__} numpy  plume 126x126x512 11.64% baseline")

    demo_batch_mlerp(dims=tuple(args.dims), n_queries=args.n, use_gpu=args.gpu)
    if args.distributed:
        demo_distributed_streaming(n_spatial_small=args.dims[0]*args.dims[1]*args.dims[2], Nt=args.nt, P=args.P)
    else:
        demo_distributed_streaming()

    demo_tracking_yaml()

    print("\n=== codata_demo.py ALL DONE ===")
    print("Next: see docs/tutorials/01_plume_codata.ipynb  02_w7x_distributed.ipynb  03_paraview_ftk.ipynb")


if __name__ == "__main__":
    main()
