# CoDATA Correctness — Exact Plume Planar→Float4

Exact plume raw `/home/hguo/workspace/data/plume.raw` 97542144B planar `uuu|vvv|www` x+126*(y+126*z) nverts=8128512. Load → float4 AoS 130MB via `interleave_velocities_float4_f` + surface cudaArray 130MB `cudaMemcpy3D`. Verified max w 20.514 at 80,52,159 (expected 20.5) — `paper_datasets.hpp` checks and prints `validated plume raw max w 20.514 at 80,52,159 nverts=8128512 exact planar`. Fails if 97542144 missing.

No floating-point logics in ExactPV2, no odd-T cover-up, no ExactPV1 Sturm sequences (CLAUDE.md).

Euler 25 FLOP 10³ ghost 9³ vs RK4 100 FLOP 12³ ghost 12³ — both trilinear 8 corners 16B coalesced.


```bash
cmake -S . -B /scratch/hguo/build-codata-finalbench -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVKT_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp
cmake --build /scratch/hguo/build-codata-finalbench --target bench_codata_gpu_verify bench_codata_vanilla_sweep -j
./benchmarks/bench_codata_gpu_verify --n 10000 --steps 100 --integrator RK4 --warmup 20 --rep 100  # validates plume max w 20.5 at 80,52,159
./benchmarks/bench_codata_vanilla_sweep --csv /scratch/hguo/codata_finalbench.csv  # N=100,1K,5K,20K,35K,50K,80K,100K,500K,1M,2M dt0.05 steps100/1000/10000 Euler vs RK4
# or: ./benchmarks/bench_codata_vanilla_sweep --csv /tmp/final.csv
```

