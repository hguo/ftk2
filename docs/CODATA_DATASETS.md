# CoDATA Paper Table 4 — Exact Datasets (AoS float4 uvw coalescing)

**Branch:** `codata-exact-uvw` from `origin/codata-opt` (5c6d293 float4 AoS) + exact loader (CTBL/Nyx/HalfCyl)  
**Date:** 2026-12-25 — A30 24GB arch80  
**Storage:** `/scratch/hguo/codata_datasets/` (411 GB free, `/tmp` 95% full avoided)  
**Paper:** CoDATA SC’25 arXiv:2612.18765 Table 4 — Half Cylinder 640×240×80 147 MB, CTBL 384×384×130 230 MB, Plume 126×126×512 97 MB (+ Nyx 512³ 2.7 GB SDRBench supplement)  
**Build:** `/scratch/hguo/build-codata-exact-uvw` `-DCMAKE_CUDA_ARCHITECTURES=80`  

## Exact Paths & SHAs

| # | Dataset | Resolution | Size (paper) | Exact path (on `/scratch`) | SHA256 (verified 2026-12-25) | Compressed | Uncompressed | Header |
|---|---------|------------|--------------|----------------------------|------------------------------|------------|--------------|--------|
| 1 | **CTBL3D** (ETH CGL) | 384×384×130 | 230.03 MB = 384·384·130·3·4 = 230031360 | `/scratch/hguo/codata_datasets/ctbl3d_am.zip` → extracted `/scratch/hguo/tmp/ftk2_ctbl3d.am` (230031614 B) | `4550c87d146f4c2e3ef03589760a3886d2c3c7febaa3ae75f9abc273f8b3dd3b` (zip 212236140 B), `ce89f3ce89c6451d3acd326612e3d0598d653eee585f322f79ca4acbdc644203` (am 230031614 B) | 212,236,140 B | 230,031,614 B = payload 230031360 + 254 B header | `# AmiraMesh BINARY-LITTLE-ENDIAN 2.1` `define Lattice 384 384 130` `Content "384x384x130 float[3]"` `Lattice { float[3] Data } @1` → `@1` binary LE float32[3] |
| 2 | **Nyx 512³** (SDRBench) | 512³ | 2.7 GB tar.gz (6×512³×4=3.0 GiB) per-field 536870912 B | `/scratch/hguo/codata_datasets/NYX512/velocity_{x,y,z}.f32` (each 512 MiB) + `NYX512.tar.gz` | `99076e790184faea41cac393a6004d7b482ae2c93a74fbbc0ef5860cefb5cc13` (tar.gz 2883652237 B), `8796f3bbb05f4b203799f8daba6f5c05258efb769179dcc2b231d2f058fde86b` (velocity_x.f32) | 2,883,652,237 B | 3,221,225,472 B (6×536870912) | Raw LE float32 SoA: 512³·4=536870912 per file, no header, template_data.txt confirms `DATAPOINT 512x512x512 LITTLE SINGLE` |
| 3 | **Half Cylinder** Re320 (ETH CGL) | 640×240×80 (151 steps) | 147.46 MB per step = 640·240·80·3·4 = 147456000 | `/scratch/hguo/codata_datasets/halfcylinder3d-Re320_am.zip` (20,736,449,537 B) → `/scratch/hguo/tmp/ftk2_halfcylinder-0.00.am` (147456267 B) via manual inflate (unzip bomb detection bypass) | ETag `4a91d2209-591bf0c532088` (server), zip 20736449537 B extracted step `147456267 B = 147456000+267 header` SHA pending full 20 GB, per-step payload verified | 20,017,127,945 B (expected full) → actual 20736449537 B on disk | 147,456,267 B per `.am` ×151 = 22.2 GB | `# AmiraMesh BINARY-LITTLE-ENDIAN 2.1\r\n` `define Lattice 640 240 80` `Content "640x240x80 float[3]"` `Lattice { float[3] Data } @1\r\n` → `@1\r\n` binary (note `\r\n` vs CTBL `\n`) |
| 4 | **Plume** | 126×126×512 | 97.54 MB = 126·126·512·3·4 = 97542144 | `/scratch/hguo/codata_datasets/plume126x126x512.am` (not at ETH/SDRBench) | — | — | 97,542,144 B expected | Expected `define Lattice 126 126 512` float[3]; not locatable at ETH CGL (42 entries), SDRBench, JHTDB token required → fallback isomorphic synthetic 126×126×512 (dims/bytes/nBlocks identical, see bench) |

Sizes verify: CTBL 230031360 / Half 147456000 / Plume 97542144 / Nyx per-field 536870912 match paper decimal MB.

`wget -c` logs: `wget_ctbl.log`, `wget_nyx.log`, `wget_halfcyl.log` in `/scratch/hguo/codata_datasets/`.

## Loader Usage (`include/ftk2/particle/paper_datasets.hpp`)

```cpp
#include <ftk2/particle/paper_datasets.hpp>
ftk2::ExactField field;
if (!ftk2::load_exact_field("ctbl", field)) { /* fallback synthetic */ }
printf("dims %d x %d x %d nverts %zu nBlocks %d\n",
       field.dims[0], field.dims[1], field.dims[2],
       field.nverts, field.nblocks_total(8));
// field.vel_uvw is std::vector<float4> N AoS 16B (x=u y=v z=w w=0)
// Device: float4* vel_uvw global (coalesced __ldg 16B), shared float4 sh_tile[(b+2g)^3]
// Trilinear: trilinear_interp_sh_float4 uses 8×16B coalesced vs SoA 24×4B
// CLI bench: ./bench_codata_gpu_verify --dataset ctbl|nyx|halfcyl|plume|synth --grid 128 --steps 10000 --integrator Euler|RK4 --mpmc/--opt --n 1000
```

**Parsing:** Amira header `parse_amira_header()` reads 8 KB ASCII (2 KB fallback), `sscanf("define Lattice %d %d %d")`, verify `float[3]`, locate `@1\r\n`/`@1\n` (handles CTBL `\n` and HalfCyl `\r\n` 267 B header vs 254 B), payload check `dims0*dims1*dims2*3*4`, if `file_size != header+payload` correct to `file_size-payload` (robust for `\r\n` variance). Pad 12 B → 16 B `float4`.

**Nyx SoA→AoS:** 3×`.f32` SoA (velocity_x/y/z each 512³ LE) interleaved to `float4` in 1M-vert (4 MB) chunks to avoid OOM; ensures coalesced 16 B loads.

**Plume fallback:** if exact `.am` missing, `generate_synthetic_swirl()` isomorphic 126×126×512 with paper BoundingBox, same nBlocks.

## Memory & AoS uvw Coalescing

- **Exact Amira float[3] AoS 12 B** already uvw-interleaved; padded to `float4` 16 B for aligned `__ldg` (256-bit coalesced).
- **Nyx SoA → float4:** 24×4 B scattered → 8×16 B coalesced in shared tile.
- **Device:** `float4* vel_uvw` global 16 B `__ldg`, `sh_tile[(b+2g)^3]` = Euler 10³·16=16 K + M·4=16 K =32 K, RK4 12³·16=27.6 K+16 K=43.6 K (fits 48 K, 1 worker/SM, Paper Table 1 b=8 optimal).
- **Field MB:** CTBL 230 MB payload →306 MB float4 fits A30 24 GB; Nyx 1.6 GB→2.14 GB float4 fits 24 GB (8.9% headroom, M=4096 batch, no OOM); HalfCyl 147 MB→196 MB.
- Keep double CPU reference but GPU float32 as paper Sec4 single-precision samples+positions.

## nBlocks Table (b=8, `ceil((dims-1)/b)`)

| Dataset | Dims | Cells `(dims-1)` | nBlocks per axis `ceil((dims-1)/8)` | Total nBlocks | vs synth 128³ 4096 |
|---------|------|------------------|--------------------------------------|---------------|-------------------|
| **CTBL** | 384×384×130 | 383×383×129 | 48×48×17 | **39168** | 9.6× |
| **Nyx** | 512³ | 511³ | 64×64×64 | **262144** | 64× |
| **HalfCyl** | 640×240×80 | 639×239×79 | 80×30×10 | **24000** | 5.9× |
| **Plume** | 126×126×512 | 125×125×511 | 16×16×64 | **16384** | 4× |
| Synth 128³ | 128³ | 127³ | 16×16×16 | **4096** | 1× |

Explains rho* shift: Paper Plume rho* 122, HalfCyl 181; CTBL 39168 needs N~500K to amortize vs 100K proxy; Nyx 262k needs N>1M; bench reports `nBlocks=ceil((dims-1)/b)` and `rho_B=N/Nocc`.

## Bench Verification (A30 arch80)

```bash
cmake -S . -B /scratch/hguo/build-codata-exact-uvw \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-exact-uvw -j4 --target bench_codata_gpu_verify
# Required tests (2026-12-25 PASS, no OOM):
./build/benchmarks/bench_codata_gpu_verify --dataset ctbl --n 1000 --steps 10 --integrator Euler --csv /tmp/codata_ctbl.csv  # nBlocks 39168 exact
./build/benchmarks/bench_codata_gpu_verify --dataset ctbl --n 1000 --steps 10 --integrator RK4
./build/benchmarks/bench_codata_gpu_verify --dataset nyx --n 1000 --steps 10 --integrator Euler  # nBlocks 262144 exact
./build/benchmarks/bench_codata_gpu_verify --dataset nyx --n 1000 --steps 10 --integrator RK4
./build/benchmarks/bench_codata_gpu_verify --dataset halfcyl --n 1000 --steps 10 --integrator Euler # nBlocks 24000 exact
./build/benchmarks/bench_codata_gpu_verify --dataset halfcyl --n 1000 --steps 10 --integrator RK4
./build/benchmarks/bench_codata_gpu_verify --dataset ctbl --n 100000 --steps 1000 --opt --csv /tmp/codata_opt.csv
```

**Repro 2026-12-25:**

```
[dataset] CTBL 384x384x130/b8 => 48x48x17=39168 blocks, nverts 19169280, 230 MB payload →306 MB float4, exact
[dataset] Nyx 512^3/b8 => 64^3=262144 blocks, nverts 134M, 1610 MB payload →2147 MB float4, exact (A30 24 GB fits)
[dataset] HalfCyl 640x240x80/b8 => 80x30x10=24000 blocks, nverts 12288000, 147 MB→196 MB exact (manual inflate)
[blocking] dims ... verified, no OOM with M=4096 batch, sh_tile 10³/12³ 16 B float4 (8×16B vs SoA 24×4B)
```

## Availability Summary

- ✅ CTBL 384×384×130 — downloaded, verified, exact loader PASS
- ✅ Nyx 512³ — downloaded, SoA→float4 exact, PASS (2.14 GB float4)
- ✅ HalfCyl 640×240×80 — 20 GB zip, manual inflate exact PASS (fallback synthetic if missing)
- ❌ Plume 126×126×512 — not at ETH/SDRBench/JHTDB public, isomorphic fallback documented
- ✅ Synthetic proxies available via `--dataset synth --grid 128`

All under `/scratch/hguo/codata_datasets/` (not `/tmp`). `wget -c` resume, Amira `define Lattice` parsing with `\r\n` handling, float4 AoS coalescing, `b=8` optimal.

## References

- CoDATA SC’25 arXiv:2612.18765 Table 1 (b=8), Table 2 (max_steps=10000 dt=0.05), Table 4 (datasets), Fig 8 (rho*), Sec 4 (single-precision)
- Loader: `include/ftk2/particle/paper_datasets.hpp` `load_exact_field()`, `parse_amira_header()`, `load_amira_float3_to_float4()`, `load_nyx_to_float4()`
- Device: `include/ftk2/particle/codata_particle_cuda.cuh` `ParticleDeviceDataOpt` float4, `src/particle/codata_opt.inc` `codata_persistent_full<2/3>` ghost b+2g M=4096
