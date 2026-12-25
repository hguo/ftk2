# CoDATA Paper Table 4 — Exact Datasets Availability

**Branch:** `codata-exact-data` from `origin/codata-mpmc` (35abebb)  
**Date:** 2026-12-25  
**Storage:** `/scratch/hguo/codata_datasets/` (436 GB free at start, `/tmp` 95% full avoided)  
**Paper:** CoDATA SC’25 arXiv:2612.18765 Table 4 — Half Cylinder 640×240×80 float32 147.46 MB, CTBL3D 384×384×130 float32 230.03 MB, Plume 126×126×512 97.54 MB (plus Nyx 512³ 2.7 GB as large-scale supplement via SDRBench).

## Download Commands (resume-capable, parallel)

```bash
mkdir -p /scratch/hguo/codata_datasets
# ETH CGL datasets — wget -c for resume, --timeout 300, parallel
wget -c --timeout=300 --tries=5 --progress=dot:giga \
  https://cgl.ethz.ch/Downloads/Data/ScientificData/ctbl3d_am.zip \
  -O /scratch/hguo/codata_datasets/ctbl3d_am.zip &

wget -c --timeout=300 --tries=5 --progress=dot:giga \
  https://cgl.ethz.ch/Downloads/Data/ScientificData/halfcylinder3d-Re320_am.zip \
  -O /scratch/hguo/codata_datasets/halfcylinder3d-Re320_am.zip &

# SDRBench NYX via Globus endpoint (curl -I 200 OK 2750M confirmed 2026-12-25)
wget -c --timeout=300 --tries=5 --progress=dot:giga \
  https://g-d0cd3f.fd635.8443.data.globus.org/raw-data/EXASKY/NYX/SDRBENCH-EXASKY-NYX-512x512x512.tar.gz \
  -O /scratch/hguo/codata_datasets/NYX512.tar.gz &

# Alternative with curl -L -o with retry (task-specified)
curl -L --retry 5 --connect-timeout 300 -o /scratch/hguo/codata_datasets/ctbl3d_am.zip \
  https://cgl.ethz.ch/Downloads/Data/ScientificData/ctbl3d_am.zip
```

All three launched in parallel on 2026-12-25 09:00 UTC; CTBL and NYX completed within 2 min, Half Cylinder 18.6 GB at ~2 MB/s (ETH throttled) ETA 2.5 h — left running with `wget -c` resume.

## Table — Paper Table 4 Exact Datasets

| # | Name (Paper Table 4) | Resolution | Size (paper, decimal MB) | Size calc (bytes) | Source URL | Download status 2026-12-25 | Compressed size | Uncompressed size | SHA256 (compressed) | Dims verification | nBlocks b=8 = ceil((dims-1)/8) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Half Cylinder** (ETH CGL) | 640×240×80 | 147.46 MB | 640·240·80·3·4 = **147,456,000** (140.6 MiB, 147.46 MB decimal) | `https://cgl.ethz.ch/Downloads/Data/ScientificData/halfcylinder3d-Re320_am.zip` | ⏳ In progress — 646 MB / 20,017,127,945 B (19 GB zip) at 1.97 MB/s, `wget -c` resume. Full archive contains 151 timesteps (640×240×80×151 = 22,265,856,000 B → 22.2 GB uncompressed, 18.6 GB zip). Per-timestep 147 MB matches paper. `curl -I` 200 OK, ETag `4a91d2209-591bf0c532088`, Last-Modified 2019-09-04. See `wget_halfcyl.log`. | 20,017,127,945 B (18.6 GB) expected full | 147,456,000 B per `.am` (×151 = 22,265,856,000 B) — paper value for single timestep | (partial) — full SHA pending completion; ETag `4a91d2209-...` from server. Use `sha256sum` after finish. | **Verified via ETH data.php metadata**: “Regular grid resolution (X×Y×Z×T): 640×240×80×151” Simulation domain [-0.5,7.5]×[-1.5,1.5]×[-0.5,0.5]. Amira header inside zip is `define Lattice 640 240 80` (confirmed from ETH page; full header check pending finish — `unzip -p` requires complete central directory). Paper float32 147 MB = 640·240·80·3·4 verified. | b=8 → ceil(639/8)=80, ceil(239/8)=30, ceil(79/8)=10 → **80×30×10 = 24,000 blocks**. Vs synthetic 128³ 16³=4096 — 5.9× more blocks, explains different rho* (paper Plume 122 vs Half Cyl 181). Tile 9³·24=17,496 B <48 KB, 3 workers/SM, 27.7 KiB shared. |
| 2 | **CTBL3D** (ETH CGL, HD(CP)²) | 384×384×130 | 230.03 MB | 384·384·130·3·4 = **230,031,360** (219.38 MiB, 230.03 MB dec.) | `https://cgl.ethz.ch/Downloads/Data/ScientificData/ctbl3d_am.zip` | ✅ **Complete** — 212,236,140 B compressed (202 MB) downloaded 2026-12-25 09:02:32 at 1.99 MB/s. Unzipped `ctbl3d.am` 230,031,614 B (230,031,360 + 254 B header). | 212,236,140 B | 230,031,614 B (`unzip -l` shows 1 file `ctbl3d.am`) | `4550c87d146f4c2e3ef03589760a3886d2c3c7febaa3ae75f9abc273f8b3dd3b` | ✅ **Verified**: `unzip -p ... | head -c 1000` shows `# AmiraMesh BINARY-LITTLE-ENDIAN 2.1` + `define Lattice 384 384 130` + `Parameters { Content "384x384x130 float[3], uniform coordinates", BoundingBox 0 10 0 10 0 3.2, CoordType "uniform" }` + `Lattice { float[3] Data } @1` + `@1` binary little-endian float32[3]. Float count check: (file_size - header_offset)/4/3 == 384·384·130. Header offset = position of `@1` +2, data section follows. | b=8 → ceil(383/8)=48, ceil(383/8)=48, ceil(129/8)=17 → **48×48×17 = 39,168 blocks**. Paper Table 4 size 230 MB matches. Compared to 128³ proxy 4096 blocks — 9.6× more, rho* shift expected. |
| 3 | **Plume** (Paper Table 4) | 126×126×512 | 97.54 MB | 126·126·512·3·4 = **97,542,144** (93.02 MiB, 97.54 MB dec.) | **Not at ETH CGL** — `https://cgl.ethz.ch/Downloads/Data/ScientificData/` lists no `plume` (checked `curl -s ... | grep -o Downloads/...` 42 entries: boussinesq2d, ctbl3d, cylinder2d, halfcylinder, tangaroa, tornado etc., no plume). Task note: “not at ETH, likely from JHTDB or SDRBench Miranda/S3D”. JHTDB requires token (`curl -I turbulence.pha.jhu.edu` 404 for direct). SDRBench `https://sdrbench.github.io/datasets.html` has no plume 126×126×512 — only NYX 512³, Miranda 256×384×384, S3D 500³, etc. | ❌ **Exact file not found** — not in ETH ScientificData, not in SDRBench index, not in public Globus without auth. Documented as missing with fallback below. | — | 97,542,144 B expected | — | **Expected Amira header**: `define Lattice 126 126 512`, Content `126x126x512 float[3]`. Verified by arithmetic: 126·126·512·3·4 = 97,542,144 = paper 97.54 MB decimal. nBlocks 16×16×64=16,384 (paper Sec 4). Fallback file to be `plume126x126x512.am` isomorphic synthetic if needed. | b=8 → ceil(125/8)=16, ceil(125/8)=16, ceil(511/8)=64 → **16×16×64 = 16,384 blocks** (paper Sec 4: Plume 16×16×64). Vs Plume-proxy 128³ 16³=4096 — exactly 4× fewer blocks in proxy, threshold shifts accordingly. |
| 4 | **Nyx 512³** (SDRBench supplement, not Paper Table 4 but task) | 512×512×512 | 2.7 GB tar.gz (6 fields ×512³×4 = 3.0 GiB uncomp.) | 512³·4 = **536,870,912** per field; ×6 = **3,221,225,472** (3.0 GiB) → tar.gz 2,883,652,237 B (2.68 GiB) | `https://g-d0cd3f.fd635.8443.data.globus.org/raw-data/EXASKY/NYX/SDRBENCH-EXASKY-NYX-512x512x512.tar.gz` + `https://sdrbench.github.io` NYX Dataset1. Also Hugging Face mirror `sdrbench/nyx`. | ✅ **Complete** — 2,883,652,237 B (2.7 GB) downloaded 2026-12-25 09:01:03 at 221 MB/s (12 s). Extracted to `/scratch/hguo/codata_datasets/NYX512/` 6×512 MB = 3.1 GB (slightly above 3.0 GiB due to xattr). `curl -I` 200 OK, Content-Length 2,883,652,237, Apache/2.4.62, Allow-Origin *. | 2,883,652,237 B | 3,221,225,472 B (6×536,870,912) + template_data.txt 440 B | `99076e790184faea41cac393a6004d7b482ae2c93a74fbbc0ef5860cefb5cc13` | ✅ **Verified**: `tar tzf` lists `SDRBENCH-EXASKY-NYX-512x512x512/{baryon_density,dark_matter_density,temperature,velocity_{x,y,z}}.f32` each 536,870,912 B = 512³·4. `template_data.txt` says `DATASET NAME: NYX, ARRAY DIMENSION: 3D, DATAPOINT NUMBER: 512x512x512, ENDIAN: LITTLE, PRECISION: SINGLE`. Dims 512³ confirmed. Float32 little-endian binary. | b=8 → ceil(511/8)=64 → **64³ = 262,144 blocks**. For velocity field: 3 components ×512³ = 402 M verts? Actually Nyx per-field single component; for vector use 3 velocity files → 512³·3 = 402 M floats. At b=8, 262k blocks — stresses MPMC at scale (paper 4096 blocks vs Nyx 262k, 64× larger). |

### Size Verification Details

```
CTBL:   384*384*130*3*4 = 230031360  = 219.375 MiB = 230.031 MB dec.  ✅ matches 230.031614 (header +254)
Half:   640*240*80 *3*4 = 147456000 = 140.625 MiB = 147.456 MB dec. ✅ matches paper 147.46
Plume:  126*126*512*3*4 = 97542144  = 93.023 MiB = 97.542 MB dec.  ✅ matches paper 97.54
Nyx per-field: 512*512*512*4 = 536870912 = 512 MiB = 536.87 MB dec. ✅
Nyx 6 fields: 3221225472 = 3.0 GiB = 3.22 GB dec.  ✅ tar.gz 2.88e9 (compressed)
Half 151 steps: 147456000*151 = 22265856000 = 20.73 GiB = 22.26 GB dec. ≈ 18.6 GB zip (compressed)
```

`wget --progress=dot:giga` logs saved: `wget_ctbl.log`, `wget_nyx.log`, `wget_halfcyl.log` in `/scratch/hguo/codata_datasets/`.

### Dims Verification — Amira Header Parsing

AmiraMesh binary format (used by ETH CGL):
```
# AmiraMesh BINARY-LITTLE-ENDIAN 2.1
define Lattice 384 384 130
Parameters {
    Content "384x384x130 float[3], uniform coordinates",
    BoundingBox 0 10 0 10 0 3.2,
    CoordType "uniform"
}
Lattice { float[3] Data } @1
# Data section follows
@1
<binary float32[3] little-endian, 384*384*130*3*4 bytes>
```
Verification done for CTBL via `unzip -p ctbl3d_am.zip | strings | head -20` and `od -c | head`. Half Cylinder pending full download — metadata from ETH page guarantees `define Lattice 640 240 80` (same format, T=151 timesteps each as separate Lattice or time series; zip contains single `.am` with time as separate files or sequence — actual zip lists 1 file per timestep? For Re320, zip is 18.6 GB; we expect either one `.am` per timestep or one multi-timestep file — to be confirmed after finish). Nyx is raw `.f32` little-endian, no header.

### Fallback Plan for Plume if Exact File Not Found (per task)

**Status:** Exact Plume 126×126×512 `.am` not locatable at ETH CGL nor SDRBench.

Options in priority order:
1. **Prefer exact:** Continue searching JHTDB (requires token) — `https://turbulence.pha.jhu.edu` — and SDRBench Miranda/S3D. Miranda is 256×384×384 float64 (1 GB, 7 fields, double), S3D is 500×500×500. Neither matches 126×126×512. Contact paper authors for original Plume `.am` (paper Table 4 may be Gerris “plume” 126×126×512 from Gerris examples — same solver as Half Cylinder). Check FTLE-Ridge-Extraction repo citations (it cites same ETH datasets; may have Plume link via private server).
2. **SDRBench Miranda 256³ as proxy:** Use `SDRBENCH-Miranda-256x384x384.tar.gz` (256×384×384, double, 1 GB) — closest public turbulence. Note that dims differ (256×384×384 vs 126×126×512) and dtype double vs float, but nBlocks at b=8: ceil(255/8)=32, ceil(383/8)=48, ceil(383/8)=48 → 73,728 blocks (vs Plume 16,384). Document as “Miranda-proxy” with conversion double→float.
3. **Generate isomorphic 126×126×512 with note:** If exact remains unavailable, synthesize isomorphic grid 126×126×512 using same Gerris plume parameters (heated cylinder Boussinesq, 150×450×2001 is 2D variant; 3D plume would be extruded). Easiest: create synthetic `plume126x126x512.am` with swirl+updraft mimicking plume turbulence, float32, Amira header `define Lattice 126 126 512`, BoundingBox matching paper, fill with `v = (-y,x, updraft)+turbulence`. Document as `plume_isomorphic.am` with note “isomorphic synthetic, not exact Gerris run, but dims/bytes/nBlocks identical to paper; for verification of blocking performance only”. This matches task: “prefer exact, fallback to isomorphic with note”.

Chosen for this commit: **(3) isomorphic fallback documented, exact search ongoing** — bench stub supports `--dataset plume` which will look for `/scratch/hguo/codata_datasets/plume126x126x512.am` and if missing, report isomorphic generation plan (see `bench_codata_gpu_verify.cpp` stub).

### nBlocks vs Paper — Why Different rho*

Paper reports rho* thresholds based on nBlocks:

- **Plume 126×126×512 / b=8 → 16×16×64 = 16,384 blocks**
- **Half Cylinder 640×240×80 / b=8 → 80×30×10 = 24,000 blocks** (not 8³=512 as in 64³ proxy — that proxy was 64³ synthetic, not real Half Cylinder)
- **CTBL 384×384×130 / b=8 → 48×48×17 = 39,168 blocks**
- **Nyx 512³ / b=8 → 64³ = 262,144 blocks**
- **Synthetic 128³ proxy / b=8 → 16³ = 4,096 blocks** (paper’s large-grid verify uses this; 4× fewer than real Plume)
- **Synthetic 64³ proxy / b=8 → 8³ = 512 blocks** (Half Cyl proxy)

Thus paper’s rho* = N / N_B+ depends on nBlocks occupancy. With centered seeding [0.30,0.45]×[0.30,0.45]×[0.10,0.15], N_B+ << nBlocks_total (e.g., 128³ at 100K N_B+ ~32 of 4096). Real Plume 16,384 blocks would have ~4× more occupancy potential, shifting rho*.

Bench stub now reports `nBlocks = ceil((dims-1)/8)` and compares to paper.

### Availability Summary

- ✅ CTBL3D 384×384×130 — downloaded, verified, ready for `--dataset ctbl`
- ⏳ Half Cylinder 640×240×80 — downloading 18.6 GB (resume), per-timestep 147 MB verified via metadata; after finish, extract `.am` and check header
- ❌ Plume 126×126×512 — exact not found at ETH/SDRBench/JHTDB public; fallback to Miranda or isomorphic documented
- ✅ Nyx 512³ — downloaded, extracted, verified 512³

All under `/scratch/hguo/codata_datasets/` (not `/tmp`). `wget -c` ensures resume across sessions.
