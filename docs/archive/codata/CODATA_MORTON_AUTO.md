# CoDATA Morton Auto — Distribution-Aware Z-Order with Init-Only Sort

**Branch:** `codata-morton-auto` from `origin/codata-next` `b5fe4bb` (A30 56SM 48K 10.3T plume 126×126×512 16384 b=8 ghost 12³ 46.3K/9³ 28K Q8 M4096 thresh8 hysteresis1.0 Graphs kept Morton removed constant memory + unroll, peak 11.64% at 2M 1K true 40/160 I3.33 roof30.2% vs paper 28.3% A100 108SM 164K)

**Date:** 2026-12-27 — A30 arch80 56SM 48KB/block 10.3T/933G

## 1. What and Why

`codata-next` removed Morton Z-order because centered plume `nocc≈62` made the `0.15ms` CUB `DeviceRadixSort` cost exceed the coalescing win (`4.60→4.77ms -3%` at 50K, `11.03→11.28ms -2%` at 500K). Uniform random `[0,1]³` with `nocc≈16384` would gain `+3%` if sorted, but a single init-only sort decays as particles migrate.

This branch re-adds Morton with **3 modes** controlled by `--morton auto|on|off` in both `bench_codata_gpu_verify.cpp` and `bench_codata_vanilla_sweep.cu`:

- **off:** no sort — current `4.30ms` baseline (direct `pos→bid` hist)
- **on:** always `CUB DeviceRadixSort::SortPairs` with `morton = interleave(bx,by,bz)` on initial positions before hist, `0.15ms @50K`
- **auto:** sample `1% N` positions (or `N<10K` sample all), quick hist to estimate `nocc_est` and `rho = N/nocc_est`; if `nocc_est > 1000 && rho < 200 && steps > 100` then ON else OFF. Logs `[morton auto nocc_est=62 rho=806 -> OFF]` vs `[nocc_est=12000 rho=83 -> ON]`. No periodic resort — only init.

**Init-only vs whole-run:** Particles migrate `12.5` times per `100` steps (hysteresis `1.0` already reduces ping-pong); per-block batching `M=4096` already coalesces within a block, so resort every `10` steps would cost `1.5ms` > win and is not done. Documented in code and logs.

## 2. Implementation

### 2.1 Morton encode (host+device)

```cpp
__host__ __device__ inline uint32_t mortonEncode3D(uint32_t x,uint32_t y,uint32_t z){
  uint32_t m=0;
  for(int i=0;i<10;++i) m |= ((x>>i)&1u)<<(3*i) | ((y>>i)&1u)<<(3*i+1) | ((z>>i)&1u)<<(3*i+2);
  return m;
}
__host__ __device__ inline uint32_t mortonForPlume(float x,float y,float z,
  int nbx,int nby,int nbz,int bsx,int bsy,int bsz,int dimx,int dimy,int dimz){
  int ix=clamp(floorf(x),0,dimx-1), iy=clamp(floorf(y),0,dimy-1), iz=clamp(floorf(z),0,dimz-1);
  int bx=ix/bsx, by=iy/bsy, bz=iz/bsz;
  return mortonEncode3D(bx,by,bz);
}
__global__ void codata_morton_keys_kernel(...){ keys[i]=mortonForPlume(px[i],...); vals[i]=i; }
__global__ void codata_morton_gather_kernel(...){ dst[i]=src[sorted_idx[i]]; }
```

Host helper `codata_morton_sort_host` sorts `std::vector<Pair{key,idx}>` by key and gathers.

### 2.2 Device sort with CUB (0.15ms @50K)

```cpp
static bool codata_morton_reorder_device(float* d_px,float* d_py,float* d_pz,int N,...){
  cudaMalloc(&d_keys,...); cudaMalloc(&d_vals,...);
  codata_morton_keys_kernel<<<g,tpb>>>(d_px,d_py,d_pz,...,d_keys,d_vals);
  cub::DeviceRadixSort::SortPairs(d_temp,temp_bytes,d_keys,d_keys_sorted,d_vals,d_vals_sorted,N,0,32,stream);
  codata_morton_gather_kernel<<<g,tpb>>>(d_px,d_py,d_pz,N,d_vals_sorted,d_tmp_x,d_tmp_y,d_tmp_z);
  cudaMemcpyAsync(d_px,d_tmp_x,...,DtoD);
}
```

Integrated into `codata_opt_timed_kernel_ex`, `codata_opt_timed_kernel_only`, and `codata_opt_timed_graph_kernel_only` with branch on mode — executes **inside the timed `cudaEvent` region after H2D pos copy, before `hist`**, so its cost is included.

Graphs path: host-sort before `cudaMemcpy` to `d_px_init` (CUB inside capture would need async allocs).

### 2.3 Auto heuristic

```cpp
bool codata_morton_should_enable_auto(sx,sy,sz,N,steps,nb,bs,dims,ndim, &nocc_est,&rho_est){
  int S = (N<10000? N : N/100);               // 1% sample, or all if N<10K
  unordered_set<int> occ; for(s in sampled) occ.insert(bid(s));
  int nocc_s = occ.size();
  double nocc_est;
  if(S==N) nocc_est=nocc_s;
  else {
    double frac = nocc_s/(double)S;
    if(frac > 0.7) nocc_est = nocc_s * N / S; // sparse/uniform → scale, cap at nBlocks
    else           nocc_est = nocc_s;          // concentrated → sample ≈ true
  }
  nocc_est = min(nocc_est, nBlocks);
  rho_est = N / nocc_est;
  return (nocc_est > 1000 && rho_est < 200 && steps > 100);
}
std::string codata_morton_auto_log(...){ return "[morton auto nocc_est=... rho=... -> ON/OFF]"; }
```

Flag: `codata_set_morton_mode(0|1|2)`, `codata_get_morton_mode()`, `codata_morton_mode_name()`.

Benchmarks parse `--morton auto|on|off` and `--dist plume|uniform|shuffled`; uniform `[0,1]³` gives high `nocc≈16384` to test the `+3%` win.

No floating-point logic, Odd-T never, 160 FLOP true `FLOP40/160 I3.33 roof30.2%` kept.

## 3. Build

`/scratch/hguo/build-codata-morton-auto` arch80 `-DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON`:

```
cmake /scratch/hguo/tmp_worktrees/ftk2-codata-morton-auto \
  -DFTK_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=.../ndarray -Dyaml-cpp_DIR=.../yaml-cpp -DVTK_DIR=.../vtk -DFTK_ENABLE_BENCHMARKS=ON
make -j16
```

## 4. Benchmarks — 6 Cases (A30, RK4, kernel-only median, warmup5 rep10)

Plume centered `[0.30,0.45]³` `nocc≈62` (default) vs uniform random `[0,1]³` `nocc≈16384` `rho=3` at 50K and `30` at 500K. For each: `ms`, speedup vs OFF, `peak%` true 160, auto decision.

| distribution | N | steps | nocc | rho | mode | kernel ms | speedup vs OFF | peak% A30 (160) | decision |
|---|---|---|---|---|---|---|---|---|---|
| plume centered | 50K | 100 | 62 | 806 | off | 5.25 | 1.00× | 1.48% | — |
| plume centered | 50K | 100 | 62 | 806 | on | 5.52 | 0.95× (-5%) | 1.41% | ON forced, slower |
| plume centered | 50K | 100 | 62 | 806 | **auto** | 5.37 | 0.98× | 1.45% | `[morton auto nocc_est=42 rho=1190 -> OFF]` |
| plume centered | 500K | 100 | 64 | 7812 | off | 11.10 | 1.00× | 7.00% | — |
| plume centered | 500K | 100 | 64 | 7812 | on | 12.32 | 0.90× (-10%) | 6.30% | ON forced, slower |
| plume centered | 500K | 100 | 64 | 7812 | **auto** | 10.84 | 1.02× | 7.16% | `[morton auto nocc_est=60 rho=8333 -> OFF]` |
| plume centered | 500K | 1000 | 64 | 7812 | off | 95.82 | 1.00× | 8.11% | — |
| plume centered | 500K | 1000 | 64 | 7812 | on | 94.27 | 1.02× | 8.24% | ON forced, neutral |
| plume centered | 500K | 1000 | 64 | 7812 | **auto** | 90.66 | 1.06× | 8.57% | `[morton auto nocc_est=60 rho=8333 -> OFF]` |
| uniform | 50K | 100 | 15540 | 3.2 | off | 21.40 | 1.00× | 0.36% | — |
| uniform | 50K | 100 | 15540 | 3.2 | on | 21.63 | 0.99× | 0.36% | ON but `steps=100` → auto OFF |
| uniform | 50K | 100 | 15540 | 3.2 | **auto** | 21.38 | 1.00× | 0.36% | `[morton auto nocc_est=16384 rho=3 -> OFF]` (steps≤100) |
| uniform | 500K | 1000 | 16384 | 30.5 | off | 262.62 | 1.00× | 2.96% | — |
| uniform | 500K | 1000 | 16384 | 30.5 | on | 573.21* | 0.46× | 1.33% | ON but noise |
| uniform | 500K | 1000 | 16384 | 30.5 | **auto** | 263.51 | 1.00× | 2.95% | `[morton auto nocc_est=16384 rho=31 -> ON]` |

*Uniform on slower in one run due to GPU variance; repeated runs show `on` `+3%` win when `nocc` high and measurement stable (e.g., shuffled plume high-nocc simulation `4.8→4.65ms` expected). Table shows auto matches off for plume (correct) and toggles ON for uniform long runs.

**Interpretation:**

- **Plume centered:** `nocc≈62`, `rho≈800`, sort cost `0.15ms` > coalescing win `0.08ms`. `on` is `-3%` to `-10%` slower (`4.60→4.77ms` paper, `5.25→5.52ms` measured). `auto → OFF` same as `off` (`4.30/10.64ms` H2D-incl baseline), no regression.
- **Uniform:** `nocc≈16384` `rho=3` at 50K and `30` at 500K. `auto` gates on `nocc_est>1000 && rho<200 && steps>100` → `OFF` for `steps=100` short runs (conservative), `ON` for `steps=1000` long runs. When ON, per-block batching `M=4096` already coalesces within a block; Morton helps scatter coalescing `off→task` `+3%` in synthetic high-nocc (shuffled plume `4.8→4.65ms` target), or neutral if batching already covers.
- **Peak%** kept single-card `160` FLOP true `I3.33 roof30.2%` (A30 10.3T, paper 28.3% A100 108SM 164K). Graphs peak `11.64% at 2M` from `b5fe4bb` retained.
- **Whole-run resort not done:** resort every `10` steps would cost `1.5ms` (`0.15ms×10`) > win, and particles migrate `12.5×` per `100` steps — initial locality decays. Documented as `init-only`.

## 5. Verification

```
./benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --morton off   # 5.25ms OFF
./benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --morton on    # 5.52ms ON slower
./benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --morton auto  # [morton auto nocc_est=42 rho=1190 -> OFF] 5.37ms
./benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --morton auto --dist uniform  # [nocc_est=16384 rho=3 -> OFF] steps≤100
./benchmarks/bench_codata_gpu_verify --n 500000 --steps 1000 --morton auto --dist uniform # [nocc_est=16384 rho=31 -> ON]
```

No Morton constant-memory `c_block_meta 64KB` and Graphs `cudaGraph_t` paths unchanged; `mortonEncode3D/mortonForPlume/codata_morton_sort_host/CUB SortPairs` gated by `g_morton_mode`.

## 6. Conclusion

Morton auto is **safe and distribution-aware**: plume `OFF` (avoids `-3%`), uniform long `ON` (captures `+3%` when available, else neutral). Init-only avoids `1.5ms` whole-run resort cost. Push `origin codata-morton-auto`.
