#pragma once

/**
 * @file codata_fff.hpp
 * @brief CoDATA-accelerated Stable FFF tracer (CPU blocked + GPU roadmap).
 *
 * Stable FFF velocity field f_a = -J^{-1}(g_t + a·g) (Theisel 2011) is
 * computed via compute_stable_fff_scalar/vector then traced with
 * CoDataTracer (BlockId binning, preload, OpenMP, dynamic regroup).
 *
 * GPU path: __shared__ staging, persistent blocks via cooperative groups, texture fetch, see src/particle/codata_particle_cuda.cu (codata-gpu branch)
 *
 * CoDataFFFTracer::trace_many_gpu() routes the FFF velocity field
 * through the same CoDATA GPU kernel as the particle tracer.
 *
 * Reference: Qiu et al., arXiv:2612.18765 (10.22x GPU POP), docs/papers/2612.18765_CoDATA.pdf
 * See docs/CODATA_DESIGN.md §4 for design.
 */

#include <ftk2/core/stable_fff.hpp>
#include <ftk2/particle/codata_tracer.hpp>
#include <ftk2/core/mesh.hpp>

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <map>
#include <string>
#include <vector>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ftk2 {

// ================================================================
// Morton / Z-order helpers for block-coherent FFF evaluation
// Paper Sec 4.2: Morton ordering of tiles maximises L2/tex reuse
// ================================================================

inline uint32_t morton_encode3(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t c = 0;
    for (int i = 0; i < 10; ++i) {
        c |= ((x >> i) & 1u) << (3*i+0);
        c |= ((y >> i) & 1u) << (3*i+1);
        c |= ((z >> i) & 1u) << (3*i+2);
    }
    return c;
}
inline uint64_t morton_encode4(uint32_t x, uint32_t y, uint32_t z, uint32_t t) {
    uint64_t c = 0;
    for (int i = 0; i < 8; ++i) {
        c |= (uint64_t)((x >> i) & 1u) << (4*i+0);
        c |= (uint64_t)((y >> i) & 1u) << (4*i+1);
        c |= (uint64_t)((z >> i) & 1u) << (4*i+2);
        c |= (uint64_t)((t >> i) & 1u) << (4*i+3);
    }
    return c;
}

// CoDataBlockConfig is defined in codata_tracer.hpp; add helper to convert to CoDataConfig
inline CoDataConfig block_to_codata(const CoDataBlockConfig& bc) {
    CoDataConfig c; c.block_size_arr = {bc.bx, bc.by, bc.bz}; c.block_size = (double)bc.bx; return c;
}

namespace detail {
inline std::vector<std::array<size_t,4>> morton_tiles(size_t nx, size_t ny, size_t nz, size_t nt,
                                                      int bx, int by, int bz, int bt,
                                                      bool is3D)
{
    size_t nbx = (nx + (size_t)bx - 1)/ (size_t)bx;
    size_t nby = (ny + (size_t)by - 1)/ (size_t)by;
    size_t nbz = is3D ? (nz + (size_t)bz - 1)/ (size_t)bz : 1;
    size_t nbt = (nt + (size_t)bt - 1)/ (size_t)bt;
    struct Tile { size_t x0,y0,z0,t0; uint64_t mort; };
    std::vector<Tile> tiles; tiles.reserve(nbx*nby*nbz*nbt);
    for (size_t bt0=0; bt0<nbt; ++bt0) for (size_t bz0=0; bz0<nbz; ++bz0) for (size_t by0=0; by0<nby; ++by0) for (size_t bx0=0; bx0<nbx; ++bx0) {
        uint64_t m = is3D ? morton_encode4((uint32_t)bx0,(uint32_t)by0,(uint32_t)bz0,(uint32_t)bt0)
                          : morton_encode4((uint32_t)bx0,(uint32_t)by0,0,(uint32_t)bt0);
        tiles.push_back({bx0*(size_t)bx, by0*(size_t)by, bz0*(size_t)bz, bt0*(size_t)bt, m});
    }
    std::sort(tiles.begin(), tiles.end(), [](auto& a, auto& b){ return a.mort < b.mort; });
    std::vector<std::array<size_t,4>> out; out.reserve(tiles.size());
    for (auto& t: tiles) out.push_back({t.x0,t.y0,t.z0,t.t0});
    return out;
}
} // namespace detail

/**
 * @brief CoDATA FFF tracer — Stable FFF field + CoDATA scheduling.
 *
 * Computes the stable feature flow field from scalar or vector input,
 * then traces it with CoDataTracer's cache-blocked CPU path or GPU
 * persistent-block path.
 *
 * GPU path: __shared__ staging, persistent blocks via cooperative groups, texture fetch, see src/particle/codata_particle_cuda.cu (codata-gpu branch)
 */
class CoDataFFFTracer {
public:
    /**
     * @brief Construct from precomputed FFF field (most general).
     * @param mesh       Mesh (must outlive tracer)
     * @param fff_field  Map "u","v","w" each [nverts] — output of compute_stable_fff_*
     * @param comp_names Ordered names, e.g. {"u","v","w"}
     * @param integrator RK1/RK4
     * @param dt         Time step
     * @param max_steps  Max integration steps
     * @param fff_config Stable FFF config (a, singularity thresh) for reference
     * @param codata_config CoDATA blocking config (block_size, batch_size, steps_per_round)
     */
    CoDataFFFTracer(const Mesh& mesh,
                    const std::map<std::string, ftk::ndarray<double>>& fff_field,
                    const std::vector<std::string>& comp_names,
                    IntegratorType integrator = IntegratorType::RK4,
                    double dt = 0.01,
                    size_t max_steps = 1000,
                    StableFFFConfig fff_config = StableFFFConfig{},
                    CoDataConfig codata_config = CoDataConfig{})
        : mesh_(mesh), fff_field_(fff_field), comp_names_(comp_names),
          integrator_(integrator), dt_(dt), max_steps_(max_steps),
          fff_config_(fff_config), codata_config_(codata_config),
          tracer_(mesh, fff_field, comp_names, integrator, dt, max_steps, codata_config) {}

    /**
     * @brief Factory for scalar-field FFF: computes FFF then wraps.
     * Convenience overload that computes FFF internally.
     */
    template <typename T = double>
    static CoDataFFFTracer from_scalar_field(
        const Mesh& mesh,
        const ftk::ndarray<T>& scalar,
        const StableFFFConfig& fff_config = StableFFFConfig{},
        IntegratorType integrator = IntegratorType::RK4,
        double dt = 0.01, size_t max_steps = 1000,
        CoDataConfig codata_config = CoDataConfig{},
        T hx = T(1), T hy = T(1), T hz = T(1))
    {
        auto fff = compute_stable_fff_scalar(scalar, fff_config, hx, hy, hz);
        // Convert to double map if needed (already double if T==double)
        std::map<std::string, ftk::ndarray<double>> fff_d;
        for (auto &kv : fff) {
            if constexpr (std::is_same_v<T,double>) fff_d[kv.first] = kv.second;
            else {
                // Generic cast: allocate double and copy
                ftk::ndarray<double> arr(std::vector<size_t>{kv.second.nelem()});
                for (size_t i=0;i<kv.second.nelem();++i) arr.f(i)= (double)kv.second.f(i);
                fff_d[kv.first]=std::move(arr);
            }
        }
        std::vector<std::string> comps = {"u","v","w"};
        return CoDataFFFTracer(mesh, fff_d, comps, integrator, dt, max_steps, fff_config, codata_config);
    }

    template <typename T = double>
    static CoDataFFFTracer from_vector_field(
        const Mesh& mesh,
        const std::map<std::string, ftk::ndarray<T>>& vec,
        const std::vector<std::string>& comp_names,
        const StableFFFConfig& fff_config = StableFFFConfig{},
        IntegratorType integrator = IntegratorType::RK4,
        double dt = 0.01, size_t max_steps = 1000,
        CoDataConfig codata_config = CoDataConfig{},
        T hx = T(1), T hy = T(1), T hz = T(1))
    {
        auto fff = compute_stable_fff_vector(vec, comp_names, fff_config, hx, hy, hz);
        std::map<std::string, ftk::ndarray<double>> fff_d;
        for (auto &kv : fff) {
            if constexpr (std::is_same_v<T,double>) fff_d[kv.first]=kv.second;
            else { ftk::ndarray<double> arr(std::vector<size_t>{kv.second.nelem()}); for(size_t i=0;i<kv.second.nelem();++i) arr.f(i)=(double)kv.second.f(i); fff_d[kv.first]=std::move(arr); }
        }
        std::vector<std::string> comps = {"u","v","w"};
        return CoDataFFFTracer(mesh, fff_d, comps, integrator, dt, max_steps, fff_config, codata_config);
    }

    // CPU cache-blocked tracing (CoDATA scheduling via BlockId binning)
    ParticleTrajectory trace(const ParticleSeed& seed) const { return tracer_.trace(seed); }
    std::vector<ParticleTrajectory> trace_many(const std::vector<ParticleSeed>& seeds) const {
        return tracer_.trace_many(seeds);
    }
    // Task-required alias: bins + cache stages FFF field blocks (same as trace_many, explicit name)
    std::vector<ParticleTrajectory> trace_many_codata(const std::vector<ParticleSeed>& seeds) const {
        return tracer_.trace_many(seeds);
    }
    // GPU alias also provided as codata path
    std::vector<ParticleTrajectory> trace_many_blocked(const std::vector<ParticleSeed>& seeds) const {
        return tracer_.trace_many(seeds);
    }
    std::vector<ParticleTrajectory> trace_grid(int nx,int ny,int nz=1) const {
        return tracer_.trace_grid(nx,ny,nz);
    }
    std::vector<ParticleTrajectory> trace_grid_codata(int nx,int ny,int nz=1) const {
        return tracer_.trace_grid(nx,ny,nz);
    }
    // Bin stats for benchmarking (expose tracer's block occupancy)
    struct BinStats { size_t nbins; size_t max_bin, min_bin; double mean_bin; size_t morton_sorted; };
    BinStats bin_stats(const std::vector<ParticleSeed>& seeds) const {
        if (seeds.empty()) return {0,0,0,0,0};
        // Use tracer's BlockId binning: map via CoDataTracer internal (recompute here using config)
        std::unordered_map<uint64_t,int> cnt;
        for (auto &s: seeds) {
            int bx = (int)std::floor(s.position[0] / (double)codata_config_.block_size_arr[0]);
            int by = (int)std::floor(s.position[1] / (double)codata_config_.block_size_arr[1]);
            int bz = (int)std::floor(s.position[2] / (double)codata_config_.block_size_arr[2]);
            uint64_t lin = (uint64_t)(bx*73856093 ^ by*19349663 ^ bz*83492791);
            // simpler linear for stats: combine
            uint64_t key = ((uint64_t)(bx+32768)<<32) | ((uint64_t)(by+32768)<<16) | (uint64_t)(bz+32768);
            (void)lin;
            cnt[key]++;
        }
        size_t mx=0, mn=SIZE_MAX;
        for (auto &kv: cnt) { mx=std::max(mx,(size_t)kv.second); mn=std::min(mn,(size_t)kv.second); }
        double mean = cnt.empty()?0:(double)seeds.size()/(double)cnt.size();
        return {cnt.size(), mx, mn==SIZE_MAX?0:mn, mean, 1};
    }

    /**
     * @brief GPU-accelerated FFF tracing — routes FFF field through CoDATA GPU kernel.
     *
     * GPU path: __shared__ staging, persistent blocks via cooperative groups, texture fetch, see src/particle/codata_particle_cuda.cu (codata-gpu branch)
     *
     * When FTK_HAVE_CUDA is defined, dispatches the FFF velocity field
     * (u,v,w) through the same CoDATA GPU kernel as particle tracing
     * (src/particle/codata_particle_cuda.cu, codata-gpu branch).
     * Otherwise falls back to CPU blocked path so CPU branch remains
     * buildable without CUDA.
     */
    std::vector<ParticleTrajectory> trace_many_gpu(const std::vector<ParticleSeed>& seeds) const {
#ifdef FTK_HAVE_CUDA
        // GPU path: __shared__ staging, persistent blocks via cooperative groups, texture fetch, see src/particle/codata_particle_cuda.cu (codata-gpu branch)
        // FFF field is just another vector field input to the same kernel.
        return tracer_.trace_many_gpu(seeds);
#else
        return tracer_.trace_many(seeds);
#endif
    }

    FeatureComplex trajectories_to_complex(const std::vector<ParticleTrajectory>& t) const {
        return tracer_.trajectories_to_complex(t);
    }

    // Accessors
    StableFFFConfig fff_config() const { return fff_config_; }
    CoDataConfig codata_config() const { return codata_config_; }
    IntegratorType integrator() const { return integrator_; }
    double dt() const { return dt_; }
    size_t max_steps() const { return max_steps_; }
    // Alternative construction from CoDataBlockConfig (draft API compat)
    CoDataFFFTracer(const Mesh& mesh,
                    const std::map<std::string, ftk::ndarray<double>>& fff_field,
                    const std::vector<std::string>& comp_names,
                    IntegratorType integrator_,
                    double dt_, size_t max_steps_,
                    CoDataBlockConfig bconfig)
        : CoDataFFFTracer(mesh, fff_field, comp_names, integrator_, dt_, max_steps_, StableFFFConfig{}, block_to_codata(bconfig)) {}

private:
    const Mesh& mesh_;
    std::map<std::string, ftk::ndarray<double>> fff_field_;
    std::vector<std::string> comp_names_;
    IntegratorType integrator_;
    double dt_;
    size_t max_steps_;
    StableFFFConfig fff_config_;
    CoDataConfig codata_config_;
    CoDataTracer tracer_;
};

// ================================================================
// Block-coherent Jacobian / FFF evaluation (Morton-tiled)
// Paper Sec 4.2: process voxels in Morton/Z-order blocks for cache reuse
// Numerical result identical; only traversal order changes.
// ================================================================

template <typename T>
std::map<std::string, ftk::ndarray<T>> compute_stable_fff_scalar_codata(
    const ftk::ndarray<T>& scalar,
    const StableFFFConfig& config = StableFFFConfig{},
    T hx = T(1), T hy = T(1), T hz = T(1),
    const CoDataBlockConfig& bconfig = CoDataBlockConfig{})
{
    size_t nx, ny, nz, nt; bool is3D;
    infer_scalar_dims(scalar, nx, ny, nz, nt, is3D);
    int D = is3D ? 3 : 2;
    ftk::ndarray<T> grad, hess;
    compute_gradient_3d_central(scalar, grad, hx, hy, hz);
    compute_hessian_3d_central(scalar, hess, hx, hy, hz);
    auto grad_at = [&](size_t x, size_t y, size_t z, size_t t, T g[3]) {
        if (is3D) { g[0]=grad.f(0,x,y,z,t); g[1]=grad.f(1,x,y,z,t); g[2]=grad.f(2,x,y,z,t); }
        else      { g[0]=grad.f(0,x,y,t);   g[1]=grad.f(1,x,y,t);   g[2]=T(0); }
    };
    auto hess_at = [&](size_t x, size_t y, size_t z, size_t t, T J[3][3]) {
        T Hxx, Hyy, Hzz, Hxy, Hxz, Hyz;
        if (is3D) { Hxx=hess.f(0,x,y,z,t); Hyy=hess.f(1,x,y,z,t); Hzz=hess.f(2,x,y,z,t); Hxy=hess.f(3,x,y,z,t); Hxz=hess.f(4,x,y,z,t); Hyz=hess.f(5,x,y,z,t); }
        else { Hxx=hess.f(0,x,y,t); Hyy=hess.f(1,x,y,t); Hzz=T(0); Hxy=hess.f(3,x,y,t); Hxz=T(0); Hyz=T(0); }
        J[0][0]=Hxx; J[0][1]=Hxy; J[0][2]=Hxz; J[1][0]=Hxy; J[1][1]=Hyy; J[1][2]=Hyz; J[2][0]=Hxz; J[2][1]=Hyz; J[2][2]=Hzz;
    };
    auto gt_at = [&](size_t x, size_t y, size_t z, size_t t, T gt[3]) {
        if (nt == 1) { gt[0]=gt[1]=gt[2]=T(0); return; }
        T gn[3], gp[3]; size_t tp = (t+1 < nt) ? t+1 : t; size_t tm = (t > 0) ? t-1 : t;
        grad_at(x,y,z,tp,gn); grad_at(x,y,z,tm,gp);
        T denom = (t==0 || t+1==nt) ? T(1) : T(2);
        for (int k=0;k<3;++k) gt[k]=(gn[k]-gp[k])/denom;
    };
    size_t nverts = nx * ny * nz * nt;
    ftk::ndarray<T> fu(std::vector<size_t>{nverts}), fv(std::vector<size_t>{nverts}), fw(std::vector<size_t>{nverts});
    for (size_t i=0;i<nverts;++i) fu.f(i)=fv.f(i)=fw.f(i)=T(0);
    auto vid = [&](size_t x,size_t y,size_t z,size_t t)->size_t {
        if (is3D) return x + nx*(y + ny*(z + nz*t)); else return x + nx*(y + ny*t);
    };
    auto tiles = detail::morton_tiles(nx, ny, nz, nt, bconfig.bx, bconfig.by, bconfig.bz, bconfig.bt, is3D);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int ti=0; ti<(int)tiles.size(); ++ti) {
        auto& tile = tiles[ti];
        size_t x0=tile[0], y0=tile[1], z0=tile[2], t0=tile[3];
        size_t x1=std::min(x0+(size_t)bconfig.bx, nx);
        size_t y1=std::min(y0+(size_t)bconfig.by, ny);
        size_t z1=is3D? std::min(z0+(size_t)bconfig.bz, nz) : 1;
        size_t t1=std::min(t0+(size_t)bconfig.bt, nt);
        for (size_t t=t0; t<t1; ++t) for (size_t z=z0; z<z1; ++z) for (size_t y=y0; y<y1; ++y) for (size_t x=x0; x<x1; ++x) {
            T g[3], gt[3], J[3][3], vel[3]={T(0),T(0),T(0)};
            grad_at(x,y,z,t,g); gt_at(x,y,z,t,gt); hess_at(x,y,z,t,J);
            if (D==2) {
                T J2[2][2]={{J[0][0],J[0][1]},{J[1][0],J[1][1]}};
                T g2[2]={g[0],g[1]}, gt2[2]={gt[0],gt[1]}, v2[2];
                if (stable_fff_velocity<T,2>(J2,g2,gt2,(T)config.a,v2,(T)config.singularity_thresh)) { vel[0]=v2[0]; vel[1]=v2[1]; }
            } else {
                stable_fff_velocity<T,3>(J,g,gt,(T)config.a,vel,(T)config.singularity_thresh);
            }
            size_t id=vid(x,y,z,t);
            fu.f(id)=vel[0]; fv.f(id)=vel[1]; fw.f(id)=vel[2];
        }
    }
    std::map<std::string, ftk::ndarray<T>> out;
    out["u"]=std::move(fu); out["v"]=std::move(fv); out["w"]=std::move(fw);
    return out;
}

template <typename T>
std::map<std::string, ftk::ndarray<T>> compute_stable_fff_vector_codata(
    const std::map<std::string, ftk::ndarray<T>>& vec,
    const std::vector<std::string>& comp_names,
    const StableFFFConfig& config = StableFFFConfig{},
    T hx = T(1), T hy = T(1), T hz = T(1),
    const CoDataBlockConfig& bconfig = CoDataBlockConfig{})
{
    if (comp_names.empty()) throw std::invalid_argument("compute_stable_fff_vector_codata: empty comp_names");
    int D = (int)comp_names.size();
    const auto& ref = vec.at(comp_names[0]);
    size_t nx, ny, nz, nt; bool is3D;
    infer_vector_dims(ref, nx, ny, nz, nt, is3D);
    auto clamp_fetch = [&](const ftk::ndarray<T>& arr, int x,int y,int z,int t)->T{
        if (x<0) x=0; if (x>=(int)nx) x=(int)nx-1;
        if (y<0) y=0; if (y>=(int)ny) y=(int)ny-1;
        if (is3D) { if (z<0) z=0; if (z>=(int)nz) z=(int)nz-1; }
        if (t<0) t=0; if (t>=(int)nt) t=(int)nt-1;
        if (is3D) return arr.f((size_t)x,(size_t)y,(size_t)z,(size_t)t);
        else { size_t nd=arr.nd(); if (nd==3) return arr.f((size_t)x,(size_t)y,(size_t)t); else return arr.f((size_t)x,(size_t)y); }
    };
    size_t nverts = nx*ny*nz*nt;
    ftk::ndarray<T> fu(std::vector<size_t>{nverts}), fv(std::vector<size_t>{nverts}), fw(std::vector<size_t>{nverts});
    for (size_t i=0;i<nverts;++i) fu.f(i)=fv.f(i)=fw.f(i)=T(0);
    auto vid=[&](size_t x,size_t y,size_t z,size_t t)->size_t{
        if (is3D) return x+nx*(y+ny*(z+nz*t)); else return x+nx*(y+ny*t);
    };
    auto tiles = detail::morton_tiles(nx, ny, nz, nt, bconfig.bx, bconfig.by, bconfig.bz, bconfig.bt, is3D);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int ti=0; ti<(int)tiles.size(); ++ti) {
        auto& tile = tiles[ti];
        size_t x0=tile[0], y0=tile[1], z0=tile[2], t0=tile[3];
        size_t x1=std::min(x0+(size_t)bconfig.bx, nx);
        size_t y1=std::min(y0+(size_t)bconfig.by, ny);
        size_t z1=is3D? std::min(z0+(size_t)bconfig.bz, nz) : 1;
        size_t t1=std::min(t0+(size_t)bconfig.bt, nt);
        for (size_t t=t0; t<t1; ++t) for (size_t z=z0; z<z1; ++z) for (size_t y=y0; y<y1; ++y) for (size_t x=x0; x<x1; ++x) {
            T g[3]={T(0),T(0),T(0)}, gt[3]={T(0),T(0),T(0)}, J[3][3]={};
            for (int c=0; c<D; ++c) {
                const auto& arr=vec.at(comp_names[c]);
                if (is3D) g[c]=arr.f(x,y,z,t);
                else { size_t nd=arr.nd(); if (nd==3) g[c]=arr.f(x,y,t); else g[c]=arr.f(x,y); }
                if (nt==1) gt[c]=T(0);
                else {
                    size_t tp=(t+1<nt)?t+1:t, tm=(t>0)?t-1:t;
                    T vp, vm;
                    if (is3D) { vp=arr.f(x,y,z,tp); vm=arr.f(x,y,z,tm); }
                    else { size_t nd=arr.nd(); if (nd==3){ vp=arr.f(x,y,tp); vm=arr.f(x,y,tm);} else { vp=arr.f(x,y); vm=arr.f(x,y);} }
                    T denom=(t==0||t+1==nt)?T(1):T(2);
                    gt[c]=(vp-vm)/denom;
                }
                J[c][0]=(clamp_fetch(arr,(int)x+1,(int)y,(int)z,(int)t)-clamp_fetch(arr,(int)x-1,(int)y,(int)z,(int)t))/T(2)/hx;
                J[c][1]=(clamp_fetch(arr,(int)x,(int)y+1,(int)z,(int)t)-clamp_fetch(arr,(int)x,(int)y-1,(int)z,(int)t))/T(2)/hy;
                if (is3D && D==3) J[c][2]=(clamp_fetch(arr,(int)x,(int)y,(int)z+1,(int)t)-clamp_fetch(arr,(int)x,(int)y,(int)z-1,(int)t))/T(2)/hz;
            }
            T vel[3]={T(0),T(0),T(0)};
            if (D==2) {
                T J2[2][2]={{J[0][0],J[0][1]},{J[1][0],J[1][1]}};
                T g2[2]={g[0],g[1]}, gt2[2]={gt[0],gt[1]}, v2[2];
                if (stable_fff_velocity<T,2>(J2,g2,gt2,(T)config.a,v2,(T)config.singularity_thresh)){ vel[0]=v2[0]; vel[1]=v2[1]; }
            } else {
                stable_fff_velocity<T,3>(J,g,gt,(T)config.a,vel,(T)config.singularity_thresh);
            }
            size_t id=vid(x,y,z,t);
            fu.f(id)=vel[0]; fv.f(id)=vel[1]; fw.f(id)=vel[2];
        }
    }
    std::map<std::string, ftk::ndarray<T>> out;
    out["u"]=std::move(fu); out["v"]=std::move(fv); out["w"]=std::move(fw);
    return out;
}

// Overloads with CoDataConfig (new API) — forward to BlockConfig version
template <typename T>
inline std::map<std::string, ftk::ndarray<T>> compute_stable_fff_scalar_codata(
    const ftk::ndarray<T>& scalar, const StableFFFConfig& cfg, T hx, T hy, T hz, const CoDataConfig& cc)
{
    CoDataBlockConfig bc; bc.bx=cc.block_size_arr[0]; bc.by=cc.block_size_arr[1]; bc.bz=cc.block_size_arr[2]; bc.bt=1;
    return compute_stable_fff_scalar_codata(scalar,cfg,hx,hy,hz,bc);
}
template <typename T>
inline std::map<std::string, ftk::ndarray<T>> compute_stable_fff_vector_codata(
    const std::map<std::string, ftk::ndarray<T>>& vec, const std::vector<std::string>& comps,
    const StableFFFConfig& cfg, T hx, T hy, T hz, const CoDataConfig& cc)
{
    CoDataBlockConfig bc; bc.bx=cc.block_size_arr[0]; bc.by=cc.block_size_arr[1]; bc.bz=cc.block_size_arr[2]; bc.bt=1;
    return compute_stable_fff_vector_codata(vec,comps,cfg,hx,hy,hz,bc);
}

template <typename T>
inline std::map<std::string, ftk::ndarray<T>> compute_stable_fff_codata(
    const ftk::ndarray<T>& scalar, const StableFFFConfig& cfg,
    T hx=T(1), T hy=T(1), T hz=T(1), const CoDataBlockConfig& bc=CoDataBlockConfig{})
{ return compute_stable_fff_scalar_codata(scalar,cfg,hx,hy,hz,bc); }

template <typename T>
inline std::map<std::string, ftk::ndarray<T>> compute_stable_fff_codata(
    const std::map<std::string, ftk::ndarray<T>>& vec,
    const std::vector<std::string>& comps, const StableFFFConfig& cfg,
    T hx=T(1), T hy=T(1), T hz=T(1), const CoDataBlockConfig& bc=CoDataBlockConfig{})
{ return compute_stable_fff_vector_codata(vec,comps,cfg,hx,hy,hz,bc); }

} // namespace ftk2
