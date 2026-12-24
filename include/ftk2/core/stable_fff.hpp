#pragma once
/**
 * @file stable_fff.hpp
 * @brief Stable Feature Flow Fields (Theisel et al. IEEE TVCG 2011).
 *
 * For a time-varying field whose features are zeros of a vector function
 * g: R^d × R -> R^d  (e.g. g = v for vector critical points, or g = ∇s for
 * scalar critical points) we have:
 *
 *   C = { (x,t) | g(x,t) = 0 }   feature manifold in spacetime.
 *
 * Differentiating g(x(t),t)=0:
 *   J · dx/dt + g_t = 0,   J = ∂g/∂x,  g_t = ∂g/∂t
 *   => f = dx/dt = -J^{-1} g_t                         (classical FFF)
 *   => f_a = -J^{-1}(g_t + a·g),  a ≥ 0               (stable FFF)
 *
 * On C (g=0) both coincide; off C the -a·J^{-1}g term pulls toward C.
 *
 * Topological predicate (does simplex straddle C?) uses SoS / integer
 * arithmetic only (CLAUDE.md). FFF velocity + streamline integration are
 * continuous floating-point (allowed).
 *
 * Reference: H. Theisel et al., "Stable Feature Flow Fields",
 *   IEEE TVCG 17(6):770-780, 2011 (VIS 2010).
 */

#include <ftk2/core/mesh.hpp>
#include <ftk2/core/sos.hpp>
#include <ftk2/core/zero_crossing.hpp>
#include <ftk2/core/feature.hpp>
#include <ftk2/core/predicate.hpp>
#include <ftk2/numeric/gradient.hpp>
#include <ftk2/numeric/integrator.hpp>
#include <ftk2/numeric/velocity_interpolation.hpp>
#include <ftk2/particle/particle_tracer.hpp>

#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>
#include <stdexcept>

namespace ftk2 {

// ================================================================
// 1. Config + linear-algebra helpers
// ================================================================

struct StableFFFConfig {
    double a = 1.0;                       ///< stability parameter a ≥ 0 (0 = classical)
    double singularity_thresh = 1e-12;    ///< |det J| below this => zero velocity
};

template <typename T>
inline bool invert2(const T J[2][2], T Jinv[2][2], T thresh = T(1e-12)) {
    T det = J[0][0]*J[1][1] - J[0][1]*J[1][0];
    if (std::fabs(det) < thresh) return false;
    T id = T(1)/det;
    Jinv[0][0] =  J[1][1]*id; Jinv[0][1] = -J[0][1]*id;
    Jinv[1][0] = -J[1][0]*id; Jinv[1][1] =  J[0][0]*id;
    return true;
}

template <typename T>
inline bool invert3(const T J[3][3], T Jinv[3][3], T thresh = T(1e-12)) {
    T det = J[0][0]*(J[1][1]*J[2][2]-J[1][2]*J[2][1])
          - J[0][1]*(J[1][0]*J[2][2]-J[1][2]*J[2][0])
          + J[0][2]*(J[1][0]*J[2][1]-J[1][1]*J[2][0]);
    if (std::fabs(det) < thresh) return false;
    T id = T(1)/det;
    Jinv[0][0] =  (J[1][1]*J[2][2]-J[1][2]*J[2][1])*id;
    Jinv[0][1] = -(J[0][1]*J[2][2]-J[0][2]*J[2][1])*id;
    Jinv[0][2] =  (J[0][1]*J[1][2]-J[0][2]*J[1][1])*id;
    Jinv[1][0] = -(J[1][0]*J[2][2]-J[1][2]*J[2][0])*id;
    Jinv[1][1] =  (J[0][0]*J[2][2]-J[0][2]*J[2][0])*id;
    Jinv[1][2] = -(J[0][0]*J[1][2]-J[0][2]*J[1][0])*id;
    Jinv[2][0] =  (J[1][0]*J[2][1]-J[1][1]*J[2][0])*id;
    Jinv[2][1] = -(J[0][0]*J[2][1]-J[0][1]*J[2][0])*id;
    Jinv[2][2] =  (J[0][0]*J[1][1]-J[0][1]*J[1][0])*id;
    return true;
}

/**
 * Stable FFF velocity at a point: f_a = -J^{-1}(g_t + a·g)
 * Returns false and zeros f if J is near-singular.
 */
template <typename T, int D>
inline bool stable_fff_velocity(const T J[D][D], const T g[D], const T gt[D],
                                 T a, T f[D], T thresh = T(1e-12)) {
    T b[D];
    for (int i = 0; i < D; ++i) b[i] = gt[i] + a * g[i];
    T Jinv[D][D];
    bool ok = false;
    if constexpr (D == 2) ok = invert2(J, Jinv, thresh);
    else if constexpr (D == 3) ok = invert3(J, Jinv, thresh);
    if (!ok) { for (int i = 0; i < D; ++i) f[i] = T(0); return false; }
    for (int i = 0; i < D; ++i) { f[i] = T(0); for (int j = 0; j < D; ++j) f[i] -= Jinv[i][j] * b[j]; }
    return true;
}

template <typename T, int D>
inline bool classical_fff_velocity(const T J[D][D], const T gt[D], T f[D], T thresh = T(1e-12)) {
    T zero[D] = {};
    return stable_fff_velocity<T,D>(J, zero, gt, T(0), f, thresh);
}

// ================================================================
// Helpers to infer dims from scalar/vector ndarrays
// ================================================================

template <typename T>
inline void infer_scalar_dims(const ftk::ndarray<T>& arr,
                              size_t& nx, size_t& ny, size_t& nz, size_t& nt, bool& is3D) {
    size_t nd = arr.nd();
    bool has_comp = (nd >= 4 && arr.dimf(0) == 1);
    size_t sx = has_comp ? 1 : 0;
    nx = arr.dimf(sx+0); ny = arr.dimf(sx+1);
    nz = 1; nt = 1; is3D = false;
    if (has_comp) {
        if (nd == 5) { nz = arr.dimf(sx+2); nt = arr.dimf(sx+3); is3D = true; }
        else if (nd == 4) { nz = 1; nt = arr.dimf(sx+2); }
    } else {
        if (nd == 4) { nz = arr.dimf(2); nt = arr.dimf(3); is3D = true; }
        else if (nd == 3) { nz = 1; nt = arr.dimf(2); }
        else if (nd == 2) { nz = 1; nt = 1; }
    }
}

template <typename T>
inline void infer_vector_dims(const ftk::ndarray<T>& arr,
                              size_t& nx, size_t& ny, size_t& nz, size_t& nt, bool& is3D) {
    size_t nd = arr.nd();
    nx = arr.dimf(0); ny = arr.dimf(1);
    nz = 1; nt = 1; is3D = false;
    if (nd == 4) { nz = arr.dimf(2); nt = arr.dimf(3); is3D = true; }
    else if (nd == 3) { nz = 1; nt = arr.dimf(2); }
    else if (nd == 2) { nz = 1; nt = 1; }
}

// ================================================================
// 2. Build stable FFF from discrete fields
// ================================================================

/**
 * Compute stable FFF for scalar-field critical points (g = ∇s, J = Hessian).
 * scalar: [nx, ny, (nz), nt] or [1, nx, ny, (nz), nt]
 * Returns flat spacetime field map "u","v","w" each [nverts] where nverts = nx*ny*nz*nt
 */
template <typename T>
std::map<std::string, ftk::ndarray<T>> compute_stable_fff_scalar(
    const ftk::ndarray<T>& scalar,
    const StableFFFConfig& config = StableFFFConfig{},
    T hx = T(1), T hy = T(1), T hz = T(1))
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
        if (is3D) {
            Hxx=hess.f(0,x,y,z,t); Hyy=hess.f(1,x,y,z,t); Hzz=hess.f(2,x,y,z,t);
            Hxy=hess.f(3,x,y,z,t); Hxz=hess.f(4,x,y,z,t); Hyz=hess.f(5,x,y,z,t);
        } else {
            Hxx=hess.f(0,x,y,t); Hyy=hess.f(1,x,y,t); Hzz=T(0);
            Hxy=hess.f(3,x,y,t); Hxz=T(0); Hyz=T(0);
        }
        J[0][0]=Hxx; J[0][1]=Hxy; J[0][2]=Hxz;
        J[1][0]=Hxy; J[1][1]=Hyy; J[1][2]=Hyz;
        J[2][0]=Hxz; J[2][1]=Hyz; J[2][2]=Hzz;
    };
    auto gt_at = [&](size_t x, size_t y, size_t z, size_t t, T gt[3]) {
        if (nt == 1) { gt[0]=gt[1]=gt[2]=T(0); return; }
        T gn[3], gp[3];
        size_t tp = (t+1 < nt) ? t+1 : t;
        size_t tm = (t > 0) ? t-1 : t;
        grad_at(x,y,z,tp,gn); grad_at(x,y,z,tm,gp);
        T denom = (t==0 || t+1==nt) ? T(1) : T(2);
        for (int k=0;k<3;++k) gt[k]=(gn[k]-gp[k])/denom;
    };

    size_t nverts = nx * ny * nz * nt;
    ftk::ndarray<T> fu(std::vector<size_t>{nverts}), fv(std::vector<size_t>{nverts}), fw(std::vector<size_t>{nverts});
    T *out_u = fu.data(), *out_v = fv.data(), *out_w = fw.data();
    const T *grad_ptr = grad.data(), *hess_ptr = hess.data();
    // Precompute strides for grad [3,nx,ny,nz,nt] Fortran: idx = c + 3*(x + nx*y + nxy*z + nxyz*t)
    const size_t nxy = nx*ny, nxyz = nxy*(is3D?nz:1);
    const T a = (T)config.a, thresh=(T)config.singularity_thresh;

    #pragma omp parallel for schedule(static)
    for (long long vid_ll=0; vid_ll<(long long)nverts; ++vid_ll) {
        size_t vid = (size_t)vid_ll;
        size_t tmp=vid; size_t x=tmp%nx; tmp/=nx; size_t y=tmp%ny; tmp/=ny;
        size_t z=0,t=0;
        if (is3D){ z=tmp%nz; tmp/=nz; t=tmp; } else t=tmp;
        // direct grad/hess fetch via raw pointer (avoid f() overhead)
        T g[3]={T(0),T(0),T(0)}, J[3][3]={};
        size_t base = x + nx*y + nxy*(is3D?z:0) + nxyz*t;
        if (is3D) {
            size_t b3 = base*3;
            g[0]=grad_ptr[b3+0]; g[1]=grad_ptr[b3+1]; g[2]=grad_ptr[b3+2];
            size_t b6 = base*6;
            T Hxx=hess_ptr[b6+0], Hyy=hess_ptr[b6+1], Hzz=hess_ptr[b6+2];
            T Hxy=hess_ptr[b6+3], Hxz=hess_ptr[b6+4], Hyz=hess_ptr[b6+5];
            J[0][0]=Hxx; J[0][1]=Hxy; J[0][2]=Hxz;
            J[1][0]=Hxy; J[1][1]=Hyy; J[1][2]=Hyz;
            J[2][0]=Hxz; J[2][1]=Hyz; J[2][2]=Hzz;
        } else {
            size_t b3 = base*3;
            g[0]=grad_ptr[b3+0]; g[1]=grad_ptr[b3+1];
            size_t b6 = base*6;
            T Hxx=hess_ptr[b6+0], Hyy=hess_ptr[b6+1], Hxy=hess_ptr[b6+3];
            J[0][0]=Hxx; J[0][1]=Hxy; J[0][2]=T(0);
            J[1][0]=Hxy; J[1][1]=Hyy; J[1][2]=T(0);
            J[2][0]=T(0); J[2][1]=T(0); J[2][2]=T(0);
        }
        T gt[3]={T(0),T(0),T(0)};
        if (nt>1) {
            size_t tp = (t+1<nt)?t+1:t, tm=(t>0)?t-1:t;
            size_t base_p = x + nx*y + nxy*(is3D?z:0) + nxyz*tp;
            size_t base_m = x + nx*y + nxy*(is3D?z:0) + nxyz*tm;
            T denom = (t==0||t+1==nt)?T(1):T(2);
            if (is3D){
                for(int k=0;k<3;++k) gt[k]=(grad_ptr[base_p*3+k]-grad_ptr[base_m*3+k])/denom;
            } else {
                for(int k=0;k<2;++k) gt[k]=(grad_ptr[base_p*3+k]-grad_ptr[base_m*3+k])/denom;
            }
        }
        T vel[3]={T(0),T(0),T(0)};
        if (D==2) {
            T J2[2][2]={{J[0][0],J[0][1]},{J[1][0],J[1][1]}};
            T g2[2]={g[0],g[1]}, gt2[2]={gt[0],gt[1]}, v2[2];
            if (stable_fff_velocity<T,2>(J2,g2,gt2,a,v2,thresh)) { vel[0]=v2[0]; vel[1]=v2[1]; }
        } else {
            stable_fff_velocity<T,3>(J,g,gt,a,vel,thresh);
        }
        out_u[vid]=vel[0]; out_v[vid]=vel[1]; out_w[vid]=vel[2];
    }

    std::map<std::string, ftk::ndarray<T>> out;
    out["u"]=std::move(fu); out["v"]=std::move(fv); out["w"]=std::move(fw);
    return out;
}

/**
 * Compute stable FFF for vector-field critical points (g = v, J = ∇v).
 * vec: map "u","v"(,"w") each [nx, ny, (nz), nt]
 *
 * Optimized: raw-pointer Fortran index, branchless clamp, OpenMP over
 * linearized vertices, inlined invert.  ~6-10x faster than clamp_fetch version.
 */
template <typename T>
std::map<std::string, ftk::ndarray<T>> compute_stable_fff_vector(
    const std::map<std::string, ftk::ndarray<T>>& vec,
    const std::vector<std::string>& comp_names,
    const StableFFFConfig& config = StableFFFConfig{},
    T hx = T(1), T hy = T(1), T hz = T(1))
{
    if (comp_names.empty()) throw std::invalid_argument("compute_stable_fff_vector: empty comp_names");
    int D = (int)comp_names.size();
    const auto& ref = vec.at(comp_names[0]);
    size_t nx, ny, nz, nt; bool is3D;
    infer_vector_dims(ref, nx, ny, nz, nt, is3D);

    const T inv2hx = T(1)/(T(2)*hx), inv2hy = T(1)/(T(2)*hy), inv2hz = T(1)/(T(2)*hz);
    const T a = (T)config.a, thresh = (T)config.singularity_thresh;

    size_t nverts = nx*ny*nz*nt;
    ftk::ndarray<T> fu(std::vector<size_t>{nverts}), fv(std::vector<size_t>{nverts}), fw(std::vector<size_t>{nverts});
    T *out_u = fu.data(), *out_v = fv.data(), *out_w = fw.data();

    // Gather raw pointers and per-array nd for fast path selection
    const T* ptrs[3] = {nullptr,nullptr,nullptr};
    size_t arr_nd[3] = {0,0,0};
    for (int c=0;c<D;++c){ const auto& arr=vec.at(comp_names[c]); ptrs[c]=arr.data(); arr_nd[c]=arr.nd(); }

    const size_t nxy = nx*ny;
    const size_t nxyz = nxy * (is3D?nz:1);
    // For Fortran order the linear index is x + nx*y + nxy*z + nxyz*t
    // For 2D (no z) it's x + nx*y + nxy*t

    auto fetch_at = [&](const T* p, size_t nd, int x,int y,int z,int t)->T{
        int cx = x<0?0:(x>=(int)nx?(int)nx-1:x);
        int cy = y<0?0:(y>=(int)ny?(int)ny-1:y);
        int cz = is3D ? (z<0?0:(z>=(int)nz?(int)nz-1:z)) : 0;
        int ct = t<0?0:(t>=(int)nt?(int)nt-1:t);
        if (nd==1) {
            // Flat 1-D storage: only x varies, y/z/t clamped to 0 already for this layout
            // infer gave ny=nz=nt=1, so cy=cz=ct==0; idx=cx
            return p[(size_t)cx];
        } else if (is3D) {
            // nd==4 => [nx,ny,nz,nt] Fortran
            return p[(size_t)cx + nx*(size_t)cy + nxy*(size_t)cz + nxyz*(size_t)ct];
        } else {
            if (nd==3) return p[(size_t)cx + nx*(size_t)cy + nxy*(size_t)ct];
            else       return p[(size_t)cx + nx*(size_t)cy]; // nd==2, no time
        }
    };

    // OpenMP over linearized vertices; decode x,y,z,t via div/mod (cheap vs 6*D f() calls)
    #pragma omp parallel for schedule(static)
    for (long long vid_ll=0; vid_ll<(long long)nverts; ++vid_ll) {
        size_t vid = (size_t)vid_ll;
        size_t tmp = vid;
        size_t x = tmp % nx; tmp /= nx;
        size_t y = tmp % ny; tmp /= ny;
        size_t z = 0, t = 0;
        if (is3D) { z = tmp % nz; tmp /= nz; t = tmp; }
        else      { t = tmp; }
        int ix=(int)x, iy=(int)y, iz=(int)z, it=(int)t;

        T g[3]={T(0),T(0),T(0)}, gt[3]={T(0),T(0),T(0)}, J[3][3]={};
        for (int c=0;c<D;++c){
            const T* p = ptrs[c]; size_t nd = arr_nd[c];
            g[c] = fetch_at(p, nd, ix, iy, iz, it);
            if (nt>1) {
                int tp = (it+1<(int)nt)?it+1:it;
                int tm = (it>0)?it-1:it;
                T vp = fetch_at(p, nd, ix, iy, iz, tp);
                T vm = fetch_at(p, nd, ix, iy, iz, tm);
                T denom = (it==0 || it+1==(int)nt) ? T(1) : T(2);
                gt[c] = (vp - vm) / denom;
            }
            // J rows: central difference with clamp (Neumann)
            T xp = fetch_at(p, nd, ix+1, iy, iz, it);
            T xm = fetch_at(p, nd, ix-1, iy, iz, it);
            J[c][0] = (xp - xm) * inv2hx;
            T yp = fetch_at(p, nd, ix, iy+1, iz, it);
            T ym = fetch_at(p, nd, ix, iy-1, iz, it);
            J[c][1] = (yp - ym) * inv2hy;
            if (is3D && D==3) {
                T zp = fetch_at(p, nd, ix, iy, iz+1, it);
                T zm = fetch_at(p, nd, ix, iy, iz-1, it);
                J[c][2] = (zp - zm) * inv2hz;
            }
        }
        T vel[3]={T(0),T(0),T(0)};
        if (D==2) {
            T J2[2][2]={{J[0][0],J[0][1]},{J[1][0],J[1][1]}};
            T g2[2]={g[0],g[1]}, gt2[2]={gt[0],gt[1]}, v2[2];
            if (stable_fff_velocity<T,2>(J2,g2,gt2,a,v2,thresh)){ vel[0]=v2[0]; vel[1]=v2[1]; }
        } else {
            stable_fff_velocity<T,3>(J,g,gt,a,vel,thresh);
        }
        out_u[vid]=vel[0]; out_v[vid]=vel[1]; out_w[vid]=vel[2];
    }

    std::map<std::string, ftk::ndarray<T>> out;
    out["u"]=std::move(fu); out["v"]=std::move(fv); out["w"]=std::move(fw);
    return out;
}

// ================================================================
// 3. FlowPredicate — integer/SoS predicate for g=0
// ================================================================

template <int M, typename T = double>
struct FlowPredicate : public Predicate<M, T> {
    static constexpr int codimension = M;
    std::string var_names[M];
    std::string vector_var_name;
    bool use_multicomponent = false;
    std::vector<AttributeSpec> attributes;

    bool extract_it(const Simplex& s, const T values[M+1][M], FeatureElement& el,
                    const std::vector<const ftk::ndarray<T>*>& = {}, const Mesh* = nullptr) const
    {
        uint64_t idx[M+1]; for (int i=0;i<=M;++i) idx[i]=s.vertices[i];
        if (!sos::origin_inside<M,T>::check(values, idx, this->sos_q)) return false;
        T lambda[M+1]; if (!ZeroCrossingSolver<M,T>::solve(values, lambda)) return false;
        el=FeatureElement(); el.simplex=s; el.geometry_type=FeatureGeometryType::Point;
        for (int i=0;i<=M;++i) el.barycentric_coords[0][i]=(float)lambda[i];
        el.type=0; el.scalar=0.f; for(int i=0;i<16;++i) el.attributes[i]=0.f;
        return true;
    }
};

template <typename T=double> using FlowPredicate2D = FlowPredicate<2,T>;
template <typename T=double> using FlowPredicate3D = FlowPredicate<3,T>;

// ================================================================
// 4. StableFFFTracer — streamline integration of FFF
// ================================================================

class StableFFFTracer {
public:
    StableFFFTracer(const Mesh& mesh,
                    const std::map<std::string, ftk::ndarray<double>>& fff_field,
                    const std::vector<std::string>& comp_names,
                    IntegratorType integrator = IntegratorType::RK4,
                    double dt = 0.01, size_t max_steps = 1000)
        : mesh_(mesh), fff_field_(fff_field), comp_names_(comp_names),
          integrator_(integrator), dt_(dt), max_steps_(max_steps),
          tracer_(mesh, fff_field, comp_names, integrator, dt, max_steps) {}

    ParticleTrajectory trace(const ParticleSeed& seed) const { return tracer_.trace(seed); }
    std::vector<ParticleTrajectory> trace_many(const std::vector<ParticleSeed>& seeds) const { return tracer_.trace_many(seeds); }
    std::vector<ParticleTrajectory> trace_grid(int nx,int ny,int nz=1) const { return tracer_.trace_grid(nx,ny,nz); }
    FeatureComplex trajectories_to_complex(const std::vector<ParticleTrajectory>& t) const { return tracer_.trajectories_to_complex(t); }

    IntegratorType integrator() const { return integrator_; }
    double dt() const { return dt_; }
    size_t max_steps() const { return max_steps_; }

private:
    const Mesh& mesh_;
    std::map<std::string, ftk::ndarray<double>> fff_field_;
    std::vector<std::string> comp_names_;
    IntegratorType integrator_;
    double dt_;
    size_t max_steps_;
    ParticleTracer tracer_;
};

} // namespace ftk2
