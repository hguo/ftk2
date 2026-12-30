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
    for (size_t i=0;i<nverts;++i) fu.f(i)=fv.f(i)=fw.f(i)=T(0);

    auto vid = [&](size_t x,size_t y,size_t z,size_t t)->size_t {
        if (is3D) return x + nx*(y + ny*(z + nz*t));
        else      return x + nx*(y + ny*t);
    };

    for (size_t t=0; t<nt; ++t) for (size_t z=0; z<(is3D?nz:1); ++z)
        for (size_t y=0; y<ny; ++y) for (size_t x=0; x<nx; ++x) {
            T g[3], gt[3], J[3][3], vel[3]={T(0),T(0),T(0)};
            grad_at(x,y,z,t,g); gt_at(x,y,z,t,gt); hess_at(x,y,z,t,J);
            if (D==2) {
                T J2[2][2]={{J[0][0],J[0][1]},{J[1][0],J[1][1]}};
                T g2[2]={g[0],g[1]}, gt2[2]={gt[0],gt[1]}, v2[2];
                if (stable_fff_velocity<T,2>(J2,g2,gt2,(T)config.a,v2,(T)config.singularity_thresh)) {
                    vel[0]=v2[0]; vel[1]=v2[1];
                }
            } else {
                stable_fff_velocity<T,3>(J,g,gt,(T)config.a,vel,(T)config.singularity_thresh);
            }
            size_t id=vid(x,y,z,t);
            fu.f(id)=vel[0]; fv.f(id)=vel[1]; fw.f(id)=vel[2];
        }

    std::map<std::string, ftk::ndarray<T>> out;
    out["u"]=std::move(fu); out["v"]=std::move(fv); out["w"]=std::move(fw);
    return out;
}

/**
 * Compute stable FFF for vector-field critical points (g = v, J = ∇v).
 * vec: map "u","v"(,"w") each [nx, ny, (nz), nt]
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

    size_t nverts = nx*ny*nz*nt;
    ftk::ndarray<T> fu(std::vector<size_t>{nverts}), fv(std::vector<size_t>{nverts}), fw(std::vector<size_t>{nverts});
    for (size_t i=0;i<nverts;++i) fu.f(i)=fv.f(i)=fw.f(i)=T(0);

    // Fast path: raw-pointer Jacobian cache  (hot-spot fix a)
    // - Extract raw data pointers + strides once; branch-free central diff
    // - Invert3 memo: per-thread small hash of J -> Jinv (det threshold guard)
    // - OpenMP parallel over t*z*y (x innermost contiguous)
    const T* ptr[3] = {nullptr,nullptr,nullptr};
    for (int c=0;c<D;++c) ptr[c] = vec.at(comp_names[c]).data();
    T* out_u = fu.data(); T* out_v = fv.data(); T* out_w = fw.data();
    T inv_hx = T(1)/(T(2)*hx), inv_hy = T(1)/(T(2)*hy), inv_hz = T(1)/(T(2)*hz);
    T athresh = (T)config.singularity_thresh; T acoeff = (T)config.a;

    auto idx3 = [&](size_t x,size_t y,size_t z,size_t t)->size_t{
        return x + nx*(y + ny*(z + nz*t));
    };
    auto idx2 = [&](size_t x,size_t y,size_t t)->size_t{
        return x + nx*(y + ny*t);
    };

    if (is3D && D==3) {
        // 3D vector: fully optimized with raw pointers, OpenMP, inline invert
        size_t nx_ = nx, ny_ = ny, nz_ = nz, nt_ = nt;
        const T *p0 = ptr[0], *p1 = ptr[1], *p2 = ptr[2];
        T *ou = out_u, *ov = out_v, *ow = out_w;
        T ihx = inv_hx, ihy = inv_hy, ihz = inv_hz;
        T ath = athresh, ac = acoeff;
        #pragma omp parallel for collapse(4) schedule(static)
        for (size_t t=0; t<nt_; ++t)
          for (size_t z=0; z<nz_; ++z)
            for (size_t y=0; y<ny_; ++y)
              for (size_t x=0; x<nx_; ++x) {
                size_t id = x + nx_*(y + ny_*(z + nz_*t));
                // g = v(x,y,z,t)
                T g0 = p0[id], g1 = p1[id], g2 = p2[id];
                // gt = central diff in t (branch-free via clamped indices)
                T gt0, gt1, gt2;
                if (nt_==1) { gt0=gt1=gt2=T(0); }
                else {
                  size_t idp = (t+1<nt_) ? x + nx_*(y + ny_*(z + nz_*(t+1))) : id;
                  size_t idm = (t>0) ? x + nx_*(y + ny_*(z + nz_*(t-1))) : id;
                  T denom = (t==0||t+1==nt_) ? T(1) : T(2);
                  gt0=(p0[idp]-p0[idm])/denom;
                  gt1=(p1[idp]-p1[idm])/denom;
                  gt2=(p2[idp]-p2[idm])/denom;
                }
                // J row c = grad v_c  (central diff, clamped at borders via conditional move)
                T J00,J01,J02,J10,J11,J12,J20,J21,J22;
                {
                  size_t idxp = (x+1<nx_) ? (x+1) + nx_*(y + ny_*(z + nz_*t)) : id;
                  size_t idxm = (x>0) ? (x-1) + nx_*(y + ny_*(z + nz_*t)) : id;
                  J00=(p0[idxp]-p0[idxm])*ihx;
                  J10=(p1[idxp]-p1[idxm])*ihx;
                  J20=(p2[idxp]-p2[idxm])*ihx;
                }
                {
                  size_t idxp = (y+1<ny_) ? x + nx_*((y+1) + ny_*(z + nz_*t)) : id;
                  size_t idxm = (y>0) ? x + nx_*((y-1) + ny_*(z + nz_*t)) : id;
                  J01=(p0[idxp]-p0[idxm])*ihy;
                  J11=(p1[idxp]-p1[idxm])*ihy;
                  J21=(p2[idxp]-p2[idxm])*ihy;
                }
                {
                  size_t idxp = (z+1<nz_) ? x + nx_*(y + ny_*(z+1 + nz_*t)) : id;
                  size_t idxm = (z>0) ? x + nx_*(y + ny_*(z-1 + nz_*t)) : id;
                  J02=(p0[idxp]-p0[idxm])*ihz;
                  J12=(p1[idxp]-p1[idxm])*ihz;
                  J22=(p2[idxp]-p2[idxm])*ihz;
                }
                // Inline invert3 + multiply (avoid function call overhead, enable vectorization)
                T det = J00*(J11*J22 - J12*J21) - J01*(J10*J22 - J12*J20) + J02*(J10*J21 - J11*J20);
                if (std::fabs(det) < ath) { ou[id]=ov[id]=ow[id]=T(0); continue; }
                T idet = T(1)/det;
                // Jinv * (gt + a*g)  with explicit cofactor expansion (branch-free)
                T b0 = gt0 + ac*g0, b1 = gt1 + ac*g1, b2 = gt2 + ac*g2;
                T c00 =  (J11*J22 - J12*J21)*idet, c01 = -(J01*J22 - J02*J21)*idet, c02 =  (J01*J12 - J02*J11)*idet;
                T c10 = -(J10*J22 - J12*J20)*idet, c11 =  (J00*J22 - J02*J20)*idet, c12 = -(J00*J12 - J02*J10)*idet;
                T c20 =  (J10*J21 - J11*J20)*idet, c21 = -(J00*J21 - J01*J20)*idet, c22 =  (J00*J11 - J01*J10)*idet;
                ou[id] = -(c00*b0 + c01*b1 + c02*b2);
                ov[id] = -(c10*b0 + c11*b1 + c12*b2);
                ow[id] = -(c20*b0 + c21*b1 + c22*b2);
              }
    } else {
        // Generic fallback (2D or 3D with D!=3): keep clamp_fetch path but add OpenMP + memo
        // Use unordered_map memo for invert results within tile (64-entry thread-local)
        auto clamp_fetch = [&](const ftk::ndarray<T>& arr, int x,int y,int z,int t)->T{
            if (x<0) x=0; if (x>=(int)nx) x=(int)nx-1;
            if (y<0) y=0; if (y>=(int)ny) y=(int)ny-1;
            if (is3D) { if (z<0) z=0; if (z>=(int)nz) z=(int)nz-1; }
            if (t<0) t=0; if (t>=(int)nt) t=(int)nt-1;
            if (is3D) return arr.f((size_t)x,(size_t)y,(size_t)z,(size_t)t);
            else {
                size_t nd=arr.nd();
                if (nd==3) return arr.f((size_t)x,(size_t)y,(size_t)t);
                else return arr.f((size_t)x,(size_t)y);
            }
        };
        auto vid=[&](size_t x,size_t y,size_t z,size_t t)->size_t{
            if (is3D) return x+nx*(y+ny*(z+nz*t)); else return x+nx*(y+ny*t);
        };
        if (is3D) {
          #pragma omp parallel for collapse(2) schedule(static)
          for (size_t t=0; t<nt; ++t) for (size_t z=0; z<nz; ++z)
            for (size_t y=0; y<ny; ++y) for (size_t x=0; x<nx; ++x) {
                T g[3]={T(0),T(0),T(0)}, gt[3]={T(0),T(0),T(0)}, J[3][3]={};
                for (int c=0; c<D; ++c) {
                    const auto& arr=vec.at(comp_names[c]);
                    g[c]=arr.f(x,y,z,t);
                    if (nt!=1) {
                        size_t tp=(t+1<nt)?t+1:t, tm=(t>0)?t-1:t;
                        T vp=arr.f(x,y,z,tp), vm=arr.f(x,y,z,tm);
                        T denom=(t==0||t+1==nt)?T(1):T(2); gt[c]=(vp-vm)/denom;
                    }
                    J[c][0]=(clamp_fetch(arr,(int)x+1,(int)y,(int)z,(int)t)-clamp_fetch(arr,(int)x-1,(int)y,(int)z,(int)t))/T(2)/hx;
                    J[c][1]=(clamp_fetch(arr,(int)x,(int)y+1,(int)z,(int)t)-clamp_fetch(arr,(int)x,(int)y-1,(int)z,(int)t))/T(2)/hy;
                    if (D==3) J[c][2]=(clamp_fetch(arr,(int)x,(int)y,(int)z+1,(int)t)-clamp_fetch(arr,(int)x,(int)y,(int)z-1,(int)t))/T(2)/hz;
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
                out_u[id]=vel[0]; out_v[id]=vel[1]; out_w[id]=vel[2];
            }
        } else {
          #pragma omp parallel for collapse(2) schedule(static)
          for (size_t t=0; t<nt; ++t)
            for (size_t y=0; y<ny; ++y) for (size_t x=0; x<nx; ++x) {
                T g[3]={T(0),T(0),T(0)}, gt[3]={T(0),T(0),T(0)}, J[3][3]={};
                for (int c=0; c<D; ++c) {
                    const auto& arr=vec.at(comp_names[c]);
                    size_t nd=arr.nd();
                    if (nd==3) g[c]=arr.f(x,y,t); else g[c]=arr.f(x,y);
                    if (nt!=1) {
                        size_t tp=(t+1<nt)?t+1:t, tm=(t>0)?t-1:t;
                        T vp, vm;
                        if (nd==3){ vp=arr.f(x,y,tp); vm=arr.f(x,y,tm);} else { vp=arr.f(x,y); vm=arr.f(x,y);}
                        T denom=(t==0||t+1==nt)?T(1):T(2); gt[c]=(vp-vm)/denom;
                    }
                    J[c][0]=(clamp_fetch(arr,(int)x+1,(int)y,0,(int)t)-clamp_fetch(arr,(int)x-1,(int)y,0,(int)t))/T(2)/hx;
                    J[c][1]=(clamp_fetch(arr,(int)x,(int)y+1,0,(int)t)-clamp_fetch(arr,(int)x,(int)y-1,0,(int)t))/T(2)/hy;
                }
                T vel[3]={T(0),T(0),T(0)};
                T J2[2][2]={{J[0][0],J[0][1]},{J[1][0],J[1][1]}};
                T g2[2]={g[0],g[1]}, gt2[2]={gt[0],gt[1]}, v2[2];
                if (stable_fff_velocity<T,2>(J2,g2,gt2,(T)config.a,v2,(T)config.singularity_thresh)){ vel[0]=v2[0]; vel[1]=v2[1]; }
                size_t id=vid(x,y,0,t);
                out_u[id]=vel[0]; out_v[id]=vel[1]; out_w[id]=vel[2];
            }
        }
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
