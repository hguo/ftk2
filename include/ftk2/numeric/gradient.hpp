#pragma once
#include <ndarray/ndarray.hh>
#include <vector>
#include <cmath>
#include <stdexcept>

namespace ftk2 {

// ---------------------------------------------------------------------------
// Gradient via central differences (regular grid)
// Supports 2D and 3D scalar fields, optionally time-varying.
// Input scalar shape: [nx, ny, (nz), (nt)] or with leading component dim.
// Output gradient: [3, nx, ny, nz, nt] (always 3 components even for 2D — z=0)
// For 2D, caller may use only first 2 rows.
// ---------------------------------------------------------------------------
template <typename T>
void compute_gradient_3d_central(const ftk::ndarray<T>& scalar,
                                 ftk::ndarray<T>& grad,
                                 T spacing_x = T(1), T spacing_y = T(1), T spacing_z = T(1))
{
    if (scalar.nd() < 3) throw std::invalid_argument("compute_gradient_3d_central: scalar nd<3");
    // Detect leading component dim [1, nx, ny, nz, ...] vs [nx, ny, nz, ...]
    size_t off = 0;
    if (scalar.nd() == 4 && (scalar.dimf(0)==1 || scalar.dimf(0)==3 || scalar.dimf(0)==6)) {
        // unlikely for scalar but handle
    }
    // Infer spatial dims
    size_t nd = scalar.nd();
    // If first dim is 1 (Scalar multi-comp wrapper [1, nx, ny, nz, nt])
    bool has_comp = (scalar.dimf(0)==1 && nd>=4);
    size_t sx = has_comp?1:0;
    size_t nx = scalar.dimf(sx+0), ny = scalar.dimf(sx+1), nz = T(0), nt = 1;
    bool is3D = false;
    if (has_comp) {
        if (nd==5) { nz = scalar.dimf(sx+2); nt = scalar.dimf(sx+3); is3D=true; }
        else if (nd==4) { nz=1; nt=scalar.dimf(sx+2); is3D=false; }
        else if (nd==3) { nz=1; nt=1; }
    } else {
        if (nd==4) { nz = scalar.dimf(2); nt = scalar.dimf(3); is3D=true; }
        else if (nd==3) { nz=1; nt=scalar.dimf(2); is3D=false; }
        else if (nd==2) { nz=1; nt=1; is3D=false; }
    }

    // Output shape: [3, nx, ny, nz, nt]  (always 3 components)
    std::vector<size_t> shape{3, nx, ny};
    if (is3D) shape.push_back(nz);
    shape.push_back(nt);
    grad.reshapef(shape);

    auto at = [&](int x,int y,int z,int t)->T{
        // clamp to border (Neumann / replicate)
        if(x<0) x=0; if(x>=(int)nx) x=nx-1;
        if(y<0) y=0; if(y>=(int)ny) y=ny-1;
        if(z<0) z=0; if(is3D && z>=(int)nz) z=nz-1;
        if(t<0) t=0; if(t>=(int)nt) t=nt-1;
        if (has_comp) {
            if(is3D) return scalar.f(0,x,y,z,t);
            else {
                if(nd==5) return scalar.f(0,x,y,z,t);
                if(nd==4) return scalar.f(0,x,y,t);
                return scalar.f(0,x,y);
            }
        } else {
            if(is3D) return scalar.f(x,y,z,t);
            else {
                if(nd==4) return scalar.f(x,y,z,t); // deg
                if(nd==3) return scalar.f(x,y,t);
                return scalar.f(x,y);
            }
        }
    };

    for(size_t t=0;t<nt;++t) for(size_t z=0;z<(is3D?nz:1);++z) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
        T gx = (at((int)x+1,(int)y,(int)z,(int)t) - at((int)x-1,(int)y,(int)z,(int)t)) / (T(2)*spacing_x);
        T gy = (at((int)x,(int)y+1,(int)z,(int)t) - at((int)x,(int)y-1,(int)z,(int)t)) / (T(2)*spacing_y);
        T gz = T(0);
        if(is3D) gz = (at((int)x,(int)y,(int)z+1,(int)t) - at((int)x,(int)y,(int)z-1,(int)t)) / (T(2)*spacing_z);
        if(is3D) { grad.f(0,x,y,z,t)=gx; grad.f(1,x,y,z,t)=gy; grad.f(2,x,y,z,t)=gz; }
        else     { grad.f(0,x,y,t)=gx; grad.f(1,x,y,t)=gy; grad.f(2,x,y,t)=gz; }
    }
}

// ---------------------------------------------------------------------------
// Hessian via central differences (3x3 symmetric)
// Output: [6, nx, ny, nz, nt] storing (Hxx,Hyy,Hzz,Hxy,Hxz,Hyz) — Voigt.
// Or [6, nx, ny, nt] for 2D (Hzz/Hxz/Hyz zero).
// ---------------------------------------------------------------------------
template <typename T>
void compute_hessian_3d_central(const ftk::ndarray<T>& scalar,
                                ftk::ndarray<T>& hess,
                                T hx=T(1), T hy=T(1), T hz=T(1))
{
    if (scalar.nd() < 2) throw std::invalid_argument("compute_hessian: scalar nd<2");
    bool has_comp = (scalar.dimf(0)==1 && scalar.nd()>=4);
    size_t sx = has_comp?1:0;
    size_t nd = scalar.nd();
    size_t nx = scalar.dimf(sx+0), ny = scalar.dimf(sx+1), nz=1, nt=1;
    bool is3D=false;
    if(has_comp){
        if(nd==5){ nz=scalar.dimf(sx+2); nt=scalar.dimf(sx+3); is3D=true; }
        else if(nd==4){ nz=1; nt=scalar.dimf(sx+2); }
    } else {
        if(nd==4){ nz=scalar.dimf(2); nt=scalar.dimf(3); is3D=true; }
        else if(nd==3){ nz=1; nt=scalar.dimf(2); }
    }
    std::vector<size_t> shape{6, nx, ny};
    if(is3D) shape.push_back(nz);
    shape.push_back(nt);
    hess.reshapef(shape);

    auto at = [&](int x,int y,int z,int t)->T{
        if(x<0) x=0; if(x>=(int)nx) x=nx-1;
        if(y<0) y=0; if(y>=(int)ny) y=ny-1;
        if(z<0) z=0; if(is3D && z>=(int)nz) z=nz-1;
        if(t<0) t=0; if(t>=(int)nt) t=nt-1;
        if(has_comp){
            if(is3D) return scalar.f(0,x,y,z,t);
            if(nd==5) return scalar.f(0,x,y,z,t);
            if(nd==4) return scalar.f(0,x,y,t);
            return scalar.f(0,x,y);
        } else {
            if(is3D) return scalar.f(x,y,z,t);
            if(nd==4) return scalar.f(x,y,z,t);
            if(nd==3) return scalar.f(x,y,t);
            return scalar.f(x,y);
        }
    };

    for(size_t t=0;t<nt;++t) for(size_t z=0;z<(is3D?nz:1);++z) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
        int ix=x, iy=y, iz=z, it=t;
        T f0 = at(ix,iy,iz,it);
        // Second derivatives: central
        T Hxx = (at(ix+1,iy,iz,it) - T(2)*f0 + at(ix-1,iy,iz,it)) / (hx*hx);
        T Hyy = (at(ix,iy+1,iz,it) - T(2)*f0 + at(ix,iy-1,iz,it)) / (hy*hy);
        T Hzz = T(0); if(is3D) Hzz = (at(ix,iy,iz+1,it) - T(2)*f0 + at(ix,iy,iz-1,it)) / (hz*hz);
        T Hxy = (at(ix+1,iy+1,iz,it)-at(ix+1,iy-1,iz,it)-at(ix-1,iy+1,iz,it)+at(ix-1,iy-1,iz,it)) / (T(4)*hx*hy);
        T Hxz = T(0), Hyz=T(0);
        if(is3D){
            Hxz = (at(ix+1,iy,iz+1,it)-at(ix+1,iy,iz-1,it)-at(ix-1,iy,iz+1,it)+at(ix-1,iy,iz-1,it)) / (T(4)*hx*hz);
            Hyz = (at(ix,iy+1,iz+1,it)-at(ix,iy+1,iz-1,it)-at(ix,iy-1,iz+1,it)+at(ix,iy-1,iz-1,it)) / (T(4)*hy*hz);
        }
        if(is3D){ hess.f(0,x,y,z,t)=Hxx; hess.f(1,x,y,z,t)=Hyy; hess.f(2,x,y,z,t)=Hzz; hess.f(3,x,y,z,t)=Hxy; hess.f(4,x,y,z,t)=Hxz; hess.f(5,x,y,z,t)=Hyz; }
        else    { hess.f(0,x,y,t)=Hxx; hess.f(1,x,y,t)=Hyy; hess.f(2,x,y,t)=Hzz; hess.f(3,x,y,t)=Hxy; hess.f(4,x,y,t)=Hxz; hess.f(5,x,y,t)=Hyz; }
    }
}

// ---------------------------------------------------------------------------
// Ridge field: given scalar field, compute (g × H g) and output two-component
// fiber field h = (h0, h1). The zero set {h0=0}∩{h1=0} is the critical line
// locus (PV of g and H g). Third component h2 is the residual (norm) used
// for optional filtering / attribute.
// Math: g = ∇s, H = ∇²s (3×3 sym),   w = g × (H g) = g × H g.
// w has 3 components; on ridge w=0 ⇔ g is eigenvector of H.
// Any two components of w give codim 2; we pick (w0,w1) as h.
// ---------------------------------------------------------------------------
template <typename T>
void compute_ridge_field(const ftk::ndarray<T>& scalar,
                         ftk::ndarray<T>& ridge_h0,
                         ftk::ndarray<T>& ridge_h1,
                         ftk::ndarray<T>* ridge_h2_out = nullptr,
                         ftk::ndarray<T>* hess_out = nullptr,
                         T hx=T(1), T hy=T(1), T hz=T(1))
{
    ftk::ndarray<T> grad, hess;
    compute_gradient_3d_central(scalar, grad, hx, hy, hz);
    compute_hessian_3d_central(scalar, hess, hx, hy, hz);

    bool is3D = (scalar.nd()==4 && ! (scalar.dimf(0)==1)) || (scalar.nd()==5) // [nx,ny,nz,nt] or [1,nx,ny,nz,nt]
                || (grad.nd()==5); // [3,nx,ny,nz,nt]
    // Infer dims from grad
    size_t nx = grad.dimf(1), ny=grad.dimf(2);
    size_t nz=1, nt=1;
    if(grad.nd()==5){ nz=grad.dimf(3); nt=grad.dimf(4); is3D=true; }
    else if(grad.nd()==4){ nz=1; nt=grad.dimf(3); }
    else if(grad.nd()==3){ nz=1; nt=1; }

    // Allocate outputs with scalar topology (no component dim)
    if(is3D){
        std::vector<size_t> shape{nx,ny,nz,nt};
        ridge_h0.reshapef(shape); ridge_h1.reshapef(shape);
        if(ridge_h2_out) ridge_h2_out->reshapef(shape);
    } else {
        std::vector<size_t> shape{nx,ny,nt};
        ridge_h0.reshapef(shape); ridge_h1.reshapef(shape);
        if(ridge_h2_out) ridge_h2_out->reshapef(shape);
    }

    for(size_t t=0;t<nt;++t) for(size_t z=0;z<(is3D?nz:1);++z) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
        T gx,gy,gz, Hxx,Hyy,Hzz,Hxy,Hxz,Hyz;
        if(is3D){ gx=grad.f(0,x,y,z,t); gy=grad.f(1,x,y,z,t); gz=grad.f(2,x,y,z,t);
                  Hxx=hess.f(0,x,y,z,t); Hyy=hess.f(1,x,y,z,t); Hzz=hess.f(2,x,y,z,t);
                  Hxy=hess.f(3,x,y,z,t); Hxz=hess.f(4,x,y,z,t); Hyz=hess.f(5,x,y,z,t); }
        else    { gx=grad.f(0,x,y,t); gy=grad.f(1,x,y,t); gz=grad.f(2,x,y,t);
                  Hxx=hess.f(0,x,y,t); Hyy=hess.f(1,x,y,t); Hzz=hess.f(2,x,y,t);
                  Hxy=hess.f(3,x,y,t); Hxz=hess.f(4,x,y,t); Hyz=hess.f(5,x,y,t); }

        // Hg
        T Hgx = Hxx*gx + Hxy*gy + Hxz*gz;
        T Hgy = Hxy*gx + Hyy*gy + Hyz*gz;
        T Hgz = Hxz*gx + Hyz*gy + Hzz*gz;
        // w = g × Hg
        T w0 = gy*Hgz - gz*Hgy;
        T w1 = gz*Hgx - gx*Hgz;
        T w2 = gx*Hgy - gy*Hgx;
        if(is3D){ ridge_h0.f(x,y,z,t)=w0; ridge_h1.f(x,y,z,t)=w1; if(ridge_h2_out) ridge_h2_out->f(x,y,z,t)=w2; }
        else    { ridge_h0.f(x,y,t)=w0; ridge_h1.f(x,y,t)=w1; if(ridge_h2_out) ridge_h2_out->f(x,y,t)=w2; }
    }
    if(hess_out) *hess_out = std::move(hess);
}

// ---------------------------------------------------------------------------
// Simple 3x3 symmetric eigenvalue sign classification helper.
// Returns: +1 valley-like (all non-negative major), -1 ridge-like, 0 mixed/saddle.
// Full eigensolve is TODO; this uses trace+det heuristics + diagonal signs.
// For MVP we expose this so predicate can optionally fill FeatureElement::type.
// ---------------------------------------------------------------------------
template <typename T>
inline int classify_hessian_ridge_valley(T Hxx,T Hyy,T Hzz,T Hxy,T Hxz,T Hyz)
{
    // Trace and cheap sign checks
    T tr = Hxx+Hyy+Hzz;
    // Determinant (for sign)
    T det = Hxx*(Hyy*Hzz - Hyz*Hyz) - Hxy*(Hxy*Hzz - Hyz*Hxz) + Hxz*(Hxy*Hyz - Hyy*Hxz);
    // If trace strongly negative and det negative-ish -> ridge; positive -> valley
    // This is a placeholder — full Jacobi eigensolve should replace it.
    if (tr < T(0) && Hxx < T(0) && Hyy < T(0)) return -1; // ridge-like
    if (tr > T(0) && Hxx > T(0) && Hyy > T(0)) return  1; // valley-like
    if (tr < T(0)) return -1;
    if (tr > T(0)) return  1;
    return 0;
}

} // namespace ftk2
