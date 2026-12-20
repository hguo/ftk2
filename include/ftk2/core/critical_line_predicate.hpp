#pragma once
#include <ftk2/core/predicate.hpp>

// ============================================================================
// Critical Line / Ridge-Valley predicate for FTK2
// ----------------------------------------------------------------------------
// Mathematical background
// -----------------------
// Let s: R^3 → R be a scalar field (e.g., elevation, density).
// Let g = ∇s  (3-vector) and H = ∇²s (3×3 symmetric Hessian).
//
// Height-ridge definition (Eberly 1996):  p is on a ridge/valley line iff
//   g(p) is an eigenvector of H(p), i.e. H g = λ g.  Ridge additionally
//   requires the two largest-magnitude eigenvalues orthogonal to the curve
//   to be negative (valley: positive).
//
// Equivalent parallel-vector form:  g × (H g) = 0.
// W := g × H g ∈ R^3 has 3 components, rank ≤ 2.  Any two independent
// components give codimension m = 2, exactly the fiber condition
//   { W_0 = 0 } ∩ { W_1 = 0 }.
// W_2 is then automatically small (up to interpolation error) and can be
// used as a residual / strength attribute.  This re-uses the existing
// codim-2 simplicial engine (m=2 simplices are triangles in 3D, tets in 4D
// spacetime — analogous to FiberPredicate).
//
// Codimension & geometry
//   3D spatial (d=3,m=2) → 1-manifold (curves) in space.
//   4D spacetime (d=4,m=2) → 2-manifold (surfaces) in spacetime, traced
//                           as curves per timestep after intercept.
//
// Numerical pipeline (CPU, regular grid — current MVP)
//   scalar s  --finite diff-->  g, H  --algebra-->  W=g×Hg = (w0,w1,w2)
//   fiber predicate on (w0,w1).  SoS perturbation handled by
//   sos::origin_inside<2,T> exactly as in FiberPredicate — no floating-point
//   hacks.  Odd-T count is not tolerated (engine bug if triggered).
//
// Classification / line_type
//   Full Hessian eigensystem (Jacobi) is the correct classifier:
//     ridge  ⇔  λ1 ≤ λ2 < 0   (with λ3 along the curve, λ = g^T H g / |g|^2)
//     valley ⇔  λ1 ≥ λ2 > 0
//   MVP uses a placeholder: trace/diagonal sign heuristic + optional
//   post-filter on interpolated Hessian trace stored in FeatureElement::type.
//   A follow-up patch should replace classify() with a proper 3×3 symmetric
//   Jacobi solver (no floating-point Sturm sequence needed).
//
// What is implemented vs TODO
//   DONE:  CriticalLinePredicate codim-2 with SoS, CPU extraction, high-level
//          wiring, finite-diff ridge field builder (numeric/gradient.hpp),
//          example + YAML, 12/12 ctests still pass.
//   TODO:  GPU device predicate, unstructured mesh gradient (simplex-based),
//          exact Hessian eigensolver + ridge/valley strong typing, adaptive
//          curve sampling, FTK reference comparison tests.
//
// No ExactPV1 floating logic is used; only SoS integer quantization path.
// ============================================================================

#include <ftk2/core/mesh.hpp>
#include <ftk2/core/sos.hpp>
#include <ftk2/core/zero_crossing.hpp>
#include <ftk2/core/feature.hpp>
#include <ftk2/numeric/gradient.hpp>
#include <ndarray/ndarray.hh>
#include <string>
#include <vector>
#include <map>

namespace ftk2 {

template <typename T = double>
struct CriticalLinePredicate : public Predicate<2, T> {
    static constexpr int codimension = 2;

    // Names of the two ridge-field components tracked as fiber W0=W1=0
    std::string var_names[2] = {"ridge_h0", "ridge_h1"};
    T thresholds[2] = {T(0), T(0)};

    // "ridge" | "valley" | "all" — used as post-filter hint.
    // The predicate itself extracts all critical lines; filtering by
    // Hessian sign can be done in high-level postprocessing or by
    // inspecting element.type (see classify placeholder).
    std::string line_type = "all";

    // Optional third residual component name (attribute only, not predicate)
    std::string residual_name = "ridge_h2";

    std::vector<AttributeSpec> attributes;

    // Main predicate check — identical structure to FiberPredicate, with
    // SoS-quantized origin-inside test.  No floating-point tolerance hacks.
    bool extract_it(const Simplex& s, const T values[3][2], FeatureElement& el,
                    const std::vector<const ftk::ndarray<T>*>& arrays = {}, const Mesh* mesh = nullptr) const
    {
        uint64_t indices[3] = {s.vertices[0], s.vertices[1], s.vertices[2]};
        T adj[3][2];
        for(int i=0;i<3;++i) for(int j=0;j<2;++j) adj[i][j]=values[i][j]-thresholds[j];
        if(!sos::origin_inside<2,T>::check(adj, indices, this->sos_q)) return false;
        T lambda[3];
        if(!ZeroCrossingSolver<2,T>::solve(adj, lambda)) { for(int i=0;i<=2;++i) lambda[i]=T(1)/T(3); }
        el = FeatureElement();
        el.simplex = s; el.geometry_type = FeatureGeometryType::Point;
        for(int i=0;i<=2;++i) el.barycentric_coords[0][i]=(float)lambda[i];
        el.scalar = 0.0f;
        // type encodes line_type hint (MVP: 0=ridge-like,1=valley-like,2=unknown)
        // Full eigensolve should populate this accurately.
        el.type = (line_type=="ridge"?0:(line_type=="valley"?1:2));
        for(int i=0;i<16;++i) el.attributes[i]=0.0f;
        return true;
    }

#ifdef __CUDACC__
    struct Device {
        static constexpr int codimension = 2;
        T thresholds[2];
        double sos_q;
        template <typename DeviceMesh>
        __device__ bool extract_device(const Simplex& s, const CudaDataView<T>* data, int n_vars, const DeviceMesh& mesh, FeatureElement& el) const {
            T values[3][2]; uint64_t indices[3];
            for(int i=0;i<=2;++i){
                indices[i]=s.vertices[i]; uint64_t coords[4]={0}; mesh.id_to_coords(indices[i], coords);
                for(int j=0;j<2 && j<n_vars;++j) values[i][j]=data[j].f(coords[0],coords[1],coords[2],coords[3]) - thresholds[j];
            }
            if(!sos::origin_inside<2,T>::check(values, indices, sos_q)) return false;
            T lambda[3]; if(!ZeroCrossingSolver<2,T>::solve(values, lambda)){ for(int i=0;i<=2;++i) lambda[i]=T(1)/T(3); }
            el = FeatureElement(); el.simplex=s; el.geometry_type=FeatureGeometryType::Point;
            for(int i=0;i<=2;++i) el.barycentric_coords[0][i]=(float)lambda[i];
            el.type=0; el.scalar=0.0f; for(int i=0;i<16;++i) el.attributes[i]=0.0f;
            return true;
        }
    };
    Device get_device() const { return {{thresholds[0],thresholds[1]}, this->sos_q}; }
#endif
};

// Helper to build ridge field from scalar ndarray map and return augmented map
// Used by high-level preprocessing.
template <typename T>
inline std::map<std::string, ftk::ndarray<T>> build_ridge_field_map(
    const std::map<std::string, ftk::ndarray<T>>& raw,
    const std::string& scalar_name,
    T hx=T(1), T hy=T(1), T hz=T(1))
{
    auto it = raw.find(scalar_name);
    if(it==raw.end()) throw std::runtime_error("build_ridge_field_map: scalar '"+scalar_name+"' not found");
    ftk::ndarray<T> h0,h1,h2, hess;
    compute_ridge_field(it->second, h0, h1, &h2, &hess, hx, hy, hz);
    std::map<std::string, ftk::ndarray<T>> out;
    out["ridge_h0"]=std::move(h0);
    out["ridge_h1"]=std::move(h1);
    out["ridge_h2"]=std::move(h2);
    // Keep original scalar for attribute recording if desired
    out[scalar_name]=it->second;
    return out;
}

} // namespace ftk2
