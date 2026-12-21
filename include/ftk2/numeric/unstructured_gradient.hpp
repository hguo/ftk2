#pragma once

#include <ftk2/core/mesh.hpp>
#include <ndarray/ndarray.hh>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <algorithm>

namespace ftk2 {

// ---------------------------------------------------------------------------
// Unstructured gradient via weighted least-squares (Green-Gauss / L2 fit)
// Works on any Mesh type (UnstructuredSimplicialMesh, ExtrudedSimplicialMesh,
// RegularSimplicialMesh).  Scalar data layout: 1-D array indexed by vertex id
// (the same layout the unstructured/extruded CPU engine expects).  For
// ExtrudedSimplicialMesh the gradient is computed per timestep layer and the
// caller should invoke per-layer if needed; this function treats the mesh as
// a flat vertex set and fits over the spatial 1-ring only.
//
// Each output component grad_c[v] is the L2 least-squares fit of a linear
// function s(x) = s0 + g·(x - x0) over the 1-ring of v, solved via the
// 3x3 normal equations (A^T A) g = A^T b.  This is exact for linear fields
// and recovers central differences on regular grids up to numerical error.
//
// Output: grad[spatial_dim][n_verts] — one ndarray per gradient component.
// ---------------------------------------------------------------------------
template <typename T>
inline void compute_gradient_unstructured(
    const Mesh& mesh,
    const ftk::ndarray<T>& scalar,
    std::vector<ftk::ndarray<T>>& grad_components)
{
    int sdim = mesh.get_spatial_dimension();
    if (sdim < 1 || sdim > 3)
        throw std::invalid_argument("compute_gradient_unstructured: spatial_dim must be 1..3");

    uint64_t n_verts = mesh.get_num_vertices();
    if (scalar.nelem() != n_verts && scalar.nelem() != 0)
        throw std::invalid_argument(
            "compute_gradient_unstructured: scalar.nelem()=" + std::to_string(scalar.nelem()) +
            " != mesh vertices=" + std::to_string(n_verts));

    grad_components.resize(sdim);
    for (int c = 0; c < sdim; ++c) {
        grad_components[c].reshapef({(size_t)n_verts});
        grad_components[c].fill(T(0));
    }

    if (n_verts == 0 || scalar.nelem() == 0) return;

    for (uint64_t vid = 0; vid < n_verts; ++vid) {
        std::vector<uint64_t> neighbours;

        Simplex vtx;
        vtx.dimension = 0;
        vtx.vertices[0] = vid;

        mesh.cofaces(vtx, [&](const Simplex& edge) {
            for (int k = 0; k <= edge.dimension; ++k) {
                uint64_t nb = edge.vertices[k];
                if (nb != vid) neighbours.push_back(nb);
            }
        });

        std::sort(neighbours.begin(), neighbours.end());
        neighbours.erase(std::unique(neighbours.begin(), neighbours.end()), neighbours.end());

        if ((int)neighbours.size() < sdim) continue;

        std::vector<double> x0 = mesh.get_vertex_coordinates(vid);
        T s0 = scalar[vid];

        double AtA[3][3] = {};
        double Atb[3] = {};

        for (uint64_t nb : neighbours) {
            std::vector<double> xk = mesh.get_vertex_coordinates(nb);
            T sk = scalar[nb];
            double dx[3] = {0, 0, 0};
            for (int d = 0; d < sdim; ++d) dx[d] = xk[d] - x0[d];
            double ds = static_cast<double>(sk - s0);

            for (int r = 0; r < sdim; ++r) {
                for (int c = 0; c < sdim; ++c)
                    AtA[r][c] += dx[r] * dx[c];
                Atb[r] += dx[r] * ds;
            }
        }

        double g[3] = {0, 0, 0};
        if (sdim == 1) {
            if (std::abs(AtA[0][0]) > 1e-14)
                g[0] = Atb[0] / AtA[0][0];
        } else if (sdim == 2) {
            double det = AtA[0][0]*AtA[1][1] - AtA[0][1]*AtA[1][0];
            if (std::abs(det) > 1e-14) {
                g[0] = ( AtA[1][1]*Atb[0] - AtA[0][1]*Atb[1]) / det;
                g[1] = (-AtA[1][0]*Atb[0] + AtA[0][0]*Atb[1]) / det;
            }
        } else {
            double det = AtA[0][0]*(AtA[1][1]*AtA[2][2] - AtA[1][2]*AtA[2][1])
                       - AtA[0][1]*(AtA[1][0]*AtA[2][2] - AtA[1][2]*AtA[2][0])
                       + AtA[0][2]*(AtA[1][0]*AtA[2][1] - AtA[1][1]*AtA[2][0]);
            if (std::abs(det) > 1e-14) {
                double inv[3][3];
                inv[0][0] =  (AtA[1][1]*AtA[2][2] - AtA[1][2]*AtA[2][1]) / det;
                inv[0][1] = -(AtA[0][1]*AtA[2][2] - AtA[0][2]*AtA[2][1]) / det;
                inv[0][2] =  (AtA[0][1]*AtA[1][2] - AtA[0][2]*AtA[1][1]) / det;
                inv[1][0] = -(AtA[1][0]*AtA[2][2] - AtA[1][2]*AtA[2][0]) / det;
                inv[1][1] =  (AtA[0][0]*AtA[2][2] - AtA[0][2]*AtA[2][0]) / det;
                inv[1][2] = -(AtA[0][0]*AtA[1][2] - AtA[0][2]*AtA[1][0]) / det;
                inv[2][0] =  (AtA[1][0]*AtA[2][1] - AtA[1][1]*AtA[2][0]) / det;
                inv[2][1] = -(AtA[0][0]*AtA[2][1] - AtA[0][1]*AtA[2][0]) / det;
                inv[2][2] =  (AtA[0][0]*AtA[1][1] - AtA[0][1]*AtA[1][0]) / det;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        g[r] += inv[r][c] * Atb[c];
            }
        }

        for (int d = 0; d < sdim; ++d)
            grad_components[d][vid] = static_cast<T>(g[d]);
    }
}

// Convenience wrapper: stacked [spatial_dim, n_verts] output
template <typename T>
inline ftk::ndarray<T> compute_gradient_unstructured_stacked(
    const Mesh& mesh,
    const ftk::ndarray<T>& scalar)
{
    std::vector<ftk::ndarray<T>> comps;
    compute_gradient_unstructured(mesh, scalar, comps);
    if (comps.empty()) return ftk::ndarray<T>();
    int sdim = (int)comps.size();
    uint64_t n = comps[0].nelem();
    ftk::ndarray<T> out;
    out.reshapef({(size_t)sdim, (size_t)n});
    for (int c = 0; c < sdim; ++c)
        for (uint64_t i = 0; i < n; ++i)
            out.f(c, i) = comps[c][i];
    return out;
}

} // namespace ftk2
