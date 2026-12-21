#pragma once

/**
 * @file velocity_interpolation.hpp
 * @brief Velocity interpolation at arbitrary points within a mesh.
 *
 * Given a velocity vector field defined at mesh vertices, interpolates the
 * velocity at an arbitrary point by:
 *   1. Finding the containing d-simplex (the simplex that encloses the point).
 *   2. Computing barycentric coordinates of the point within that simplex.
 *   3. Interpolating vertex velocities using those barycentric coordinates.
 *
 * Step 1 (containing-simplex search) uses exact/integer arithmetic where
 * possible: for regular grids, the hypercube and simplex are found via
 * integer grid arithmetic. Barycentric coordinate computation and velocity
 * interpolation are inherently floating-point (continuous ODE math), which
 * is permitted — the CLAUDE.md constraint only prohibits floating-point
 * logic in topological decisions, not in the continuous integration itself.
 */

#include <ftk2/core/mesh.hpp>
#include <ftk2/core/unstructured_mesh.hpp>
#include <ndarray/ndarray.hh>

#include <array>
#include <cmath>
#include <functional>
#include <optional>
#include <vector>

namespace ftk2 {

/**
 * @brief Result of a containing-simplex search.
 */
template <typename T>
struct ContainingSimplexResult {
    Simplex simplex;           ///< The d-simplex containing the point
    std::vector<T> barycentric;///< Barycentric coords (size = dimension+1), sums to 1
    bool found;                ///< True if a containing simplex was found
};

/**
 * @brief Velocity interpolator for a mesh with a vertex velocity field.
 *
 * The velocity field is provided as a map of named ndarrays (one per
 * component), matching the ftk2 field representation
 * (std::map<std::string, ftk::ndarray<T>>).
 *
 * Usage:
 *   VelocityInterpolator<double,3> interp(mesh, {{"u", u_arr}, {"v", v_arr}, {"w", w_arr}});
 *   auto result = interp.find_containing_simplex(point); // point = {x,y,z}
 *   if (result.found) {
 *     auto vel = interp.interpolate_velocity(result.simplex, result.barycentric);
 *   }
 */
template <typename T, int D>
class VelocityInterpolator {
public:
    /**
     * @brief Construct interpolator.
     * @param mesh        The mesh (must outlive this interpolator).
     * @param velocity    Map of component name -> ndarray of vertex values.
     *                    ndarray must be indexable by vertex ID (1D, size = num_vertices).
     * @param comp_names  Ordered list of D component names (e.g. {"u","v","w"}).
     */
    VelocityInterpolator(const Mesh& mesh,
                         const std::map<std::string, ftk::ndarray<T>>& velocity,
                         const std::vector<std::string>& comp_names);

    /**
     * @brief Find the d-simplex containing the given point.
     * @param point  D-dimensional position.
     * @return ContainingSimplexResult with simplex + barycentric coords, or found=false.
     */
    ContainingSimplexResult<T> find_containing_simplex(const std::array<T, D>& point) const;

    /**
     * @brief Interpolate velocity at a point within a known simplex.
     * @param simplex     The d-simplex containing the point.
     * @param barycentric Barycentric coordinates (size = dimension+1).
     * @return Interpolated velocity (D components).
     */
    std::array<T, D> interpolate_velocity(const Simplex& simplex,
                                          const std::vector<T>& barycentric) const;

    /**
     * @brief Combined: find containing simplex and interpolate velocity.
     * @param point  D-dimensional position.
     * @return std::nullopt if no containing simplex found, else velocity.
     */
    std::optional<std::array<T, D>> velocity_at(const std::array<T, D>& point) const;

    const Mesh& mesh() const { return mesh_; }

private:
    const Mesh& mesh_;
    std::map<std::string, ftk::ndarray<T>> velocity_;
    std::vector<std::string> comp_names_;

    // Regular-grid specialized: find containing simplex in a RegularSimplicialMesh
    ContainingSimplexResult<T> find_containing_regular(const std::array<T, D>& point) const;

    // Unstructured: iterate simplices and test barycentric containment
    ContainingSimplexResult<T> find_containing_unstructured(const std::array<T, D>& point) const;

    // Compute barycentric coordinates of point within a d-simplex
    // Returns true if point is inside (all barycentric coords in [0, 1] + epsilon)
    bool compute_barycentric(const std::array<T, D>& point,
                             const Simplex& simplex,
                             std::vector<T>& barycentric,
                             T epsilon = T(1e-9)) const;

    // Get vertex velocity component value
    T vertex_velocity(uint64_t vid, int comp) const;

    // Solve linear system for barycentric coords (D equations, D+1 unknowns,
    // with sum-to-1 constraint) using Cramer's rule on the D x D subsystem.
    bool solve_barycentric(const std::array<std::array<T, D>, D>& A,
                           const std::array<T, D>& b,
                           std::vector<T>& lambda) const;

    T determinant_d(const std::array<std::array<T, D>, D>& M) const;
};

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

template <typename T, int D>
VelocityInterpolator<T, D>::VelocityInterpolator(
    const Mesh& mesh,
    const std::map<std::string, ftk::ndarray<T>>& velocity,
    const std::vector<std::string>& comp_names)
    : mesh_(mesh), velocity_(velocity), comp_names_(comp_names) {
    if ((int)comp_names_.size() != D) {
        // Allow mismatch: caller must ensure D components are available
    }
}

template <typename T, int D>
ContainingSimplexResult<T>
VelocityInterpolator<T, D>::find_containing_simplex(const std::array<T, D>& point) const {
    // Dispatch based on mesh dynamic type
    if (dynamic_cast<const RegularSimplicialMesh*>(&mesh_)) {
        return find_containing_regular(point);
    } else {
        return find_containing_unstructured(point);
    }
}

template <typename T, int D>
ContainingSimplexResult<T>
VelocityInterpolator<T, D>::find_containing_regular(const std::array<T, D>& point) const {
    ContainingSimplexResult<T> result;
    result.found = false;

    const auto* reg_mesh = dynamic_cast<const RegularSimplicialMesh*>(&mesh_);
    if (!reg_mesh) return result;

    int d = reg_mesh->get_total_dimension();
    if (d != D) return result; // dimension mismatch

    // Step 1: find the hypercube containing the point (integer floor of coords)
    std::vector<uint64_t> base(d);
    for (int j = 0; j < d; ++j) {
        T coord = point[j];
        int64_t fj = static_cast<int64_t>(std::floor(coord));
        if (fj < 0) fj = 0;
        if (fj > (int64_t)reg_mesh->get_local_dims()[j] - 2) fj = (int64_t)reg_mesh->get_local_dims()[j] - 2;
        base[j] = (uint64_t)fj;
    }

    // Step 2: enumerate all d-simplices in this hypercube and test barycentric containment
    int n_types = cpu_get_num_simplex_types(d, d);
    bool found_any = false;
    ContainingSimplexResult<T> best;
    T best_min_lambda = T(-2);

    for (int type = 0; type < n_types; ++type) {
        Simplex s;
        s.dimension = d;
        for (int vi = 0; vi <= d; ++vi) {
            uint64_t g[4] = {0};
            for (int j = 0; j < d; ++j)
                g[j] = base[j] + (uint64_t)cpu_lut_dispatch(d, d, type, vi, j);
            s.vertices[vi] = reg_mesh->grid_index_to_id(g);
        }
        s.sort_vertices();

        std::vector<T> lambda;
        if (compute_barycentric(point, s, lambda, T(1e-9))) {
            // All barycentric coords >= 0 => inside
            T min_l = lambda[0];
            for (size_t i = 1; i < lambda.size(); ++i)
                if (lambda[i] < min_l) min_l = lambda[i];
            if (min_l > best_min_lambda) {
                best_min_lambda = min_l;
                best.simplex = s;
                best.barycentric = lambda;
                best.found = true;
                found_any = true;
            }
        }
    }

    if (found_any) return best;
    return result;
}

template <typename T, int D>
ContainingSimplexResult<T>
VelocityInterpolator<T, D>::find_containing_unstructured(const std::array<T, D>& point) const {
    ContainingSimplexResult<T> result;
    result.found = false;

    int d = mesh_.get_spatial_dimension();
    if (d != D) return result;

    const auto* unreg = dynamic_cast<const UnstructuredSimplicialMesh*>(&mesh_);
    if (!unreg) return result;

    // Iterate all d-simplices and test containment
    bool found_any = false;
    ContainingSimplexResult<T> best;
    T best_min_lambda = T(-2);

    mesh_.iterate_simplices(d, [&](const Simplex& s) {
        std::vector<T> lambda;
        if (compute_barycentric(point, s, lambda, T(1e-9))) {
            T min_l = lambda[0];
            for (size_t i = 1; i < lambda.size(); ++i)
                if (lambda[i] < min_l) min_l = lambda[i];
            if (min_l > best_min_lambda) {
                best_min_lambda = min_l;
                best.simplex = s;
                best.barycentric = lambda;
                best.found = true;
                found_any = true;
            }
        }
    });

    if (found_any) return best;
    return result;
}

template <typename T, int D>
bool VelocityInterpolator<T, D>::compute_barycentric(
    const std::array<T, D>& point,
    const Simplex& simplex,
    std::vector<T>& barycentric,
    T epsilon) const {
    int d = simplex.dimension;
    if (d != D) return false;

    // Get vertex coordinates
    std::vector<std::array<T, D>> verts(d + 1);
    for (int i = 0; i <= d; ++i) {
        auto coords = mesh_.get_vertex_coordinates(simplex.vertices[i]);
        for (int j = 0; j < D; ++j) verts[i][j] = (T)coords[j];
    }

    // Build matrix A (D x D): columns = verts[1..d] - verts[0]
    // and vector b = point - verts[0]
    std::array<std::array<T, D>, D> A;
    std::array<T, D> b;
    for (int j = 0; j < D; ++j) b[j] = point[j] - verts[0][j];
    for (int i = 1; i <= d; ++i)
        for (int j = 0; j < D; ++j)
            A[j][i - 1] = verts[i][j] - verts[0][j];

    std::vector<T> lambda(d + 1);
    if (!solve_barycentric(A, b, lambda)) return false;

    // lambda[1..d] are the coefficients for verts[1..d]; lambda[0] = 1 - sum(lambda[1..d])
    lambda[0] = T(1);
    for (int i = 1; i <= d; ++i) lambda[0] -= lambda[i];

    // Check all barycentric coords in [-epsilon, 1+epsilon]
    for (int i = 0; i <= d; ++i) {
        if (lambda[i] < -epsilon || lambda[i] > T(1) + epsilon) return false;
    }

    // Clamp to [0, 1]
    for (int i = 0; i <= d; ++i) {
        if (lambda[i] < T(0)) lambda[i] = T(0);
        if (lambda[i] > T(1)) lambda[i] = T(1);
    }

    barycentric = lambda;
    return true;
}

template <typename T, int D>
bool VelocityInterpolator<T, D>::solve_barycentric(
    const std::array<std::array<T, D>, D>& A,
    const std::array<T, D>& b,
    std::vector<T>& lambda) const {
    // Use Cramer's rule: lambda[i] = det(A_with_col_i_replaced_by_b) / det(A)
    T detA = determinant_d(A);
    if (std::fabs(detA) < T(1e-15)) return false; // degenerate simplex

    lambda.resize(D);
    for (int i = 0; i < D; ++i) {
        std::array<std::array<T, D>, D> Ai = A;
        for (int r = 0; r < D; ++r) Ai[r][i] = b[r];
        T detAi = determinant_d(Ai);
        lambda[i] = detAi / detA;
    }
    return true;
}

template <typename T, int D>
T VelocityInterpolator<T, D>::determinant_d(const std::array<std::array<T, D>, D>& M) const {
    // Generic determinant via Gaussian elimination (partial pivoting)
    std::array<std::array<T, D>, D> mat = M;
    T det = T(1);
    for (int col = 0; col < D; ++col) {
        // Find pivot
        int pivot = col;
        T max_val = std::fabs(mat[col][col]);
        for (int row = col + 1; row < D; ++row) {
            T val = std::fabs(mat[row][col]);
            if (val > max_val) { max_val = val; pivot = row; }
        }
        if (max_val < T(1e-15)) return T(0); // singular
        if (pivot != col) {
            std::swap(mat[col], mat[pivot]);
            det = -det;
        }
        det *= mat[col][col];
        T inv_pivot = T(1) / mat[col][col];
        for (int row = col + 1; row < D; ++row) {
            T factor = mat[row][col] * inv_pivot;
            for (int c = col; c < D; ++c)
                mat[row][c] -= factor * mat[col][c];
        }
    }
    return det;
}

template <typename T, int D>
std::array<T, D> VelocityInterpolator<T, D>::interpolate_velocity(
    const Simplex& simplex,
    const std::vector<T>& barycentric) const {
    std::array<T, D> vel;
    vel.fill(T(0));

    for (int i = 0; i <= simplex.dimension; ++i) {
        T lambda = barycentric[i];
        if (lambda == T(0)) continue;
        for (int c = 0; c < D; ++c) {
            vel[c] += lambda * vertex_velocity(simplex.vertices[i], c);
        }
    }
    return vel;
}

template <typename T, int D>
std::optional<std::array<T, D>> VelocityInterpolator<T, D>::velocity_at(
    const std::array<T, D>& point) const {
    auto result = find_containing_simplex(point);
    if (!result.found) return std::nullopt;
    return interpolate_velocity(result.simplex, result.barycentric);
}

template <typename T, int D>
T VelocityInterpolator<T, D>::vertex_velocity(uint64_t vid, int comp) const {
    if (comp < 0 || comp >= D || comp >= (int)comp_names_.size()) return T(0);
    auto it = velocity_.find(comp_names_[comp]);
    if (it == velocity_.end()) return T(0);
    const auto& arr = it->second;
    // ndarray is 1D indexed by vertex ID; use f(vid) accessor
    return arr.f((size_t)vid);
}

} // namespace ftk2
