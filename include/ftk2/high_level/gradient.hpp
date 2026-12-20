#pragma once

#include <ndarray/ndarray.hh>
#include <vector>
#include <stdexcept>
#include <string>

namespace ftk2 {

// ============================================================================
// 2D gradient: scalar -> vector [2, nx, ny, nt]
// Handles scalar shapes:
//   [nx, ny, nt]      nd=3
//   [1, nx, ny, nt]   nd=4 (multi-component with leading 1)
// ============================================================================
template <typename T>
inline ftk::ndarray<T> compute_gradient_2d(
    const ftk::ndarray<T>& scalar,
    const std::vector<double>& spacing = {1.0, 1.0})
{
    int nd = scalar.nd();
    size_t nx, ny, nt;
    bool has_leading_one = false;

    if (nd == 3) {
        nx = scalar.dimf(0);
        ny = scalar.dimf(1);
        nt = scalar.dimf(2);
    } else if (nd == 4) {
        if (scalar.dimf(0) != 1) {
            throw std::invalid_argument(
                "compute_gradient_2d: for nd=4, dimf(0) must be 1 (got " +
                std::to_string(scalar.dimf(0)) + ")");
        }
        has_leading_one = true;
        nx = scalar.dimf(1);
        ny = scalar.dimf(2);
        nt = scalar.dimf(3);
    } else {
        throw std::invalid_argument(
            "compute_gradient_2d: scalar must be nd=3 [nx,ny,nt] or nd=4 [1,nx,ny,nt], got nd=" +
            std::to_string(nd));
    }

    double dx = spacing.size() > 0 ? spacing[0] : 1.0;
    double dy = spacing.size() > 1 ? spacing[1] : 1.0;
    if (dx == 0.0) dx = 1.0;
    if (dy == 0.0) dy = 1.0;

    ftk::ndarray<T> grad;
    grad.reshapef(2, nx, ny, nt);

    // Helper to fetch scalar value at (x,y,t) handling leading component
    auto get_s = [&](size_t x, size_t y, size_t t) -> T {
        if (has_leading_one) return scalar.f(0, x, y, t);
        else return scalar.f(x, y, t);
    };

    for (size_t t = 0; t < nt; ++t) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                T gx, gy;

                // d/dx
                if (nx == 1) {
                    gx = T(0);
                } else if (x == 0) {
                    gx = (get_s(1, y, t) - get_s(0, y, t)) / T(dx);
                } else if (x == nx - 1) {
                    gx = (get_s(nx - 1, y, t) - get_s(nx - 2, y, t)) / T(dx);
                } else {
                    gx = (get_s(x + 1, y, t) - get_s(x - 1, y, t)) / T(2.0 * dx);
                }

                // d/dy
                if (ny == 1) {
                    gy = T(0);
                } else if (y == 0) {
                    gy = (get_s(x, 1, t) - get_s(x, 0, t)) / T(dy);
                } else if (y == ny - 1) {
                    gy = (get_s(x, ny - 1, t) - get_s(x, ny - 2, t)) / T(dy);
                } else {
                    gy = (get_s(x, y + 1, t) - get_s(x, y - 1, t)) / T(2.0 * dy);
                }

                grad.f(0, x, y, t) = gx;
                grad.f(1, x, y, t) = gy;
            }
        }
    }

    return grad;
}

// ============================================================================
// 3D gradient: scalar -> vector [3, nx, ny, nz, nt]
// Handles scalar shapes:
//   [nx, ny, nz, nt]      nd=4
//   [1, nx, ny, nz, nt]   nd=5 (multi-component with leading 1)
// ============================================================================
template <typename T>
inline ftk::ndarray<T> compute_gradient_3d(
    const ftk::ndarray<T>& scalar,
    const std::vector<double>& spacing = {1.0, 1.0, 1.0})
{
    int nd = scalar.nd();
    size_t nx, ny, nz, nt;
    bool has_leading_one = false;

    if (nd == 4) {
        nx = scalar.dimf(0);
        ny = scalar.dimf(1);
        nz = scalar.dimf(2);
        nt = scalar.dimf(3);
    } else if (nd == 5) {
        if (scalar.dimf(0) != 1) {
            throw std::invalid_argument(
                "compute_gradient_3d: for nd=5, dimf(0) must be 1 (got " +
                std::to_string(scalar.dimf(0)) + ")");
        }
        has_leading_one = true;
        nx = scalar.dimf(1);
        ny = scalar.dimf(2);
        nz = scalar.dimf(3);
        nt = scalar.dimf(4);
    } else {
        throw std::invalid_argument(
            "compute_gradient_3d: scalar must be nd=4 [nx,ny,nz,nt] or nd=5 [1,nx,ny,nz,nt], got nd=" +
            std::to_string(nd));
    }

    double dx = spacing.size() > 0 ? spacing[0] : 1.0;
    double dy = spacing.size() > 1 ? spacing[1] : 1.0;
    double dz = spacing.size() > 2 ? spacing[2] : 1.0;
    if (dx == 0.0) dx = 1.0;
    if (dy == 0.0) dy = 1.0;
    if (dz == 0.0) dz = 1.0;

    ftk::ndarray<T> grad;
    grad.reshapef(3, nx, ny, nz, nt);

    auto get_s = [&](size_t x, size_t y, size_t z, size_t t) -> T {
        if (has_leading_one) return scalar.f(0, x, y, z, t);
        else return scalar.f(x, y, z, t);
    };

    for (size_t t = 0; t < nt; ++t) {
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                for (size_t x = 0; x < nx; ++x) {
                    T gx, gy, gz;

                    if (nx == 1) gx = T(0);
                    else if (x == 0) gx = (get_s(1, y, z, t) - get_s(0, y, z, t)) / T(dx);
                    else if (x == nx - 1) gx = (get_s(nx - 1, y, z, t) - get_s(nx - 2, y, z, t)) / T(dx);
                    else gx = (get_s(x + 1, y, z, t) - get_s(x - 1, y, z, t)) / T(2.0 * dx);

                    if (ny == 1) gy = T(0);
                    else if (y == 0) gy = (get_s(x, 1, z, t) - get_s(x, 0, z, t)) / T(dy);
                    else if (y == ny - 1) gy = (get_s(x, ny - 1, z, t) - get_s(x, ny - 2, z, t)) / T(dy);
                    else gy = (get_s(x, y + 1, z, t) - get_s(x, y - 1, z, t)) / T(2.0 * dy);

                    if (nz == 1) gz = T(0);
                    else if (z == 0) gz = (get_s(x, y, 1, t) - get_s(x, y, 0, t)) / T(dz);
                    else if (z == nz - 1) gz = (get_s(x, y, nz - 1, t) - get_s(x, y, nz - 2, t)) / T(dz);
                    else gz = (get_s(x, y, z + 1, t) - get_s(x, y, z - 1, t)) / T(2.0 * dz);

                    grad.f(0, x, y, z, t) = gx;
                    grad.f(1, x, y, z, t) = gy;
                    grad.f(2, x, y, z, t) = gz;
                }
            }
        }
    }

    return grad;
}

// ============================================================================
// Generic dispatcher: auto-detect 2D vs 3D from scalar nd and dimf(0)
// ============================================================================
template <typename T>
inline ftk::ndarray<T> compute_gradient(
    const ftk::ndarray<T>& scalar,
    const std::vector<double>& spacing = {1.0, 1.0, 1.0})
{
    int nd = scalar.nd();

    // Detect whether scalar has leading component of 1
    bool has_leading_one = false;
    if (nd >= 4 && scalar.dimf(0) == 1) {
        has_leading_one = true;
    }

    // Effective spatial dims = nd - 1 (without leading) or nd - 2 (with leading)
    // minus 1 for time dimension
    int spatial_dims;
    if (has_leading_one) spatial_dims = nd - 2;
    else spatial_dims = nd - 1;

    if (spatial_dims == 2) {
        return compute_gradient_2d(scalar, spacing);
    } else if (spatial_dims == 3) {
        return compute_gradient_3d(scalar, spacing);
    } else {
        throw std::invalid_argument(
            "compute_gradient: cannot determine spatial dimension (got spatial_dims=" +
            std::to_string(spatial_dims) + ", nd=" + std::to_string(nd) + ")");
    }
}

} // namespace ftk2
