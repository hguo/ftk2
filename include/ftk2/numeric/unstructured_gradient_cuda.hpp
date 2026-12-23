#pragma once

#include <ftk2/core/mesh.hpp>
#include <ftk2/core/unstructured_mesh.hpp>
#include <ftk2/numeric/unstructured_gradient.hpp>
#include <ndarray/ndarray.hh>
#include <vector>
#include <cstdint>

#if FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif

namespace ftk2 {

// ---------------------------------------------------------------------------
// POD device-side data for the CUDA unstructured least-squares gradient kernel.
// All pointer members are device pointers (allocated by the host launcher).
// ---------------------------------------------------------------------------
struct UnstructuredGradientDeviceData {
    const double* coords;        // [n_verts * spatial_dim]  (device)
    const double* scalar;        // [n_verts]                (device)
    const uint64_t* row_offsets; // [n_verts + 1] CSR        (device)
    const uint64_t* neighbours;  // [nnz] CSR                (device)
    int spatial_dim;
    uint64_t n_verts;
};

// ---------------------------------------------------------------------------
// CUDA kernel declaration (defined in the .cu, compiled only by nvcc).
// One thread per vertex; each thread gathers its 1-ring neighbours from the
// CSR neighbour list, forms the local least-squares normal equations and
// solves the 1x1 / 2x2 / 3x3 system (exact for linear fields).
// ---------------------------------------------------------------------------
#if FTK_HAVE_CUDA && defined(__CUDACC__)
namespace detail {
__global__ void compute_gradient_unstructured_cuda_kernel(
    UnstructuredGradientDeviceData data,
    double* grad_out); // [spatial_dim * n_verts], grad_out[c*n_verts + v]
} // namespace detail
#endif

namespace detail {

// Double-precision backend. Implemented in the .cu when CUDA is available,
// otherwise falls back to the CPU implementation (see the #if !FTK_HAVE_CUDA
// block below).
void compute_gradient_unstructured_cuda_double(
    const Mesh& mesh,
    const ftk::ndarray<double>& scalar,
    std::vector<ftk::ndarray<double>>& grad_components);

} // namespace detail

// ---------------------------------------------------------------------------
// Public entry point: unstructured least-squares gradient, CUDA backend.
//
// Mirrors compute_gradient_unstructured: for each vertex, gather its 1-ring
// neighbours via cofaces, form the local least-squares system, solve, and
// write the gradient.  Topological neighbour discovery is done exactly
// (integers) on the host; floating point is only used in the least-squares
// solve itself, which is permitted by CLAUDE.md.
//
// When FTK_HAVE_CUDA is not set, this transparently falls back to the CPU
// implementation so the symbol always exists and non-CUDA builds link.
// ---------------------------------------------------------------------------
template <typename T>
inline void compute_gradient_unstructured_cuda(
    const Mesh& mesh,
    const ftk::ndarray<T>& scalar,
    std::vector<ftk::ndarray<T>>& grad_components)
{
    int sdim = mesh.get_spatial_dimension();
    if (sdim < 1 || sdim > 3)
        throw std::invalid_argument(
            "compute_gradient_unstructured_cuda: spatial_dim must be 1..3");

    uint64_t n_verts = mesh.get_num_vertices();
    if (scalar.nelem() != n_verts && scalar.nelem() != 0)
        throw std::invalid_argument(
            "compute_gradient_unstructured_cuda: scalar.nelem()=" +
            std::to_string(scalar.nelem()) + " != mesh vertices=" +
            std::to_string(n_verts));

    grad_components.resize(sdim);
    for (int c = 0; c < sdim; ++c) {
        grad_components[c].reshapef({(size_t)n_verts});
        grad_components[c].fill(T(0));
    }

    if (n_verts == 0 || scalar.nelem() == 0) return;

    // Work in double precision internally (matches the CPU reference), then
    // cast the results back to the caller's scalar type.
    ftk::ndarray<double> dbl;
    dbl.reshapef({(size_t)n_verts});
    for (uint64_t v = 0; v < n_verts; ++v)
        dbl[v] = static_cast<double>(scalar[v]);

    std::vector<ftk::ndarray<double>> dbl_comps;
    detail::compute_gradient_unstructured_cuda_double(mesh, dbl, dbl_comps);

    for (int c = 0; c < sdim; ++c) {
        for (uint64_t v = 0; v < n_verts; ++v)
            grad_components[c][v] = static_cast<T>(dbl_comps[c][v]);
    }
}

#if !FTK_HAVE_CUDA
// Non-CUDA builds: CPU fallback so the symbol always exists and links.
namespace detail {
inline void compute_gradient_unstructured_cuda_double(
    const Mesh& mesh,
    const ftk::ndarray<double>& scalar,
    std::vector<ftk::ndarray<double>>& grad_components)
{
    compute_gradient_unstructured(mesh, scalar, grad_components);
}
} // namespace detail
#endif

} // namespace ftk2
