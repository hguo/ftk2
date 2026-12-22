#include <ftk2/numeric/unstructured_gradient_cuda.hpp>

#if FTK_HAVE_CUDA && defined(__CUDACC__)

#include <cuda_runtime.h>
#include <iostream>
#include <algorithm>
#include <cmath>

namespace ftk2 {
namespace detail {

// ---------------------------------------------------------------------------
// CUDA kernel: one thread per vertex of an unstructured simplicial mesh.
// Mirrors the CPU reference (compute_gradient_unstructured) exactly:
//   1. Read the vertex's CSR neighbour range (built exactly on the host from
//      cofaces, an integer/topological operation).
//   2. Accumulate the 3x3 (or 2x2 / 1x1) normal equations AtA g = Atb.
//   3. Solve by explicit inverse (exact for linear fields).
//   4. Write the gradient components.
// Floating point is used only in the least-squares solve, which is permitted.
// ---------------------------------------------------------------------------
__global__ void compute_gradient_unstructured_cuda_kernel(
    UnstructuredGradientDeviceData data,
    double* grad_out)
{
    uint64_t v = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (v >= data.n_verts) return;

    int sdim = data.spatial_dim;
    const uint64_t start = data.row_offsets[v];
    const uint64_t end = data.row_offsets[v + 1];
    uint64_t count = end - start;
    if (count < (uint64_t)sdim) return; // not enough neighbours -> gradient = 0

    // Vertex coordinates and scalar value.
    double x0[3] = {0.0, 0.0, 0.0};
    for (int d = 0; d < sdim; ++d)
        x0[d] = data.coords[(size_t)v * (size_t)sdim + (size_t)d];
    double s0 = data.scalar[v];

    double AtA[3][3] = {{0.0, 0.0, 0.0},
                        {0.0, 0.0, 0.0},
                        {0.0, 0.0, 0.0}};
    double Atb[3] = {0.0, 0.0, 0.0};

    for (uint64_t i = start; i < end; ++i) {
        uint64_t nb = data.neighbours[i];
        double xk[3] = {0.0, 0.0, 0.0};
        for (int d = 0; d < sdim; ++d)
            xk[d] = data.coords[(size_t)nb * (size_t)sdim + (size_t)d];
        double sk = data.scalar[nb];

        double dx[3];
        double ds = sk - s0;
        for (int d = 0; d < sdim; ++d) dx[d] = xk[d] - x0[d];

        for (int r = 0; r < sdim; ++r) {
            for (int c = 0; c < sdim; ++c)
                AtA[r][c] += dx[r] * dx[c];
            Atb[r] += dx[r] * ds;
        }
    }

    double g[3] = {0.0, 0.0, 0.0};

    if (sdim == 1) {
        if (std::abs(AtA[0][0]) > 1e-14)
            g[0] = Atb[0] / AtA[0][0];
    } else if (sdim == 2) {
        double det = AtA[0][0] * AtA[1][1] - AtA[0][1] * AtA[1][0];
        if (std::abs(det) > 1e-14) {
            g[0] = (AtA[1][1] * Atb[0] - AtA[0][1] * Atb[1]) / det;
            g[1] = (-AtA[1][0] * Atb[0] + AtA[0][0] * Atb[1]) / det;
        }
    } else { // sdim == 3
        double det = AtA[0][0] * (AtA[1][1] * AtA[2][2] - AtA[1][2] * AtA[2][1])
                   - AtA[0][1] * (AtA[1][0] * AtA[2][2] - AtA[1][2] * AtA[2][0])
                   + AtA[0][2] * (AtA[1][0] * AtA[2][1] - AtA[1][1] * AtA[2][0]);
        if (std::abs(det) > 1e-14) {
            double inv[3][3];
            inv[0][0] = (AtA[1][1] * AtA[2][2] - AtA[1][2] * AtA[2][1]) / det;
            inv[0][1] = -(AtA[0][1] * AtA[2][2] - AtA[0][2] * AtA[2][1]) / det;
            inv[0][2] = (AtA[0][1] * AtA[1][2] - AtA[0][2] * AtA[1][1]) / det;
            inv[1][0] = -(AtA[1][0] * AtA[2][2] - AtA[1][2] * AtA[2][0]) / det;
            inv[1][1] = (AtA[0][0] * AtA[2][2] - AtA[0][2] * AtA[2][0]) / det;
            inv[1][2] = -(AtA[0][0] * AtA[1][2] - AtA[0][2] * AtA[1][0]) / det;
            inv[2][0] = (AtA[1][0] * AtA[2][1] - AtA[1][1] * AtA[2][0]) / det;
            inv[2][1] = -(AtA[0][0] * AtA[2][1] - AtA[0][1] * AtA[2][0]) / det;
            inv[2][2] = (AtA[0][0] * AtA[1][1] - AtA[0][1] * AtA[1][0]) / det;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    g[r] += inv[r][c] * Atb[c];
        }
    }

    for (int d = 0; d < sdim; ++d)
        grad_out[(size_t)d * (size_t)data.n_verts + (size_t)v] = g[d];
}

// ---------------------------------------------------------------------------
// Host launcher: build the CSR neighbour list exactly on the host (integer
// topology via mesh.cofaces), upload coords/scalar/CSR to the device, launch
// one thread per vertex, and copy the gradients back.
// ---------------------------------------------------------------------------
void compute_gradient_unstructured_cuda_double(
    const Mesh& mesh,
    const ftk::ndarray<double>& scalar,
    std::vector<ftk::ndarray<double>>& grad_components)
{
    int sdim = mesh.get_spatial_dimension();
    if (sdim < 1 || sdim > 3)
        throw std::invalid_argument(
            "compute_gradient_unstructured_cuda_double: spatial_dim must be 1..3");

    uint64_t n_verts = mesh.get_num_vertices();
    if (scalar.nelem() != n_verts && scalar.nelem() != 0)
        throw std::invalid_argument(
            "compute_gradient_unstructured_cuda_double: scalar.nelem()=" +
            std::to_string(scalar.nelem()) + " != mesh vertices=" +
            std::to_string(n_verts));

    grad_components.resize(sdim);
    for (int c = 0; c < sdim; ++c) {
        grad_components[c].reshapef({(size_t)n_verts});
        grad_components[c].fill(0.0);
    }

    if (n_verts == 0 || scalar.nelem() == 0) return;

    // ---- Build CSR neighbour lists on the host (exact, integer topology) ----
    std::vector<uint64_t> counts(n_verts, 0);
    std::vector<uint64_t> neighbours;
    neighbours.reserve(n_verts * 8);

    for (uint64_t v = 0; v < n_verts; ++v) {
        std::vector<uint64_t> nb;
        Simplex vtx;
        vtx.dimension = 0;
        vtx.vertices[0] = v;
        mesh.cofaces(vtx, [&](const Simplex& edge) {
            for (int k = 0; k <= edge.dimension; ++k) {
                uint64_t w = edge.vertices[k];
                if (w != v) nb.push_back(w);
            }
        });
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
        counts[v] = (uint64_t)nb.size();
        neighbours.insert(neighbours.end(), nb.begin(), nb.end());
    }

    std::vector<uint64_t> row_offsets(n_verts + 1, 0);
    for (uint64_t v = 0; v < n_verts; ++v)
        row_offsets[v + 1] = row_offsets[v] + counts[v];

    // ---- Flat coordinate array (double, [n_verts * spatial_dim]) ----
    std::vector<double> h_coords((size_t)n_verts * (size_t)sdim, 0.0);
    for (uint64_t v = 0; v < n_verts; ++v) {
        auto c = mesh.get_vertex_coordinates(v);
        for (int d = 0; d < sdim; ++d)
            h_coords[(size_t)v * (size_t)sdim + (size_t)d] = c[d];
    }

    std::vector<double> h_scalar(n_verts, 0.0);
    for (uint64_t v = 0; v < n_verts; ++v)
        h_scalar[v] = scalar[v];

    // ---- Device allocation and upload ----
    double* d_coords = nullptr;
    double* d_scalar = nullptr;
    double* d_grad = nullptr;
    uint64_t* d_row_offsets = nullptr;
    uint64_t* d_neighbours = nullptr;

    cudaMalloc((void**)&d_coords, h_coords.size() * sizeof(double));
    cudaMalloc((void**)&d_scalar, h_scalar.size() * sizeof(double));
    cudaMalloc((void**)&d_row_offsets, row_offsets.size() * sizeof(uint64_t));
    cudaMalloc((void**)&d_neighbours, neighbours.size() * sizeof(uint64_t));
    cudaMalloc((void**)&d_grad, (size_t)sdim * (size_t)n_verts * sizeof(double));

    cudaMemcpy(d_coords, h_coords.data(), h_coords.size() * sizeof(double),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_scalar, h_scalar.data(), h_scalar.size() * sizeof(double),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_offsets, row_offsets.data(), row_offsets.size() * sizeof(uint64_t),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_neighbours, neighbours.data(), neighbours.size() * sizeof(uint64_t),
               cudaMemcpyHostToDevice);

    UnstructuredGradientDeviceData d_data;
    d_data.coords = d_coords;
    d_data.scalar = d_scalar;
    d_data.row_offsets = d_row_offsets;
    d_data.neighbours = d_neighbours;
    d_data.spatial_dim = sdim;
    d_data.n_verts = n_verts;

    // ---- Launch one thread per vertex ----
    const uint64_t block = 256;
    uint64_t grid = (n_verts + block - 1) / block;
    compute_gradient_unstructured_cuda_kernel<<<grid, block>>>(d_data, d_grad);
    cudaDeviceSynchronize();

    // ---- Download gradients ----
    std::vector<double> h_grad((size_t)sdim * (size_t)n_verts, 0.0);
    cudaMemcpy(h_grad.data(), d_grad,
               (size_t)sdim * (size_t)n_verts * sizeof(double),
               cudaMemcpyDeviceToHost);

    for (int c = 0; c < sdim; ++c) {
        for (uint64_t v = 0; v < n_verts; ++v)
            grad_components[c][v] = h_grad[(size_t)c * (size_t)n_verts + (size_t)v];
    }

    cudaFree(d_coords);
    cudaFree(d_scalar);
    cudaFree(d_row_offsets);
    cudaFree(d_neighbours);
    cudaFree(d_grad);
}

} // namespace detail
} // namespace ftk2

#endif // FTK_HAVE_CUDA && defined(__CUDACC__)
