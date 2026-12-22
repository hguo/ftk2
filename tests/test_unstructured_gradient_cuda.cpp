#include <ftk2/core/mesh.hpp>
#include <ftk2/core/unstructured_mesh.hpp>
#include <ftk2/numeric/unstructured_gradient.hpp>
#include <ftk2/numeric/unstructured_gradient_cuda.hpp>
#include <ndarray/ndarray.hh>
#include <iostream>
#include <cmath>
#include <vector>
#include <map>

using namespace ftk2;

static int total_tests = 0;
static int passed_tests = 0;
static int failed_tests = 0;

#define ASSERT_TRUE(cond) do{ ++total_tests; if(cond) ++passed_tests; else { ++failed_tests; std::cerr<<"FAILED: "<<#cond<<" at "<<__FILE__<<":"<<__LINE__<<std::endl; }}while(0)
#define ASSERT_NEAR(a,b,tol) do{ ++total_tests; double _a=(double)(a), _b=(double)(b); if(std::abs(_a-_b) <= (tol)) ++passed_tests; else { ++failed_tests; std::cerr<<"FAILED: |"<<#a<<"-"<<#b<<"|="<<std::abs(_a-_b)<<" > "<<(tol)<<" ("<<_a<<" vs "<<_b<<") at "<<__FILE__<<":"<<__LINE__<<std::endl; }}while(0)
#define ASSERT_EQ(a,b) do{ ++total_tests; if((a)==(b)) ++passed_tests; else { ++failed_tests; std::cerr<<"FAILED: "<<#a<<"=="<<#b<<" got "<<(a)<<" vs "<<(b)<<" at "<<__FILE__<<":"<<__LINE__<<std::endl; }}while(0)

// ---------------------------------------------------------------------------
// Helper: build a 2D unstructured mesh from a regular grid triangulation
// Grid: nx x ny vertices, cells are 2 triangles per quad.
// Coordinates: (x, y, 0) — spatial_dim=2, cell_dim=2.
// ---------------------------------------------------------------------------
static std::shared_ptr<UnstructuredSimplicialMesh>
make_unstructured_2d_grid(int nx, int ny)
{
    std::vector<double> coords;
    coords.reserve(nx * ny * 3);
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            coords.push_back((double)x);
            coords.push_back((double)y);
            coords.push_back(0.0);
        }

    std::vector<uint64_t> cells;
    for (int y = 0; y < ny - 1; ++y)
        for (int x = 0; x < nx - 1; ++x) {
            uint64_t v0 = y * nx + x;
            uint64_t v1 = y * nx + (x+1);
            uint64_t v2 = (y+1) * nx + x;
            uint64_t v3 = (y+1) * nx + (x+1);
            cells.push_back(v0); cells.push_back(v1); cells.push_back(v3);
            cells.push_back(v0); cells.push_back(v3); cells.push_back(v2);
        }

    return std::make_shared<UnstructuredSimplicialMesh>(2, 2, coords, cells);
}

// 3D unstructured: nx x ny x nz vertices, 6 tets per cube
static std::shared_ptr<UnstructuredSimplicialMesh>
make_unstructured_3d_grid(int nx, int ny, int nz)
{
    std::vector<double> coords;
    coords.reserve(nx * ny * nz * 3);
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                coords.push_back((double)x);
                coords.push_back((double)y);
                coords.push_back((double)z);
            }

    auto vid = [&](int x,int y,int z){ return (uint64_t)(z*ny*nx + y*nx + x); };
    int tet_off[6][4][3] = {
        {{0,0,0},{1,0,0},{1,1,0},{1,1,1}},
        {{0,0,0},{1,0,0},{1,0,1},{1,1,1}},
        {{0,0,0},{0,1,0},{1,1,0},{1,1,1}},
        {{0,0,0},{0,1,0},{0,1,1},{1,1,1}},
        {{0,0,0},{0,0,1},{1,0,1},{1,1,1}},
        {{0,0,0},{0,0,1},{0,1,1},{1,1,1}},
    };
    std::vector<uint64_t> cells;
    for (int z = 0; z < nz - 1; ++z)
        for (int y = 0; y < ny - 1; ++y)
            for (int x = 0; x < nx - 1; ++x)
                for (int t = 0; t < 6; ++t)
                    for (int v = 0; v < 4; ++v)
                        cells.push_back(vid(x+tet_off[t][v][0], y+tet_off[t][v][1], z+tet_off[t][v][2]));

    return std::make_shared<UnstructuredSimplicialMesh>(3, 3, coords, cells);
}

// ---------------------------------------------------------------------------
// Test: CUDA unstructured gradient linear exactness (2D)
// s(x,y) = 3*x + 2*y + 1  => grad = (3, 2)
// ---------------------------------------------------------------------------
static void test_cuda_gradient_linear_2d()
{
    std::cout << "  [cuda gradient] linear 2D (exactness)..." << std::endl;
    int nx = 8, ny = 8;
    auto mesh = make_unstructured_2d_grid(nx, ny);
    uint64_t n = mesh->get_num_vertices();

    ftk::ndarray<double> scalar;
    scalar.reshapef({(size_t)n});
    for (uint64_t i = 0; i < n; ++i) {
        auto c = mesh->get_vertex_coordinates(i);
        scalar[i] = 3.0 * c[0] + 2.0 * c[1] + 1.0;
    }

    std::vector<ftk::ndarray<double>> grad;
    compute_gradient_unstructured_cuda(*mesh, scalar, grad);

    ASSERT_EQ((int)grad.size(), 2);
    for (uint64_t i = 0; i < n; ++i) {
        ASSERT_NEAR(grad[0][i], 3.0, 1e-10);
        ASSERT_NEAR(grad[1][i], 2.0, 1e-10);
    }
}

// ---------------------------------------------------------------------------
// Test: CUDA unstructured gradient linear exactness (3D)
// s(x,y,z) = x - 2*y + 3*z  => grad = (1, -2, 3)
// ---------------------------------------------------------------------------
static void test_cuda_gradient_linear_3d()
{
    std::cout << "  [cuda gradient] linear 3D (exactness)..." << std::endl;
    int N = 6;
    auto mesh = make_unstructured_3d_grid(N, N, N);
    uint64_t n = mesh->get_num_vertices();

    ftk::ndarray<double> scalar;
    scalar.reshapef({(size_t)n});
    for (uint64_t i = 0; i < n; ++i) {
        auto c = mesh->get_vertex_coordinates(i);
        scalar[i] = c[0] - 2.0*c[1] + 3.0*c[2];
    }

    std::vector<ftk::ndarray<double>> grad;
    compute_gradient_unstructured_cuda(*mesh, scalar, grad);

    ASSERT_EQ((int)grad.size(), 3);
    for (uint64_t i = 0; i < n; ++i) {
        ASSERT_NEAR(grad[0][i],  1.0, 1e-10);
        ASSERT_NEAR(grad[1][i], -2.0, 1e-10);
        ASSERT_NEAR(grad[2][i],  3.0, 1e-10);
    }
}

// ---------------------------------------------------------------------------
// Test: CUDA stacked API parity with CPU
// ---------------------------------------------------------------------------
static void test_cuda_gradient_stacked()
{
    std::cout << "  [cuda gradient] stacked API vs CPU..." << std::endl;
    int nx = 6, ny = 6;
    auto mesh = make_unstructured_2d_grid(nx, ny);
    uint64_t n = mesh->get_num_vertices();

    ftk::ndarray<double> scalar;
    scalar.reshapef({(size_t)n});
    for (uint64_t i = 0; i < n; ++i) {
        auto c = mesh->get_vertex_coordinates(i);
        scalar[i] = c[0] + c[1];
    }

    std::vector<ftk::ndarray<double>> cuda_grad;
    compute_gradient_unstructured_cuda(*mesh, scalar, cuda_grad);

    std::vector<ftk::ndarray<double>> cpu_grad;
    compute_gradient_unstructured(*mesh, scalar, cpu_grad);

    ASSERT_EQ((int)cuda_grad.size(), (int)cpu_grad.size());
    for (uint64_t i = 0; i < n; ++i) {
        ASSERT_NEAR(cuda_grad[0][i], cpu_grad[0][i], 1e-12);
        ASSERT_NEAR(cuda_grad[1][i], cpu_grad[1][i], 1e-12);
    }
}

void test_unstructured_gradient_cuda() {
    test_cuda_gradient_linear_2d();
    test_cuda_gradient_linear_3d();
    test_cuda_gradient_stacked();
}

int main() {
    std::cout << "Running CUDA Unstructured Gradient tests..." << std::endl;
    test_unstructured_gradient_cuda();
    std::cout << "Summary: " << passed_tests << "/" << total_tests << " tests passed";
    if (failed_tests) std::cout << " (" << failed_tests << " FAILED)";
    std::cout << "." << std::endl;
    return (failed_tests == 0) ? 0 : 1;
}
