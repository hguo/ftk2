// 2D Terrain Ridge/Valley Extraction Demo
//
// Extracts ridge and valley lines from 2D terrain elevation data using
// ExactPV 2D (gradient ∥ Hessian·gradient).
//
// Architecture: triangle-only extraction via solve_pv_tri_2d.
//   - Pre-quantized field_q for consistent integer arithmetic
//   - Each triangle yields punctures and pairs (pure __int128)
//   - Classification via signs_at_roots_i128 (pure integer)
//   - Dedup + curve tracing follows
//
// Output:
//   terrain.vti          — elevation grid (ImageData)
//   terrain_punctures.vtp — all PV puncture points (no stitching)
//   terrain_ridges.vtp   — stitched ridge/valley curves (PolyData)
//
// Usage:
//   ./ftk2_terrain_pv_demo [--grid-size N] [--input file.bin --nx NX --ny NY]

#include <ftk2/core/mesh.hpp>
#include <ftk2/numeric/parallel_vector_solver.hpp>
#include <iostream>
#include <iomanip>
#include <map>
#include <set>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <cstring>
#include <cassert>
#include <tuple>

using namespace ftk2;

// ─── Puncture / connection structs ──────────────────────────────────────────

struct Puncture2DInfo {
    uint64_t edge_v0, edge_v1;
    int root_idx;
    double lambda;
    double x, y;
    double vx, vy;
    double wx, wy;
    double lap;  // interpolated Laplacian (Hxx + Hyy) at puncture
    int type;    // 0=ridge, 1=valley, 2=pseudo-ridge, 3=pseudo-valley, -1=degenerate
};

struct Connection2D {
    int p1, p2;
    uint64_t tri_id;
};

using EdgeKey = std::pair<uint64_t, uint64_t>;

static EdgeKey make_edge_key(uint64_t a, uint64_t b) {
    return {std::min(a,b), std::max(a,b)};
}

static int approx_roots_quadratic(const double Q[3], double roots[2]) {
    int degQ = (std::abs(Q[2]) > 1e-15) ? 2 : ((std::abs(Q[1]) > 1e-15) ? 1 : 0);
    if (degQ == 0) return 0;
    if (degQ == 1) {
        roots[0] = -Q[0] / Q[1];
        return 1;
    }
    double disc = Q[1]*Q[1] - 4*Q[2]*Q[0];
    if (disc < 0) return 0;
    double sq = std::sqrt(std::max(0.0, disc));
    roots[0] = (-Q[1] - sq) / (2*Q[2]);
    roots[1] = (-Q[1] + sq) / (2*Q[2]);
    if (roots[0] > roots[1]) std::swap(roots[0], roots[1]);
    return (disc > 0) ? 2 : 1;
}

// ─── MATLAB peaks function ──────────────────────────────────────────────────

static double peaks(double x, double y) {
    return 3.0*(1-x)*(1-x)*std::exp(-x*x - (y+1)*(y+1))
         - 10.0*(x/5.0 - x*x*x - y*y*y*y*y)*std::exp(-x*x - y*y)
         - (1.0/3.0)*std::exp(-(x+1)*(x+1) - y*y);
}

// ─── Norgard-Bremer test function (Fig. 4 of LLNL-JRNL-469874) ─────────────

static double norgard_bremer(double x, double y) {
    return std::exp(-(8*(x+0.4)*(x+0.4) + 4*y*y))
         + std::exp(-8*(x-0.5)*(x-0.5) - 4*y*y)
         + std::exp(-8*x*x - 4*(y-0.77)*(y-0.77))
         + std::exp(-8*x*x - 4*(y-1.5)*(y-1.5))
         + 0.2*std::exp(-0.3*x*x*x*x - 0.3*(y-0.5)*(y-0.5));
}

// Analytical gradient, Hessian, and H·∇f for Norgard-Bremer function.
// f = Σ exp(-aᵢ(x-cxᵢ)² - bᵢ(y-cyᵢ)²) + 0.2·exp(-0.3x⁴ - 0.3(y-0.5)²)
// For each Gaussian term g = exp(-a(x-cx)² - b(y-cy)²):
//   gx = -2a(x-cx)g,  gy = -2b(y-cy)g
//   gxx = (-2a + 4a²(x-cx)²)g,  gyy = (-2b + 4b²(y-cy)²)g
//   gxy = 4ab(x-cx)(y-cy)g
// For the x⁴ term g = 0.2·exp(-0.3x⁴ - 0.3(y-0.5)²):
//   gx = 0.2·(-1.2x³)·e,  gy = 0.2·(-0.6(y-0.5))·e
//   gxx = 0.2·(-3.6x² + 1.44x⁶)·e,  gyy = 0.2·(-0.6 + 0.36(y-0.5)²)·e
//   gxy = 0.2·(1.2x³·0.6(y-0.5))·e = 0.2·0.72x³(y-0.5)·e
static void norgard_bremer_analytic(double x, double y,
    double& Vx, double& Vy, double& Wx, double& Wy, double& lap)
{
    double fx = 0, fy = 0, fxx = 0, fyy = 0, fxy = 0;

    // 4 Gaussian terms: {a, b, cx, cy}
    const double params[4][4] = {
        {8, 4, -0.4, 0},
        {8, 4, 0.5, 0},
        {8, 4, 0, 0.77},
        {8, 4, 0, 1.5}
    };
    for (int k = 0; k < 4; k++) {
        double a = params[k][0], b = params[k][1];
        double cx = params[k][2], cy = params[k][3];
        double dx = x - cx, dy = y - cy;
        double g = std::exp(-a*dx*dx - b*dy*dy);
        double gx = -2*a*dx*g;
        double gy = -2*b*dy*g;
        double gxx = (-2*a + 4*a*a*dx*dx)*g;
        double gyy = (-2*b + 4*b*b*dy*dy)*g;
        double gxy = 4*a*b*dx*dy*g;
        fx += gx; fy += gy;
        fxx += gxx; fyy += gyy; fxy += gxy;
    }

    // x⁴ term: 0.2·exp(-0.3x⁴ - 0.3(y-0.5)²)
    {
        double x2 = x*x, x3 = x2*x, x4 = x2*x2, x6 = x4*x2;
        double dy = y - 0.5;
        double e = std::exp(-0.3*x4 - 0.3*dy*dy);
        double gx = 0.2*(-1.2*x3)*e;
        double gy = 0.2*(-0.6*dy)*e;
        double gxx = 0.2*(-3.6*x2 + 1.44*x6)*e;
        double gyy = 0.2*(-0.6 + 0.36*dy*dy)*e;
        double gxy = 0.2*(0.72*x3*dy)*e;
        fx += gx; fy += gy;
        fxx += gxx; fyy += gyy; fxy += gxy;
    }

    Vx = fx; Vy = fy;
    Wx = fxx*fx + fxy*fy;
    Wy = fxy*fx + fyy*fy;
    lap = fxx + fyy;
}

// ─── Bilinear elevation interpolation ───────────────────────────────────────

static double interp_elevation(double px, double py,
                               const std::vector<double>& elevation,
                               int nx, int ny,
                               double ox, double oy, double dx, double dy)
{
    double gx = (px - ox) / dx;
    double gy = (py - oy) / dy;
    int ix = std::max(0, std::min(nx-2, (int)std::floor(gx)));
    int iy = std::max(0, std::min(ny-2, (int)std::floor(gy)));
    double fx = gx - ix, fy = gy - iy;
    return (1-fx)*(1-fy)*elevation[iy*nx + ix]
         + fx*(1-fy)*elevation[iy*nx + ix+1]
         + (1-fx)*fy*elevation[(iy+1)*nx + ix]
         + fx*fy*elevation[(iy+1)*nx + ix+1];
}

// ─── VTI writer ─────────────────────────────────────────────────────────────

static void write_vti(const std::string& filename,
                      const std::vector<double>& elevation,
                      int nx, int ny,
                      double ox, double oy, double dx, double dy)
{
    std::ofstream f(filename);
    f << std::setprecision(15);
    f << "<?xml version=\"1.0\"?>\n";
    f << "<VTKFile type=\"ImageData\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    f << "  <ImageData WholeExtent=\"0 " << (nx-1) << " 0 " << (ny-1) << " 0 0\""
      << " Origin=\"" << ox << " " << oy << " 0\""
      << " Spacing=\"" << dx << " " << dy << " 1\">\n";
    f << "    <Piece Extent=\"0 " << (nx-1) << " 0 " << (ny-1) << " 0 0\">\n";
    f << "      <PointData Scalars=\"elevation\">\n";
    f << "        <DataArray type=\"Float64\" Name=\"elevation\" format=\"ascii\">\n";
    for (int j = 0; j < ny; j++)
        for (int i = 0; i < nx; i++)
            f << "          " << elevation[j * nx + i] << "\n";
    f << "        </DataArray>\n";
    f << "      </PointData>\n";
    f << "    </Piece>\n";
    f << "  </ImageData>\n";
    f << "</VTKFile>\n";
    f.close();
    std::cout << "Wrote " << filename << " (" << nx << "x" << ny << ")\n";
}

// ─── VTP writer for puncture points ─────────────────────────────────────────

static void write_punctures_vtp(const std::string& filename,
                                const std::vector<Puncture2DInfo>& punctures,
                                const std::vector<double>& elevation,
                                int nx, int ny,
                                double ox, double oy, double dx, double dy)
{
    int np = (int)punctures.size();
    std::ofstream f(filename);
    f << std::setprecision(15);
    f << "<?xml version=\"1.0\"?>\n";
    f << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    f << "  <PolyData>\n";
    f << "    <Piece NumberOfPoints=\"" << np
      << "\" NumberOfVerts=\"1\" NumberOfLines=\"0\">\n";

    f << "      <Points>\n";
    f << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (int i = 0; i < np; i++) {
        double z = interp_elevation(punctures[i].x, punctures[i].y,
                                    elevation, nx, ny, ox, oy, dx, dy);
        f << "          " << punctures[i].x << " " << punctures[i].y << " " << z << "\n";
    }
    f << "        </DataArray>\n";
    f << "      </Points>\n";

    f << "      <Verts>\n";
    f << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
    f << "         ";
    for (int i = 0; i < np; i++) f << " " << i;
    f << "\n";
    f << "        </DataArray>\n";
    f << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
    f << "          " << np << "\n";
    f << "        </DataArray>\n";
    f << "      </Verts>\n";

    f << "      <PointData Scalars=\"elevation\">\n";
    for (const char* name : {"elevation", "lambda"}) {
        f << "        <DataArray type=\"Float64\" Name=\"" << name << "\" format=\"ascii\">\n";
        for (int i = 0; i < np; i++) {
            double val = (std::string(name) == "elevation")
                ? interp_elevation(punctures[i].x, punctures[i].y, elevation, nx, ny, ox, oy, dx, dy)
                : punctures[i].lambda;
            f << "          " << val << "\n";
        }
        f << "        </DataArray>\n";
    }
    f << "        <DataArray type=\"Float64\" Name=\"v\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (int i = 0; i < np; i++)
        f << "          " << punctures[i].vx << " " << punctures[i].vy << " 0\n";
    f << "        </DataArray>\n";
    f << "        <DataArray type=\"Float64\" Name=\"w\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (int i = 0; i < np; i++)
        f << "          " << punctures[i].wx << " " << punctures[i].wy << " 0\n";
    f << "        </DataArray>\n";
    f << "        <DataArray type=\"Float64\" Name=\"laplacian\" format=\"ascii\">\n";
    for (int i = 0; i < np; i++)
        f << "          " << punctures[i].lap << "\n";
    f << "        </DataArray>\n";
    f << "        <DataArray type=\"Int32\" Name=\"type\" format=\"ascii\">\n";
    for (int i = 0; i < np; i++)
        f << "          " << punctures[i].type << "\n";
    f << "        </DataArray>\n";
    f << "      </PointData>\n";

    f << "    </Piece>\n";
    f << "  </PolyData>\n";
    f << "</VTKFile>\n";
    f.close();
    std::cout << "Wrote " << filename << " (" << np << " points)\n";
}

// ─── VTP writer for stitched curves ─────────────────────────────────────────

static void write_curves_vtp(const std::string& filename,
                             const std::vector<std::vector<int>>& curves,
                             const std::vector<bool>& curve_closed,
                             const std::vector<Puncture2DInfo>& punctures,
                             const std::vector<double>& elevation,
                             int nx, int ny,
                             double ox, double oy, double dx, double dy)
{
    std::vector<int> pt_indices;
    for (size_t ci = 0; ci < curves.size(); ci++) {
        for (int idx : curves[ci]) pt_indices.push_back(idx);
        if (curve_closed[ci] && !curves[ci].empty())
            pt_indices.push_back(curves[ci][0]);
    }
    int total_pts = (int)pt_indices.size();

    std::ofstream f(filename);
    f << std::setprecision(15);
    f << "<?xml version=\"1.0\"?>\n";
    f << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    f << "  <PolyData>\n";
    f << "    <Piece NumberOfPoints=\"" << total_pts
      << "\" NumberOfLines=\"" << curves.size() << "\">\n";

    f << "      <Points>\n";
    f << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (int i = 0; i < total_pts; i++) {
        auto& p = punctures[pt_indices[i]];
        f << "          " << p.x << " " << p.y << " "
          << interp_elevation(p.x, p.y, elevation, nx, ny, ox, oy, dx, dy) << "\n";
    }
    f << "        </DataArray>\n";
    f << "      </Points>\n";

    f << "      <Lines>\n";
    f << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
    f << "         ";
    for (int i = 0; i < total_pts; i++) f << " " << i;
    f << "\n";
    f << "        </DataArray>\n";
    f << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
    f << "         ";
    int offset = 0;
    for (size_t ci = 0; ci < curves.size(); ci++) {
        offset += (int)curves[ci].size() + (curve_closed[ci] ? 1 : 0);
        f << " " << offset;
    }
    f << "\n";
    f << "        </DataArray>\n";
    f << "      </Lines>\n";

    f << "      <PointData Scalars=\"elevation\">\n";
    f << "        <DataArray type=\"Float64\" Name=\"elevation\" format=\"ascii\">\n";
    for (int i = 0; i < total_pts; i++) {
        auto& p = punctures[pt_indices[i]];
        f << "          " << interp_elevation(p.x, p.y, elevation, nx, ny, ox, oy, dx, dy) << "\n";
    }
    f << "        </DataArray>\n";
    f << "        <DataArray type=\"Float64\" Name=\"lambda\" format=\"ascii\">\n";
    for (int i = 0; i < total_pts; i++)
        f << "          " << punctures[pt_indices[i]].lambda << "\n";
    f << "        </DataArray>\n";
    f << "        <DataArray type=\"Float64\" Name=\"v\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (int i = 0; i < total_pts; i++) {
        auto& p = punctures[pt_indices[i]];
        f << "          " << p.vx << " " << p.vy << " 0\n";
    }
    f << "        </DataArray>\n";
    f << "        <DataArray type=\"Float64\" Name=\"w\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (int i = 0; i < total_pts; i++) {
        auto& p = punctures[pt_indices[i]];
        f << "          " << p.wx << " " << p.wy << " 0\n";
    }
    f << "        </DataArray>\n";
    f << "        <DataArray type=\"Int32\" Name=\"curve_id\" format=\"ascii\">\n";
    f << "         ";
    for (size_t ci = 0; ci < curves.size(); ci++) {
        int n = (int)curves[ci].size() + (curve_closed[ci] ? 1 : 0);
        for (int i = 0; i < n; i++) f << " " << (int)ci;
    }
    f << "\n";
    f << "        </DataArray>\n";
    f << "        <DataArray type=\"Float64\" Name=\"laplacian\" format=\"ascii\">\n";
    for (int i = 0; i < total_pts; i++)
        f << "          " << punctures[pt_indices[i]].lap << "\n";
    f << "        </DataArray>\n";
    // type: 0=ridge, 1=valley, 2=pseudo-ridge, 3=pseudo-valley, -1=degenerate
    f << "        <DataArray type=\"Int32\" Name=\"type\" format=\"ascii\">\n";
    for (int i = 0; i < total_pts; i++)
        f << "          " << punctures[pt_indices[i]].type << "\n";
    f << "        </DataArray>\n";
    f << "      </PointData>\n";

    f << "    </Piece>\n";
    f << "  </PolyData>\n";
    f << "</VTKFile>\n";
    f.close();
    std::cout << "Wrote " << filename << " (" << curves.size() << " curves, "
              << total_pts << " points)\n";
}

// ─── Gaussian derivative convolution ─────────────────────────────────────────

// Separable 2D convolution for derivative estimation.
// Precomputes 1D kernels G, G', G'' of length 2R+1 where R = ceil(3σ).
// Then applies row/column passes to compute fx, fy, fxx, fyy, fxy.

struct GaussKernels {
    int R;                      // half-width: kernel indices [-R..R]
    std::vector<double> G;      // Gaussian
    std::vector<double> Gp;     // first derivative of Gaussian
    std::vector<double> Gpp;    // second derivative of Gaussian
};

static GaussKernels make_gauss_kernels(double sigma) {
    GaussKernels k;
    k.R = (int)std::ceil(3.0 * sigma);
    if (k.R < 1) k.R = 1;
    int len = 2 * k.R + 1;
    k.G.resize(len);
    k.Gp.resize(len);
    k.Gpp.resize(len);
    double s2 = sigma * sigma;
    double sum_G = 0, sum_Gpp = 0;
    for (int i = 0; i < len; i++) {
        double x = i - k.R;
        double g = std::exp(-x * x / (2.0 * s2));
        k.G[i] = g;
        k.Gp[i] = -x / s2 * g;
        k.Gpp[i] = (x * x / (s2 * s2) - 1.0 / s2) * g;
        sum_G += g;
        sum_Gpp += k.Gpp[i];
    }
    // Normalize all kernels by Σ G so they are derivatives of the
    // normalized Gaussian (Σ G_norm = 1).  This keeps fxx, fyy, fxy
    // mutually consistent (fxy uses G'×G', fxx uses G''×G).
    for (int i = 0; i < len; i++) {
        k.G[i]   /= sum_G;
        k.Gp[i]  /= sum_G;
        k.Gpp[i] /= sum_G;
    }
    // Correct G'' DC: force Σ G'' = 0 (eliminates constant-function bias
    // from kernel truncation)
    double corr = (sum_Gpp / sum_G) / len;
    for (int i = 0; i < len; i++) k.Gpp[i] -= corr;
    return k;
}

// 1D convolution along rows: out[j][i] = Σ_k kernel[k] · in[j][i - R + k]
// Input: rows × cols, output: rows × (cols - 2R)
static std::vector<double> convolve_rows(const std::vector<double>& in,
                                         int rows, int cols,
                                         const std::vector<double>& kern, int R)
{
    int out_cols = cols - 2 * R;
    std::vector<double> out(rows * out_cols);
    for (int j = 0; j < rows; j++) {
        for (int i = 0; i < out_cols; i++) {
            double sum = 0;
            for (int k = 0; k < 2 * R + 1; k++)
                sum += kern[k] * in[j * cols + i + k];
            out[j * out_cols + i] = sum;
        }
    }
    return out;
}

// 1D convolution along columns: out[j][i] = Σ_k kernel[k] · in[j - R + k][i]
// Input: rows × cols, output: (rows - 2R) × cols
static std::vector<double> convolve_cols(const std::vector<double>& in,
                                         int rows, int cols,
                                         const std::vector<double>& kern, int R)
{
    int out_rows = rows - 2 * R;
    std::vector<double> out(out_rows * cols);
    for (int j = 0; j < out_rows; j++) {
        for (int i = 0; i < cols; i++) {
            double sum = 0;
            for (int k = 0; k < 2 * R + 1; k++)
                sum += kern[k] * in[(j + k) * cols + i];
            out[j * cols + i] = sum;
        }
    }
    return out;
}

// ─── Main ───────────────────────────────────────────────────────────────────

int main(int argc, char** argv)
{
    int N = 128;
    std::string input_file;
    std::string func_name = "peaks";
    bool use_analytic = false;
    std::string kernel_type = "central";
    double sigma = 1.0;
    int input_nx = 0, input_ny = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--grid-size") == 0 && i+1 < argc)
            N = atoi(argv[++i]);
        else if (strcmp(argv[i], "--input") == 0 && i+1 < argc)
            input_file = argv[++i];
        else if (strcmp(argv[i], "--nx") == 0 && i+1 < argc)
            input_nx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ny") == 0 && i+1 < argc)
            input_ny = atoi(argv[++i]);
        else if (strcmp(argv[i], "--function") == 0 && i+1 < argc)
            func_name = argv[++i];
        else if (strcmp(argv[i], "--analytic") == 0)
            use_analytic = true;
        else if (strcmp(argv[i], "--kernel") == 0 && i+1 < argc)
            kernel_type = argv[++i];
        else if (strcmp(argv[i], "--sigma") == 0 && i+1 < argc)
            sigma = atof(argv[++i]);
    }

    // ─── Step 1: Generate or load elevation ─────────────────────────────
    int nx, ny;
    double ox, oy, dx, dy;
    std::vector<double> elevation;

    if (!input_file.empty()) {
        assert(input_nx > 0 && input_ny > 0);
        nx = input_nx; ny = input_ny;
        elevation.resize(nx * ny);
        std::ifstream fin(input_file, std::ios::binary);
        fin.read(reinterpret_cast<char*>(elevation.data()), nx * ny * sizeof(double));
        fin.close();
        ox = 0; oy = 0; dx = 1; dy = 1;
        std::cout << "Loaded " << input_file << " (" << nx << "x" << ny << ")\n";
    } else if (func_name == "norgard") {
        // Norgard-Bremer Fig. 4: 301x401, domain [-1.5,1.5] x [-1,3]
        nx = 301; ny = 401;
        ox = -1.5; oy = -1.0;
        dx = 3.0 / (nx - 1);
        dy = 4.0 / (ny - 1);
        elevation.resize(nx * ny);
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                double x = ox + i * dx;
                double y = oy + j * dy;
                elevation[j * nx + i] = norgard_bremer(x, y);
            }
        std::cout << "Generated Norgard-Bremer terrain (" << nx << "x" << ny << ")\n";
    } else {
        nx = N; ny = N;
        ox = -3.0; oy = -3.0;
        dx = 6.0 / (N - 1);
        dy = 6.0 / (N - 1);
        elevation.resize(nx * ny);
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                double x = ox + i * dx;
                double y = oy + j * dy;
                elevation[j * nx + i] = peaks(x, y);
            }
        std::cout << "Generated peaks terrain (" << nx << "x" << ny << ")\n";
    }

    {
        double emin = elevation[0], emax = elevation[0];
        for (double e : elevation) { emin = std::min(emin, e); emax = std::max(emax, e); }
        std::cout << "  Elevation range: [" << emin << ", " << emax << "]\n";
    }

    // ─── Step 2: Compute gradient V and Hessian·gradient W ──────────────
    // With --analytic: V,W computed from analytical derivatives at ALL grid points
    // Without: finite-difference on interior grid (nx-2)×(ny-2)
    int M, My;
    int grid_offset;  // offset from elevation grid to V/W grid
    std::vector<std::array<double,2>> V_field, W_field;
    std::vector<double> laplacian;

    if (use_analytic && func_name == "norgard") {
        M = nx; My = ny;
        grid_offset = 0;
        V_field.resize(My * M);
        W_field.resize(My * M);
        laplacian.resize(My * M);
        for (int j = 0; j < My; j++) {
            for (int i = 0; i < M; i++) {
                double x = ox + i * dx;
                double y = oy + j * dy;
                double Vx, Vy, Wx, Wy, lap;
                norgard_bremer_analytic(x, y, Vx, Vy, Wx, Wy, lap);
                V_field[j * M + i] = {Vx, Vy};
                W_field[j * M + i] = {Wx, Wy};
                laplacian[j * M + i] = lap;
            }
        }
        std::cout << "V,W on " << M << "x" << My << " grid (analytical)\n";
    } else if (kernel_type == "gaussian") {
        // Smooth elevation with 2D Gaussian, then apply central differences.
        // This guarantees: (1) consistent Hessian (symmetric by construction),
        // (2) proper smoothing at scale σ, (3) same derivative stencil as
        // the central-difference branch.
        GaussKernels gk = make_gauss_kernels(sigma);
        int R = gk.R;
        assert(nx > 2*R+2 && ny > 2*R+2);
        std::cout << "Gaussian smoothing: sigma=" << sigma << ", R=" << R
                  << " (kernel width " << (2*R+1) << ")\n";

        // Separable 2D smoothing: row-G then col-G
        auto tmp = convolve_rows(elevation, ny, nx, gk.G, R);      // ny × (nx-2R)
        auto smooth = convolve_cols(tmp, ny, nx-2*R, gk.G, R);     // (ny-2R) × (nx-2R)
        int snx = nx - 2*R, sny = ny - 2*R;

        // Central differences on the smoothed grid (shrinks by 1 on each side)
        M = snx - 2; My = sny - 2;
        grid_offset = R + 1;
        V_field.resize(My * M);
        W_field.resize(My * M);
        laplacian.resize(My * M);
        for (int j = 0; j < My; j++) {
            for (int i = 0; i < M; i++) {
                int gi = i + 1, gj = j + 1;
                double fx_p = smooth[gj * snx + (gi+1)];
                double fx_m = smooth[gj * snx + (gi-1)];
                double fy_p = smooth[(gj+1) * snx + gi];
                double fy_m = smooth[(gj-1) * snx + gi];
                double f_c  = smooth[gj * snx + gi];

                double Vx = fx_p - fx_m;
                double Vy = fy_p - fy_m;
                double Hxx = fx_p - 2*f_c + fx_m;
                double Hyy = fy_p - 2*f_c + fy_m;
                double Hxy = (smooth[(gj+1)*snx + (gi+1)] - smooth[(gj+1)*snx + (gi-1)]
                            - smooth[(gj-1)*snx + (gi+1)] + smooth[(gj-1)*snx + (gi-1)]) * 0.25;
                double Wx = Hxx * Vx + Hxy * Vy;
                double Wy = Hxy * Vx + Hyy * Vy;

                V_field[j * M + i] = {Vx, Vy};
                W_field[j * M + i] = {Wx, Wy};
                laplacian[j * M + i] = Hxx + Hyy;
            }
        }
        std::cout << "V,W on " << M << "x" << My << " grid (Gaussian smoothed, sigma="
                  << sigma << ")\n";

    } else {
        M = nx - 2; My = ny - 2;
        grid_offset = 1;
        V_field.resize(My * M);
        W_field.resize(My * M);
        laplacian.resize(My * M);
        for (int j = 0; j < My; j++) {
            for (int i = 0; i < M; i++) {
                int gi = i + 1, gj = j + 1;
                double fx_p = elevation[gj * nx + (gi+1)];
                double fx_m = elevation[gj * nx + (gi-1)];
                double fy_p = elevation[(gj+1) * nx + gi];
                double fy_m = elevation[(gj-1) * nx + gi];
                double f_c  = elevation[gj * nx + gi];

                double Vx = fx_p - fx_m;
                double Vy = fy_p - fy_m;
                double Hxx = fx_p - 2*f_c + fx_m;
                double Hyy = fy_p - 2*f_c + fy_m;
                double Hxy = (elevation[(gj+1)*nx + (gi+1)] - elevation[(gj+1)*nx + (gi-1)]
                            - elevation[(gj-1)*nx + (gi+1)] + elevation[(gj-1)*nx + (gi-1)]) * 0.25;
                double Wx = Hxx * Vx + Hxy * Vy;
                double Wy = Hxy * Vx + Hyy * Vy;

                V_field[j * M + i] = {Vx, Vy};
                W_field[j * M + i] = {Wx, Wy};
                laplacian[j * M + i] = Hxx + Hyy;
            }
        }
        std::cout << "V,W on " << M << "x" << My << " interior grid (finite diff)\n";
    }

    // ─── Step 3: Triangle-only PV extraction ───────────────────────────
    // Each triangle: compute Q,P → solve_pv_tri_2d → register punctures → connect pairs
    // Classification via signs_at_roots_i128 (pure __int128, no floats in decisions)
    auto mesh = std::make_shared<RegularSimplicialMesh>(
        std::vector<uint64_t>{(uint64_t)M, (uint64_t)My}
    );

    int nv = M * My;
    std::vector<std::array<double,4>> field(nv);
    for (int k = 0; k < nv; k++)
        field[k] = {V_field[k][0], V_field[k][1], W_field[k][0], W_field[k][1]};

    // Compute max field magnitude for overflow-safe quantization
    double max_field = 0;
    for (int k = 0; k < nv; k++) {
        for (double v : {V_field[k][0], V_field[k][1], W_field[k][0], W_field[k][1]})
            max_field = std::max(max_field, std::abs(v));
    }

    // Overflow analysis for 2D solver:
    //   The 2D solver uses signs_at_roots_i128 (PRS-based) and
    //   compare_roots_i128 (also PRS-based) exclusively. Both use
    //   content_reduce_i128 before each multiplication in prem_i128,
    //   preventing __int128 overflow. eval_sign_at_root_2d (direct
    //   formula, overflow-prone) is NOT in the critical path.
    //
    //   The bottleneck is prem_i128: r[i] *= gdq where both are
    //   content-reduced.  After content reduction, coefficients are
    //   bounded by ~2^63 (since GCD removes common factors). The
    //   multiplication stays within __int128 (2^126).
    //
    //   P[k] coefficients before content reduction: products of 2
    //   quantized field values → ≤ 2 · (max_field · 2^QB)².
    //   Need: 2 · (max_field · 2^QB)² < 2^63 (fits int64_t for
    //   initial coefficients before any PRS).
    //   → log2(max_field) + QB < 31.
    //
    //   Use QB = max(QUANT_BITS, min(30, floor(30 - log2(max_field)))).
    int quant_bits_2d = QUANT_BITS;  // default from header (20)
    if (max_field > 0) {
        double log2_M = std::log2(max_field);
        int safe_qb = (int)std::floor(30.0 - log2_M);
        safe_qb = std::max(QUANT_BITS, std::min(30, safe_qb));
        if (safe_qb > QUANT_BITS) {
            quant_bits_2d = safe_qb;
            std::cout << "  Adaptive quantization: QUANT_BITS " << QUANT_BITS
                      << " → " << quant_bits_2d
                      << " (max_field=" << max_field << ")\n";
        }
    }
    int64_t quant_scale_2d = int64_t(1) << quant_bits_2d;
    auto quant_2d = [&](double x) -> int64_t {
        return static_cast<int64_t>(std::llround(x * (double)quant_scale_2d));
    };


    // Pre-quantize field values with adaptive scale
    std::vector<std::array<int64_t,4>> field_q(nv);
    for (int k = 0; k < nv; k++)
        field_q[k] = {quant_2d(V_field[k][0]), quant_2d(V_field[k][1]),
                      quant_2d(W_field[k][0]), quant_2d(W_field[k][1])};

    // Global puncture registry: (edge_v0, edge_v1, root_idx) → global index
    // For D00 (vertex punctures): (vertex_id, vertex_id, 0)
    using PuncKey = std::tuple<uint64_t, uint64_t, int>;
    std::map<PuncKey, int> punc_registry;
    std::vector<Puncture2DInfo> all_punctures;
    std::vector<Connection2D> connections;

    // Face k of triangle (v0,v1,v2): opposite vertex k
    // face 0 → det(U₁, U₂) → edge (v[1], v[2])
    // face 1 → det(U₂, U₀) → edge (v[2], v[0])
    // face 2 → det(U₀, U₁) → edge (v[0], v[1])
    static const int face_v[3][2] = {{1,2}, {2,0}, {0,1}};

    // ─── Triangle scan: detection + pairing + classification ────────
    std::map<int,int> tri_punc_hist;
    int n_tri_passthrough = 0, n_tri_edge_punc = 0, n_tri_inf_punc = 0;
    int n_tri_merge_inf = 0, n_tri_multi_interval = 0, n_tri_total = 0;

    // register_puncture: dedup via PuncKey registry, create Puncture2DInfo
    // Float coords are ONLY for VTP output — all decisions are pure integer.
    auto register_puncture = [&](uint64_t ev0, uint64_t ev1, int root_idx,
                                 const uint64_t v[3],
                                 const __int128 V128[3][2], const __int128 W128[3][2],
                                 const __int128 Pf[3], int degPf,
                                 int face_k) -> int
    {
        EdgeKey ek = make_edge_key(ev0, ev1);
        PuncKey key = {ek.first, ek.second, root_idx};
        auto it = punc_registry.find(key);
        if (it != punc_registry.end()) return it->second;

        Puncture2DInfo pinfo;
        pinfo.edge_v0 = ek.first;
        pinfo.edge_v1 = ek.second;
        pinfo.root_idx = root_idx;

        // --- Float coords for VTP output ONLY (no decisions) ---
        if (ev0 == ev1) {
            // D00 vertex puncture: position = mesh vertex
            auto coords = mesh->get_vertex_coordinates(ev0);
            pinfo.x = ox + (coords[0] + grid_offset) * dx;
            pinfo.y = oy + (coords[1] + grid_offset) * dy;
            pinfo.lambda = 0.0;
            pinfo.vx = field[ev0][0]; pinfo.vy = field[ev0][1];
            pinfo.wx = field[ev0][2]; pinfo.wy = field[ev0][3];
            pinfo.lap = laplacian[ev0];
        } else if (root_idx == -1) {
            // Cw (infinity): approximate from W field
            auto ca = mesh->get_vertex_coordinates(ev0);
            auto cb = mesh->get_vertex_coordinates(ev1);
            double Wa[2] = {field[ev0][2], field[ev0][3]};
            double Wb[2] = {field[ev1][2], field[ev1][3]};
            double t = 0.5;
            for (int c = 0; c < 2; c++) {
                double denom = Wa[c] - Wb[c];
                if (std::abs(denom) > 1e-15) { t = Wa[c] / denom; break; }
            }
            t = std::max(0.0, std::min(1.0, t));
            double mx = (1-t)*ca[0] + t*cb[0];
            double my_coord = (1-t)*ca[1] + t*cb[1];
            pinfo.x = ox + (mx + grid_offset) * dx;
            pinfo.y = oy + (my_coord + grid_offset) * dy;
            pinfo.lambda = 1e30;
            pinfo.vx = (1-t)*field[ev0][0] + t*field[ev1][0];
            pinfo.vy = (1-t)*field[ev0][1] + t*field[ev1][1];
            pinfo.wx = (1-t)*Wa[0] + t*Wb[0];
            pinfo.wy = (1-t)*Wa[1] + t*Wb[1];
            pinfo.lap = (1-t)*laplacian[ev0] + t*laplacian[ev1];
        } else {
            // Edge puncture: approximate position from float field
            auto ca = mesh->get_vertex_coordinates(ev0);
            auto cb = mesh->get_vertex_coordinates(ev1);
            double Va[2] = {field[ev0][0], field[ev0][1]};
            double Vb[2] = {field[ev1][0], field[ev1][1]};
            double Wa[2] = {field[ev0][2], field[ev0][3]};
            double Wb[2] = {field[ev1][2], field[ev1][3]};
            // Approximate lambda from float Q
            double Qd[3];
            Qd[0] = Va[0]*Vb[1] - Va[1]*Vb[0];
            Qd[2] = Wa[0]*Wb[1] - Wa[1]*Wb[0];
            Qd[1] = Va[0]*Wb[1] + Wa[0]*Vb[1] - Va[1]*Wb[0] - Wa[1]*Vb[0];
            double roots[2];
            int n_real = approx_roots_quadratic(Qd, roots);
            double lam = (root_idx < n_real) ? roots[root_idx] : 0.0;
            double U0[2] = {Va[0]+lam*Wa[0], Va[1]+lam*Wa[1]};
            double U1[2] = {Vb[0]+lam*Wb[0], Vb[1]+lam*Wb[1]};
            double t = 0.5;
            for (int c = 0; c < 2; c++) {
                double denom = U0[c] - U1[c];
                if (std::abs(denom) > 1e-15) { t = U0[c] / denom; break; }
            }
            t = std::max(0.0, std::min(1.0, t));
            double mx = (1-t)*ca[0] + t*cb[0];
            double my_coord = (1-t)*ca[1] + t*cb[1];
            pinfo.x = ox + (mx + grid_offset) * dx;
            pinfo.y = oy + (my_coord + grid_offset) * dy;
            pinfo.lambda = lam;
            pinfo.vx = (1-t)*Va[0] + t*Vb[0];
            pinfo.vy = (1-t)*Va[1] + t*Vb[1];
            pinfo.wx = (1-t)*Wa[0] + t*Wb[0];
            pinfo.wy = (1-t)*Wa[1] + t*Wb[1];
            pinfo.lap = (1-t)*laplacian[ev0] + t*laplacian[ev1];
        }

        // Ridge/valley classification (pure integer via signs_at_roots_i128)
        int type = -1;
        if (ev0 != ev1 && root_idx >= 0 && degPf > 0) {
            auto& fa = field_q[ev0];
            auto& fb = field_q[ev1];
            int64_t Lqa = quant_2d(laplacian[ev0]);
            int64_t Lqb = quant_2d(laplacian[ev1]);
            for (int c = 0; c < 2 && type == -1; c++) {
                __int128 a = fa[c], b = fa[c+2];
                __int128 cv = fb[c], d = fb[c+2];
                __int128 gamma = a - cv, delta = b - d;
                __int128 alpha = a * (__int128)Lqb - cv * (__int128)Lqa;
                __int128 beta  = b * (__int128)Lqb - d  * (__int128)Lqa;
                __int128 Dp[2] = {gamma, delta};
                int dD = (delta != 0) ? 1 : (gamma != 0) ? 0 : -1;
                if (dD < 0) continue;
                int sD[2] = {};
                signs_at_roots_i128(Pf, degPf, Dp, dD, sD, 2);
                if (sD[root_idx] == 0) continue;
                __int128 lp[2] = {0, 1};
                int sL[2] = {};
                signs_at_roots_i128(Pf, degPf, lp, 1, sL, 2);
                if (sL[root_idx] == 0) { type = -1; break; }
                __int128 S = quant_scale_2d;
                __int128 Np[3] = {S*gamma, alpha + S*delta, beta};
                int dN = 2; while (dN > 0 && Np[dN] == 0) dN--;
                int sN[2] = {};
                if (dN >= 0) signs_at_roots_i128(Pf, degPf, Np, dN, sN, 2);
                int s_kperp = sN[root_idx] * sD[root_idx] * sL[root_idx];
                __int128 NDp[3] = {2*S*gamma, alpha + 2*S*delta, beta};
                int dND = 2; while (dND > 0 && NDp[dND] == 0) dND--;
                int sND[2] = {};
                if (dND >= 0) signs_at_roots_i128(Pf, degPf, NDp, dND, sND, 2);
                bool kpar_larger = (sND[root_idx] * sD[root_idx] * sL[root_idx] < 0);
                if (s_kperp < 0) type = kpar_larger ? 0 : 2;
                else if (s_kperp > 0) type = kpar_larger ? 3 : 1;
            }
        }
        pinfo.type = type;

        int gidx = (int)all_punctures.size();
        punc_registry[key] = gidx;
        all_punctures.push_back(pinfo);
        return gidx;
    };

    // ─── Level 1: D11 edge scan (1-cell PV features) ──────────────────
    // D11: P≡0 on a mesh edge → entire edge is on the PV manifold.
    // Register D00 punctures at endpoints.  Do NOT create connections
    // here — the D11 consistency enforcement (post-processing) handles
    // chain stitching, avoiding degree-3 at junctions.
    // Pure integer check: P[0]=P[1]=P[2]=0 from quantized field values.
    //
    // Also compute d11_degree[vid] = number of D11 edges incident to vid.
    // Used by the D11 exclusion to distinguish terminus (d11_degree=1)
    // from intermediate (d11_degree>=2) chain vertices.
    std::map<uint64_t, int> d11_degree;
    {
        int n_d11_edges = 0;
        mesh->iterate_simplices(1, [&](const Simplex& s) {
            uint64_t va = s.vertices[0], vb = s.vertices[1];
            auto& fa = field_q[va]; auto& fb = field_q[vb];
            __int128 P0 = (__int128)fa[0]*fb[1] - (__int128)fa[1]*fb[0];
            __int128 P2 = (__int128)fa[2]*fb[3] - (__int128)fa[3]*fb[2];
            __int128 P1 = (__int128)fa[0]*fb[3] + (__int128)fa[2]*fb[1]
                        - (__int128)fa[1]*fb[2] - (__int128)fa[3]*fb[0];
            if (P0 != 0 || P1 != 0 || P2 != 0) return;
            n_d11_edges++;
            d11_degree[va]++;
            d11_degree[vb]++;
            // Register D00 at both endpoints
            auto reg_d00 = [&](uint64_t vid) -> int {
                PuncKey key = {vid, vid, 0};
                auto it = punc_registry.find(key);
                if (it != punc_registry.end()) return it->second;
                Puncture2DInfo pinfo;
                pinfo.edge_v0 = pinfo.edge_v1 = vid;
                pinfo.root_idx = 0;
                auto coords = mesh->get_vertex_coordinates(vid);
                pinfo.x = ox + (coords[0] + grid_offset) * dx;
                pinfo.y = oy + (coords[1] + grid_offset) * dy;
                pinfo.lambda = 0;
                pinfo.vx = field[vid][0]; pinfo.vy = field[vid][1];
                pinfo.wx = field[vid][2]; pinfo.wy = field[vid][3];
                pinfo.lap = laplacian[vid];
                pinfo.type = -1;
                int gidx = (int)all_punctures.size();
                punc_registry[key] = gidx;
                all_punctures.push_back(pinfo);
                return gidx;
            };
            reg_d00(va);
            reg_d00(vb);
        });
        if (n_d11_edges > 0)
            std::cout << "  D11 edge scan: " << n_d11_edges << " edges\n";
        // D11 chain diagnostic: junctions only
        for (auto& [vid, deg] : d11_degree) {
            if (deg <= 2) continue;
            auto& fq = field_q[vid];
            int vi = (int)(vid%M), vj = (int)(vid/M);
            std::cout << "  D11 junction: v=" << vid << " (" << vi << "," << vj
                      << ") deg=" << deg
                      << " V=(" << (int64_t)fq[0] << "," << (int64_t)fq[1]
                      << ") W=(" << (int64_t)fq[2] << "," << (int64_t)fq[3] << ")\n";
        }
    }

    // ─── Level 2: Triangle scan ─────────────────────────────────────────
    mesh->iterate_simplices(2, [&](const Simplex& s) {
        uint64_t v[3] = {s.vertices[0], s.vertices[1], s.vertices[2]};
        n_tri_total++;

        // Build V128/W128 from pre-quantized field_q
        __int128 V128[3][2], W128[3][2];
        for (int i = 0; i < 3; i++) {
            auto& fq = field_q[v[i]];
            V128[i][0] = (__int128)fq[0]; V128[i][1] = (__int128)fq[1];
            W128[i][0] = (__int128)fq[2]; W128[i][1] = (__int128)fq[3];
        }

        __int128 Q[3], P[3][3];
        compute_tri_QP_2d(V128, W128, Q, P);

        // Vertex-level D00: det(Vq,Wq)=0 means the PV curve passes
        // through this vertex.  Set vertex_is_d00=true only for:
        //   - Non-D11 D00 vertices (d11_degree=0, det=0)
        //   - D11 terminus vertices (d11_degree=1, det=0)
        // D11 intermediate/junction vertices (d11_degree>=2) are handled
        // by the D11 chain stitching, not by the triangle solver.
        bool vertex_is_d00[3];
        for (int vi = 0; vi < 3; vi++) {
            auto& fq = field_q[v[vi]];
            __int128 det = (__int128)fq[0]*fq[3] - (__int128)fq[1]*fq[2];
            int d11_deg = d11_degree.count(v[vi]) ? d11_degree.at(v[vi]) : 0;
            vertex_is_d00[vi] = (det == 0 && d11_deg <= 1);
        }

        ExactPV2Result2D v2 = solve_pv_tri_2d(Q, P, vertex_is_d00, V128, W128);

        // D11 face-interior suppression: in triangles with a D11 face
        // (P[k]≡0), face-interior crossings are one-sided artifacts of
        // the degenerate bary-coord relaxation — the adjacent non-D11
        // triangle rejects them.  Suppress by removing face-interior
        // punctures; only keep D00 edge/vertex crossings.
        // NOTE: at high QUANT_BITS (≥25), some D11 artifacts resolve
        // into genuine crossings.  The D00 bridging in post-processing
        // handles residual degree-1 endpoints.
        {
            bool has_d11_face = false;
            for (int k = 0; k < 3; k++)
                if (P[k][0] == 0 && P[k][1] == 0 && P[k][2] == 0)
                    has_d11_face = true;
            if (has_d11_face) {
                int new_np = 0;
                for (int i = 0; i < v2.n_punctures; i++) {
                    if (v2.punctures[i].is_edge || v2.punctures[i].is_vertex) {
                        v2.punctures[new_np++] = v2.punctures[i];
                    }
                }
                if (new_np != v2.n_punctures) {
                    v2.n_punctures = new_np;
                    v2.n_pairs = 0;
                }
            }
        }

        tri_punc_hist[v2.n_punctures]++;
        if (v2.has_passthrough) n_tri_passthrough++;
        if (v2.merge_infinity) n_tri_merge_inf++;
        if (v2.n_qr_roots > 1) n_tri_multi_interval++;

        if (v2.n_punctures == 0) return;

        // Register each solver puncture → global index
        std::vector<int> local_to_global(v2.n_punctures);
        for (int i = 0; i < v2.n_punctures; i++) {
            auto& sp = v2.punctures[i];
            if (sp.is_edge) n_tri_edge_punc++;
            if (sp.root_idx == -1) n_tri_inf_punc++;

            // Determine edge vertices from face index
            uint64_t ev0, ev1;
            if (sp.is_edge) {
                int f0 = sp.edge_faces[0], f1 = sp.edge_faces[1];
                int shared_v = 3 - f0 - f1;
                ev0 = ev1 = v[shared_v];
            } else {
                // Face-interior puncture: on edge opposite vertex face_k
                ev0 = v[face_v[sp.face][0]];
                ev1 = v[face_v[sp.face][1]];
            }

            // P for the edge (for classification): P_face polynomial
            __int128 Pf[3] = {P[sp.face][0], P[sp.face][1], P[sp.face][2]};
            int degPf = 2;
            while (degPf > 0 && Pf[degPf] == 0) degPf--;

            local_to_global[i] = register_puncture(
                ev0, ev1, sp.root_idx, v, V128, W128, Pf, degPf, sp.face);
        }

        // Create connections from solver pairs
        uint64_t tri_id = *std::min_element(v, v+3);
        for (int pi = 0; pi < v2.n_pairs; pi++) {
            int a = v2.pairs[pi].a, b = v2.pairs[pi].b;
            if (local_to_global[a] < 0 || local_to_global[b] < 0) continue;
            connections.push_back({local_to_global[a], local_to_global[b], tri_id});
        }
        // Fallback: if solver found punctures but no pairs (pass-through),
        // pair consecutive by solver order
        if (v2.n_pairs == 0 && v2.n_punctures >= 2) {
            for (int j = 0; j + 1 < v2.n_punctures; j += 2) {
                if (local_to_global[j] < 0 || local_to_global[j+1] < 0) continue;
                connections.push_back({local_to_global[j], local_to_global[j+1], tri_id});
            }
        }

    });

    std::cout << all_punctures.size() << " punctures (triangle-only extraction)\n";
    {
        // Type histogram: -2=unclassified, -1=degenerate, 0=ridge, 1=valley,
        //                  2=pseudo-ridge, 3=pseudo-valley
        std::map<int,int> type_hist;
        for (auto& p : all_punctures) type_hist[p.type]++;
        std::cout << "  Type histogram:";
        const char* type_names[] = {"ridge", "valley", "pseudo-ridge", "pseudo-valley"};
        for (auto& [t, cnt] : type_hist) {
            const char* name = (t >= 0 && t <= 3) ? type_names[t]
                             : (t == -1) ? "degenerate" : "unclassified";
            std::cout << " " << name << "=" << cnt;
        }
        std::cout << "\n";
    }
    if (!all_punctures.empty()) {
        double xmin = all_punctures[0].x, xmax = xmin;
        double ymin = all_punctures[0].y, ymax = ymin;
        for (auto& p : all_punctures) {
            xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x);
            ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y);
        }
        std::cout << "  Range: [" << xmin << "," << xmax
                  << "] x [" << ymin << "," << ymax << "]\n";
    }

    std::cout << "\n  Triangle statistics (" << n_tri_total << " total):\n";
    std::cout << "    v2 puncture histogram:\n";
    for (auto& [n, cnt] : tri_punc_hist)
        std::cout << "      " << cnt << " triangles with " << n << " puncture(s)\n";
    std::cout << "    Passthrough:    " << n_tri_passthrough << "\n";
    std::cout << "    D01 (edge):     " << n_tri_edge_punc << "\n";
    std::cout << "    Cw (infinity):  " << n_tri_inf_punc << "\n";
    std::cout << "    Merge-infinity: " << n_tri_merge_inf << "\n";
    std::cout << "    Multi Q-intv:   " << n_tri_multi_interval << "\n";

    write_punctures_vtp("terrain_punctures.vtp", all_punctures,
                        elevation, nx, ny, ox, oy, dx, dy);

    // ─── Deduplicate connections ─────────────────────────────────────────
    // Cross-edge pairs: both adjacent triangles produce the same pair
    //   → keep 1 (standard dedup)
    // Same-edge pairs (bubble): both punctures on same edge, each triangle
    //   produces the pair → keep BOTH (they are distinct curve segments,
    //   one in each triangle, forming a closed loop)
    {
        std::map<std::pair<int,int>, int> seen;
        std::vector<Connection2D> unique;
        for (auto& c : connections) {
            auto key = std::make_pair(std::min(c.p1, c.p2), std::max(c.p1, c.p2));
            int count = seen[key]++;
            bool same_edge =
                all_punctures[c.p1].edge_v0 == all_punctures[c.p2].edge_v0 &&
                all_punctures[c.p1].edge_v1 == all_punctures[c.p2].edge_v1 &&
                all_punctures[c.p1].edge_v0 != all_punctures[c.p1].edge_v1;
            if (count == 0 || (same_edge && count == 1))
                unique.push_back(c);
        }
        connections = std::move(unique);
    }

    // ─── D00/D11 consistency enforcement (pure integer) ────────────────
    // Two vertex-level integer facts enforced iteratively:
    //   D00: det(Vq,Wq)=0 at vertex V → V is on the PV locus.
    //        Degree-1 interior punctures on edges incident to V are bridged
    //        through a D00 waypoint at V.
    //   D11: det=0 at both endpoints of a mesh edge → PV curve runs along
    //        the edge.  Degree-1 D00 punctures at mesh-adjacent vertices
    //        with det=0 are connected directly.
    // Both use __int128 det computation — no floats in any decision.
    {
        auto is_boundary_punc = [&](int pidx) {
            auto& p = all_punctures[pidx];
            if (p.root_idx == -1) return true;  // Cw
            if (p.edge_v0 == p.edge_v1) {
                // D00: boundary if vertex is on grid edge
                int ia = (int)(p.edge_v0 % M), ja = (int)(p.edge_v0 / M);
                return ia == 0 || ia == M-1 || ja == 0 || ja == My-1;
            }
            int ia = (int)(p.edge_v0 % M), ja = (int)(p.edge_v0 / M);
            int ib = (int)(p.edge_v1 % M), jb = (int)(p.edge_v1 / M);
            return (ja == 0 && jb == 0) || (ja == My-1 && jb == My-1)
                || (ia == 0 && ib == 0) || (ia == M-1 && ib == M-1);
        };
        std::map<int, int> degree;
        for (auto& c : connections) { degree[c.p1]++; degree[c.p2]++; }
        int n_d00 = 0, n_d11 = 0;
        int di[] = {1, -1, 0, 0, 1, -1};
        int dj[] = {0, 0, 1, -1, 1, -1};

        // ── D11 chain stitching (pre-pass): propagate from degree-1 D00
        // vertices (solver-connected termini) along actual D11 edges.
        // Runs BEFORE D00 bridging so bridging doesn't inflate degrees
        // at intermediate chain vertices.  Limits each vertex to degree 2.
        for (int d11_pass = 0; d11_pass < 500; d11_pass++) {
            int d11_progress = 0;
            std::map<uint64_t, int> d00_avail;
            for (int pi = 0; pi < (int)all_punctures.size(); pi++) {
                int deg = degree.count(pi) ? degree[pi] : 0;
                if (deg >= 2) continue;
                auto& p = all_punctures[pi];
                if (p.edge_v0 != p.edge_v1) continue;
                d00_avail[p.edge_v0] = pi;
            }
            for (auto& [vid, pidx] : d00_avail) {
                int deg = degree.count(pidx) ? degree[pidx] : 0;
                if (deg != 1) continue;  // only START from degree-1
                if (is_boundary_punc(pidx)) continue;  // don't start from boundary
                int vi = (int)(vid % M), vj = (int)(vid / M);
                for (int d = 0; d < 6; d++) {
                    int ni = vi + di[d], nj = vj + dj[d];
                    if (ni < 0 || ni >= M || nj < 0 || nj >= My) continue;
                    uint64_t nvid = (uint64_t)(nj * M + ni);
                    auto nit = d00_avail.find(nvid);
                    if (nit == d00_avail.end()) continue;
                    int npidx = nit->second;
                    int ndeg = degree.count(npidx) ? degree[npidx] : 0;
                    if (ndeg >= 2) continue;
                    // Verify edge (vid, nvid) is actually D11: P≡0
                    auto& fa2 = field_q[vid]; auto& fb2 = field_q[nvid];
                    __int128 cP0 = (__int128)fa2[0]*fb2[1] - (__int128)fa2[1]*fb2[0];
                    __int128 cP2 = (__int128)fa2[2]*fb2[3] - (__int128)fa2[3]*fb2[2];
                    __int128 cP1 = (__int128)fa2[0]*fb2[3] + (__int128)fa2[2]*fb2[1]
                                 - (__int128)fa2[1]*fb2[2] - (__int128)fa2[3]*fb2[0];
                    if (cP0 != 0 || cP1 != 0 || cP2 != 0) continue;
                    connections.push_back({pidx, npidx, vid});
                    degree[pidx]++; degree[npidx]++;
                    d11_progress++; n_d11++;
                    break;
                }
            }
            if (d11_progress == 0) break;
        }

        // ── D00 bridging loop ──
        for (int pass = 0; pass < 8; pass++) {
            int pass_progress = 0;

            // ── D00 bridging: degree-1 edge punctures through D00 vertices
            {
                std::map<uint64_t, std::vector<int>> vtx_deg1;
                for (int pi = 0; pi < (int)all_punctures.size(); pi++) {
                    if (degree[pi] != 1 || is_boundary_punc(pi)) continue;
                    auto& p = all_punctures[pi];
                    vtx_deg1[p.edge_v0].push_back(pi);
                    if (p.edge_v1 != p.edge_v0)
                        vtx_deg1[p.edge_v1].push_back(pi);
                }
                for (auto& [vid, plist] : vtx_deg1) {
                    auto& fq = field_q[vid];
                    __int128 det = (__int128)fq[0]*fq[3] - (__int128)fq[1]*fq[2];
                    if (det != 0) continue;
                    std::vector<int> avail;
                    for (int pi : plist) if (degree[pi] == 1) avail.push_back(pi);
                    if (avail.size() < 2) continue;
                    PuncKey d00_key = {vid, vid, 0};
                    auto it = punc_registry.find(d00_key);
                    int d00_idx;
                    if (it != punc_registry.end()) {
                        d00_idx = it->second;
                    } else {
                        Puncture2DInfo pinfo;
                        pinfo.edge_v0 = pinfo.edge_v1 = vid;
                        pinfo.root_idx = 0;
                        auto coords = mesh->get_vertex_coordinates(vid);
                        pinfo.x = ox + (coords[0] + grid_offset) * dx;
                        pinfo.y = oy + (coords[1] + grid_offset) * dy;
                        pinfo.lambda = 0;
                        pinfo.vx = field[vid][0]; pinfo.vy = field[vid][1];
                        pinfo.wx = field[vid][2]; pinfo.wy = field[vid][3];
                        pinfo.lap = laplacian[vid];
                        pinfo.type = -1;
                        d00_idx = (int)all_punctures.size();
                        punc_registry[d00_key] = d00_idx;
                        all_punctures.push_back(pinfo);
                    }
                    std::vector<int> others;
                    for (int pi : avail) if (pi != d00_idx) others.push_back(pi);
                    int d00_deg = degree.count(d00_idx) ? degree[d00_idx] : 0;
                    size_t start = 0;
                    if (d00_deg % 2 == 1 && !others.empty()) {
                        connections.push_back({others[0], d00_idx, vid});
                        degree[others[0]]++; degree[d00_idx]++;
                        start = 1; pass_progress++; n_d00++;
                    }
                    for (size_t i = start; i + 1 < others.size(); i += 2) {
                        connections.push_back({others[i], d00_idx, vid});
                        connections.push_back({d00_idx, others[i+1], vid});
                        degree[others[i]]++; degree[d00_idx] += 2; degree[others[i+1]]++;
                        pass_progress++; n_d00++;
                    }
                }
            }

            if (pass_progress == 0) break;
        }
        if (n_d00 > 0) std::cout << "  D00 consistency: " << n_d00 << " vertex bridges\n";
        if (n_d11 > 0) std::cout << "  D11 consistency: " << n_d11 << " edge bridges\n";

    }

    std::cout << connections.size() << " connections\n";

    // ─── Edge-following curve tracer ─────────────────────────────────────
    // Handles multi-edges (same-edge bubble pairs) correctly by tracking
    // used connections rather than visited nodes.
    std::map<int, std::vector<std::pair<int,int>>> adj;  // node → [(neighbor, conn_idx)]
    for (int i = 0; i < (int)connections.size(); i++) {
        adj[connections[i].p1].push_back({connections[i].p2, i});
        adj[connections[i].p2].push_back({connections[i].p1, i});
    }

    {
        std::map<int,int> dhist;
        for (auto& [p, nbs] : adj) dhist[nbs.size()]++;
        std::cout << "  Degree histogram: ";
        for (auto& [d,c] : dhist) std::cout << c << "x deg" << d << "  ";
        std::cout << "\n";
        int deg0 = (int)all_punctures.size() - (int)adj.size();
        if (deg0 > 0) std::cout << "  " << deg0 << " punctures with degree 0\n";
    }

    // A puncture is a legitimate open endpoint if it's on the spatial
    // boundary OR at λ→∞ (Cw).  Pure-integer check: boundary edge iff
    // both vertices are on the same side of the M×My grid rectangle.
    auto is_legitimate_endpoint = [&](int pidx) {
        auto& p = all_punctures[pidx];
        if (p.root_idx == -1) return true;  // Cw
        if (p.edge_v0 == p.edge_v1) {
            // D00: boundary if vertex is on grid edge
            int ia = (int)(p.edge_v0 % M), ja = (int)(p.edge_v0 / M);
            return ia == 0 || ia == M-1 || ja == 0 || ja == My-1;
        }
        int ia = (int)(p.edge_v0 % M), ja = (int)(p.edge_v0 / M);
        int ib = (int)(p.edge_v1 % M), jb = (int)(p.edge_v1 / M);
        return (ja == 0 && jb == 0) || (ja == My-1 && jb == My-1)
            || (ia == 0 && ib == 0) || (ia == M-1 && ib == M-1);
    };

    std::vector<bool> edge_used(connections.size(), false);
    std::vector<std::vector<int>> curves;
    std::vector<bool> curve_closed;

    // Start from degree-1 nodes first (open curves), then degree-2 (closed)
    std::vector<int> starts;
    for (auto& [p, nbs] : adj) if (nbs.size() == 1) starts.push_back(p);
    for (auto& [p, nbs] : adj) if (nbs.size() >= 2) starts.push_back(p);

    for (int start : starts) {
        // Check if start has any unused edge
        bool has_unused = false;
        for (auto& [nb, eid] : adj[start])
            if (!edge_used[eid]) { has_unused = true; break; }
        if (!has_unused) continue;

        std::vector<int> path;
        int curr = start;
        bool closed = false;
        while (true) {
            path.push_back(curr);
            int next = -1;
            for (auto& [nb, eid] : adj[curr]) {
                if (!edge_used[eid]) {
                    edge_used[eid] = true;
                    next = nb;
                    break;
                }
            }
            if (next == -1) break;
            if (next == path[0]) { closed = true; break; }
            curr = next;
        }
        if (path.size() > 1) {
            curves.push_back(std::move(path));
            curve_closed.push_back(closed);
        }
    }

    int n_open = 0, n_closed = 0;
    int n_bdy = 0, n_int = 0;
    for (size_t ci = 0; ci < curves.size(); ci++) {
        if (curve_closed[ci]) { n_closed++; continue; }
        n_open++;
        if (!is_legitimate_endpoint(curves[ci].front())) n_int++;
        else n_bdy++;
        if (!is_legitimate_endpoint(curves[ci].back())) n_int++;
        else n_bdy++;
    }
    std::cout << curves.size() << " curves (" << n_open << " open, " << n_closed << " closed)\n";
    std::cout << "  Open endpoints: " << n_bdy << " boundary, " << n_int << " interior\n";
    // Dump Cw/D00 endpoints that are not on the spatial boundary
    for (size_t ci = 0; ci < curves.size(); ci++) {
        if (curve_closed[ci]) continue;
        for (int endpoint : {curves[ci].front(), curves[ci].back()}) {
            auto& p = all_punctures[endpoint];
            if (p.root_idx != -1) continue;  // only Cw
            bool on_grid_bdy = false;
            if (p.edge_v0 == p.edge_v1) {
                int ia = (int)(p.edge_v0 % M), ja = (int)(p.edge_v0 / M);
                on_grid_bdy = (ia==0 || ia==M-1 || ja==0 || ja==My-1);
            }
            if (on_grid_bdy) continue;
            auto& fq = field_q[p.edge_v0];
            __int128 det = (__int128)fq[0]*fq[3] - (__int128)fq[1]*fq[2];
            int d11d = d11_degree.count(p.edge_v0) ? d11_degree.at(p.edge_v0) : 0;
            std::cout << "    Cw-interior c" << ci << " p" << endpoint
                      << " (" << p.x << "," << p.y << ")"
                      << " v=" << p.edge_v0
                      << " det=" << (det==0 ? "0" : "!=0")
                      << " d11=" << d11d
                      << " V=(" << (int64_t)fq[0] << "," << (int64_t)fq[1]
                      << ") W=(" << (int64_t)fq[2] << "," << (int64_t)fq[3] << ")\n";
        }
    }

    // Verify no jumps beyond sqrt(2) grid spacing between consecutive points
    {
        double max_step = std::sqrt(2.0) * std::max(dx, dy) * 1.01;  // sqrt(2) + tolerance
        int n_jumps = 0;
        for (size_t ci = 0; ci < curves.size(); ci++) {
            int n = (int)curves[ci].size();
            for (int i = 1; i < n; i++) {
                auto& a = all_punctures[curves[ci][i-1]];
                auto& b = all_punctures[curves[ci][i]];
                double d = std::hypot(a.x - b.x, a.y - b.y);
                if (d > max_step) {
                    n_jumps++;
                    std::cout << "  JUMP curve " << ci << " [" << (i-1) << "]->[" << i
                              << "] dist=" << d/std::max(dx,dy) << " cells"
                              << " edge(" << a.edge_v0 << "," << a.edge_v1 << ")"
                              << "->edge(" << b.edge_v0 << "," << b.edge_v1 << ")"
                              << " (" << a.x << "," << a.y << ")->(" << b.x << "," << b.y << ")\n";
                }
            }
            // Also check closing segment for closed curves
            if (curve_closed[ci] && n >= 2) {
                auto& a = all_punctures[curves[ci][n-1]];
                auto& b = all_punctures[curves[ci][0]];
                double d = std::hypot(a.x - b.x, a.y - b.y);
                if (d > max_step) {
                    n_jumps++;
                    std::cout << "  JUMP curve " << ci << " [" << (n-1) << "]->[0:close]"
                              << " dist=" << d/std::max(dx,dy) << " cells\n";
                }
            }
        }
        std::cout << "  Jump check (>" << max_step << "): " << n_jumps << " violations\n";
    }

    // Per-curve summary
    for (size_t ci = 0; ci < curves.size(); ci++) {
        int n = (int)curves[ci].size();
        if (n <= 4 || ci < 12) {
            std::cout << "    curve " << ci << ": " << n << " pts, "
                      << (curve_closed[ci] ? "closed" : "open");
            // Check for duplicate consecutive points
            int n_dup = 0;
            for (int i = 1; i < n; i++) {
                auto& a = all_punctures[curves[ci][i-1]];
                auto& b = all_punctures[curves[ci][i]];
                if (std::abs(a.x-b.x) < 1e-12 && std::abs(a.y-b.y) < 1e-12) n_dup++;
            }
            if (n_dup > 0) std::cout << " (" << n_dup << " dup)";
            // Check same-edge pairs
            int n_same = 0;
            for (int i = 1; i < n; i++) {
                auto& a = all_punctures[curves[ci][i-1]];
                auto& b = all_punctures[curves[ci][i]];
                if (a.edge_v0 == b.edge_v0 && a.edge_v1 == b.edge_v1 && a.edge_v0 != a.edge_v1)
                    n_same++;
            }
            if (n_same > 0) std::cout << " (" << n_same << " same-edge)";
            std::cout << "\n";
            if (!curve_closed[ci]) {
                auto& pf = all_punctures[curves[ci].front()];
                auto& pb = all_punctures[curves[ci].back()];
                std::cout << "      start=(" << pf.x << "," << pf.y << ") ri=" << pf.root_idx
                          << " edge=(" << pf.edge_v0 << "," << pf.edge_v1 << ")\n";
                std::cout << "      end=(" << pb.x << "," << pb.y << ") ri=" << pb.root_idx
                          << " edge=(" << pb.edge_v0 << "," << pb.edge_v1 << ")\n";
            }
            if (n <= 4 || n_same > 0) {
                for (int i = 0; i < n; i++) {
                    auto& p = all_punctures[curves[ci][i]];
                    std::cout << "      [" << i << "] ri=" << p.root_idx
                              << " edge=(" << p.edge_v0 << "," << p.edge_v1 << ")"
                              << " (" << p.x << "," << p.y << ")\n";
                }
            }
        }
    }

    // Diagnose interior endpoints
    if (n_int > 0) {
        for (size_t ci = 0; ci < curves.size(); ci++) {
            if (curve_closed[ci]) continue;
            for (int endpoint : {curves[ci].front(), curves[ci].back()}) {
                if (is_legitimate_endpoint(endpoint)) continue;
                auto& p = all_punctures[endpoint];
                int deg = 0;
                for (auto& [nb, eid] : adj[endpoint]) deg++;
                bool is_d01 = (p.edge_v0 == p.edge_v1);
                // Check if paired with same-edge puncture
                bool same_edge_pair = false;
                for (auto& [nb, eid] : adj[endpoint]) {
                    auto& pn = all_punctures[nb];
                    if (pn.edge_v0 == p.edge_v0 && pn.edge_v1 == p.edge_v1)
                        same_edge_pair = true;
                }
                // Find partner
                int partner = -1;
                for (auto& [nb, eid] : adj[endpoint]) partner = nb;
                auto& pp = all_punctures[partner];
                std::cout << "    int-ep p" << endpoint
                          << " deg=" << deg
                          << (is_d01 ? " D01" : "")
                          << " ri=" << p.root_idx
                          << " edge=(" << p.edge_v0 << "," << p.edge_v1 << ")"
                          << " → partner p" << partner
                          << " ri=" << pp.root_idx
                          << " edge=(" << pp.edge_v0 << "," << pp.edge_v1 << ")"
                          << (same_edge_pair ? " SAME-EDGE" : "")
                          << "\n";
            }
        }
    }

    // ─── Write outputs ──────────────────────────────────────────────────
    write_vti("terrain.vti", elevation, nx, ny, ox, oy, dx, dy);
    write_curves_vtp("terrain_ridges.vtp", curves, curve_closed, all_punctures,
                     elevation, nx, ny, ox, oy, dx, dy);

    // ─── Write Cv/Cw critical points (from solver punctures only) ─────
    // Cw: solver punctures with root_idx == -1 (λ→∞, on PV curves)
    // Cv: solver punctures at λ=0 (on PV curves) — rare on typical meshes
    {
        std::vector<int> crit_idx;  // indices into all_punctures
        std::vector<int> crit_type; // 0=Cw, 1=Cv
        for (int i = 0; i < (int)all_punctures.size(); i++) {
            auto& p = all_punctures[i];
            if (p.root_idx == -1)
                { crit_idx.push_back(i); crit_type.push_back(0); }
            else if (p.edge_v0 == p.edge_v1)
                { crit_idx.push_back(i); crit_type.push_back(1); } // D01 at vertex, potential Cv
        }
        int n_cw = 0, n_cv = 0;
        for (int t : crit_type) { if (t==0) n_cw++; else n_cv++; }
        std::cout << crit_idx.size() << " critical points on PV curves: "
                  << n_cw << " Cw, " << n_cv << " Cv\n";

        int np = (int)crit_idx.size();
        std::ofstream f("terrain_critical_points.vtp");
        f << std::setprecision(15);
        f << "<?xml version=\"1.0\"?>\n";
        f << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
        f << "  <PolyData>\n";
        f << "    <Piece NumberOfPoints=\"" << np
          << "\" NumberOfVerts=\"1\" NumberOfLines=\"0\">\n";
        f << "      <Points>\n";
        f << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
        for (int i : crit_idx) {
            auto& p = all_punctures[i];
            f << "          " << p.x << " " << p.y << " "
              << interp_elevation(p.x, p.y, elevation, nx, ny, ox, oy, dx, dy) << "\n";
        }
        f << "        </DataArray>\n";
        f << "      </Points>\n";
        f << "      <Verts>\n";
        f << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
        f << "         ";
        for (int i = 0; i < np; i++) f << " " << i;
        f << "\n";
        f << "        </DataArray>\n";
        f << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
        f << "          " << np << "\n";
        f << "        </DataArray>\n";
        f << "      </Verts>\n";
        f << "      <PointData Scalars=\"type\">\n";
        f << "        <DataArray type=\"Int32\" Name=\"type\" format=\"ascii\">\n";
        for (int i = 0; i < np; i++)
            f << "          " << crit_type[i] << "\n";
        f << "        </DataArray>\n";
        f << "        <DataArray type=\"Float64\" Name=\"elevation\" format=\"ascii\">\n";
        for (int i : crit_idx) {
            auto& p = all_punctures[i];
            f << "          "
              << interp_elevation(p.x, p.y, elevation, nx, ny, ox, oy, dx, dy) << "\n";
        }
        f << "        </DataArray>\n";
        f << "      </PointData>\n";
        f << "    </Piece>\n";
        f << "  </PolyData>\n";
        f << "</VTKFile>\n";
        f.close();
        std::cout << "Wrote terrain_critical_points.vtp (" << np
                  << " points; 0=Cw, 1=Cv)\n";
    }

    return 0;
}
