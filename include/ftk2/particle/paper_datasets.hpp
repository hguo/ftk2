#pragma once
/**
 * @file paper_datasets.hpp
 * @brief Paper-accurate synthetic isomorphic datasets (CoDATA SC'25 Table 4).
 *
 * Real datasets not publicly downloadable as single files (Plume/HalfCyl from
 * JHTDB/Turb, Nyx via SDRBench wget http://... 2.7GB). Instead synthetic
 * isomorphic datasets with identical grid dimensions and sizes, with
 * physically plausible velocity fields that preserve coherence characteristics
 * for CoDATA reuse measurement.
 *
 * Paper Table 4 resolutions:
 *   Plume        126×126×512 float32  97.54 MB  (8128512 verts *3*4)
 *   Half Cylinder 640×240×80 float32 147.46 MB (12288000 verts *3*4)
 *   CTBL         384×384×130 float32 230.03 MB (19169280 verts *3*4)
 *   Tangaroa     300×180×120 float32  77.76 MB (6480000 verts *3*4)
 *   Nyx          512³       float32  ~1.61 GB (134217728 verts *3*4, spec 2.7GB incl. density)
 *
 * Generation is efficient: fill ndarray<double> with dims product (e.g., Plume
 * 8M verts *3*8 bytes double = 194MB double vs 97MB float32 paper). Use
 * OpenMP parallel for, float intermediate for turbulence then promote.
 *
 * Coherence contract for CoDATA reuse:
 *   Plume: high vertical coherence, particles stay ~8 steps in same blocklet
 *   HalfCyl: flow around cylinder, parabolic x profile + wake, moderate reuse
 *   CTBL/Tangaroa/Nyx: stubs with same dims / nBlocks stress.
 */

#include <ndarray/ndarray.hh>
#include <array>
#include <string>
#include <vector>
#include <map>
#include <cmath>
#include <cstddef>
#include <algorithm>
#include <cctype>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ftk2 {

struct PaperDataset {
  std::string name;              // "Plume", "HalfCylinder", ...
  std::array<int,3> dims;        // grid verts per axis (nx,ny,nz)
  size_t nverts;                 // product dims
  std::string data_type;         // "float32"
  double sizeMB;                 // paper Table 4 float32 3-comp size
  // derived helpers
  size_t nverts_float32_bytes() const { return nverts * 3 * 4; }
  size_t nverts_double_bytes()  const { return nverts * 3 * 8; }
  std::array<int,3> nblocks(int b=8) const {
    std::array<int,3> nb{};
    for(int d=0; d<3; ++d) nb[d] = ( (dims[d]-1) + b - 1) / b;
    return nb;
  }
  int nblocks_total(int b=8) const { auto nb=nblocks(b); return nb[0]*nb[1]*nb[2]; }
  std::string dims_str() const {
    char buf[64]; snprintf(buf,sizeof(buf),"%d×%d×%d", dims[0],dims[1],dims[2]); return buf;
  }
  std::string blocks_str(int b=8) const {
    auto nb=nblocks(b); char buf[64]; snprintf(buf,sizeof(buf),"%d×%d×%d=%d", nb[0],nb[1],nb[2], nb[0]*nb[1]*nb[2]); return buf;
  }
};

inline std::vector<PaperDataset> paper_datasets_all() {
  return {
    {"Plume",        {126,126,512}, (size_t)126*126*512, "float32",  97.54},
    {"HalfCylinder", {640,240, 80}, (size_t)640*240*80,  "float32", 147.46},
    {"CTBL",         {384,384,130}, (size_t)384*384*130, "float32", 230.03},
    {"Tangaroa",     {300,180,120}, (size_t)300*180*120, "float32",  77.76},
    {"Nyx",          {512,512,512}, (size_t)512*512*512, "float32", 1610.61}, // 512^3*12/1e6 ≈1610 MB; spec 2.7GB incl. scalars
  };
}

// Nyx spec says 2.7GB — that includes density/extra scalars beyond velocity.
// Velocity-only float32 is 1.61GB; we store 1610.61 and note 2.7GB total in docs.
inline std::string paper_nyx_note() {
  return "Nyx 512^3 velocity float32 1.61GB; 2.7GB with density+temperature (paper Table 4 total)";
}

inline const PaperDataset* paper_dataset_by_name(const std::string& key) {
  static auto all = paper_datasets_all();
  std::string low = key;
  for(char &c: low) c = std::tolower((unsigned char)c);
  // aliases
  for(auto &ds: all) {
    std::string nlow = ds.name;
    for(char &c: nlow) c = std::tolower((unsigned char)c);
    if (low==nlow) return &ds;
    // short aliases
    if ((low=="plume" && nlow=="plume") ||
        (low=="halfcyl" && nlow=="halfcylinder") ||
        (low=="halfcylinder" && nlow=="halfcylinder") ||
        (low=="half_cylinder" && nlow=="halfcylinder") ||
        (low=="halfcyl" && ds.name=="HalfCylinder")) return &ds;
  }
  // explicit aliases
  if (low=="plume")           for(auto &d: all) if(d.name=="Plume") return &d;
  if (low=="halfcyl" || low=="halfcylinder" || low=="half_cylinder" || low=="halfcyl") for(auto &d: all) if(d.name=="HalfCylinder") return &d;
  if (low=="ctbl")            for(auto &d: all) if(d.name=="CTBL") return &d;
  if (low=="tangaroa")        for(auto &d: all) if(d.name=="Tangaroa") return &d;
  if (low=="nyx")             for(auto &d: all) if(d.name=="Nyx") return &d;
  return nullptr;
}

inline std::string paper_datasets_describe(int b=8) {
  std::string s;
  s += "Paper Table 4 datasets (b="+std::to_string(b)+"):\n";
  char buf[256];
  for(auto &ds: paper_datasets_all()){
    auto nb = ds.nblocks(b);
    snprintf(buf,sizeof(buf),"  %-13s %9s  %10zu verts  %7.2f MB float32  blocks %2d×%2d×%3d=%6d  double=%.1f MB\n",
      ds.name.c_str(), ds.dims_str().c_str(), ds.nverts, ds.sizeMB, nb[0],nb[1],nb[2], nb[0]*nb[1]*nb[2], ds.nverts*3*8/1e6);
    s += buf;
  }
  s += "  "+paper_nyx_note()+"\n";
  return s;
}

// ── helpers ──
namespace detail {
  inline double hash_noise(int i,int j,int k,int seed=0){
    // fast deterministic hash -> [-1,1]
    uint64_t h = (uint64_t)i*73856093u ^ (uint64_t)j*19349663u ^ (uint64_t)k*83492791u ^ (uint64_t)seed*2654435761u;
    h = (h ^ (h>>13)) * 1274126177u;
    return (double)(h & 0xFFFFFF) / (double)0x800000 - 1.0;
  }
  inline double smooth_turb(double x,double y,double z){
    // low-freq turbulence proxy, cheap sin field
    return 0.07*std::sin(0.08*x)*std::cos(0.08*y)*std::sin(0.05*z)
         + 0.04*std::sin(0.03*x+0.02*y)*std::cos(0.04*z)
         + 0.03*std::sin(0.11*y)*std::cos(0.09*x);
  }
}

// Generate synthetic velocity field isomorphic to paper's turbulence.
// comp: 0=u (x), 1=v (y), 2=w (z). Returns ndarray<double> shape {nverts}.
// Efficient: single loop over nverts, OpenMP parallel for. Uses float intermediate
// for turbulence then promote to double (no extra alloc, fused compute).
inline ftk::ndarray<double> make_paper_field(const PaperDataset& ds, int comp) {
  const int nx = ds.dims[0], ny = ds.dims[1], nz = ds.dims[2];
  const size_t nverts = ds.nverts;
  ftk::ndarray<double> out;
  out.reshapef({nverts});

  double* ptr = out.data();

  if (ds.name=="Plume") {
    // Buoyant plume: strong +z, weak xy swirl + entrainment, high vertical coherence.
    // Design: plume core at (cx,cy) with sigma(z) expanding, w = w0*exp(-r^2/sigma^2)+bg+turb
    //         u,v = inward entrainment + weak swirl + turb*0.5, small vs w (particles stay ~8 steps)
    const double cx = nx/2.0, cy = ny/2.0;
    const double w0 = 1.15, bg = 0.08;
    // sigma expands from ~12 at bottom to ~22 at top
    #pragma omp parallel for schedule(static)
    for (size_t idx=0; idx<nverts; ++idx){
      int k = idx / ((size_t)nx*ny);
      int rem = idx % ((size_t)nx*ny);
      int j = rem / nx;
      int i = rem % nx;
      double x=i, y=j, z=k;
      double dx=x-cx, dy=y-cy;
      double r2 = dx*dx+dy*dy;
      double sigma = 12.0 + 0.018*z; // expand with height
      double sigma2 = sigma*sigma;
      double core = std::exp(-r2 / (2*sigma2));
      // add second Gaussian for turbulent collar
      double collar = 0.35*std::exp(-r2 / (8*sigma2));
      double turb = detail::smooth_turb(x,y,z) + 0.02*detail::hash_noise(i,j,k,comp*1337);
      double r = std::sqrt(r2)+1e-6;
      double w = w0*core + 0.25*collar + bg + 0.04*std::sin(0.07*z) + turb*0.4;
      // xy: entrainment (inward) + swirl; magnitude 0.12 vs w 1.15 => stay ~8 steps in 8-cell block
      double swirl = 0.09*core; // weak rotation
      double entrain = 0.07*core * std::exp(-z/400.0); // stronger near base
      double u = (-dx/r)*entrain + (-dy/r)*swirl + turb*0.18;
      double v = (-dy/r)*entrain + ( dx/r)*swirl + turb*0.18;
      double val = (comp==0?u:(comp==1?v:w));
      // float round-trip to mimic float32 storage then promote (keeps fidelity)
      float f = (float)val;
      ptr[idx] = (double)f;
    }
  } else if (ds.name=="HalfCylinder") {
    // Flow around cylinder: parabolic x profile + wake.
    // Assume cylinder axis along y? But dataset 640×240×80: x=640 streamwise, y=240 wall-normal, z=80 spanwise
    // half-cylinder sits on wall y=0, axis along z (spanwise), center (cx=80, cy=0, cz=40), radius R=22.
    // Inlet parabolic in y, freestream U, wake deficit behind cylinder.
    const double R = 22.0;
    const double cx = 80.0, cy = 0.0, cz = 80/2.0; // place near inlet
    const double U0 = 1.0;
    const double Ly = ny;
    #pragma omp parallel for schedule(static)
    for (size_t idx=0; idx<nverts; ++idx){
      int k = idx / ((size_t)nx*ny);
      int rem = idx % ((size_t)nx*ny);
      int j = rem / nx;
      int i = rem % nx;
      double x=i, y=j, z=k;
      double dx=x-cx, dy=y-cy, dz=z-cz;
      double r = std::sqrt(dx*dx + dy*dy + dz*dz*0.15); // slight ellipsoid for half-cyl on wall
      // inside cylinder or below wall -> zero (no-slip)
      if (r < R && x < cx+R && y < R) {
        ptr[idx] = 0.0;
        continue;
      }
      // parabolic inlet profile in y (wall-normal): max at mid, zero at walls
      double y_norm = y / Ly;
      double parab = 4*y_norm*(1 - y_norm); // 0 at y=0,1, max 1 at 0.5
      if (parab<0) parab=0;
      double base_u = U0 * (0.15 + 0.85*parab); // keep non-zero near wall for half-cyl case
      // wake deficit: downstream of cylinder x>cx, centered at y~R, z~cz
      double wake = 0.0;
      if (x > cx) {
        double xw = x - cx;
        double wy = std::exp(- ( (y - R)*(y - R) + (z-cz)*(z-cz)*0.5) / (2*(8 + 0.04*xw)*(8 + 0.04*xw)) );
        double decay = std::exp(-xw/180.0);
        wake = 0.55*wy*decay;
      }
      double turb = detail::smooth_turb(x*0.5,y*0.7,z*0.9) + 0.015*detail::hash_noise(i,j,k,comp*9176);
      double u = base_u * (1 - wake) + turb*0.12;
      double v = -0.08*wake * (y - R)/(R+5) + turb*0.08; // weak upwash in wake
      double w = turb*0.07; // spanwise small
      // add recirculation bubble just behind cylinder
      if (x > cx && x < cx+18 && std::abs(y - R) < 10 && std::abs(z-cz) < 14) {
        u *= 0.35; v += 0.06*std::sin(3.14*(x-cx)/18.0);
      }
      double val = (comp==0?u:(comp==1?v:w));
      float f=(float)val; ptr[idx]=(double)f;
    }
  } else if (ds.name=="CTBL") {
    // Convective Turbulent Boundary Layer: xy sheared rolls, streaks.
    #pragma omp parallel for schedule(static)
    for (size_t idx=0; idx<nverts; ++idx){
      int k = idx / ((size_t)nx*ny);
      int rem = idx % ((size_t)nx*ny);
      int j = rem / nx;
      int i = rem % nx;
      double x=i, y=j, z=k;
      double y_norm = y / ny;
      double shear = 0.6*std::pow(y_norm,0.22); // boundary layer shear
      double roll = 0.18*std::sin(2*3.14159*x/48.0)*std::cos(2*3.14159*z/18.0)*std::exp(-y_norm*2.5);
      double turb = detail::smooth_turb(x*0.6,y*0.5,z*0.8)*0.5;
      double u = shear + roll + turb*0.2;
      double v = 0.09*std::cos(2*3.14159*x/52.0)*std::sin(2*3.14159*z/16.0)*std::exp(-y_norm*1.8) + turb*0.12;
      double w = 0.04*std::sin(2*3.14159*y/30.0) + turb*0.10;
      double val = (comp==0?u:(comp==1?v:w));
      float f=(float)val; ptr[idx]=(double)f;
    }
  } else if (ds.name=="Tangaroa") {
    // Ocean gyre-like: large-scale double gyre + thermocline shear
    #pragma omp parallel for schedule(static)
    for (size_t idx=0; idx<nverts; ++idx){
      int k = idx / ((size_t)nx*ny);
      int rem = idx % ((size_t)nx*ny);
      int j = rem / nx;
      int i = rem % nx;
      double x=i, y=j, z=k;
      double xn = x/nx, yn = y/ny, zn = z/nz;
      double gyre_u = 0.5*std::sin(3.14159*xn*2)*std::cos(3.14159*yn) * std::exp(-std::pow((zn-0.5)/0.35,2));
      double gyre_v = -0.5*std::cos(3.14159*xn*2)*std::sin(3.14159*yn) * 0.45 * std::exp(-std::pow((zn-0.5)/0.35,2));
      double turb = detail::smooth_turb(x*0.3,y*0.3,z*0.4)*0.15;
      double u = gyre_u + turb*0.14;
      double v = gyre_v + turb*0.14;
      double w = 0.015*std::sin(3.14159*xn*4)*std::sin(3.14159*yn*2)*std::cos(3.14159*zn*2) + turb*0.05;
      double val = (comp==0?u:(comp==1?v:w));
      float f=(float)val; ptr[idx]=(double)f;
    }
  } else if (ds.name=="Nyx") {
    // Cosmology large-scale structure: simplified Gaussian random field with filament bias
    // Use superposition of low-k modes + lognormal transform for density-like velocity.
    #pragma omp parallel for schedule(static)
    for (size_t idx=0; idx<nverts; ++idx){
      int k = idx / ((size_t)nx*ny);
      int rem = idx % ((size_t)nx*ny);
      int j = rem / nx;
      int i = rem % nx;
      double x=i, y=j, z=k;
      double xn = (x - nx/2.0)/nx, yn=(y-ny/2.0)/ny, zn=(z-nz/2.0)/nz;
      double r = std::sqrt(xn*xn+yn*yn+zn*zn)+0.02;
      double mode = 0.22*std::sin(2*3.14159*xn*6)*std::cos(2*3.14159*yn*6)*std::sin(2*3.14159*zn*6)
                  + 0.14*std::sin(2*3.14159*xn*3+yn*2)*std::cos(2*3.14159*zn*4)
                  + 0.09*detail::hash_noise(i/4,j/4,k/4,comp*511)*std::exp(-r*2.2);
      double u = mode + 0.06*detail::smooth_turb(x*0.15,y*0.15,z*0.15);
      double v = 0.9*u + 0.05*detail::smooth_turb(x*0.17+10,y*0.17,z*0.17);
      double w = 0.8*u + 0.05*detail::smooth_turb(x*0.19,y*0.19,z*0.19+10);
      double val = (comp==0?u:(comp==1?v:w));
      // scale to plausible peculiar velocity ~ few hundred km/s -> normalize to ~0.4
      val *= 0.45;
      float f=(float)val; ptr[idx]=(double)f;
    }
  } else {
    // generic stub: swirl
    #pragma omp parallel for schedule(static)
    for (size_t idx=0; idx<nverts; ++idx){
      int k = idx / ((size_t)nx*ny);
      int rem = idx % ((size_t)nx*ny);
      int j = rem / nx;
      int i = rem % nx;
      double x=i, y=j, z=k;
      double cx=nx/2.0, cy=ny/2.0;
      double dx=x-cx, dy=y-cy, r=std::sqrt(dx*dx+dy*dy)+1e-6;
      double turb=detail::smooth_turb(x,y,z);
      double u = -dy/r*0.6 + turb*0.1;
      double v =  dx/r*0.6 + turb*0.1;
      double w =  0.12 + turb*0.05;
      double val=(comp==0?u:(comp==1?v:w));
      float f=(float)val; ptr[idx]=(double)f;
    }
  }
  return out;
}

inline std::map<std::string, ftk::ndarray<double>> make_paper_velocity(const PaperDataset& ds) {
  std::map<std::string, ftk::ndarray<double>> vel;
  vel["u"] = make_paper_field(ds, 0);
  vel["v"] = make_paper_field(ds, 1);
  vel["w"] = make_paper_field(ds, 2);
  return vel;
}

inline void make_paper_velocity_into(const PaperDataset& ds,
                                     std::map<std::string, ftk::ndarray<double>>& out) {
  out.clear();
  out["u"] = make_paper_field(ds, 0);
  out["v"] = make_paper_field(ds, 1);
  out["w"] = make_paper_field(ds, 2);
}

} // namespace ftk2
