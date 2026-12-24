#pragma once
/**
 * @file codata_tracer.hpp
 * @brief CoDATA (Cooperative Data-Driven Particle Advection) tracer.
 *
 * Implements the CoDATA strategy from paper 2612.18765 (10.22x CUDA POP):
 *  - Blocking/tiling particles by spatial proximity to maximize cache reuse.
 *  - OpenMP-parallel execution over blocks (dynamic scheduling).
 *  - Periodic re-binning as particles diverge.
 *
 * correctness contract: trace_many_codata() computes identical ODE steps as
 * ParticleTracer (POP) — same integrators, same velocity interpolation —
 * so endpoints match bitwise if same order, else within 1e-12.
 *
 * No floating-point topological decisions; all floating-point is in
 * continuous ODE integration (as in particle_tracer.hpp).
 */

#include <ftk2/core/mesh.hpp>
#include <ftk2/numeric/integrator.hpp>
#include <ftk2/numeric/velocity_interpolation.hpp>
#include <ftk2/particle/particle_tracer.hpp>

#include <ndarray/ndarray.hh>

#include <array>
#include <vector>
#include <map>
#include <string>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <iostream>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ftk2 {

// ---------------------------------------------------------------------------
// Block binning stats (locality proxy)
// ---------------------------------------------------------------------------
struct CodataBlockStat {
  int step;                    // re-binning step index
  size_t n_active;             // particles still inside
  size_t n_blocks_occupied;    // number of non-empty blocks
  size_t n_blocks_total;       // total blocks in grid
  double avg_occupancy;        // active / occupied_blocks
  size_t max_occupancy;
  size_t min_occupancy;
  double occupancy_stddev;
  size_t n_empty_blocks;
};

struct CodataStats {
  std::vector<CodataBlockStat> history;
  size_t total_rebins = 0;
  // helpers
  double final_avg_occupancy() const {
    if (history.empty()) return 0;
    return history.back().avg_occupancy;
  }
  void print(std::ostream& os = std::cout) const {
    os << "CoDATA block stats (" << history.size() << " rebins):\n";
    for (auto &h : history) {
      os << "  step " << h.step << " active=" << h.n_active
         << " blocks_occ=" << h.n_blocks_occupied << "/" << h.n_blocks_total
         << " avg_occ=" << h.avg_occupancy
         << " max=" << h.max_occupancy << " min=" << h.min_occupancy
         << " std=" << h.occupancy_stddev << "\n";
    }
  }
};

// ---------------------------------------------------------------------------
// Helpers: block index computation (regular mesh)
// ---------------------------------------------------------------------------
inline std::array<int,3> codata_block_coords(
    const std::array<double,3>& pos,
    const std::vector<uint64_t>& dims,
    int block_cells)
{
  std::array<int,3> bc{0,0,0};
  for (int d=0; d<3; ++d) {
    int dim = (d < (int)dims.size()) ? (int)dims[d] : 1;
    // clamp position to domain [0, dim-1]
    double c = pos[d];
    if (c < 0) c = 0;
    if (c > dim-1) c = dim-1;
    int b = (int)std::floor(c / (double)block_cells);
    // n_blocks = ceil(dim / block_cells)
    int nblocks = (dim + block_cells - 1) / block_cells;
    if (b < 0) b=0;
    if (b >= nblocks) b = nblocks-1;
    bc[d]=b;
  }
  return bc;
}

inline uint64_t codata_block_id(
    const std::array<int,3>& bc,
    const std::vector<uint64_t>& dims,
    int block_cells)
{
  int nbx = 1, nby = 1, nbz = 1;
  if (dims.size()>=1) nbx = ((int)dims[0] + block_cells -1)/ block_cells;
  if (dims.size()>=2) nby = ((int)dims[1] + block_cells -1)/ block_cells;
  if (dims.size()>=3) nbz = ((int)dims[2] + block_cells -1)/ block_cells;
  return (uint64_t)bc[0] + (uint64_t)nbx * ((uint64_t)bc[1] + (uint64_t)nby * (uint64_t)bc[2]);
}

inline size_t codata_total_blocks(const std::vector<uint64_t>& dims, int block_cells) {
  int nbx = 1, nby = 1, nbz = 1;
  if (dims.size()>=1) nbx = ((int)dims[0] + block_cells -1)/ block_cells;
  if (dims.size()>=2) nby = ((int)dims[1] + block_cells -1)/ block_cells;
  if (dims.size()>=3) nbz = ((int)dims[2] + block_cells -1)/ block_cells;
  return (size_t)nbx * nby * nbz;
}

// ---------------------------------------------------------------------------
// CoDataTracer
// ---------------------------------------------------------------------------
class CoDataTracer {
public:
  CoDataTracer(const Mesh& mesh,
               const std::map<std::string, ftk::ndarray<double>>& velocity,
               const std::vector<std::string>& comp_names,
               IntegratorType integrator = IntegratorType::RK4,
               double dt = 0.01,
               size_t max_steps = 100,
               int block_cells = 4,
               int rebin_interval = 10)
    : mesh_(mesh),
      interpolator_(mesh, velocity, comp_names),
      integrator_(integrator),
      dt_(dt),
      max_steps_(max_steps),
      block_cells_(block_cells),
      rebin_interval_(rebin_interval)
  {
    // cache dims for regular mesh
    if (auto* reg = dynamic_cast<const RegularSimplicialMesh*>(&mesh_)) {
      dims_ = reg->get_local_dims();
    }
  }

  // Accessors
  int block_cells() const { return block_cells_; }
  void set_block_cells(int bc) { block_cells_ = bc; }
  int rebin_interval() const { return rebin_interval_; }
  void set_rebin_interval(int ri) { rebin_interval_ = ri; }
  IntegratorType integrator() const { return integrator_; }
  double dt() const { return dt_; }
  size_t max_steps() const { return max_steps_; }
  const CodataStats& stats() const { return stats_; }
  CodataStats& mutable_stats() { return stats_; }
  void clear_stats() { stats_ = CodataStats(); }

  // ---------------------------------------------------------------
  // Core: trace many with CoDATA blocking + OpenMP over blocks
  // ---------------------------------------------------------------
  std::vector<ParticleTrajectory> trace_many_codata(
      const std::vector<ParticleSeed>& seeds) const
  {
    // We need mutable stats; cast away const for stats recording
    CoDataTracer* self = const_cast<CoDataTracer*>(this);
    self->clear_stats();

    size_t N = seeds.size();
    // State per particle
    struct ExtState {
      ParticleState<double,3> s;
      bool active = true;
      bool exited = false;
      uint64_t id;
      std::vector<std::array<double,3>> positions;
      std::vector<double> times;
    };
    std::vector<ExtState> states(N);
    for (size_t i=0;i<N;++i) {
      states[i].s.x = seeds[i].position;
      states[i].s.t = 0.0;
      states[i].id = seeds[i].id;
      states[i].positions.push_back(seeds[i].position);
      states[i].times.push_back(0.0);
      // check initial inside using interpolator
      if (!is_inside(states[i].s.x)) {
        states[i].active = false;
        states[i].exited = true;
      }
    }

    // Velocity field lambda (captures interpolator)
    auto velocity_field = [this](const std::array<double,3>& x, double t, std::array<double,3>& v) {
      auto res = interpolator_.find_containing_simplex(x);
      if (res.found) v = interpolator_.interpolate_velocity(res.simplex, res.barycentric);
      else v.fill(0.0);
    };

    // Main stepping loop with periodic rebinning
    for (size_t step=0; step<max_steps_; ++step) {
      // Rebin at interval
      bool do_rebin = (step % (size_t)rebin_interval_ == 0);
      // Also count stats at each rebin
      // Build bins: map block_id -> vector<indices>
      std::map<uint64_t, std::vector<size_t>> bins;
      size_t n_active = 0;
      for (size_t i=0;i<N;++i) if (states[i].active) {
        n_active++;
        auto bc = codata_block_coords(states[i].s.x, dims_, block_cells_);
        uint64_t bid = codata_block_id(bc, dims_, block_cells_);
        bins[bid].push_back(i);
      }

      if (do_rebin) {
        // compute stats
        CodataBlockStat st;
        st.step = (int)step;
        st.n_active = n_active;
        st.n_blocks_total = codata_total_blocks(dims_, block_cells_);
        st.n_blocks_occupied = bins.size();
        st.n_empty_blocks = st.n_blocks_total > st.n_blocks_occupied ? st.n_blocks_total - st.n_blocks_occupied : 0;
        if (!bins.empty()) {
          size_t sum=0, mx=0, mn=SIZE_MAX;
          for (auto &kv: bins) { sum+=kv.second.size(); mx=std::max(mx, kv.second.size()); mn=std::min(mn, kv.second.size()); }
          st.avg_occupancy = (double)sum / (double)bins.size();
          st.max_occupancy = mx;
          st.min_occupancy = mn;
          double var=0;
          for (auto &kv: bins) { double d=(double)kv.second.size()-st.avg_occupancy; var+=d*d; }
          st.occupancy_stddev = std::sqrt(var / bins.size());
        } else {
          st.avg_occupancy = 0; st.max_occupancy=0; st.min_occupancy=0; st.occupancy_stddev=0;
        }
        self->stats_.history.push_back(st);
        self->stats_.total_rebins++;
      }

      if (n_active==0) break;

      // Convert bins to vector for OpenMP
      std::vector<std::vector<size_t>> bin_vec;
      bin_vec.reserve(bins.size());
      for (auto &kv: bins) bin_vec.push_back(std::move(kv.second));

      // Parallel over blocks
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
      for (size_t bi=0; bi<bin_vec.size(); ++bi) {
        auto &indices = bin_vec[bi];
        for (size_t idx : indices) {
          // per-particle step — mimic ParticleTracer::step exactly
          ExtState &es = states[idx];
          if (!es.active) continue;
          // check current position still inside (POP does this at start of step)
          if (!is_inside(es.s.x)) {
            es.active = false;
            es.exited = true;
            continue;
          }
          ParticleState<double,3> next;
          integrate_step(velocity_field, integrator_, es.s, dt_, next);
          // check inside for next position
          if (!is_inside(next.x)) {
            es.active = false;
            es.exited = true;
          } else {
            es.s = next;
          }
        }
      } // end omp parallel

      // After stepping, append positions for active particles (serial to avoid races on vectors)
      for (size_t i=0;i<N;++i) if (states[i].active || (!states[i].active && states[i].exited && states[i].positions.size()==step+1)) {
        // For newly exited we don't push new position (consistent with ParticleTracer)
        // For active, push updated position
        // We need to track which were active before step: we already have updated states[i].s
        // Simpler: if still active, push; if became inactive this step, don't push (matches POP)
        // To mimic POP: only push if step succeeded
        // So check: if states[i].active then push
        if (states[i].active) {
          states[i].positions.push_back(states[i].s.x);
          states[i].times.push_back(states[i].s.t);
        }
      }

      // Early exit if no active
      bool any_active=false;
      for (auto &es: states) if (es.active) { any_active=true; break; }
      if (!any_active) break;
    }

    // Build trajectories
    std::vector<ParticleTrajectory> trajs;
    trajs.reserve(N);
    for (size_t i=0;i<N;++i) {
      ParticleTrajectory tr;
      tr.id = states[i].id;
      tr.positions = states[i].positions;
      tr.times = states[i].times;
      tr.exited_domain = states[i].exited;
      tr.steps_taken = states[i].positions.size() > 0 ? states[i].positions.size()-1 : 0;
      trajs.push_back(std::move(tr));
    }
    return trajs;
  }

  // ---------------------------------------------------------------
  // Naive OpenMP baseline: parallel for over particles, no blocking
  // ---------------------------------------------------------------
  std::vector<ParticleTrajectory> trace_many_omp_naive(
      const std::vector<ParticleSeed>& seeds) const
  {
    // For fairness, implement per-particle full trace in parallel
    size_t N = seeds.size();
    std::vector<ParticleTrajectory> result(N);

    auto velocity_field = [this](const std::array<double,3>& x, double t, std::array<double,3>& v) {
      auto res = interpolator_.find_containing_simplex(x);
      if (res.found) v = interpolator_.interpolate_velocity(res.simplex, res.barycentric);
      else v.fill(0.0);
    };

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t i=0;i<N;++i) {
      const auto &seed = seeds[i];
      ParticleTrajectory traj;
      traj.id = seed.id;
      traj.exited_domain = false;
      traj.steps_taken = 0;
      ParticleState<double,3> state;
      state.x = seed.position;
      state.t = 0.0;
      if (!is_inside(state.x)) {
        traj.exited_domain = true;
        traj.positions.push_back(state.x);
        traj.times.push_back(state.t);
        result[i]=std::move(traj);
        continue;
      }
      traj.positions.push_back(state.x);
      traj.times.push_back(state.t);
      for (size_t step=0; step<max_steps_; ++step) {
        ParticleState<double,3> next;
        integrate_step(velocity_field, integrator_, state, dt_, next);
        if (!is_inside(next.x)) { traj.exited_domain=true; break; }
        state = next;
        traj.positions.push_back(state.x);
        traj.times.push_back(state.t);
        traj.steps_taken++;
      }
      result[i]=std::move(traj);
    }
    return result;
  }

  // ---------------------------------------------------------------
  // Sequential POP baseline (delegates to ParticleTracer logic)
  // ---------------------------------------------------------------
  std::vector<ParticleTrajectory> trace_many_pop(
      const std::vector<ParticleSeed>& seeds) const
  {
    // Reuse ParticleTracer sequential (or implement here)
    std::vector<ParticleTrajectory> result;
    result.reserve(seeds.size());

    auto velocity_field = [this](const std::array<double,3>& x, double t, std::array<double,3>& v) {
      auto res = interpolator_.find_containing_simplex(x);
      if (res.found) v = interpolator_.interpolate_velocity(res.simplex, res.barycentric);
      else v.fill(0.0);
    };

    for (auto &seed: seeds) {
      ParticleTrajectory traj;
      traj.id = seed.id;
      traj.exited_domain = false;
      traj.steps_taken = 0;
      ParticleState<double,3> state;
      state.x = seed.position;
      state.t = 0.0;
      if (!is_inside(state.x)) {
        traj.exited_domain = true;
        traj.positions.push_back(state.x);
        traj.times.push_back(state.t);
        result.push_back(std::move(traj));
        continue;
      }
      traj.positions.push_back(state.x);
      traj.times.push_back(state.t);
      for (size_t step=0; step<max_steps_; ++step) {
        ParticleState<double,3> next;
        integrate_step(velocity_field, integrator_, state, dt_, next);
        if (!is_inside(next.x)) { traj.exited_domain=true; break; }
        state = next;
        traj.positions.push_back(state.x);
        traj.times.push_back(state.t);
        traj.steps_taken++;
      }
      result.push_back(std::move(traj));
    }
    return result;
  }

private:
  const Mesh& mesh_;
  VelocityInterpolator<double,3> interpolator_;
  IntegratorType integrator_;
  double dt_;
  size_t max_steps_;
  int block_cells_;
  int rebin_interval_;
  std::vector<uint64_t> dims_;
  mutable CodataStats stats_;

  bool is_inside(const std::array<double,3>& p) const {
    auto res = interpolator_.find_containing_simplex(p);
    return res.found;
  }
};

// ---------------------------------------------------------------------------
// Synthetic field helpers (particle-tracer format)
// ---------------------------------------------------------------------------
namespace codata_synthetic {

// Generate velocity maps for regular mesh (vertex-indexed 1D arrays)
// Shared utility: compute vertex id from grid coords
inline uint64_t vtx_id(int x, int y, int z, int nx, int ny, int nz) {
  return (uint64_t)x + (uint64_t)nx * ((uint64_t)y + (uint64_t)ny * (uint64_t)z);
}

// Tornado field (mimics ndarray::synthetic_tornado but in particle format)
// Returns map {"u","v","w"} each 1D ndarray size nx*ny*nz
inline std::map<std::string, ftk::ndarray<double>>
make_tornado_field(const RegularSimplicialMesh& mesh)
{
  auto dims = mesh.get_local_dims();
  int nx = dims.size()>=1 ? (int)dims[0] : 1;
  int ny = dims.size()>=2 ? (int)dims[1] : 1;
  int nz = dims.size()>=3 ? (int)dims[2] : 1;
  uint64_t nv = mesh.get_num_vertices();
  ftk::ndarray<double> u(std::vector<size_t>{(size_t)nv});
  ftk::ndarray<double> v(std::vector<size_t>{(size_t)nv});
  ftk::ndarray<double> w(std::vector<size_t>{(size_t)nv});

  // Use time=0 tornado formula
  int time = 0;
  double xdelta = 1.0/(nx-1.0), ydelta=1.0/(ny-1.0), zdelta=1.0/(nz-1.0);
  const double SMALL=1e-11;
  for (int iz=0; iz<nz; ++iz) {
    double z = iz * zdelta;
    double xc = 0.5 + 0.1*sin(0.04*time+10.0*z);
    double yc = 0.5 + 0.1*cos(0.03*time+3.0*z);
    double r = 0.1 + 0.4*z*z + 0.1*z*sin(8.0*z);
    double r2 = 0.2 + 0.1*z;
    for (int iy=0; iy<ny; ++iy) {
      double y = iy * ydelta;
      for (int ix=0; ix<nx; ++ix) {
        double x = ix * xdelta;
        double temp = std::sqrt((y-yc)*(y-yc)+(x-xc)*(x-xc));
        double scale = std::fabs(r - temp);
        if (scale > r2) scale = 0.8 - scale; else scale = 1.0;
        double z0 = 0.1*(0.1 - temp*z);
        if (z0<0) z0=0;
        temp = std::sqrt(temp*temp + z0*z0);
        scale = (r + r2 - temp) * scale / (temp + SMALL);
        scale = scale / (1+z);
        double vx = scale*(y-yc) + 0.1*(x-xc);
        double vy = scale*-(x-xc) + 0.1*(y-yc);
        double vz = scale*z0;
        // map (ix,iy,iz) in mesh x,y,z normalized 0..nx-1 grid coords
        // For particle tracer mesh coords are 0..nx-1 integer; our x,y,z normalized maps 0..1
        // We need to scale: mesh coordinate = (ix/(nx-1))*(nx-1) = ix ; consistent.
        // So vertex id by mesh ordering:
        uint64_t g[4]={(uint64_t)ix,(uint64_t)iy,(uint64_t)iz,0};
        uint64_t id = mesh.grid_index_to_id(g);
        u.f((size_t)id)=vx;
        v.f((size_t)id)=vy;
        w.f((size_t)id)=vz;
      }
    }
  }
  return {{"u",u},{"v",v},{"w",w}};
}

// Swirl field: analytical vortex swirl (circular in xy, twist in z)
inline std::map<std::string, ftk::ndarray<double>>
make_swirl_field(const RegularSimplicialMesh& mesh)
{
  auto dims = mesh.get_local_dims();
  int nx = dims.size()>=1 ? (int)dims[0] : 1;
  int ny = dims.size()>=2 ? (int)dims[1] : 1;
  int nz = dims.size()>=3 ? (int)dims[2] : 1;
  uint64_t nv = mesh.get_num_vertices();
  ftk::ndarray<double> u(std::vector<size_t>{(size_t)nv});
  ftk::ndarray<double> v(std::vector<size_t>{(size_t)nv});
  ftk::ndarray<double> w(std::vector<size_t>{(size_t)nv});
  for (int iz=0; iz<nz; ++iz) for (int iy=0; iy<ny; ++iy) for (int ix=0; ix<nx; ++ix) {
    double fx = double(ix)/double(nx-1), fy=double(iy)/double(ny-1), fz=double(iz)/double(nz-1);
    double cx=fx-0.5, cy=fy-0.5, cz=fz-0.5;
    double r = std::sqrt(cx*cx+cy*cy);
    double theta = std::atan2(cy,cx);
    // swirl: azimuthal + radial + vertical twist
    double mag = 0.2 + 0.5 * std::exp(-r*r*8);
    double ux = -mag * std::sin(theta) + 0.1*cx*cz;
    double vy =  mag * std::cos(theta) + 0.1*cy*cz;
    double wz =  0.15*std::sin(6.283*fz*2) + 0.05*(cx+cy);
    uint64_t g[4]={(uint64_t)ix,(uint64_t)iy,(uint64_t)iz,0};
    uint64_t id = mesh.grid_index_to_id(g);
    u.f((size_t)id)=ux; v.f((size_t)id)=vy; w.f((size_t)id)=wz;
  }
  return {{"u",u},{"v",v},{"w",w}};
}

// Double gyre field extended to 3D (xy double gyre + weak z)
// domain [0,2]x[0,1]x[0,1] mapped to mesh
inline std::map<std::string, ftk::ndarray<double>>
make_double_gyre_field(const RegularSimplicialMesh& mesh, double t=0.0, double A=0.1, double omega=M_PI*0.2, double epsilon=0.25)
{
  auto dims = mesh.get_local_dims();
  int nx = dims.size()>=1 ? (int)dims[0] : 1;
  int ny = dims.size()>=2 ? (int)dims[1] : 1;
  int nz = dims.size()>=3 ? (int)dims[2] : 1;
  uint64_t nv = mesh.get_num_vertices();
  ftk::ndarray<double> u(std::vector<size_t>{(size_t)nv});
  ftk::ndarray<double> v(std::vector<size_t>{(size_t)nv});
  ftk::ndarray<double> w(std::vector<size_t>{(size_t)nv});
  auto double_gyre_uv = [&](double x, double y, double tt) {
    double a = epsilon * sin(omega*tt);
    double b = 1 - 2*epsilon*sin(omega*tt);
    auto f = a*x*x + b*x;
    auto dfdx = 2*a*x + b;
    double uu = -M_PI*A*sin(M_PI*f)*cos(M_PI*y);
    double vv =  M_PI*A*cos(M_PI*f)*sin(M_PI*y)*dfdx;
    return std::array<double,2>{uu,vv};
  };
  for (int iz=0; iz<nz; ++iz) for (int iy=0; iy<ny; ++iy) for (int ix=0; ix<nx; ++ix) {
    double x = (double(ix)/double(nx-1))*2.0;
    double y = (double(iy)/double(ny-1));
    // double z = (double(iz)/double(nz-1));
    auto uv = double_gyre_uv(x,y,t);
    double wz = 0.02*sin(6.283*double(iz)/double(nz-1));
    uint64_t g[4]={(uint64_t)ix,(uint64_t)iy,(uint64_t)iz,0};
    uint64_t id = mesh.grid_index_to_id(g);
    u.f((size_t)id)=uv[0]; v.f((size_t)id)=uv[1]; w.f((size_t)id)=wz;
  }
  return {{"u",u},{"v",v},{"w",w}};
}

// ABC flow (steady, 3D)
inline std::map<std::string, ftk::ndarray<double>>
make_abc_field(const RegularSimplicialMesh& mesh, double A=std::sqrt(3.0), double B=std::sqrt(2.0), double C=1.0)
{
  auto dims = mesh.get_local_dims();
  int nx = dims.size()>=1 ? (int)dims[0] : 1;
  int ny = dims.size()>=2 ? (int)dims[1] : 1;
  int nz = dims.size()>=3 ? (int)dims[2] : 1;
  uint64_t nv = mesh.get_num_vertices();
  ftk::ndarray<double> u(std::vector<size_t>{(size_t)nv});
  ftk::ndarray<double> v(std::vector<size_t>{(size_t)nv});
  ftk::ndarray<double> w(std::vector<size_t>{(size_t)nv});
  for (int iz=0; iz<nz; ++iz) for (int iy=0; iy<ny; ++iy) for (int ix=0; ix<nx; ++ix) {
    double x = (double(ix)/double(nx-1))*2*M_PI;
    double y = (double(iy)/double(ny-1))*2*M_PI;
    double z = (double(iz)/double(nz-1))*2*M_PI;
    double ux = A*sin(z) + C*cos(y);
    double vy = B*sin(x) + A*cos(z);
    double vz = C*sin(y) + B*cos(x);
    uint64_t g[4]={(uint64_t)ix,(uint64_t)iy,(uint64_t)iz,0};
    uint64_t id = mesh.grid_index_to_id(g);
    u.f((size_t)id)=ux; v.f((size_t)id)=vy; w.f((size_t)id)=vz;
  }
  return {{"u",u},{"v",v},{"w",w}};
}

} // namespace codata_synthetic

} // namespace ftk2
