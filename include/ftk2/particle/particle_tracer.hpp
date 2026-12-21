#pragma once

/**
 * @file particle_tracer.hpp
 * @brief Lagrangian particle tracer for M4 (Stable FFF / particles).
 *
 * Integrates massless particles through a velocity vector field defined on
 * a mesh, using RK1 or RK4 integration with simplicial velocity interpolation.
 *
 * Particle tracing is a continuous ODE integration task — all topological
 * decisions (containing-simplex search) use integer grid arithmetic for
 * regular meshes, and the floating-point math is confined to the integration
 * step itself, consistent with CLAUDE.md constraints.
 */

#include <ftk2/core/complex.hpp>
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/feature.hpp>
#include <ftk2/high_level/tracking_config.hpp>
#include <ftk2/numeric/integrator.hpp>
#include <ftk2/numeric/velocity_interpolation.hpp>

#include <ndarray/ndarray.hh>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ftk2 {

/**
 * @brief A single particle trajectory: time-ordered positions.
 */
struct ParticleTrajectory {
    uint64_t id;                          ///< Unique particle ID
    std::vector<std::array<double, 3>> positions;  ///< Position at each step
    std::vector<double> times;            ///< Time at each step
    bool exited_domain;                   ///< True if particle left the mesh
    size_t steps_taken;                   ///< Number of integration steps
};

/**
 * @brief Particle seeding specification.
 */
struct ParticleSeed {
    std::array<double, 3> position;  ///< Seed position
    uint64_t id;                     ///< Particle ID
};

/**
 * @brief ParticleTracer: integrates particles through a velocity field.
 *
 * The velocity field is provided as named ndarrays (one per component),
 * matching ftk2's field representation.
 */
class ParticleTracer {
public:
    /**
     * @brief Construct tracer.
     * @param mesh        The mesh (must outlive this tracer).
     * @param velocity    Map of component name -> ndarray of vertex values.
     * @param comp_names  Ordered component names (e.g. {"u","v","w"} for 3D).
     * @param integrator  Integrator type (RK1 or RK4).
     * @param dt          Time step.
     * @param max_steps   Maximum number of integration steps.
     */
    ParticleTracer(const Mesh& mesh,
                   const std::map<std::string, ftk::ndarray<double>>& velocity,
                   const std::vector<std::string>& comp_names,
                   IntegratorType integrator = IntegratorType::RK4,
                   double dt = 0.01,
                   size_t max_steps = 1000);

    /**
     * @brief Trace a single particle from a seed position.
     * Stops when the particle exits the domain or max_steps is reached.
     */
    ParticleTrajectory trace(const ParticleSeed& seed) const;

    /**
     * @brief Trace multiple particles from a list of seeds.
     */
    std::vector<ParticleTrajectory> trace_many(const std::vector<ParticleSeed>& seeds) const;

    /**
     * @brief Trace particles seeded on a regular grid over the mesh domain.
     * @param nx, ny, nz  Grid resolution per spatial dimension.
     */
    std::vector<ParticleTrajectory> trace_grid(int nx, int ny, int nz = 1) const;

    /**
     * @brief Convert trajectories to a FeatureComplex for output.
     * Each trajectory becomes a 1D track (line connectivity).
     */
    FeatureComplex trajectories_to_complex(
        const std::vector<ParticleTrajectory>& trajectories) const;

    IntegratorType integrator() const { return integrator_; }
    double dt() const { return dt_; }
    size_t max_steps() const { return max_steps_; }

private:
    const Mesh& mesh_;
    VelocityInterpolator<double, 3> interpolator_;
    IntegratorType integrator_;
    double dt_;
    size_t max_steps_;

    // Advance one step; returns false if particle exits domain
    bool step(ParticleState<double, 3>& state) const;

    // Check if a point is inside the mesh domain
    bool is_inside(const std::array<double, 3>& point) const;
};

} // namespace ftk2
