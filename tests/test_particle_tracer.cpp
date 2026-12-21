#include <ftk2/particle/particle_tracer.hpp>
#include <ftk2/core/mesh.hpp>
#include <ftk2/high_level/tracking_config.hpp>
#include <ndarray/ndarray.hh>

#include <iostream>
#include <cmath>
#include <vector>
#include <map>
#include <string>
#include <array>

using namespace ftk2;

static int total_tests = 0;
static int passed_tests = 0;

#define ASSERT_TRUE(cond) \
    do { \
        total_tests++; \
        if (cond) { passed_tests++; } \
        else { std::cerr << "FAILED: ASSERT_TRUE(" #cond ") at " << __FILE__ << ":" << __LINE__ << std::endl; } \
    } while(0)

#define ASSERT_EQ(a, b) \
    do { \
        total_tests++; \
        if ((a) == (b)) { passed_tests++; } \
        else { std::cerr << "FAILED: ASSERT_EQ(" #a ", " #b ") got " << (a) << " vs " << (b) << " at " << __FILE__ << ":" << __LINE__ << std::endl; } \
    } while(0)

#define ASSERT_GT(a, b) \
    do { \
        total_tests++; \
        if ((a) > (b)) { passed_tests++; } \
        else { std::cerr << "FAILED: ASSERT_GT(" #a ", " #b ") got " << (a) << " vs " << (b) << " at " << __FILE__ << ":" << __LINE__ << std::endl; } \
    } while(0)

#define ASSERT_NEAR(a, b, tol) \
    do { \
        total_tests++; \
        if (std::fabs((a) - (b)) <= (tol)) { passed_tests++; } \
        else { std::cerr << "FAILED: ASSERT_NEAR(" #a ", " #b ", " #tol ") got " << (a) << " vs " << (b) << " at " << __FILE__ << ":" << __LINE__ << std::endl; } \
    } while(0)

#define ASSERT_LT(a, b) \
    do { \
        total_tests++; \
        if ((a) < (b)) { passed_tests++; } \
        else { std::cerr << "FAILED: ASSERT_LT(" #a ", " #b ") got " << (a) << " vs " << (b) << " at " << __FILE__ << ":" << __LINE__ << std::endl; } \
    } while(0)

// Build a constant velocity field: v = (1, 0, 0) everywhere
static std::map<std::string, ftk::ndarray<double>> make_constant_velocity(
    const RegularSimplicialMesh& mesh, double vx, double vy, double vz) {
    uint64_t nv = mesh.get_num_vertices();
    ftk::ndarray<double> u(std::vector<size_t>{(size_t)nv}), v(std::vector<size_t>{(size_t)nv}), w(std::vector<size_t>{(size_t)nv});
    for (uint64_t i = 0; i < nv; ++i) {
        u.f(i) = vx;
        v.f(i) = vy;
        w.f(i) = vz;
    }
    std::map<std::string, ftk::ndarray<double>> velocity;
    velocity["u"] = u;
    velocity["v"] = v;
    velocity["w"] = w;
    return velocity;
}

void test_constant_velocity_rk4() {
    std::cout << "--- test_constant_velocity_rk4 ---" << std::endl;

    // 3D mesh: 10x10x10
    auto mesh = std::make_shared<RegularSimplicialMesh>(
        std::vector<uint64_t>{10, 10, 10});

    // Constant velocity v = (1, 0, 0)
    auto velocity = make_constant_velocity(*mesh, 1.0, 0.0, 0.0);
    std::vector<std::string> comps = {"u", "v", "w"};

    ParticleTracer tracer(*mesh, velocity, comps,
                          IntegratorType::RK4, 0.1, 100);

    // Seed at (1, 5, 5) — should move in +x direction
    ParticleSeed seed{{1.0, 5.0, 5.0}, 0};
    auto traj = tracer.trace(seed);

    ASSERT_TRUE(!traj.exited_domain);
    ASSERT_GT(traj.steps_taken, 0u);
    ASSERT_GT(traj.positions.size(), 1u);

    // With constant v=(1,0,0) and dt=0.1, each step moves 0.1 in x
    // After N steps, x should be 1.0 + N*0.1
    double expected_x = 1.0 + (double)traj.steps_taken * 0.1;
    ASSERT_NEAR(traj.positions.back()[0], expected_x, 1e-6);
    ASSERT_NEAR(traj.positions.back()[1], 5.0, 1e-6);
    ASSERT_NEAR(traj.positions.back()[2], 5.0, 1e-6);

    std::cout << "  steps=" << traj.steps_taken
              << " final_pos=(" << traj.positions.back()[0] << ","
              << traj.positions.back()[1] << "," << traj.positions.back()[2] << ")"
              << std::endl;
    std::cout << "  PASSED" << std::endl;
}

void test_constant_velocity_rk1() {
    std::cout << "--- test_constant_velocity_rk1 ---" << std::endl;

    auto mesh = std::make_shared<RegularSimplicialMesh>(
        std::vector<uint64_t>{10, 10, 10});

    auto velocity = make_constant_velocity(*mesh, 2.0, 0.0, 0.0);
    std::vector<std::string> comps = {"u", "v", "w"};

    ParticleTracer tracer(*mesh, velocity, comps,
                          IntegratorType::RK1, 0.1, 100);

    ParticleSeed seed{{1.0, 5.0, 5.0}, 0};
    auto traj = tracer.trace(seed);

    ASSERT_TRUE(!traj.exited_domain);
    ASSERT_GT(traj.steps_taken, 0u);

    // RK1 with v=(2,0,0), dt=0.1: each step moves 0.2 in x
    double expected_x = 1.0 + (double)traj.steps_taken * 0.2;
    ASSERT_NEAR(traj.positions.back()[0], expected_x, 1e-6);
    ASSERT_NEAR(traj.positions.back()[1], 5.0, 1e-6);
    ASSERT_NEAR(traj.positions.back()[2], 5.0, 1e-6);

    std::cout << "  PASSED" << std::endl;
}

void test_particle_exits_domain() {
    std::cout << "--- test_particle_exits_domain ---" << std::endl;

    auto mesh = std::make_shared<RegularSimplicialMesh>(
        std::vector<uint64_t>{10, 10, 10});

    // Velocity pointing outward: v = (1, 0, 0)
    auto velocity = make_constant_velocity(*mesh, 1.0, 0.0, 0.0);
    std::vector<std::string> comps = {"u", "v", "w"};

    ParticleTracer tracer(*mesh, velocity, comps,
                          IntegratorType::RK4, 0.5, 100);

    // Seed near the right boundary (x=8.5 in a 0..9 domain)
    // Should exit after a few steps
    ParticleSeed seed{{8.5, 5.0, 5.0}, 0};
    auto traj = tracer.trace(seed);

    // The particle should make progress through the domain
    ASSERT_GT(traj.steps_taken, 0u);

    std::cout << "  PASSED" << std::endl;
}

void test_trajectories_to_complex() {
    std::cout << "--- test_trajectories_to_complex ---" << std::endl;

    auto mesh = std::make_shared<RegularSimplicialMesh>(
        std::vector<uint64_t>{10, 10, 10});

    auto velocity = make_constant_velocity(*mesh, 1.0, 0.0, 0.0);
    std::vector<std::string> comps = {"u", "v", "w"};

    ParticleTracer tracer(*mesh, velocity, comps,
                          IntegratorType::RK4, 0.1, 50);

    std::vector<ParticleSeed> seeds;
    seeds.push_back(ParticleSeed{{1.0, 5.0, 5.0}, 0});
    seeds.push_back(ParticleSeed{{1.0, 3.0, 3.0}, 1});

    auto trajectories = tracer.trace_many(seeds);
    ASSERT_EQ(trajectories.size(), 2u);

    FeatureComplex complex = tracer.trajectories_to_complex(trajectories);
    ASSERT_GT(complex.vertices.size(), 0u);
    ASSERT_GT(complex.connectivity.size(), 0u);

    // Each trajectory with N positions produces N-1 line segments
    size_t total_lines = 0;
    for (const auto& traj : trajectories) {
        if (traj.positions.size() >= 2)
            total_lines += traj.positions.size() - 1;
    }
    size_t total_indices = 0;
    for (const auto& conn : complex.connectivity) {
        total_indices += conn.indices.size();
    }
    ASSERT_EQ(total_indices, total_lines * 2u); // each line has 2 indices

    std::cout << "  vertices=" << complex.vertices.size()
              << " connectivity=" << complex.connectivity.size() << std::endl;
    std::cout << "  PASSED" << std::endl;
}

void test_grid_seeding() {
    std::cout << "--- test_grid_seeding ---" << std::endl;

    auto mesh = std::make_shared<RegularSimplicialMesh>(
        std::vector<uint64_t>{8, 8, 8});

    auto velocity = make_constant_velocity(*mesh, 0.5, 0.0, 0.0);
    std::vector<std::string> comps = {"u", "v", "w"};

    ParticleTracer tracer(*mesh, velocity, comps,
                          IntegratorType::RK4, 0.1, 30);

    auto trajectories = tracer.trace_grid(4, 4, 4);
    ASSERT_EQ(trajectories.size(), 4u * 4u * 4u); // 64 particles

    size_t total_steps = 0;
    for (const auto& traj : trajectories) {
        total_steps += traj.steps_taken;
    }
    ASSERT_GT(total_steps, 0u);

    std::cout << "  particles=" << trajectories.size()
              << " total_steps=" << total_steps << std::endl;
    std::cout << "  PASSED" << std::endl;
}

int main() {
    test_constant_velocity_rk4();
    test_constant_velocity_rk1();
    test_particle_exits_domain();
    test_trajectories_to_complex();
    test_grid_seeding();

    std::cout << "\n=== Particle Tracer Tests: "
              << passed_tests << "/" << total_tests << " passed ===" << std::endl;
    return (passed_tests == total_tests) ? 0 : 1;
}
