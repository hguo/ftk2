#include <ftk2/particle/particle_tracer.hpp>
#include <ftk2/particle/codata_tracer.hpp>
#include <ftk2/core/mesh.hpp>
#include <ndarray/ndarray.hh>

#include <iostream>
#include <cmath>
#include <random>

using namespace ftk2;

static int total_tests = 0;
static int passed_tests = 0;

#define ASSERT_TRUE(cond) do { total_tests++; if (cond) passed_tests++; else std::cerr << "FAILED: ASSERT_TRUE(" #cond ") at " << __FILE__ << ":" << __LINE__ << std::endl; } while(0)
#define ASSERT_EQ(a,b) do { total_tests++; if ((a)==(b)) passed_tests++; else std::cerr << "FAILED: ASSERT_EQ(" #a "," #b ") got " << (a) << " vs " << (b) << " at " << __FILE__ << ":" << __LINE__ << std::endl; } while(0)
#define ASSERT_NEAR(a,b,tol) do { total_tests++; if (std::fabs((a)-(b)) <= (tol)) passed_tests++; else std::cerr << "FAILED: ASSERT_NEAR(" #a "," #b ") got " << (a) << " vs " << (b) << " diff=" << std::fabs((a)-(b)) << " at " << __FILE__ << ":" << __LINE__ << std::endl; } while(0)

static std::map<std::string, ftk::ndarray<double>> make_constant_velocity(
    const RegularSimplicialMesh& mesh, double vx, double vy, double vz) {
    uint64_t nv = mesh.get_num_vertices();
    ftk::ndarray<double> u(std::vector<size_t>{(size_t)nv}), v(std::vector<size_t>{(size_t)nv}), w(std::vector<size_t>{(size_t)nv});
    for (uint64_t i=0;i<nv;++i){ u.f(i)=vx; v.f(i)=vy; w.f(i)=vz; }
    return {{"u",u},{"v",v},{"w",w}};
}

static std::map<std::string, ftk::ndarray<double>> make_swirl_velocity(
    const RegularSimplicialMesh& mesh) {
    uint64_t nv = mesh.get_num_vertices();
    ftk::ndarray<double> u(std::vector<size_t>{(size_t)nv}), v(std::vector<size_t>{(size_t)nv}), w(std::vector<size_t>{(size_t)nv});
    // swirl around center (5,5): v = (-(y-5), x-5, 0.2)
    for (uint64_t i=0;i<nv;++i){
        auto coords = mesh.get_vertex_coordinates(i);
        double x = coords[0], y = coords[1];
        u.f(i) = -(y - 5.0) * 0.2;
        v.f(i) =  (x - 5.0) * 0.2;
        w.f(i) = 0.1;
    }
    return {{"u",u},{"v",v},{"w",w}};
}

void test_block_id() {
    std::cout << "--- test_block_id ---" << std::endl;
    auto mesh = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{10,10,10});
    auto vel = make_constant_velocity(*mesh, 1,0,0);
    CoDataConfig cfg; cfg.block_size = 4.0; cfg.use_openmp = false;
    CoDataTracer tracer(*mesh, vel, {"u","v","w"}, IntegratorType::RK4, 0.1, 10, cfg);
    BlockId b1 = tracer.block_id_for({0.1, 0.1, 0.1});
    ASSERT_EQ(b1.ix, 0); ASSERT_EQ(b1.iy, 0); ASSERT_EQ(b1.iz, 0);
    BlockId b2 = tracer.block_id_for({4.1, 8.5, 3.9});
    ASSERT_EQ(b2.ix, 1); ASSERT_EQ(b2.iy, 2); ASSERT_EQ(b2.iz, 0);
    BlockId b3 = tracer.block_id_for({8.0, 8.0, 8.0});
    ASSERT_EQ(b3.ix, 2); ASSERT_EQ(b3.iy, 2); ASSERT_EQ(b3.iz, 2);
    // negative floor check
    BlockId b4 = tracer.block_id_for({-0.1, -0.1, -0.1});
    ASSERT_EQ(b4.ix, -1);
    std::cout << "  PASSED" << std::endl;
}

void test_codata_vs_pop_constant() {
    std::cout << "--- test_codata_vs_pop_constant (1k particles) ---" << std::endl;
    auto mesh = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{16,16,16});
    auto vel = make_constant_velocity(*mesh, 1.0, 0.2, 0.1);
    std::vector<std::string> comps={"u","v","w"};

    ParticleTracer pop(*mesh, vel, comps, IntegratorType::RK4, 0.05, 50);
    CoDataConfig cfg; cfg.block_size=4.0; cfg.use_openmp=false; cfg.verbose=0;
    CoDataTracer codata(*mesh, vel, comps, IntegratorType::RK4, 0.05, 50, cfg);

    // 10x10x10 = 1000 particles grid-seeded in 2..14 region
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(2.0, 12.0);
    std::vector<ParticleSeed> seeds;
    for (int i=0;i<1000;++i){
        seeds.push_back(ParticleSeed{{dist(rng), dist(rng), dist(rng)}, (uint64_t)i});
    }

    auto pop_trajs = pop.trace_many(seeds);
    auto codata_trajs = codata.trace_many(seeds);

    ASSERT_EQ(pop_trajs.size(), codata_trajs.size());
    double max_err = 0;
    for (size_t i=0;i<pop_trajs.size();++i){
        ASSERT_EQ(pop_trajs[i].steps_taken, codata_trajs[i].steps_taken);
        ASSERT_EQ(pop_trajs[i].exited_domain, codata_trajs[i].exited_domain);
        ASSERT_EQ(pop_trajs[i].positions.size(), codata_trajs[i].positions.size());
        for (size_t j=0;j<pop_trajs[i].positions.size();++j){
            for (int d=0;d<3;++d){
                double diff = std::fabs(pop_trajs[i].positions[j][d] - codata_trajs[i].positions[j][d]);
                if (diff > max_err) max_err = diff;
                ASSERT_NEAR(pop_trajs[i].positions[j][d], codata_trajs[i].positions[j][d], 1e-9);
            }
        }
    }
    std::cout << "  max_endpoint_error=" << max_err << std::endl;
    std::cout << "  blocks=" << codata.last_num_blocks() << " reuses=" << codata.last_cache_reuses() << std::endl;
    std::cout << "  PASSED" << std::endl;
}

void test_codata_vs_pop_swirl() {
    std::cout << "--- test_codata_vs_pop_swirl (1k particles) ---" << std::endl;
    auto mesh = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{20,20,10});
    auto vel = make_swirl_velocity(*mesh);
    std::vector<std::string> comps={"u","v","w"};
    ParticleTracer pop(*mesh, vel, comps, IntegratorType::RK4, 0.1, 80);
    CoDataConfig cfg; cfg.block_size=4.0; cfg.use_openmp=true; cfg.verbose=0;
    CoDataTracer codata(*mesh, vel, comps, IntegratorType::RK4, 0.1, 80, cfg);

    std::mt19937 rng(123);
    std::uniform_real_distribution<double> dx(2.0, 18.0), dy(2.0, 18.0), dz(1.0, 8.0);
    std::vector<ParticleSeed> seeds;
    for (int i=0;i<1000;++i) seeds.push_back(ParticleSeed{{dx(rng), dy(rng), dz(rng)}, (uint64_t)i});

    auto pop_trajs = pop.trace_many(seeds);
    auto codata_trajs = codata.trace_many(seeds);
    double max_err=0;
    for (size_t i=0;i<pop_trajs.size();++i){
        size_t n = std::min(pop_trajs[i].positions.size(), codata_trajs[i].positions.size());
        for (size_t j=0;j<n;++j) for(int d=0;d<3;++d){
            double diff = std::fabs(pop_trajs[i].positions[j][d]-codata_trajs[i].positions[j][d]);
            if(diff>max_err) max_err=diff;
            ASSERT_NEAR(pop_trajs[i].positions[j][d], codata_trajs[i].positions[j][d], 1e-9);
        }
    }
    std::cout << "  max_error=" << max_err << " blocks=" << codata.last_num_blocks() << std::endl;
    std::cout << "  PASSED" << std::endl;
}

void test_codata_rk1() {
    std::cout << "--- test_codata_rk1 ---" << std::endl;
    auto mesh = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{10,10,10});
    auto vel = make_constant_velocity(*mesh, 2.0, 0.0, 0.0);
    ParticleTracer pop(*mesh, vel, {"u","v","w"}, IntegratorType::RK1, 0.1, 20);
    CoDataConfig cfg; cfg.block_size=8.0; cfg.use_openmp=false;
    CoDataTracer codata(*mesh, vel, {"u","v","w"}, IntegratorType::RK1, 0.1, 20, cfg);
    std::vector<ParticleSeed> seeds = {ParticleSeed{{1.0,5.0,5.0},0}, ParticleSeed{{2.0,3.0,3.0},1}};
    auto a = pop.trace_many(seeds);
    auto b = codata.trace_many(seeds);
    for (size_t i=0;i<a.size();++i)
        for(size_t j=0;j<a[i].positions.size();++j)
            for(int d=0;d<3;++d) ASSERT_NEAR(a[i].positions[j][d], b[i].positions[j][d], 1e-9);
    std::cout << "  PASSED" << std::endl;
}

void test_trace_grid() {
    std::cout << "--- test_trace_grid ---" << std::endl;
    auto mesh = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{8,8,8});
    auto vel = make_constant_velocity(*mesh, 0.5, 0.0, 0.0);
    CoDataConfig cfg; cfg.block_size=4.0; cfg.use_openmp=true;
    CoDataTracer tracer(*mesh, vel, {"u","v","w"}, IntegratorType::RK4, 0.1, 20, cfg);
    auto trajs = tracer.trace_grid(4,4,4);
    ASSERT_EQ(trajs.size(), 64u);
    std::cout << "  particles=" << trajs.size() << " blocks=" << tracer.last_num_blocks() << std::endl;
    std::cout << "  PASSED" << std::endl;
}

int main(){
    test_block_id();
    test_codata_vs_pop_constant();
    test_codata_vs_pop_swirl();
    test_codata_rk1();
    test_trace_grid();
    std::cout << "\n=== CoDATA Tracer Tests: " << passed_tests << "/" << total_tests << " passed ===" << std::endl;
    return (passed_tests==total_tests)?0:1;
}
