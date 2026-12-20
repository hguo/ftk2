#include <ftk2/high_level/feature_tracker.hpp>
#include <ftk2/high_level/tracking_config.hpp>
#include <ftk2/core/mesh.hpp>
#include <ndarray/ndarray.hh>
#include <iostream>
#include <cmath>

using namespace ftk2;

// Build synthetic ExactPV field: circular PV curve at z=cz, radius=R
// Same construction as exact_pv_simple.cpp but with 2 timesteps
void build_pv_fields(int N, int NT, ftk::ndarray<double>& u, ftk::ndarray<double>& v) {
    u = ftk::ndarray<double>({3, (size_t)N, (size_t)N, (size_t)N, (size_t)NT});
    v = ftk::ndarray<double>({3, (size_t)N, (size_t)N, (size_t)N, (size_t)NT});
    double cx = N/2.0+0.1, cy=N/2.0+0.1, cz=N/2.0;
    double radius=N/3.0;
    for(int t=0;t<NT;++t) for(int z=0;z<N;++z) for(int y=0;y<N;++y) for(int x=0;x<N;++x){
        double dx=x-cx, dy=y-cy, dz=z-cz - t*0.2;
        double r_xy=std::sqrt(dx*dx+dy*dy)+0.01;
        double theta=std::atan2(dy,dx);
        double ux=std::cos(theta+0.1*dz), uy=std::sin(theta+0.1*dz), uz=0.3+0.1*std::cos(2*theta);
        double dist_to_circle=r_xy-radius, dist_to_plane=dz;
        double vx=ux+dist_to_circle*dx/r_xy, vy=uy+dist_to_circle*dy/r_xy, vz=uz+0.2*dist_to_plane;
        u.f(0,x,y,z,t)=ux; u.f(1,x,y,z,t)=uy; u.f(2,x,y,z,t)=uz;
        v.f(0,x,y,z,t)=vx; v.f(1,x,y,z,t)=vy; v.f(2,x,y,z,t)=vz;
    }
}

int main(){
    std::cout<<"=== ExactPV High-Level API Demo ===\n";
    const int N=16, NT=3;

    // Build synthetic paired fields
    ftk::ndarray<double> u, v;
    build_pv_fields(N, NT, u, v);
    std::cout<<"Built synthetic fields: u [3,"<<N<<","<<N<<","<<N<<","<<NT<<"] v [3,"<<N<<","<<N<<","<<N<<","<<NT<<"]\n";

    // Manually test low-level reference (direct engine with ExactPV)
    {
        std::cout<<"\n[Low-level reference] Direct ExactPVPredicate engine...\n";
        std::map<std::string, ftk::ndarray<double>> data;
        // Concatenate manually for low-level
        ftk::ndarray<double> uv({6,(size_t)N,(size_t)N,(size_t)N,(size_t)NT});
        for(int t=0;t<NT;++t) for(int z=0;z<N;++z) for(int y=0;y<N;++y) for(int x=0;x<N;++x){
            uv.f(0,x,y,z,t)=u.f(0,x,y,z,t); uv.f(1,x,y,z,t)=u.f(1,x,y,z,t); uv.f(2,x,y,z,t)=u.f(2,x,y,z,t);
            uv.f(3,x,y,z,t)=v.f(0,x,y,z,t); uv.f(4,x,y,z,t)=v.f(1,x,y,z,t); uv.f(5,x,y,z,t)=v.f(2,x,y,z,t);
        }
        data["uv"]=uv;
        auto spatial = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{(uint64_t)N,(uint64_t)N,(uint64_t)N});
        auto mesh = std::make_shared<ExtrudedSimplicialMesh>(spatial, NT-1);
        ExactPVPredicate<double> pred;
        pred.vector_var_name="uv";
        SimplicialEngine<double, ExactPVPredicate<double>> engine(mesh, pred);
        engine.execute(data);
        auto cplx=engine.get_complex();
        std::cout<<"  Low-level found "<<cplx.vertices.size()<<" punctures\n";
    }

    // High-level path: construct config programmatically and test parsing
    std::cout<<"\n[High-level] Testing TrackingConfig for ExactPV...\n";
    TrackingConfig cfg;
    cfg.feature=FeatureType::ExactParallelVectors;
    cfg.dimension=3;
    cfg.input.type=InputType::PairedVectors;
    cfg.input.vector_u="velocity";
    cfg.input.vector_v="vorticity";
    cfg.data.source=DataSourceType::Arrays; // arrays path (future API)
    cfg.execution.precision=Precision::Double;
    cfg.execution.backend=Backend::CPU;
    cfg.mesh.type=MeshType::Regular;
    cfg.mesh.dimensions={N,N,N};
    cfg.output.filename="/tmp/exactpv_hl_demo.txt";
    cfg.output.format="text";

    std::cout<<"  Feature: "<<TrackingConfig::feature_type_to_string(cfg.feature)<<"\n";
    std::cout<<"  Aliases:";
    for(auto s: {"exact_parallel_vectors","exact_pv","epv","parallel_vectors"}){
        auto ft=TrackingConfig::parse_feature_type(s);
        std::cout<<" "<<s<<"="<<(ft==FeatureType::ExactParallelVectors?"ok":"fail");
    }
    std::cout<<"\n";

    // Write example YAML and read back (roundtrip)
    std::string yaml_path="/tmp/exactpv_hl_roundtrip.yaml";
    cfg.to_yaml(yaml_path);
    std::cout<<"  Wrote config to "<<yaml_path<<"\n";
    auto cfg2=TrackingConfig::from_yaml(yaml_path);
    std::cout<<"  Roundtrip feature: "<<TrackingConfig::feature_type_to_string(cfg2.feature)<<" "
             <<(cfg2.feature==cfg.feature?"PASS":"FAIL")<<"\n";
    std::cout<<"  Roundtrip vector_u: "<<cfg2.input.vector_u<<" "
             <<(cfg2.input.vector_u==cfg.input.vector_u?"PASS":"FAIL")<<"\n";

    std::cout<<"\nDemo complete — ExactPV high-level API is wired.\n";
    std::cout<<"To run full tracking via YAML, use:\n";
    std::cout<<"  ./ftk2_high_level_tracking_test examples/exact_pv_highlevel.yaml\n";
    std::cout<<"(requires paired-vector stream data)\n";
    return 0;
}
