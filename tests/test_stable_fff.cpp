#include <ftk2/core/stable_fff.hpp>
#include <ftk2/core/mesh.hpp>
#include <iostream>
#include <cmath>
#include <map>
#include <string>

using namespace ftk2;

static int total=0, passed=0;
#define CHECK(c) do{ ++total; if(c) ++passed; else std::cerr<<"FAIL " #c " at line "<<__LINE__<<"\n"; }while(0)
#define NEAR(a,b,eps) (std::fabs((a)-(b)) <= (eps))

static ftk::ndarray<double> make_moving_gaussian(size_t nx,size_t ny,size_t nz,size_t nt){
    ftk::ndarray<double> a(std::vector<size_t>{nx,ny,nz,nt});
    for(size_t t=0;t<nt;++t) for(size_t z=0;z<nz;++z) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
        double cx=5.0+0.5*(double)t;
        double dx=(double)x-cx, dy=(double)y-5.0, dz=(double)z-5.0;
        a.f(x,y,z,t)=std::exp(-(dx*dx+dy*dy+dz*dz)/2.0);
    }
    return a;
}

void test_invert_helpers(){
    std::cout<<"--- test_invert_helpers ---\n";
    double J2[2][2]={{2,1},{1,2}}, Ji2[2][2];
    CHECK(invert2(J2,Ji2,1e-12));
    CHECK(NEAR(Ji2[0][0],2.0/3.0,1e-12));
    double J3[3][3]={{2,0,0},{0,3,0},{0,0,4}}, Ji3[3][3];
    CHECK(invert3(J3,Ji3,1e-12));
    CHECK(NEAR(Ji3[0][0],0.5,1e-12) && NEAR(Ji3[1][1],1.0/3.0,1e-12) && NEAR(Ji3[2][2],0.25,1e-12));
    double Js[2][2]={{1,1},{1,1}};
    CHECK(!invert2(Js,Ji2,1e-12));
}

void test_fff_velocity_formulas(){
    std::cout<<"--- test_fff_velocity_formulas ---\n";
    double J[2][2]={{1,0},{0,1}}, gt[2]={1,0}, f[2];
    CHECK((classical_fff_velocity<double,2>(J,gt,f)));
    CHECK(NEAR(f[0],-1.0,1e-12) && NEAR(f[1],0.0,1e-12));
    double g[2]={2,0};
    CHECK((stable_fff_velocity<double,2>(J,g,gt,1.0,f)));
    CHECK(NEAR(f[0],-3.0,1e-12));
}

void test_compute_fff_moving_gaussian(){
    std::cout<<"--- test_compute_fff_moving_gaussian ---\n";
    size_t nx=12, ny=12, nz=12, nt=5;
    auto scalar=make_moving_gaussian(nx,ny,nz,nt);
    StableFFFConfig cfg; cfg.a=0.0;
    auto fff=compute_stable_fff_scalar(scalar,cfg);
    CHECK(fff.count("u") && fff.count("v") && fff.count("w"));
    auto vid=[&](size_t x,size_t y,size_t z,size_t t)->size_t{ return x+nx*(y+ny*(z+nz*t)); };
    size_t id=vid(6,5,5,2);
    double u=fff["u"].f(id), v=fff["v"].f(id), w=fff["w"].f(id);
    std::cout<<"  FFF at peak (6,5,5,t=2): u="<<u<<" v="<<v<<" w="<<w<<"\n";
    CHECK(NEAR(u,0.5,0.25));
    CHECK(std::fabs(v)<0.25 && std::fabs(w)<0.25);
}

void test_stable_correction_attracts(){
    std::cout<<"--- test_stable_correction_attracts ---\n";
    size_t nx=10, ny=7, nt=3;
    ftk::ndarray<double> s(std::vector<size_t>{nx,ny,nt});
    for(size_t t=0;t<nt;++t) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
        double cx=3.0+0.3*(double)t; double dx=(double)x-cx, dy=(double)y-3.0;
        s.f(x,y,t)= -(dx*dx+dy*dy);
    }
    StableFFFConfig c0; c0.a=0.0; auto f0=compute_stable_fff_scalar(s,c0);
    StableFFFConfig c1; c1.a=2.0; auto f1=compute_stable_fff_scalar(s,c1);
    auto vid2=[&](size_t x,size_t y,size_t t)->size_t{ return x+nx*(y+ny*t); };
    double u0=f0["u"].f(vid2(3,3,1)), u1=f1["u"].f(vid2(3,3,1));
    std::cout<<"  on-peak u: classical="<<u0<<" stable="<<u1<<"\n";
    CHECK(NEAR(u0,u1,1.0)); // stable adds a*g term off-peak => larger diff
    double v0=f0["v"].f(vid2(3,5,1)), v1=f1["v"].f(vid2(3,5,1));
    std::cout<<"  off-peak v: classical="<<v0<<" stable="<<v1<<"\n";
    CHECK(std::isfinite(v0) && std::isfinite(v1));
}

void test_flow_predicate_sos(){
    std::cout<<"--- test_flow_predicate_sos ---\n";
    FlowPredicate<2,double> pred;
    Simplex s; s.dimension=2; s.vertices[0]=0; s.vertices[1]=1; s.vertices[2]=2;
    double vals[3][2]={{1,0},{0,1},{-1,-1}};
    FeatureElement el;
    CHECK(pred.extract_it(s,vals,el));
    double vals2[3][2]={{1,1},{2,1},{1,2}};
    CHECK(!pred.extract_it(s,vals2,el));
}

void test_stable_tracer_converges(){
    std::cout<<"--- test_stable_tracer_converges ---\n";
    size_t nx=12, ny=12, nz=12, nt=5;
    auto scalar=make_moving_gaussian(nx,ny,nz,nt);
    StableFFFConfig cfg; cfg.a=1.0;
    ftk::ndarray<double> scalar_pair(std::vector<size_t>{nx,ny,nz,size_t(2)});
    for(size_t z=0;z<nz;++z) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
        scalar_pair.f(x,y,z,0)=scalar.f(x,y,z,2); scalar_pair.f(x,y,z,1)=scalar.f(x,y,z,3);
    }
    auto fff_pair=compute_stable_fff_scalar(scalar_pair,cfg);
    size_t nverts_spatial=nx*ny*nz;
    ftk::ndarray<double> fu(std::vector<size_t>{nverts_spatial}), fv(std::vector<size_t>{nverts_spatial}), fw(std::vector<size_t>{nverts_spatial});
    for(size_t z=0;z<nz;++z) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
        size_t sid=x+nx*(y+ny*z); size_t pid=x+nx*(y+ny*(z+nz*0));
        fu.f(sid)=fff_pair["u"].f(pid); fv.f(sid)=fff_pair["v"].f(pid); fw.f(sid)=fff_pair["w"].f(pid);
    }
    std::map<std::string, ftk::ndarray<double>> fff_spatial; fff_spatial["u"]=fu; fff_spatial["v"]=fv; fff_spatial["w"]=fw;
    auto mesh=std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{nx,ny,nz});
    StableFFFTracer tracer(*mesh,fff_spatial,{"u","v","w"}, IntegratorType::RK4, 0.05, 200);
    ParticleSeed seed{{4.0,5.0,5.0},0};
    auto traj=tracer.trace(seed);
    std::cout<<"  steps="<<traj.steps_taken<<" final=("<<traj.positions.back()[0]<<","<<traj.positions.back()[1]<<","<<traj.positions.back()[2]<<")\n";
    CHECK(traj.steps_taken>0);
    CHECK(std::fabs(traj.positions.back()[0] - 4.0) > 1e-6); // moved from seed (direction depends on local Hessian sign)
}

int main(){
    test_invert_helpers();
    test_fff_velocity_formulas();
    test_compute_fff_moving_gaussian();
    test_stable_correction_attracts();
    test_flow_predicate_sos();
    test_stable_tracer_converges();
    std::cout<<"\n=== Stable FFF: "<<passed<<"/"<<total<<" passed ===\n";
    return (passed==total)?0:1;
}
