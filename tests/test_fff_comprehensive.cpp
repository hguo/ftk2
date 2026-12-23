#include <ftk2/core/stable_fff.hpp>
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <iostream>
#include <cmath>
#include <map>
#include <string>
using namespace ftk2;
#ifndef M_PI
constexpr double M_PI = 3.14159265358979323846;
#endif
static int total=0, passed=0;
#define CHECK(c) do{ ++total; if(c) ++passed; else std::cerr<<"FAIL " #c " at line "<<__LINE__<<"\n"; }while(0)
#define NEAR(a,b,eps) (std::fabs((a)-(b)) <= (eps))
static ftk::ndarray<double> make_quadratic_bowl_2d(size_t nx,size_t ny,size_t nt,double(*cx_fn)(double),double(*cy_fn)(double)){
    ftk::ndarray<double> a(std::vector<size_t>{nx,ny,nt});
    for(size_t t=0;t<nt;++t) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
        double cx=cx_fn((double)t), cy=cy_fn((double)t);
        double dx=(double)x-cx, dy=(double)y-cy;
        a.f(x,y,t)=-(dx*dx+dy*dy);
    } return a;
}
static double lin_cx(double t){ return 3.0+0.5*t; }
static double lin_cy(double t){ return 4.0; }
void test_invert2_singular(){ std::cout<<"--- test_invert2_singular ---\n";
    double J[2][2]={{1,2},{2,4}}; double Ji[2][2]; CHECK(!invert2(J,Ji,1e-12));
    double J0[2][2]={{0,0},{0,0}}; CHECK(!invert2(J0,Ji,1e-12));
}
void test_invert2_near_singular(){ std::cout<<"--- test_invert2_near_singular ---\n";
    double J[2][2]={{1,0},{0,1e-13}}; double Ji[2][2];
    CHECK(!invert2(J,Ji,1e-12)); CHECK(invert2(J,Ji,1e-14)); CHECK(std::fabs(Ji[1][1]-1e13)<1e8);
    double J2[2][2]={{1,0},{0,1e-6}}; CHECK(invert2(J2,Ji,1e-12)); CHECK(NEAR(Ji[1][1],1e6,1e-3));
}
void test_invert2_ill_conditioned_roundtrip(){ std::cout<<"--- test_invert2_ill_conditioned_roundtrip ---\n";
    double J[2][2]={{1e6,0},{0,1}}; double Ji[2][2]; CHECK(invert2(J,Ji,1e-12));
    double P00=J[0][0]*Ji[0][0]+J[0][1]*Ji[1][0], P01=J[0][0]*Ji[0][1]+J[0][1]*Ji[1][1];
    double P10=J[1][0]*Ji[0][0]+J[1][1]*Ji[1][0], P11=J[1][0]*Ji[0][1]+J[1][1]*Ji[1][1];
    CHECK(NEAR(P00,1,1e-9)&&NEAR(P11,1,1e-9)); CHECK(NEAR(P01,0,1e-9)&&NEAR(P10,0,1e-9));
    double J2[2][2]={{1,0.999},{0.999,1}}; CHECK(invert2(J2,Ji,1e-12));
    double Q00=J2[0][0]*Ji[0][0]+J2[0][1]*Ji[1][0], Q11=J2[1][0]*Ji[0][1]+J2[1][1]*Ji[1][1];
    CHECK(NEAR(Q00,1,1e-8)&&NEAR(Q11,1,1e-8));
}
void test_invert3_singular(){ std::cout<<"--- test_invert3_singular ---\n";
    double J[3][3]={{1,2,3},{4,5,6},{7,8,9}}; double Ji[3][3]; CHECK(!invert3(J,Ji,1e-12));
    double J0[3][3]={{0,0,0},{0,0,0},{0,0,0}}; CHECK(!invert3(J0,Ji,1e-12));
    double J2[3][3]={{1,0,0},{0,1,0},{0,0,0}}; CHECK(!invert3(J2,Ji,1e-12));
}
void test_invert3_near_singular(){ std::cout<<"--- test_invert3_near_singular ---\n";
    double J[3][3]={{1,0,0},{0,1,0},{0,0,1e-13}}; double Ji[3][3];
    CHECK(!invert3(J,Ji,1e-12)); CHECK(invert3(J,Ji,1e-14));
    double J2[3][3]={{1,0,0},{0,1e-6,0},{0,0,1}}; CHECK(invert3(J2,Ji,1e-12)); CHECK(NEAR(Ji[1][1],1e6,1e-3));
}
void test_invert3_roundtrip(){ std::cout<<"--- test_invert3_roundtrip ---\n";
    double J[3][3]={{2,0,0},{0,3,0},{0,0,5}}; double Ji[3][3]; CHECK(invert3(J,Ji,1e-12));
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) CHECK(NEAR(J[i][0]*Ji[0][j]+J[i][1]*Ji[1][j]+J[i][2]*Ji[2][j],(i==j?1:0),1e-12));
    double J2[3][3]={{2,1,0},{1,3,1},{0,1,2}}; CHECK(invert3(J2,Ji,1e-12));
    for(int i=0;i<3;++i) for(int j=0;j<3;++j){ double p=J2[i][0]*Ji[0][j]+J2[i][1]*Ji[1][j]+J2[i][2]*Ji[2][j]; CHECK(NEAR(p,(i==j?1:0),1e-10)); }
}
void test_stable_velocity_singular_returns_zero(){ std::cout<<"--- test_stable_velocity_singular_returns_zero ---\n";
    double J[2][2]={{1,1},{1,1}}, g[2]={1,2}, gt[2]={3,4}, f[2]={99,99};
    CHECK((!stable_fff_velocity<double,2>(J,g,gt,1.0,f))); CHECK(NEAR(f[0],0,1e-15)&&NEAR(f[1],0,1e-15));
    double J3[3][3]={{1,0,0},{0,1,0},{0,0,0}}, g3[3]={1,2,3}, gt3[3]={4,5,6}, f3[3]={99,99,99};
    CHECK((!stable_fff_velocity<double,3>(J3,g3,gt3,1.0,f3))); CHECK(NEAR(f3[0],0,1e-15)&&NEAR(f3[1],0,1e-15)&&NEAR(f3[2],0,1e-15));
    double J6[2][2]={{1,2},{2,4}}; double gt6[2]={1,0}, f6[2]; CHECK((!classical_fff_velocity<double,2>(J6,gt6,f6))); CHECK(NEAR(f6[0],0,1e-15)&&NEAR(f6[1],0,1e-15));
}
void test_classical_vs_stable_varying_a(){ std::cout<<"--- test_classical_vs_stable_varying_a ---\n";
    size_t nx=10,ny=10,nt=4; auto scalar=make_quadratic_bowl_2d(nx,ny,nt,lin_cx,lin_cy);
    const double a_vals[]={0.0,0.5,1.0,2.0,5.0};
    std::map<double,std::map<std::string,ftk::ndarray<double>>> fffs;
    for(double a: a_vals){ StableFFFConfig cfg; cfg.a=a; fffs[a]=compute_stable_fff_scalar(scalar,cfg); }
    auto vid2=[&](size_t x,size_t y,size_t tt)->size_t{ return x+nx*(y+ny*tt); };
    { double u0=fffs[0.0]["u"].f(vid2(4,4,1)), v0=fffs[0.0]["v"].f(vid2(4,4,1));
        std::cout<<"  near-peak (4,4,t=1): a=0 u="<<u0<<" v="<<v0<<"\n";
        for(double a: a_vals){ double u=fffs[a]["u"].f(vid2(4,4,1)), v=fffs[a]["v"].f(vid2(4,4,1));
            std::cout<<"    a="<<a<<" u="<<u<<" v="<<v<<"\n"; CHECK(std::isfinite(u)&&std::isfinite(v)); }
        CHECK(NEAR(v0,0.0,0.15)); CHECK(u0>0.15);
    }
    { std::cout<<"  off-peak (4,6,t=1):\n"; double prev_v=0, prev_mag=0;
        for(size_t k=0;k<5;++k){ double a=a_vals[k];
            double u=fffs[a]["u"].f(vid2(4,6,1)), v=fffs[a]["v"].f(vid2(4,6,1));
            double mag=std::sqrt(u*u+v*v);
            std::cout<<"    a="<<a<<" u="<<u<<" v="<<v<<" |f|="<<mag<<"\n";
            CHECK(std::isfinite(u)&&std::isfinite(v));
            if(k==0) CHECK(std::fabs(v)<0.3); else { CHECK(v<0.0); if(k>1) CHECK(v<prev_v+1e-9); CHECK(mag>=prev_mag-1e-9); }
            prev_v=v; prev_mag=mag;
        }
    }
    { double J[2][2]={{1,0},{0,1}}, gt[2]={1,0}, f0[2], f1[2], f5[2]; double g0[2]={0,0};
        classical_fff_velocity<double,2>(J,gt,f0); stable_fff_velocity<double,2>(J,g0,gt,1.0,f1); stable_fff_velocity<double,2>(J,g0,gt,5.0,f5);
        CHECK(NEAR(f0[0],f1[0],1e-12)&&NEAR(f0[1],f1[1],1e-12)); CHECK(NEAR(f0[0],f5[0],1e-12)&&NEAR(f0[1],f5[1],1e-12));
    }
}
static double rot_cx(double t){ return 5.0+2.0*std::cos(t*2.0*M_PI/8.0); }
static double rot_cy(double t){ return 5.0+2.0*std::sin(t*2.0*M_PI/8.0); }
void test_rotating_critical_point(){ std::cout<<"--- test_rotating_critical_point ---\n";
    size_t nx=10,ny=10,nt=8; auto scalar=make_quadratic_bowl_2d(nx,ny,nt,rot_cx,rot_cy);
    StableFFFConfig cfg; cfg.a=0.0; auto fff=compute_stable_fff_scalar(scalar,cfg);
    auto vid2=[&](size_t x,size_t y,size_t tt)->size_t{ return x+nx*(y+ny*tt); };
    double omega=2.0*M_PI/8.0;
    for(size_t t=2; t+2<nt; ++t){ double cx=rot_cx((double)t), cy=rot_cy((double)t);
        size_t ix=(size_t)std::lround(cx), iy=(size_t)std::lround(cy);
        if(ix>=nx) ix=nx-1; if(iy>=ny) iy=ny-1;
        double u=fff["u"].f(vid2(ix,iy,t)), v=fff["v"].f(vid2(ix,iy,t));
        double vt_x=-2.0*omega*std::sin(omega*(double)t), vt_y=2.0*omega*std::cos(omega*(double)t);
        std::cout<<"  t="<<t<<" peak~("<<cx<<","<<cy<<") grid("<<ix<<","<<iy<<") FFF=("<<u<<","<<v<<") true=("<<vt_x<<","<<vt_y<<")\n";
        CHECK(std::isfinite(u)&&std::isfinite(v));
        double dot=u*vt_x+v*vt_y; if(std::sqrt(vt_x*vt_x+vt_y*vt_y)>0.1) CHECK(dot > -0.5);
    }
    { double u2=fff["u"].f(vid2(5,7,2)), v2=fff["v"].f(vid2(5,7,2));
        std::cout<<"  t=2 check: FFF=("<<u2<<","<<v2<<") expect leftward\n"; CHECK(u2<0);
        double u6=fff["u"].f(vid2(5,3,6)), v6=fff["v"].f(vid2(5,3,6));
        std::cout<<"  t=6 check: FFF=("<<u6<<","<<v6<<") expect rightward\n"; CHECK(u6>0);
    }
}
void test_boundary_handling(){ std::cout<<"--- test_boundary_handling ---\n";
    size_t nx=6,ny=6,nt=3; auto scalar=make_quadratic_bowl_2d(nx,ny,nt,lin_cx,lin_cy);
    StableFFFConfig cfg; cfg.a=1.0; auto fff=compute_stable_fff_scalar(scalar,cfg);
    for(auto &kv: fff) for(size_t i=0;i<kv.second.nelem();++i) CHECK(std::isfinite(kv.second[i]));
    // Use 3D mesh (nx,ny,2) extruded from 2D field to avoid D=2 vs D=3 mismatch in ParticleTracer
    size_t nz=2;
    auto mesh=std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{nx,ny,nz});
    size_t nvert3=nx*ny*nz;
    ftk::ndarray<double> fu3(std::vector<size_t>{nvert3}), fv3(std::vector<size_t>{nvert3}), fw3(std::vector<size_t>{nvert3});
    auto vid2=[&](size_t x,size_t y,size_t t)->size_t{ return x+nx*(y+ny*t); };
    auto vid3=[&](size_t x,size_t y,size_t z)->size_t{ return x+nx*(y+ny*(z+nz*0)); };
    for(size_t z=0;z<nz;++z) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){ size_t sid=vid3(x,y,z), pid=vid2(x,y,0); fu3.f(sid)=fff["u"].f(pid); fv3.f(sid)=fff["v"].f(pid); fw3.f(sid)=0; }
    std::map<std::string,ftk::ndarray<double>> fff3; fff3["u"]=fu3; fff3["v"]=fv3; fff3["w"]=fw3;
    StableFFFTracer tracer(*mesh,fff3,{"u","v","w"},IntegratorType::RK4,0.05,50);
    std::vector<std::array<double,3>> seeds={{0.5,0.5,0.5},{4.5,4.5,0.5},{0.1,5.0,0.5}};
    for(auto &sp: seeds){ ParticleSeed s{sp,0}; auto traj=tracer.trace(s);
        std::cout<<"  seed ("<<sp[0]<<","<<sp[1]<<") steps="<<traj.steps_taken<<" final=("<<traj.positions.back()[0]<<","<<traj.positions.back()[1]<<")\n";
        CHECK(traj.positions.size()>0);
        for(auto &p: traj.positions){ CHECK(std::isfinite(p[0])&&std::isfinite(p[1])&&std::isfinite(p[2])); CHECK(p[0]>-1.0&&p[0]<(double)nx+1.0); CHECK(p[1]>-1.0&&p[1]<(double)ny+1.0); }
    }
}
void test_vector_fff_tornado(){ std::cout<<"--- test_vector_fff_tornado ---\n";
    size_t nx=10,ny=8,nt=3;
    ftk::ndarray<double> u(std::vector<size_t>{nx,ny,nt}), v(std::vector<size_t>{nx,ny,nt});
    for(size_t t=0;t<nt;++t) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
        double cx=lin_cx((double)t), cy=lin_cy((double)t);
        double dx=(double)x-cx, dy=(double)y-cy; double w=std::exp(-(dx*dx+dy*dy)/8.0);
        u.f(x,y,t)=-dy*w; v.f(x,y,t)=dx*w;
    }
    std::map<std::string,ftk::ndarray<double>> vec; vec["u"]=u; vec["v"]=v;
    StableFFFConfig cfg; cfg.a=0.0; auto fff=compute_stable_fff_vector(vec,{"u","v"},cfg);
    CHECK(fff.count("u")&&fff.count("v")&&fff.count("w"));
    auto vid2=[&](size_t x,size_t y,size_t t)->size_t{ return x+nx*(y+ny*t); };
    { double uu=fff["u"].f(vid2(4,4,1)), vv=fff["v"].f(vid2(4,4,1));
        std::cout<<"  tornado FFF at core (4,4,t=1): u="<<uu<<" v="<<vv<<"\n"; CHECK(std::isfinite(uu)&&std::isfinite(vv)); CHECK(std::fabs(uu)>1e-6||std::fabs(vv)>1e-6); }
    { double uu=fff["u"].f(vid2(4,6,1)), vv=fff["v"].f(vid2(4,6,1));
        std::cout<<"  tornado FFF off-core (4,6,t=1): u="<<uu<<" v="<<vv<<"\n"; CHECK(std::isfinite(uu)&&std::isfinite(vv)); }
    for(auto &kv: fff) for(size_t i=0;i<kv.second.nelem();++i) CHECK(std::isfinite(kv.second[i]));
    { StableFFFConfig c0; c0.a=0.0; auto f0=compute_stable_fff_vector(vec,{"u","v"},c0);
        StableFFFConfig c1; c1.a=2.0; auto f1=compute_stable_fff_vector(vec,{"u","v"},c1);
        double u0c=f0["u"].f(vid2(4,4,1)), u1c=f1["u"].f(vid2(4,4,1));
        std::cout<<"  core classical vs stable: "<<u0c<<" vs "<<u1c<<"\n"; CHECK(std::isfinite(u0c)&&std::isfinite(u1c)); CHECK(std::fabs(u0c-u1c)<5.0); }
}
void test_vector_fff_3d(){ std::cout<<"--- test_vector_fff_3d ---\n";
    size_t nx=6,ny=6,nz=6,nt=2;
    ftk::ndarray<double> u(std::vector<size_t>{nx,ny,nz,nt}), v(std::vector<size_t>{nx,ny,nz,nt}), w(std::vector<size_t>{nx,ny,nz,nt});
    for(size_t t=0;t<nt;++t) for(size_t z=0;z<nz;++z) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){
        double cx=2.0+0.5*(double)t, cy=3.0, cz=3.0; double dx=(double)x-cx, dy=(double)y-cy, dz=(double)z-cz;
        double decay=std::exp(-(dx*dx+dy*dy+dz*dz)/4.0);
        u.f(x,y,z,t)=-dy*decay; v.f(x,y,z,t)=dx*decay; w.f(x,y,z,t)=dz*decay*0.3;
    }
    std::map<std::string,ftk::ndarray<double>> vec; vec["u"]=u; vec["v"]=v; vec["w"]=w;
    StableFFFConfig cfg; cfg.a=1.0; auto fff=compute_stable_fff_vector(vec,{"u","v","w"},cfg);
    CHECK(fff.count("u")&&fff.count("v")&&fff.count("w"));
    for(auto &kv: fff) for(size_t i=0;i<kv.second.nelem();++i) CHECK(std::isfinite(kv.second[i]));
    auto vid3=[&](size_t x,size_t y,size_t z,size_t t)->size_t{ return x+nx*(y+ny*(z+nz*t)); };
    std::cout<<"  3D vector FFF at (3,3,3,t=0): u="<<fff["u"].f(vid3(3,3,3,0))<<" v="<<fff["v"].f(vid3(3,3,3,0))<<" w="<<fff["w"].f(vid3(3,3,3,0))<<"\n";
}
void test_flow_predicate_engine_synthetic(){ std::cout<<"--- test_flow_predicate_engine_synthetic ---\n";
    uint64_t NX=10,NY=10; auto mesh=std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{NX,NY});
    size_t nverts=NX*NY;
    ftk::ndarray<double> gx(std::vector<size_t>{nverts}), gy(std::vector<size_t>{nverts});
    for(uint64_t vid=0;vid<nverts;++vid){ auto c=mesh->get_vertex_coordinates(vid); gx.f(vid)=c[0]-5.3; gy.f(vid)=c[1]-5.7; }
    std::map<std::string,ftk::ndarray<double>> data; data["gx"]=gx; data["gy"]=gy;
    // Debug: direct predicate check
    {
        int direct_count=0;
        mesh->iterate_simplices(2, [&](const Simplex& s){
            double vals[3][2];
            for(int i=0;i<3;++i){
                vals[i][0]=gx[s.vertices[i]];
                vals[i][1]=gy[s.vertices[i]];
            }
            FlowPredicate<2,double> p2; p2.var_names[0]="gx"; p2.var_names[1]="gy";
            FeatureElement el2;
            if(p2.extract_it(s, vals, el2)) direct_count++;
        });
        std::cout<<"  direct predicate count="<<direct_count<<"\n";
    }
    FlowPredicate<2,double> pred; pred.var_names[0]="gx"; pred.var_names[1]="gy";
    SimplicialEngine<double,FlowPredicate<2,double>> engine(mesh,pred);
    engine.execute(data); auto comp=engine.get_complex();
    std::cout<<"  single zero: vertices="<<comp.vertices.size()<<"\n"; CHECK(comp.vertices.size()>0); CHECK(comp.vertices.size()<=4);
    for(auto &el: comp.vertices){ double px=0,py=0; int nv=el.simplex.dimension+1;
        for(int vi=0;vi<nv;++vi){ float w=el.barycentric_coords[0][vi]; auto cc=mesh->get_vertex_coordinates(el.simplex.vertices[vi]); px+=w*cc[0]; py+=w*cc[1]; }
        std::cout<<"    pos ~("<<px<<","<<py<<")\n"; CHECK(NEAR(px,5.3,0.5)&&NEAR(py,5.7,0.5)); }
    { ftk::ndarray<double> hx(std::vector<size_t>{nverts}), hy(std::vector<size_t>{nverts});
        for(uint64_t vid=0;vid<nverts;++vid){ hx.f(vid)=gx.f(vid)+20; hy.f(vid)=gy.f(vid)+20; }
        std::map<std::string,ftk::ndarray<double>> data2; data2["gx"]=hx; data2["gy"]=hy;
        SimplicialEngine<double,FlowPredicate<2,double>> eng2(mesh,pred); eng2.execute(data2); auto c2=eng2.get_complex();
        std::cout<<"  no-zero case: vertices="<<c2.vertices.size()<<"\n"; CHECK(c2.vertices.size()==0); }
    { ftk::ndarray<double> sx(std::vector<size_t>{nverts}), sy(std::vector<size_t>{nverts});
        for(uint64_t vid=0;vid<nverts;++vid){ auto c=mesh->get_vertex_coordinates(vid); sx.f(vid)=std::sin(M_PI*(c[0]+0.3)/4.0); sy.f(vid)=std::sin(M_PI*(c[1]+0.3)/4.0); }
        std::map<std::string,ftk::ndarray<double>> data3; data3["gx"]=sx; data3["gy"]=sy;
        SimplicialEngine<double,FlowPredicate<2,double>> eng3(mesh,pred); eng3.execute(data3); auto c3=eng3.get_complex();
        std::cout<<"  sin field: vertices="<<c3.vertices.size()<<"\n"; CHECK(c3.vertices.size()>=2); }
}
void test_flow_predicate_m3_direct(){ std::cout<<"--- test_flow_predicate_m3_direct ---\n";
    FlowPredicate<3,double> pred; pred.var_names[0]="a"; pred.var_names[1]="b"; pred.var_names[2]="c";
    Simplex tet; tet.dimension=3; tet.vertices[0]=0; tet.vertices[1]=1; tet.vertices[2]=2; tet.vertices[3]=3;
    double vals_in[4][3]={{1,1,1},{1,-1,-1},{-1,1,-1},{-1,-1,1}};
    FeatureElement el; bool found=pred.extract_it(tet,vals_in,el);
    std::cout<<"  M=3 straddle: "<<(found?"found":"not found")<<"\n"; CHECK(found);
    double vals_out[4][3]={{1,1,1},{2,1,1},{1,2,1},{1,1,2}}; CHECK(!pred.extract_it(tet,vals_out,el));
    if(found){ float sum=0; for(int i=0;i<4;++i) sum+=el.barycentric_coords[0][i]; CHECK(NEAR(sum,1.0f,1e-5)); for(int i=0;i<4;++i) CHECK(el.barycentric_coords[0][i] >= -1e-5f); }
}
void test_rk1_vs_rk4(){ std::cout<<"--- test_rk1_vs_rk4 ---\n";
    size_t nx=10,ny=8,nt=3; auto scalar=make_quadratic_bowl_2d(nx,ny,nt,lin_cx,lin_cy);
    StableFFFConfig cfg; cfg.a=1.0; auto fff=compute_stable_fff_scalar(scalar,cfg);
    size_t nz=2; size_t nvert3=nx*ny*nz;
    ftk::ndarray<double> fu3(std::vector<size_t>{nvert3}), fv3(std::vector<size_t>{nvert3}), fw3(std::vector<size_t>{nvert3});
    auto vid2=[&](size_t x,size_t y,size_t t)->size_t{ return x+nx*(y+ny*t); };
    auto vid3=[&](size_t x,size_t y,size_t z)->size_t{ return x+nx*(y+ny*(z+nz*0)); };
    for(size_t z=0;z<nz;++z) for(size_t y=0;y<ny;++y) for(size_t x=0;x<nx;++x){ size_t sid=vid3(x,y,z), pid=vid2(x,y,1); fu3.f(sid)=fff["u"].f(pid); fv3.f(sid)=fff["v"].f(pid); fw3.f(sid)=0; }
    std::map<std::string,ftk::ndarray<double>> fff3; fff3["u"]=fu3; fff3["v"]=fv3; fff3["w"]=fw3;
    auto mesh=std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{nx,ny,nz});
    ParticleSeed seed{{2.0,4.0,0.5},0}; double dt=0.02; size_t max_steps=50;
    StableFFFTracer tr_rk1(*mesh,fff3,{"u","v","w"},IntegratorType::RK1,dt,max_steps);
    StableFFFTracer tr_rk4(*mesh,fff3,{"u","v","w"},IntegratorType::RK4,dt,max_steps);
    auto traj1=tr_rk1.trace(seed), traj4=tr_rk4.trace(seed);
    std::cout<<"  RK1 steps="<<traj1.steps_taken<<" final=("<<traj1.positions.back()[0]<<","<<traj1.positions.back()[1]<<")\n";
    std::cout<<"  RK4 steps="<<traj4.steps_taken<<" final=("<<traj4.positions.back()[0]<<","<<traj4.positions.back()[1]<<")\n";
    CHECK(traj1.steps_taken>0&&traj4.steps_taken>0); CHECK(traj1.positions.back()[0]>2.0); CHECK(traj4.positions.back()[0]>2.0);
    double err=std::fabs(traj1.positions.back()[0]-traj4.positions.back()[0])+std::fabs(traj1.positions.back()[1]-traj4.positions.back()[1]);
    std::cout<<"  RK1/RK4 err="<<err<<"\n"; CHECK(err<0.2);
    for(auto &p: traj1.positions) CHECK(std::isfinite(p[0])&&std::isfinite(p[1])&&std::isfinite(p[2]));
    for(auto &p: traj4.positions) CHECK(std::isfinite(p[0])&&std::isfinite(p[1])&&std::isfinite(p[2]));
    CHECK(traj1.positions.size()==traj4.positions.size());
}
int main(){ std::cout<<"=== FFF Comprehensive Tests ===\n";
    test_invert2_singular(); test_invert2_near_singular(); test_invert2_ill_conditioned_roundtrip();
    test_invert3_singular(); test_invert3_near_singular(); test_invert3_roundtrip();
    test_stable_velocity_singular_returns_zero(); test_classical_vs_stable_varying_a();
    test_rotating_critical_point(); test_boundary_handling();
    test_vector_fff_tornado(); test_vector_fff_3d();
    test_flow_predicate_engine_synthetic(); test_flow_predicate_m3_direct(); test_rk1_vs_rk4();
    std::cout<<"\n=== FFF Comprehensive: "<<passed<<"/"<<total<<" passed ===\n"; return (passed==total)?0:1;
}
