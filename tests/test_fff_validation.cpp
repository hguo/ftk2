#include <ftk2/core/stable_fff.hpp>
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/predicate.hpp>
#include <iostream>
#include <cmath>
#include <vector>
#include <map>
#include <chrono>
#include <array>
using namespace ftk2;
static int total = 0, passed = 0;
#define CHECK(c) do{ ++total; if(c) ++passed; else std::cerr << "FAIL " << #c << " at line " << __LINE__ << "\n"; }while(0)
#define NEAR(a,b,eps) (std::fabs((a)-(b)) <= (eps))
static double dist2(double x,double y,double cx,double cy){ double dx=x-cx, dy=y-cy; return dx*dx+dy*dy; }
void test_fig6_moving_saddle() {
  std::cout << "--- test_fig6_moving_saddle (Theisel Fig.6 analog) ---\n";
  const double v = 0.4, cy = 5.0, a_stable = 1.0;
  double J[2][2] = {{-1,0},{0,1}};
  auto classical_vel = [&](double x,double y,double t, double out[2]){ double g[2]={-(x-v*t),y-cy}; double gt[2]={v,0}; double b2[2]={gt[0],gt[1]}; double Ji[2][2]={{-1,0},{0,1}}; out[0]=-(Ji[0][0]*b2[0]+Ji[0][1]*b2[1]); out[1]=-(Ji[1][0]*b2[0]+Ji[1][1]*b2[1]); (void)g; };
  auto stable_vel = [&](double x,double y,double t, double out[2]){ double g[2]={-(x-v*t),y-cy}; double gt[2]={v,0}; double b[2]={gt[0]+a_stable*g[0], gt[1]+a_stable*g[1]}; double Ji[2][2]={{-1,0},{0,1}}; out[0]=-(Ji[0][0]*b[0]+Ji[0][1]*b[1]); out[1]=-(Ji[1][0]*b[0]+Ji[1][1]*b[1]); };
  double dt=0.05; int nsteps=200; double xc=0.5, yc=cy+1.0; double xs=xc, ys=yc; double t=0;
  for(int k=0;k<nsteps;++k){ double vc[2], vs[2]; classical_vel(xc,yc,t,vc); stable_vel(xs,ys,t,vs); xc+=dt*vc[0]; yc+=dt*vc[1]; xs+=dt*vs[0]; ys+=dt*vs[1]; t+=dt; }
  double cx_final=v*t; double d_classical=std::sqrt(dist2(xc,yc,cx_final,cy)); double d_stable=std::sqrt(dist2(xs,ys,cx_final,cy));
  std::cout<<"  classical final dist="<<d_classical<<"\n  stable final dist="<<d_stable<<"\n"; CHECK(d_stable<d_classical); CHECK(d_stable<0.3); CHECK(d_classical>0.5);
  double g[2]={1.0,0.5}, gt[2]={v,0}, f_c[2], f_s[2]; CHECK((classical_fff_velocity<double,2>(J,gt,f_c))); CHECK((stable_fff_velocity<double,2>(J,g,gt,a_stable,f_s)));
  std::cout<<"  f_classical ("<<f_c[0]<<","<<f_c[1]<<") f_stable ("<<f_s[0]<<","<<f_s[1]<<")\n"; CHECK(NEAR(f_s[0]-f_c[0],1.0,1e-12)); CHECK(NEAR(f_s[1]-f_c[1],-0.5,1e-12));
}
void test_a0_equals_classical_on_feature() {
  std::cout<<"--- test_a0_equals_classical_on_feature ---\n"; double J[3][3]={{2,0,0},{0,2,0},{0,0,2}}; double g_on[3]={0,0,0}, g_off[3]={1,2,3}, gt[3]={0.1,0.2,0.3}; double f_s_on[3], f_c[3], f_s_off[3];
  CHECK((stable_fff_velocity<double,3>(J,g_on,gt,0.0,f_s_on))); CHECK((classical_fff_velocity<double,3>(J,gt,f_c))); std::cout<<"  on-feature stable(a=0)=("<<f_s_on[0]<<","<<f_s_on[1]<<","<<f_s_on[2]<<") classical=("<<f_c[0]<<","<<f_c[1]<<","<<f_c[2]<<")\n"; CHECK(NEAR(f_s_on[0],f_c[0],1e-12)&&NEAR(f_s_on[1],f_c[1],1e-12)&&NEAR(f_s_on[2],f_c[2],1e-12));
  CHECK((stable_fff_velocity<double,3>(J,g_off,gt,0.0,f_s_off))); CHECK(NEAR(f_s_off[0],f_c[0],1e-12));
  double f_s_a1[3]; CHECK((stable_fff_velocity<double,3>(J,g_off,gt,1.0,f_s_a1))); std::cout<<"  off-feature classical=("<<f_c[0]<<","<<f_c[1]<<","<<f_c[2]<<") stable(a=1)=("<<f_s_a1[0]<<","<<f_s_a1[1]<<","<<f_s_a1[2]<<")\n"; CHECK(!NEAR(f_s_a1[0],f_c[0],1e-12)||!NEAR(f_s_a1[1],f_c[1],1e-12));
  double f_s_a1_on[3]; CHECK((stable_fff_velocity<double,3>(J,g_on,gt,1.0,f_s_a1_on))); CHECK(NEAR(f_s_a1_on[0],f_c[0],1e-12)&&NEAR(f_s_a1_on[1],f_c[1],1e-12));
}
void test_singularity_guard() {
  std::cout<<"--- test_singularity_guard ---\n"; double a=1.0; double g[2]={1,1}, gt[2]={0.5,0.5}, f[2]; double Js[2][2]={{1,2},{2,4}}; bool ok=stable_fff_velocity<double,2>(Js,g,gt,a,f,1e-12); std::cout<<"  singular J: ok="<<ok<<" f=("<<f[0]<<","<<f[1]<<")\n"; CHECK(!ok); CHECK(f[0]==0.0&&f[1]==0.0); CHECK(!std::isnan(f[0])&&!std::isnan(f[1])&&!std::isinf(f[0])&&!std::isinf(f[1]));
  double Jns[2][2]={{1,0},{0,1e-6}}; bool ok2=stable_fff_velocity<double,2>(Jns,g,gt,a,f,1e-12); std::cout<<"  near-singular det=1e-6 ok="<<ok2<<" f=("<<f[0]<<","<<f[1]<<")\n"; CHECK(ok2); CHECK(std::isfinite(f[0])&&std::isfinite(f[1]));
  bool ok3=stable_fff_velocity<double,2>(Jns,g,gt,a,f,1e-5); std::cout<<"  tighter thresh 1e-5 ok="<<ok3<<" f=("<<f[0]<<","<<f[1]<<")\n"; CHECK(!ok3); CHECK(f[0]==0.0&&f[1]==0.0);
  double J3s[3][3]={{1,0,0},{0,1,0},{0,0,0}}; double g3[3]={0,0,1}, gt3[3]={0,0,0}, f3[3]; bool ok4=stable_fff_velocity<double,3>(J3s,g3,gt3,1.0,f3,1e-12); std::cout<<"  3x3 singular ok="<<ok4<<" f=("<<f3[0]<<","<<f3[1]<<","<<f3[2]<<")\n"; CHECK(!ok4); CHECK(f3[0]==0&&f3[1]==0&&f3[2]==0);
  { size_t nx=8,ny=8,nt=3; ftk::ndarray<double> scalar(std::vector<size_t>{nx,ny,nt}); for(size_t t=0;t<nt;++t)for(size_t y=0;y<ny;++y)for(size_t x=0;x<nx;++x)scalar.f(x,y,t)=1.0; StableFFFConfig cfg; cfg.singularity_thresh=1e-12; cfg.a=1.0; auto fff=compute_stable_fff_scalar(scalar,cfg); bool any_nan=false,any_inf=false; for(auto &kv:fff)for(size_t i=0;i<kv.second.nelem();++i){double v=kv.second.f(i); if(std::isnan(v))any_nan=true; if(std::isinf(v))any_inf=true;} std::cout<<"  flat field any_nan="<<any_nan<<" any_inf="<<any_inf<<"\n"; CHECK(!any_nan&&!any_inf); }
}
void test_performance_microbench() {
  std::cout<<"--- test_performance_microbench (64^3 x10 FFF vs engine) ---\n";
  auto build_scalar=[](size_t nx,size_t ny,size_t nz,size_t nt){ ftk::ndarray<double> a(std::vector<size_t>{nx,ny,nz,nt}); for(size_t t=0;t<nt;++t)for(size_t z=0;z<nz;++z)for(size_t y=0;y<ny;++y)for(size_t x=0;x<nx;++x){double cx=(double)nx/2+0.5*(double)t; double dx=(double)x-cx, dy=(double)y-(double)ny/2, dz=(double)z-(double)nz/2; a.f(x,y,z,t)=std::exp(-(dx*dx+dy*dy+dz*dz)/8.0)+0.01*std::sin((double)x*0.3+(double)t);} return a; };
  { size_t nx=64,ny=64,nz=64,nt=10; auto scalar=build_scalar(nx,ny,nz,nt); StableFFFConfig cfg; cfg.a=1.0; auto t0=std::chrono::high_resolution_clock::now(); auto fff=compute_stable_fff_scalar(scalar,cfg); auto t1=std::chrono::high_resolution_clock::now(); auto dt=std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count(); std::cout<<"  compute_stable_fff_scalar 64^3 x10: "<<dt<<" ms nverts="<<fff["u"].nelem()<<"\n"; CHECK(fff.count("u")&&fff.count("v")&&fff.count("w")); CHECK(fff["u"].nelem()==nx*ny*nz*nt); CHECK(dt<30000); }
  { size_t nx=32,ny=32,nz=32,nt=5; auto scalar=build_scalar(nx,ny,nz,nt); auto mesh=std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{nx,ny,nz,nt}); std::map<std::string,ftk::ndarray<double>> data; data["scalar"]=scalar; ContourPredicate<double> pred; pred.var_name="scalar"; pred.threshold=0.5; auto t0=std::chrono::high_resolution_clock::now(); SimplicialEngine<double,ContourPredicate<double>> engine(mesh,pred); engine.execute(data); auto complex=engine.get_complex(); auto t1=std::chrono::high_resolution_clock::now(); auto dt=std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count(); std::cout<<"  SimplicialEngine contour 32^3 x5: "<<dt<<" ms vertices="<<complex.vertices.size()<<"\n"; CHECK(dt<30000); }
}
int main(){ test_fig6_moving_saddle(); test_a0_equals_classical_on_feature(); test_singularity_guard(); test_performance_microbench(); std::cout<<"\n=== FFF Validation: "<<passed<<"/"<<total<<" passed ===\n"; return (passed==total)?0:1; }
