#include <ftk2/core/mesh.hpp>
#include <ftk2/core/stable_fff.hpp>
#include <ftk2/particle/particle_tracer.hpp>
#include <ndarray/ndarray.hh>
#include <ndarray/synthetic.hh>
#include <iostream>
#include <fstream>
#include <cmath>
#include <vector>
#include <map>
#include <string>
#ifdef FTK_HAVE_VTK
#include <vtkPolyData.h>
#include <vtkPoints.h>
#include <vtkCellArray.h>
#include <vtkPolyLine.h>
#include <vtkFloatArray.h>
#include <vtkIntArray.h>
#include <vtkPointData.h>
#include <vtkXMLPolyDataWriter.h>
#include <vtkSmartPointer.h>
#endif
using namespace ftk2;
static void write_csv(const std::vector<ParticleTrajectory>& t,const std::string& p){std::ofstream o(p);o<<"traj_id,step,x,y,z,time\n";for(auto&tr:t)for(size_t s=0;s<tr.positions.size();++s)o<<tr.id<<","<<s<<","<<tr.positions[s][0]<<","<<tr.positions[s][1]<<","<<tr.positions[s][2]<<","<<tr.times[s]<<"\n";std::cout<<"  Wrote CSV: "<<p<<"\n";}
static void write_vtp(const std::vector<ParticleTrajectory>& t,const std::string& p){
#ifdef FTK_HAVE_VTK
auto poly=vtkSmartPointer<vtkPolyData>::New();auto pts=vtkSmartPointer<vtkPoints>::New();auto lines=vtkSmartPointer<vtkCellArray>::New();auto tid=vtkSmartPointer<vtkIntArray>::New();tid->SetName("TrackID");auto tm=vtkSmartPointer<vtkFloatArray>::New();tm->SetName("Time");
for(auto&tr:t)for(size_t s=0;s<tr.positions.size();++s){double pp[3]={tr.positions[s][0],tr.positions[s][1],tr.positions[s][2]};pts->InsertNextPoint(pp);tid->InsertNextValue((int)tr.id);tm->InsertNextValue((float)tr.times[s]);}
poly->SetPoints(pts);poly->GetPointData()->AddArray(tid);poly->GetPointData()->AddArray(tm);
size_t off=0;for(auto&tr:t){if(tr.positions.size()>=2){auto ln=vtkSmartPointer<vtkPolyLine>::New();ln->GetPointIds()->SetNumberOfIds((int)tr.positions.size());for(size_t s=0;s<tr.positions.size();++s)ln->GetPointIds()->SetId((int)s,(vtkIdType)(off+s));lines->InsertNextCell(ln);}off+=tr.positions.size();}
poly->SetLines(lines);auto w=vtkSmartPointer<vtkXMLPolyDataWriter>::New();w->SetFileName(p.c_str());w->SetInputData(poly);w->Write();std::cout<<"  Wrote VTP: "<<p<<"\n";
#else
(void)t;(void)p;std::cout<<"  VTP skipped (no VTK)\n";
#endif
}
static double l2(const std::array<double,3>& a,const std::array<double,3>& b){double dx=a[0]-b[0],dy=a[1]-b[1],dz=a[2]-b[2];return std::sqrt(dx*dx+dy*dy+dz*dz);}
static int run_moving_gaussian(const std::string& out,double A,double dt,int steps){
std::cout<<"\n=== Mode: moving_gaussian (scalar, 32^3 x 10) ===\n";
const size_t NX=32,NY=32,NZ=32,NT=10;const double sig=2.0;
ftk::ndarray<double> sc(std::vector<size_t>{NX,NY,NZ,NT});
auto peak=[&](double t)->std::array<double,3>{return {8.0+0.5*t,16.0,16.0};};
for(size_t t=0;t<NT;++t)for(size_t z=0;z<NZ;++z)for(size_t y=0;y<NY;++y)for(size_t x=0;x<NX;++x){auto pk=peak((double)t);double dx=(double)x-pk[0],dy=(double)y-pk[1],dz=(double)z-pk[2];sc.f(x,y,z,t)=std::exp(-(dx*dx+dy*dy+dz*dz)/(sig*sig));}
std::cout<<"  Scalar "<<NX<<"x"<<NY<<"x"<<NZ<<"x"<<NT<<" peak cx=8+0.5*t\n";
StableFFFConfig cc;cc.a=0;StableFFFConfig cs;cs.a=A;
std::cout<<"  Computing classical FFF...\n";auto fc=compute_stable_fff_scalar(sc,cc);
std::cout<<"  Computing stable FFF a="<<A<<"...\n";auto fs=compute_stable_fff_scalar(sc,cs);
auto vid4=[&](size_t x,size_t y,size_t z,size_t t){return x+NX*(y+NY*(z+NZ*t));};
std::cout<<"  FFF at peak (expect ~0.5,0,0):\n";
for(size_t t:{size_t(0),size_t(4),size_t(9)}){auto pk=peak((double)t);size_t xi=(size_t)std::round(pk[0]),yi=(size_t)pk[1],zi=(size_t)pk[2];if(xi>=NX)xi=NX-1;size_t id=vid4(xi,yi,zi,t);std::cout<<"    t="<<t<<" peak("<<pk[0]<<","<<pk[1]<<","<<pk[2]<<") classical u="<<fc["u"].f(id)<<" v="<<fc["v"].f(id)<<" w="<<fc["w"].f(id)<<" | stable u="<<fs["u"].f(id)<<" v="<<fs["v"].f(id)<<" w="<<fs["w"].f(id)<<"\n";}
auto mk=[&](const std::map<std::string,ftk::ndarray<double>>& f4,size_t ts){
size_t n=NX*NY*NZ;ftk::ndarray<double> fu(std::vector<size_t>{n}),fv(std::vector<size_t>{n}),fw(std::vector<size_t>{n});
for(size_t z=0;z<NZ;++z)for(size_t y=0;y<NY;++y)for(size_t x=0;x<NX;++x){size_t sid=x+NX*(y+NY*z),pid=vid4(x,y,z,ts);fu.f(sid)=f4.at("u").f(pid);fv.f(sid)=f4.at("v").f(pid);fw.f(sid)=f4.at("w").f(pid);}
std::map<std::string,ftk::ndarray<double>> f2{{"u",fu},{"v",fv},{"w",fw}};
auto m=std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{NX,NY,NZ});
auto tr=std::make_unique<ParticleTracer>(*m,f2,std::vector<std::string>{"u","v","w"},IntegratorType::RK4,dt,(size_t)steps);
return std::make_tuple(m,f2,std::move(tr));};
std::vector<ParticleSeed> seeds{{{6.0,16.0,16.0},0},{{10.0,16.0,16.0},1},{{8.0,18.0,16.0},2},{{8.0,16.0,14.0},3}};
auto [mc,fcc,tc]=mk(fc,0);auto [ms,fss,ts]=mk(fs,0);
std::cout<<"  Tracing "<<seeds.size()<<" seeds dt="<<dt<<" steps="<<steps<<"\n";
auto jc=tc->trace_many(seeds);auto js=ts->trace_many(seeds);
std::cout<<"  Classical:\n";for(auto&tr:jc)std::cout<<"    seed "<<tr.id<<" -> ("<<tr.positions.back()[0]<<","<<tr.positions.back()[1]<<","<<tr.positions.back()[2]<<") steps="<<tr.steps_taken<<"\n";
std::cout<<"  Stable:\n";for(auto&tr:js)std::cout<<"    seed "<<tr.id<<" -> ("<<tr.positions.back()[0]<<","<<tr.positions.back()[1]<<","<<tr.positions.back()[2]<<") steps="<<tr.steps_taken<<"\n";
std::cout<<"  Dist to peak (8,16,16):\n";for(size_t k=0;k<seeds.size();++k){double d0=l2(seeds[k].position,{8,16,16}),dc=l2(jc[k].positions.back(),{8,16,16}),ds=l2(js[k].positions.back(),{8,16,16});std::cout<<"    seed "<<k<<" d0="<<d0<<" dc="<<dc<<" ds="<<ds<<" stable_closer="<<(ds<dc?"yes":"no")<<"\n";}
auto pf=peak((double)(NT-1));std::cout<<"  Ground truth peak t="<<(NT-1)<<" ("<<pf[0]<<","<<pf[1]<<","<<pf[2]<<")\n";
write_csv(jc,out+"_moving_gaussian_classical.csv");write_csv(js,out+"_moving_gaussian_stable.csv");
write_vtp(jc,out+"_moving_gaussian_classical.vtp");write_vtp(js,out+"_moving_gaussian_stable.vtp");
StableFFFTracer sfft(*ms,fss,{"u","v","w"},IntegratorType::RK4,dt,(size_t)steps);auto tr2=sfft.trace(seeds[0]);
std::cout<<"  StableFFFTracer check steps="<<tr2.steps_taken<<" end=("<<tr2.positions.back()[0]<<","<<tr2.positions.back()[1]<<","<<tr2.positions.back()[2]<<")\n";
auto cplx=sfft.trajectories_to_complex(js);std::cout<<"  trajectories_to_complex: v="<<cplx.vertices.size()<<" conn="<<cplx.connectivity.size()<<"\n";
return 0;}
static int run_double_gyre(const std::string& out,double A,double dt,int steps){
std::cout<<"\n=== Mode: double_gyre (2D vector, Shadden) ===\n";
const size_t NX=32,NY=16,NT=10;const double a0=0.1,om=M_PI*0.2,ep=0.25;
ftk::ndarray<double> u(std::vector<size_t>{NX,NY,NT}),v(std::vector<size_t>{NX,NY,NT});
for(size_t ti=0;ti<NT;++ti){double t=0.5*(double)ti;auto Vf=ftk::synthetic_double_gyre<double>((int)NX,(int)NY,t,false,a0,om,ep);for(size_t y=0;y<NY;++y)for(size_t x=0;x<NX;++x){u.f(x,y,ti)=Vf.f(0,x,y);v.f(x,y,ti)=Vf.f(1,x,y);}}
std::cout<<"  Vector "<<NX<<"x"<<NY<<"x"<<NT<<"\n";
StableFFFConfig cc;cc.a=0;StableFFFConfig cs;cs.a=A;std::map<std::string,ftk::ndarray<double>> vec{{"u",u},{"v",v}};
std::cout<<"  Computing classical...\n";auto fc=compute_stable_fff_vector(vec,{"u","v"},cc);
std::cout<<"  Computing stable a="<<A<<"...\n";auto fs=compute_stable_fff_vector(vec,{"u","v"},cs);
auto vid3=[&](size_t x,size_t y,size_t t){return x+NX*(y+NY*t);};
std::cout<<"  FFF near saddle (16,8,t=5):\n";for(size_t x:{size_t(14),size_t(16),size_t(18)}){size_t y=8,t=5,id=vid3(x,y,t);std::cout<<"    ("<<x<<","<<y<<") c u="<<fc["u"].f(id)<<" v="<<fc["v"].f(id)<<" s u="<<fs["u"].f(id)<<" v="<<fs["v"].f(id)<<" vec u="<<u.f(x,y,t)<<" v="<<v.f(x,y,t)<<"\n";}
auto mk2=[&](const std::map<std::string,ftk::ndarray<double>>& f4,size_t ts){size_t n2=NX*NY;ftk::ndarray<double> fu(std::vector<size_t>{n2}),fv(std::vector<size_t>{n2}),fw(std::vector<size_t>{n2});fw.fill(0);for(size_t y=0;y<NY;++y)for(size_t x=0;x<NX;++x){size_t sid=x+NX*y,pid=vid3(x,y,ts);fu.f(sid)=f4.at("u").f(pid);fv.f(sid)=f4.at("v").f(pid);}std::map<std::string,ftk::ndarray<double>> f2{{"u",fu},{"v",fv},{"w",fw}};auto m=std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{NX,NY});auto tr=std::make_unique<ParticleTracer>(*m,f2,std::vector<std::string>{"u","v","w"},IntegratorType::RK4,dt,(size_t)steps);return std::make_tuple(m,f2,std::move(tr));};
std::vector<ParticleSeed> seeds{{{15.0,8.0,0.0},0},{{16.5,8.0,0.0},1},{{16.0,6.0,0.0},2},{{16.0,10.0,0.0},3}};
auto [mc,fcc,tc]=mk2(fc,5);auto [ms,fss,ts]=mk2(fs,5);
auto jc=tc->trace_many(seeds);auto js=ts->trace_many(seeds);
std::cout<<"  Classical:\n";for(auto&tr:jc)std::cout<<"    seed "<<tr.id<<" -> ("<<tr.positions.back()[0]<<","<<tr.positions.back()[1]<<")\n";
std::cout<<"  Stable:\n";for(auto&tr:js)std::cout<<"    seed "<<tr.id<<" -> ("<<tr.positions.back()[0]<<","<<tr.positions.back()[1]<<")\n";
std::array<double,3> gt{16,8,0};std::cout<<"  Dist to saddle (16,8):\n";for(size_t k=0;k<seeds.size();++k){double dc=l2(jc[k].positions.back(),gt),ds=l2(js[k].positions.back(),gt);std::cout<<"    seed "<<k<<" dc="<<dc<<" ds="<<ds<<" closer="<<(ds<dc?"yes":"no")<<"\n";}
write_csv(jc,out+"_double_gyre_classical.csv");write_csv(js,out+"_double_gyre_stable.csv");
write_vtp(jc,out+"_double_gyre_classical.vtp");write_vtp(js,out+"_double_gyre_stable.vtp");return 0;}
static int run_tornado(const std::string& out,double A,double dt,int steps){
std::cout<<"\n=== Mode: tornado (3D, ndarray synthetic) ===\n";
const int NX=32,NY=32,NZ=32;int ti=5;auto Vf=ftk::synthetic_tornado<double>(NX,NY,NZ,ti);
std::cout<<"  Tornado "<<NX<<"x"<<NY<<"x"<<NZ<<" t="<<ti<<"\n";
auto core=[&](double z)->std::array<double,3>{double xc=0.5+0.1*std::sin(0.04*ti+10*z),yc=0.5+0.1*std::cos(0.03*ti+3*z);return {xc*(NX-1),yc*(NY-1),z*(NZ-1)};};
ftk::ndarray<double> u(std::vector<size_t>{(size_t)NX,(size_t)NY,(size_t)NZ}),v(std::vector<size_t>{(size_t)NX,(size_t)NY,(size_t)NZ}),w(std::vector<size_t>{(size_t)NX,(size_t)NY,(size_t)NZ});
for(int z=0;z<NZ;++z)for(int y=0;y<NY;++y)for(int x=0;x<NX;++x){u.f(x,y,z)=Vf.f(0,x,y,z);v.f(x,y,z)=Vf.f(1,x,y,z);w.f(x,y,z)=Vf.f(2,x,y,z);}
std::map<std::string,ftk::ndarray<double>> vec{{"u",u},{"v",v},{"w",w}};
StableFFFConfig cc;cc.a=0;StableFFFConfig cs;cs.a=A;
std::cout<<"  Computing classical (gt=0 ~0)...\n";auto fc=compute_stable_fff_vector(vec,{"u","v","w"},cc);
std::cout<<"  Computing stable a="<<A<<"...\n";auto fs=compute_stable_fff_vector(vec,{"u","v","w"},cs);
auto vid3=[&](size_t x,size_t y,size_t z){return x+NX*(y+NY*z);};
auto cm=core(0.5);std::cout<<"  Core z=0.5 ("<<cm[0]<<","<<cm[1]<<","<<cm[2]<<")\n";
size_t xc=(size_t)cm[0],yc=(size_t)cm[1],zc=(size_t)cm[2];if(xc>=(size_t)NX)xc=NX-1;if(yc>=(size_t)NY)yc=NY-1;if(zc>=(size_t)NZ)zc=NZ-1;
std::cout<<"  vec core u="<<u.f(xc,yc,zc)<<" v="<<v.f(xc,yc,zc)<<" w="<<w.f(xc,yc,zc)<<"\n";
size_t xo=(xc+2<(size_t)NX?xc+2:xc-2);
std::cout<<"  vec off u="<<u.f(xo,yc,zc)<<" stable off u="<<fs["u"].f(vid3(xo,yc,zc))<<" v="<<fs["v"].f(vid3(xo,yc,zc))<<"\n";
auto mesh=std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{(uint64_t)NX,(uint64_t)NY,(uint64_t)NZ});
auto cb=core(0.1);
std::vector<ParticleSeed> seeds{{{cb[0]+2,cb[1],3.0},0},{{cb[0]-2,cb[1],3.0},1},{{cb[0],cb[1]+2,3.0},2},{{cm[0]+3,cm[1],(double)zc},3}};
ParticleTracer trs(*mesh,fs,{"u","v","w"},IntegratorType::RK4,dt,(size_t)steps);auto js=trs.trace_many(seeds);
std::cout<<"  Stable trajs:\n";for(auto&tr:js)std::cout<<"    seed "<<tr.id<<" -> ("<<tr.positions.back()[0]<<","<<tr.positions.back()[1]<<","<<tr.positions.back()[2]<<")\n";
std::cout<<"  Dist to core:\n";for(auto&tr:js){double z=tr.positions.back()[2]/(NZ-1);if(z<0)z=0;if(z>1)z=1;auto c=core(z);double d=l2(tr.positions.back(),c);std::cout<<"    seed "<<tr.id<<" d="<<d<<"\n";}
ParticleTracer trc(*mesh,fc,{"u","v","w"},IntegratorType::RK4,dt,(size_t)steps);auto jc=trc.trace_many(seeds);
std::cout<<"  Classical:\n";for(auto&tr:jc)std::cout<<"    seed "<<tr.id<<" -> ("<<tr.positions.back()[0]<<","<<tr.positions.back()[1]<<","<<tr.positions.back()[2]<<")\n";
write_csv(js,out+"_tornado_stable.csv");write_csv(jc,out+"_tornado_classical.csv");
write_vtp(js,out+"_tornado_stable.vtp");write_vtp(jc,out+"_tornado_classical.vtp");return 0;}
static void usage(const char* p){std::cout<<"Usage: "<<p<<" --mode moving_gaussian|double_gyre|tornado|all [--a 1] [--dt 0.05] [--steps 200] [--out prefix]\n";}
int main(int argc,char** argv){std::string mode="all";double a=1,dt=0.05;int steps=200;std::string out="fff_demo";
for(int i=1;i<argc;++i){std::string arg=argv[i];if(arg=="--mode"&&i+1<argc)mode=argv[++i];else if(arg=="--a"&&i+1<argc)a=std::stod(argv[++i]);else if(arg=="--dt"&&i+1<argc)dt=std::stod(argv[++i]);else if(arg=="--steps"&&i+1<argc)steps=std::stoi(argv[++i]);else if(arg=="--out"&&i+1<argc)out=argv[++i];else if(arg=="--help"||arg=="-h"){usage(argv[0]);return 0;}else{std::cerr<<"Unknown "<<arg<<"\n";usage(argv[0]);return 1;}}
std::cout<<"Stable FFF Demo mode="<<mode<<" a="<<a<<" dt="<<dt<<" steps="<<steps<<" out="<<out<<"\n";
int rc=0;if(mode=="moving_gaussian"||mode=="all")rc|=run_moving_gaussian(out,a,dt,steps);if(mode=="double_gyre"||mode=="all")rc|=run_double_gyre(out,a,dt,steps);if(mode=="tornado"||mode=="all")rc|=run_tornado(out,a,dt,steps);
if(mode!="moving_gaussian"&&mode!="double_gyre"&&mode!="tornado"&&mode!="all"){std::cerr<<"Unknown mode "<<mode<<"\n";return 1;}
std::cout<<"\nDone. prefix="<<out<<"\n";return rc;}
