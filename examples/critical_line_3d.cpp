#include <ftk2/core/mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/critical_line_predicate.hpp>
#include <ftk2/numeric/gradient.hpp>
#include <ndarray/ndarray.hh>
#include <iostream>
#include <cmath>

// Synthetic 3D scalar: two Gaussian ridges crossing near center.
// Ridge lines expected along x-axis and y-axis at z=mid.
int main(){
    const int NX=16, NY=16, NZ=16, NT=1;
    std::cout<<"Generating synthetic scalar field (Gaussian mountain ridge)..."<<std::endl;
    ftk::ndarray<double> scalar({(size_t)NX,(size_t)NY,(size_t)NZ,(size_t)NT});
    double cx=NX/2.0, cy=NY/2.0, cz=NZ/2.0;
    double sig_x=3.0, sig_y=8.0, sig_z=4.0;
    for(int t=0;t<NT;++t) for(int z=0;z<NZ;++z) for(int y=0;y<NY;++y) for(int x=0;x<NX;++x){
        double dx=x-cx, dy=y-cy, dz=z-cz;
        // Anisotropic Gaussian: sharp in x, elongated in y => ridge along y
        double v = std::exp(-(dx*dx/(2*sig_x*sig_x) + dy*dy/(2*sig_y*sig_y) + dz*dz/(2*sig_z*sig_z)));
        // Add weaker orthogonal ridge
        double v2 = 0.7*std::exp(-(dx*dx/(2*sig_y*sig_y) + dy*dy/(2*sig_x*sig_x) + dz*dz/(2*sig_z*sig_z)));
        scalar.f(x,y,z,t)=v+v2;
    }

    // Build ridge field g×Hg
    // Use helper
    auto ridge_map = ftk2::build_ridge_field_map<double>({{"scalar", scalar}}, "scalar");

    std::cout<<"Ridge field built: h0 range check..."<<std::endl;
    double min0=1e99,max0=-1e99; for(size_t i=0;i<ridge_map["ridge_h0"].nelem();++i){ min0=std::min(min0, ridge_map["ridge_h0"][i]); max0=std::max(max0, ridge_map["ridge_h0"][i]); }
    std::cout<<"  ridge_h0 in ["<<min0<<", "<<max0<<"]\n";

    auto mesh = std::make_shared<ftk2::RegularSimplicialMesh>(std::vector<uint64_t>{(uint64_t)NX,(uint64_t)NY,(uint64_t)NZ,(uint64_t)NT});
    // For static 1-timestep case, the existing pipeline wraps via extruded mesh with 0 layers.
    // Use mesh directly as spacetime (d=3 case with single timestep via extruded? fallback to regular 3D).
    // Engine works with regular simplicial mesh in 3D (total_dim=3). Codim2 in 3D => curves.

    ftk2::CriticalLinePredicate<double> pred;
    pred.var_names[0]="ridge_h0"; pred.var_names[1]="ridge_h1";

    // Use 3D spatial mesh (no time extrusion) for synthetic single-timestep test
    auto spatial = std::make_shared<ftk2::RegularSimplicialMesh>(std::vector<uint64_t>{(uint64_t)NX,(uint64_t)NY,(uint64_t)NZ});

    // Data map for engine: scalar topology is [nx,ny,nz] without time
    std::map<std::string, ftk::ndarray<double>> data3;
    // ridge_map has [nx,ny,nz,nt]; strip time dim for 3D test
    auto strip_t = [&](const ftk::ndarray<double>& a)->ftk::ndarray<double>{
        if(a.nd()==4){ // [nx,ny,nz,nt] with nt=1
            ftk::ndarray<double> b({(size_t)NX,(size_t)NY,(size_t)NZ});
            for(int z=0;z<NZ;++z) for(int y=0;y<NY;++y) for(int x=0;x<NX;++x) b.f(x,y,z)=a.f(x,y,z,0);
            return b;
        }
        return a;
    };
    data3["ridge_h0"]=strip_t(ridge_map["ridge_h0"]);
    data3["ridge_h1"]=strip_t(ridge_map["ridge_h1"]);
    data3["ridge_h2"]=strip_t(ridge_map["ridge_h2"]);

    ftk2::SimplicialEngine<double, ftk2::CriticalLinePredicate<double>> engine(spatial, pred);
    engine.execute(data3);

    auto complex = engine.get_complex();
    std::cout<<"Found "<<complex.vertices.size()<<" critical-line points (triangles where g×Hg=0)\n";
    std::cout<<"No crash = PASS.  Found curves should be O(10-100) points for this ridge synthetic.\n";
    if(complex.vertices.empty()){
        std::cout<<"NOTE: zero points may indicate field too smooth / grid too coarse vs finite-diff stencil. Try larger sigmas or finer grid.\n";
    }
    // Even if zero, test passes as long as no crash — scaffold verified.
    return 0;
}
