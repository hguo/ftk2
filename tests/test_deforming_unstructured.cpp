#include <iostream>
#include <cmath>
#include <set>
#include <vector>
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/deforming_mesh.hpp>
#include <ftk2/core/deforming_unstructured_mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/predicate.hpp>
#include <ndarray/ndarray.hh>

using namespace ftk2;

static int total_tests=0, passed_tests=0;
#define ASSERT_TRUE(c) do{ ++total_tests; if(c) ++passed_tests; else std::cerr<<"FAIL "<<#c<<" @"<<__LINE__<<"\n"; }while(0)
#define ASSERT_EQ(a,b) do{ ++total_tests; if((a)==(b)) ++passed_tests; else std::cerr<<"FAIL "<<#a<<"=="<<#b<<" got "<<(a)<<" vs "<<(b)<<" @"<<__LINE__<<"\n"; }while(0)

// Helpers: 4 triangles extruded between 2 planes
static std::shared_ptr<DeformingUnstructuredMesh> make_4tri(bool sheared=false){
    std::vector<double> coords; auto push=[&](double x,double y,double z){ coords.push_back(x); coords.push_back(y); coords.push_back(z); };
    double shear=sheared?0.2:0.0;
    push(0,0,0); push(1,0,0); push(1,1,0); push(0,1,0);
    push(0+shear*0,0,1); push(1+shear*0,0,1); push(1+shear*1,1,1); push(0+shear*1,1,1);
    std::vector<uint64_t> tets={0,1,2,6, 0,1,6,5, 0,5,6,4, 0,2,3,7, 0,2,7,6, 0,6,7,4};
    return std::make_shared<DeformingUnstructuredMesh>(2,coords,tets,std::vector<int>{0,0,0,0,1,1,1,1},std::vector<double>{0.0,1.0});
}

void test_topology_counts(){
    std::cout<<"Test: topology counts (4 tris -> 6 tets)...\n";
    auto m=make_4tri();
    ASSERT_EQ(m->get_spatial_dimension(),2); ASSERT_EQ(m->get_total_dimension(),3);
    ASSERT_EQ(m->get_num_vertices(),8u); ASSERT_EQ(m->get_num_tets(),6u);
    ASSERT_TRUE(m->count_simplices(1)>0); ASSERT_TRUE(m->count_simplices(2)>0);
    std::cout<<"  verts="<<m->count_simplices(0)<<" edges="<<m->count_simplices(1)<<" tris="<<m->count_simplices(2)<<" tets="<<m->count_simplices(3)<<"\n";
    ASSERT_TRUE(m->validate_deformation());
}
void test_cofaces(){
    std::cout<<"Test: cofaces integer topology...\n";
    auto m=make_4tri(); bool ok=true;
    m->iterate_simplices(1,[&](const Simplex& e){ int c=0; m->cofaces(e,[&](const Simplex&){++c;}); if(c==0) ok=false; });
    ASSERT_TRUE(ok);
    Simplex edge; edge.dimension=1; edge.vertices[0]=0; edge.vertices[1]=1; edge.sort_vertices();
    std::set<Simplex> via_table, via_brute; m->cofaces(edge,[&](const Simplex& cf){via_table.insert(cf);});
    m->iterate_simplices(2,[&](const Simplex& tri){ bool h0=false,h1=false; for(int i=0;i<=tri.dimension;++i){ if(tri.vertices[i]==edge.vertices[0]) h0=true; if(tri.vertices[i]==edge.vertices[1]) h1=true; } if(h0&&h1) via_brute.insert(tri); });
    ASSERT_EQ(via_table.size(), via_brute.size());
}
void test_coords_RZphi(){
    std::cout<<"Test: vertex coordinates (R,Z,phi)...\n";
    auto m=make_4tri(true);
    auto c0=m->get_vertex_coordinates(0); ASSERT_TRUE(std::abs(c0[0])<1e-12 && std::abs(c0[1])<1e-12 && std::abs(c0[2])<1e-12);
    auto c6=m->get_vertex_coordinates(6); ASSERT_TRUE(std::abs(c6[0]-1.2)<1e-9 && std::abs(c6[1]-1.0)<1e-12 && std::abs(c6[2]-1.0)<1e-12);
    ASSERT_EQ(m->get_vertex_layer(0),0); ASSERT_EQ(m->get_vertex_layer(6),1);
    ASSERT_TRUE(m->get_time_coordinate(0)==0.0 && m->get_time_coordinate(1)==1.0);
}
void test_factory(){
    std::cout<<"Test: from_layered_planes factory...\n";
    std::vector<std::vector<double>> planes={{0,0,0,1,0,0,1,1,0,0,1,0},{0,0,1,1,0,1,1,1,1,0,1,1}};
    std::vector<std::vector<uint64_t>> slabs={{0,0,0,1,0,2,1,2, 0,0,0,1,1,2,1,1, 0,0,1,1,1,2,1,0, 0,0,0,2,0,3,1,3, 0,0,0,2,1,3,1,2, 0,0,1,2,1,3,1,0}};
    auto m=DeformingUnstructuredMesh::from_layered_planes(2,planes,slabs,{0.0,1.0});
    ASSERT_EQ(m->get_num_vertices(),8u); ASSERT_EQ(m->get_num_tets(),6u);
}
void test_multislab(){
    std::cout<<"Test: multi-slab chaining...\n";
    auto s0=make_4tri(false);
    std::vector<double> c1; auto push=[&](double x,double y,double z){c1.push_back(x);c1.push_back(y);c1.push_back(z);};
    push(0,0,1); push(1,0,1); push(1,1,1); push(0,1,1); push(0,0,2); push(1,0,2); push(1,1,2); push(0,1,2);
    std::vector<uint64_t> t1={0,1,2,6,0,1,6,5,0,5,6,4,0,2,3,7,0,2,7,6,0,6,7,4};
    auto s1=std::make_shared<DeformingUnstructuredMesh>(2,c1,t1,std::vector<int>{1,1,1,1,2,2,2,2},std::vector<double>{1.0,2.0});
    auto remap=s0->append_slab(*s1);
    ASSERT_EQ(s0->get_num_vertices(),12u); ASSERT_EQ(s0->get_num_tets(),12u); ASSERT_EQ(s0->get_n_layers(),3u);
    for(int i=0;i<4;++i) ASSERT_TRUE(remap[i]<8); for(int i=4;i<8;++i) ASSERT_TRUE(remap[i]>=8);
    ASSERT_TRUE(s0->validate_deformation());
}
void test_tracking(){
    std::cout<<"Test: SimplicialEngine moving vortex...\n";
    int nx=3,ny=3,n0=nx*ny; std::vector<double> coords;
    for(int L=0;L<2;++L){ double z=(double)L, sh=L==1?0.15:0; for(int y=0;y<ny;++y) for(int x=0;x<nx;++x){ coords.push_back((double)x+sh*(double)y); coords.push_back((double)y); coords.push_back(z);} }
    auto vid=[&](int x,int y,int L){return (uint64_t)(L*n0+y*nx+x);};
    std::vector<uint64_t> tets; for(int y=0;y<ny-1;++y) for(int x=0;x<nx-1;++x){ uint64_t a0=vid(x,y,0),b0=vid(x+1,y,0),c0=vid(x+1,y+1,0),d0=vid(x,y+1,0),a1=vid(x,y,1),b1=vid(x+1,y,1),c1=vid(x+1,y+1,1),d1=vid(x,y+1,1); tets.insert(tets.end(),{a0,b0,c0,c1,a0,b0,c1,b1,a0,b1,c1,a1}); tets.insert(tets.end(),{a0,c0,d0,d1,a0,c0,d1,c1,a0,c1,d1,a1}); }
    std::vector<int> lov(2*n0); for(int i=0;i<n0;++i) lov[i]=0; for(int i=n0;i<2*n0;++i) lov[i]=1;
    auto mesh=std::make_shared<DeformingUnstructuredMesh>(2,coords,tets,lov,std::vector<double>{0.0,1.0});
    ASSERT_TRUE(mesh->validate_deformation());
    std::cout<<"  mesh: v="<<mesh->get_num_vertices()<<" tets="<<mesh->get_num_tets()<<" edges="<<mesh->count_simplices(1)<<" tris="<<mesh->count_simplices(2)<<"\n";
    uint64_t nv=mesh->get_num_vertices(); ftk::ndarray<double> U,V; U.reshapef({(size_t)nv}); V.reshapef({(size_t)nv});
    for(uint64_t i=0;i<nv;++i){ auto c=mesh->get_vertex_coordinates(i); double x=c[0],y=c[1],z=c[2], cx=1+0.3*z, cy=1; U[i]=x-cx; V[i]=y-cy; }
    std::map<std::string, ftk::ndarray<double>> data={{"U",U},{"V",V}};
    CriticalPointPredicate<2,double> pred; pred.var_names[0]="U"; pred.var_names[1]="V";
    SimplicialEngine<double,CriticalPointPredicate<2,double>> eng(mesh,pred); eng.execute(data); auto cplx=eng.get_complex();
    std::cout<<"  engine: verts="<<cplx.vertices.size()<<" conn="<<cplx.connectivity.size()<<"\n"; ASSERT_TRUE(cplx.vertices.size()>0);
}
void test_decorator(){
    std::cout<<"Test: DeformedExtrudedSimplicialMesh decorator...\n";
    auto base=std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{3,3});
    DeformedExtrudedSimplicialMesh dm(base,1); dm.set_time_coordinate(1,1.0); dm.apply_moving_vortex({1.0,1.0},{0,0},0.8,0.3);
    ASSERT_TRUE(dm.validate_deformation()); ASSERT_TRUE(dm.has_deformation());
    ASSERT_EQ(dm.get_spatial_dimension(),2); ASSERT_EQ(dm.get_total_dimension(),3); ASSERT_EQ(dm.get_num_vertices(),18u);
    ASSERT_TRUE(dm.max_displacement_magnitude()>0); ASSERT_TRUE(std::isfinite(dm.max_displacement_magnitude()));
}
int main(){ std::cout<<"=== test_deforming_unstructured ===\n"; test_topology_counts(); test_cofaces(); test_coords_RZphi(); test_factory(); test_multislab(); test_decorator(); test_tracking(); std::cout<<"\nSummary: "<<passed_tests<<"/"<<total_tests<<" passed\n"; return passed_tests==total_tests?0:1; }
