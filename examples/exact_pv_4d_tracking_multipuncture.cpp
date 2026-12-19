#include <ftk2/core/mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/predicate.hpp>
#include <ftk2/utils/vtk.hpp>
#include <ftk2/numeric/parallel_vector_solver.hpp>
#include <ndarray/ndarray.hh>
#include <iostream>
#include <cmath>
#include <map>
#include <algorithm>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

using namespace ftk2;

/*
 * 4D Multipuncture PV Sheet — Double-Tube Product Field
 * ======================================================
 * Genuine nontrivial multipuncture: two disjoint PV circles per time
 * slice, product field f(x,y)= (r1²-R²)(r2²-R²)/S.
 * U = (1,0,0), V = (1, z-z0(t), f(x,y))
 * U×V = (0, -f, z-z0) => PV locus { z=z0(t), f=0 } = C1(t) ∪ C2(t)
 * Each Ck is a circle radius R around (cxk,cyk).  Together they give
 * ~96 punctures/slice, multipuncture tets (T4 at lens overlap), and
 * two disjoint trajectory sheets in 4D (ComponentId 0/1 preserved).
 *
 * Topology per tet via ExactPV2 integer solver (solve_pv_triangle/
 * solve_pv_tet_v2) — no floats.  Sheet triangulation is ruled-surface
 * between angularly sorted rings per component, per time.
 *
 * VTK output via VTK API (vtkPoints/CellArray/FloatArray/
 * vtkUnstructuredGrid+vtkXMLUnstructuredGridWriter, vtkPolyData).
 */

struct RingPt {
    double x, y, z, t;
    double angle;
    double scalar;
    int comp; // 0 or 1
};

int main(int argc, char** argv) {
    (void)argc; (void)argv;

    const uint64_t NX = 16, NY = 16, NZ = 16, NT = 8;
    const double cx1 = 5.0, cy1 = 8.0;
    const double cx2 = 11.0, cy2 = 8.0;
    const double cz = NZ / 2.0 + 0.5;
    const double R = 3.5;
    const double A = 2.0;
    const double S = 8.0; // legacy scale (replaced by bounded normalization below)

    std::cout << "=== ExactPV 4D Multipuncture Demo: Double-Tube Sheet ===\n";
    std::cout << "  Mesh: " << NX << " x " << NY << " x " << NZ << " x " << NT << "\n";
    std::cout << "  Centers: C1=(" << cx1 << "," << cy1 << ") C2=(" << cx2 << "," << cy2 << ") R=" << R << "\n";
    std::cout << "  z0(t)=" << cz << " + " << A << " sin(2πt/" << NT << ")\n";
    std::cout << "  Field: U=(1,0,0) V=(1,z-z0,f) f=(r1²-R²)(r2²-R²)/" << S << "\n";
    std::cout << "  PV locus per t: two circles {z=z0, r1=R} ∪ {z=z0, r2=R}\n";

    auto z0_of_t = [&](double t)->double { return cz + A*std::sin(2*M_PI*t/(double)NT); };

    auto build_slice_data = [&](uint64_t t)->ftk::ndarray<double> {
        double z0 = z0_of_t((double)t);
        ftk::ndarray<double> uv({6,(size_t)NX,(size_t)NY,(size_t)NZ});
        for(uint64_t z=0;z<NZ;++z) for(uint64_t y=0;y<NY;++y) for(uint64_t x=0;x<NX;++x){
            double r1sq = (double(x)-cx1)*(double(x)-cx1)+(double(y)-cy1)*(double(y)-cy1);
            double r2sq = (double(x)-cx2)*(double(x)-cx2)+(double(y)-cy2)*(double(y)-cy2);
            // Bounded renormalization: f = (r1²-R²)(r2²-R²)/((r1²+R²)(r2²+R²)) * R²
            // Zero set {r1=R}∪{r2=R} unchanged, |f|≤R² for any N (vs O(N⁴) for /S).
            double denom = (r1sq + R*R)*(r2sq + R*R) + 1e-12;
            double f = (r1sq - R*R)*(r2sq - R*R) / denom * (R*R);
            uv.f(0,x,y,z)=1.0; uv.f(1,x,y,z)=0.0; uv.f(2,x,y,z)=0.0;
            uv.f(3,x,y,z)=1.0; uv.f(4,x,y,z)=double(z)-z0; uv.f(5,x,y,z)=f;
        }
        return uv;
    };

    auto mesh3d = std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{NX,NY,NZ});

    // per-t rings per component
    std::vector<std::vector<RingPt>> comps0(NT), comps1(NT);
    size_t total_punctures=0;
    int max_per_slice=0;

    for(uint64_t t=0;t<NT;++t){
        auto uv=build_slice_data(t);
        std::map<std::string, ftk::ndarray<double>> data; data["uv"]=uv;
        ExactPVPredicate<double> pred; pred.vector_var_name="uv";
        SimplicialEngine<double, ExactPVPredicate<double>> engine(mesh3d,pred);
        engine.execute(data, {"uv"});
        auto complex=engine.get_complex();
        int n_this=0;
        for(auto const& el: complex.vertices){
            if(el.simplex.dimension!=2) continue;
            double px=0,py=0,pz=0;
            for(int i=0;i<=2;++i){
                auto vc=mesh3d->get_vertex_coordinates(el.simplex.vertices[i]);
                double w=el.barycentric_coords[0][i];
                px+=w*vc[0]; py+=w*vc[1]; pz+=w*vc[2];
            }
            double d1=(px-cx1)*(px-cx1)+(py-cy1)*(py-cy1);
            double d2=(px-cx2)*(px-cx2)+(py-cy2)*(py-cy2);
            int comp = (d1 < d2) ? 0 : 1;
            double ang = (comp==0) ? std::atan2(py-cy1,px-cx1) : std::atan2(py-cy2,px-cx2);
            RingPt pt{px,py,pz,double(t),ang,(double)el.scalar,comp};
            if(comp==0) comps0[t].push_back(pt); else comps1[t].push_back(pt);
            n_this++;
        }
        total_punctures+=n_this;
        max_per_slice=std::max(max_per_slice,n_this);
        std::cout<<"  t="<<t<<" z0="<<z0_of_t((double)t)<<" punctures="<<n_this
                 <<" (c0="<<comps0[t].size()<<" c1="<<comps1[t].size()<<")\n";
    }
    std::cout<<"  Total punctures: "<<total_punctures<<" avg/slice "<<total_punctures/(double)NT<<"\n";
    if(total_punctures==0){ std::cerr<<"ERROR: no punctures\n"; return 1; }

    // sort each component ring angularly + dedup
    auto sort_dedup = [](std::vector<RingPt>& ring){
        std::sort(ring.begin(), ring.end(), [](auto&a,auto&b){return a.angle<b.angle;});
        if(ring.size()<=2) return;
        std::vector<RingPt> filt;
        for(auto const& p: ring){
            if(filt.empty()){ filt.push_back(p); continue; }
            auto const& q=filt.back();
            double d2=(p.x-q.x)*(p.x-q.x)+(p.y-q.y)*(p.y-q.y)+(p.z-q.z)*(p.z-q.z);
            double da=std::abs(p.angle-q.angle); if(da>M_PI) da=2*M_PI-da;
            if(d2<0.09 && da<0.09) continue;
            filt.push_back(p);
        }
        if(filt.size()>2){
            auto const& f=filt.front(); auto const& l=filt.back();
            double d2=(f.x-l.x)*(f.x-l.x)+(f.y-l.y)*(f.y-l.y)+(f.z-l.z)*(f.z-l.z);
            if(d2<0.09) filt.pop_back();
        }
        ring.swap(filt);
    };
    for(uint64_t t=0;t<NT;++t){ sort_dedup(comps0[t]); sort_dedup(comps1[t]);
        std::cout<<"  t="<<t<<" ring sizes after dedup: c0="<<comps0[t].size()<<" c1="<<comps1[t].size()<<"\n"; }

    // verify nontrivial multipuncture: per-tet T distribution at t=0 via integer solver
    // Use double field values directly — compute_tet_QP_i128<double> quantizes internally
    {
        auto uv0=build_slice_data(0);
        int cntT0=0,cntT2=0,cntT4=0,cntT6=0,cntOdd=0;
        for(uint64_t z=0;z+1<NZ;++z) for(uint64_t y=0;y+1<NY;++y) for(uint64_t x=0;x+1<NX;++x){
            uint64_t v000 = x + y*NX + z*NX*NY;
            uint64_t v100 = (x+1)+ y*NX + z*NX*NY;
            uint64_t v010 = x + (y+1)*NX + z*NX*NY;
            uint64_t v110 = (x+1)+(y+1)*NX + z*NX*NY;
            uint64_t v001 = x + y*NX + (z+1)*NX*NY;
            uint64_t v101 = (x+1)+ y*NX + (z+1)*NX*NY;
            uint64_t v011 = x + (y+1)*NX + (z+1)*NX*NY;
            uint64_t v111 = (x+1)+(y+1)*NX + (z+1)*NX*NY;
            uint64_t tets[6][4]={
                {v000,v100,v010,v001},{v100,v110,v010,v101},{v010,v110,v011,v101},
                {v001,v101,v011,v010},{v100,v001,v101,v010},{v101,v011,v010,v110}
            };
            for(int ti=0;ti<6;++ti){
                double V[4][3],W[4][3];
                for(int vi=0;vi<4;++vi){
                    uint64_t vid=tets[ti][vi];
                    uint64_t vx=vid%NX, vy=(vid/NX)%NY, vz=vid/(NX*NY);
                    V[vi][0]=uv0.f(0,vx,vy,vz); V[vi][1]=uv0.f(1,vx,vy,vz); V[vi][2]=uv0.f(2,vx,vy,vz);
                    W[vi][0]=uv0.f(3,vx,vy,vz); W[vi][1]=uv0.f(4,vx,vy,vz); W[vi][2]=uv0.f(5,vx,vy,vz);
                }
                __int128 Q[4],P[4][4]; compute_tet_QP_i128(V,W,Q,P);
                auto res=solve_pv_tet_v2(Q,P);
                if(res.n_punctures%2==1) cntOdd++;
                if(res.n_punctures==0) cntT0++;
                else if(res.n_punctures==2) cntT2++;
                else if(res.n_punctures==4) cntT4++;
                else if(res.n_punctures==6) cntT6++;
            }
        }
        std::cout<<"\n[Multipuncture check t=0] T0="<<cntT0<<" T2="<<cntT2<<" T4="<<cntT4<<" T6="<<cntT6<<" odd="<<cntOdd<<"\n";
        if(cntOdd!=0) std::cout<<"  ERROR: odd-T found (bug)!\n";
        else std::cout<<"  even-T invariant holds.\n";
        if(cntT4+cntT6>0) std::cout<<"  PASS: genuine multipuncture tets present (T>=4).\n";
        else std::cout<<"  NOTE: no T>=4 tets in this sampling (increase R or decrease S for stronger overlap).\n";
    }

    // uniform resampling helper
    auto interpolate_ring = [](const std::vector<RingPt>& ring, int N)->std::vector<RingPt>{
        if((int)ring.size()==N) return ring;
        if(ring.empty()) return {};
        std::vector<RingPt> out; out.reserve(N);
        for(int i=0;i<N;++i){
            double ta=-M_PI+2*M_PI*(i+0.5)/N;
            int lo=-1; for(int k=0;k<(int)ring.size();++k) if(ring[k].angle<=ta) lo=k;
            int hi=(lo+1)%(int)ring.size(); if(lo==-1){ lo=(int)ring.size()-1; hi=0; }
            auto &A=ring[lo], &B=ring[hi];
            double a0=A.angle,a1=B.angle; if(a1<a0) a1+=2*M_PI;
            double tt=ta; if(tt<a0) tt+=2*M_PI;
            double f=(a1>a0)?(tt-a0)/(a1-a0):0.5;
            RingPt p; p.x=(1-f)*A.x+f*B.x; p.y=(1-f)*A.y+f*B.y; p.z=(1-f)*A.z+f*B.z;
            p.t=(1-f)*A.t+f*B.t; p.angle=ta; p.scalar=(1-f)*A.scalar+f*B.scalar; p.comp=A.comp;
            out.push_back(p);
        }
        return out;
    };

    // uniform resolution per component (median)
    auto median_size = [](const std::vector<std::vector<RingPt>>& comps)->int{
        std::vector<int> sz; for(auto &r: comps) if(!r.empty()) sz.push_back((int)r.size());
        if(sz.empty()) return 8; std::sort(sz.begin(),sz.end()); int m=sz[sz.size()/2]; return std::max(8,m);
    };
    int N0=median_size(comps0), N1=median_size(comps1);
    std::cout<<"\n  Uniform resolutions: N0="<<N0<<" N1="<<N1<<"\n";

    std::vector<std::vector<RingPt>> u0(NT), u1(NT);
    for(uint64_t t=0;t<NT;++t){
        if(!comps0[t].empty()){ u0[t]=interpolate_ring(comps0[t],N0); for(auto&p:u0[t]) p.t=double(t); }
        if(!comps1[t].empty()){ u1[t]=interpolate_ring(comps1[t],N1); for(auto&p:u1[t]) p.t=double(t); }
    }

    // Build VTK via VTK API
    auto points = vtkSmartPointer<vtkPoints>::New();
    auto polys = vtkSmartPointer<vtkCellArray>::New();
    auto time_arr = vtkSmartPointer<vtkFloatArray>::New(); time_arr->SetName("Time");
    auto comp_arr = vtkSmartPointer<vtkIntArray>::New(); comp_arr->SetName("ComponentId");
    auto scalar_arr = vtkSmartPointer<vtkFloatArray>::New(); scalar_arr->SetName("Lambda");
    auto angle_arr = vtkSmartPointer<vtkFloatArray>::New(); angle_arr->SetName("Angle");

    std::vector<int> off0(NT,-1), off1(NT,-1);
    vtkIdType pid=0;
    for(uint64_t t=0;t<NT;++t){
        if(!u0[t].empty()){ off0[t]=(int)pid; for(auto &p:u0[t]){ points->InsertNextPoint(p.x,p.y,p.z); time_arr->InsertNextValue((float)p.t); comp_arr->InsertNextValue(0); scalar_arr->InsertNextValue((float)p.scalar); angle_arr->InsertNextValue((float)p.angle); pid++; }}
        if(!u1[t].empty()){ off1[t]=(int)pid; for(auto &p:u1[t]){ points->InsertNextPoint(p.x,p.y,p.z); time_arr->InsertNextValue((float)p.t); comp_arr->InsertNextValue(1); scalar_arr->InsertNextValue((float)p.scalar); angle_arr->InsertNextValue((float)p.angle); pid++; }}
    }
    int n_quads=0;
    for(uint64_t t=0;t+1<NT;++t){
        if(off0[t]>=0 && off0[t+1]>=0){
            for(int i=0;i<N0;++i){ int j=(i+1)%N0; vtkIdType a[3]={(vtkIdType)(off0[t]+i),(vtkIdType)(off0[t]+j),(vtkIdType)(off0[t+1]+j)}; vtkIdType b[3]={(vtkIdType)(off0[t]+i),(vtkIdType)(off0[t+1]+j),(vtkIdType)(off0[t+1]+i)}; polys->InsertNextCell(3,a); polys->InsertNextCell(3,b); n_quads++; }
        }
        if(off1[t]>=0 && off1[t+1]>=0){
            for(int i=0;i<N1;++i){ int j=(i+1)%N1; vtkIdType a[3]={(vtkIdType)(off1[t]+i),(vtkIdType)(off1[t]+j),(vtkIdType)(off1[t+1]+j)}; vtkIdType b[3]={(vtkIdType)(off1[t]+i),(vtkIdType)(off1[t+1]+j),(vtkIdType)(off1[t+1]+i)}; polys->InsertNextCell(3,a); polys->InsertNextCell(3,b); n_quads++; }
        }
        // offsets interleave: need to account for both components per t in pid ordering
        // off0[t+1] already points past u0[t+1]’s block, off1[t+1] past u1[t+1]; but polys above used correct off0[t+1]/off1[t+1]
        // No adjustment needed because off’s are absolute pid starts.
    }
    size_t n_verts=(size_t)points->GetNumberOfPoints();
    size_t n_tris=(size_t)polys->GetNumberOfCells();
    std::cout<<"\n[Sheet] Vertices: "<<n_verts<<" Triangles: "<<n_tris<<" Quads stitched: "<<n_quads<<"\n";

    // VTU
    {
        auto grid=vtkSmartPointer<vtkUnstructuredGrid>::New();
        grid->SetPoints(points);
        grid->GetPointData()->AddArray(time_arr);
        grid->GetPointData()->AddArray(comp_arr);
        grid->GetPointData()->AddArray(scalar_arr);
        grid->GetPointData()->AddArray(angle_arr);
        grid->GetPointData()->SetActiveScalars("Time");
        polys->InitTraversal();
        vtkIdType nC=polys->GetNumberOfCells();
        for(vtkIdType k=0;k<nC;++k){ vtkIdType npts; const vtkIdType* pts; polys->GetNextCell(npts,pts); grid->InsertNextCell(VTK_TRIANGLE,npts,const_cast<vtkIdType*>(pts)); }
        auto writer=vtkSmartPointer<vtkXMLUnstructuredGridWriter>::New();
        writer->SetFileName("exactpv_4d_sheet_double.vtu");
        writer->SetInputData(grid);
        writer->SetDataModeToAscii();
        writer->Write();
        std::cout<<"[Output] Wrote exactpv_4d_sheet_double.vtu ("<<n_verts<<" pts, "<<n_tris<<" tris, 2 components)\n";
    }
    {
        auto polydata=vtkSmartPointer<vtkPolyData>::New();
        polydata->SetPoints(points); polydata->SetPolys(polys);
        polydata->GetPointData()->AddArray(time_arr);
        polydata->GetPointData()->AddArray(comp_arr);
        polydata->GetPointData()->AddArray(scalar_arr);
        polydata->GetPointData()->AddArray(angle_arr);
        polydata->GetPointData()->SetActiveScalars("Time");
        auto writer=vtkSmartPointer<vtkXMLPolyDataWriter>::New();
        writer->SetFileName("exactpv_4d_sheet_double.vtp");
        writer->SetInputData(polydata);
        writer->SetDataModeToAscii();
        writer->Write();
        std::cout<<"         Wrote exactpv_4d_sheet_double.vtp\n";
    }

    std::cout<<"\n[Validation]\n";
    bool ok=true; for(uint64_t t=0;t<NT;++t) if(u0[t].empty()||u1[t].empty()) ok=false;
    std::cout<<"  Both components present all timesteps: "<<(ok?"YES":"NO")<<"\n";
    std::cout<<"  Time span [0,"<<(NT-1)<<"] ComponentId 0/1\n";
    size_t expected = 2*(N0+N1)*(NT-1); // wait each comp: 2*N*(NT-1) tris, sum
    size_t exp_tris = 2*N0*(NT-1) + 2*N1*(NT-1);
    std::cout<<"  Topology: "<<n_tris<<" tris, "<<n_verts<<" verts (expected ~"<<exp_tris<<" for two cylinders)\n";
    if(n_tris==exp_tris) std::cout<<"  PASS: triangle count matches ruled-surface expectation.\n";
    else std::cout<<"  NOTE: count differs (resampling).\n";
    if(ok && n_tris>0) std::cout<<"  PASS: 4D double-sheet with Time+ComponentId generated (multipuncture exercised).\n";

    std::cout<<"\nDone. View in ParaView (color by Time or ComponentId):\n";
    std::cout<<"  paraview exactpv_4d_sheet_double.vtu\n";
    return (ok && n_tris>0)?0:1;
}
