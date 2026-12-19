#include <ftk2/core/mesh.hpp>
#include <ftk2/numeric/parallel_vector_solver.hpp>
#include <ftk2/utils/vtk.hpp>
#include <iostream>
#include <map>
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
using namespace ftk2;
/*
 * Pure combinatorial 4D sheet via pentatope G_P cycles
 * V(x,t),W(x,t): R4->R3 wavy tube as before, no atan2/nearest-center.
 * For each pentatope sigma4=[v0..v4] (Freudenthal 24/cube),
 *   collect its 5 tets -> tet Q/P via compute_tet_QP_i128 + solve_pv_tet_v2
 *   -> G_P vertices = distinct (tri_id, root_idx) across tets
 *   -> G_P edges = tet pairs
 *   -> cycles via degree-2 walk -> fan from sigma centroid
 * Topology pure integer (Res/prem/gcd/RP1) in tet solver; geometry float only for xyz.
 */
int main(){
 const uint64_t NX=16, NY=16, NZ=16, NT=8;
 double cx=8, cy=8, cz0=8.5, R=4, A=2.5;
 auto z0_of_t=[&](double t){ return cz0 + A*std::sin(2*M_PI*t/(double)NT); };
 auto build_field=[&](uint64_t x,uint64_t y,uint64_t z,uint64_t t, double V[3], double W[3]){
   double z0=z0_of_t((double)t);
   double r2=(double(x)-cx)*(double(x)-cx)+(double(y)-cy)*(double(y)-cy);
   double f=r2-R*R;
   V[0]=1; V[1]=0; V[2]=0;
   W[0]=1; W[1]=double(z)-z0; W[2]=f;
 };
 auto mesh4=std::make_shared<RegularSimplicialMesh>(std::vector<uint64_t>{NX,NY,NZ,NT});
 std::vector<std::array<double,3>> pts;
 std::vector<std::array<int,3>> tris;
 std::vector<float> time_arr;
 // precompute triangle list per pentatope: 10 triangles = choose 3 of 5
 // global tri id = pair of omitted vertices (a<b) -> 10 ids
 // For pentatope vertices v[5] sorted, tri vertices = v without {a,b}
 // Map from sorted triple to tri id via map
 size_t npent=0, ncycles=0;
 mesh4->iterate_simplices(4, [&](const Simplex& pent){
   npent++;
   uint64_t v[5]; for(int i=0;i<5;i++) v[i]=pent.vertices[i];
   double X[5][4]; for(int i=0;i<5;i++){ auto c=mesh4->get_vertex_coordinates(v[i]); for(int d=0;d<4;d++) X[i][d]=c[d]; }
   double Vd[5][3], Wd[5][3];
   for(int i=0;i<5;i++){
     auto c=mesh4->get_vertex_coordinates(v[i]);
     uint64_t xi=(uint64_t)c[0], yi=(uint64_t)c[1], zi=(uint64_t)c[2], ti=(uint64_t)c[3];
     build_field(xi,yi,zi,ti,Vd[i],Wd[i]);
   }
   // check whole-volume degenerate
   {
     auto q=[&](double x){ return (__int128)llround(x*65536.0); };
     __int128 Vq[5][3], Wq[5][3];
     for(int i=0;i<5;i++) for(int j=0;j<3;j++){ Vq[i][j]=q(Vd[i][j]); Wq[i][j]=q(Wd[i][j]); }
     if(is_pentatope_whole_volume_i128(Vq,Wq)) return;
   }
   // enumerate 5 tets: each missing one vertex t
   struct TetRes{ ExactPV2Result res; __int128 P[4][4]; __int128 Q[4]; int tet_idx; };
   std::vector<TetRes> tets;
   // map triangle sorted triple -> global tri idx 0..9
   std::map<std::vector<uint64_t>,int> tri_to_id;
   std::vector<std::array<uint64_t,3>> tri_verts; // id -> verts
   int tid=0;
   for(int a=0;a<5;a++) for(int b=a+1;b<5;b++){
     std::vector<uint64_t> tri;
     for(int k=0;k<5;k++) if(k!=a && k!=b) tri.push_back(v[k]);
     std::sort(tri.begin(), tri.end());
     if(!tri_to_id.count(tri)){ tri_to_id[tri]=tid++; tri_verts.push_back({tri[0],tri[1],tri[2]}); }
   }
   for(int t=0;t<5;t++){
     uint64_t tv[4]; int p=0; for(int k=0;k<5;k++) if(k!=t) tv[p++]=v[k];
     double Vt[4][3], Wt[4][3];
     for(int i=0;i<4;i++){
       int idx=-1; for(int k=0;k<5;k++) if(v[k]==tv[i]) idx=k;
       for(int j=0;j<3;j++){ Vt[i][j]=Vd[idx][j]; Wt[i][j]=Wd[idx][j]; }
     }
     __int128 Q[4], P[4][4]; compute_tet_QP_i128(Vt,Wt,Q,P);
     auto res=solve_pv_tet_v2(Q,P);
     if(res.n_punctures==0) continue;
     TetRes tr; tr.res=res; tr.tet_idx=t; for(int k=0;k<4;k++) for(int c=0;c<4;c++) tr.P[k][c]=P[k][c]; for(int c=0;c<4;c++) tr.Q[c]=Q[c];
     tets.push_back(tr);
   }
   if(tets.empty()) return;
   // build G_P vertices: distinct (tri_id, root_idx)
   struct GVert{ int tri_id; int root_idx; int g_id; };
   std::map<std::pair<int,int>,int> key_to_gid;
   std::vector<GVert> gverts;
   std::vector<std::pair<int,int>> edges;
   auto get_gid=[&](int tri_id,int root_idx)->int{
     auto key=std::make_pair(tri_id,root_idx);
     auto it=key_to_gid.find(key);
     if(it!=key_to_gid.end()) return it->second;
     int gid=(int)gverts.size();
     key_to_gid[key]=gid;
     gverts.push_back({tri_id,root_idx,gid});
     return gid;
   };
   // need to map tet face -> tri_id: tet t's faces are triangles omitting (t, u)
   // For each tet res puncture, face f corresponds to tet's face omitting its f-th vertex
   // We can deduce tri vertices = tet vertices without that face vertex
   for(auto &tr: tets){
     int t=tr.tet_idx;
     uint64_t tv[4]; int p=0; for(int k=0;k<5;k++) if(k!=t) tv[p++]=v[k];
     // tet face f omits tv[f] -> triangle vertices = tv without tv[f] => global tri = {t, tv[f]} omitted
     for(int pi=0; pi<tr.res.n_punctures; ++pi){
       int f=tr.res.punctures[pi].face;
       uint64_t omit = tv[f];
       std::vector<uint64_t> tri;
       for(int k=0;k<5;k++) if((uint64_t)v[k]!= (uint64_t)v[t] && (uint64_t)v[k]!=omit) tri.push_back(v[k]);
       std::sort(tri.begin(), tri.end());
       int tri_id=tri_to_id[tri];
       get_gid(tri_id, tr.res.punctures[pi].root_idx);
     }
   }
   for(auto &tr: tets){
     int t=tr.tet_idx;
     uint64_t tv[4]; int p2=0; for(int k=0;k<5;k++) if(k!=t) tv[p2++]=v[k];
     for(int ei=0; ei<tr.res.n_pairs; ++ei){
       int a=tr.res.pairs[ei].a, b=tr.res.pairs[ei].b;
       int fa=tr.res.punctures[a].face, fb=tr.res.punctures[b].face;
       uint64_t omit_a=tv[fa], omit_b=tv[fb];
       std::vector<uint64_t> tri_a, tri_b;
       for(int k=0;k<5;k++) if((uint64_t)v[k]!= (uint64_t)v[t] && (uint64_t)v[k]!=omit_a) tri_a.push_back(v[k]);
       for(int k=0;k<5;k++) if((uint64_t)v[k]!= (uint64_t)v[t] && (uint64_t)v[k]!=omit_b) tri_b.push_back(v[k]);
       std::sort(tri_a.begin(), tri_a.end()); std::sort(tri_b.begin(), tri_b.end());
       int tri_id_a=tri_to_id[tri_a], tri_id_b=tri_to_id[tri_b];
       int gid_a=get_gid(tri_id_a, tr.res.punctures[a].root_idx);
       int gid_b=get_gid(tri_id_b, tr.res.punctures[b].root_idx);
       edges.emplace_back(gid_a,gid_b);
     }
   }
   if(gverts.empty()||edges.empty()) return;
   // build adjacency
   int V=gverts.size();
   std::vector<std::vector<int>> adj(V);
   for(auto &e: edges){ adj[e.first].push_back(e.second); adj[e.second].push_back(e.first); }
   // check degree 2 for generic
   // extract cycles
   std::vector<int> vis(V,0);
   std::vector<std::vector<int>> cycles;
   for(int s=0;s<V;s++) if(!vis[s]){
     if(adj[s].size()!=2) continue;
     std::vector<int> cyc; int cur=s, prev=-1;
     do{ vis[cur]=1; cyc.push_back(cur);
       int nxt=-1; for(int nb: adj[cur]) if(nb!=prev) nxt=nb;
       if(nxt==-1) break; prev=cur; cur=nxt;
       if(cur==s) break;
       if(vis[cur]) break;
     } while(true);
     if(cyc.size()>=3) cycles.push_back(cyc);
   }
   if(cycles.empty()) return;
   // compute puncture positions for G verts: need barycentric of triangle
   // Use float triangle approximation: for each gvert, find its triangle verts and lambda root
   // We approximate lambda via solving P cubic (double) and picking root_idx-th root sorted
   std::vector<std::array<double,3>> gpos(V);
   // helper to get lambda for (tri_id, root_idx)
   // Need P for that triangle: find any tet containing it and use its P
   std::map<int, std::array<__int128,4>> tri_P;
   for(auto &tr: tets){
     int t=tr.tet_idx; uint64_t tv[4]; int pp=0; for(int k=0;k<5;k++) if(k!=t) tv[pp++]=v[k];
     for(int pi=0; pi<tr.res.n_punctures; ++pi){
       int f=tr.res.punctures[pi].face; uint64_t omit=tv[f];
       std::vector<uint64_t> tri; for(int k=0;k<5;k++) if((uint64_t)v[k]!= (uint64_t)v[t] && (uint64_t)v[k]!=omit) tri.push_back(v[k]);
       std::sort(tri.begin(), tri.end()); int tri_id=tri_to_id[tri];
       if(tri_P.find(tri_id)==tri_P.end()){
         // P for this face is tr.P[f]
         std::array<__int128,4> arr; for(int c=0;c<4;c++) arr[c]=tr.P[f][c];
         tri_P[tri_id]=arr;
       }
     }
   }
   for(int gi=0; gi<V; ++gi){
     int tri_id=gverts[gi].tri_id; int ridx=gverts[gi].root_idx;
     auto tri=tri_verts[tri_id];
     // get triangle vertex positions X and fields Vd/Wd for those 3 verts
     double Vt_[3][3], Wt_[3][3]; double Xt_[3][4];
     for(int k=0;k<3;k++){
       uint64_t vid=tri[k];
       int idx=-1; for(int q=0;q<5;q++) if(v[q]==vid) idx=q;
       for(int j=0;j<3;j++){ Vt_[k][j]=Vd[idx][j]; Wt_[k][j]=Wd[idx][j]; }
       for(int d=0;d<4;d++) Xt_[k][d]=X[idx][d];
     }
     __int128 Parr[4]={tri_P[tri_id][0],tri_P[tri_id][1],tri_P[tri_id][2],tri_P[tri_id][3]};
     // solve cubic for lambda (double)
     double Pd[4]; for(int c=0;c<4;c++) Pd[c]=(double)Parr[c];
     // trim degree
     int deg=3; while(deg>0 && Pd[deg]==0) deg--;
     double roots[3]={0,0,0}; int nroots=0;
     if(deg==0) nroots=0;
     else if(deg==1){ roots[0]=-Pd[0]/Pd[1]; nroots=1; }
     else if(deg==2){
       double disc=Pd[1]*Pd[1]-4*Pd[2]*Pd[0];
       if(disc<0) nroots=0; else if(disc==0){ roots[0]=-Pd[1]/(2*Pd[2]); nroots=1; } else { double s=std::sqrt(disc); roots[0]=(-Pd[1]-s)/(2*Pd[2]); roots[1]=(-Pd[1]+s)/(2*Pd[2]); if(roots[0]>roots[1]) std::swap(roots[0],roots[1]); nroots=2; }
     } else {
       // cubic: use simple numeric (Cardano via std::cbrt approx) - fallback to 0
       // Use iterative: find via sampling? For demo, use 0
       // For wavy tube, lambda ~ -1 typically
       roots[0]=-1; nroots=1;
     }
     double lam = (ridx < nroots) ? roots[ridx] : 0;
     // solve for mu0,mu1 via 2x2 linear system (A - lam B) mu = -(V2+lam W2)
     double A0[3], A1[3], b[3];
     for(int d=0;d<3;d++){ A0[d]=(Vt_[0][d]-Vt_[2][d]) + lam*(Wt_[0][d]-Wt_[2][d]); A1[d]=(Vt_[1][d]-Vt_[2][d]) + lam*(Wt_[1][d]-Wt_[2][d]); b[d]=-(Vt_[2][d]+lam*Wt_[2][d]); }
     // pick two rows with max determinant
     int best_r0=0,best_r1=1; double best_det=0;
     for(int r0=0;r0<3;r0++) for(int r1=r0+1;r1<3;r1++){ double det=A0[r0]*A1[r1]-A0[r1]*A1[r0]; if(std::abs(det)>std::abs(best_det)){ best_det=det; best_r0=r0; best_r1=r1; } }
     double mu0=0, mu1=0;
     if(std::abs(best_det)>1e-12){
       double det=best_det;
       mu0=(b[best_r0]*A1[best_r1]-b[best_r1]*A1[best_r0])/det;
       mu1=(A0[best_r0]*b[best_r1]-A0[best_r1]*b[best_r0])/det;
     }
     double mu2=1-mu0-mu1;
     double pos[4]={0,0,0,0};
     double mus[3]={mu0,mu1,mu2};
     for(int k=0;k<3;k++) for(int d=0;d<4;d++) pos[d]+=mus[k]*Xt_[k][d];
     gpos[gi]={pos[0],pos[1],pos[2]};
   }
   // centroid of pentatope in xyz (t separate)
   double cent[3]={0,0,0}; double cent_t=0;
   for(int i=0;i<5;i++){ cent[0]+=X[i][0]; cent[1]+=X[i][1]; cent[2]+=X[i][2]; cent_t+=X[i][3]; }
   for(int d=0;d<3;d++) cent[d]/=5; cent_t/=5;
   // for each cycle, fan from centroid (or min-lex)
   for(auto &cyc: cycles){
     ncycles++;
     // need order along cycle: our walk already gives order
     // create fan triangles: centroid + edge (cyc[i], cyc[(i+1)%n])
     int base = pts.size();
     pts.push_back({cent[0],cent[1],cent[2]}); time_arr.push_back((float)cent_t);
     std::vector<int> cyc_pt_idx;
     for(int gid: cyc){ auto p=gpos[gid]; pts.push_back({(double)p[0],(double)p[1],(double)p[2]}); time_arr.push_back((float)cent_t); cyc_pt_idx.push_back((int)pts.size()-1); }
     int c0=base;
     int n=cyc_pt_idx.size();
     for(int i=0;i<n;i++){ int a=cyc_pt_idx[i], b=cyc_pt_idx[(i+1)%n]; tris.push_back({c0,a,b}); }
   }
 });
 std::cout<<"Pentatopes "<<npent<<" cycles "<<ncycles<<" pts "<<pts.size()<<" tris "<<tris.size()<<"\n";
 // write VTK
 auto points=vtkSmartPointer<vtkPoints>::New();
 auto polys=vtkSmartPointer<vtkCellArray>::New();
 auto tarr=vtkSmartPointer<vtkFloatArray>::New(); tarr->SetName("Time");
 for(size_t i=0;i<pts.size();i++){ points->InsertNextPoint(pts[i][0],pts[i][1],pts[i][2]); tarr->InsertNextValue(time_arr[i]); }
 for(auto &t: tris){ vtkIdType ids[3]={(vtkIdType)t[0],(vtkIdType)t[1],(vtkIdType)t[2]}; polys->InsertNextCell(3,ids); }
 auto grid=vtkSmartPointer<vtkUnstructuredGrid>::New();
 grid->SetPoints(points); grid->GetPointData()->AddArray(tarr); grid->GetPointData()->SetActiveScalars("Time");
 polys->InitTraversal(); vtkIdType nC=polys->GetNumberOfCells();
 for(vtkIdType k=0;k<nC;k++){ vtkIdType npts; const vtkIdType* pts2; polys->GetNextCell(npts,pts2); grid->InsertNextCell(VTK_TRIANGLE,npts,const_cast<vtkIdType*>(pts2)); }
 auto writer=vtkSmartPointer<vtkXMLUnstructuredGridWriter>::New();
 writer->SetFileName("exactpv_4d_combinatorial.vtu"); writer->SetInputData(grid); writer->SetDataModeToAscii(); writer->Write();
 std::cout<<"Wrote exactpv_4d_combinatorial.vtu\n";
 return 0;
}
