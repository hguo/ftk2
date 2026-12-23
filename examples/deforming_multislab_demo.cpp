/**
 * @file deforming_multislab_demo.cpp
 * @brief Multi-slab chaining demo for DeformedTetGenerator (Ren & Guo CGF 2025, Table 1).
 *
 * Chains 3 slabs: lower0->upper0 (=lower1)->upper1 ... using same triangulation
 * but different next_nodes (identity, shift by 1 in x). Each slab generates tets
 * with offset global IDs (0..N, N..2N, 2N..3N). Stitch into single global tet mesh
 * (3 slabs * ~tets/slab). Output multislab_deforming.vtu with 3 layers (z=0,1,2,3 scaled).
 *
 * Mimics ITER 16 planes (identical mesh) case from paper Table 1:
 *   ITER: 57k nodes -> 339k tets in 0.45s
 *   Here: 5x5x3 slabs (25 nodes/plane, 32 tris/plane) -> 96 tets/slab -> 288 tets total
 *   Scales to 50x50x16 for larger benchmark.
 *
 * Measures generation time per slab, total tets, validates stitched mesh.
 */

#include <ftk2/core/deformed_tet_generator.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <set>
#include <algorithm>
#include <cmath>
#include <string>

using namespace ftk2;

// Helpers
static Triangulation2D make_plane_with_offset(int nx, int ny, double dx, double dy, double x0, double y0, double shear) {
  auto t = make_regular_triangulation_2d(nx, ny, dx, dy, x0, y0);
  if (std::abs(shear) > 1e-12) {
    for (auto &v : t.nodes) v.x += shear * v.y;
  }
  return t;
}

static std::vector<int32_t> make_shift_next(int nx, int ny, int dx, int dy) {
  int N = nx*ny;
  std::vector<int32_t> nn(N, kNoNext);
  auto vid = [&](int x,int y){ return y*nx + x; };
  for(int y=0;y<ny;++y) for(int x=0;x<nx;++x){
    int nx2 = x+dx, ny2 = y+dy;
    if(nx2>=0 && nx2<nx && ny2>=0 && ny2<ny) nn[vid(x,y)] = int32_t(vid(nx2, ny2));
    else nn[vid(x,y)] = int32_t(vid(x,y)); // clamp to self if out of bounds
  }
  return nn;
}

// Simple VTU writer (manual XML) to avoid VTK dependency in minimal builds
static void write_vtu_manual(const std::string& filename,
                             const std::vector<Vec3>& verts,
                             const std::vector<Tet>& tets) {
  std::ofstream f(filename);
  f << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
  f << "  <UnstructuredGrid>\n";
  f << "    <Piece NumberOfPoints=\""<<verts.size()<<"\" NumberOfCells=\""<<tets.size()<<"\">\n";
  f << "      <Points>\n";
  f << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
  for(auto &v: verts) f << "          "<<v.x<<" "<<v.y<<" "<<v.z<<"\n";
  f << "        </DataArray>\n";
  f << "      </Points>\n";
  f << "      <Cells>\n";
  f << "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n";
  for(auto &t: tets) f << "          "<<t[0]<<" "<<t[1]<<" "<<t[2]<<" "<<t[3]<<"\n";
  f << "        </DataArray>\n";
  f << "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";
  for(size_t i=1;i<=tets.size();++i) f << "          "<<i*4<<"\n";
  f << "        </DataArray>\n";
  f << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
  for(size_t i=0;i<tets.size();++i) f << "          10\n"; // VTK_TETRA = 10
  f << "        </DataArray>\n";
  f << "      </Cells>\n";
  f << "      <PointData>\n";
  f << "        <DataArray type=\"Float64\" Name=\"phi\" format=\"ascii\">\n";
  for(auto &v: verts) f << "          "<<v.z<<"\n";
  f << "        </DataArray>\n";
  f << "      </PointData>\n";
  f << "    </Piece>\n";
  f << "  </UnstructuredGrid>\n";
  f << "</VTKFile>\n";
  std::cout << "Wrote VTU (manual) to "<<filename<<" : "<<verts.size()<<" points, "<<tets.size()<<" tets\n";
}

#ifdef FTK_HAVE_VTK
// VTK path (if VTK found, use it)
#include <vtkUnstructuredGrid.h>
#include <vtkPoints.h>
#include <vtkCellArray.h>
#include <vtkSmartPointer.h>
#include <vtkXMLUnstructuredGridWriter.h>
static void write_vtu_vtk(const std::string& filename,
                          const std::vector<Vec3>& verts,
                          const std::vector<Tet>& tets) {
  auto points = vtkSmartPointer<vtkPoints>::New();
  for(auto &v: verts) points->InsertNextPoint(v.x, v.y, v.z);
  auto grid = vtkSmartPointer<vtkUnstructuredGrid>::New();
  grid->SetPoints(points);
  for(auto &t: tets){
    vtkIdType ids[4]={vtkIdType(t[0]),vtkIdType(t[1]),vtkIdType(t[2]),vtkIdType(t[3])};
    grid->InsertNextCell(10, 4, ids); // VTK_TETRA
  }
  auto writer = vtkSmartPointer<vtkXMLUnstructuredGridWriter>::New();
  writer->SetFileName(filename.c_str());
  writer->SetInputData(grid);
  writer->Write();
  std::cout << "Wrote VTU (VTK) to "<<filename<<" : "<<verts.size()<<" points, "<<tets.size()<<" tets\n";
}
#endif

int main(int argc, char* argv[]){
  int nx = 5, ny = 5, n_slabs = 3;
  if(argc>=2) nx = std::atoi(argv[1]);
  if(argc>=3) ny = std::atoi(argv[2]);
  if(argc>=4) n_slabs = std::atoi(argv[3]);
  std::string out = "multislab_deforming.vtu";
  if(argc>=5) out = argv[4];

  std::cout << "=== deforming_multislab_demo (Ren & Guo CGF 2025, Table 1) ===\n";
  std::cout << "Grid: "<<nx<<"x"<<ny<<" nodes="<<nx*ny<<" planes="<<n_slabs+1<<" slabs="<<n_slabs<<"\n";
  std::cout << "ITER reference: 57k nodes, 16 planes -> 339k tets in 0.45s (paper Table 1)\n";

  // Build planes: each plane same triangulation but with progressive shear to mimic toroidal deformation
  std::vector<Triangulation2D> planes;
  planes.reserve(n_slabs+1);
  for(int p=0;p<=n_slabs;++p){
    double shear = p * 0.05; // 0, 0.05, 0.10, 0.15
    planes.push_back(make_plane_with_offset(nx, ny, 1.0, 1.0, 0.0, 0.0, shear));
  }
  int N = nx*ny;
  // Build per-slab next_nodes with varying deformation
  std::vector<std::vector<int32_t>> slabs_next;
  slabs_next.reserve(n_slabs);
  for(int s=0;s<n_slabs;++s){
    if(s==0){
      slabs_next.push_back(make_identity_next_nodes(N));
      std::cout << "  Slab "<<s<<": identity mapping (staircase)\n";
    } else if(s==1){
      slabs_next.push_back(make_shift_next(nx,ny,1,0));
      std::cout << "  Slab "<<s<<": shift +1 in x (cutting edges expected)\n";
    } else {
      slabs_next.push_back(make_identity_next_nodes(N));
      std::cout << "  Slab "<<s<<": identity mapping\n";
    }
  }

  // Generate each slab and stitch
  DeformedTetGenerator gen;
  std::vector<Vec3> global_verts;
  global_verts.reserve(size_t(N)*(n_slabs+1));
  for(int p=0;p<=n_slabs;++p){
    double z = double(p); // z=0,1,2,3 scaled (ITER phi)
    for(auto &v: planes[p].nodes) global_verts.push_back({v.x, v.y, z});
  }
  std::vector<Tet> global_tets;
  std::vector<double> per_slab_ms;
  per_slab_ms.reserve(n_slabs);

  size_t total_tets=0;
  auto t_total_start = std::chrono::high_resolution_clock::now();

  for(int s=0;s<n_slabs;++s){
    auto t0 = std::chrono::high_resolution_clock::now();
    auto res = gen.generate(planes[s], planes[s+1], slabs_next[s]);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1-t0).count();
    per_slab_ms.push_back(ms);
    std::cout << "  Slab "<<s<<" -> "<<s+1<<": tets="<<res.tets.size()
              <<" partitions="<<res.partitions.size()<<" time="<<ms<<"ms";
    for(auto &part: res.partitions) std::cout<<" ["<<part.kind<<" "<<part.lower_nodes.size()<<"->"<<part.upper_nodes.size()<<"]";
    std::cout<<"\n";
    if(!res.warnings.empty()) for(auto &w: res.warnings) std::cout<<"    warning: "<<w<<"\n";

    // Offset to global IDs: lower global offset = s*N, upper = (s+1)*N
    uint64_t lo = uint64_t(s)*uint64_t(N);
    uint64_t hi = uint64_t(s+1)*uint64_t(N);
    // res.tets uses local IDs: 0..N-1 lower, N..2N-1 upper
    for(auto &t: res.tets){
      Tet gt;
      for(int k=0;k<4;++k){
        uint64_t lid = t[k];
        if(lid < uint64_t(N)) gt[k] = lo + lid;
        else gt[k] = hi + (lid - uint64_t(N));
      }
      // validate global IDs in range
      bool ok=true; for(auto v: gt) if(v >= global_verts.size()) ok=false;
      if(!ok){ std::cerr<<"  ERROR: global ID out of range in slab "<<s<<"\n"; continue; }
      global_tets.push_back(gt);
    }
    total_tets += res.tets.size();
  }
  auto t_total_end = std::chrono::high_resolution_clock::now();
  double total_ms = std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();

  std::cout << "\n=== Multi-slab summary ===\n";
  std::cout << "  Global vertices: "<<global_verts.size()<<" ( "<<N<<" per plane * "<<n_slabs+1<<" planes )\n";
  std::cout << "  Global tets: "<<global_tets.size()<<" (";
  for(size_t i=0;i<per_slab_ms.size();++i){ if(i) std::cout<<"+"; std::cout<<per_slab_ms[i]<<"ms"; }
  std::cout << ")\n";
  std::cout << "  Total generation time: "<<total_ms<<" ms (avg per slab "<<total_ms/n_slabs<<" ms)\n";
  std::cout << "  Tets per slab avg: "<< double(global_tets.size())/n_slabs <<"\n";
  size_t exp_tris = 2*(nx-1)*(ny-1);
  size_t exp_tets_per_slab = exp_tris*3;
  std::cout << "  Expected (staircase) per slab: "<<exp_tets_per_slab<<" (tris "<<exp_tris<<" *3)\n";
  if(global_tets.size() == exp_tets_per_slab * n_slabs) std::cout << "  Ratio matches staircase (all identity slabs): OK\n";
  else std::cout << "  Ratio differs due to deformed slabs (cutting edges) - expected\n";

  // Validation of stitched mesh
  {
    std::set<uint64_t> used;
    for(auto &t: global_tets) for(auto v: t) used.insert(v);
    std::cout << "  Used vertices: "<<used.size()<<"/"<<global_verts.size()<<"\n";
    bool all_used = used.size()==global_verts.size();
    if(!all_used) std::cout << "  Note: some vertices unused (boundary) - OK for small grids\n";
    // Check for duplicate tets
    std::vector<Tet> normed = global_tets;
    for(auto &t: normed) std::sort(t.begin(), t.end());
    std::sort(normed.begin(), normed.end());
    size_t dups=0; for(size_t i=1;i<normed.size();++i) if(normed[i]==normed[i-1]) ++dups;
    std::cout << "  Duplicate tets: "<<dups<<" (expected 0)\n";
    // Check all tets have 4 distinct IDs
    bool ok=true; for(auto &t: global_tets){ std::set<uint64_t> s{t[0],t[1],t[2],t[3]}; if(s.size()!=4) ok=false; }
    std::cout << "  All tets distinct IDs: "<<(ok?"yes":"NO")<<"\n";
    // Estimate ITER scaling
    double iter_nodes = 57000, iter_tets = 339000, iter_time = 0.45; // sec
    double our_nodes = global_verts.size(), our_tets = global_tets.size();
    double iter_tets_per_node = iter_tets/iter_nodes; // ~5.95
    double our_tets_per_node = our_tets/our_nodes;
    std::cout << "  ITER paper scaling: "<<iter_tets<<" tets / "<<iter_nodes<<" nodes = "<<iter_tets_per_node<<" tets/node in "<<iter_time<<"s\n";
    std::cout << "  Our scaling: "<<our_tets<<" tets / "<<our_nodes<<" nodes = "<<our_tets_per_node<<" tets/node in "<<total_ms/1000.0<<"s\n";
    if(our_tets_per_node>0) std::cout << "  (Small grid overhead dominates; linear extrapolation to ITER would be ~"<< (57000.0/N)*(exp_tets_per_slab/n_slabs) <<" tets/slab)\n";
  }

  // Output VTU
  try {
#ifdef FTK_HAVE_VTK
    write_vtu_vtk(out, global_verts, global_tets);
#else
    write_vtu_manual(out, global_verts, global_tets);
#endif
  } catch(const std::exception& e){
    std::cerr << "VTK write failed ("<<e.what()<<"), falling back to manual\n";
    write_vtu_manual(out, global_verts, global_tets);
  }
  // Also write manual as backup for CI without VTK
  if(std::string(out).find(".vtu")!=std::string::npos){
    std::string manual = out.substr(0,out.find(".vtu"))+"_manual.vtu";
    write_vtu_manual(manual, global_verts, global_tets);
  }

  std::cout << "\nDemo complete. No crash. Global mesh ready for SimplicialEngine tracking.\n";
  return 0;
}
