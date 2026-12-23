#pragma once

/**
 * @file deforming_unstructured_mesh.hpp
 * @brief Deforming unstructured mesh — explicit tetrahedral connectivity.
 *
 * Reference: Ren & Guo, CGF 2025 (EuroVis), arXiv:2309.02677. Generator
 * DeformedSpaceTet takes two 2D triangulations + next_nodes and outputs
 * Steiner-free tetrahedra as [(node_idx, layer_tag), ...].
 * Deforming space = series of 2D planes along phi with magnetic
 * field-following connectivities; multi-slab chaining assembles full
 * volumes (ITER 16 planes, W7-X 256*5). See DEFORMING_MESH_DESIGN.md.
 *
 * This class is FTK2 data structure for that output: explicit tets,
 * integer-only hierarchy 0..3, (R,Z,phi) coords, stable IDs, cofaces.
 * spatial=2, total=3. Geometry varies, topology fixed (integer).
 */

#include <ftk2/core/mesh.hpp>
#include <ftk2/core/parallel.hpp>
#include <vector>
#include <map>
#include <set>
#include <algorithm>
#include <cmath>
#include <cassert>

namespace ftk2 {

class DeformingUnstructuredMesh : public Mesh {
public:
    DeformingUnstructuredMesh(int sd, const std::vector<double>& coords, const std::vector<uint64_t>& tets,
        const std::vector<int>& lov={}, const std::vector<double>& tcs={}) : spatial_dim_(sd), coords_(coords) { build_from_tets(tets, lov, tcs); }

    static std::shared_ptr<DeformingUnstructuredMesh> from_layered_planes(int sd,
        const std::vector<std::vector<double>>& plane_coords,
        const std::vector<std::vector<uint64_t>>& slabs,
        const std::vector<double>& tcs={})
    {
        std::vector<double> coords; std::vector<uint64_t> pref; pref.push_back(0);
        for(auto &pc:plane_coords){ coords.insert(coords.end(),pc.begin(),pc.end()); pref.push_back(pref.back()+pc.size()/3); }
        std::vector<uint64_t> tets;
        for(auto &slab:slabs) for(size_t k=0;k+1<slab.size();k+=2) tets.push_back(pref[slab[k]]+slab[k+1]);
        std::vector<int> lov(coords.size()/3,-1);
        for(size_t p=0;p<plane_coords.size();++p) for(uint64_t v=pref[p];v<pref[p+1];++v) lov[v]=(int)p;
        return std::make_shared<DeformingUnstructuredMesh>(sd,coords,tets,lov,tcs);
    }

    int get_spatial_dimension() const override { return spatial_dim_; }
    int get_total_dimension() const override { return 3; }
    uint64_t get_num_vertices() const override { return simplices_[0].size(); }
    void iterate_simplices(int k, std::function<void(const Simplex&)> cb) const override {
        if(k<0||k>3) return; ftk2::parallel_for(size_t(0),simplices_[k].size(),[&](size_t i,int){ cb(simplices_[k][i]); });
    }
    void cofaces(const Simplex& s, std::function<void(const Simplex&)> cb) const override {
        int k=s.dimension; if(k<0||k>=3) return; auto it=simplex_id_[k].find(s); if(it==simplex_id_[k].end()) return;
        for(uint64_t idx:cofaces_table_[k][it->second]) cb(simplices_[k+1][idx]);
    }
    std::vector<double> get_vertex_coordinates(uint64_t vid) const override {
        if(vid>=simplices_[0].size()) return {}; std::vector<double> c(spatial_dim_+1);
        for(int i=0;i<spatial_dim_+1;++i) c[i]=coords_[vid*3+i]; return c;
    }
    std::vector<double> get_vertex_coordinates_3d(uint64_t vid) const {
        if(vid*3+2>=coords_.size()) return {}; return {coords_[vid*3],coords_[vid*3+1],coords_[vid*3+2]};
    }
    size_t get_n_layers() const { return time_coords_.size(); }
    double get_time_coordinate(int l) const { return l>=0&&l<(int)time_coords_.size()?time_coords_[l]:(double)l; }
    const std::vector<double>& get_time_coords() const { return time_coords_; }
    int get_vertex_layer(uint64_t vid) const { return vid<layer_of_vertex_.size()?layer_of_vertex_[vid]:-1; }
    uint64_t get_num_tets() const { return simplices_[3].size(); }
    bool validate_deformation(double mc=1e9) const {
        for(double v:coords_) if(!std::isfinite(v)||std::abs(v)>mc) return false;
        for(auto &s:simplices_[3]) if(s.vertices[0]==s.vertices[1]||s.vertices[0]==s.vertices[2]||s.vertices[0]==s.vertices[3]||s.vertices[1]==s.vertices[2]||s.vertices[1]==s.vertices[3]||s.vertices[2]==s.vertices[3]) return false;
        return true;
    }
    std::vector<uint64_t> append_slab(const DeformingUnstructuredMesh& other,double eps=1e-9){
        auto q=[&](double x)->int64_t{ return (int64_t)std::llround(x/eps); };
        std::map<std::tuple<int64_t,int64_t,int64_t>,uint64_t> ex;
        for(uint64_t v=0;v<simplices_[0].size();++v){ auto c=get_vertex_coordinates_3d(v); ex[{q(c[0]),q(c[1]),q(c[2])}]=v; }
        std::vector<uint64_t> remap(other.get_num_vertices(),~0ULL);
        std::vector<double> nc=coords_; std::vector<int> nl=layer_of_vertex_;
        for(uint64_t v=0;v<other.get_num_vertices();++v){ auto c=other.get_vertex_coordinates_3d(v); auto key=std::make_tuple(q(c[0]),q(c[1]),q(c[2])); auto it=ex.find(key); if(it!=ex.end()) remap[v]=it->second; else { uint64_t nid=nc.size()/3; nc.push_back(c[0]); nc.push_back(c[1]); nc.push_back(c[2]); nl.push_back(other.get_vertex_layer(v)); ex[key]=nid; remap[v]=nid; } }
        std::vector<uint64_t> nft; nft.reserve(simplices_[3].size()*4+other.get_num_tets()*4);
        for(auto &s:simplices_[3]){ nft.push_back(s.vertices[0]); nft.push_back(s.vertices[1]); nft.push_back(s.vertices[2]); nft.push_back(s.vertices[3]); }
        for(auto &s:other.simplices_[3]){ nft.push_back(remap[s.vertices[0]]); nft.push_back(remap[s.vertices[1]]); nft.push_back(remap[s.vertices[2]]); nft.push_back(remap[s.vertices[3]]); }
        std::set<double> sc(time_coords_.begin(),time_coords_.end()); for(double tc:other.time_coords_) sc.insert(tc);
        std::vector<double> mtc(sc.begin(),sc.end()); coords_=nc; layer_of_vertex_=nl; time_coords_=mtc; rebuild_from_tets_flat(nft); return remap;
    }
    size_t count_simplices(int k) const { if(k<0||k>3) return 0; return simplices_[k].size(); }

private:
    void build_from_tets(const std::vector<uint64_t>& tets, const std::vector<int>& lov, const std::vector<double>& tcs){
        layer_of_vertex_=lov; time_coords_=tcs;
        if(layer_of_vertex_.empty() && !coords_.empty()){
            std::set<double> zs; size_t nv=coords_.size()/3; for(size_t v=0;v<nv;++v) zs.insert(coords_[v*3+2]);
            time_coords_.assign(zs.begin(),zs.end()); layer_of_vertex_.assign(nv,0);
            for(size_t v=0;v<nv;++v){ double z=coords_[v*3+2]; int best=0; double bd=std::abs(z-time_coords_[0]); for(size_t i=1;i<time_coords_.size();++i){ double d=std::abs(z-time_coords_[i]); if(d<bd){bd=d; best=(int)i;}} layer_of_vertex_[v]=best; }
        } else if(time_coords_.empty() && !layer_of_vertex_.empty()){
            std::map<int,std::vector<double>> zb; size_t nv=coords_.size()/3; for(size_t v=0;v<nv;++v) zb[layer_of_vertex_[v]].push_back(coords_[v*3+2]);
            for(auto &kv:zb){ double s=0; for(double z:kv.second) s+=z; time_coords_.push_back(s/kv.second.size()); } std::sort(time_coords_.begin(),time_coords_.end());
        }
        rebuild_from_tets_flat(tets);
    }
    void rebuild_from_tets_flat(const std::vector<uint64_t>& tf){
        for(int k=0;k<4;++k){ simplices_[k].clear(); simplex_id_[k].clear(); cofaces_table_[k].clear(); }
        size_t nv=coords_.size()/3; simplices_[0].resize(nv); for(size_t i=0;i<nv;++i){ simplices_[0][i].dimension=0; simplices_[0][i].vertices[0]=i; }
        size_t nt=tf.size()/4; simplices_[3].resize(nt); for(size_t i=0;i<nt;++i){ simplices_[3][i].dimension=3; for(int j=0;j<4;++j) simplices_[3][i].vertices[j]=tf[i*4+j]; simplices_[3][i].sort_vertices(); }
        for(int d=2;d>=1;--d){ std::set<Simplex> fs; for(auto &s:simplices_[d+1]) faces(s,[&](const Simplex& f){fs.insert(f);}); simplices_[d].assign(fs.begin(),fs.end()); }
        for(int k=0;k<=3;++k) for(uint64_t i=0;i<simplices_[k].size();++i) simplex_id_[k][simplices_[k][i]]=i;
        for(int k=0;k<3;++k) cofaces_table_[k].resize(simplices_[k].size());
        for(int k=2;k>=0;--k) for(uint64_t j=0;j<simplices_[k+1].size();++j) faces(simplices_[k+1][j],[&](const Simplex& f){ auto it=simplex_id_[k].find(f); if(it!=simplex_id_[k].end()) cofaces_table_[k][it->second].push_back(j); });
    }
    int spatial_dim_; std::vector<double> coords_; std::vector<int> layer_of_vertex_; std::vector<double> time_coords_;
    std::vector<Simplex> simplices_[4]; std::map<Simplex,uint64_t> simplex_id_[4]; std::vector<std::vector<uint64_t>> cofaces_table_[4];
};

} // namespace ftk2
