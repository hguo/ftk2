#pragma once

/**
 * @file deforming_mesh.hpp
 * @brief Simple deforming mesh decorator: fixed-topology base mesh extruded
 *        with per-vertex, per-layer displacements.
 *
 * Reference:
 *   Ren & Guo, "Simplicial Approximation of Deforming 3D Spaces for
 *   Visualizing Fusion Plasma Simulation Data," CGF 2025 (Proc. EuroVis),
 *   arXiv:2309.02677. Sec. 3 defines deforming space as a series of 2D
 *   triangulations along toroidal angle phi with next-node connectivities;
 *   Sec. 4 gives the Steiner-free tetrahedralization.
 *
 * This header covers the *restricted* case where the base spatial mesh
 * topology is identical across layers and only vertex positions deform
 * (prism extrusion). For the general topology-changing case see
 * deforming_unstructured_mesh.hpp (DeformingUnstructuredMesh).
 *
 * Design:
 *   - Integer topology = ExtrudedSimplicialMesh (Kuhn prism subdivision).
 *   - Geometry only: get_vertex_coordinates = base coords + displacement + phi.
 *   - Shared helpers (validate_displacement_field, max_...) factored for reuse.
 *
 * FTK2 spacetime: 2D spatial (R,Z) extruded over phi/time => 3D spacetime.
 * SimplicialEngine tracks features where topology fixed but geometry deforms.
 */

#include <ftk2/core/mesh.hpp>
#include <ftk2/core/unstructured_mesh.hpp>
#include <vector>
#include <memory>
#include <cmath>
#include <limits>

namespace ftk2 {

// Shared helpers
inline bool validate_displacement_field(
    const std::vector<double>& flat, int spatial_dim,
    double max_allowed = std::numeric_limits<double>::infinity())
{
    if (flat.empty()) return true;
    if (flat.size() % (size_t)spatial_dim != 0) return false;
    for (double v : flat) {
        if (!std::isfinite(v)) return false;
        if (std::abs(v) > max_allowed) return false;
    }
    return true;
}
inline double max_displacement_magnitude_flat(const std::vector<double>& flat, int spatial_dim)
{
    double m=0; size_t n=flat.size()/(size_t)spatial_dim;
    for(size_t v=0; v<n; ++v){ double s=0; for(int d=0;d<spatial_dim;++d){ double c=flat[v*spatial_dim+d]; s+=c*c; } m=std::max(m,std::sqrt(s)); }
    return m;
}

class DeformedExtrudedSimplicialMesh : public Mesh {
public:
    DeformedExtrudedSimplicialMesh(std::shared_ptr<Mesh> base_mesh, uint64_t n_layers=0)
        : base_mesh_(base_mesh), n_layers_(n_layers)
    {
        std::atomic<uint64_t> max_v(0);
        auto reg = std::dynamic_pointer_cast<RegularSimplicialMesh>(base_mesh_);
        if(reg){ uint64_t n=1; for(auto d:reg->get_global_dims()) n*=d; max_v=n; }
        else base_mesh_->iterate_simplices(0,[&](const Simplex& s){ uint64_t v=s.vertices[0]+1; uint64_t cur=max_v.load(); while(v>cur && !max_v.compare_exchange_weak(cur,v)){} });
        n_spatial_verts_=max_v.load();
        spatial_dim_=base_mesh_->get_spatial_dimension();
        displacements_.assign(n_layers_+1, std::vector<double>(n_spatial_verts_*(size_t)spatial_dim_,0.0));
        time_coords_.resize(n_layers_+1); for(uint64_t t=0;t<=n_layers_;++t) time_coords_[t]=(double)t;
    }
    int get_spatial_dimension() const override { return base_mesh_->get_spatial_dimension(); }
    int get_total_dimension() const override { return base_mesh_->get_total_dimension()+1; }
    uint64_t get_num_vertices() const override { return n_spatial_verts_*(n_layers_+1); }
    void iterate_simplices(int k, std::function<void(const Simplex&)> cb) const override {
        int d_spatial=base_mesh_->get_total_dimension(); if(k<0||k>d_spatial+1) return;
        for(uint64_t t=0;t<=n_layers_;++t) base_mesh_->iterate_simplices(k,[&](const Simplex& s_sp){ Simplex s=s_sp; for(int i=0;i<=k;++i) s.vertices[i]+=t*n_spatial_verts_; cb(s); });
        if(k>0) for(uint64_t t=0;t<n_layers_;++t) base_mesh_->iterate_simplices(k-1,[&](const Simplex& s_sp){ for(int j=0;j<k;++j){ Simplex s; s.dimension=k; for(int l=0;l<=j;++l) s.vertices[l]=s_sp.vertices[l]+t*n_spatial_verts_; for(int l=j;l<k;++l) s.vertices[l+1]=s_sp.vertices[l]+(t+1)*n_spatial_verts_; s.sort_vertices(); cb(s);} });
    }
    void cofaces(const Simplex& s, std::function<void(const Simplex&)> cb) const override {
        int k=s.dimension; if(k>=get_total_dimension()) return;
        uint64_t sid[5], tl[5]; for(int i=0;i<=k;++i){ tl[i]=s.vertices[i]/n_spatial_verts_; sid[i]=s.vertices[i]%n_spatial_verts_; }
        uint64_t tmin=tl[0], tmax=tl[k];
        if(tmin==tmax){ uint64_t t=tmin; Simplex bs; bs.dimension=k; for(int i=0;i<=k;++i) bs.vertices[i]=sid[i]; base_mesh_->cofaces(bs,[&](const Simplex& bcf){ Simplex cf; cf.dimension=k+1; for(int i=0;i<=k+1;++i) cf.vertices[i]=bcf.vertices[i]+t*n_spatial_verts_; cf.sort_vertices(); cb(cf); }); if(t<n_layers_){ Simplex cf; cf.dimension=k+1; for(int i=0;i<=k;++i) cf.vertices[i]=sid[i]+t*n_spatial_verts_; cf.vertices[k+1]=sid[k]+(t+1)*n_spatial_verts_; cf.sort_vertices(); cb(cf);} if(t>0){ Simplex cf; cf.dimension=k+1; cf.vertices[0]=sid[0]+(t-1)*n_spatial_verts_; for(int i=0;i<=k;++i) cf.vertices[i+1]=sid[i]+t*n_spatial_verts_; cf.sort_vertices(); cb(cf);} }
        else { uint64_t t=tmin; int nat=0; for(int i=0;i<=k;++i) if(tl[i]==t) ++nat; int j0=nat-1; Simplex bs; bs.dimension=k-1; int bi=0; for(int i=0;i<=j0;++i) bs.vertices[bi++]=sid[i]; for(int i=j0+2;i<=k;++i) bs.vertices[bi++]=sid[i]; base_mesh_->cofaces(bs,[&](const Simplex& bcf){ int e=-1, wi=0; for(int ui=0;ui<=bcf.dimension;++ui){ if(wi<k && bcf.vertices[ui]==bs.vertices[wi]) ++wi; else e=ui; } if(e<0) return; int jp=j0+(e<=j0?1:0); Simplex cf; cf.dimension=k+1; int vi=0; for(int l=0;l<=jp;++l) cf.vertices[vi++]=bcf.vertices[l]+t*n_spatial_verts_; for(int l=jp;l<=bcf.dimension;++l) cf.vertices[vi++]=bcf.vertices[l]+(t+1)*n_spatial_verts_; cf.sort_vertices(); cb(cf); }); }
    }
    std::vector<double> get_vertex_coordinates(uint64_t vid) const override {
        uint64_t t=vid/n_spatial_verts_, v=vid%n_spatial_verts_; std::vector<double> c=base_mesh_->get_vertex_coordinates(v);
        if(t<displacements_.size()){ auto &d=displacements_[t]; for(int j=0;j<spatial_dim_ && j<(int)c.size();++j) c[j]+=d[v*spatial_dim_+j]; }
        double tc=t<time_coords_.size()?time_coords_[t]:(double)t; c.push_back(tc); return c;
    }
    void set_displacement(uint64_t layer, const std::vector<double>& flat){ if(layer<=n_layers_) displacements_[layer]=flat; }
    void set_time_coordinate(uint64_t layer,double phi){ if(layer<time_coords_.size()) time_coords_[layer]=phi; }
    double get_time_coordinate(uint64_t layer) const { return layer<time_coords_.size()?time_coords_[layer]:(double)layer; }
    bool has_deformation() const { for(auto &lay:displacements_) for(double v:lay) if(v!=0) return true; return false; }
    double max_displacement_magnitude() const { double m=0; for(auto &lay:displacements_) m=std::max(m,max_displacement_magnitude_flat(lay,spatial_dim_)); return m; }
    bool validate_deformation(double max_allowed=1e6) const { for(auto &lay:displacements_) if(!validate_displacement_field(lay,spatial_dim_,max_allowed)) return false; for(double tc:time_coords_) if(!std::isfinite(tc)) return false; for(size_t i=1;i<time_coords_.size();++i) if(!(time_coords_[i]>time_coords_[i-1])) return false; return true; }
    std::vector<double> get_displacements_flat() const { std::vector<double> o; o.reserve((n_layers_+1)*n_spatial_verts_*(size_t)spatial_dim_); for(auto &lay:displacements_) o.insert(o.end(),lay.begin(),lay.end()); return o; }
    std::vector<double> get_displacement(uint64_t layer,uint64_t v) const { std::vector<double> d(spatial_dim_,0); if(layer<displacements_.size()&&v<n_spatial_verts_) for(int j=0;j<spatial_dim_;++j) d[j]=displacements_[layer][v*spatial_dim_+j]; return d; }
    double get_displacement_component(uint64_t layer,uint64_t v,int dim) const { if(layer<displacements_.size()&&v<n_spatial_verts_&&dim<spatial_dim_) return displacements_[layer][v*spatial_dim_+dim]; return 0; }
    void apply_uniform_translation(const std::vector<std::vector<double>>& per_layer_shift){ for(size_t t=0;t<per_layer_shift.size()&&t<displacements_.size();++t) for(uint64_t v=0;v<n_spatial_verts_;++v) for(int d=0;d<spatial_dim_&&d<(int)per_layer_shift[t].size();++d) displacements_[t][v*spatial_dim_+d]=per_layer_shift[t][d]; }
    void apply_sinusoidal_wave(int disp_dim,int wave_dim,double amp,double wl,double freq_t){ for(uint64_t t=0;t<=n_layers_;++t){ double phi=get_time_coordinate(t); for(uint64_t v=0;v<n_spatial_verts_;++v){ auto bc=base_mesh_->get_vertex_coordinates(v); double w=wave_dim<(int)bc.size()?bc[wave_dim]:0; displacements_[t][v*spatial_dim_+disp_dim]=amp*std::sin(2*M_PI*w/wl+2*M_PI*freq_t*phi); } } }
    void apply_moving_vortex(const std::vector<double>& c0,const std::vector<double>& vel,double rad,double str){ for(uint64_t t=0;t<=n_layers_;++t){ double phi=get_time_coordinate(t); std::vector<double> cen(spatial_dim_,0); for(int d=0;d<spatial_dim_;++d) cen[d]=(d<(int)c0.size()?c0[d]:0)+(d<(int)vel.size()?vel[d]:0)*phi; for(uint64_t v=0;v<n_spatial_verts_;++v){ auto bc=base_mesh_->get_vertex_coordinates(v); double r2=0; for(int d=0;d<spatial_dim_&&d<(int)bc.size();++d){ double dd=bc[d]-cen[d]; r2+=dd*dd; } double r=std::sqrt(r2); if(r<1e-12) continue; double w=str*std::exp(-r2/(2*rad*rad)); if(spatial_dim_>=2){ double dx=bc[0]-cen[0], dy=bc[1]-cen[1]; displacements_[t][v*spatial_dim_+0]+=-w*dy/r; displacements_[t][v*spatial_dim_+1]+=w*dx/r; } } } }
    std::shared_ptr<ExtrudedSimplicialMesh> as_static_extruded() const { return std::make_shared<ExtrudedSimplicialMesh>(base_mesh_,n_layers_); }
    std::shared_ptr<Mesh> get_base_mesh() const { return base_mesh_; }
    uint64_t get_n_layers() const { return n_layers_; }
    uint64_t get_n_time_layers() const { return n_layers_+1; }
    uint64_t get_n_spatial_verts() const { return n_spatial_verts_; }
    int get_spatial_dim() const { return spatial_dim_; }
private:
    std::shared_ptr<Mesh> base_mesh_; uint64_t n_layers_, n_spatial_verts_; int spatial_dim_;
    std::vector<std::vector<double>> displacements_; std::vector<double> time_coords_;
};
inline std::shared_ptr<DeformedExtrudedSimplicialMesh> make_moving_vortex_mesh(const std::vector<uint64_t>& dims,uint64_t n_layers,const std::vector<double>& c0,const std::vector<double>& vel,double rad,double str){ auto b=std::make_shared<RegularSimplicialMesh>(dims); auto m=std::make_shared<DeformedExtrudedSimplicialMesh>(b,n_layers); m->apply_moving_vortex(c0,vel,rad,str); return m; }
} // namespace ftk2
